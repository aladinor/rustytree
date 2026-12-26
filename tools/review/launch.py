"""The launcher's duties around one PR review: leave a record of every launch.

    python tools/review/launch.py start --args args.json --copy .
    ... launch pr-review.workflow.js with exactly those arguments ...
    python tools/review/launch.py finish --launch <key> --state <wf_...json>
    python tools/review/launch.py pending

`start` saves a start marker, then checks that the copy the reviewers read is at
the commit in the arguments. If not, it records a refused launch and exits 1: do
not launch. `finish` writes the rows of `starts`, `runs` and `findings`. A launch
that stopped early is recorded too: `finish --failed WHY` (or --killed, --refused).
A figure that is not known stays empty; for each column the shared format needs,
`finish` puts the reason in `notes`.
`pending` lists the launches that were started and never finished.

The rows go through the writer of the AtmoScale Handbook, in a checkout of that
repository. Nothing of it is copied here. Two paths have no default:

    REVIEW_METRICS_CODE  (--code)  the Handbook's review-workflow-metrics/code folder
    REVIEW_METRICS_ROOT  (--root)  the local tree of the records

The writer runs in the environment of that folder (`.venv`, as its README says),
else in the Python that runs this script; it needs pyarrow. Nothing is uploaded
unless `finish --upload` is given, which sends every record in the local tree that the
bucket lacks. The arguments and the full output of each
launch are kept in <root>/launches/, which is never uploaded. REVIEW.md, "Launching
a review", has the steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path

from review_rows import (
    EXTRA,
    Ending,
    ending_of_state,
    is_full_id,
    keys_of,
    launch_rows,
    scope_of,
    void_rows,
)

PROJECT = "rustytree"
REPO = Path(__file__).resolve().parents[2]
VERSION = "tools/review/version.json"  # the `change_id` of the workflow beside it
SCRIPT, MODELS, GUIDE = (
    "tools/review/pr-review.workflow.js",
    "tools/review/models.json",
    "REVIEW.md",
)
COMMIT = re.compile(r"[0-9a-f]{40}")
KEY = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{6}")


class LaunchError(Exception):
    """What was asked cannot be done. The message says what to change."""


def git(*args: str, folder: Path) -> str | None:
    """What git prints, or None if it fails."""
    done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def blob(data: bytes) -> str:
    """The id git gives a file with this content."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def moment(text: str) -> datetime:
    time = datetime.fromisoformat(re.sub("Z$", "+00:00", text))
    if time.tzinfo is None:
        raise ValueError("a time needs its zone, for example 2027-01-05T10:00:00Z")
    return time.astimezone(timezone.utc)


def save_new(path: Path, data: bytes) -> None:
    """Write a file that is not there yet. The same content again is fine."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as file:
            file.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise LaunchError(f"{path} exists with other content; it was not changed") from None


def save_beside(folder: Path, name: str, data: bytes) -> None:
    """Save <name>.json, or under a further name if that one holds other content."""
    try:
        save_new(folder / f"{name}.json", data)
    except LaunchError:
        save_new(folder / f"{name}-{secrets.token_hex(3)}.json", data)


def as_json(value: object) -> bytes:
    return (json.dumps(value, indent=1, ensure_ascii=False) + "\n").encode()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_bytes())
    except OSError as err:
        raise LaunchError(f"cannot read {path}: {err.strerror}") from err
    except ValueError as err:
        raise LaunchError(f"{path} is not JSON: {err}") from err
    if not isinstance(value, dict):
        raise LaunchError(f"{path} does not hold a JSON object")
    return value


# ---- the shared code of the Handbook ------------------------------------


def shared_code(folder: Path | None) -> Path:
    if folder is None:
        raise LaunchError(
            "where is the shared review-metrics code? Set REVIEW_METRICS_CODE (or --code) to "
            "05-engineering/review-workflow-metrics/code in a checkout of the AtmoScale Handbook"
        )
    if not (folder / "write_records.py").is_file():
        raise LaunchError(f"{folder} has no write_records.py: it is not the shared code")
    return folder.resolve()


def run_shared(code: Path, script: str, *args: str) -> str:
    """Run one of the shared scripts and return what it prints."""
    own = code / ".venv" / "bin" / "python"
    env = os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}  # leave that checkout as it is
    command = [str(own if own.exists() else sys.executable), str(code / script), *args]
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    if done.returncode:
        raise LaunchError(f"{script} failed: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout.strip()


def write_tables(
    code: Path, root: Path, launches: list[tuple[dict[str, list[dict]], date | str]]
) -> list[str]:
    """One new file per launch and table that has rows. `launches` holds the tables
    of each and the UTC day it started. All rows are first written to a scratch
    tree, so that a row the writer refuses leaves nothing half recorded."""
    with tempfile.TemporaryDirectory() as scratch:
        jobs = []
        for number, (tables, day) in enumerate(launches):
            for table, rows in tables.items():
                if not rows:
                    continue
                kinds = EXTRA[table]
                lines = Path(scratch) / f"{number}-{table}.jsonl"
                lines.write_text("".join(json.dumps(row, default=str) + "\n" for row in rows))
                extra = [part for k, v in kinds.items() for part in ("--extra", f"{k}:{v}")]
                jobs.append((table, str(lines), "--project", PROJECT, "--day", str(day), *extra))
        for job in jobs:
            run_shared(code, "write_records.py", *job, "--root", f"{scratch}/tree")
        return [run_shared(code, "write_records.py", *job, "--root", str(root)) for job in jobs]


# ---- start --------------------------------------------------------------


def check_args(args: dict, run_kind: str, replay_case: str | None) -> None:
    """What would make the launch fail, or its record incomplete."""
    prs = args.get("prs")
    if not isinstance(prs, list) or not prs:
        raise LaunchError("the arguments have no `prs`")
    for pr in prs:
        name = f"PR #{pr.get('number')}"
        if not isinstance(pr.get("number"), int):
            raise LaunchError("every PR needs its `number`, as a number")
        if not COMMIT.fullmatch(pr.get("head") or ""):
            raise LaunchError(
                f"{name}: `head` must be the commit to review, 40 hex characters "
                f"(gh pr view {pr['number']} --json headRefOid --jq .headRefOid)"
            )
        if pr.get("issue") is not None and not isinstance(pr["issue"], str):
            raise LaunchError(f"{name}: `issue` must be the text of the issue, not its number")
        if not pr.get("branch"):
            raise LaunchError(f"{name}: `branch` is missing")
        if not isinstance(pr.get("files"), list) or not pr["files"]:
            raise LaunchError(f"{name}: `files` must list the changed files")
        if pr.get("scope") not in (None, "full", "fixes"):
            raise LaunchError(f"{name}: `scope` must be 'full' or 'fixes'")
        if pr.get("scope") == "fixes" and (pr.get("round") or 1) == 1:
            raise LaunchError(f"{name}: round 1 reviews the whole PR, so `scope` cannot be 'fixes'")
        left = set(pr.get("prFiles") or []) - set(pr["files"])
        if scope_of(pr) == "full" and left:
            raise LaunchError(
                f"{name}: a full review needs the PR's whole list in `files`; "
                f"missing: {', '.join(sorted(left))}"
            )
        if not pr.get("author"):
            print(f"warning: {name} has no `author`; the column stays NULL", file=sys.stderr)
    if len({pr["number"] for pr in prs}) != len(prs):
        raise LaunchError("a PR is listed twice")
    models = args.get("models")
    for key, kind in (("finder", str), ("verifier", str), ("finder_overrides", dict)):
        value = models.get(key) if isinstance(models, dict) else None
        if not isinstance(value, kind) or value == "":
            raise LaunchError(f"`models.{key}` is missing (pass tools/review/models.json)")
    if (run_kind == "replay") != (args.get("replay") is True):
        raise LaunchError("--run-kind replay goes with `replay: true` in the arguments")
    if (run_kind == "replay") != (replay_case is not None):
        raise LaunchError("--replay-case goes with --run-kind replay, and only with it")


def workflow_rev(guide: Path) -> tuple[str, dict[str, str]]:
    """The last commit that changed the script, the models or the guide, or a hash
    of their content if one differs from the checkout's commit. Also their ids."""
    files = {SCRIPT: REPO / SCRIPT, MODELS: REPO / MODELS, GUIDE: guide}
    try:
        ids = {name: blob(path.read_bytes()) for name, path in files.items()}
    except OSError as err:
        raise LaunchError(f"cannot read {err.filename}: {err.strerror}") from err
    # The history of a shallow clone would name a wrong commit.
    whole = git("rev-parse", "--is-shallow-repository", folder=REPO) == "false"
    if whole and all(
        git("rev-parse", f"HEAD:{name}", folder=REPO) == found for name, found in ids.items()
    ):
        commit = git("log", "-1", "--format=%H", "--", *files, folder=REPO)
        if commit:
            return commit, ids
    return content_rev(ids), ids


def content_rev(ids: dict[str, str]) -> str:
    return "content:" + blob("\n".join(ids[name] for name in (SCRIPT, MODELS, GUIDE)).encode())


def head_problems(args: dict, copy: Path) -> list[str]:
    """Why the reviewers would not read the commits in the arguments."""
    problems = []
    for pr in args["prs"]:
        head, name = pr["head"], f"PR #{pr['number']}"
        if args.get("replay"):
            for commit in (head, pr.get("base") or ""):
                if git("cat-file", "-e", f"{commit}^{{commit}}", folder=copy) is None:
                    problems.append(f"{name}: commit {commit or '(no base)'} is not in the copy")
        else:
            ref = f"refs/remotes/origin/{pr['branch']}"
            found = git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", folder=copy)
            if found is None:
                problems.append(f"{name}: origin/{pr['branch']} is not in the copy")
            elif found != head:
                problems.append(f"{name}: origin/{pr['branch']} is at {found}, expected {head}")
        gate = (pr.get("gates") or {}).get("sha")
        if gate and not head.startswith(gate):
            problems.append(f"{name}: the gates ran at {gate}, expected {head}")
    return problems


def start(options: argparse.Namespace) -> int:
    code = shared_code(options.code)  # now, not after the review has been paid for
    args = read_json(options.args)
    check_args(args, options.run_kind, options.replay_case)
    if not options.copy.is_dir():
        raise LaunchError(f"--copy {options.copy} is not a folder")
    began = options.started_at or datetime.now(timezone.utc)
    key = f"{began:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"
    rev, ids = workflow_rev(Path(args.get("guide") or ""))
    marker = {
        "launch": key,
        "started_at": began.isoformat(),
        "session": options.session,
        "run_kind": options.run_kind,
        "replay_case": options.replay_case,
        "change_id": read_json(REPO / VERSION)["change_id"],
        "workflow_rev": rev,
        "workflow_files": ids,
        "script_blob": ids[SCRIPT],
        "guide_blob": ids[GUIDE],
        "rules_supplied": {"yes": True, "no": False, None: None}[options.rules_in_launch],
        "notes": options.note,
    }
    folder = launches(options.root) / key
    save_new(folder / "marker.json", as_json(marker))
    save_new(folder / "args.json", as_json(args))
    problems = head_problems(args, options.copy)
    if problems:
        why = "; ".join(problems)
        record(options.root, code, folder, marker, args, Ending("refused", why))
        print(f"REFUSED, do not launch: {why}", file=sys.stderr)
        print("Fetch, or correct the arguments, and start again.", file=sys.stderr)
        return 1
    print(key)
    print(
        f"Head check passed. Launch with the arguments in {folder / 'args.json'}", file=sys.stderr
    )
    return 0


# ---- finish -------------------------------------------------------------


def launches(root: Path) -> Path:
    return root / "launches" / f"project={PROJECT}"


def last_record(folder: Path) -> dict | None:
    """What the latest `finish` of a launch wrote, or None."""
    records = [read_json(path) for path in folder.glob("finished*.json")]
    return max(records, key=lambda record: record["recorded_at"], default=None)


def ending_of_options(options: argparse.Namespace) -> tuple[Ending, dict]:
    """The ending from the state file, or from the figures given one by one, and
    the content of the state file (empty without one)."""
    state = {}
    one_by_one = {
        "result": options.result,
        "workflow_id": options.workflow_id,
        "tokens": options.tokens,
        "agents": options.agents,
        "finished_at": options.finished_at,
        "models": options.models,
    }
    early = {s: why for s in ("failed", "killed", "refused") if (why := getattr(options, s))}
    if options.state:
        given = [name for name, value in one_by_one.items() if value is not None]
        if given:
            raise LaunchError(f"the state file already says {', '.join(given)}")
        state = read_json(options.state)
        if early and state.get("status") == "running":  # it died without a last word
            state = state | {"status": "failed"}
        ending = ending_of_state(state)
        if early and ending.status == "completed":
            raise LaunchError("the state file says that this launch completed")
    else:
        if not early and options.result is None:
            raise LaunchError("give --state, --result, or --failed, --killed or --refused")
        if (options.result or not early) and options.workflow_id is None:
            raise LaunchError("a launch that returned a result has an id: give --workflow-id")
        result = read_json(options.result) if options.result else None
        ending = Ending("completed", **one_by_one | {"result": result})
    for status, why in early.items():
        ending.status, ending.why = status, why
    return ending, state


def reviewed_args(folder: Path, marker: dict, state: dict) -> dict:
    """The arguments the reviewers got. They are those that `start` saved, unless
    the state file shows others; then `marker` gets a note."""
    saved = read_json(folder / "args.json")
    given = state.get("args") or saved
    if given == saved:
        return saved
    before = {pr["number"]: pr for pr in saved["prs"]}
    if {pr["number"] for pr in given["prs"]} != set(before):
        raise LaunchError("the state file is about other PRs than this launch")
    marker["notes"] = [*marker["notes"], "launched with other arguments than the checked ones"]
    authors = {number: pr.get("author") for number, pr in before.items()}
    return given | {"prs": [{"author": authors[p["number"]], **p} for p in given["prs"]]}


def finish(options: argparse.Namespace) -> int:
    code = shared_code(options.code)
    if not KEY.fullmatch(options.launch):
        raise LaunchError(f"{options.launch!r} is not a launch key; `pending` lists them")
    folder = launches(options.root) / options.launch
    if not (folder / "marker.json").is_file():
        raise LaunchError(f"no start marker of {options.launch} under {options.root}")
    if last_record(folder) and not options.correct:
        raise LaunchError(f"{options.launch} is recorded; --correct writes its rows again")
    marker = read_json(folder / "marker.json")
    marker["notes"] = marker["notes"] + options.note
    ending, state = ending_of_options(options)
    for other in launches(options.root).iterdir():
        record_there = last_record(other) if other != folder else None
        if record_there and record_there["workflow_id"] == ending.workflow_id:
            raise LaunchError(f"{ending.workflow_id} is recorded as {other.name}")
    if ending.started_at and ending.started_at < moment(marker["started_at"]).replace(
        microsecond=0
    ):
        raise LaunchError("the state file is of a run that began before this start marker")
    args = reviewed_args(folder, marker, state)
    script = state.get("script")
    ids = marker["workflow_files"]
    if script is not None and blob(script.encode()) != ids[SCRIPT]:
        marker["script_blob"] = blob(script.encode())
        marker["workflow_rev"] = content_rev(ids | {SCRIPT: marker["script_blob"]})
        marker["change_id"] = None  # version.json is about the script beside it
    record(options.root, code, folder, marker, args, ending, options.state or options.result)
    if options.upload:
        print(
            run_shared(
                code, "sync.py", "--root", str(options.root), "--project", PROJECT, "--upload"
            )
        )
    return 0


def record(
    root: Path,
    code: Path,
    folder: Path,
    marker: dict,
    args: dict,
    ending: Ending,
    output: Path | None = None,
) -> None:
    """Save the full output, write the rows, then mark the launch as finished. If
    it was recorded before, cancel the rows that the new record does not replace:
    those under another id, or of a finding that is no longer in the result."""
    tables = launch_rows(marker, args, ending, read_json(REPO / MODELS))
    if output:
        save_beside(folder, "output", output.read_bytes())
    run = tables["runs"][0]
    new, day = keys_of(tables), str(run["date"])
    batches = [(tables, day)]
    if before := last_record(folder):
        session = os.environ.get("CLAUDE_CODE_SESSION_ID") or marker["session"]
        why = f"void: recorded again as {run['workflow_id']}; by session {session}"
        batches.append((void_rows(before["keys"], new, why), before["day"]))
    files = write_tables(code, root, batches)
    done = {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "workflow_id": run["workflow_id"],
        "status": ending.status,
        "day": day,
        "keys": new,
        "files": files,
    }
    save_beside(folder, "finished", as_json(done))
    for file in files:
        print(file, file=sys.stderr)


def pending(options: argparse.Namespace) -> int:
    for marker in sorted(launches(options.root).glob("*/marker.json")):
        if not list(marker.parent.glob("finished*.json")):
            prs = [f"#{pr['number']}" for pr in read_json(marker.parent / "args.json")["prs"]]
            print(marker.parent.name, *prs, f"session {read_json(marker)['session']}")
    return 0


# ---- command line -------------------------------------------------------


def folder_from(variable: str) -> Path | None:
    return Path(os.environ[variable]) if os.environ.get(variable) else None


def tool_id(text: str) -> str:
    if re.match(r"(backfill|died|refused|person)\b", text):
        raise argparse.ArgumentTypeError("not an id that the Workflow tool gives")
    return text


def model_ids(text: str) -> dict[str, str]:
    models = json.loads(text)
    if not isinstance(models, dict) or not all(isinstance(m, str) for m in models.values()):
        raise ValueError("not a JSON object of role to model id")
    if not all(map(is_full_id, models.values())):
        raise argparse.ArgumentTypeError("give full model ids (claude-...), not aliases")
    return models


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--root", type=Path, default=folder_from("REVIEW_METRICS_ROOT"))
    shared.add_argument("--code", type=Path, default=folder_from("REVIEW_METRICS_CODE"))
    commands = top.add_subparsers(required=True, metavar="command")

    one = commands.add_parser("start", parents=[shared], help="before the launch")
    one.set_defaults(run=start)
    one.add_argument("--args", type=Path, required=True, help="the launch arguments, a JSON file")
    one.add_argument("--copy", type=Path, default=Path(), help="the checkout the reviewers read")
    one.add_argument(
        "--session",
        default=os.environ.get("CLAUDE_CODE_SESSION_ID"),
        help="id of the launching session (default: CLAUDE_CODE_SESSION_ID)",
    )
    one.add_argument("--run-kind", choices=("review", "replay", "experiment"), default="review")
    one.add_argument("--replay-case", help="case_id, only for a replay")
    one.add_argument(
        "--rules-in-launch", choices=("yes", "no"), help="were standing rules pasted in?"
    )
    one.add_argument("--note", action="append", default=[], help="for `notes`, may repeat")
    one.add_argument(
        "--started-at", type=moment, help="for a launch whose marker was forgotten (UTC)"
    )

    two = commands.add_parser("finish", parents=[shared], help="after the launch, however it ended")
    two.set_defaults(run=finish)
    two.add_argument("--launch", required=True, help="the key that `start` printed")
    two.add_argument("--state", type=Path, help="the tool's wf_<id>.json, which holds it all")
    two.add_argument("--result", type=Path, help="without --state: what the workflow returned")
    two.add_argument(
        "--workflow-id", type=tool_id, help="without --state: the id the tool gave the launch"
    )
    two.add_argument("--tokens", type=int, help="without --state: tokens of all agents")
    two.add_argument("--agents", type=int, help="without --state: how many agents ran")
    two.add_argument(
        "--finished-at", type=moment, help="without --state: end of the last agent, with its zone"
    )
    two.add_argument(
        "--models", type=model_ids, help="without --state: JSON, role to full model id"
    )
    early = two.add_mutually_exclusive_group()
    early.add_argument("--failed", metavar="WHY", help="it ended with an error")
    early.add_argument("--killed", metavar="WHY", help="the run or its session was killed")
    early.add_argument("--refused", metavar="WHY", help="the tool refused to start it")
    two.add_argument("--note", action="append", default=[], help="for `notes`, may repeat")
    two.add_argument(
        "--correct", action="store_true", help="record this launch again; cancels what it replaces"
    )
    two.add_argument(
        "--upload",
        action="store_true",
        help="then upload EVERY rustytree record in the local tree that the bucket does not "
        "have yet, not only this launch (sync.py --upload; run its dry run first)",
    )

    three = commands.add_parser("pending", parents=[shared], help="started and never finished")
    three.set_defaults(run=pending)
    return top


def main(argv: list[str] | None = None) -> int:
    options = parser().parse_args(argv)
    try:
        if options.root is None:
            raise LaunchError("where are the records? Set REVIEW_METRICS_ROOT, or give --root")
        if getattr(options, "session", "") is None:
            raise LaunchError("whose launch is it? Give --session")
        return options.run(options)
    except (LaunchError, ValueError, KeyError, OSError) as err:
        what = f"missing key {err}" if isinstance(err, KeyError) else err
        print(f"error: {what}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
