"""The records of PR reviews: `tools/review/launch.py`, its converter, and what the
review workflow returns for them (#286).

The launches in `data/review_launches.json` are real ones, cut down to what the
converter reads. The tests of the launcher run twice: with a stand-in for the
shared writer, and with the real one of the AtmoScale Handbook. That repository is
private, so the second run skips unless REVIEW_METRICS_CODE names its code folder.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TOOLS = _ROOT / "tools" / "review"
_LAUNCHES = json.loads((_ROOT / "tests" / "data" / "review_launches.json").read_text("utf-8"))
_SHARED = os.environ.get("REVIEW_METRICS_CODE")

# Takes the same command line as the shared writer. Of its rules it knows one: a run may
# lack a column of `NEEDED` only if `notes` says something.
_STAND_IN = """
import json, pathlib, sys
from needed import NEEDED
table, rows = sys.argv[1:3]
for row in map(json.loads, pathlib.Path(rows).read_text().splitlines()):
    blank = [column for column in NEEDED if row.get(column) is None]
    if table == "runs" and blank and not row.get("notes") and not row["source"].startswith("void:"):
        sys.exit(f"nothing written: {blank} are empty: fill them, or give the reason in notes")
root = pathlib.Path(sys.argv[sys.argv.index("--root") + 1])
folder = root / "v1" / table / "project=rustytree"
folder.mkdir(parents=True, exist_ok=True)
path = folder / f"{len(list(folder.iterdir()))}.jsonl"
path.write_text(pathlib.Path(rows).read_text())
print(path)
"""
_STAND_IN_SYNC = """
import pathlib, sys
pathlib.Path(__file__).with_name("sync-ran").write_text(" ".join(sys.argv[1:]))
"""


@pytest.fixture
def review_rows(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(_TOOLS))
    import review_rows

    return review_rows


# ---- the converter ------------------------------------------------------


@pytest.fixture
def rows_of(review_rows):
    """The rows of one saved launch, as `finish --state` makes them."""

    def convert(name: str, **state) -> dict[str, list[dict]]:
        saved = _LAUNCHES[name] | state
        marker = {
            "launch": "20261224T000000Z-0a1b2c",
            "started_at": "2026-12-24T00:00:00+00:00",
            "session": "s1",
            "run_kind": "review",
            "replay_case": None,
            "change_id": "286-launch-records",
            "workflow_rev": "content:x",
            "script_blob": None,
            "guide_blob": None,
            "rules_supplied": None,
            "notes": [],
        }
        rule = json.loads((_TOOLS / "models.json").read_text())
        return review_rows.launch_rows(
            marker, saved["args"], review_rows.ending_of_state(saved), rule
        )

    return convert


def test_a_first_round(rows_of) -> None:
    rows = rows_of("round1")
    (run,) = rows["runs"]
    assert (run["pr"], run["round"], run["scope"], run["tier"]) == (281, 1, "full", "deep")
    # As returned: 3 nits shown and 4 beyond the cap.
    assert (run["important"], run["nits"], run["capped"]) == (1, 7, 4)
    assert (run["pre_existing"], run["suggestions"], run["rejected_by_verifiers"]) == (1, 4, 0)
    assert (run["tokens_m"], run["agents"], run["incomplete"]) == (1.273177, 10, False)
    assert run["head_evidence"] == "shared test run"  # these arguments had no `head`
    models = json.loads(run["models"])
    assert (models["finder:read"], models["finder:docs"]) == ("claude-fable-5-2", "claude-opus-5-6")
    assert run["notes"] is None

    findings = rows["findings"]
    assert len(findings) == 13
    assert sum(f["capped"] for f in findings) == 4
    assert [f["severity"] for f in findings].count("suggestion") == 4
    assert {f["finder"] for f in findings if f["severity"] == "suggestion"} == {"simplify"}
    # The workflow did not return it then, and nothing else in the launch says it.
    assert {f["raised_severity"] for f in findings} == {None}


def test_a_later_round_covers_the_fixes(rows_of) -> None:
    (run,) = rows_of("round2")["runs"]
    assert (run["round"], run["scope"]) == (2, "fixes")
    assert (run["important"], run["nits"], run["suggestions"]) == (1, 5, 0)


def test_rejected_items_are_only_counted(rows_of) -> None:
    rows = rows_of("rejected")
    rejected = {item["id"] for item in _LAUNCHES["rejected"]["result"]["255"]["rejected"]}
    assert rows["runs"][0]["rejected_by_verifiers"] == len(rejected) == 1
    assert rejected.isdisjoint(f["id"] for f in rows["findings"])


def test_a_failed_launch_has_no_counts(rows_of) -> None:
    rows = rows_of("failed")
    (run,) = rows["runs"]
    assert (run["workflow_id"], run["incomplete"], run["status"]) == (
        "wf_1e71abf3-f4f",
        True,
        "failed",
    )
    assert "important" not in run and run["finished_at"] is None and run["minutes"] is None
    assert "issue must be the issue body as text" in run["notes"]
    assert rows["findings"] == []


def test_the_cost_of_a_shared_launch_is_not_split(rows_of) -> None:
    rows = rows_of("shared")
    assert [run["pr"] for run in rows["runs"]] == [105, 106, 107, 108]
    for run in rows["runs"]:
        assert run["shared_launch"] and "tokens_m" not in run and "agents" not in run
        assert "whole launch: tokens_m 2.015334, agents 19" in run["notes"]
    ids = [f["id"] for f in rows["findings"]]
    assert len(set(ids)) == len(ids)


def test_an_item_without_a_verdict_has_no_final_severity(rows_of) -> None:
    result = json.loads(json.dumps(_LAUNCHES["round2"]["result"]))
    item = result["281"]["findings"].pop(0) | {"raised_severity": "Nit"}
    result["281"]["undecided"].append(item)
    result["281"]["incomplete"].append("verifier skeptic")
    rows = rows_of("round2", result=result)
    (run,) = rows["runs"]
    assert (run["important"], run["undecided"], run["incomplete"]) == (0, 1, True)
    (row,) = (f for f in rows["findings"] if f["id"] == item["id"])
    assert (row["severity"], row["raised_severity"]) == (None, "nit")


def test_an_agent_that_did_not_end_leaves_the_end_unknown(rows_of) -> None:
    agents = [dict(a) for a in _LAUNCHES["round2"]["workflowProgress"]]
    del agents[-1]["durationMs"]
    (run,) = rows_of("round2", workflowProgress=agents)["runs"]
    assert run["finished_at"] is None and run["minutes"] is None


def test_an_unknown_severity_is_refused(rows_of) -> None:
    result = json.loads(json.dumps(_LAUNCHES["round2"]["result"]))
    result["281"]["findings"][0]["severity"] = "Major"
    with pytest.raises(ValueError, match="severity 'Major' is none of"):
        rows_of("round2", result=result)


@pytest.mark.parametrize("key", ["files", "finder", "verifier", "finder_overrides", "models"])
def test_a_failure_for_a_missing_argument_is_recorded(rows_of, key: str) -> None:
    args = json.loads(json.dumps(_LAUNCHES["failed"]["args"]))
    for place in (args, args["models"], args["prs"][0]):
        place.pop(key, None)
    (run,) = rows_of("failed", args=args)["runs"]
    unknown = "unsafe_files_changed" if key == "files" else "model_profile"
    assert run[unknown] is None and run["incomplete"] is True


@pytest.mark.parametrize(
    ("profile", "tier", "off"),
    [
        ("default", "deep", False),
        ("light", "quick", False),
        ("light", "deep", True),
        ("light", None, None),  # the tier is unknown, so nobody can say
        ("other", "quick", True),
    ],
)
def test_models_off_the_rule(review_rows, profile: str, tier: str | None, off: bool | None) -> None:
    rule = json.loads((_TOOLS / "models.json").read_text())
    models = {"default": rule, "light": rule["profiles"]["light"]}.get(
        profile, rule | {"verifier": "opus"}
    )
    assert review_rows.model_profile(models, {}, rule) == profile
    assert review_rows.is_off_rule(profile, tier) is off


def test_an_override_of_a_finder_that_did_not_run(rows_of) -> None:
    models = _LAUNCHES["round1"]["args"]["models"]
    args = _LAUNCHES["round2"]["args"]
    other = models | {"finder_overrides": models["finder_overrides"] | {"docs": "fable"}}
    (run,) = rows_of("round2", args=args | {"models": other})["runs"]
    assert (run["model_profile"], run["off_rule"]) == ("other", True)
    assert run["notes"].startswith("off-rule: other models")
    other = models | {"finder_overrides": models["finder_overrides"] | {"interop": "fable"}}
    (run,) = rows_of("round2", args=args | {"models": other})["runs"]
    assert (run["model_profile"], run["off_rule"]) == ("default", False)


@pytest.mark.parametrize("alias", ["opus", "opus[1m]", "claude-opus-latest"])
def test_a_model_alias_is_not_recorded(rows_of, alias: str) -> None:
    agents = [a | {"model": alias} for a in _LAUNCHES["round2"]["workflowProgress"]]
    assert rows_of("round2", workflowProgress=agents)["runs"][0]["models"] is None


def test_a_shared_launch_of_unknown_cost(rows_of) -> None:
    for run in rows_of("shared", totalTokens=None)["runs"]:
        assert "tokens_m unknown: not in the state file" in run["notes"]


def test_the_needed_columns_are_those_of_the_writer(review_rows) -> None:
    if not _SHARED:
        pytest.skip("REVIEW_METRICS_CODE is not set: no checkout of the shared writer")
    own = Path(_SHARED, ".venv", "bin", "python")
    command = [own if own.exists() else sys.executable, "-B", "-c"]
    command += ["import json, write_records; print(json.dumps(write_records.RUN_NEEDS))"]
    env = os.environ | {"PYTHONPATH": _SHARED}
    done = subprocess.run(list(map(str, command)), env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == list(review_rows.NEEDED)


def test_the_extra_columns_are_those_of_the_handbook(review_rows) -> None:
    script = Path(_SHARED or "", "backfill_rustytree.py")
    if not _SHARED or not script.is_file():
        pytest.skip("REVIEW_METRICS_CODE names no folder with backfill_rustytree.py")
    (theirs,) = (
        ast.literal_eval(node.value)
        for node in ast.parse(script.read_text("utf-8")).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "EXTRA"
    )
    assert {table: kinds for table, kinds in review_rows.EXTRA.items() if kinds} == theirs


# ---- the launcher -------------------------------------------------------


def _git(folder: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t"]
    done = subprocess.run(
        ["git", "-C", str(folder), *who, *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


class Launcher:
    """`launch.py` with a records tree of its own and a checkout with one PR branch."""

    def __init__(self, folder: Path, code: Path, shared: bool) -> None:
        self.folder, self.code, self.shared = folder, code, shared
        self.root, self.copy = folder / "records", folder / "copy"
        self.copy.mkdir()
        _git(self.copy, "init", "-q")
        _git(self.copy, "commit", "-q", "--allow-empty", "-m", "one")
        self.head = _git(self.copy, "rev-parse", "HEAD")

    def run(self, *args: object) -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("REVIEW_METRICS_")}
        env |= {"REVIEW_METRICS_CODE": str(self.code), "REVIEW_METRICS_ROOT": str(self.root)}
        env["CLAUDE_CODE_SESSION_ID"] = "s1"
        command = [sys.executable, str(_TOOLS / "launch.py"), *map(str, args)]
        return subprocess.run(command, env=env, capture_output=True, text=True)

    def args(self, name: str, **changes) -> dict:
        """The arguments of a saved launch, on the head of `self.copy`."""
        args = json.loads(json.dumps(_LAUNCHES[name]["args"]))
        args["guide"] = str(_ROOT / "REVIEW.md")
        for pr in args["prs"]:
            pr |= {"head": self.head, "author": "aladinor"} | changes
            pr.pop("gates", None)
            _git(self.copy, "update-ref", f"refs/remotes/origin/{pr['branch']}", self.head)
        return args

    def start(self, args: dict, *more: str) -> subprocess.CompletedProcess[str]:
        file = self.folder / "args.json"
        file.write_text(json.dumps(args))
        early = ["--started-at", "2026-11-01T00:00:00Z"]  # before the saved launches
        return self.run("start", "--args", file, "--copy", self.copy, *early, *more)

    def save(self, name: str, value: object) -> Path:
        path = self.folder / name
        path.write_text(json.dumps(value))
        return path

    def counted(self) -> int | None:
        """How many runs the shared metrics script counts; None for the stand-in."""
        if not self.shared:
            return None
        pytest.importorskip("duckdb")
        own = self.code / ".venv" / "bin" / "python"
        command = [own if own.exists() else sys.executable, "-B", self.code / "metrics.py"]
        done = subprocess.run(
            [*map(str, command), str(self.root), "--json"], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        (project,) = json.loads(done.stdout)["results"]
        return project["runs"]["runs"]

    def rows(self, table: str) -> list[dict]:
        folder = self.root / "v1" / table / "project=rustytree"
        if not self.shared:
            files = sorted(folder.glob("*.jsonl"))
            return [json.loads(line) for f in files for line in f.read_text().splitlines()]
        pq = pytest.importorskip("pyarrow.parquet")
        return [
            {k: v for k, v in row.items() if v is not None}
            for f in sorted(folder.glob("*.parquet"))
            for row in pq.ParquetFile(f).read().to_pylist()
        ]


def _stand_in_launcher(folder: Path, needed: tuple[str, ...]) -> Launcher:
    code = folder / "code"
    code.mkdir()
    (code / "write_records.py").write_text(_STAND_IN)
    (code / "needed.py").write_text(f"NEEDED = {needed!r}")
    (code / "sync.py").write_text(_STAND_IN_SYNC)
    return Launcher(folder, code, shared=False)


@pytest.fixture(params=["stand-in", "shared writer"])
def launcher(request: pytest.FixtureRequest, tmp_path: Path, review_rows) -> Launcher:
    if request.param == "stand-in":
        return _stand_in_launcher(tmp_path, review_rows.NEEDED)
    if not _SHARED:
        pytest.skip("REVIEW_METRICS_CODE is not set: no checkout of the shared writer")
    return Launcher(tmp_path, Path(_SHARED), shared=True)


@pytest.mark.parametrize("name", ["round1", "round2", "rejected", "shared"])
def test_start_and_finish(launcher: Launcher, name: str) -> None:
    args = launcher.args(name)
    started = launcher.start(args, "--rules-in-launch", "no")
    assert started.returncode == 0, started.stderr
    key = started.stdout.strip()
    assert launcher.run("pending").stdout.startswith(key)

    script = (_TOOLS / "pr-review.workflow.js").read_text("utf-8")
    state = launcher.save("state.json", _LAUNCHES[name] | {"args": args, "script": script})
    done = launcher.run("finish", "--launch", key, "--state", state)
    assert done.returncode == 0, done.stderr
    assert launcher.run("pending").stdout == ""

    version = json.loads((_TOOLS / "version.json").read_text())
    runs, result = launcher.rows("runs"), _LAUNCHES[name]["result"]
    assert [str(run["pr"]) for run in runs] == list(result)
    assert len(launcher.rows("starts")) == len(runs)
    returned = ("findings", "suggestions", "capped", "undecided")
    assert len(launcher.rows("findings")) == sum(
        len(report[part]) for report in result.values() for part in returned
    )
    for run in runs:
        assert run["head"] == launcher.head and run["head_evidence"] == "launch"
        assert run["workflow_id"] == _LAUNCHES[name]["runId"]
        assert (run["change_id"], run["author"]) == (version["change_id"], "aladinor")
        assert run["rules_supplied_per_run"] is False and run["incomplete"] is False
        assert re.fullmatch(r"[0-9a-f]{40}|content:[0-9a-f]{40}", run["workflow_rev"])
    kept = launcher.root / "launches" / "project=rustytree" / key
    assert json.loads((kept / "output.json").read_text())["result"] == result
    assert json.loads((kept / "args.json").read_text()) == args

    again = launcher.run("finish", "--launch", key, "--state", state)
    assert again.returncode == 2 and "is recorded" in again.stderr
    assert len(launcher.rows("runs")) == len(runs)
    corrected = launcher.run("finish", "--launch", key, "--state", state, "--correct")
    assert corrected.returncode == 0, corrected.stderr
    assert len(launcher.rows("runs")) == 2 * len(runs)  # a new file beside the old one


def test_a_failed_launch_leaves_a_row(launcher: Launcher) -> None:
    args = launcher.args("failed", issue="the text")
    key = launcher.start(args).stdout.strip()
    state = launcher.save("state.json", _LAUNCHES["failed"] | {"args": args})
    done = launcher.run("finish", "--launch", key, "--state", state)
    assert done.returncode == 0, done.stderr
    (run,) = launcher.rows("runs")
    assert (run["workflow_id"], run["incomplete"]) == ("wf_1e71abf3-f4f", True)
    assert launcher.rows("findings") == []


@pytest.mark.parametrize("scope", ["Full", "fixes"])
def test_a_launch_that_failed_for_its_scope(launcher: Launcher, scope: str) -> None:
    key = launcher.start(launcher.args("failed", issue="the text")).stdout.strip()
    args = launcher.args("failed", scope=scope)
    state = launcher.save("state.json", _LAUNCHES["failed"] | {"args": args})
    done = launcher.run("finish", "--launch", key, "--state", state)
    assert done.returncode == 0, done.stderr
    (run,) = launcher.rows("runs")
    assert run.get("scope") is None and run["incomplete"] is True
    assert f"scope unknown: the arguments said '{scope}' in round 1" in run["notes"]


def test_a_copy_at_another_commit_is_refused(launcher: Launcher) -> None:
    args = launcher.args("round1")
    _git(launcher.copy, "commit", "-q", "--allow-empty", "-m", "two")
    moved = _git(launcher.copy, "rev-parse", "HEAD")
    _git(launcher.copy, "update-ref", f"refs/remotes/origin/{args['prs'][0]['branch']}", moved)
    refused = launcher.start(args)
    assert refused.returncode == 1 and refused.stdout == ""
    assert "REFUSED, do not launch" in refused.stderr
    (run,) = launcher.rows("runs")
    assert re.fullmatch(r"refused-20261101T000000Z-[0-9a-f]{6}", run["workflow_id"])
    assert run["incomplete"] is True and run["session_killed"] is False
    assert f"is at {moved}, expected {launcher.head}" in run["notes"]
    assert len(launcher.rows("starts")) == 1 and launcher.rows("findings") == []
    assert launcher.run("pending").stdout == ""


@pytest.mark.parametrize(
    ("how", "prefix", "killed"),
    [("--killed", "died", True), ("--failed", "died", False), ("--refused", "refused", False)],
)
def test_a_launch_without_an_id(launcher: Launcher, how: str, prefix: str, killed: bool) -> None:
    key = launcher.start(launcher.args("round1")).stdout.strip()
    done = launcher.run("finish", "--launch", key, how, "out of memory")
    assert done.returncode == 0, done.stderr
    (run,) = launcher.rows("runs")
    assert run["workflow_id"] == f"{prefix}-{key}"
    assert run["incomplete"] is True and run["session_killed"] is killed
    ran = "the launch did not run" if how == "--refused" else "not given to finish"
    columns = "tier, models, tokens_m, important, nits, suggestions, pre_existing"
    assert run["notes"] == f"{how[2:]}: out of memory; {columns} unknown: {ran}"
    assert "tokens_m" not in run or run["tokens_m"] is None


def test_the_figures_given_one_by_one(launcher: Launcher) -> None:
    key = launcher.start(launcher.args("round1")).stdout.strip()
    report = launcher.save("report.json", _LAUNCHES["round1"]["result"]["281"])  # not by PR
    figures = ["--workflow-id", "wf_x", "--tokens", 1500000, "--agents", 10]
    figures += ["--finished-at", "2026-11-01T00:30:00Z"]
    done = launcher.run("finish", "--launch", key, "--result", report, *figures)
    assert done.returncode == 0, done.stderr
    (run,) = launcher.rows("runs")
    assert (run["tokens_m"], run["agents"], run["minutes"]) == (1.5, 10, 30.0)
    assert (run["important"], run["nits"]) == (1, 7)
    assert run["notes"] == "models unknown: not given to finish"


def test_a_result_without_its_figures(launcher: Launcher) -> None:
    key = launcher.start(launcher.args("round1")).stdout.strip()
    report = launcher.save("report.json", _LAUNCHES["round1"]["result"])
    finish = ["finish", "--launch", key, "--result", report]
    for ended in ([], ["--killed", "session gone"]):
        done = launcher.run(*finish, *ended)
        assert done.returncode == 2 and "give --workflow-id" in done.stderr
    # A reason for something else does not stand in for the missing one.
    done = launcher.run(*finish, "--workflow-id", "wf_x", "--note", "a slow machine")
    assert done.returncode == 0, done.stderr
    (run,) = launcher.rows("runs")
    assert run["notes"] == "a slow machine; models, tokens_m unknown: not given to finish"


@pytest.mark.parametrize(
    ("model", "reason"),
    [
        ({"model": "opus"}, "lists no agent of this PR, or one without a full model id"),
        ({}, "lists no agent of this PR, or one without a full model id"),
        (None, "lists no agent"),
    ],
)
def test_a_state_file_without_the_figures(
    launcher: Launcher, model: dict | None, reason: str
) -> None:
    args = launcher.args("round1")
    key = launcher.start(args).stdout.strip()
    listed = [] if model is None else _LAUNCHES["round1"]["workflowProgress"]
    agents = [{k: v for k, v in a.items() if k != "model"} | model for a in listed]
    saved = _LAUNCHES["round1"] | {"args": args, "workflowProgress": agents, "totalTokens": None}
    done = launcher.run("finish", "--launch", key, "--state", launcher.save("state.json", saved))
    assert done.returncode == 0, done.stderr
    (run,) = launcher.rows("runs")
    assert run.get("models") is None and run.get("tokens_m") is None
    assert run["notes"] == (
        f"models unknown: the state file {reason}; tokens_m unknown: not in the state file"
    )


@pytest.mark.parametrize("status", ["killed", "failed"])
def test_a_state_file_of_a_launch_that_stopped(launcher: Launcher, status: str) -> None:
    args = launcher.args("round1")
    key = launcher.start(args).stdout.strip()
    saved = _LAUNCHES["round1"] | {"args": args, "status": status, "result": None}
    done = launcher.run("finish", "--launch", key, "--state", launcher.save("state.json", saved))
    assert done.returncode == 0, done.stderr
    (run,) = launcher.rows("runs")
    assert (run["status"], run["incomplete"], run["tokens_m"]) == (status, True, 1.273177)
    assert "pre_existing unknown: the workflow returned no report" in run["notes"]


def test_other_arguments_than_the_checked_ones(launcher: Launcher) -> None:
    key = launcher.start(launcher.args("round2")).stdout.strip()
    # Launched without `head`, and with another script.
    state = launcher.save("state.json", _LAUNCHES["round2"] | {"script": "old"})
    done = launcher.run("finish", "--launch", key, "--state", state)
    assert done.returncode == 0, done.stderr
    (run,) = launcher.rows("runs")
    assert run["head"] == _LAUNCHES["round2"]["args"]["prs"][0]["gates"]["sha"]
    assert run["head_evidence"] == "shared test run"
    assert "launched with other arguments than the checked ones" in run["notes"]
    assert run["workflow_rev"].startswith("content:") and run.get("change_id") is None


def test_an_alias_or_a_made_up_id_is_refused(launcher: Launcher) -> None:
    for option, value in (("--models", '{"verifier": "opus"}'), ("--workflow-id", "backfill:1-r1")):
        done = launcher.run("finish", "--launch", "x", option, value)
        assert done.returncode == 2 and option in done.stderr


def test_the_state_file_of_another_launch(launcher: Launcher) -> None:
    key = launcher.start(launcher.args("round2")).stdout.strip()
    state = launcher.save("state.json", _LAUNCHES["rejected"])
    done = launcher.run("finish", "--launch", key, "--state", state)
    assert done.returncode == 2 and "about other PRs" in done.stderr
    assert launcher.rows("runs") == []


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"head": "98d3425"}, "40 hex characters"),
        ({"issue": 269}, "text of the issue, not its number"),
        ({"scope": "Full"}, "`scope` must be 'full' or 'fixes'"),
        ({"scope": "fixes"}, "round 1 reviews the whole PR"),
        ({"files": []}, "`files` must list"),
        ({"files": None}, "`files` must list"),
        ({"files": ["src/walk.rs"], "prFiles": ["src/walk.rs", "src/store.rs"]}, "src/store.rs"),
    ],
)
def test_arguments_that_cannot_be_launched(launcher: Launcher, changes: dict, error: str) -> None:
    done = launcher.start(launcher.args("round1", **changes))
    assert done.returncode == 2 and error in done.stderr
    assert not launcher.root.exists()


@pytest.mark.parametrize("key", ["finder", "verifier", "finder_overrides"])
def test_missing_models_stop_the_start(launcher: Launcher, key: str) -> None:
    args = launcher.args("round1")
    del args["models"][key]
    done = launcher.start(args)
    assert done.returncode == 2 and f"`models.{key}` is missing" in done.stderr
    assert not launcher.root.exists()


def test_a_launch_that_turns_out_to_have_finished(launcher: Launcher) -> None:
    args = launcher.args("round1")
    key = launcher.start(args).stdout.strip()
    assert launcher.run("finish", "--launch", key, "--killed", "session gone").returncode == 0
    state = launcher.save("state.json", _LAUNCHES["round1"] | {"args": args})
    done = launcher.run("finish", "--launch", key, "--state", state, "--correct")
    assert done.returncode == 0, done.stderr
    for table in ("starts", "runs"):
        *_, current, void = (
            launcher.rows(table)
            if not launcher.shared
            else sorted(launcher.rows(table), key=lambda row: row["recorded_at"])
        )
        assert current["workflow_id"] == "wf_20bfcdde-315"
        assert (void["workflow_id"], void["pr"]) == (f"died-{key}", 281)
        assert void["source"] == "void: recorded again as wf_20bfcdde-315; by session s1"
    assert launcher.counted() in (None, 1)

    # Again without one finding: only that finding is cancelled.
    result = json.loads(json.dumps(_LAUNCHES["round1"]["result"]))
    gone = result["281"]["capped"].pop()["id"]
    state = launcher.save("state.json", _LAUNCHES["round1"] | {"args": args, "result": result})
    done = launcher.run("finish", "--launch", key, "--state", state, "--correct")
    assert done.returncode == 0, done.stderr
    voids = [r for r in launcher.rows("findings") if r["source"].startswith("void:")]
    assert [row["id"] for row in voids] == [gone]
    assert sum(r["source"].startswith("void:") for r in launcher.rows("runs")) == 1
    assert launcher.counted() in (None, 1)


def test_a_replay(launcher: Launcher) -> None:
    args = launcher.args("round1", base=launcher.head) | {"replay": True}
    assert "goes with" in launcher.start(args).stderr
    kind = ["--run-kind", "replay", "--replay-case", "281-r1"]
    started = launcher.start(args, *kind)
    assert started.returncode == 0, started.stderr
    missing = launcher.start(launcher.args("round1", base="0" * 40) | {"replay": True}, *kind)
    assert missing.returncode == 1 and "is not in the copy" in missing.stderr


def test_nothing_is_uploaded_unless_asked(tmp_path: Path, review_rows) -> None:
    launcher = _stand_in_launcher(tmp_path, review_rows.NEEDED)
    for upload in (False, True):
        key = launcher.start(launcher.args("round1")).stdout.strip()
        more = ["--upload"] if upload else []
        done = launcher.run("finish", "--launch", key, "--failed", "x", *more)
        assert done.returncode == 0, done.stderr
        assert (launcher.code / "sync-ran").exists() is upload


def test_without_the_shared_code(tmp_path: Path) -> None:
    launcher = Launcher(tmp_path, tmp_path / "nowhere", shared=False)
    done = launcher.start(launcher.args("round1"))
    assert done.returncode == 2 and "it is not the shared code" in done.stderr
    assert not launcher.root.exists()


# ---- what the workflow returns ------------------------------------------

# Runs the script as the Workflow tool does, with agents that answer from `replies`.
_RUN_WORKFLOW = """
const { script, args, severity } = JSON.parse(require('fs').readFileSync(0, 'utf8'))
const prompts = {}
const agent = async (prompt, { label }) => {
  prompts[label] = prompt
  if (label.startsWith('find:')) {
    return { findings: label.endsWith(':docs-ops-security') ? [{ severity: severity.raised, title: 't',
      location: 'a:1', claim: 'c', evidence: 'e', fix: 'f' }] : [] }
  }
  const ids = [...prompt.matchAll(/"id": "([^"]+)"/g)].map(m => m[1])
  return { verdicts: ids.map(id => ({ id, real: true, severity: severity.voted, introduced: true,
    in_scope: true, needs_decision: false, note: 'n' })) }
}
const parallel = tasks => Promise.all(tasks.map(t => t()))
const body = script.replace('export const meta', 'const meta')
const run = new (Object.getPrototypeOf(async () => {}).constructor)(
  'args', 'agent', 'parallel', 'phase', 'log', body)
run(args, agent, parallel, () => {}, () => {}).then(
  result => console.log(JSON.stringify({ result, prompts })),
  error => console.log(JSON.stringify({ error: error.message })))
"""


def _workflow(raised: str = "Important", voted: str = "Nit", replay: bool = False, **pr) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    models = json.loads((_TOOLS / "models.json").read_text())
    pr = {"number": 7, "branch": "fix/x", "intent": "i", "files": ["src/url.rs"]} | pr
    given = {
        "script": (_TOOLS / "pr-review.workflow.js").read_text("utf-8"),
        "args": {"guide": "/REVIEW.md", "models": models, "prs": [pr], "replay": replay},
        "severity": {"raised": raised, "voted": voted},
    }
    done = subprocess.run(
        [node, "-e", _RUN_WORKFLOW], input=json.dumps(given), capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_workflow_returns_both_severities_and_the_finder(review_rows) -> None:
    (item,) = _workflow()["result"]["7"]["findings"]
    assert (item["raised_severity"], item["severity"]) == ("Important", "Nit")
    assert item["finder"] == item["area"] == "docs-ops-security"
    assert review_rows.severity_word(item, "raised_severity") == "important"


def test_a_full_review_in_a_later_round() -> None:
    skills = {"find:#7:code-review", "find:#7:simplify"}
    assert skills <= set(_workflow(round=1)["prompts"])
    assert skills.isdisjoint(_workflow(round=2)["prompts"])
    assert skills <= set(_workflow(round=4, scope="full")["prompts"])
    assert "round 1 reviews the whole PR" in _workflow(round=1, scope="fixes")["error"]


def test_a_full_review_needs_the_whole_file_list() -> None:
    both = ["src/walk.rs", "src/store.rs"]
    partial = _workflow(round=4, scope="full", prFiles=both, files=both[:1])
    assert "missing: src/store.rs" in partial["error"]
    full = _workflow(round=4, scope="full", prFiles=both, files=both)
    assert full["result"]["7"]["tier"] == "deep"
    assert {"find:#7:read", "find:#7:security", "find:#7:interop"} <= set(full["prompts"])
    assert "error" not in _workflow(round=4, prFiles=both, files=both[:1])


def test_a_replay_is_kept_away_from_the_pr_page() -> None:
    head, base = "a" * 40, "b" * 40
    prompts = _workflow(replay=True, head=head, base=base)["prompts"]
    assert len(prompts) == 6
    for prompt in prompts.values():
        assert "THIS IS A REPLAY" in prompt and f"git diff {base}...{head}" in prompt
        assert "gh pr" not in prompt and "origin/" not in prompt
    assert f"`medium {base}...{head}`" in prompts["find:#7:code-review"]
    assert "gh pr diff 7" in _workflow()["prompts"]["find:#7:correctness"]
    assert "base must be a commit id" in _workflow(replay=True, head=head)["error"]
