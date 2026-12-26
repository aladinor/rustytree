"""Turn one launch of the PR review into rows of the shared review records.

The tables, columns and words are those of the review-metrics spec in the
AtmoScale Handbook (`05-engineering/review-workflow-metrics/`, FORMAT.md). This
module only maps: it reads no file and writes none, and what the launch does not
say stays `None`. `launch.py` hands the rows to the Handbook's own writer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

SEVERITIES = {"Important": "important", "Nit": "nit", "Pre-existing": "pre_existing"}
# The lists of a report whose items are findings. `rejected` is only counted.
RETURNED = ("findings", "suggestions", "capped", "undecided")
# This finder only raises suggestions (`nitOnly` in pr-review.workflow.js).
SUGGESTS = "simplify"

# Columns that only rustytree has, with their types. The Handbook's
# code/backfill_rustytree.py holds the same list, and a test compares the two; that
# script is for the old records only, so it is not imported.
EXTRA = {
    "starts": {},
    "runs": {
        "status": "VARCHAR",
        "round_as_launched": "INTEGER",
        "capped": "INTEGER",
        "unsafe_files_changed": "INTEGER",
        "owner_gated_paths": "BOOLEAN",  # NULL: REVIEW.md lists them in prose
        "checks_shared": "BOOLEAN",
        "model_profile": "VARCHAR",
        "off_rule": "BOOLEAN",
        "script_blob": "VARCHAR",
        "guide_blob": "VARCHAR",
    },
    "findings": {
        "location": "VARCHAR",
        "votes": "VARCHAR",
        "introduced": "BOOLEAN",
        "in_scope": "BOOLEAN",
        "needs_decision": "BOOLEAN",
        "planned_disposition": "VARCHAR",
    },
}
# Columns of `runs` that may be empty only if `notes` gives the reason: RUN_NEEDS of
# the Handbook's write_records.py. A test compares the two; importing it needs pyarrow.
SEVERITY_COUNTS = ("important", "nits", "suggestions", "pre_existing")
NEEDED = (
    *("date", "round", "scope", "tier", "head", "change_id", "workflow_rev"),
    *("models", "tokens_m", *SEVERITY_COUNTS, "incomplete"),
)


@dataclass
class Ending:
    """How a launch ended, and what the Workflow tool reported about it."""

    status: str  # completed, failed, killed or refused
    why: str | None = None  # for a launch that did not complete
    workflow_id: str | None = None
    result: dict | None = None  # what the workflow returned: PR number to report
    started_at: datetime | None = None
    finished_at: datetime | None = None  # end of the last agent
    tokens: int | None = None
    agents: int | None = None
    models: dict[str, str] | None = None  # role to full model id
    progress: list[dict] | None = None  # the agents, when the state file is there


def utc(milliseconds: int) -> datetime:
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=milliseconds)


def ending_of_state(state: dict) -> Ending:
    """The ending that the tool's own state file (`wf_<id>.json`) describes."""
    status = state["status"]
    if status == "running":
        raise ValueError(f"{state['runId']} is still running")
    agents = [a for a in state["workflowProgress"] if a["type"] == "workflow_agent"]
    begun = [a for a in agents if a.get("startedAt") is not None]
    # An agent without a duration did not end, so the end of the last one is unknown.
    known = begun and all(a.get("durationMs") is not None for a in begun)
    why = (state.get("error") or f"status {status}").splitlines()[0]
    return Ending(
        status=status if status in ("completed", "killed") else "failed",
        why=None if status == "completed" else why,
        workflow_id=state["runId"],
        result=state.get("result"),
        started_at=utc(state["startTime"]),
        finished_at=utc(max(a["startedAt"] + a["durationMs"] for a in begun)) if known else None,
        tokens=state.get("totalTokens"),
        agents=state.get("agentCount"),
        progress=agents,
    )


def is_full_id(model: str) -> bool:
    """False for an alias such as `opus`, which says nothing about the version."""
    name = re.sub(r"\[.*\]", "", model)  # `[1m]` is an option
    return bool(re.fullmatch(r"claude-\S*\d\S*", name)) and not name.endswith("latest")


def models_used(ending: Ending, pr: int) -> dict[str, str]:
    """Each role and the full id of the model that ran it, for one PR of the launch.
    Empty if it is not known for all of them."""
    if ending.models is not None:
        return ending.models
    roles: dict[str, set[str]] = {}
    for agent in ending.progress or []:
        label = agent.get("label") or ""
        if label.startswith(f"find:#{pr}:"):
            role = "finder:" + label.split(":", 2)[2]
        elif label.startswith("verify:"):
            role = "verifier"
        else:
            continue
        if not is_full_id(agent.get("model") or ""):
            return {}
        roles.setdefault(role, set()).add(agent["model"])
    return {role: "+".join(sorted(models)) for role, models in roles.items()}


def model_profile(models: dict, used: dict[str, str], rule: dict) -> str | None:
    """Which profile of tools/review/models.json (`rule`) the launch arguments name.
    If the roles that ran are known, an override counts only for those. None if the
    arguments do not say, as in a launch that failed because of that."""
    given = models.get("finder_overrides")
    if not (models.get("finder") and models.get("verifier") and isinstance(given, dict)):
        return None
    ran = {role.removeprefix("finder:") for role in used} - {"verifier"}

    def named(profile: dict) -> tuple:
        overrides = profile.get("finder_overrides") or {}
        kept = {a: m for a, m in overrides.items() if not ran or a in ran}
        return profile.get("finder"), kept, profile.get("verifier")

    for name, profile in (("default", rule), ("light", rule["profiles"]["light"])):
        if named(models) == named(profile):
            return name
    everywhere = {
        models.get("finder"),
        models.get("verifier"),
        *given.values(),
    }
    return "all-fable" if everywhere == {"fable"} else "other"


def is_off_rule(profile: str, tier: str | None) -> bool | None:
    """REVIEW.md, "Choosing models": `default` anywhere, `light` on quick only."""
    if profile == "light":
        return tier != "quick" if tier else None
    return profile != "default"


def unsafe_changed(pr_args: dict) -> int | None:
    """How many changed Rust files hold `unsafe`, by the workflow's own rule."""
    if pr_args.get("unsafeFiles") is None or pr_args.get("files") is None:
        return None
    names = {re.sub(r"^origin/[^:]+:", "", name) for name in pr_args["unsafeFiles"]}
    return len({name for name in names if name.endswith(".rs")} & set(pr_args["files"]))


def scope_of(pr_args: dict) -> str | None:
    """The same rule as `scope` in pr-review.workflow.js. None for a scope that cannot
    be launched, so that the failed launch can be recorded."""
    allowed = ("full",) if (pr_args.get("round") or 1) == 1 else ("fixes", "full")
    scope = pr_args.get("scope")
    return allowed[0] if scope is None else scope if scope in allowed else None


def head_of(pr_args: dict) -> tuple[str | None, str | None]:
    """The commit the reviewers were given, and the record that says so."""
    gate = (pr_args.get("gates") or {}).get("sha") or ""
    if pr_args.get("head"):
        return pr_args["head"], "launch"
    if re.fullmatch(r"[0-9a-f]{40}", gate):
        return gate, "shared test run"
    return None, None


def severity_word(item: dict, key: str) -> str | None:
    if item.get(key) is None:
        return None
    if item[key] not in SEVERITIES:
        raise ValueError(f"{item['id']}: {key} {item[key]!r} is none of {list(SEVERITIES)}")
    # As in the backfilled records: all that this finder raises is a suggestion.
    return "suggestion" if finder_of(item) == SUGGESTS else SEVERITIES[item[key]]


def finder_of(item: dict) -> str:
    return item.get("finder") or item["area"]  # only `area` before #286


def reports(result: dict | None, prs: list[dict]) -> dict[int, dict]:
    """PR number to report. A launch of one PR may give the report alone."""
    if result is None:
        return {}
    if len(prs) == 1 and "findings" in result:
        result = {str(prs[0]["number"]): result}
    numbers = {str(pr["number"]) for pr in prs}
    if set(result) - numbers:
        raise ValueError(f"the result is about PRs {sorted(result)}, not {sorted(numbers)}")
    for number, report in result.items():
        missing = {*RETURNED, "rejected", "tier", "incomplete"} - set(report)
        if missing:
            raise ValueError(f"PR #{number}: the result has no {sorted(missing)}")
    return {int(number): report for number, report in result.items()}


def counts(report: dict) -> dict:
    """The counts as the workflow returned them, capped items included."""
    graded = [item["severity"] for item in report["findings"] + report["capped"]]
    return {
        "tier": report["tier"],
        "important": graded.count("Important"),
        "nits": graded.count("Nit"),
        "pre_existing": graded.count("Pre-existing"),
        "suggestions": len(report["suggestions"]),
        "rejected_by_verifiers": len(report["rejected"]),
        "undecided": len(report["undecided"]),
        "capped": len(report["capped"]),
    }


def finding_rows(report: dict, run: dict) -> Iterator[dict]:
    """Every item the workflow returned, without those its verifiers rejected."""
    for name in RETURNED:
        for item in report[name]:
            if item["pr"] != run["pr"]:
                raise ValueError(f"{item['id']} is listed under PR #{run['pr']}")
            yield {
                "pr": run["pr"],
                "round": run["round"],
                "workflow_id": run["workflow_id"],
                "id": item["id"],
                # No verdict, so no severity after verification.
                "severity": None if name == "undecided" else severity_word(item, "severity"),
                "raised_severity": severity_word(item, "raised_severity"),
                "finder": finder_of(item),
                "finder_kind": "agent",
                "capped": name == "capped",
                "title": item["title"],
                "source": run["source"],
                "location": item.get("location"),
                "votes": item.get("votes"),
                "introduced": item.get("introduced"),
                "in_scope": item.get("in_scope"),
                "needs_decision": item.get("needs_decision"),
                "planned_disposition": item.get("disposition"),
            }


def why_empty(run: dict, pr_args: dict, ending: Ending, report: dict | None) -> list[str]:
    """The reason for each column of NEEDED that is empty in `run`, for `notes`."""
    if ending.status == "refused":
        figures = models = returned = "the launch did not run"
    elif ending.progress is None:
        figures = models = returned = "not given to finish"
    else:
        figures = "not in the state file"
        models = "the state file lists no agent"
        if ending.progress:
            models += " of this PR, or one without a full model id"
    if report:
        returned = "not in the report"
    elif ending.status != "refused" and (ending.progress is not None or ending.result is not None):
        returned = "the workflow returned no report for this PR"
    reasons = {
        "scope": f"the arguments said {pr_args.get('scope')!r} in round {run['round']}",
        "head": "the arguments did not give the full commit id",
        "change_id": "the script that ran is not that of launch.py",
        "models": models,
        "tokens_m": figures,
        **dict.fromkeys(("tier", *SEVERITY_COUNTS), returned),
    }
    columns: dict[str, list[str]] = {}
    for column in NEEDED:
        if run.get(column) is None:
            columns.setdefault(reasons.get(column, "not recorded"), []).append(column)
    return [f"{', '.join(names)} unknown: {reason}" for reason, names in columns.items()]


def launch_rows(marker: dict, args: dict, ending: Ending, rule: dict) -> dict[str, list[dict]]:
    """The rows of `starts`, `runs` and `findings` for one launch.

    `marker` is what `launch.py start` saved, `args` the launch arguments, and
    `rule` the content of tools/review/models.json.
    """
    prs = args["prs"]
    found = reports(ending.result, prs)
    started = ending.started_at or datetime.fromisoformat(marker["started_at"])
    if ending.finished_at and ending.finished_at < started:
        raise ValueError(f"finished at {ending.finished_at}, before the start at {started}")
    refused = "refused" if ending.status == "refused" else "died"
    workflow_id = ending.workflow_id or f"{refused}-{marker['launch']}"
    cost = {
        "tokens_m": None if ending.tokens is None else ending.tokens / 1e6,
        "agents": ending.agents,
        "minutes": (ending.finished_at - started).total_seconds() / 60
        if ending.finished_at
        else None,
    }
    tables: dict[str, list[dict]] = {"starts": [], "runs": [], "findings": []}
    for pr in prs:
        report = found.get(pr["number"])
        head, evidence = head_of(pr)
        tier = report["tier"] if report else None
        notes = [f"{ending.status}: {ending.why}"] if ending.why else []
        if report and report["incomplete"]:
            notes.append(f"missing: {', '.join(report['incomplete'])}")
        if len(prs) > 1:
            others = ", ".join(f"#{p['number']}" for p in prs if p is not pr)
            spent = ", ".join(f"{k} {'unknown' if v is None else v}" for k, v in cost.items())
            notes.append(f"launched together with {others}; whole launch: {spent}")
        notes += marker["notes"]
        used = models_used(ending, pr["number"])
        launched = ending.status != "refused"
        profile = model_profile(args.get("models") or {}, used, rule) if launched else None
        off_rule = is_off_rule(profile, tier) if profile else None
        if off_rule:
            notes.append(f"off-rule: {profile} models")
        common = {
            "pr": pr["number"],
            "round": pr.get("round") or 1,
            "head": head,
            "workflow_id": workflow_id,
            "source": f"session {marker['session']}, {workflow_id}",
            "started_at": started,
        }
        tables["starts"].append(common)
        run = {
            **common,
            "date": started.date(),
            "scope": scope_of(pr),
            "author": pr.get("author"),
            "head_evidence": evidence,
            "change_id": marker["change_id"],
            "workflow_rev": marker["workflow_rev"],
            "models": json.dumps(used, sort_keys=True) if used else None,
            **(cost if len(prs) == 1 else {}),
            **(counts(report) if report else {}),
            # An early end is incomplete whatever the tool saved of its result.
            "incomplete": ending.status != "completed"
            or report is None
            or bool(report["incomplete"]),
            "session_killed": ending.status == "killed",
            "rules_supplied_per_run": marker["rules_supplied"],
            "coverage_checked": "not_applicable",  # the project has no coverage job
            "run_kind": marker["run_kind"],
            "reviewer_kind": "agents",
            "replay_case": marker["replay_case"],
            "shared_launch": len(prs) > 1,
            "finished_at": ending.finished_at,
            "status": ending.status,
            "round_as_launched": common["round"],
            "unsafe_files_changed": unsafe_changed(pr),
            "checks_shared": pr.get("gates") is not None,
            "model_profile": profile,
            "off_rule": off_rule,
            "script_blob": marker["script_blob"],
            "guide_blob": marker["guide_blob"],
        }
        # With the cost of a shared launch, which is in `notes` and not in the row.
        notes += why_empty(run | cost, pr, ending, report)
        # Readers look for these two words at the start of `notes`.
        notes.sort(key=lambda note: not note.startswith(("narrowed:", "off-rule:")))
        run["notes"] = "; ".join(notes) or None
        tables["runs"].append(run)
        if report:
            tables["findings"] += finding_rows(report, run)
    return tables


# The key of each table (FORMAT.md).
KEYS = {
    "starts": ("workflow_id", "pr"),
    "runs": ("workflow_id", "pr"),
    "findings": ("workflow_id", "id"),
}


def keys_of(tables: dict[str, list[dict]]) -> dict[str, list[dict]]:
    return {t: [{c: row[c] for c in KEYS[t]} for row in rows] for t, rows in tables.items()}


def void_rows(
    old: dict[str, list[dict]], new: dict[str, list[dict]], source: str
) -> dict[str, list[dict]]:
    """Rows that cancel the keys of an earlier record that the new one lacks.
    `old` and `new` are what `keys_of` gives."""
    return {
        table: [key | {"source": source} for key in keys if key not in new[table]]
        for table, keys in old.items()
    }
