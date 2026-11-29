"""Opt-in open-path timing spans (`RUSTYTREE_TIMING`, issue #104).

The Rust side reads `RUSTYTREE_TIMING` once per process and caches it, so
each case opens the store in a fresh interpreter (`sys.executable -c ...`)
with the variable set or unset, and asserts on the span lines in its stderr.
No test here touches the network.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

PREFIX = "[rustytree timing] "
ICECHUNK_SPANS = ["session build", "walk (metadata)", "eager phase", "marshal"]
VANILLA_SPANS = ["walk (metadata)", "eager phase", "marshal"]

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = REPO_ROOT / "benchmarks" / "open_store.py"

# argv[1] is "icechunk" (open a local repo through `session.store`, the
# `bytes` input) or "vanilla" (open a vanilla Zarr v3 store by path).
OPEN_SNIPPET = """
import sys
import xarray as xr

kind, path = sys.argv[1], sys.argv[2]
if kind == "icechunk":
    import icechunk

    repo = icechunk.Repository.open(icechunk.local_filesystem_storage(path))
    source = repo.readonly_session("main").store
else:
    source = path
tree = xr.open_datatree(source, engine="rustytree")
assert "/" in tree.groups
"""


def _open_in_subprocess(kind: str, path: Path, *, timing: bool) -> str:
    """Open `path` in a fresh interpreter and return its stderr.

    Parameters
    ----------
    kind
        ``"icechunk"`` or ``"vanilla"``; see `OPEN_SNIPPET`.
    path
        The store to open.
    timing
        Whether to set ``RUSTYTREE_TIMING=1`` in the child's environment.

    Returns
    -------
    str
        The child's stderr.
    """
    env = {k: v for k, v in os.environ.items() if k != "RUSTYTREE_TIMING"}
    if timing:
        env["RUSTYTREE_TIMING"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", OPEN_SNIPPET, kind, str(path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stderr


def _span_labels(stderr: str) -> list[str]:
    """Return the labels of the timing lines in `stderr`, in order.

    Parameters
    ----------
    stderr
        Captured stderr of one open.

    Returns
    -------
    list[str]
        One label per ``[rustytree timing] <label>: <seconds>s`` line.
    """
    labels = []
    for line in stderr.splitlines():
        if line.startswith(PREFIX):
            label, _, seconds = line[len(PREFIX) :].rpartition(": ")
            assert seconds.endswith("s"), line
            float(seconds[:-1])  # the time parses as a number
            labels.append(label)
    return labels


@pytest.mark.parametrize(
    ("kind", "fixture", "expected"),
    [
        ("icechunk", "tiny_icechunk_repo", ICECHUNK_SPANS),
        ("vanilla", "tiny_zarr_store", VANILLA_SPANS),
    ],
)
def test_timing_prints_each_span_once(
    kind: str, fixture: str, expected: list[str], request: pytest.FixtureRequest
) -> None:
    path = request.getfixturevalue(fixture)
    labels = _span_labels(_open_in_subprocess(kind, path, timing=True))
    assert labels == expected


@pytest.mark.parametrize(
    ("kind", "fixture"),
    [("icechunk", "tiny_icechunk_repo"), ("vanilla", "tiny_zarr_store")],
)
def test_timing_unset_prints_nothing(
    kind: str, fixture: str, request: pytest.FixtureRequest
) -> None:
    path = request.getfixturevalue(fixture)
    stderr = _open_in_subprocess(kind, path, timing=False)
    assert "[rustytree timing]" not in stderr


def test_benchmark_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, str(BENCHMARK), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for option in ("--bucket", "--prefix", "--region", "--anonymous", "--endpoint-url"):
        assert option in result.stdout
    for option in ("--branch", "--repeats", "--mode", "no-indexes"):
        assert option in result.stdout
