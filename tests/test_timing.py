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
BENCHMARK_OPTIONS = (
    "--bucket",
    "--prefix",
    "--region",
    "--anonymous",
    "--endpoint-url",
    "--branch",
    "--repeats",
    "--mode",
    "no-indexes",
)
ICECHUNK_SPANS = ["session build", "walk (metadata)", "eager phase", "marshal"]
VANILLA_SPANS = ["walk (metadata)", "eager phase", "marshal"]

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = REPO_ROOT / "benchmarks" / "open_store.py"

# argv[1] is "icechunk" (open a local repo through `session.store`, the
# `bytes` input) or "vanilla" (open a vanilla Zarr v3 store by path).
OPEN_SNIPPET = """
import sys

import numpy as np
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
np.testing.assert_array_equal(tree["temp"].values, np.arange(12.0).reshape(4, 3))
print("ok")
"""

# The variable is unset when the child starts; it is set after the first
# open, so the cached flag must keep the second open silent.
READ_ONCE_SNIPPET = """
import os
import sys
import xarray as xr

xr.open_datatree(sys.argv[1], engine="rustytree")
os.environ["RUSTYTREE_TIMING"] = "1"
xr.open_datatree(sys.argv[1], engine="rustytree")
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
    result = subprocess.run(
        [sys.executable, "-c", OPEN_SNIPPET, kind, str(path)],
        capture_output=True,
        text=True,
        env=_child_env(timing=timing),
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok", result.stdout
    return result.stderr


def _child_env(*, timing: bool) -> dict[str, str]:
    """Return this process's environment with ``RUSTYTREE_TIMING`` set or removed.

    Parameters
    ----------
    timing
        Whether the child gets ``RUSTYTREE_TIMING=1``.

    Returns
    -------
    dict[str, str]
        The environment for the child process.
    """
    env = {k: v for k, v in os.environ.items() if k != "RUSTYTREE_TIMING"}
    if timing:
        env["RUSTYTREE_TIMING"] = "1"
    return env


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
    assert PREFIX.strip() not in stderr


def test_timing_variable_is_read_once(tiny_zarr_store: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", READ_ONCE_SNIPPET, str(tiny_zarr_store)],
        capture_output=True,
        text=True,
        env=_child_env(timing=False),
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert PREFIX.strip() not in result.stderr


def test_timing_broken_stderr_does_not_fail_open(tiny_icechunk_repo: Path) -> None:
    # Point the child's stderr at a pipe whose read end is closed, so every
    # write to it fails with EPIPE (Python ignores SIGPIPE). The open must
    # still succeed and return the right data, reported on stdout.
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        result = subprocess.run(
            [sys.executable, "-c", OPEN_SNIPPET, "icechunk", str(tiny_icechunk_repo)],
            stdout=subprocess.PIPE,
            stderr=write_fd,
            text=True,
            env=_child_env(timing=True),
            timeout=120,
            check=False,
        )
    finally:
        os.close(write_fd)
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip() == "ok", result.stdout


def test_benchmark_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, str(BENCHMARK), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    for option in BENCHMARK_OPTIONS:
        assert option in result.stdout
