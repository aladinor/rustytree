"""Opt-in logging of rustytree's own Icechunk requests (`RUSTYTREE_LOG`, #119 P6).

rustytree installs its `tracing` subscriber once per process, when the
compiled extension is first loaded, so each case opens a store in a fresh
interpreter (`sys.executable -c ...`) with the variables set or unset and
asserts on its stderr. Every store is local; no test here touches the
network.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

# One of rustytree's own `fmt` lines for the snapshot download, for example
# `2026-11-30T19:33:20.057891Z DEBUG fetch_snapshot{snapshot_id=...}:
# icechunk::asset_manager: Downloading snapshot snapshot_id=...`. The Icechunk
# Python package formats its lines differently (indented, with ANSI colours),
# so this pattern only matches rustytree's subscriber.
SNAPSHOT_LINE = re.compile(
    r"^\S+Z\s+DEBUG .*icechunk::asset_manager: Downloading snapshot", re.MULTILINE
)
# Any line rustytree's subscriber prints starts with an RFC 3339 timestamp
# and a level.
FMT_LINE = re.compile(r"^\d{4}-\d\d-\d\dT\S+Z\s+(TRACE|DEBUG|INFO|WARN|ERROR) ", re.MULTILINE)
PARSE_ERROR = "[rustytree] could not parse"
VARIABLES = ("RUSTYTREE_LOG", "ICECHUNK_LOG")

# argv[1]: "path" (an icechunk repository or vanilla store opened by path),
# "path-no-icechunk-python" (the same, with the Icechunk Python package made
# unimportable so its own subscriber cannot print anything), or "store" (a
# local icechunk repository opened through `session.store`). argv[2]: the
# store path, holding the `tiny_*` fixture layout.
OPEN_SNIPPET = """
import sys

kind, path = sys.argv[1], sys.argv[2]
if kind == "path-no-icechunk-python":
    sys.modules["icechunk"] = None

import numpy as np
import xarray as xr

if kind == "store":
    import icechunk

    repo = icechunk.Repository.open(icechunk.local_filesystem_storage(path))
    source = repo.readonly_session("main").store
else:
    source = path
tree = xr.open_datatree(source, engine="rustytree")
np.testing.assert_array_equal(tree["temp"].values, np.arange(12.0).reshape(4, 3))
print("ok")
"""


def _child_env(**variables: str) -> dict[str, str]:
    """Return this process's environment with only the given log variables.

    Parameters
    ----------
    **variables
        ``RUSTYTREE_LOG`` and/or ``ICECHUNK_LOG`` values for the child; both
        are removed first, so an omitted one is unset.

    Returns
    -------
    dict[str, str]
        The environment for the child process.
    """
    env = {k: v for k, v in os.environ.items() if k not in VARIABLES}
    env.update(variables)
    return env


def _open(kind: str, path: Path, env: dict[str, str], stderr: int | None = None) -> str:
    """Open `path` in a fresh interpreter, check it succeeded, return stderr.

    Parameters
    ----------
    kind
        ``"path"``, ``"path-no-icechunk-python"`` or ``"store"``; see
        `OPEN_SNIPPET`.
    path
        The store to open.
    env
        The child's environment.
    stderr
        A file descriptor for the child's stderr; ``None`` captures it.

    Returns
    -------
    str
        The child's stderr (empty when `stderr` is given).
    """
    result = subprocess.run(
        [sys.executable, "-c", OPEN_SNIPPET, kind, str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE if stderr is None else stderr,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok", result.stdout
    return result.stderr or ""


@pytest.mark.parametrize("kind", ["path", "store"])
def test_rustytree_log_prints_icechunk_fetches(kind: str, tiny_icechunk_repo: Path) -> None:
    stderr = _open(kind, tiny_icechunk_repo, _child_env(RUSTYTREE_LOG="icechunk=debug"))
    assert SNAPSHOT_LINE.search(stderr), stderr
    assert PARSE_ERROR not in stderr


def test_icechunk_log_alone_enables_rustytree_logging(tiny_icechunk_repo: Path) -> None:
    # The Icechunk Python package is made unimportable, so every line here
    # comes from rustytree's own subscriber.
    stderr = _open(
        "path-no-icechunk-python",
        tiny_icechunk_repo,
        _child_env(ICECHUNK_LOG="icechunk=debug"),
    )
    assert SNAPSHOT_LINE.search(stderr), stderr


@pytest.mark.parametrize("kind", ["path", "store"])
@pytest.mark.parametrize("variables", [{}, {"RUSTYTREE_LOG": ""}], ids=["unset", "empty"])
def test_unset_or_empty_prints_nothing(
    kind: str, variables: dict[str, str], tiny_icechunk_repo: Path
) -> None:
    stderr = _open(kind, tiny_icechunk_repo, _child_env(**variables))
    assert not FMT_LINE.search(stderr), stderr
    assert "[rustytree]" not in stderr


@pytest.mark.parametrize(
    ("value", "prints_fetches"),
    [
        ("icechunk=info", False),
        ("trace", True),
        ("icechunk=trace", True),
        ("debug,icechunk=trace,rustls=info,h2=info,hyper=info", True),
    ],
)
def test_icechunk_documented_forms(
    value: str, prints_fetches: bool, tiny_icechunk_repo: Path
) -> None:
    stderr = _open("path", tiny_icechunk_repo, _child_env(RUSTYTREE_LOG=value))
    assert PARSE_ERROR not in stderr
    assert bool(SNAPSHOT_LINE.search(stderr)) is prints_fetches, stderr


@pytest.mark.parametrize("variable", VARIABLES)
def test_invalid_value_prints_one_line_and_open_succeeds(
    variable: str, tiny_icechunk_repo: Path
) -> None:
    stderr = _open(
        "path-no-icechunk-python",
        tiny_icechunk_repo,
        _child_env(**{variable: "icechunk=loud"}),
    )
    lines = [line for line in stderr.splitlines() if line.startswith(PARSE_ERROR)]
    assert len(lines) == 1, stderr
    assert lines[0].startswith(f"{PARSE_ERROR} {variable} ("), lines[0]
    assert lines[0].endswith("); logging stays off"), lines[0]
    assert not FMT_LINE.search(stderr), stderr


def test_vanilla_store_opens_with_logging_on(tiny_zarr_store: Path) -> None:
    stderr = _open("path", tiny_zarr_store, _child_env(RUSTYTREE_LOG="icechunk=debug"))
    assert PARSE_ERROR not in stderr


@pytest.mark.parametrize("value", ["icechunk=debug", "icechunk=loud"])
def test_broken_stderr_does_not_fail_open(value: str, tiny_icechunk_repo: Path) -> None:
    # Point the child's stderr at a pipe whose read end is closed, so every
    # write to it fails with EPIPE (Python ignores SIGPIPE). Neither the log
    # lines nor the parse-error line may fail the open.
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    try:
        _open("path", tiny_icechunk_repo, _child_env(RUSTYTREE_LOG=value), stderr=write_fd)
    finally:
        os.close(write_fd)
