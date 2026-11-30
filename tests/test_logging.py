"""Opt-in logging of rustytree's own Icechunk requests (`RUSTYTREE_LOG`, #119 P6).

rustytree installs its `tracing` subscriber once per process, when the
compiled extension is first loaded, so each case opens a store in a fresh
interpreter (`sys.executable -c ...`) with the variables set or unset and
asserts on its stderr. Every store is local: the S3 cases serve a local
repository through a small S3 stand-in bound to 127.0.0.1, so no test here
touches the network.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import icechunk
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


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("icechunk=loud", "error parsing level filter"),
        ("icechunk[fetch_snapshot]=debug", "span and field directives are not supported"),
        ("icechunk[{snapshot_id}]=debug", "span and field directives are not supported"),
    ],
)
@pytest.mark.parametrize("variable", VARIABLES)
def test_invalid_value_prints_one_line_and_open_succeeds(
    variable: str, value: str, reason: str, tiny_icechunk_repo: Path
) -> None:
    stderr = _open(
        "path-no-icechunk-python",
        tiny_icechunk_repo,
        _child_env(**{variable: value}),
    )
    lines = [line for line in stderr.splitlines() if line.startswith(PARSE_ERROR)]
    assert len(lines) == 1, stderr
    assert lines[0].startswith(f"{PARSE_ERROR} {variable} ({reason}"), lines[0]
    assert lines[0].endswith("); logging stays off"), lines[0]
    assert not FMT_LINE.search(stderr), stderr


@pytest.mark.parametrize(
    ("value", "prints_fetches"),
    [("icechunk=debug,", True), (",,icechunk=debug", True), (" , ", False)],
)
def test_empty_entries_are_skipped(
    value: str, prints_fetches: bool, tiny_icechunk_repo: Path
) -> None:
    stderr = _open("path", tiny_icechunk_repo, _child_env(RUSTYTREE_LOG=value))
    assert "[rustytree]" not in stderr
    assert bool(SNAPSHOT_LINE.search(stderr)) is prints_fetches, stderr
    if not prints_fetches:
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


# ---- credentials over S3 (owner rule 6) -------------------------------------
#
# A request to S3 is signed, and at TRACE some AWS crates print the signed
# request. These cases serve `tiny_icechunk_repo` through a read-only S3
# stand-in on 127.0.0.1 and open it with marker credentials, then check that
# no marker reaches rustytree's stderr. The parent opens the repository with
# the Icechunk Python package and hands the session bytes to the child, where
# that package is made unimportable, so every line checked is rustytree's.

SESSION_TOKEN = "SESSIONTOKENMARKER7f3a"
SECRET_KEY = "SECRETKEYMARKER7f3a"
ACCESS_KEY_ID = "AKIDMARKER7f3a"

# argv[1]: a file holding `PySession.as_bytes()` of the S3-backed session.
S3_SNIPPET = """
import sys

sys.modules["icechunk"] = None

import numpy as np
import xarray as xr

with open(sys.argv[1], "rb") as f:
    source = f.read()
tree = xr.open_datatree(source, engine="rustytree")
np.testing.assert_array_equal(tree["temp"].values, np.arange(12.0).reshape(4, 3))
print("ok")
"""


class _S3StandIn(BaseHTTPRequestHandler):
    """Read-only, path-style S3 `GetObject` / `HeadObject` over a directory.

    Serves ``<root>/<key>`` as object ``<key>`` of bucket ``bkt``; enough for
    Icechunk to open a repository and read its chunks. Credentials are not
    checked.
    """

    root: Path
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: object) -> None:
        """Keep the test output quiet."""

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        bucket, _, key = self.path.split("?", 1)[0].lstrip("/").partition("/")
        path = self.root / key
        if bucket != "bkt" or not key or not path.is_file():
            self._send(404, b"<Error><Code>NoSuchKey</Code></Error>", {})
            return
        data = path.read_bytes()
        headers = {"ETag": f'"{hashlib.md5(data).hexdigest()}"'}
        status = 200
        byte_range = self.headers.get("Range", "")
        if byte_range.startswith("bytes="):
            first, _, last = byte_range[len("bytes=") :].partition("-")
            start = int(first) if first else max(len(data) - int(last), 0)
            end = min(int(last), len(data) - 1) if first and last else len(data) - 1
            headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
            data, status = data[start : end + 1], 206
        self._send(status, data, headers)

    def _send(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


@pytest.fixture
def s3_session_bytes(tiny_icechunk_repo: Path) -> Iterator[Path]:
    """Serve `tiny_icechunk_repo` over a localhost S3 stand-in.

    Yields a file holding the session bytes of a read-only session opened
    through it with marker credentials (a session token, a secret key and an
    access key id).
    """
    handler = type("Handler", (_S3StandIn,), {"root": tiny_icechunk_repo.parent})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        storage = icechunk.s3_storage(
            bucket="bkt",
            prefix=tiny_icechunk_repo.name,
            region="us-east-1",
            endpoint_url=f"http://127.0.0.1:{server.server_address[1]}",
            allow_http=True,
            force_path_style=True,
            access_key_id=ACCESS_KEY_ID,
            secret_access_key=SECRET_KEY,
            session_token=SESSION_TOKEN,
        )
        session = icechunk.Repository.open(storage).readonly_session("main")
        path = tiny_icechunk_repo.parent / "session.bin"
        path.write_bytes(session._session.as_bytes())
        yield path
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _open_s3(session_bytes: Path, env: dict[str, str]) -> str:
    """Open the S3-backed session in a fresh interpreter; return its stderr.

    Parameters
    ----------
    session_bytes
        The file written by the `s3_session_bytes` fixture.
    env
        The child's environment.

    Returns
    -------
    str
        The child's stderr.
    """
    result = subprocess.run(
        [sys.executable, "-c", S3_SNIPPET, str(session_bytes)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok", result.stdout
    return result.stderr


@pytest.mark.parametrize(
    "variables",
    [
        {"RUSTYTREE_LOG": "trace"},
        {"RUSTYTREE_LOG": "debug"},
        {"RUSTYTREE_LOG": "icechunk=trace"},
        {"ICECHUNK_LOG": "trace"},
    ],
    ids=["trace", "debug", "icechunk=trace", "ICECHUNK_LOG=trace"],
)
def test_s3_credentials_never_printed(variables: dict[str, str], s3_session_bytes: Path) -> None:
    stderr = _open_s3(s3_session_bytes, _child_env(**variables))
    # Logging is on and the repository was read over S3 ...
    assert SNAPSHOT_LINE.search(stderr) or "Downloading snapshot" in stderr, stderr
    # ... and neither secret is printed.
    assert SESSION_TOKEN not in stderr
    assert SECRET_KEY not in stderr


def test_s3_naming_the_signing_crate_prints_the_canonical_request(
    s3_session_bytes: Path,
) -> None:
    # Documented behaviour: the cap on `aws_sigv4` is lifted when the value
    # names it, and its TRACE events then print the canonical request, session
    # token included. This also shows the stand-in really exercises signing.
    stderr = _open_s3(s3_session_bytes, _child_env(RUSTYTREE_LOG="aws_sigv4=trace"))
    assert f"x-amz-security-token:{SESSION_TOKEN}" in stderr, stderr
    assert SECRET_KEY not in stderr
