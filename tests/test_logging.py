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
        ("icechunk=loud", "`loud` is not a level"),
        ("debgu", "`debgu` is not a level"),
        ("=trace", "an entry has an empty target"),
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


@pytest.mark.parametrize(
    "value",
    ["de\nbug", "icechunk=de\x07bug", "x" * 5000, "icechunk=debug," + "y" * 5000 + "-=info"],
    ids=["newline", "control-character", "long-word", "long-target"],
)
def test_error_line_stays_one_short_line(value: str, tiny_icechunk_repo: Path) -> None:
    stderr = _open("path-no-icechunk-python", tiny_icechunk_repo, _child_env(RUSTYTREE_LOG=value))
    lines = stderr.splitlines()
    assert len(lines) == 1, stderr
    assert lines[0].startswith(f"{PARSE_ERROR} RUSTYTREE_LOG ("), lines[0]
    assert lines[0].endswith("); logging stays off"), lines[0]
    assert len(lines[0]) < 250, len(lines[0])
    assert "\x07" not in lines[0]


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
# A bare level applies only to rustytree's allowlist (`icechunk*` and
# `rustytree`); every other crate is logged only when the value names it.
# These cases serve `tiny_icechunk_repo` through a read-only S3 stand-in on
# 127.0.0.1 with marker secrets in every place a dependency crate has been
# seen to print one, and check that no marker, and no line from a crate
# outside the allowlist, reaches rustytree's stderr. The parent opens the
# repository with the Icechunk Python package and hands the session bytes to
# the child, where that package is made unimportable, so every line checked
# is rustytree's.

SESSION_TOKEN = "SESSIONTOKENMARKER7f3a"
SECRET_KEY = "SECRETKEYMARKER7f3a"
ACCESS_KEY_ID = "AKIDMARKER7f3a"
# Values of custom headers passed with `headers=` and `read_headers=`;
# icechunk_s3's `mk_client` span records them (review round 2).
HEADER_VALUE = "Bearer HEADERMARKER7f3a"
READ_HEADER_VALUE = "Bearer READHEADERMARKER7f3a"
# An ECS/EKS container authorization token, read from a file that ends in a
# newline, which makes it an invalid header value. aws-config 1.8.16 logged
# the token itself in that WARN line; aws-config 1.13, which the pinned
# icechunk links, logs only its length.
CONTAINER_TOKEN = "CONTAINERTOKENMARKER7f3a"
# The parent's throwaway key in the `from_env` fixture; the Icechunk Python
# package in the test process may still be preloading with it while a child
# runs, so its requests are told apart by this key.
PARENT_ACCESS_KEY_ID = "AKIDPARENT"
SECRET_MARKERS = (SESSION_TOKEN, SECRET_KEY, "HEADERMARKER7f3a", CONTAINER_TOKEN)

BARE_LEVEL_CASES = [
    {"RUSTYTREE_LOG": "warn"},
    {"RUSTYTREE_LOG": "info"},
    {"RUSTYTREE_LOG": "debug"},
    {"RUSTYTREE_LOG": "trace"},
    {"RUSTYTREE_LOG": "icechunk=trace"},
    {"ICECHUNK_LOG": "trace"},
]
# Valid values that name no real crate: a target matches only itself and
# its `::` sub-paths, never a crate whose name merely starts with it.
NO_CRATE_CASES = [{variable: value} for value in ("a=trace", "aws=trace") for variable in VARIABLES]
# Invalid values: an empty target is not a target. Each prints one error
# line and leaves logging off.
INVALID_CASES = [
    {variable: value}
    for value in ("=trace", "=debug", "=warn", "icechunk=debug,=trace")
    for variable in VARIABLES
]
LEAK_CASES = BARE_LEVEL_CASES + NO_CRATE_CASES + INVALID_CASES


def _case_id(variables: dict[str, str]) -> str:
    """Return a readable test id for one environment case."""
    ((name, value),) = variables.items()
    return value if name == "RUSTYTREE_LOG" else f"{name}={value}"


def _allowlisted(target: str) -> bool:
    """Whether `target` belongs to the Icechunk family or to rustytree."""
    first = target.split("::")[0]
    return first in ("icechunk", "_rustytree") or first.startswith("icechunk_")


PROXY_VARIABLES = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)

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
    # Every request received, as (path, Authorization header), in order (one
    # list per fixture).
    requests: list[tuple[str, str]]
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args: object) -> None:
        """Keep the test output quiet."""

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        self.requests.append((self.path, self.headers.get("Authorization", "")))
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
def s3_server(
    tiny_icechunk_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[ThreadingHTTPServer]:
    """Serve `tiny_icechunk_repo` as bucket ``bkt`` on a localhost S3 stand-in.

    Proxy variables are removed for the test (and so for every child it
    starts), so the loopback endpoint is reached directly whatever the
    developer's environment sets.
    """
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    handler = type("Handler", (_S3StandIn,), {"root": tiny_icechunk_repo.parent, "requests": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _endpoint(server: ThreadingHTTPServer) -> str:
    """Return the stand-in's endpoint URL."""
    return f"http://127.0.0.1:{server.server_address[1]}"


def _write_session_bytes(storage: icechunk.Storage, path: Path) -> Path:
    """Open `storage` read-only and write the session bytes to `path`."""
    session = icechunk.Repository.open(storage).readonly_session("main")
    path.write_bytes(session._session.as_bytes())
    return path


@pytest.fixture
def s3_session_bytes(s3_server: ThreadingHTTPServer, tiny_icechunk_repo: Path) -> Path:
    """Session bytes for the stand-in with static marker credentials and headers.

    The session carries a session token, a secret key, an access key id and
    the values of a `headers=` and a `read_headers=` entry, all markers.
    """
    storage = icechunk.s3_storage(
        bucket="bkt",
        prefix=tiny_icechunk_repo.name,
        region="us-east-1",
        endpoint_url=_endpoint(s3_server),
        allow_http=True,
        force_path_style=True,
        access_key_id=ACCESS_KEY_ID,
        secret_access_key=SECRET_KEY,
        session_token=SESSION_TOKEN,
        headers={"x-gateway-authorization": HEADER_VALUE},
        read_headers={"x-read-authorization": READ_HEADER_VALUE},
    )
    return _write_session_bytes(storage, tiny_icechunk_repo.parent / "session.bin")


@pytest.fixture
def s3_from_env_session(
    s3_server: ThreadingHTTPServer, tiny_icechunk_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, str]]:
    """Session bytes with `from_env` credentials, and a child environment.

    The parent resolves throwaway credentials from the environment. The child
    environment instead points the AWS default chain at the ECS/EKS container
    provider, with an authorization token file that ends in a newline (what
    `echo TOKEN > file` writes); the token is then not a valid header value,
    which aws-config reports at WARN (with the token itself up to 1.8.16,
    with only its length since). No AWS variable of the developer's
    environment reaches the child.
    """
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", PARENT_ACCESS_KEY_ID)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SECRETPARENT")
    storage = icechunk.s3_storage(
        bucket="bkt",
        prefix=tiny_icechunk_repo.name,
        region="us-east-1",
        endpoint_url=_endpoint(s3_server),
        allow_http=True,
        force_path_style=True,
        from_env=True,
    )
    work = tiny_icechunk_repo.parent
    session_bytes = _write_session_bytes(storage, work / "session-from-env.bin")
    token_file = work / "container-token"
    token_file.write_text(CONTAINER_TOKEN + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
    env.update(
        AWS_CONFIG_FILE=str(work / "no-aws-config"),
        AWS_SHARED_CREDENTIALS_FILE=str(work / "no-aws-credentials"),
        AWS_EC2_METADATA_DISABLED="true",
        AWS_CONTAINER_CREDENTIALS_FULL_URI=f"{_endpoint(s3_server)}/creds",
        AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE=str(token_file),
    )
    return session_bytes, env


def _run_s3(session_bytes: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Open the S3-backed session in a fresh interpreter.

    Parameters
    ----------
    session_bytes
        A file written by one of the S3 session fixtures.
    env
        The child's environment.

    Returns
    -------
    subprocess.CompletedProcess[str]
        The finished child, with stdout and stderr captured.
    """
    return subprocess.run(
        [sys.executable, "-c", S3_SNIPPET, str(session_bytes)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )


def _open_s3(session_bytes: Path, env: dict[str, str]) -> str:
    """Open the S3-backed session in a fresh interpreter, check it succeeded.

    Returns
    -------
    str
        The child's stderr.
    """
    result = _run_s3(session_bytes, env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok", result.stdout
    return result.stderr


def _without_braces(text: str) -> str:
    """Drop every balanced ``{...}`` group (span fields) from `text`.

    Quoted strings inside a group are skipped as a whole, so braces in a
    field value do not unbalance the scan.
    """
    out, depth, i, quote = [], 0, 0, False
    while i < len(text):
        char = text[i]
        if depth and quote:
            if char == "\\":
                i += 1
            elif char == '"':
                quote = False
        elif depth and char == '"':
            quote = True
        elif char == "{":
            depth += 1
        elif char == "}" and depth:
            depth -= 1
        elif not depth:
            out.append(char)
        i += 1
    return "".join(out)


# After the level, the `fmt` format prints the span names (fields removed by
# `_without_braces`), each followed by ":", then a space when there were
# spans, then the target and ": ". Span names never contain "::".
LINE_HEAD = re.compile(
    r"^\S+Z\s+(?:TRACE|DEBUG|INFO|WARN|ERROR) ((?:[\w.]+:)+ )?([\w]+(?:::[\w]+)*): "
)


def _line_targets(stderr: str) -> list[str]:
    """Return the target of every line rustytree's subscriber printed."""
    targets = []
    for line in stderr.splitlines():
        if FMT_LINE.match(line):
            match = LINE_HEAD.match(_without_braces(line))
            assert match, line
            targets.append(match.group(2))
    return targets


def _assert_no_secret_marker(stderr: str) -> None:
    """Check that no secret marker of `s3_session_bytes` is on `stderr`.

    `test_only_allowlisted_targets_are_printed` (bare levels and values
    naming no crate) and `test_s3_invalid_value_prints_only_the_error_line`
    (invalid values) split `LEAK_CASES` between them and run this check
    first, so for every leak case no secret marker ever appears on stderr.
    The message of a failure is the marker found.
    """
    for marker in SECRET_MARKERS:
        assert marker not in stderr, marker


@pytest.mark.parametrize("variables", LEAK_CASES, ids=_case_id)
def test_s3_container_token_never_printed(
    variables: dict[str, str],
    s3_from_env_session: tuple[Path, dict[str, str]],
    s3_server: ThreadingHTTPServer,
) -> None:
    session_bytes, env = s3_from_env_session
    for name in VARIABLES:
        env.pop(name, None)
    requests = s3_server.RequestHandlerClass.requests
    before = len(requests)
    result = _run_s3(session_bytes, {**env, **variables})
    # The child must fail in credential resolution, not anywhere else: the
    # container provider rejects the token, so the SDK reports a dispatch
    # failure (the request was never sent) and the stand-in receives no
    # request from the child at all, neither for credentials nor for S3.
    # The exception text names no credentials, so these two facts are the
    # recognisable signature. Requests signed with the parent's key come
    # from the test process's own background preload, not from the child.
    assert result.returncode != 0, result.stdout
    assert "dispatch failure" in result.stderr, result.stderr
    from_child = [
        path
        for path, auth in requests[before:]
        if f"Credential={PARENT_ACCESS_KEY_ID}/" not in auth
    ]
    assert from_child == [], from_child
    assert CONTAINER_TOKEN not in result.stderr


@pytest.mark.parametrize("variables", BARE_LEVEL_CASES + NO_CRATE_CASES, ids=_case_id)
def test_only_allowlisted_targets_are_printed(
    variables: dict[str, str], s3_session_bytes: Path
) -> None:
    stderr = _open_s3(s3_session_bytes, _child_env(**variables))
    _assert_no_secret_marker(stderr)
    assert PARSE_ERROR not in stderr
    targets = _line_targets(stderr)
    outside = sorted({t for t in targets if not _allowlisted(t)})
    assert outside == [], outside
    if variables in NO_CRATE_CASES:
        # `a` and `aws` name no crate, so nothing is printed at all.
        assert targets == [], targets
    elif list(variables.values())[0] not in ("warn", "info"):
        # Logging is on: Icechunk's fetches over S3 are printed.
        assert any(t.startswith("icechunk::") for t in targets), targets


@pytest.mark.parametrize("variables", INVALID_CASES, ids=_case_id)
def test_s3_invalid_value_prints_only_the_error_line(
    variables: dict[str, str], s3_session_bytes: Path
) -> None:
    stderr = _open_s3(s3_session_bytes, _child_env(**variables))
    _assert_no_secret_marker(stderr)
    ((name, _),) = variables.items()
    errors = [line for line in stderr.splitlines() if line.startswith(PARSE_ERROR)]
    assert errors == [f"{PARSE_ERROR} {name} (an entry has an empty target); logging stays off"], (
        stderr
    )
    assert not FMT_LINE.search(stderr), stderr


def test_naming_a_crate_prints_its_events(s3_session_bytes: Path) -> None:
    # A crate outside the allowlist is logged only when the value names it,
    # and then its events are printed as they are: `aws_sigv4` at TRACE
    # prints the canonical request. The session token is in that request,
    # which shows the stand-in really exercises signing with it;
    # aws-sigv4 1.6, which the pinned icechunk links, prints its length in
    # place of the value, where 1.4 printed the value.
    stderr = _open_s3(s3_session_bytes, _child_env(RUSTYTREE_LOG="aws_sigv4=trace"))
    redacted = f"x-amz-security-token:** redacted (length={len(SESSION_TOKEN)}) **"
    assert redacted in stderr, stderr
    assert SESSION_TOKEN not in stderr
    assert set(_line_targets(stderr)) == {"aws_sigv4::http_request::sign"}


# Positive controls. The leak tests above only check that a marker is
# absent, so on their own they would stay green if a dependency bump or a
# fixture change stopped a secret from reaching any event at all. These
# controls name the crate whose event carries each secret and check that
# the event is still printed, which is what tells us the fixtures still
# drive the secret to that crate after a dependency change.
#
# With aws-sigv4 1.6 and aws-config 1.13, the AWS SDK crates the pinned
# icechunk links, the session token and the container token are printed
# as a length only (`aws_sigv4` and `aws_config` redact them), so for
# those two the control checks the redacted event and the leak tests
# guard against the value coming back.
# Custom header values are still printed as they are.
# `test_naming_a_crate_prints_its_events` is the control for the session
# token.


def test_naming_aws_config_prints_the_container_token_event(
    s3_from_env_session: tuple[Path, dict[str, str]],
) -> None:
    session_bytes, env = s3_from_env_session
    for name in VARIABLES:
        env.pop(name, None)
    result = _run_s3(session_bytes, {**env, "RUSTYTREE_LOG": "aws_config=warn"})
    assert result.returncode != 0, result.stdout
    # The file holds the token and a newline, hence the `+ 1`.
    event = (
        "aws_config::ecs: invalid auth token from file "
        f"token_length={len(CONTAINER_TOKEN) + 1} ends_with_whitespace=true"
    )
    assert event in result.stderr, result.stderr
    assert CONTAINER_TOKEN not in result.stderr


def test_naming_aws_smithy_runtime_prints_header_values(s3_session_bytes: Path) -> None:
    stderr = _open_s3(
        s3_session_bytes,
        _child_env(RUSTYTREE_LOG="icechunk=trace,aws_smithy_runtime=trace"),
    )
    # The values are recorded by Icechunk's `icechunk_s3::mk_client` span and
    # printed in the span context of the SDK's events.
    span_lines = [line for line in stderr.splitlines() if "mk_client{" in line]
    for value in (HEADER_VALUE, READ_HEADER_VALUE):
        assert any(value in line for line in span_lines), value
