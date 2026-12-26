"""Shared fixtures.

A vanilla Zarr v3 store and an icechunk repository, both built fresh per
test from ``tmp_path`` so tests are isolated. Each fixture writes the same
two arrays via :func:`_write_tiny_layout` so the walk assertions stay
shared between them.
"""

from __future__ import annotations

import email.utils
import hashlib
import os
import pickle
import re
import subprocess
import sys
import threading
import urllib.parse
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NamedTuple
from xml.sax.saxutils import escape

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from zarr.storage import LocalStore

# ---- KTWX opt-in smoke repo ----------------------------------------
#
# A few tests smoke rustytree against a real radar icechunk repo on the
# maintainer's machine. They must skip cleanly everywhere else — including
# CI, and including the case where the directory exists but is empty.

KTWX_PATH = Path("/home/alfonso-ladino/python/raw2zarr/zarr/KTWX")


def ktwx_repo_available() -> bool:
    """Whether `KTWX_PATH` holds a usable icechunk repository.

    Mirrors rustytree's own detector (`looks_like_icechunk_repo` in
    `src/icechunk_store.rs`): a `repo` manifest file plus a `snapshots/`
    directory. Testing `Path.exists()` alone is not enough — an empty
    leftover directory passes that check, so the guard doesn't fire and
    the test fails with `KeyError: group / not found in store` instead of
    skipping.
    """
    if os.environ.get("RUSTYTREE_SKIP_KTWX") == "1":
        return False
    return (KTWX_PATH / "repo").is_file() and (KTWX_PATH / "snapshots").is_dir()


#: Reason string shared by the KTWX `skipif` marks.
KTWX_SKIP_REASON = f"no icechunk repo at {KTWX_PATH} (set RUSTYTREE_SKIP_KTWX=1 to skip explicitly)"


def same_value(a: Any, b: Any) -> bool:
    """Equal values of equal types; NaN equals NaN. For comparing `encoding`
    entries, whose float ``fill_value`` may be NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, (float, np.floating)) and np.isnan(a):
        return bool(np.isnan(b))
    return bool(a == b)


class DecodeCalls:
    """Counts the calls of xarray's `decode_cf_variables`, through rustytree's
    decode (`backend._node_to_dataset`) and through xarray's store
    entrypoint, which an open without plans and without `lazy_indexes`
    delegates to."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import xarray.conventions

        from rustytree import backend

        self.count = 0
        lock = threading.Lock()

        def counting(original: Callable[..., Any]) -> Callable[..., Any]:
            def decode(*args: Any, **kwargs: Any) -> Any:
                with lock:
                    self.count += 1
                return original(*args, **kwargs)

            return decode

        monkeypatch.setattr(backend, "decode_cf_variables", counting(backend.decode_cf_variables))
        monkeypatch.setattr(
            xarray.conventions,
            "decode_cf_variables",
            counting(xarray.conventions.decode_cf_variables),
        )


def write_icechunk(path: Path, write: Callable[[Any], object]) -> Any:
    """Create an icechunk repository at ``path``, call ``write`` with a writable
    session's store, commit, and return the store of a read-only session."""
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    write(session.store)
    session.commit("init")
    return repo.readonly_session("main").store


def write_store(kind: str, path: Path, write: Callable[[zarr.Group], object]) -> tuple[str, Any]:
    """Write a store of ``kind`` under ``path``: ``write`` gets its root group.

    ``kind`` is ``"vanilla"``, or ``"zarr"`` for the modules whose test ids say
    so (a local Zarr v3 store, ``path/store.zarr``), or ``"icechunk"`` (a local
    repository, ``path/repo``). Returns what rustytree opens (the store's path)
    and what ``engine="zarr"`` opens (the same path, or the store of a
    read-only session).
    """
    if kind in ("vanilla", "zarr"):
        store = str(path / "store.zarr")
        write(zarr.create_group(store=store, zarr_format=3))
        return store, store
    assert kind == "icechunk", kind
    repo = path / "repo"
    session_store = write_icechunk(repo, lambda s: write(zarr.create_group(store=s, zarr_format=3)))
    return str(repo), session_store


def assert_same_array(actual: np.ndarray, expected: np.ndarray, what: str) -> None:
    """Equal shape, dtype and bytes, so NaN payloads and signed zeros count
    too; for `object` and `StringDType` arrays, equal values."""
    assert actual.shape == expected.shape, what
    assert actual.dtype == expected.dtype, what
    if expected.dtype.kind in "OT":
        assert actual.tolist() == expected.tolist(), what
    else:
        assert actual.tobytes() == expected.tobytes(), what


def vars_by_name(tree: dict, group: str = "/") -> dict[str, dict]:
    """Index one walked group's vars by name.

    The walk returns `vars` as a list; nearly every test wants it keyed.
    Lives here because the var-dict shape has already changed once (when
    `data` was added for eager fetch) and three modules were carrying
    their own copy.
    """
    return {var["name"]: var for var in tree[group]["vars"]}


def backend_array_of(da: xr.DataArray) -> Any:
    """The `RustyBackendArray` under a lazily read variable.

    xarray wraps the backend array in lazy adapters (`LazilyIndexedArray`
    inside `MemoryCachedArray` and `CopyOnWriteArray`), each holding the next
    in `.array`; the chain must end in a `RustyBackendArray`.
    """
    from rustytree._array import RustyBackendArray

    data = da.variable._data
    while not isinstance(data, RustyBackendArray):
        assert hasattr(data, "array"), (
            f"{da.name}: expected a RustyBackendArray in the chain, "
            f"got {type(data).__name__} with no .array"
        )
        data = data.array
    return data


def handle_of(da: xr.DataArray) -> Any:
    """The `ZarrsArrayHandle` under a lazily read variable (the handle its
    `backend_array_of` holds). Lives here because three modules were carrying
    their own copy."""
    return backend_array_of(da)._handle


# ---- Process environment ---------------------------------------------
#
# Starting a `dask.distributed` cluster writes the settings of its
# `distributed.nanny.pre-spawn-environ` option (`MALLOC_TRIM_THRESHOLD_` and
# three thread counts) and a few private variables into this process's
# `os.environ`, and leaves them there (#142). Every child process a later test
# starts inherits them. `MALLOC_TRIM_THRESHOLD_` makes glibc hand freed memory
# back sooner, so a peak-memory test measured less growth after
# `test_pickle.py` than when it ran alone.

#: Prefixes of the variables `measurement_env` leaves out: glibc's allocator
#: settings, and the thread counts `dask.distributed` sets for its workers.
_MEASUREMENT_ENV_DROP = (
    "MALLOC_",
    "GLIBC_TUNABLES",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def measurement_env() -> dict[str, str]:
    """Return the environment for a child process that measures memory.

    It is this process's environment without glibc's allocator settings
    (`MALLOC_*`, `GLIBC_TUNABLES`) and the thread counts `dask.distributed`
    sets, so what the child measures depends neither on the tests that ran
    before it nor on such settings in the developer's shell.

    Returns
    -------
    dict[str, str]
        The environment to pass as ``subprocess.run(..., env=...)``.
    """
    return {k: v for k, v in os.environ.items() if not k.startswith(_MEASUREMENT_ENV_DROP)}


#: Left to pytest by `restored_environ`: pytest sets it at the start of each
#: test phase and removes it after teardown, so restoring the "(setup)" value
#: during teardown would be stale.
_PYTEST_PHASE_VARIABLE = "PYTEST_CURRENT_TEST"


@contextmanager
def restored_environ() -> Iterator[None]:
    """Put `os.environ` back as it was when the block began.

    Variables the block added are removed; changed or removed ones get their
    old value back. Variables the block left alone are not touched, and
    neither is `PYTEST_CURRENT_TEST`, which pytest manages itself.
    """
    saved = {k: v for k, v in os.environ.items() if k != _PYTEST_PHASE_VARIABLE}
    try:
        yield
    finally:
        for name in os.environ.keys() - saved.keys() - {_PYTEST_PHASE_VARIABLE}:
            del os.environ[name]
        for name, value in saved.items():
            if os.environ.get(name) != value:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _restore_environ() -> Iterator[None]:
    """Undo whatever a test leaves in `os.environ`, so it cannot reach the
    child processes of later tests (a `dask.distributed` cluster leaves its
    worker settings there; see `measurement_env`)."""
    with restored_environ():
        yield


# ---- Peak memory of one read --------------------------------------------
#
# Measured in a fresh interpreter, so nothing an earlier test allocated counts.
# Writing 5 to /proc/self/clear_refs resets the kernel's peak-RSS mark (VmHWM)
# to the current RSS, so the peak after the read, less the RSS before it, is
# what the read itself added at its highest. Linux only.

#: Skips a test that measures peak memory where there is no `clear_refs`.
needs_proc_clear_refs = pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc"
)

#: Decode threads of zarrs's rayon pool in the measuring child. Unpinned, the
#: pool has one per logical CPU, and each adds its allocator arena and the
#: chunk it decodes to the peak (about 0.3 MiB per thread on a shard read,
#: #192), so a bound would depend on the host. rustytree's own decode runtime
#: follows the CPU count up to 16 (`MAX_DECODERS` in `src/chunk_tasks.rs`).
_PEAK_READ_THREADS = "4"

#: The measuring part of a peak-memory child, run after its prelude has made
#: `var`, the lazy selection to read: prints the peak-RSS growth over the
#: read and the result's size, in MiB.
_PEAK_CHILD_TAIL = """
def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
values = var.values
print((status_kb("VmHWM") - before) / 1024, values.nbytes / 2**20)
"""


def peak_child_growth(
    prelude: str,
    stdin: bytes = b"",
    *,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> tuple[float, float]:
    """Run ``prelude`` in a fresh interpreter, then measure the read of the
    `var` it made: the growth of peak RSS over the read and the size of its
    result, in MiB.

    The child gets `measurement_env()`, so allocator settings left in this
    process (``dask.distributed`` sets ``MALLOC_TRIM_THRESHOLD_`` when it
    starts a cluster) cannot hide growth, and 4 rayon decode threads; it
    reads ``stdin`` from its standard input. A test that needs other thread
    counts passes its whole environment as ``env``, made from
    `measurement_env()`; ``timeout`` is in seconds. Most tests want
    `peak_read_growth`, which writes the prelude.
    """
    if env is None:
        env = {**measurement_env(), "RAYON_NUM_THREADS": _PEAK_READ_THREADS}
    result = subprocess.run(
        [sys.executable, "-c", prelude + _PEAK_CHILD_TAIL],
        input=stdin,
        capture_output=True,
        env=env,
        timeout=timeout,
    )
    # The child's traceback, which `check=True` would leave out of the report.
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    growth_mb, result_mb = map(float, result.stdout.split())
    return growth_mb, result_mb


#: Opens the source with the `open_dataset` keywords and selects the
#: variable with `isel`, all pickled on stdin.
_PEAK_READ_PRELUDE = """
import pickle
import sys
import xarray as xr

source, name, isel, open_kwargs = pickle.load(sys.stdin.buffer)
ds = xr.open_dataset(source, engine="rustytree", cache=False, **open_kwargs)
var = ds[name].isel(isel or {})
"""


def peak_read_growth(
    source: str, name: str, isel: dict[str, Any] | None = None, **open_kwargs: Any
) -> tuple[float, float]:
    """The peak-RSS growth of reading ``name`` from ``source`` with
    ``engine="rustytree"``, in a fresh interpreter (`peak_child_growth`).

    The selection goes to the child pickled, so it may hold slices, lists,
    NumPy arrays and `DataArray` indexers.

    Parameters
    ----------
    source
        The store path rustytree opens.
    name
        The variable to read.
    isel
        Applied with `DataArray.isel` before the read; ``None`` reads it all.
    **open_kwargs
        Passed to `xr.open_dataset` (``cache=False`` is always set).

    Returns
    -------
    tuple[float, float]
        The growth of peak RSS over the read and the size of its result, in
        MiB.
    """
    return peak_child_growth(_PEAK_READ_PRELUDE, pickle.dumps((source, name, isel, open_kwargs)))


@pytest.fixture
def track_raw_indexing_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Record every `(shape, dtype)` seen by
    `RustyBackendArray._raw_indexing_method`, so a test can assert an
    eager-fetched var never round-trips through the lazy backend. Shared by
    the numeric (`test_eager_fetch.py`) and string (`test_string_arrays.py`)
    "no lazy read" regression tests, which were previously duplicating this
    monkeypatch setup verbatim.
    """
    from rustytree._array import RustyBackendArray

    touched: list[tuple] = []
    original = RustyBackendArray._raw_indexing_method

    def tracking(self: RustyBackendArray, key: tuple) -> np.ndarray:
        touched.append((self.shape, self.dtype))
        return original(self, key)

    monkeypatch.setattr(RustyBackendArray, "_raw_indexing_method", tracking)
    return touched


# ---- S3 stand-in --------------------------------------------------------
#
# No real S3 in the suite: `S3Stub` serves objects from memory on 127.0.0.1,
# rustytree's real S3 client talks to it, and it records what was asked.

#: The one bucket `S3Stub` serves.
S3_BUCKET = "bucket"


class S3Read(NamedTuple):
    """One object request `S3Stub` served: the method, the key, and the
    `Range` header (`None` for the whole object)."""

    method: str
    key: str
    range: str | None


class S3Stub(ThreadingHTTPServer):
    """The part of the S3 API rustytree uses: `GET` and `HEAD` of an object,
    whole or a byte range (`bytes=a-b`, `bytes=a-`, `bytes=-n`), and
    `ListObjectsV2`, path-style, unsigned.

    Like S3, it decodes the request path once and looks the object up by
    the result, so a key that was encoded twice on the way is not found.
    ``requests`` holds the raw request lines; ``reads``, each object request
    with its range; ``errors``, each request it could not serve (the `s3`
    fixture fails the test on any). ``refused`` maps a key to the HTTP status
    its requests are answered with instead (a 403 for a key the credentials
    may not read); with ``echo_credentials``, that answer repeats the
    credentials the request carried, as S3 names the access key id of a
    request it refuses. An error is answered with a 400 rather
    than raised in the server thread, which would drop the connection and
    leave the client retrying.
    """

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _S3Handler)
        self.objects: dict[str, bytes] = {}
        self.requests: list[str] = []
        self.reads: list[S3Read] = []
        self.errors: list[str] = []
        self.refused: dict[str, int] = {}
        self.echo_credentials = False
        #: The access key id that signed each object request, with its key
        #: (`None` for an unsigned request).
        self.signers: list[tuple[str, str | None]] = []

    def put_tree(self, directory: Path, prefix: str) -> None:
        """Upload every file under `directory` with its relative path as the
        key, below `prefix` (as `aws s3 cp --recursive` would)."""
        for file in sorted(directory.rglob("*")):
            if file.is_file():
                key = file.relative_to(directory).as_posix()
                self.objects[f"{prefix}/{key}" if prefix else key] = file.read_bytes()


#: The access key id in the `Authorization` header of a signed request.
_CREDENTIAL = re.compile(r"Credential=([^/]+)/")

#: A `Range` header of one byte range: `bytes=a-b`, `bytes=a-` or `bytes=-n`.
_RANGE = re.compile(r"bytes=(\d*)-(\d*)")


class _S3Handler(BaseHTTPRequestHandler):
    server: S3Stub
    protocol_version = "HTTP/1.1"
    # Headers and body go out in two writes; without this, each response
    # waits for the client's delayed ACK (about 40 ms on Linux).
    disable_nagle_algorithm = True
    last_modified = email.utils.formatdate(0, usegmt=True)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:
        self._serve(body=True)

    def do_HEAD(self) -> None:
        self._serve(body=False)

    def _serve(self, body: bool) -> None:
        self.server.requests.append(self.requestline)
        raw_path, _, raw_query = self.path.partition("?")
        bucket, _, key = urllib.parse.unquote(raw_path).lstrip("/").partition("/")
        if bucket != S3_BUCKET:
            return self._reply(404, b"<Error><Code>NoSuchBucket</Code></Error>", body)
        if not key:
            return self._list(urllib.parse.parse_qs(raw_query), body)
        requested = self.headers.get("Range")
        self.server.reads.append(S3Read(self.command, key, requested))
        signed = _CREDENTIAL.search(self.headers.get("Authorization") or "")
        self.server.signers.append((key, signed.group(1) if signed else None))
        if key in self.server.refused:
            error = "<Code>Refused</Code>"
            if self.server.echo_credentials:
                sent = escape(
                    f"{self.headers.get('Authorization')} "
                    f"{self.headers.get('x-amz-security-token')}"
                )
                error += f"<Message>refused: {sent}</Message>"
            return self._reply(self.server.refused[key], f"<Error>{error}</Error>".encode(), body)
        data = self.server.objects.get(key)
        if data is None:
            return self._reply(404, b"<Error><Code>NoSuchKey</Code></Error>", body)
        headers = {
            "ETag": f'"{hashlib.md5(data).hexdigest()}"',
            "Last-Modified": self.last_modified,
        }
        if requested is None:
            return self._reply(200, data, body, headers)
        match = _RANGE.fullmatch(requested)
        if match is None or match.groups() == ("", ""):
            self.server.errors.append(f"{self.command} {key}: Range {requested}")
            return self._reply(400, b"<Error><Code>InvalidArgument</Code></Error>", body)
        first, last = match.groups()
        if first and last and int(last) < int(first):
            # Not a valid range: S3 ignores it, as RFC 9110 asks.
            return self._reply(200, data, body, headers)
        if first:
            start, stop = int(first), min(int(last) + 1 if last else len(data), len(data))
        else:
            start, stop = max(len(data) - int(last), 0), len(data)
        if start >= stop:
            headers["Content-Range"] = f"bytes */{len(data)}"
            return self._reply(416, b"<Error><Code>InvalidRange</Code></Error>", body, headers)
        headers["Content-Range"] = f"bytes {start}-{stop - 1}/{len(data)}"
        self._reply(206, data[start:stop], body, headers)

    def _list(self, query: dict[str, list[str]], body: bool) -> None:
        prefix = query.get("prefix", [""])[0]
        delimiter = query.get("delimiter", [""])[0]
        contents, prefixes = [], set()
        for key in sorted(self.server.objects):
            if not key.startswith(prefix):
                continue
            rest = key[len(prefix) :]
            if delimiter and delimiter in rest:
                prefixes.add(prefix + rest.split(delimiter, 1)[0] + delimiter)
                continue
            contents.append(
                f"<Contents><Key>{escape(key)}</Key>"
                f"<Size>{len(self.server.objects[key])}</Size>"
                "<LastModified>1970-01-01T00:00:00.000Z</LastModified>"
                "</Contents>"
            )
        common = "".join(
            f"<CommonPrefixes><Prefix>{escape(p)}</Prefix></CommonPrefixes>"
            for p in sorted(prefixes)
        )
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?><ListBucketResult>'
            f"<Name>{S3_BUCKET}</Name><IsTruncated>false</IsTruncated>"
            f"{''.join(contents)}{common}</ListBucketResult>"
        )
        self._reply(200, xml.encode(), body, {"Content-Type": "application/xml"})

    def _reply(
        self, status: int, data: bytes, body: bool, headers: dict[str, str] | None = None
    ) -> None:
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if body:
            self.wfile.write(data)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> Iterator[S3Stub]:
    """A running `S3Stub`. `AWS_*` and proxy variables are cleared so the
    developer's environment can neither sign nor redirect the requests."""
    for name in list(os.environ):
        if name.upper().startswith("AWS_") or name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    server = S3Stub()
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert not server.errors, server.errors


#: How the "not found" error of a plain `s3://` open ends when the group it
#: starts at is missing (#289): the URL may be an icechunk repository.
ICECHUNK_URL_HINT = (
    ". If this is an icechunk repository, pass `branch=`, `tag=` or `snapshot_id=` "
    "to open it as one"
)


def s3_endpoint(server: S3Stub) -> str:
    """The URL `server` listens at."""
    host, port = server.server_address[:2]
    return f"http://{host}:{port}"


def s3_options(server: S3Stub) -> dict[str, object]:
    """The `storage_options` that point rustytree at `server`."""
    return {"endpoint": s3_endpoint(server), "allow_http": True, "anon": True}


def sent_requests(server: S3Stub, prefix: str) -> Counter[str]:
    """The requests `server` recorded for the store at `prefix`: `get <key>`
    and `list <prefix>`, keys and prefixes relative to the store, with how
    many times each was sent. Every request must be a `GET`."""
    sent: Counter[str] = Counter()
    for line in server.requests:
        method, target, _ = line.split()
        assert method == "GET", line
        path, _, query = target.partition("?")
        if query:
            listed = urllib.parse.parse_qs(query)["prefix"][0]
            sent[f"list {listed.removeprefix(prefix + '/')}"] += 1
        else:
            sent[f"get {urllib.parse.unquote(path).removeprefix(f'/{S3_BUCKET}/{prefix}/')}"] += 1
    return sent


def rustytree_requests(
    server: S3Stub, prefix: str, open_: Callable[..., Any], **kwargs: Any
) -> Counter[str]:
    """The requests (`sent_requests`) of one ``open_`` with
    ``engine="rustytree"`` of the store at `prefix` on `server`; ``kwargs``
    go to the open."""
    server.requests.clear()
    open_(
        f"s3://{S3_BUCKET}/{prefix}",
        engine="rustytree",
        storage_options=s3_options(server),
        **kwargs,
    )
    return sent_requests(server, prefix)


def zarr_python_gets(path: Path, open_: Callable[..., Any], **kwargs: Any) -> Counter[str]:
    """Every key one ``open_`` with ``engine="zarr"`` of the local store at
    `path` read, with how many times each; ``kwargs`` go to the open.

    The open goes through a `LocalStore` that counts each `get` and
    `get_sync`, the two methods zarr-python reads a whole key with.
    """
    reads: Counter[str] = Counter()

    class Counting(LocalStore):
        async def get(self, key: str, *args: Any, **kw: Any) -> Any:
            reads[key] += 1
            return await super().get(key, *args, **kw)

        def get_sync(self, key: str, *args: Any, **kw: Any) -> Any:
            reads[key] += 1
            return super().get_sync(key, *args, **kw)

    open_(Counting(path, read_only=True), engine="zarr", **kwargs)
    return reads


def group_dataset(n: int, title: str, first: int = 0) -> xr.Dataset:
    """A group's dataset: a dimension coordinate ``x`` of 4 (pre-fetched at
    open), the attribute ``title``, and `n` data variables along it,
    ``v<i>`` holding ``arange(4.0) * (i + first)``."""
    return xr.Dataset(
        {f"v{i}": ("x", np.arange(4.0) * (i + first)) for i in range(n)},
        coords={"x": np.arange(4)},
        attrs={"title": title},
    )


def deep_tree(first: int = 0) -> dict[str, xr.Dataset]:
    """A tree of 15 groups three levels below the root, names with `__`
    included (``a0``, ``a1``, ``__a2``, each with ``b0`` and ``__b1``, each
    with ``c0``), for `xr.DataTree.from_dict`.

    Each group is a `group_dataset` (`first` goes to each) of 3 variables in
    each ``a*``, 2 in each ``b*``, 1 in the root and each ``c0``.
    """
    tree = {"/": group_dataset(1, "root", first)}
    for a in ("a0", "a1", "__a2"):
        tree[f"/{a}"] = group_dataset(3, a, first)
        for b in ("b0", "__b1"):
            tree[f"/{a}/{b}"] = group_dataset(2, b, first)
            tree[f"/{a}/{b}/c0"] = group_dataset(1, "c0", first)
    return tree


def _write_tiny_layout(root: zarr.Group) -> None:
    """Write the canonical 2-array layout used by both fixtures.

    Layout::

        <root>/                         attrs: {"title": "tiny"}
            temp     (lat=4, lon=3)     dtype: float64, attrs: {"units": "K"}
            mask     (lat=4, lon=3)     dtype: int8

    Both arrays advertise dimension names so the walk surfaces them
    verbatim.
    """
    root.attrs["title"] = "tiny"

    temp = root.create_array(
        "temp",
        shape=(4, 3),
        dtype="float64",
        chunks=(2, 3),
        dimension_names=("lat", "lon"),
    )
    temp[:] = np.arange(12, dtype=np.float64).reshape(4, 3)
    temp.attrs["units"] = "K"

    mask = root.create_array(
        "mask",
        shape=(4, 3),
        dtype="int8",
        chunks=(4, 3),
        dimension_names=("lat", "lon"),
    )
    mask[:] = np.zeros((4, 3), dtype=np.int8)


def _write_multilevel_layout(root: zarr.Group) -> None:
    """Write the 3-level layout shared by `multilevel_zarr_store` and
    `multilevel_icechunk_repo`. See ``multilevel_zarr_store``'s
    docstring for the full shape.
    """
    root.attrs["title"] = "multilevel"
    root.create_array("x", shape=(4,), dtype="float64", chunks=(4,), dimension_names=("x",))[:] = (
        np.arange(4, dtype=np.float64)
    )

    volume_a = root.create_group("volume_a")
    volume_a.attrs["id"] = "A"
    volume_a.create_array("temp", shape=(4,), dtype="float64", chunks=(4,), dimension_names=("x",))[
        :
    ] = np.arange(4, dtype=np.float64)

    for i, angle in enumerate([0.5, 1.5]):
        sweep = volume_a.create_group(f"sweep_{i}")
        sweep.attrs["angle"] = angle
        sweep.create_array(
            "dbz",
            shape=(8, 16),
            dtype="float32",
            chunks=(8, 16),
            dimension_names=("azimuth", "range"),
        )[:] = np.zeros((8, 16), dtype=np.float32)


@pytest.fixture
def tiny_zarr_store(tmp_path: Path) -> Path:
    """Vanilla Zarr v3 store at ``tmp_path/store.zarr``."""
    return Path(write_store("vanilla", tmp_path, _write_tiny_layout)[0])


@pytest.fixture
def multilevel_zarr_store(tmp_path: Path) -> Path:
    """A 3-level vanilla Zarr v3 store for exercising the recursive walk.

    Layout::

        store.zarr/                                         attrs: {"title": "multilevel"}
            x        (n=4)        float64
            volume_a/                                       attrs: {"id": "A"}
                volume_a/temp     (n=4)  float64
                volume_a/sweep_0/                           attrs: {"angle": 0.5}
                    volume_a/sweep_0/dbz   (a=8, r=16)  float32
                volume_a/sweep_1/                           attrs: {"angle": 1.5}
                    volume_a/sweep_1/dbz   (a=8, r=16)  float32

    Five groups total: `/`, `/volume_a`, `/volume_a/sweep_0`,
    `/volume_a/sweep_1` (and the implicit array containers — those don't
    show up as groups). The walk should surface 4 group nodes.
    """
    return Path(write_store("vanilla", tmp_path, _write_multilevel_layout)[0])


@pytest.fixture
def tiny_icechunk_repo(tmp_path: Path) -> Path:
    """Fresh icechunk repository with the same layout as ``tiny_zarr_store``."""
    return Path(write_store("icechunk", tmp_path, _write_tiny_layout)[0])


@pytest.fixture
def multilevel_icechunk_repo(tmp_path: Path) -> Path:
    """Multilevel icechunk repo with the same layout as ``multilevel_zarr_store``."""
    return Path(write_store("icechunk", tmp_path, _write_multilevel_layout)[0])
