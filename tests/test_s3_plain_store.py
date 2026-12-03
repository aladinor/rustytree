"""Plain Zarr v3 stores read through `s3://` URLs (issue #135).

Two defects in the store `s3://` URLs open: the prefix of
`s3://bucket/prefix` was dropped, so only a store at the bucket root opened;
and a node name holding a non-ASCII character or one of
`% # [ ] { } ^ ~ * ? | < > " `` ` was percent-encoded twice on the way to S3,
so the node was listed but never found (as on local stores before #123).

No real S3 here: a small S3 stand-in from the standard library serves a
zarr-python directory store on 127.0.0.1 and records the raw request lines,
and rustytree's real S3 client talks to it. Every open is compared with
`engine="zarr"` on the same directory.
"""

from __future__ import annotations

import email.utils
import hashlib
import os
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import xarray as xr

BUCKET = "bucket"

#: One name per class of character: some `object_store` leaves alone, the
#: rest it percent-encodes. `%41` and `%C3%A9` are literal names, not
#: encoded ones.
NAMES = {
    "plain": "plain",
    "space_plus": "a b+c",
    "nfc": "é",
    "nfd": "é",
    "cjk": "日本",
    "brackets": "a[b]",
    "question": "q?",
    "hash": "x#1",
    "percent": "p%q",
    "tilde": "t~u",
    "braces": "c{d}",
    "star": "s*r",
    "caret": "h^i",
    "pipe_quote": 'a|b"',
    "literal_ascii_escape": "%41",
    "literal_escape": "%C3%A9",
}


def _dataset(title: str = "t") -> xr.Dataset:
    return xr.Dataset(
        {"t": ("x", np.arange(3.0)), "other": ("x", np.array([4, 5, 6]))},
        coords={"x": [10, 20, 30]},
        attrs={"title": title},
    )


class _S3Stub(ThreadingHTTPServer):
    """The part of the S3 API rustytree's open uses: `GET` and `HEAD` of a
    whole object and `ListObjectsV2`, path-style, unsigned. (Range reads go
    through the same key mapping; the Rust unit tests cover them.)

    Like S3, it decodes the request path once and looks the object up by
    the result, so a key that was encoded twice on the way is not found.
    """

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _S3Handler)
        self.objects: dict[str, bytes] = {}
        self.requests: list[str] = []

    def put_tree(self, directory: Path, prefix: str) -> None:
        """Upload every file under `directory` with its relative path as the
        key, below `prefix` (as `aws s3 cp --recursive` would)."""
        for file in sorted(directory.rglob("*")):
            if file.is_file():
                key = file.relative_to(directory).as_posix()
                self.objects[f"{prefix}/{key}" if prefix else key] = file.read_bytes()


class _S3Handler(BaseHTTPRequestHandler):
    server: _S3Stub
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
        if bucket != BUCKET:
            return self._reply(404, b"<Error><Code>NoSuchBucket</Code></Error>", body)
        if not key:
            return self._list(urllib.parse.parse_qs(raw_query), body)
        data = self.server.objects.get(key)
        if data is None:
            return self._reply(404, b"<Error><Code>NoSuchKey</Code></Error>", body)
        assert "Range" not in self.headers, "the stub serves whole objects only"
        headers = {
            "ETag": f'"{hashlib.md5(data).hexdigest()}"',
            "Last-Modified": self.last_modified,
        }
        self._reply(200, data, body, headers)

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
            f"<Name>{BUCKET}</Name><IsTruncated>false</IsTruncated>"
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
def s3(monkeypatch: pytest.MonkeyPatch) -> Iterator[_S3Stub]:
    """A running stub. `AWS_*` and proxy variables are cleared so the
    developer's environment can neither sign nor redirect the requests."""
    for name in list(os.environ):
        if name.upper().startswith("AWS_") or name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    server = _S3Stub()
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _options(server: _S3Stub) -> dict[str, object]:
    host, port = server.server_address[:2]
    return {"endpoint": f"http://{host}:{port}", "allow_http": True, "anon": True}


def _write(path: Path, tree: dict[str, xr.Dataset], consolidated: bool = True) -> Path:
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    return path


#: A small tree with a nested group and a variable of several chunks.
TREE = {
    "/": _dataset(),
    "/plain": xr.Dataset({"v": ("y", np.arange(8.0))}, coords={"y": np.arange(8)}).chunk(y=2),
    "/plain/in": _dataset("in"),
}


@pytest.mark.parametrize(
    "prefix",
    ["", "store.zarr", "store.zarr/", "a/b/store.zarr", "dir é/%41/s[1]#x.zarr"],
    ids=["bucket-root", "one-segment", "trailing-slash", "several-segments", "special"],
)
def test_store_under_prefix_matches_engine_zarr(s3: _S3Stub, tmp_path: Path, prefix: str) -> None:
    path = _write(tmp_path / "store.zarr", TREE)
    key_prefix = prefix.strip("/")
    s3.put_tree(path, key_prefix)
    # Other stores in the bucket: one at the root (what the open used to
    # read instead of the prefix) and one whose prefix starts the same way.
    decoy = _write(tmp_path / "decoy.zarr", {"/": _dataset("decoy"), "/elsewhere": _dataset()})
    if key_prefix:
        s3.put_tree(decoy, "")
        s3.put_tree(decoy, key_prefix + "x")

    expected = xr.open_datatree(path, engine="zarr")
    actual = xr.open_datatree(
        f"s3://{BUCKET}/{prefix}", engine="rustytree", storage_options=_options(s3)
    )
    assert sorted(actual.groups) == sorted(expected.groups)
    xr.testing.assert_identical(actual.load(), expected.load())

    # Every object read names a key under the prefix, encoded once.
    root = f"/{BUCKET}/{urllib.parse.quote(key_prefix, safe='/')}/" if key_prefix else f"/{BUCKET}/"
    reads = [line.split()[1] for line in s3.requests if "?" not in line]
    assert reads, s3.requests
    assert all(target.startswith(root) for target in reads), reads
    assert f"{root}plain/v/c/3" in reads, reads


@pytest.mark.parametrize("prefix", ["", "store.zarr"], ids=["bucket-root", "prefixed"])
@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
@pytest.mark.parametrize("name", list(NAMES.values()), ids=list(NAMES))
def test_names_are_literal_keys(
    s3: _S3Stub, tmp_path: Path, name: str, consolidated: bool, prefix: str
) -> None:
    """`name` as a child of the root (reached through consolidated metadata
    when there is any), as a nested group (always reached by listing), and
    as a variable."""
    tree = {
        "/": _dataset(),
        f"/{name}": _dataset(),
        f"/nest/{name}": _dataset(),
        "/vars": _dataset().rename({"t": name}),
    }
    path = tmp_path / "store.zarr"
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    s3.put_tree(path, prefix)
    url = f"s3://{BUCKET}/{prefix}"

    expected = xr.open_datatree(path, engine="zarr")
    actual = xr.open_datatree(url, engine="rustytree", storage_options=_options(s3))
    assert sorted(actual.groups) == sorted(expected.groups)
    xr.testing.assert_identical(actual.load(), expected.load())

    group = f"/nest/{name}"
    one = xr.open_dataset(url, engine="rustytree", group=group, storage_options=_options(s3))
    expected_one = xr.open_dataset(path, engine="zarr", group=group)
    xr.testing.assert_identical(one.load(), expected_one.load())

    # Each name goes on the wire encoded once, as S3 decodes it.
    wire = urllib.parse.quote(name, safe="")
    root = f"/{BUCKET}/{prefix}/" if prefix else f"/{BUCKET}/"
    assert f"GET {root}{wire}/zarr.json HTTP/1.1" in s3.requests, s3.requests


def test_bucket_root_store_requests_name_keys_directly(s3: _S3Stub, tmp_path: Path) -> None:
    """A store at the bucket root with ordinary names: every object request
    names a key of the store itself, with nothing put in front of it."""
    path = _write(tmp_path / "store.zarr", TREE)
    s3.put_tree(path, "")
    xr.open_datatree(f"s3://{BUCKET}", engine="rustytree", storage_options=_options(s3)).load()
    targets = {line.split()[1] for line in s3.requests}
    objects = {t for t in targets if "?" not in t}
    assert f"/{BUCKET}/zarr.json" in objects
    missing = {o for o in objects if urllib.parse.unquote(o)[len(BUCKET) + 2 :] not in s3.objects}
    assert not missing, sorted(objects)


@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
def test_control_character_name_is_a_clear_error(
    s3: _S3Stub, tmp_path: Path, consolidated: bool
) -> None:
    """S3 can hold a key with a tab, `object_store` cannot address one: the
    open must fail naming it, never drop the group or call it missing."""
    path = tmp_path / "store.zarr"
    tree = {"/": _dataset(), "/ok": _dataset(), "/a\tb": _dataset()}
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    s3.put_tree(path, "store.zarr")
    with pytest.raises(RuntimeError, match="a\tb"):
        xr.open_datatree(
            f"s3://{BUCKET}/store.zarr", engine="rustytree", storage_options=_options(s3)
        )


def test_missing_store_names_the_key(s3: _S3Stub, tmp_path: Path) -> None:
    s3.put_tree(_write(tmp_path / "store.zarr", TREE), "store.zarr")
    url = f"s3://{BUCKET}/missing.zarr"
    with pytest.raises(KeyError, match=f"no object {url}/zarr.json"):
        xr.open_datatree(url, engine="rustytree", storage_options=_options(s3))


def test_unusable_prefix_is_a_value_error(s3: _S3Stub) -> None:
    with pytest.raises(ValueError, match="not a usable object key prefix"):
        xr.open_datatree(f"s3://{BUCKET}/a//b", engine="rustytree", storage_options=_options(s3))
    assert s3.requests == []
