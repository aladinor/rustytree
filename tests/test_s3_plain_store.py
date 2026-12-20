"""Plain Zarr v3 stores read through `s3://` URLs (issue #135).

Two defects in the store `s3://` URLs open: the prefix of
`s3://bucket/prefix` was dropped, so only a store at the bucket root opened;
and a node name holding a non-ASCII character or one of
`% # [ ] { } ^ ~ * ? | < > " `` ` was percent-encoded twice on the way to S3,
so the node was listed but never found (as on local stores before #123).

No real S3 here: a small S3 stand-in from the standard library (the `s3`
fixture of `conftest.py`) serves a zarr-python directory store on 127.0.0.1
and records the raw request lines, and rustytree's real S3 client talks to
it. Every open is compared with
`engine="zarr"` on the same directory.
"""

from __future__ import annotations

import urllib.parse
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, s3_options, sent_requests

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
def test_store_under_prefix_matches_engine_zarr(s3: S3Stub, tmp_path: Path, prefix: str) -> None:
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
        f"s3://{BUCKET}/{prefix}", engine="rustytree", storage_options=s3_options(s3)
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
    s3: S3Stub, tmp_path: Path, name: str, consolidated: bool, prefix: str
) -> None:
    """`name` as a child of the root, as a nested group, and as a variable,
    each reached through the root's consolidated metadata when the store
    has some (#199), else by listing its parent."""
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
    actual = xr.open_datatree(url, engine="rustytree", storage_options=s3_options(s3))
    assert sorted(actual.groups) == sorted(expected.groups)
    xr.testing.assert_identical(actual.load(), expected.load())

    group = f"/nest/{name}"
    one = xr.open_dataset(url, engine="rustytree", group=group, storage_options=s3_options(s3))
    expected_one = xr.open_dataset(path, engine="zarr", group=group)
    xr.testing.assert_identical(one.load(), expected_one.load())

    # Each name goes on the wire encoded once, as S3 decodes it: in the key
    # of the variable's chunk, and, without consolidated metadata (with
    # it the group comes from the root's zarr.json, #199), of the group's
    # own zarr.json.
    wire = urllib.parse.quote(name, safe="")
    root = f"/{BUCKET}/{prefix}/" if prefix else f"/{BUCKET}/"
    assert f"GET {root}vars/{wire}/c/0 HTTP/1.1" in s3.requests, s3.requests
    group_read = f"GET {root}{wire}/zarr.json HTTP/1.1"
    assert (group_read in s3.requests) is not consolidated, s3.requests


def test_bucket_root_store_requests_name_keys_directly(s3: S3Stub, tmp_path: Path) -> None:
    """A store at the bucket root with ordinary names: every object request
    names a key of the store itself, with nothing put in front of it."""
    path = _write(tmp_path / "store.zarr", TREE)
    s3.put_tree(path, "")
    xr.open_datatree(f"s3://{BUCKET}", engine="rustytree", storage_options=s3_options(s3)).load()
    targets = {line.split()[1] for line in s3.requests}
    objects = {t for t in targets if "?" not in t}
    assert f"/{BUCKET}/zarr.json" in objects
    missing = {o for o in objects if urllib.parse.unquote(o)[len(BUCKET) + 2 :] not in s3.objects}
    assert not missing, sorted(objects)


@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
def test_control_character_name_is_a_clear_error(
    s3: S3Stub, tmp_path: Path, consolidated: bool
) -> None:
    """S3 can hold a key with a tab, `object_store` cannot address one:
    reading it must fail naming it, never drop the group or call it
    missing. With consolidated metadata the open reads no node of its own
    (#199), so it opens the tree and the read of the group's chunks fails."""
    path = tmp_path / "store.zarr"
    tree = {"/": _dataset(), "/ok": _dataset(), "/a\tb": _dataset()}
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    s3.put_tree(path, "store.zarr")
    url = f"s3://{BUCKET}/store.zarr"
    if not consolidated:
        with pytest.raises(RuntimeError, match="a\tb"):
            xr.open_datatree(url, engine="rustytree", storage_options=s3_options(s3))
        return
    actual = xr.open_datatree(url, engine="rustytree", storage_options=s3_options(s3))
    assert sorted(actual.groups) == sorted(xr.open_datatree(path, engine="zarr").groups)
    with pytest.raises(ValueError, match="a\tb"):
        actual.load()


def test_missing_store_names_the_key(s3: S3Stub, tmp_path: Path) -> None:
    s3.put_tree(_write(tmp_path / "store.zarr", TREE), "store.zarr")
    url = f"s3://{BUCKET}/missing.zarr"
    with pytest.raises(KeyError, match=f"no object {url}/zarr.json"):
        xr.open_datatree(url, engine="rustytree", storage_options=s3_options(s3))


def test_unusable_prefix_is_a_value_error(s3: S3Stub) -> None:
    with pytest.raises(ValueError, match="not a usable object key prefix"):
        xr.open_datatree(f"s3://{BUCKET}/a//b", engine="rustytree", storage_options=s3_options(s3))
    assert s3.requests == []


# ---- Requests of an open (#153) ---------------------------------------------


def _open_requests(s3: S3Stub, prefix: str, **kwargs: object) -> Counter[str]:
    """The requests of one `open_datatree` (or `open_dataset`, with
    `group=`) of the store at `prefix`: `get <key>` and `list <prefix>`, keys
    and prefixes relative to the store, with how many times each was sent."""
    s3.requests.clear()
    url = f"s3://{BUCKET}/{prefix}"
    if "group" in kwargs:
        xr.open_dataset(url, engine="rustytree", storage_options=s3_options(s3), **kwargs)
    else:
        xr.open_datatree(url, engine="rustytree", storage_options=s3_options(s3), **kwargs)
    return sent_requests(s3, prefix)


def _small(var: str = "t") -> xr.Dataset:
    return xr.Dataset({var: ("x", np.arange(3.0))}, coords={"x": [1, 2, 3]})


#: The requests of a default open of `{"/", "/g", "/g/in", "/h"}` and of an
#: `open_dataset(group="/g")`. Before #177 (measured on 4a1a9f6) the walk
#: listed every group twice and read each node's `zarr.json` again to open
#: it: unconsolidated, each array's three times and each group's four (the
#: root's twice). Since #177 each `zarr.json` is read once, and each group
#: is listed once. Since #199 an open of a store whose root holds
#: consolidated metadata reads the root's `zarr.json` and nothing else, and
#: an open of a group below the root reads the root's `zarr.json` first,
#: as zarr-python does. The open must cost no more.
OPEN_REQUESTS = {
    "tree consolidated": {"get zarr.json": 1, "get x/c/0": 1},
    "tree unconsolidated": {
        "get zarr.json": 1, "get t/zarr.json": 1, "get x/zarr.json": 1, "get x/c/0": 1,
        "list ": 1, "get g/zarr.json": 1, "get g/t/zarr.json": 1, "list g/": 1,
        "get g/in/zarr.json": 1, "get g/in/t/zarr.json": 1, "list g/in/": 1,
        "get h/zarr.json": 1, "get h/t/zarr.json": 1, "list h/": 1,
    },
    "group consolidated": {"get zarr.json": 1},
    "group unconsolidated": {
        "get zarr.json": 1,
        "get g/zarr.json": 1, "get g/t/zarr.json": 1, "get g/in/zarr.json": 1, "list g/": 1,
    },
}  # fmt: skip


@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
def test_an_open_sends_the_requests_it_sent(s3: S3Stub, tmp_path: Path, consolidated: bool) -> None:
    """The walk lists a group's children itself since #153, with the
    requests zarrs's listing sent, reads each node's metadata once since
    #177, and nothing but the root's below consolidated metadata since #199:
    an open of a store with no `__` name sends these requests."""
    tree = {"/": _small(), "/g": _small(), "/g/in": _small(), "/h": _small()}
    path = tmp_path / "store.zarr"
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    s3.put_tree(path, "store.zarr")
    kind = "consolidated" if consolidated else "unconsolidated"
    assert _open_requests(s3, "store.zarr") == OPEN_REQUESTS[f"tree {kind}"]
    assert _open_requests(s3, "store.zarr", group="/g") == OPEN_REQUESTS[f"group {kind}"]


@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
def test_reserved_names_cost_no_more_requests(
    s3: S3Stub, tmp_path: Path, consolidated: bool
) -> None:
    """A tree whose groups and arrays are named with `__` is opened with the
    requests of the same tree with ordinary names, name for name: the store
    rooted at such a node adds none."""
    sent = {}
    for mark in ("", "__"):
        tree = {
            "/": _small(f"{mark}t"),
            f"/{mark}g": _small(f"{mark}t"),
            f"/{mark}g/{mark}in": _small(f"{mark}t"),
        }
        path = tmp_path / f"store{mark}.zarr"
        xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
        s3.put_tree(path, path.name)
        opens = [
            {},
            {"lazy_indexes": True},
            {"group": f"/{mark}g"},
            {"group": f"/{mark}g/{mark}in"},
        ]
        sent[mark] = [_open_requests(s3, path.name, **kwargs) for kwargs in opens]
        if mark:
            sent[mark] = [
                Counter({request.replace("__", ""): n for request, n in requests.items()})
                for requests in sent[mark]
            ]
    assert sent["__"] == sent[""]
    assert all(sent[""]), sent
