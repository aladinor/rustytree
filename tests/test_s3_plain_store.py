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
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, s3_options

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
    actual = xr.open_datatree(url, engine="rustytree", storage_options=s3_options(s3))
    assert sorted(actual.groups) == sorted(expected.groups)
    xr.testing.assert_identical(actual.load(), expected.load())

    group = f"/nest/{name}"
    one = xr.open_dataset(url, engine="rustytree", group=group, storage_options=s3_options(s3))
    expected_one = xr.open_dataset(path, engine="zarr", group=group)
    xr.testing.assert_identical(one.load(), expected_one.load())

    # Each name goes on the wire encoded once, as S3 decodes it.
    wire = urllib.parse.quote(name, safe="")
    root = f"/{BUCKET}/{prefix}/" if prefix else f"/{BUCKET}/"
    assert f"GET {root}{wire}/zarr.json HTTP/1.1" in s3.requests, s3.requests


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
    """S3 can hold a key with a tab, `object_store` cannot address one: the
    open must fail naming it, never drop the group or call it missing."""
    path = tmp_path / "store.zarr"
    tree = {"/": _dataset(), "/ok": _dataset(), "/a\tb": _dataset()}
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    s3.put_tree(path, "store.zarr")
    with pytest.raises(RuntimeError, match="a\tb"):
        xr.open_datatree(
            f"s3://{BUCKET}/store.zarr", engine="rustytree", storage_options=s3_options(s3)
        )


def test_missing_store_names_the_key(s3: S3Stub, tmp_path: Path) -> None:
    s3.put_tree(_write(tmp_path / "store.zarr", TREE), "store.zarr")
    url = f"s3://{BUCKET}/missing.zarr"
    with pytest.raises(KeyError, match=f"no object {url}/zarr.json"):
        xr.open_datatree(url, engine="rustytree", storage_options=s3_options(s3))


def test_unusable_prefix_is_a_value_error(s3: S3Stub) -> None:
    with pytest.raises(ValueError, match="not a usable object key prefix"):
        xr.open_datatree(f"s3://{BUCKET}/a//b", engine="rustytree", storage_options=s3_options(s3))
    assert s3.requests == []
