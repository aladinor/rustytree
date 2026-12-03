"""Group and array names with non-ASCII or reserved characters (issue #123).

A plain Zarr directory store names each node's directory literally. Before
the fix, rustytree's local store percent-encoded the key of a name holding a
non-ASCII character or one of `% # [ ] { } ^ ~ * ? | < > " `` ` and so looked
for a file that does not exist: with consolidated metadata at the root the
open raised `KeyError`, otherwise the group or variable was left out of the
tree with no error. Every open here is compared with `engine="zarr"`.
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import icechunk
import numpy as np
import pytest
import xarray as xr

#: One name per class of character. `%C3%A9` is a literal name, not an
#: encoded `é`; `x#1` is the form `LocalFileSystem` treats specially in file
#: names (an upload in progress).
NAMES = {
    "nfc": unicodedata.normalize("NFC", "é"),
    "nfd": unicodedata.normalize("NFD", "é"),
    "cjk": "日本",
    "brackets": "a[b]",
    "star": "s*",
    "question": "q?",
    "caret": "c^d",
    "percent": "p%q",
    "literal_escape": "%C3%A9",
    "hash": "x#y",
    "hash_digits": "x#1",
    "tilde": "t~u",
    "braces": "k{l}",
    "quote": 'a"b',
    "angle": "a<b>",
    "pipe": "a|b",
    "backtick": "a`b",
    "space_plus": "a b+c",
}


def _dataset(var: str = "t") -> xr.Dataset:
    return xr.Dataset(
        {var: ("x", np.arange(3.0)), "other": ("x", np.array([4, 5, 6]))},
        coords={"x": [10, 20, 30]},
        attrs={"title": var},
    )


def _layout(kind: str, name: str) -> tuple[dict[str, xr.Dataset], str]:
    """The tree to write and the group that holds `name`."""
    if kind == "group":
        return {"/": _dataset(), "/ok": _dataset(), f"/{name}": _dataset()}, f"/{name}"
    if kind == "nested":
        return {"/": _dataset(), f"/ok/{name}": _dataset(), f"/ok/{name}/in": _dataset()}, (
            f"/ok/{name}"
        )
    return {"/": _dataset(), "/ok": _dataset(name)}, "/ok"


def _write_plain(path: Path, tree: dict[str, xr.Dataset], consolidated: bool) -> Path:
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    return path


@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
@pytest.mark.parametrize("kind", ["group", "nested", "array"])
@pytest.mark.parametrize("name", list(NAMES.values()), ids=list(NAMES))
def test_plain_store_matches_engine_zarr(
    tmp_path: Path, name: str, kind: str, consolidated: bool
) -> None:
    tree, group = _layout(kind, name)
    path = _write_plain(tmp_path / "store.zarr", tree, consolidated)

    expected = xr.open_datatree(path, engine="zarr")
    actual = xr.open_datatree(str(path), engine="rustytree")
    assert sorted(actual.groups) == sorted(expected.groups)
    xr.testing.assert_identical(actual.load(), expected.load())

    one = xr.open_dataset(str(path), engine="rustytree", group=group)
    expected_one = xr.open_dataset(path, engine="zarr", group=group)
    xr.testing.assert_identical(one.load(), expected_one.load())


@pytest.mark.parametrize("name", list(NAMES.values()), ids=list(NAMES))
def test_icechunk_repository_matches_engine_zarr(tmp_path: Path, name: str) -> None:
    """Guard: icechunk keys never went through the local file mapping, and
    must keep reading these names."""
    tree = {"/": _dataset(), f"/{name}": _dataset(name)}
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path)))
    session = repo.writable_session("main")
    xr.DataTree.from_dict(tree).to_zarr(session.store, zarr_format=3, consolidated=False)
    session.commit("names")

    store = repo.readonly_session("main").store
    expected = xr.open_datatree(store, engine="zarr", consolidated=False)
    actual = xr.open_datatree(str(tmp_path), engine="rustytree")
    xr.testing.assert_identical(actual.load(), expected.load())


@pytest.mark.skipif(sys.platform == "win32", reason="Windows file names cannot hold a tab")
@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
@pytest.mark.parametrize("kind", ["group", "nested", "array"])
def test_existing_control_character_name_is_a_clear_error(
    tmp_path: Path, kind: str, consolidated: bool
) -> None:
    """`object_store`'s local store cannot address a name holding an ASCII
    control character. When such a node exists, the open must fail and name
    it; it must neither report the node as missing (`KeyError`) nor return a
    smaller tree."""
    tree, group = _layout(kind, "a\tb")
    path = _write_plain(tmp_path / "store.zarr", tree, consolidated)
    assert sorted(xr.open_datatree(path, engine="zarr").groups) == sorted(
        xr.DataTree.from_dict(tree).groups
    )

    with pytest.raises(RuntimeError, match="a\tb"):
        xr.open_datatree(str(path), engine="rustytree")
    with pytest.raises(RuntimeError, match="a\tb"):
        xr.open_dataset(str(path), engine="rustytree", group=group)


@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
@pytest.mark.parametrize(
    "group",
    ["/nope\tx", "/a\nb", "/é-absent", "/a[b-absent", "/nope\x00x", "/ok/a\x00b"],
)
def test_absent_name_is_a_key_error(tmp_path: Path, group: str, consolidated: bool) -> None:
    """A group that does not exist is a `KeyError`, as with `engine="zarr"`,
    whatever characters its name holds."""
    tree = {"/": _dataset(), "/ok": _dataset()}
    path = _write_plain(tmp_path / "store.zarr", tree, consolidated)
    if "\x00" in group and not consolidated:
        # zarr-python's local store raises `ValueError: embedded null byte`
        # for a NUL in a key, so `engine="zarr"` gives no `KeyError` to
        # compare with here; rustytree still reports the group missing.
        with pytest.raises(ValueError, match="null byte"):
            xr.open_dataset(path, engine="zarr", group=group)
    else:
        with pytest.raises(KeyError):
            xr.open_dataset(path, engine="zarr", group=group)

    with pytest.raises(KeyError):
        xr.open_dataset(str(path), engine="rustytree", group=group)
    with pytest.raises(KeyError):
        xr.open_datatree(str(path), engine="rustytree", group=group)
