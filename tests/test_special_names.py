"""Group and array names with non-ASCII or reserved characters (issue #123),
and names starting with `__` (issue #153).

A plain Zarr directory store names each node's directory literally. Before
the fix, rustytree's local store percent-encoded the key of a name holding a
non-ASCII character or one of `% # [ ] { } ^ ~ * ? | < > " `` ` and so looked
for a file that does not exist: with consolidated metadata at the root the
open raised `KeyError`, otherwise the group or variable was left out of the
tree with no error. Every open here is compared with `engine="zarr"`.

The Zarr v3 specification reserves the `__` prefix of node names, and zarrs
refuses such a node path, so a group or array named so was left out (a child
of the root, unconsolidated) or failed the open (anywhere else, and on
icechunk). zarr-python reads them, and xarray writes one: a variable named
`None` is stored as the array `__values__` (`NONE_VAR_NAME`), which
`engine="zarr"` reads back as `None`.
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr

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
    "none_var_name": "__values__",
    "reserved_prefix": "__foo",
    "reserved_prefix_only": "__",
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
    control character. When such a node exists, reading it must fail and
    name it; the open must neither report the node as missing (`KeyError`)
    nor return a smaller tree. With consolidated metadata the open reads no
    node's own metadata (#199): it opens the tree `engine="zarr"` opens, and
    the read of the node's chunks fails with `ValueError` at load. These
    layouts give the node no dimension coordinate of its own (its `x` is
    the root's): one it has is read at open, and fails there
    (`test_a_control_character_dimension_coordinate_fails_at_open`)."""
    tree, group = _layout(kind, "a\tb")
    path = _write_plain(tmp_path / "store.zarr", tree, consolidated)
    expected = xr.open_datatree(path, engine="zarr")
    assert sorted(expected.groups) == sorted(xr.DataTree.from_dict(tree).groups)

    if consolidated:
        actual = xr.open_datatree(str(path), engine="rustytree")
        assert sorted(actual.groups) == sorted(expected.groups)
        with pytest.raises(ValueError, match="a\tb"):
            actual.load()
        one = xr.open_dataset(str(path), engine="rustytree", group=group)
        assert sorted(one.variables) == sorted(
            xr.open_dataset(path, engine="zarr", group=group).variables
        )
        with pytest.raises(ValueError, match="a\tb"):
            one.load()
        return
    with pytest.raises(RuntimeError, match="a\tb"):
        xr.open_datatree(str(path), engine="rustytree")
    with pytest.raises(RuntimeError, match="a\tb"):
        xr.open_dataset(str(path), engine="rustytree", group=group)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows file names cannot hold a tab")
@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy_indexes"])
@pytest.mark.parametrize("where", ["group", "coordinate"])
def test_a_control_character_dimension_coordinate_fails_at_open(
    tmp_path: Path, where: str, lazy_indexes: bool, consolidated: bool
) -> None:
    """A dimension coordinate the local store cannot address: one of a group
    whose name holds a tab, or one whose own name does. `engine="zarr"`
    opens it. With consolidated metadata (#199) the tree comes from the map,
    and the open's pre-fetch of the coordinate fails with the read's
    `ValueError`; with `lazy_indexes=True` nothing is read at open, and the
    load fails. Without it, listing the node's parent fails the open with
    `RuntimeError`."""
    data = xr.Dataset({"t": ("y", np.arange(3.0))}, coords={"y": [10, 20, 30]})
    if where == "group":
        tree = {"/": xr.Dataset(), "/a\tb": data}
    else:
        tree = {"/": xr.Dataset(), "/ok": data.rename(y="a\tb")}
    path = _write_plain(tmp_path / "store.zarr", tree, consolidated)
    expected = xr.open_datatree(path, engine="zarr").load()
    assert sorted(expected.groups) == sorted(xr.DataTree.from_dict(tree).groups)

    def open_() -> xr.DataTree:
        return xr.open_datatree(str(path), engine="rustytree", lazy_indexes=lazy_indexes)

    if not consolidated:
        with pytest.raises(RuntimeError, match="a\tb"):
            open_()
    elif lazy_indexes:
        tree_ = open_()
        assert sorted(tree_.groups) == sorted(expected.groups)
        with pytest.raises(ValueError, match="a\tb"):
            tree_.load()
    else:
        with pytest.raises(ValueError, match="a\tb"):
            open_()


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


# ---- Names starting with `__` (#153) ---------------------------------------

#: Where each kind of store is written, as `(what rustytree opens, what
#: engine="zarr" opens, engine="zarr"'s keyword arguments)`.
STORE_KINDS = ["consolidated", "unconsolidated", "icechunk"]


def _write_any(tmp_path: Path, kind: str, write) -> tuple[object, object, dict]:
    """Write a store of `kind` by calling `write` with a zarr-python store
    or path; return what each engine opens."""
    if kind == "icechunk":
        repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path)))
        session = repo.writable_session("main")
        write(session.store, consolidated=False)
        session.commit("reserved names")
        return str(tmp_path), repo.readonly_session("main").store, {"consolidated": False}
    path = tmp_path / "store.zarr"
    write(path, consolidated=kind == "consolidated")
    return str(path), path, {}


def _two_depths(store: object, consolidated: bool) -> None:
    """The same `__` names at the root and in `/c`, with different data, so
    a read through the wrong prefix returns the other node's values."""
    xr.DataTree.from_dict(
        {
            "/": xr.Dataset({"__x": ("x", [1.0, 2.0, 3.0])}, coords={"x": [4, 5, 6]}),
            "/c": xr.Dataset({"__x": ("x", [10.0, 20.0, 30.0]), "o": ("x", [7, 8, 9])}),
            "/__g": xr.Dataset({"v": ("y", [1, 2])}, coords={"y": [0.5, 1.5]}),
            "/c/__g": xr.Dataset({"v": ("y", [70, 80, 90])}, coords={"y": [5.0, 6.0, 7.0]}),
        }
    ).to_zarr(store, zarr_format=3, consolidated=consolidated)


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy_indexes"])
@pytest.mark.parametrize("kind", STORE_KINDS)
def test_same_reserved_names_at_two_depths(tmp_path: Path, kind: str, lazy_indexes: bool) -> None:
    source, reference, zarr_kwargs = _write_any(tmp_path, kind, _two_depths)
    # A lazy index is another type of index over the same values.
    same = xr.testing.assert_equal if lazy_indexes else xr.testing.assert_identical

    expected = xr.open_datatree(reference, engine="zarr", **zarr_kwargs)
    actual = xr.open_datatree(source, engine="rustytree", lazy_indexes=lazy_indexes)
    assert sorted(actual.groups) == ["/", "/__g", "/c", "/c/__g"]
    same(actual.load(), expected.load())
    # Not vacuous: the two nodes of each name hold different data.
    assert actual["__x"].values.tolist() == [1.0, 2.0, 3.0]
    assert actual["c"]["__x"].values.tolist() == [10.0, 20.0, 30.0]

    for group in ("/", "/c", "/__g", "/c/__g"):
        one = xr.open_dataset(source, engine="rustytree", group=group, lazy_indexes=lazy_indexes)
        expected_one = xr.open_dataset(reference, engine="zarr", group=group, **zarr_kwargs)
        same(one.load(), expected_one.load())
    assert xr.open_dataset(source, engine="rustytree", group="/c/__g")["v"].values.tolist() == [
        70,
        80,
        90,
    ]


@pytest.mark.parametrize("kind", STORE_KINDS)
def test_open_groups_reads_reserved_names_as_engine_zarr(tmp_path: Path, kind: str) -> None:
    """`xr.open_groups` (#172) returns the `__` groups and variables at both
    depths as `engine="zarr"` does."""
    source, reference, zarr_kwargs = _write_any(tmp_path, kind, _two_depths)
    expected = xr.open_groups(reference, engine="zarr", **zarr_kwargs)
    actual = xr.open_groups(source, engine="rustytree")
    assert sorted(actual) == sorted(expected) == ["/", "/__g", "/c", "/c/__g"]
    for group, dataset in expected.items():
        xr.testing.assert_identical(actual[group].load(), dataset.load())
    assert actual["/c/__g"]["v"].values.tolist() == [70, 80, 90]
    assert actual["/c"]["__x"].values.tolist() == [10.0, 20.0, 30.0]


def _sharded(store: object, consolidated: bool) -> None:
    """A sharded array `__s` at the root and in `/c`, with different data."""
    root = zarr.open_group(store, mode="w", zarr_format=3)
    for group, offset in ((root, 0), (root.create_group("c"), 1000)):
        arr = group.create_array(
            "__s",
            shape=(24, 6),
            chunks=(2, 6),
            shards=(12, 6),
            dtype="int32",
            fill_value=-1,
            dimension_names=("t", "x"),
        )
        arr[:22] = np.arange(22 * 6, dtype="int32").reshape(22, 6) + offset
    if consolidated:
        zarr.consolidate_metadata(store)


@pytest.mark.parametrize("kind", STORE_KINDS)
def test_sharded_reserved_arrays_read_as_engine_zarr(tmp_path: Path, kind: str) -> None:
    """Reads of part of a shard (one inner chunk, several, across shards,
    stepped, an unwritten inner chunk) go through the store rooted at the
    array, its shard index included."""
    source, reference, zarr_kwargs = _write_any(tmp_path, kind, _sharded)
    selections = [{"t": 5}, {"t": slice(3, 7)}, {"t": slice(10, 14)}, {"t": slice(None, None, 5)}]
    selections += [{"t": slice(21, 24)}, {}]
    read = {}
    for group in ("/", "/c"):
        actual = xr.open_dataset(source, engine="rustytree", group=group, cache=False)["__s"]
        expected = xr.open_dataset(reference, engine="zarr", group=group, **zarr_kwargs)["__s"]
        for selection in selections * 2:  # twice: the second reads with the kept indexes
            got, want = actual.isel(selection).values, expected.isel(selection).values
            assert got.tobytes() == want.tobytes(), (group, selection)
        read[group] = actual.values
    assert read["/c"][0, 0] == 1000 and read["/"][0, 0] == 0
    assert read["/"][23, 0] == -1


@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
def test_none_variable_written_by_xarray(tmp_path: Path, consolidated: bool) -> None:
    """xarray stores a variable named `None` as the array `__values__` and
    reads it back as `None`; so does rustytree, at the root and in a group,
    and `drop_variables` drops it by the same name as `engine="zarr"`."""
    path = tmp_path / "store.zarr"
    kwargs = {"zarr_format": 3, "consolidated": consolidated}
    xr.Dataset({None: ("x", [1.0, 2.0]), "o": ("x", [5, 6])}).to_zarr(path, **kwargs)
    xr.Dataset({None: ("y", [3.0, 4.0, 5.0])}).to_zarr(path, group="g", mode="a", **kwargs)
    assert (path / "__values__" / "zarr.json").is_file()
    assert (path / "g" / "__values__" / "zarr.json").is_file()

    expected = xr.open_datatree(path, engine="zarr")
    for lazy_indexes in (False, True):
        actual = xr.open_datatree(str(path), engine="rustytree", lazy_indexes=lazy_indexes)
        xr.testing.assert_identical(actual.load(), expected.load())
    assert actual["g"].dataset[None].values.tolist() == [3.0, 4.0, 5.0]
    one = xr.open_dataset(str(path), engine="rustytree", group="/g")
    xr.testing.assert_identical(one.load(), xr.open_dataset(path, engine="zarr", group="/g"))

    for drop in (["__values__"], [None]):
        want = xr.open_datatree(path, engine="zarr", drop_variables=drop)
        got = xr.open_datatree(str(path), engine="rustytree", drop_variables=drop)
        xr.testing.assert_identical(got.load(), want.load())
        want_one = xr.open_dataset(path, engine="zarr", drop_variables=drop)
        got_one = xr.open_dataset(str(path), engine="rustytree", drop_variables=drop)
        xr.testing.assert_identical(got_one.load(), want_one.load())
        assert (None in got_one.variables) == (drop != [None])


def test_errors_name_the_reserved_path(tmp_path: Path) -> None:
    """An error about a node opened through its rooted store names the
    node's own path, not the `/` it has in that store."""
    path = tmp_path / "store.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=3)
    root.create_group("c").create_array("__x", shape=(2,), dtype="f8")
    metadata = path / "c" / "__x" / "zarr.json"
    broken = metadata.read_text().replace('"name": "bytes"', '"name": "no-such-codec"')
    metadata.write_text(broken)

    with pytest.raises(RuntimeError, match="failed to open array /c/__x: "):
        xr.open_datatree(str(path), engine="rustytree")
    with pytest.raises(RuntimeError, match="failed to open group /__nope during walk: "):
        (path / "__nope").mkdir()
        (path / "__nope" / "zarr.json").write_text("{}")
        xr.open_datatree(str(path), engine="rustytree", group="/__nope")


def test_zarr_v2_metadata_under_a_reserved_name_is_refused_as_under_any(tmp_path: Path) -> None:
    """A directory below a v3 root holding Zarr v2 group metadata is refused
    by a tree open, naming it, whether or not its name starts with `__`.
    zarrs skipped a `__` directory unread, so before the fix the open went
    on without it; rustytree now reads it as it reads any other directory.
    (`engine="zarr"` ignores v2 metadata in a v3 tree under either name.)"""
    outcomes = {}
    for name in ["x", "__x"]:
        path = tmp_path / name / "store.zarr"
        root = zarr.open_group(path, mode="w", zarr_format=3)
        root.create_array("v", shape=(2,), dtype="f8", dimension_names=["d"])[:] = [1.0, 2.0]
        (path / name).mkdir()
        (path / name / ".zgroup").write_text('{"zarr_format": 2}')
        with pytest.raises(NotImplementedError) as refused:
            xr.open_datatree(str(path), engine="rustytree")
        outcomes[name] = (
            str(refused.value).replace(f"/{name}.", "/<name>."),
            xr.open_dataset(str(path), engine="rustytree"),
        )
    assert "found Zarr v2 group metadata at /<name>." in outcomes["x"][0]
    assert outcomes["__x"][0] == outcomes["x"][0]
    xr.testing.assert_identical(outcomes["__x"][1], outcomes["x"][1])
