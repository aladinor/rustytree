"""`group=` is normalised the way `engine="zarr"` normalises it (issue #138).

zarr-python's `normalize_path` (`zarr/storage/_utils.py`) reads a backslash
as a separator, drops leading and trailing slashes, collapses `//` runs and
raises `ValueError` on a `.` or `..` segment. xarray's `open_datatree` first
joins the group onto `/` with `NodePath`, which drops a `.` segment written
with slashes, so `open_datatree(group="a/./b")` opens `/a/b` while
`open_dataset(group="a/./b")` raises. Every open here is compared with
`engine="zarr"` on the same store, and both are checked against the
expected outcome so a change on either side shows.
"""

from __future__ import annotations

import itertools
import sys
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import write_store
from xarray.core.treenode import NodePath
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.errors import ZarrUserWarning
from zarr.storage._utils import normalize_path

from rustytree.backend import _normalize_literal_group

Expected = str | type[ValueError]

#: Each group string with what `open_dataset` and `open_datatree` open
#: (an absolute path), or `ValueError`.
CASES: list[tuple[str, Expected, Expected]] = [
    ("/a/b", "/a/b", "/a/b"),
    ("a\\b", "/a/b", "/a/b"),
    ("/a\\b", "/a/b", "/a/b"),
    ("\\a\\b", "/a/b", "/a/b"),
    ("a\\b\\", "/a/b", "/a/b"),
    ("\\\\a\\b", "/a/b", "/a/b"),
    ("a\\\\b", "/a/b", "/a/b"),
    ("a\\b/c", "/a/b/c", "/a/b/c"),
    ("/a/b\\c", "/a/b/c", "/a/b/c"),
    ("a//b", "/a/b", "/a/b"),
    ("/a/b/", "/a/b", "/a/b"),
    ("//a/b", "/a/b", "/a/b"),
    ("///a", "/a", "/a"),
    ("", "/", "/"),
    ("/", "/", "/"),
    ("\\", "/", "/"),
    ("/\\", "/", "/"),
    ("\\\\", "/", "/"),
    ("//", "/", "/"),
    ("a/./b", ValueError, "/a/b"),
    ("./a/b", ValueError, "/a/b"),
    ("a/.", ValueError, "/a"),
    (".", ValueError, "/"),
    ("a\\.\\b", ValueError, ValueError),
    ("a/../a/b", ValueError, ValueError),
    ("a/b/..", ValueError, ValueError),
    ("..", ValueError, ValueError),
]

#: Group strings that name the root but are neither `""` nor `"/"`. On a
#: store with consolidated metadata, xarray hands them to
#: `zarr.Group.__getitem__` (it opens the root itself only for `""` and
#: `"/"`), which normalises them to `""` and looks `""` up as a child in the
#: consolidated metadata: `KeyError` (`open_datatree` first turns `"//"` into
#: `"/"`, so only `open_dataset` misses that one). Without consolidated
#: metadata the same call opens the root. rustytree follows zarr's path rule
#: and opens the root either way, so for these strings the reference is
#: `engine="zarr"` with `consolidated=False`.
ROOT_ALIASES_ZARR_MISSES_CONSOLIDATED = {"\\", "/\\", "\\\\", "//"}


def _reference_group(group: str, *, datatree: bool) -> Expected:
    """The group `engine="zarr"` opens for `group`: xarray's `NodePath`
    join on a tree open, then zarr-python's `normalize_path`."""
    if datatree and group:
        group = str(NodePath("/") / NodePath(group))
    try:
        return "/" + normalize_path(group)
    except ValueError:
        return ValueError


@pytest.mark.parametrize("datatree", [False, True], ids=["dataset", "datatree"])
def test_normalizer_matches_zarr_for_every_short_path(datatree: bool) -> None:
    """Every string of up to five characters from `a / \\ .` normalises as
    the reference does, or raises `ValueError` where it raises."""
    for length in range(6):
        for chars in itertools.product("a/\\.", repeat=length):
            group = "".join(chars)
            try:
                actual: Expected = _normalize_literal_group(group, datatree=datatree)
            except ValueError:
                actual = ValueError
            assert actual == _reference_group(group, datatree=datatree), group


@pytest.mark.parametrize(("group", "expected_dataset", "expected_datatree"), CASES)
def test_cases_table_matches_reference_rule(
    group: str, expected_dataset: Expected, expected_datatree: Expected
) -> None:
    """Guard on the table itself: the outcomes `CASES` expects are the
    reference rule's."""
    assert _reference_group(group, datatree=False) == expected_dataset
    assert _reference_group(group, datatree=True) == expected_datatree


def _dataset(title: str) -> xr.Dataset:
    return xr.Dataset({"t": ("x", np.arange(3.0))}, attrs={"title": title})


#: Each group holds a variable of its own, so opening the wrong one shows.
TREE = {
    "/": _dataset("root"),
    "/a": _dataset("a"),
    "/a/b": _dataset("a/b"),
    "/a/b/c": _dataset("a/b/c"),
    "/z": _dataset("z"),
}


@pytest.fixture(scope="module")
def plain_stores(tmp_path_factory: pytest.TempPathFactory) -> dict[bool, Path]:
    """`TREE` as a plain Zarr store, with and without consolidated
    metadata, written once per module (every test here only reads)."""
    root = tmp_path_factory.mktemp("group_paths")
    stores = {}
    for consolidated in (True, False):
        path = root / f"consolidated_{consolidated}.zarr"
        xr.DataTree.from_dict(TREE).to_zarr(path, zarr_format=3, consolidated=consolidated)
        stores[consolidated] = path
    return stores


@pytest.fixture(scope="module")
def icechunk_session(tmp_path_factory: pytest.TempPathFactory) -> icechunk.Session:
    """`TREE` in an Icechunk repository, as a read-only session."""
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path_factory.mktemp("group_paths_ic")))
    )
    session = repo.writable_session("main")
    xr.DataTree.from_dict(TREE).to_zarr(session.store, zarr_format=3, consolidated=False)
    session.commit("tree")
    return repo.readonly_session("main")


def _ids(cases: Sequence[tuple[str, Expected, Expected]]) -> list[str]:
    return [repr(case[0]) for case in cases]


OPENERS = pytest.mark.parametrize(
    "opener", [xr.open_dataset, xr.open_datatree], ids=["open_dataset", "open_datatree"]
)


def _assert_matches_engine_zarr(
    opener: Callable[..., xr.Dataset | xr.DataTree],
    zarr_source: object,
    rustytree_source: object,
    group: str,
    expected_dataset: Expected,
    expected_datatree: Expected,
    consolidated: bool,
) -> None:
    """`opener` with `group=` gives the same result on both engines, and
    that result is the expected one for `opener`."""
    expected = expected_datatree if opener is xr.open_datatree else expected_dataset
    zarr_kwargs = {"engine": "zarr", "group": group, "consolidated": consolidated}
    if expected is ValueError:
        with pytest.raises(ValueError, match=r"'\.' or '\.\.'"):
            opener(zarr_source, **zarr_kwargs)
        with pytest.raises(ValueError, match=r"'\.' or '\.\.'"):
            opener(rustytree_source, engine="rustytree", group=group)
        return

    reference = opener(zarr_source, **zarr_kwargs).load()
    assert reference.attrs["title"] == TREE[expected].attrs["title"]
    actual = opener(rustytree_source, engine="rustytree", group=group)
    xr.testing.assert_identical(actual.load(), reference)


@OPENERS
@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
@pytest.mark.parametrize(("group", "expected_dataset", "expected_datatree"), CASES, ids=_ids(CASES))
def test_plain_store_group_matches_engine_zarr(
    plain_stores: dict[bool, Path],
    group: str,
    expected_dataset: Expected,
    expected_datatree: Expected,
    consolidated: bool,
    opener: Callable[..., xr.Dataset | xr.DataTree],
) -> None:
    path = plain_stores[consolidated]
    _assert_matches_engine_zarr(
        opener,
        path,
        str(path),
        group,
        expected_dataset,
        expected_datatree,
        consolidated=consolidated and group not in ROOT_ALIASES_ZARR_MISSES_CONSOLIDATED,
    )


#: A subset of `CASES` for Icechunk, one per rule.
ICECHUNK_CASES = [
    case for case in CASES if case[0] in {"a\\b", "\\a\\b", "//a/b", "a/./b", "a/b/..", "\\"}
]


@OPENERS
@pytest.mark.parametrize(
    ("group", "expected_dataset", "expected_datatree"), ICECHUNK_CASES, ids=_ids(ICECHUNK_CASES)
)
def test_icechunk_session_group_matches_engine_zarr(
    icechunk_session: icechunk.Session,
    group: str,
    expected_dataset: Expected,
    expected_datatree: Expected,
    opener: Callable[..., xr.Dataset | xr.DataTree],
) -> None:
    _assert_matches_engine_zarr(
        opener,
        icechunk_session.store,
        icechunk_session,
        group,
        expected_dataset,
        expected_datatree,
        consolidated=False,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="Windows file names cannot hold a backslash")
@pytest.mark.parametrize("with_nested", [True, False], ids=["nested-a-b", "no-nested-a-b"])
def test_literal_backslash_name_is_reached_through_the_tree(
    tmp_path: Path, with_nested: bool
) -> None:
    """A node whose name holds a backslash (written by renaming its
    directory: zarr-python cannot write one) is listed in the tree and
    selected by `group_filter`, but `group=` reads the backslash as a
    separator, as `engine="zarr"` does: it opens the nested `a/b`, or is
    missing. Unconsolidated only: zarr-python's `consolidate_metadata` does
    not record such a name as one node, so neither engine lists it there."""
    tree = {"/": _dataset("root"), "/ab": _dataset("literal")}
    if with_nested:
        tree |= {"/a": _dataset("a"), "/a/b": _dataset("a/b")}
    path = tmp_path / "store.zarr"
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=False)
    (path / "ab").rename(path / "a\\b")

    dt = xr.open_datatree(str(path), engine="rustytree")
    assert dt["a\\b"].attrs["title"] == "literal"

    filtered = xr.open_datatree(str(path), engine="rustytree", group_filter="/a\\b")
    assert sorted(filtered.groups) == ["/", "/a\\b"]
    assert filtered["a\\b"].attrs["title"] == "literal"

    for opener in (xr.open_dataset, xr.open_datatree):
        if with_nested:
            reference = opener(path, engine="zarr", group="a\\b", consolidated=False)
            assert reference.attrs["title"] == "a/b"
            actual = opener(str(path), engine="rustytree", group="a\\b")
            xr.testing.assert_identical(actual.load(), reference.load())
        else:
            # zarr-python's `GroupNotFoundError` is a `FileNotFoundError`;
            # rustytree's absent group stays a `KeyError`.
            with pytest.raises(FileNotFoundError):
                opener(path, engine="zarr", group="a\\b", consolidated=False)
            with pytest.raises(KeyError, match="/a/b"):
                opener(str(path), engine="rustytree", group="a\\b")


def _write_backslash_store(root: zarr.Group, with_nested: bool) -> None:
    """Write a group literally named `a\\b`, beside a nested `a/b` if asked.

    zarr-python cannot create such a name, so the group is written as `x` and
    its keys are moved through the store, which takes them as they are."""
    paths = ["x", "a/b"] if with_nested else ["x"]
    for value, path in enumerate(paths, start=1):
        group = root.create_group(path)
        group.create_array("v", shape=(1,), dtype="i4", dimension_names=["k"])[:] = value
    for key in ("zarr.json", "v/zarr.json", "v/c/0"):
        buffer = sync(root.store.get(f"x/{key}", default_buffer_prototype()))
        sync(root.store.set(f"a\\b/{key}", buffer))
    del root["x"]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows file names cannot hold a backslash")
@pytest.mark.parametrize("with_nested", [False, True], ids=["no-nested-a-b", "nested-a-b"])
@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
def test_literal_backslash_name_on_a_full_tree_open(
    tmp_path: Path, kind: str, with_nested: bool
) -> None:
    """Without consolidated metadata a full-tree open lists a node named
    `a\\b` under that name, where `engine="zarr"` leaves it out, or fails when
    a nested `a/b` exists. The difference is kept on purpose (#183): the node
    exists and its data is readable."""
    path, zarr_source = write_store(
        kind, tmp_path, lambda root: _write_backslash_store(root, with_nested)
    )

    dt = xr.open_datatree(path, engine="rustytree")
    values = {n.path: n["v"].values.tolist() if "v" in n else None for n in dt.subtree}
    nested = {"/a": None, "/a/b": [2]} if with_nested else {}
    assert values == {"/": None, "/a\\b": [1], **nested}

    changed = (
        'engine="zarr" no longer treats a backslash name as before: update this test '
        "and the `group=` section of docs/usage/groups.md (#183)"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            reference = xr.open_datatree(zarr_source, engine="zarr", consolidated=False)
        except KeyError as error:
            assert with_nested and error.args == ("b",), f"{changed}; it raised {error!r}"
            return
    assert not with_nested and reference.groups == ("/",), (
        f"{changed}; it opened {reference.groups}"
    )
    messages = [str(w.message) for w in caught if issubclass(w.category, ZarrUserWarning)]
    assert any("is not recognized as a component of a Zarr hierarchy" in m for m in messages), (
        f"{changed}; it warned {messages}"
    )
