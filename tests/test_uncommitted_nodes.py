"""Opens of a ``group=`` on an icechunk session with uncommitted changes (#178).

On a writable session, icechunk's `Session::list_nodes(group)` returns the
committed nodes under ``group`` and every uncommitted node of the session,
wherever it lies. The walk keeps only ``group`` and its descendants, so an
uncommitted node outside ``group`` neither fails the open nor is read. The
reference is `engine="zarr"` on the session's store: the same tree, groups
and datasets, value for value. Uncommitted nodes inside ``group`` (new,
deleted, edited) and nodes moved in or out of it in a rearrange session
show as they do there; a read-only session opens as before.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import icechunk
import pytest
import xarray as xr
import zarr

from rustytree._rustytree import open_datatree as walk
from rustytree.backend import _rust_source_and_options


def _array(group: zarr.Group, name: str, values: list[int], dim: str) -> None:
    array = group.create_array(name, shape=(len(values),), dtype="i4", dimension_names=[dim])
    array[:] = values


def _commit(repo: icechunk.Repository) -> None:
    """The committed layout: groups `/a`, `/a/c`, `/a/k`, `/b`, `/b/m`; a
    self-named coordinate `x` in `/a`, so the walk pre-fetches values."""
    session = repo.writable_session("main")
    root = zarr.group(session.store)
    a = root.create_group("a")
    _array(a, "x", [10, 20], "x")
    _array(a, "v", [1, 2], "x")
    _array(a.create_group("c"), "cv", [7, 8], "x")
    _array(a.create_group("k"), "kv", [9, 9], "x")
    _array(root.create_group("b").create_group("m"), "mv", [4, 4], "x")
    session.commit("init")


def _outside_group(root: zarr.Group) -> None:
    # A sibling whose name starts with the group's: `/ab` is not under `/a`.
    _array(root.create_group("ab"), "w", [3, 4], "y")


def _outside_array(root: zarr.Group) -> None:
    # A new array under a committed group outside `/a`: failed the open.
    _array(root["b"], "u", [5, 6], "z")


def _outside_nested(root: zarr.Group) -> None:
    _array(root.create_group("d").create_group("e"), "de", [1, 1], "q")


def _ancestor_arrays(root: zarr.Group) -> None:
    # New arrays in the ancestors of `/a/c` (`/a` and the root): failed an
    # open of `/a/c`.
    _array(root, "r", [0, 0], "w")
    _array(root["a"], "v2", [6, 6], "x")


def _inside(root: zarr.Group) -> None:
    _array(root["a"].create_group("n"), "nv", [5, 5], "x")
    _array(root["a/c"], "cw", [3, 3], "x")
    root["a"].attrs["edited"] = 1


def _inside_delete(root: zarr.Group) -> None:
    del root["a/k"]
    del root["a/v"]


def _everything(root: zarr.Group) -> None:
    for change in (_outside_group, _outside_array, _outside_nested, _ancestor_arrays, _inside):
        change(root)


#: Each scenario: the uncommitted changes made in a writable session, or
#: `None` for a read-only session.
SCENARIOS: dict[str, Callable[[zarr.Group], None] | None] = {
    "readonly": None,
    "outside-group": _outside_group,
    "outside-array": _outside_array,
    "outside-nested": _outside_nested,
    "ancestor-arrays": _ancestor_arrays,
    "inside": _inside,
    "inside-delete": _inside_delete,
    "everything": _everything,
}

#: Moves need a rearrange session, which takes no other change.
MOVES: dict[str, tuple[str, str]] = {
    "move-in": ("/b/m", "/a/m"),
    "move-in-deep": ("/b/m", "/a/c/m"),
    "move-out": ("/a/k", "/b/k"),
    "move-to-sibling": ("/b/m", "/ab"),
}

#: Other spellings of a group (`a`, `/a/`) are normalised before the walk
#: (`test_group_paths.py`); `test_uncommitted_group_opens_as_engine_zarr`
#: uses one.
GROUPS = ["/a", "/a/c", "/"]


def _session(tmp_path: Path, name: str) -> icechunk.Session:
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    _commit(repo)
    if name in MOVES:
        session = repo.rearrange_session("main")
        session.move(*MOVES[name])
        return session
    change = SCENARIOS[name]
    if change is None:
        return repo.readonly_session("main")
    session = repo.writable_session("main")
    change(zarr.open_group(session.store))
    return session


@pytest.fixture(scope="module", params=[*SCENARIOS, *MOVES])
def session(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> icechunk.Session:
    """One session per scenario, built once per module: the tests only
    read it."""
    return _session(tmp_path_factory.mktemp(request.param), request.param)


def _zarr_kwargs(**kwargs: Any) -> dict[str, Any]:
    return {"engine": "zarr", "consolidated": False, **kwargs}


@pytest.mark.parametrize("group", GROUPS)
def test_walk_returns_only_the_subtree(session: icechunk.Session, group: str) -> None:
    # The walk itself, before any Python filter: an uncommitted group
    # outside `group` (`/ab`, `/d`) is not returned, so it is not decoded
    # either.
    source, _ = _rust_source_and_options(session, None)
    walked = sorted(walk(source, group=group))
    theirs = xr.open_datatree(session.store, **_zarr_kwargs(group=group))
    expected = sorted(
        group if node.path == "/" else group.rstrip("/") + node.path for node in theirs.subtree
    )
    assert walked == expected


@pytest.mark.parametrize("group", GROUPS)
def test_open_datatree_matches_engine_zarr(session: icechunk.Session, group: str) -> None:
    # Without the ancestor merge, which engine="zarr" does not do.
    ours = xr.open_datatree(session, engine="rustytree", group=group, include_ancestor_coords=False)
    theirs = xr.open_datatree(session.store, **_zarr_kwargs(group=group))
    xr.testing.assert_identical(ours, theirs)


@pytest.mark.parametrize("group", GROUPS)
def test_open_datatree_default_keeps_the_subtree(session: icechunk.Session, group: str) -> None:
    # The default open also merges the ancestors' coordinates into the new
    # root; the tree has the groups engine="zarr" opens.
    ours = xr.open_datatree(session, engine="rustytree", group=group)
    theirs = xr.open_datatree(session.store, **_zarr_kwargs(group=group))
    assert sorted(node.path for node in ours.subtree) == sorted(
        node.path for node in theirs.subtree
    )


@pytest.mark.parametrize("group", GROUPS)
def test_open_groups_matches_engine_zarr(session: icechunk.Session, group: str) -> None:
    ours = xr.open_groups(session, engine="rustytree", group=group)
    theirs = xr.open_groups(session.store, **_zarr_kwargs(group=group))
    assert sorted(ours) == sorted(theirs)
    for key, dataset in theirs.items():
        xr.testing.assert_identical(ours[key], dataset)


@pytest.mark.parametrize("group", GROUPS)
def test_open_dataset_matches_engine_zarr(session: icechunk.Session, group: str) -> None:
    ours = xr.open_dataset(session, engine="rustytree", group=group)
    theirs = xr.open_dataset(session.store, **_zarr_kwargs(group=group))
    xr.testing.assert_identical(ours, theirs)


@pytest.mark.parametrize("group", ["/a/n", "a/n/"])
def test_uncommitted_group_opens_as_engine_zarr(tmp_path: Path, group: str) -> None:
    """A ``group=`` that exists only in the session's change set."""
    session = _session(tmp_path, "everything")
    ours = xr.open_datatree(session, engine="rustytree", group=group, include_ancestor_coords=False)
    xr.testing.assert_identical(ours, xr.open_datatree(session.store, **_zarr_kwargs(group=group)))


# ---- a `group=` that names an array or no node ------------------------------
#
# A `group=` that names an array raises `RuntimeError` from `open_datatree`
# and `open_groups` on every icechunk session, committed or not, and
# `KeyError` from `open_dataset`; a repository whose root node is an array
# fails every opener as before #178. These types differ from each other and from
# engine="zarr" (`ContainsArrayError`, `GroupNotFoundError`); aligning them is
# #191.


def _assert_array_group_errors(session: icechunk.Session, group: str) -> None:
    for open_ in (xr.open_datatree, xr.open_groups):
        with pytest.raises(RuntimeError, match=f"group '{group}' is an array, not a group"):
            open_(session, engine="rustytree", group=group)
    with pytest.raises(KeyError, match=f"group '{group}' not found"):
        xr.open_dataset(session, engine="rustytree", group=group)


@pytest.mark.parametrize(
    ("name", "arrays"),
    [("readonly", ["/a/v"]), ("everything", ["/a/v", "/a/v2"])],
    ids=["read-only", "writable"],
)
def test_group_naming_an_array_raises(tmp_path: Path, name: str, arrays: list[str]) -> None:
    # `/a/v` is committed, `/a/v2` uncommitted; both raised `RuntimeError`
    # before #178 too, with "arrays under /a have no parent group".
    session = _session(tmp_path, name)
    for group in arrays:
        _assert_array_group_errors(session, group)


def test_group_naming_an_array_under_an_uncommitted_group_raises(tmp_path: Path) -> None:
    # Before #178, `open_datatree` and `open_groups` raised `KeyError` here
    # ("not found"): the walk kept the uncommitted parent group.
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    _commit(repo)
    session = repo.writable_session("main")
    _array(zarr.open_group(session.store).create_group("n"), "w", [1, 2], "x")
    _assert_array_group_errors(session, "/n/w")


def test_group_naming_an_uncommitted_root_array_of_an_empty_repo_raises(tmp_path: Path) -> None:
    # Nothing committed; as above, `KeyError` before #178.
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    session = repo.writable_session("main")
    _array(zarr.group(session.store), "v", [1, 2], "x")
    _assert_array_group_errors(session, "/v")


@pytest.mark.parametrize("group", [None, "/"])
def test_root_array_store_raises_as_before(tmp_path: Path, group: str | None) -> None:
    # A repository whose root node is an array: every opener raises what it
    # raised before #178.
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "repo")))
    session = repo.writable_session("main")
    zarr.create_array(session.store, shape=(2,), dtype="i4", dimension_names=["x"])[:] = [1, 2]
    session.commit("root array")
    readonly = repo.readonly_session("main")
    kwargs = {} if group is None else {"group": group}
    for open_ in (xr.open_datatree, xr.open_groups, xr.open_dataset):
        with pytest.raises(RuntimeError, match="arrays under / have no parent group"):
            open_(readonly, engine="rustytree", **kwargs)
    with pytest.raises(RuntimeError, match="arrays under / have no parent group"):
        xr.open_datatree(readonly, engine="rustytree", group_filter="/*")


def test_group_naming_an_array_of_a_plain_store_raises(tmp_path: Path) -> None:
    path = str(tmp_path / "store.zarr")
    _array(zarr.open_group(path, mode="w", zarr_format=3).create_group("a"), "v", [1, 2], "x")
    for open_ in (xr.open_datatree, xr.open_groups, xr.open_dataset):
        with pytest.raises(RuntimeError, match="failed to open group /a/v"):
            open_(path, engine="rustytree", group="/a/v")


@pytest.mark.parametrize("name", ["readonly", "everything"])
def test_missing_group_raises_key_error(tmp_path: Path, name: str) -> None:
    session = _session(tmp_path, name)
    for open_ in (xr.open_datatree, xr.open_groups, xr.open_dataset):
        with pytest.raises(KeyError, match="group '/nope' not found"):
            open_(session, engine="rustytree", group="/nope")
