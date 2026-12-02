"""Pickling whole trees: a loaded tree pickles on every store, mode and open.

Every Dataset rustytree opens has a closer, which xarray keeps on each
DataTree node. It used to be a method bound to the group's store adapter,
whose node dict holds the group's array handles, so pickling a tree pickled
the handles too: a loaded tree of a local store raised (those handles refuse
to be pickled) and an Icechunk tree carried them a second time. The closer
is now a plain function that references nothing.
"""

from __future__ import annotations

import io
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr


def _layout(root: zarr.Group) -> None:
    """`/` with `x`, `/a` with `y`, `/a/b` with `z`: every group has its own
    dimension coordinate, and a variable along it."""
    a = root.create_group("a")
    for group, dim, size in ((root, "x", 4), (a, "y", 3), (a.create_group("b"), "z", 2)):
        coord = group.create_array(dim, shape=(size,), dtype="float64", dimension_names=(dim,))
        coord[:] = np.arange(size) + 0.5
        data = group.create_array(
            f"v_{dim}", shape=(size,), dtype="float32", dimension_names=(dim,)
        )
        data[:] = np.arange(size)


@pytest.fixture(params=["zarr", "icechunk"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    """A local Zarr v3 directory, or a local Icechunk repository's session store."""
    if request.param == "zarr":
        path = tmp_path / "store.zarr"
        _layout(zarr.create_group(store=str(path), zarr_format=3))
        return str(path)
    storage = icechunk.local_filesystem_storage(str(tmp_path / "repo"))
    session = icechunk.Repository.create(storage).writable_session("main")
    _layout(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("init")
    return icechunk.Repository.open(storage).readonly_session("main").store


def _pickle_counting(obj: Any) -> tuple[bytes, Counter[str]]:
    """``obj`` pickled, and the type names of every object the pickle holds."""
    seen: Counter[str] = Counter()

    class Counting(pickle.Pickler):
        def persistent_id(self, value: Any) -> None:
            seen[type(value).__name__] += 1

    buffer = io.BytesIO()
    Counting(buffer, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
    return buffer.getvalue(), seen


_OPENS = {
    "default": {},
    "lazy": {"lazy_indexes": True},
    "group-default": {"group": "a"},
    "group-lazy": {"group": "a", "lazy_indexes": True},
}


@pytest.mark.parametrize("open_kwargs", list(_OPENS))
def test_loaded_tree_pickles_without_the_store(store: Any, open_kwargs: str) -> None:
    loaded = xr.open_datatree(store, engine="rustytree", **_OPENS[open_kwargs]).load()
    blob, held = _pickle_counting(loaded)
    assert held["_RustyDataStore"] == 0
    assert held["ZarrsArrayHandle"] == 0
    xr.testing.assert_identical(pickle.loads(blob), loaded)


@pytest.mark.parametrize("open_kwargs", list(_OPENS))
def test_unloaded_tree_pickles_its_arrays_once(tmp_path: Path, open_kwargs: str) -> None:
    """An unloaded Icechunk tree pickles (issue #44) with each array handle
    held by its variable only, and reads the same values once revived."""
    storage = icechunk.local_filesystem_storage(str(tmp_path / "repo"))
    session = icechunk.Repository.create(storage).writable_session("main")
    _layout(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("init")
    store = icechunk.Repository.open(storage).readonly_session("main").store

    dt = xr.open_datatree(store, engine="rustytree", **_OPENS[open_kwargs])
    blob, held = _pickle_counting(dt)
    assert held["_RustyDataStore"] == 0
    xr.testing.assert_identical(pickle.loads(blob).load(), dt.load())


def test_unloaded_tree_of_a_local_store_still_raises_the_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "store.zarr"
    _layout(zarr.create_group(store=str(path), zarr_format=3))
    dt = xr.open_datatree(str(path), engine="rustytree", lazy_indexes=True)
    with pytest.raises(ValueError, match="not picklable.*icechunk Session"):
        pickle.dumps(dt)


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_closing_a_tree_twice_is_safe(store: Any, lazy_indexes: bool) -> None:
    from rustytree.backend import _close_nothing

    dt = xr.open_datatree(store, engine="rustytree", lazy_indexes=lazy_indexes)
    assert {node._close for node in dt.subtree} == {_close_nothing}
    dt.close()
    dt.close()
    assert all(node._close is None for node in dt.subtree)
