"""`lazy_indexes=True`: indexes that read their coordinate on first use (#103).

The default open pre-fetches every 1-D self-named coordinate and xarray builds
a `PandasIndex` for each. With `lazy_indexes=True` the open reads no
coordinate: each dimension coordinate gets a `LazyIndex`, which reads its
coordinate the first time an operation needs real index values.

The `x` coordinate of `multilevel_zarr_store` (4 float64 values at the root,
inherited by `volume_a` and its sweeps) shows up in `track_raw_indexing_calls`
as shape `(4,)`.
"""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from xarray.indexes import PandasIndex

import rustytree
from rustytree import LazyIndex, to_pandas_indexes
from rustytree import _rustytree
from rustytree.backend import RustytreeBackendEntrypoint

X_SHAPE = (4,)
AZIMUTH_SHAPE = (8,)


def _reads(touched: list[tuple], shape: tuple[int, ...]) -> list[tuple]:
    """Lazy-backend reads of arrays with ``shape``."""
    return [t for t in touched if t[0] == shape]


def _open_lazy(store: Path) -> xr.DataTree:
    """Open ``store`` with ``lazy_indexes=True``."""
    return xr.open_datatree(str(store), engine="rustytree", lazy_indexes=True)


def _open_default(store: Path) -> xr.DataTree:
    """Open ``store`` with the default (eager) indexes."""
    return xr.open_datatree(str(store), engine="rustytree")


@pytest.fixture
def two_coord_store(multilevel_zarr_store: Path) -> Path:
    """`multilevel_zarr_store` plus an `azimuth` dimension coordinate (8 float64
    values) on `/volume_a/sweep_0`, so a test can tell which coordinate a
    `.sel` reads."""
    sweep = zarr.open_group(str(multilevel_zarr_store), path="volume_a/sweep_0", mode="r+")
    sweep.create_array(
        "azimuth",
        shape=AZIMUTH_SHAPE,
        dtype="float64",
        chunks=AZIMUTH_SHAPE,
        dimension_names=("azimuth",),
    )[:] = np.arange(0.0, 360.0, 45.0)
    return multilevel_zarr_store


# -- keyword plumbing ----------------------------------------------------------


@pytest.fixture
def rust_open_kwargs(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Record the keyword arguments of every Rust `open_datatree` call."""
    calls: list[dict] = []
    original = _rustytree.open_datatree

    def spy(source: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return original(source, **kwargs)

    monkeypatch.setattr(_rustytree, "open_datatree", spy)
    return calls


def test_eager_coords_is_passed_only_for_lazy_indexes(
    multilevel_zarr_store: Path, rust_open_kwargs: list[dict]
) -> None:
    _open_default(multilevel_zarr_store)
    xr.open_dataset(str(multilevel_zarr_store), engine="rustytree")
    assert rust_open_kwargs and all("eager_coords" not in kw for kw in rust_open_kwargs)

    rust_open_kwargs.clear()
    _open_lazy(multilevel_zarr_store)
    xr.open_dataset(str(multilevel_zarr_store), engine="rustytree", lazy_indexes=True)
    xr.open_datatree(
        str(multilevel_zarr_store), engine="rustytree", group="volume_a", lazy_indexes=True
    )
    # Subtree open: one walk plus one ancestor open of "/".
    assert len(rust_open_kwargs) == 4
    assert all(kw["eager_coords"] is False for kw in rust_open_kwargs)


def test_lazy_indexes_is_a_declared_parameter() -> None:
    assert "lazy_indexes" in RustytreeBackendEntrypoint.open_dataset_parameters
    assert "eager_coords" not in RustytreeBackendEntrypoint.open_dataset_parameters


def test_exports() -> None:
    assert rustytree.LazyIndex is LazyIndex
    assert rustytree.to_pandas_indexes is to_pandas_indexes
    assert {"LazyIndex", "to_pandas_indexes"} <= set(rustytree.__all__)


# -- AC 1: the default open is unchanged ----------------------------------------


def test_default_open_builds_pandas_indexes(multilevel_zarr_store: Path) -> None:
    dt = _open_default(multilevel_zarr_store)
    assert type(dt.to_dataset().xindexes["x"]) is PandasIndex
    assert type(dt["volume_a"].to_dataset().xindexes["x"]) is PandasIndex
    ds = xr.open_dataset(str(multilevel_zarr_store), engine="rustytree")
    assert type(ds.xindexes["x"]) is PandasIndex


# -- AC 2: opening, repr and isel read nothing ----------------------------------


def test_lazy_open_repr_and_isel_read_no_coordinate(
    two_coord_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    dt = _open_lazy(two_coord_store)

    dim_coords = 0
    for node in dt.subtree:
        ds = node.to_dataset()
        for name, coord in ds.coords.items():
            if coord.dims == (name,):
                dim_coords += 1
                assert isinstance(ds.xindexes[name], LazyIndex)
                assert not ds.xindexes[name].loaded
    assert dim_coords == 5  # x at all four nodes, azimuth on sweep_0

    repr(dt)
    dt._repr_html_()
    ds = dt["volume_a/sweep_0"].to_dataset()
    repr(ds)
    ds.isel(x=slice(1, 3), azimuth=slice(0, 4))

    assert not any(index.loaded for index in ds.xindexes.values())
    assert track_raw_indexing_calls == []


# -- AC 3: sel matches the default open and reads once --------------------------


@pytest.mark.parametrize(
    ("indexers", "kwargs"),
    [
        ({"x": 2.0}, {}),
        ({"x": 2.2}, {"method": "nearest"}),
        ({"x": slice(1.0, 3.0)}, {}),
    ],
    ids=["exact", "nearest", "slice"],
)
def test_sel_matches_default_and_reads_only_the_selected_coordinate(
    two_coord_store: Path,
    track_raw_indexing_calls: list[tuple],
    indexers: dict,
    kwargs: dict,
) -> None:
    expected = _open_default(two_coord_store)["volume_a/sweep_0"].to_dataset()
    track_raw_indexing_calls.clear()

    ds = _open_lazy(two_coord_store)["volume_a/sweep_0"].to_dataset()
    got = ds.sel(indexers, **kwargs)

    # Checked before the comparison below, which reads every variable.
    assert ds.xindexes["x"].loaded
    assert not ds.xindexes["azimuth"].loaded
    assert track_raw_indexing_calls == [(X_SHAPE, np.dtype("float64"))]
    xr.testing.assert_equal(got, expected.sel(indexers, **kwargs))


def test_repeated_sel_reads_no_further_coordinate(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    dt = _open_lazy(multilevel_zarr_store)
    ds = dt["volume_a"].to_dataset()
    ds.sel(x=2.0)
    reads = len(track_raw_indexing_calls)
    assert reads == 1

    ds.sel(x=1.0)
    ds.sel(x=2.2, method="nearest")
    ds.sel(x=slice(1.0, 3.0))
    # The parent shares the index, so it does not read again either.
    dt.to_dataset().sel(x=3.0)
    # The Dataset's coordinate and the index share one cached read.
    ds["x"].values
    ds["x"].values
    assert len(track_raw_indexing_calls) == reads


# -- AC 4: isel slices the labels and keeps or drops the index ------------------


def test_isel_slices_labels_without_loading(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    ds = _open_lazy(multilevel_zarr_store).to_dataset()

    sliced = ds.isel(x=slice(1, 3))
    assert isinstance(sliced.xindexes["x"], LazyIndex)
    assert not sliced.xindexes["x"].loaded
    assert track_raw_indexing_calls == []
    # Regression: returning the pre-selection variables gave all 4 labels.
    np.testing.assert_array_equal(sliced["x"].values, [1.0, 2.0])
    assert not sliced.xindexes["x"].loaded

    assert "x" not in ds.isel(x=0).xindexes
    assert "x" not in ds.isel(x=xr.Variable((), 0)).xindexes


def test_isel_with_array_indexers(multilevel_zarr_store: Path) -> None:
    ds = _open_lazy(multilevel_zarr_store).to_dataset()

    picked = ds.isel(x=[0, 3])
    assert isinstance(picked.xindexes["x"], LazyIndex)
    np.testing.assert_array_equal(picked["x"].values, [0.0, 3.0])

    redim = ds.isel(x=xr.Variable("y", [0, 1]))
    assert "x" not in redim.xindexes


def test_isel_after_load_returns_a_loaded_lazy_index(multilevel_zarr_store: Path) -> None:
    ds = _open_lazy(multilevel_zarr_store).to_dataset()
    ds.sel(x=1.0)
    sliced = ds.isel(x=slice(2, 4))
    assert type(sliced.xindexes["x"]) is LazyIndex
    assert sliced.xindexes["x"].loaded
    np.testing.assert_array_equal(sliced["x"].values, [2.0, 3.0])


# -- AC 5: an inherited coordinate shares one index -----------------------------


def test_inherited_coordinate_is_one_index_object(multilevel_zarr_store: Path) -> None:
    dt = _open_lazy(multilevel_zarr_store)
    root_index = dt.to_dataset().xindexes["x"]
    assert dt["volume_a"].to_dataset().xindexes["x"] is root_index
    assert dt["volume_a/sweep_0"].to_dataset().xindexes["x"] is root_index
    assert dt["volume_a/sweep_1"].to_dataset().xindexes["x"] is root_index


# -- AC 6: objects derived from one lazy open align and concat ------------------


def test_objects_from_one_lazy_open_align_and_concat(multilevel_zarr_store: Path) -> None:
    lazy = _open_lazy(multilevel_zarr_store)["volume_a"].to_dataset()
    default = _open_default(multilevel_zarr_store)["volume_a"].to_dataset()

    before = lazy.isel(x=slice(0, 3))  # sliced while x is unread
    lazy.sel(x=2.0)
    after = lazy.isel(x=slice(1, 4))  # sliced after x was read
    assert not before.xindexes["x"].loaded
    assert after.xindexes["x"].loaded

    left, right = xr.align(before, after, join="inner")
    assert type(left.xindexes["x"]) is LazyIndex
    np.testing.assert_array_equal(left["x"].values, [1.0, 2.0])
    np.testing.assert_array_equal(right["temp"].values, [1.0, 2.0])

    outer, _ = xr.align(before, after, join="outer")
    np.testing.assert_array_equal(outer["x"].values, default["x"].values)

    stacked = xr.concat([before.isel(x=slice(0, 1)), after], dim="x")
    assert type(stacked.xindexes["x"]) is LazyIndex
    xr.testing.assert_equal(stacked, default)

    total = before + after
    np.testing.assert_array_equal(total["temp"].values, [2.0, 4.0])


# -- AC 7: mixing with PandasIndex objects, and the way out ---------------------


def test_mixed_alignment_limitation_and_to_pandas_indexes(multilevel_zarr_store: Path) -> None:
    lazy = _open_lazy(multilevel_zarr_store)["volume_a"].to_dataset()
    default = _open_default(multilevel_zarr_store)["volume_a"].to_dataset()

    # Equal labels align across index types; a needed join does not.
    xr.align(lazy, default, join="exact")
    xr.align(lazy, default, join="inner")
    with pytest.raises(xr.AlignmentError, match="conflicting indexes"):
        xr.align(lazy, default.isel(x=slice(1, 4)), join="inner")
    assert lazy.equals(default)
    assert not lazy.identical(default)

    converted = to_pandas_indexes(lazy)
    assert type(converted.xindexes["x"]) is PandasIndex
    assert converted.identical(default)
    left, right = xr.align(converted, default.isel(x=slice(1, 4)), join="inner")
    np.testing.assert_array_equal(left["x"].values, [1.0, 2.0, 3.0])
    xr.testing.assert_identical(left, right)


def test_to_pandas_indexes_keeps_attrs_and_passes_through(multilevel_zarr_store: Path) -> None:
    lazy = _open_lazy(multilevel_zarr_store).to_dataset()
    lazy["x"].attrs["units"] = "km"
    converted = to_pandas_indexes(lazy)
    assert converted["x"].attrs == {"units": "km"}

    default = _open_default(multilevel_zarr_store).to_dataset()
    assert to_pandas_indexes(default) is default


# -- AC 8: open_dataset and a literal group= subtree open -----------------------


def test_open_dataset_with_lazy_indexes(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    ds = xr.open_dataset(str(multilevel_zarr_store), engine="rustytree", lazy_indexes=True)
    assert isinstance(ds.xindexes["x"], LazyIndex)
    assert not ds.xindexes["x"].loaded
    assert track_raw_indexing_calls == []
    assert float(ds.sel(x=3.0)["x"]) == 3.0


def test_group_subtree_open_with_lazy_indexes(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    expected = _open_default(multilevel_zarr_store)["volume_a"].to_dataset(inherit="all_coords")
    track_raw_indexing_calls.clear()

    dt = xr.open_datatree(
        str(multilevel_zarr_store), engine="rustytree", group="volume_a", lazy_indexes=True
    )
    root = dt.to_dataset()
    index = root.xindexes["x"]
    assert isinstance(index, LazyIndex)
    assert not index.loaded
    assert dt["sweep_0"].to_dataset().xindexes["x"] is index
    assert track_raw_indexing_calls == []

    xr.testing.assert_equal(root.sel(x=2.0), expected.sel(x=2.0))
    assert index.loaded


# -- AC 9: pickle --------------------------------------------------------------


def test_lazy_dataset_from_icechunk_survives_pickle(multilevel_icechunk_repo: Path) -> None:
    storage = icechunk.local_filesystem_storage(str(multilevel_icechunk_repo))
    store = icechunk.Repository.open(storage).readonly_session("main").store
    ds = xr.open_datatree(store, engine="rustytree", lazy_indexes=True)["volume_a"].to_dataset()

    revived = pickle.loads(pickle.dumps(ds))
    assert isinstance(revived.xindexes["x"], LazyIndex)
    assert not revived.xindexes["x"].loaded
    np.testing.assert_array_equal(revived.sel(x=2.0)["temp"].values, 2.0)

    # A loaded index pickles too.
    ds.sel(x=1.0)
    revived = pickle.loads(pickle.dumps(ds))
    assert revived.xindexes["x"].loaded
    np.testing.assert_array_equal(revived.sel(x=3.0)["temp"].values, 3.0)


# -- rule 6: the index methods themselves ---------------------------------------


def _lazy_x_index(store: Path) -> LazyIndex:
    """The unloaded root `x` index of a fresh lazy open of ``store``."""
    return _open_lazy(store).to_dataset().xindexes["x"]


def test_non_reading_methods(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    index = _lazy_x_index(multilevel_zarr_store)

    assert index.copy() is index
    assert index.copy(deep=True) is index
    assert copy.copy(index) is index
    assert copy.deepcopy(index) is index
    assert index.rename({}, {}) is index
    assert index.rename({"other": "y"}, {"other": "y"}) is index
    assert index.equals(index)
    assert "not loaded" in repr(index)
    assert "not loaded" in index._repr_inline_(80)
    (var,) = index.create_variables().values()
    assert var.dims == ("x",)
    assert not index.loaded
    assert track_raw_indexing_calls == []


def test_index_returning_methods_return_lazy_indexes(multilevel_zarr_store: Path) -> None:
    index = _lazy_x_index(multilevel_zarr_store)
    other = _lazy_x_index(multilevel_zarr_store)
    pandas = _open_default(multilevel_zarr_store).to_dataset().xindexes["x"]

    results = {
        "rename": index.rename({"x": "y"}, {"x": "y"}),
        "join": index.join(other, how="outer"),
        "roll": index.roll({"x": 1}),
        "getitem": index[1:3],
        "isel": index.isel({"x": slice(0, 2)}),
        "concat": LazyIndex.concat([index, other], "x"),
    }
    for name, result in results.items():
        assert type(result) is LazyIndex, name
        assert result.loaded, name

    assert results["rename"].to_pandas_index().name == "y"
    np.testing.assert_array_equal(results["roll"].to_pandas_index(), [3.0, 0.0, 1.0, 2.0])
    np.testing.assert_array_equal(results["getitem"].to_pandas_index(), [1.0, 2.0])
    assert len(results["concat"].to_pandas_index()) == 8

    assert index.equals(other)
    assert index.equals(pandas)
    assert index.equals(pandas, exclude=frozenset())
    assert not index.equals(results["getitem"])
    assert not index.equals(object())  # type: ignore[arg-type]
    assert index.reindex_like(pandas)["x"].tolist() == [0, 1, 2, 3]


# -- copies and renames behave as on a default open -----------------------------


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_deep_copy_owns_its_coordinate_attrs_and_encoding(
    multilevel_zarr_store: Path, lazy_indexes: bool
) -> None:
    ds = xr.open_dataset(str(multilevel_zarr_store), engine="rustytree", lazy_indexes=lazy_indexes)
    ds["x"].attrs["units"] = "m"

    cp = ds.copy(deep=True)
    assert cp.variables["x"] is not ds.variables["x"]
    cp["x"].attrs["units"] = "km"
    cp["x"].encoding["marker"] = 1
    assert ds["x"].attrs == {"units": "m"}
    assert "marker" not in ds["x"].encoding

    # The copy's own attrs carry on to what is derived from it.
    assert cp.copy(deep=True)["x"].attrs == {"units": "km"}
    assert cp.isel(x=slice(1, 3))["x"].attrs == {"units": "km"}
    if lazy_indexes:
        assert not ds.xindexes["x"].loaded


# -- a lazily indexed coordinate is read-only, as on a default open (rule 11) ---

_WRITES = {
    "setitem": lambda ds: ds["x"].__setitem__(0, 99.0),
    "values": lambda ds: ds["x"].values.__setitem__(0, 99.0),
}
_WRITE_TARGETS = {
    "original": lambda dt, ds: ds,
    "deep-copy": lambda dt, ds: ds.copy(deep=True),
    "copy.deepcopy": lambda dt, ds: copy.deepcopy(ds),
    "inheriting-node": lambda dt, ds: dt["volume_a/sweep_0"].to_dataset(),
    "isel": lambda dt, ds: ds.isel(x=slice(0, 3)),
}
_STATES = ["unread", "values-read", "index-loaded"]


def _prepare(ds: xr.Dataset, state: str) -> None:
    """Read nothing, read the coordinate through ``.values``, or load the index."""
    if state == "values-read":
        ds["x"].values
    elif state == "index-loaded":
        ds.sel(x=1.0)


def _write_raises(write: Any, target: xr.Dataset) -> type[Exception] | None:
    """The exception type ``write(target)`` raises, or None if it succeeds."""
    try:
        write(target)
    except (TypeError, ValueError) as exc:
        return type(exc)
    return None


def _labels(dt: xr.DataTree, ds: xr.Dataset, target: xr.Dataset) -> dict[str, list[float]]:
    """The `x` labels every object of one open shows, and the original's index."""
    return {
        "original": ds["x"].values.tolist(),
        "original index": ds.xindexes["x"].to_pandas_index().tolist(),
        "root": dt.to_dataset()["x"].values.tolist(),
        "child": dt["volume_a"].to_dataset()["x"].values.tolist(),
        "target": target["x"].values.tolist(),
        "target index": target.xindexes["x"].to_pandas_index().tolist(),
    }


@pytest.mark.parametrize("write", list(_WRITES))
@pytest.mark.parametrize("target", list(_WRITE_TARGETS))
@pytest.mark.parametrize("state", _STATES)
def test_coordinate_is_read_only_as_on_a_default_open(
    multilevel_zarr_store: Path, state: str, target: str, write: str
) -> None:
    outcomes = {}
    for lazy_indexes in (False, True):
        dt = xr.open_datatree(
            str(multilevel_zarr_store), engine="rustytree", lazy_indexes=lazy_indexes
        )
        ds = dt.to_dataset()
        _prepare(ds, state)
        obj = _WRITE_TARGETS[target](dt, ds)
        outcomes[lazy_indexes] = (_write_raises(_WRITES[write], obj), _labels(dt, ds, obj))

    raised, labels = outcomes[True]
    assert raised is not None
    assert outcomes[True] == outcomes[False]
    assert labels["original"] == labels["original index"] == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("target", list(_WRITE_TARGETS))
def test_refused_write_reads_nothing(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple], target: str
) -> None:
    dt = _open_lazy(multilevel_zarr_store)
    obj = _WRITE_TARGETS[target](dt, dt.to_dataset())
    with pytest.raises(TypeError, match="cannot be modified"):
        obj["x"][0] = 99.0
    assert not obj.xindexes["x"].loaded
    assert track_raw_indexing_calls == []


@pytest.mark.parametrize("state", _STATES)
def test_shallow_variable_copy_is_read_only(multilevel_zarr_store: Path, state: str) -> None:
    # `Variable.copy` re-wraps the cache in a plain `MemoryCachedArray`, so the
    # array under it must refuse the write too.
    dt = _open_lazy(multilevel_zarr_store)
    ds = dt.to_dataset()
    _prepare(ds, state)
    for write in (lambda da: da.__setitem__(0, 99.0), lambda da: da.values.__setitem__(0, 99.0)):
        with pytest.raises((TypeError, ValueError)):
            write(ds["x"].copy(deep=False))
    assert ds["x"].values.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert ds.xindexes["x"].to_pandas_index().tolist() == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("protocol", [4, 5])
def test_revived_coordinate_stays_read_only(multilevel_icechunk_repo: Path, protocol: int) -> None:
    # Pickle protocol 4 drops numpy's writeable flag from the cached read.
    storage = icechunk.local_filesystem_storage(str(multilevel_icechunk_repo))
    store = icechunk.Repository.open(storage).readonly_session("main").store
    ds = xr.open_datatree(store, engine="rustytree", lazy_indexes=True)["volume_a"].to_dataset()
    ds["x"].values

    revived = pickle.loads(pickle.dumps(ds, protocol=protocol))
    assert not revived.xindexes["x"].loaded
    with pytest.raises(TypeError, match="cannot be modified"):
        revived["x"][0] = 99.0
    with pytest.raises(ValueError, match="read-only"):
        revived["x"].values[0] = 99.0
    assert revived.xindexes["x"].to_pandas_index().tolist() == [0.0, 1.0, 2.0, 3.0]


def test_assign_coords_replaces_a_lazily_indexed_coordinate(multilevel_zarr_store: Path) -> None:
    lazy = _open_lazy(multilevel_zarr_store)["volume_a"].to_dataset()
    default = _open_default(multilevel_zarr_store)["volume_a"].to_dataset()

    def edit(ds: xr.Dataset) -> xr.Dataset:
        return ds.assign_coords(x=ds["x"].values + 10.0)

    xr.testing.assert_identical(edit(lazy), edit(default))
    xr.testing.assert_identical(edit(to_pandas_indexes(lazy)), edit(default))
    assert lazy["x"].values.tolist() == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("load_first", [False, True], ids=["unloaded", "loaded"])
def test_rename_vars_then_rename_dims_matches_default(
    multilevel_zarr_store: Path, load_first: bool
) -> None:
    def chain(ds: xr.Dataset) -> xr.Dataset:
        if load_first:
            ds.sel(x=1.0)
        return ds.rename_vars(x="z").rename_dims(x="w")

    expected = chain(_open_default(multilevel_zarr_store)["volume_a"].to_dataset())
    got = chain(_open_lazy(multilevel_zarr_store)["volume_a"].to_dataset())

    assert type(got.xindexes["z"]) is LazyIndex
    assert got.xindexes["z"].materialize().dim == expected.xindexes["z"].dim == "w"
    xr.testing.assert_equal(got.sel(z=2.0), expected.sel(z=2.0))


# -- limitation: reindex to new labels and a PandasIndex-first concat -----------


@pytest.mark.parametrize(
    "reindex",
    [
        lambda ds: ds.reindex(x=[1.0, 2.0]),
        lambda ds: ds.reindex(x=[0.0, 7.0], fill_value=-1.0),
        lambda ds: ds.reindex(x=[1.2], method="nearest"),
        lambda ds: ds["temp"].reindex(x=[1.0, 2.0]),
        lambda ds: ds.reindex_like(xr.Dataset(coords={"x": [1.0, 2.0]})),
    ],
    ids=["subset", "new-labels", "nearest", "dataarray", "reindex_like"],
)
def test_reindex_to_new_labels_raises_until_to_pandas_indexes(
    multilevel_zarr_store: Path, reindex: Any
) -> None:
    lazy = _open_lazy(multilevel_zarr_store)["volume_a"].to_dataset()
    default = _open_default(multilevel_zarr_store)["volume_a"].to_dataset()

    # xarray builds a PandasIndex from the new labels, which then conflicts.
    with pytest.raises(xr.AlignmentError, match="conflicting indexes"):
        reindex(lazy)
    xr.testing.assert_identical(reindex(to_pandas_indexes(lazy)), reindex(default))


def test_reindex_within_one_lazy_open_works(multilevel_zarr_store: Path) -> None:
    lazy = _open_lazy(multilevel_zarr_store)["volume_a"].to_dataset()
    default = _open_default(multilevel_zarr_store)["volume_a"].to_dataset()

    xr.testing.assert_equal(lazy.reindex(x=[0.0, 1.0, 2.0, 3.0]), default)
    xr.testing.assert_equal(
        lazy.reindex_like(lazy.isel(x=slice(1, 3))), default.isel(x=slice(1, 3))
    )


def test_mixed_concat_along_the_index_depends_on_order(multilevel_zarr_store: Path) -> None:
    lazy = _open_lazy(multilevel_zarr_store)["volume_a"].to_dataset()
    default = _open_default(multilevel_zarr_store)["volume_a"].to_dataset()
    head, tail = slice(0, 2), slice(2, 4)

    # LazyIndex.concat resolves both kinds of index when a lazy object is first.
    stacked = xr.concat([lazy.isel(x=head), default.isel(x=tail)], dim="x")
    assert type(stacked.xindexes["x"]) is LazyIndex
    xr.testing.assert_equal(stacked, default)

    # PandasIndex.concat, used when a PandasIndex-indexed object is first, does not.
    with pytest.raises(AttributeError, match="'LazyIndex' object has no attribute 'dim'"):
        xr.concat([default.isel(x=head), lazy.isel(x=tail)], dim="x")
    stacked = xr.concat([default.isel(x=head), to_pandas_indexes(lazy.isel(x=tail))], dim="x")
    xr.testing.assert_identical(stacked, default)


# -- a child's own copy of an ancestor's coordinate is read at open -------------


def test_child_copy_of_ancestor_coordinate_is_read_at_open(
    tmp_path: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    path = tmp_path / "dup.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    child = root.create_group("child")
    for group in (root, child):
        group.create_array(
            "x", shape=X_SHAPE, dtype="float64", chunks=X_SHAPE, dimension_names=("x",)
        )[:] = np.arange(4.0)
    child.create_array("w", shape=X_SHAPE, dtype="float64", chunks=X_SHAPE, dimension_names=("x",))[
        :
    ] = 1.0
    track_raw_indexing_calls.clear()

    dt = _open_lazy(path)

    # DataTree checks that the child's `x` matches the parent's, which compares
    # two different LazyIndex objects and so reads both copies.
    assert track_raw_indexing_calls == [(X_SHAPE, np.dtype("float64"))] * 2
    assert dt.to_dataset().xindexes["x"].loaded


def test_child_copy_of_ancestor_coordinate_in_a_group_open(
    tmp_path: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    path = tmp_path / "dup.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    child = root.create_group("child")
    for group in (root, child):
        group.create_array(
            "x", shape=X_SHAPE, dtype="float64", chunks=X_SHAPE, dimension_names=("x",)
        )[:] = np.arange(4.0)
    track_raw_indexing_calls.clear()

    # A one-node subtree has no parent/child check; the reads come from the
    # merge of the ancestor's Dataset, which `include_ancestor_coords=False`
    # skips.
    xr.open_datatree(str(path), engine="rustytree", group="child", lazy_indexes=True)
    assert track_raw_indexing_calls == [(X_SHAPE, np.dtype("float64"))] * 2

    track_raw_indexing_calls.clear()
    xr.open_datatree(
        str(path),
        engine="rustytree",
        group="child",
        lazy_indexes=True,
        include_ancestor_coords=False,
    )
    assert track_raw_indexing_calls == []
