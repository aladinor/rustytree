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
import shutil
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import dask.array as da
import dask.base
import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from xarray.core import indexing
from xarray.indexes import PandasIndex

import rustytree
from rustytree import LazyIndex, to_pandas_indexes
from rustytree import _rustytree
from rustytree._index import (
    _as_key,
    _as_positions_array,
    _LazyIndexingAdapter,
    _LazyIndexVariable,
    _LazyLabels,
    lazy_indexed_coordinates,
    unindexed_coordinate,
)
from rustytree.backend import (
    RustytreeBackendEntrypoint,
    _close_nothing,
    _unindex_shadowed_coordinates,
)

X_SHAPE = (4,)
AZIMUTH_SHAPE = (8,)


def _reads(touched: list[tuple], shape: tuple[int, ...]) -> list[tuple]:
    """Lazy-backend reads of arrays with ``shape``."""
    return [t for t in touched if t[0] == shape]


def _open(store: Path, lazy_indexes: bool, **kwargs: Any) -> xr.DataTree:
    """Open ``store`` as a DataTree, with or without ``lazy_indexes``."""
    return xr.open_datatree(str(store), engine="rustytree", lazy_indexes=lazy_indexes, **kwargs)


def _open_lazy(store: Path) -> xr.DataTree:
    """Open ``store`` with ``lazy_indexes=True``."""
    return _open(store, True)


def _open_default(store: Path) -> xr.DataTree:
    """Open ``store`` with the default (eager) indexes."""
    return _open(store, False)


def _open_icechunk(repo: Path, lazy_indexes: bool) -> xr.Dataset:
    """`/volume_a` of a fresh icechunk read-only session of ``repo``."""
    storage = icechunk.local_filesystem_storage(str(repo))
    store = icechunk.Repository.open(storage).readonly_session("main").store
    dt = xr.open_datatree(store, engine="rustytree", lazy_indexes=lazy_indexes)
    return dt["volume_a"].to_dataset()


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


# -- coordinate kinds ------------------------------------------------------------
#
# The positional-selection tests run for a float64 coordinate and for every kind
# of string coordinate: a fixed-width `<U` one; a small vlen one, which a default
# open pre-fetches in the walk; and a vlen one too large for that pre-fetch (over
# 4096 values). With `lazy_indexes=True` none of them is read at open, and both
# vlen ones are declared and read as `StringDType`, as with `engine="zarr"`. The
# comparison matrix at the end of the file runs every kind,
# including CF times in two non-standard calendars, which decode to cftime dates
# and are skipped where cftime is not installed (`_kind_store`).

# More values than a default open pre-fetches for a vlen string coordinate.
_BIG_VLEN = np.array([f"s{i:04d}" for i in range(5000)], dtype=object)

_KINDS: dict[str, tuple[Any, Any, dict[str, str]]] = {
    "float64": ("float64", np.array([0.0, 1.0, 2.0, 3.0]), {}),
    "int32": ("int32", np.array([5, 6, 7, 8], dtype=np.int32), {}),
    "cf-datetime": ("int64", np.array([0, 1, 2, 3]), {"units": "hours since 2020-01-01"}),
    "cftime-noleap": (
        "int64",
        np.array([0, 1, 2, 3]),
        {"units": "days since 2000-01-01", "calendar": "noleap"},
    ),
    "cftime-360_day": (
        "int64",
        np.array([0, 1, 2, 3]),
        {"units": "days since 2000-01-01", "calendar": "360_day"},
    ),
    "fixed-width-str": ("<U3", np.array(["a", "bb", "ccc", "d"]), {}),
    "vlen-str": (str, np.array(["aa", "b", "ccc", "dd"], dtype=object), {}),
    "big-vlen-str": (str, _BIG_VLEN, {}),
    "bool": ("bool", np.array([True, False, False, True]), {}),
    "length-1": ("float64", np.array([7.0]), {}),
    "length-0": ("float64", np.array([], dtype=np.float64), {}),
    "cf-timedelta": (
        "int64",
        np.array([1, 2, 3, 4]),
        {"units": "hours", "dtype": "timedelta64[ns]"},
    ),
    # A standard-calendar CF time decodes to `datetime64` or to cftime dates by
    # all its values. A reference date `datetime64[ns]` cannot hold, with dates
    # in 2000, which decode to `datetime64`: default time decoding cannot tell
    # the dtype from metadata, so xarray reads the first and last values at
    # open, also on a lazy open. An in-range reference with a date in 3095,
    # which makes every date decode to cftime (the 2nd and 3rd alone would
    # decode to `datetime64`): default time decoding infers `datetime64[ns]`
    # from metadata and the read raises (`tests/test_time_decoding.py`), so it
    # is opened with xarray's data inference (`_KIND_OPEN_KWARGS`). Both need
    # cftime (xarray decodes any date after a year-1 reference through it).
    "cf-datetime-old-reference": (
        "int64",
        np.array([730120, 730121, 730122, 730123]),
        {"units": "days since 0001-01-01"},
    ),
    "cf-datetime-past-2262": (
        "int64",
        np.array([0, 1, 2, 400000]),
        {"units": "days since 2000-01-01"},
    ),
    # A CF time decoded with a `time_unit` coarser than its values need
    # (`_KIND_OPEN_KWARGS`): xarray moves to a finer resolution when a value
    # needs it (3.5 s or 1.5 s needs `ms`), which it decides from every value it
    # decodes, while the dtype before the read is the coarser one. For the
    # timedelta that dtype comes from the units; for the datetime, opened with
    # a caller's coder (`infer_dtype="data"`), from the first and last values,
    # which here fit the coarser unit.
    "cf-timedelta-coarse-unit": ("float64", np.array([0, 1, 2, 3.5]), {"units": "seconds"}),
    "cf-datetime-coarse-unit": (
        "float64",
        np.array([0, 1.5, 2, 3]),
        {"units": "seconds since 2000-01-01"},
    ),
}
# Open keywords of the kinds that need them, on every open compared.
_KIND_OPEN_KWARGS: dict[str, dict[str, Any]] = {
    "cf-datetime-past-2262": {"decode_times": xr.coders.CFDatetimeCoder(infer_dtype="data")},
    "cf-timedelta-coarse-unit": {
        "decode_timedelta": xr.coders.CFTimedeltaCoder(time_unit="s", decode_via_units=True)
    },
    "cf-datetime-coarse-unit": {"decode_times": xr.coders.CFDatetimeCoder(time_unit="s")},
}
# Kinds whose kind of dates depends on cftime.
_CFTIME_KINDS = {"cf-datetime-old-reference", "cf-datetime-past-2262"}
# Kinds whose dtype before the read is a prediction that differs from a default
# open's (``docs/usage.md``, *Lazy indexes*).
_PREDICTED_KINDS = {"cf-timedelta-coarse-unit", "cf-datetime-coarse-unit"}
_POSITIONAL_KINDS = ["float64", "fixed-width-str", "vlen-str", "big-vlen-str"]


def _kind_store(tmp_path: Path, kind: str) -> Path:
    """A root `x` coordinate of ``kind`` (`_KINDS`) and a group `child` with a
    float64 variable `v` along it, which the child inherits `x` for. A kind
    that decodes to cftime dates, or whose kind depends on cftime
    (`_CFTIME_KINDS`), is skipped where cftime is not installed."""
    if kind.startswith("cftime-") or kind in _CFTIME_KINDS:
        pytest.importorskip("cftime")
    dtype, values, attrs = _KINDS[kind]
    path = tmp_path / f"{kind}.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    coord = root.create_array("x", shape=values.shape, dtype=dtype, dimension_names=("x",))
    coord.attrs.update(attrs)
    data = root.create_group("child").create_array(
        "v", shape=values.shape, dtype="float64", dimension_names=("x",)
    )
    if values.size:
        coord[:] = values
        data[:] = np.arange(values.size) + 1.0
    return path


class _Chain(tuple):
    """Keys in a key table that `ds.isel` takes one after the other (`_isel`)."""


def _isel(obj: Any, key: Any) -> Any:
    """``obj.isel(x=key)``, or each key of a `_Chain` in turn."""
    for k in key if isinstance(key, _Chain) else (key,):
        obj = obj.isel(x=k)
    return obj


def _try(action: Any) -> Any:
    """``action()``, or the type of the exception it raises."""
    try:
        return action()
    except Exception as exc:  # noqa: BLE001 - the type is compared with a default open
        return type(exc)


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
    xr.open_groups(str(multilevel_zarr_store), engine="rustytree")
    assert len(rust_open_kwargs) == 3
    assert all("eager_coords" not in kw for kw in rust_open_kwargs)

    rust_open_kwargs.clear()
    _open_lazy(multilevel_zarr_store)
    xr.open_dataset(str(multilevel_zarr_store), engine="rustytree", lazy_indexes=True)
    xr.open_datatree(
        str(multilevel_zarr_store), engine="rustytree", group="volume_a", lazy_indexes=True
    )
    xr.open_groups(
        str(multilevel_zarr_store), engine="rustytree", group="volume_a", lazy_indexes=True
    )
    # Subtree open: one walk plus one ancestor open of "/"; `open_groups`
    # merges no ancestor, so one walk.
    assert len(rust_open_kwargs) == 5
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


def test_reading_the_values_reads_the_coordinate_but_builds_no_index(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    # `loaded` says whether the index was built, not whether the coordinate was
    # read (docs/usage.md, *Lazy indexes*).
    ds = _open_lazy(multilevel_zarr_store)["volume_a"].to_dataset()
    ds["x"].values
    assert _reads(track_raw_indexing_calls, X_SHAPE) == [(X_SHAPE, np.dtype("float64"))]
    assert not ds.xindexes["x"].loaded

    ds.sel(x=2.0)  # builds the index from that read
    assert ds.xindexes["x"].loaded
    assert len(_reads(track_raw_indexing_calls, X_SHAPE)) == 1


# -- AC 4: isel slices the labels and keeps or drops the index ------------------


@pytest.mark.parametrize("kind", _POSITIONAL_KINDS)
def test_isel_slices_labels_without_loading(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], kind: str
) -> None:
    store = _kind_store(tmp_path, kind)
    expected = _open_default(store).to_dataset()
    ds = _open_lazy(store).to_dataset()
    # Cleared after the open, so only the selection's reads are counted.
    track_raw_indexing_calls.clear()

    sliced = ds.isel(x=slice(1, 3))
    assert isinstance(sliced.xindexes["x"], LazyIndex)
    assert not sliced.xindexes["x"].loaded
    assert track_raw_indexing_calls == []
    # Regression: returning the pre-selection variables gave all 4 labels.
    assert sliced["x"].values.tolist() == expected["x"].values[1:3].tolist()
    assert sliced["x"].dtype == expected["x"].dtype
    assert not sliced.xindexes["x"].loaded

    assert "x" not in ds.isel(x=0).xindexes
    assert "x" not in ds.isel(x=xr.Variable((), 0)).xindexes


@pytest.mark.parametrize("kind", _POSITIONAL_KINDS)
def test_isel_with_array_indexers(tmp_path: Path, kind: str) -> None:
    store = _kind_store(tmp_path, kind)
    expected = _open_default(store).to_dataset()
    ds = _open_lazy(store).to_dataset()

    for indexer in ([0, 3], np.array([3, 1])):
        picked = ds.isel(x=indexer)
        assert isinstance(picked.xindexes["x"], LazyIndex)
        assert picked["x"].values.tolist() == expected.isel(x=indexer)["x"].values.tolist()

    redim = ds.isel(x=xr.Variable("y", [0, 1]))
    assert "x" not in redim.xindexes


@pytest.mark.parametrize("kind", _POSITIONAL_KINDS)
def test_isel_after_load_returns_a_loaded_lazy_index(tmp_path: Path, kind: str) -> None:
    store = _kind_store(tmp_path, kind)
    expected = _open_default(store).to_dataset()
    ds = _open_lazy(store).to_dataset()
    ds.sel(x=expected["x"].values[1])
    sliced = ds.isel(x=slice(2, 4))
    assert type(sliced.xindexes["x"]) is LazyIndex
    assert sliced.xindexes["x"].loaded
    assert sliced["x"].values.tolist() == expected["x"].values[2:4].tolist()


# -- a stepped positional selection taken before the read -----------------------
#
# A selection with any step stays lazy: it reads nothing at the selection, and
# when its labels are used it takes them from the one read of the whole
# coordinate, which it shares with the parent and every other selection.
# Compared on `child`, which holds a data variable along `x`.

_STEPS = {
    "every-2nd": slice(None, None, 2),
    "reversed": slice(None, None, -1),
    "reversed-every-2nd": slice(None, None, -2),
    "bounded-step": slice(0, 3, 2),
    "negative-bounds": slice(-1, 0, -2),
    "step-larger-than-the-dimension": slice(1, None, 10_000),
    "negative-step-larger-than-the-dimension": slice(None, None, -10_000),
}


@pytest.mark.parametrize("key", list(_STEPS))
@pytest.mark.parametrize("kind", _POSITIONAL_KINDS)
def test_stepped_isel_before_the_read_matches_a_default_open(
    tmp_path: Path, kind: str, key: str
) -> None:
    store = _kind_store(tmp_path, kind)
    outcomes = {}
    for lazy_indexes in (False, True):
        ds = _open(store, lazy_indexes)["child"].to_dataset()
        sub = ds.isel(x=_STEPS[key])
        first = sub["x"].values[0]
        left, right = xr.align(sub, ds.isel(x=slice(None, None, 2)), join="inner")
        outcomes[lazy_indexes] = (
            type(sub.xindexes["x"]) is (LazyIndex if lazy_indexes else PandasIndex),
            str(sub["x"].dtype),
            sub["x"].values.tolist(),
            sub["v"].values.tolist(),
            sub.sel(x=first)["x"].item(),
            left["x"].values.tolist(),
            right["x"].values.tolist(),
            sub.load()["x"].values.tolist(),
            ds["x"][_STEPS[key]].values.tolist(),
            ds.variables["x"][_STEPS[key]].values.tolist(),
        )

    assert outcomes[True] == outcomes[False]
    assert outcomes[True][0]


@pytest.mark.parametrize("kind", _POSITIONAL_KINDS)
def test_stepped_isel_reads_nothing_until_its_labels_are_used(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], kind: str
) -> None:
    ds = _open_lazy(_kind_store(tmp_path, kind)).to_dataset()  # the root: `x` only
    track_raw_indexing_calls.clear()

    selections = [
        ds.isel(x=slice(None, None, -1)),
        ds.isel(x=slice(None, None, 2)),
        ds.isel(x=slice(None, None, -2)),
        ds.thin(x=2),
        ds.isel(x=slice(1, None, 2)).isel(x=slice(None, None, -1)),
    ]
    for sub in selections:
        assert type(sub.xindexes["x"]) is LazyIndex
        assert not sub.xindexes["x"].loaded
    assert track_raw_indexing_calls == []

    # The first selection used reads the whole coordinate once; that read serves
    # every other selection, taken before it, and the parent.
    reads = 1
    for sub in selections:
        sub.sel(x=sub["x"].values[0])
        sub["x"].values
        assert len(track_raw_indexing_calls) == reads
    ds["x"][::2].values
    ds["x"].values
    ds.sel(x=ds["x"].values[1])
    assert len(track_raw_indexing_calls) == reads


@pytest.mark.parametrize("kind", _POSITIONAL_KINDS)
def test_thin_and_stepped_tree_isel_match_a_default_open(tmp_path: Path, kind: str) -> None:
    store = _kind_store(tmp_path, kind)
    lazy = _open_lazy(store)
    default = _open_default(store)

    xr.testing.assert_equal(lazy.to_dataset().thin(x=2), default.to_dataset().thin(x=2))
    # DataTree has no `thin`; its stepped `isel` is the same selection.
    thinned = lazy.isel(x=slice(None, None, 2))
    expected = default.isel(x=slice(None, None, 2))
    for path in ("/", "child"):
        assert thinned[path]["x"].values.tolist() == expected[path]["x"].values.tolist()
    assert len(expected["child"]["x"]) == len(_KINDS[kind][1][::2])
    node = thinned["child"].to_dataset()
    assert type(node.xindexes["x"]) is LazyIndex
    label = expected["child"]["x"].values[1]
    assert node.sel(x=label)["x"].item() == label


# -- positional selections of each kind, compared with a default open -----------
#
# Regression (review round 2): when the walk pre-fetched a vlen string
# coordinate on a lazy open, its labels were in memory at open, and a selection
# of it taken before the read raised AttributeError as soon as its labels were
# used.

_SELECTIONS = {
    "isel-slice": lambda dt: dt["child"].to_dataset().isel(x=slice(1, 3)),
    "isel-reversed": lambda dt: dt["child"].to_dataset().isel(x=slice(None, None, -1)),
    "isel-stepped": lambda dt: dt["child"].to_dataset().isel(x=slice(None, None, 2)),
    "isel-list": lambda dt: dt["child"].to_dataset().isel(x=[0, 2]),
    "isel-ndarray": lambda dt: dt["child"].to_dataset().isel(x=np.array([3, 1])),
    "head": lambda dt: dt["child"].to_dataset().head(x=2),
    "tail": lambda dt: dt["child"].to_dataset().tail(x=2),
    "thin": lambda dt: dt["child"].to_dataset().thin(x=2),
    "getitem-slice": lambda dt: dt["child"].to_dataset()["x"][1:3],
    "getitem-list": lambda dt: dt["child"].to_dataset()["x"][[2, 0]],
    "datatree-isel": lambda dt: dt.isel(x=[0, 2])["child"].to_dataset(),
}


def _selection_outcome(obj: Any, other: xr.Dataset, label: Any) -> tuple:
    """The labels of ``obj`` and their dtype, the labels of ``obj.sel(x=label)``,
    and the labels of an inner and an outer `xr.align` of ``obj`` and ``other``."""

    def aligned(join: str) -> list[list]:
        return [o["x"].values.tolist() for o in xr.align(obj, other, join=join)]

    return (
        _try(lambda: obj["x"].values.tolist()),
        _try(lambda: str(obj["x"].values.dtype)),
        _try(lambda: obj.sel(x=label)["x"].values.tolist()),
        _try(lambda: aligned("inner")),
        _try(lambda: aligned("outer")),
    )


@pytest.mark.parametrize("state", ["before-the-read", "after-the-read"])
@pytest.mark.parametrize("selection", list(_SELECTIONS))
@pytest.mark.parametrize("kind", _POSITIONAL_KINDS)
def test_positional_selection_matches_a_default_open(
    tmp_path: Path, kind: str, selection: str, state: str
) -> None:
    store = _kind_store(tmp_path, kind)
    outcomes = {}
    label = None
    for lazy_indexes in (False, True):
        dt = _open(store, lazy_indexes)
        if state == "after-the-read":
            dt.to_dataset().xindexes["x"].to_pandas_index()
        obj = _SELECTIONS[selection](dt)
        if label is None:  # the default open runs first
            label = obj["x"].values[-1]
        other = dt["child"].to_dataset().isel(x=[1, 2])
        outcomes[lazy_indexes] = _selection_outcome(obj, other, label)

    assert outcomes[True] == outcomes[False]
    if not (kind in ("vlen-str", "big-vlen-str") and selection == "getitem-list"):
        # There the outer align of the coordinate's own `StringDType` DataArray
        # fills a missing label with NaN, which numpy cannot promote, on both
        # opens, as with `engine="zarr"`.
        assert not any(isinstance(item, type) for item in outcomes[False])


def test_vlen_string_coordinate_is_not_read_at_a_lazy_open(
    tmp_path: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    store = _kind_store(tmp_path, "vlen-str")
    default = _open_default(store).to_dataset()
    track_raw_indexing_calls.clear()
    ds = _open_lazy(store).to_dataset()
    index = ds.xindexes["x"]

    # Issue #119: the walk no longer pre-fetches a vlen string coordinate on a
    # lazy open, so it is unread, like a numeric one, and reports the
    # `StringDType` of a default open; the index reads it on first use.
    assert not ds.variables["x"]._in_memory
    assert ds["x"].dtype == default["x"].dtype == np.dtypes.StringDType()
    assert not index.loaded
    assert "not loaded" in repr(index)
    assert track_raw_indexing_calls == []

    assert ds.sel(x="b")["x"].item() == default.sel(x="b")["x"].item() == "b"
    assert index.loaded
    assert len(track_raw_indexing_calls) == 1


@pytest.mark.parametrize(
    "wrap",
    [lambda a: a, lambda a: indexing.MemoryCachedArray(indexing.NumpyIndexingAdapter(a))],
    ids=["ndarray", "cached-numpy-adapter"],
)
def test_in_memory_labels_are_taken_as_read(wrap: Any) -> None:
    values = np.array(["aa", "b", "ccc"], dtype=object)
    labels = _LazyLabels.of(xr.Variable("x", wrap(values)))
    assert labels.loaded
    assert labels.read().tolist() == values.tolist()

    adapter = _LazyIndexingAdapter(labels, values.dtype)
    keys = {
        "slice": indexing.BasicIndexer((slice(0, 2),)),
        "reversed": indexing.BasicIndexer((slice(None, None, -1),)),
        "array": indexing.OuterIndexer((np.array([2, 0]),)),
    }
    for name, key in keys.items():
        assert np.asarray(adapter[key]).tolist() == values[key.tuple].tolist(), name


# -- an empty selection reads nothing ---------------------------------------------
#
# Regression (review round 2): xarray cannot read an empty negative-step slice
# (`_decompose_slice` indexes an empty range), and an empty slice of a lazy
# reversal composes to one. An empty selection taken before the read now never
# reaches the backend. On the root, which holds only the coordinate: a data
# variable hits the same xarray limit on every engine.

_EMPTY = {
    "negative-step": lambda ds: ds.isel(x=slice(1, 3, -1)),
    "reversed": lambda ds: ds.isel(x=slice(None, None, -1)),  # empty on length-0
    "empty-after-reversal": lambda ds: ds.isel(x=slice(None, None, -1)).isel(x=slice(2, 2)),
    "unit-step": lambda ds: ds.isel(x=slice(2, 2)),
    "stepped": lambda ds: ds.isel(x=slice(3, 1, 2)),
    # Composed to a range that starts at -1 (review round 6).
    "negative-step-before-the-start": lambda ds: ds.isel(x=slice(-10_000, None, -1)),
    "stepped-before-the-start": lambda ds: ds.isel(x=slice(-10_000, 1, -2)),
    "past-the-end-of-a-reversal": lambda ds: _isel(
        ds, _Chain((slice(None, None, -1), slice(10_000, None)))
    ),
    "getitem-negative-step": lambda ds: ds["x"][1:3:-1],
    "variable-negative-step": lambda ds: xr.Dataset(coords={"x": ds.variables["x"][1:3:-1]}),
}
_EMPTY_KINDS = [*_POSITIONAL_KINDS, "length-0", "cftime-noleap", "cftime-360_day"]


def _empty_cases() -> list[Any]:
    """`_EMPTY` on every kind of `_EMPTY_KINDS` where the selection is empty."""
    return [
        pytest.param(kind, case, id=f"{kind}-{case}")
        for kind in _EMPTY_KINDS
        for case in _EMPTY
        if case != "reversed" or kind == "length-0"
    ]


@pytest.mark.parametrize(("kind", "case"), _empty_cases())
def test_empty_selection_matches_a_default_open_and_reads_nothing(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], kind: str, case: str
) -> None:
    store = _kind_store(tmp_path, kind)
    outcomes = {}
    for lazy_indexes in (False, True):
        ds = _open(store, lazy_indexes).to_dataset()  # the root: `x` only
        track_raw_indexing_calls.clear()
        sub = _EMPTY[case](ds)
        outcomes[lazy_indexes] = (
            _try(lambda: sub["x"].values.tolist()),
            _try(lambda: str(sub["x"].values.dtype)),
            _try(lambda: sub.sel(x=slice(None))["x"].values.tolist()),
            _try(lambda: sub.load()["x"].values.tolist()),
            _try(lambda: type(sub.indexes["x"]).__name__),
        )
        if lazy_indexes:
            assert track_raw_indexing_calls == []

    assert outcomes[True] == outcomes[False]
    assert outcomes[True][0] == []


# -- an empty selection of a cftime coordinate is a CFTimeIndex -------------------
#
# Regression (review round 4): the empty labels of an unread coordinate are built
# from one placeholder value of its dtype, which for cftime dates (`object`) is
# None, so an empty selection taken before the read was a plain `pandas.Index`
# where a default open, `engine="zarr"` and the lazy open after its read give a
# `CFTimeIndex`. xarray's CF time decoding says, without a read, whether the
# dates are cftime ones (`_reads_cftime`). The cases that decode to cftime are
# skipped where cftime is not installed; the others run everywhere.

_DAYS = "days since 2000-01-01"
# name: (stored values, attrs, open kwargs, needs cftime, empty index type)
_CF_TIMES: dict[str, tuple[list[int], dict[str, str], dict[str, Any], bool, str]] = {
    "noleap": ([0, 1, 2, 3], {"units": _DAYS, "calendar": "noleap"}, {}, True, "CFTimeIndex"),
    "360_day": ([0, 1, 2, 3], {"units": _DAYS, "calendar": "360_day"}, {}, True, "CFTimeIndex"),
    "use_cftime": (
        [0, 1, 2, 3],
        {"units": _DAYS},
        {"decode_times": xr.coders.CFDatetimeCoder(use_cftime=True)},
        True,
        "CFTimeIndex",
    ),
    # A standard-calendar reference date `datetime64[ns]` cannot hold: the
    # decode falls back to cftime. Default time decoding cannot tell that from
    # metadata, so xarray reads the first and last values at open.
    "out-of-range-reference": (
        [0, 1, 2, 3],
        {"units": "days since 1000-01-01"},
        {},
        True,
        "CFTimeIndex",
    ),
    "standard": (
        [0, 1, 2, 3],
        {"units": _DAYS, "calendar": "standard"},
        {},
        False,
        "DatetimeIndex",
    ),
    "decode_times=False": (
        [0, 1, 2, 3],
        {"units": _DAYS, "calendar": "noleap"},
        {"decode_times": False},
        False,
        "Index",
    ),
}


def _cf_time_store(tmp_path: Path, values: list[int], attrs: dict[str, str]) -> Path:
    """One group with an int64 CF time coordinate `x` and a float64 `v` along it."""
    path = tmp_path / "times.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    coord = root.create_array("x", shape=(len(values),), dtype="int64", dimension_names=("x",))
    coord[:] = np.array(values)
    coord.attrs.update(attrs)
    data = root.create_array("v", shape=(len(values),), dtype="float64", dimension_names=("x",))
    data[:] = np.arange(len(values), dtype=np.float64)
    return path


def _cf_time_opens(store: Path, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Openers of ``store``: a default open, `engine="zarr"` and a lazy open."""
    return {
        "default": lambda: xr.open_dataset(str(store), engine="rustytree", **kwargs),
        "zarr": lambda: xr.open_dataset(str(store), engine="zarr", consolidated=False, **kwargs),
        "lazy": lambda: xr.open_dataset(
            str(store), engine="rustytree", lazy_indexes=True, **kwargs
        ),
    }


def _empty_indexes(ds: xr.Dataset) -> list[tuple[str, str]]:
    """The index type and dtype of three empty selections of ``ds``'s `x`."""
    keys = ([], slice(2, 2), np.array([], dtype=int))
    return [
        (type(index).__name__, str(index.dtype))
        for index in (ds.isel(x=key).indexes["x"] for key in keys)
    ]


@pytest.mark.filterwarnings("ignore:Unable to decode time axis")
@pytest.mark.parametrize("case", list(_CF_TIMES))
def test_empty_selection_of_a_cf_time_coordinate_matches_default_and_engine_zarr(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], case: str
) -> None:
    values, attrs, kwargs, needs_cftime, index_type = _CF_TIMES[case]
    if needs_cftime:
        pytest.importorskip("cftime")
    store = _cf_time_store(tmp_path, values, attrs)
    outcomes = {}
    for name, open_store in _cf_time_opens(store, kwargs).items():
        ds = open_store()
        # Cleared after the open: xarray's CF decoding reads the first and last
        # values at open, on every engine and setting.
        track_raw_indexing_calls.clear()
        before = _empty_indexes(ds)
        if name == "lazy":
            assert track_raw_indexing_calls == []
            assert not ds.xindexes["x"].loaded
        _ = ds["x"].values  # the read
        outcomes[name] = (before, _empty_indexes(ds))

    assert outcomes["lazy"] == outcomes["default"] == outcomes["zarr"]
    assert {kind for kind, _ in outcomes["lazy"][0]} == {index_type}


@pytest.mark.parametrize("calendar", ["noleap", "360_day"])
def test_empty_cftime_selection_shifts_and_slices_as_a_default_open(
    tmp_path: Path, calendar: str
) -> None:
    pytest.importorskip("cftime")
    store = _cf_time_store(tmp_path, [0, 1, 2, 3], {"units": _DAYS, "calendar": calendar})
    outcomes = {}
    for lazy_indexes in (False, True):
        empty = xr.open_dataset(str(store), engine="rustytree", lazy_indexes=lazy_indexes).isel(
            x=[]
        )
        outcomes[lazy_indexes] = (
            _try(lambda: type(empty.indexes["x"].shift(1, "D")).__name__),
            _try(lambda: empty.sel(x=slice("2000-01-01", "2000-01-03")).sizes["x"]),
        )

    assert outcomes[True] == outcomes[False] == ("CFTimeIndex", TypeError)


# -- a CF time reports the labels its read gives, not the prediction -------------
#
# Regression (review of e2ab1db): the backend predicted from the units' reference
# date alone whether a standard-calendar CF time decodes to `datetime64` or to
# cftime dates, and the lazy coordinate cast its read labels to that
# prediction. With `days since 0001-01-01` and dates in 2000 the read gave
# `datetime64` and `.values` returned integer nanoseconds; with `days since
# 2000-01-01` and a date past 2262 the read gave cftime dates and `.values`
# returned wrapped-around `datetime64` values, as did a selection of the
# in-range dates alone, which decoded to `datetime64` by themselves. After the
# read the lazy coordinate equals a default open in every respect.
#
# Default time decoding now infers the dtype with xarray's
# `CFDatetimeCoder(infer_dtype="metadata")`: for `days since 0001-01-01` it
# cannot decide and reads the first and last values at open, so the dtype
# before the read is a default open's too; for a date past 2262 after an
# in-range reference it infers `datetime64[ns]`, and a decode of the values
# raises `ValueError`. That combination is opened here with
# `CFDatetimeCoder(infer_dtype="data")` (`_TIME_COMBO_KWARGS`), and
# `test_cf_time_values_past_the_inferred_dtype_raise_as_on_engine_zarr` pins
# the error.

# name: (units, stored values)
_TIME_COMBOS: dict[str, tuple[str, list[int]]] = {
    "reference-in-dates-in": ("days since 2000-01-01", [5, 6, 7, 8]),
    # The first three dates alone decode to `datetime64`, with the 4th (in 3095)
    # every date decodes to cftime.
    "reference-in-dates-out": ("days since 2000-01-01", [5, 6, 7, 400000]),
    "reference-out-dates-in": ("days since 0001-01-01", [730120, 730121, 730122, 730123]),
    "reference-out-dates-out": ("days since 1000-01-01", [5, 6, 7, 8]),
}
# Open keywords of the combinations whose values decode to another dtype than
# default time decoding infers from metadata, on every open compared.
_TIME_COMBO_KWARGS: dict[tuple[str, str], dict[str, Any]] = {
    ("standard", "reference-in-dates-out"): {
        "decode_times": xr.coders.CFDatetimeCoder(infer_dtype="data")
    },
}
# What reads the coordinate first. "selection-labels" uses the labels of a
# selection taken before the read.
_TIME_READS: dict[str, Any] = {
    "values": lambda ds, sub: ds["t"].values,
    "sel": lambda ds, sub: ds.sel(t=slice(None)),
    "load": lambda ds, sub: ds.load(),
    "to_index": lambda ds, sub: ds["t"].to_index(),
    "indexes": lambda ds, sub: ds.indexes["t"],
    "selection-labels": lambda ds, sub: sub["t"].values,
}


def _time_store(tmp_path: Path, units: str, values: list[int], calendar: str) -> Path:
    """One group with an int64 CF time coordinate `t` and a float64 `v` along it."""
    path = tmp_path / "time.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    coord = root.create_array("t", shape=(len(values),), dtype="int64", dimension_names=("t",))
    coord[:] = np.array(values)
    coord.attrs.update({"units": units, "calendar": calendar})
    data = root.create_array("v", shape=(len(values),), dtype="float64", dimension_names=("t",))
    data[:] = np.arange(len(values), dtype=np.float64) + 1.0
    return path


def _time_selections(ds: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """A slice, a scalar and an empty selection of ``ds`` along `t`."""
    return ds.isel(t=slice(0, 3)), ds.isel(t=1), ds.isel(t=[])


def _before_the_read(ds: xr.Dataset, selections: tuple[xr.Dataset, ...]) -> tuple[str, ...]:
    """The dtypes ``ds``'s `t` and its selections report, and the empty
    selection's index type; none of these reads."""
    sub, point, empty = selections
    return (
        str(ds["t"].dtype),
        str(sub["t"].dtype),
        str(point["t"].dtype),
        str(empty["t"].dtype),
        type(empty.indexes["t"]).__name__,
    )


def _after_the_read(ds: xr.Dataset, selections: tuple[xr.Dataset, ...], label: Any) -> Any:
    """Everything a read decides, for ``ds``'s `t` and the selections taken
    before the read: dtypes, values, index types and `.sel` on ``label``."""
    sub, point, _ = selections
    empty = ds.isel(t=[])  # taken after the read
    return (
        str(ds["t"].dtype),
        ds["t"].values.tolist(),
        str(ds["t"].values.dtype),
        type(ds.indexes["t"]).__name__,
        str(ds.indexes["t"].dtype),
        ds.sel(t=label)["v"].item(),
        str(ds.isel(t=slice(0, 3))["t"].dtype),
        str(sub["t"].dtype),
        sub["t"].values.tolist(),
        str(sub["t"].values.dtype),
        type(sub.indexes["t"]).__name__,
        sub.sel(t=label)["v"].item(),
        str(point["t"].dtype),
        point["t"].values.tolist(),
        str(point["t"].values.dtype),
        str(empty["t"].dtype),
        type(empty.indexes["t"]).__name__,
    )


@pytest.mark.filterwarnings("ignore:Unable to decode time axis")
@pytest.mark.parametrize("read", list(_TIME_READS))
@pytest.mark.parametrize("calendar", ["standard", "noleap"])
@pytest.mark.parametrize("combo", list(_TIME_COMBOS))
def test_cf_time_coordinate_matches_default_and_engine_zarr_after_the_read(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], combo: str, calendar: str, read: str
) -> None:
    pytest.importorskip("cftime")
    units, values = _TIME_COMBOS[combo]
    store = _time_store(tmp_path, units, values, calendar)
    kwargs = _TIME_COMBO_KWARGS.get((calendar, combo), {})
    default = xr.open_dataset(str(store), engine="rustytree", **kwargs)
    label = default["t"].values[1]
    befores, afters = {}, {}
    for name, open_store in _cf_time_opens(store, kwargs).items():
        ds = open_store()
        track_raw_indexing_calls.clear()
        selections = _time_selections(ds)
        befores[name] = _before_the_read(ds, selections)
        if name == "lazy":
            assert track_raw_indexing_calls == []
            assert not ds.xindexes["t"].loaded
        _TIME_READS[read](ds, selections[0])
        afters[name] = _after_the_read(ds, selections, label)
        if name == "lazy":
            reads = [t for t in track_raw_indexing_calls if t == ((4,), np.dtype("int64"))]
            # The selections taken before the read take their labels from the
            # one read of the whole coordinate.
            assert len(reads) == 1

    assert afters["lazy"] == afters["default"] == afters["zarr"]
    assert befores["lazy"] == befores["default"] == befores["zarr"]


@pytest.mark.filterwarnings("ignore:Unable to decode time axis")
@pytest.mark.parametrize("read", list(_TIME_READS))
def test_cf_time_values_past_the_inferred_dtype_raise_as_on_engine_zarr(
    tmp_path: Path, read: str
) -> None:
    """Default time decoding infers `datetime64[ns]` from `days since
    2000-01-01`; a date in 3095 decodes to cftime instead. A default open
    raises at open (its index decodes the coordinate), as `engine="zarr"`
    with `CFDatetimeCoder(infer_dtype="metadata")` does, and a lazy open
    raises the same error at the first read, whatever reads first."""
    pytest.importorskip("cftime")
    units, values = _TIME_COMBOS["reference-in-dates-out"]
    store = _time_store(tmp_path, units, values, "standard")
    metadata = xr.coders.CFDatetimeCoder(infer_dtype="metadata")
    errors = []
    for open_store in (
        lambda: xr.open_dataset(str(store), engine="rustytree"),
        lambda: xr.open_dataset(
            str(store), engine="zarr", consolidated=False, decode_times=metadata
        ),
    ):
        with pytest.raises(ValueError, match="as inferred from metadata") as error:
            open_store()
        errors.append(str(error.value).splitlines()[0])
    ds = xr.open_dataset(str(store), engine="rustytree", lazy_indexes=True)
    selections = _time_selections(ds)
    assert _before_the_read(ds, selections) == ("datetime64[ns]",) * 4 + ("DatetimeIndex",)
    with pytest.raises(ValueError, match="as inferred from metadata") as error:
        _TIME_READS[read](ds, selections[0])
    errors.append(str(error.value).splitlines()[0])
    assert errors[0] == errors[1] == errors[2]


@pytest.mark.filterwarnings("ignore:Unable to decode time axis")
@pytest.mark.parametrize("read", list(_TIME_READS))
def test_cf_time_coordinate_past_the_data_inference_in_the_middle_follows_the_read(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], read: str
) -> None:
    """A caller's `CFDatetimeCoder(infer_dtype="data")` infers the dtype from
    the first and last values. With the date in 3095 between them a lazy open
    declares `datetime64[ns]` and the read decides: the coordinate and the
    selections taken before the read then hold the cftime dates a default
    open and `engine="zarr"` give."""
    pytest.importorskip("cftime")
    store = _time_store(tmp_path, "days since 2000-01-01", [5, 400000, 7, 8], "standard")
    kwargs = {"decode_times": xr.coders.CFDatetimeCoder(infer_dtype="data")}
    default = xr.open_dataset(str(store), engine="rustytree", **kwargs)
    label = default["t"].values[1]
    afters = {}
    for name, open_store in _cf_time_opens(store, kwargs).items():
        ds = open_store()
        track_raw_indexing_calls.clear()
        selections = _time_selections(ds)
        if name == "lazy":
            before = _before_the_read(ds, selections)
            assert before == ("datetime64[ns]",) * 4 + ("DatetimeIndex",)
            assert track_raw_indexing_calls == []
        _TIME_READS[read](ds, selections[0])
        afters[name] = _after_the_read(ds, selections, label)

    assert afters["lazy"] == afters["default"] == afters["zarr"]
    assert afters["lazy"][0] == "object"


@pytest.mark.filterwarnings("ignore:Unable to decode time axis")
@pytest.mark.parametrize("combo", list(_TIME_COMBOS))
def test_cf_time_coordinate_in_seconds_matches_a_default_open_after_the_read(
    tmp_path: Path, combo: str
) -> None:
    # A `datetime64` resolution other than `ns`: the read's dtype is
    # `datetime64[s]` wherever it decodes to `datetime64`.
    pytest.importorskip("cftime")
    units, values = _TIME_COMBOS[combo]
    store = _time_store(tmp_path, units, values, "standard")
    kwargs = {"decode_times": xr.coders.CFDatetimeCoder(time_unit="s")}
    default = xr.open_dataset(str(store), engine="rustytree", **kwargs)
    label = default["t"].values[1]
    afters = {}
    for name, open_store in _cf_time_opens(store, kwargs).items():
        ds = open_store()
        selections = _time_selections(ds)
        _ = ds["t"].values
        afters[name] = _after_the_read(ds, selections, label)

    assert afters["lazy"] == afters["default"] == afters["zarr"]


# -- a resolution xarray picks from the values -----------------------------------
#
# Regression (review round 5): xarray decodes a CF time with a `time_unit`
# coarser than its values need to a finer resolution (`[0, 1, 2, 3.5]` seconds
# with `time_unit="s"` decode to `ms`), which it decides from every value it
# decodes. A selection taken before the read used to read and decode its own
# range alone, and kept a coarser dtype than a default open after the read.
# Now every selection takes its labels from the whole coordinate's one read.

_FRACTIONAL_SECONDS = [0.0, 1.0, 2.0, 3.5]
# name: (units, extra attrs, open kwargs, needs cftime)
_COARSE_UNITS: dict[str, tuple[str, dict[str, str], dict[str, Any], bool]] = {
    "timedelta-time_unit-s": (
        "seconds",
        {},
        {"decode_timedelta": xr.coders.CFTimedeltaCoder(time_unit="s")},
        False,
    ),
    "timedelta-time_unit-s-decode_via_units": (
        "seconds",
        {},
        {"decode_timedelta": xr.coders.CFTimedeltaCoder(time_unit="s", decode_via_units=True)},
        False,
    ),
    "timedelta-time_unit-s-dtype-attr": (
        "seconds",
        {"dtype": "timedelta64[s]"},
        {"decode_timedelta": xr.coders.CFTimedeltaCoder(time_unit="s")},
        False,
    ),
    "datetime-time_unit-s": (
        "seconds since 2000-01-01",
        {},
        {"decode_times": xr.coders.CFDatetimeCoder(time_unit="s")},
        False,
    ),
    "datetime-use_cftime": (
        "seconds since 2000-01-01",
        {},
        {"decode_times": xr.coders.CFDatetimeCoder(use_cftime=True)},
        True,
    ),
}
# What reads the coordinate first: the coordinate itself, or the labels of the
# slice taken before the read.
_FIRST_READS = {
    "coordinate": lambda ds, sub: ds["t"].values,
    "selection": lambda ds, sub: sub["t"].values,
}


def _coarse_unit_store(tmp_path: Path, units: str, attrs: dict[str, str]) -> Path:
    """One group with a float64 CF time coordinate `t` of fractional seconds."""
    path = tmp_path / "coarse.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    coord = root.create_array("t", shape=(4,), dtype="float64", dimension_names=("t",))
    coord[:] = np.array(_FRACTIONAL_SECONDS)
    coord.attrs.update({"units": units, **attrs})
    # float32, so its reads are told apart from those of `t`.
    data = root.create_array("v", shape=(4,), dtype="float32", dimension_names=("t",))
    data[:] = np.arange(4, dtype=np.float32) + 1.0
    return path


@pytest.mark.filterwarnings("ignore:Can't decode floating point")
@pytest.mark.parametrize("first", list(_FIRST_READS))
@pytest.mark.parametrize("case", list(_COARSE_UNITS))
def test_coarse_time_unit_selections_match_default_and_engine_zarr_after_the_read(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], case: str, first: str
) -> None:
    units, attrs, kwargs, needs_cftime = _COARSE_UNITS[case]
    if needs_cftime:
        pytest.importorskip("cftime")
    store = _coarse_unit_store(tmp_path, units, attrs)
    outcomes = {}
    for name, open_store in _cf_time_opens(store, kwargs).items():
        ds = open_store()
        track_raw_indexing_calls.clear()
        sub = ds.isel(t=slice(0, 3))
        stepped = ds.isel(t=slice(None, None, 2))
        point = ds.isel(t=1)
        if name == "lazy":
            assert track_raw_indexing_calls == []
        _FIRST_READS[first](ds, sub)
        # One read of the whole coordinate serves it and every selection.
        t_read = ((4,), np.dtype("float64"))
        if name == "lazy":
            assert track_raw_indexing_calls == [t_read]
        outcomes[name] = (
            str(ds["t"].dtype),
            str(ds.indexes["t"].dtype),
            [
                (
                    str(obj["t"].dtype),
                    str(obj["t"].values.dtype),
                    obj["t"].values.tolist(),
                    str(obj.indexes["t"].dtype) if "t" in obj.xindexes else None,
                    type(obj.indexes["t"]).__name__ if "t" in obj.xindexes else None,
                )
                for obj in (sub, stepped, point)
            ],
            sub.sel(t=ds["t"].values[1])["v"].item(),
        )
        if name == "lazy":
            assert track_raw_indexing_calls.count(t_read) == 1

    assert outcomes["lazy"] == outcomes["default"] == outcomes["zarr"]


# -- one read, shared by a coordinate and its selections ---------------------------
#
# A positional selection taken before the read reads nothing at the selection.
# Using it reads the whole coordinate once; using the parent, or any other
# selection, afterwards reads nothing more, and the other way round.

_SHARED_KEYS = {
    "slice": slice(1, 3),
    "stepped": slice(None, None, 2),
    "reversed": slice(None, None, -1),
    "list": [3, 0],
    "scalar": 2,
    "empty": slice(2, 2),
    "selection-of-a-selection": None,
    # Empty selections whose composed range starts at -1 (review round 6).
    "empty-negative-step-before-the-start": slice(-(10**6), None, -1),
    "past-the-end-of-a-reversal": _Chain((slice(None, None, -1), slice(10**6, None))),
}
_SHARED_ORDERS = ["selection-first", "parent-first"]


def _take(ds: xr.Dataset, key: str) -> xr.Dataset:
    """``ds`` selected by `_SHARED_KEYS` ``key``."""
    if key == "selection-of-a-selection":
        return ds.isel(x=slice(None, None, -1)).isel(x=[2, 0]).isel(x=slice(1, None))
    return _isel(ds, _SHARED_KEYS[key])


@pytest.mark.parametrize("order", _SHARED_ORDERS)
@pytest.mark.parametrize("key", list(_SHARED_KEYS))
@pytest.mark.parametrize("kind", [*_POSITIONAL_KINDS, "cf-datetime", "cf-timedelta"])
def test_selection_taken_before_the_read_shares_the_coordinates_one_read(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], kind: str, key: str, order: str
) -> None:
    store = _kind_store(tmp_path, kind)
    shape = _KINDS[kind][1].shape
    # The root holds only the coordinate, so every read counted is of `x`.
    expected_ds = _open_default(store).to_dataset()
    expected = _take(expected_ds, key)
    ds = _open_lazy(store).to_dataset()
    track_raw_indexing_calls.clear()

    sub = _take(ds, key)
    assert _reads(track_raw_indexing_calls, shape) == []

    def use(obj: xr.Dataset) -> Any:
        return (
            obj["x"].values.tolist(),
            str(obj["x"].dtype),
            obj.indexes["x"].tolist() if "x" in obj.xindexes else None,
        )

    users = [sub, ds] if order == "selection-first" else [ds, sub]
    got = {id(obj): use(obj) for obj in users}
    # An empty selection used first has no labels to read.
    reads = 1
    assert len(_reads(track_raw_indexing_calls, shape)) == reads
    _take(ds, key)["x"].values
    sub.load()
    assert len(_reads(track_raw_indexing_calls, shape)) == reads

    assert got[id(sub)] == use(expected)
    assert got[id(ds)] == use(expected_ds)


def test_selections_pickled_before_the_read_read_once_per_process(
    multilevel_icechunk_repo: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    ds = _open_icechunk(multilevel_icechunk_repo, lazy_indexes=True)
    pieces = (ds, ds.isel(x=slice(1, 3)), ds.isel(x=[3, 0]), ds.isel(x=2))
    payload = pickle.dumps(pieces)
    assert track_raw_indexing_calls == []

    for _ in range(2):  # each revival is a process of its own
        revived = pickle.loads(payload)
        track_raw_indexing_calls.clear()
        whole, sliced, picked, point = revived
        assert sliced["x"].values.tolist() == ORIGINAL_X[1:3]
        assert picked["x"].values.tolist() == [ORIGINAL_X[3], ORIGINAL_X[0]]
        assert point["x"].item() == ORIGINAL_X[2]
        assert whole["x"].values.tolist() == ORIGINAL_X
        assert whole.sel(x=2.0)["x"].item() == 2.0
        assert _reads(track_raw_indexing_calls, X_SHAPE) == [(X_SHAPE, np.dtype("float64"))]


# -- an empty selection taken before the read follows the read --------------------


@pytest.mark.filterwarnings("ignore:Can't decode floating point")
@pytest.mark.parametrize("kind", ["cf-timedelta-coarse-unit", "cf-datetime-coarse-unit"])
def test_empty_selection_taken_before_the_read_follows_the_read(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], kind: str
) -> None:
    store = _kind_store(tmp_path, kind)
    kwargs = _KIND_OPEN_KWARGS[kind]
    default = xr.open_dataset(str(store), engine="rustytree", **kwargs).isel(x=slice(2, 2))
    ds = xr.open_dataset(str(store), engine="rustytree", lazy_indexes=True, **kwargs)
    track_raw_indexing_calls.clear()
    empty = ds.isel(x=slice(2, 2))
    stepped_empty = ds.isel(x=slice(None, None, -1)).isel(x=[])
    grid_empty = ds.isel(x=xr.Variable(("a", "b"), np.zeros((0, 2), dtype=int)))

    # Before the read: the prediction, also for an index built then, and
    # nothing is read.
    predicted = str(empty["x"].dtype)
    assert predicted != str(default["x"].dtype)
    assert empty["x"].values.tolist() == []
    assert str(empty.indexes["x"].dtype) == predicted
    assert str(stepped_empty["x"].dtype) == predicted
    assert str(grid_empty["x"].values.dtype) == predicted
    assert track_raw_indexing_calls == []

    _ = ds["x"].values  # the read
    assert str(grid_empty["x"].dtype) == str(default["x"].dtype)
    assert str(grid_empty["x"].values.dtype) == str(default["x"].dtype)
    for obj in (empty, stepped_empty):
        assert str(obj["x"].dtype) == str(default["x"].dtype)
        assert str(obj["x"].values.dtype) == str(default["x"].values.dtype)
        assert str(obj.indexes["x"].dtype) == str(default.indexes["x"].dtype)


@pytest.mark.filterwarnings("ignore:Unable to decode time axis")
@pytest.mark.parametrize("calendar", ["standard", "noleap"])
@pytest.mark.parametrize("combo", list(_TIME_COMBOS))
def test_cf_time_coordinate_without_cftime_fails_as_a_default_open(
    tmp_path: Path, combo: str, calendar: str
) -> None:
    # Without cftime, every combination but the first fails on a default open,
    # at open. The lazy open of the in-range reference with a date past 2262
    # opens (the prediction is `datetime64`) and fails at the first use with
    # the same exception type, also for a selection of the in-range dates,
    # which decode by themselves but not as a part of the coordinate.
    try:
        import cftime  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("checks the behaviour where cftime is not installed")
    units, values = _TIME_COMBOS[combo]
    store = _time_store(tmp_path, units, values, calendar)
    outcomes = {}
    for lazy_indexes in (False, True):

        def use(how: Any) -> Any:
            def action() -> Any:
                ds = xr.open_dataset(str(store), engine="rustytree", lazy_indexes=lazy_indexes)
                return how(ds)

            return _try(action)

        outcomes[lazy_indexes] = [
            use(lambda ds: ds["t"].values.tolist()),
            use(lambda ds: type(ds.indexes["t"]).__name__),
            use(lambda ds: ds.isel(t=slice(0, 3))["t"].values.tolist()),
            use(lambda ds: ds.isel(t=1)["t"].values.tolist()),
            use(lambda ds: ds.load()["v"].values.tolist()),
        ]

    assert outcomes[True] == outcomes[False]
    if (calendar, combo) != ("standard", "reference-in-dates-in"):
        assert all(isinstance(o, type) and issubclass(o, Exception) for o in outcomes[True])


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


# -- the lazy path builds each group as the store entrypoint does ----------------
#
# With `lazy_indexes=True` the backend builds each group's Dataset itself,
# repeating the steps of xarray's `StoreBackendEntrypoint.open_dataset`, so
# that the `LazyIndex` objects go in when the Dataset is built. These tests
# compare that path with the store entrypoint followed by
# `attach_lazy_indexes` (what the lazy path did before) for every decoding
# option.


def _decoding_store(tmp_path: Path) -> Path:
    """A root group exercising every CF decoding option, and a child group."""
    path = tmp_path / "decoding.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    root.attrs.update({"title": "decoding"})

    def arr(group: zarr.Group, name: str, values: Any, dims: tuple, **attrs: Any) -> None:
        values = np.asarray(values)
        a = group.create_array(name, shape=values.shape, dtype=values.dtype, dimension_names=dims)
        a[...] = values
        a.attrs.update(attrs)

    hours = "hours since 2020-01-01"
    arr(root, "time", np.arange(3), ("time",), units=hours, calendar="standard", bounds="time_bnds")
    arr(root, "time_bnds", np.arange(6).reshape(3, 2), ("time", "nv"), units=hours)
    arr(root, "x", np.array([0.5, 1.5]), ("x",), units="km")
    arr(root, "lat", np.array([10.0, 20.0], dtype="float32"), ("x",), units="degrees_north")
    arr(root, "crs", np.array(0, dtype="int32"), (), grid_mapping_name="latitude_longitude")
    packed = np.array([[1, -1], [3, 4], [5, 6]], dtype="int16")
    cf = {"scale_factor": 0.5, "add_offset": 10.0, "_FillValue": -1, "units": "K"}
    arr(root, "temp", packed, ("time", "x"), coordinates="lat", grid_mapping="crs", **cf)
    arr(root, "lag", np.array([60, 120, 180], dtype="int32"), ("time",), units="seconds")
    arr(root, "lag_typed", np.arange(3), ("time",), units="hours", dtype="timedelta64[ns]")
    arr(root, "flag", np.array(1, dtype="int8"), (), flag_values="0 1")
    child = root.create_group("child")
    arr(child, "v", np.array([1.0, 2.0, 3.0], dtype="float32"), ("time",), _FillValue=2.0)
    arr(child, "y", np.array([7, 8, 9], dtype="int32"), ("y",))
    return path


_DECODING: dict[str, dict[str, Any]] = {
    "defaults": {},
    "mask_and_scale=False": {"mask_and_scale": False},
    "decode_times=False": {"decode_times": False},
    "decode_times-coder": {"decode_times": xr.coders.CFDatetimeCoder(time_unit="s")},
    "use_cftime=False": {"use_cftime": False},
    "use_cftime=True": {"use_cftime": True},
    "decode_timedelta=True": {"decode_timedelta": True},
    "decode_timedelta=False": {"decode_timedelta": False},
    "decode_timedelta-coder": {"decode_timedelta": xr.coders.CFTimedeltaCoder(time_unit="s")},
    "concat_characters=False": {"concat_characters": False},
    "decode_coords=False": {"decode_coords": False},
    "decode_coords=all": {"decode_coords": "all"},
    "decode_coords=coordinates": {"decode_coords": "coordinates"},
    "drop_variables-data": {"drop_variables": ["temp"]},
    "drop_variables-coords": {"drop_variables": ["x", "time", "y"]},
}

_DECODE_DEFAULTS: dict[str, Any] = {
    "mask_and_scale": True,
    "decode_times": True,
    "concat_characters": True,
    "decode_coords": True,
    "drop_variables": None,
    "use_cftime": None,
    "decode_timedelta": None,
}


def _wrapper_chain(data: Any) -> list[str]:
    """The types of ``data`` and of the arrays it wraps, outermost first."""
    chain = [type(data).__name__]
    while isinstance(data, indexing.ExplicitlyIndexed) and not isinstance(
        data, indexing.PandasIndexingAdapter
    ):
        data = getattr(data, "array", None)
        if data is None:
            break
        chain.append(type(data).__name__)
    return chain


def _describe_dataset(ds: xr.Dataset) -> dict[str, Any]:
    """Everything about ``ds`` that the open decides, without reading values."""
    return {
        "attrs": dict(ds.attrs),
        "encoding": dict(ds.encoding),
        "order": list(ds.variables),
        "coords": list(ds.coords),
        "indexes": {name: type(index).__name__ for name, index in ds.xindexes.items()},
        "closer": ds._close is not None,
        "vars": {
            name: (
                type(var).__name__,
                var.dims,
                var.dtype,
                var.shape,
                dict(var.attrs),
                {k: repr(v) for k, v in var.encoding.items()},
                var._in_memory,
                _wrapper_chain(var._data),
            )
            for name, var in ds.variables.items()
        },
    }


def _built_or_raised(build: Any) -> tuple[str, Any]:
    """``build()`` described, values included, or the exception it raised."""
    try:
        ds = build()
    except Exception as exc:  # compared, not swallowed
        return ("raised", (type(exc), str(exc)))
    description = _describe_dataset(ds)
    values = {name: var.values for name, var in ds.variables.items()}
    return ("built", (description, values))


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("options", list(_DECODING))
def test_lazy_group_matches_the_store_entrypoint(tmp_path: Path, options: str) -> None:
    from xarray.backends.store import StoreBackendEntrypoint

    from rustytree._index import attach_lazy_indexes
    from rustytree.backend import _node_to_dataset, _RustyDataStore, _time_decoding

    kwargs = {**_DECODE_DEFAULTS, **_DECODING[options]}
    tree = _rustytree.open_datatree(str(_decoding_store(tmp_path)), eager_coords=False)
    assert set(tree) == {"/", "/child"}

    def store_entrypoint(node: dict) -> xr.Dataset:
        # With the time options the backend gives xarray (`_time_decoding`).
        names = [var["name"] for var in node["vars"]]
        ds = StoreBackendEntrypoint().open_dataset(
            _RustyDataStore(node), **_time_decoding(kwargs, names)
        )
        return attach_lazy_indexes(ds)

    for path, node in tree.items():
        actual = _built_or_raised(lambda: _node_to_dataset(node, **kwargs, lazy_indexes=True))
        expected = _built_or_raised(lambda: store_entrypoint(node))
        if expected[0] == "built":
            # The one intended difference: `attach_lazy_indexes` returns a
            # Dataset without the store's closer when it attaches an index.
            expected[1][0]["closer"] = True
        assert actual[0] == expected[0], path
        if actual[0] == "raised":
            assert actual[1] == expected[1], path
            continue
        (actual_desc, actual_values), (expected_desc, expected_values) = actual[1], expected[1]
        assert actual_desc == expected_desc, path
        assert actual_values.keys() == expected_values.keys()
        for name, values in actual_values.items():
            np.testing.assert_array_equal(values, expected_values[name], err_msg=f"{path}/{name}")
            assert values.dtype == expected_values[name].dtype, f"{path}/{name}"


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_every_group_keeps_its_closer(
    multilevel_zarr_store: Path, monkeypatch: pytest.MonkeyPatch, lazy_indexes: bool
) -> None:
    """Closing the tree closes each group's store once, on both opens.

    Before the lazy path built its Datasets itself, `attach_lazy_indexes`
    returned each indexed group without its closer.
    """
    from rustytree.backend import _RustyDataStore

    closed: list[str] = []
    monkeypatch.setattr(_RustyDataStore, "close", lambda self: closed.append(self._node["path"]))
    dt = _open(multilevel_zarr_store, lazy_indexes)
    paths = sorted(node.path for node in dt.subtree)
    assert len(paths) == 4
    dt.close()
    assert sorted(closed) == paths
    dt.close()
    assert sorted(closed) == paths


def test_lazy_tree_open_reads_no_cf_time_variable(
    tmp_path: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    """Default time decoding infers CF time dtypes from metadata
    (`CFDatetimeCoder(infer_dtype="metadata")`), so no time variable is read
    at open: neither a dimension coordinate nor a non-dimension variable
    (xarray's default inference reads their first and last values)."""
    path = tmp_path / "times.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    for name in ("a", "b"):
        group = root.create_group(name)
        t = group.create_array("t", shape=(4,), dtype="int64", dimension_names=("t",))
        t[:] = np.arange(4)
        t.attrs["units"] = "hours since 2020-01-01"
        scan = group.create_array("scan", shape=(4, 3), dtype="int64", dimension_names=("t", "r"))
        scan[:] = np.arange(12).reshape(4, 3)
        scan.attrs["units"] = "seconds since 2020-01-01"

    dt = _open(path, True)
    assert track_raw_indexing_calls == []
    assert dt["a"]["t"].dtype.kind == dt["b"]["scan"].dtype.kind == "M"
    assert isinstance(dt["a"].to_dataset().xindexes["t"], LazyIndex)


# -- AC 9: pickle --------------------------------------------------------------


def test_lazy_dataset_from_icechunk_survives_pickle(multilevel_icechunk_repo: Path) -> None:
    ds = _open_icechunk(multilevel_icechunk_repo, lazy_indexes=True)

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
#
# Every test here runs the same steps on a default open and on a lazy one and
# requires the same outcome: the same exception type (or none) and the same
# labels everywhere afterwards.
#
# A write into `.values` is refused only under pandas >= 3, whose index
# arrays are read-only; under pandas 2 every engine accepts it, so the tests
# of that write are skipped there.

_PANDAS_3_REASON = (
    "a write into .values of an index coordinate is refused only under pandas >= 3 "
    "(read-only index arrays); pandas 2 accepts it on every engine"
)
_PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3
_needs_pandas_3 = pytest.mark.skipif(not _PANDAS_3, reason=_PANDAS_3_REASON)

ORIGINAL_X = [0.0, 1.0, 2.0, 3.0]

_WRITES = {
    "setitem": lambda da: da.__setitem__(0, 99.0),
    "values": lambda da: da.values.__setitem__(0, 99.0),
}
# `_WRITES` as parameters, the `values` write marked `_needs_pandas_3`.
_WRITE_PARAMS = ["setitem", pytest.param("values", marks=_needs_pandas_3)]
# The writes refused on this pandas, with the exception each raises.
_REFUSED_WRITES = (
    {"setitem": TypeError, "values": ValueError} if _PANDAS_3 else {"setitem": TypeError}
)
_WRITE_TARGETS = {
    "original": lambda dt, ds: ds,
    "shallow-copy": lambda dt, ds: ds.copy(deep=False),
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


def _raised(action: Any) -> type[Exception] | None:
    """The exception type ``action()`` raises, or None if it succeeds."""
    try:
        action()
    except Exception as exc:  # noqa: BLE001 - the type is compared with a default open
        return type(exc)
    return None


def _labels(obj: xr.Dataset | xr.DataArray) -> tuple[list, list]:
    """The `x` labels ``obj`` shows, and those of its index."""
    return obj["x"].values.tolist(), obj.xindexes["x"].to_pandas_index().tolist()


def _tree_labels(dt: xr.DataTree) -> dict[str, tuple[list, list]]:
    """The `x` labels and index labels of the root and two inheriting nodes."""
    return {path: _labels(dt[path].to_dataset()) for path in ("/", "volume_a", "volume_a/sweep_1")}


@pytest.mark.parametrize("write", _WRITE_PARAMS)
@pytest.mark.parametrize("target", list(_WRITE_TARGETS))
@pytest.mark.parametrize("state", _STATES)
def test_coordinate_is_read_only_as_on_a_default_open(
    multilevel_zarr_store: Path, state: str, target: str, write: str
) -> None:
    outcomes = {}
    for lazy_indexes in (False, True):
        dt = _open(multilevel_zarr_store, lazy_indexes)
        ds = dt.to_dataset()
        _prepare(ds, state)
        obj = _WRITE_TARGETS[target](dt, ds)
        raised = _raised(lambda: _WRITES[write](obj["x"]))
        outcomes[lazy_indexes] = (raised, _labels(ds), _labels(obj), _tree_labels(dt))

    assert outcomes[True] == outcomes[False]
    assert outcomes[True][0] is not None
    assert outcomes[True][1] == (ORIGINAL_X, ORIGINAL_X)


@pytest.mark.parametrize("target", list(_WRITE_TARGETS))
def test_refused_write_reads_nothing(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple], target: str
) -> None:
    dt = _open_lazy(multilevel_zarr_store)
    obj = _WRITE_TARGETS[target](dt, dt.to_dataset())
    with pytest.raises(TypeError, match="values cannot be modified"):
        obj["x"][0] = 99.0
    assert not obj.xindexes["x"].loaded
    assert track_raw_indexing_calls == []


# Round 3, finding 1: a selection taken after the read, then a transpose or a
# shallow copy of it.
_INDEXERS = {
    "list": [0, 1, 2],
    "ndarray": np.array([0, 1, 2]),
    "variable": xr.Variable("x", [0, 1, 2]),
    "slice": slice(0, 3),
}
_DERIVED = {
    "transpose": lambda sub: sub.transpose()["x"],
    "dataarray-shallow-copy": lambda sub: sub["x"].copy(deep=False),
    "variable-shallow-copy": lambda sub: sub["x"].variable.copy(deep=False),
}


@pytest.mark.parametrize("write", _WRITE_PARAMS)
@pytest.mark.parametrize("derived", list(_DERIVED))
@pytest.mark.parametrize("indexer", list(_INDEXERS))
@pytest.mark.parametrize("state", _STATES)
def test_write_through_a_derived_selection_matches_a_default_open(
    multilevel_zarr_store: Path, state: str, indexer: str, derived: str, write: str
) -> None:
    outcomes = {}
    for lazy_indexes in (False, True):
        ds = _open(multilevel_zarr_store, lazy_indexes).to_dataset()
        _prepare(ds, state)
        sub = ds.isel(x=_INDEXERS[indexer])
        raised = _raised(lambda: _WRITES[write](_DERIVED[derived](sub)))
        outcomes[lazy_indexes] = (raised, _labels(sub), _labels(ds))

    assert outcomes[True] == outcomes[False]
    assert outcomes[True][0] is not None
    assert outcomes[True][1] == (ORIGINAL_X[:3], ORIGINAL_X[:3])


_REVIVED_TARGETS = {
    "revived": lambda rv: rv["x"],
    "revived-isel-transpose": lambda rv: rv.isel(x=slice(0, 3)).transpose()["x"],
    "revived-shallow-copy": lambda rv: rv["x"].copy(deep=False),
}


@pytest.mark.parametrize("write", _WRITE_PARAMS)
@pytest.mark.parametrize("target", list(_REVIVED_TARGETS))
@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("protocol", [4, 5])
def test_write_after_a_pickle_round_trip_matches_a_default_open(
    multilevel_icechunk_repo: Path, protocol: int, state: str, target: str, write: str
) -> None:
    outcomes = {}
    for lazy_indexes in (False, True):
        ds = _open_icechunk(multilevel_icechunk_repo, lazy_indexes)
        _prepare(ds, state)
        revived = pickle.loads(pickle.dumps(ds, protocol=protocol))
        raised = _raised(lambda: _WRITES[write](_REVIVED_TARGETS[target](revived)))
        outcomes[lazy_indexes] = (raised, _labels(revived), _labels(revived.copy()))

    assert outcomes[True] == outcomes[False]
    assert outcomes[True][0] is not None
    assert outcomes[True][1] == (ORIGINAL_X, ORIGINAL_X)


# Round 3, finding 2: assigning a whole new array to the coordinate.
_NEW_X = np.array([9.0, 9.0, 9.0, 9.0])
_ASSIGNMENTS = {
    "dataarray-values": lambda ds: setattr(ds["x"], "values", _NEW_X),
    "dataarray-data": lambda ds: setattr(ds["x"], "data", _NEW_X),
    "coords-values": lambda ds: setattr(ds.coords["x"], "values", _NEW_X),
    "coords-data": lambda ds: setattr(ds.coords["x"], "data", _NEW_X),
    "variables-values": lambda ds: setattr(ds.variables["x"], "values", _NEW_X),
    "variables-data": lambda ds: setattr(ds.variables["x"], "data", _NEW_X),
}


@pytest.mark.parametrize("assignment", list(_ASSIGNMENTS))
@pytest.mark.parametrize("state", _STATES)
def test_whole_array_assignment_raises_as_on_a_default_open(
    multilevel_zarr_store: Path, state: str, assignment: str
) -> None:
    outcomes = {}
    for lazy_indexes in (False, True):
        dt = _open(multilevel_zarr_store, lazy_indexes)
        target = dt["volume_a/sweep_0"].to_dataset()
        _prepare(target, state)
        raised = _raised(lambda: _ASSIGNMENTS[assignment](target))
        outcomes[lazy_indexes] = (raised, _labels(target), _tree_labels(dt))

    assert outcomes[True] == outcomes[False]
    assert outcomes[True][0] is ValueError
    assert outcomes[True][1] == (ORIGINAL_X, ORIGINAL_X)


# Round 3, finding 3: dask chunking leaves an indexed coordinate alone.
_CHUNKED = {
    "open_dataset-chunks": lambda store, lazy: xr.open_dataset(
        str(store), engine="rustytree", lazy_indexes=lazy, chunks={}
    ),
    "Dataset.chunk": lambda store, lazy: _open(store, lazy).to_dataset().chunk(),
}


@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("how", list(_CHUNKED))
def test_chunking_keeps_an_unchunked_read_only_index_variable(
    multilevel_zarr_store: Path, how: str, state: str
) -> None:
    outcomes = {}
    for lazy_indexes in (False, True):
        ds = _CHUNKED[how](multilevel_zarr_store, lazy_indexes)
        _prepare(ds, state)
        var = ds.variables["x"]
        assert isinstance(var, xr.IndexVariable)
        assert var.chunks is None
        raised = tuple(_raised(lambda w=w: _WRITES[w](ds["x"])) for w in _REFUSED_WRITES)
        outcomes[lazy_indexes] = (raised, _labels(ds), _labels(ds.chunk()))

    assert outcomes[True] == outcomes[False]
    assert outcomes[True][0] == tuple(_REFUSED_WRITES.values())
    assert outcomes[True][1] == (ORIGINAL_X, ORIGINAL_X)


@pytest.mark.parametrize("how", list(_CHUNKED))
def test_chunked_coordinate_is_read_once(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple], how: str
) -> None:
    ds = _CHUNKED[how](multilevel_zarr_store, True)
    assert track_raw_indexing_calls == []

    ds["x"].values
    ds["x"].values
    ds.sel(x=1.0)
    ds.chunk()["x"].values
    ds.copy(deep=True).sel(x=2.0)
    assert track_raw_indexing_calls == [(X_SHAPE, np.dtype("float64"))]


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


# -- a child that stores its own copy of an ancestor's coordinate ---------------

_CHILD_X = {
    "equal": [0.0, 1.0, 2.0, 3.0],
    "different-labels": [5.0, 6.0, 7.0, 8.0],
    "different-length": [5.0, 6.0, 7.0],
}


def _dup_coord_store(tmp_path: Path, child_x: list[float]) -> Path:
    """A root `x` of 4 float64 labels and a group `child` that stores its own
    `x` (``child_x``) with a data variable `w` along it."""
    path = tmp_path / "dup.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    child = root.create_group("child")
    for group, labels in ((root, ORIGINAL_X), (child, child_x)):
        group.create_array("x", shape=(len(labels),), dtype="float64", dimension_names=("x",))[
            :
        ] = labels
    child.create_array("w", shape=(len(child_x),), dtype="float64", dimension_names=("x",))[:] = (
        np.arange(len(child_x)) + 1.0
    )
    return path


def _outcome(open_child: Any) -> Any:
    """The child's `x` labels, index labels and `w` values, or the exception
    type ``open_child()`` raises."""
    try:
        ds = open_child()
    except Exception as exc:  # noqa: BLE001 - the type is compared with a default open
        return type(exc)
    return _labels(ds), ds["w"].values.tolist()


@pytest.mark.parametrize(
    "include_ancestor_coords", [True, False], ids=["ancestors", "no-ancestors"]
)
@pytest.mark.parametrize("child_x", list(_CHILD_X))
def test_group_open_of_a_child_copy_of_ancestor_coordinate_matches_default(
    tmp_path: Path,
    track_raw_indexing_calls: list[tuple],
    child_x: str,
    include_ancestor_coords: bool,
) -> None:
    path = _dup_coord_store(tmp_path, _CHILD_X[child_x])

    def open_child(lazy_indexes: bool) -> xr.Dataset:
        return _open(
            path, lazy_indexes, group="child", include_ancestor_coords=include_ancestor_coords
        ).to_dataset()

    expected = _outcome(lambda: open_child(False))
    if child_x == "different-length" and include_ancestor_coords:
        assert expected is xr.AlignmentError
    else:
        assert expected[0] == (_CHILD_X[child_x], _CHILD_X[child_x])
    assert _outcome(lambda: open_child(True)) == expected

    # The ancestors merge un-indexed, as on a default open, so no copy is read.
    if expected is not xr.AlignmentError:
        track_raw_indexing_calls.clear()
        ds = open_child(True)
        assert isinstance(ds.xindexes["x"], LazyIndex)
        assert not ds.xindexes["x"].loaded
        assert track_raw_indexing_calls == []


@pytest.mark.parametrize("child_x", list(_CHILD_X))
def test_dataset_and_tree_opens_of_a_child_copy_of_ancestor_coordinate_match_default(
    tmp_path: Path, child_x: str
) -> None:
    path = _dup_coord_store(tmp_path, _CHILD_X[child_x])
    opens = {
        "open_dataset": lambda lazy: xr.open_dataset(
            str(path), engine="rustytree", group="child", lazy_indexes=lazy
        ),
        # DataTree's parent/child check rejects different copies on both opens.
        "tree": lambda lazy: _open(path, lazy)["child"].to_dataset(),
    }
    for name, open_child in opens.items():
        expected = _outcome(lambda: open_child(False))
        assert _outcome(lambda: open_child(True)) == expected, name
        if name == "tree" and child_x != "equal":
            assert expected is ValueError


def test_child_copy_of_ancestor_coordinate_is_read_at_a_tree_open(
    tmp_path: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    path = _dup_coord_store(tmp_path, ORIGINAL_X)
    track_raw_indexing_calls.clear()

    dt = _open_lazy(path)

    # DataTree checks that the child's `x` matches the parent's, which compares
    # two different LazyIndex objects and so reads both copies.
    assert track_raw_indexing_calls == [(X_SHAPE, np.dtype("float64"))] * 2
    assert dt.to_dataset().xindexes["x"].loaded


# -- a descendant variable named like an ancestor's dimension coordinate (#152) --
#
# The root has the dimension coordinates `t` and `x`; a descendant has its own
# variable `t` on other dimensions. A node's dataset view puts the inherited `t`
# over the node's own, and xarray's default-index pass rebuilds each node from
# that view, so an open whose root `t` is indexed before the pass loses the
# descendant's `t`. `engine="zarr"` and a default open index it only in the pass.

T_SHAPE = (3,)
_SHADOW_ROOT_T: dict[str, tuple[Any, Any, dict[str, str]]] = {
    "int": ("int64", np.array([10, 11, 12]), {}),
    "datetime": ("int64", np.array([0, 1, 2]), {"units": "hours since 2020-01-01"}),
    "vlen-str": (str, np.array(["a", "bb", "c"], dtype=object), {}),
}
# Per layout, the groups that hold their own `t`: its dimensions, and whether
# it is a coordinate there rather than a data variable. A `t` on `("t",)` is the
# group's own copy of the root's dimension coordinate.
_SHADOW_LAYOUTS: dict[str, dict[str, tuple[tuple[str, ...], bool]]] = {
    "child-1d": {"c": (("k",), False)},
    "child-coordinate": {"c": (("k",), True)},
    "grandchild-2d": {"c/g": (("k", "m"), False)},
    "grandchild-scalar": {"c/g": ((), False)},
    "two-depths": {"c": (("k",), False), "c/g": (("k", "m"), False)},
    "middle-dimcopy": {"c": (("t",), True), "c/g": (("k",), False)},
}
_SHADOW_OPENS: dict[str, dict[str, Any]] = {
    "tree": {},
    "group_filter": {"group_filter": "/c/g"},
    "group": {"group": "c"},
    "decode_times=False": {"decode_times": False},
    "drop_variables": {"drop_variables": ["on_x"]},
}


def _shadow_store(tmp_path: Path, kind: str, layout: str | None) -> Path:
    """A root with the dimension coordinates `t` (``kind``) and `x` and a data
    variable on each, a group `c` and a group `c/g`, each with a data variable
    `v` on `k`, and the variables `t` that ``layout`` names (none with
    ``layout=None``)."""
    dtype, values, attrs = _SHADOW_ROOT_T[kind]
    owners = {"": (("t",), True), **(_SHADOW_LAYOUTS[layout] if layout else {})}
    path = tmp_path / f"shadow-{kind}-{layout}.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    root.create_array("x", shape=X_SHAPE, dtype="float64", dimension_names=("x",))[:] = ORIGINAL_X
    root.create_array("on_x", shape=X_SHAPE, dtype="float64", dimension_names=("x",))[:] = 1.0
    sizes = {"k": 2, "m": 3}
    for name in ("", "c", "c/g"):
        group = root.create_group(name) if name else root
        if name:
            v = group.create_array("v", shape=(2,), dtype="float64", dimension_names=("k",))
            v[:] = [1.0, 2.0]
        if name not in owners:
            continue
        dims, is_coord = owners[name]
        if dims == ("t",):
            t = group.create_array("t", shape=T_SHAPE, dtype=dtype, dimension_names=dims)
            t[:] = values
            t.attrs.update(attrs)
            on_t = group.create_array("on_t", shape=T_SHAPE, dtype="float64", dimension_names=dims)
            on_t[:] = 1.0
        else:
            shape = tuple(sizes[d] for d in dims)
            t = group.create_array("t", shape=shape, dtype="float64", dimension_names=dims)
            t[...] = np.arange(np.prod(shape, dtype=int), dtype="float64").reshape(shape) + 0.5
            if is_coord:
                v.attrs["coordinates"] = "t"
    return path


def _shadow_open(path: Path, engine: str, open_kwargs: dict[str, Any], cdi: bool) -> xr.DataTree:
    """``path`` opened with ``engine``: `"zarr"`, `"rustytree"` (a default open)
    or `"lazy"` (``lazy_indexes=True``)."""
    kwargs: dict[str, Any] = {"create_default_indexes": cdi, **open_kwargs}
    if engine != "zarr":
        return _open(path, engine == "lazy", **kwargs)
    # `engine="zarr"` has no `group_filter`: the test takes the same groups of
    # a tree open (`DataTree.filter` would rebuild them from inherited views).
    kwargs.pop("group_filter", None)
    return xr.open_datatree(str(path), engine="zarr", consolidated=False, **kwargs)


def _shadow_nodes(dt: xr.DataTree) -> dict[str, tuple[xr.Dataset, list[Hashable]]]:
    """Each node's own Dataset, without its indexes, and its indexed names."""
    return {
        node.path: (
            (ds := node.to_dataset(inherit=False)).drop_indexes(list(ds.xindexes)),
            sorted(ds.xindexes),
        )
        for node in dt.subtree
    }


def _applies(layout: str, how: str) -> bool:
    """Whether to run ``layout`` with the open ``how``. A `group="c"` open needs
    a `t` below its new root. A new root that holds its own `t` on other
    dimensions is left out: there a default and a lazy open already differed
    before #152 (with ``create_default_indexes=False``) in whether that `t` is
    a coordinate, from xarray's merge of the ancestors onto the root."""
    owners = _SHADOW_LAYOUTS[layout]
    return how != "group" or ("c/g" in owners and owners.get("c", (("t",),))[0] == ("t",))


_SHADOW_CASES = [
    (layout, how) for layout in _SHADOW_LAYOUTS for how in _SHADOW_OPENS if _applies(layout, how)
]


@pytest.mark.parametrize("cdi", [True, False], ids=["default-indexes", "no-default-indexes"])
@pytest.mark.parametrize(
    ("layout", "how"), _SHADOW_CASES, ids=["-".join(case) for case in _SHADOW_CASES]
)
@pytest.mark.parametrize("kind", list(_SHADOW_ROOT_T))
def test_descendant_variable_named_like_an_ancestor_index_is_kept(
    tmp_path: Path, kind: str, layout: str, how: str, cdi: bool
) -> None:
    path = _shadow_store(tmp_path, kind, layout)
    trees = {
        engine: _shadow_open(path, engine, _SHADOW_OPENS[how], cdi)
        for engine in ("zarr", "rustytree", "lazy")
    }
    # Every node keeps the closer of a lazy open, the shadowed ancestors too
    # (the merged root of a `group=` open has none, on a default open too).
    closers = {node.path: node._close for node in trees["lazy"].subtree}
    if how == "group":
        assert closers.pop("/") is trees["rustytree"]._close is None
    assert set(closers.values()) == {_close_nothing}
    opens = {engine: _shadow_nodes(dt) for engine, dt in trees.items()}
    if how == "group_filter":
        opens["zarr"] = {p: opens["zarr"][p] for p in opens["rustytree"]}
    assert list(opens["lazy"]) == list(opens["zarr"]) == list(opens["rustytree"])

    # Each group's own `t` is there, on its own dimensions. (An equal copy of
    # the root's `t` is inherited instead, on every engine.)
    for group, (dims, is_coord) in _SHADOW_LAYOUTS[layout].items():
        if dims == ("t",):
            continue
        node_path = {"c": "/", "c/g": "/g"}[group] if how == "group" else f"/{group}"
        for engine, nodes in opens.items():
            ds = nodes[node_path][0]
            assert ds["t"].dims == dims, (engine, node_path)
            assert ("t" in ds.coords) == is_coord, (engine, node_path)

    for node_path, (ds, indexed) in opens["lazy"].items():
        for engine in ("zarr", "rustytree"):
            # A `group=` open merges the ancestors onto its root
            # (`include_ancestor_coords`), which `engine="zarr"` does not:
            # that root is compared with a default open only.
            if engine == "zarr" and how == "group" and node_path == "/":
                continue
            reference, reference_indexed = opens[engine][node_path]
            xr.testing.assert_identical(ds, reference)
            if cdi:
                assert indexed == reference_indexed, (engine, node_path)
        if not cdi:
            # Every `t` here is shadowed, so it has no index, as on the other
            # opens; the root's `x` keeps its `LazyIndex`.
            assert "t" not in indexed, node_path
    if not cdi:
        assert opens["lazy"]["/"][1] == ["x"]


def _track_reads(monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...]) -> list[int]:
    """The number of elements of each backend read of an array of ``shape``."""
    from rustytree._array import RustyBackendArray

    sizes: list[int] = []
    original = RustyBackendArray._raw_indexing_method

    def tracking(self: RustyBackendArray, key: tuple) -> np.ndarray:
        out = original(self, key)
        if self.shape == shape:
            sizes.append(out.size)
        return out

    monkeypatch.setattr(RustyBackendArray, "_raw_indexing_method", tracking)
    return sizes


LONG_T_SHAPE = (4096,)
# The `_SHADOW_ROOT_T` kinds, 4096 values long.
_LONG_ROOT_T: dict[str, tuple[Any, Any, dict[str, str]]] = {
    "int": ("int64", np.arange(4096), {}),
    "datetime": ("int64", np.arange(4096), {"units": "hours since 2020-01-01"}),
    "vlen-str": (str, np.array([f"s{i:04d}" for i in range(4096)], dtype=object), {}),
}


def _long_shadow_store(tmp_path: Path, kind: str = "int") -> Path:
    """A root `t` of 4096 values of ``kind`` (`_LONG_ROOT_T`) in chunks of 128
    and a group `c` with its own `t` on `k`."""
    dtype, values, attrs = _LONG_ROOT_T[kind]
    path = tmp_path / "long.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    t = root.create_array(
        "t", shape=LONG_T_SHAPE, chunks=(128,), dtype=dtype, dimension_names=("t",)
    )
    t[:] = values
    t.attrs.update(attrs)
    child = root.create_group("c")
    child.create_array("t", shape=(2,), dtype="float64", dimension_names=("k",))[:] = 0.5
    return path


@pytest.mark.parametrize("kind", list(_LONG_ROOT_T))
def test_unindexed_shadowed_coordinate_reads_each_chunk_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # With no index, the shadowed coordinate is its backend variable, as with
    # `engine="zarr"`: each dask chunk reads its own range, never the whole.
    path = _long_shadow_store(tmp_path, kind)
    sizes = _track_reads(monkeypatch, LONG_T_SHAPE)

    dt = _open(path, True, create_default_indexes=False, chunks={})
    assert sizes == []
    assert "t" not in dt.xindexes
    values = dt["t"].compute(scheduler="threads").values

    assert sorted(sizes) == [128] * 32
    expected = xr.open_datatree(
        str(path), engine="zarr", consolidated=False, create_default_indexes=False, chunks={}
    )["t"].values
    assert values.dtype == expected.dtype
    np.testing.assert_array_equal(values, expected)


def test_unindexed_shadowed_coordinate_selection_reads_its_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _long_shadow_store(tmp_path)
    sizes = _track_reads(monkeypatch, LONG_T_SHAPE)

    dt = _open(path, True, create_default_indexes=False)
    assert dt.to_dataset().isel(t=slice(10, 15))["t"].values.tolist() == list(range(10, 15))

    assert sizes == [5]


def _assert_plain_coordinate(out: xr.Variable, var: xr.Variable) -> None:
    """``out`` is ``var`` as a plain `Variable`: same dims, dtype, attrs,
    encoding and values."""
    assert type(out) is xr.Variable
    assert out.dims == var.dims
    assert out.dtype == var.dtype
    assert out.attrs == var.attrs
    assert out.encoding == var.encoding
    np.testing.assert_array_equal(out.values, var.values)


@pytest.mark.parametrize("labels", ["read", "in-memory"])
def test_unindexed_coordinate_of_known_labels_is_a_plain_variable(
    multilevel_zarr_store: Path, labels: str
) -> None:
    # The fallback of `unindexed_coordinate`: no unread backend variable left.
    ds = xr.open_dataset(str(multilevel_zarr_store), engine="rustytree", lazy_indexes=True)
    if labels == "read":
        ds["x"].values
        var = ds.variables["x"]
    else:
        source = ds.variables["x"].to_base_variable().load()
        var = lazy_indexed_coordinates({"x": source})["x"].variable
    assert isinstance(var._data, _LazyIndexingAdapter)
    assert var._data._labels.unread_variable is None

    out = unindexed_coordinate(var)

    _assert_plain_coordinate(out, var)
    reference = xr.open_dataset(
        str(multilevel_zarr_store), engine="zarr", consolidated=False, create_default_indexes=False
    )
    xr.testing.assert_identical(out, reference.variables["x"].to_base_variable())


@pytest.mark.parametrize("cdi", [True, False], ids=["default-indexes", "no-default-indexes"])
def test_empty_shadowed_coordinate_matches_engine_zarr(tmp_path: Path, cdi: bool) -> None:
    # A length-0 coordinate's labels are known without a read, so it goes
    # through the same fallback at an open.
    path = tmp_path / "empty.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    root.create_array("t", shape=(0,), dtype="float64", dimension_names=("t",))
    child = root.create_group("c")
    child.create_array("t", shape=(2,), dtype="float64", dimension_names=("k",))[:] = 0.5

    lazy = _shadow_nodes(_shadow_open(path, "lazy", {}, cdi))
    zarr_open = _shadow_nodes(_shadow_open(path, "zarr", {}, cdi))

    assert list(lazy) == list(zarr_open) == ["/", "/c"]
    for node_path, (ds, indexed) in lazy.items():
        xr.testing.assert_identical(ds, zarr_open[node_path][0])
        assert indexed == zarr_open[node_path][1], node_path
    assert lazy["/c"][0]["t"].dims == ("k",)


@pytest.mark.parametrize("how", ["tree", "group_filter"])
def test_shadowed_coordinate_alone_is_read_at_open(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], how: str
) -> None:
    path = _shadow_store(tmp_path, "int", "grandchild-2d")
    track_raw_indexing_calls.clear()

    dt = _open(path, True, **_SHADOW_OPENS[how])

    # xarray's default-index pass indexes the shadowed `t`, which reads it.
    assert track_raw_indexing_calls == [(T_SHAPE, np.dtype("int64"))]
    root = dt.to_dataset()
    assert isinstance(root.xindexes["t"], PandasIndex)
    assert isinstance(root.xindexes["x"], LazyIndex)
    assert not root.xindexes["x"].loaded
    assert dt["c/g"].to_dataset(inherit=False)["t"].dims == ("k", "m")


def test_no_shadowing_keeps_every_index_lazy(
    tmp_path: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    path = _shadow_store(tmp_path, "int", None)
    track_raw_indexing_calls.clear()

    dt = _open_lazy(path)

    assert track_raw_indexing_calls == []
    root = dt.to_dataset()
    for name in ("t", "x"):
        assert isinstance(root.xindexes[name], LazyIndex)
        assert not root.xindexes[name].loaded
    groups = {node.path: node.to_dataset(inherit=False) for node in dt.subtree}
    assert _unindex_shadowed_coordinates(groups) is groups


@pytest.mark.xfail(
    strict=True,
    reason="xarray: map_over_datasets drops a child variable named like an inherited "
    "index coordinate, on every engine; see docs/usage.md",
)
def test_xarray_map_over_datasets_keeps_a_shadowed_child_variable() -> None:
    root = xr.Dataset(coords={"t": ("t", np.arange(3))})
    child = xr.Dataset({"t": ("k", np.arange(2.0)), "v": ("k", np.arange(2.0))})
    dt = xr.DataTree.from_dict({"/": root, "/c": child})

    out = dt.map_over_datasets(lambda ds: ds)

    assert sorted(out["c"].to_dataset(inherit=False).variables) == ["t", "v"]


@pytest.mark.xfail(
    strict=True,
    reason="xarray: chunks= at open rebuilds the tree from each node's dataset view "
    "(DataTree.from_dict), which drops a child variable named like an inherited "
    "index coordinate, engine='zarr' included; see docs/usage.md",
)
def test_xarray_chunked_open_keeps_a_shadowed_child_variable(tmp_path: Path) -> None:
    path = _shadow_store(tmp_path, "int", "child-1d")

    dt = xr.open_datatree(str(path), engine="zarr", consolidated=False, chunks={})

    assert "t" in dt["c"].to_dataset(inherit=False).variables


# -- operations that read no coordinate ------------------------------------------

_NO_READ = {
    "repr-dataset": lambda dt, ds: repr(ds),
    "repr-datatree": lambda dt, ds: repr(dt),
    "html-dataset": lambda dt, ds: ds._repr_html_(),
    "html-datatree": lambda dt, ds: dt._repr_html_(),
    "repr-dataarray": lambda dt, ds: repr(ds["x"]),
    "html-dataarray": lambda dt, ds: ds["x"]._repr_html_(),
    "repr-variable": lambda dt, ds: repr(ds.variables["x"]),
    "repr-coords": lambda dt, ds: repr(ds.coords),
    "sizes": lambda dt, ds: dict(ds.sizes),
    "dims": lambda dt, ds: (ds.dims, ds["x"].dims),
    "nbytes": lambda dt, ds: (ds.nbytes, ds["x"].nbytes),
    "shape-len-size": lambda dt, ds: (ds["x"].shape, len(ds["x"]), ds["x"].size),
    "isel-slice": lambda dt, ds: ds.isel(x=slice(1, 3), azimuth=slice(0, 4)),
    "isel-list": lambda dt, ds: ds.isel(x=[0, 2], azimuth=[1, 3]),
    "isel-scalar": lambda dt, ds: ds.isel(x=0),
    "getitem-slice": lambda dt, ds: ds["x"][1:3],
    "copy-shallow": lambda dt, ds: ds.copy(deep=False),
    # Deep copies on the root, which holds only coordinates: data variables of
    # a vanilla store are not deep-copied in tests.
    "copy-deep": lambda dt, ds: dt.to_dataset().copy(deep=True),
    "copy.deepcopy": lambda dt, ds: copy.deepcopy(dt.to_dataset()),
    "dataarray-copy-deep": lambda dt, ds: ds["x"].copy(deep=True),
    "transpose": lambda dt, ds: ds.transpose(),
    "chunk": lambda dt, ds: ds.chunk(),
    "drop_indexes": lambda dt, ds: ds.drop_indexes("x"),
}


@pytest.mark.parametrize("operation", list(_NO_READ))
def test_operation_reads_no_coordinate(
    two_coord_store: Path, track_raw_indexing_calls: list[tuple], operation: str
) -> None:
    dt = _open_lazy(two_coord_store)
    ds = dt["volume_a/sweep_0"].to_dataset()

    _NO_READ[operation](dt, ds)

    assert track_raw_indexing_calls == []
    assert not any(index.loaded for index in ds.xindexes.values())


def test_chunked_open_reads_no_coordinate(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    ds = xr.open_dataset(
        str(multilevel_zarr_store), engine="rustytree", lazy_indexes=True, chunks={}
    )
    repr(ds)
    assert not ds.xindexes["x"].loaded
    assert track_raw_indexing_calls == []


# A dask indexer cannot index the backend array: like a default open, which
# indexes its in-memory labels with it, the lazy open reads the coordinate.
_DASK_INDEXERS = {
    "int-dataarray": lambda: xr.DataArray(da.from_array(np.array([0, 2, 3])), dims="x"),
    "int-variable": lambda: xr.Variable("x", da.from_array(np.array([3, 1]))),
    "int-array": lambda: da.from_array(np.array([1, 2])),
    "int-other-dim": lambda: xr.DataArray(da.from_array(np.array([0, 2])), dims="y"),
    "bool-dataarray": lambda: xr.DataArray(
        da.from_array(np.array([True, False, True, True])), dims="x"
    ),
}


@pytest.mark.parametrize("indexer", list(_DASK_INDEXERS))
def test_dask_indexer_on_a_chunked_open_matches_a_default_open(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple], indexer: str
) -> None:
    outcomes = {}
    for lazy_indexes in (False, True):
        ds = _open(multilevel_zarr_store, lazy_indexes, chunks={})["volume_a"].to_dataset()
        track_raw_indexing_calls.clear()
        try:
            sub = ds.isel(x=_DASK_INDEXERS[indexer]())
        except Exception as exc:  # noqa: BLE001 - the type is compared with a default open
            outcomes[lazy_indexes] = type(exc)
            continue
        if lazy_indexes:
            # The selection read `x` once; the index, if kept, is built from it.
            assert _reads(track_raw_indexing_calls, X_SHAPE) == [(X_SHAPE, np.dtype("float64"))]
            assert "x" not in sub.xindexes or sub.xindexes["x"].loaded
        outcomes[lazy_indexes] = (
            sub["x"].values.tolist(),
            sub["temp"].values.tolist(),
            "x" in sub.xindexes and sub.sel(x=sub["x"].values[0])["temp"].values.item(),
        )

    assert outcomes[True] == outcomes[False]
    # xarray refuses a boolean dask indexer on both opens.
    assert (outcomes[True] is KeyError) == (indexer == "bool-dataarray")


@pytest.mark.parametrize("protocol", [4, 5])
def test_pickling_reads_no_coordinate(
    multilevel_icechunk_repo: Path, track_raw_indexing_calls: list[tuple], protocol: int
) -> None:
    ds = _open_icechunk(multilevel_icechunk_repo, lazy_indexes=True)
    revived = pickle.loads(pickle.dumps(ds, protocol=protocol))
    assert not ds.xindexes["x"].loaded
    assert not revived.xindexes["x"].loaded
    assert track_raw_indexing_calls == []

    # One read serves the revived coordinate and its index.
    np.testing.assert_array_equal(revived["x"].values, ORIGINAL_X)
    revived.sel(x=2.0)
    assert track_raw_indexing_calls == [(X_SHAPE, np.dtype("float64"))]


# -- operations that read the coordinate, once ----------------------------------

_READS_ONCE = {
    "Dataset.equals": lambda ds: ds.equals(ds),
    "Variable.equals": lambda ds: ds.variables["x"].equals(ds.variables["x"]),
    "tokenize": lambda ds: dask.base.tokenize(ds),
    "load": lambda ds: ds.load(),
    "compute": lambda ds: ds.compute(),
}


@pytest.mark.parametrize("operation", list(_READS_ONCE))
def test_operation_reads_the_coordinate_once(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple], operation: str
) -> None:
    ds = _open_lazy(multilevel_zarr_store).to_dataset()  # the root: `x` only

    _READS_ONCE[operation](ds)
    assert track_raw_indexing_calls == [(X_SHAPE, np.dtype("float64"))]

    # The read is the shared one: nothing reads again.
    _READS_ONCE[operation](ds)
    ds.sel(x=1.0)
    ds.copy(deep=True)["x"].values
    assert track_raw_indexing_calls == [(X_SHAPE, np.dtype("float64"))]


# -- load and compute make the coordinate independent of the store ---------------

_LOADS = {
    "load_dataset": lambda store: xr.load_dataset(
        str(store), engine="rustytree", lazy_indexes=True
    ),
    "Dataset.load": lambda store: xr.open_dataset(
        str(store), engine="rustytree", lazy_indexes=True
    ).load(),
    "Dataset.compute": lambda store: xr.open_dataset(
        str(store), engine="rustytree", lazy_indexes=True
    ).compute(),
    "DataTree.load": lambda store: _open_lazy(store).load()["volume_a"].to_dataset(),
}


@pytest.mark.parametrize("how", list(_LOADS))
def test_loaded_coordinate_survives_the_store_going_away(
    multilevel_zarr_store: Path, how: str
) -> None:
    ds = _LOADS[how](multilevel_zarr_store)
    shutil.rmtree(multilevel_zarr_store)

    assert ds["x"].values.tolist() == ORIGINAL_X
    assert ds.copy()["x"].values.tolist() == ORIGINAL_X
    assert ds.sel(x=2.0)["x"].item() == 2.0
    assert ds.xindexes["x"].to_pandas_index().tolist() == ORIGINAL_X


# -- coordinate dtypes ------------------------------------------------------------

_DTYPE_COORDS: dict[str, tuple[Any, Any, dict[str, str]]] = {
    "float64": ("float64", np.array([0.5, 1.5, 2.5]), {}),
    "int32": ("int32", np.array([5, 6, 7], dtype=np.int32), {}),
    "cf-datetime": ("int64", np.array([0, 1, 2]), {"units": "hours since 2020-01-01"}),
    "fixed-width-str": ("<U2", np.array(["a", "bb", "c"]), {}),
    "vlen-str": (str, np.array(["aa", "b", "ccc"], dtype=object), {}),
}


@pytest.fixture
def dtype_store(tmp_path: Path) -> Path:
    """One group with a 1-D dimension coordinate per entry of `_DTYPE_COORDS`,
    each with a float32 data variable along it."""
    path = tmp_path / "dtypes.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    for name, (dtype, values, attrs) in _DTYPE_COORDS.items():
        coord = root.create_array(name, shape=(3,), dtype=dtype, dimension_names=(name,))
        coord[:] = values
        coord.attrs.update(attrs)
        data = root.create_array(
            f"data_{name}", shape=(3,), dtype="float32", dimension_names=(name,)
        )
        data[:] = np.arange(3, dtype=np.float32)
    return path


@pytest.mark.parametrize("name", list(_DTYPE_COORDS))
def test_coordinate_dtype_matches_a_default_open(
    dtype_store: Path, track_raw_indexing_calls: list[tuple], name: str
) -> None:
    default = xr.open_dataset(str(dtype_store), engine="rustytree")
    track_raw_indexing_calls.clear()

    lazy = xr.open_dataset(str(dtype_store), engine="rustytree", lazy_indexes=True)
    repr(lazy)
    assert track_raw_indexing_calls == []
    assert isinstance(lazy.xindexes[name], LazyIndex)
    assert isinstance(lazy.variables[name], xr.IndexVariable)
    assert lazy[name].dtype == default[name].dtype
    assert lazy[name].values.dtype == default[name].values.dtype

    xr.testing.assert_equal(lazy, default)
    label = default[name].values[1]
    xr.testing.assert_equal(lazy.sel({name: label}), default.sel({name: label}))
    xr.testing.assert_identical(to_pandas_indexes(lazy), default)


@pytest.mark.parametrize("chunks", [None, {}], ids=["unchunked", "chunks={}"])
def test_large_vlen_string_coordinate_dtype_matches_engine_zarr(
    tmp_path: Path, chunks: dict | None
) -> None:
    # Too large for a default open's pre-fetch, and not pre-fetched on a lazy
    # open at all: declared and read as `StringDType`, with and without
    # `chunks`, as with `engine="zarr"`.
    store = _kind_store(tmp_path, "big-vlen-str")

    def dtypes(ds: xr.Dataset) -> tuple[str, ...]:
        return (
            str(ds["x"].dtype),  # before the read
            str(ds.isel(x=slice(0, 2))["x"].dtype),
            str(ds.isel(x=[0, 2])["x"].dtype),
            str(ds.isel(x=0)["x"].dtype),
            str(ds.isel(x=slice(2, 2))["x"].dtype),
            str(ds.isel(x=slice(2, 2)).indexes["x"].dtype),
            str(ds["x"].values.dtype),
            str(ds["x"].dtype),  # after the read
            str(ds.indexes["x"].dtype),
        )

    lazy = xr.open_dataset(str(store), engine="rustytree", lazy_indexes=True, chunks=chunks)
    zarr_open = xr.open_dataset(str(store), engine="zarr", consolidated=False, chunks=chunks)
    assert dtypes(lazy) == dtypes(zarr_open)
    assert str(lazy["x"].dtype) == "StringDType()"


# -- a full-range selection shares the one read ----------------------------------
#
# xarray selects the whole coordinate internally (`isel(dim=slice(None, None,
# 1))` in `rolling` and `cumulative`); the selection keeps the parent's
# labels, so the coordinate is read once, not once per selection.

_FULL_RANGE = {
    "rolling": lambda ds: ds["data_float64"].rolling(float64=2).mean(),
    "cumulative": lambda ds: ds["data_float64"].cumulative("float64").sum(),
    "align-with-full-slice": lambda ds: xr.align(ds, ds.isel(float64=slice(None)))[1],
    "arithmetic-with-full-slice": lambda ds: ds + ds.isel(float64=slice(0, 3, 1)),
    "variable-full-slice": lambda ds: ds.variables["float64"][:],
}


@pytest.mark.parametrize("operation", list(_FULL_RANGE))
def test_full_range_selection_shares_the_one_read(
    dtype_store: Path, track_raw_indexing_calls: list[tuple], operation: str
) -> None:
    def coordinate_reads() -> list[tuple]:
        return [t for t in track_raw_indexing_calls if t == ((3,), np.dtype("float64"))]

    expected = _FULL_RANGE[operation](xr.open_dataset(str(dtype_store), engine="rustytree"))
    ds = xr.open_dataset(str(dtype_store), engine="rustytree", lazy_indexes=True)
    track_raw_indexing_calls.clear()

    got = _FULL_RANGE[operation](ds)
    assert coordinate_reads() == []
    assert not ds.xindexes["float64"].loaded

    # `equals`, not `assert_equal`, which also requires the exact Variable type.
    assert got.equals(expected)
    ds["float64"].values
    assert len(coordinate_reads()) == 1


# -- every kind and positional key, compared with a default open ------------------
#
# Each key is taken before the read (and used with the parent unread, or after
# the parent's values were read), after the coordinate's values were read and
# after its index was built, on the root (the coordinate only) and on `child`
# (which inherits it and holds `v` along it). The outcome compared is the
# selected labels and their dtype, whether `x` keeps an index, and `.sel` on the
# result, or the type of the exception any of these raises.

_KEYS = {
    "full": lambda n: slice(None),
    "unit-step": lambda n: slice(1, 3),
    "reversed": lambda n: slice(None, None, -1),
    "stepped": lambda n: slice(None, None, 2),
    "empty": lambda n: slice(2, 2),
    "empty-negative-step": lambda n: slice(1, 3, -1),
    # Empty selections whose composed range starts at -1, which once selected
    # labels after the read (review round 6): `range(n)[-n - 4::-1]` is
    # `range(-1, -1, -1)`, `range(n)[-n - 2:1:-2]` is `range(-1, 1, -2)` (or
    # `range(-1, 0, -2)`), and so is a slice past the end of a reversal.
    "empty-negative-step-before-the-start": lambda n: slice(-n - 4, None, -1),
    "empty-stepped-before-the-start": lambda n: slice(-n - 2, 1, -2),
    "past-the-end-of-a-reversal": lambda n: _Chain((slice(None, None, -1), slice(n, None))),
    "list": lambda n: [0, 2],
    "negative-list": lambda n: [-1],
    "ndarray": lambda n: np.array([2, 0]),
    "mask": lambda n: np.arange(n) % 2 == 0,
    "scalar": lambda n: 0,
    "negative-scalar": lambda n: -1,
    "out-of-range-scalar": lambda n: n,
    "out-of-range-list": lambda n: [0, n],
    "out-of-range-negative-list": lambda n: [-n - 1],
    "empty-list": lambda n: [],
    "empty-ndarray": lambda n: np.array([], dtype=int),
    "all-false-mask": lambda n: np.zeros(n, dtype=bool),
    "other-dim": lambda n: xr.Variable("y", np.zeros(2, dtype=int)),
    "other-dim-empty": lambda n: xr.Variable("y", np.zeros(0, dtype=int)),
    "2-d": lambda n: xr.Variable(("a", "b"), [[0, n - 1], [n - 1, 0]]),
    "2-d-empty": lambda n: xr.Variable(("a", "b"), np.zeros((0, 2), dtype=int)),
    "2-d-empty-columns": lambda n: xr.Variable(("a", "b"), np.zeros((2, 0), dtype=int)),
}
# The keys that select nothing: taken before the read of a `_PREDICTED_KINDS`
# coordinate, they keep the predicted dtype and index type.
_EMPTY_KEYS = {
    "empty",
    "empty-negative-step",
    "empty-negative-step-before-the-start",
    "empty-stepped-before-the-start",
    "past-the-end-of-a-reversal",
    "empty-list",
    "empty-ndarray",
    "all-false-mask",
    "other-dim-empty",
    "2-d-empty",
    "2-d-empty-columns",
}


def _read_values(ds: xr.Dataset) -> None:
    """Read the coordinate's values."""
    ds["x"].values


def _build_index(ds: xr.Dataset) -> None:
    """Build the coordinate's index."""
    ds.xindexes["x"].to_pandas_index()


# What is done to the root before the selection and after it: a selection taken
# before the read is compared with the parent unread, and with the parent's
# values read after the selection (review round 6).
_KEY_STATES: dict[str, tuple[Any, Any]] = {
    "unread": (None, None),
    "values-read": (_read_values, None),
    "index-built": (_build_index, None),
    "values-read-after-the-selection": (None, _read_values),
}


def _select_outcome(obj: Any, label: Any) -> Any:
    """The dtype of ``obj``'s `x` before and after its values are read, those
    values, whether it keeps an `x` index and that index's type and dtype, and
    the labels of ``obj.sel(x=label)`` and ``obj.sel(x=slice(None))``."""
    if isinstance(obj, type):  # the selection raised
        return obj
    return (
        str(obj["x"].dtype),  # before anything reads the labels
        # The index type before the read; an empty selection must not read.
        _try(lambda: type(obj.indexes["x"]).__name__) if "x" in obj.xindexes else None,
        _try(lambda: obj["x"].values.tolist()),
        _try(lambda: str(obj["x"].values.dtype)),
        "x" in obj.xindexes,
        _try(lambda: str(obj.indexes["x"].dtype)) if "x" in obj.xindexes else None,
        _try(lambda: obj.sel(x=label)["x"].values.tolist()),
        _try(lambda: obj.sel(x=slice(None))["x"].values.tolist()),
    )


@pytest.mark.filterwarnings("ignore:Can't decode floating point")
@pytest.mark.filterwarnings("ignore:Unable to decode time axis")
@pytest.mark.parametrize("key", list(_KEYS))
@pytest.mark.parametrize("kind", list(_KINDS))
def test_every_positional_key_matches_a_default_open(tmp_path: Path, kind: str, key: str) -> None:
    store = _kind_store(tmp_path, kind)
    values = _KINDS[kind][1]
    # A label present in the coordinate, for `.sel` on the result.
    label = values[0] if values.size else 0.0
    if kind == "cf-datetime":
        label = np.datetime64("2020-01-01T00", "ns")
    if kind.startswith("cftime-"):
        import cftime

        label = cftime.datetime(2000, 1, 1, calendar=_KINDS[kind][2]["calendar"])
    if kind == "cf-timedelta":
        label = np.timedelta64(1, "h").astype("timedelta64[ns]")
    if kind == "cf-datetime-old-reference":
        label = np.datetime64("1999-12-31T00", "ns")
    if kind == "cf-datetime-past-2262":
        import cftime

        label = cftime.DatetimeGregorian(2000, 1, 1)
    if kind == "cf-timedelta-coarse-unit":
        label = np.timedelta64(1, "s")
    if kind == "cf-datetime-coarse-unit":
        label = np.datetime64("2000-01-01T00:00:02")
    kwargs = _KIND_OPEN_KWARGS.get(kind, {})
    outcomes: dict[bool, dict[tuple[str, str], Any]] = {}
    for lazy_indexes in (False, True):
        outcomes[lazy_indexes] = {}
        for state, (before, after) in _KEY_STATES.items():
            for where in ("/", "child"):
                dt = _open(store, lazy_indexes, **kwargs)
                if before:
                    before(dt.to_dataset())
                ds = dt[where].to_dataset()
                selected = _try(lambda: _isel(ds, _KEYS[key](values.size)))
                if after:
                    after(dt.to_dataset())
                dtype = str(ds["x"].dtype)
                outcomes[lazy_indexes][state, where] = (dtype, _select_outcome(selected, label))

    if kind in _PREDICTED_KINDS:
        # Before the read the coordinate and its selections report the
        # prediction: compare what the read decides. Leave out the empty
        # selections: nothing in their outcome reads the coordinate, so all of
        # it is the prediction here
        # (`test_empty_selection_taken_before_the_read_follows_the_read` pins
        # what such a selection reports after the read).
        for outcome in outcomes.values():
            for where in ("/", "child"):
                _, selected = outcome.pop(("unread", where))
                if key not in _EMPTY_KEYS:
                    after = selected if isinstance(selected, type) else selected[1:]
                    outcome["unread-after-the-read", where] = after
    assert outcomes[True] == outcomes[False]


# -- which positional keys read, before the read ----------------------------------
#
# Each key is taken on a `chunks={}` open (so a dask indexer is accepted), and the
# reads of `x` at the selection are counted. Using the selected labels afterwards
# reads at most once more, and the result matches a default open.


def _unknown_length_empty() -> Any:
    """A dask indexer along `x` whose length is unknown (NaN) until computed,
    and is then 0."""
    key = da.from_array(np.array([0, 1, 2]))
    return xr.Variable("x", key[key > 5])


_READ_AT_SELECTION: dict[str, tuple[Any, int]] = {
    "slice": (lambda: slice(1, 3), 0),
    "reversed": (lambda: slice(None, None, -1), 0),
    "stepped": (lambda: slice(None, None, 2), 0),
    "stepped-negative": (lambda: slice(None, None, -2), 0),
    "list": (lambda: [0, 2], 0),
    "mask": (lambda: np.array([True, False, True, True]), 0),
    "other-dim": (lambda: xr.Variable("y", [0, 1]), 0),
    "2-d": (lambda: xr.Variable(("a", "b"), [[0, 1], [2, 3]]), 0),
    "dask": (lambda: xr.Variable("x", da.from_array(np.array([0, 2]))), 1),
    "empty-slice": (lambda: slice(2, 2), 0),
    "empty-negative-step": (lambda: slice(1, 3, -1), 0),
    "empty-stepped": (lambda: slice(3, 1, 2), 0),
    "empty-list": (lambda: [], 0),
    "all-false-mask": (lambda: np.zeros(4, dtype=bool), 0),
    "2-d-empty": (lambda: xr.Variable(("a", "b"), np.zeros((0, 2), dtype=int)), 0),
    "dask-empty": (lambda: xr.Variable("x", da.from_array(np.zeros(0, dtype=int))), 0),
    "dask-unknown-length-empty": (_unknown_length_empty, 1),
}


@pytest.mark.parametrize("key", list(_READ_AT_SELECTION))
def test_which_positional_keys_read_before_the_read(
    multilevel_zarr_store: Path, track_raw_indexing_calls: list[tuple], key: str
) -> None:
    make_key, reads_at_selection = _READ_AT_SELECTION[key]

    def x_reads() -> int:
        return len(_reads(track_raw_indexing_calls, X_SHAPE))

    outcomes = {}
    for lazy_indexes in (False, True):
        ds = _open(multilevel_zarr_store, lazy_indexes, chunks={})["volume_a"].to_dataset()
        track_raw_indexing_calls.clear()
        sub = _try(lambda: ds.isel(x=make_key()))
        if lazy_indexes:
            assert x_reads() == reads_at_selection
        if isinstance(sub, type):
            outcomes[lazy_indexes] = sub
            continue
        outcomes[lazy_indexes] = (
            sub["x"].dims,
            str(sub["x"].dtype),
            sub["x"].values.tolist(),
            "x" in sub.xindexes,
        )
        if lazy_indexes:
            # Using the labels reads at most once in all. Counted before `temp`
            # is read, which has the shape of `x`.
            assert x_reads() <= 1
        outcomes[lazy_indexes] += (sub["temp"].values.tolist(),)

    assert outcomes[True] == outcomes[False]
    # Both opens refuse only the unknown-length dask indexer: the selected
    # coordinate has a length, the selected `temp` does not.
    assert (outcomes[True] is ValueError) == (key == "dask-unknown-length-empty")


@pytest.mark.parametrize("kind", ["float64", "fixed-width-str"])
def test_out_of_range_selection_raises_at_the_selection_and_reads_nothing(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], kind: str
) -> None:
    ds = _open_lazy(_kind_store(tmp_path, kind))["child"].to_dataset()
    track_raw_indexing_calls.clear()
    for select in (
        lambda: ds.isel(x=4),
        lambda: ds.isel(x=[0, 4]),
        lambda: ds.isel(x=[-5]),
        lambda: ds["x"][4],
        lambda: ds.variables["x"][[1, -5]],
    ):
        with pytest.raises(IndexError, match="out of bounds"):
            select()
    assert track_raw_indexing_calls == []


# -- composed positions select exactly what numpy selects ---------------------------
#
# A selection taken before the read composes its key onto the positions of the
# coordinate (`_LazyLabels.select` and `locate`) and, once the coordinate is
# read, takes its labels from the read with `_as_key`. Regression (review round
# 6): an empty negative-step slice can compose to a range that starts at -1
# (`range(6)[-10::-1] == range(-1, -1, -1)`, `range(6)[-8:1:-2] == range(-1, 1,
# -2)`, and a slice past the end of a reversal), which `_as_key` turned into a
# slice that selects labels (`slice(-1, None, -1)` is all of them, reversed), so
# such a selection carried labels on a dimension of length 0 once the parent
# was read. The tests below compare the helpers with numpy for every slice of
# small sizes, every pair of them and samples of longer chains, with integer
# arrays and masks, and then the same selections on a store.

_SLICE_STEPS = (None, 1, 2, 3, -1, -2, -3)
_SIZES = range(7)


def _all_slices(n: int) -> list[slice]:
    """Every slice with start and stop None or in ``[-(n + 2), n + 2]`` and a
    step of `_SLICE_STEPS`."""
    bounds = [None, *range(-(n + 2), n + 3)]
    return [slice(a, b, s) for a in bounds for b in bounds for s in _SLICE_STEPS]


def _array_keys(m: int) -> list[np.ndarray]:
    """1-D integer keys within the bounds of ``m`` labels, and masks as the
    positions xarray turns them into before a selection sees them."""
    keys = [np.array([], dtype=np.intp)]
    if m:
        keys += [
            np.array([0]),
            np.array([-1]),
            np.array([m - 1, 0, m - 1]),
            np.arange(m)[::-1],
            np.arange(-m, 0),
        ]
    masks = [np.zeros(m, bool), np.ones(m, bool), np.arange(m) % 2 == 0, np.arange(m) % 3 == 1]
    return keys + [np.flatnonzero(mask) for mask in masks]


def _composed(holder: _LazyLabels) -> tuple:
    """What identifies a selection's holder: its composed positions."""
    _, positions = holder._root()
    if isinstance(positions, range):
        return ("range", positions.start, positions.stop, positions.step)
    return ("array", tuple(positions.tolist()))


def _labels_of(holder: _LazyLabels, base: np.ndarray) -> list:
    """The labels ``holder`` takes from the coordinate's read labels ``base``,
    as `_LazyLabels.read` takes them, and a check that its positions are
    positions of the coordinate."""
    _, positions = holder._root()
    if isinstance(positions, range):
        ends = (positions[0], positions[-1]) if positions else ()
    else:
        ends = (positions.min(), positions.max()) if positions.size else ()
    assert all(0 <= p < base.size for p in ends), positions
    return base[_as_key(positions)].tolist()


def test_as_key_selects_exactly_the_positions_of_every_range() -> None:
    # Every range of positions of a coordinate of up to 6 labels (composed
    # positions are positions of the coordinate) and every empty range, with
    # any start and stop, a step of either sign and length 0, 1 and more.
    checked = 0
    for n in _SIZES:
        base = np.arange(n)
        for start in range(-(n + 3), n + 4):
            for stop in range(-(n + 3), n + 4):
                for step in (*range(-(n + 3), 0), *range(1, n + 4), -1000, 1000):
                    positions = range(start, stop, step)
                    if not all(0 <= p < n for p in positions):
                        continue
                    assert base[_as_key(positions)].tolist() == list(positions), positions
                    assert _as_positions_array(positions).tolist() == list(positions)
                    checked += 1
    assert checked == 12_973


def test_composed_slices_select_what_numpy_selects() -> None:
    # Every slice of `_all_slices` and every pair of them (12,007,744 pairs for
    # sizes 0 to 6), and triples: every 29th slice after each distinct pair
    # (95,304). After a slice a selection is fully described by its composed
    # range (`_composed`), so the pairs are checked once per distinct range:
    # each slice that gives that range is checked to select numpy's labels, and
    # the range is then checked against every second slice (1,406,496 checks).
    pairs = checks = triples = 0
    for n in _SIZES:
        base = np.arange(n)
        root = _LazyLabels((n,), index=pd.Index(base))
        slices = _all_slices(n)
        firsts: dict[tuple, tuple[_LazyLabels, np.ndarray]] = {}
        for key in slices:
            holder, expected = root.select(key), base[key]
            assert _labels_of(holder, base) == expected.tolist(), (n, key)
            firsts.setdefault(_composed(holder), (holder, expected))
        seconds: dict[tuple, tuple[_LazyLabels, np.ndarray]] = {}
        for holder, labels in firsts.values():
            for key in slices:
                selected, expected = holder.select(key), labels[key]
                assert _labels_of(selected, base) == expected.tolist(), (n, key)
                seconds.setdefault(_composed(selected), (selected, expected))
                checks += 1
        for holder, labels in seconds.values():
            for key in slices[::29]:
                assert _labels_of(holder.select(key), base) == labels[key].tolist(), (n, key)
                triples += 1
        pairs += len(slices) ** 2
    assert (pairs, checks, triples) == (12_007_744, 1_406_496, 95_304)


def test_composed_arrays_and_masks_select_what_numpy_selects() -> None:
    # Integer arrays and masks composed onto every distinct slice selection and
    # onto each other, slices of a stride sample composed onto them, integers
    # and 2-D keys located in each (`locate`), and the labels read through
    # `_LazyLabels.read` from a read coordinate, as a selection takes them.
    checks = 0
    for n in _SIZES:
        base = np.arange(n) + 0.5
        root = _LazyLabels((n,), index=pd.Index(base))
        firsts = {}
        for key in [*_all_slices(n), *_array_keys(n)]:
            holder = root.select(key)
            firsts.setdefault(_composed(holder), (holder, base[key]))
        for holder, labels in firsts.values():
            m = labels.size
            keys = [*_array_keys(m), *_all_slices(n)[::7]]
            for key in keys:
                selected, expected = holder.select(key), labels[key]
                assert selected.read().tolist() == expected.tolist(), (n, key)
                checks += 1
                if isinstance(key, np.ndarray):
                    for again in _array_keys(expected.size):
                        twice = selected.select(again).read()
                        assert twice.tolist() == expected[again].tolist(), (n, key, again)
                        checks += 1
            for i in range(-m, m):
                located, at = holder.locate(i)
                assert located is root and base[at] == labels[i]
                checks += 1
            grid = np.arange(-m, m).reshape(2, m) if m else np.zeros((0, 2), dtype=np.intp)
            located, at = holder.locate(grid)
            assert base[at].tolist() == labels[grid].tolist()
            checks += 1
    assert checks == 262_591


def _unread_coordinate(base: np.ndarray) -> xr.Variable:
    """A lazily indexed coordinate over ``base``, unread, as an open makes one
    (a length-0 one has no labels to read and counts as read)."""
    var = xr.Variable("x", base)
    labels = _LazyLabels((base.size,), var) if base.size else _LazyLabels.of(var)
    adapter = _LazyIndexingAdapter(labels, base.dtype)
    return _LazyIndexVariable(("x",), adapter, fastpath=True)


def _variable_keys(n: int) -> list[Any]:
    """Keys of every kind `Variable.__getitem__` takes along one dimension of
    ``n`` labels: slices, integers (out of range too), lists, masks, a 0-d
    array and a 2-D key."""
    bounds = [None, -n - 2, -n, -1, 0, 1, n - 1, n, n + 2]
    keys: list[Any] = [slice(a, b, s) for a in bounds for b in bounds for s in (None, 2, -1, -2)]
    keys += [[], [0, -1], [n - 1, 0], [n], [-n - 1], np.zeros(n, bool), np.arange(n) % 2 == 0]
    keys += [0, -1, n, np.array(n - 1)]
    keys.append(xr.Variable(("a", "b"), np.zeros((0, 2), dtype=int) if not n else [[0, -1]]))
    return keys


def _numpy_key(key: Any) -> Any:
    return key.values if isinstance(key, xr.Variable) else key


@pytest.mark.parametrize("order", ["selection-first", "parent-first", "after-the-read"])
def test_chained_variable_selection_matches_numpy(order: str) -> None:
    # Every key of `_variable_keys`, and a fixed-stride sample of pairs, taken on
    # a coordinate variable through the whole selection path (`_index_get`):
    # used first, used after the coordinate was read, or taken after the read.
    chains = 0
    for n in _SIZES:
        base = np.arange(n) + 0.5
        firsts = [key for key in _variable_keys(n) if not isinstance(key, xr.Variable)]
        candidates = [(key,) for key in _variable_keys(n)]
        for i, first in enumerate(firsts):
            labels = _try(lambda first=first: base[first])
            if isinstance(labels, type) or np.ndim(labels) != 1:
                continue  # out of range, or a scalar
            seconds = _variable_keys(labels.size)
            candidates += [(first, second) for second in seconds[i % 61 :: 61]]
        for chain in candidates:
            coordinate = _unread_coordinate(base)
            if order == "after-the-read":
                coordinate.values

            def take(chain: tuple = chain, coordinate: xr.Variable = coordinate) -> Any:
                selected = coordinate
                for key in chain:
                    selected = selected[key]
                return selected

            selected = _try(take)
            if order == "parent-first":
                coordinate.values

            def expected(chain: tuple = chain) -> Any:
                labels = base
                for key in chain:
                    labels = labels[_numpy_key(key)]
                return labels

            want = _try(expected)
            if isinstance(want, type) or isinstance(selected, type):
                assert selected is want, (n, chain)
            else:
                assert selected.shape == np.shape(want), (n, chain)
                assert selected.values.tolist() == np.asarray(want).tolist(), (n, chain)
            chains += 1
    assert chains == 15_108


# The reviewers' three cases and a representative set of other chains, on a
# store of 6 float labels, against a default open.
_X6 = np.arange(6) + 0.5
_STORE_CHAINS: dict[str, _Chain] = {
    "empty-negative-step-before-the-start": _Chain((slice(-10, None, -1),)),
    "empty-stepped-before-the-start": _Chain((slice(-8, 1, -2),)),
    "past-the-end-of-a-reversal": _Chain((slice(None, None, -1), slice(6, None))),
    "past-the-end-of-a-stepped-reversal": _Chain((slice(None, None, -2), slice(3, None))),
    "empty-of-a-reversal-then-a-list": _Chain((slice(None, None, -1), slice(9, None), [])),
    "reversal-of-a-reversal": _Chain((slice(None, None, -1), slice(None, None, -1))),
    "reversal-through-position-0": _Chain((slice(4, None, -2),)),
    "stepped-reversal-past-position-0": _Chain((slice(None, None, -1), slice(1, None, 4))),
    "slice-of-a-stepped-reversal": _Chain((slice(None, None, -2), slice(-2, None))),
    "list-of-a-reversal": _Chain((slice(None, None, -1), [0, -1, 2])),
    "reversal-of-a-list": _Chain(([5, 0, 3, 3], slice(None, None, -1))),
    "mask-of-a-stepped-slice": _Chain((slice(1, None, 2), np.array([True, False, True]))),
    "scalar-of-a-reversal": _Chain((slice(None, None, -1), -1)),
    "2-d-of-a-reversal": _Chain(
        (slice(None, None, -1), xr.Variable(("a", "b"), [[0, -1], [2, 3]]))
    ),
}


def _store_of_x6(tmp_path: Path) -> Path:
    """A root `x` of `_X6` and a group `child` with a variable `v` along it."""
    path = tmp_path / "x6.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    root.create_array("x", shape=(6,), dtype="float64", dimension_names=("x",))[:] = _X6
    child = root.create_group("child")
    child.create_array("v", shape=(6,), dtype="float64", dimension_names=("x",))[:] = _X6 * 10
    return path


def _store_outcome(obj: Any) -> Any:
    """The sizes, labels and index length of ``obj``, and of its
    ``sel(x=slice(None))``."""
    if isinstance(obj, type):
        return obj
    indexed = "x" in obj.xindexes
    return (
        dict(obj.sizes),
        _try(lambda: obj["x"].values.tolist()),
        _try(lambda: len(obj.indexes["x"])) if indexed else None,
        _try(lambda: obj["v"].values.tolist()),
        _try(lambda: dict(obj.sel(x=slice(None)).sizes)) if indexed else None,
        _try(lambda: obj.sel(x=slice(None))["x"].values.tolist()) if indexed else None,
    )


@pytest.mark.parametrize("order", ["selection-first", "parent-first", "after-the-read"])
@pytest.mark.parametrize("chain", list(_STORE_CHAINS))
def test_composed_selection_on_a_store_matches_a_default_open(
    tmp_path: Path, chain: str, order: str
) -> None:
    store = _store_of_x6(tmp_path)
    keys = _STORE_CHAINS[chain]
    labels = _X6
    for key in keys:
        labels = labels[_numpy_key(key)]
    outcomes = {}
    for lazy_indexes in (False, True):
        dt = _open(store, lazy_indexes)
        ds = dt["child"].to_dataset()
        if order == "after-the-read":
            dt.to_dataset()["x"].values
        sub = _try(lambda: _isel(ds, keys))
        if order == "parent-first":
            dt.to_dataset()["x"].values
        outcomes[lazy_indexes] = _store_outcome(sub)
        if order == "selection-first":
            assert dt.to_dataset()["x"].values.tolist() == _X6.tolist()

    assert outcomes[True] == outcomes[False]
    assert outcomes[True][1] == np.asarray(labels).tolist()


# -- a deep copy of a selection taken before the read owns its labels ----------
#
# A deep copy of a scalar or 2-D selection taken before the read shares the
# original's data object (`CopyOnWriteArray.__deepcopy__` returns
# `type(self)(self.array)`), so that object must hand each caller labels of
# its own: a write through the copy's coordinate must not reach the original
# or the parent. A slice or a list selection stays an `IndexVariable`, whose
# write is refused (a `values` write only under pandas >= 3, so those cases
# are skipped under pandas 2). Whatever happens must be what happens on a
# default open.

_COPIED_SELECTIONS = {
    "scalar": 2,
    "2-d": xr.Variable(("a", "b"), [[0, 3], [2, 1]]),
    "slice": slice(1, 4),
    "list": [3, 1],
}
_DEEP_COPIES = {
    "copy-deep": lambda obj: obj.copy(deep=True),
    "copy.deepcopy": lambda obj: copy.deepcopy(obj),
}
_COPY_WRITES = {
    "values": lambda da: da.values.__setitem__((0,) * da.ndim, -99.0),
    "setitem": lambda da: da.__setitem__((0,) * da.ndim, -99.0),
}


@pytest.mark.parametrize("write", list(_COPY_WRITES))
@pytest.mark.parametrize("first", ["original", "copy", "neither"])
@pytest.mark.parametrize("deep_copy", list(_DEEP_COPIES))
@pytest.mark.parametrize("key", list(_COPIED_SELECTIONS))
def test_writing_to_a_deep_copy_of_a_selection_leaves_the_original(
    tmp_path: Path,
    track_raw_indexing_calls: list[tuple],
    key: str,
    deep_copy: str,
    first: str,
    write: str,
) -> None:
    if key in ("slice", "list") and write == "values" and not _PANDAS_3:
        pytest.skip(_PANDAS_3_REASON)
    store = _kind_store(tmp_path, "float64")
    labels = _KINDS["float64"][1]
    selection = _COPIED_SELECTIONS[key]
    expected = labels[getattr(selection, "values", selection)].tolist()
    outcomes = {}
    for lazy_indexes in (False, True):
        track_raw_indexing_calls.clear()
        ds = _open(store, lazy_indexes).to_dataset()
        sub = ds.isel(x=_COPIED_SELECTIONS[key])
        dup = _DEEP_COPIES[deep_copy](sub)
        if lazy_indexes:  # both taken before the read
            assert _reads(track_raw_indexing_calls, X_SHAPE) == []
        if first == "original":
            sub["x"].values
        elif first == "copy":
            dup["x"].values
        raised = _raised(lambda: _COPY_WRITES[write](dup["x"]))
        outcomes[lazy_indexes] = (
            raised,
            _try(lambda: dup["x"].values.tolist()),
            sub["x"].values.tolist(),
            ds["x"].values.tolist(),
            ds.xindexes["x"].to_pandas_index().tolist(),
        )

    assert outcomes[True] == outcomes[False]
    raised, _, original, parent, parent_index = outcomes[True]
    assert original == expected
    assert parent == parent_index == labels.tolist()
    if key in ("slice", "list"):
        assert raised is not None
