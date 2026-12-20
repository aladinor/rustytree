"""Pointwise (vectorized) selections read only the chunks that hold a point (#176).

A pointwise selection, such as ``isel(y=DataArray([0, 7], dims="p"),
x=DataArray([0, 7], dims="p"))``, picks one element per point. xarray used
to read it, on this backend, as the outer selection of the positions it
names along each axis (every combination, n x n cells for n points on a
diagonal) and pick the points from that in memory. Now the points go to
Rust as points, and only the chunks (and of a sharded array the inner
chunks) that hold one are fetched, as zarr-python's ``vindex`` does.

Every value check compares rustytree with ``engine="zarr"``, or with NumPy
fancy indexing of the array ``engine="zarr"`` reads, on a local Zarr v3
store and a local icechunk repository. The requests are compared with
zarr-python's in ``tests/test_partial_shards.py`` (``REQUEST_CASES``).
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import measurement_env, vars_by_name
from xarray.core import indexing
from zarr.codecs import BytesCodec

from rustytree._array import RustyBackendArray
from rustytree._rustytree import open_datatree

#: `grid`: 21 x 31 in chunks of 4 x 6, ragged along both axes, with the
#: chunks (1, 2) and (4, 4) never written. `cube`: 12 x 10 x 9 in shards of
#: 6 x 10 x 9 and inner chunks of 2 x 5 x 3, with the inner chunk at
#: (1, 0, 0) of the first shard never written.
GRID = (21, 31)
CUBE = (12, 10, 9)
SMALL = (9, 8)


def _write_layout(root: zarr.Group) -> None:
    grid = root.create_array(
        "grid",
        shape=GRID,
        chunks=(4, 6),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("y", "x"),
    )
    values = (10 + np.arange(np.prod(GRID)).reshape(GRID)).astype("float32")
    grid[...] = values
    for name, size in (("y", GRID[0]), ("x", GRID[1])):
        root.create_array(
            name, shape=(size,), chunks=(size,), dtype="float64", dimension_names=(name,)
        )[...] = 10.0 * np.arange(size)
    # Unwritten chunks: written whole with the fill value, which zarr-python
    # then does not store.
    grid[4:8, 12:18] = np.nan
    grid[16:20, 24:30] = np.nan
    cube = root.create_array(
        "cube",
        shape=CUBE,
        chunks=(2, 5, 3),
        shards=(6, 10, 9),
        dtype="int32",
        fill_value=-1,
        dimension_names=("t", "v", "w"),
    )
    cube[...] = np.arange(np.prod(CUBE), dtype="int32").reshape(CUBE)
    cube[2:4, 0:5, 0:3] = -1
    rng = np.random.default_rng(176)
    small_dims = ("r", "c")
    root.create_array(
        "big",
        shape=SMALL,
        chunks=(3, 4),
        dtype="int32",
        serializer=BytesCodec(endian="big"),
        dimension_names=small_dims,
    )[...] = rng.integers(-1000, 1000, SMALL, dtype="int32")
    root.create_array(
        "flags", shape=SMALL, chunks=(3, 4), dtype="bool", dimension_names=small_dims
    )[...] = rng.random(SMALL) < 0.5
    root.create_array(
        "fixed", shape=SMALL, chunks=(3, 4), dtype="<U4", fill_value="", dimension_names=small_dims
    )[...] = np.array([f"f{i}" for i in range(np.prod(SMALL))]).reshape(SMALL)
    words = root.create_array(
        "words", shape=SMALL, chunks=(3, 4), dtype=str, fill_value="", dimension_names=small_dims
    )
    words[...] = np.array([f"w{i}" * (i % 3 + 1) for i in range(np.prod(SMALL))]).reshape(SMALL)
    words[3:6, 4:8] = ""  # an unwritten chunk


KINDS = ["vanilla", "icechunk"]


def _build(kind: str, tmp_path: Path, write: Any) -> tuple[Any, Any]:
    """Write a store of ``kind``; return what rustytree opens and what
    ``engine="zarr"`` opens."""
    if kind == "vanilla":
        path = tmp_path / "store.zarr"
        write(zarr.create_group(store=str(path), zarr_format=3))
        return str(path), str(path)
    path = tmp_path / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    write(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("pointwise")
    return str(path), repo.readonly_session("main").store


@pytest.fixture(scope="module", params=KINDS)
def stores(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    return _build(request.param, tmp_path_factory.mktemp(request.param), _write_layout)


def P(values: Any, dims: Any = "p") -> xr.DataArray:  # noqa: N802
    """An indexer along new dimension(s) `dims`."""
    return xr.DataArray(np.asarray(values), dims=dims)


_YY, _XX = np.meshgrid(np.arange(GRID[0]), np.arange(GRID[1]), indexing="ij")
_MASK = np.zeros(GRID, dtype=bool)
_MASK[[0, 3, 5, 17, 20], [0, 30, 13, 25, 6]] = True
_RNG = np.random.default_rng(7)

#: `(array, selection)`: points on a diagonal, out of order with repeats,
#: one, none, all, at array and chunk edges, in unwritten chunks, negative,
#: 2-D indexers, indexers of different shapes that broadcast, a scalar beside
#: them, points with a slice (also between two point axes, and reversed),
#: a mask's points (`np.nonzero`), a whole shard's inner chunks, and points
#: of every dtype kind.
CASES: list[tuple[str, dict[str, Any]]] = [
    ("grid", {"y": P([0, 4, 8, 20]), "x": P([0, 6, 12, 30])}),
    ("grid", {"y": P([20, 0, 7, 7, 3, 0]), "x": P([30, 1, 13, 13, 29, 1])}),
    ("grid", {"y": P([5]), "x": P([7])}),
    ("grid", {"y": P(np.array([], dtype=int)), "x": P(np.array([], dtype=int))}),
    ("grid", {"y": P(_YY.ravel()), "x": P(_XX.ravel())}),
    ("grid", {"y": P([3, 4, 19, 20, 0]), "x": P([5, 6, 29, 30, 0])}),
    ("grid", {"y": P([5, 17, 0, 6]), "x": P([13, 25, 0, 17])}),
    ("grid", {"y": P([-1, 0, -21]), "x": P([-31, 3, -2])}),
    ("grid", {"y": P([[0, 5], [20, 3]], ("a", "b")), "x": P([[1, 1], [30, 7]], ("a", "b"))}),
    ("grid", {"y": P([0, 9, 20], "a"), "x": P([[1, 2], [3, 4], [5, 30]], ("a", "b"))}),
    ("grid", {"y": P([[0, 1], [2, 20]], ("a", "b")), "x": P([5, 30], "b")}),
    ("grid", {"y": P([0, 9, 20]), "x": 4}),
    ("grid", {"y": P(np.nonzero(_MASK)[0]), "x": P(np.nonzero(_MASK)[1])}),
    ("grid", {"y": P(_RNG.integers(0, 21, 300)), "x": P(_RNG.integers(0, 31, 300))}),
    ("cube", {"t": P([0, 11, 5, 5]), "v": P([9, 0, 4, 4]), "w": slice(2, 8)}),
    ("cube", {"t": P([0, 11, 6]), "w": P([8, 0, 4]), "v": slice(1, 9, 3)}),
    ("cube", {"t": P([1, 7, 10]), "v": P([2, 8, 3]), "w": slice(None, None, -2)}),
    ("cube", {"t": P([2, 3, 0]), "v": P([0, 4, 9]), "w": P([0, 2, 8])}),
    (
        "cube",
        {
            "t": P(_RNG.integers(0, 12, 200)),
            "v": P(_RNG.integers(0, 10, 200)),
            "w": P(_RNG.integers(0, 9, 200)),
        },
    ),
    (
        "cube",
        {
            "t": P(np.repeat(np.arange(0, 6, 2), 6)),
            "v": P(np.tile([0, 5], 9)),
            "w": P(np.tile([0, 3, 6], 6)),
        },
    ),
    ("cube", {"t": P([[0, 11], [6, 6]], ("a", "b")), "v": P([3, 9], "b"), "w": 2}),
    # Two indexers joined into one group of points by a third that shares a
    # dimension with each.
    (
        "cube",
        {
            "t": P([0, 11, 5], "a"),
            "v": P([3, 9], "b"),
            "w": P([[0, 8], [4, 1], [2, 2]], ("a", "b")),
        },
    ),
    # A group of points along `b` after `a`, along which no indexer varies
    # (a copy), and positions along `c` of their own.
    ("cube", {"t": P([[0, 11], [0, 11]], ("a", "b")), "v": P([3, 9], "b"), "w": P([7, 2, 5], "c")}),
    ("big", {"r": P([8, 0, 4, 4]), "c": P([7, 0, 3, 3])}),
    ("flags", {"r": P([8, 0, 4, 4, 2]), "c": P([7, 0, 3, 3, 6])}),
    ("fixed", {"r": P([8, 0, 4, 4]), "c": P([7, 0, 3, 5])}),
    ("words", {"r": P([8, 0, 4, 4, 1]), "c": P([7, 0, 5, 3, 1])}),
]

#: How the dataset is opened. On a `chunks={}` open dask reads each block
#: with a basic key and picks the points itself, so that open does not reach
#: `_vectorized_indexing_method`: it checks that the values are unchanged.
OPENS = {
    "default": {},
    "lazy_indexes": {"lazy_indexes": True},
    "chunks={}": {"chunks": {}},
}


def _assert_same(got: xr.DataArray, want: xr.DataArray, what: str) -> None:
    assert got.dims == want.dims, what
    assert got.shape == want.shape, what
    got_values, want_values = got.values, want.values
    assert got_values.dtype == want_values.dtype, what
    if got_values.dtype.kind in "OTU":
        assert got_values.tolist() == want_values.tolist(), what
    else:
        np.testing.assert_array_equal(got_values, want_values, err_msg=what)


@pytest.mark.parametrize("case", range(len(CASES)))
@pytest.mark.parametrize("open_kwargs", OPENS.values(), ids=OPENS.keys())
def test_pointwise_isel_matches_zarr_engine(stores: tuple, open_kwargs: dict, case: int) -> None:
    """Every pointwise selection gives what `engine="zarr"` gives: values,
    dtype, dimensions and their order (NumPy's rule, as xarray applies it,
    for a slice between two point axes)."""
    if "chunks" in open_kwargs:
        pytest.importorskip("dask")
    source, zarr_store = stores
    name, selection = CASES[case]
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False)
    actual = xr.open_dataset(source, engine="rustytree", cache=False, **open_kwargs)
    _assert_same(
        actual[name].isel(selection), reference[name].isel(selection), f"{name}[{selection}]"
    )


@pytest.mark.parametrize("open_kwargs", OPENS.values(), ids=OPENS.keys())
def test_sel_nearest_by_points_matches_zarr_engine(stores: tuple, open_kwargs: dict) -> None:
    """`.sel(..., method="nearest")` with indexers along a new dimension
    selects points, as `engine="zarr"` does (on the `chunks={}` open, values
    only: see `OPENS`)."""
    if "chunks" in open_kwargs:
        pytest.importorskip("dask")
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False)
    actual = xr.open_dataset(source, engine="rustytree", cache=False, **open_kwargs)
    labels = {"y": P([1.0, 199.0, 55.0, 55.0]), "x": P([9.0, 0.0, 301.0, 128.0])}
    _assert_same(
        actual["grid"].sel(labels, method="nearest"),
        reference["grid"].sel(labels, method="nearest"),
        "nearest",
    )


def test_points_outside_the_array_raise_index_error(stores: tuple) -> None:
    """A point past either end raises `IndexError`, as with `engine="zarr"`
    (whose `BoundsCheckError` is one)."""
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False)
    actual = xr.open_dataset(source, engine="rustytree", cache=False)
    for selection in ({"y": P([0, 21]), "x": P([0, 1])}, {"y": P([0, -22]), "x": P([0, 1])}):
        with pytest.raises(IndexError):
            reference["grid"].isel(selection).values  # noqa: B018
        with pytest.raises(IndexError, match="out of bounds for axis 0 with size 21"):
            actual["grid"].isel(selection).values  # noqa: B018
    # Nothing selected (an empty slice): the positions are still checked,
    # as NumPy checks them, and an empty array checks none.
    arr = RustyBackendArray(vars_by_name(open_datatree(source))["grid"]["handle"])
    values = reference["grid"].values
    with pytest.raises(IndexError, match="out of bounds for axis 0 with size 21"):
        values[np.array([21]), 0:0]  # noqa: B018
    with pytest.raises(IndexError, match="out of bounds for axis 0 with size 21"):
        arr._vectorized_indexing_method((np.array([21]), slice(0, 0)))
    empty = arr._vectorized_indexing_method((np.array([], dtype=np.intp), np.array([99])))
    assert empty.shape == values[np.array([], dtype=np.intp), np.array([99])].shape == (0,)


def _vector_keys(shape: tuple[int, ...]) -> list[tuple[Any, ...]]:
    """Vectorized keys as a direct caller may pass them: arrays of other
    integer dtypes and byte orders, read-only, strided, of different numbers
    of dimensions (broadcast from the left), with slices (whose dimensions go
    last), integers, empty ones; three or more unevenly spaced points, so
    they reach `read_subset(points=)`."""
    n, m = shape[0], shape[1]
    rest = (slice(None),) * (len(shape) - 2)
    read_only = np.array([0, 2, n - 1])
    read_only.flags.writeable = False
    keys: list[tuple[Any, ...]] = []
    for dtype in (np.int64, np.int32, np.uint64, ">i8", ">u4", np.int8, np.uint8, np.int16):
        rows = np.array([n - 1, 0, 2, 2], dtype=dtype)
        keys.append((rows, np.array([0, m - 1, 1, 1], dtype=dtype), *rest))
    keys += [
        (read_only, np.array([1, 0, m - 1]), *rest),
        ((np.array([0, 9, 1, 9, 2, 9]) % n)[::2], np.array([m - 1, 0, 1]), *rest),
        (np.array([-1, 0, -n]), np.array([-m, 1, -1]), *rest),
        (np.array([[0, 1], [n - 1, 2]]), np.array([m - 1, 0]), *rest),
        (np.array([], dtype=np.intp), np.array([], dtype=np.intp), *rest),
        (np.array([0, n - 1, 1]), slice(None, None, -2), *rest),
        (slice(1, None, 2), np.array([0, m - 1, 1]), *rest),
        (n - 1, np.array([0, m - 1, 1]), *rest),
    ]
    if len(shape) == 3:
        k = shape[2]
        keys += [
            (np.array([0, n - 1, 3]), slice(1, None, 3), np.array([k - 1, 0, 1])),
            (np.array([[0], [n - 1]]), np.array([1, m - 1, 0]), np.array([[k - 1], [0]])),
            # Points joined through the third array, which varies with both.
            (
                np.array([[0], [n - 1], [2]]),
                np.array([[1, m - 1]]),
                np.array([[0, 1], [k - 1, 2], [3, 0]]),
            ),
            # Points along the second result dimension, positions of their
            # own along the third, and a copy along the first.
            (
                np.array([[[0], [n - 1]], [[0], [n - 1]]]),
                np.array([[[1], [m - 1]]]),
                np.array([[[k - 1, 0, 2]]]),
            ),
        ]
    return keys


def test_vectorized_indexing_matches_numpy(stores: tuple) -> None:
    """`_vectorized_indexing_method`, called directly, matches xarray's own
    vectorized indexing of the array `engine="zarr"` reads (NumPy's
    advanced indexing, with sliced dimensions last), for keys of every
    integer dtype and layout."""
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False).load()
    handles = vars_by_name(open_datatree(source))
    for name in ("grid", "cube", "big", "words"):
        arr = RustyBackendArray(handles[name]["handle"])
        values = reference[name].values
        full = indexing.NumpyIndexingAdapter(values)
        for key in _vector_keys(values.shape):
            want = full.vindex[indexing.VectorizedIndexer(_numpy_key(key, values.ndim))]
            got = arr._vectorized_indexing_method(key)
            assert got.shape == want.shape, (name, key)
            assert got.dtype == want.dtype, (name, key)
            if got.dtype.kind == "T":
                assert got.tolist() == want.tolist(), (name, key)
            else:
                np.testing.assert_array_equal(got, want, err_msg=f"{name}[{key}]")


def _numpy_key(key: tuple[Any, ...], ndim: int) -> tuple[Any, ...]:
    """`key` as xarray's `VectorizedIndexer` takes it: arrays of one number
    of dimensions, integers as 0-D arrays."""
    arrays = [np.asarray(k) for k in key if not isinstance(k, slice)]
    depth = max(a.ndim for a in arrays)
    return tuple(
        k
        if isinstance(k, slice)
        else np.asarray(k).reshape((1,) * (depth - np.ndim(k)) + np.shape(k))
        for k in key
    )


class _Recorder:
    """A stand-in for a `ZarrsArrayHandle` that records the `positions` and
    `points` of each `read_subset` call and returns zeros of the read's
    size."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape, self.dtype, self.read_dtype = shape, "int32", "int32"
        self.calls: list[tuple[Any, Any]] = []

    def read_subset(
        self, ranges: Any, steps: Any = None, *, positions: Any = None, points: Any = None
    ) -> Any:
        self.calls.append((positions, points))
        steps = steps or [1] * len(ranges)
        positions = positions or [None] * len(ranges)
        sizes = [
            len(range(start, stop, step)) if listed is None else len(listed)
            for (start, stop), step, listed, pointed in zip(
                ranges, steps, positions, points or [None] * len(ranges), strict=True
            )
            if pointed is None
        ]
        count = next((len(p) for p in points or [] if p is not None), 1)
        return np.zeros(count * int(np.prod(sizes)), dtype=np.int32)


def test_pointwise_keys_reach_rust_as_points() -> None:
    """A vectorized key whose arrays vary together reaches `read_subset` as
    `points=` (contiguous `uint64` arrays in the key's order, repeats kept),
    with an axis the arrays leave alone read as its own positions; arrays
    that vary along dimensions of their own (an outer selection in
    disguise) are read as positions, and an outer key never sends points."""
    handle = _Recorder((21, 31, 9))
    arr = RustyBackendArray(handle)
    rows, cols = np.array([20, 0, 7, 7]), np.array([30, 1, 13, 13])
    arr[indexing.VectorizedIndexer((rows, cols, np.array([1, 1, 1, 1])))]
    positions, points = handle.calls[-1]
    assert points[2] is None and positions == [None] * 3
    for got, want in ((points[0], rows), (points[1], cols)):
        assert got.dtype == np.uint64 and got.flags.c_contiguous
        assert got.tolist() == want.tolist()
    # Points on the first two axes, uneven positions along the third (the
    # broadcast layout xarray hands over for a slice beside points).
    arr[
        indexing.VectorizedIndexer(
            (
                rows[:, None] + 0 * np.arange(3),
                cols[:, None] + 0 * np.arange(3),
                np.broadcast_to(np.array([0, 4, 5]), (4, 3)),
            )
        )
    ]
    positions, points = handle.calls[-1]
    assert points[2] is None and positions[2].tolist() == [0, 4, 5]
    assert points[0].tolist() == rows.tolist()
    # Each array varies along a dimension of its own: no points.
    arr[
        indexing.VectorizedIndexer(
            (np.array([[0], [20], [3]]), np.array([[1, 30, 4]]), np.array([[2]]))
        )
    ]
    assert handle.calls[-1][1] is None
    arr[indexing.OuterIndexer((np.array([0, 3, 20]), np.array([1, 4, 30]), slice(None)))]
    assert handle.calls[-1][1] is None


def test_read_subset_checks_its_points(stores: tuple) -> None:
    """`read_subset(..., points=...)` reads one element per point, in order,
    repeats and all, and refuses, with an error and no panic, arrays that
    reach past their dimension, are not contiguous, not `uint64`, of
    different lengths, of the wrong number, or a dimension that also has
    positions."""
    source, zarr_store = stores
    handle = vars_by_name(open_datatree(source))["grid"]["handle"]
    whole = xr.open_dataset(zarr_store, engine="zarr", consolidated=False)["grid"].values
    ranges = [(0, 21), (0, 31)]

    def u64(*positions: int) -> np.ndarray:
        return np.array(positions, dtype=np.uint64)

    got = handle.read_subset(ranges, points=[u64(20, 0, 5, 5), u64(30, 1, 13, 13)])
    np.testing.assert_array_equal(got, whole[[20, 0, 5, 5], [30, 1, 13, 13]])
    # Points along one axis, positions along the other: one row per point.
    got = handle.read_subset(ranges, points=[u64(3, 0, 3), None], positions=[None, u64(0, 2, 30)])
    np.testing.assert_array_equal(got, whole[[3, 0, 3]][:, [0, 2, 30]].ravel())
    assert handle.read_subset(ranges, points=[u64(), u64()]).size == 0
    np.testing.assert_array_equal(handle.read_subset(ranges, points=[None, None]), whole.ravel())
    # Each check of `selection_points` (src/array.rs), by its error type and
    # message, in the order the checks run.
    for points in ([u64(0)], [u64(0), u64(0), u64(0)]):
        with pytest.raises(IndexError, match=rf"^expected 2 point arrays, got {len(points)}$"):
            handle.read_subset(ranges, points=points)
    with pytest.raises(ValueError, match=r"^dimension 0 has both positions and points$"):
        handle.read_subset(ranges, points=[u64(0, 1), u64(0, 1)], positions=[u64(0, 3), None])
    with pytest.raises(ValueError, match=r"^points\[0\] must be a contiguous array$"):
        handle.read_subset(ranges, points=[u64(1, 2, 3, 4)[::2], u64(0, 1)])
    for points, message in (
        ([u64(0, 21), u64(0, 1)], r"^points\[0\] reach 21, past dim size 21$"),
        ([u64(0, 1), u64(0, 31)], r"^points\[1\] reach 31, past dim size 31$"),
    ):
        with pytest.raises(IndexError, match=message):
            handle.read_subset(ranges, points=points)
    with pytest.raises(ValueError, match=r"^points\[1\] holds 3 points, points\[0\] 2$"):
        handle.read_subset(ranges, points=[u64(0, 1), u64(0, 1, 2)])
    # Not a 1-D `uint64` array: refused by PyO3 when it takes the argument.
    for points in (
        np.array([1, 5]),
        [1, 5],
        np.array([1, 5], dtype=">u8"),
        np.array([[1], [5]], dtype=np.uint64),
    ):
        with pytest.raises(TypeError):
            handle.read_subset(ranges, points=[points, u64(0, 1)])


def test_points_fetch_no_chunk_without_one(tmp_path: Path) -> None:
    """The issue's reproducer: an 8 x 8 array of 1 x 1 chunks in which every
    chunk but the two the points need is corrupt, so reading any other
    fails. The outer selection of the points' rows and columns would read
    (0, 7) and (7, 0)."""
    path = tmp_path / "s.zarr"
    arr = zarr.create_group(str(path), zarr_format=3).create_array(
        "v", shape=(8, 8), chunks=(1, 1), dtype="i4", dimension_names=["t", "y"]
    )
    arr[...] = np.arange(64).reshape(8, 8)
    for i in range(8):
        for j in range(8):
            if (i, j) not in {(0, 0), (7, 7), (3, 5)}:
                (path / "v" / "c" / str(i) / str(j)).write_bytes(b"corrupt")
    ds = xr.open_dataset(path, engine="rustytree", cache=False)
    points = {"t": P([0, 7, 3, 0]), "y": P([0, 7, 5, 0])}
    np.testing.assert_array_equal(ds["v"].isel(points).values, [0, 63, 29, 0])
    with pytest.raises(ValueError, match="zarrs read failed"):
        ds["v"].isel(t=[0, 7], y=[0, 7]).values  # noqa: B018


def test_pickled_array_reads_points_in_another_process(tmp_path: Path) -> None:
    """A variable on an icechunk session, pickled and read in a new process,
    reads points as it does here."""
    _, session_store = _build("icechunk", tmp_path, _write_layout)
    ds = xr.open_dataset(session_store, engine="rustytree", cache=False)
    selection = {"t": P([0, 11, 5, 2]), "v": P([9, 0, 4, 0]), "w": slice(2, 8)}
    want = ds["cube"].isel(selection).values
    payload = tmp_path / "cube.pickle"
    payload.write_bytes(pickle.dumps((ds["cube"], selection)))
    script = (
        "import pickle, sys; import numpy as np; "
        "da, sel = pickle.loads(open(sys.argv[1], 'rb').read()); "
        "np.save(sys.argv[2], da.isel(sel).values)"
    )
    out = tmp_path / "out.npy"
    subprocess.run(
        [sys.executable, "-c", script, str(payload), str(out)], check=True, env=measurement_env()
    )
    np.testing.assert_array_equal(np.load(out), want)


# Peak memory of one pointwise read, measured in a fresh interpreter as in
# `test_stepped_reads.py`: writing 5 to /proc/self/clear_refs resets the
# peak-RSS mark (VmHWM). Prints the growth and the result size, in MB.
_PEAK_SCRIPT = """
import sys
import numpy as np
import xarray as xr

def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

ds = xr.open_dataset(sys.argv[1], engine="rustytree", cache=False)
rng = np.random.default_rng(0)
points = {d: xr.DataArray(rng.integers(0, 4000, 4000), dims="p") for d in ("y", "x")}
var = ds["v"].isel(points)
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
values = var.values
print((status_kb("VmHWM") - before) / 1024, values.nbytes / 2**20)
"""

#: Peak-memory growth allowed for the read below: 4,000 random points of a
#: 4,000 x 4,000 float32 array in chunks of 100 x 100. The outer selection
#: of their rows and columns, as read before #176, holds about 2,500 x
#: 2,500 cells (24 MiB) and decodes every chunk of the array.
_PEAK_LIMIT_MB = 12


def _write_plane(root: zarr.Group) -> None:
    """4,000 x 4,000 float32 in 100 x 100 chunks, each chunk constant, so
    the store is small on disk while each chunk decodes to 40 KB."""
    v = root.create_array(
        "v", shape=(4000, 4000), chunks=(100, 100), dtype="float32", dimension_names=("y", "x")
    )
    v[...] = np.repeat(np.repeat(np.arange(1600, dtype="float32").reshape(40, 40), 100, 0), 100, 1)


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc")
@pytest.mark.parametrize("kind", KINDS)
def test_pointwise_read_memory_follows_the_points(tmp_path: Path, kind: str) -> None:
    """Peak memory of a pointwise read is the result, the points and the
    chunks in flight, not the outer selection of the points' rows and
    columns. The decode threads are pinned (`RAYON_NUM_THREADS`), so the
    chunks in flight do not depend on the CPU count."""
    source, _ = _build(kind, tmp_path, _write_plane)
    result = subprocess.run(
        [sys.executable, "-c", _PEAK_SCRIPT, source],
        capture_output=True,
        text=True,
        check=True,
        env={**measurement_env(), "RAYON_NUM_THREADS": "4"},
    )
    growth_mb, result_mb = map(float, result.stdout.split())
    assert result_mb == pytest.approx(4000 * 4 / 2**20)
    assert growth_mb < _PEAK_LIMIT_MB, (
        f"a pointwise read of {result_mb:.3f} MB grew peak RSS by {growth_mb:.0f} MB"
    )
