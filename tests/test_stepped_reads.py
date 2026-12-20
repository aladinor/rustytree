"""Stepped selections fetch only the chunks that hold a selected position (#118).

A slice with a step other than 1 used to read the whole unit-step range from
its first to its last selected position and apply the step in NumPy. On a
store with one chunk per position along the stepped axis, that decoded every
chunk in the gaps. Now only the chunks holding a selected position are
fetched, and peak memory follows the selection.

So does a selection by a list of positions, such as ``isel(t=[0, 63])``
(#162), which xarray used to read as the slice from the first to the last
position.

Every value check compares rustytree with ``engine="zarr"`` (or NumPy) over
the same data, on a local Zarr v3 store and a local icechunk repository.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import measurement_env, vars_by_name

from xarray.core import indexing

from rustytree._array import RustyBackendArray
from rustytree._rustytree import open_datatree


class Spec(NamedTuple):
    """One test array; ``written`` lists the chunk indices that are written,
    the rest read as ``fill``."""

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str
    fill: Any
    written: list[tuple[int, ...]] | None  # None: every chunk


# Chunk size 1 and chunks longer than the steps, ragged edges, unwritten
# chunks (at a ragged edge and inside), 1-D to 3-D, numeric and string.
ARRAYS: dict[str, Spec] = {
    "one_1d": Spec((40,), (1,), "float64", np.nan, None),
    "long_1d": Spec((50,), (8,), "int32", -9, [(0,), (2,), (3,), (6,)]),
    "one_2d": Spec(
        (23, 11), (1, 4), "float32", np.nan, [(r, c) for r in range(23) for c in (0, 2)]
    ),
    "mixed_3d": Spec((17, 6, 9), (5, 1, 4), "float64", np.nan, [(0, 0, 0), (1, 2, 1), (3, 5, 2)]),
    "one_3d": Spec((30, 3, 4), (1, 3, 4), "int16", 7, None),
    "strings_1d": Spec((19,), (1,), "string", "", [(i,) for i in range(0, 19, 2)]),
    "strings_2d": Spec((9, 7), (4, 3), "string", "", [(0, 0), (1, 2), (2, 1)]),
}


#: Dimension coordinates (self-named 1-D arrays, chunked like their array
#: along that axis) for some axes, so that the `lazy_indexes=True` open
#: selects through a lazy index.
COORDS: dict[str, list[int]] = {"one_1d": [0], "long_1d": [0], "mixed_3d": [0, 2], "one_3d": [0]}


def _values(name: str, spec: Spec) -> np.ndarray:
    """The array's values where written, never equal to the fill value."""
    values = 10 + np.arange(int(np.prod(spec.shape))).reshape(spec.shape)
    if spec.dtype == "string":
        return np.array([f"{name}-{v}" for v in values.ravel()], dtype=object).reshape(spec.shape)
    return values.astype(spec.dtype)


def _write_layout(root: zarr.Group) -> None:
    for name, spec in ARRAYS.items():
        arr = root.create_array(
            name,
            shape=spec.shape,
            chunks=spec.chunks,
            dtype=spec.dtype,
            fill_value=spec.fill,
            dimension_names=tuple(f"{name}_{axis}" for axis in range(len(spec.shape))),
        )
        values = _values(name, spec)
        if spec.written is None:
            arr[...] = values
            continue
        for idx in spec.written:
            region = tuple(
                slice(i * c, min((i + 1) * c, n))
                for i, c, n in zip(idx, spec.chunks, spec.shape, strict=True)
            )
            arr[region] = values[region]
        assert arr.nchunks_initialized == len(spec.written), name
    for name, axes in COORDS.items():
        spec = ARRAYS[name]
        for axis in axes:
            dim = f"{name}_{axis}"
            root.create_array(
                dim,
                shape=(spec.shape[axis],),
                chunks=(spec.chunks[axis],),
                dtype="int64",
                dimension_names=(dim,),
            )[:] = 100 * np.arange(spec.shape[axis])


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
    session.commit("stepped")
    return str(path), repo.readonly_session("main").store


@pytest.fixture(scope="module", params=KINDS)
def stores(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    return _build(request.param, tmp_path_factory.mktemp(request.param), _write_layout)


def _axis_slices(n: int) -> list[slice]:
    """Steps 2, 3 and 7 and negative steps, with and without bounds."""
    return [
        slice(None, None, 2),
        slice(None, None, 3),
        slice(None, None, 7),
        slice(1, n - 1, 2),
        slice(2, None, 3),
        slice(None, n - 2, 7),
        slice(None, None, -1),
        slice(None, None, -2),
        slice(n - 2, 0, -3),
        slice(None, 1, -7),
    ]


def _keys(shape: tuple[int, ...]) -> list[tuple[slice, ...]]:
    """Each axis slice on one axis at a time, and steps on two axes at once."""
    whole = [slice(None)] * len(shape)
    keys = []
    for axis, n in enumerate(shape):
        for sl in _axis_slices(n):
            key = list(whole)
            key[axis] = sl
            keys.append(tuple(key))
    pairs = [
        (slice(None, None, 2), slice(1, None, 3)),
        (slice(None, None, -2), slice(None, None, 7)),
        (slice(1, None, 3), slice(None, None, -1)),
    ]
    for first in range(len(shape)):
        for second in range(first + 1, len(shape)):
            for a, b in pairs:
                key = list(whole)
                key[first], key[second] = a, b
                keys.append(tuple(key))
    return keys


def _list_keys(shape: tuple[int, ...]) -> list[tuple[Any, ...]]:
    """Lists of positions on one axis at a time: unsorted, repeated,
    reversed, negative, at both ends, evenly spaced (read as a step), one
    position, none, an evenly spaced boolean mask (read as a step) and a
    dense uneven one (read as positions); and lists on two axes at once,
    beside a stepped slice and an integer."""
    whole = [slice(None)] * len(shape)
    keys: list[tuple[Any, ...]] = []
    for axis, n in enumerate(shape):
        lists: list[Any] = [
            [0, n - 1],
            [n - 1, 0],
            [n // 2, 0, n // 2],
            [-1, 0, -n],
            [n - 1],
            [],
            sorted({0, 1, n // 2, n - 1}),
            list(range(0, n, 3)),
            np.arange(n) % 4 == 1,
            np.random.default_rng(axis).random(n) < 0.5,
        ]
        for listed in lists:
            key = list(whole)
            key[axis] = listed
            keys.append(tuple(key))
    for first in range(len(shape)):
        for second in range(first + 1, len(shape)):
            n, m = shape[first], shape[second]
            for a, b in [
                ([n - 1, 0, 1], [m // 2, m - 1]),
                ([1, 1], slice(None, None, -2)),
                (slice(1, None, 3), [m - 1, 0]),
                ([0, n - 1], m // 2),
            ]:
                key = list(whole)
                key[first], key[second] = a, b
                keys.append(tuple(key))
    return keys


#: The keys of the value checks: stepped slices, and lists of positions (#162).
KEYS = {"stepped": _keys, "lists": _list_keys}

OPENS = {
    "default": {},
    "lazy_indexes": {"lazy_indexes": True},
    "chunks={}": {"chunks": {}},
}


@pytest.mark.parametrize("keys", KEYS.values(), ids=KEYS.keys())
@pytest.mark.parametrize("open_kwargs", OPENS.values(), ids=OPENS.keys())
def test_stepped_isel_matches_zarr_engine(stores: tuple, open_kwargs: dict, keys: Any) -> None:
    """Every stepped `isel`, and every `isel` by lists of positions (in the
    order and with the repeats the lists ask for), reads what
    `engine="zarr"` reads: values, shape and dtype. On a `chunks={}` open
    dask fuses the stepped getitem into each chunk's read."""
    if "chunks" in open_kwargs:
        pytest.importorskip("dask")
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False).load()
    actual_ds = xr.open_dataset(source, engine="rustytree", cache=False, **open_kwargs)
    for name, spec in ARRAYS.items():
        dims = reference[name].dims
        for key in keys(spec.shape):
            sel = dict(zip(dims, key, strict=True))
            expected = reference[name].isel(sel).values
            actual = actual_ds[name].isel(sel).values
            assert actual.shape == expected.shape, (name, key)
            assert actual.dtype == expected.dtype, (name, key)
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}[{key}]")
            for coord in COORDS.get(name, []):
                dim = f"{name}_{coord}"
                np.testing.assert_array_equal(
                    actual_ds[dim].isel({dim: key[coord]}).values,
                    reference[dim].isel({dim: key[coord]}).values,
                    err_msg=f"{dim}[{key[coord]}]",
                )


@pytest.mark.parametrize("open_kwargs", OPENS.values(), ids=OPENS.keys())
def test_sel_by_a_list_of_labels_matches_zarr_engine(stores: tuple, open_kwargs: dict) -> None:
    """`.sel` with a list of labels, through the index (a lazy one with
    `lazy_indexes=True`), selects what `engine="zarr"` selects."""
    if "chunks" in open_kwargs:
        pytest.importorskip("dask")
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False).load()
    actual = xr.open_dataset(source, engine="rustytree", cache=False, **open_kwargs)
    for labels in ([4900, 0, 300], [700, 700, 100], [4800]):
        sel = {"long_1d_0": labels}
        expected = reference["long_1d"].sel(sel)
        got = actual["long_1d"].sel(sel)
        np.testing.assert_array_equal(got.values, expected.values, err_msg=f"{labels}")
        np.testing.assert_array_equal(got["long_1d_0"].values, labels)


@pytest.mark.parametrize("open_kwargs", OPENS.values(), ids=OPENS.keys())
def test_pointwise_isel_matches_zarr_engine(stores: tuple, open_kwargs: dict) -> None:
    """A pointwise (vectorized) `isel`, by indexers that share a dimension,
    selects what `engine="zarr"` selects. The default and `lazy_indexes`
    opens read it as points, only the chunks that hold one (#176;
    `test_pointwise_reads.py`); on the `chunks={}` open dask reads each
    block with a basic key and picks the points, so that open checks values
    only."""
    if "chunks" in open_kwargs:
        pytest.importorskip("dask")
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False).load()
    actual = xr.open_dataset(source, engine="rustytree", cache=False, **open_kwargs)
    for name, spec in ARRAYS.items():
        if len(spec.shape) < 2:
            continue
        dims = reference[name].dims
        rng = np.random.default_rng(len(spec.shape))
        points = [rng.integers(0, n, size=7) for n in spec.shape[:2]]
        sel = {dim: xr.DataArray(p, dims="point") for dim, p in zip(dims, points, strict=False)}
        expected = reference[name].isel(sel)
        got = actual[name].isel(sel).values
        assert got.shape == expected.shape, name
        np.testing.assert_array_equal(got, expected.values, err_msg=name)


class _Recorder:
    """A stand-in for a `ZarrsArrayHandle` that records the `positions` of
    each `read_subset` call and returns zeros of the selection's size."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape, self.dtype, self.read_dtype = shape, "int32", "int32"
        self.positions: list[Any] = []

    def read_subset(self, ranges: Any, steps: Any = None, *, positions: Any = None) -> Any:
        self.positions.append(positions)
        steps = steps or [1] * len(ranges)
        sizes = [
            len(range(start, stop, step)) if listed is None else len(listed)
            for (start, stop), step, listed in zip(
                ranges, steps, positions or [None] * len(ranges), strict=True
            )
        ]
        return np.zeros(int(np.prod(sizes)), dtype=np.int32)


def test_uneven_lists_reach_rust_as_positions() -> None:
    """Evenly spaced distinct positions (any two) are read as a stepped
    range; three or more unevenly spaced ones are passed to `read_subset` as
    a contiguous `uint64` array of positions, the path the "positions"
    request cases of `tests/test_partial_shards.py` pin."""
    handle = _Recorder((24, 16, 20))
    arr = RustyBackendArray(handle)
    whole = slice(None)
    for key in ((np.array([1, 9]), whole, whole), (np.array([20, 1, 1]), whole, whole)):
        arr._raw_indexing_method(key)
        assert handle.positions[-1] is None, key
    arr._raw_indexing_method((np.array([1, 9, 20]), whole, np.array([19, 0, 3])))
    t, y, x = handle.positions[-1]
    assert y is None
    for got, want in ((t, [1, 9, 20]), (x, [0, 3, 19])):
        assert got.dtype == np.uint64 and got.flags.c_contiguous
        assert got.tolist() == want


def test_positions_outside_the_axis_raise_index_error(stores: tuple) -> None:
    """A position past either end raises `IndexError`, from `isel` as from
    `engine="zarr"` (whose `BoundsCheckError` is one) and from
    `_raw_indexing_method`, as do arrays that are not 1-D integer arrays."""
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False)
    actual = xr.open_dataset(source, engine="rustytree", cache=False)
    for positions in ([40], [1, 40]):
        with pytest.raises(IndexError):
            reference["one_1d"].isel(one_1d_0=positions).values  # noqa: B018
        with pytest.raises(IndexError, match="out of bounds for axis 0 with size 40"):
            actual["one_1d"].isel(one_1d_0=positions).values  # noqa: B018
    arr = RustyBackendArray(vars_by_name(open_datatree(source))["one_1d"]["handle"])
    for key in (np.array([-41]), np.array([40], dtype=np.uint64)):
        with pytest.raises(IndexError, match="out of bounds"):
            arr._raw_indexing_method((key,))
    for key in (np.array([True, False] * 20), np.array([[0, 1]]), np.array([0.0])):
        with pytest.raises(IndexError, match="must be a 1-D integer array"):
            arr._raw_indexing_method((key,))


def test_read_subset_checks_its_positions(stores: tuple) -> None:
    """`read_subset(..., positions=...)` reads the positions of a `uint64`
    array along an axis, whose range and step it then does not use, and
    refuses, with an error and no panic, an array that is not strictly
    increasing, that reaches past the axis, that is not contiguous or not
    `uint64`, or a list of arrays of the wrong length."""
    source, _ = stores
    handle = vars_by_name(open_datatree(source))["long_1d"]["handle"]
    whole = handle.read_subset([(0, 50)])

    def u64(*positions: int) -> np.ndarray:
        return np.array(positions, dtype=np.uint64)

    for ranges, steps in (([(0, 50)], None), ([(7, 9)], [3])):
        got = handle.read_subset(ranges, steps, positions=[u64(2, 3, 17, 49)])
        np.testing.assert_array_equal(got, whole[[2, 3, 17, 49]])
    np.testing.assert_array_equal(handle.read_subset([(0, 50)], positions=[None]), whole)
    assert handle.read_subset([(0, 50)], positions=[u64()]).size == 0
    for positions in (u64(3, 1), u64(3, 3)):
        with pytest.raises(ValueError, match="strictly increasing"):
            handle.read_subset([(0, 50)], positions=[positions])
    with pytest.raises(IndexError, match="past dim size 50"):
        handle.read_subset([(0, 50)], positions=[u64(5, 50)])
    with pytest.raises(ValueError, match="contiguous"):
        handle.read_subset([(0, 50)], positions=[u64(1, 2, 3, 4)[::2]])
    for positions in (np.array([1, 5]), [1, 5]):
        with pytest.raises(TypeError):
            handle.read_subset([(0, 50)], positions=[positions])
    with pytest.raises(IndexError, match="position arrays"):
        handle.read_subset([(0, 50)], positions=[None, None])


def _position_keys(shape: tuple[int, ...]) -> list[tuple[Any, ...]]:
    """Arrays of positions as a direct caller may pass them: in any order,
    repeated, negative, of other integer dtypes, empty; beside a slice, a
    negative-step slice and an integer.

    Two distinct positions are evenly spaced, so they take the stepped
    path; the keys of three or more unevenly spaced positions, of every
    integer dtype and byte order, a read-only array and a strided view,
    reach `read_subset(positions=)`, which reads the positions as native
    `uint64`."""
    n = shape[0]
    whole = (slice(None),) * (len(shape) - 1)
    read_only = np.array([0, 2, 3])
    read_only.flags.writeable = False
    keys = [
        (positions, *whole)
        for positions in (
            np.array([n - 1, 0, 0, -2]),
            np.array([-n, n - 1], dtype=np.int32),
            np.array([3, 1], dtype=np.uint64),
            np.array([], dtype=np.intp),
            np.array([-n, 1, n - 1], dtype=np.int32),
            np.array([3, 1, 0], dtype=np.uint64),
            np.array([0, 1, n - 1], dtype=">i8"),
            np.array([n - 1, 0, 1], dtype=">u4"),
            np.array([n - 1, 2, 0, 3], dtype=np.int8),
            np.array([5, 0, 1], dtype=np.uint8),
            np.array([-1, 0, 2], dtype=np.int16),
            read_only,
            np.array([0, 9, 1, 9, 4, 9])[::2],
        )
    ]
    if len(shape) > 1:
        m = shape[1]
        keys += [
            (np.array([1, 0]), np.array([m - 1, 0, m - 1]), *whole[1:]),
            (np.array([2, 0]), slice(None, None, -2), *whole[1:]),
            (-1, np.array([0, -1]), *whole[1:]),
        ]
    return keys


def test_raw_indexing_matches_numpy(stores: tuple) -> None:
    """`_raw_indexing_method` itself, which a direct caller may hand a
    negative step that xarray would otherwise rewrite, or arrays of
    positions in any order (#162), matches outer indexing in NumPy of the
    array `engine="zarr"` reads."""
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False).load()
    handles = vars_by_name(open_datatree(source))
    for name, spec in ARRAYS.items():
        arr = RustyBackendArray(handles[name]["handle"])
        full = indexing.NumpyIndexingAdapter(reference[name].values)
        for key in _keys(spec.shape) + _position_keys(spec.shape):
            actual = arr._raw_indexing_method(key)
            expected = full.oindex[indexing.OuterIndexer(key)]
            assert actual.shape == expected.shape, (name, key)
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}[{key}]")


def _gap_store(tmp_path: Path, selected: Any) -> tuple[xr.Dataset, np.ndarray]:
    """A 40 x 3 array, one chunk per row, every chunk outside `selected`
    corrupt so that fetching one fails; the open dataset and the values."""
    path = tmp_path / "gaps.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    v = root.create_array(
        "v",
        shape=(40, 3),
        dtype="float64",
        chunks=(1, 3),
        dimension_names=("t", "x"),
        compressors=None,
    )
    values = np.arange(120, dtype=np.float64).reshape(40, 3)
    v[:] = values
    for t in set(range(40)) - set(selected):
        (path / "v" / "c" / str(t) / "0").write_bytes(b"\x00\x00")
    return xr.open_dataset(str(path), engine="rustytree", cache=False), values


@pytest.mark.parametrize(
    ("start", "stop", "step"), [(0, 40, 24), (3, 37, 7), (5, 30, 2), (39, 0, -6)]
)
def test_stepped_isel_fetches_no_chunk_in_the_gaps(
    tmp_path: Path, start: int, stop: int, step: int
) -> None:
    """With one chunk per position, every chunk that holds no selected
    position is corrupt, so fetching one would raise. The stepped read
    succeeds with the right values, so it fetched exactly the
    `len(range(start, stop, step))` selected chunks."""
    selected = range(start, stop, step)
    ds, values = _gap_store(tmp_path, selected)
    np.testing.assert_array_equal(
        ds["v"].isel(t=slice(start, stop, step)).values, values[start:stop:step]
    )
    # Control: the unit-step read of the same span reaches a corrupt chunk.
    low, high = sorted((selected[0], selected[-1]))
    with pytest.raises(ValueError, match="zarrs read failed"):
        ds["v"].isel(t=slice(low, high + 1)).values


@pytest.mark.parametrize(
    "positions", [[0, 13, 14, 39], [39, 2, 2, 17], [5, 30, 31, 32, 33], [0, 2, 4, 6]]
)
def test_list_isel_fetches_no_chunk_in_the_gaps(tmp_path: Path, positions: list[int]) -> None:
    """A list of positions on an array that is not sharded, with one chunk
    per position: every chunk that holds no selected position is corrupt, so
    fetching one would raise. The read succeeds with the right values, so it
    fetched only the chunks holding a position, as zarr-python does (#162):
    unsorted and repeated positions, and evenly spaced ones (read as a step)
    included."""
    ds, values = _gap_store(tmp_path, positions)
    np.testing.assert_array_equal(ds["v"].isel(t=positions).values, values[positions])
    np.testing.assert_array_equal(
        ds["v"].isel(t=positions, x=[2, 0]).values, values[positions][:, [2, 0]]
    )
    # Control: the slice from the first to the last position reaches a
    # corrupt chunk.
    with pytest.raises(ValueError, match="zarrs read failed"):
        ds["v"].isel(t=slice(min(positions), max(positions) + 1)).values  # noqa: B018


# Peak memory of one stepped read, or of a read of a list of positions,
# measured in a fresh interpreter as in `test_unwritten_chunks.py`: writing 5
# to /proc/self/clear_refs resets the peak-RSS mark (VmHWM), so the peak after
# the read less the RSS before it is what the read added at its highest.
# Prints that growth and the result size, in MB. Linux only.
_PEAK_SCRIPT = """
import sys
import numpy as np
import xarray as xr

# Every 50th scan, a list of 20 scans spread unevenly over the array, from
# the first to the last, and a dense boolean mask of about half of `flat`.
SELECTIONS = {
    "stepped": ("scans", {"t": slice(0, None, 50)}),
    "list": ("scans", {"t": [*range(0, 950, 50), 999]}),
    "mask": ("flat", {"n": np.random.default_rng(0).random(2_000_000) < 0.5}),
}

def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

ds = xr.open_dataset(sys.argv[1], engine="rustytree", cache=False)
name, selection = SELECTIONS[sys.argv[2]]
var = ds[name].isel(selection)
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
values = var.values
print((status_kb("VmHWM") - before) / 1024, values.nbytes / 2**20)
"""

#: Peak-memory growth allowed for the reads below. The stepped read and the
#: list read 1.25 MiB (20 scans) of a covering range of 59.4 MiB (951 scans
#: of 128 x 128 float32) and 62.5 MiB (1,000 scans); the mask reads about
#: 0.95 MiB, one int8 in two, of 2,000,000, by about 1,000,000 positions.
#: Measured on release builds: the stepped read 4 to 6 MiB; the list 4 to
#: 6 MiB, and about 65 MiB read as its covering range, as before #162; the
#: mask 5 to 6 MiB (as before #162), and 74 to 93 MiB when its positions
#: went to Rust as a Python list (#185, review round 1).
_PEAK_LIMIT_MB = 16


def _write_scans(root: zarr.Group) -> None:
    """1,000 scans of 128 x 128 float32, one chunk each, and `flat`,
    2,000,000 int8 in chunks of 100,000. Each scan is constant, so the store
    is small on disk while every chunk still decodes to its full 64 KiB."""
    flat = root.create_array(
        "flat", shape=(2_000_000,), chunks=(100_000,), dtype="int8", dimension_names=("n",)
    )
    flat[:] = (np.arange(2_000_000) % 100).astype("int8")
    scans = root.create_array(
        "scans",
        shape=(1000, 128, 128),
        chunks=(1, 128, 128),
        dtype="float32",
        dimension_names=("t", "y", "x"),
    )
    for start in range(0, 1000, 100):
        block = np.arange(start, start + 100, dtype="float32")[:, None, None]
        scans[start : start + 100] = np.broadcast_to(block, (100, 128, 128))


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc")
@pytest.mark.parametrize("selection", ["stepped", "list", "mask"])
@pytest.mark.parametrize("kind", KINDS)
def test_stepped_read_memory_follows_the_selection(
    tmp_path: Path, kind: str, selection: str
) -> None:
    """Peak memory of a stepped read, or of a read of a list of positions
    (#162), is the result plus the chunks in flight, not the covering range
    from the first to the last selected scan; and a dense mask's million
    positions cost a few bytes each, not a Python object each."""
    source, _ = _build(kind, tmp_path, _write_scans)
    result = subprocess.run(
        [sys.executable, "-c", _PEAK_SCRIPT, source, selection],
        capture_output=True,
        text=True,
        check=True,
        env=measurement_env(),
    )
    growth_mb, result_mb = map(float, result.stdout.split())
    if selection == "mask":
        selected = int((np.random.default_rng(0).random(2_000_000) < 0.5).sum())
        assert result_mb == pytest.approx(selected / 2**20)
    else:
        assert result_mb == pytest.approx(1.25)
    assert growth_mb < _PEAK_LIMIT_MB, (
        f"a read of {result_mb:.2f} MB ({selection}) grew peak RSS by {growth_mb:.0f} MB"
    )
