"""Stepped selections fetch only the chunks that hold a selected position (#118).

A slice with a step other than 1 used to read the whole unit-step range from
its first to its last selected position and apply the step in NumPy. On a
store with one chunk per position along the stepped axis, that decoded every
chunk in the gaps. Now only the chunks holding a selected position are
fetched, and peak memory follows the selection.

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


OPENS = {
    "default": {},
    "lazy_indexes": {"lazy_indexes": True},
    "chunks={}": {"chunks": {}},
}


@pytest.mark.parametrize("open_kwargs", OPENS.values(), ids=OPENS.keys())
def test_stepped_isel_matches_zarr_engine(stores: tuple, open_kwargs: dict) -> None:
    """Every stepped `isel` reads what `engine="zarr"` reads: values, shape
    and dtype. On a `chunks={}` open dask fuses the stepped getitem into each
    chunk's read."""
    if "chunks" in open_kwargs:
        pytest.importorskip("dask")
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False).load()
    actual_ds = xr.open_dataset(source, engine="rustytree", cache=False, **open_kwargs)
    for name, spec in ARRAYS.items():
        dims = reference[name].dims
        for key in _keys(spec.shape):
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


def test_raw_indexing_matches_numpy(stores: tuple) -> None:
    """`_raw_indexing_method` itself, which a direct caller may hand a
    negative step that xarray would otherwise rewrite, matches NumPy slicing
    of the array `engine="zarr"` reads."""
    source, zarr_store = stores
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False).load()
    handles = vars_by_name(open_datatree(source))
    for name, spec in ARRAYS.items():
        arr = RustyBackendArray(handles[name]["handle"])
        full = reference[name].values
        for key in _keys(spec.shape):
            actual = arr._raw_indexing_method(key)
            expected = full[key]
            assert actual.shape == expected.shape, (name, key)
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}[{key}]")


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
    selected = range(start, stop, step)
    for t in set(range(40)) - set(selected):
        (path / "v" / "c" / str(t) / "0").write_bytes(b"\x00\x00")

    ds = xr.open_dataset(str(path), engine="rustytree", cache=False)
    np.testing.assert_array_equal(
        ds["v"].isel(t=slice(start, stop, step)).values, values[start:stop:step]
    )
    # Control: the unit-step read of the same span reaches a corrupt chunk.
    low, high = sorted((selected[0], selected[-1]))
    with pytest.raises(ValueError, match="zarrs read failed"):
        ds["v"].isel(t=slice(low, high + 1)).values


# Peak memory of one stepped read, measured in a fresh interpreter as in
# `test_unwritten_chunks.py`: writing 5 to /proc/self/clear_refs resets the
# peak-RSS mark (VmHWM), so the peak after the read less the RSS before it is
# what the read added at its highest. Prints that growth and the result size,
# in MB. Linux only.
_PEAK_SCRIPT = """
import sys
import xarray as xr

def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

ds = xr.open_dataset(sys.argv[1], engine="rustytree", cache=False)
var = ds["scans"].isel(t=slice(0, None, 50))
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
values = var.values
print((status_kb("VmHWM") - before) / 1024, values.nbytes / 2**20)
"""

#: Peak-memory growth allowed for the stepped read below, whose result is
#: 1.25 MiB (20 scans) over a covering range of 59.4 MiB (951 scans of
#: 128 x 128 float32). Measured locally: about 2 MiB; reading the covering
#: range, as before #118, grew about 119 MiB.
_PEAK_LIMIT_MB = 16


def _write_scans(root: zarr.Group) -> None:
    """1,000 scans of 128 x 128 float32, one chunk each. Each scan is
    constant, so the store is small on disk while every chunk still decodes
    to its full 64 KiB."""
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
@pytest.mark.parametrize("kind", KINDS)
def test_stepped_read_memory_follows_the_selection(tmp_path: Path, kind: str) -> None:
    """Peak memory of a stepped read is the result plus the chunks in flight,
    not the covering range from the first to the last selected scan."""
    source, _ = _build(kind, tmp_path, _write_scans)
    result = subprocess.run(
        [sys.executable, "-c", _PEAK_SCRIPT, source],
        capture_output=True,
        text=True,
        check=True,
        env=measurement_env(),
    )
    growth_mb, result_mb = map(float, result.stdout.split())
    assert result_mb == pytest.approx(1.25)
    assert growth_mb < _PEAK_LIMIT_MB, (
        f"a stepped read of {result_mb:.2f} MB grew peak RSS by {growth_mb:.0f} MB"
    )
