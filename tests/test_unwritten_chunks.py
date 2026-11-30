"""Arrays whose chunks are not all written (issue #66).

A chunk that was never written reads as the array's ``fill_value``. On an
icechunk store rustytree used to raise ``ChunkNotFound`` instead, wherever a
read covered only part of an unwritten chunk: the chunk-aligned read was
clamped to the array shape, so the last chunk along a dimension that is not a
multiple of its chunk length was read in part, and zarrs's partial read has no
fill-value fallback. A 1-D self-named coordinate with such a chunk made
``open_dataset`` itself raise.

Every test compares rustytree with ``engine="zarr"`` over the same store: an
icechunk repository (the case that raised) and a plain local Zarr v3 store with
the same arrays (whose behaviour must not change).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import vars_by_name

from rustytree._rustytree import open_datatree


# name -> (shape, chunks, dtype, fill_value, written chunk indices)
#
# Every shape but `aligned`'s is ragged: the last chunk along at least one
# dimension extends past the array edge. The written chunks are chosen so each
# array has unwritten chunks at a ragged edge, in the interior, or both; some
# also have a written ragged edge chunk.
ARRAYS: dict[str, tuple[tuple[int, ...], tuple[int, ...], str, Any, list[tuple[int, ...]]]] = {
    # The issue's reproducer: only the first chunk written.
    "issue": ((7, 5), (3, 2), "float64", np.nan, [(0, 0)]),
    # 1-D, ragged last chunk written, first and third chunks unwritten.
    "ragged_1d": ((13,), (4,), "float64", np.nan, [(1,), (3,)]),
    # 2-D, ragged on both axes; the interior chunk (1, 1) and most edges are
    # unwritten, the ragged corner (2, 2) is written.
    "ragged_2d": ((10, 7), (4, 3), "float32", np.nan, [(0, 1), (1, 0), (2, 2)]),
    # 3-D, ragged on every axis, a third of its 27 chunks written (seeded).
    "ragged_3d": (
        (5, 7, 9),
        (2, 3, 4),
        "float64",
        np.nan,
        sorted(
            tuple(int(i) for i in idx)
            for idx in np.random.default_rng(66).permutation(
                list(itertools.product(range(3), range(3), range(3)))
            )[:9]
        ),
    ),
    # Nothing written at all.
    "unwritten": ((6, 5), (4, 2), "float32", np.nan, []),
    # Non-NaN fill values: an integer and a float.
    "int_fill": ((9, 7), (4, 3), "int32", -999, [(0, 0), (2, 1)]),
    "float_fill": ((10,), (3,), "float32", 1.5, [(1,)]),
    # Chunk-aligned (not ragged) with an unwritten interior chunk: worked
    # before the fix, kept to pin it.
    "aligned": ((8, 6), (4, 3), "float64", np.nan, [(0, 0), (1, 1)]),
    # Variable-length strings, ragged, first chunk only.
    "strings": ((5,), (2,), "string", "", [(0,)]),
}


def _chunk_region(shape: tuple[int, ...], chunks: tuple[int, ...], idx: tuple[int, ...]) -> tuple:
    """The in-bounds region of chunk ``idx``."""
    return tuple(
        slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(idx, chunks, shape, strict=True)
    )


def _chunk_values(name: str, region: tuple, dtype: str, seed: int) -> np.ndarray:
    """Values for one written chunk: never equal to the fill value."""
    count_shape = tuple(s.stop - s.start for s in region)
    values = 1000 * (seed + 1) + np.arange(int(np.prod(count_shape))).reshape(count_shape)
    if dtype == "string":
        return np.array([f"{name}-{v}" for v in values.ravel()], dtype=object).reshape(count_shape)
    return values.astype(dtype)


def _write_layout(root: zarr.Group) -> None:
    """Write `ARRAYS` into ``root``, each on its own dimensions."""
    for name, (shape, chunks, dtype, fill, written) in ARRAYS.items():
        dims = tuple(f"{name}_{axis}" for axis in range(len(shape)))
        arr = root.create_array(
            name,
            shape=shape,
            chunks=chunks,
            dtype=dtype,
            fill_value=fill,
            dimension_names=dims,
        )
        for seed, idx in enumerate(written):
            region = _chunk_region(shape, chunks, idx)
            arr[region] = _chunk_values(name, region, dtype, seed)
        # The layout is only a test of unwritten chunks if they stay unwritten.
        assert arr.nchunks_initialized == len(written), name


def _write_coord_layout(root: zarr.Group) -> None:
    """The issue's worst case: a 1-D self-named dimension coordinate with an
    unwritten ragged edge chunk (and an unwritten interior chunk), plus a data
    variable on it. Only the first chunk of ``x`` is written."""
    x = root.create_array(
        "x", shape=(10,), chunks=(4,), dtype="float64", fill_value=np.nan, dimension_names=("x",)
    )
    x[0:4] = np.arange(4, dtype="float64")
    assert x.nchunks_initialized == 1
    v = root.create_array(
        "v", shape=(10,), chunks=(4,), dtype="float64", fill_value=np.nan, dimension_names=("x",)
    )
    v[4:8] = np.arange(4, dtype="float64") + 10


class Store:
    """One store, plus how to open it with each engine.

    ``source`` is what rustytree opens (a path, or an icechunk store object);
    ``reference`` opens the same data with ``engine="zarr"``.
    """

    def __init__(self, source: Any, zarr_store: Any) -> None:
        self.source = source
        self.zarr_store = zarr_store

    def rustytree(self, **kwargs: Any) -> xr.Dataset:
        return xr.open_dataset(self.source, engine="rustytree", cache=False, **kwargs)

    def reference(self) -> xr.Dataset:
        return xr.open_dataset(self.zarr_store, engine="zarr", consolidated=False).load()


def _icechunk_repo(path: Path, write: Any) -> icechunk.Repository:
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    write(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("partial")
    return repo


def _build(kind: str, tmp_path: Path, write: Any) -> Store:
    if kind == "vanilla":
        path = tmp_path / "store.zarr"
        write(zarr.create_group(store=str(path), zarr_format=3))
        return Store(str(path), str(path))
    path = tmp_path / "repo"
    repo = _icechunk_repo(path, write)
    readonly = repo.readonly_session("main").store
    if kind == "icechunk-path":
        return Store(str(path), readonly)
    assert kind == "icechunk-session"
    return Store(readonly, readonly)


KINDS = ["icechunk-path", "icechunk-session", "vanilla"]


@pytest.fixture(params=KINDS)
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Store:
    return _build(request.param, tmp_path, _write_layout)


@pytest.fixture(params=KINDS)
def coord_store(request: pytest.FixtureRequest, tmp_path: Path) -> Store:
    return _build(request.param, tmp_path, _write_coord_layout)


def test_issue_reproducer(tmp_path: Path) -> None:
    """The reproducer from issue #66, verbatim apart from the temp folder."""
    d = tmp_path / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(d)))
    s = repo.writable_session("main")
    root = zarr.create_group(store=s.store, zarr_format=3)
    a = root.create_array(
        "dbz",
        shape=(7, 5),
        dtype="float64",
        chunks=(3, 2),
        dimension_names=("y", "x"),
        fill_value=np.nan,
    )
    a[0:3, 0:2] = np.ones((3, 2))  # write ONE chunk; leave the rest unwritten
    s.commit("partial")

    ro = repo.readonly_session("main")
    expected = xr.open_dataset(ro.store, engine="zarr", consolidated=False).dbz.values
    assert np.isnan(expected).sum() == 29

    for source in (str(d), ro.store):
        actual = xr.open_dataset(source, engine="rustytree").dbz.values
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("name", list(ARRAYS))
def test_full_read_matches_zarr(store: Store, name: str) -> None:
    expected = store.reference()[name].values
    # The values' dtype, not the lazy variable's: a vlen string variable is
    # declared `object` and reads as `StringDType` on both engines.
    actual = store.rustytree()[name].values
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _random_selection(rng: np.random.Generator, shape: tuple[int, ...]) -> tuple:
    """A random basic selection: per axis a slice (sometimes stepped,
    sometimes empty, sometimes reaching the end) or an integer."""
    key = []
    for n in shape:
        kind = rng.integers(10)
        if kind == 0:
            key.append(int(rng.integers(n)))
        elif kind == 1:
            # From somewhere to the end: the ragged edge chunk is always hit.
            key.append(slice(int(rng.integers(n)), None))
        else:
            start, stop = sorted(int(v) for v in rng.integers(0, n + 1, size=2))
            step = int(rng.choice([1, 1, 1, 2, 3]))
            key.append(slice(start, stop, step))
    return tuple(key)


def _selections(seed: int, shape: tuple[int, ...], count: int) -> Iterator[tuple]:
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield _random_selection(rng, shape)


@pytest.mark.parametrize("lazy_indexes", [False, True])
def test_random_selections_match_zarr(store: Store, lazy_indexes: bool) -> None:
    """A seeded differential sweep: every selection reads what
    ``engine="zarr"`` reads, through rustytree's lazy backend."""
    reference = store.reference()
    actual_ds = store.rustytree(lazy_indexes=lazy_indexes)
    for seed, (name, (shape, *_)) in enumerate(ARRAYS.items()):
        dims = reference[name].dims
        for key in _selections(seed, shape, 60):
            sel = dict(zip(dims, key, strict=True))
            expected = reference[name].isel(sel).values
            actual = actual_ds[name].isel(sel).values
            np.testing.assert_array_equal(actual, expected, err_msg=f"{name}[{key}]")


@pytest.mark.parametrize("lazy_indexes", [False, True])
def test_self_named_coord_with_unwritten_chunks_opens(
    coord_store: Store, lazy_indexes: bool
) -> None:
    """The issue's fatal case: the coordinate's index is built at open (or on
    first use with ``lazy_indexes``), which read the unwritten edge chunk."""
    reference = coord_store.reference()
    ds = coord_store.rustytree(lazy_indexes=lazy_indexes)
    for name in ("x", "v"):
        np.testing.assert_array_equal(ds[name].values, reference[name].values)
    np.testing.assert_array_equal(ds.indexes["x"].to_numpy(), reference.indexes["x"].to_numpy())
    np.testing.assert_array_equal(ds.isel(x=slice(5, None)).x.values, np.full(5, np.nan))


def test_self_named_coord_is_prefetched(tmp_path: Path) -> None:
    """The open's eager pre-fetch of the coordinate reads the unwritten chunks
    as fill values too, rather than giving up and leaving it lazy."""
    path = tmp_path / "repo"
    _icechunk_repo(path, _write_coord_layout)
    x = vars_by_name(open_datatree(str(path)))["x"]
    assert "data" in x, "the self-named coordinate should have been pre-fetched"
    np.testing.assert_array_equal(x["data"], np.r_[np.arange(4.0), np.full(6, np.nan)])
