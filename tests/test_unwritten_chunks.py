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
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import measurement_env, vars_by_name

from rustytree._rustytree import open_datatree


class Spec(NamedTuple):
    """One test array. ``written`` lists the chunk indices that are written
    (in the grid of stored objects: shards, for a sharded array); ``extra``
    goes to ``create_array`` (``shards``, ``compressors``)."""

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str
    fill: Any
    written: list[tuple[int, ...]]
    extra: dict[str, Any] = {}  # noqa: RUF012 (never mutated)

    @property
    def grid(self) -> tuple[int, ...]:
        """The shape of one stored object (a shard, for a sharded array)."""
        return self.extra.get("shards", self.chunks)


def _some_chunks(grid: tuple[int, ...], count: int, seed: int) -> list[tuple[int, ...]]:
    """``count`` chunk indices of a chunk grid of shape ``grid``, seeded."""
    every = list(itertools.product(*(range(n) for n in grid)))
    picked = np.random.default_rng(seed).permutation(len(every))[:count]
    return sorted(every[int(i)] for i in picked)


# Every shape but `aligned`'s and `exact_3d`'s is ragged: the last chunk along
# at least one dimension extends past the array edge. The written chunks are
# chosen so each array has unwritten chunks at a ragged edge, in the interior,
# or both; some also have a written ragged edge chunk.
ARRAYS: dict[str, Spec] = {
    # The issue's reproducer: only the first chunk written.
    "issue": Spec((7, 5), (3, 2), "float64", np.nan, [(0, 0)]),
    # 1-D, ragged last chunk written, first and third chunks unwritten.
    "ragged_1d": Spec((13,), (4,), "float64", np.nan, [(1,), (3,)]),
    # 2-D, ragged on both axes; the interior chunk (1, 1) and most edges are
    # unwritten, the ragged corner (2, 2) is written.
    "ragged_2d": Spec((10, 7), (4, 3), "float32", np.nan, [(0, 1), (1, 0), (2, 2)]),
    # 3-D, ragged on every axis, a third of its 27 chunks written (seeded).
    "ragged_3d": Spec((5, 7, 9), (2, 3, 4), "float64", np.nan, _some_chunks((3, 3, 3), 9, 66)),
    # 4-D, ragged on every axis, half of its 36 chunks written.
    "ragged_4d": Spec((3, 4, 5, 6), (2, 3, 2, 4), "int16", 7, _some_chunks((2, 2, 3, 2), 12, 4)),
    # An exact multiple of the chunk shape, some chunks unwritten.
    "exact_3d": Spec((4, 6, 8), (2, 3, 4), "float32", np.nan, _some_chunks((2, 2, 2), 4, 3)),
    # Chunk size 1 on every axis.
    "chunk_one": Spec((5, 4), (1, 1), "uint8", 9, _some_chunks((5, 4), 8, 1)),
    # Nothing written at all.
    "unwritten": Spec((6, 5), (4, 2), "float32", np.nan, []),
    # Non-NaN fill values: an integer and a float.
    "int_fill": Spec((9, 7), (4, 3), "int32", -999, [(0, 0), (2, 1)]),
    "float_fill": Spec((10,), (3,), "float32", 1.5, [(1,)]),
    # Chunk-aligned (not ragged) with an unwritten interior chunk.
    "aligned": Spec((8, 6), (4, 3), "float64", np.nan, [(0, 0), (1, 1)]),
    # Variable-length strings, ragged, first chunk only.
    "strings": Spec((5,), (2,), "string", "", [(0,)]),
    # Sharded (shards of 2x2 inner chunks), ragged, some shards unwritten.
    "sharded": Spec((9, 10), (2, 2), "float64", np.nan, [(0, 1), (2, 0)], {"shards": (4, 4)}),
    # Uncompressed (`bytes` codec only), ragged.
    "uncompressed": Spec((7, 9), (3, 4), "int64", -1, [(0, 0), (2, 2)], {"compressors": None}),
    # One chunk far larger than the array, never written.
    "big_chunk": Spec((3, 5), (3, 100_000), "float64", 2.5, []),
    # 0-D, written and unwritten.
    "scalar": Spec((), (), "float64", np.nan, [()]),
    "scalar_unwritten": Spec((), (), "int32", 42, []),
}


def _chunk_region(shape: tuple[int, ...], chunks: tuple[int, ...], idx: tuple[int, ...]) -> tuple:
    """The in-bounds region of chunk ``idx``."""
    return tuple(
        slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(idx, chunks, shape, strict=True)
    )


def _chunk_values(name: str, region: tuple, dtype: str, seed: int) -> np.ndarray:
    """Values for one written chunk: never equal to the fill value."""
    count_shape = tuple(s.stop - s.start for s in region)
    values = 100 * (seed + 1) + np.arange(int(np.prod(count_shape))).reshape(count_shape)
    if dtype == "string":
        return np.array([f"{name}-{v}" for v in values.ravel()], dtype=object).reshape(count_shape)
    return (
        (values % 100 + 10).astype(dtype) if dtype in ("uint8", "int16") else values.astype(dtype)
    )


def _write_layout(root: zarr.Group) -> None:
    """Write `ARRAYS` into ``root``, each on its own dimensions."""
    for name, spec in ARRAYS.items():
        dims = tuple(f"{name}_{axis}" for axis in range(len(spec.shape)))
        arr = root.create_array(
            name,
            shape=spec.shape,
            chunks=spec.chunks,
            dtype=spec.dtype,
            fill_value=spec.fill,
            dimension_names=dims,
            **spec.extra,
        )
        for seed, idx in enumerate(spec.written):
            region = _chunk_region(spec.shape, spec.grid, idx)
            arr[region] = _chunk_values(name, region, spec.dtype, seed)
        # The layout is only a test of unwritten chunks if they stay unwritten.
        if "shards" not in spec.extra:
            assert arr.nchunks_initialized == len(spec.written), name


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


def _empty_selections(shape: tuple[int, ...]) -> Iterator[tuple]:
    """Every kind of empty selection: on each axis an empty slice at the
    start, inside and at the array bound, with the other axes whole; and every
    axis empty at once."""
    for axis, n in enumerate(shape):
        for at in sorted({0, n // 2, n}):
            key = [slice(None)] * len(shape)
            key[axis] = slice(at, at)
            yield tuple(key)
    if shape:
        yield tuple(slice(n, n) for n in shape)


def test_empty_selections_match_zarr(store: Store) -> None:
    reference = store.reference()
    actual_ds = store.rustytree()
    for name, spec in ARRAYS.items():
        dims = reference[name].dims
        for key in _empty_selections(spec.shape):
            sel = dict(zip(dims, key, strict=True))
            expected = reference[name].isel(sel).values
            actual = actual_ds[name].isel(sel).values
            assert actual.shape == expected.shape, (name, key)
            assert actual.dtype == expected.dtype, (name, key)


# Peak memory of one read, measured in a fresh interpreter. Writing 5 to
# /proc/self/clear_refs resets the kernel's peak-RSS mark (VmHWM) to the
# current RSS, so the peak after the read, less the RSS before it, is what the
# read itself added at its highest. Prints that growth and the result size, in
# MB. Linux only.
_PEAK_SCRIPT = """
import sys
import xarray as xr

def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

ds = xr.open_dataset(sys.argv[1], engine="rustytree", cache=False)
var = ds[sys.argv[2]]
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
values = var.values
print((status_kb("VmHWM") - before) / 1024, values.nbytes / 2**20)
"""

#: Peak-memory growth allowed for a read whose result is at most about 1 MB.
#: Measured locally on a 12-CPU laptop: about 3 MB before #97, which decoded
#: one chunk at a time, and 11 to 17 MB for `wide_chunks` since #97, which
#: decodes one chunk per logical CPU at once (at most 16: about 19 MB at the
#: cap, extrapolated); reading the chunks' whole padded extent, as the first
#: version of the #66 fix did, grew 183 MB for `wide_chunks` and 488 MB for
#: `huge_chunk`.
_PEAK_LIMIT_MB = 32


def _write_memory_layout(root: zarr.Group) -> None:
    """Chunks much larger than the array along the trailing axes, over many
    chunks along the first (the reviewers' shape: each chunk's in-bounds part
    is 1 % of it); and one unwritten chunk far larger than the array."""
    wide = root.create_array(
        "wide_chunks",
        shape=(200, 30, 40),
        chunks=(1, 300, 400),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("t", "a", "r"),
    )
    wide[:] = np.arange(200 * 30 * 40, dtype="float32").reshape(200, 30, 40)
    root.create_array(
        "huge_chunk",
        shape=(4, 25),
        chunks=(4, 8_000_000),
        dtype="float64",
        fill_value=np.nan,
        dimension_names=("p", "q"),
    )


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc")
@pytest.mark.parametrize("kind", ["icechunk-path", "vanilla"])
@pytest.mark.parametrize("name", ["wide_chunks", "huge_chunk"])
def test_read_memory_follows_the_selection(tmp_path: Path, kind: str, name: str) -> None:
    """Peak memory is the selection plus the chunks in flight, not the padded
    extent of every touched chunk, and an unwritten chunk is not materialised."""
    store = _build(kind, tmp_path, _write_memory_layout)
    result = subprocess.run(
        [sys.executable, "-c", _PEAK_SCRIPT, store.source, name],
        capture_output=True,
        text=True,
        check=True,
        env=measurement_env(),
    )
    growth_mb, result_mb = map(float, result.stdout.split())
    assert result_mb < 1.0
    assert growth_mb < _PEAK_LIMIT_MB, (
        f"reading {result_mb:.2f} MB of {name} grew peak RSS by {growth_mb:.0f} MB"
    )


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
