"""Reads that touch several chunks decode them in runtime tasks (#97).

A read of several chunks used to decode every chunk on the calling thread;
now each chunk is fetched and decoded in its own task on rustytree's runtime,
and whole chunks of a fixed-size dtype are decoded straight into their part
of the output. The bytes returned must not change: every read here is
compared, byte for byte, with what ``engine="zarr"`` returns for the same
store and selection, on a local Zarr v3 store and a local icechunk
repository.

The matrix covers each numeric dtype, big-endian and uncompressed chunks,
unwritten chunks (inside the array and on a ragged edge), sharding, a 0-D
array, variable-length and fixed-width strings, and the four ways a read
reaches the chunks: whole chunks (several, or one), a selection that cuts
through chunks or reaches a ragged edge, and a stepped selection.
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
from conftest import measurement_env
from zarr.codecs import BytesCodec

from rustytree._rustytree import open_datatree


class Spec(NamedTuple):
    """One test array. ``unwritten`` lists stored-object indices (chunks, or
    shards for a sharded array) left unwritten, which read as ``fill``;
    ``extra`` goes to ``create_array``."""

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str
    fill: Any
    unwritten: list[tuple[int, ...]]
    extra: dict[str, Any]


#: (8, 5, 7) in (2, 5, 3) chunks: a 4 x 1 x 3 grid, ragged along the last
#: axis (7 = 3 + 3 + 1). Chunk (1, 0, 1) is unwritten inside the array, and
#: (3, 0, 2) on the ragged edge.
SHAPE, CHUNKS = (8, 5, 7), (2, 5, 3)
UNWRITTEN = [(1, 0, 1), (3, 0, 2)]

NUMERIC = [
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
]

ARRAYS: dict[str, Spec] = {
    **{
        dtype: Spec(SHAPE, CHUNKS, dtype, False if dtype == "bool" else 3, UNWRITTEN, {})
        for dtype in NUMERIC
    },
    "float64_nan": Spec(SHAPE, CHUNKS, "float64", np.nan, UNWRITTEN, {}),
    "int16_big": Spec(
        SHAPE, CHUNKS, "int16", -5, UNWRITTEN, {"serializer": BytesCodec(endian="big")}
    ),
    "float64_big": Spec(
        SHAPE, CHUNKS, "float64", np.nan, UNWRITTEN, {"serializer": BytesCodec(endian="big")}
    ),
    "uint32_raw": Spec(SHAPE, CHUNKS, "uint32", 7, UNWRITTEN, {"compressors": None}),
    # Shards of 2 x 1 x 2 inner chunks: a 2 x 1 x 2 shard grid, ragged along
    # the last axis; shard (1, 0, 1) is unwritten.
    "sharded": Spec(SHAPE, CHUNKS, "float32", np.nan, [(1, 0, 1)], {"shards": (4, 5, 6)}),
    "scalar": Spec((), (), "int32", -1, [], {}),
    "strings": Spec(SHAPE, CHUNKS, "string", "", UNWRITTEN, {}),
    "utf32": Spec(SHAPE, CHUNKS, "<U4", "", UNWRITTEN, {}),
}

#: Selections, by what they exercise. Each axis is a slice or an int.
KEYS: dict[str, tuple] = {
    # Eight whole chunks, none on the ragged edge.
    "whole_chunks": (slice(0, 8), slice(None), slice(0, 6)),
    # Two whole chunks, one of them unwritten.
    "two_whole_chunks": (slice(2, 4), slice(None), slice(0, 6)),
    # One whole chunk.
    "one_chunk": (slice(4, 6), slice(None), slice(3, 6)),
    # Every chunk; the last chunks along axis 2 run past the array.
    "all": (slice(None), slice(None), slice(None)),
    # Cuts through chunks on every axis.
    "cut": (slice(1, 7), slice(1, 4), slice(2, 7)),
    # Part of one chunk.
    "inside_one_chunk": (slice(2, 3), slice(1, 4), slice(4, 6)),
    "stepped": (slice(None, None, 3), slice(None), slice(None, None, 2)),
    "stepped_cut": (slice(1, 8, 2), slice(0, 5, 4), slice(2, 7, 3)),
    "element": (5, 2, 4),
    "empty": (slice(3, 3), slice(None), slice(None)),
}


def _values(name: str, spec: Spec) -> np.ndarray:
    """Values that are never the fill value."""
    n = int(np.prod(spec.shape))
    values = (11 + np.arange(n)).reshape(spec.shape)
    if spec.dtype == "bool":
        return np.ones(spec.shape, dtype=bool) if n == 1 else (values % 3 != 0)
    if spec.dtype == "string":
        return np.array([f"{name}{v}" for v in values.ravel()], dtype=object).reshape(spec.shape)
    if spec.dtype.startswith("<U"):
        return np.array([f"u{v}" for v in values.ravel()], dtype=spec.dtype).reshape(spec.shape)
    return values.astype(spec.dtype)


def _write_layout(root: zarr.Group) -> None:
    for name, spec in ARRAYS.items():
        arr = root.create_array(
            name,
            shape=spec.shape,
            chunks=spec.chunks,
            dtype=spec.dtype,
            fill_value=spec.fill,
            dimension_names=tuple(f"d{axis}" for axis in range(len(spec.shape))),
            **spec.extra,
        )
        values = _values(name, spec)
        stored = spec.extra.get("shards", spec.chunks)
        grid = [-(-n // c) for n, c in zip(spec.shape, stored, strict=True)]
        for idx in np.ndindex(*grid):
            if idx in spec.unwritten:
                continue
            region = tuple(
                slice(i * c, min((i + 1) * c, n))
                for i, c, n in zip(idx, stored, spec.shape, strict=True)
            )
            arr[region] = values[region]
        if "shards" not in spec.extra:
            assert arr.nchunks_initialized == int(np.prod(grid)) - len(spec.unwritten), name


def _build(kind: str, tmp_path: Path) -> tuple[Any, Any]:
    """Write the layout to a store of ``kind``; return what rustytree opens
    and what ``engine="zarr"`` opens."""
    if kind == "vanilla":
        path = tmp_path / "store.zarr"
        _write_layout(zarr.create_group(store=str(path), zarr_format=3))
        return str(path), str(path)
    path = tmp_path / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    _write_layout(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("parallel reads")
    return str(path), repo.readonly_session("main").store


@pytest.fixture(scope="module", params=["vanilla", "icechunk"])
def stores(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    return _build(request.param, tmp_path_factory.mktemp(request.param))


def _same(actual: np.ndarray, expected: np.ndarray, what: str) -> None:
    assert actual.shape == expected.shape, what
    assert actual.dtype == expected.dtype, what
    if expected.dtype.kind in "OT":
        assert actual.tolist() == expected.tolist(), what
    else:
        # Bytes, so NaN payloads and signed zeros count too.
        assert actual.tobytes() == expected.tobytes(), what


@pytest.mark.parametrize("name", ARRAYS)
def test_reads_match_zarr_engine_byte_for_byte(stores: tuple, name: str) -> None:
    """Every selection of every array returns the bytes `engine="zarr"`
    returns."""
    source, zarr_store = stores
    opts = {"mask_and_scale": False, "decode_times": False}
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False, **opts)[name]
    actual = xr.open_dataset(source, engine="rustytree", cache=False, **opts)[name]
    _same(actual.values, reference.values, f"{name}[...]")
    if not ARRAYS[name].shape:
        return
    for label, key in KEYS.items():
        sel = dict(zip(reference.dims, key, strict=True))
        _same(actual.isel(sel).values, reference.isel(sel).values, f"{name}[{label}]")


def test_handle_reads_match_numpy(stores: tuple) -> None:
    """The same selections through `read_subset` directly, against the
    written values, so a read is checked below xarray's indexing too: bytes,
    dtype and shape. A read of whole chunks (one or several) hands NumPy the
    decoded bytes as a view (its base is the `uint8` buffer); every other
    read returns an array that owns a typed buffer."""
    source, _ = stores
    handles = {var["name"]: var["handle"] for var in open_datatree(source)["/"]["vars"]}
    for name in ("float32", "int16_big", "sharded", "uint8"):
        spec = ARRAYS[name]
        expected_all = _values(name, spec)
        stored = spec.extra.get("shards", spec.chunks)
        for idx in spec.unwritten:
            region = tuple(slice(i * c, (i + 1) * c) for i, c in zip(idx, stored, strict=True))
            expected_all[region] = spec.fill
        for label, key in KEYS.items():
            if any(isinstance(k, int) for k in key):
                continue
            ranges, steps = [], []
            for k, n in zip(key, spec.shape, strict=True):
                start, stop, step = k.indices(n)
                ranges.append((start, max(start, stop)))
                steps.append(step)
            flat = handles[name].read_subset(ranges, steps)
            expected = expected_all[key]
            what = (name, label)
            assert flat.dtype == expected.dtype, what
            assert flat.shape == (expected.size,), what
            assert flat.tobytes() == np.ascontiguousarray(expected).tobytes(), what
            # Whole chunks (stored objects: shards for `sharded`, whose shard
            # is two chunks long along the first axis, so only `whole_chunks`
            # covers whole shards).
            zero_copy = label == "whole_chunks" or (
                label in ("two_whole_chunks", "one_chunk") and "shards" not in spec.extra
            )
            viewed = isinstance(flat.base, np.ndarray) and flat.base.dtype == np.uint8
            assert viewed == zero_copy, what


def _corrupt_chunk(store: Path, name: str, chunk: tuple[int, ...]) -> None:
    key = store / name / "c" / "/".join(map(str, chunk))
    key.write_bytes(b"not a zstd frame")


@pytest.mark.parametrize(
    "key",
    [KEYS["whole_chunks"], KEYS["cut"], KEYS["stepped_cut"]],
    ids=["whole_chunks", "cut", "stepped"],
)
def test_a_failing_chunk_fails_the_read(tmp_path: Path, key: tuple) -> None:
    """A chunk that cannot be decoded fails the whole read with its error,
    on every path that reads several chunks; nothing partial is returned,
    and the next read of good chunks still works."""
    source, _ = _build("vanilla", tmp_path)
    _corrupt_chunk(Path(source), "float32", (2, 0, 0))
    ds = xr.open_dataset(source, engine="rustytree", cache=False, mask_and_scale=False)
    sel = dict(zip(ds["float32"].dims, key, strict=True))
    with pytest.raises(ValueError, match="zarrs read failed"):
        ds["float32"].isel(sel).values
    good = ds["float32"].isel(d0=slice(0, 4), d2=slice(0, 6)).values
    expected = _values("float32", ARRAYS["float32"])[0:4, :, 0:6].copy()
    expected[2:4, :, 3:6] = 3
    assert good.tobytes() == expected.tobytes()


#: Peak RSS of one read in a fresh interpreter: growth over the read, and the
#: result's size, in MiB.
_PEAK_SCRIPT = """
import sys
import xarray as xr

def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

ds = xr.open_dataset(sys.argv[1], engine="rustytree", cache=False, mask_and_scale=False)
var = ds[sys.argv[2]]
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
values = var.values
print((status_kb("VmHWM") - before) / 1024, values.nbytes / 2**20)
"""


def _write_large_layout(root: zarr.Group) -> None:
    """192 whole 0.25 MiB chunks (48 MiB) of compressible `float32` data:
    many chunks, each small next to the result, so what a read holds in
    flight (a fixed number of chunks) stays small next to what it returns."""
    rng = np.random.default_rng(97)
    arr = root.create_array(
        "big",
        shape=(192, 256, 256),
        chunks=(1, 256, 256),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("t", "y", "x"),
    )
    arr[...] = np.round(rng.normal(size=(192, 256, 256)) * 4).astype("float32") / 4


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc")
@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
def test_whole_chunk_read_memory_follows_the_result(tmp_path: Path, kind: str) -> None:
    """A read of many whole chunks decodes them into the output and hands it
    to NumPy without a copy, so peak memory is the result plus what is in
    flight (encoded chunks waiting, one chunk being decoded per decode
    slot), not a multiple of the result (the read before #97 held the
    decoded bytes and a converted copy at once). Measured on a 12-CPU
    laptop: about 1.25 times the result.

    The child gets `measurement_env()`, without allocator settings, so one
    left in this process (``dask.distributed`` sets ``MALLOC_TRIM_THRESHOLD_``
    when it starts a cluster) cannot hide growth.
    """
    if kind == "vanilla":
        source = str(tmp_path / "store.zarr")
        _write_large_layout(zarr.create_group(store=source, zarr_format=3))
    else:
        source = str(tmp_path / "repo")
        repo = icechunk.Repository.create(icechunk.local_filesystem_storage(source))
        session = repo.writable_session("main")
        _write_large_layout(zarr.create_group(store=session.store, zarr_format=3))
        session.commit("big")
    result = subprocess.run(
        [sys.executable, "-c", _PEAK_SCRIPT, source, "big"],
        capture_output=True,
        text=True,
        check=True,
        env=measurement_env(),
    )
    growth_mb, result_mb = map(float, result.stdout.split())
    assert result_mb == 48.0
    assert growth_mb < 1.5 * result_mb, (
        f"reading {result_mb:.0f} MiB of whole chunks grew peak RSS by {growth_mb:.0f} MiB"
    )
