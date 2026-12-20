"""A read of exactly one whole chunk, or one whole shard, decodes it once (#179).

zarrs's own one-chunk read decodes the chunk and then converts the decoded
bytes into a typed `Vec`, a second buffer the size of the result. For an
integer or float dtype, rustytree now returns the buffer the codecs decoded
into and hands it to NumPy as it is, as it already did for a read of several
whole chunks; `bool` and strings, fixed-width or variable-length, keep their
conversion. The values must not change: every read here is compared, byte for byte, with what
``engine="zarr"`` returns for the same store and selection, on a local Zarr
v3 store and a local icechunk repository.

The matrix covers every numeric dtype ``read_subset`` reads (both byte
orders), ``bool``, CF-encoded times and durations, fixed-width and
variable-length strings, a chunk that was never written, a ragged edge chunk
(which a selection can only cover in part, so it is not a whole-chunk read),
a 0-D array, an array of one chunk, a whole shard with an inner chunk never
written, a shard never written, and the codecs zstd, blosc, gzip, none,
transpose and crc32c.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import measurement_env, vars_by_name, write_icechunk
from zarr.codecs import (
    BloscCodec,
    BytesCodec,
    Crc32cCodec,
    GzipCodec,
    TransposeCodec,
    ZstdCodec,
)

from rustytree._rustytree import open_datatree


class Spec(NamedTuple):
    """One test array, written whole except the stored objects (chunks, or
    shards for a sharded array) in ``unwritten``; ``extra`` goes to
    ``create_array`` and ``attrs`` to the array's attributes."""

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str
    fill: Any
    unwritten: list[tuple[int, ...]]
    extra: dict[str, Any]
    attrs: dict[str, Any]


#: (7, 5) in (2, 5) chunks: chunks of rows 0:2, 2:4, 4:6 and the ragged
#: 6:7 (nominal 6:8). Chunk (1, 0) is never written.
SHAPE, CHUNKS = (7, 5), (2, 5)
UNWRITTEN = [(1, 0)]

NUMERIC = [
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


def _spec(dtype: str, fill: Any = 3, **extra: Any) -> Spec:
    return Spec(SHAPE, CHUNKS, dtype, fill, UNWRITTEN, extra, {})


ARRAYS: dict[str, Spec] = {
    **{dtype: _spec(dtype) for dtype in NUMERIC},
    **{
        f"{dtype}_big": _spec(
            dtype, -5 if dtype[0] == "i" else 5, serializer=BytesCodec(endian="big")
        )
        for dtype in NUMERIC
        if dtype not in ("int8", "uint8")
    },
    "bool": _spec("bool", False),
    "float64_nan": _spec("float64", np.nan),
    "blosc": _spec("float32", compressors=BloscCodec(cname="lz4", clevel=5)),
    "gzip": _spec("int32", compressors=GzipCodec(level=4)),
    "raw": _spec("uint16", compressors=None),
    "transpose": _spec("float64", np.nan, filters=TransposeCodec(order=(1, 0))),
    "crc32c": _spec("int64", compressors=(ZstdCodec(level=1), Crc32cCodec())),
    "times": Spec(
        SHAPE,
        CHUNKS,
        "int64",
        -1,
        UNWRITTEN,
        {},
        {"units": "days since 2000-01-01", "calendar": "proleptic_gregorian"},
    ),
    "durations": Spec(SHAPE, CHUNKS, "int64", -1, UNWRITTEN, {}, {"units": "seconds"}),
    "utf32": _spec("<U4", ""),
    "strings": _spec("string", ""),
    "scalar": Spec((), (), "float32", np.nan, [], {}, {}),
    "single_chunk": Spec((4, 5), (4, 5), "int16", 0, [], {}, {}),
    # Shards of 4 x 5 holding 1 x 5 inner chunks: shard 0 (rows 0:4) with
    # inner chunk 2 never written (its row is all fill), shard 1 (rows 4:8,
    # ragged) never written.
    "sharded": Spec((7, 5), (1, 5), "float32", np.nan, [(1, 0)], {"shards": (4, 5)}, {}),
}

#: The reads, by what they exercise: each covers exactly one whole chunk
#: (or shard, for `sharded`), except `edge`.
KEYS: dict[str, tuple[slice, ...]] = {
    # A written chunk.
    "written": (slice(4, 6), slice(None)),
    # The chunk that was never written: all fill.
    "unwritten": (slice(2, 4), slice(None)),
    # The ragged last chunk, all of it that lies in the array: only part of
    # its nominal 2 x 5, so not a whole-chunk read.
    "edge": (slice(6, 7), slice(None)),
}

#: For `sharded`: the whole first shard, with its unwritten inner chunk, and
#: the shard never written (ragged, so read in part).
SHARD_KEYS: dict[str, tuple[slice, ...]] = {
    "whole_shard": (slice(0, 4), slice(None)),
    "unwritten_shard": (slice(4, 7), slice(None)),
}


def _values(name: str, spec: Spec) -> np.ndarray:
    """Values that are never the fill value."""
    n = int(np.prod(spec.shape))
    values = (11 + np.arange(n)).reshape(spec.shape)
    if spec.dtype == "bool":
        return values % 3 != 0
    if spec.dtype == "string":
        return np.array([f"{name}{v}" for v in values.ravel()], dtype=object).reshape(spec.shape)
    if spec.dtype.startswith("<U"):
        return np.array([f"u{v}" for v in values.ravel()], dtype=spec.dtype).reshape(spec.shape)
    if spec.dtype.startswith("int"):
        # Negative values too, so a sign or byte-order slip shows.
        values = values * (-1) ** values
    return values.astype(spec.dtype)


def _write_layout(root: zarr.Group) -> None:
    for name, spec in ARRAYS.items():
        arr = root.create_array(
            name,
            shape=spec.shape,
            chunks=spec.chunks,
            dtype=spec.dtype,
            fill_value=spec.fill,
            dimension_names=tuple(f"{name}_d{axis}" for axis in range(len(spec.shape))),
            attributes=spec.attrs,
            **spec.extra,
        )
        values = _values(name, spec)
        if name == "sharded":
            values[2] = np.nan  # inner chunk 2 of shard 0: all fill, not stored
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


def _build(kind: str, tmp_path: Path) -> tuple[Any, Any]:
    """Write the layout to a store of ``kind``; return what rustytree opens
    and what ``engine="zarr"`` opens."""
    if kind == "vanilla":
        path = tmp_path / "store.zarr"
        _write_layout(zarr.create_group(store=str(path), zarr_format=3))
        return str(path), str(path)
    path = tmp_path / "repo"
    store = write_icechunk(
        path, lambda store: _write_layout(zarr.create_group(store=store, zarr_format=3))
    )
    return str(path), store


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


@pytest.mark.parametrize("decode", [False, True], ids=["raw", "decoded"])
@pytest.mark.parametrize("name", ARRAYS)
def test_one_chunk_reads_match_zarr_engine(stores: tuple, name: str, decode: bool) -> None:
    """Each one-chunk read returns the bytes `engine="zarr"` returns, with
    xarray's decoding off and on (CF times and durations, masking)."""
    source, zarr_store = stores
    opts = {
        "mask_and_scale": decode,
        "decode_times": decode,
        "decode_timedelta": decode,
    }
    reference = xr.open_dataset(zarr_store, engine="zarr", consolidated=False, **opts)[name]
    actual = xr.open_dataset(source, engine="rustytree", cache=False, **opts)[name]
    _same(actual.values, reference.values, f"{name}[...]")
    if name == "sharded":
        keys = SHARD_KEYS
    elif ARRAYS[name].shape == SHAPE:
        keys = KEYS
    else:
        keys = {}  # the whole array is its one chunk
    for label, key in keys.items():
        sel = dict(zip(reference.dims, key, strict=True))
        _same(actual.isel(sel).values, reference.isel(sel).values, f"{name}[{label}]")


def _handles(source: str) -> dict[str, Any]:
    return {name: var["handle"] for name, var in vars_by_name(open_datatree(source)).items()}


def _viewed(flat: np.ndarray) -> bool:
    """Whether `read_subset` handed NumPy the decoded bytes as they are: a
    view of a `uint8` buffer."""
    return isinstance(flat.base, np.ndarray) and flat.base.dtype == np.uint8


@pytest.mark.parametrize(
    "name", [*NUMERIC, "int32_big", "float64_big", "transpose", "crc32c", "raw"]
)
def test_one_whole_chunk_is_handed_over_without_a_copy(stores: tuple, name: str) -> None:
    """A read of one whole chunk of a numeric dtype returns the decoded
    bytes as a view (its base is the `uint8` buffer the codecs decoded
    into), written or not; a read of a ragged edge chunk, which covers only
    part of it, still returns an array that owns a typed buffer."""
    source, _ = stores
    spec = ARRAYS[name]
    handle = _handles(source)[name]
    expected_all = _values(name, spec)
    expected_all[2:4] = spec.fill
    for label, key in KEYS.items():
        ranges = [k.indices(n)[:2] for k, n in zip(key, spec.shape, strict=True)]
        flat = handle.read_subset(ranges)
        expected = expected_all[key]
        assert flat.dtype == expected.dtype, (name, label)
        assert flat.tobytes() == np.ascontiguousarray(expected).tobytes(), (name, label)
        assert _viewed(flat) == (label != "edge"), (name, label)


def test_one_whole_shard_is_handed_over_without_a_copy(stores: tuple) -> None:
    """The same for a whole shard, and for a 0-D array, which is one whole
    chunk."""
    source, _ = stores
    handles = _handles(source)
    shard = handles["sharded"].read_subset([(0, 4), (0, 5)])
    expected = _values("sharded", ARRAYS["sharded"])[0:4]
    expected[2] = np.nan
    assert shard.tobytes() == expected.tobytes()
    assert _viewed(shard)
    scalar = handles["scalar"].read_subset([])
    assert scalar.tobytes() == _values("scalar", ARRAYS["scalar"]).tobytes()
    assert _viewed(scalar)


@pytest.mark.parametrize("name", ["bool", "utf32", "strings"])
def test_bool_and_strings_keep_their_conversion(stores: tuple, name: str) -> None:
    """`bool`, whose bytes are checked to be 0 or 1 while they are converted,
    and strings, fixed-width (`<U`) or variable-length, which become Python
    `str` objects, are still converted: a read of one whole chunk returns the
    right values and is not a view of the decoded bytes."""
    source, _ = stores
    spec = ARRAYS[name]
    handle = _handles(source)[name]
    expected_all = _values(name, spec)
    expected_all[2:4] = spec.fill
    for label, key in KEYS.items():
        ranges = [k.indices(n)[:2] for k, n in zip(key, spec.shape, strict=True)]
        flat = handle.read_subset(ranges)
        assert flat.tolist() == expected_all[key].ravel().tolist(), (name, label)
        assert not _viewed(flat), (name, label)


#: Peak RSS of one read in a fresh interpreter: growth over the read, and the
#: result's size, in MiB.
_PEAK_SCRIPT = """
import sys
import xarray as xr

def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

ds = xr.open_dataset(sys.argv[1], engine="rustytree", cache=False, mask_and_scale=False)
var = ds["big"].isel(t=slice(0, 1))
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
values = var.values
print((status_kb("VmHWM") - before) / 1024, values.nbytes / 2**20)
"""


def _write_large_layout(root: zarr.Group, layout: str) -> None:
    """Two 32 MiB `float32` chunks (or shards of 256 KiB inner chunks) of
    whole numbers that are mostly 0, which zstd compresses well, so what a
    read holds besides its result (the encoded chunk, and an inner chunk
    being decoded per thread) is small."""
    rng = np.random.default_rng(179)
    extra = {"chunks": (1, 2048, 4096)}
    if layout == "shard":
        extra = {"chunks": (1, 16, 4096), "shards": (1, 2048, 4096)}
    arr = root.create_array(
        "big",
        shape=(2, 2048, 4096),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("t", "y", "x"),
        **extra,
    )
    arr[...] = np.round(rng.standard_normal((2, 2048, 4096), dtype=np.float32) / 2)


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc")
@pytest.mark.parametrize("layout", ["chunk", "shard"])
@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
def test_one_chunk_read_memory_follows_the_result(tmp_path: Path, kind: str, layout: str) -> None:
    """A read of one whole 32 MiB chunk (or shard) holds the result and the
    encoded chunk, not the decoded chunk and a converted copy of it at once
    (about twice the result before #179).

    A shard's inner chunks are decoded on zarrs's rayon pool, one thread per
    logical CPU unless `RAYON_NUM_THREADS` says otherwise, and each thread
    adds its own allocator arena and inner chunk to the peak; so the child
    runs with 4 threads, and the bound holds for that count. Measured with
    4 threads on a 12-CPU laptop: 37 to 43 MiB here (icechunk and shards
    hold a little more), against 64 to 70 MiB before.

    The child gets `measurement_env()`, without allocator settings, so one
    left in this process cannot hide growth.
    """
    if kind == "vanilla":
        source = str(tmp_path / "store.zarr")
        _write_large_layout(zarr.create_group(store=source, zarr_format=3), layout)
    else:
        source = str(tmp_path / "repo")
        write_icechunk(
            Path(source),
            lambda store: _write_large_layout(
                zarr.create_group(store=store, zarr_format=3), layout
            ),
        )
    result = subprocess.run(
        [sys.executable, "-c", _PEAK_SCRIPT, source],
        capture_output=True,
        text=True,
        check=True,
        env={**measurement_env(), "RAYON_NUM_THREADS": "4"},
    )
    growth_mb, result_mb = map(float, result.stdout.split())
    assert result_mb == 32.0
    assert growth_mb < 1.6 * result_mb, (
        f"reading one whole {result_mb:.0f} MiB {layout} grew peak RSS by {growth_mb:.0f} MiB"
    )


def test_a_failing_chunk_fails_a_one_chunk_read(tmp_path: Path) -> None:
    """A whole chunk that cannot be decoded fails the read with its error,
    and nothing partial is returned; the next read of a good chunk still
    works."""
    source, _ = _build("vanilla", tmp_path)
    (Path(source) / "float32" / "c" / "2" / "0").write_bytes(b"not a zstd frame")
    ds = xr.open_dataset(source, engine="rustytree", cache=False, mask_and_scale=False)
    with pytest.raises(ValueError, match="zarrs read failed"):
        ds["float32"].isel(float32_d0=slice(4, 6)).values
    good = ds["float32"].isel(float32_d0=slice(0, 2)).values
    assert good.tobytes() == _values("float32", ARRAYS["float32"])[0:2].tobytes()
