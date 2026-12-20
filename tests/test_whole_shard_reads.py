"""Partial reads that touch every inner chunk of a shard (#193).

A read of several shards (or chunks) that is not exactly a set of whole
ones, such as a whole shard plus one inner chunk of the next, is assembled
chunk by chunk. A shard whose every inner chunk it touches is still fetched
whole, with one request, as zarr-python fetches it; its index is now read
from those bytes and each inner chunk decoded on its own, as a partial shard
read decodes the inner chunks it fetches, instead of zarrs decoding the
whole shard into one buffer that was then converted and gathered (three
buffers the size of the shard). A chunk that lies wholly inside such a read
is copied into the output from its decoded buffer, without being gathered
into another one first.

The values must not change: every read is compared, byte for byte, with what
``engine="zarr"`` returns, on a local Zarr v3 store and a local icechunk
repository, for every numeric dtype in both byte orders, ``bool``,
fixed-width and variable-length strings, unwritten shards and inner chunks,
a ragged last shard, a shard larger than the array, unsharded arrays and a
0-D array. The requests are pinned in ``tests/test_partial_shards.py``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import measurement_env, write_icechunk
from zarr.codecs import BytesCodec

#: (9, 6) in shards of 4 x 6 holding inner chunks of 1 x 3: shards of rows
#: 0:4, 4:8 and the ragged 8:12 (one row in the array), eight inner chunks
#: each (four rows of two).
SHAPE, INNER, SHARD = (9, 6), (1, 3), (4, 6)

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


def _fill(dtype: str) -> Any:
    if dtype == "bool":
        return False
    if dtype in ("string", "<U4"):
        return ""
    return 7


#: name: (dtype, extra arguments of `create_array`, with gaps)
ARRAYS: dict[str, tuple[str, dict[str, Any], bool]] = {
    **{dtype: (dtype, {}, False) for dtype in NUMERIC},
    **{
        f"{dtype}_big": (dtype, {"serializer": BytesCodec(endian="big")}, False)
        for dtype in NUMERIC
        if dtype not in ("int8", "uint8")
    },
    "bool": ("bool", {}, False),
    "utf32": ("<U4", {}, False),
    "strings": ("string", {}, False),
    # Inner chunk (1, 0) (row 1, columns 0:3) and the whole of shard 1 (rows
    # 4:8) hold the fill value only, so zarr-python never writes them.
    "gaps": ("float64", {}, True),
    "gaps_strings": ("string", {}, True),
}


def _values(name: str, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Values that are never the fill value."""
    values = (11 + np.arange(int(np.prod(shape)))).reshape(shape)
    if dtype == "bool":
        return values % 3 != 0
    if dtype == "string":
        return np.array([f"{name}{v}" for v in values.ravel()], dtype=object).reshape(shape)
    if dtype == "<U4":
        return np.array([f"u{v}" for v in values.ravel()], dtype=dtype).reshape(shape)
    if dtype.startswith("int"):
        # Negative values too, so a sign or byte-order slip shows.
        values = values * (-1) ** values
    return values.astype(dtype)


def _write_layout(root: zarr.Group) -> None:
    for name, (dtype, extra, gaps) in ARRAYS.items():
        fill = _fill(dtype)
        arr = root.create_array(
            name,
            shape=SHAPE,
            chunks=INNER,
            shards=SHARD,
            dtype=dtype,
            fill_value=fill,
            dimension_names=(f"{name}_r", f"{name}_c"),
            **extra,
        )
        values = _values(name, dtype, SHAPE)
        if gaps:
            values[1, 0:3] = fill
            values[4:8] = fill
        arr[...] = values
    # A shard larger than the array: one ragged shard of 4 x 6 over 3 x 5.
    big = root.create_array(
        "big_shard",
        shape=(3, 5),
        chunks=(1, 3),
        shards=(4, 6),
        dtype="int32",
        fill_value=-1,
        dimension_names=("big_r", "big_c"),
    )
    big[...] = _values("big_shard", "int32", (3, 5))
    # Not sharded: chunks of 2 x 3, the last row of chunks ragged.
    plain = root.create_array(
        "unsharded",
        shape=SHAPE,
        chunks=(2, 3),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("u_r", "u_c"),
    )
    plain[...] = _values("unsharded", "float32", SHAPE)
    scalar = root.create_array("scalar", shape=(), dtype="float64", fill_value=np.nan)
    scalar[...] = 2.5


@pytest.fixture(scope="module", params=["vanilla", "icechunk"])
def stores(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    """What rustytree opens and what ``engine="zarr"`` opens."""
    base = tmp_path_factory.mktemp(request.param)
    if request.param == "vanilla":
        path = base / "store.zarr"
        _write_layout(zarr.create_group(store=str(path), zarr_format=3))
        return str(path), str(path)
    path = base / "repo"
    store = write_icechunk(
        path, lambda store: _write_layout(zarr.create_group(store=store, zarr_format=3))
    )
    return str(path), store


def _points(positions: list[int]) -> xr.DataArray:
    return xr.DataArray(np.array(positions), dims="p")


#: Selections by (rows, columns). Each touches every inner chunk of at least
#: one shard without being a set of whole shards, except the last, which is
#: two whole shards (a guard on the whole-chunk path).
SELECTIONS: dict[str, tuple[Any, Any]] = {
    # Shard 0 whole and a row of shard 1.
    "shard_and_a_row": (slice(0, 5), slice(None)),
    # Every inner chunk of shards 0 and 1 touched, none whole, and the
    # ragged shard 2 in part.
    "every_inner_chunk_cut": (slice(0, 9), slice(1, 5)),
    # Shard 1 whole, shard 0 in part, the ragged shard 2.
    "shard_between_parts": (slice(3, 9), slice(None)),
    # One column of each inner chunk column, every row: every inner chunk.
    "listed_columns": (slice(None), [0, 4]),
    # Every other column: every inner chunk.
    "stepped_columns": (slice(0, 8), slice(None, None, 2)),
    # A list of rows holding every inner chunk row of shard 0 and one of 1.
    "listed_rows": ([0, 1, 2, 3, 6], slice(None)),
    # Points, one in every inner chunk of shard 0, and one in shard 1.
    "points": (_points([0, 0, 1, 1, 2, 2, 3, 3, 5]), _points([0, 5, 1, 4, 2, 3, 0, 5, 4])),
    "two_whole_shards": (slice(0, 8), slice(None)),
}


def _same(actual: np.ndarray, expected: np.ndarray, what: str) -> None:
    assert actual.shape == expected.shape, what
    assert actual.dtype == expected.dtype, what
    if expected.dtype.kind in "OT":
        assert actual.tolist() == expected.tolist(), what
    else:
        # Bytes, so NaN payloads and signed zeros count too.
        assert actual.tobytes() == expected.tobytes(), what


def _open(source: Any, engine: str) -> xr.Dataset:
    kwargs = {"consolidated": False} if engine == "zarr" else {}
    return xr.open_dataset(source, engine=engine, cache=False, mask_and_scale=False, **kwargs)


@pytest.mark.parametrize("name", [*ARRAYS, "unsharded"])
def test_reads_through_whole_shards_match_zarr_engine(stores: tuple, name: str) -> None:
    """Every selection returns the bytes ``engine="zarr"`` returns."""
    source, zarr_store = stores
    actual, reference = _open(source, "rustytree")[name], _open(zarr_store, "zarr")[name]
    for label, (rows, columns) in SELECTIONS.items():
        sel = dict(zip(reference.dims, (rows, columns), strict=True))
        _same(actual.isel(sel).values, reference.isel(sel).values, f"{name}[{label}]")


def test_a_shard_larger_than_the_array_and_a_0d_array(stores: tuple) -> None:
    """A shard larger than the array is never whole: every read of it, and
    a read of a 0-D array, returns what ``engine="zarr"`` returns."""
    source, zarr_store = stores
    actual, reference = _open(source, "rustytree"), _open(zarr_store, "zarr")
    for sel in [{}, {"big_r": slice(0, 2)}, {"big_c": slice(1, 5)}, {"big_c": [0, 4]}]:
        _same(
            actual["big_shard"].isel(sel).values,
            reference["big_shard"].isel(sel).values,
            f"big_shard[{sel}]",
        )
    _same(actual["scalar"].values, reference["scalar"].values, "scalar")


#: Peak RSS of one read in a fresh interpreter: growth over the read, and the
#: result's size, in MiB.
_PEAK_SCRIPT = """
import sys
import xarray as xr

def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

ds = xr.open_dataset(sys.argv[1], engine="rustytree", cache=False, mask_and_scale=False)
var = ds["big"].isel(y=slice(0, None, 16))
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
values = var.values
print((status_kb("VmHWM") - before) / 1024, values.nbytes / 2**20)
"""


def _write_large_layout(root: zarr.Group) -> None:
    """Two shards of 32 MiB of `float32` (2048 x 4096 each), in inner
    chunks of 16 x 4096 (256 KiB), of whole numbers that are mostly 0,
    which zstd compresses well (about 5 MiB a shard)."""
    rng = np.random.default_rng(193)
    arr = root.create_array(
        "big",
        shape=(4096, 4096),
        chunks=(16, 4096),
        shards=(2048, 4096),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("y", "x"),
    )
    arr[...] = np.round(rng.standard_normal((4096, 4096), dtype=np.float32) / 2)


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc")
@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
def test_a_read_through_whole_shards_never_holds_a_decoded_shard(tmp_path: Path, kind: str) -> None:
    """Every 16th row of two 32 MiB shards touches every inner chunk of
    both, so each shard is fetched whole; the read holds the result (4 MiB),
    the two encoded shards (about 5 MiB each), the selected rows of a shard
    and an inner chunk being decoded per decode thread, never a decoded
    shard. Before #193 zarrs decoded each shard whole into one buffer and
    converted it into a second, both 32 MiB, with the two shards decoded at
    once. Measured with `RAYON_NUM_THREADS=4` on a 12-CPU laptop, five runs
    each: 24 to 26 MiB here from a plain store and 33 to 35 MiB from icechunk,
    against 132 to 134 and 141 to 144 MiB before. The bound is two decoded
    shards.

    The child gets `measurement_env()`, without allocator settings, so one
    left in this process cannot hide growth.
    """
    if kind == "vanilla":
        source = str(tmp_path / "store.zarr")
        _write_large_layout(zarr.create_group(store=source, zarr_format=3))
    else:
        source = str(tmp_path / "repo")
        write_icechunk(
            Path(source),
            lambda store: _write_large_layout(zarr.create_group(store=store, zarr_format=3)),
        )
    result = subprocess.run(
        [sys.executable, "-c", _PEAK_SCRIPT, source],
        capture_output=True,
        text=True,
        check=True,
        env={**measurement_env(), "RAYON_NUM_THREADS": "4"},
    )
    growth_mb, result_mb = map(float, result.stdout.split())
    assert result_mb == 4.0
    assert growth_mb < 64, (
        f"reading {result_mb:.0f} MiB through two whole 32 MiB shards grew peak RSS by "
        f"{growth_mb:.0f} MiB"
    )
