"""A shard whose index is corrupt fails every read that decodes it whole (#210).

zarrs's sharding codec, decoding a shard whole, adds each inner chunk's
offset and length from the index without checking for overflow: on an entry
whose ``offset + nbytes`` wraps ``u64`` it panics, which Python sees as a
``pyo3_runtime.PanicException``. #208 checks the index first for a read of
several shards that is not a set of whole shards; every other read that hands
a shard to zarrs's whole decode now checks it too, and fails with the
``ValueError`` #208 raises:

- a read of exactly one shard, of a fixed-size dtype (``read_chunk_bytes``);
- a read of exactly whole shards (``read_whole_chunks``), or of a
  variable-length dtype (``read_whole_vlen_chunks``);
- a read that touches every inner chunk of its one shard, by a cut, a step
  or points (``fetch_chunks_into`` with one chunk);
- any read of an array with a codec around ``sharding_indexed`` (a
  compressor after it, a transpose before it), whose shards are never read
  in part. The compressor is decoded first to reach the index, once;
- a shard of shards (nested sharding), whose inner shards zarrs decodes
  whole within a shard decoded whole: the index of each is checked too.

A read decoded inner chunk by inner chunk (#208) fails with zarrs's message
for an entry past the end and with rustytree's own ("the shard index gives
inner chunk [0, 0] an invalid byte range") for a wrapping one.

Healthy arrays of every layout read the bytes
``engine="zarr"`` reads, on a local Zarr v3 store and a local icechunk
repository.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numcodecs
import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import assert_same_array, write_store
from zarr.codecs import BytesCodec, ShardingCodec, TransposeCodec, VLenUTF8Codec, ZstdCodec

#: The error each corrupt index gives: zarrs's own, as #208 raises it.
ERROR = "zarrs read failed: .*(out-of-bounds bytes|invalid byte range)"

#: name: (dtype, inner codecs, filters, compressors, index location). Every
#: array is (16, 4) in shards of (8, 4) and inner chunks of (2, 2): eight
#: inner chunks a shard, too small to be decoded one by one, so zarrs decodes
#: a shard whole wherever the read takes it all.
LAYOUTS: dict[str, tuple[str, list, list, list, str]] = {
    "sharded": ("int32", [BytesCodec()], [], [], "end"),
    "index_at_start": ("int32", [BytesCodec()], [], [], "start"),
    "strings": ("string", [VLenUTF8Codec()], [], [], "end"),
    "zstd_around": ("int32", [BytesCodec()], [], [ZstdCodec(level=1)], "end"),
    "transposed": ("int32", [BytesCodec()], [TransposeCodec(order=(1, 0))], [], "end"),
    # Each inner chunk of (2, 2) a shard of its own, of inner chunks of (1, 1).
    "nested": (
        "int32",
        [ShardingCodec(chunk_shape=(1, 1), codecs=[BytesCodec()], index_codecs=[BytesCodec()])],
        [],
        [],
        "end",
    ),
}

#: label: the read, as `isel` arguments; each touches every inner chunk of
#: shard (0, 0).
READS: dict[str, dict[str, Any]] = {
    "one shard": {"r": slice(0, 8)},
    "one shard cut": {"r": slice(0, 7)},
    "one shard stepped": {"r": slice(0, 8, 2)},
    "one shard by points": {
        "r": xr.DataArray([0, 0, 2, 2, 4, 4, 6, 6], dims="p"),
        "c": xr.DataArray([0, 2, 0, 2, 0, 2, 0, 2], dims="p"),
    },
    "two whole shards": {"r": slice(0, 16)},
    "two shards": {"r": slice(0, 9)},
    "two shards stepped": {"r": slice(0, 16, 2)},
}

#: The reads of healthy arrays: those above, the whole array and one element.
HEALTHY_READS: dict[str, dict[str, Any]] = {
    **READS,
    "all": {},
    "one element": {"r": slice(3, 4), "c": slice(1, 2)},
}


def _values(dtype: str) -> np.ndarray:
    values = np.arange(64).reshape(16, 4)
    if dtype == "string":
        return np.array([f"s{v}" for v in values.ravel()], dtype=object).reshape(16, 4)
    return values.astype(dtype)


def _write(root: zarr.Group, name: str) -> zarr.Array:
    dtype, codecs, filters, compressors, location = LAYOUTS[name]
    arr = root.create_array(
        name,
        shape=(16, 4),
        chunks=(8, 4),
        dtype=dtype,
        fill_value="" if dtype == "string" else -1,
        dimension_names=(f"{name}_r", f"{name}_c"),
        filters=filters,
        compressors=compressors,
        serializer=ShardingCodec(
            chunk_shape=(2, 2),
            codecs=codecs,
            # No checksum, so that the index can be edited.
            index_codecs=[BytesCodec()],
            index_location=location,
        ),
    )
    arr[...] = _values(dtype)
    return arr


def _corrupt(path: Path, name: str) -> None:
    """Give the first index entry of shard (0, 0) of array ``name`` an
    offset whose sum with its length wraps ``u64``; of a shard of shards,
    that of its inner shard (0, 0). A compressor around the sharding codec is
    decoded, and the shard encoded again, around the edit."""
    *_, compressors, location = LAYOUTS[name]
    shard = path / name / "c" / "0" / "0"
    data = shard.read_bytes()
    if compressors:
        data = numcodecs.Zstd().decode(data)
    edited = bytearray(data)
    # The index holds 4 x 2 inner chunks of two little-endian u64.
    at = 0 if location == "start" else len(edited) - 8 * 16
    if name == "nested":
        # Inner shard (0, 0), by the shard's index; its own index, at its
        # end, holds 2 x 2 inner chunks.
        offset, length = struct.unpack_from("<QQ", edited, at)
        at = offset + length - 4 * 16
    edited[at : at + 8] = struct.pack("<Q", 2**64 - 2)
    data = bytes(edited)
    if compressors:
        data = numcodecs.Zstd(level=1).encode(data)
    shard.write_bytes(data)


def _open(source: Any, engine: str) -> xr.Dataset:
    kwargs = {"consolidated": False} if engine == "zarr" else {}
    return xr.open_dataset(source, engine=engine, cache=False, mask_and_scale=False, **kwargs)


@pytest.fixture(scope="module")
def corrupt(tmp_path_factory: pytest.TempPathFactory) -> xr.Dataset:
    """Every layout, each with a wrapping first index entry in shard (0, 0)."""
    path = tmp_path_factory.mktemp("corrupt") / "store.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    for name in LAYOUTS:
        _write(root, name)
        _corrupt(path, name)
    return _open(str(path), "rustytree")


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("name", LAYOUTS)
def test_a_wrapping_index_entry_fails_a_whole_shard_read(
    corrupt: xr.Dataset, name: str, read: str
) -> None:
    """Every read that decodes shard (0, 0) whole raises a ValueError, not
    a PanicException (#210). Before, only a read of several shards that is
    not a set of whole shards, of an array whose only codec is
    ``sharding_indexed`` and whose inner chunks are not shards, did (#208)."""
    variable = corrupt[name]
    sel = {f"{name}_{dim}": value for dim, value in READS[read].items()}
    with pytest.raises(ValueError, match=ERROR):
        variable.isel(sel).values


@pytest.fixture(scope="module", params=["vanilla", "icechunk"])
def healthy(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    """Every layout, healthy, as rustytree and ``engine="zarr"`` open it."""
    source, store = write_store(
        request.param,
        tmp_path_factory.mktemp(request.param),
        lambda root: [_write(root, name) for name in LAYOUTS],
    )
    return _open(source, "rustytree"), _open(store, "zarr")


@pytest.mark.parametrize("read", HEALTHY_READS)
@pytest.mark.parametrize("name", LAYOUTS)
def test_healthy_shards_read_as_with_the_zarr_engine(healthy: tuple, name: str, read: str) -> None:
    """Checking the index changes no value: every read returns the bytes
    ``engine="zarr"`` returns."""
    actual, reference = healthy[0][name], healthy[1][name]
    sel = {f"{name}_{dim}": value for dim, value in HEALTHY_READS[read].items()}
    assert_same_array(actual.isel(sel).values, reference.isel(sel).values, f"{name}[{read}]")
