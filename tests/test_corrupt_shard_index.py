"""A shard whose index is corrupt fails the reads that need the corrupt entry.

zarrs's sharding codec, decoding a shard whole, added each inner chunk's
offset and length from the index without checking for overflow: on an entry
whose ``offset + nbytes`` wraps ``u64`` it panicked, which Python saw as a
``pyo3_runtime.PanicException`` (#210). zarrs 0.23.15 checks it. Every read
that hands a shard to zarrs's whole decode fails with a ``ValueError``:

- a read of exactly one shard, of a fixed-size dtype (``read_chunk_bytes``);
- a read of exactly whole shards (``read_whole_chunks``), or of a
  variable-length dtype (``read_whole_vlen_chunks``);
- a read that touches every inner chunk of its one shard, by a cut, a step
  or points (``fetch_chunks_into`` with one chunk), decoded whole or, where
  that holds less, inner chunk by inner chunk (the wide layouts);
- any read of an array with a codec around ``sharding_indexed`` (a
  compressor after it, a transpose before it), whose shards are never read
  in part;
- a shard of shards (nested sharding), whose inner shards zarrs decodes
  whole within a shard decoded whole, to the depth the shards nest.

A read decoded inner chunk by inner chunk (#208) fails with zarrs's message
for an entry past the end and with rustytree's own ("the shard index gives
inner chunk [0, 0] an invalid byte range") for a wrapping one.

A read of part of a shard that touches only other inner chunks succeeds, as
with ``engine="zarr"``: rustytree decodes the index itself for it, since
zarrs 0.23.15's own index decode refuses a wrapping entry whatever is read.

Healthy arrays of every layout read the bytes
``engine="zarr"`` reads, on a local Zarr v3 store and a local icechunk
repository.
"""

from __future__ import annotations

import asyncio
import math
import struct
from pathlib import Path
from typing import Any

import numcodecs
import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import assert_same_array, write_store
from zarr.codecs import (
    BytesCodec,
    Crc32cCodec,
    ShardingCodec,
    TransposeCodec,
    VLenUTF8Codec,
    ZstdCodec,
)
from zarr.core.buffer import default_buffer_prototype

try:
    from google_crc32c import value as crc32c
except ImportError:  # zarr before 3.1 computes it with the crc32c package
    from crc32c import crc32c

#: The error each corrupt index gives: zarrs's own, or rustytree's.
ERROR = "zarrs read failed: .*(out-of-bounds bytes|invalid byte range)"


def _sharding(
    chunk_shape: tuple[int, ...],
    codecs: list,
    index_location: str = "end",
    checksum: bool = False,
) -> ShardingCodec:
    """A sharding codec whose index is editable: without a checksum unless
    ``checksum``, which ``_edit`` computes again."""
    index_codecs = [BytesCodec(), Crc32cCodec()] if checksum else [BytesCodec()]
    return ShardingCodec(
        chunk_shape=chunk_shape,
        codecs=codecs,
        index_codecs=index_codecs,
        index_location=index_location,
    )


#: Inner shards of (2, 2), each of inner chunks of (1, 1).
_INNER = _sharding((1, 1), [BytesCodec()])

#: name: (dtype, serializer, filters, compressors). Every array but the wide
#: ones is (16, 4) in shards of (8, 4), mostly of inner chunks of (2, 2): a
#: few inner chunks a shard, too small to be decoded one by one, so zarrs
#: decodes a shard whole wherever the read takes it all.
LAYOUTS: dict[str, tuple[str, ShardingCodec, list, list]] = {
    "sharded": ("int32", _sharding((2, 2), [BytesCodec()]), [], []),
    "index_at_start": ("int32", _sharding((2, 2), [BytesCodec()], "start"), [], []),
    "strings": ("string", _sharding((2, 2), [VLenUTF8Codec()]), [], []),
    "zstd_around": ("int32", _sharding((2, 2), [BytesCodec()]), [], [ZstdCodec(level=1)]),
    "transposed": ("int32", _sharding((2, 2), [BytesCodec()]), [TransposeCodec(order=(1, 0))], []),
    # Shards of shards (nested sharding): each inner chunk a shard of its own.
    "nested": ("int32", _sharding((2, 2), [_INNER]), [], []),
    # Three levels: two inner shards of (4, 4), of four of (2, 2), of (1, 1).
    "nested_three_deep": ("int32", _sharding((4, 4), [_sharding((2, 2), [_INNER])]), [], []),
    "nested_zstd": ("int32", _sharding((2, 2), [_INNER, ZstdCodec(level=1)]), [], []),
    # Inner shards of (2, 4), transposed to (4, 2), of inner chunks of
    # (4, 1), which do not divide the shard untransposed.
    "nested_transposed": (
        "int32",
        _sharding((2, 4), [TransposeCodec(order=(1, 0)), _sharding((4, 1), [BytesCodec()])]),
        [],
        [],
    ),
    "nested_index_at_start": (
        "int32",
        _sharding((2, 2), [_sharding((1, 1), [BytesCodec()], "start")]),
        [],
        [],
    ),
    "nested_checksums": (
        "int32",
        _sharding((2, 2), [_sharding((1, 1), [BytesCodec()], checksum=True)], checksum=True),
        [],
        [],
    ),
    # Shards of 8 MiB (`int32`) and 262,144 strings, in inner chunks of
    # (2, 1024): large enough for a shard that is the read's only one to be
    # decoded inner chunk by inner chunk ("one shard stepped"), which a cut
    # that takes nearly all of an uncompressed shard, or of a shard of
    # strings, is not (#210).
    "wide": ("int32", _sharding((2, 1024), [BytesCodec()]), [], []),
    "wide_index_at_start": ("int32", _sharding((2, 1024), [BytesCodec()], "start"), [], []),
    "wide_strings": (
        "string",
        _sharding((2, 1024), [VLenUTF8Codec(), ZstdCodec(level=1)]),
        [],
        [],
    ),
}


def _shapes(name: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """The array and shard shapes of a layout."""
    columns = {"wide": 2**18, "wide_index_at_start": 2**18, "wide_strings": 2**15}.get(name, 4)
    return (16, columns), (8, columns)


#: label: the read, as `isel` arguments; each touches every inner chunk of
#: shard (0, 0) of all but the wide layouts, which only `WIDE_READS` read.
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

#: The reads of the wide layouts: one that decodes the shard inner chunk by
#: inner chunk, and one that has zarrs decode it whole where uncompressed.
WIDE_READS = ("one shard stepped", "one shard cut")


def _cases(reads: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Each layout with each of ``reads`` it is read with."""
    return [
        (name, read)
        for name in LAYOUTS
        for read in reads
        if not name.startswith("wide") or read in WIDE_READS
    ]


def _values(dtype: str, shape: tuple[int, int]) -> np.ndarray:
    values = np.arange(math.prod(shape)).reshape(shape)
    if dtype == "string":
        return np.array([f"s{v}" for v in values.ravel()], dtype=object).reshape(shape)
    return values.astype(dtype)


def _write(root: zarr.Group, name: str) -> zarr.Array:
    dtype, serializer, filters, compressors = LAYOUTS[name]
    shape, shard = _shapes(name)
    arr = root.create_array(
        name,
        shape=shape,
        chunks=shard,
        dtype=dtype,
        fill_value="" if dtype == "string" else -1,
        dimension_names=(f"{name}_r", f"{name}_c"),
        filters=filters,
        compressors=compressors,
        serializer=serializer,
    )
    arr[...] = _values(dtype, shape)
    return arr


def _transposed(shape: tuple[int, ...], codecs: list) -> tuple[int, ...]:
    """``shape`` as the transposes among ``codecs`` give it to the codec
    after them."""
    for codec in codecs:
        if isinstance(codec, TransposeCodec):
            shape = tuple(shape[axis] for axis in codec.order)
    return shape


def _edit(data: bytes, sharding: ShardingCodec, shape: tuple[int, ...]) -> bytes:
    """Give the first index entry of ``data``, a shard of ``shape`` encoded
    with ``sharding``, an offset whose sum with its length wraps ``u64``; of
    a shard of shards, edit its first inner shard so instead, to the deepest,
    the edited inner shard appended and the entry pointed at it. An index's
    checksum is computed again."""
    entries = math.prod(n // inner for n, inner in zip(shape, sharding.chunk_shape, strict=True))
    checksum = any(isinstance(codec, Crc32cCodec) for codec in sharding.index_codecs)
    # Each entry two little-endian u64, then a u32 checksum.
    size = 16 * entries + 4 * checksum
    at_start = sharding.index_location == "start"
    index = bytearray(data[:size] if at_start else data[-size:])[: 16 * entries]
    inner = [codec for codec in sharding.codecs if isinstance(codec, ShardingCodec)]
    if not inner:
        index[:8] = struct.pack("<Q", 2**64 - 2)
    else:
        (inner_sharding,) = inner
        before = sharding.codecs[: sharding.codecs.index(inner_sharding)]
        compressed = any(isinstance(codec, ZstdCodec) for codec in sharding.codecs)
        offset, length = struct.unpack_from("<QQ", index)
        chunk = data[offset : offset + length]
        if compressed:
            chunk = numcodecs.Zstd().decode(chunk)
        chunk = _edit(chunk, inner_sharding, _transposed(sharding.chunk_shape, before))
        if compressed:
            chunk = numcodecs.Zstd(level=1).encode(chunk)
        body = data[size:] if at_start else data[:-size]
        offset = len(data) if at_start else len(body)
        data = data + chunk if at_start else body + chunk + bytes(size)
        index[:16] = struct.pack("<QQ", offset, len(chunk))
    if checksum:
        index += struct.pack("<I", crc32c(bytes(index)))
    return bytes(index) + data[size:] if at_start else data[:-size] + bytes(index)


def _corrupt(path: Path, name: str) -> None:
    """Give the first index entry of shard (0, 0) of array ``name`` an
    offset whose sum with its length wraps ``u64`` (``_edit``). A compressor
    around the sharding codec is decoded, and the shard encoded again, around
    the edit."""
    _, serializer, filters, compressors = LAYOUTS[name]
    shard = path / name / "c" / "0" / "0"
    data = shard.read_bytes()
    if compressors:
        data = numcodecs.Zstd().decode(data)
    data = _edit(data, serializer, _transposed(_shapes(name)[1], filters))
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


@pytest.mark.parametrize(("name", "read"), _cases(READS))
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


@pytest.mark.parametrize("name", [name for name in LAYOUTS if name.startswith("wide")])
def test_which_way_a_large_lone_shard_is_decoded(corrupt: xr.Dataset, name: str) -> None:
    """Every 2nd row of a large shard is decoded inner chunk by inner chunk,
    all rows but one whole by zarrs: of an uncompressed shard because it
    would hold no less, of strings because the read takes over half of it
    (#210). The error tells: only rustytree's own index lookup, which a
    whole decode does not make, names the inner chunk. The requests cannot:
    both ways fetch the shard with one."""
    for read, error in [
        ("one shard stepped", "an invalid byte range"),
        ("one shard cut", "out-of-bounds bytes"),
    ]:
        sel = {f"{name}_{dim}": value for dim, value in READS[read].items()}
        with pytest.raises(ValueError, match=error):
            corrupt[name].isel(sel).values


#: How a corrupt first index entry is made: the offset, of the shard's bytes.
CORRUPT_OFFSETS = {"wrapping": lambda _: 2**64 - 2, "past_the_end": len}

#: Reads of the arrays of ``partial`` that touch no byte of its corrupt inner chunk, (0, 0)
#: of shard (0, 0), rows 0 to 2 and columns 0 to 1024.
UNTOUCHED_READS: dict[str, dict[str, Any]] = {
    "part of one shard": {"r": slice(2, 8)},
    "one inner chunk": {"r": slice(4, 6), "c": slice(1024, 2048)},
    "one element of a corrupt row": {"r": slice(0, 1), "c": slice(1024, 1025)},
    "part of one shard and another": {"r": slice(2, 16)},
    "stepped": {"r": slice(3, 16, 2)},
    "points": {
        "r": xr.DataArray([2, 5, 7, 12], dims="p"),
        "c": xr.DataArray([0, 1500, 9, 2047], dims="p"),
    },
}


@pytest.fixture(scope="module", params=["vanilla", "icechunk"])
def partial(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    """An array for each of `CORRUPT_OFFSETS` and index location, as
    rustytree and ``engine="zarr"`` open it, and its values."""
    values = np.arange(16 * 2048, dtype="int32").reshape(16, 2048)

    async def corrupt(store: Any, name: str, location: str, offset: Any) -> None:
        prototype = default_buffer_prototype()
        key = f"{name}/c/0/0"
        data = bytearray((await store.get(key, prototype)).to_bytes())
        at = 0 if location == "start" else len(data) - 16 * 8  # 4 x 2 inner chunks
        data[at : at + 8] = struct.pack("<Q", offset(data))
        await store.set(key, prototype.buffer.from_bytes(bytes(data)))

    def write(root: zarr.Group) -> None:
        for how, offset in CORRUPT_OFFSETS.items():
            for location in ("start", "end"):
                name = f"{how}_{location}"
                arr = root.create_array(
                    name,
                    shape=values.shape,
                    chunks=(8, 2048),
                    dtype="int32",
                    fill_value=-1,
                    dimension_names=("r", "c"),
                    compressors=None,
                    serializer=_sharding((2, 1024), [BytesCodec()], location),
                )
                arr[...] = values
                asyncio.run(corrupt(root.store, name, location, offset))

    source, store = write_store(request.param, tmp_path_factory.mktemp(request.param), write)
    return _open(source, "rustytree"), _open(store, "zarr"), values


@pytest.mark.parametrize("read", UNTOUCHED_READS)
@pytest.mark.parametrize("location", ["start", "end"])
@pytest.mark.parametrize("how", CORRUPT_OFFSETS)
def test_a_read_past_a_corrupt_index_entry_succeeds(
    partial: tuple, how: str, location: str, read: str
) -> None:
    """A read that touches only inner chunks whose index entries are sound
    gives their values, as ``engine="zarr"`` does, whatever the entry of
    another inner chunk of the shard."""
    actual, reference, values = partial
    name, sel = f"{how}_{location}", UNTOUCHED_READS[read]
    expected = xr.DataArray(values, dims=("r", "c")).isel(sel).values
    assert_same_array(actual[name].isel(sel).values, expected, f"{name}[{read}]")
    assert_same_array(reference[name].isel(sel).values, expected, f"{name}[{read}] zarr")


@pytest.mark.parametrize("read", [{"r": slice(0, 2)}, {"r": slice(0, 1), "c": slice(0, 1)}, {}])
@pytest.mark.parametrize("location", ["start", "end"])
def test_a_read_of_the_corrupt_inner_chunk_fails(partial: tuple, location: str, read: dict) -> None:
    """A read that needs the inner chunk of a wrapping entry still fails."""
    with pytest.raises(ValueError, match=ERROR):
        partial[0][f"wrapping_{location}"].isel(read).values


def _flip_an_index_byte(data: bytes, location: str) -> bytes:
    """Flip the first byte of the index: 8 entries of 16 bytes, a CRC-32C."""
    at = 0 if location == "start" else len(data) - (8 * 16 + 4)
    return data[:at] + bytes([data[at] ^ 1]) + data[at + 1 :]


def _cut_within_the_index(data: bytes, location: str) -> bytes:
    """Keep fewer bytes than the index has (132)."""
    return data[:100]


@pytest.mark.parametrize("read", [{"r": slice(2, 8)}, {"r": slice(4, 6), "c": slice(1024, 2048)}])
@pytest.mark.parametrize(
    ("damage", "location", "error"),
    [
        (_flip_an_index_byte, "start", "the checksum is invalid"),
        (_flip_an_index_byte, "end", "the checksum is invalid"),
        # At the start, the range that holds the index comes back short; at
        # the end, a suffix range is allowed to, and the decode finds out.
        (_cut_within_the_index, "start", "Unexpected length of bytes returned"),
        (_cut_within_the_index, "end", "is smaller than its index"),
    ],
)
def test_a_partial_read_checks_the_index_itself(
    tmp_path: Path, damage: Any, location: str, error: str, read: dict
) -> None:
    """A read of part of a shard whose index fails its checksum, or that is
    shorter than its index, fails, as with ``engine="zarr"``, even where the
    entries of the inner chunks it needs are sound."""
    path = tmp_path / "s.zarr"
    zarr.create_group(path, zarr_format=3).create_array(
        "v",
        shape=(8, 2048),
        chunks=(8, 2048),
        dtype="int32",
        dimension_names=("r", "c"),
        compressors=None,
        serializer=_sharding((2, 1024), [BytesCodec()], location, checksum=True),
    )[...] = np.arange(8 * 2048, dtype="int32").reshape(8, 2048)
    shard = path / "v/c/0/0"
    shard.write_bytes(damage(shard.read_bytes(), location))
    with pytest.raises(ValueError, match=f"zarrs read failed: .*{error}"):
        _open(str(path), "rustytree")["v"].isel(read).values
    with pytest.raises(ValueError):
        _open(str(path), "zarr")["v"].isel(read).values


@pytest.fixture(scope="module", params=["vanilla", "icechunk"])
def healthy(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    """Every layout, healthy, as rustytree and ``engine="zarr"`` open it."""
    source, store = write_store(
        request.param,
        tmp_path_factory.mktemp(request.param),
        lambda root: [_write(root, name) for name in LAYOUTS],
    )
    return _open(source, "rustytree"), _open(store, "zarr")


@pytest.mark.parametrize(("name", "read"), _cases(HEALTHY_READS))
def test_healthy_shards_read_as_with_the_zarr_engine(healthy: tuple, name: str, read: str) -> None:
    """Every read returns the bytes ``engine="zarr"`` returns."""
    actual, reference = healthy[0][name], healthy[1][name]
    sel = {f"{name}_{dim}": value for dim, value in HEALTHY_READS[read].items()}
    assert_same_array(actual.isel(sel).values, reference.isel(sel).values, f"{name}[{read}]")
