"""Arrays with a ``transpose`` codec (#288).

rustytree decodes the codec itself (``src/transpose.rs``): an order applied
the wrong way round would give wrong values with no error, so every read is
compared, byte for byte, with the array written and with ``engine="zarr"``.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import assert_same_array
from zarr.codecs import BytesCodec, ShardingCodec, TransposeCodec, ZstdCodec

#: Length of each axis (no two alike), of a chunk along it and of a shard:
#: the last chunk or shard is cut by the array edge along most axes.
_AXES = [(7, 3, 6), (5, 2, 4), (9, 4, 8), (4, 3, 3)]


def _orders(ndim: int) -> list[tuple[int, ...]]:
    return list(itertools.permutations(range(ndim)))


def _values(shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Random elements: any bytes for a float, so NaN payloads too."""
    rng = np.random.default_rng(0)
    kind = np.dtype(dtype).kind
    if kind == "b":
        return rng.integers(0, 2, shape).astype(dtype)
    if kind in "UT":
        words = np.array(["", "a", "ñu", "日本語", "\U0001f327x"], dtype="U3")
        return words[rng.integers(0, len(words), shape)].astype(dtype)
    size = np.dtype(dtype).itemsize
    raw = rng.integers(0, 256, (*shape, size), dtype="u1")
    values = np.ascontiguousarray(raw).view(dtype)[..., 0]
    if kind == "f":
        # A quiet and a signaling NaN, each with a payload.
        nans = {
            4: (0x7FC00005, 0x7F800005),
            8: (0x7FF8000000000005, 0x7FF0000000000005),
        }[size]
        as_bits = values.view(np.dtype(dtype).str.replace("f", "u"))
        as_bits.reshape(-1)[[1, -2]] = nans
    return values


def _create(root: zarr.Group, name: str, values: np.ndarray, **kwargs: Any) -> zarr.Array:
    dims = [f"{name}_{axis}" for axis in range(values.ndim)]
    return root.create_array(
        name, shape=values.shape, dtype=values.dtype, dimension_names=dims, **kwargs
    )


def _layout(
    layout: str, orders: list[tuple[int, ...]], chunks: tuple[int, ...], shards: tuple[int, ...]
) -> dict[str, Any]:
    """`create_array` arguments: transposes of ``orders``, one after the other,
    of each chunk (``"chunked"``) or each inner chunk (``"sharded"``)."""
    transposes = [TransposeCodec(order=order) for order in orders]
    kwargs = {"chunks": chunks, "filters": transposes, "compressors": ZstdCodec()}
    return kwargs if layout == "chunked" else {**kwargs, "shards": shards}


def _reads(shape: tuple[int, ...]) -> dict[str, list[Any]]:
    """The indexers of each read, one per axis."""
    return {
        "whole": [slice(None) for _ in shape],
        "part": [slice(n // 4, n - n // 4) for n in shape],
        "stepped": [slice(None, None, 2) for _ in shape],
        "element": [n // 2 for n in shape],
        "points": [xr.DataArray([0, n - 1, n // 2], dims="point") for n in shape],
    }


def _assert_reads(path: Path, written: dict[str, np.ndarray]) -> None:
    """The arrays of ``path`` read as ``written``, and as ``engine="zarr"``
    reads them, whole and in part."""
    raw: dict[str, Any] = {"mask_and_scale": False, "decode_times": False, "cache": False}
    ours = xr.open_dataset(path, engine="rustytree", **raw)
    theirs = xr.open_dataset(path, engine="zarr", consolidated=False, **raw)
    assert set(ours.variables) == set(written)
    for name, values in written.items():
        source = xr.DataArray(values, dims=ours[name].dims)
        for read, indexers in _reads(values.shape).items():
            key = dict(zip(source.dims, indexers, strict=True))
            what = f"{name}, {read}"
            actual = ours[name].isel(key).values
            assert_same_array(actual, theirs[name].isel(key).values, f"{what}, zarr")
            # The byte order of the values is that of the source, not of a read.
            expected = source.isel(key).values
            if expected.dtype.kind != "T":
                expected = expected.astype(actual.dtype)
            assert_same_array(actual, expected, f"{what}, written")


def _check(path: Path, arrays: dict[str, tuple[np.ndarray, dict[str, Any]]]) -> None:
    """Write each array, given with its `create_array` arguments, and read it."""
    root = zarr.create_group(store=str(path), zarr_format=3)
    for name, (values, kwargs) in arrays.items():
        _create(root, name, values, **kwargs)[:] = values
    _assert_reads(path, {name: values for name, (values, _) in arrays.items()})


def _name(order: tuple[int, ...]) -> str:
    return "v" + "".join(map(str, order))


@pytest.mark.parametrize("layout", ["chunked", "sharded"])
@pytest.mark.parametrize("ndim", [1, 2, 3, 4])
def test_every_order(tmp_path: Path, ndim: int, layout: str) -> None:
    shape, chunks, shards = zip(*_AXES[:ndim], strict=True)
    values = _values(shape, "<i4")
    _check(
        tmp_path,
        {
            _name(order): (values, _layout(layout, [order], chunks, shards))
            for order in _orders(ndim)
        },
    )


@pytest.mark.parametrize("layout", ["chunked", "sharded"])
def test_every_dtype(tmp_path: Path, layout: str) -> None:
    """Elements of 1 to 16 bytes, native and big-endian, and strings."""
    dtypes = [
        *("?", "|i1", "|u1", "<i2", ">i2", "<u4", ">u4", "<i8", ">i8"),
        *("<f4", ">f4", "<f8", ">f8", "<U3", "<U4", ">U4", "T"),
    ]
    shape, chunks, shards = zip(*_AXES[:3], strict=True)
    arrays = {}
    for i, dtype in enumerate(dtypes):
        kwargs = _layout(layout, [(2, 0, 1)], chunks, shards)
        if dtype.startswith(">"):
            kwargs["serializer"] = BytesCodec(endian="big")
        arrays[f"v{i}"] = (_values(shape, dtype), kwargs)
    _check(tmp_path, arrays)


@pytest.mark.parametrize("layout", ["chunked", "sharded"])
def test_axes_of_length_one(tmp_path: Path, layout: str) -> None:
    """Chunks with an axis of length 1, in every place and order: the layout
    of a radar moment, one scan a chunk."""
    arrays = {}
    for place, order in itertools.product(range(3), _orders(3)):
        chunks = [4, 5]
        chunks.insert(place, 1)
        shape = tuple(3 if n == 1 else 2 * n for n in chunks)
        shards = tuple(2 if n == 1 else 2 * n for n in chunks)
        kwargs = _layout(layout, [order], tuple(chunks), shards)
        arrays[f"{_name(order)}_{place}"] = (_values(shape, "<u2"), kwargs)
    _check(tmp_path, arrays)


@pytest.mark.parametrize("layout", ["chunked", "sharded"])
def test_two_transposes_in_a_row(tmp_path: Path, layout: str) -> None:
    shape, chunks, shards = zip(*_AXES[:3], strict=True)
    values = _values(shape, "<f8")
    pairs = itertools.product([(2, 0, 1), (1, 0, 2)], repeat=2)
    _check(
        tmp_path,
        {
            f"v{i}": (values, _layout(layout, list(orders), chunks, shards))
            for i, orders in enumerate(pairs)
        },
    )


@pytest.mark.parametrize("layout", ["chunked", "sharded"])
def test_unwritten_chunks_read_as_the_fill_value(tmp_path: Path, layout: str) -> None:
    """One chunk written: the other chunks, inner chunks and shards are
    missing."""
    values = np.full((12, 10, 16), -7, dtype="<i2")
    part = (slice(3, 6), slice(2, 4), slice(4, 8))
    values[part] = _values((3, 2, 4), "<i2")
    root = zarr.create_group(store=str(tmp_path), zarr_format=3)
    kwargs = _layout(layout, [(2, 0, 1)], (3, 2, 4), (6, 4, 8))
    _create(root, "v", values, fill_value=-7, **kwargs)[part] = values[part]
    _assert_reads(tmp_path, {"v": values})


@pytest.mark.parametrize("inner", [None, (1, 2, 0)], ids=["outer", "both"])
def test_transpose_before_the_shards(tmp_path: Path, inner: tuple[int, ...] | None) -> None:
    """The transpose of a whole shard, alone and with one of each inner chunk."""
    values = _values((7, 10, 9), "<f4")
    codecs = [BytesCodec(), ZstdCodec()]
    if inner is not None:
        codecs.insert(0, TransposeCodec(order=inner))
    # zarr-python wants inner chunks that divide the shard before and after
    # the transpose.
    kwargs = {
        "chunks": (4, 8, 6),
        "serializer": ShardingCodec(chunk_shape=(2, 2, 2), codecs=codecs),
        "compressors": None,
    }
    _check(
        tmp_path,
        {
            _name(order): (values, {**kwargs, "filters": [TransposeCodec(order=order)]})
            for order in _orders(3)
        },
    )
