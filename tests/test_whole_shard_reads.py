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

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import (
    assert_same_array,
    needs_proc_clear_refs,
    peak_read_growth,
    write_store,
)
from zarr.codecs import BytesCodec, ZstdCodec

#: Two layouts of shards of rows 0:4, 4:8 and the ragged 8:12 (one row in
#: the array). "small": (9, 6) in shards of 4 x 6 holding inner chunks of
#: 1 x 3, eight inner chunks a shard (four rows of two), too small to be
#: decoded one by one, so zarrs decodes such a shard whole. "wide": (9, 4096)
#: in shards of 4 x 4096 holding inner chunks of 1 x 4096, four a shard, of
#: at least 4 KiB decoded whatever the dtype, so a shard is decoded inner
#: chunk by inner chunk (#193, #208).
LAYOUTS = {"small": ((9, 6), (1, 3), (4, 6)), "wide": ((9, 4096), (1, 4096), (4, 4096))}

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
    # Inner chunk (1, 0) (row 1, the first inner chunk of columns) and the
    # whole of shard 1 (rows 4:8) hold the fill value only, so zarr-python
    # never writes them (checked in `_write_layout`).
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


def _unwritten_inner_chunks(arr: zarr.Array, shard: str) -> list[int]:
    """The inner chunks (row-major, flat) the index of shard ``shard`` of
    ``arr`` lists as never written. The index is where zarr-python writes it
    by default: at the end, ``bytes`` then ``crc32c``."""
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.sync import sync

    data = sync(arr.store.get(f"{arr.path}/c/{shard}", prototype=default_buffer_prototype()))
    count = int(np.prod(np.array(arr.shards) // np.array(arr.chunks)))
    index = np.frombuffer(data.to_bytes()[-(16 * count + 4) : -4], dtype="<u8").reshape(-1, 2)
    return [i for i, (offset, length) in enumerate(index) if offset == length == 2**64 - 1]


def _write_array(
    root: zarr.Group,
    name: str,
    dtype: str,
    extra: dict[str, Any],
    gaps: bool,
    inner: tuple[int, int],
    shard: tuple[int, int],
    values: np.ndarray,
) -> None:
    """``values`` as array ``name``, sharded; with ``gaps``, inner chunk
    (1, 0) of shard 0 and all of shard 1 are the fill value, so not written."""
    fill = _fill(dtype)
    arr = root.create_array(
        name,
        shape=values.shape,
        chunks=inner,
        shards=shard,
        dtype=dtype,
        fill_value=fill,
        dimension_names=(f"{name}_r", f"{name}_c"),
        **extra,
    )
    if gaps:
        values[1, : inner[1]] = fill
        values[shard[0] : 2 * shard[0]] = fill
    arr[...] = values
    if gaps:
        # Shard 0 is written but its inner chunk (1, 0) is not, so a read of
        # the whole shard meets an unwritten inner chunk.
        assert _unwritten_inner_chunks(arr, "0/0") == [shard[1] // inner[1]], name


def _write_layout(root: zarr.Group, layout: str) -> None:
    shape, inner, shard = LAYOUTS[layout]
    for name, (dtype, extra, gaps) in ARRAYS.items():
        _write_array(root, name, dtype, extra, gaps, inner, shard, _values(name, dtype, shape))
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
        shape=shape,
        chunks=(2, 3),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=("u_r", "u_c"),
    )
    plain[...] = _values("unsharded", "float32", shape)
    scalar = root.create_array("scalar", shape=(), dtype="float64", fill_value=np.nan)
    scalar[...] = 2.5
    if layout == "small":
        # 10,001 inner chunks of one element in shards of 1,000, the last
        # ragged: a whole-array read is not a set of whole shards, so every
        # full shard is read as a whole shard by inner chunks this small.
        _write_tiny(root, "tiny_t")
        return
    # Inner chunks of 2 x 1024 that cross the array's edge: shard (1, 0)
    # (rows 4:8, columns 0:4096) holds rows 4:7 only, so its inner chunks of
    # rows 6:8 reach past the array; the inner chunk of columns 4096:5120 of
    # shard (1, 1) reaches past column 5000.
    for name, dtype in (("edge", "float32"), ("edge_strings", "string")):
        edge = root.create_array(
            name,
            shape=(7, 5000),
            chunks=(2, 1024),
            shards=(4, 4096),
            dtype=dtype,
            fill_value=_fill(dtype),
            dimension_names=(f"{name}_r", f"{name}_c"),
        )
        edge[...] = _values(name, dtype, (7, 5000))


@pytest.fixture(
    scope="module",
    params=[(kind, layout) for kind in ("vanilla", "icechunk") for layout in LAYOUTS],
    ids="-".join,
)
def stores(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple:
    """What rustytree opens and what ``engine="zarr"`` opens, and the layout."""
    kind, layout = request.param
    source, store = write_store(
        kind, tmp_path_factory.mktemp(kind), lambda root: _write_layout(root, layout)
    )
    return source, store, layout


def _points(positions: list[int] | np.ndarray) -> xr.DataArray:
    return xr.DataArray(np.array(positions), dims="p")


#: Selections by (rows, columns). Each touches every inner chunk of at least
#: one shard without being a set of whole shards (some of one shard alone),
#: except the last two, which are whole shards (guards on the whole-chunk
#: path): two of them, and shard 1 alone, which the arrays with gaps never
#: wrote (#210: a read of exactly one such shard of strings is the fill
#: value).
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
    # Shard 0 alone, every inner chunk touched, none whole: shards this
    # small are decoded whole (large ones: `LONE_ARRAYS`, #210).
    "one_shard_cut": (slice(0, 4), slice(1, None)),
    "one_shard_stepped": (slice(0, 4), slice(None, None, 2)),
    "one_shard_points": (_points([0, 0, 1, 1, 2, 2, 3, 3]), _points([0, 5, 1, 4, 2, 3, 0, 5])),
    # Shard 1 alone, every inner chunk cut: never written in the arrays
    # with gaps, so the read is the fill value.
    "one_unwritten_shard_cut": (slice(4, 8), slice(1, None)),
    "two_whole_shards": (slice(0, 8), slice(None)),
    "one_whole_shard": (slice(4, 8), slice(None)),
}


def _open(source: Any, engine: str) -> xr.Dataset:
    kwargs = {"consolidated": False} if engine == "zarr" else {}
    return xr.open_dataset(source, engine=engine, cache=False, mask_and_scale=False, **kwargs)


@pytest.mark.parametrize("name", [*ARRAYS, "unsharded"])
def test_reads_through_whole_shards_match_zarr_engine(stores: tuple, name: str) -> None:
    """Every selection returns the bytes ``engine="zarr"`` returns."""
    source, zarr_store, _ = stores
    actual, reference = _open(source, "rustytree")[name], _open(zarr_store, "zarr")[name]
    for label, (rows, columns) in SELECTIONS.items():
        sel = dict(zip(reference.dims, (rows, columns), strict=True))
        assert_same_array(actual.isel(sel).values, reference.isel(sel).values, f"{name}[{label}]")


def test_a_shard_larger_than_the_array_and_a_0d_array(stores: tuple) -> None:
    """A shard larger than the array is never whole: every read of it, and
    a read of a 0-D array, returns what ``engine="zarr"`` returns."""
    source, zarr_store, _ = stores
    actual, reference = _open(source, "rustytree"), _open(zarr_store, "zarr")
    for sel in [{}, {"big_r": slice(0, 2)}, {"big_c": slice(1, 5)}, {"big_c": [0, 4]}]:
        assert_same_array(
            actual["big_shard"].isel(sel).values,
            reference["big_shard"].isel(sel).values,
            f"big_shard[{sel}]",
        )
    assert_same_array(actual["scalar"].values, reference["scalar"].values, "scalar")


def test_tiny_inner_chunks_and_edge_crossing_inner_chunks(stores: tuple) -> None:
    """Shards of one-element inner chunks, read whole with a ragged last
    shard, in part and by points ("small"); and a shard read whole whose
    inner chunks cross the array's edge, numbers and strings ("wide"): the
    bytes ``engine="zarr"`` returns."""
    source, zarr_store, layout = stores
    actual, reference = _open(source, "rustytree"), _open(zarr_store, "zarr")
    if layout == "small":
        cases = [
            ("tiny", {}),
            ("tiny", {"tiny_t": slice(0, 1001)}),
            ("tiny", {"tiny_t": slice(999, 10_001, 3)}),
            ("tiny", {"tiny_t": [0, 5, 999, 1000, 10_000]}),
        ]
    else:
        cases = [
            (name, sel)
            for name in ("edge", "edge_strings")
            for sel in (
                {f"{name}_r": slice(4, 7)},
                {f"{name}_r": slice(4, None), f"{name}_c": slice(0, 4097)},
                {},
            )
        ]
    for name, sel in cases:
        assert_same_array(
            actual[name].isel(sel).values, reference[name].isel(sel).values, f"{name}[{sel}]"
        )


#: name: (dtype, columns, extra arguments of `create_array`, with gaps). Each
#: is (16, columns) in two shards of 8 rows, 4 MiB or more decoded, of inner
#: chunks of 1 x 4096, large enough for a shard that is a read's only one to
#: be decoded inner chunk by inner chunk where that holds less (#210).
LONE_ARRAYS: dict[str, tuple[str, int, dict[str, Any], bool]] = {
    "zstd": ("float32", 2**18, {}, False),
    "raw": ("int16", 2**19, {"compressors": None, "serializer": BytesCodec(endian="big")}, False),
    "bool": ("bool", 2**20, {}, False),
    "gaps": ("float64", 2**17, {}, True),
    "strings": ("string", 2**15, {}, True),
}


def _lone_points(columns: int) -> tuple[xr.DataArray, xr.DataArray]:
    """A point an inner chunk of shard 0, in no order, one of them twice."""
    order = np.random.default_rng(210).permutation(8 * columns // 4096)
    starts, rows = np.divmod(np.append(order, order[0]), 8)
    return _points(rows), _points(starts * 4096 + 17)


#: Selections by (rows, columns), of an array of so many columns, of shard 0
#: or 1 alone, that touch its every inner chunk and do not cover it.
LONE_READS: dict[str, Callable[[int], tuple[Any, Any]]] = {
    "cut": lambda _: (slice(0, 8), slice(1, None)),
    "stepped": lambda _: (slice(0, 8), slice(3, None, 8)),
    "listed": lambda columns: (
        slice(0, 8),
        np.sort(np.r_[0:columns:4096, 5:columns:4096]),
    ),
    "points": _lone_points,
    "unwritten": lambda _: (slice(8, 16), slice(3, None, 8)),
}


def _write_lone(root: zarr.Group) -> None:
    for name, (dtype, columns, extra, gaps) in LONE_ARRAYS.items():
        # The same 1,000 values over and over, so that zstd compresses them.
        values = np.resize(_values(name, dtype, (1, 1000)), (16, columns))
        _write_array(root, name, dtype, extra, gaps, (1, 4096), (8, columns), values)


@pytest.fixture(scope="module", params=["vanilla", "icechunk"])
def lone_stores(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Any, Any]:
    """`LONE_ARRAYS`, as rustytree and as ``engine="zarr"`` open them."""
    return write_store(request.param, tmp_path_factory.mktemp("lone"), _write_lone)


@pytest.mark.parametrize("read", LONE_READS)
@pytest.mark.parametrize("name", LONE_ARRAYS)
def test_a_large_lone_shard_matches_zarr_engine(
    lone_stores: tuple[Any, Any], name: str, read: str
) -> None:
    """A read of part of one large shard, decoded inner chunk by inner chunk
    or whole, returns the bytes ``engine="zarr"`` returns."""
    source, zarr_store = lone_stores
    dims = (f"{name}_r", f"{name}_c")
    isel = dict(zip(dims, LONE_READS[read](LONE_ARRAYS[name][1]), strict=True))
    actual = _open(source, "rustytree")[name].isel(isel).values
    assert_same_array(actual, _open(zarr_store, "zarr")[name].isel(isel).values, f"{name}[{read}]")


@pytest.fixture(scope="module", params=["vanilla", "icechunk"])
def cube_stores(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Any, Any]:
    """Two shards of 16 MiB of `float32` (64 x 256 x 256 each) in inner chunks
    of 2 x 256 x 256 (512 KiB), uncompressed and zstd-compressed."""

    def write(root: zarr.Group) -> None:
        values = np.resize(np.arange(1000, dtype="float32"), (128, 256, 256))
        for name, extra in (("raw", {"compressors": None}), ("zstd", {})):
            root.create_array(
                name,
                shape=values.shape,
                chunks=(2, 256, 256),
                shards=(64, 256, 256),
                dtype="float32",
                fill_value=-1.0,
                dimension_names=("t", "y", "x"),
                **extra,
            )[...] = values

    return write_store(request.param, tmp_path_factory.mktemp("cube"), write)


@pytest.mark.parametrize("count", [100, 32768])
@pytest.mark.parametrize("along", [slice(64, 128), slice(65, 128), slice(64, 128, 2)], ids=str)
@pytest.mark.parametrize("name", ["raw", "zstd"])
def test_points_across_an_axis_of_a_lone_shard_match_zarr_engine(
    cube_stores: tuple[Any, Any], name: str, along: slice, count: int
) -> None:
    """Points in (y, x), in no order and repeated, at all, all but the first
    or every 2nd position along t of one shard. The parts of the inner chunks
    name the points' rows, so many points favour decoding the shard whole and
    few reading it inner chunk by inner chunk. Which way a read goes follows
    the CPU count; the Rust tests of `LoneShard` pin the choice with fixed
    decode slots."""
    source, zarr_store = cube_stores
    y, x = np.random.default_rng(242).integers(0, 256, (2, count))
    isel = {"t": along, "y": _points(y), "x": _points(x)}
    actual = _open(source, "rustytree")[name].isel(isel).values
    expected = _open(zarr_store, "zarr")[name].isel(isel).values
    assert_same_array(actual, expected, f"{name}[{along}] at {count} points")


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


@needs_proc_clear_refs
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

    The read is measured by `peak_read_growth`: a fresh child with
    `measurement_env()`, so allocator settings left in this process cannot
    hide growth, and `RAYON_NUM_THREADS=4`.
    """
    source, _ = write_store(kind, tmp_path, _write_large_layout)
    growth_mb, result_mb = peak_read_growth(
        source, "big", {"y": slice(0, None, 16)}, mask_and_scale=False
    )
    assert result_mb == 4.0
    assert growth_mb < 64, (
        f"reading {result_mb:.0f} MiB through two whole 32 MiB shards grew peak RSS by "
        f"{growth_mb:.0f} MiB"
    )


#: The elements of one 64 MiB shard of `float32`, and of one 1 MiB inner chunk.
_BIG_SHARD = 16 * 2**20
_BIG_INNER = 2**18


def _write_big_inner_chunks(root: zarr.Group) -> None:
    """A 64 MiB shard of `float32` in zstd inner chunks of 1 MiB, of whole
    numbers below 1,000 in order, which compress to 0.15 MiB, then one inner
    chunk in a second shard; an inner chunk holds well over 4 KiB, so a
    shard read whole is decoded inner chunk by inner chunk (#208)."""
    arr = root.create_array(
        "big",
        shape=(_BIG_SHARD + _BIG_INNER,),
        chunks=(_BIG_INNER,),
        shards=(_BIG_SHARD,),
        dtype="float32",
        compressors=ZstdCodec(level=1),
        fill_value=0.0,
        dimension_names=("t",),
    )
    arr[...] = np.arange(_BIG_SHARD + _BIG_INNER, dtype=np.float32) % 1000


@pytest.fixture(scope="module")
def big_inner_chunks(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The array of `_write_big_inner_chunks`, in a plain store."""
    source, _ = write_store("vanilla", tmp_path_factory.mktemp("big"), _write_big_inner_chunks)
    return source


@needs_proc_clear_refs
def test_a_whole_shard_is_copied_out_as_it_is_decoded(big_inner_chunks: Any) -> None:
    """A 64 MiB shard of 1 MiB inner chunks plus one element of the next:
    the parts of each batch of inner chunks are copied into the output as
    they are decoded (#212), so the read holds its output (64 MiB), the
    fetched shard (0.15 MiB) and the few parts not yet copied. With all
    of a shard's parts collected before any was copied (#208), it held the
    decoded shard's 64 MiB of parts on top of the output being filled from
    them. Measured with `RAYON_NUM_THREADS=4` on a 12-CPU laptop, release
    builds, five runs each: 80.2 to 90.3 MiB here (#212 at `4c7a2d2`),
    against 143.9 to 144.2 with the parts collected (`main` at `b5711c9`)
    and 133.9 to 134.2 before #208 (`0d2c91d`), when zarrs decoded the shard
    whole. The bound, 112 MiB, is the output and the encoded shard with
    about 48 MiB to spare.

    The read is measured by `peak_read_growth`: a fresh child with
    `measurement_env()`, so allocator settings left in this process cannot
    hide growth, and `RAYON_NUM_THREADS=4`.
    """
    growth_mb, result_mb = peak_read_growth(
        big_inner_chunks, "big", {"t": slice(0, _BIG_SHARD + 1)}, mask_and_scale=False
    )
    assert result_mb == pytest.approx(64, abs=0.01)
    assert growth_mb < 112, (
        f"reading a 64 MiB shard of 1 MiB inner chunks plus one element grew peak RSS by "
        f"{growth_mb:.0f} MiB"
    )


@needs_proc_clear_refs
def test_a_lone_shard_is_decoded_inner_chunk_by_inner_chunk(big_inner_chunks: Any) -> None:
    """The 64 MiB shard above less its last element: the read's only shard,
    every inner chunk touched, none of the next. Its inner chunks are
    decoded one by one and copied into the output as they are decoded
    (#210), as for a read of several shards, so the read holds its output
    (64 MiB), the fetched shard (0.15 MiB) and the few parts not yet
    copied. zarrs's whole decode of the shard, on the calling thread, held
    the decoded shard, a converted copy of it and the output.
    Measured with `RAYON_NUM_THREADS=4` on a 12-CPU laptop, release builds,
    five runs each: 76.9 to 87.9 MiB here, against 132.9 to 133.1 on `main` at
    `df1da1a`.
    The bound, 112 MiB, is the output and the encoded shard with about
    48 MiB to spare, as above.

    The read is measured by `peak_read_growth`: a fresh child with
    `measurement_env()`, so allocator settings left in this process cannot
    hide growth, and `RAYON_NUM_THREADS=4`.
    """
    growth_mb, result_mb = peak_read_growth(
        big_inner_chunks, "big", {"t": slice(0, _BIG_SHARD - 1)}, mask_and_scale=False
    )
    assert result_mb == pytest.approx(64, abs=0.01)
    assert growth_mb < 112, (
        f"reading a 64 MiB shard of 1 MiB inner chunks less one element grew peak RSS by "
        f"{growth_mb:.0f} MiB"
    )


def _write_tiny(root: zarr.Group, dim: str = "t") -> None:
    """10,001 `int64` in inner chunks of one element and shards of 1,000,
    the last ragged."""
    tiny = root.create_array(
        "tiny",
        shape=(10_001,),
        chunks=(1,),
        shards=(1000,),
        dtype="int64",
        fill_value=-1,
        dimension_names=(dim,),
    )
    tiny[...] = _values("tiny", "int64", (10_001,))


@needs_proc_clear_refs
@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
def test_shards_of_tiny_inner_chunks_are_decoded_whole(tmp_path: Path, kind: str) -> None:
    """A whole read of 10,001 `int64` (78 KiB) in one-element inner chunks:
    the last shard is ragged, so each full shard is read as a whole shard
    of 1,000 inner chunks, which is decoded whole by zarrs, as before #193.
    It grows peak RSS about as much as a read of the first 10,000 alone,
    ten whole shards, which zarrs decodes whole on any build. Decoded inner
    chunk by inner chunk, each a task and a part of its own, the read grew
    peak RSS by about 8 to 9.5 MiB against about 2 MiB and took about 12 ms
    instead of 2 (#208; `RAYON_NUM_THREADS=4`, 12-CPU laptop, release
    builds, three runs each). A debug build grows more on both reads, so
    the bound is relative: 4 MiB above the read of whole shards.
    """
    source, _ = write_store(kind, tmp_path, _write_tiny)

    def growth(elements: int) -> float:
        """Peak-RSS growth of reading the first ``elements``, each read in
        its own fresh child (`peak_read_growth`)."""
        growth_mb, result_mb = peak_read_growth(
            source, "tiny", {"t": slice(0, elements)}, mask_and_scale=False
        )
        assert result_mb == pytest.approx(elements * 8 / 2**20), elements
        return growth_mb

    whole_shards, ragged = growth(10_000), growth(10_001)
    assert ragged < whole_shards + 4, (
        f"reading 10,001 one-element inner chunks grew peak RSS by {ragged:.1f} MiB, "
        f"the first 10,000 by {whole_shards:.1f} MiB"
    )


@pytest.mark.parametrize(
    ("inner", "error"), [((2, 2), "out-of-bounds bytes"), ((2, 1024), "invalid byte range")]
)
def test_a_shard_index_past_u64_fails_a_read_of_several_shards(
    tmp_path: Path, inner: tuple, error: str
) -> None:
    """A shard whose index gives an inner chunk an offset whose sum with its
    length wraps `u64` fails a read of several shards that is not a set of
    whole shards with a ValueError, for small inner chunks (decoded whole by
    zarrs, which would panic on it, so the index is checked first, with
    zarrs's message) and large ones (decoded by inner chunk) (#208). Before
    #208 both cases raised a PanicException, as zarrs decoded either shard
    whole. Every other read that decodes a shard whole is pinned in
    ``tests/test_corrupt_shard_index.py`` (#210)."""
    import struct

    from zarr.codecs import ShardingCodec

    path = tmp_path / "corrupt.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    arr = root.create_array(
        "v",
        shape=(16, inner[1] * 2),
        chunks=(8, inner[1] * 2),
        serializer=ShardingCodec(
            chunk_shape=inner, codecs=[BytesCodec()], index_codecs=[BytesCodec()]
        ),
        compressors=None,
        dtype="int32",
        fill_value=-1,
        dimension_names=("r", "c"),
    )
    arr[...] = np.arange(16 * inner[1] * 2, dtype="int32").reshape(16, -1)
    shard = path / "v" / "c" / "0" / "0"
    data = bytearray(shard.read_bytes())
    # The first index entry (at the end: 4 x 2 inner chunks of two u64).
    at = len(data) - 8 * 16
    data[at : at + 8] = struct.pack("<Q", 2**64 - 2)
    shard.write_bytes(bytes(data))
    ds = _open(str(path), "rustytree")
    with pytest.raises(ValueError, match=error):
        ds["v"].isel(r=slice(0, 9)).values
