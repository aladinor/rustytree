"""Numcodecs-namespace codec decoding (`numcodecs.zlib` + `numcodecs.shuffle`,
and `numcodecs.fixedscaleoffset`).

zarr-python can write Zarr v3 arrays whose codec pipeline uses the
non-standard `numcodecs.*` namespace (it warns they "may not be supported by
other zarr implementations"). The public ``earthmover-public/goes-16`` arraylake
dataset does exactly this: ``bytes -> numcodecs.shuffle -> numcodecs.zlib``.
icechunk reads such data by delegating chunk decode to zarr-python's numcodecs
shim; rustytree decodes via the Rust ``zarrs`` crate, whose ``zlib`` codec is
documented byte-compatible with zarr-python's.

These tests pin that compatibility with a local store (no network), so the
``zlib`` cargo feature can't silently regress. ``numcodecs.shuffle`` is always
compiled by ``zarrs``; ``numcodecs.zlib`` requires the feature enabled in
``Cargo.toml``.
"""

from __future__ import annotations

import platform
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import assert_same_array
from zarr.codecs import BytesCodec, ShardingCodec

from rustytree._rustytree import open_datatree

# Skip cleanly if this zarr-python build lacks the numcodecs.zarr3 shim used to
# *write* the fixture (the Rust decode side is what we're really testing).
_numcodecs = pytest.importorskip("zarr.codecs.numcodecs")


@pytest.fixture
def numcodecs_zlib_store(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """Vanilla v3 store mirroring the GOES-16 codec pipeline.

    One ``int16`` array compressed with ``numcodecs.shuffle`` (elementsize 2)
    then ``numcodecs.zlib`` (level 1), spanning multiple chunks so decode runs
    on more than one block. Returns the store path and the written values.
    """
    path = tmp_path / "numcodecs.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)

    values = np.arange(-20, 20, dtype="int16").reshape(8, 5)
    field = root.create_array(
        "field",
        shape=values.shape,
        dtype="int16",
        chunks=(2, 5),
        compressors=[
            _numcodecs.Shuffle(elementsize=2),
            _numcodecs.Zlib(level=1),
        ],
        dimension_names=("y", "x"),
    )
    field[:] = values
    return path, values


def test_walk_constructs_numcodecs_zlib_array(
    numcodecs_zlib_store: tuple[Path, np.ndarray],
) -> None:
    """The walk must construct the array (codec chain resolves) — this is the
    step that raised "codec numcodecs.zlib is not supported" before the fix."""
    path, _ = numcodecs_zlib_store
    tree = open_datatree(str(path))
    names = {var["name"] for var in tree["/"]["vars"]}
    assert "field" in names


def test_numcodecs_zlib_decodes_to_written_values(
    numcodecs_zlib_store: tuple[Path, np.ndarray],
) -> None:
    """Full decode round-trip: rustytree must reproduce the written values
    bit-for-bit through the shuffle + zlib pipeline."""
    path, values = numcodecs_zlib_store
    # mask_and_scale=False: compare the raw decoded integers directly.
    dt = xr.open_datatree(str(path), engine="rustytree", mask_and_scale=False, decode_times=False)
    decoded = dt["field"].values
    np.testing.assert_array_equal(decoded, values)


@pytest.mark.parametrize("shards", [None, (40,)], ids=["chunked", "sharded"])
@pytest.mark.parametrize(
    ("dtype", "astype", "offset", "scale"),
    [
        # 273.15 is not a 32-bit float: zarrs before 0.23.15 rounded it.
        ("<f8", "<i2", 273.15, 100),
        ("<f4", "<i2", 273.15, 100),
        # A one-byte type, spelled as NumPy does, failed to open.
        ("<f4", "|u1", 270, 10),
    ],
)
def test_fixedscaleoffset_reads_as_with_the_zarr_engine(
    tmp_path: Path, dtype: str, astype: str, offset: float, scale: float, shards: tuple | None
) -> None:
    """The filter computes in the precision numcodecs does, bit for bit."""
    path = str(tmp_path / "scaled.zarr")
    values = np.round(280 + np.random.default_rng(0).normal(size=80), 2).astype(dtype)
    zarr.create_group(store=path, zarr_format=3).create_array(
        "v",
        shape=values.shape,
        chunks=(20,),
        shards=shards,
        dtype=dtype,
        filters=[
            _numcodecs.FixedScaleOffset(offset=offset, scale=scale, dtype=dtype, astype=astype)
        ],
        dimension_names=("x",),
    )[:] = values
    actual = xr.open_dataset(path, engine="rustytree")["v"].values
    expected = xr.open_dataset(path, engine="zarr", consolidated=False)["v"].values
    assert_same_array(actual, expected, astype)


#: For tests that convert a float to an integer type that cannot hold it.
_x86_64_casts = pytest.mark.skipif(
    platform.machine().lower() not in ("x86_64", "amd64"),
    reason="C leaves these conversions undefined: NumPy's depend on the machine",
)
_INTEGERS = ["|i1", "<i2", "<i4", "<i8", "|u1", "<u2", "<u4", "<u8"]
#: Where the filter comes: alone, in every inner chunk, before the shards.
_LAYOUTS = {
    # The byte order is that of the stored type: zarr-python leaves it out for
    # an array of a one-byte dtype.
    "chunked": {"chunks": (20,), "serializer": BytesCodec()},
    "in_shards": {"chunks": (20,), "shards": (40,), "serializer": BytesCodec()},
    "before_shards": {
        "chunks": (40,),
        "serializer": ShardingCodec(chunk_shape=(20,), codecs=[BytesCodec()]),
    },
}
_READS = {
    "whole": slice(None),
    "part": slice(3, 37),
    "one_inner_chunk": slice(20, 40),
    "stepped": slice(1, None, 7),
    "points": [1, 25, 26, 79],
}


def _filtered(
    path: Path,
    values: np.ndarray,
    written: slice = slice(None),
    *,
    offset: float,
    scale: float,
    astype: str | None,
    layout: str,
    fill_value: float = 0,
    **config: str | None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """``values`` stored with a ``fixedscaleoffset`` filter, ``written`` only,
    as rustytree and as ``engine="zarr"`` open it, not masked. Without an
    ``astype`` the filter keeps the dtype. ``config`` may give another ``dtype``
    than the type string, or None to leave it to zarr-python."""
    config = {"offset": offset, "scale": scale, "dtype": values.dtype.str} | config
    if astype is not None:
        config["astype"] = astype
    array = zarr.create_group(store=str(path), zarr_format=3).create_array(
        "v",
        shape=values.shape,
        dtype=values.dtype,
        filters=[_numcodecs.FixedScaleOffset(**config)],
        fill_value=fill_value,
        dimension_names=("x",),
        compressors=None,
        **_LAYOUTS[layout],
    )
    array[written] = values[written]
    return _open_both(path)


def _open_both(path: Path) -> tuple[xr.DataArray, xr.DataArray]:
    return (
        xr.open_dataset(path, engine="rustytree", mask_and_scale=False)["v"],
        xr.open_dataset(path, engine="zarr", consolidated=False, mask_and_scale=False)["v"],
    )


def _assert_equal_reads(actual: xr.DataArray, expected: xr.DataArray) -> None:
    for name, sel in _READS.items():
        assert_same_array(actual[sel].values, expected[sel].values, name)


def _integers(dtype: str) -> np.ndarray:
    """80 values that every filter below keeps in the range of ``dtype``."""
    info = np.iinfo(dtype)
    low, high = max(info.min // 2, -1200), min(info.max // 2, 1200)
    return np.random.default_rng(0).integers(low, high, 80).astype(dtype)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize(
    ("offset", "scale", "astype"),
    [(0, 0.4, "<i4"), (0.5, 0.3, "<i4"), (-2.25, 1, "<i4"), (0, 1.7, "<i4"), (0.5, 0.3, None)],
    ids=["halves", "fractions", "quarters", "finer", "no_astype"],
)
@pytest.mark.parametrize("dtype", _INTEGERS)
def test_fixedscaleoffset_truncates_integers_as_the_zarr_engine(
    tmp_path: Path, dtype: str, offset: float, scale: float, astype: str | None, layout: str
) -> None:
    """The decoded value is truncated, as numcodecs does: zarrs 0.23.15 rounds
    it, one off. ``halves`` decodes to x.5 for an odd stored value."""
    values = _integers(dtype)
    actual, expected = _filtered(
        tmp_path / "s.zarr",
        values,
        slice(70),
        offset=offset,
        scale=scale,
        astype=astype,
        layout=layout,
        fill_value=7,
    )
    _assert_equal_reads(actual, expected)
    # The filter has fractions to truncate, or this tests nothing.
    stored = np.around((values[:70] - offset) * scale)
    decoded = stored / scale + offset
    assert (np.trunc(decoded) != np.rint(decoded)).any()


@pytest.mark.parametrize("astype", ["|i1", "|u1", "<u2", "<u4", "<i8", "<u8", "<f4", "<f8", ">i2"])
def test_fixedscaleoffset_reads_every_stored_type(tmp_path: Path, astype: str) -> None:
    values = np.arange(20, 100, dtype="<i4")
    actual, expected = _filtered(
        tmp_path / "s.zarr", values, offset=0.5, scale=0.3, astype=astype, layout="chunked"
    )
    _assert_equal_reads(actual, expected)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("astype", ["int16", "<i2", "float32", None])
@pytest.mark.parametrize("left_out", [False, True], ids=["type_string", "left_out"])
@pytest.mark.parametrize("dtype", ["<f4", "<f8", "<i4"])
def test_fixedscaleoffset_dtype_names(
    tmp_path: Path, dtype: str, left_out: bool, astype: str | None, layout: str
) -> None:
    """A filter without ``dtype``, for which zarr-python writes the name
    (``float32``), and an ``astype`` given by name (#302). As in
    ``test_fixedscaleoffset_fill_values``, one inner chunk is left out."""
    values = np.full(80, 1050, dtype=dtype)
    values[20:50] = np.arange(1030, 1060)
    config = {"dtype": None} if left_out else {}
    actual, expected = _filtered(
        tmp_path / "s.zarr",
        values,
        slice(45),
        offset=1000,
        scale=0.1,
        astype=astype,
        layout=layout,
        fill_value=5,
        **config,
    )
    written = f'"dtype": "{np.dtype(dtype).name if left_out else dtype}"'
    assert written in (tmp_path / "s.zarr/v/zarr.json").read_text()
    _assert_equal_reads(actual, expected)
    if layout == "before_shards":
        one_inner_chunk = 20 * np.dtype(astype or dtype).itemsize + 2 * 16 + 4
        assert (tmp_path / "s.zarr/v/c/0").stat().st_size == one_inner_chunk


# fmt: off
_SPELLINGS = [
    "int8", "byte", "b", "i1", "=i1", "<i1", ">i1", "int16", "short", "h", "i2", "=i2", "|i2",
    "int32", "intc", "i", "i4", "=i4", "int64", "int", "int_", "intp", "longlong", "q", "p", "n", "=i8",
    "uint8", "ubyte", "B", "u1", "=u1", "<u1", ">u1", "uint16", "ushort", "H", "=u2",
    "uint32", "uintc", "I", "=u4", "uint64", "uint", "uintp", "ulonglong", "Q", "P", "N", "=u8",
    "float32", "single", "f", "f4", "=f4", "|f4", "float64", "double", "float", "d", "=f8",
]
# fmt: on


@pytest.mark.parametrize("spelling", _SPELLINGS)
def test_fixedscaleoffset_reads_every_spelling(tmp_path: Path, spelling: str) -> None:
    """As ``dtype`` and as ``astype``: zarr-python writes what it is given."""
    values = np.arange(20, 100).astype(spelling)
    actual, expected = _filtered(
        tmp_path / "s.zarr",
        values,
        offset=0.5,
        scale=0.3,
        astype=spelling,
        layout="chunked",
        dtype=spelling,
    )
    assert f'"dtype": "{spelling}"' in (tmp_path / "s.zarr/v/zarr.json").read_text()
    _assert_equal_reads(actual, expected)


@pytest.mark.parametrize("astype", ["float16", "<f2", "bool", "|b1", "complex64", "complex128"])
def test_fixedscaleoffset_refuses_a_read_of_other_types(tmp_path: Path, astype: str) -> None:
    """zarrs has no such filter for them. The group still opens."""
    values = np.arange(80, dtype="<f4")
    actual, _ = _filtered(
        tmp_path / "s.zarr", values, offset=0, scale=1, astype=astype, layout="chunked"
    )
    with pytest.raises(ValueError, match="does not support the FixedScaleOffset codec"):
        _ = actual.values


@pytest.mark.parametrize("astype", ["long", ">h", "datetime64[ns]"])
def test_fixedscaleoffset_refuses_to_open_other_spellings(tmp_path: Path, astype: str) -> None:
    values = np.arange(80, dtype="<f4")
    with pytest.raises(RuntimeError, match="open array /v: fixedscaleoffset cannot interpret"):
        _filtered(tmp_path / "s.zarr", values, offset=0, scale=1, astype=astype, layout="chunked")


@pytest.mark.parametrize("stored", ["<f4", "<f8"])
@pytest.mark.parametrize("dtype", ["<i4", "<u4"])
def test_fixedscaleoffset_reads_large_integers(tmp_path: Path, dtype: str, stored: str) -> None:
    """Up to the highest values of the dtype. numcodecs computes ``float32``
    stored values in ``float32``, which shows in the integers this large."""
    values = np.linspace(2_000_000, np.iinfo(dtype).max * 0.9, 80).astype(dtype)
    actual, expected = _filtered(
        tmp_path / "s.zarr", values, offset=0.5, scale=0.3, astype=stored, layout="chunked"
    )
    _assert_equal_reads(actual, expected)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("fill_value", [0, 5, -9])
@pytest.mark.parametrize("astype", ["<i2", "|u1", "<f4"])
def test_fixedscaleoffset_fill_values(
    tmp_path: Path, astype: str, fill_value: int, layout: str
) -> None:
    """A chunk never written, one written in part, and one whose encoded
    values equal the fill value: with the filter before the shards zarr-python
    does not store that one, and decodes it from the untransformed fill
    value. ``1000 + 10 * fill_value`` is stored as ``fill_value``."""
    values = np.full(80, 1000 + 10 * fill_value, dtype="<i4")
    values[20:50] = np.arange(1030, 1060)
    actual, expected = _filtered(
        tmp_path / "s.zarr",
        values,
        slice(45),
        offset=1000,
        scale=0.1,
        astype=astype,
        layout=layout,
        fill_value=fill_value,
    )
    _assert_equal_reads(actual, expected)


@pytest.mark.parametrize(
    ("fill_value", "left_out"),
    [(0.0, "iuf"), (5.0, "iuf"), (-9.0, "if"), (2.5, ""), (np.nan, "f")],
)
@pytest.mark.parametrize("astype", ["<i2", "|u1", "<i8", "<f4", "<f8", None])
@pytest.mark.parametrize("dtype", ["<f4", "<f8"])
def test_fixedscaleoffset_before_shards_fill_values_of_floats(
    tmp_path: Path, dtype: str, astype: str | None, fill_value: float, left_out: str
) -> None:
    """As ``test_fixedscaleoffset_fill_values``, for a float dtype (#284). An
    inner chunk of the fill value is left out where the stored type, of a kind
    in ``left_out``, holds it: the filter stores whole numbers."""
    values = np.full(80, 1000 + 10 * fill_value, dtype=dtype)
    values[20:50] = np.arange(1030, 1060)
    with np.errstate(invalid="ignore"):  # a NaN stored as an integer
        actual, expected = _filtered(
            tmp_path / "s.zarr",
            values,
            slice(45),
            offset=1000,
            scale=0.1,
            astype=astype,
            layout="before_shards",
            fill_value=fill_value,
        )
    _assert_equal_reads(actual, expected)
    stored = np.dtype(astype or dtype)
    chunks = 1 if stored.kind in left_out else 2
    index = 2 * 16 + 4
    assert (tmp_path / "s.zarr/v/c/0").stat().st_size == chunks * 20 * stored.itemsize + index


def _stored(
    path: Path,
    stored: np.ndarray,
    dtype: str,
    *,
    offset: float,
    scale: float,
    fill_value: float = 0,
    left_out: float = 0,
    layout: str = "before_shards",
) -> tuple[xr.DataArray, xr.DataArray]:
    """An array of ``dtype`` whose filter has encoded to ``stored``, whatever
    ``encode`` would give. An (inner) chunk of only ``left_out`` is not
    stored."""
    config = {"offset": offset, "scale": scale, "dtype": dtype, "astype": stored.dtype.str}
    options: dict = {"shape": stored.shape, "dimension_names": ("x",), "compressors": None}
    options |= _LAYOUTS[layout]
    root = zarr.create_group(store=str(path), zarr_format=3)
    root.create_array("raw", dtype=stored.dtype, fill_value=left_out, **options)[:] = stored
    root.create_array(
        "v",
        dtype=dtype,
        fill_value=fill_value,
        filters=[_numcodecs.FixedScaleOffset(**config)],
        **options,
    )
    (path / "raw/c").rename(path / "v/c")
    return _open_both(path)


@pytest.mark.parametrize("fill_value", [2.5, -3.75, 16_777_217.0])
@pytest.mark.parametrize("astype", ["<i4", "<i8", "<f4", "<f8"])
@pytest.mark.parametrize("dtype", ["<f4", "<f8"])
def test_fixedscaleoffset_converts_the_fill_value_of_floats(
    tmp_path: Path, dtype: str, astype: str, fill_value: float
) -> None:
    """A fill value that the stored type cannot hold is converted to it:
    truncated, or rounded to a ``float32``. zarr-python leaves no such inner
    chunk out, but another writer may."""
    stored = np.arange(80).astype(astype)
    stored[20:40] = -1
    actual, expected = _stored(
        tmp_path / "s.zarr",
        stored,
        dtype,
        offset=0.5,
        scale=0.3,
        fill_value=fill_value,
        left_out=-1,
    )
    _assert_equal_reads(actual, expected)
    filled = np.asarray(fill_value, dtype).astype(astype).item() / 0.3 + 0.5
    np.testing.assert_allclose(expected[20:40].values, filled, rtol=1e-6)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#301: the fill value is converted to the stored type of each filter in turn",
)
@pytest.mark.parametrize("dtype", ["<f4", "<f8", "<i4"])
def test_fixedscaleoffset_chain_before_shards_fill_value(tmp_path: Path, dtype: str) -> None:
    """Two filters before the shards, where the stored type of the first
    cannot hold the fill value: 300 is 44 as ``uint8``."""
    path = tmp_path / "s.zarr"
    values = np.full(40, 120, dtype=dtype)
    values[20:] = np.arange(1, 21)
    zarr.create_group(store=str(path), zarr_format=3).create_array(
        "v",
        shape=values.shape,
        dtype=dtype,
        filters=[
            _numcodecs.FixedScaleOffset(offset=0, scale=1, dtype=dtype, astype="|u1"),
            _numcodecs.FixedScaleOffset(offset=0, scale=2.5, dtype="|u1", astype="<i2"),
        ],
        fill_value=300,
        dimension_names=("x",),
        compressors=None,
        **_LAYOUTS["before_shards"],
    )[:] = values
    actual, expected = _open_both(path)
    one_inner_chunk = 20 * 2 + 2 * 16 + 4
    if (path / "v/c/0").stat().st_size != one_inner_chunk or (expected[:20] != 120).any():
        raise RuntimeError("not the store of #301")  # so that it cannot pass as the xfail
    _assert_equal_reads(actual, expected)


@pytest.mark.parametrize(("offset", "scale"), [(0, 1), (273.15, 0.3), (-0.0, -1e-30), (0, 1e30)])
@pytest.mark.parametrize("astype", [*_INTEGERS, "<f4", "<f8"])
@pytest.mark.parametrize("dtype", ["<f4", "<f8"])
def test_fixedscaleoffset_reads_any_stored_value_of_floats(
    tmp_path: Path, dtype: str, astype: str, offset: float, scale: float
) -> None:
    """Random bits, so numbers of every size and NaNs with a payload, and the
    values at the ends of the stored type."""
    kind = np.dtype(astype)
    stored = np.frombuffer(np.random.default_rng(0).bytes(80 * kind.itemsize), astype).copy()
    if kind.kind == "f":
        info = np.finfo(astype)
        ends = [0.0, -0.0, np.nan, -np.nan, np.inf, -np.inf, info.max, info.min, info.tiny, -1e-45]
    else:
        ends = [np.iinfo(astype).min, np.iinfo(astype).max, 0]
    stored[: len(ends)] = ends
    actual, expected = _stored(tmp_path / "s.zarr", stored, dtype, offset=offset, scale=scale)
    with np.errstate(all="ignore"):
        _assert_equal_reads(actual, expected)


@_x86_64_casts
@pytest.mark.parametrize("stored", ["<f8", "<f4"])
@pytest.mark.parametrize("dtype", _INTEGERS)
def test_fixedscaleoffset_out_of_range_integers(tmp_path: Path, dtype: str, stored: str) -> None:
    """A decoded value the dtype cannot hold is converted as NumPy converts it
    on x86-64. Written as the stored floats: ``encode`` would not make them."""
    # fmt: off
    values = [-1.5, -0.5, 255.9, 256, -129.7, 300.6, 65536, -32769, 70000.9, 2.0**31, -(2.0**31)]
    # fmt: on
    if dtype != "<u4":  # past 2**32 NumPy's own result depends on the array's length
        values += [-(2.0**31) - 1, 2.0**32 + 5, -(2.0**32) - 5, 2.0**40 + 7, 2.0**63, -(2.0**63)]
        values += [2.0**63 + 4096, 2.0**64, 1e20, -1e20, np.nan, np.inf, -np.inf]
    floats = np.resize(np.array(values, dtype=stored), 80)
    actual, expected = _stored(
        tmp_path / "s.zarr", floats, dtype, offset=0, scale=1, layout="chunked"
    )
    _assert_equal_reads(actual, expected)
    assert expected.values.any()


@_x86_64_casts
def test_fixedscaleoffset_unsigned_below_the_offset(tmp_path: Path) -> None:
    """Stored in an unsigned type, a value below the offset wraps around, and
    back when it is read."""
    values = np.arange(80, dtype="|u1")
    actual, expected = _filtered(
        tmp_path / "s.zarr", values, offset=40, scale=1, astype="|u1", layout="chunked"
    )
    _assert_equal_reads(actual, expected)
    assert_same_array(expected.values, values, "zarr reads what was written")
