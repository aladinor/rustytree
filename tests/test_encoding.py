"""The codec keys of ``Variable.encoding`` (#128).

A rustytree open reports, for every variable, the ``compressors``,
``filters``, ``serializer``, ``shards`` and ``fill_value`` that
``engine="zarr"`` reports, as zarr-python's own objects, and for a sharded
array the inner chunk shape as ``chunks``; so ``to_zarr`` writes the source's
codecs. ``engine="zarr"`` in the same environment is the reference, so these
tests hold whichever xarray and zarr-python versions are installed. Local
stores only.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from zarr.codecs import BloscCodec, BytesCodec, GzipCodec, TransposeCodec, ZstdCodec

from conftest import DecodeCalls, same_value

from rustytree import backend
from rustytree._rustytree import open_datatree as rust_open

#: The keys this change adds; `chunks` changes for a sharded array.
CODEC_KEYS = ("compressors", "filters", "serializer", "shards", "fill_value")

N = 40


def _array(
    group: zarr.Group, name: str, data: np.ndarray, dims: list[str], **kwargs: Any
) -> zarr.Array:
    array = group.create_array(
        name, shape=data.shape, dtype=data.dtype, dimension_names=dims, **kwargs
    )
    array[...] = data
    return array


def _write_matrix(root: zarr.Group) -> None:
    """One array per codec setup of the #128 study: compressors, filters,
    serializers, sharding, fill values and CF-encoded variables."""
    two_d = np.arange(N * 6, dtype="f4").reshape(N, 6)
    _array(root, "x", np.arange(N, dtype="i8"), ["x"], chunks=(10,))
    _array(root, "nocomp", np.arange(N, dtype="f4"), ["x"], chunks=(10,), compressors=None)
    _array(
        root,
        "zstd",
        np.arange(N, dtype="f8"),
        ["x"],
        chunks=(10,),
        compressors=ZstdCodec(level=3, checksum=True),
    )
    _array(
        root, "gzip", np.arange(N, dtype="i4"), ["x"], chunks=(10,), compressors=GzipCodec(level=5)
    )
    _array(
        root,
        "blosc",
        np.arange(N, dtype="i2"),
        ["x"],
        chunks=(10,),
        compressors=BloscCodec(cname="lz4", clevel=7, shuffle="bitshuffle"),
    )
    _array(
        root,
        "blosc_default",
        np.arange(N, dtype="f4"),
        ["x"],
        chunks=(10,),
        compressors=BloscCodec(),
    )
    _array(
        root,
        "two_compressors",
        np.arange(N, dtype="f4"),
        ["x"],
        chunks=(10,),
        compressors=[GzipCodec(level=1), ZstdCodec(level=1)],
    )
    from zarr.codecs.numcodecs import Shuffle, Zlib

    _array(
        root,
        "numcodecs_zlib",
        np.arange(N, dtype="f8"),
        ["x"],
        chunks=(10,),
        compressors=[Shuffle(elementsize=8), Zlib(level=4)],
    )
    _array(
        root,
        "transposed",
        two_d,
        ["x", "y"],
        chunks=(10, 3),
        filters=[TransposeCodec(order=(1, 0))],
    )
    _array(root, "sharded", two_d, ["x", "y"], chunks=(5, 3), shards=(20, 6))
    _array(
        root,
        "sharded_zstd",
        two_d,
        ["x", "y"],
        chunks=(5, 3),
        shards=(20, 6),
        compressors=ZstdCodec(level=2),
    )
    _array(
        root,
        "big_endian",
        np.arange(N, dtype=">f8"),
        ["x"],
        chunks=(10,),
        serializer=BytesCodec(endian="big"),
    )
    _array(root, "uint8", np.arange(N, dtype="u1"), ["x"], chunks=(10,))
    _array(root, "boolean", np.arange(N) % 2 == 0, ["x"], chunks=(10,))
    _array(root, "fill_nan", np.arange(N, dtype="f8"), ["x"], chunks=(10,), fill_value=np.nan)
    _array(root, "fill_minus_9", np.arange(N, dtype="i4"), ["x"], chunks=(10,), fill_value=-9)
    _array(root, "fill_none", np.arange(N, dtype="f8"), ["x"], chunks=(10,), fill_value=None)
    strings = np.array([f"s{i}" for i in range(N)], dtype=np.dtypes.StringDType())
    _array(root, "vlen_string", strings, ["x"], chunks=(10,))
    scaled = _array(root, "cf_scaled", np.arange(N, dtype="i2"), ["x"], chunks=(10,), fill_value=-1)
    scaled.attrs.update({"scale_factor": 0.5, "add_offset": 1.0, "_FillValue": -1})
    time = _array(root, "time", np.arange(N, dtype="i8"), ["x"], chunks=(10,))
    time.attrs.update({"units": "seconds since 2000-01-01", "calendar": "standard"})
    _array(root, "scalar", np.array(3.5), [], compressors=ZstdCodec(level=1))
    child = root.create_group("child")
    _array(
        child,
        "c",
        np.ones(N, dtype="f4"),
        ["x"],
        chunks=(8,),
        compressors=BloscCodec(cname="zstd", clevel=2),
    )


@pytest.fixture(scope="module")
def matrix_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The matrix as a plain local Zarr v3 store."""
    path = tmp_path_factory.mktemp("encoding") / "matrix.zarr"
    _write_matrix(zarr.create_group(store=str(path), zarr_format=3))
    return path


@pytest.fixture(scope="module")
def matrix_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The matrix in a local icechunk repository."""
    path = tmp_path_factory.mktemp("encoding") / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    _write_matrix(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("matrix")
    return path


def _source(kind: str, store: Path, repo: Path) -> Any:
    """What both engines open: the store path, or an icechunk session store."""
    if kind == "zarr":
        return str(store)
    storage = icechunk.local_filesystem_storage(str(repo))
    return icechunk.Repository.open(storage).readonly_session("main").store


def _own_variables(tree: xr.DataTree) -> dict[str, xr.Variable]:
    """Every variable of every node, not inherited, keyed by its path."""
    return {
        f"{node.path.rstrip('/')}/{name}": var
        for node in tree.subtree
        for name, var in node.to_dataset(inherit=False).variables.items()
    }


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy_indexes"])
@pytest.mark.parametrize("kind", ["zarr", "icechunk"])
def test_encoding_equals_engine_zarr(
    matrix_store: Path, matrix_repo: Path, kind: str, lazy_indexes: bool
) -> None:
    source = _source(kind, matrix_store, matrix_repo)
    expected = _own_variables(xr.open_datatree(source, engine="zarr", consolidated=False))
    got = _own_variables(xr.open_datatree(source, engine="rustytree", lazy_indexes=lazy_indexes))
    assert got.keys() == expected.keys()
    assert len(got) == 22
    differences = []
    for path, var in got.items():
        reference = expected[path].encoding
        for key in sorted(set(reference) | set(var.encoding)):
            if key not in var.encoding or key not in reference:
                differences.append(
                    f"{path}: {key} only in {'zarr' if key in reference else 'rustytree'}"
                )
            elif not same_value(var.encoding[key], reference[key]):
                differences.append(f"{path}: {key} {var.encoding[key]!r} != {reference[key]!r}")
    assert differences == []
    for path, var in got.items():
        assert set(CODEC_KEYS) <= set(var.encoding), path


def _codec_documents(store: Any) -> dict[str, tuple[Any, ...]]:
    """Each array's codecs, fill value and chunk grid as zarr-python reads them."""
    out = {}
    root = zarr.open_group(store, mode="r", zarr_format=3)

    def visit(group: zarr.Group, prefix: str) -> None:
        for name, member in group.members():
            if isinstance(member, zarr.Array):
                document = member.metadata.to_dict()
                out[prefix + name] = (
                    document["codecs"],
                    document["fill_value"],
                    document["chunk_grid"],
                )
            else:
                visit(member, f"{prefix}{name}/")

    visit(root, "")
    return out


@pytest.mark.parametrize("kind", ["zarr", "icechunk"])
def test_to_zarr_keeps_the_codecs(
    matrix_store: Path, matrix_repo: Path, tmp_path: Path, kind: str
) -> None:
    source = _source(kind, matrix_store, matrix_repo)
    out = tmp_path / "copy.zarr"
    xr.open_datatree(source, engine="rustytree").to_zarr(
        str(out), zarr_format=3, consolidated=False
    )
    expected = _codec_documents(source)
    written = _codec_documents(str(out))
    assert written.keys() == expected.keys()
    assert {k: v for k, v in written.items() if v != expected[k]} == {}


def test_sharded_dask_chunks_are_unchanged(matrix_store: Path) -> None:
    """`chunks` of a sharded array is now the inner chunk shape, as with
    `engine="zarr"`; `preferred_chunks`, and so the dask chunks of a
    `chunks={}` open, stay the shard shape they were before."""
    pytest.importorskip("dask")
    ds = xr.open_dataset(str(matrix_store), engine="rustytree", chunks={})
    sharded = ds["sharded"]
    assert sharded.encoding["chunks"] == (5, 3)
    assert sharded.encoding["shards"] == (20, 6)
    assert sharded.encoding["preferred_chunks"] == {"x": 20, "y": 6}
    assert sharded.chunks == ((20, 20), (6,))
    assert ds["zstd"].chunks == ((10, 10, 10, 10),)


def test_ordinary_codecs_are_described(matrix_store: Path) -> None:
    """zarr-python describes every codec setup of the matrix. If this fails,
    a zarr-python change broke `_zarr_codec_encoding`, and opens would
    silently leave the codec keys out."""
    tree = rust_open(str(matrix_store))
    for path, node in tree.items():
        for var in node["vars"]:
            described = backend._zarr_codec_encoding(var["handle"].codec_metadata)
            assert described is not None, f"zarr-python could not describe {path}/{var['name']}"


def test_each_codec_setup_is_parsed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Arrays that differ only in shape, chunks, attributes or dimension
    names share one parse; a different codec setup gets its own."""
    root = zarr.create_group(store=str(tmp_path / "s.zarr"), zarr_format=3)
    for i in range(4):
        group = root.create_group(f"g{i}")
        n = 10 + i
        group.create_array(
            "a",
            shape=(n,),
            dtype="f4",
            chunks=(n,),
            dimension_names=[f"d{i}"],
            compressors=ZstdCodec(level=1),
        ).attrs["i"] = i
        group.create_array("b", shape=(n, 2), dtype="i2", chunks=(1, 2), compressors=BloscCodec())
    calls: list[str] = []
    original = backend._zarr_codec_encoding

    def counting(codec_metadata: str) -> dict[str, Any] | None:
        calls.append(codec_metadata)
        return original(codec_metadata)

    monkeypatch.setattr(backend, "_CODEC_ENCODING_CACHE", {})
    monkeypatch.setattr(backend, "_zarr_codec_encoding", counting)
    tree = xr.open_datatree(str(tmp_path / "s.zarr"), engine="rustytree")
    assert len(calls) == 2
    assert tree["g3/a"].encoding["compressors"] == (ZstdCodec(level=1),)
    xr.open_datatree(str(tmp_path / "s.zarr"), engine="rustytree")
    assert len(calls) == 2


#: A chunk grid of each kind for a ``(10, 4)`` array, and the chunk sizes
#: ``encoding`` reports for it. `regular` is first: the arrays are written on
#: it and their ``zarr.json`` is then given the grid.
GRIDS = {
    "regular": ("regular", {"chunk_shape": [5, 4]}, (5, 4)),
    "edges": (
        "rectilinear",
        {"kind": "inline", "chunk_shapes": [[4, 3, 1, 1, 1], [4]]},
        ((4, 3, 1, 1, 1), 4),
    ),
    "runs": (
        "rectilinear",
        {"kind": "inline", "chunk_shapes": [[1, 5, 4], [[2, 2]]]},
        ((1, 5, 4), 2),
    ),
    "one_size": ("rectilinear", {"kind": "inline", "chunk_shapes": [3, 4]}, (3, 4)),
    "rectangular": ("rectangular", {"chunk_shape": [[4, 6], 4]}, ((4, 6), 4)),
    "regular_bounded": ("zarrs.regular_bounded", {"chunk_shape": [4, 4]}, (4, 4)),
}


def test_arrays_on_any_chunk_grid_share_one_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arrays that differ only in their chunk grid share one entry of the
    codec cache and one CF decode plan (#217), and each still reports its own
    chunks and shards: the grid is no part of what the open reuses between
    them. A sharded array on a ``regular`` grid has an entry of its own, which
    holds its ``shards``."""
    path = tmp_path / "s.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    for name, (grid, configuration, _) in GRIDS.items():
        group = root.create_group(name)
        # CF-encoded, so the open decodes the `regular` group (whose sharded
        # array keeps its shard shape in the signature) and the first group on
        # another grid, and replays that one's decode for the other grids.
        kwargs = {
            "shape": (10, 4),
            "dtype": "i2",
            "dimension_names": ["t", "x"],
            "attributes": {"scale_factor": 0.5},
        }
        group.create_array("plain", chunks=(5, 4), **kwargs)
        group.create_array("sharded", chunks=(1, 2), shards=(5, 4), **kwargs)
        for array in ("plain", "sharded"):
            document_path = path / name / array / "zarr.json"
            document = json.loads(document_path.read_text())
            document["chunk_grid"] = {"name": grid, "configuration": configuration}
            document_path.write_text(json.dumps(document))
    monkeypatch.setattr(backend, "_CODEC_ENCODING_CACHE", {})
    decodes = DecodeCalls(monkeypatch)
    tree = xr.open_datatree(str(path), engine="rustytree")
    # The root, the `regular` group, and one for the five other grids.
    assert decodes.count == 3
    # The unsharded arrays, the sharded ones, and the sharded `regular` one.
    assert len(backend._CODEC_ENCODING_CACHE) == 3
    for name, (_, _, sizes) in GRIDS.items():
        preferred = dict(zip(("t", "x"), sizes))
        plain = tree[name]["plain"].encoding
        assert (plain["chunks"], plain["shards"]) == (sizes, None), name
        assert plain["preferred_chunks"] == preferred, name
        sharded = tree[name]["sharded"].encoding
        assert (sharded["chunks"], sharded["shards"]) == ((1, 2), sizes), name
        assert sharded["preferred_chunks"] == preferred, name
        assert sharded["compressors"] == plain["compressors"] == (ZstdCodec(),), name


def test_codec_encoding_cache_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "_CODEC_ENCODING_CACHE", {})
    monkeypatch.setattr(backend, "_CODEC_ENCODING_CACHE_SIZE", 4)
    document = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [0],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0.0,
    }
    for level in range(10):
        document["codecs"] = [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": level, "checksum": False}},
        ]
        described = backend._codec_encoding(json.dumps(document))
        assert described is not None
        assert described["compressors"] == (ZstdCodec(level=level),)
        assert len(backend._CODEC_ENCODING_CACHE) <= 4
    assert backend._CODEC_ENCODING_CACHE


def _small_tree_store(path: Path) -> Path:
    """A root with a coordinate and a zstd variable, and a child group with a
    blosc variable along the root's coordinate."""
    root = zarr.create_group(store=str(path), zarr_format=3)
    _array(root, "x", np.arange(8, dtype="i8"), ["x"])
    _array(root, "v", np.arange(8, dtype="f8"), ["x"], compressors=ZstdCodec(level=3))
    child = root.create_group("child")
    _array(child, "c", np.ones(8, dtype="f4"), ["x"], compressors=BloscCodec())
    return path


def test_zarr_v2_write_needs_the_encoding_dropped(tmp_path: Path) -> None:
    """With the codec keys in `encoding`, `to_zarr(zarr_format=2)` raises the
    error `engine="zarr"` raises (zarr-python refuses v3 codecs for a v2
    array), for a Dataset and a DataTree; after the documented workaround,
    dropping the encoding, it writes the values."""
    store = _small_tree_store(tmp_path / "src.zarr")
    errors = {}
    for engine, kwargs in (("zarr", {"consolidated": False}), ("rustytree", {})):
        ds = xr.open_dataset(str(store), engine=engine, **kwargs)
        with pytest.raises(ValueError) as raised:
            ds.to_zarr(str(tmp_path / f"{engine}-ds.zarr"), zarr_format=2, consolidated=False)
        tree = xr.open_datatree(str(store), engine=engine, **kwargs)
        with pytest.raises(ValueError) as raised_tree:
            tree.to_zarr(str(tmp_path / f"{engine}-dt.zarr"), zarr_format=2, consolidated=False)
        errors[engine] = (type(raised.value), type(raised_tree.value))
    assert errors["rustytree"] == errors["zarr"]

    ds = xr.open_dataset(str(store), engine="rustytree")
    ds.drop_encoding().to_zarr(str(tmp_path / "ds-v2.zarr"), zarr_format=2, consolidated=False)
    back = xr.open_dataset(str(tmp_path / "ds-v2.zarr"), engine="zarr", consolidated=False)
    xr.testing.assert_identical(back, ds.load())

    tree = xr.open_datatree(str(store), engine="rustytree")
    dropped = tree.map_over_datasets(lambda node: node.drop_encoding())
    dropped.to_zarr(str(tmp_path / "dt-v2.zarr"), zarr_format=2, consolidated=False)
    back_tree = xr.open_datatree(str(tmp_path / "dt-v2.zarr"), engine="zarr", consolidated=False)
    xr.testing.assert_identical(back_tree, tree.load())


def _packbits_store(path: Path) -> Path:
    """A group with a `packbits` array, which zarrs reads and zarr-python
    cannot describe (no chunk is written, so it reads as its fill value),
    beside an ordinary zstd array."""
    root = zarr.create_group(store=str(path), zarr_format=3)
    _array(root, "ok", np.arange(4, dtype="f4"), ["x"], compressors=ZstdCodec(level=1))
    packed = path / "packed"
    packed.mkdir()
    (packed / "zarr.json").write_text(
        json.dumps(
            {
                "zarr_format": 3,
                "node_type": "array",
                "shape": [4],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": 1.5,
                "codecs": [{"name": "packbits", "configuration": {"padding_encoding": "none"}}],
                "dimension_names": ["x"],
            }
        )
    )
    return path


def test_codecs_zarr_python_cannot_describe_are_left_out(tmp_path: Path) -> None:
    store = _packbits_store(tmp_path / "packbits.zarr")
    ds = xr.open_dataset(str(store), engine="rustytree")
    np.testing.assert_array_equal(ds["packed"].values, np.full(4, 1.5, dtype="f4"))
    assert not set(CODEC_KEYS) & set(ds["packed"].encoding)
    assert ds["packed"].encoding["chunks"] == (4,)
    assert ds["ok"].encoding["compressors"] == (ZstdCodec(level=1),)
    np.testing.assert_array_equal(ds["ok"].values, np.arange(4, dtype="f4"))


_OPEN_WITHOUT_ZARR = """
import builtins, json, sys
sys.modules["zarr"] = None  # zarr-python is not importable in this process
reached = []
real_import = builtins.__import__


def recording_import(name, *args, **kwargs):
    # Record the imports of zarr that rustytree's codec lookup makes.
    if name.split(".")[0] == "zarr" and sys._getframe(1).f_code.co_name == "_zarr_codec_encoding":
        reached.append(name)
    return real_import(name, *args, **kwargs)


builtins.__import__ = recording_import
import xarray as xr
ds = xr.open_dataset(sys.argv[1], engine="rustytree")
print(json.dumps({
    "values": ds["zstd"].values.tolist(),
    "keys": sorted(ds["zstd"].encoding),
    "reached": reached,
}))
"""


def test_open_without_zarr_leaves_the_codec_keys_out(matrix_store: Path, tmp_path: Path) -> None:
    """The open reaches the zarr import of the codec lookup, finds zarr
    missing, and goes on: values read, codec keys left out."""
    child = subprocess.run(
        [sys.executable, "-c", _OPEN_WITHOUT_ZARR, str(matrix_store)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert child.returncode == 0, child.stderr
    result = json.loads(child.stdout)
    assert result["values"] == list(range(N))
    assert not set(CODEC_KEYS) & set(result["keys"])
    assert {"chunks", "preferred_chunks"} <= set(result["keys"])
    assert result["reached"] != []


def test_dataset_with_codec_objects_pickles(matrix_store: Path) -> None:
    ds = xr.open_dataset(str(matrix_store), engine="rustytree").load()
    revived = pickle.loads(pickle.dumps(ds))
    for name, var in ds.variables.items():
        for key in CODEC_KEYS:
            assert same_value(revived[name].encoding[key], var.encoding[key]), (name, key)
    assert revived["blosc"].encoding["compressors"] == (
        BloscCodec(cname="lz4", clevel=7, shuffle="bitshuffle", typesize=2),
    )
