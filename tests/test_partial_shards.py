"""Reads of part of a shard (issue #160).

A read that selects part of a shard reads the shard's index and only the
byte ranges of the inner chunks it touches, as zarr-python 3.4 does; a
read that touches every inner chunk of a shard reads the shard whole.
rustytree used to read every shard a selection touched whole.

The values are compared with ``engine="zarr"`` byte for byte, on a plain
Zarr v3 store and on icechunk. The requests are compared with the ones
zarr-python makes for the same read: on the S3 stand-in (``s3`` in
``conftest.py``), each object request rustytree sends must be one of
zarr-python's, key and byte range alike.

A handle on an icechunk session, which reads one snapshot, keeps the shard
indexes it reads for its life; a handle on a plain store, which can be
rewritten while it is open, reads them again on every read, as zarr-python
does, and so does a handle on icechunk for a virtual shard whose reference
pins neither ETag nor a modification time more than an hour past (#166).
"""

from __future__ import annotations

import math
import os
import pickle
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
import zarr.storage._local
from conftest import S3_BUCKET, S3Stub, handle_of, measurement_env, s3_options
from zarr.abc.store import RangeByteRequest, SuffixByteRequest

#: `t` is 24 long in shards of 12, so there are two shards along it; every
#: inner chunk is one `t` slot.
T, Y, X = 24, 16, 20


def _write_layout(root: zarr.Group) -> None:
    """Sharded arrays on dims ``(t, y, x)`` (and ``n`` for strings).

    - ``raw``: uncompressed, the index at the end (zarr-python's default).
    - ``zstd``: inner chunks compressed, the index at the start.
    - ``tiles``: inner chunks of 3 x 8 x 10, so a shard holds 4 x 2 x 2.
    - ``gaps``: some inner chunks and the whole second shard never written,
      and a ragged last shard (25 long in shards of 8).
    - ``strings``: variable-length strings.
    - ``far``: uncompressed inner chunks of just over 1 MiB, so two that
      are not neighbours are further apart than zarr-python joins.
    - ``plain``: not sharded, chunks of 1 x 8 x 10, for the requests of a
      list of positions on an array whose chunks are objects of their own.
    """
    rng = np.random.default_rng(160)
    dims = ("t", "y", "x")
    raw = root.create_array(
        "raw",
        shape=(T, Y, X),
        chunks=(1, Y, X),
        shards=(12, Y, X),
        dtype="uint16",
        compressors=None,
        fill_value=0,
        dimension_names=dims,
    )
    raw[...] = rng.integers(1, 60_000, size=(T, Y, X), dtype="uint16")
    zstd = root.create_array(
        "zstd",
        shape=(T, Y, X),
        chunks=(1, Y, X),
        shards={"shape": (12, Y, X), "index_location": "start"},
        dtype="float32",
        fill_value=np.nan,
        dimension_names=dims,
    )
    zstd[...] = np.round(rng.normal(size=(T, Y, X)), 2).astype("float32")
    tiles = root.create_array(
        "tiles",
        shape=(T, Y, X),
        chunks=(3, 8, 10),
        shards=(12, Y, X),
        dtype="int32",
        fill_value=-1,
        dimension_names=dims,
    )
    tiles[...] = np.arange(T * Y * X, dtype="int32").reshape(T, Y, X)
    gaps = root.create_array(
        "gaps",
        shape=(25, Y, X),
        chunks=(2, Y, X),
        shards=(8, Y, X),
        dtype="float64",
        fill_value=np.nan,
        dimension_names=("tg", "y", "x"),
    )
    values = rng.normal(size=(25, Y, X))
    gaps[0:2] = values[0:2]
    gaps[4:8] = values[4:8]  # inner chunk 2..4 of the first shard: unwritten
    gaps[16:25] = values[16:25]  # the second shard, 8..16: unwritten
    strings = root.create_array(
        "strings",
        shape=(12,),
        chunks=(2,),
        shards=(6,),
        dtype=str,
        fill_value="",
        dimension_names=("n",),
    )
    strings[...] = np.array([f"s{i}" * (i % 3 + 1) for i in range(12)])
    far = root.create_array(
        "far",
        shape=(4, 1024, 1056),
        chunks=(1, 1024, 1056),
        shards=(4, 1024, 1056),
        dtype="uint8",
        compressors=None,
        fill_value=0,
        dimension_names=("tf", "yf", "xf"),
    )
    far[...] = rng.integers(1, 255, size=(4, 1024, 1056), dtype="uint8")
    plain = root.create_array(
        "plain",
        shape=(T, Y, X),
        chunks=(1, 8, 10),
        dtype="float32",
        fill_value=np.nan,
        dimension_names=dims,
    )
    plain[...] = rng.normal(size=(T, Y, X)).astype("float32")


def _icechunk_repo(path: Path) -> icechunk.Repository:
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    _write_layout(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("sharded")
    return repo


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[Any, Any]]:
    """Each store as ``(what rustytree opens, what engine="zarr" opens)``."""
    base = tmp_path_factory.mktemp("partial_shards")
    vanilla = base / "store.zarr"
    _write_layout(zarr.create_group(store=str(vanilla), zarr_format=3))
    repo = _icechunk_repo(base / "repo")
    session = repo.readonly_session("main").store
    return {
        "vanilla": (str(vanilla), str(vanilla)),
        "icechunk-path": (str(base / "repo"), session),
        "icechunk-session": (session, session),
    }


#: Selections, by dim, that cut through shards in every way: one inner chunk,
#: part of one, several, across shards, stepped (and reversed), and whole
#: shards. Dims a selection leaves out are read whole.
SELECTIONS: list[dict[str, Any]] = [
    {"t": 5},
    {"t": 5, "y": slice(3, 9)},
    {"t": slice(2, 6)},
    {"t": slice(10, 14)},
    {"t": slice(None, None, 5)},
    {"t": slice(None, None, -7)},
    {"t": [1, 9, 20]},
    {"t": [20, 1, 1, 9]},
    {"t": [0, 13], "x": [19, 0, 5]},
    {"t": [23, 11, 12], "y": slice(None, None, -3), "x": 4},
    {"t": slice(0, 12)},
    {"t": slice(0, 12), "x": slice(0, 3)},
    {"t": slice(0, 13)},
    {"y": slice(4, 12), "x": 7},
    {"t": slice(5, 5)},
    {},
]
GAP_SELECTIONS: list[dict[str, Any]] = [
    {"tg": 0},
    {"tg": slice(1, 5)},
    {"tg": 3},
    {"tg": slice(9, 12)},
    {"tg": slice(6, 18)},
    {"tg": slice(17, 25)},
    {"tg": slice(24, 25)},
    {"tg": slice(None, None, 3)},
    {"tg": slice(None, None, -4)},
    {"tg": [0, 3, 17, 24]},
    {"tg": [9, 12]},
    {},
]
STRING_SELECTIONS: list[dict[str, Any]] = [
    {"n": 3},
    {"n": slice(1, 4)},
    {"n": slice(5, 8)},
    {"n": slice(None, None, 4)},
    {"n": [11, 0, 5, 5]},
    {"n": slice(0, 6)},
    {},
]
CASES = (
    [("raw", sel) for sel in SELECTIONS]
    + [("zstd", sel) for sel in SELECTIONS]
    + [("tiles", sel) for sel in SELECTIONS]
    + [("gaps", sel) for sel in GAP_SELECTIONS]
    + [("strings", sel) for sel in STRING_SELECTIONS]
    + [("far", {"tf": slice(0, 4, 3)}), ("far", {"tf": 2, "yf": slice(0, 9)})]
    + [("far", {"tf": [3, 0]}), ("plain", {"t": [1, 9]}), ("plain", {"t": [2, 20], "x": [15, 0]})]
)


def _open(source: Any, engine: str) -> xr.Dataset:
    kwargs = {"consolidated": False} if engine == "zarr" else {}
    return xr.open_dataset(source, engine=engine, cache=False, chunks=None, **kwargs)


@pytest.mark.parametrize("kind", ["vanilla", "icechunk-path", "icechunk-session"])
def test_reads_match_engine_zarr_byte_for_byte(stores: dict, kind: str) -> None:
    source, reference = stores[kind]
    actual, expected = _open(source, "rustytree"), _open(reference, "zarr")
    for name, selection in CASES:
        got = actual[name].isel(selection).values
        want = expected[name].isel(selection).values
        what = f"{kind}: {name}[{selection}]"
        assert got.dtype == want.dtype, what
        assert got.shape == want.shape, what
        if got.dtype.kind in "OT":
            assert got.tolist() == want.tolist(), what
        else:
            assert got.tobytes() == want.tobytes(), what


# ---- Requests -------------------------------------------------------------


def _range_header(byte_range: Any) -> str | None:
    """A zarr-python byte request as the `Range` header it stands for."""
    if byte_range is None:
        return None
    if isinstance(byte_range, RangeByteRequest):
        return f"bytes={byte_range.start}-{byte_range.end - 1}"
    assert isinstance(byte_range, SuffixByteRequest), byte_range
    return f"bytes=-{byte_range.suffix}"


@pytest.fixture
def zarr_requests(
    monkeypatch: pytest.MonkeyPatch, stores: dict
) -> Iterator[list[tuple[str, str | None]]]:
    """The chunk requests zarr-python makes of the vanilla store, as
    ``(key, Range header)``.

    Recorded at `zarr.storage._local._get`, which every read of a
    `LocalStore` goes through (`get`, `get_sync`, `get_partial_values`),
    with zarr's default codec pipeline. zarr-python joins the byte ranges of
    a shard read since 3.4.
    """
    pytest.importorskip("zarr", minversion="3.4")
    root = Path(stores["vanilla"][1])
    seen: list[tuple[str, str | None]] = []
    original = zarr.storage._local._get

    def get(path: Path, prototype: Any, byte_range: Any) -> Any:
        key = Path(path).relative_to(root).as_posix()
        if "/c/" in key:
            seen.append((key, _range_header(byte_range)))
        return original(path, prototype, byte_range)

    monkeypatch.setattr(zarr.storage._local, "_get", get)
    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.BatchedCodecPipeline"}):
        yield seen


def _points(positions: Any, dims: Any = "p") -> xr.DataArray:
    """An indexer along new dimension(s) `dims`: indexers that share them
    select points (a vectorized key)."""
    return xr.DataArray(np.asarray(positions), dims=dims)


#: Reads whose requests are compared: one inner chunk, part of one, several
#: adjacent and apart, across two shards, stepped, whole shards, an unwritten
#: inner chunk and shard (`gaps`), inner chunks too far apart to join
#: (`far`), several inner chunks along more than one axis (`tiles`), strings,
#: and an empty selection; and lists of positions (#162), sorted or not, with
#: repeats, on one axis and on two or three, which read only the chunks, or
#: the inner chunks, that hold a position, on sharded arrays and on `plain`.
#: A list whose distinct positions are evenly spaced (any two, as in
#: `[1, 9]` or `[20, 1, 1]`) is read as a stepped range; those cases pin that
#: path. Three or more unevenly spaced positions (`[1, 9, 20]`) go to Rust
#: as positions (`AxisSelection::Positions`); the cases marked "positions"
#: pin that path.
REQUEST_CASES: list[tuple[str, dict[str, Any]]] = [
    ("raw", {"t": 10}),
    ("raw", {"t": 10, "y": slice(0, 2)}),
    ("raw", {"t": slice(2, 6)}),
    ("raw", {"t": slice(1, 10, 8)}),
    ("raw", {"t": slice(10, 14)}),
    ("raw", {"t": slice(None, None, 5)}),
    ("raw", {"t": slice(12, 24)}),
    ("raw", {"t": slice(0, 24), "x": 3}),
    ("raw", {"t": slice(5, 5)}),
    ("zstd", {"t": 4}),
    ("zstd", {"t": slice(11, 13)}),
    ("zstd", {"t": slice(0, 12)}),
    ("tiles", {"y": slice(0, 8)}),
    ("tiles", {"t": slice(None, None, 3)}),
    ("tiles", {"t": 4, "x": slice(12, 14)}),
    ("gaps", {"tg": 3}),
    ("gaps", {"tg": 10}),
    ("gaps", {"tg": slice(17, 25)}),
    ("far", {"tf": slice(0, 4, 3)}),
    ("far", {"tf": slice(0, 3)}),
    ("far", {"tf": 1, "yf": slice(0, 9)}),
    ("strings", {"n": slice(1, 4)}),
    # A whole shard and a slot of the next (#193): the first whole, in one
    # request, the second by range.
    ("raw", {"t": slice(0, 13)}),
    ("zstd", {"t": slice(0, 13)}),
    ("gaps", {"tg": slice(0, 9)}),
    ("strings", {"n": slice(0, 7)}),
    # Stepped: evenly spaced distinct positions.
    ("raw", {"t": [1, 9]}),
    ("raw", {"t": [20, 1, 1]}),
    ("tiles", {"t": [0, 13], "x": [19, 0]}),
    ("far", {"tf": [0, 3]}),
    ("plain", {"t": [1, 9]}),
    ("plain", {"t": [1, 20], "y": [0, 15], "x": [0, 19]}),
    # Positions.
    ("raw", {"t": [1, 9, 20]}),
    ("zstd", {"t": [2, 14, 23]}),
    ("tiles", {"t": [0, 1, 13], "x": [19, 0, 3]}),
    ("gaps", {"tg": [3, 17, 24]}),
    ("far", {"tf": [0, 1, 3]}),
    ("strings", {"n": [0, 5, 11]}),
    ("plain", {"t": [1, 9, 20]}),
    ("plain", {"t": [1, 2, 20], "y": [0, 3, 15], "x": [0, 1, 19]}),
    # Points (#176): indexers along one new dimension, read as points, which
    # fetch only the chunks and inner chunks that hold one (`vindex`).
    ("raw", {"t": _points([1, 9, 20]), "y": _points([0, 3, 15])}),
    (
        "tiles",
        {"t": _points([0, 13, 5, 0]), "y": _points([0, 15, 9, 0]), "x": _points([19, 0, 10, 19])},
    ),
    ("tiles", {"t": _points([0, 4]), "x": _points([0, 15])}),
    ("zstd", {"t": _points([23, 2, 14]), "x": _points([0, 19, 7]), "y": slice(2, 9)}),
    # A point in every inner chunk of shard 0 and one in shard 1 (#193).
    ("raw", {"t": _points([*range(12), 13]), "y": _points([*range(12), 0])}),
    ("gaps", {"tg": _points([3, 17, 24, 0]), "x": _points([0, 5, 19, 7])}),
    ("far", {"tf": _points([0, 3, 3]), "yf": _points([0, 1000, 5])}),
    ("strings", {"n": _points([[0, 5], [11, 5]], ("a", "b"))}),
    ("plain", {"t": _points([1, 9, 20]), "y": _points([0, 9, 15]), "x": _points([0, 19, 10])}),
    (
        "plain",
        {"t": _points([[1, 2], [20, 1]], ("a", "b")), "x": _points([[0, 19], [10, 0]], ("a", "b"))},
    ),
    ("plain", {"t": _points([5, 5]), "y": _points([3, 12])}),
]


#: List selections on a dask-backed variable, by the dask chunks of the open:
#: dask reads only the blocks that hold a position, each whole in a task of
#: its own (a block of one inner chunk by range, a block of a whole shard in
#: one request), and picks the positions from it, with either engine.
DASK_CASES: list[tuple[str, dict[str, Any], dict[str, int]]] = [
    ("raw", {"t": [1, 9, 20]}, {}),
    ("far", {"tf": [0, 3]}, {}),
    ("far", {"tf": [0, 3]}, {"tf": 1}),
    ("plain", {"t": [1, 9, 10]}, {"t": 4}),
]


@pytest.mark.filterwarnings("ignore:The specified chunks separate the stored chunks")
@pytest.mark.parametrize(
    ("name", "selection", "chunks"),
    [(name, selection, None) for name, selection in REQUEST_CASES] + DASK_CASES,
)
def test_requests_are_zarr_pythons(
    s3: S3Stub,
    stores: dict,
    zarr_requests: list,
    name: str,
    selection: dict[str, Any],
    chunks: dict[str, int] | None,
) -> None:
    """Over S3, a read on a freshly opened dataset sends the chunk requests
    zarr-python's read of the same selection sends: the same keys and byte
    ranges, each a `GET` with one range, and no `HEAD`. With `chunks`, on
    the same dask chunks of both opens."""
    if chunks is not None:
        pytest.importorskip("dask")
    path = Path(stores["vanilla"][1])
    s3.put_tree(path, "store.zarr")
    url = f"s3://{S3_BUCKET}/store.zarr"
    reference = xr.open_dataset(
        str(path), engine="zarr", cache=False, chunks=chunks, consolidated=False
    )
    expected = reference[name].isel(selection).values
    want = Counter((f"store.zarr/{key}", r) for key, r in zarr_requests)
    assert want or expected.size == 0, "zarr-python's reads went past the recorder"

    actual = xr.open_dataset(
        url, engine="rustytree", cache=False, chunks=chunks, storage_options=s3_options(s3)
    )
    s3.reads.clear()
    got = actual[name].isel(selection).values
    if got.dtype.kind in "OT":
        assert got.tolist() == expected.tolist()
    else:
        assert got.tobytes() == expected.tobytes()
    chunk_reads = [read for read in s3.reads if "/c/" in read.key]
    assert all(read.method == "GET" for read in chunk_reads), chunk_reads
    assert Counter((read.key, read.range) for read in chunk_reads) == want


#: Reads repeated on one handle, whose requests are compared read by read.
REPEATED_CASES: list[tuple[str, dict[str, Any]]] = [
    ("raw", {"t": 10}),
    ("raw", {"t": slice(10, 14)}),  # two shards, read as tasks of their own
    ("zstd", {"t": slice(11, 13)}),
    ("gaps", {"tg": 3}),
    ("far", {"tf": slice(0, 4, 3)}),
    ("strings", {"n": slice(1, 4)}),
]


@pytest.mark.parametrize(("name", "selection"), REPEATED_CASES)
def test_repeated_reads_send_zarr_pythons_requests(
    s3: S3Stub,
    stores: dict,
    zarr_requests: list,
    name: str,
    selection: dict[str, Any],
) -> None:
    """On a plain store a handle keeps nothing between reads, so the same
    read twice sends zarr-python's requests twice, shard index included."""
    path = Path(stores["vanilla"][1])
    s3.put_tree(path, "store.zarr")
    reference = _open(str(path), "zarr")[name]
    want = []
    for _ in range(2):
        zarr_requests.clear()
        reference.isel(selection).values
        want.append(Counter((f"store.zarr/{key}", r) for key, r in zarr_requests))
    assert want[0] and want[0] == want[1]

    url = f"s3://{S3_BUCKET}/store.zarr"
    actual = xr.open_dataset(url, engine="rustytree", cache=False, storage_options=s3_options(s3))
    assert not handle_of(actual[name])._keeps_shard_indexes
    for expected in want:
        s3.reads.clear()
        actual[name].isel(selection).values
        assert Counter((read.key, read.range) for read in s3.reads if "/c/" in read.key) == expected


@pytest.mark.parametrize(("name", "index"), [("raw", "bytes=-196"), ("zstd", "bytes=0-195")])
def test_a_plain_store_reads_the_index_on_every_read(
    s3: S3Stub, stores: dict, name: str, index: str
) -> None:
    """A time series through one shard of a plain store reads the shard's
    index (12 inner chunks of 16 bytes and a checksum, at the end of a `raw`
    shard, at the start of a `zstd` one) with every slot, as zarr-python
    does: the shard may have been rewritten since the last read."""
    s3.put_tree(Path(stores["vanilla"][1]), "store.zarr")
    url = f"s3://{S3_BUCKET}/store.zarr"
    ds = xr.open_dataset(url, engine="rustytree", cache=False, storage_options=s3_options(s3))
    s3.reads.clear()
    for t in range(12):
        ds[name].isel(t=t).values
    chunk_reads = [read for read in s3.reads if "/c/" in read.key]
    assert [read.range for read in chunk_reads].count(index) == 12, chunk_reads
    assert len(chunk_reads) == 24, chunk_reads
    slots = [read for read in chunk_reads if read.range != index]
    assert all(read.method == "GET" for read in chunk_reads), chunk_reads
    if name == "raw":
        # Each slot is one inner chunk: 16 x 20 uint16.
        assert {_length(read.range) for read in slots} == {Y * X * 2}, chunk_reads
    else:
        assert all(read.range and _length(read.range) > 0 for read in slots), chunk_reads


def test_handles_keep_indexes_only_on_icechunk(stores: dict, s3: S3Stub) -> None:
    """How long a handle keeps the shard indexes it reads follows the store it
    was opened on: for its life on icechunk (a repository path, a session,
    and a handle revived from a pickle of one), for one read on a plain local
    directory or `s3://` prefix."""
    vanilla = Path(stores["vanilla"][1])
    s3.put_tree(vanilla, "store.zarr")
    plain = {
        "local": str(vanilla),
        "s3": f"s3://{S3_BUCKET}/store.zarr",
    }
    for where, source in plain.items():
        kwargs = {"storage_options": s3_options(s3)} if where == "s3" else {}
        ds = xr.open_dataset(source, engine="rustytree", cache=False, **kwargs)
        assert not handle_of(ds["raw"])._keeps_shard_indexes, where
    for kind in ("icechunk-path", "icechunk-session"):
        ds = _open(stores[kind][0], "rustytree")
        assert handle_of(ds["raw"])._keeps_shard_indexes, kind
    revived = pickle.loads(
        pickle.dumps(handle_of(_open(stores["icechunk-session"][0], "rustytree")["raw"]))
    )
    assert revived._keeps_shard_indexes


def _write_slots(arr: zarr.Array, slots: dict[int, int]) -> None:
    for t, value in slots.items():
        arr[t] = value


def _rewritable_array(root: zarr.Group) -> zarr.Array:
    """The review's case, nothing written: a shard of 8 one-slot inner
    chunks, uncompressed."""
    return root.create_array(
        "v",
        shape=(8, 4),
        chunks=(1, 4),
        shards=(8, 4),
        dtype="uint16",
        compressors=None,
        fill_value=0,
        dimension_names=("t", "x"),
    )


def _rewritable(root: zarr.Group) -> zarr.Array:
    """The review's case: only slots 2 and 5 written."""
    arr = _rewritable_array(root)
    _write_slots(arr, {2: 22, 5: 55})
    return arr


@pytest.mark.parametrize("where", ["local", "s3"])
def test_a_plain_store_rewritten_under_an_open_handle(
    tmp_path: Path, request: pytest.FixtureRequest, where: str
) -> None:
    """A shard rewritten while a dataset on a plain store is open reads as it
    is now: another writer fills one more inner chunk of the shard (slot 0),
    which moves the others, and rewrites slot 5. A handle that kept the
    shard's index from its first read (a read of part of the shard, by
    range) read slot 0 as the fill value and slots 2 and 5 as the bytes of
    slots 0 and 2 (the review of #161)."""
    path = tmp_path / "s.zarr"
    arr = _rewritable(zarr.create_group(store=str(path), zarr_format=3))
    reference = _open(str(path), "zarr")["v"]
    if where == "s3":
        s3: S3Stub = request.getfixturevalue("s3")
        s3.put_tree(path, "s.zarr")
        options = {"storage_options": s3_options(s3)}
        actual = xr.open_dataset(
            f"s3://{S3_BUCKET}/s.zarr", engine="rustytree", cache=False, **options
        )["v"]

        def written(slots: dict[int, int]) -> None:
            _write_slots(arr, slots)
            s3.put_tree(path, "s.zarr")

        s3.reads.clear()
    else:
        actual = _open(str(path), "rustytree")["v"]

        def written(slots: dict[int, int]) -> None:
            _write_slots(arr, slots)

    assert actual.isel(t=5).values.tolist() == [55] * 4
    if where == "s3":
        # Read by range: the index (8 inner chunks of 16 bytes and a
        # checksum) and the slot's 8 bytes.
        ranges = sorted(read.range for read in s3.reads if "/c/" in read.key)
        assert ranges == ["bytes=-132", "bytes=8-15"], ranges
    written({0: 11, 5: 77})
    for t in range(8):
        assert actual.isel(t=t).values.tobytes() == reference.isel(t=t).values.tobytes(), t
    slots = [int(actual.isel(t=t).values[0]) for t in range(8)]
    assert slots == [11, 0, 22, 0, 0, 77, 0, 0]
    # An append that fills one more inner chunk of the now partly filled shard.
    written({7: 99})
    for selection in ({"t": 7}, {"t": slice(0, 3)}, {"t": slice(4, 8)}, {}):
        got, want = actual.isel(selection).values, reference.isel(selection).values
        assert got.tobytes() == want.tobytes(), selection
    assert [int(actual.isel(t=t).values[0]) for t in range(8)] == [11, 0, 22, 0, 0, 77, 0, 99]


def test_an_icechunk_handle_reads_its_snapshot(tmp_path: Path) -> None:
    """A dataset opened on icechunk reads the snapshot it was opened on: a
    commit since that rewrites the shard (as in the plain-store case) leaves
    what it reads as it was, through a repository path and a session alike,
    while a dataset opened after the commit reads the new values."""
    path = tmp_path / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    _rewritable(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("first")
    before = repo.readonly_session("main").store
    opened = {
        "path": _open(str(path), "rustytree")["v"],
        "session": _open(before, "rustytree")["v"],
    }
    for actual in opened.values():
        assert actual.isel(t=5).values.tolist() == [55] * 4

    session = repo.writable_session("main")
    _write_slots(zarr.open_array(session.store, path="v"), {0: 11, 5: 77})
    session.commit("rewrite")
    reference = _open(before, "zarr")["v"]
    for how, actual in opened.items():
        for t in range(8):
            got, want = actual.isel(t=t).values, reference.isel(t=t).values
            assert got.tobytes() == want.tobytes(), (how, t)
    assert reference.values[:, 0].tolist() == [0, 0, 22, 0, 0, 55, 0, 0]
    after = _open(str(path), "rustytree")["v"]
    assert after.values[:, 0].tolist() == [11, 0, 22, 0, 0, 77, 0, 0]


def test_a_writable_session_reads_as_it_was_opened(tmp_path: Path) -> None:
    """A dataset opened on a writable session's store reads the session as
    it was when opened, its uncommitted writes included: writes made through
    the session after that (the shard rewritten) do not reach it."""
    path = tmp_path / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    _rewritable(zarr.create_group(store=session.store, zarr_format=3))
    actual = _open(session.store, "rustytree")["v"]
    reference = _open(session.store, "zarr")["v"].values
    assert actual.isel(t=5).values.tolist() == [55] * 4

    _write_slots(zarr.open_array(session.store, path="v"), {0: 11, 5: 77})
    for t in range(8):
        assert actual.isel(t=t).values.tobytes() == reference[t].tobytes(), t
    now = _open(session.store, "zarr")["v"].values
    assert now[:, 0].tolist() == [11, 0, 22, 0, 0, 77, 0, 0]


# ---- Virtual shards (#166) ------------------------------------------------


def _virtual_session(
    tmp_path: Path, checksum: datetime | None
) -> tuple[icechunk.Repository, icechunk.Session, zarr.Array, Path]:
    """A writable session whose array ``v`` is one virtual shard: a reference
    to the shard file of the same array in a plain Zarr store outside the
    repository (the review's case, slots 2 and 5 written), pinned by
    ``checksum`` (``None``: unpinned), in an authorized ``file://`` virtual
    chunk container. Returns the repository, the session (not committed),
    the outside array and its shard file."""
    outside = tmp_path / "outside.zarr"
    arr = _rewritable(zarr.create_group(store=str(outside), zarr_format=3))
    shard = (outside / "v" / "c" / "0" / "0").resolve()
    prefix = f"file://{outside.resolve()}/"
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(prefix, icechunk.local_filesystem_store(str(outside)))
    )
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "repo")),
        config,
        authorize_virtual_chunk_access={prefix: icechunk.credentials.LocalFileSystemAccess},
    )
    session = repo.writable_session("main")
    _rewritable_array(zarr.create_group(store=session.store, zarr_format=3))
    session.store.set_virtual_ref(
        "v/c/0/0",
        f"file://{shard}",
        offset=0,
        length=shard.stat().st_size,
        checksum=checksum,
    )
    return repo, session, arr, shard


def _rewrite_outside(arr: zarr.Array, shard: Path, *, later: float) -> None:
    """Another writer fills slot 0, rewrites slot 5 and clears slot 2, so the
    shard keeps the length the reference pins while its inner chunks move;
    the file is dated ``later`` seconds after it was before."""
    size, modified = shard.stat().st_size, shard.stat().st_mtime
    _write_slots(arr, {0: 11, 2: 0, 5: 77})
    assert shard.stat().st_size == size
    os.utime(shard, (modified + later, modified + later))


def _pin(seconds: int) -> datetime:
    """A last-modified pin of the second ``seconds`` after the epoch."""
    return datetime.fromtimestamp(seconds, tz=UTC)


@pytest.mark.parametrize("recent_pin", [False, True], ids=["unpinned", "recent-pin"])
@pytest.mark.parametrize("committed", [True, False])
def test_an_unpinned_virtual_shard_rewritten_under_an_open_handle(
    tmp_path: Path, committed: bool, recent_pin: bool
) -> None:
    """An icechunk virtual shard whose reference pins neither ETag nor
    modification time, or pins a modification time in the future, can be
    rewritten outside the repository while a dataset is open with no error
    (the rewrite keeps the file's date, which the pin accepts); the dataset
    reads it as it is now, as a fresh ``engine="zarr"`` open does, and so
    does a handle revived from a pickle taken before the rewrite. Kept from
    the first read, the shard's index read the moved inner chunks wrong.
    Through a committed snapshot, and through a writable session whose
    uncommitted change set holds the reference."""
    pin = _pin(math.ceil(time.time()) + 30) if recent_pin else None
    repo, session, arr, shard = _virtual_session(tmp_path, checksum=pin)
    if committed:
        session.commit("virtual shard")
        session = repo.readonly_session("main")
    actual = _open(session.store, "rustytree")["v"]
    assert handle_of(actual)._keeps_shard_indexes
    assert actual.isel(t=5).values.tolist() == [55] * 4
    revived = pickle.loads(pickle.dumps(actual))
    assert revived.isel(t=2).values.tolist() == [22] * 4

    _rewrite_outside(arr, shard, later=0)
    reference = _open(session.store, "zarr")["v"]
    assert reference.values[:, 0].tolist() == [11, 0, 0, 0, 0, 77, 0, 0]
    for opened in (actual, revived):
        for t in (5, 0, 2, 7):
            got, want = opened.isel(t=t).values, reference.isel(t=t).values
            assert got.tobytes() == want.tobytes(), t
        assert opened.values.tobytes() == reference.values.tobytes()


def test_a_pinned_virtual_shard_rewritten_under_an_open_handle(tmp_path: Path) -> None:
    """A virtual shard whose reference pins a modification time more than an
    hour past cannot be read once the object is rewritten: icechunk refuses
    every read that fetches its bytes, through a dataset opened before the
    rewrite (which keeps the shard's index, as for a native shard) and
    through ``engine="zarr"`` alike, so nothing reads the new bytes with the
    old index."""
    # The file dated two hours back, and pinned to the second after.
    long_ago = math.floor(time.time()) - 2 * 3600
    repo, session, arr, shard = _virtual_session(tmp_path, checksum=_pin(long_ago + 1))
    os.utime(shard, (long_ago, long_ago))
    session.commit("virtual shard")
    session = repo.readonly_session("main")
    actual = _open(session.store, "rustytree")["v"]
    assert actual.isel(t=5).values.tolist() == [55] * 4
    assert actual.isel(t=2).values.tolist() == [22] * 4

    _rewrite_outside(arr, shard, later=60)
    for t in (2, 5):
        with pytest.raises(ValueError, match="the checksum of the object owning"):
            actual.isel(t=t).values  # noqa: B018
    # The kept index lists slot 0 as never written: read from it alone, with
    # no request, as the pinned version of the object holds it (read again,
    # the index would fail as above).
    assert actual.isel(t=0).values.tolist() == [0] * 4
    with pytest.raises(icechunk.IcechunkError, match="the checksum of the object owning"):
        _open(session.store, "zarr")["v"].values  # noqa: B018


def _length(header: str | None) -> int:
    assert header is not None
    first, last = header.removeprefix("bytes=").split("-")
    return int(last) - int(first) + 1


#: The issue's reproducer, in a fresh interpreter: the bytes the process reads
#: (`rchar` of `/proc/self/io`) over a read of one `t` slot of a shard of 64
#: of them, over a read of the whole shard, and over a read of the list of
#: slots 10 and 100, one in each shard (#162). A slot of the other shard is
#: read first, so what the store reads once per array (icechunk's manifest)
#: falls before the measured reads, and the measured shard's index after.
_RCHAR_SCRIPT = """
import sys
from pathlib import Path
import xarray as xr

def rchar():
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("rchar:"):
            return int(line.split()[1])

v = xr.open_dataset(sys.argv[1], engine="rustytree", cache=False)["v"]
v.isel(t=100).values
before = rchar()
one = v.isel(t=10).values
middle = rchar()
whole = v.isel(t=slice(0, 64)).values
after = rchar()
v.isel(t=[10, 100]).values
print(middle - before, after - middle, one.nbytes, whole.nbytes, rchar() - after)
"""


@pytest.mark.skipif(not Path("/proc/self/io").exists(), reason="needs Linux /proc")
@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
def test_issue_reproducer_reads_one_inner_chunk(tmp_path: Path, kind: str) -> None:
    """Issue #160: reading one inner chunk of a 64-chunk shard read the whole
    shard (16.8 MB for a 0.26 MB slot). It must read about the slot and the
    index; the whole shard still reads about the shard. A list of two slots
    in two shards reads about the two slots, not the 91 slots between them
    (#162)."""
    data = np.random.default_rng(0).integers(0, 255, size=(128, 128, 128), dtype="uint8")
    ds = xr.Dataset({"v": (("t", "y", "x"), data)}, coords={"t": np.arange(128)})
    encoding = {"v": {"chunks": (1, 128, 128), "shards": (64, 128, 128)}}
    if kind == "vanilla":
        source = str(tmp_path / "sharded.zarr")
        ds.to_zarr(source, zarr_format=3, consolidated=False, encoding=encoding)
    else:
        source = str(tmp_path / "repo")
        repo = icechunk.Repository.create(icechunk.local_filesystem_storage(source))
        session = repo.writable_session("main")
        ds.to_zarr(session.store, zarr_format=3, consolidated=False, encoding=encoding)
        session.commit("issue")
    result = subprocess.run(
        [sys.executable, "-c", _RCHAR_SCRIPT, source],
        capture_output=True,
        text=True,
        check=True,
        env=measurement_env(),
    )
    one_read, whole_read, slot, shard, listed_read = map(int, result.stdout.split())
    assert slot == 128 * 128
    # The slot (random bytes, which zstd stores a little larger than they
    # are) and the index (64 x 16 bytes and a checksum), with room for the
    # store's own small reads; the whole shard is 64 times the slot.
    assert one_read < 2 * slot + 64 * 16 + 4, (one_read, slot)
    assert whole_read > shard / 2, (whole_read, shard)
    # Two slots, and at most the two shards' indexes (a plain store reads
    # them again).
    assert listed_read < 3 * slot + 2 * (64 * 16 + 4), (listed_read, slot)
