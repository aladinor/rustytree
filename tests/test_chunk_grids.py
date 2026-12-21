"""How an open reports a chunk grid that is not regular (#204).

A Zarr v3 array with a ``rectilinear`` chunk grid has chunks of different
sizes along a dimension. ``engine="zarr"`` reports them in ``encoding``
(``chunks``, ``preferred_chunks``, ``shards``): per dimension an ``int``
where the chunks are regular in effect, else a tuple of their sizes, so that
``chunks={}`` gives one dask chunk per stored chunk. rustytree reports the
same, and the codec keys whatever the grid and whatever the caller's zarr
config. ``engine="zarr"`` in the same environment is the reference: it reads
these arrays only under ``zarr.config.set({"array.rectilinear_chunks":
True})``. Local stores only.

zarr-python reads a ``rectilinear`` grid from 3.2 on, so the module is
skipped below it: the dev extra allows any zarr-python 3, and without the
reference there is nothing to compare with.

A grid declared uniform along a dimension (a ``rectilinear`` dimension
given by one int, every dimension of zarrs's ``zarrs.regular_bounded``) is
reported by its chunk size without listing its chunks, so a dimension of
2**40 chunks opens as fast as a short one. So is a dimension given by runs
that are regular in effect (#218), as far as zarrs allows: zarrs lists the
chunks of a run itself when it opens the array.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

from conftest import assert_same_array, measurement_env, same_value, write_store

from rustytree import backend

pytest.importorskip("zarr", minversion="3.2")

#: zarr-python's switch for rectilinear chunk grids.
RECTILINEAR = {"array.rectilinear_chunks": True}

#: Every array is written with `np.arange` values in its shape, int32.
DTYPE = "int32"


def _write(
    group: zarr.Group, name: str, shape: tuple[int, ...], dims: list[str], **kw: Any
) -> None:
    """One array of `np.arange` values, in its own group: arrays with
    different shapes along one dimension name cannot share a group."""
    array = group.create_group(name).create_array(
        "v", shape=shape, dtype=DTYPE, dimension_names=dims, **kw
    )
    array[...] = np.arange(int(np.prod(shape)), dtype=DTYPE).reshape(shape)


def _rectilinear(chunk_shapes: list) -> dict[str, Any]:
    """A ``rectilinear`` chunk grid of ``chunk_shapes``, as it is spelt here."""
    return {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": chunk_shapes},
    }


def _put_document(
    group: zarr.Group, name: str, shape: list[int], chunk_grid: dict[str, Any]
) -> None:
    """An array ``name/v`` with ``chunk_grid``, written as its ``zarr.json``
    alone: no chunk is written, so every value reads as the fill value 0.
    For grids zarr-python does not write itself (edges past the end, a 0-d
    grid, a grid it does not know)."""
    dims = [f"{name}_{axis}" for axis in range(len(shape))]
    group.create_group(name)
    document = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": DTYPE,
        "chunk_grid": chunk_grid,
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "attributes": {},
        "dimension_names": dims,
    }
    store = group.store_path.store
    prefix = f"{group.path}/" if group.path else ""
    buffer = default_buffer_prototype().buffer.from_bytes(json.dumps(document).encode())
    sync(store.set(f"{prefix}{name}/v/zarr.json", buffer))


def _write_grids(root: zarr.Group) -> None:
    """One group per layout of `LAYOUTS`, each holding one array ``v``; on a
    plain store, the `BARE_INT_LAYOUTS` too."""
    tx = (10, 4)
    dims = ["t", "x"]
    with zarr.config.set(RECTILINEAR):
        _write(root, "plain", tx, dims, chunks=[[4, 3, 1, 1, 1], [4]])
        _write(root, "small_first", tx, dims, chunks=[[1, 5, 4], [4]])
        _write(root, "sharded", tx, dims, chunks=(1, 4), shards=[[4, 3, 1, 1, 1], [4]])
        _write(root, "two_dims", tx, dims, chunks=[[4, 3, 1, 1, 1], [1, 3]])
        _write(root, "last_larger", tx, dims, chunks=[[3, 3, 4], [4]])
        # Regular in effect: reported as `4`, as before.
        _write(root, "regular_in_effect", tx, dims, chunks=[[4, 4, 2], [4]])
        _write(root, "sharded_regular_in_effect", tx, dims, chunks=(2, 4), shards=[[4, 4, 2], [4]])
        _write(root, "single_chunk", tx, dims, chunks=[[10], [4]])
        # zarr-python stores these edges run-length encoded: [[2, 3], [1, 4]].
        _write(root, "run_length", tx, dims, chunks=[[2, 2, 2, 1, 1, 1, 1], [4]])
        _write(root, "zstd", tx, dims, chunks=[[4, 6], [4]], compressors=zarr.codecs.ZstdCodec())
        _write(root, "regular", tx, dims, chunks=(4, 4))
        _write(root, "regular_sharded", tx, dims, chunks=(2, 2), shards=(4, 4))
        _write(root, "scalar", (), [])
    # Spellings zarr-python reads and does not write.
    _put_document(root, "run_length_mixed", [10, 4], _rectilinear([[[2, 3], 1, [1, 3]], [4]]))
    _put_document(root, "edge_past_end", [10], _rectilinear([[4, 3, 5]]))
    _put_document(root, "chunk_past_end", [10], _rectilinear([[4, 6, 3]]))
    _put_document(root, "empty", [0], _rectilinear([[4]]))
    _put_document(root, "rectilinear_0d", [], _rectilinear([]))
    # Run-length spellings regular in effect (#218): reported by one int,
    # which Rust hands over without listing the chunks.
    _put_document(root, "run_regular", [10, 4], _rectilinear([[[2, 5]], [[2, 2]]]))
    _put_document(root, "run_clipped", [10], _rectilinear([[[3, 4]]]))
    _put_document(root, "run_past_end", [5], _rectilinear([[[2, 10]]]))
    _put_document(root, "runs_of_one_size", [10], _rectilinear([[[2, 2], 2, [2, 2]]]))
    _put_document(root, "run_then_smaller", [10], _rectilinear([[[4, 2], 1, 1]]))
    _put_document(root, "run_single_chunk", [10], _rectilinear([[[20, 1]]]))
    _put_document(root, "run_empty", [0], _rectilinear([[[4, 3]]]))
    # Runs that are not regular in effect: listed chunk by chunk.
    _put_document(root, "run_then_larger", [11], _rectilinear([[[2, 3], 5]]))
    _put_document(root, "runs_smaller_inside", [10], _rectilinear([[[3, 2], 1, [3, 1]]]))
    if not isinstance(root.store, icechunk.IcechunkStore):
        # icechunk 2.5 refuses to store a grid with a bare-int dimension.
        _put_document(root, "bare_int", [10], _rectilinear([4]))
        _put_document(root, "bare_int_past_end", [3], _rectilinear([5]))
        _put_document(root, "bare_int_mixed", [10, 4], _rectilinear([[4, 3, 1, 1, 1], 4]))


#: The groups `_write_grids` writes on every kind of store, each with one
#: array `v`.
LAYOUTS = (
    "plain",
    "small_first",
    "sharded",
    "two_dims",
    "last_larger",
    "regular_in_effect",
    "sharded_regular_in_effect",
    "single_chunk",
    "run_length",
    "zstd",
    "regular",
    "regular_sharded",
    "scalar",
    "run_length_mixed",
    "edge_past_end",
    "chunk_past_end",
    "empty",
    "rectilinear_0d",
    "run_regular",
    "run_clipped",
    "run_past_end",
    "runs_of_one_size",
    "run_then_smaller",
    "run_single_chunk",
    "run_empty",
    "run_then_larger",
    "runs_smaller_inside",
)

#: The groups `_write_grids` writes on a plain store only: a `rectilinear`
#: grid with a dimension given by one int (the spec's shorthand for chunks
#: of that size).
BARE_INT_LAYOUTS = ("bare_int", "bare_int_past_end", "bare_int_mixed")

#: The kinds of store the layouts are written to: a plain local store, the
#: same with consolidated metadata, and a local icechunk repository.
KINDS = ("vanilla", "consolidated", "icechunk")


class Store(NamedTuple):
    """A store of one kind: what rustytree opens, what `engine="zarr"` opens,
    and the layouts it holds."""

    source: str
    reference: Any
    layouts: frozenset[str]


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Store]:
    """Each kind's store."""
    out = {}
    for kind in KINDS:
        path = tmp_path_factory.mktemp(kind)
        source, reference = write_store(
            "icechunk" if kind == "icechunk" else "vanilla", path, _write_grids
        )
        if kind == "consolidated":
            with zarr.config.set(RECTILINEAR):
                zarr.consolidate_metadata(source)
        bare_int = () if kind == "icechunk" else BARE_INT_LAYOUTS
        out[kind] = Store(source, reference, frozenset(LAYOUTS + bare_int))
    return out


def _open_args(store: Store, engine: str) -> tuple[Any, dict[str, Any]]:
    """What ``engine`` opens of ``store``, and the kwargs it needs."""
    if engine == "zarr":
        return store.reference, {"consolidated": False}
    return store.source, {}


def _variables(store: Store, engine: str, config: bool, **kwargs: Any) -> dict[str, xr.Variable]:
    """Each layout's variable `v`, opened by ``engine``, with zarr-python's
    rectilinear switch on (``config``) or the caller's zarr config as it is."""
    source, extra = _open_args(store, engine)
    with zarr.config.set(RECTILINEAR) if config else contextlib.nullcontext():
        tree = xr.open_datatree(source, engine=engine, **kwargs, **extra)
    out = {layout: node["v"].variable for layout, node in tree.children.items()}
    assert out.keys() == store.layouts
    return out


def _differences(got: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Each key of either `encoding` whose values differ, or that one lacks."""
    out = []
    for key in sorted(set(got) | set(expected)):
        if key not in got or key not in expected:
            out.append(f"{key} only in {'zarr' if key in expected else 'rustytree'}")
        elif not same_value(got[key], expected[key]):
            out.append(f"{key}: {got[key]!r} != {expected[key]!r}")
    return out


@pytest.mark.parametrize("config", [False, True], ids=["config_off", "config_on"])
@pytest.mark.parametrize("kind", KINDS)
def test_encoding_equals_engine_zarr(stores: dict[str, Store], kind: str, config: bool) -> None:
    """`chunks`, `preferred_chunks`, `shards` and the codec keys equal
    `engine="zarr"`'s for every layout, with or without the zarr config
    during the rustytree open (the reference needs it to open at all)."""
    expected = _variables(stores[kind], "zarr", config=True)
    got = _variables(stores[kind], "rustytree", config=config)
    differences = {
        layout: diff
        for layout, var in got.items()
        if (diff := _differences(var.encoding, expected[layout].encoding))
    }
    assert differences == {}
    for layout, var in got.items():
        assert_same_array(var.values, expected[layout].values, layout)


def test_reported_grids(stores: dict[str, Store]) -> None:
    """The values the parity test compares, spelt out, so a change in the
    reference shows here too."""
    got = _variables(stores["vanilla"], "rustytree", config=False)
    plain = got["plain"].encoding
    assert plain["chunks"] == ((4, 3, 1, 1, 1), 4)
    assert plain["preferred_chunks"] == {"t": (4, 3, 1, 1, 1), "x": 4}
    assert plain["shards"] is None
    assert plain["compressors"] == (zarr.codecs.ZstdCodec(),)
    assert got["small_first"].encoding["preferred_chunks"] == {"t": (1, 5, 4), "x": 4}
    sharded = got["sharded"].encoding
    assert sharded["chunks"] == (1, 4)
    assert sharded["shards"] == ((4, 3, 1, 1, 1), 4)
    assert sharded["preferred_chunks"] == {"t": (4, 3, 1, 1, 1), "x": 4}
    assert got["two_dims"].encoding["chunks"] == ((4, 3, 1, 1, 1), (1, 3))
    assert got["regular_in_effect"].encoding["preferred_chunks"] == {"t": 4, "x": 4}
    assert got["sharded_regular_in_effect"].encoding["shards"] == (4, 4)
    assert got["run_length"].encoding["chunks"] == ((2, 2, 2, 1, 1, 1, 1), 4)
    assert got["run_length_mixed"].encoding["chunks"] == ((2, 2, 2, 1, 1, 1, 1), 4)
    assert got["edge_past_end"].encoding["chunks"] == ((4, 3, 3),)
    assert got["chunk_past_end"].encoding["chunks"] == ((4, 6),)
    assert got["bare_int"].encoding["chunks"] == (4,)
    assert got["bare_int_past_end"].encoding["chunks"] == (3,)
    assert got["bare_int_mixed"].encoding["chunks"] == ((4, 3, 1, 1, 1), 4)
    assert got["empty"].encoding["chunks"] == ((0,),)
    assert got["rectilinear_0d"].encoding["chunks"] == ()
    assert got["rectilinear_0d"].encoding["preferred_chunks"] == {}
    assert got["run_regular"].encoding["chunks"] == (2, 2)
    assert got["run_clipped"].encoding["chunks"] == (3,)
    assert got["run_past_end"].encoding["chunks"] == (2,)
    assert got["runs_of_one_size"].encoding["chunks"] == (2,)
    assert got["run_then_smaller"].encoding["chunks"] == ((4, 4, 1, 1),)
    assert got["run_single_chunk"].encoding["chunks"] == (10,)
    assert got["run_empty"].encoding["chunks"] == ((0,),)
    assert got["run_then_larger"].encoding["chunks"] == ((2, 2, 2, 5),)
    assert got["runs_smaller_inside"].encoding["chunks"] == ((3, 3, 1, 3),)


@pytest.mark.parametrize(
    "chunks", [{}, "auto", {"t": 5}, {"t": 3, "x": 2}], ids=["empty", "auto", "t5", "t3x2"]
)
@pytest.mark.parametrize("kind", KINDS)
def test_dask_chunks_equal_engine_zarr(stores: dict[str, Store], kind: str, chunks: Any) -> None:
    """The dask chunks of every layout equal `engine="zarr"`'s: with
    `chunks={}`, one per stored chunk (shard), along its edges."""
    pytest.importorskip("dask")
    expected = _variables(stores[kind], "zarr", config=True, chunks=chunks)
    got = _variables(stores[kind], "rustytree", config=False, chunks=chunks)
    assert {k: v.chunks for k, v in got.items()} == {k: v.chunks for k, v in expected.items()}
    for layout, var in got.items():
        assert_same_array(var.values, expected[layout].values, layout)


@pytest.mark.parametrize(
    "chunks", [{"t": 4}, {"t": 3, "x": 2}, {"t": 1}, {"t": 5}], ids=["t4", "t3x2", "t1", "t5"]
)
@pytest.mark.parametrize("kind", KINDS)
def test_split_stored_chunks_warn_as_with_engine_zarr(
    stores: dict[str, Store], kind: str, chunks: dict[str, int]
) -> None:
    """xarray warns when the dask chunks asked for split stored chunks,
    judged by `preferred_chunks`: the warnings name the same dimensions and
    positions as with `engine="zarr"`."""
    pytest.importorskip("dask")

    def split_warnings(engine: str) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _variables(stores[kind], engine, config=engine == "zarr", chunks=chunks)
        return sorted(
            str(w.message) for w in caught if "separate the stored chunks" in str(w.message)
        )

    expected = split_warnings("zarr")
    assert split_warnings("rustytree") == expected
    if chunks == {"t": 4}:
        assert expected != []


def test_chunks_empty_follows_the_stored_chunks(stores: dict[str, Store]) -> None:
    pytest.importorskip("dask")
    got = _variables(stores["icechunk"], "rustytree", config=False, chunks={})
    assert got["plain"].chunks == ((4, 3, 1, 1, 1), (4,))
    assert got["small_first"].chunks == ((1, 5, 4), (4,))
    assert got["sharded"].chunks == ((4, 3, 1, 1, 1), (4,))
    assert got["two_dims"].chunks == ((4, 3, 1, 1, 1), (1, 3))
    assert got["regular_in_effect"].chunks == ((4, 4, 2), (4,))


@pytest.mark.parametrize(
    "layout", ["plain", "small_first", "sharded", "two_dims", "run_length", "zstd"]
)
def test_to_zarr_refuses_the_rectilinear_encoding(
    stores: dict[str, Store], tmp_path: Path, layout: str
) -> None:
    """xarray cannot write a rectilinear grid yet: `to_zarr` of the opened
    variable raises its `TypeError`, as with `engine="zarr"`, instead of
    writing a regular grid of the first chunk's shape."""
    store = stores["vanilla"]
    for engine in ("zarr", "rustytree"):
        opened, kwargs = _open_args(store, engine)
        with zarr.config.set(RECTILINEAR):
            ds = xr.open_dataset(opened, group=layout, engine=engine, **kwargs)
            with pytest.raises(TypeError, match="rectilinear"):
                ds.to_zarr(str(tmp_path / f"{engine}.zarr"), zarr_format=3, consolidated=False)


def test_to_zarr_of_a_grid_regular_in_effect_writes_it_regular(
    stores: dict[str, Store], tmp_path: Path
) -> None:
    """A grid regular in effect writes as a regular grid of the same chunk
    and shard shape, with the same codecs, as from `engine="zarr"`."""
    store = stores["vanilla"]
    written = {}
    for engine in ("zarr", "rustytree"):
        opened, kwargs = _open_args(store, engine)
        out = tmp_path / f"{engine}.zarr"
        with zarr.config.set(RECTILINEAR):
            ds = xr.open_dataset(opened, group="sharded_regular_in_effect", engine=engine, **kwargs)
            ds.to_zarr(str(out), zarr_format=3, consolidated=False)
        document = zarr.open_array(str(out / "v"), mode="r").metadata.to_dict()
        written[engine] = (document["chunk_grid"], document["codecs"], document["fill_value"])
    assert written["rustytree"] == written["zarr"]
    assert written["zarr"][0] == {"name": "regular", "configuration": {"chunk_shape": (4, 4)}}


def test_open_groups_reports_the_grid(stores: dict[str, Store]) -> None:
    store = stores["vanilla"]
    with zarr.config.set(RECTILINEAR):
        expected = xr.open_groups(store.reference, engine="zarr", consolidated=False)
    got = xr.open_groups(store.source, engine="rustytree")
    for layout in store.layouts:
        assert (
            _differences(got[f"/{layout}"]["v"].encoding, expected[f"/{layout}"]["v"].encoding)
            == []
        ), layout


def test_compact_chunk_sizes_matches_xarray() -> None:
    """`_compact_chunk_sizes` mirrors xarray's private function of the same
    name, input for input."""
    from xarray.backends.zarr import _compact_chunk_sizes

    cases = [
        (),
        ((4, 4, 2),),
        ((4, 3, 1, 1, 1), (4,)),
        ((1, 5, 4),),
        ((3, 3, 4),),
        ((10,),),
        ((),),
        ((2, 2, 2), (5, 5, 5, 1)),
        ((1,), (1, 1)),
    ]
    for sizes in cases:
        assert backend._compact_chunk_sizes(sizes) == _compact_chunk_sizes(sizes), sizes


def _regular_bounded(chunk_shape: list[int]) -> dict[str, Any]:
    """A ``zarrs.regular_bounded`` chunk grid (zarrs's own, which zarr-python
    does not read): chunks of ``chunk_shape``, the last ones bounded by the
    array's shape."""
    return {"name": "zarrs.regular_bounded", "configuration": {"chunk_shape": chunk_shape}}


@pytest.mark.parametrize(
    ("chunk_grid", "expected"),
    [
        (_rectilinear([1]), (1,)),
        (_rectilinear([7]), (7,)),
        (_regular_bounded([1]), (1,)),
        (_regular_bounded([7]), (7,)),
    ],
    ids=["bare_int_1", "bare_int_7", "regular_bounded_1", "regular_bounded_7"],
)
def test_a_grid_uniform_by_declaration_is_not_listed(
    tmp_path: Path, chunk_grid: dict[str, Any], expected: tuple[int, ...]
) -> None:
    """A dimension of 2**40 elements with chunks declared by one size opens
    and reports that size, without a list of its chunks: listing them would
    not finish, and would not fit in memory."""
    root = zarr.open_group(str(tmp_path / "huge.zarr"), mode="w", zarr_format=3)
    _put_document(root, "huge", [2**40], chunk_grid)
    tree = xr.open_datatree(str(tmp_path / "huge.zarr"), engine="rustytree")
    encoding = tree["huge"]["v"].encoding
    assert encoding["chunks"] == expected
    assert encoding["preferred_chunks"] == {"huge_0": expected[0]}
    assert encoding["shards"] is None


#: The chunks of the run-length dimension `test_a_dimension_regular_in_effect_is_not_listed`
#: opens: as a list, 8 MiB of pointers each time Python held it.
MANY_CHUNKS = 2**20


#: Run in a fresh interpreter by `_python_peaks`: opens each of the groups
#: named on the command line once to import and fill each codec setup's
#: cache, then again under `tracemalloc`, and prints the peak of what Python
#: allocated during each second open.
_PYTHON_PEAK_CHILD = """
import sys
import tracemalloc

import xarray as xr

path, groups = sys.argv[1], sys.argv[2:]
for group in groups:
    xr.open_dataset(path, group=group, engine="rustytree")
peaks = []
for group in groups:
    tracemalloc.start()
    ds = xr.open_dataset(path, group=group, engine="rustytree")
    peaks.append(tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()
    assert ds["v"].encoding["chunks"] == (100,), (group, ds["v"].encoding["chunks"])
print(*peaks)
"""


def _python_peaks(path: Path, *groups: str) -> list[int]:
    """The peak of what Python allocates (`tracemalloc`) while it opens each
    of ``groups``' variable, measured in a fresh interpreter with
    `measurement_env`, so that neither threads left by other tests nor a
    tracing already on in this process count."""
    result = subprocess.run(
        [sys.executable, "-c", _PYTHON_PEAK_CHILD, str(path), *groups],
        capture_output=True,
        env=measurement_env(),
    )
    # The child's traceback, which `check=True` would leave out of the report.
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    return [int(peak) for peak in result.stdout.split()]


@pytest.mark.parametrize(
    ("chunk_shapes", "extent"),
    [
        ([[[100, MANY_CHUNKS]]], 100 * MANY_CHUNKS),
        ([[[100, MANY_CHUNKS - 1], 50]], 100 * MANY_CHUNKS - 50),
        ([[[100, MANY_CHUNKS // 2], [100, MANY_CHUNKS // 2]]], 100 * MANY_CHUNKS),
    ],
    ids=["one_run", "last_smaller", "two_runs"],
)
def test_a_dimension_regular_in_effect_is_not_listed(
    tmp_path: Path, chunk_shapes: list, extent: int
) -> None:
    """A dimension of 2**20 chunks given by runs of one size (#218) crosses
    into Python as that one size: opening it allocates no more in Python
    than opening the same dimension on a ``regular`` grid, where a list of
    its chunks would take 8 MiB. (zarrs builds a list of its own for such a
    dimension when it opens the array, outside Python and outside our
    control; the Rust side of the bound is pinned by the unit test
    ``an_axis_regular_in_effect_is_not_listed_however_many_chunks_it_has``.)"""
    path = tmp_path / "runs.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    regular_grid = {"name": "regular", "configuration": {"chunk_shape": [100]}}
    _put_document(root, "regular", [extent], regular_grid)
    _put_document(root, "runs", [extent], _rectilinear(chunk_shapes))
    regular, runs = _python_peaks(path, "regular", "runs")
    assert runs < regular + 2**20, (runs, regular)


def test_regular_bounded_with_an_empty_dimension_opens(tmp_path: Path) -> None:
    """A ``zarrs.regular_bounded`` array with a dimension of length 0 opens,
    reported as an empty ``rectilinear`` dimension is (``(0,)``), and reads
    as empty."""
    root = zarr.open_group(str(tmp_path / "bounded.zarr"), mode="w", zarr_format=3)
    _put_document(root, "empty_dim", [0, 10], _regular_bounded([4, 4]))
    _put_document(root, "clipped", [10, 3], _regular_bounded([4, 5]))
    tree = xr.open_datatree(str(tmp_path / "bounded.zarr"), engine="rustytree")
    empty_dim = tree["empty_dim"]["v"]
    assert empty_dim.encoding["chunks"] == ((0,), 4)
    assert empty_dim.shape == (0, 10)
    assert empty_dim.values.shape == (0, 10)
    clipped = tree["clipped"]["v"]
    assert clipped.encoding["chunks"] == (4, 3)
    np.testing.assert_array_equal(clipped.values, np.zeros((10, 3), dtype=DTYPE))
