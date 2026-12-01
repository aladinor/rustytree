"""``chunks={}`` correctness via `Variable.encoding["preferred_chunks"]`.

xarray's chunking pass reads `Variable.encoding["preferred_chunks"]`
to decide dask chunk shapes when the user passes `chunks={}` to
``xr.open_datatree``. Without it the pass collapses to a single
chunk per dim, which is wrong for any array that actually has chunks
on disk (e.g. radar data with `(1, azimuth, range)` chunks in a
multi-time arrays).

This module verifies:
  - `ZarrsArrayHandle.chunks` exposes the on-disk chunk shape.
  - `_node_to_dataset` populates `var.encoding["chunks"]` (tuple) and
    `var.encoding["preferred_chunks"]` (dim->size dict) for every var.
  - End-to-end via `xr.open_datatree(..., chunks={})` produces dask
    arrays whose chunks match the on-disk shape — multi-chunk along
    chunked dimensions, not one big chunk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import vars_by_name

from rustytree._rustytree import open_datatree


@pytest.fixture
def chunked_zarr_store(tmp_path: Path) -> Path:
    """Vanilla v3 store with non-trivial chunk layout.

    Layout::

        store.zarr/
            t       shape=(8,)        chunks=(4,)        — coord
            field   shape=(8, 12, 6)  chunks=(1, 12, 6)  — multi-chunk along t
    """
    path = tmp_path / "chunked.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)

    t = root.create_array("t", shape=(8,), dtype="int64", chunks=(4,), dimension_names=("t",))
    t[:] = np.arange(8, dtype=np.int64)

    field = root.create_array(
        "field",
        shape=(8, 12, 6),
        dtype="float32",
        chunks=(1, 12, 6),
        dimension_names=("t", "y", "x"),
    )
    field[:] = np.arange(8 * 12 * 6, dtype=np.float32).reshape(8, 12, 6)
    return path


def test_handle_exposes_chunks(chunked_zarr_store: Path) -> None:
    tree = open_datatree(str(chunked_zarr_store))
    by_name = vars_by_name(tree)
    assert tuple(by_name["t"]["handle"].chunks) == (4,)
    assert tuple(by_name["field"]["handle"].chunks) == (1, 12, 6)


def test_variable_encoding_carries_preferred_chunks(chunked_zarr_store: Path) -> None:
    """End-to-end via xarray entrypoint: every Variable's encoding
    includes `chunks` (tuple) and `preferred_chunks` (dim->size dict)
    matching the on-disk chunk shape."""
    dt = xr.open_datatree(str(chunked_zarr_store), engine="rustytree")

    field = dt["/"].dataset["field"]
    assert field.encoding["chunks"] == (1, 12, 6)
    assert field.encoding["preferred_chunks"] == {"t": 1, "y": 12, "x": 6}

    t = dt["/"].dataset["t"]
    assert t.encoding["chunks"] == (4,)
    assert t.encoding["preferred_chunks"] == {"t": 4}


def test_chunks_empty_uses_preferred(chunked_zarr_store: Path) -> None:
    """With `chunks={}`, dask should chunk according to the on-disk
    shape — so `field` (chunks=(1,12,6) over shape (8,12,6)) gets
    8 chunks along t, not a single big chunk."""
    pytest.importorskip("dask")
    dt = xr.open_datatree(str(chunked_zarr_store), engine="rustytree", chunks={})
    field = dt["/"].dataset["field"]
    # field.chunks is a tuple of tuples, one per dim, of chunk lengths
    assert field.chunks == ((1, 1, 1, 1, 1, 1, 1, 1), (12,), (6,))


def test_chunks_empty_round_trips_values(chunked_zarr_store: Path) -> None:
    """Materialise via dask and verify values match the underlying
    numpy round-trip."""
    pytest.importorskip("dask")
    dt = xr.open_datatree(str(chunked_zarr_store), engine="rustytree", chunks={})
    actual = dt["/"].dataset["field"].values
    expected = np.arange(8 * 12 * 6, dtype=np.float32).reshape(8, 12, 6)
    np.testing.assert_array_equal(actual, expected)


# ---- empty selections (issue #65) ----

#: Values of the 2-D ragged arrays `g` (float64) and `s` (vlen `string`) in
#: `ragged_zarr_store`: shape (7, 5) over chunks (3, 2), so both axes are
#: ragged and multi-chunk.
_RAGGED_G = np.arange(35, dtype=np.float64).reshape(7, 5)
_RAGGED_S = np.array([[f"r{i}c{j}" for j in range(5)] for i in range(7)], dtype=object)


@pytest.fixture(scope="module")
def ragged_zarr_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Store whose shape is NOT a multiple of its chunk shape.

    The ragged final chunk is what made an empty read at the very end of
    the array panic rather than merely return the wrong length. The
    stepped-selection tests (issue #110) use `g` and `s`.
    """
    path = tmp_path_factory.mktemp("ragged") / "ragged.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    v = root.create_array("v", shape=(13,), dtype="float64", chunks=(4,), dimension_names=("n",))
    v[:] = np.arange(13, dtype=np.float64)
    # Self-named dim coord over the same ragged dim. The walk pre-fetches
    # these (`should_eager_fetch`), so it is served from `var["data"]`
    # and never calls `read_subset` -- the eager and lazy halves must
    # still agree on length for an empty selection.
    n = root.create_array("n", shape=(13,), dtype="int64", chunks=(4,), dimension_names=("n",))
    n[:] = np.arange(13, dtype=np.int64)
    c = root.create_array(
        "c", shape=(5, 4, 3), dtype="float32", chunks=(2, 3, 2), dimension_names=("z", "cy", "cx")
    )
    c[:] = np.arange(60, dtype=np.float32).reshape(5, 4, 3)
    for name, dtype, values in (("g", "float64", _RAGGED_G), ("s", "string", _RAGGED_S)):
        root.create_array(
            name, shape=(7, 5), dtype=dtype, chunks=(3, 2), dimension_names=("y", "x")
        )[:] = values
    return path


@pytest.mark.parametrize("start", [0, 1, 4, 5, 11, 12, 13])
def test_empty_selection_returns_no_elements(ragged_zarr_store: Path, start: int) -> None:
    """`read_subset` with `start == stop` must yield zero elements.

    Regression test for #65. Offsets that are not a multiple of the
    chunk size (1, 5, 11, 13) used to return one bogus element; `13` --
    the end of the ragged final chunk -- raised `PanicException`, which
    derives from `BaseException` and so slips past `except Exception`.
    """
    tree = open_datatree(str(ragged_zarr_store))
    handle = vars_by_name(tree)["v"]["handle"]
    out = handle.read_subset([(start, start)])
    assert len(out) == 0
    assert out.dtype == np.float64


@pytest.mark.parametrize(
    ("var", "sel"),
    [
        # 1-D, ragged (shape 13 / chunks 4).
        ("v", {"n": slice(1, 1)}),  # unaligned offset: used to return 1 element
        ("v", {"n": slice(13, 13)}),  # end of the ragged chunk: used to panic
        ("v", {"n": slice(0, 0)}),
        ("v", {"n": slice(5, 3)}),  # reversed: empty for numpy, must not raise
        ("v", {"n": slice(2, 5)}),  # non-empty control
        # Eagerly pre-fetched self-named dim coord over the same dim. The
        # walk serves this from `var["data"]`, never `read_subset`, so the
        # eager and lazy halves must agree on length.
        ("n", {"n": slice(1, 1)}),
        ("n", {"n": slice(13, 13)}),
        # 2-D, both axes ragged (7x5 / chunks 3x2).
        ("g", {"y": slice(1, 1)}),
        ("g", {"x": slice(3, 3)}),
        ("g", {"y": slice(1, 1), "x": slice(2, 4)}),
        ("g", {"y": slice(7, 7)}),
        ("g", {"y": slice(1, 1), "x": slice(3, 3)}),  # every axis empty
        ("g", {"y": slice(5, 2)}),  # reversed
        ("g", {"y": slice(1, 4), "x": slice(1, 4)}),  # non-empty control
        # 3-D exercises the per-axis stride arithmetic; reading a 3-D
        # array whole takes the identity fast path and never does.
        ("c", {"z": slice(1, 1)}),
        ("c", {"cx": slice(3, 3)}),
        ("c", {"z": slice(1, 1), "cy": slice(1, 3), "cx": slice(1, 3)}),
        ("c", {"z": slice(1, 4), "cy": slice(1, 3), "cx": slice(1, 3)}),  # control
    ],
)
def test_selection_matches_zarr_engine(ragged_zarr_store: Path, var: str, sel: dict) -> None:
    """Empty (and control non-empty) selections must match `engine="zarr"`."""
    rusty = xr.open_dataset(str(ragged_zarr_store), engine="rustytree")
    zarr_ds = xr.open_dataset(str(ragged_zarr_store), engine="zarr", consolidated=False)
    np.testing.assert_array_equal(
        getattr(rusty, var).isel(**sel).values, getattr(zarr_ds, var).isel(**sel).values
    )


def test_empty_selection_does_not_fetch_the_chunk(tmp_path: Path) -> None:
    """The short-circuit's whole point is skipping the read.

    Truncate the ragged final chunk on disk: an empty selection landing
    in it must still succeed (nothing is fetched), while a one-element
    read of the same chunk must fail. `read_selection` answers an empty
    request before it looks up any chunk, so the corrupt chunk is never
    fetched; a read that reached the store would fetch it and raise.
    """
    path = tmp_path / "corrupt.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    v = root.create_array(
        "v", shape=(13,), dtype="float64", chunks=(4,), dimension_names=("n",), compressors=None
    )
    v[:] = np.arange(13, dtype=np.float64)
    (path / "v" / "c" / "3").write_bytes(b"\x00\x00")  # truncate chunk 3 (elements 12..13)

    handle = vars_by_name(open_datatree(str(path)))["v"]["handle"]
    assert len(handle.read_subset([(13, 13)])) == 0
    assert len(handle.read_subset([(12, 12)])) == 0
    with pytest.raises(ValueError, match="zarrs read failed"):
        handle.read_subset([(12, 13)])


def test_read_subset_still_validates_ranges(ragged_zarr_store: Path) -> None:
    """The short-circuit sits *after* validation; hoisting it above would
    silently turn these into empty successes."""
    handle = vars_by_name(open_datatree(str(ragged_zarr_store)))["v"]["handle"]
    with pytest.raises(IndexError, match="exceeds dim size"):
        handle.read_subset([(14, 14)])
    with pytest.raises(IndexError, match="expected 1 ranges"):
        handle.read_subset([])
    with pytest.raises(ValueError, match="start 5 > stop 3"):
        handle.read_subset([(5, 3)])


def test_empty_fancy_index_matches_zarr_engine(ragged_zarr_store: Path) -> None:
    """Empty *fancy* indexes (`isel(n=[])`, all-False masks) match
    `engine="zarr"` -- a different mechanism from the empty *slices* fixed
    here. Needs xarray >= 2026.9.0: older versions fail inside xarray's
    indexer decomposition at `IndexingSupport.BASIC`."""
    rusty = xr.open_dataset(str(ragged_zarr_store), engine="rustytree")
    zarr_ds = xr.open_dataset(str(ragged_zarr_store), engine="zarr", consolidated=False)
    sel = {"n": np.array([], dtype=np.intp)}
    np.testing.assert_array_equal(rusty.v.isel(**sel).values, zarr_ds.v.isel(**sel).values)


# ---- stepped selections (issue #110) ----

#: Stepped slices for the acceptance criteria: steps 2, 3, -1, -2 and a step
#: larger than either dimension, with and without explicit start and stop,
#: plus a positive-step empty one. The empty one starts inside a chunk on
#: both axes so that it reaches the backend on a `chunks={}` open too: there
#: an empty slice starting on a chunk boundary or at the end of the axis is
#: answered by dask without a backend call.
_STEPPED_SLICES = [
    slice(None, None, 2),
    slice(None, None, 3),
    slice(None, None, -1),
    slice(None, None, -2),
    slice(None, None, 10),
    slice(None, None, -10),
    slice(1, 6, 2),
    slice(5, 0, -2),
    slice(-2, None, -3),
    slice(1, None, 3),
    slice(1, 0, 2),  # empty
]

#: Negative-step empty slices. Only reachable by calling
#: `_raw_indexing_method` directly or through dask: on a default open,
#: xarray 2026.9's `_decompose_slice` raises `IndexError` on them for every
#: engine, `engine="zarr"` included, before any backend is reached.
_EMPTY_NEGATIVE_SLICES = [slice(0, 5, -2), slice(2, 2, -1)]


def _placements(sl: slice) -> list[dict[str, slice | int]]:
    """`sl` on the first axis, on the later axis, and each combined with an
    integer indexer on the other axis."""
    return [{"y": sl}, {"x": sl}, {"y": sl, "x": 1}, {"y": 2, "x": sl}]


@pytest.mark.parametrize("chunks", [None, {}], ids=["lazy", "chunks={}"])
@pytest.mark.parametrize("var", ["g", "s"])
@pytest.mark.parametrize(
    "sel",
    [p for sl in _STEPPED_SLICES for p in _placements(sl)],
    ids=lambda sel: ",".join(f"{k}={v}" for k, v in sel.items()),
)
def test_stepped_selection_matches_zarr_engine(
    ragged_zarr_store: Path, var: str, sel: dict, chunks: dict | None
) -> None:
    """`isel` with a non-unit step returns what `engine="zarr"` returns
    (values, shape and dtype), on a default and on a `chunks={}` open."""
    if chunks is not None:
        pytest.importorskip("dask")
    rusty = xr.open_dataset(str(ragged_zarr_store), engine="rustytree", chunks=chunks)
    ref = xr.open_dataset(str(ragged_zarr_store), engine="zarr", consolidated=False, chunks=chunks)
    actual = rusty[var].isel(**sel).values
    expected = ref[var].isel(**sel).values
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("chunks", [None, {}], ids=["lazy", "chunks={}"])
def test_issue_110_selections_match_zarr_engine(
    ragged_zarr_store: Path, chunks: dict | None
) -> None:
    """The selections reported in #110: `isel` with step 2 and -1, `thin`,
    and `[::2]` on the DataArray."""
    if chunks is not None:
        pytest.importorskip("dask")
    rusty = xr.open_dataset(str(ragged_zarr_store), engine="rustytree", chunks=chunks)
    ref = xr.open_dataset(str(ragged_zarr_store), engine="zarr", consolidated=False, chunks=chunks)
    for select in (
        lambda ds: ds["g"].isel(y=slice(None, None, 2)),
        lambda ds: ds["g"].isel(y=slice(None, None, -1)),
        lambda ds: ds["g"].thin(y=3),
        lambda ds: ds["g"][::2],
    ):
        np.testing.assert_array_equal(select(rusty).values, select(ref).values)


@pytest.mark.parametrize("var", ["g", "s"])
@pytest.mark.parametrize(
    "key",
    [
        k
        for sl in _STEPPED_SLICES + _EMPTY_NEGATIVE_SLICES
        for k in ((sl, slice(None)), (slice(None), sl), (sl, 1), (2, sl))
    ],
    ids=str,
)
def test_raw_indexing_matches_numpy(ragged_zarr_store: Path, var: str, key: tuple) -> None:
    """`_raw_indexing_method` itself matches NumPy slicing of the full array,
    including the negative steps xarray normally rewrites before calling it."""
    from rustytree._array import RustyBackendArray

    arr = RustyBackendArray(vars_by_name(open_datatree(str(ragged_zarr_store)))[var]["handle"])
    full = _RAGGED_G if var == "g" else _RAGGED_S
    actual = arr._raw_indexing_method(key)
    expected = full[key]
    assert actual.shape == expected.shape
    assert actual.dtype == arr._read_dtype
    np.testing.assert_array_equal(actual, expected)


class _RecordingHandle:
    """Wrap a `ZarrsArrayHandle`, recording the ranges, the steps (`None`
    when not passed) and the returned array of each `read_subset`."""

    def __init__(self, handle: object) -> None:
        self._handle = handle
        self.reads: list[list[tuple[int, int]]] = []
        self.steps: list[list[int] | None] = []
        self.results: list[np.ndarray] = []

    def read_subset(
        self, ranges: list[tuple[int, int]], steps: list[int] | None = None
    ) -> np.ndarray:
        self.reads.append(list(ranges))
        self.steps.append(None if steps is None else list(steps))
        out = self._handle.read_subset(ranges, steps)
        self.results.append(out)
        return out


@pytest.mark.parametrize(
    ("key", "expected_ranges", "expected_steps"),
    [
        ((slice(1, 6, 2), slice(None)), [(1, 6), (0, 5)], [2, 1]),  # positions 1, 3, 5
        ((slice(5, 0, -2), slice(None)), [(1, 6), (0, 5)], [2, 1]),  # positions 5, 3, 1
        ((slice(None, None, 3), 4), [(0, 7), (4, 5)], [3, 1]),  # positions 0, 3, 6
        # Step past the dim: position 0 only, read as a unit-step slab.
        ((2, slice(None, None, 10)), [(2, 3), (0, 1)], None),
        ((slice(None, None, -10), slice(1, 4)), [(6, 7), (1, 4)], None),  # position 6
        ((slice(5, 0, 2), slice(None)), [(0, 0), (0, 5)], None),  # empty
    ],
)
def test_stepped_read_covers_only_the_selected_span(
    ragged_zarr_store: Path,
    key: tuple,
    expected_ranges: list[tuple[int, int]],
    expected_steps: list[int] | None,
) -> None:
    """One `read_subset` per selection, from the lowest to the highest
    selected position with the step's magnitude -- never one read per
    element. A selection of at most one position per axis is a plain slab
    read (#118)."""
    from rustytree._array import RustyBackendArray

    arr = RustyBackendArray(vars_by_name(open_datatree(str(ragged_zarr_store)))["g"]["handle"])
    recorder = _RecordingHandle(arr._handle)
    arr._handle = recorder
    np.testing.assert_array_equal(arr._raw_indexing_method(key), _RAGGED_G[key])
    assert recorder.reads == [expected_ranges]
    assert recorder.steps == [expected_steps]


@pytest.mark.parametrize("var", ["g", "s"])
@pytest.mark.parametrize(
    "key",
    [
        (slice(None, None, 2), slice(None)),
        (slice(None), slice(None, None, -2)),
        (slice(1, 6, 2), 1),
        (2, slice(None, None, 3)),
    ],
    ids=str,
)
def test_stepped_result_does_not_keep_the_read_alive(
    ragged_zarr_store: Path, var: str, key: tuple
) -> None:
    """A stepped read holds only the selected positions (#118), so a result
    that is a view of it keeps no gap alive: the read is exactly as large as
    the result."""
    from rustytree._array import RustyBackendArray

    arr = RustyBackendArray(vars_by_name(open_datatree(str(ragged_zarr_store)))[var]["handle"])
    recorder = _RecordingHandle(arr._handle)
    arr._handle = recorder
    out = arr._raw_indexing_method(key)
    (read,) = recorder.results
    assert read.size == out.size


@pytest.mark.parametrize("chunks", [None, {}], ids=["lazy", "chunks={}"])
def test_empty_stepped_selection_reads_nothing(
    tmp_path: Path, track_raw_indexing_calls: list[tuple], chunks: dict | None
) -> None:
    """An empty stepped selection reaches the lazy backend (the
    `track_raw_indexing_calls` fixture sees it) but fetches no chunk: every
    chunk on disk is corrupt, so any actual read would raise."""
    if chunks is not None:
        pytest.importorskip("dask")
    path = tmp_path / "corrupt.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    v = root.create_array(
        "v", shape=(6,), dtype="float64", chunks=(2,), dimension_names=("n",), compressors=None
    )
    v[:] = np.arange(6, dtype=np.float64)
    for chunk in (path / "v" / "c").iterdir():
        chunk.write_bytes(b"\x00\x00")

    ds = xr.open_dataset(str(path), engine="rustytree", chunks=chunks)
    out = ds["v"].isel(n=slice(5, 0, 2)).values
    assert out.shape == (0,)
    assert out.dtype == np.float64
    assert track_raw_indexing_calls, "the selection never reached the lazy backend"
    # Control: a non-empty stepped read of the same store does hit the
    # corrupt chunks, so the empty one above really fetched nothing.
    with pytest.raises(ValueError, match="zarrs read failed"):
        ds["v"].isel(n=slice(None, None, 2)).values
