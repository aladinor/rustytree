"""Phase C eager-fetch correctness.

The Rust walk's Phase C (`src/walk.rs::should_eager_fetch`) picks the
vars that xarray's per-node CF decoders and Index construction read
anyway and pre-fetches their full contents in parallel during the
open. The Python entrypoint uses the resident numpy data directly so
those reads don't go through our lazy backend. Pre-fetched today,
within the element caps:

  - 1-D self-named numeric coords (`var.dims == [var.name]`), up to
    1 M elements. `eager_coords=False` leaves them lazy.
  - `object`-dtype (vlen `string`) scalars and self-named coords, up
    to 4096 elements, on either `eager_coords` setting.

CF time-likes (`units` containing `" since "`) stay lazy: their
datetime dtype is inferred from metadata alone
(`python/rustytree/backend.py::_metadata_only_datetime_dtype`), so
decoding them reads no chunks.

These tests exercise the predicate boundaries:

  - 1-D self-named coords are present as `"data"` on the var dict,
    holding the raw on-disk values.
  - CF time-like vars that are not self-named are absent (lazy).
  - 2-D ordinary data variables are absent (lazy fallback).
  - Variables larger than the 1 M-element cap are absent (lazy
    fallback).
  - End-to-end: opening a tree with time vars triggers zero calls
    through `RustyBackendArray._raw_indexing_method` for the
    self-named coord (pre-fetched) or the time var (its dtype comes
    from metadata).
  - `eager_coords=False` drops `"data"` only from numeric self-named
    coords, on both walkers: `object`-dtype scalars and coords keep
    it, fixed-width (`<U`) coords carry it on neither setting, and a
    lazy coord still reads the right values through its handle.
"""

from __future__ import annotations

from pathlib import Path

import icechunk
import numpy as np
import pytest
from conftest import vars_by_name
import xarray as xr
import zarr
from rustytree._rustytree import open_datatree


@pytest.fixture
def time_zarr_store(tmp_path: Path) -> Path:
    """Vanilla v3 store with a self-named 1-D dim coord, a CF time-like
    var (not self-named), and an ordinary 2-D data var.

    Layout::

        store.zarr/                                attrs: {"title": "tz"}
            x       (x=4)         float64          self-named dim coord
            time    (m=3)         int64            units="seconds since 2020-01-01"
            grid    (x=4, m=3)    float64          ordinary 2-D data var
    """
    path = tmp_path / "store.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    root.attrs["title"] = "tz"

    # Self-named 1-D dim coord (var name == only dim name).
    x = root.create_array("x", shape=(4,), dtype="float64", chunks=(4,), dimension_names=("x",))
    x[:] = np.array([0.0, 1.0, 2.0, 3.0])

    # CF time-like, not self-named. Stays lazy: its dtype comes from metadata.
    t = root.create_array("time", shape=(3,), dtype="int64", chunks=(3,), dimension_names=("m",))
    t[:] = np.array([100, 200, 300])
    t.attrs["units"] = "seconds since 2020-01-01"
    t.attrs["calendar"] = "proleptic_gregorian"

    # 2-D ordinary data var. Should stay lazy.
    g = root.create_array(
        "grid",
        shape=(4, 3),
        dtype="float64",
        chunks=(4, 3),
        dimension_names=("x", "m"),
    )
    g[:] = np.arange(12, dtype=np.float64).reshape(4, 3)

    return path


def test_eager_predicate_self_named_dim_coord(time_zarr_store: Path) -> None:
    """Self-named 1-D dim coords must carry `data` — they're what xarray's
    `_maybe_create_default_indexes` reads in its post-pass to build
    pandas Index objects, and pre-fetching them in parallel from Rust
    avoids the N×serial RTT cold-cache cost."""
    tree = open_datatree(str(time_zarr_store))
    by_name = vars_by_name(tree)

    assert "data" in by_name["x"], "self-named 1-D coord should be eager-fetched"
    assert by_name["x"]["data"].shape == (4,)
    np.testing.assert_array_equal(by_name["x"]["data"], np.array([0.0, 1.0, 2.0, 3.0]))


def test_eager_predicate_skips_cf_time_like(time_zarr_store: Path) -> None:
    """CF time-likes (not self-named) stay LAZY — the metadata-only
    datetime patch in `backend.py` infers their dtype without reading
    any chunks, so we don't need to materialise them up front. Pulling
    them eagerly would over-fetch on radar repos where time arrays are
    multi-MB per node."""
    tree = open_datatree(str(time_zarr_store))
    by_name = vars_by_name(tree)
    assert "data" not in by_name["time"], (
        "CF time-likes must stay lazy; metadata-only datetime decode handles them"
    )


def test_eager_predicate_skips_ordinary_data_var(time_zarr_store: Path) -> None:
    """2-D ordinary data variable must remain lazy."""
    tree = open_datatree(str(time_zarr_store))
    by_name = vars_by_name(tree)
    assert "data" not in by_name["grid"], "2-D data var should stay lazy (no `data` key)"


def test_eager_data_round_trip(time_zarr_store: Path) -> None:
    """Eager-fetched arrays carry the *raw* on-disk values (no CF
    decoding yet). CF decoding happens later in the Python entrypoint
    via `decode_cf_variables`."""
    tree = open_datatree(str(time_zarr_store))
    by_name = vars_by_name(tree)
    ref_undecoded = xr.open_zarr(time_zarr_store, consolidated=False, decode_times=False)

    np.testing.assert_array_equal(by_name["x"]["data"], ref_undecoded["x"].values)


def test_oversized_coord_stays_lazy(tmp_path: Path) -> None:
    """A self-named 1-D coord larger than 1 M elements must NOT be
    eager-fetched — coverage of the size cap. Two-million-long int8
    is 2 MB, cheap to allocate but past the 1 << 20 element cap, so
    it stays lazy."""
    path = tmp_path / "big.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    big_n = 2_000_000
    arr = root.create_array(
        "big",
        shape=(big_n,),
        dtype="int8",
        chunks=(big_n,),
        dimension_names=("n",),
    )
    arr[:] = np.zeros((big_n,), dtype=np.int8)

    tree = open_datatree(str(path))
    by_name = vars_by_name(tree)
    assert "data" not in by_name["big"], (
        f"vars with > 1 M elements should stay lazy; got `data` of shape "
        f"{by_name['big']['data'].shape if 'data' in by_name['big'] else None}"
    )


def test_engine_rustytree_does_not_trigger_reads_for_eager_vars(
    time_zarr_store: Path, track_raw_indexing_calls: list[tuple]
) -> None:
    """End-to-end: opening via `engine="rustytree"` must NOT read `x`
    or `time` through the lazy backend. We track which
    `RustyBackendArray` instances saw a `_raw_indexing_method` call and
    check that `x` (pre-fetched) and `time` (lazy, but its datetime
    dtype comes from metadata, so decoding reads no chunks) saw zero
    calls. Lazy vars (`grid`) may or may not get touched by xarray
    internals — we don't pin that.
    """
    dt = xr.open_datatree(str(time_zarr_store), engine="rustytree")

    # `x` was pre-fetched as numpy data inline; `time` decodes from
    # metadata alone. Neither needs a backend call.
    np.testing.assert_array_equal(dt["x"].values, np.array([0.0, 1.0, 2.0, 3.0]))
    assert "time" in dt.dataset.coords or "time" in dt.dataset.data_vars

    # No lazy read should have happened against a 1-D float64 (`x`) or
    # 1-D int64 (`time`); only the 2-D float64 (`grid`) is allowed.
    eager_shapes = {((4,), "float64"), ((3,), "int64")}
    for shape, dtype in track_raw_indexing_calls:
        assert (shape, dtype.name) not in eager_shapes, (
            f"unexpected lazy read on eager-fetched var: shape={shape} dtype={dtype.name}"
        )


# --------------------------------------------------------------------------
# `eager_coords=False` (issue #101): skip the numeric-coord pre-fetch
# --------------------------------------------------------------------------


def _write_object_scalar_layout(root: zarr.Group) -> None:
    """A self-named numeric coord `x` beside a 0-D `object`-dtype scalar
    `mode` (vlen `string`, the `sweep_mode` shape)."""
    root.create_array("x", shape=(4,), dtype="float64", dimension_names=("x",))[:] = np.arange(4.0)
    root.create_array("mode", shape=(), dtype="string")[()] = "azimuth_surveillance"


@pytest.fixture
def object_scalar_zarr_store(tmp_path: Path) -> Path:
    """Vanilla v3 store with the `_write_object_scalar_layout` layout."""
    path = tmp_path / "object_scalar.zarr"
    _write_object_scalar_layout(zarr.create_group(store=str(path), zarr_format=3))
    return path


@pytest.fixture
def object_scalar_icechunk_repo(tmp_path: Path) -> Path:
    """Icechunk repo with the `_write_object_scalar_layout` layout."""
    path = tmp_path / "object_scalar_repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    _write_object_scalar_layout(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("init")
    return path


def test_eager_coords_false_leaves_numeric_coord_lazy(time_zarr_store: Path) -> None:
    """`eager_coords=False` drops the self-named numeric coord's `data`; the
    default and an explicit `True` keep it."""
    lazy = vars_by_name(open_datatree(str(time_zarr_store), eager_coords=False))
    assert "data" not in lazy["x"], "eager_coords=False must leave numeric coords lazy"

    for tree in (
        open_datatree(str(time_zarr_store)),
        open_datatree(str(time_zarr_store), eager_coords=True),
    ):
        by_name = vars_by_name(tree)
        assert "data" in by_name["x"], "the default must still pre-fetch numeric coords"
        np.testing.assert_array_equal(by_name["x"]["data"], np.array([0.0, 1.0, 2.0, 3.0]))


def _write_mixed_layout(root: zarr.Group) -> None:
    """Two groups mixing every var kind the eager predicate tells apart.

    Layout::

        /           x (x=4) float64 coord, mode () vlen string,
                    temp (x=4) float64 data var, n () int64 scalar
        /sweep_0    azimuth (azimuth=8) float32 coord, range (range=16) int32
                    coord, label (label=3) vlen string coord, lab (lab=3) <U4
                    coord, dbz (azimuth=8, range=16) float32 data var
    """
    root.create_array("x", shape=(4,), dtype="float64", dimension_names=("x",))[:] = np.arange(4.0)
    root.create_array("mode", shape=(), dtype="string")[()] = "azimuth_surveillance"
    root.create_array("temp", shape=(4,), dtype="float64", dimension_names=("x",))[:] = 1.0
    root.create_array("n", shape=(), dtype="int64")[()] = 7
    sweep = root.create_group("sweep_0")
    sweep.create_array("azimuth", shape=(8,), dtype="float32", dimension_names=("azimuth",))[:] = (
        np.arange(8, dtype=np.float32)
    )
    sweep.create_array("range", shape=(16,), dtype="int32", dimension_names=("range",))[:] = (
        np.arange(16, dtype=np.int32)
    )
    sweep.create_array("label", shape=(3,), dtype="string", dimension_names=("label",))[:] = (
        np.array(["a", "bb", "ccc"], dtype=object)
    )
    sweep.create_array("lab", shape=(3,), dtype="<U4", dimension_names=("lab",))[:] = np.array(
        ["a", "bb", "ccc"]
    )
    dbz = sweep.create_array(
        "dbz", shape=(8, 16), dtype="float32", dimension_names=("azimuth", "range")
    )
    dbz[:] = 0.0


# Vars that carry `"data"` per group, pinned to the behaviour before #101:
# numeric and vlen-string self-named coords plus the vlen-string scalar.
# Fixed-width `<U` coords, plain data vars and numeric scalars stay lazy.
_EAGER_BY_DEFAULT = {"/": {"x", "mode"}, "/sweep_0": {"azimuth", "range", "label"}}
_EAGER_WITHOUT_COORDS = {"/": {"mode"}, "/sweep_0": {"label"}}


@pytest.mark.parametrize("walker", ["zarr", "icechunk"])
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, _EAGER_BY_DEFAULT),
        ({"eager_coords": True}, _EAGER_BY_DEFAULT),
        ({"eager_coords": False}, _EAGER_WITHOUT_COORDS),
    ],
    ids=["default", "true", "false"],
)
def test_eager_coords_data_keys_per_group(
    tmp_path: Path, walker: str, kwargs: dict[str, bool], expected: dict[str, set[str]]
) -> None:
    """The default and `eager_coords=True` keep the pinned set of
    eager-fetched vars in every group; `False` drops only the numeric
    self-named coords. Checked on both walkers."""
    if walker == "zarr":
        path = tmp_path / "mixed.zarr"
        _write_mixed_layout(zarr.create_group(store=str(path), zarr_format=3))
    else:
        path = tmp_path / "mixed_repo"
        repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
        session = repo.writable_session("main")
        _write_mixed_layout(zarr.create_group(store=session.store, zarr_format=3))
        session.commit("init")

    tree = open_datatree(str(path), **kwargs)
    got = {group: {v["name"] for v in node["vars"] if "data" in v} for group, node in tree.items()}
    assert got == expected


@pytest.mark.parametrize("fixture", ["object_scalar_zarr_store", "object_scalar_icechunk_repo"])
def test_eager_coords_false_still_fetches_object_scalar(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    """`object`-dtype scalars stay eager under `eager_coords=False` on both
    walkers, because xarray's CF decode samples them at open anyway."""
    path = request.getfixturevalue(fixture)
    by_name = vars_by_name(open_datatree(str(path), eager_coords=False))
    assert "data" in by_name["mode"], "object-dtype scalar must still be pre-fetched"
    assert str(np.asarray(by_name["mode"]["data"]).item()) == "azimuth_surveillance"
    assert "data" not in by_name["x"], "numeric coord must stay lazy"


def test_eager_coords_false_icechunk_walker(multilevel_icechunk_repo: Path) -> None:
    """The icechunk snapshot walker honours the switch the same way."""
    lazy = vars_by_name(open_datatree(str(multilevel_icechunk_repo), eager_coords=False))
    assert "data" not in lazy["x"]

    default = vars_by_name(open_datatree(str(multilevel_icechunk_repo)))
    assert "data" in default["x"]
    np.testing.assert_array_equal(default["x"]["data"], np.arange(4, dtype=np.float64))


def test_eager_coords_false_lazy_read_returns_values(time_zarr_store: Path) -> None:
    """The un-fetched coord still reads the right values through its handle."""
    var = vars_by_name(open_datatree(str(time_zarr_store), eager_coords=False))["x"]
    assert "data" not in var
    out = var["handle"].read_subset([(0, 4)])
    np.testing.assert_array_equal(out, np.array([0.0, 1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(var["handle"].read_subset([(1, 3)]), np.array([1.0, 2.0]))
