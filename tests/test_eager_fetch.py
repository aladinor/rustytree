"""Phase C eager-fetch correctness.

The Rust walk's Phase C (`src/walk.rs::should_eager_fetch`) picks the
vars that xarray's Index construction reads anyway and pre-fetches their
full contents in parallel during the open. The Python entrypoint uses
the resident numpy data directly so those reads don't go through our
lazy backend. Pre-fetched today, within the element caps, and only while
`eager_coords` is true (`lazy_indexes=True` sets it false):

  - 1-D self-named numeric coords (`var.dims == [var.name]`), up to
    1 M elements.
  - 1-D self-named vlen `string` coords, up to 4096 elements and 8 MiB.

No other vlen `string` var (a scalar or a data var) is pre-fetched on
either setting (issue #119): it is declared `StringDType`, as with
`engine="zarr"`, so xarray's open-time check for cftime dates, which
samples `object`-dtype variables only, never reads it. A var named in
`drop_variables` is never pre-fetched, and neither is anything in a group
the `group_filter` post-filter drops.

CF time-likes (`units` containing `" since "`) stay lazy: default time
decoding infers their datetime dtype from metadata alone (xarray's
`CFDatetimeCoder(infer_dtype="metadata")`, passed by
`python/rustytree/backend.py::_time_decoding`), so decoding them reads no
chunks.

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
  - `eager_coords=False` drops `"data"` from every self-named coord, on
    both walkers; vlen `string` scalars and fixed-width (`<U`) coords
    carry it on neither setting, and a lazy coord still reads the right
    values through its handle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
    """CF time-likes (not self-named) stay LAZY — default time decoding
    infers their dtype from metadata without reading any chunks
    (`backend._time_decoding`), so we don't need to materialise them up
    front. Pulling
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
    """A self-named numeric coord `x` beside a 0-D vlen `string` scalar
    `mode`."""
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


# Vars that carry `"data"` per group: numeric and vlen-string self-named
# coords, by default only. The vlen-string scalar (issue #119), fixed-width
# `<U` coords, plain data vars and numeric scalars stay lazy.
_EAGER_BY_DEFAULT = {"/": {"x"}, "/sweep_0": {"azimuth", "range", "label"}}
_EAGER_WITHOUT_COORDS: dict[str, set[str]] = {"/": set(), "/sweep_0": set()}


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
    eager-fetched vars in every group; `False` drops every self-named
    coord. Checked on both walkers."""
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
def test_vlen_string_scalar_is_never_prefetched(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    """A vlen `string` scalar is pre-fetched on neither `eager_coords`
    setting, on both walkers (issue #119): it is declared `StringDType`, so
    xarray's CF decode does not sample it at open."""
    path = request.getfixturevalue(fixture)
    for eager_coords in (True, False):
        by_name = vars_by_name(open_datatree(str(path), eager_coords=eager_coords))
        assert "data" not in by_name["mode"], "vlen string scalar must stay lazy"
        assert by_name["mode"]["handle"].dtype == "T"
        assert ("data" in by_name["x"]) is eager_coords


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


# --------------------------------------------------------------------------
# issue #119 (P8): nothing the result drops is pre-fetched
# --------------------------------------------------------------------------


def _prefetched(tree: dict) -> dict[str, set[str]]:
    """The vars that carry `"data"`, per group."""
    return {path: {v["name"] for v in node["vars"] if "data" in v} for path, node in tree.items()}


@pytest.mark.parametrize("walker", ["zarr", "icechunk"])
@pytest.mark.parametrize(
    "drop_variables", [["x", "label"], ("label", "x", "absent")], ids=["list", "tuple"]
)
def test_dropped_variables_are_not_prefetched(
    tmp_path: Path, walker: str, drop_variables: list[str] | tuple[str, ...]
) -> None:
    """A var named in `drop_variables` is never pre-fetched, in any group, on
    both walkers; the others are, as without it."""
    if walker == "zarr":
        path = tmp_path / "mixed.zarr"
        _write_mixed_layout(zarr.create_group(store=str(path), zarr_format=3))
    else:
        path = tmp_path / "mixed_repo"
        repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
        session = repo.writable_session("main")
        _write_mixed_layout(zarr.create_group(store=session.store, zarr_format=3))
        session.commit("init")

    got = _prefetched(open_datatree(str(path), drop_variables=list(drop_variables)))
    assert got == {"/": set(), "/sweep_0": {"azimuth", "range"}}
    # Dropped vars are still listed: xarray drops them itself.
    assert "x" in vars_by_name(open_datatree(str(path), drop_variables=["x"]))


# Each case makes its `drop_variables` afresh, so a one-shot iterable is new
# for every open: a name, collections, None, and one-shot iterables (a
# generator, `iter(list)`, `map`) naming a var of each group.
_DROP_CASES: dict[str, tuple[Any, set[str]]] = {
    # More than one character, so splitting a name into characters fails.
    "str": (lambda: "temp", {"temp"}),
    "list": (lambda: ["x", "label"], {"x", "label"}),
    "set": (lambda: {"label"}, {"label"}),
    "none": (lambda: None, set()),
    "generator": (lambda: (n for n in ["temp", "dbz", "label"]), {"temp", "dbz", "label"}),
    "iter": (lambda: iter(["temp", "dbz"]), {"temp", "dbz"}),
    "map": (lambda: map(str, ["dbz", "label"]), {"dbz", "label"}),
}


@pytest.mark.parametrize("case", list(_DROP_CASES))
def test_entrypoint_forwards_drop_variables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    track_raw_indexing_calls: list[tuple],
    case: str,
) -> None:
    """`open_datatree` and `open_dataset` pass xarray's `drop_variables` (a
    name or an iterable of names, one-shot ones included) to the walk and to
    xarray, so a dropped var is never fetched, at open or by the walk, in any
    group, and the result equals `engine="zarr"`."""
    import rustytree._rustytree as rust

    make, dropped = _DROP_CASES[case]
    path = tmp_path / "mixed.zarr"
    _write_mixed_layout(zarr.create_group(store=str(path), zarr_format=3))
    walks: list[dict] = []
    original = rust.open_datatree

    def recording(*args: Any, **kwargs: Any) -> dict:
        tree = original(*args, **kwargs)
        walks.append(tree)
        return tree

    monkeypatch.setattr(rust, "open_datatree", recording)

    rst = xr.open_datatree(str(path), engine="rustytree", drop_variables=make())
    rst_groups = {
        group: xr.open_dataset(str(path), engine="rustytree", group=group, drop_variables=make())
        for group in ("/", "sweep_0")
    }
    assert len(walks) == 3
    for tree in walks:
        for path_, names in _prefetched(tree).items():
            assert not names & dropped, path_
    assert {"azimuth", "range"} <= _prefetched(walks[0])["/sweep_0"]
    assert ("label" in _prefetched(walks[2])["/sweep_0"]) is ("label" not in dropped)
    # The only lazy reads at open are of the fixed-width `lab` coord, which the
    # walk never pre-fetches; no dropped var is read.
    assert {dtype.kind for _, dtype in track_raw_indexing_calls} == {"U"}

    # `engine="zarr"` reads a one-shot iterable in its first group and drops
    # nothing in the others (xarray 2026.9), so the tree is compared with its
    # open of the same names as a list, which drops them in every group.
    names = make()
    names = names if names is None or isinstance(names, str) else list(names)
    ref = xr.open_datatree(path, engine="zarr", consolidated=False, drop_variables=names)
    xr.testing.assert_identical(rst, ref)
    for node in rst.subtree:
        assert not set(node.to_dataset(inherit=False).variables) & dropped, node.path
    for group, ds in rst_groups.items():
        ref_ds = xr.open_dataset(
            path, engine="zarr", consolidated=False, group=group, drop_variables=make()
        )
        xr.testing.assert_identical(ds, ref_ds)
        assert not set(ds.variables) & dropped, group


def _write_glob_layout(root: zarr.Group) -> None:
    """A self-named float64 coord `x` in every group but the root.

    Layout::

        /A, /A/sweep_0, /A/sweep_1, /B     x (x=3) float64 coord
    """
    for group in ("A", "A/sweep_0", "A/sweep_1", "B"):
        grp = root.require_group(group)
        grp.create_array("x", shape=(3,), dtype="float64", dimension_names=("x",))[:] = [1, 2, 3]


@pytest.mark.parametrize("walker", ["zarr", "icechunk"])
@pytest.mark.parametrize(
    "pattern",
    ["/*/sweep_0", "*/sweep_0", "/?/sweep_[0]", "sweep_0", "/A/./sweep_0", "./A/sweep_0"],
)
def test_groups_the_filter_drops_are_not_prefetched(
    tmp_path: Path, walker: str, pattern: str
) -> None:
    """With `group_filter`, the walk pre-fetches only in the groups
    `_filter_by_glob` keeps (the matches and their ancestors), though its
    conservative prune walks more of them (all of them for a relative
    pattern or one with `?` or `[`)."""
    from rustytree.backend import _filter_by_glob

    if walker == "zarr":
        path = tmp_path / "glob.zarr"
        _write_glob_layout(zarr.create_group(store=str(path), zarr_format=3))
    else:
        path = tmp_path / "glob_repo"
        repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
        session = repo.writable_session("main")
        _write_glob_layout(zarr.create_group(store=session.store, zarr_format=3))
        session.commit("init")

    tree = open_datatree(str(path), glob=pattern)
    kept = set(_filter_by_glob(tree, pattern))
    assert kept == {"/", "/A", "/A/sweep_0"}
    got = {p for p, names in _prefetched(tree).items() if names}
    assert got == {"/A", "/A/sweep_0"}


@pytest.mark.parametrize("pattern", ["//A/sweep_0", "//*/*"])
def test_double_slash_pattern_fetches_nothing(tmp_path: Path, pattern: str) -> None:
    """A pattern starting with exactly `//` keeps no group (POSIX keeps `//`
    as an anchor of its own), so the walk pre-fetches nothing."""
    from rustytree.backend import _filter_by_glob

    path = tmp_path / "glob.zarr"
    _write_glob_layout(zarr.create_group(store=str(path), zarr_format=3))
    tree = open_datatree(str(path), glob=pattern)
    assert _filter_by_glob(tree, pattern) == {}
    assert {p for p, names in _prefetched(tree).items() if names} == set()


def test_literal_group_walks_only_its_subtree(tmp_path: Path) -> None:
    """A literal `group=` walks only that group's subtree, so a group outside
    it is never pre-fetched (nor listed)."""
    path = tmp_path / "glob.zarr"
    _write_glob_layout(zarr.create_group(store=str(path), zarr_format=3))
    tree = open_datatree(str(path), group="/A")
    assert set(tree) == {"/A", "/A/sweep_0", "/A/sweep_1"}
