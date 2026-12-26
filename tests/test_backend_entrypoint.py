"""End-to-end parity tests for `xr.open_datatree(..., engine="rustytree")`.

These exercise the path that real users hit:

  - xarray plugin loader resolves `engine="rustytree"` to
    `RustytreeBackendEntrypoint` (registered via the `xarray.backends`
    entry point).
  - The entrypoint calls `_rustytree.open_datatree(...)`, wraps each
    var's `ZarrsArrayHandle` as a lazy `RustyBackendArray`, runs CF
    decoding, and assembles a real `xr.DataTree`.
  - `xr.testing.assert_identical` against `engine="zarr"` proves
    structural and value parity (dims, coords, attrs, dtypes, data).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import (
    KTWX_PATH,
    KTWX_SKIP_REASON,
    handle_of,
    ktwx_repo_available,
    write_icechunk,
)


class _Float32Handle:
    """Stub `ZarrsArrayHandle` for tests exercising `get_variables` without
    a real Rust-backed array: fixed at plain float32, matching the literal
    `np.array(..., dtype="float32")` `data` these tests hardcode."""

    chunks = (2,)
    dtype = "float32"
    read_dtype = "float32"
    # No codec setup: `get_variables` adds no codec keys (#128).
    codec_metadata = None


# ---- vanilla Zarr v3 ----


def test_open_datatree_engine_rustytree_resolves(tiny_zarr_store: Path) -> None:
    dt = xr.open_datatree(str(tiny_zarr_store), engine="rustytree")
    assert isinstance(dt, xr.DataTree)


def test_root_dataset_matches_zarr(tiny_zarr_store: Path) -> None:
    rusty = xr.open_datatree(str(tiny_zarr_store), engine="rustytree")
    zarr_dt = xr.open_datatree(str(tiny_zarr_store), engine="zarr", consolidated=False)
    xr.testing.assert_identical(rusty.dataset, zarr_dt.dataset)


def test_data_round_trip_root(tiny_zarr_store: Path) -> None:
    """Materialise data and confirm element-for-element parity."""
    rusty = xr.open_datatree(str(tiny_zarr_store), engine="rustytree")
    zarr_dt = xr.open_datatree(str(tiny_zarr_store), engine="zarr", consolidated=False)
    np.testing.assert_array_equal(rusty["temp"].values, zarr_dt["temp"].values)
    np.testing.assert_array_equal(rusty["mask"].values, zarr_dt["mask"].values)


def test_multilevel_tree_matches_zarr(multilevel_zarr_store: Path) -> None:
    rusty = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree")
    zarr_dt = xr.open_datatree(str(multilevel_zarr_store), engine="zarr", consolidated=False)
    # Identical paths.
    assert {n.path for n in rusty.subtree} == {n.path for n in zarr_dt.subtree}
    # Per-node parity.
    for node in rusty.subtree:
        xr.testing.assert_identical(node.dataset, zarr_dt[node.path].dataset)


def test_multilevel_data_round_trip(multilevel_zarr_store: Path) -> None:
    rusty = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree")
    zarr_dt = xr.open_datatree(str(multilevel_zarr_store), engine="zarr", consolidated=False)
    for path in ("/", "/volume_a", "/volume_a/sweep_0", "/volume_a/sweep_1"):
        for var_name in rusty[path].data_vars:
            np.testing.assert_array_equal(
                rusty[path][var_name].values,
                zarr_dt[path][var_name].values,
                err_msg=f"{path}/{var_name}",
            )


def test_subtree_via_group_kwarg(multilevel_zarr_store: Path) -> None:
    sub = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree", group="/volume_a")
    assert {n.path for n in sub.subtree} == {"/", "/sweep_0", "/sweep_1"}


# ---- icechunk on local FS ----


def test_icechunk_root_matches_zarr(tiny_icechunk_repo: Path) -> None:
    """The icechunk path is auto-detected; engine="rustytree" should
    produce the same root Dataset that engine="zarr" produces against
    the icechunk session's store."""
    import icechunk

    rusty = xr.open_datatree(str(tiny_icechunk_repo), engine="rustytree")

    storage = icechunk.local_filesystem_storage(str(tiny_icechunk_repo))
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session("main")
    zarr_dt = xr.open_datatree(session.store, engine="zarr", consolidated=False)

    xr.testing.assert_identical(rusty.dataset, zarr_dt.dataset)


# ---- lazy semantics ----


def test_open_does_not_fetch_chunks(tiny_zarr_store: Path) -> None:
    """Opening the tree should be metadata-only. We can't easily count
    chunk fetches against a `LocalFileSystem` store without a counting
    wrapper, so this test verifies the indirect signal: each var's
    underlying data chain ends in a `RustyBackendArray`. xarray nests
    `LazilyIndexedArray` inside `MemoryCachedArray` and
    `CopyOnWriteArray`, so `handle_of` walks the `.array` chain to find
    the `RustyBackendArray` at the bottom — its presence proves the lazy
    adapter is wired and chunks haven't been materialised.
    """
    dt = xr.open_datatree(str(tiny_zarr_store), engine="rustytree")
    for var in dt.dataset.data_vars.values():
        # Asserts the chain ends in our adapter — i.e. lazy.
        handle_of(var)


def test_unsupported_scheme_propagates_clearly() -> None:
    with pytest.raises(ValueError, match="unsupported URL scheme"):
        xr.open_datatree("gs://bucket/store.zarr", engine="rustytree")


# ---- _RustyDataStore shim ----


def test_rusty_data_store_satisfies_abstract_data_store(tiny_zarr_store: Path) -> None:
    """Construct `_RustyDataStore` directly from a Rust-walked node and
    confirm it honours the `AbstractDataStore` contract that
    `StoreBackendEntrypoint.open_dataset` relies on. Catches regressions
    in the shim independently of the CF-decode parity tests.
    """
    from xarray.backends.common import AbstractDataStore

    from rustytree._rustytree import open_datatree as _rust_open
    from rustytree.backend import _RustyDataStore

    tree = _rust_open(str(tiny_zarr_store))
    store = _RustyDataStore(tree["/"])

    assert isinstance(store, AbstractDataStore)

    # `load()` returns (variables, attrs) — the contract
    # `StoreBackendEntrypoint.open_dataset` calls into.
    variables, attrs = store.load()
    assert set(variables) == {"temp", "mask"}
    for var in variables.values():
        # Per-var encoding from the shim's `get_variables` flows through.
        assert "chunks" in var.encoding
        assert "preferred_chunks" in var.encoding
    assert isinstance(attrs, type(attrs))  # FrozenDict-shaped

    # Defaults inherited from `AbstractDataStore`: empty encoding, no-op close.
    assert store.get_encoding() == {}
    assert store.close() is None


def test_get_variables_decodes_base64_fill_value() -> None:
    """A `_FillValue` carried in the Zarr attributes as the base64 raw
    fill-value wire form (as some virtual/icechunk stores emit) must be
    decoded to a numeric value, mirroring xarray's zarr backend
    """
    import base64
    import struct

    from rustytree.backend import _RustyDataStore

    fill = 1e20
    # FillValueCoder encodes float fills as little-endian float64 bytes.
    b64 = base64.standard_b64encode(struct.pack("<d", fill)).decode()

    node = {
        "attrs": {},
        "vars": [
            {
                "name": "v",
                "dims": ["x"],
                "data": np.array([1.0, 2.0], dtype="float32"),
                "handle": _Float32Handle(),
                "attrs": {"_FillValue": b64, "missing_value": fill},
            }
        ],
    }

    variables = _RustyDataStore(node).get_variables()
    fv = variables["v"].attrs["_FillValue"]
    assert isinstance(fv, float) and fv == fill
    # numeric `missing_value` is left untouched
    assert variables["v"].attrs["missing_value"] == fill


def test_get_variables_numeric_eager_skips_astype_copy() -> None:
    """A numeric eager var's `dtype == read_dtype` guard must be a true
    no-op short-circuit, not an unconditional `.astype()` — the eager-string
    cast (`data.astype(read_dtype)` when they differ) was added for vlen
    string vars, but every numeric eager var takes the same code path and
    must not pay a silent copy on every open."""
    from rustytree.backend import _RustyDataStore

    raw = np.array([1.0, 2.0], dtype="float32")
    node = {
        "attrs": {},
        "vars": [
            {
                "name": "v",
                "dims": ["x"],
                "data": raw,
                "handle": _Float32Handle(),
                "attrs": {},
            }
        ],
    }

    variables = _RustyDataStore(node).get_variables()
    # The eager array reaches xarray inside the adapter xarray itself wraps
    # numpy arrays in, so `.data` is a view of `raw`, not `raw`: no copy either way.
    assert np.shares_memory(variables["v"].data, raw), "dtype match should short-circuit, not copy"


def _one_var_store(dtype: str, fill_value: object) -> dict:
    from rustytree.backend import _RustyDataStore

    class _StubHandle:
        chunks = (2,)
        codec_metadata = None

    handle = _StubHandle()
    handle.dtype = dtype
    # Independent of `dtype` (which only exercises `FillValueCoder.decode`'s
    # dtype-keyed behavior — neither caller of this helper hits the base64
    # path, so it's unused here today): the eager-var cast in
    # `get_variables` compares `data.dtype` to `read_dtype`, and the literal
    # `data` below is always float32. Matching it avoids silently exercising
    # an unrelated `.astype()` cast (e.g. float32 -> complex64) as a side
    # effect of parametrizing `dtype`.
    handle.read_dtype = "float32"
    node = {
        "attrs": {},
        "vars": [
            {
                "name": "v",
                "dims": ["x"],
                "data": np.array([1.0, 2.0], dtype="float32"),
                "handle": handle,
                "attrs": {"_FillValue": fill_value},
            }
        ],
    }
    return _RustyDataStore(node).get_variables()


def test_get_variables_leaves_numeric_fill_value_untouched() -> None:
    """An already-numeric `_FillValue` must pass through verbatim — it is
    not a wire-form value, so `FillValueCoder.decode` (which expects
    base64) must never be invoked on it."""
    variables = _one_var_store("float32", 1.0000000200408773e20)
    assert variables["v"].attrs["_FillValue"] == 1.0000000200408773e20


def test_get_variables_passes_through_list_fill_value() -> None:
    """A list/tuple `_FillValue` (e.g. a complex `[real, imag]` fill) has
    no `FillValueCoder.decode` branch and would raise if decoded, so it
    must pass through unchanged rather than crash the open. Regression
    guard for the over-broad isinstance check in PR #43's first draft."""
    variables = _one_var_store("complex64", [1.0, 2.0])
    assert variables["v"].attrs["_FillValue"] == [1.0, 2.0]


# ---- non-recursive walk (Phase 5/part 3) ----


def test_open_dataset_literal_group_skips_descendants(
    multilevel_zarr_store: Path,
) -> None:
    """`open_dataset(group=literal_path)` must not walk descendants of
    that path — they'd be discarded anyway. Verify by calling Rust
    directly with `recursive=False` and asserting the result has
    exactly one node, then by exercising the entrypoint and confirming
    parity with engine="zarr".
    """
    from rustytree._rustytree import open_datatree as _rust_open

    # Direct Rust call: recursive=False must return only the requested node.
    tree = _rust_open(str(multilevel_zarr_store), group="/volume_a", recursive=False)
    assert list(tree.keys()) == ["/volume_a"], tree.keys()

    # End-to-end: open_dataset must return the same Dataset as engine="zarr".
    rusty = xr.open_dataset(str(multilevel_zarr_store), engine="rustytree", group="/volume_a")
    zarr_ds = xr.open_dataset(
        str(multilevel_zarr_store),
        engine="zarr",
        consolidated=False,
        group="/volume_a",
    )
    xr.testing.assert_identical(rusty, zarr_ds)


def test_open_dataset_root_skips_descendants(multilevel_zarr_store: Path) -> None:
    """`open_dataset(URL)` (no group) returns root's Dataset; with
    Phase 5/part 3 it should not pay for the descendants either.
    Same parity check.
    """
    rusty = xr.open_dataset(str(multilevel_zarr_store), engine="rustytree")
    zarr_ds = xr.open_dataset(str(multilevel_zarr_store), engine="zarr", consolidated=False)
    xr.testing.assert_identical(rusty, zarr_ds)


def test_open_dataset_leaf_group(multilevel_zarr_store: Path) -> None:
    """`open_dataset(group=deep_leaf)` is the headline use case for
    Phase 5/part 3 — opens just that one leaf, no siblings."""
    rusty = xr.open_dataset(
        str(multilevel_zarr_store),
        engine="rustytree",
        group="/volume_a/sweep_0",
    )
    zarr_ds = xr.open_dataset(
        str(multilevel_zarr_store),
        engine="zarr",
        consolidated=False,
        group="/volume_a/sweep_0",
    )
    xr.testing.assert_identical(rusty, zarr_ds)


def test_open_datatree_still_walks_recursively(
    multilevel_zarr_store: Path,
) -> None:
    """`open_datatree` is the tree-shaped API and must still recurse —
    Phase 5/part 3 is scoped to `open_dataset` only."""
    dt = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree")
    # Multilevel fixture produces 3+ nodes; if recursion were disabled
    # we'd get only the root.
    assert sum(1 for _ in dt.subtree) > 1


def test_open_dataset_icechunk_literal_group(tiny_icechunk_repo: Path) -> None:
    """Exercise the icechunk `recursive=false` filter path: open a
    single group from an icechunk repo via `open_dataset` and assert
    parity with `engine="zarr"` over the same session.store. Without
    this the new `walk_icechunk_session_snapshot` filter (group
    path-equality + array `parent_of` predicate) would be untested.
    """
    import icechunk

    rusty = xr.open_dataset(str(tiny_icechunk_repo), engine="rustytree")

    storage = icechunk.local_filesystem_storage(str(tiny_icechunk_repo))
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session("main")
    zarr_ds = xr.open_dataset(session.store, engine="zarr", consolidated=False)

    xr.testing.assert_identical(rusty, zarr_ds)


def test_literal_group_no_leading_slash_icechunk(
    multilevel_icechunk_repo: Path,
) -> None:
    """xarray's convention is absolute group paths, but users commonly
    write them without a leading slash (``group="volume_a/sweep_0"``).
    icechunk's path validator strictly requires a leading ``/`` and was
    raising ``invalid root path`` until we normalized literal paths on
    the Python side. Regression test exercises the icechunk fast-path
    specifically — vanilla Zarr v3 accepts relative paths silently, so
    a vanilla test would not catch the original failure mode.
    """
    import icechunk

    rusty = xr.open_dataset(
        str(multilevel_icechunk_repo),
        engine="rustytree",
        group="volume_a/sweep_0",
    )
    storage = icechunk.local_filesystem_storage(str(multilevel_icechunk_repo))
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session("main")
    zarr_ds = xr.open_dataset(
        session.store,
        engine="zarr",
        consolidated=False,
        group="/volume_a/sweep_0",
    )
    xr.testing.assert_identical(rusty, zarr_ds)


# ---- xarray-compat kwargs: zarr_format / consolidated ----


@pytest.mark.parametrize(
    "kwargs",
    [
        {},  # neither passed
        {"zarr_format": None},  # explicit None
        {"zarr_format": 3},  # explicit v3
        {"consolidated": None},  # explicit None
        {"consolidated": False},  # the v3 path users commonly pass
        {"zarr_format": 3, "consolidated": False},  # both together
    ],
)
def test_v3_compatible_kwargs_pass_through(multilevel_zarr_store: Path, kwargs: dict) -> None:
    """xarray's stock `engine="zarr"` accepts `zarr_format` and
    `consolidated` kwargs. We accept them too for call-site
    compatibility: `zarr_format` None or 3 and `consolidated` None or
    False open the store without error. `consolidated=False` reads the
    store instead of its consolidated metadata, so it opens what the
    default opens only where the map is current (#199; the stale cases
    are in `test_consolidated_metadata.py`).
    """
    dt = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree", **kwargs)
    assert isinstance(dt, xr.DataTree)
    assert sum(1 for _ in dt.subtree) > 1


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"zarr_format": 2}, "Zarr v3 only"),
        # Any non-3 zarr_format is rejected — covers hypothetical v4+
        # as well, not just v2. Keeps the "v3 only" contract explicit.
        ({"zarr_format": 4}, "Zarr v3 only"),
        (
            {"consolidated": True},
            re.escape(
                "rustytree does not accept `consolidated=True`. Omit the kwarg to "
                "use a Zarr v3 store's consolidated metadata (the default, as "
                "zarr-python uses it), or pass `consolidated=False` to read the "
                "store instead."
            ),
        ),
        # Both refused kwargs together: zarr_format check fires first.
        ({"zarr_format": 2, "consolidated": True}, "Zarr v3 only"),
    ],
)
def test_v2_implying_kwargs_rejected(multilevel_zarr_store: Path, kwargs: dict, match: str) -> None:
    """`zarr_format=2` (a Zarr v2 store) is refused with a
    `NotImplementedError` pointing the user at `engine="zarr"`;
    `consolidated=True` is refused with one that names the default (the
    kwarg omitted: the store's consolidated metadata is used) and
    `consolidated=False` (#199)."""
    with pytest.raises(NotImplementedError, match=match):
        xr.open_datatree(str(multilevel_zarr_store), engine="rustytree", **kwargs)


def test_v2_implying_kwargs_rejected_open_dataset(
    multilevel_zarr_store: Path,
) -> None:
    """Same v2 rejection applies to `open_dataset`."""
    with pytest.raises(NotImplementedError, match="Zarr v3 only"):
        xr.open_dataset(
            str(multilevel_zarr_store),
            engine="rustytree",
            zarr_format=2,
            group="/volume_a",
        )


# ---- Zarr v2 stores are detected and refused (#67) ----


def _v2_refusal(kind: str, path: str) -> str:
    """Regex for the refusal the walk raises on Zarr v2 metadata."""
    return re.escape(
        f"rustytree currently supports Zarr v3 only; found Zarr v2 {kind} "
        f"metadata at {path}. Use `engine='zarr'` for Zarr v2 stores."
    )


@pytest.fixture
def bare_v2_store(tmp_path: Path) -> Path:
    """The issue's reproducer: a Zarr v2 group of arrays with no dimension
    names, which rustytree used to open and read."""
    path = tmp_path / "v2.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=2)
    for name, dt in [("le", "<f8"), ("be", ">f8"), ("i2be", ">i2")]:
        arr = root.create_array(name, shape=(4,), dtype=dt, chunks=(4,))
        arr[:] = np.arange(4).astype(dt)
    return path


def _write_v3_root_with_sub(path: Path, sub_zarr_format: int) -> None:
    """A Zarr v3 root holding one array and a child group `/sub` written
    in `sub_zarr_format`."""
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.create_array("x", shape=(2,), dtype="f8", dimension_names=["x"])[:] = [1.0, 2.0]
    sub = zarr.open_group(str(path / "sub"), mode="w", zarr_format=sub_zarr_format)
    kwargs = {"dimension_names": ["y"]} if sub_zarr_format == 3 else {}
    sub.create_array("b", shape=(3,), dtype="f8", **kwargs)[:] = [3.0, 4.0, 5.0]


@pytest.mark.parametrize(
    "opener, kwargs",
    [
        (xr.open_datatree, {}),
        (xr.open_datatree, {"group": "/"}),
        (xr.open_datatree, {"group_filter": "*"}),
        (xr.open_dataset, {}),
        (xr.open_dataset, {"group": "/"}),
    ],
)
def test_bare_v2_store_refused(bare_v2_store: Path, opener, kwargs: dict) -> None:
    """The issue's reproducer opened (and read big-endian data correctly);
    a Zarr v2 root group is now refused at open, naming the path."""
    with pytest.raises(NotImplementedError, match=_v2_refusal("group", "/")):
        opener(str(bare_v2_store), engine="rustytree", **kwargs)


@pytest.mark.parametrize("opener", [xr.open_datatree, xr.open_dataset])
def test_xarray_written_v2_dataset_refused(tmp_path: Path, opener) -> None:
    """A v2 dataset written by xarray stores dimension names in
    `_ARRAY_DIMENSIONS`, which rustytree does not read; it used to fail
    with `ValueError: conflicting sizes for dimension 'dim_0'`."""
    path = tmp_path / "xr_v2.zarr"
    ds = xr.Dataset(
        {"t": (("x", "y"), np.zeros((3, 2)))},
        coords={"x": [10, 20, 30], "y": [1, 2]},
    )
    ds.to_zarr(str(path), mode="w", zarr_format=2, consolidated=False)
    with pytest.raises(NotImplementedError, match=_v2_refusal("group", "/")):
        opener(str(path), engine="rustytree")


@pytest.mark.parametrize(
    "opener, kwargs",
    [
        (xr.open_datatree, {}),
        (xr.open_datatree, {"group": "/sub"}),
        (xr.open_datatree, {"group_filter": "/sub"}),
        (xr.open_dataset, {"group": "/sub"}),
    ],
)
def test_v2_group_under_v3_root_refused(tmp_path: Path, opener, kwargs: dict) -> None:
    """A Zarr v2 group nested under a v3 root is refused when the walk
    reaches it, naming the nested path."""
    path = tmp_path / "mixed.zarr"
    _write_v3_root_with_sub(path, sub_zarr_format=2)
    with pytest.raises(NotImplementedError, match=_v2_refusal("group", "/sub")):
        opener(str(path), engine="rustytree", **kwargs)


@pytest.mark.parametrize("opener", [xr.open_datatree, xr.open_dataset])
def test_v2_array_under_v3_root_refused(tmp_path: Path, opener) -> None:
    """A Zarr v2 array inside a v3 group is refused, naming the array."""
    path = tmp_path / "mixed_array.zarr"
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.create_array("x", shape=(2,), dtype="f8", dimension_names=["x"])[:] = [1.0, 2.0]
    v2 = zarr.open_array(str(path / "b"), mode="w", zarr_format=2, shape=(2,), dtype="f8")
    v2[:] = [3.0, 4.0]
    with pytest.raises(NotImplementedError, match=_v2_refusal("array", "/b")):
        opener(str(path), engine="rustytree")


def test_v3_store_with_subgroup_opens_identically(tmp_path: Path) -> None:
    """Control for the nested case: the same layout written all in v3
    opens, and matches `engine="zarr"` node for node."""
    path = tmp_path / "all_v3.zarr"
    _write_v3_root_with_sub(path, sub_zarr_format=3)
    rusty = xr.open_datatree(str(path), engine="rustytree")
    stock = xr.open_datatree(str(path), engine="zarr", consolidated=False)
    xr.testing.assert_identical(rusty, stock)


def test_open_dataset_group_filter_rejects() -> None:
    """`group_filter` isn't meaningful for `open_dataset` (multi-match,
    single-Dataset return). The entrypoint should raise
    NotImplementedError pointing the user at `open_datatree` rather
    than attempting a walk."""
    with pytest.raises(NotImplementedError, match="open_datatree"):
        xr.open_dataset(
            "/nonexistent",  # never reached; group_filter check is first
            engine="rustytree",
            group_filter="*/sweep_0",
        )


def test_open_dataset_group_and_group_filter_mutually_exclusive() -> None:
    """Passing both `group` and `group_filter` to `open_dataset` raises the
    same `ValueError` (mutex) as `open_datatree` — the shared
    `_validate_group_filter` runs before the `group_filter`-unsupported
    `NotImplementedError`, so the two entry points agree on this bad-arg
    case (#51)."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        xr.open_dataset(
            "/nonexistent",  # never reached; validation is first
            engine="rustytree",
            group="/volume_a",
            group_filter="*/sweep_0",
        )


def test_open_dataset_empty_group_filter_rejected() -> None:
    """An empty `group_filter` is rejected the same way on `open_dataset`
    as on `open_datatree` — the shared `_validate_group_filter` runs before
    the `group_filter`-unsupported check, so `""` yields the precise
    non-empty `ValueError`, not the generic `NotImplementedError` (#51)."""
    with pytest.raises(ValueError, match="non-empty glob pattern"):
        xr.open_dataset(
            "/nonexistent",  # never reached; validation is first
            engine="rustytree",
            group_filter="",
        )


def test_open_dataset_glob_group_treated_as_literal(
    multilevel_zarr_store: Path,
) -> None:
    """`group` is now exact-path only: a value that happens to contain
    glob metacharacters is looked up literally (matching xarray's
    char-class-escape semantics), so an absent path raises `KeyError` —
    NOT the NotImplementedError the old glob-in-`group` behaviour
    produced, and NOT a silently-globbed result. Both vanilla and
    icechunk raise `KeyError` for a missing literal group (unified in
    #51)."""
    with pytest.raises(KeyError, match="not found"):
        xr.open_dataset(
            str(multilevel_zarr_store),
            engine="rustytree",
            group="*/sweep_0",
        )


# ---- glob group= filter (Phase 8) ----


@pytest.mark.parametrize(
    "pattern, expected",
    [
        # Single match → matched leaf + its ancestors.
        ("/*/sweep_0", ["/", "/volume_a", "/volume_a/sweep_0"]),
        # Multi-match siblings.
        (
            "/*/sweep_*",
            ["/", "/volume_a", "/volume_a/sweep_0", "/volume_a/sweep_1"],
        ),
    ],
)
def test_glob_group_matches(multilevel_zarr_store: Path, pattern: str, expected: list[str]) -> None:
    """Glob filter result = matched paths + their ancestors, so that each
    ancestor keeps its own data and attrs and the matched groups inherit its
    coordinates (a missing ancestor would become an empty node). Mirrors
    xarray PR #11302's semantics."""
    dt = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree", group_filter=pattern)
    assert sorted(n.path for n in dt.subtree) == expected


def test_glob_group_no_matches_returns_empty(multilevel_zarr_store: Path) -> None:
    """A glob with no matches returns a DataTree with just an empty
    root node. Mirrors xarray PR #11302 behaviour."""
    dt = xr.open_datatree(
        str(multilevel_zarr_store), engine="rustytree", group_filter="/*/sweep_99"
    )
    paths = [n.path for n in dt.subtree]
    assert paths == ["/"], paths
    assert len(dt.dataset.data_vars) == 0


def test_glob_data_round_trip(multilevel_zarr_store: Path) -> None:
    """Filtered tree's data should match the stock zarr engine's view
    of the same paths — confirms we're not mangling node contents."""
    rusty = xr.open_datatree(
        str(multilevel_zarr_store), engine="rustytree", group_filter="/*/sweep_0"
    )
    zarr_dt = xr.open_datatree(str(multilevel_zarr_store), engine="zarr", consolidated=False)
    for path in ("/volume_a/sweep_0",):
        xr.testing.assert_identical(rusty[path].dataset, zarr_dt[path].dataset)


def test_glob_group_icechunk(multilevel_icechunk_repo: Path) -> None:
    """Glob filtering must work against the icechunk snapshot walker
    too — the filter is post-walk in Python today, so this exercises
    that path. Locks the parity now so a future Rust-side icechunk
    glob optimisation can't regress silently.
    """
    dt = xr.open_datatree(
        str(multilevel_icechunk_repo), engine="rustytree", group_filter="/*/sweep_0"
    )
    paths = sorted(n.path for n in dt.subtree)
    assert paths == ["/", "/volume_a", "/volume_a/sweep_0"], paths


def test_glob_prune_drops_nonmatching_subtree_vanilla(
    multilevel_zarr_store: Path,
) -> None:
    """Phase 8/2: the `glob=` kwarg passes a conservative prefix
    predicate into the Rust walk to skip subtrees that can't match.
    The dict returned by Rust (BEFORE Python's `_filter_by_glob`)
    should already be smaller than the unfiltered walk — proves the
    prune fired rather than the Python post-filter doing all the
    work.
    """
    from rustytree._rustytree import open_datatree as _rust_open

    full = _rust_open(str(multilevel_zarr_store))
    pruned = _rust_open(str(multilevel_zarr_store), glob="/*/sweep_0")
    assert "/volume_a/sweep_1" in full
    assert "/volume_a/sweep_1" not in pruned
    assert "/volume_a/sweep_0" in pruned


def test_glob_prune_drops_nonmatching_subtree_icechunk(
    multilevel_icechunk_repo: Path,
) -> None:
    """Same prune-fired check for the icechunk snapshot walker."""
    from rustytree._rustytree import open_datatree as _rust_open

    full = _rust_open(str(multilevel_icechunk_repo))
    pruned = _rust_open(str(multilevel_icechunk_repo), glob="/*/sweep_0")
    assert "/volume_a/sweep_1" in full
    assert "/volume_a/sweep_1" not in pruned
    assert "/volume_a/sweep_0" in pruned


@pytest.mark.parametrize(
    "pattern",
    [
        "/*/sweep_0",
        "/*/sweep_*",
        "/volume_*/sweep_0",
        "/*/*",
        # Pathological pattern with `//` — covers the parse-side bug
        # where empty pattern segments would otherwise produce a Rust
        # false negative. `PurePosixPath` coalesces `//`, so we must
        # too.
        "/volume_a//sweep_0",
    ],
)
def test_glob_prune_preserves_python_filter_truth(
    multilevel_zarr_store: Path, pattern: str
) -> None:
    """Parity sweep: for any pattern, the Rust prune (`glob=`) must
    not drop a path that Python's `_filter_by_glob` would have
    accepted. Concretely: `_filter_by_glob(rust_full_walk, pattern)`
    must equal `_filter_by_glob(rust_pruned_walk, pattern)`. False
    negatives in the Rust prune (silent data loss) would surface as
    a diff between these two sets.
    """
    from rustytree._rustytree import open_datatree as _rust_open
    from rustytree.backend import _filter_by_glob

    full = _rust_open(str(multilevel_zarr_store))
    pruned = _rust_open(str(multilevel_zarr_store), glob=pattern)

    assert _filter_by_glob(full, pattern).keys() == _filter_by_glob(pruned, pattern).keys()


@pytest.mark.parametrize(
    "pattern",
    [
        "/*/sweep_0",
        "/*/sweep_*",
        "/volume_*/sweep_0",
        "/*/*",
        "/volume_a//sweep_0",
    ],
)
def test_glob_prune_preserves_python_filter_truth_icechunk(
    multilevel_icechunk_repo: Path, pattern: str
) -> None:
    """Same parity sweep as the vanilla version, against the icechunk
    snapshot walker. The icechunk path applies the predicate at a
    different call site (snapshot filter rather than `discover_groups`
    recursion), so it could regress independently.
    """
    from rustytree._rustytree import open_datatree as _rust_open
    from rustytree.backend import _filter_by_glob

    full = _rust_open(str(multilevel_icechunk_repo))
    pruned = _rust_open(str(multilevel_icechunk_repo), glob=pattern)

    assert _filter_by_glob(full, pattern).keys() == _filter_by_glob(pruned, pattern).keys()


def test_open_datatree_empty_group_treated_as_root(
    multilevel_zarr_store: Path,
) -> None:
    """``group=""`` is a corner-case that occasionally shows up in
    user code; xarray's convention is to treat it as root. Without
    normalisation it reaches Rust as the empty string and surfaces
    as a path-validation error. Pin the "treat as root" behaviour."""
    dt = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree", group="")
    expected = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree")
    assert {n.path for n in dt.subtree} == {n.path for n in expected.subtree}


def test_open_datatree_literal_group_collapses_double_slash(
    multilevel_zarr_store: Path,
) -> None:
    """A literal `group="/volume_a//sweep_0"` should resolve the same
    as `/volume_a/sweep_0`. The `//` collapse fix in Rust's
    `GlobPredicate::parse` covered globs only; without the matching
    Python-side canonicalisation (`_normalize_literal_group`), the
    user-supplied path stays as `/volume_a//sweep_0` while Rust marshals nodes
    with the canonical form, missing the lookup → `KeyError`. End-
    to-end smoke caught this; this regression test pins the fix.
    """
    dt = xr.open_datatree(
        str(multilevel_zarr_store),
        engine="rustytree",
        group="/volume_a//sweep_0",
    )
    paths = sorted(n.path for n in dt.subtree)
    # `_reroot` strips `/volume_a/sweep_0` so the leaf lands at "/".
    assert paths == ["/"], paths


def test_open_datatree_literal_group_strips_trailing_slash(
    multilevel_zarr_store: Path,
) -> None:
    """`group="/volume_a/"` (trailing slash) should resolve the same
    as `/volume_a`. `_normalize_literal_group` strips trailing slashes."""
    dt = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree", group="/volume_a/")
    paths = sorted(n.path for n in dt.subtree)
    assert paths == ["/", "/sweep_0", "/sweep_1"], paths


def test_glob_group_character_class(multilevel_zarr_store: Path) -> None:
    """`PurePosixPath.match` supports `[...]` character classes; the
    fixture has `sweep_0` and `sweep_1` so `[01]` should match both.
    Our Rust prune bails to "no prune" for patterns containing `[`
    (the Python filter remains authoritative), so this test exercises
    the fallback path."""
    dt = xr.open_datatree(
        str(multilevel_zarr_store), engine="rustytree", group_filter="*/sweep_[01]"
    )
    paths = sorted(n.path for n in dt.subtree)
    assert paths == [
        "/",
        "/volume_a",
        "/volume_a/sweep_0",
        "/volume_a/sweep_1",
    ], paths


def test_glob_group_question_mark(multilevel_zarr_store: Path) -> None:
    """`PurePosixPath.match` supports `?` as single-char wildcard.
    Same Rust-prune bail-out as `[...]` — exercises the fallback."""
    dt = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree", group_filter="*/sweep_?")
    paths = sorted(n.path for n in dt.subtree)
    assert paths == [
        "/",
        "/volume_a",
        "/volume_a/sweep_0",
        "/volume_a/sweep_1",
    ], paths


def test_open_datatree_missing_literal_group_raises_icechunk(
    multilevel_icechunk_repo: Path,
) -> None:
    """A literal `group=` that doesn't exist should raise rather than
    silently return an empty tree. Targets the icechunk fast-path
    specifically: icechunk's `Session::list_nodes(parent)` returns an
    empty iterator for non-existent paths (vs vanilla's
    `Group::async_open` which already raises). Without the post-walk
    presence check, a typo like ``group="VCP/sweep_0"`` (intended
    ``"VCP-12/sweep_0"``) would silently succeed with empty data.
    Globs are exempt — empty match is valid for them.
    """
    with pytest.raises(KeyError, match="not found"):
        xr.open_datatree(
            str(multilevel_icechunk_repo),
            engine="rustytree",
            group="/nonexistent/path",
        )


def test_open_datatree_missing_literal_group_raises_vanilla(
    multilevel_zarr_store: Path,
) -> None:
    """Sibling of the icechunk test above, for the vanilla path — the two
    must agree. Vanilla's `Group::async_open` fails with zarrs'
    `MissingMetadata` for an absent group; #51 maps that to `KeyError`
    (via `RustytreeError::NotFound`) so callers can `except KeyError`
    regardless of backend, instead of the old vanilla-only `RuntimeError`.
    """
    with pytest.raises(KeyError, match="not found"):
        xr.open_datatree(
            str(multilevel_zarr_store),
            engine="rustytree",
            group="/nonexistent/path",
        )


def test_open_dataset_missing_literal_group_raises_icechunk(
    multilevel_icechunk_repo: Path,
) -> None:
    """Completes the backend × entry-point matrix for missing groups. The
    icechunk `open_dataset` path never errors in Rust (the snapshot walker
    returns empty); the `KeyError` comes solely from `open_dataset`'s
    post-walk presence check. Its vanilla counterpart raises from the Rust
    walk instead — both must surface `KeyError` (#51)."""
    with pytest.raises(KeyError, match="not found"):
        xr.open_dataset(
            str(multilevel_icechunk_repo),
            engine="rustytree",
            group="/nonexistent/path",
        )


def test_glob_group_relative_pattern(multilevel_zarr_store: Path) -> None:
    """A relative pattern (no leading `/`) matches any path suffix.
    `*/sweep_0` should match `/volume_a/sweep_0` (the leading-slash
    component is unnamed). Documents the semantics inherited from
    `PurePosixPath.match` so a future tightening of validation
    surfaces here first.
    """
    dt = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree", group_filter="*/sweep_0")
    paths = sorted(n.path for n in dt.subtree)
    assert "/volume_a/sweep_0" in paths, paths


def test_group_and_group_filter_mutually_exclusive(
    multilevel_zarr_store: Path,
) -> None:
    """`group` (exact path) and `group_filter` (glob) express different
    intents, so combining them is a ValueError rather than a guess.
    Mirrors xarray PR #11302's `_check_group_filter_mutex`."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        xr.open_datatree(
            str(multilevel_zarr_store),
            engine="rustytree",
            group="/volume_a",
            group_filter="*/sweep_0",
        )


def test_empty_group_filter_rejected(multilevel_zarr_store: Path) -> None:
    """An empty `group_filter` is almost certainly a mistake (it would
    match nothing useful); reject it explicitly. `group=""` stays valid
    and means root."""
    with pytest.raises(ValueError, match="non-empty glob pattern"):
        xr.open_datatree(
            str(multilevel_zarr_store),
            engine="rustytree",
            group_filter="",
        )


def test_open_datatree_glob_group_treated_as_literal(
    multilevel_zarr_store: Path,
) -> None:
    """With glob-detection removed from `group`, a glob-looking value is
    an exact path. `/*/sweep_0` is not a real node, so it raises `KeyError`
    instead of silently globbing — proving the old ambiguity is gone.
    Both vanilla and icechunk raise `KeyError` for a missing literal
    group (unified in #51)."""
    with pytest.raises(KeyError, match="not found"):
        xr.open_datatree(
            str(multilevel_zarr_store),
            engine="rustytree",
            group="/*/sweep_0",
        )


# ---- include_ancestor_coords (literal-group ancestor merge) ----


def test_literal_group_default_promotes_ancestor_coords(
    multilevel_zarr_store: Path,
) -> None:
    """Literal `group=/volume_a/sweep_0` with the default flag should
    surface ancestor variables on the new root: `temp` (from
    `/volume_a`) as a data_var, and `x` (from `/`, dim-coord since it's
    named after its only dim) as a coord. Without the flag the new
    root would carry only the subgroup's own `dbz`.
    """
    dt = xr.open_datatree(
        str(multilevel_zarr_store),
        engine="rustytree",
        group="/volume_a/sweep_0",
    )
    root_ds = dt.dataset
    # Subgroup's own variable.
    assert "dbz" in root_ds.data_vars
    # Promoted from `/volume_a`.
    assert "temp" in root_ds.data_vars
    # Promoted from `/`. Dim-named arrays become coords.
    assert "x" in root_ds.coords


def test_literal_group_opt_out_orphans_subtree(
    multilevel_zarr_store: Path,
) -> None:
    """`include_ancestor_coords=False` reverts to the orphaned-subtree
    contract (matches the upstream prototype's default and the
    pre-flag rustytree behavior)."""
    dt = xr.open_datatree(
        str(multilevel_zarr_store),
        engine="rustytree",
        group="/volume_a/sweep_0",
        include_ancestor_coords=False,
    )
    root_ds = dt.dataset
    assert "dbz" in root_ds.data_vars
    assert "temp" not in root_ds.data_vars
    assert "x" not in root_ds.coords


def test_literal_group_root_is_noop(multilevel_zarr_store: Path) -> None:
    """`group="/"` (or `group=None`) has no ancestors. The flag must
    not alter the resulting tree — same path set and same root
    dataset as a no-flag full-tree open."""
    with_flag = xr.open_datatree(
        str(multilevel_zarr_store),
        engine="rustytree",
        group="/",
        include_ancestor_coords=True,
    )
    no_group = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree")
    assert {n.path for n in with_flag.subtree} == {n.path for n in no_group.subtree}
    xr.testing.assert_identical(with_flag.dataset, no_group.dataset)


def test_glob_group_flag_is_noop(multilevel_zarr_store: Path) -> None:
    """The flag only fires for literal non-root groups. Glob mode
    already keeps ancestors as nodes via `_filter_by_glob`, so passing
    `include_ancestor_coords=True` with a glob must produce the same
    tree as `False`. Pins the no-op contract."""
    on = xr.open_datatree(
        str(multilevel_zarr_store),
        engine="rustytree",
        group_filter="*/sweep_0",
        include_ancestor_coords=True,
    )
    off = xr.open_datatree(
        str(multilevel_zarr_store),
        engine="rustytree",
        group_filter="*/sweep_0",
        include_ancestor_coords=False,
    )
    assert {n.path for n in on.subtree} == {n.path for n in off.subtree}
    for path in (n.path for n in on.subtree):
        xr.testing.assert_identical(on[path].dataset, off[path].dataset)


def test_literal_group_promotes_ancestor_coords_icechunk(
    multilevel_icechunk_repo: Path,
) -> None:
    """The icechunk path is a separate Rust walk
    (`walk_icechunk_session_snapshot`); the ancestor merge must work
    there too. Per-ancestor `self.open_dataset` calls each take the
    `recursive=False` icechunk fast-path."""
    dt = xr.open_datatree(
        str(multilevel_icechunk_repo),
        engine="rustytree",
        group="/volume_a/sweep_0",
    )
    root_ds = dt.dataset
    assert "dbz" in root_ds.data_vars
    assert "temp" in root_ds.data_vars
    assert "x" in root_ds.coords


@pytest.mark.parametrize(
    "group,sanity_coord",
    [
        ("/volume_a", "x"),  # depth 1 → 1 ancestor (`/`)
        ("/volume_a/sweep_0", "x"),  # depth 2 → 2 ancestors
    ],
)
def test_icechunk_session_serialised_once_for_ancestor_merge(
    multilevel_icechunk_repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    group: str,
    sanity_coord: str,
) -> None:
    """`include_ancestor_coords=True` against an icechunk Session must
    serialise the session snapshot exactly once, regardless of group
    depth — ancestor opens reuse the already-serialised `source` via
    `_to_rust_source`'s `bytes` short-circuit. Counter-test pins the
    contract so a future refactor that re-introduces per-ancestor
    encodes surfaces here.
    """
    import icechunk

    storage = icechunk.local_filesystem_storage(str(multilevel_icechunk_repo))
    repo = icechunk.Repository.open(storage)
    session = repo.readonly_session("main")

    session_cls = type(session.store._store.session)
    real_as_bytes = session_cls.as_bytes
    calls = 0

    def counting_as_bytes(self) -> bytes:
        nonlocal calls
        calls += 1
        return real_as_bytes(self)

    monkeypatch.setattr(session_cls, "as_bytes", counting_as_bytes)

    dt = xr.open_datatree(
        session.store,
        engine="rustytree",
        group=group,
    )
    # Sanity: the ancestor merge fired.
    assert sanity_coord in dt.dataset.coords
    assert calls == 1, f"as_bytes() called {calls} times for group={group!r}; expected 1."


def test_subtree_via_group_kwarg_default_unchanged_paths(
    multilevel_zarr_store: Path,
) -> None:
    """Default `True` is a content change, not a shape change. The
    existing `test_subtree_via_group_kwarg` path-set assertion must
    still hold; this test pins it explicitly with the flag named so
    the contract is searchable."""
    sub = xr.open_datatree(
        str(multilevel_zarr_store),
        engine="rustytree",
        group="/volume_a",
        include_ancestor_coords=True,
    )
    assert {n.path for n in sub.subtree} == {"/", "/sweep_0", "/sweep_1"}


# ---- ancestor variables that do not fit the new root (#181, #182) ----
#
# The root has the dimension coordinates `t` (3) and `x` (4), a data variable
# on each and a non-index coordinate `lat` on `t`; at depth 2 a middle group
# `a` adds a data variable on each. The new root `c` (or `a/c`) has its own
# `t` and a `v` on `k`; its child `g` has a `w` on `k`.

#: The ancestors' variables on `t`, besides their own `t` (left out by name in
#: every layout).
_ON_T = {"on_t", "lat", "mid_t"}


class _ClashLayout(NamedTuple):
    """The new root's own `t` and the ancestor variables the merge leaves out."""

    dims: tuple[str, ...]
    values: list[Any] | int
    is_coord: bool
    dropped: set[str]


_CLASH_LAYOUTS: dict[str, _ClashLayout] = {
    # A scalar `t` beside a variable on `t` raised (#181).
    "scalar": _ClashLayout((), 5, False, _ON_T),
    # A data variable `t` beside a variable on `t` became a coordinate on some
    # opens only (#182).
    "data-on-k": _ClashLayout(("k",), [0.5, 1.5], False, _ON_T),
    # A non-index coordinate `t` is one on every open: nothing is left out.
    "coordinate-on-k": _ClashLayout(("k",), [0.5, 1.5], True, set()),
    # Its own copy of the dimension coordinate, of another length, raised
    # `AlignmentError`: the full tree does not open (the groups are not
    # aligned), `engine="zarr"`'s `group=` open does.
    "dimension-size": _ClashLayout(("t",), [10, 20], True, _ON_T),
}


def _write_array(
    group: zarr.Group, name: str, values: Any, dims: tuple[str, ...], **attrs: Any
) -> None:
    """Write ``values`` as the array ``name`` of ``group``, on ``dims``."""
    data = np.asarray(values)
    array = group.create_array(name, shape=data.shape, dtype=data.dtype, dimension_names=dims)
    array[...] = data
    array.attrs.update(attrs)


def _write_clash_layout(store: Any, layout: str, depth: int) -> None:
    """Write the layout described above into ``store``."""
    root = zarr.create_group(store=store, zarr_format=3)
    root.attrs["title"] = "root"
    _write_array(root, "t", [10, 20, 30], ("t",), units="s")
    _write_array(root, "lat", [4.5, 5.5, 6.5], ("t",))
    _write_array(root, "on_t", [1.0, 2.0, 3.0], ("t",), coordinates="lat")
    _write_array(root, "x", np.arange(4.0), ("x",))
    _write_array(root, "on_x", np.arange(4.0) + 0.25, ("x",), units="m")
    parent = root
    if depth == 2:
        parent = root.create_group("a")
        _write_array(parent, "temp", np.arange(4.0) + 0.5, ("x",))
        _write_array(parent, "mid_t", [7.0, 8.0, 9.0], ("t",))
    new_root = parent.create_group("c")
    new_root.attrs["id"] = "c"
    own_t = _CLASH_LAYOUTS[layout]
    _write_array(new_root, "t", own_t.values, own_t.dims)
    coordinates = {"coordinates": "t"} if own_t.is_coord else {}
    _write_array(new_root, "v", [1.0, 2.0], ("k",), **coordinates)
    _write_array(new_root.create_group("g"), "w", [3.0, 4.0], ("k",))


def _store(tmp_path: Path, kind: str, write: Callable[[Any], object]) -> Any:
    """A store ``write`` fills: a plain Zarr store's path (``kind="zarr"``) or a
    read-only icechunk session's store (``kind="icechunk"``)."""
    if kind == "zarr":
        path = str(tmp_path / "store.zarr")
        write(path)
        return path
    return write_icechunk(tmp_path / "repo", write)


def _own_dataset(node: xr.DataTree) -> xr.Dataset:
    """``node``'s own variables, without their indexes (a `LazyIndex` and a
    `PandasIndex` over the same labels compare equal through the values)."""
    ds = node.to_dataset(inherit=False)
    return ds.drop_indexes(list(ds.xindexes))


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("cdi", [True, False], ids=["default-indexes", "no-default-indexes"])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("layout", list(_CLASH_LAYOUTS))
@pytest.mark.parametrize("kind", ["zarr", "icechunk"])
def test_group_open_leaves_out_ancestor_variables_that_do_not_fit(
    tmp_path: Path, kind: str, layout: str, depth: int, cdi: bool
) -> None:
    """A `group=` open merges onto its root every ancestor variable that fits
    beside the root's own variables, and leaves out each that does not,
    instead of failing (#181) or changing the status of the root's own
    variable (#182). The root's own variables are `engine="zarr"`'s, each
    ancestor variable is that of its group, and the coordinates are those of
    the full tree's `inherit="all_coords"` view, but for the root's own and the
    ones left out, on default and lazy opens alike, with no warning; every node
    keeps its group's closer."""
    from rustytree.backend import _close_nothing

    store = _store(tmp_path, kind, lambda s: _write_clash_layout(s, layout, depth))
    group = "a/c" if depth == 2 else "c"
    dropped = _CLASH_LAYOUTS[layout].dropped
    ancestors = ["/", "/a"][:depth]
    zarr_kwargs = {"engine": "zarr", "consolidated": False, "create_default_indexes": cdi}
    trees = {
        lazy: xr.open_datatree(
            store, engine="rustytree", group=group, lazy_indexes=lazy, create_default_indexes=cdi
        )
        for lazy in (False, True)
    }
    reference = xr.open_datatree(store, group=group, **zarr_kwargs)
    own = _own_dataset(reference)
    # Each ancestor variable the merged root should hold, with its status, as
    # `engine="zarr"` opens its group.
    kept: dict[str, tuple[xr.Variable, bool]] = {}
    for path in ancestors:
        ds = xr.open_dataset(store, group=path, **zarr_kwargs)
        for name, var in ds.variables.items():
            if name not in own.variables and name not in dropped:
                kept[str(name)] = (var, name in ds.coords)
    # The fixture: the variables left out are all there to leave out.
    on_t = {"on_t", "lat", *(["mid_t"] if depth == 2 else [])} - dropped
    assert set(kept) == {"x", "on_x", *(["temp"] if depth == 2 else []), *on_t}
    assert ("t" in own.coords) == _CLASH_LAYOUTS[layout].is_coord
    indexed = {"x", *(["t"] if layout == "dimension-size" else [])}
    if cdi:
        assert set(reference.xindexes) == indexed - {"x"}

    for lazy, dt in trees.items():
        root = _own_dataset(dt)
        # The new root's own variables, with their status and the group's attrs.
        xr.testing.assert_identical(root.drop_vars(list(kept)), own)
        for name, (var, is_coord) in kept.items():
            # As base variables: a lazy open's `x` is a `LazyIndex` variable.
            xr.testing.assert_identical(
                root[name].variable.to_base_variable(), var.to_base_variable()
            )
            assert (name in root.coords) == is_coord, (lazy, name)
            assert root[name].encoding == var.encoding, (lazy, name)
        for name in own.variables:
            assert root[name].encoding == own[name].encoding, (lazy, name)
        xr.testing.assert_identical(_own_dataset(dt["g"]), _own_dataset(reference["g"]))
        assert {node._close for node in dt.subtree} == {_close_nothing}, lazy
        if cdi:
            assert set(dt.to_dataset(inherit=False).xindexes) == indexed, lazy

    if layout != "dimension-size":
        full = xr.open_datatree(store, **zarr_kwargs)[group].to_dataset(inherit="all_coords")
        expected = {name for name in full.coords if name not in own.variables} - dropped
        assert set(trees[False].dataset.coords) == expected | set(own.coords)


# Layouts of the review of #189: (groups, the group to open, and the group each
# variable of the merged root comes from). Each name comes from the nearest group
# that holds it, with its status there, even when that group's variable is left
# out; the fit is judged against the variables kept so far.
_NEAREST_LAYOUTS: dict[str, tuple[list[tuple[str, xr.Dataset]], str, dict[str, str]]] = {
    # `/a`'s `q` on `t` is left out beside the root's data variable `t` (on
    # 0.7.0 it was merged in, with a warning, and `t` became a coordinate on
    # some opens); `/`'s `q` does not take its place.
    "farther-does-not-fill-in": (
        [
            ("/", xr.Dataset({"q": ("y", [9, 9, 9, 9])}, coords={"y": [0, 1, 2, 3]})),
            ("a", xr.Dataset({"q": ("t", [1, 2, 3])})),
            ("a/b", xr.Dataset({"t": ("x", [5, 6])})),
        ],
        "a/b",
        {"t": "a/b", "y": "/"},
    ),
    # As on 0.7.0: the coordinate `t` on `x` stays beside `r` on `t`.
    "coordinate-named-like-a-dimension": (
        [
            ("/", xr.Dataset(coords={"t": ("x", [1, 2]), "x": [0, 1]})),
            ("a", xr.Dataset({"r": ("t", [1.0, 2.0, 3.0])}, coords={"y": [5, 6]})),
        ],
        "a",
        {"r": "a", "y": "a", "t": "/", "x": "/"},
    ),
    # As on 0.7.0: `v` and `lat` on `t` stay beside the root's coordinate `t` on `k`.
    "variables-on-a-dimension-named-like-a-coordinate": (
        [
            (
                "/",
                xr.Dataset(
                    {"v": ("t", [1.0, 2.0, 3.0])},
                    coords={"t": [10, 20, 30], "lat": ("t", [4.0, 5.0, 6.0])},
                ),
            ),
            ("c", xr.Dataset({"v2": ("k", [1.0, 2.0])}, coords={"t": ("k", [0.5, 1.5])})),
        ],
        "c",
        {"v2": "c", "t": "c", "v": "/", "lat": "/"},
    ),
    # The same name in `/` (a coordinate) and `/a` (a data variable): `/a`'s,
    # a data variable (on 0.7.0 too, with a warning).
    "closer-data-variable": (
        [
            ("/", xr.Dataset({"d": ("k", [0.0, 0.0])}, coords={"s": ("k", [1.0, 2.0])})),
            ("a", xr.Dataset({"s": ("k", [3.0, 4.0])})),
            ("a/c", xr.Dataset({"p": ("k", [1.0, 2.0])})),
        ],
        "a/c",
        {"p": "a/c", "s": "a", "d": "/"},
    ),
    # The same name in `/` (a data variable) and `/a` (a coordinate): `/a`'s, a
    # coordinate (on 0.7.0 a data variable, with a warning).
    "closer-coordinate": (
        [
            ("/", xr.Dataset({"s": ("k", [1.0, 2.0])})),
            ("a", xr.Dataset({"e": ("k", [0.0, 0.0])}, coords={"s": ("k", [3.0, 4.0])})),
            ("a/c", xr.Dataset({"p": ("k", [1.0, 2.0])})),
        ],
        "a/c",
        {"p": "a/c", "s": "a", "e": "a"},
    ),
    # A scalar `k` in `/a`: `/`'s `u` on `k` does not fit beside it and is left
    # out (on 0.7.0 the open raised `ValueError`).
    "scalar-in-a-closer-ancestor": (
        [
            ("/", xr.Dataset({"u": ("k", [1.0, 2.0])})),
            ("a", xr.Dataset({"k": 7})),
            ("a/c", xr.Dataset({"p": ("r", [1.0, 2.0])})),
        ],
        "a/c",
        {"p": "a/c", "k": "a"},
    ),
    # An ancestor's scalar `k` beside the root's `v` on `k` is left out, and
    # `/`'s `d` is kept (on 0.7.0 the open raised `ValueError`).
    "scalar-named-like-a-dimension": (
        [
            ("/", xr.Dataset({"k": 7, "d": ("t", [1.0, 2.0, 3.0])})),
            ("c", xr.Dataset({"v": ("k", [1.0, 2.0])})),
        ],
        "c",
        {"v": "c", "d": "/"},
    ),
    # An ancestor's data variable `t` on `x` beside the root's `v` on `t` is
    # left out, and `/`'s indexed `x` is kept (on 0.7.0 it was merged in, with
    # a warning, and the indexed `x` made `t` a coordinate on some opens).
    "data-variable-named-like-a-dimension": (
        [
            ("/", xr.Dataset({"t": ("x", [5.0, 6.0])}, coords={"x": [0, 1]})),
            ("c", xr.Dataset({"v": ("t", [1.0, 2.0, 3.0])})),
        ],
        "c",
        {"v": "c", "x": "/"},
    ),
}


def _write_groups(store: Any, groups: list[tuple[str, xr.Dataset]]) -> None:
    """Write each Dataset of ``groups`` to its group of ``store``, in order."""
    for i, (group, ds) in enumerate(groups):
        ds.to_zarr(store, group=group, mode="a" if i else "w", zarr_format=3, consolidated=False)


@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("cdi", [True, False], ids=["default-indexes", "no-default-indexes"])
@pytest.mark.parametrize("layout", list(_NEAREST_LAYOUTS))
@pytest.mark.parametrize("kind", ["zarr", "icechunk"])
def test_group_open_takes_each_name_from_the_nearest_group(
    tmp_path: Path, kind: str, layout: str, cdi: bool
) -> None:
    """Each variable of the merged root is the one of the nearest group that
    holds it, as `engine="zarr"` opens that group, with its status there, on
    default and lazy opens alike; a farther ancestor never fills in for a
    closer one's variable left out."""
    groups, group, sources = _NEAREST_LAYOUTS[layout]
    store = _store(tmp_path, kind, lambda s: _write_groups(s, groups))
    references = {
        path: xr.open_dataset(store, engine="zarr", consolidated=False, group=path)
        for path in set(sources.values())
    }
    for lazy in (False, True):
        dt = xr.open_datatree(
            store, engine="rustytree", group=group, lazy_indexes=lazy, create_default_indexes=cdi
        )
        root = _own_dataset(dt)
        assert set(root.variables) == set(sources), lazy
        for name, path in sources.items():
            reference = references[path]
            xr.testing.assert_identical(
                root[name].variable.to_base_variable(),
                reference[name].variable.to_base_variable(),
            )
            assert (name in root.coords) == (name in reference.coords), (lazy, name)


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_group_open_root_keeps_its_closer(multilevel_zarr_store: Path, lazy_indexes: bool) -> None:
    """The merged root of a `group=` open has its group's closer, like every
    other node (#182), and closing the tree leaves every node readable."""
    from rustytree.backend import _close_nothing

    dt = xr.open_datatree(
        str(multilevel_zarr_store),
        engine="rustytree",
        group="/volume_a/sweep_0",
        lazy_indexes=lazy_indexes,
    )
    assert dt._close is _close_nothing
    dt.close()
    np.testing.assert_array_equal(dt["temp"].values, np.arange(4.0))
    np.testing.assert_array_equal(dt["x"].values, np.arange(4.0))
    assert dt["dbz"].shape == (8, 16)


# ---- no dask at open (#119) ----

HOURS = "hours since 2020-01-01"


def _time_store(path: Path, units: dict[str, str], calendar: str = "standard") -> Path:
    """An empty root and, per entry of ``units``, a group holding a CF time
    dimension coordinate `t` with those units and a variable along it."""
    root = zarr.create_group(store=str(path), zarr_format=3)
    for name, group_units in units.items():
        group = root.create_group(name)
        t = group.create_array("t", shape=(3,), dtype="int64", dimension_names=("t",))
        t[:] = np.arange(3)
        t.attrs.update({"units": group_units, "calendar": calendar})
        group.create_array("v", shape=(3,), dtype="float32", dimension_names=("t",))[:] = 1.0
    return path


_OPEN_AND_LIST_DASK = """
import json, sys
import xarray as xr
dt = xr.open_datatree(sys.argv[1], engine="rustytree", lazy_indexes=sys.argv[2] == "lazy")
assert dt["a"]["t"].dtype.kind == "M"
print(json.dumps(sorted(m for m in ("dask", "dask.array") if m in sys.modules)))
"""


@pytest.mark.parametrize("mode", ["lazy", "default"])
def test_open_does_not_import_dask(tmp_path: Path, mode: str) -> None:
    """A first open in a fresh process imports nothing of dask (run in a
    child process: this one has dask imported). On a lazy open no coordinate
    is read; on a default open the eager values reach xarray wrapped, never
    bare, and xarray >= 2026.12's default index pass no longer asks whether a
    coordinate is a dask collection (earlier versions imported `dask` there).
    Default time decoding infers the time dtypes from metadata, which asks
    nothing of the kind either."""
    import json
    import subprocess
    import sys

    pytest.importorskip("dask")
    store = _time_store(tmp_path / "t.zarr", {"a": HOURS, "b": HOURS})
    child = subprocess.run(
        [sys.executable, "-c", _OPEN_AND_LIST_DASK, str(store), mode],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == []


@pytest.mark.parametrize("infer_dtype", ["data", "metadata"])
def test_padded_reference_year_warns_on_every_open(tmp_path: Path, infer_dtype: str) -> None:
    """xarray warns when it pads a reference year written with fewer than four
    digits, even when the dates decode to `datetime64`: every open warns, as
    on `engine="zarr"`, whichever way the time dtype is inferred."""
    from xarray.coding.common import SerializationWarning

    store = _time_store(tmp_path / "t.zarr", {"a": "hours since 10-01-01"}, "proleptic_gregorian")
    decode_times = xr.coders.CFDatetimeCoder(time_unit="s", infer_dtype=infer_dtype)
    for _ in range(2):
        with pytest.warns(SerializationWarning, match="Ambiguous reference date"):
            dt = xr.open_datatree(
                str(store), engine="rustytree", lazy_indexes=True, decode_times=decode_times
            )
        assert dt["a"]["t"].dtype == np.dtype("datetime64[s]")


# ---- the backend tree: one copy per node (#119) ----


def _closing_groups(paths: list[str], closed: list[str]) -> dict[str, xr.Dataset]:
    """A Dataset per path, in the given order, each with a closer that records
    its path in ``closed``; every child inherits the root's `x`."""
    groups: dict[str, xr.Dataset] = {}
    for i, path in enumerate(paths):
        if path == "/":
            ds = xr.Dataset(coords={"x": [1, 2, 3]}, attrs={"node": path})
        else:
            ds = xr.Dataset({"v": ("x", np.arange(3) + i)}, attrs={"node": path})
        ds.set_close(lambda path=path: closed.append(path))
        groups[path] = ds
    return groups


def _shape(dt: xr.DataTree) -> list[tuple[str, str | None, list[str]]]:
    return [(node.path, node.name, list(node.children)) for node in dt.subtree]


_PATHS = ["/", "/b", "/a", "/b/z", "/a/y", "/b/w", "/a/y/deep"]


def test_tree_matches_from_dict_and_closes_each_group_once() -> None:
    from rustytree.backend import _datatree_from_groups

    closed: list[str] = []
    groups = _closing_groups(_PATHS, closed)
    dt = _datatree_from_groups(groups)
    expected = xr.DataTree.from_dict(groups)
    assert _shape(dt) == _shape(expected)
    assert dt.identical(expected)
    for node in dt.subtree:
        assert node.attrs["node"] == node.path

    assert closed == []
    dt.close()
    assert sorted(closed) == sorted(_PATHS)
    dt.close()
    assert sorted(closed) == sorted(_PATHS)


def test_missing_parent_falls_back_to_from_dict() -> None:
    from rustytree.backend import _datatree_from_groups

    closed: list[str] = []
    groups = _closing_groups(["/", "/a/b"], closed)
    dt = _datatree_from_groups(groups)
    assert _shape(dt) == _shape(xr.DataTree.from_dict(groups))
    assert [node.path for node in dt.subtree] == ["/", "/a", "/a/b"]
    dt.close()
    assert sorted(closed) == ["/", "/a/b"]


def test_misaligned_group_raises_as_from_dict_and_closes_every_group() -> None:
    from rustytree.backend import _datatree_from_groups

    closed: list[str] = []
    groups = _closing_groups(_PATHS, closed)
    groups["/a/y"] = xr.Dataset({"v": ("x", [1, 2])})  # 2 labels against the root's 3
    groups["/a/y"].set_close(lambda: closed.append("/a/y"))
    with pytest.raises(ValueError) as from_dict_error:
        xr.DataTree.from_dict(groups)
    with pytest.raises(ValueError) as error:
        _datatree_from_groups(groups)
    assert str(error.value) == str(from_dict_error.value)
    assert sorted(closed) == sorted(_PATHS)


def test_two_misaligned_groups_out_of_pre_order_raise_from_dicts_error() -> None:
    """With more than one misaligned group, which one the error names depends
    on the attach order. An Icechunk walk lists groups in byte order, which is
    not pre-order when a name holds a byte below `/` (`/data-qc` sorts before
    `/data/s0`). The error is `from_dict`'s own, and every group is closed
    once."""
    from rustytree.backend import _datatree_from_groups

    closed: list[str] = []
    paths = ["/", "/data", "/data-qc", "/data-qc/s0", "/data/s0"]
    groups = _closing_groups(paths, closed)
    for path, size in (("/data/s0", 2), ("/data-qc/s0", 4)):  # against the root's 3
        groups[path] = xr.Dataset({"v": ("x", np.arange(size))})
        groups[path].set_close(lambda path=path: closed.append(path))
    with pytest.raises(ValueError) as from_dict_error:
        xr.DataTree.from_dict(groups)
    with pytest.raises(type(from_dict_error.value)) as error:
        _datatree_from_groups(groups)
    assert str(error.value) == str(from_dict_error.value)
    assert "/data-qc/s0" in str(error.value)
    # Raised as `from_dict` raises it, not chained to the first attempt's error.
    assert _exception_chain(error.value) == _exception_chain(from_dict_error.value)
    assert sorted(closed) == sorted(paths)


def _exception_chain(exc: BaseException | None) -> list[tuple[type, str]]:
    """``exc`` and every exception it was raised while handling."""
    chain = []
    while exc is not None:
        chain.append((type(exc), str(exc)))
        exc = exc.__context__
    return chain


def _backend_groups(store: Path, lazy_indexes: bool) -> dict[str, xr.Dataset]:
    """The backend's unindexed Dataset of each group of ``store``, as
    `open_datatree` builds them before the tree."""
    from rustytree import _rustytree
    from rustytree.backend import _node_to_dataset

    decoding = {
        "mask_and_scale": True,
        "decode_times": True,
        "concat_characters": True,
        "decode_coords": True,
        "drop_variables": None,
        "use_cftime": None,
        "decode_timedelta": None,
    }
    tree = _rustytree.open_datatree(str(store), eager_coords=not lazy_indexes)
    return {
        path: _node_to_dataset(node, **decoding, lazy_indexes=lazy_indexes)
        for path, node in tree.items()
    }


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_node_closers_are_the_helpers(multilevel_zarr_store: Path, lazy_indexes: bool) -> None:
    """Each node gets its Dataset's closer, or None where the Dataset has none,
    exactly as `datatree_from_dict_with_io_cleanup` gives them."""
    from xarray.backends.common import datatree_from_dict_with_io_cleanup

    from rustytree.backend import _datatree_from_groups

    groups = _backend_groups(multilevel_zarr_store, lazy_indexes)
    built = _datatree_from_groups(groups)
    expected = datatree_from_dict_with_io_cleanup(groups)
    closers = {node.path: node._close for node in built.subtree}
    assert closers == {node.path: node._close for node in expected.subtree}
    assert closers == {path: ds._close for path, ds in groups.items()}


@pytest.mark.parametrize("group", [None, "volume_a"], ids=["full", "group"])
@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_opened_node_closers_are_the_helpers(
    multilevel_zarr_store: Path,
    monkeypatch: pytest.MonkeyPatch,
    lazy_indexes: bool,
    group: str | None,
) -> None:
    """Through the backend's `open_datatree`, full tree and a literal `group=`
    subtree (whose merged root keeps the subtree root's closer, #182), no node
    is without a closer, as with `datatree_from_dict_with_io_cleanup`."""
    from xarray.backends.common import datatree_from_dict_with_io_cleanup

    from rustytree import backend

    def closer_less(dt: xr.DataTree) -> list[str]:
        return [node.path for node in dt.subtree if node._close is None]

    entrypoint = backend.RustytreeBackendEntrypoint()
    kwargs = {"lazy_indexes": lazy_indexes, "group": group}
    built = closer_less(entrypoint.open_datatree(str(multilevel_zarr_store), **kwargs))
    monkeypatch.setattr(backend, "_datatree_from_groups", datatree_from_dict_with_io_cleanup)
    assert built == closer_less(entrypoint.open_datatree(str(multilevel_zarr_store), **kwargs))
    assert built == []


def test_tree_of_closer_less_groups_pickles_after_load(multilevel_zarr_store: Path) -> None:
    """A node of a Dataset without a closer holds no closer, so it keeps no
    reference to the unloaded backend Dataset (whose arrays on a local store
    refuse to be pickled): the loaded tree pickles."""
    import pickle

    from rustytree.backend import _datatree_from_groups

    groups = _backend_groups(multilevel_zarr_store, lazy_indexes=True)
    for ds in groups.values():
        ds.set_close(None)
    dt = _datatree_from_groups(groups)
    assert all(node._close is None for node in dt.subtree)
    loaded = dt.load()
    xr.testing.assert_identical(pickle.loads(pickle.dumps(loaded)), loaded)


def test_open_attaches_each_node_without_copying_it(
    multilevel_zarr_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backend makes each node once: `DataTree.from_dict` attached a copy
    of every node it had just made."""
    from rustytree.backend import RustytreeBackendEntrypoint, _RustyDataStore

    copies: list[str] = []
    original = xr.DataTree.copy

    def counting_copy(self: xr.DataTree, *args: object, **kwargs: object) -> xr.DataTree:
        copies.append(self.path)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(xr.DataTree, "copy", counting_copy)
    closed: list[str] = []
    monkeypatch.setattr(_RustyDataStore, "close", lambda self: closed.append(self._node["path"]))

    dt = RustytreeBackendEntrypoint().open_datatree(str(multilevel_zarr_store))
    assert copies == []
    paths = ["/", "/volume_a", "/volume_a/sweep_0", "/volume_a/sweep_1"]
    assert [node.path for node in dt.subtree] == paths
    dt.close()
    assert sorted(closed) == paths
    dt.close()
    assert sorted(closed) == paths

    opened = xr.open_datatree(str(multilevel_zarr_store), engine="rustytree")
    expected = xr.open_datatree(str(multilevel_zarr_store), engine="zarr", consolidated=False)
    xr.testing.assert_identical(opened, expected)


def test_backend_class_as_engine_opens_the_same(
    multilevel_zarr_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`engine=RustytreeBackendEntrypoint` gives what the name gives, without
    asking xarray for the list of engines, which imports every installed
    engine plugin (#290): the docs show it as the faster first open.
    """
    from rustytree import RustytreeBackendEntrypoint

    store = str(multilevel_zarr_store)
    by_name: dict[str, Any] = {"engine": "rustytree"}
    named = (
        xr.open_datatree(store, **by_name),
        xr.open_groups(store, **by_name),
        xr.open_dataset(store, group="/volume_a", **by_name),
    )

    def no_list_engines() -> None:
        raise AssertionError("xarray listed every engine")

    monkeypatch.setattr("xarray.backends.plugins.list_engines", no_list_engines)
    by_class: dict[str, Any] = {"engine": RustytreeBackendEntrypoint}
    tree = xr.open_datatree(store, **by_class)
    groups = xr.open_groups(store, **by_class)
    dataset = xr.open_dataset(store, group="/volume_a", **by_class)

    assert [node.path for node in tree.subtree] == [node.path for node in named[0].subtree]
    assert list(groups) == list(named[1])
    pairs = [(dataset, named[2])]
    pairs += [(groups[path], named[1][path]) for path in groups]
    pairs += [
        (node.to_dataset(inherit=False), named[0][node.path].to_dataset(inherit=False))
        for node in tree.subtree
    ]
    for actual, expected in pairs:
        xr.testing.assert_identical(actual, expected)
        assert actual.encoding == expected.encoding
        for name, variable in actual.variables.items():
            assert variable.encoding == expected[name].encoding


# ---- KTWX smoke (network-free) ----


@pytest.mark.skipif(not ktwx_repo_available(), reason=KTWX_SKIP_REASON)
def test_ktwx_open_via_engine_returns_datatree() -> None:
    """Smoke test that engine="rustytree" works end-to-end on the user's
    actual radar repo. We don't assert on contents (schema may evolve);
    only that the call succeeds and returns a real `DataTree`.
    """
    dt = xr.open_datatree(str(KTWX_PATH), engine="rustytree")
    assert isinstance(dt, xr.DataTree)
    # At least the root should be present.
    assert dt.path == "/"
