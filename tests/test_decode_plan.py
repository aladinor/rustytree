"""A tree open decodes each group layout once and replays it (`_decode_plan`).

The first group of each layout (variable names, dtypes, dimension names,
attributes, codecs) goes through xarray's `decode_cf_variables`; every other
group of that layout is rebuilt from a plan recorded from it. These tests
check that an open with plans gives the tree an open without them gives
(`_decode_plan.ENABLED = False`, which leaves every group to xarray), and the
same group Datasets as xarray's `StoreBackendEntrypoint`; that plans are
recorded and replayed where expected, and left to xarray where a plan cannot
reproduce the decode; that they live no longer than their open; and that
concurrent opens give identical trees.

Also tested here: that no group's inputs are decoded twice (xarray changes
some input attributes in place), that xarray's decode errors and warnings
reach the caller as without plans (a warning once per layout and open), that
an open leaves the process-wide state of the `warnings` module alone, and
that xarray's ``create_default_indexes`` keeps its meaning on default and
lazy opens.

CF times (the last section): plans are used on default opens, whose time
decoding is xarray's ``CFDatetimeCoder(infer_dtype="metadata")``; a layout
whose time dtype xarray infers from values is not planned; a replayed group
keeps xarray's check that values decode to the dtype metadata gave; and
every form of the time options gives the tree an open without plans gives.
Each is compared with an open without plans and, where it applies, with
``engine="zarr"``.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import subprocess
import sys
import textwrap
import threading
from types import MappingProxyType
import warnings
import weakref
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from xarray.core import indexing

from rustytree import _decode_plan, _rustytree, backend

HOURS = "hours since 2020-01-01"


def _arr(group: zarr.Group, name: str, values: Any, dims: tuple, **attrs: Any) -> None:
    values = np.asarray(values)
    dtype = str if values.dtype.kind == "O" else values.dtype
    a = group.create_array(name, shape=values.shape, dtype=dtype, dimension_names=dims)
    a[...] = values
    a.attrs.update(attrs)


def _write_cf_group(group: zarr.Group, nx: int) -> None:
    """Layout "cf": CF times with bounds, packed and masked data, timedeltas,
    flags, strings, a scalar grid mapping and a group `coordinates`
    attribute. ``nx`` sets the shape, which a layout does not include."""
    group.attrs.update({"title": "cf", "coordinates": "crs"})
    _arr(
        group, "time", np.arange(3), ("time",), units=HOURS, calendar="standard", bounds="time_bnds"
    )
    _arr(group, "time_bnds", np.arange(6).reshape(3, 2), ("time", "nv"), units=HOURS)
    _arr(group, "x", np.arange(nx) + 0.5, ("x",), units="km")
    _arr(group, "lat", np.linspace(10, 20, nx).astype("float32"), ("x",), units="degrees_north")
    _arr(group, "crs", np.array(0, dtype="int32"), (), grid_mapping_name="latitude_longitude")
    packed = (np.arange(3 * nx).reshape(3, nx) - 1).astype("int16")
    cf = {"scale_factor": 0.5, "add_offset": 10.0, "_FillValue": -1, "units": "K"}
    _arr(group, "temp", packed, ("time", "x"), coordinates="lat", grid_mapping="crs", **cf)
    _arr(group, "lag", np.array([60, 120, 180], dtype="int32"), ("time",), units="seconds")
    _arr(group, "lag_typed", np.arange(3), ("time",), units="hours", dtype="timedelta64[ns]")
    _arr(group, "flag", np.array(1, dtype="int8"), (), flag_values=[0, 1])
    _arr(group, "label", np.array(["a", "bb", "ccc"], dtype=object), ("time",))
    _arr(group, "code", np.array(["x", "yy", "zzz"]), ("time",))
    _arr(group, "name", np.array("site", dtype=object), ())
    # KLOT's `_FillValue` wire form: float64 NaN, base64.
    _arr(group, "dbz", np.ones((3, nx)), ("time", "x"), _FillValue="AAAAAAAA+H8=", units="dBZ")


def _write_sweep_group(group: zarr.Group, nazimuth: int) -> None:
    """Layout "sweep": dimension coordinates and a moment with a base64
    `_FillValue`, as in a radar sweep."""
    group.attrs["sweep_number"] = 0
    _arr(group, "azimuth", np.linspace(0, 359, nazimuth), ("azimuth",), units="degrees")
    _arr(group, "range", np.arange(4) * 250.0, ("range",), units="m")
    moment = np.zeros((nazimuth, 4), dtype="float32")
    _arr(group, "DBZH", moment, ("azimuth", "range"), _FillValue="AAAAAAA4j8A=", units="dBZ")
    _arr(group, "sweep_mode", np.array("azimuth_surveillance", dtype=object), ())


def _write_bool_group(group: zarr.Group) -> None:
    """Layout "bool": xarray decodes `dtype: bool` through a wrapper a plan
    does not replay, so this layout is always decoded by xarray."""
    _arr(group, "ok", np.array([1, 0, 1], dtype="int8"), ("t",), dtype="bool")
    _arr(group, "t", np.arange(3.0), ("t",))


def _write_tree(root: zarr.Group) -> None:
    root.attrs["title"] = "decode plans"
    _arr(root, "station", np.array(7, dtype="int32"), (), long_name="station number")
    for i, nx in enumerate((2, 3, 4)):
        cf = root.create_group(f"cf_{i}")
        _write_cf_group(cf, nx)
        for j, nazimuth in enumerate((6, 8)):
            _write_sweep_group(cf.create_group(f"sweep_{j}"), nazimuth + i)
    for i in range(2):
        _write_bool_group(root.create_group(f"bool_{i}"))


@pytest.fixture(scope="module")
def tree_stores(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """The tree as a Zarr v3 directory and as an icechunk repository: the
    walk builds the variables of each through its own code."""
    base = tmp_path_factory.mktemp("decode_plan")
    zarr_path = base / "tree.zarr"
    _write_tree(zarr.create_group(store=str(zarr_path), zarr_format=3))
    repo_path = base / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(repo_path)))
    session = repo.writable_session("main")
    _write_tree(zarr.create_group(store=session.store, zarr_format=3))
    session.commit("init")
    return {"zarr": zarr_path, "icechunk": repo_path}


def _source(stores: dict[str, Path], kind: str) -> Any:
    if kind == "zarr":
        return str(stores["zarr"])
    storage = icechunk.local_filesystem_storage(str(stores["icechunk"]))
    return icechunk.Repository.open(storage).readonly_session("main").store


def _wrapper_chain(data: Any) -> list[str]:
    """The types of ``data`` and of the arrays it wraps, outermost first."""
    chain = [type(data).__name__]
    while isinstance(data, indexing.ExplicitlyIndexed) and not isinstance(
        data, indexing.PandasIndexingAdapter
    ):
        data = getattr(data, "array", None)
        if data is None:
            break
        chain.append(type(data).__name__)
    return chain


def _describe_dataset(ds: xr.Dataset) -> dict[str, Any]:
    """Everything about ``ds`` that the open decides, without reading values."""
    return {
        "attrs": repr(dict(ds.attrs)),
        "encoding": repr(dict(ds.encoding)),
        "order": list(ds.variables),
        "sizes": list(ds.sizes.items()),
        "coords": list(ds.coords),
        "indexes": {name: type(index).__name__ for name, index in ds.xindexes.items()},
        "closer": ds._close is not None,
        "vars": {
            name: (
                type(var).__name__,
                var.dims,
                var.dtype,
                var.shape,
                repr(dict(var.attrs)),
                {k: repr(v) for k, v in var.encoding.items()},
                var._in_memory,
                _wrapper_chain(var._data),
            )
            for name, var in ds.variables.items()
        },
    }


def _describe_tree(dt: xr.DataTree) -> dict[str, Any]:
    return {node.path: _describe_dataset(node.to_dataset(inherit=False)) for node in dt.subtree}


def _values(dt: xr.DataTree) -> dict[str, np.ndarray]:
    return {
        f"{node.path}/{name}": var.values
        for node in dt.subtree
        for name, var in node.to_dataset(inherit=False).variables.items()
    }


def _snapshot(dt: xr.DataTree) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The description of ``dt``, then its values (reading them caches them,
    which the description would show)."""
    return _describe_tree(dt), _values(dt)


def _assert_same_snapshot(actual: tuple, expected: tuple) -> None:
    (actual_desc, actual_values), (expected_desc, expected_values) = actual, expected
    assert actual_desc == expected_desc
    assert actual_values.keys() == expected_values.keys()
    for key, values in expected_values.items():
        np.testing.assert_array_equal(actual_values[key], values, err_msg=key)
        assert actual_values[key].dtype == values.dtype, key


def _assert_same_tree(actual: xr.DataTree, expected: xr.DataTree) -> None:
    _assert_same_snapshot(_snapshot(actual), _snapshot(expected))


class _Counts:
    """Counts of recorded, unplannable and replayed layouts (thread-safe)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.counts: Counter[str] = Counter()
        lock = threading.Lock()
        make_plan, replay = _decode_plan._make_plan, _decode_plan._replay

        def counting_make_plan(*args: Any, **kwargs: Any) -> Any:
            plan = make_plan(*args, **kwargs)
            with lock:
                self.counts["recorded" if plan is not None else "unplannable"] += 1
            return plan

        def counting_replay(*args: Any, **kwargs: Any) -> Any:
            out = replay(*args, **kwargs)
            with lock:
                self.counts["replayed"] += 1
            return out

        monkeypatch.setattr(_decode_plan, "_make_plan", counting_make_plan)
        monkeypatch.setattr(_decode_plan, "_replay", counting_replay)


def _run_threads(
    work: Callable[[Any, threading.Barrier], Any], cases: Sequence[Any], timeout: float = 120
) -> list[Any]:
    """``work(case, barrier)`` for each case, each on its own thread, all
    released together by ``barrier``. Returns the results in order; fails
    the test with the first exception a worker raised, or if a worker has
    not finished within ``timeout`` seconds (the threads are daemons, so a
    stuck one cannot keep the test process alive)."""
    barrier = threading.Barrier(len(cases), timeout=timeout)
    results: list[Any] = [None] * len(cases)
    errors: list[BaseException] = []

    def run(index: int, case: Any) -> None:
        try:
            results[index] = work(case, barrier)
        except BaseException as exc:  # reported below
            errors.append(exc)
            barrier.abort()  # release the others instead of leaving them waiting

    threads = [
        threading.Thread(target=run, args=(i, case), daemon=True) for i, case in enumerate(cases)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout)
    assert not any(thread.is_alive() for thread in threads), "a worker did not finish"
    if errors:
        raise errors[0]
    return results


def _open(source: Any, enabled: bool, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> Any:
    """``xr.open_datatree`` with decode plans on or off. Returns the tree, or
    the type and message of the exception the open raised."""
    monkeypatch.setattr(_decode_plan, "ENABLED", enabled)
    try:
        return xr.open_datatree(source, engine="rustytree", **kwargs)
    except Exception as exc:  # compared, not swallowed
        return (type(exc), str(exc))


_OPTIONS: dict[str, dict[str, Any]] = {
    "defaults": {},
    "lazy_indexes": {"lazy_indexes": True},
    "mask_and_scale=False": {"mask_and_scale": False},
    "decode_times=False": {"decode_times": False, "lazy_indexes": True},
    "decode_timedelta=False": {"decode_timedelta": False},
    "concat_characters=False": {"concat_characters": False, "lazy_indexes": True},
    "decode_coords=False": {"decode_coords": False},
    "decode_coords=all": {"decode_coords": "all", "lazy_indexes": True},
    "drop_variables": {"drop_variables": ["temp", "azimuth"], "lazy_indexes": True},
    "group_filter": {"group_filter": "*/sweep_1", "lazy_indexes": True},
    "group": {"group": "cf_1"},
    "group-lazy": {"group": "cf_1", "lazy_indexes": True},
    "use_cftime=False": {"use_cftime": False},
    "decode_times-mapping": {"decode_times": {"time_bnds": False}, "lazy_indexes": True},
    "decode_times={}": {"decode_times": {}},
    "metadata-coder": {
        "decode_times": xr.coders.CFDatetimeCoder(time_unit="s", infer_dtype="metadata")
    },
    # xarray infers the time dtype from the values: the "cf" layout, which
    # has CF times, is decoded by xarray group by group.
    "data-coder": {"decode_times": xr.coders.CFDatetimeCoder(time_unit="s")},
}


@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("kind", ["zarr", "icechunk"])
@pytest.mark.parametrize("options", list(_OPTIONS))
def test_open_matches_an_open_without_plans(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch, kind: str, options: str
) -> None:
    kwargs = _OPTIONS[options]
    counts = _Counts(monkeypatch)
    actual = _open(_source(tree_stores, kind), True, monkeypatch, **kwargs)
    plan_counts = dict(counts.counts)
    expected = _open(_source(tree_stores, kind), False, monkeypatch, **kwargs)
    assert isinstance(actual, xr.DataTree), actual
    _assert_same_tree(actual, expected)
    if options == "data-coder":
        # The root and the "sweep" layout are recorded and the "sweep"
        # groups replayed; the "cf" and "bool" layouts are not planned.
        assert plan_counts == {"recorded": 2, "replayed": 5, "unplannable": 2}
    elif options in ("defaults", "lazy_indexes", "use_cftime=False", "metadata-coder"):
        # The root, three "cf" groups and six "sweep" groups: one of each
        # layout recorded, the other seven replayed. The two "bool" groups
        # are decoded by xarray.
        assert plan_counts == {"recorded": 3, "replayed": 7, "unplannable": 1}
    elif options not in ("group", "group-lazy", "group_filter"):
        assert plan_counts["recorded"] >= 2, plan_counts
        assert plan_counts["replayed"] >= 6, plan_counts
        assert plan_counts["unplannable"] >= 1, plan_counts
    else:
        assert plan_counts.get("replayed", 0) >= 1, plan_counts


def test_signatures_ignore_shape_only(tree_stores: dict[str, Path]) -> None:
    """Both walks give each variable a signature: the same for the same
    metadata in groups of other shapes, different for other metadata."""
    for path in (tree_stores["zarr"], tree_stores["icechunk"]):
        tree = _rustytree.open_datatree(str(path))
        sigs = {
            (group, var["name"]): var["sig"] for group, node in tree.items() for var in node["vars"]
        }
        assert all(isinstance(sig, str) for sig in sigs.values())
        assert sigs[("/cf_0", "temp")] == sigs[("/cf_2", "temp")]
        assert sigs[("/cf_0/sweep_0", "DBZH")] == sigs[("/cf_2/sweep_1", "DBZH")]
        assert sigs[("/cf_0", "time")] != sigs[("/cf_0", "time_bnds")]
        assert sigs[("/cf_0", "x")] != sigs[("/cf_0", "lat")]  # dims and dtype differ
        assert sigs[("/cf_0", "time")] != sigs[("/cf_0", "lag_typed")]  # attributes differ


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_group_matches_the_store_entrypoint(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch, lazy_indexes: bool
) -> None:
    """Every group of an open with plans is the Dataset xarray's store
    entrypoint builds from it, replayed groups included."""
    from xarray.backends.store import StoreBackendEntrypoint

    from rustytree._index import attach_lazy_indexes

    kwargs = {
        "mask_and_scale": True,
        "decode_times": True,
        "concat_characters": True,
        "decode_coords": True,
        "drop_variables": None,
        "use_cftime": None,
        "decode_timedelta": None,
    }
    monkeypatch.setattr(_decode_plan, "ENABLED", True)
    counts = _Counts(monkeypatch)
    tree = _rustytree.open_datatree(str(tree_stores["zarr"]), eager_coords=not lazy_indexes)
    plans = _decode_plan.OpenPlans()
    for path, node in tree.items():
        actual = backend._node_to_dataset(node, **kwargs, lazy_indexes=lazy_indexes, plans=plans)
        # The options `_node_to_dataset` passes to xarray: default time
        # decoding as `CFDatetimeCoder(infer_dtype="metadata")`.
        resolved = backend._time_decoding(kwargs, [var["name"] for var in node["vars"]])
        expected = StoreBackendEntrypoint().open_dataset(backend._RustyDataStore(node), **resolved)
        if lazy_indexes:
            expected = attach_lazy_indexes(expected)
        actual_desc, expected_desc = _describe_dataset(actual), _describe_dataset(expected)
        if lazy_indexes and expected.xindexes:
            # `attach_lazy_indexes` returns a Dataset without the closer.
            expected_desc["closer"] = True
        assert actual_desc == expected_desc, path
        for name, var in expected.variables.items():
            np.testing.assert_array_equal(actual[name].values, var.values, err_msg=f"{path}/{name}")
    assert len(plans.decodes) == 4  # root, "cf", "sweep" and "bool" layouts
    # The groups compared above include replayed ones.
    assert counts.counts == {"recorded": 3, "replayed": 7, "unplannable": 1}


def test_plans_do_not_outlive_their_open(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caches are made per open and dropped with it: nothing from one
    open is kept for the next, so they need no size bound."""
    made: list[weakref.ref] = []

    class Recorded(_decode_plan.OpenPlans):
        __slots__ = ("__weakref__",)

        def __init__(self) -> None:
            super().__init__()
            made.append(weakref.ref(self))

    monkeypatch.setattr(backend, "OpenPlans", Recorded)
    counts = _Counts(monkeypatch)
    trees = [_open(_source(tree_stores, "zarr"), True, monkeypatch, lazy_indexes=True)]
    trees.append(_open(_source(tree_stores, "icechunk"), True, monkeypatch))
    # Both opens recorded and replayed plans, so the caches were filled.
    assert counts.counts == {"recorded": 6, "replayed": 14, "unplannable": 2}
    gc.collect()
    assert len(made) == 2
    assert [ref() for ref in made] == [None, None]
    assert all(isinstance(dt, xr.DataTree) for dt in trees)


def test_one_group_open_makes_no_plans(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-group open has no group to replay a plan for, so it records
    none: `open_dataset`, and `open_datatree` of a group without children
    (its ancestors are opened one by one)."""
    counts = _Counts(monkeypatch)
    dt = _open(_source(tree_stores, "zarr"), True, monkeypatch, group="cf_0/sweep_0")
    assert "DBZH" in dt
    ds = xr.open_dataset(str(tree_stores["zarr"]), engine="rustytree", group="cf_0")
    assert "temp" in ds
    assert counts.counts == {}


def test_concurrent_opens_give_identical_trees(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opens on several threads at once each give the tree of a lone open
    without plans, each replaying its own plans (CF time layouts included),
    and leave `warnings.showwarning` and `xarray.coding.times` as they found
    them.

    `warnings.filters` is not compared: xarray's metadata time inference
    enters `warnings.catch_warnings()`, which is not thread-safe, so
    overlapping opens on any engine can leave a filter behind (see
    `test_time_decoding.py`). That rustytree itself changes no warning
    state is checked in a single thread by
    `test_decode_warnings_and_the_warnings_state_under_default_filters`."""
    from xarray.coding import times

    times_before = {name: getattr(times, name) for name in dir(times)}
    expected = {
        (kind, lazy): _snapshot(
            _open(_source(tree_stores, kind), False, monkeypatch, lazy_indexes=lazy)
        )
        for kind in ("zarr", "icechunk")
        for lazy in (False, True)
    }
    monkeypatch.setattr(_decode_plan, "ENABLED", True)
    counts = _Counts(monkeypatch)
    showwarning_before = warnings.showwarning
    cases = list(expected) * 4

    def open_case(case: tuple[str, bool], barrier: threading.Barrier) -> xr.DataTree:
        kind, lazy = case
        source = _source(tree_stores, kind)
        barrier.wait()
        return xr.open_datatree(source, engine="rustytree", lazy_indexes=lazy)

    results = _run_threads(open_case, cases)
    for case, actual in zip(cases, results, strict=True):
        _assert_same_snapshot(_snapshot(actual), expected[case])
    # Every open recorded its three plannable layouts and replayed the rest.
    n = len(cases)
    assert counts.counts == {"recorded": 3 * n, "replayed": 7 * n, "unplannable": n}
    assert warnings.showwarning is showwarning_before
    times_after = {name: getattr(times, name) for name in dir(times)}
    assert times_after.keys() == times_before.keys()
    assert all(times_after[name] is times_before[name] for name in times_before)


# -- fallback: anything a plan cannot reproduce goes to xarray -----------------


@pytest.mark.parametrize("broken", ["_variable_plan", "_replay_variable", "short route"])
def test_a_failing_plan_falls_back_to_xarray(
    tree_stores: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    broken: str,
) -> None:
    """An exception while making or replaying a plan, or while building a
    group Dataset from its coordinates (`backend._group_dataset`), never
    reaches the caller: the group is decoded by xarray, or built by the
    Dataset constructor, and the tree is the one an open without plans
    gives. Each failure is logged at DEBUG level with its traceback and the
    group's path, and nothing louder."""
    expected = _open(_source(tree_stores, "icechunk"), False, monkeypatch, lazy_indexes=True)
    calls: list[str] = []

    def fail(*args: Any, **kwargs: Any) -> Any:
        calls.append(broken)
        raise RuntimeError("plan failure")

    caplog.set_level(logging.DEBUG, logger="rustytree")
    with monkeypatch.context() as patched:
        if broken == "short route":
            patched.setattr(xr.Dataset, "reset_coords", fail)
            logger_name = "rustytree.backend"
        else:
            patched.setattr(_decode_plan, broken, fail)
            logger_name = "rustytree._decode_plan"
        actual = _open(_source(tree_stores, "icechunk"), True, monkeypatch, lazy_indexes=True)
    assert calls, "the broken function was not reached"
    assert isinstance(actual, xr.DataTree), actual
    _assert_same_tree(actual, expected)
    records = [r for r in caplog.records if r.name.startswith("rustytree")]
    assert records
    assert all(r.levelno == logging.DEBUG and r.name == logger_name for r in records)
    assert all(r.exc_info and str(r.exc_info[1]) == "plan failure" for r in records)
    assert all(re.search(r"group '/[^']*'", r.getMessage()) for r in records), [
        r.getMessage() for r in records
    ]


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_a_repeated_dimension_name_warns_as_with_the_dataset_constructor(
    lazy_indexes: bool,
) -> None:
    """A group with a variable such as ``v(x, x)`` is built by the Dataset
    constructor (`backend._group_dataset`): the coordinates route would copy
    the variable more often, and xarray warns about the repeated name at
    every copy. The group is built as the constructor builds it, with as
    many warnings."""
    from rustytree._index import lazy_indexed_coordinates

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data_vars = {"v": xr.Variable(("x", "x"), np.zeros((3, 3)))}
    coord_vars = {"x": xr.Variable(("x",), np.arange(3.0))}

    def built(build: Callable[[], xr.Dataset]) -> tuple[xr.Dataset, int]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ds = build()
        return ds, sum("Duplicate dimension names" in str(w.message) for w in caught)

    coords = lazy_indexed_coordinates if lazy_indexes else xr.Coordinates
    kwargs = {} if lazy_indexes else {"indexes": {}}
    ours, ours_count = built(
        lambda: backend._group_dataset(dict(data_vars), dict(coord_vars), {}, lazy_indexes)
    )
    theirs, theirs_count = built(
        lambda: xr.Dataset(dict(data_vars), coords=coords(dict(coord_vars), **kwargs))
    )
    assert ours_count == theirs_count >= 1
    assert _describe_dataset(ours) == _describe_dataset(theirs)


def test_unknown_wrapper_is_left_to_xarray(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The "bool" layout decodes through `BoolTypeArray`, which no plan
    replays: each of its groups is decoded by xarray."""
    counts = _Counts(monkeypatch)
    dt = _open(_source(tree_stores, "zarr"), True, monkeypatch, group_filter="bool_*")
    assert set(dt.children) == {"bool_0", "bool_1"}
    assert dt["bool_1"]["ok"].dtype == bool
    # The root is recorded; neither "bool" group is replayed.
    assert counts.counts == {"recorded": 1, "unplannable": 1}


def test_use_cftime_keyword_warning_is_issued_once_per_open_with_plans(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """rustytree issues xarray's `FutureWarning` for the deprecated
    ``use_cftime`` keyword itself, once per open and before any group is
    decoded (`backend._warn_use_cftime_keyword`): plans change nothing
    about it, and the layouts are still planned."""

    def warned(enabled: bool) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dt = _open(_source(tree_stores, "zarr"), enabled, monkeypatch, use_cftime=False)
        assert isinstance(dt, xr.DataTree), dt
        return [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]

    counts = _Counts(monkeypatch)
    with_plans = warned(True)
    assert counts.counts == {"recorded": 3, "replayed": 7, "unplannable": 1}
    assert with_plans == warned(False) == [backend._USE_CFTIME_KEYWORD_WARNING]


_MISSING_NAME_SCRIPT = """
    import importlib, json, sys
    module_name, name, path = sys.argv[1:4]
    module = importlib.import_module(module_name)
    saved = getattr(module, name)
    delattr(module, name)
    from rustytree import _decode_plan
    setattr(module, name, saved)
    import xarray as xr

    enabled = _decode_plan.ENABLED
    counts = {}
    make_plan, replay = _decode_plan._make_plan, _decode_plan._replay

    def counting_make_plan(*args, **kwargs):
        plan = make_plan(*args, **kwargs)
        key = "recorded" if plan is not None else "unplannable"
        counts[key] = counts.get(key, 0) + 1
        return plan

    def counting_replay(*args, **kwargs):
        counts["replayed"] = counts.get("replayed", 0) + 1
        return replay(*args, **kwargs)

    _decode_plan._make_plan = counting_make_plan
    _decode_plan._replay = counting_replay

    def assert_identical(actual, expected):
        assert [n.path for n in actual.subtree] == [n.path for n in expected.subtree]
        for node in expected.subtree:
            theirs = node.to_dataset(inherit=False)
            ours = actual[node.path].to_dataset(inherit=False)
            xr.testing.assert_identical(ours, theirs)
            for key, var in theirs.variables.items():
                assert ours[key].dtype == var.dtype, (node.path, key)
                assert repr(ours[key].encoding) == repr(var.encoding), (node.path, key)

    result = {"enabled": enabled}
    options = {
        "default": {},
        "data": {"decode_times": xr.coders.CFDatetimeCoder(infer_dtype="data")},
    }
    for label, kwargs in options.items():
        counts.clear()
        _decode_plan.ENABLED = enabled
        actual = xr.open_datatree(path, engine="rustytree", **kwargs)
        result[label] = dict(counts)
        _decode_plan.ENABLED = False
        assert_identical(actual, xr.open_datatree(path, engine="rustytree", **kwargs))
    print(json.dumps(result))
"""

#: The plan counts of an open of `tree_stores` when the "cf" layout, which
#: holds CF times and timedeltas, is decoded by xarray for every group, and
#: the root and the "sweep" layout are planned (the "bool" layout never is).
_CF_LEFT_TO_XARRAY = {"recorded": 2, "replayed": 5, "unplannable": 2}
#: The same when the "cf" layout is planned too.
_CF_PLANNED = {"recorded": 3, "replayed": 7, "unplannable": 1}


@pytest.mark.parametrize(
    ("module", "name", "expected"),
    [
        # Every plan needs it: plans are off, every group goes to xarray.
        ("xarray.coding.common", "_ElementwiseFunctionArray", None),
        # A time function only makes the time steps it recognises
        # unplannable: the metadata datetime step and the timedelta step are
        # in the "cf" layout of every open; the step of a dtype inferred from
        # values is never planned anyway.
        ("xarray.coding.times", "_decode_cf_datetime_as", (_CF_LEFT_TO_XARRAY,) * 2),
        ("xarray.coding.times", "decode_cf_timedelta", (_CF_LEFT_TO_XARRAY,) * 2),
        ("xarray.coding.times", "decode_cf_datetime", (_CF_PLANNED, _CF_LEFT_TO_XARRAY)),
    ],
)
def test_xarray_without_a_name_the_plans_use(
    tree_stores: dict[str, Path], module: str, name: str, expected: tuple | None
) -> None:
    """Without `_ElementwiseFunctionArray`, importing rustytree still works,
    `ENABLED` is False and every group is decoded by xarray. Without one of
    the time functions plans stay on: the layouts whose time steps it would
    recognise are decoded by xarray for every group, the others are still
    replayed. The tree is the one an open without plans gives, on a default
    open and with ``CFDatetimeCoder(infer_dtype="data")``."""
    result = _run_python(_MISSING_NAME_SCRIPT, module, name, str(tree_stores["zarr"]))
    assert result.returncode == 0, result.stderr
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    if expected is None:
        assert outcome == {"enabled": False, "default": {}, "data": {}}
    else:
        assert outcome == {"enabled": True, "default": expected[0], "data": expected[1]}


# -- decode warnings, errors and inputs ---------------------------------------


def _write_warning_tree(root: zarr.Group) -> None:
    """Groups whose decode warns, of three layouts: "sweep" (CF time and a
    packed moment with a `_FillValue`; xarray warns about ``use_cftime``),
    "fv" and "fw" (a variable with two missing values, which xarray always
    warns about, under two names so the two warnings differ)."""
    for i in range(3):
        sweep = root.create_group(f"sweep_{i}")
        _arr(sweep, "time", np.arange(3), ("time",), units=HOURS)
        packed = np.array([-1, 0, 4 + i], dtype="int16")
        cf = {"_FillValue": -1, "scale_factor": 0.5, "add_offset": 10.0}
        _arr(sweep, "DBZH", packed, ("time",), **cf)
    for name in ("fv", "fw"):
        for i in range(3):
            group = root.create_group(f"{name}_{i}")
            values = np.arange(4, dtype="float32") + i
            _arr(group, name[1], values, ("x",), missing_value=[3, 2])


@pytest.fixture(scope="module")
def warning_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("decode_plan_warnings") / "warns.zarr"
    _write_warning_tree(zarr.create_group(store=str(path), zarr_format=3))
    return path


@pytest.fixture(scope="module")
def error_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three groups of one layout but for the last one's time units, which
    xarray's decode refuses."""
    path = tmp_path_factory.mktemp("decode_plan_errors") / "errors.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    for name, units in (("a", HOURS), ("b", HOURS), ("c", "foo since bar")):
        _arr(root.create_group(name), "t", np.arange(2), ("t",), units=units)
    return path


class _DecodedInputs:
    """Every input variable xarray's `decode_cf_variable` is given, by
    identity (the variables are kept alive, so no identity is reused)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import xarray.conventions

        self.inputs: list[Any] = []
        decode = xarray.conventions.decode_cf_variable

        def recording(name: Any, var: Any, *args: Any, **kwargs: Any) -> Any:
            self.inputs.append(var)
            return decode(name, var, *args, **kwargs)

        monkeypatch.setattr(xarray.conventions, "decode_cf_variable", recording)

    def decoded_twice(self) -> int:
        return len(self.inputs) - len({id(var) for var in self.inputs})


@pytest.mark.filterwarnings("ignore::FutureWarning", "ignore::xarray.SerializationWarning")
@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
@pytest.mark.parametrize("concat_characters", [True, False])
def test_a_layout_whose_decode_warns_gives_xarray_values(
    warning_store: Path,
    monkeypatch: pytest.MonkeyPatch,
    concat_characters: bool,
    lazy_indexes: bool,
) -> None:
    """xarray pops `_FillValue` and `missing_value` from the input
    variables' attributes while decoding them with
    ``concat_characters=False``: a second decode of the same inputs would
    give unmasked values without `_FillValue` in the encoding. Each group is
    decoded once, and the tree is the one an open without plans gives."""
    kwargs = {
        "use_cftime": False,
        "concat_characters": concat_characters,
        "lazy_indexes": lazy_indexes,
    }
    counts = _Counts(monkeypatch)
    inputs = _DecodedInputs(monkeypatch)
    actual = _open(str(warning_store), True, monkeypatch, **kwargs)
    assert inputs.decoded_twice() == 0
    assert counts.counts == {"recorded": 3, "replayed": 6}
    expected = _open(str(warning_store), False, monkeypatch, **kwargs)
    assert isinstance(actual, xr.DataTree), actual
    _assert_same_tree(actual, expected)
    for i in range(3):
        dbzh = actual[f"sweep_{i}"]["DBZH"]
        assert dbzh.encoding["_FillValue"] == -1
        np.testing.assert_array_equal(dbzh.values, [np.nan, 10.0, 12.0 + 0.5 * i])
        for name in ("v", "w"):
            values = actual[f"f{name}_{i}"][name].values
            np.testing.assert_array_equal(np.isnan(values), np.isin(np.arange(4) + i, [2, 3]))


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_an_error_of_the_decode_is_raised_as_without_plans(
    error_store: Path, monkeypatch: pytest.MonkeyPatch, lazy_indexes: bool
) -> None:
    """When xarray's decode of a group raises, the open raises that error,
    as an open without plans does: same type, message and chain of
    exceptions, and the group's inputs are decoded once. The open with plans
    replays a group before the error."""

    def failure(enabled: bool) -> list[tuple[type, str]]:
        monkeypatch.setattr(_decode_plan, "ENABLED", enabled)
        with pytest.raises(ValueError, match="unable to decode time units") as info:
            xr.open_datatree(str(error_store), engine="rustytree", lazy_indexes=lazy_indexes)
        chain: list[tuple[type, str]] = []
        exc: BaseException | None = info.value
        while exc is not None:
            chain.append((type(exc), str(exc)))
            exc = exc.__context__
        return chain

    inputs = _DecodedInputs(monkeypatch)
    counts = _Counts(monkeypatch)
    with_plans = failure(True)
    assert inputs.decoded_twice() == 0
    # "a" was recorded and "b" replayed before "c", another layout, failed.
    assert counts.counts == {"recorded": 1, "replayed": 1}
    assert with_plans == failure(False)


def _run_python(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    """``script`` in a fresh interpreter with Python's default warning
    filters (no ``-W``, no ``PYTHONWARNINGS``)."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONWARNINGS"}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=300,
    )


_WARNING_STATE_SCRIPT = """
    import sys, threading, warnings
    import xarray as xr
    from xarray.coding import variables as xvariables

    path = sys.argv[1]

    def state():
        return (
            warnings.showwarning,
            getattr(warnings, "_showwarnmsg_impl", None),
            warnings.filters,
            list(warnings.filters),
        )

    def user_code():
        warnings.warn("a user warning", UserWarning)

    # A first open imports what the open uses; some of those modules add
    # warning filters when imported, which shows every warning again once.
    print("-- first open", file=sys.stderr, flush=True)
    xr.open_datatree(path, engine="rustytree")
    before = state()
    user_code()
    for _ in range(3):
        print("-- open", file=sys.stderr, flush=True)
        xr.open_datatree(path, engine="rustytree")
        user_code()

    # Another thread enters `catch_warnings` while the open decodes its first
    # group, and leaves it after the open has ended.
    inside, entered, done = threading.Event(), threading.Event(), threading.Event()
    decode = xvariables.CFMaskCoder.decode

    def waiting_decode(self, *args, **kwargs):
        if threading.current_thread() is threading.main_thread() and not inside.is_set():
            inside.set()
            entered.wait(30)
        return decode(self, *args, **kwargs)

    def other():
        inside.wait(30)
        with warnings.catch_warnings():
            entered.set()
            done.wait(30)

    xvariables.CFMaskCoder.decode = waiting_decode
    thread = threading.Thread(target=other, daemon=True)
    thread.start()
    print("-- open with another thread", file=sys.stderr, flush=True)
    xr.open_datatree(path, engine="rustytree", lazy_indexes=True)
    done.set()
    thread.join(30)
    xvariables.CFMaskCoder.decode = decode
    after = state()
    print("entered", entered.is_set())
    print("showwarning", after[0] is before[0])
    print("showwarnmsg_impl", after[1] is before[1])
    print("filters", after[2] is before[2], after[3] == before[3])
    warnings.warn("shown after the opens", UserWarning)

    # Under "always", each layout's decode warns once per open.
    warnings.simplefilter("always")
    print("-- open under always", file=sys.stderr, flush=True)
    xr.open_datatree(path, engine="rustytree")
"""


def test_decode_warnings_and_the_warnings_state_under_default_filters(
    warning_store: Path,
) -> None:
    """Under Python's default filters an open prints each decode warning at
    most once, from the decode call in `backend.py`, and shows a user's
    once-per-location warning again no more often than without plans; it
    leaves the `warnings` module's display functions and filters as they
    were, even when another thread enters and leaves `catch_warnings` during
    the open. Under "always" a decode warning is shown once per layout, not
    once per group.

    (Without plans too, a "default" warning can be shown again after an open:
    xarray's own time decoding enters `catch_warnings` and adds a filter,
    which resets every once-per-location record. So the counts below are per
    open, as without plans.)"""
    result = _run_python(_WARNING_STATE_SCRIPT, str(warning_store))
    assert result.returncode == 0, result.stderr
    assert result.stdout.split("\n") == [
        "entered True",
        "showwarning True",
        "showwarnmsg_impl True",
        "filters True True",
        "",
    ]
    default_part, always_part = result.stderr.split("-- open under always\n")
    opens = re.split(r"^-- .*$", default_part, flags=re.MULTILINE)[1:]
    assert len(opens) == 5  # the first open, three more, one with another thread
    for text in ("variable 'v' has multiple fill values", "variable 'w' has multiple fill values"):
        # Shown by the first open, at most once by each open, and only ever
        # from the line in `backend.py` that calls xarray's decode (the open
        # with another thread decodes through the script's wrapper, which
        # xarray then names instead).
        counts = [part.count(text) for part in opens]
        assert counts[0] == 1 and max(counts) == 1, (text, counts)
        lines = [line for line in default_part.splitlines() if text in line]
        assert all("rustytree/backend.py:" in line or "<string>:" in line for line in lines), lines
    user = "UserWarning: a user warning"
    assert 1 <= default_part.count(user) <= 1 + 3, default_part
    assert default_part.count("UserWarning: shown after the opens") == 1
    # One open under "always": each layout's decode once. Without plans the
    # three groups of each of the "fv" and "fw" layouts would each warn.
    assert always_part.count("has multiple fill values") == 2, always_part


_OTHER_THREAD_SCRIPT = """
    import sys, threading, time, warnings
    import xarray as xr

    path = sys.argv[1]
    sys.setswitchinterval(1e-5)  # switch threads often, inside the opens too
    warnings.simplefilter("always")
    shown = []
    warnings.showwarning = lambda message, *args, **kwargs: shown.append(str(message))
    stop = threading.Event()
    issued = [0]

    def warner():
        while not stop.is_set():
            warnings.warn("from another thread", UserWarning)
            issued[0] += 1

    thread = threading.Thread(target=warner, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    opens = 0
    while opens < 10 and time.monotonic() < deadline:
        xr.open_datatree(path, engine="rustytree")
        opens += 1
    stop.set()
    thread.join(30)
    print(opens, issued[0], shown.count("from another thread"))
"""


def test_warnings_of_another_thread_are_not_lost_during_opens(
    tree_stores: dict[str, Path],
) -> None:
    """A thread that warns in a loop while opens record and replay plans has
    every warning shown: an open never diverts warnings away from the
    process's display function."""
    result = _run_python(_OTHER_THREAD_SCRIPT, str(tree_stores["zarr"]))
    assert result.returncode == 0, result.stderr
    opens, issued, shown = map(int, result.stdout.split())
    assert opens >= 1
    assert issued > 0
    assert shown == issued


# -- the user's `create_default_indexes` ---------------------------------------


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_create_default_indexes_keeps_its_meaning(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch, lazy_indexes: bool
) -> None:
    """``create_default_indexes=False`` leaves a default open's dimension
    coordinates without an index, and True gives them a `PandasIndex`; a
    lazy open has its `LazyIndex` objects either way. `cf_0/sweep_0` is the
    first group of its layout, recorded; the other sweep groups checked are
    replayed."""
    from rustytree._index import LazyIndex

    monkeypatch.setattr(_decode_plan, "ENABLED", True)
    counts = _Counts(monkeypatch)
    for create in (True, False):
        dt = xr.open_datatree(
            _source(tree_stores, "zarr"),
            engine="rustytree",
            lazy_indexes=lazy_indexes,
            create_default_indexes=create,
        )
        for path in ("cf_0/sweep_0", "cf_2/sweep_1"):
            sweep = dt[path]
            if lazy_indexes:
                assert isinstance(sweep.xindexes["azimuth"], LazyIndex)
                assert not sweep.xindexes["azimuth"].loaded
            elif create:
                assert type(sweep.xindexes["azimuth"]).__name__ == "PandasIndex"
            else:
                assert "azimuth" not in sweep.xindexes
                assert "azimuth" in sweep.coords
    assert counts.counts == {"recorded": 6, "replayed": 14, "unplannable": 2}


# -- CF times: metadata inference, data inference and the decoding options ------

#: The arguments `engine="zarr"` needs to decode as a default rustytree open:
#: what `backend._time_decoding` passes to xarray.
_METADATA_CODERS: dict[str, Any] = {
    "decode_times": xr.coders.CFDatetimeCoder(infer_dtype="metadata"),
    "decode_timedelta": xr.coders.CFTimedeltaCoder(),
}


def _write_time_group(
    group: zarr.Group,
    units: str = HOURS,
    calendar: str = "standard",
    t_values: Sequence[int] = (0, 1, 2, 3),
    tv_values: Sequence[int] = (0, 1, 2, 3, 4),
) -> None:
    """One group of the "time" layout: a CF time dimension coordinate `t`
    with a bounds variable `t_bnds` that has no `units` of its own, a CF time
    variable `tv` along another dimension, a timedelta `lag` stored with a
    ``dtype`` attribute and a float `v`."""
    t = np.asarray(t_values, "int64")
    _arr(group, "t", t, ("t",), units=units, calendar=calendar, bounds="t_bnds")
    _arr(group, "t_bnds", np.arange(8, dtype="int64").reshape(4, 2), ("t", "nv"))
    _arr(group, "tv", np.asarray(tv_values, "int64"), ("m",), units=units, calendar=calendar)
    _arr(group, "lag", np.arange(4, dtype="int64"), ("t",), units="seconds", dtype="timedelta64[s]")
    _arr(group, "v", np.ones(4, dtype="float32"), ("t",))


def _time_store(path: Path, groups: dict[str, dict[str, Any]]) -> Path:
    """A store with one "time" layout group per entry of ``groups``, written
    with those arguments of `_write_time_group`."""
    root = zarr.create_group(store=str(path), zarr_format=3)
    for name, kwargs in groups.items():
        _write_time_group(root.create_group(name), **kwargs)
    return path


def _many_layouts_store(path: Path, groups_per_layout: int) -> Path:
    """``groups_per_layout`` groups of each of three layouts, each with CF
    time variables: "time" (hours since 2020), "days" (another reference
    date and calendar) and "sweep" (a radar sweep with a time coordinate)."""
    root = zarr.create_group(store=str(path), zarr_format=3)
    for i in range(groups_per_layout):
        _write_time_group(root.create_group(f"time_{i}"))
        _write_time_group(
            root.create_group(f"days_{i}"), units="days since 2000-01-01", calendar="gregorian"
        )
        sweep = root.create_group(f"sweep_{i}")
        _write_sweep_group(sweep, 6 + i)
        _arr(sweep, "time", np.arange(6 + i), ("azimuth",), units="seconds since 2024-05-01")
    return path


class _DecodeCalls:
    """Counts the calls of xarray's `decode_cf_variables`, through rustytree's
    decode (`backend._node_to_dataset`) and through xarray's store
    entrypoint, which an open without plans and without `lazy_indexes`
    delegates to."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import xarray.conventions

        self.count = 0
        lock = threading.Lock()

        def counting(original: Callable[..., Any]) -> Callable[..., Any]:
            def decode(*args: Any, **kwargs: Any) -> Any:
                with lock:
                    self.count += 1
                return original(*args, **kwargs)

            return decode

        monkeypatch.setattr(backend, "decode_cf_variables", counting(backend.decode_cf_variables))
        monkeypatch.setattr(
            xarray.conventions,
            "decode_cf_variables",
            counting(xarray.conventions.decode_cf_variables),
        )


def _assert_identical_trees(actual: xr.DataTree, expected: xr.DataTree) -> None:
    """``xr.testing.assert_identical`` of every node's own Dataset, and the
    same dtypes, encodings and index types (which it does not compare)."""
    assert [node.path for node in actual.subtree] == [node.path for node in expected.subtree]
    for node in expected.subtree:
        theirs = node.to_dataset(inherit=False)
        ours = actual[node.path].to_dataset(inherit=False)
        xr.testing.assert_identical(ours, theirs)
        for name, var in theirs.variables.items():
            assert ours[name].dtype == var.dtype, (node.path, name)
            assert repr(ours[name].encoding) == repr(var.encoding), (node.path, name)
        assert {k: type(v) for k, v in ours.xindexes.items()} == {
            k: type(v) for k, v in theirs.xindexes.items()
        }, node.path


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_plans_are_active_on_a_default_open_with_cf_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lazy_indexes: bool
) -> None:
    """With default time decoding (xarray's metadata coder), xarray decodes
    the root and the first group of each of the three layouts, and nothing
    else; without plans it decodes every group. The trees are identical."""
    store = _many_layouts_store(tmp_path / "many.zarr", groups_per_layout=4)
    calls = _DecodeCalls(monkeypatch)
    counts = _Counts(monkeypatch)
    with_plans = _open(str(store), True, monkeypatch, lazy_indexes=lazy_indexes)
    assert calls.count == 1 + 3
    assert counts.counts == {"recorded": 3, "replayed": 3 * 3}
    calls.count = 0
    without_plans = _open(str(store), False, monkeypatch, lazy_indexes=lazy_indexes)
    assert calls.count == 1 + 3 * 4
    _assert_identical_trees(with_plans, without_plans)


@pytest.mark.filterwarnings("ignore:Unable to decode time axis:xarray.SerializationWarning")
@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_a_time_dtype_inferred_from_values_is_not_planned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lazy_indexes: bool
) -> None:
    """``days since 0001-01-01`` with a standard calendar and ``use_cftime``
    unset: metadata cannot decide, so xarray infers the dtype from the first
    and last values. Groups of one layout then get different dtypes
    (``datetime64[ns]`` for dates in 2000, cftime dates for dates in year 1),
    so the layout is not planned, and every group gets the dtype of an open
    without plans and of `engine="zarr"`."""
    pytest.importorskip("cftime")
    units = "days since 0001-01-01"
    in_2000 = {"t_values": range(730120, 730124), "tv_values": range(730120, 730125)}
    in_year_1 = {"t_values": range(4), "tv_values": range(5)}
    store = _time_store(
        tmp_path / "fallback.zarr",
        {
            "a": {"units": units, **in_2000},
            "b": {"units": units, **in_year_1},
            "c": {"units": units, **in_2000},
        },
    )
    counts = _Counts(monkeypatch)
    with_plans = _open(str(store), True, monkeypatch, lazy_indexes=lazy_indexes)
    assert isinstance(with_plans, xr.DataTree), with_plans
    assert counts.counts == {"unplannable": 1}
    for group, dtype in (("a", "datetime64[ns]"), ("b", "object"), ("c", "datetime64[ns]")):
        for name in ("t", "tv"):
            assert str(with_plans[group][name].dtype) == dtype, (group, name)
    without_plans = _open(str(store), False, monkeypatch, lazy_indexes=lazy_indexes)
    _assert_identical_trees(with_plans, without_plans)
    zarr_tree = xr.open_datatree(str(store), engine="zarr", consolidated=False, **_METADATA_CODERS)
    for group in "abc":
        for name in ("t", "tv"):
            assert with_plans[group][name].dtype == zarr_tree[group][name].dtype
            assert with_plans[group][name].values.tolist() == zarr_tree[group][name].values.tolist()


def _first_line(exc: BaseException) -> str:
    return str(exc).splitlines()[0]


@pytest.mark.filterwarnings("ignore:Unable to decode time axis:xarray.SerializationWarning")
@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
@pytest.mark.parametrize("bad", ["t", "tv"])
def test_a_replayed_group_whose_values_need_another_dtype_raises_as_without_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str, lazy_indexes: bool
) -> None:
    """Metadata infers ``datetime64[ns]`` for ``days since 2000-01-01``; the
    last group holds a date in 3095, which needs a cftime date. Its layout is
    planned from the first group and replayed for it, and the replay keeps
    xarray's check of each decoded chunk: the same `ValueError` is raised at
    the same moment as without plans and as on `engine="zarr"` with the
    metadata coder. That is at open for the dimension coordinate `t` on a
    default open (its index decodes it), and at the first read otherwise and
    on a lazy open."""
    pytest.importorskip("cftime")
    units = "days since 2000-01-01"
    good = {"units": units, "t_values": (5, 6, 7, 8), "tv_values": (5, 6, 7, 8, 9)}
    values = {"t_values": (5, 6, 7, 400000)} if bad == "t" else {"tv_values": (5, 6, 7, 8, 400000)}
    store = _time_store(tmp_path / "bad.zarr", {"a": good, "b": good, "c": {**good, **values}})
    opens: dict[str, Callable[[], xr.DataTree]] = {
        "plans": lambda: _open(str(store), True, monkeypatch, lazy_indexes=lazy_indexes),
        "no plans": lambda: _open(str(store), False, monkeypatch, lazy_indexes=lazy_indexes),
        "zarr": lambda: xr.open_datatree(
            str(store), engine="zarr", consolidated=False, **_METADATA_CODERS
        ),
    }
    counts = _Counts(monkeypatch)
    messages = {}
    for name, open_ in opens.items():
        # `engine="zarr"` has no lazy open: its open builds the index of `t`.
        at_open = bad == "t" and (name == "zarr" or not lazy_indexes)
        if at_open:
            if name == "zarr":
                with pytest.raises(ValueError, match="as inferred from metadata") as info:
                    open_()
                messages[name] = _first_line(info.value)
            else:
                outcome = open_()
                assert isinstance(outcome, tuple), outcome
                assert outcome[0] is ValueError
                messages[name] = outcome[1].splitlines()[0]
        else:
            dt = open_()
            assert isinstance(dt, xr.DataTree), dt
            assert dt["c"][bad].dtype == np.dtype("datetime64[ns]")
            dt["a"][bad].values  # decodes
            with pytest.raises(ValueError, match="as inferred from metadata") as info:
                dt["c"][bad].values
            messages[name] = _first_line(info.value)
        if name == "plans":
            # "b" and "c" are replayed, "c" included.
            assert counts.counts == {"recorded": 1, "replayed": 2}
    assert len(set(messages.values())) == 1, messages
    assert "as inferred from metadata" in messages["plans"]


#: Every form of ``decode_times``, ``use_cftime`` and ``decode_timedelta`` of
#: the decision table of `test_time_decoding.py`, and more, by name. Those in
#: `_DATA_FORMS` infer the time dtype from values.
_TIME_FORMS: dict[str, dict[str, Any]] = {
    "default": {},
    "decode_times=True": {"decode_times": True},
    "decode_times=None": {"decode_times": None},
    "use_cftime=False": {"use_cftime": False},
    "use_cftime=True": {"use_cftime": True},
    "decode_timedelta=False": {"decode_timedelta": False},
    "decode_timedelta=True": {"decode_timedelta": True},
    "decode_timedelta-coder": {"decode_timedelta": xr.coders.CFTimedeltaCoder(time_unit="s")},
    "decode_times=False": {"decode_times": False},
    "decode_cf=False": {"decode_cf": False},
    "coder-time_unit-s": {"decode_times": xr.coders.CFDatetimeCoder(time_unit="s")},
    "coder-data": {"decode_times": xr.coders.CFDatetimeCoder(infer_dtype="data")},
    "coder-metadata": {
        "decode_times": xr.coders.CFDatetimeCoder(infer_dtype="metadata", time_unit="s")
    },
    "coder-metadata-cftime": {
        "decode_times": xr.coders.CFDatetimeCoder(use_cftime=True, infer_dtype="metadata")
    },
    "mapping-decode_times": {"decode_times": {"tv": False}},
    "mapping-decode_times-coder": {
        "decode_times": {"tv": xr.coders.CFDatetimeCoder(infer_dtype="data")}
    },
    "decode_times={}": {"decode_times": {}},
    "decode_times={}-use_cftime=False": {"decode_times": {}, "use_cftime": False},
    "mapping-use_cftime": {"use_cftime": {"t": False}},
    "mapping-decode_timedelta": {"decode_timedelta": {"lag": False}},
}
_DATA_FORMS = {"coder-time_unit-s", "coder-data", "mapping-decode_times-coder"}
_CFTIME_FORMS = {"use_cftime=True", "coder-metadata-cftime"}


@pytest.mark.filterwarnings("ignore:Usage of 'use_cftime' as a kwarg is deprecated")
@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
@pytest.mark.parametrize("form", list(_TIME_FORMS))
def test_every_time_option_form_gives_the_tree_of_an_open_without_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, lazy_indexes: bool
) -> None:
    """Each form of the time options gives, with plans, the tree an open
    without plans gives. Groups are replayed for every form except those
    whose time dtypes xarray infers from values."""
    if form in _CFTIME_FORMS:
        pytest.importorskip("cftime")
    store = _time_store(tmp_path / "forms.zarr", {"a": {}, "b": {}, "c": {}})
    kwargs = {**_TIME_FORMS[form], "lazy_indexes": lazy_indexes}
    counts = _Counts(monkeypatch)
    with_plans = _open(str(store), True, monkeypatch, **kwargs)
    assert isinstance(with_plans, xr.DataTree), with_plans
    if form in _DATA_FORMS:
        assert counts.counts == {"unplannable": 1}
    else:
        assert counts.counts == {"recorded": 1, "replayed": 2}
    _assert_identical_trees(with_plans, _open(str(store), False, monkeypatch, **kwargs))


def _ambiguous_store(path: Path, groups: int) -> Path:
    """``groups`` groups of one layout, each with a CF time variable whose
    reference date xarray finds ambiguous (``days since 1-1-1``)."""
    root = zarr.create_group(store=str(path), zarr_format=3)
    for i in range(groups):
        _arr(
            root.create_group(f"g{i}"),
            "tv",
            np.arange(3, dtype="int64"),
            ("m",),
            units="days since 1-1-1",
            calendar="proleptic_gregorian",
        )
    return path


_AMBIGUOUS = "Ambiguous reference date string"


@pytest.mark.filterwarnings("ignore:Unable to decode time axis:xarray.SerializationWarning")
@pytest.mark.parametrize("coder", ["default", "metadata-s"])
def test_decode_warnings_of_a_planned_layout_are_issued_once_per_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, coder: str
) -> None:
    """xarray warns about the ambiguous reference date of ``days since
    1-1-1`` while it decodes a variable, and again when it decodes values.

    With ``CFDatetimeCoder(time_unit="s", infer_dtype="metadata")`` metadata
    decides the dtype (``datetime64[s]``), the layout is planned, and the
    warning of the decode is issued for its first group only; reading the
    values warns as without plans. With default decoding metadata cannot
    decide (year 1 needs cftime at ``ns``), xarray reads the values, the
    layout is not planned, and the open warns as without plans."""
    if coder == "default":
        pytest.importorskip("cftime")
    n = 4
    store = _ambiguous_store(tmp_path / "ambiguous.zarr", n)
    kwargs: dict[str, Any] = {"lazy_indexes": True}
    if coder == "metadata-s":
        kwargs["decode_times"] = xr.coders.CFDatetimeCoder(time_unit="s", infer_dtype="metadata")

    def ambiguous(enabled: bool) -> tuple[int, int]:
        """The warnings of the open, then those of reading every group."""
        with warnings.catch_warnings(record=True) as opening:
            warnings.simplefilter("always")
            dt = _open(str(store), enabled, monkeypatch, **kwargs)
        assert isinstance(dt, xr.DataTree), dt
        with warnings.catch_warnings(record=True) as reading:
            warnings.simplefilter("always")
            for i in range(n):
                dt[f"g{i}"]["tv"].values
        return tuple(sum(_AMBIGUOUS in str(w.message) for w in c) for c in (opening, reading))

    counts = _Counts(monkeypatch)
    with_plans = ambiguous(True)
    without_plans = ambiguous(False)
    if coder == "metadata-s":
        assert counts.counts == {"recorded": 1, "replayed": n - 1}
        assert without_plans == (n, n)
        assert with_plans == (1, n)
    else:
        assert counts.counts == {"unplannable": 1}
        assert without_plans[0] > 0
        assert with_plans == without_plans


class _DatetimeCoderSubclass(xr.coders.CFDatetimeCoder):
    pass


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"decode_times": _DatetimeCoderSubclass()}, id="coder-subclass"),
        pytest.param({"decode_times": MappingProxyType({"time": True})}, id="mapping-not-a-dict"),
        pytest.param({"use_cftime": MappingProxyType({"time": None})}, id="use_cftime-mapping"),
    ],
)
def test_options_the_plans_do_not_recognise_leave_every_group_to_xarray(
    tree_stores: dict[str, Path], monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any]
) -> None:
    """A coder subclass may decode in its own way, and a per-variable
    mapping that is not a `dict` may answer differently each time it is
    asked for a name: with either, nothing is recorded or replayed."""
    counts = _Counts(monkeypatch)
    actual = _open(_source(tree_stores, "zarr"), True, monkeypatch, **kwargs)
    assert not counts.counts
    expected = _open(_source(tree_stores, "zarr"), False, monkeypatch, **kwargs)
    _assert_same_tree(actual, expected)
