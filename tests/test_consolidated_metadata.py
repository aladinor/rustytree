"""A plain store with consolidated metadata opens from that metadata alone,
as `engine="zarr"` opens it (#199).

zarr-python 3.4 reads a group's consolidated metadata (inline in its
`zarr.json`) and trusts it: xarray's zarr engine opens the root first
(`open_consolidated`), and when the root holds consolidated metadata every
node it opens, below the root or at a `group=`, comes from there, with no
other request; it holds every descendant's metadata. A node the map does
not hold is not found, and a node's own `zarr.json` is never read, so a map
older than the store opens as it was written. Without consolidated metadata
at the root, xarray reads the group it opens, then each group below it
(`Group.__getitem__` of that group); a group with consolidated metadata of
its own takes its arrays from it, and the subtree below the group it opens,
when that group has some. `consolidated=False` drops the opened group's
own consolidated metadata and does not read the root's.

Before, rustytree used consolidated metadata only to list a group's
children, and read each node's own `zarr.json`. The requests are counted on
the S3 stand-in of `conftest.py`; zarr-python's through a `LocalStore` that
counts its reads. Request counts do not depend on the build.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, measurement_env, s3_options, sent_requests
from zarr.storage import LocalStore

# ---- Stores -----------------------------------------------------------------


def _ds(n: int, title: str) -> xr.Dataset:
    return xr.Dataset(
        {f"v{i}": ("x", np.arange(4.0) * (i + 1)) for i in range(n)},
        coords={"x": np.arange(4)},
        attrs={"title": title},
    )


def _tree() -> dict[str, xr.Dataset]:
    return {"/": _ds(1, "root"), "/g1": _ds(2, "g1"), "/g1/h": _ds(1, "h"), "/g2": _ds(2, "g2")}


def _deep() -> dict[str, xr.Dataset]:
    """15 groups below the root, three deep, names with `__` included."""
    tree = {"/": _ds(1, "root")}
    for a in ("a0", "a1", "__a2"):
        tree[f"/{a}"] = _ds(3, a)
        for b in ("b0", "__b1"):
            tree[f"/{a}/{b}"] = _ds(2, b)
            tree[f"/{a}/{b}/c0"] = _ds(1, "c0")
    return tree


def _write(path: Path, tree: dict[str, xr.Dataset], consolidated: bool) -> Path:
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    return path


def _edit(path: Path, change: Callable[[dict[str, Any]], object]) -> None:
    metadata = json.loads(path.read_text())
    change(metadata)
    path.write_text(json.dumps(metadata))


def _nest_under(metadata: dict[str, Any], group: str) -> None:
    """Move the root map's flat keys below `group` into `group`'s own map,
    a nested map zarr-python does not write itself."""
    flat = metadata["consolidated_metadata"]["metadata"]
    below = {k: v for k, v in flat.items() if k.startswith(f"{group}/")}
    flat[group]["consolidated_metadata"] = {
        "kind": "inline",
        "must_understand": False,
        "metadata": {k.removeprefix(f"{group}/"): v for k, v in below.items()},
    }
    for key in below:
        del flat[key]


def _store(tmp_path: Path, kind: str) -> Path:
    """A store of the study of #199, by kind: (a) consolidated by xarray,
    (b) by `zarr.consolidate_metadata` on the root, (c) on a subgroup only,
    (d) consolidated at the root then changed, (e) groups consolidated on
    their own and at the root, (g) maps zarr-python does not write."""
    path = tmp_path / f"{kind}.zarr"
    consolidated = kind.startswith(("a_", "d_", "e_nested_stale", "g_"))
    _write(path, _tree(), consolidated)
    if kind == "b_root":
        zarr.consolidate_metadata(str(path))
    elif kind.startswith("c_"):
        zarr.consolidate_metadata(str(path), path="g1")
        if kind == "c_stale_attrs":
            _edit(path / "g1/v0/zarr.json", lambda m: m["attributes"].update(note="new"))
            _edit(path / "g1/h/zarr.json", lambda m: m["attributes"].update(title="h-new"))
        elif kind == "c_stale_removed":
            shutil.rmtree(path / "g1/h")
        elif kind == "c_stale_names":
            # A group the map of `/g1` does not name, below a group it
            # names: `engine="zarr"` leaves it out.
            _write(tmp_path / "extra.zarr", {"/": _ds(1, "new")}, False)
            shutil.copytree(tmp_path / "extra.zarr", path / "g1/h/new")
    elif kind == "d_added_group":
        _write(tmp_path / "extra.zarr", {"/": _ds(1, "g3")}, False)
        shutil.copytree(tmp_path / "extra.zarr", path / "g3")
    elif kind == "d_added_array":
        group = zarr.open_group(str(path), path="g2", mode="a")
        extra = group.create_array("extra", shape=(4,), dtype="f8", dimension_names=["x"])
        extra[:] = 7.0
    elif kind == "d_removed_group":
        shutil.rmtree(path / "g2")
    elif kind == "d_removed_array":
        shutil.rmtree(path / "g2/v1")
    elif kind == "d_attrs":
        _edit(path / "g1/zarr.json", lambda m: m["attributes"].update(title="g1-new"))
        _edit(path / "g1/v0/zarr.json", lambda m: m["attributes"].update(note="new"))
    elif kind == "d_shape":
        # `/g2/v0` grows to 6 along a new dimension `y`; the map keeps 4 along `x`.
        array = zarr.open_array(str(path / "g2/v0"), mode="a")
        array.resize((6,))
        array[:] = np.arange(6.0) * 10
        _edit(path / "g2/v0/zarr.json", lambda m: m.update(dimension_names=["y"]))
    elif kind == "d_values":
        zarr.open_array(str(path / "g1/v0"), mode="a")[:] = -1.0
    elif kind == "e_nested":
        zarr.consolidate_metadata(str(path), path="g1/h")
        zarr.consolidate_metadata(str(path), path="g1")
        zarr.consolidate_metadata(str(path))
    elif kind == "e_nested_stale":
        _edit(path / "g1/zarr.json", lambda m: m["attributes"].update(title="g1-new"))
        zarr.consolidate_metadata(str(path), path="g1")
    elif kind == "g_nested_only":
        _edit(path / "zarr.json", lambda m: _nest_under(m, "g1"))
    elif kind == "g_nested_deeper":
        _edit(path / "zarr.json", lambda m: _nest_under(m, "g1/h"))
    return path


STORE_KINDS = [
    "a_xarray",
    "b_root",
    "c_subgroup",
    "c_stale_attrs",
    "c_stale_removed",
    "c_stale_names",
    "d_added_group",
    "d_added_array",
    "d_removed_group",
    "d_removed_array",
    "d_attrs",
    "d_shape",
    "d_values",
    "e_nested",
    "e_nested_stale",
    "g_nested_only",
    "g_nested_deeper",
]

#: Each open with a counterpart in `engine="zarr"`: the opener, the
#: arguments of both engines, and rustytree's own. A `group=` tree open is
#: compared without the ancestors' variables rustytree adds by default.
OPENS: dict[str, tuple[Callable[..., Any], dict[str, Any], dict[str, Any]]] = {
    "tree": (xr.open_datatree, {}, {}),
    "tree_g1": (xr.open_datatree, {"group": "/g1"}, {"include_ancestor_coords": False}),
    "tree_g1h": (xr.open_datatree, {"group": "/g1/h"}, {"include_ancestor_coords": False}),
    "tree_g3": (xr.open_datatree, {"group": "/g3"}, {"include_ancestor_coords": False}),
    "dataset": (xr.open_dataset, {}, {}),
    "dataset_g1": (xr.open_dataset, {"group": "/g1"}, {}),
    "dataset_g1h": (xr.open_dataset, {"group": "/g1/h"}, {}),
    "dataset_g2": (xr.open_dataset, {"group": "/g2"}, {}),
    "groups": (xr.open_groups, {}, {}),
}


# ---- Value parity with engine="zarr" ----------------------------------------


def _load(result: Any) -> Any:
    if isinstance(result, dict):
        return {key: ds.load() for key, ds in result.items()}
    return result.load()


def _assert_identical(actual: Any, expected: Any) -> None:
    if isinstance(expected, dict):
        assert sorted(actual) == sorted(expected)
        for key, ds in expected.items():
            xr.testing.assert_identical(actual[key], ds)
    else:
        xr.testing.assert_identical(actual, expected)


@pytest.mark.filterwarnings("ignore:Failed to open Zarr store with consolidated metadata")
@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.parametrize("consolidated", [None, False], ids=["default", "consolidated_false"])
@pytest.mark.parametrize("kind", STORE_KINDS)
def test_opens_match_engine_zarr(tmp_path: Path, kind: str, consolidated: bool | None) -> None:
    """Every open of every store, consolidated metadata fresh or stale, is
    `engine="zarr"`'s with the same `consolidated`, node for node, attribute
    for attribute, value for value; an open `engine="zarr"` refuses with a
    `KeyError` (a group the map does not hold, or one gone from the store)
    is refused with one."""
    path = _store(tmp_path, kind)
    extra = {} if consolidated is None else {"consolidated": consolidated}
    for name, (open_, kwargs, own) in OPENS.items():
        try:
            expected = _load(open_(path, engine="zarr", **kwargs, **extra))
        except (KeyError, FileNotFoundError):
            # `KeyError`, or zarr's `GroupNotFoundError` (a `FileNotFoundError`).
            with pytest.raises(KeyError):
                open_(str(path), engine="rustytree", **kwargs, **own, **extra)
            continue
        actual = _load(open_(str(path), engine="rustytree", **kwargs, **own, **extra))
        _assert_identical(actual, expected)


@pytest.mark.parametrize("kind", ["d_added_group", "d_removed_group", "d_attrs", "d_shape"])
def test_a_stale_map_opens_as_written(tmp_path: Path, kind: str) -> None:
    """The store changed after its root's metadata was consolidated: by
    default the open is the map's, as with `engine="zarr"`; with
    `consolidated=False` it is the store's. Before #199 rustytree listed the
    children from the map but read each node's own `zarr.json`."""
    path = str(_store(tmp_path, kind))
    trusted = xr.open_datatree(path, engine="rustytree")
    fresh = xr.open_datatree(path, engine="rustytree", consolidated=False)
    if kind == "d_added_group":
        assert "/g3" not in trusted.groups
        assert "/g3" in fresh.groups
        with pytest.raises(KeyError):
            xr.open_dataset(path, engine="rustytree", group="/g3")
        assert xr.open_dataset(path, engine="rustytree", group="/g3", consolidated=False).title
    elif kind == "d_removed_group":
        # The map's arrays read as their fill value: their chunks are gone.
        assert np.isnan(trusted["/g2/v0"].values).all()
        assert "/g2" not in fresh.groups
    elif kind == "d_attrs":
        assert trusted["/g1"].attrs["title"] == "g1"
        assert "note" not in trusted["/g1/v0"].attrs
        assert fresh["/g1"].attrs["title"] == "g1-new"
        assert fresh["/g1/v0"].attrs["note"] == "new"
    elif kind == "d_shape":
        assert trusted["/g2/v0"].dims == ("x",)
        np.testing.assert_array_equal(trusted["/g2/v0"].values, [0.0, 10.0, 20.0, 30.0])
        assert fresh["/g2/v0"].dims == ("y",)
        np.testing.assert_array_equal(fresh["/g2/v0"].values, np.arange(6.0) * 10)


# ---- Requests ---------------------------------------------------------------


def _rustytree_requests(
    s3: S3Stub, prefix: str, open_: Callable[..., Any], **kwargs: Any
) -> Counter[str]:
    s3.requests.clear()
    open_(f"s3://{BUCKET}/{prefix}", engine="rustytree", storage_options=s3_options(s3), **kwargs)
    return sent_requests(s3, prefix)


def _zarr_python_gets(path: Path, open_: Callable[..., Any], **kwargs: Any) -> Counter[str]:
    """Every key `engine="zarr"` read for the same open, with how many times."""
    reads: Counter[str] = Counter()

    class Counting(LocalStore):
        async def get(self, key: str, *args: Any, **kw: Any) -> Any:
            reads[key] += 1
            return await super().get(key, *args, **kw)

        def get_sync(self, key: str, *args: Any, **kw: Any) -> Any:
            reads[key] += 1
            return super().get_sync(key, *args, **kw)

    open_(Counting(path, read_only=True), engine="zarr", **kwargs)
    return reads


def _metadata(requests: Counter[str]) -> Counter[str]:
    """The metadata requests: listings and `zarr.json` reads."""
    return Counter(
        {r: n for r, n in requests.items() if r.startswith("list") or r.endswith("zarr.json")}
    )


#: The opens of the request tests: the opener, its arguments, and whether
#: `engine="zarr"` has a counterpart (its arguments without rustytree's own).
REQUEST_OPENS: dict[str, tuple[Callable[..., Any], dict[str, Any], dict[str, Any] | None]] = {
    "tree": (xr.open_datatree, {}, {}),
    "group": (xr.open_datatree, {"include_ancestor_coords": False}, {}),
    "dataset": (xr.open_dataset, {}, {}),
    "dataset_group": (xr.open_dataset, {}, {}),
    "groups": (xr.open_groups, {}, {}),
    "lazy_indexes": (xr.open_datatree, {"lazy_indexes": True}, None),
    "group_filter": (xr.open_datatree, {}, None),
}

LAYOUTS = {"tree": (_tree, "/g1"), "deep": (_deep, "/__a2/__b1")}


def _kwargs(open_name: str, group: str) -> dict[str, Any]:
    if open_name in ("group", "dataset_group"):
        return {"group": group}
    if open_name == "group_filter":
        return {"group_filter": f"{group}/*"}
    return {}


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.parametrize("open_name", list(REQUEST_OPENS))
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_an_open_reads_the_root_zarr_json_alone(
    s3: S3Stub, tmp_path: Path, layout: str, open_name: str
) -> None:
    """On a store xarray consolidated, every open sends one metadata
    request, the root's `zarr.json`, and lists nothing; its chunk requests
    (the coordinates the open pre-fetches) are those of the same open of
    the store without consolidated metadata. zarr-python reads the same
    `zarr.json`, and as many objects or more."""
    make, group = LAYOUTS[layout]
    open_, own, reference = REQUEST_OPENS[open_name]
    kwargs = _kwargs(open_name, group)
    sent = {}
    for consolidated in (True, False):
        path = _write(tmp_path / f"{consolidated}.zarr", make(), consolidated)
        s3.put_tree(path, path.name)
        sent[consolidated] = _rustytree_requests(s3, path.name, open_, **kwargs, **own)
    chunks = sent[False] - _metadata(sent[False])
    assert sent[True] == Counter({"get zarr.json": 1}) + chunks, sent[True]
    if reference is not None:
        zarr_python = _zarr_python_gets(tmp_path / "True.zarr", open_, **kwargs, **reference)
        assert zarr_python["zarr.json"] == 1
        assert sent[True].total() <= zarr_python.total(), (sent[True], zarr_python)


@pytest.mark.parametrize("open_name", list(REQUEST_OPENS))
def test_consolidated_false_reads_the_store(s3: S3Stub, tmp_path: Path, open_name: str) -> None:
    """With `consolidated=False` an open of a consolidated store sends the
    requests of the same open of the store without consolidated metadata,
    which reads no map; by default an open of a group below the root of a
    store without consolidated metadata reads the root's `zarr.json` first,
    as zarr-python does, one request more than with `consolidated=False`
    (which is what every open sent before #199)."""
    open_, own, _ = REQUEST_OPENS[open_name]
    kwargs = _kwargs(open_name, "/g1")
    paths = {c: _write(tmp_path / f"{c}.zarr", _tree(), c) for c in (True, False)}
    for path in paths.values():
        s3.put_tree(path, path.name)
    opted_out = _rustytree_requests(
        s3, paths[True].name, open_, **kwargs, **own, consolidated=False
    )
    plain = _rustytree_requests(s3, paths[False].name, open_, **kwargs, **own, consolidated=False)
    assert opted_out == plain
    default = _rustytree_requests(s3, paths[False].name, open_, **kwargs, **own)
    root_first = Counter({"get zarr.json": 1}) if "group" in kwargs else Counter()
    assert default == plain + root_first


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
def test_a_subgroup_map_gives_its_arrays(s3: S3Stub, tmp_path: Path) -> None:
    """Only `/g1` has consolidated metadata: its arrays are taken from it,
    its child group `/g1/h` is read from the store, as `engine="zarr"`
    does; an open of `/g1` itself takes its whole subtree from it."""
    path = _store(tmp_path, "c_subgroup")
    s3.put_tree(path, "store.zarr")
    sent = _rustytree_requests(s3, "store.zarr", xr.open_datatree)
    assert _metadata(sent) == Counter(
        {
            "get zarr.json": 1,
            "get v0/zarr.json": 1,
            "get x/zarr.json": 1,
            "list ": 1,
            "get g1/zarr.json": 1,
            "get g2/zarr.json": 1,
            "get g1/h/zarr.json": 1,
            "list g1/h/": 1,
            "get g1/h/v0/zarr.json": 1,
            "list g2/": 1,
            "get g2/v0/zarr.json": 1,
            "get g2/v1/zarr.json": 1,
        }
    ), sent
    sent = _rustytree_requests(
        s3, "store.zarr", xr.open_datatree, group="/g1", include_ancestor_coords=False
    )
    assert _metadata(sent) == Counter({"get zarr.json": 1, "get g1/zarr.json": 1}), sent


# ---- Errors -----------------------------------------------------------------


def test_nodes_from_the_map_are_refused_as_their_open(tmp_path: Path) -> None:
    """A node taken from consolidated metadata is refused as its open
    refuses it: Zarr v2 metadata (`NotImplementedError` naming it), a field
    marked `must_understand` (the open's `RuntimeError`), and a `group=` that
    names an array (its open, read from the store, as before)."""
    path = _write(tmp_path / "store.zarr", _tree(), True)

    def in_map(key: str, change: Callable[[dict[str, Any]], object]) -> None:
        _edit(path / "zarr.json", lambda m: change(m["consolidated_metadata"]["metadata"][key]))

    original = (path / "zarr.json").read_text()
    in_map("g1/v0", lambda m: m.update(ext={"must_understand": True}))
    message = re.escape(
        "failed to open array /g1/v0: unsupported additional field ext with value {}"
    )
    for kwargs in ({}, {"group": "/g1"}):
        with pytest.raises(RuntimeError, match=f"^{message}$"):
            xr.open_datatree(str(path), engine="rustytree", **kwargs)
    with pytest.raises(RuntimeError, match=f"^{message}$"):
        xr.open_dataset(str(path), engine="rustytree", group="/g1")

    (path / "zarr.json").write_text(original)
    in_map("g1/h", lambda m: m.update(ext={"must_understand": True}))
    with pytest.raises(RuntimeError, match="^failed to open group /g1/h during walk: "):
        xr.open_datatree(str(path), engine="rustytree")
    with pytest.raises(RuntimeError, match="^failed to open group /g1/h: "):
        xr.open_dataset(str(path), engine="rustytree", group="/g1/h")

    (path / "zarr.json").write_text(original)
    in_map("g1/v0", lambda m: (m.clear(), m.update(zarr_format=2, shape=[4], chunks=[4], dtype="<f8", compressor=None, fill_value=0, order="C", filters=None)))  # fmt: skip
    with pytest.raises(NotImplementedError, match="/g1/v0"):
        xr.open_datatree(str(path), engine="rustytree")

    (path / "zarr.json").write_text(original)
    for open_ in (xr.open_datatree, xr.open_groups, xr.open_dataset):
        with pytest.raises(RuntimeError, match="^failed to open group /g1/v0"):
            open_(str(path), engine="rustytree", group="/g1/v0")


def test_a_group_missing_from_the_map_is_named_so(s3: S3Stub, tmp_path: Path) -> None:
    """A `group=` the root's consolidated metadata does not hold (here added
    to the store after it was consolidated) is a `KeyError` that says so and
    points at `consolidated=False`, locally and on S3, where the message is
    not taken for a missing object. A store without consolidated metadata
    keeps the message of a group the store lacks."""
    path = _store(tmp_path, "d_added_group")
    s3.put_tree(path, "store.zarr")
    message = (
        "group /g3 is not in the consolidated metadata of /; pass consolidated=False "
        "to read the store"
    )
    url = f"s3://{BUCKET}/store.zarr"
    for source, options in ((str(path), {}), (url, {"storage_options": s3_options(s3)})):
        for open_ in (xr.open_datatree, xr.open_groups, xr.open_dataset):
            with pytest.raises(KeyError) as raised:
                open_(source, engine="rustytree", group="/g3", **options)
            assert raised.value.args == (message,), (source, open_)
            opened = open_(source, engine="rustytree", group="/g3", consolidated=False, **options)
            assert opened is not None
    plain = _write(tmp_path / "plain.zarr", _tree(), False)
    s3.put_tree(plain, "plain.zarr")
    with pytest.raises(KeyError) as raised:
        xr.open_dataset(str(plain), engine="rustytree", group="/g3")
    assert raised.value.args == ("not found: group /g3 not found in store",)
    with pytest.raises(KeyError) as raised:
        xr.open_dataset(
            f"s3://{BUCKET}/plain.zarr",
            engine="rustytree",
            group="/g3",
            storage_options=s3_options(s3),
        )
    assert raised.value.args == (
        f"not found: group /g3 not found in store s3://{BUCKET}/plain.zarr: "
        f"no object s3://{BUCKET}/plain.zarr/g3/zarr.json",
    )


def test_consolidated_false_reaches_the_ancestor_merge(tmp_path: Path) -> None:
    """The ancestors a default `group=` tree open merges in are opened with
    the open's `consolidated`: a root variable changed after consolidation
    is the map's by default, the store's with `consolidated=False`."""
    root = xr.Dataset({"r": ("x", np.arange(4.0))}, coords={"x": np.arange(4)})
    path = _write(tmp_path / "store.zarr", {"/": root, "/g1": _ds(1, "g1")}, True)
    _edit(path / "r/zarr.json", lambda m: m["attributes"].update(note="new"))
    trusted = xr.open_datatree(str(path), engine="rustytree", group="/g1")
    fresh = xr.open_datatree(str(path), engine="rustytree", group="/g1", consolidated=False)
    assert "note" not in trusted["r"].attrs
    assert fresh["r"].attrs["note"] == "new"


# ---- The root read once per open ---------------------------------------------


def _chain() -> dict[str, xr.Dataset]:
    """Groups three deep below the root, each with a sibling."""
    tree = {"/": _ds(1, "root")}
    for group in ("/a", "/a/b", "/a/b/c", "/a/b/c/d"):
        tree[group] = _ds(1, group)
        tree[f"{group.rpartition('/')[0]}/s{group.count('/')}"] = _ds(1, "sibling")
    return tree


#: The metadata requests (`zarr.json` reads and listings) of a default
#: `open_datatree(group=...)`, which opens the group's subtree, then each of
#: its ancestors (#200), by the group and whether the store's root holds
#: consolidated metadata. The open reads the root's `zarr.json` once for
#: all of its walks (#199): on a consolidated store every walk takes its
#: nodes from that one read; on a store without consolidated metadata the
#: requests are those of 9b12aad (before #199). On a consolidated store
#: 9b12aad sent 24, 23 and 22 (measured with its build).
GROUP_OPEN_REQUESTS = {
    ("/a", False): 27,
    ("/a/b", False): 26,
    ("/a/b/c", False): 25,
    ("/a", True): 1,
    ("/a/b", True): 1,
    ("/a/b/c", True): 1,
}


@pytest.mark.parametrize("consolidated", [False, True], ids=["unconsolidated", "consolidated"])
@pytest.mark.parametrize("group", ["/a", "/a/b", "/a/b/c"], ids=["depth1", "depth2", "depth3"])
def test_a_group_open_reads_the_root_once(
    s3: S3Stub, tmp_path: Path, group: str, consolidated: bool
) -> None:
    """A default `open_datatree(group=...)` reads the root's `zarr.json`
    once, however many walks it makes, and sends the metadata requests of
    `GROUP_OPEN_REQUESTS`."""
    path = _write(tmp_path / "store.zarr", _chain(), consolidated)
    s3.put_tree(path, "store.zarr")
    sent = _metadata(_rustytree_requests(s3, "store.zarr", xr.open_datatree, group=group))
    assert sent["get zarr.json"] == 1, sent
    assert sent.total() == GROUP_OPEN_REQUESTS[group, consolidated], sent


# ---- A root with no map to use ------------------------------------------------


def _break_root(path: Path, how: str) -> None:
    root = path / "zarr.json"
    if how == "missing":
        root.unlink()
    elif how == "invalid_json":
        root.write_text("{not json")
    elif how == "zarr_v2":
        root.unlink()
        (path / ".zgroup").write_text('{"zarr_format": 2}')
    elif how == "array":
        root.write_bytes((path / "g1/v0/zarr.json").read_bytes())


#: The opens of a group below a broken root: the opener and its arguments.
BROKEN_ROOT_OPENS: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {
    "dataset": (xr.open_dataset, {}),
    "groups": (xr.open_groups, {}),
    "tree": (xr.open_datatree, {"include_ancestor_coords": False}),
}


def _assert_opens_as_without_map(source: str, **options: Any) -> None:
    """Each open of `/g1` of `source` is that with `consolidated=False`."""
    for open_, own in BROKEN_ROOT_OPENS.values():
        actual = _load(open_(source, engine="rustytree", group="/g1", **own, **options))
        expected = _load(
            open_(source, engine="rustytree", group="/g1", consolidated=False, **own, **options)
        )
        _assert_identical(actual, expected)


@pytest.mark.parametrize("how", ["missing", "invalid_json", "zarr_v2", "array"])
def test_a_group_below_a_root_without_a_map_opens(s3: S3Stub, tmp_path: Path, how: str) -> None:
    """A root `zarr.json` that is missing, does not parse, or is not a Zarr
    v3 group has no consolidated metadata to use: an open of a group below
    it reads the group from the store, as before #199, locally and on S3."""
    path = _write(tmp_path / "store.zarr", _tree(), True)
    _break_root(path, how)
    s3.put_tree(path, "store.zarr")
    _assert_opens_as_without_map(str(path))
    _assert_opens_as_without_map(f"s3://{BUCKET}/store.zarr", storage_options=s3_options(s3))


def test_a_group_below_a_root_s3_refuses_opens(s3: S3Stub, tmp_path: Path) -> None:
    """A root the credentials may not read on S3 (a key scoped to the
    group's prefix: an HTTP 403) is taken as a root with no map: the group
    opens from the store, as before #199. Any other error reading the root
    (an HTTP 400, which object_store does not retry) fails the open;
    `consolidated=False` does not read the root."""
    path = _write(tmp_path / "store.zarr", _tree(), True)
    s3.put_tree(path, "store.zarr")
    url = f"s3://{BUCKET}/store.zarr"
    s3.refused["store.zarr/zarr.json"] = 403
    _assert_opens_as_without_map(url, storage_options=s3_options(s3))
    s3.refused["store.zarr/zarr.json"] = 400
    for open_, own in BROKEN_ROOT_OPENS.values():
        with pytest.raises(RuntimeError, match="^failed to read the consolidated metadata of /: "):
            open_(url, engine="rustytree", group="/g1", storage_options=s3_options(s3), **own)
        opened = open_(
            url,
            engine="rustytree",
            group="/g1",
            consolidated=False,
            storage_options=s3_options(s3),
            **own,
        )
        assert opened is not None


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a non-root user")
def test_a_group_below_a_local_root_it_may_not_read_opens(tmp_path: Path) -> None:
    """A local root the process may not open is taken as a root with no
    map, as a 403 on S3: the group opens from the store."""
    path = _write(tmp_path / "store.zarr", _tree(), True)
    root = path / "zarr.json"
    root.chmod(0)
    try:
        _assert_opens_as_without_map(str(path))
    finally:
        root.chmod(0o644)


# ---- Keys no node can have ----------------------------------------------------

#: Keys of the root's map holding a name no node can have (an empty name,
#: `.`, `..`), by the group whose opens refuse them: the group the key names a
#: child of, its names before the first such one (#199). zarr-python 3.4.2
#: refuses the opens of that group for a key ending in one (`g2/..`, `..`)
#: and every open of the store for one with such a name in the middle (its
#: `_flat_to_nested` fails: `g2/../w`), and opens a key ending in an empty
#: name (`g2/`) as a child named "", a variable an array; rustytree refuses
#: the opens of the group alone in every case.
BAD_KEYS = {
    "g2/..": "/g2",
    "g2/.": "/g2",
    "g2/": "/g2",
    "g2//w": "/g2",
    "g2/./w": "/g2",
    "g2/../w": "/g2",
    "g2/../g1": "/g2",
    "..": "/",
    ".": "/",
    "../outside": "/",
}

#: The opens of one group, each by its opener and arguments; `tree` merges
#: its ancestors' coordinates (an ancestor's walk leaves a bad key out).
GROUP_OPENS: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {
    "dataset": (xr.open_dataset, {}),
    "groups": (xr.open_groups, {}),
    "tree": (xr.open_datatree, {}),
    "tree_no_ancestors": (xr.open_datatree, {"include_ancestor_coords": False}),
}


def _bad_key_store(tmp_path: Path, key: str, kind: str) -> Path:
    """`_tree()` consolidated, with `key` added to the root's map: a copy of
    `g2/v0`'s entry (an array) or of `g2`'s (a group). A store `outside`
    beside it holds a group with an attribute no open may show."""
    path = _write(tmp_path / "store.zarr", _tree(), True)
    _write(tmp_path / "outside", {"/": _ds(1, "outside")}, False)

    def add(metadata: dict[str, Any]) -> None:
        flat = metadata["consolidated_metadata"]["metadata"]
        flat[key] = json.loads(json.dumps(flat["g2/v0" if kind == "array" else "g2"]))

    _edit(path / "zarr.json", add)
    return path


@pytest.mark.parametrize("kind", ["array", "group"])
@pytest.mark.parametrize("key", list(BAD_KEYS))
def test_a_key_no_node_can_have_fails_only_the_opens_of_its_group(
    tmp_path: Path, key: str, kind: str
) -> None:
    """A key of the map holding a name no node can have is refused, with
    zarrs's error, by each open that takes the children of the group it
    names a child of, and by no other open (#199): before, it failed the
    `group=` open of any group with that error. It never becomes a path the
    open reads: `..` reaches no node outside the group."""
    path = _bad_key_store(tmp_path, key, kind)
    clean = _write(tmp_path / "clean.zarr", _tree(), True)
    refusing = BAD_KEYS[key]
    message = r"^failed to list (arrays|child groups) in /\S*: invalid node path invalid node name "
    for group in ("/", "/g1", "/g1/h", "/g2"):
        for name, (open_, own) in GROUP_OPENS.items():
            # A tree or groups open of a group takes the children of every
            # group below it; a dataset open, of that group's alone.
            below = group == "/" or refusing.startswith(f"{group}/")
            reaches = group == refusing or (name != "dataset" and below)
            kwargs = {**own, "group": group}
            if reaches:
                with pytest.raises(RuntimeError, match=message):
                    _load(open_(str(path), engine="rustytree", **kwargs))
                continue
            actual = _load(open_(str(path), engine="rustytree", **kwargs))
            expected = _load(open_(str(clean), engine="rustytree", **kwargs))
            _assert_identical(actual, expected)
            assert "outside" not in repr(actual), (group, name)


# ---- The root read of one open ---------------------------------------------------


def test_a_root_read_belongs_to_one_store(s3: S3Stub, tmp_path: Path) -> None:
    """The root read one `open_datatree` shares between its walks is bound
    to the store of its first walk: a walk of another store (another path,
    other options, another branch) is a `ValueError` that shows no option,
    and the read cannot be pickled (#199)."""
    from rustytree._rustytree import _RootRead
    from rustytree._rustytree import open_datatree as rust_open

    path = _write(tmp_path / "store.zarr", _tree(), True)
    other = _write(tmp_path / "other.zarr", _tree(), True)
    s3.put_tree(path, "store.zarr")
    url = f"s3://{BUCKET}/store.zarr"
    secret = "secret-for-the-test"
    options = {**s3_options(s3), "access_key_id": "key-id", "secret_access_key": secret}
    read = _RootRead()
    rust_open(url, group="/g1", recursive=False, storage_options=options, _root=read)
    rust_open(url, group="/", recursive=False, storage_options=options, _root=read)
    for args, kwargs in [
        ((str(path),), {}),
        ((url,), {"storage_options": {**options, "secret_access_key": "another"}}),
        ((url,), {"storage_options": options, "branch": "other"}),
    ]:
        with pytest.raises(ValueError, match="two different stores") as raised:
            rust_open(*args, group="/g1", recursive=False, _root=read, **kwargs)
        for shown in (secret, "another", BUCKET):
            assert shown not in str(raised.value)
    assert secret not in repr(read)
    local = _RootRead()
    rust_open(str(path), group="/g1", recursive=False, _root=local)
    with pytest.raises(ValueError, match="two different stores"):
        rust_open(str(other), group="/g1", recursive=False, _root=local)
    with pytest.raises(TypeError, match="cannot be pickled"):
        pickle.dumps(read)


@pytest.mark.parametrize("include_ancestor_coords", [True, False])
def test_the_root_read_is_let_go_before_decoding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, include_ancestor_coords: bool
) -> None:
    """An `open_datatree(group=...)` holds the root read its walks share
    (`_RootRead`, with the part of the map they took) only while it walks:
    no reference to it is left when its groups are decoded, the ancestors'
    included (#199)."""
    import rustytree._rustytree as native
    from rustytree import backend

    made: list[Any] = []
    real = native._RootRead

    def make() -> Any:
        made.append(real())
        return made[-1]

    held: list[int] = []
    group_datasets = backend._group_datasets
    node_to_dataset = backend._node_to_dataset

    def counted(function: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any, **kwargs: Any) -> Any:
            # References: `made` and getrefcount's own argument.
            held.append(sys.getrefcount(made[0]) - 2)
            return function(*args, **kwargs)

        return run

    monkeypatch.setattr(native, "_RootRead", make)
    monkeypatch.setattr(backend, "_group_datasets", counted(group_datasets))
    monkeypatch.setattr(backend, "_node_to_dataset", counted(node_to_dataset))
    path = _write(tmp_path / "store.zarr", _tree(), True)
    xr.open_datatree(
        str(path),
        engine="rustytree",
        group="/g1/h",
        include_ancestor_coords=include_ancestor_coords,
    )
    assert len(made) == 1
    assert held and set(held) == {0}, held


# ---- What a group= open of a large map costs -----------------------------------

#: Measures in a fresh interpreter the growth of peak RSS while one open of
#: `/g1` (named in `argv[2]`) of the store at `argv[1]` runs, in MiB.
_GROUP_OPEN_PEAK = """
import sys
import xarray as xr

def status_kb(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith(field + ":"))

opens = {
    "dataset": lambda: xr.open_dataset(sys.argv[1], engine="rustytree", group="/g1"),
    "tree": lambda: xr.open_datatree(sys.argv[1], engine="rustytree", group="/g1"),
}
with open("/proc/self/clear_refs", "w") as f:
    f.write("5")
before = status_kb("VmRSS")
opened = opens[sys.argv[2]]()
print((status_kb("VmHWM") - before) / 1024)
"""

#: Peak-RSS growth allowed for an open of one group of `_large_map_store`'s
#: 2,000 (a `zarr.json` of 9.6 MB) beyond that of the same open of a map of
#: 2 groups, which is the cost of any first open in a process (about 30 MiB
#: on a release build, more on a debug one). Measured on release builds,
#: with two threads of each pool: 41 - 30 = 11 MiB; on round 2 of #199,
#: which built every node of the map and held it while the group decoded,
#: 324 - 30 = 294 MiB.
_GROUP_OPEN_PEAK_LIMIT_MB = 48


def _large_map_store(path: Path, groups: int, arrays: int) -> Path:
    """A store whose root `zarr.json` alone holds a map of `groups` groups
    of `arrays` arrays each (no other node has metadata in the store; an
    open of a group reads no chunk)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    zarr.create_array(
        str(path.parent / "template.zarr"), shape=(4,), dtype="f8", dimension_names=["x"]
    )
    array = json.loads((path.parent / "template.zarr" / "zarr.json").read_text())
    group = {"zarr_format": 3, "node_type": "group", "attributes": {}}
    metadata: dict[str, Any] = {}
    for g in range(groups):
        metadata[f"g{g}"] = group
        metadata.update({f"g{g}/v{a}": array for a in range(arrays)})
    return _root_map_store(path, metadata)


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux /proc")
@pytest.mark.parametrize("open_name", ["dataset", "tree"])
def test_a_group_open_of_a_large_map_builds_its_part_alone(tmp_path: Path, open_name: str) -> None:
    """An open of one group of a store whose map names 2,000 groups of 10
    arrays builds the nodes of that group's subtree and of its ancestors'
    children alone, and lets the map go before decoding (#199): its peak
    memory is that of parsing the map's JSON, not of the map's nodes. The
    child process runs with two threads of each pool, so the measure does
    not depend on the machine's CPUs."""
    env = {key: value for key, value in measurement_env().items() if "THREADS" not in key}
    env.update(RAYON_NUM_THREADS="2", TOKIO_WORKER_THREADS="2")

    def growth(groups: int) -> float:
        path = _large_map_store(tmp_path / f"{groups}" / "store.zarr", groups, 10)
        result = subprocess.run(
            [sys.executable, "-c", _GROUP_OPEN_PEAK, str(path), open_name],
            capture_output=True,
            text=True,
            check=True,
            env=env,
            timeout=300,
        )
        return float(result.stdout)

    small, large = growth(2), growth(2000)
    assert large - small < _GROUP_OPEN_PEAK_LIMIT_MB, (
        f"an open of /g1 ({open_name}) of a map of 2,000 groups grew peak RSS by "
        f"{large:.0f} MiB, one of a map of 2 groups by {small:.0f} MiB"
    )


# ---- Maps deep and wide -------------------------------------------------------

_GROUP = {
    "zarr_format": 3,
    "node_type": "group",
    "attributes": {},
    "consolidated_metadata": {"kind": "inline", "must_understand": False, "metadata": {}},
}


def _root_map_store(path: Path, metadata: dict[str, Any]) -> Path:
    """A store whose root `zarr.json` alone holds the map `metadata` (no
    other node has metadata in the store)."""
    path.mkdir()
    root = dict(_GROUP)
    root["consolidated_metadata"] = {
        "kind": "inline",
        "must_understand": False,
        "metadata": metadata,
    }
    (path / "zarr.json").write_text(json.dumps(root))
    return path


def _map_store(path: Path, keys: Iterable[str]) -> Path:
    """A store whose root `zarr.json` alone holds a map of a group at each
    of `keys`."""
    return _root_map_store(path, dict.fromkeys(keys, _GROUP))


#: Opens a store in a fresh interpreter with each open named in `argv[2]`, on
#: its main thread, then on a thread of a 1 MiB stack, and prints what each
#: did: the number of groups, or the exception's type. A crash shows as the
#: process's exit status.
_OPEN_IN_A_THREAD = """
import sys, threading
import xarray as xr
from rustytree._rustytree import open_datatree

def outcome(open_):
    try:
        return f"{len(open_())} groups"
    except BaseException as err:
        return type(err).__name__

opens = {
    "rust": lambda: open_datatree(sys.argv[1]),
    "groups": lambda: xr.open_groups(sys.argv[1], engine="rustytree"),
    "tree": lambda: list(xr.open_datatree(sys.argv[1], engine="rustytree").subtree),
}
threading.stack_size(1 << 20)
for name in sys.argv[2].split(","):
    print(name, "main", outcome(opens[name]), flush=True)
    result = []
    thread = threading.Thread(target=lambda: result.append(outcome(opens[name])))
    thread.start()
    thread.join()
    print(name, "thread", result[0], flush=True)
"""


def _open_in_a_subprocess(path: Path, opens: str) -> dict[tuple[str, str], str]:
    """What each of `opens` (names of `_OPEN_IN_A_THREAD`'s opens, joined by
    `,`) did on the main thread and on a small-stack thread."""
    done = subprocess.run(
        [sys.executable, "-c", _OPEN_IN_A_THREAD, str(path), opens],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, (done.returncode, done.stdout, done.stderr[-2000:])
    outcomes = {}
    for line in done.stdout.splitlines():
        name, where, outcome = line.split(" ", 2)
        outcomes[name, where] = outcome
    return outcomes


def test_a_deep_map_opens_without_a_crash(tmp_path: Path) -> None:
    """A map naming a chain of 3000 groups, each in the one before (one
    `zarr.json` can name any depth): the walk takes the chain from the map in
    a loop, not by recursion, so it opens on the main thread and on a thread
    of a 1 MiB stack (#199; a walk recursing once per level crashed the
    process at about 2500 levels on the main thread, 400 on such a thread).
    xarray's own build of a DataTree that deep takes about 45 s, so the tree
    open is checked 600 deep."""
    depth = 3000
    keys = ("/".join(["a"] * level) for level in range(1, depth + 1))
    outcomes = _open_in_a_subprocess(_map_store(tmp_path / "deep.zarr", keys), "rust,groups")
    expected = f"{depth + 1} groups"
    assert set(outcomes.values()) == {expected}, outcomes
    assert len(outcomes) == 4, outcomes
    keys = ("/".join(["a"] * level) for level in range(1, 601))
    outcomes = _open_in_a_subprocess(_map_store(tmp_path / "tree.zarr", keys), "tree")
    assert outcomes == {("tree", "main"): "601 groups", ("tree", "thread"): "601 groups"}


def test_a_wide_map_opens(tmp_path: Path) -> None:
    """A map of 100,000 groups below the root opens from the root's
    `zarr.json` alone, on the main thread and on a small-stack thread."""
    width = 100_000
    path = _map_store(tmp_path / "wide.zarr", (f"g{i}" for i in range(width)))
    outcomes = _open_in_a_subprocess(path, "rust")
    assert outcomes == {
        ("rust", "main"): f"{width + 1} groups",
        ("rust", "thread"): f"{width + 1} groups",
    }


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.skipif(sys.platform == "win32", reason="Windows file names cannot hold a backslash")
def test_a_backslash_name_in_the_map_opens_as_engine_zarr(tmp_path: Path) -> None:
    """The layout of #183: a group renamed on disk to `a\\b`, a nested
    `a/b`, then the store consolidated. The open takes the tree from the
    map, as `engine="zarr"` does, so it is `engine="zarr"`'s, the group
    `/b` that only the map holds included; before #199 it raised
    `KeyError`."""
    path = tmp_path / "store.zarr"
    root = zarr.create_group(str(path), zarr_format=3)
    x = root.create_group("x").create_array("v", shape=(2,), dtype="i4", dimension_names=["k"])
    x[:] = [1, 2]
    nested = root.create_group("a").create_group("b")
    nested.create_array("w", shape=(2,), dtype="i4", dimension_names=["k"])[:] = [3, 4]
    (path / "x").rename(path / "a\\b")
    zarr.consolidate_metadata(str(path))
    expected = xr.open_datatree(path, engine="zarr")
    actual = xr.open_datatree(str(path), engine="rustytree")
    assert sorted(actual.groups) == sorted(expected.groups)
    assert "/b" in actual.groups
    xr.testing.assert_identical(actual.load(), expected.load())
