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
import re
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, s3_options, sent_requests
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
    """79 groups below the root, names with `__` included."""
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
