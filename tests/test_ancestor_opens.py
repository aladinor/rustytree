"""A `group=` tree open walks the group and its ancestors in one call (#200).

A default `open_datatree(group=...)` merges onto its root the variables of
each of the group's ancestors (`include_ancestor_coords=True`). Before #200
it opened each ancestor with a Rust walk of its own (`recursive=False`),
whose listing of the ancestor read the `zarr.json` of every child of it
again: the group's, and every ancestor's below the root. It now makes one
Rust call (the private `_ancestors=True`), which makes the walks the open
made before #200, in the same order: the group's subtree, then each
ancestor alone, closest first. Each ancestor's listing takes the group the
walk before it opened as already read.

On a store without consolidated metadata the open therefore reads each
`zarr.json` once: the root's, each child's of each ancestor (siblings
included: only its metadata tells a group from an array, and the merge
needs the ancestors' arrays), and each node's of the group's subtree. On a
store with consolidated metadata it reads the root's `zarr.json` alone, as
before.

Requests are counted on the S3 stand-in of `conftest.py`; request counts do
not depend on the build.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
import xarray as xr
import zarr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, s3_options, sent_requests, write_icechunk
from test_backend_entrypoint import (
    _CLASH_LAYOUTS,
    _NEAREST_LAYOUTS,
    _write_clash_layout,
    _write_groups,
)
from test_consolidated_metadata import _break_root, _chain, _edit, _write
from test_metadata_reads import _flat, _rustytree_reads

#: The groups of `_chain`, below the root, each with a sibling.
CHAIN = ("/a", "/a/b", "/a/b/c", "/a/b/c/d")


def _write_chain(path: Path, consolidated: bool) -> Path:
    return _write(path, _chain(), consolidated)


def _floor(path: Path, group: str) -> Counter[str]:
    """The `zarr.json` keys a `group=` tree open of the plain store at `path`
    has to read, each once: the root's, each child's of each ancestor of
    `group`, and each node's of `group`'s subtree."""
    relative = group.strip("/")
    ancestors = {str(a) for a in PurePosixPath(relative).parents}
    keys: Counter[str] = Counter()
    for metadata in path.rglob("zarr.json"):
        node = metadata.parent.relative_to(path).as_posix()
        on_path = str(PurePosixPath(node).parent) in ancestors
        below = node == relative or node.startswith(f"{relative}/")
        if node == "." or on_path or below:
            keys[metadata.relative_to(path).as_posix()] = 1
    return keys


def _tree_reads(s3: S3Stub, prefix: str, **kwargs: Any) -> Counter[str]:
    """The `zarr.json` reads of an `open_datatree` of the store at `prefix`."""
    return _rustytree_reads(s3, prefix, xr.open_datatree, **kwargs)


# ---- Requests -----------------------------------------------------------------


@pytest.mark.parametrize("group", CHAIN[:3], ids=["depth1", "depth2", "depth3"])
def test_a_group_open_reads_each_zarr_json_once(s3: S3Stub, tmp_path: Path, group: str) -> None:
    """Without consolidated metadata a default `group=` tree open reads the
    `zarr.json` of the floor, each once (before #200 the group's and each
    ancestor's below the root were read twice), lazy indexes or not, and
    nothing below a sibling of a group on the path. With consolidated
    metadata it reads the root's alone; with `consolidated=False` it reads
    the floor of the store."""
    plain = _write_chain(tmp_path / "plain.zarr", consolidated=False)
    consolidated = _write_chain(tmp_path / "consolidated.zarr", consolidated=True)
    for path in (plain, consolidated):
        s3.put_tree(path, path.name)
    floor = _floor(plain, group)
    assert "s1/zarr.json" in floor
    assert "s1/v0/zarr.json" not in floor
    for kwargs in ({}, {"lazy_indexes": True}, {"consolidated": False}):
        assert _tree_reads(s3, plain.name, group=group, **kwargs) == floor, kwargs
    assert _tree_reads(s3, consolidated.name, group=group) == Counter({"zarr.json": 1})
    assert _tree_reads(s3, consolidated.name, group=group, consolidated=False) == floor


def test_the_issue_store_reads_14(s3: S3Stub, tmp_path: Path) -> None:
    """The store of #200: an empty root and 10 groups of 3 arrays. A default
    open of `/g3` reads 14 `zarr.json` (15 before: `g3/zarr.json` twice):
    the root's, the 10 groups', and `/g3`'s 3 arrays'."""
    path = _write(tmp_path / "store.zarr", _flat(), consolidated=False)
    s3.put_tree(path, "store.zarr")
    reads = _tree_reads(s3, "store.zarr", group="/g3")
    assert reads == _floor(path, "/g3")
    assert reads.total() == 14


def test_a_dropped_ancestor_variable_stays_out(tmp_path: Path) -> None:
    """`drop_variables` drops an ancestor's variable from the merged root,
    as each ancestor's own open dropped it before #200."""
    path = str(_write_chain(tmp_path / "store.zarr", consolidated=False))
    assert "x" in xr.open_datatree(path, engine="rustytree", group="/a/b").dataset.variables
    for lazy in (False, True):
        dt = xr.open_datatree(
            path, engine="rustytree", group="/a/b", drop_variables=["x"], lazy_indexes=lazy
        )
        assert "x" not in dt.dataset.variables, lazy
        assert "v0" in dt.dataset.variables, lazy


def _wide(path: Path, siblings: int) -> Path:
    """A root with an array `x` and `siblings` groups `g0`, `g1`, ..., each
    with an array `v` and a child group `h` with an array `w`."""
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    root.create_array("x", shape=(3,), dtype="f8", dimension_names=["x"])[:] = 0.0
    for i in range(siblings):
        group = root.create_group(f"g{i}")
        group.create_array("v", shape=(3,), dtype="f8", dimension_names=["x"])[:] = 1.0
        h = group.create_group("h")
        h.create_array("w", shape=(3,), dtype="f8", dimension_names=["x"])[:] = 2.0
    return path


#: A failing default `group=` open of `_wide` on the S3 stand-in, by the
#: group: the key removed from the store, if any, the error and the group
#: it names, and the requests the open sends, as before #200 (main 029be46).
#: A walk that lists every ancestor before the group's walk can fail sends,
#: on a root of 200 groups, 205, 208, 207, 210, 207, 209 and 210.
FAILING_OPENS = {
    "/nope": (None, KeyError, "/nope", 3),
    "/g1/nope": (None, KeyError, "/g1/nope", 3),
    "/nope/x": (None, KeyError, "/nope/x", 3),
    "/g1/h/nope": (None, KeyError, "/g1/h/nope", 3),
    # An array: its `zarr.json` is read again, to tell it from an invalid
    # one (#191); 2 requests before.
    "/g1/v": (None, ValueError, "'/g1/v'", 3),
    "/g1/h/w": (None, ValueError, "'/g1/h/w'", 3),
    # The parent is missing: the group's walk opens, the parent's fails.
    "/g1/h": ("g1/zarr.json", KeyError, "/g1", 6),
}


@pytest.mark.parametrize("group", list(FAILING_OPENS))
def test_a_failing_group_open_costs_what_it_did(s3: S3Stub, tmp_path: Path, group: str) -> None:
    """A default `group=` open that fails (a group not found, an array, a
    parent not found) sends the requests it sent before #200 (one more for
    an array, #191), however many groups each ancestor holds: it fails where the walk of the group, or
    of the ancestor, failed, before any other ancestor is listed."""
    removed, error, named, requests = FAILING_OPENS[group]
    for siblings in (2, 30):
        path = _wide(tmp_path / f"wide{siblings}.zarr", siblings)
        if removed:
            (path / removed).unlink()
        s3.put_tree(path, path.name)
        s3.requests.clear()
        with pytest.raises(error, match=f"group {named} "):
            xr.open_datatree(
                f"s3://{BUCKET}/{path.name}",
                engine="rustytree",
                group=group,
                storage_options=s3_options(s3),
            )
        sent = sent_requests(s3, path.name)
        assert sent.total() == requests, (siblings, sent)


# ---- The ancestors' nodes -------------------------------------------------------


def _comparable(node: dict[str, Any]) -> tuple[Any, ...]:
    """A node the Rust walk returned, with everything but its array handles."""

    def var(v: dict[str, Any]) -> tuple[Any, ...]:
        data = v.get("data")
        values = None if data is None else (data.dtype.str, data.shape, repr(data.tolist()))
        attrs = json.dumps(v["attrs"], sort_keys=True, default=repr)
        return (v["name"], v["dims"], v["dtype"], v["shape"], attrs, v.get("sig"), values)

    attrs = json.dumps(node["attrs"], sort_keys=True, default=repr)
    return (node["path"], attrs, [var(v) for v in node["vars"]])


def _walks_one_by_one(source: Any, group: str, **kwargs: Any) -> list[tuple[str, Any]]:
    """The nodes of the walks an `open_datatree(group=...)` made before #200:
    `group`'s subtree, then each ancestor with `recursive=False`, closest
    first."""
    from rustytree._rustytree import open_datatree as rust_open

    nodes = list(rust_open(source, group=group, **kwargs).items())
    for ancestor in map(str, PurePosixPath(group).parents):
        nodes.extend(rust_open(source, group=ancestor, recursive=False, **kwargs).items())
    return nodes


def _grid_stores(tmp_path: Path) -> dict[str, tuple[Callable[[Any], object], str]]:
    """The stores of the ancestor-merge rules of #189 and #195 (the layouts
    of `test_backend_entrypoint`), each by name: what writes it, and the
    group to open."""
    stores: dict[str, tuple[Callable[[Any], object], str]] = {}
    for layout in _CLASH_LAYOUTS:
        for depth in (1, 2):
            stores[f"clash-{layout}-{depth}"] = (
                lambda s, layout=layout, depth=depth: _write_clash_layout(s, layout, depth),
                "a/c" if depth == 2 else "c",
            )
    for layout, (groups, group, _) in _NEAREST_LAYOUTS.items():
        stores[f"nearest-{layout}"] = (lambda s, groups=groups: _write_groups(s, groups), group)
    return stores


def _consolidate(path: Path, how: str, group: str) -> None:
    """Give the plain store at `path` consolidated metadata: the root's
    (`root`), the parent's of `group` only (`parent`), or the root's, then
    change the store (`stale`: the parent's attributes, an array of the
    root added, one of the group removed)."""
    parent = str(PurePosixPath(group).parent)
    if how == "parent":
        if parent != ".":
            zarr.consolidate_metadata(str(path), path=parent)
        return
    zarr.consolidate_metadata(str(path))
    if how == "stale":
        node = path / ("" if parent == "." else parent) / "zarr.json"
        _edit(node, lambda m: m["attributes"].update(note="after consolidation"))
        zarr.open_group(str(path), mode="a").create_array("late", shape=(2,), dtype="f8")
        shutil.rmtree(min(p for p in (path / group).iterdir() if p.is_dir()))


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.parametrize("store", ["plain", "root", "parent", "stale", "icechunk"])
def test_the_walk_returns_the_nodes_of_the_walks_it_replaces(tmp_path: Path, store: str) -> None:
    """On every store of the ancestor-merge rules (#189, #195), without and
    with consolidated metadata (the root's, a parent's only, the root's gone
    stale) and on icechunk, the one walk returns the nodes the walks it
    replaces returned: the subtree's, then each ancestor's, closest first,
    attribute for attribute and pre-fetched value for value, with and
    without the coordinate pre-fetch and with `consolidated=False`. The
    merge that `open_datatree` makes of them is unchanged by #200."""
    from rustytree._rustytree import open_datatree as rust_open
    from rustytree.backend import _to_rust_source

    for name, (write, group) in _grid_stores(tmp_path).items():
        group = f"/{group}"
        if store == "icechunk":
            source = _to_rust_source(write_icechunk(tmp_path / f"{name}.repo", write))
        else:
            path = tmp_path / f"{name}.zarr"
            write(str(path))
            if store != "plain":
                _consolidate(path, store, group.strip("/"))
            source = str(path)
        for kwargs in ({}, {"eager_coords": False}, {"consolidated": False}):
            expected = _walks_one_by_one(source, group, **kwargs)
            actual = list(rust_open(source, group=group, _ancestors=True, **kwargs).items())
            assert [path for path, _ in actual] == [path for path, _ in expected], (name, kwargs)
            assert [_comparable(node) for _, node in actual] == [
                _comparable(node) for _, node in expected
            ], (name, kwargs)


# ---- Errors -----------------------------------------------------------------------


def _invalid(*keys: str) -> Callable[[Path], None]:
    def write(path: Path) -> None:
        for key in keys:
            (path / key).write_text("{not json")

    return write


def _coordinate_and_invalid(group: str, key: str) -> Callable[[Path], None]:
    """A dimension coordinate `y` of `group` whose chunk does not decode,
    which the open's pre-fetch reads, and an invalid `zarr.json` at `key`,
    which the walk reads."""

    def write(path: Path) -> None:
        y = zarr.open_group(str(path / group), mode="a").create_array(
            "y", shape=(2,), dtype="i8", dimension_names=["y"]
        )
        y[:] = [1, 2]
        (path / group / "y/c/0").write_bytes(b"not a chunk")
        _invalid(key)(path)

    return write


def _group_is_an_array(path: Path) -> None:
    shutil.rmtree(path / "a/b")
    shutil.copytree(path / "a/v0", path / "a/b")


#: Each way of breaking the plain `_chain` store, in one or two places.
BREAKS: dict[str, Callable[[Path], None]] = {
    "root_invalid": lambda path: _break_root(path, "invalid_json"),
    "root_missing": lambda path: _break_root(path, "missing"),
    "root_zarr_v2": lambda path: _break_root(path, "zarr_v2"),
    "root_array_invalid": _invalid("x/zarr.json"),
    "sibling_invalid": _invalid("s1/zarr.json"),
    "parent_missing": lambda path: (path / "a/zarr.json").unlink(),
    "parent_invalid": _invalid("a/zarr.json"),
    "parent_sibling_invalid": _invalid("a/s2/zarr.json"),
    "parent_array_zarr_v2": lambda path: (path / "a/v0/zarr.json").write_text('{"zarr_format": 2}'),
    "group_missing": lambda path: shutil.rmtree(path / "a/b"),
    "group_is_an_array": _group_is_an_array,
    "group_invalid": _invalid("a/b/zarr.json"),
    "subtree_and_sibling_invalid": _invalid("a/b/c/v0/zarr.json", "s1/zarr.json"),
    "group_and_parent_sibling_invalid": _invalid("a/b/zarr.json", "a/s2/zarr.json"),
    # A coordinate the pre-fetch cannot read fails nothing (it stays lazy),
    # whichever group holds it: the error is the sibling's walk's.
    "subtree_coordinate_and_sibling_invalid": _coordinate_and_invalid("a/b/c", "s1/zarr.json"),
    "parent_coordinate_and_sibling_invalid": _coordinate_and_invalid("a", "s1/zarr.json"),
}


def _outcome(open_: Callable[[], object]) -> tuple[type, tuple[Any, ...]] | None:
    """The type and arguments of the error `open_` raises, or None."""
    try:
        open_()
    except Exception as err:  # noqa: BLE001 - every error is compared
        return type(err), err.args
    return None


@pytest.mark.parametrize("how", BREAKS)
def test_a_failing_open_fails_as_the_walks_it_replaces(
    s3: S3Stub, tmp_path: Path, how: str
) -> None:
    """A default `open_datatree(group="/a/b")` of a broken store fails with
    the error of the walks it replaced, one after the other (the subtree's,
    then each ancestor's, closest first, then the `KeyError` of a group not
    found), locally and on S3, where a group not found is named with its
    key: with the same type and message."""
    from rustytree._rustytree import open_datatree as rust_open

    path = _write_chain(tmp_path / "store.zarr", consolidated=False)
    BREAKS[how](path)
    s3.put_tree(path, "store.zarr")
    for source, options in (
        (str(path), {}),
        (f"s3://{BUCKET}/store.zarr", {"storage_options": s3_options(s3)}),
    ):

        def before(source: str = source, options: dict[str, Any] = options) -> None:
            tree = rust_open(source, group="/a/b", **options)
            if "/a/b" not in tree:
                raise KeyError("rustytree.open_datatree: group '/a/b' not found in store")
            for ancestor in ("/a", "/"):
                if ancestor not in rust_open(source, group=ancestor, recursive=False, **options):
                    raise KeyError(f"rustytree.open_dataset: group {ancestor!r} not found in store")

        expected = _outcome(before)
        assert expected is not None, (how, source)
        actual = _outcome(
            lambda source=source, options=options: xr.open_datatree(
                source, engine="rustytree", group="/a/b", **options
            )
        )
        assert actual == expected, (how, source)


def test_an_icechunk_group_without_its_parent_fails_as_before(tmp_path: Path) -> None:
    """An icechunk snapshot can hold a group whose parent it does not hold:
    the default open of that group raises the `KeyError` naming the
    missing parent, as its own open raised it before #200, from a
    repository path or a session's store; without the ancestors it opens."""
    from zarr.core.buffer import default_buffer_prototype
    from zarr.core.sync import sync

    def write(store: Any) -> None:
        zarr.create_group(store=store, zarr_format=3)
        body = json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}})
        buffer = default_buffer_prototype().buffer.from_bytes(body.encode())
        sync(store.set("n/m/zarr.json", buffer))

    session_store = write_icechunk(tmp_path / "repo", write)
    for source in (str(tmp_path / "repo"), session_store):
        with pytest.raises(KeyError) as raised:
            xr.open_datatree(source, engine="rustytree", group="/n/m")
        assert raised.value.args == ("rustytree.open_dataset: group '/n' not found in store",)
        dt = xr.open_datatree(
            source, engine="rustytree", group="/n/m", include_ancestor_coords=False
        )
        assert not dt.children
