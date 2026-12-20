"""Each node's `zarr.json` is read once per open of a plain store (#177).

The vanilla walk listed every group twice, once to find the groups and
once to open them, and each listing reads every child's metadata to tell
arrays from groups; then it opened every array and group again. On a store
without consolidated metadata each array's `zarr.json` was read three times
and each group's four. The walk now builds each node from the metadata its
parent's listing read.

The requests are counted on the S3 stand-in of `conftest.py` (each read is
one `GET`), and compared with what zarr-python reads for the same open
(`engine="zarr"` on the same directory, through a store that counts its
reads). Request counts do not depend on the build.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, s3_options, sent_requests
from zarr.storage import LocalStore


def _flat() -> dict[str, xr.Dataset]:
    """The layout of the issue: an empty root and 10 groups of 3 arrays."""
    tree = {"/": xr.Dataset()}
    for g in range(10):
        tree[f"/g{g}"] = xr.Dataset({f"v{i}": ("x", np.arange(4.0) + i) for i in range(3)})
    return tree


def _deep() -> dict[str, xr.Dataset]:
    """Three levels below the root, each group with a dimension coordinate
    (pre-fetched at open) and data variables, names with `__` included."""

    def ds(n: int, title: str) -> xr.Dataset:
        return xr.Dataset(
            {f"v{i}": ("x", np.arange(4.0) * i) for i in range(n)},
            coords={"x": np.arange(4)},
            attrs={"title": title},
        )

    tree = {"/": ds(1, "root")}
    for a in ("a0", "a1", "__a2"):
        tree[f"/{a}"] = ds(3, a)
        for b in ("b0", "__b1"):
            tree[f"/{a}/{b}"] = ds(2, b)
            tree[f"/{a}/{b}/c0"] = ds(1, "c0")
    return tree


LAYOUTS = {"flat": (_flat, "/g3"), "deep": (_deep, "/__a2")}


def _rustytree_reads(s3: S3Stub, prefix: str, open_: Callable[..., Any], **kwargs: Any) -> Counter:
    """The `zarr.json` keys (relative to the store) one open fetched from
    the S3 stand-in, with how many times each."""
    s3.requests.clear()
    open_(f"s3://{BUCKET}/{prefix}", engine="rustytree", storage_options=s3_options(s3), **kwargs)
    reads: Counter[str] = Counter()
    for request, n in sent_requests(s3, prefix).items():
        verb, _, key = request.partition(" ")
        if verb == "get" and key.rpartition("/")[2] == "zarr.json":
            reads[key] = n
    return reads


def _zarr_python_reads(path: Path, open_: Callable[..., Any], **kwargs: Any) -> Counter:
    """The `zarr.json` keys `engine="zarr"` read for the same open, with how
    many times each."""
    reads: Counter[str] = Counter()

    class Counting(LocalStore):
        async def get(self, key: str, *args: Any, **kw: Any) -> Any:
            if key.rpartition("/")[2] == "zarr.json":
                reads[key] += 1
            return await super().get(key, *args, **kw)

        def get_sync(self, key: str, *args: Any, **kw: Any) -> Any:
            if key.rpartition("/")[2] == "zarr.json":
                reads[key] += 1
            return super().get_sync(key, *args, **kw)

    open_(Counting(path, read_only=True), engine="zarr", **kwargs)
    return reads


#: The opens `engine="zarr"` has a counterpart of: the opener, the
#: arguments of both engines, and rustytree's own. A `group=` tree open is
#: compared without the ancestors' variables rustytree adds by default.
Opens = dict[str, tuple[Callable[..., Any], dict[str, Any], dict[str, Any]]]


def _opens(group: str) -> Opens:
    return {
        "tree": (xr.open_datatree, {}, {}),
        "group": (xr.open_datatree, {"group": group}, {"include_ancestor_coords": False}),
        "dataset": (xr.open_dataset, {"group": group}, {}),
        "groups": (xr.open_groups, {}, {}),
    }


@pytest.mark.parametrize("consolidated", [False, True], ids=["unconsolidated", "consolidated"])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_each_zarr_json_is_read_once(
    s3: S3Stub, tmp_path: Path, layout: str, consolidated: bool
) -> None:
    """Every open reads each `zarr.json` at most once and no more of them
    than zarr-python reads for the same open; with consolidated metadata,
    the root's alone (#199)."""
    make, group = LAYOUTS[layout]
    path = tmp_path / "store.zarr"
    xr.DataTree.from_dict(make()).to_zarr(path, zarr_format=3, consolidated=consolidated)
    s3.put_tree(path, "store.zarr")
    for name, (open_, kwargs, own) in _opens(group).items():
        reads = _rustytree_reads(s3, "store.zarr", open_, **kwargs, **own)
        assert reads, name
        assert max(reads.values()) == 1, (name, reads)
        if consolidated:
            assert reads == Counter({"zarr.json": 1}), (name, reads)
        reference = _zarr_python_reads(path, open_, **kwargs)
        assert reads.total() <= reference.total(), (name, reads, reference)
    # Opens zarr-python has no counterpart of.
    for kwargs in ({"group_filter": f"{group}/*"}, {"lazy_indexes": True}):
        reads = _rustytree_reads(s3, "store.zarr", xr.open_datatree, **kwargs)
        assert reads, kwargs
        assert max(reads.values()) == 1, (kwargs, reads)
    # A `group=` open with its ancestors' variables opens each ancestor on
    # its own (#200), and the root's `zarr.json` once between them (#199).
    # With consolidated metadata every walk takes its nodes from that one
    # read. Without it, the root's open lists the root, which reads the
    # `zarr.json` of each of its children again, the group's included.
    reads = _rustytree_reads(s3, "store.zarr", xr.open_datatree, group=group)
    if consolidated:
        assert reads == Counter({"zarr.json": 1}), reads
    else:
        twice = {key for key, n in reads.items() if n > 1}
        assert max(reads.values()) <= 2, reads
        assert reads["zarr.json"] == 1, reads
        assert twice == {f"{group.lstrip('/')}/zarr.json"}, reads


def test_the_issue_layout_reads_each_node_once(s3: S3Stub, tmp_path: Path) -> None:
    """The store of the issue, without consolidated metadata: 41 nodes, each
    read once (132 reads before; zarr-python 3.4 reads 92)."""
    path = tmp_path / "store.zarr"
    xr.DataTree.from_dict(_flat()).to_zarr(path, zarr_format=3, consolidated=False)
    s3.put_tree(path, "store.zarr")
    reads = _rustytree_reads(s3, "store.zarr", xr.open_datatree)
    nodes = {p.relative_to(path).as_posix() for p in path.rglob("zarr.json")}
    assert len(nodes) == 41
    assert reads == Counter(nodes)


@pytest.mark.parametrize("consolidated", [False, True], ids=["unconsolidated", "consolidated"])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_opens_match_engine_zarr(tmp_path: Path, layout: str, consolidated: bool) -> None:
    """The trees, groups and datasets the walk builds from the listing's
    metadata are those of `engine="zarr"`, value for value."""
    make, group = LAYOUTS[layout]
    path = tmp_path / "store.zarr"
    xr.DataTree.from_dict(make()).to_zarr(path, zarr_format=3, consolidated=consolidated)
    for name, (open_, kwargs, own) in _opens(group).items():
        actual = open_(str(path), engine="rustytree", **kwargs, **own)
        expected = open_(path, engine="zarr", **kwargs)
        if name == "groups":
            assert sorted(actual) == sorted(expected)
            for key, ds in expected.items():
                xr.testing.assert_identical(actual[key].load(), ds.load())
        else:
            xr.testing.assert_identical(actual.load(), expected.load())


_EXTENSION = [{"name": "foo", "must_understand": True}]


@pytest.mark.parametrize(
    ("node", "message"),
    [
        ("g/v", "failed to open array /g/v"),
        ("g/h", "failed to open group /g/h during walk"),
    ],
    ids=["array", "group"],
)
def test_a_node_built_from_a_listing_is_refused_as_its_open(
    tmp_path: Path, node: str, message: str
) -> None:
    """A node the walk builds from its parent's listing is refused with the
    error its own open gives: here one whose `extensions` holds an entry
    marked `must_understand`, which zarrs 0.23.14 refuses as an additional
    field it does not support (as before #177)."""
    path = tmp_path / "store.zarr"
    data = xr.Dataset({"w": ("x", np.arange(3.0))})
    xr.DataTree.from_dict({"/": xr.Dataset(), "/g": data.rename(w="v"), "/g/h": data}).to_zarr(
        path, zarr_format=3, consolidated=False
    )
    metadata_file = path / node / "zarr.json"
    metadata = json.loads(metadata_file.read_text())
    metadata["extensions"] = _EXTENSION
    metadata_file.write_text(json.dumps(metadata))
    value = json.dumps(_EXTENSION, separators=(",", ":"))
    expected = (
        f"^{re.escape(f'{message}: unsupported additional field extensions with value {value}')}$"
    )
    for kwargs in ({}, {"group": "/g"}):
        with pytest.raises(RuntimeError, match=expected):
            xr.open_datatree(str(path), engine="rustytree", **kwargs)
