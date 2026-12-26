"""A ``group=`` that names an array, or a store whose root is one (#191).

Every entry point raises the same `ValueError` on every kind of store, as
zarr-python's own error for it (`ContainsArrayError`) is a `ValueError`. A
``group=`` that names no node stays a `KeyError`, and so does one that names a
Zarr v2 array.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import xarray as xr
import zarr
from conftest import S3_BUCKET as BUCKET
from conftest import ICECHUNK_URL_HINT, S3Stub, s3_options, write_store

ARRAY: dict[str, Any] = {"shape": (2,), "dtype": "i4", "dimension_names": ["x"]}

OPENERS = pytest.mark.parametrize(
    "open_", [xr.open_datatree, xr.open_groups, xr.open_dataset], ids=lambda f: f.__name__
)
KINDS = pytest.mark.parametrize("kind", ["vanilla", "s3", "icechunk"])


def _nested_array(root: zarr.Group) -> None:
    root.create_group("a").create_array("v", **ARRAY)


def _root_array(root: zarr.Group) -> None:
    zarr.create_array(root.store, overwrite=True, **ARRAY)


def _opener(
    open_: Callable[..., Any],
    kind: str,
    path: Path,
    s3: S3Stub,
    write: Callable[[zarr.Group], object],
) -> Callable[..., Any]:
    """``open_`` with ``engine="rustytree"`` of a store of ``kind``."""
    source, _ = write_store("vanilla" if kind == "s3" else kind, path, write)
    kwargs: dict[str, Any] = {"engine": "rustytree"}
    if kind == "s3":
        s3.put_tree(Path(source), "store.zarr")
        source = f"s3://{BUCKET}/store.zarr"
        kwargs["storage_options"] = s3_options(s3)
    return lambda **more: open_(source, **kwargs, **more)


@OPENERS
@KINDS
@pytest.mark.parametrize(
    ("write", "kwargs", "path"),
    [
        (_nested_array, {"group": "/a/v"}, "/a/v"),
        (_nested_array, {"group": "a/v/"}, "/a/v"),
        (_root_array, {}, "/"),
        (_root_array, {"group": "/"}, "/"),
    ],
    ids=["nested", "nested-unnormalised", "root", "root-named"],
)
def test_an_array_is_not_a_group(
    tmp_path: Path,
    s3: S3Stub,
    open_: Callable[..., Any],
    kind: str,
    write: Callable[[zarr.Group], object],
    kwargs: dict[str, str],
    path: str,
) -> None:
    opener = _opener(open_, kind, tmp_path, s3, write)
    with pytest.raises(ValueError) as raised:
        opener(**kwargs)
    assert str(raised.value) == f"group '{path}' is an array, not a group"


@KINDS
def test_a_glob_open_of_a_root_array_says_so(tmp_path: Path, s3: S3Stub, kind: str) -> None:
    opener = _opener(xr.open_datatree, kind, tmp_path, s3, _root_array)
    with pytest.raises(ValueError, match="^group '/' is an array, not a group$"):
        opener(group_filter="/*")


@OPENERS
@KINDS
def test_a_missing_group_stays_a_key_error(
    tmp_path: Path, s3: S3Stub, open_: Callable[..., Any], kind: str
) -> None:
    """Also a path below an array, which can hold no node."""
    opener = _opener(open_, kind, tmp_path, s3, _nested_array)
    for group in ("/a/nope", "/a/v/nope"):
        with pytest.raises(KeyError) as raised:
            opener(group=group)
        url = f"s3://{BUCKET}/store.zarr"
        assert raised.value.args == (
            {
                "vanilla": f"not found: group {group} not found in store",
                "s3": f"not found: group {group} not found in store {url}: "
                f"no object {url}{group}/zarr.json{ICECHUNK_URL_HINT}",
                "icechunk": f"rustytree.{open_.__name__}: group {group!r} not found in store",
            }[kind],
        )


@OPENERS
@pytest.mark.parametrize("group", ["/v", "/"], ids=["nested", "root"])
def test_a_zarr_v2_array_is_a_missing_group(
    tmp_path: Path, open_: Callable[..., Any], group: str
) -> None:
    """The walk looks for a group's metadata (`zarr.json`, `.zgroup`), which a
    Zarr v2 array does not have."""
    path = tmp_path / "store.zarr"
    if group == "/v":
        write_store("vanilla", tmp_path, lambda root: None)
    zarr.create_array(str(path), name=group.strip("/") or None, zarr_format=2, shape=2, dtype="i4")
    with pytest.raises(KeyError) as raised:
        open_(str(path), engine="rustytree", group=group)
    assert raised.value.args == (f"not found: group {group} not found in store",)


def _stale_map(root: zarr.Group) -> None:
    """`/g`'s own consolidated metadata names `/g/h` as a group; the store
    holds an array there."""
    root.create_group("g").create_group("h")
    zarr.consolidate_metadata(root.store, path="g")
    root.create_array("g/h", overwrite=True, **ARRAY)


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
def test_an_array_a_stale_map_names_as_a_group(tmp_path: Path) -> None:
    """A tree or groups open from above `/g` reads `/g/h` as a group and says
    what it is. `open_dataset` reads no child group, and an open of `/g` takes
    the subtree from the map."""
    source, _ = write_store("vanilla", tmp_path, _stale_map)
    for open_ in (xr.open_datatree, xr.open_groups):
        with pytest.raises(ValueError, match="^group '/g/h' is an array, not a group$"):
            open_(source, engine="rustytree")
        open_(source, engine="rustytree", group="/g")
    xr.open_dataset(source, engine="rustytree")


def test_a_group_stored_below_an_array(tmp_path: Path) -> None:
    """zarr-python refuses to write `/v/x` below the array `/v`; where a store
    holds it, only the ancestor merge of `open_datatree` reads `/v`."""
    source, _ = write_store("vanilla", tmp_path, lambda root: root.create_array("v", **ARRAY))
    below = Path(source) / "v" / "x"
    below.mkdir()
    shutil.copy(Path(source) / "zarr.json", below)
    with pytest.raises(ValueError, match="^group '/v' is an array, not a group$"):
        xr.open_datatree(source, engine="rustytree", group="/v/x")
    xr.open_datatree(source, engine="rustytree", group="/v/x", include_ancestor_coords=False)
    xr.open_groups(source, engine="rustytree", group="/v/x")
    xr.open_dataset(source, engine="rustytree", group="/v/x")
