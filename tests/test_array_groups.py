"""A ``group=`` that names an array, or a store whose root is one (#191).

Every entry point raises the same `ValueError` on every kind of store, as
zarr-python's own error for it (`ContainsArrayError`) is a `ValueError`. A
``group=`` that names no node stays a `KeyError`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import xarray as xr
import zarr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, s3_options, write_store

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
                f"no object {url}{group}/zarr.json",
                "icechunk": f"rustytree.{open_.__name__}: group {group!r} not found in store",
            }[kind],
        )
