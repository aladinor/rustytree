"""`xr.open_groups(engine="rustytree")`: the backend's `open_groups_as_dict`.

`xr.open_groups` returns one Dataset per group, each decoded on its own: no
group inherits from another, nothing is aligned and no tree is built, so it
also opens stores whose groups cannot form a DataTree. The reference is
`engine="zarr"` on the same store: the same keys (absolute paths, or paths
relative to a given ``group``) and, per key, an identical Dataset. zarr's key
order is not fixed, so keys are compared sorted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import DecodeCalls, same_value

from rustytree import LazyIndex, to_pandas_indexes


def _aligned_groups() -> dict[str, xr.Dataset]:
    """Groups that form a DataTree: CF times, a scaled integer with a fill
    value, coordinates on several levels, a sibling `/ab` whose name starts
    with `a`, and two groups (`/c`, `/d`) of one layout, whose second decode
    is replayed from a plan (`_decode_plan`)."""
    return {
        "/": xr.Dataset(
            {"r": ("x", np.arange(3.0))}, coords={"x": [10, 20, 30]}, attrs={"level": "root"}
        ),
        "/a": xr.Dataset(
            {
                "va": ("x", np.arange(3.0) * 2),
                "t": ("y", pd.date_range("2000-01-01", periods=2)),
                "s": ("y", np.array([1, -9], "i2"), {"_FillValue": -9, "scale_factor": 0.5}),
            },
            coords={"y": [1, 2]},
            attrs={"level": "a"},
        ),
        "/a/b": xr.Dataset({"vb": (("x", "y"), np.ones((3, 2)))}, attrs={"level": "a/b"}),
        "/ab": xr.Dataset({"vab": ("x", np.arange(3.0) + 5)}, attrs={"level": "ab"}),
        "/c": xr.Dataset({"vc": ("z", np.arange(5.0))}, coords={"z": np.arange(5)}),
        "/d": xr.Dataset({"vc": ("z", np.arange(5.0) + 1)}, coords={"z": np.arange(5) * 2}),
    }


def _write(target: Any, groups: dict[str, xr.Dataset]) -> None:
    for path, ds in groups.items():
        ds.to_zarr(
            target,
            group=None if path == "/" else path.lstrip("/"),
            mode="w" if path == "/" else "a",
            zarr_format=3,
            consolidated=False,
        )


def _icechunk_repo(path: Path, groups: dict[str, xr.Dataset]) -> icechunk.Repository:
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    _write(session.store, groups)
    session.commit("init")
    return repo


#: The groups `_sources` leaves uncommitted in a writable icechunk session.
_UNCOMMITTED = ("/ab", "/d")


def _sources(tmp_path: Path, kind: str, groups: dict[str, xr.Dataset]) -> tuple[Any, Any]:
    """The store holding ``groups``, as ``(rustytree source, zarr source)``:
    a path for a plain store; a read-only Session and its store for an
    icechunk repository; for ``"writable"``, a writable Session and its store
    in which the `_UNCOMMITTED` groups are written but not committed
    (icechunk's `list_nodes` returns them for a ``group=`` they are not
    under; the walk leaves them out, #178)."""
    if kind == "plain":
        path = tmp_path / "store.zarr"
        _write(str(path), groups)
        return str(path), str(path)
    if kind == "icechunk":
        session = _icechunk_repo(tmp_path / "repo", groups).readonly_session("main")
        return session, session.store
    committed = {path: ds for path, ds in groups.items() if path not in _UNCOMMITTED}
    session = _icechunk_repo(tmp_path / "repo", committed).writable_session("main")
    _write(session.store, {path: groups[path] for path in _UNCOMMITTED if path in groups})
    return session, session.store


@pytest.fixture(scope="module", params=["plain", "icechunk", "writable"])
def aligned(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Any, Any]:
    """The `_aligned_groups` store, written once per module and kind: the
    tests only read it."""
    return _sources(tmp_path_factory.mktemp(request.param), request.param, _aligned_groups())


def _rusty(source: Any, **kwargs: Any) -> dict[str, xr.Dataset]:
    return xr.open_groups(source, engine="rustytree", **kwargs)


def _zarr(source: Any, **kwargs: Any) -> dict[str, xr.Dataset]:
    return xr.open_groups(source, engine="zarr", consolidated=False, **kwargs)


def _assert_same_groups(actual: dict[str, xr.Dataset], expected: dict[str, xr.Dataset]) -> None:
    """The same keys and, per key, an identical Dataset with the same dtypes
    and encodings (``assert_identical`` compares neither)."""
    assert sorted(actual) == sorted(expected)
    for key, theirs in expected.items():
        ours = actual[key]
        xr.testing.assert_identical(ours, theirs)
        for name, var in theirs.variables.items():
            assert ours[name].dtype == var.dtype, (key, name)
            encoding = ours[name].encoding
            assert sorted(encoding) == sorted(var.encoding), (key, name)
            assert all(same_value(encoding[k], v) for k, v in var.encoding.items()), (
                key,
                name,
                encoding,
                var.encoding,
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        # Keys relative to the group, "." for the group itself; `"/"` gives
        # relative keys too, `""` absolute ones (xarray tests `if group:`).
        {"group": "a"},
        {"group": "/a"},
        {"group": "a/b/"},
        {"group": "/a//b"},
        {"group": "/"},
        {"group": ""},
        # zarr-python's path rule after xarray's join onto "/" (#170): a
        # backslash is a separator, empty and "." segments are dropped.
        {"group": "a\\b"},
        {"group": "//a"},
        {"group": "a/./b"},
        {"group": "./a"},
        {"group": "\\"},
        {"decode_times": False},
        {"mask_and_scale": False},
        {"decode_coords": False},
        {"drop_variables": ["va", "vc"]},
        {"drop_variables": "s"},
    ],
    ids=repr,
)
def test_open_groups_matches_zarr(aligned: tuple[Any, Any], kwargs: dict[str, Any]) -> None:
    rusty_source, zarr_source = aligned
    _assert_same_groups(_rusty(rusty_source, **kwargs), _zarr(zarr_source, **kwargs))


@pytest.mark.parametrize("group", ["a/../b", "..", "/a/.."])
def test_open_groups_dotdot_group_raises_value_error(aligned: tuple[Any, Any], group: str) -> None:
    """A ``..`` segment is an error for both engines (#170's rule)."""
    rusty_source, zarr_source = aligned
    with pytest.raises(ValueError, match=r"'\.' or '\.\.'"):
        _zarr(zarr_source, group=group)
    with pytest.raises(ValueError, match=r"'\.' or '\.\.'"):
        _rusty(rusty_source, group=group)


def test_open_groups_relative_keys(aligned: tuple[Any, Any]) -> None:
    """The keys themselves, so that a change on both sides is noticed."""
    rusty_source, _ = aligned
    assert sorted(_rusty(rusty_source)) == ["/", "/a", "/a/b", "/ab", "/c", "/d"]
    assert sorted(_rusty(rusty_source, group="/")) == [".", "a", "a/b", "ab", "c", "d"]
    assert sorted(_rusty(rusty_source, group="/a")) == [".", "b"]
    assert sorted(_rusty(rusty_source, group="ab")) == ["."]
    assert sorted(_rusty(rusty_source, group="a/b")) == ["."]


@pytest.mark.parametrize("group", ["a", "/a/b", "c"])
def test_open_groups_leaves_out_uncommitted_groups_outside_the_group(
    tmp_path: Path, group: str
) -> None:
    """A writable icechunk session whose uncommitted groups (`/ab`, `/d`) lie
    outside ``group``: `open_groups` keeps only the group and its
    descendants, as `engine="zarr"` does on the session's store (they raised
    `ValueError` from `relative_to` before #172; the walk leaves them out
    since #178)."""
    rusty_source, zarr_source = _sources(tmp_path, "writable", _aligned_groups())
    _assert_same_groups(_rusty(rusty_source, group=group), _zarr(zarr_source, group=group))


def test_open_groups_is_the_unassembled_tree(aligned: tuple[Any, Any]) -> None:
    """On a store that forms a DataTree, each group is the node's own
    Dataset (``inherit=False``) of `open_datatree`."""
    rusty_source, _ = aligned
    dt = xr.open_datatree(rusty_source, engine="rustytree")
    expected = {node.path: node.to_dataset(inherit=False) for node in dt.subtree}
    _assert_same_groups(_rusty(rusty_source), expected)


@pytest.mark.parametrize("kind", ["plain", "icechunk", "writable"])
def test_open_groups_opens_groups_that_do_not_align(tmp_path: Path, kind: str) -> None:
    """A group whose `x` does not align with the root's: `open_datatree`
    raises for both engines, `open_groups` opens it as `engine="zarr"`
    does. This is what `open_groups` exists for."""
    groups = _aligned_groups()
    groups["/m"] = xr.Dataset({"vm": ("x", np.arange(5.0))}, coords={"x": np.arange(5)})
    rusty_source, zarr_source = _sources(tmp_path, kind, groups)
    with pytest.raises(ValueError, match="group '/m' is not aligned"):
        xr.open_datatree(zarr_source, engine="zarr", consolidated=False)
    with pytest.raises(ValueError, match="group '/m' is not aligned"):
        xr.open_datatree(rusty_source, engine="rustytree")
    for kwargs in ({}, {"group": "/"}):
        _assert_same_groups(_rusty(rusty_source, **kwargs), _zarr(zarr_source, **kwargs))


def test_open_groups_lazy_indexes_read_nothing(
    aligned: tuple[Any, Any], track_raw_indexing_calls: list[tuple]
) -> None:
    """With ``lazy_indexes=True`` every dimension coordinate of every group
    is indexed by a `LazyIndex` (xarray's default-index pass keeps it) and
    the open reads no value; the groups are still `engine="zarr"`'s."""
    rusty_source, zarr_source = aligned
    groups = _rusty(rusty_source, lazy_indexes=True)
    assert track_raw_indexing_calls == []
    expected = _zarr(zarr_source)
    for key, ds in groups.items():
        assert list(ds.xindexes) == list(expected[key].xindexes), key
        assert all(isinstance(index, LazyIndex) for index in ds.xindexes.values()), key
    _assert_same_groups({key: to_pandas_indexes(ds) for key, ds in groups.items()}, expected)


@pytest.mark.parametrize("group", ["nope", "/a/nope"])
def test_open_groups_missing_group_raises_key_error(aligned: tuple[Any, Any], group: str) -> None:
    """rustytree's contract for an absent ``group=``, as for the other entry
    points (zarr raises its `GroupNotFoundError`)."""
    rusty_source, _ = aligned
    with pytest.raises(KeyError, match=f"group '?/{group.lstrip('/')}'? not found"):
        _rusty(rusty_source, group=group)


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("*/b", ["/", "/a", "/a/b"]),
        ("/[cd]", ["/", "/c", "/d"]),
        ("nothing", []),
    ],
)
def test_open_groups_group_filter(
    aligned: tuple[Any, Any], pattern: str, expected: list[str]
) -> None:
    """``group_filter`` keeps the groups `open_datatree(group_filter=...)`
    assembles: the matches and their ancestors, by absolute path, each the
    group of a full open. With no match there is no group (the tree of no
    group is an empty root, which `open_datatree` makes up)."""
    rusty_source, zarr_source = aligned
    groups = _rusty(rusty_source, group_filter=pattern)
    assert sorted(groups) == expected
    if expected:
        dt = xr.open_datatree(rusty_source, engine="rustytree", group_filter=pattern)
        assert sorted(groups) == sorted(node.path for node in dt.subtree)
    full = _zarr(zarr_source)
    _assert_same_groups(groups, {key: full[key] for key in expected})


def test_open_groups_rejects_group_with_group_filter(aligned: tuple[Any, Any]) -> None:
    rusty_source, _ = aligned
    with pytest.raises(ValueError, match="mutually exclusive"):
        _rusty(rusty_source, group="a", group_filter="*")
    with pytest.raises(ValueError, match="non-empty"):
        _rusty(rusty_source, group_filter="")


def test_open_groups_has_no_include_ancestor_coords(aligned: tuple[Any, Any]) -> None:
    """No ancestor is merged into a group (zarr merges none), so the
    `open_datatree` keyword is not accepted."""
    rusty_source, _ = aligned
    with pytest.raises(TypeError, match="include_ancestor_coords"):
        _rusty(rusty_source, group="a", include_ancestor_coords=False)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"zarr_format": 2}, "Zarr v3 only"),
        ({"consolidated": True}, "consolidated metadata"),
    ],
)
def test_open_groups_rejects_v2_implying_kwargs(
    aligned: tuple[Any, Any], kwargs: dict[str, Any], match: str
) -> None:
    rusty_source, _ = aligned
    with pytest.raises(NotImplementedError, match=match):
        _rusty(rusty_source, **kwargs)


@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["default", "lazy"])
def test_open_groups_of_one_layout_decode_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lazy_indexes: bool
) -> None:
    """Many groups of one layout (CF times, a scaled integer with a fill
    value): xarray decodes the root and the first of them, every other one
    is replayed from its plan, and each is still `engine="zarr"`'s group."""
    groups = {"/": xr.Dataset(attrs={"title": "sweeps"})}
    for i in range(12):
        sweep = groups[f"/sweep_{i}"] = xr.Dataset(
            {
                "time": (
                    "azimuth",
                    pd.date_range("2024-05-01", periods=4, freq="s") + pd.Timedelta(seconds=i),
                ),
                "DBZH": (
                    ("azimuth", "range"),
                    np.full((4, 3), i, "i2"),
                    {"_FillValue": -1, "scale_factor": 0.5, "units": "dBZ"},
                ),
            },
            coords={"azimuth": np.arange(4.0) + i},
            attrs={"sweep": i},
        )
        # One time encoding for all, as a layout includes the attributes.
        sweep["time"].encoding = {"units": "seconds since 2024-05-01", "dtype": "int64"}
    path = tmp_path / "sweeps.zarr"
    _write(str(path), groups)
    decode_calls = DecodeCalls(monkeypatch)
    rusty = _rusty(str(path), lazy_indexes=lazy_indexes)
    assert decode_calls.count == 2
    _assert_same_groups({key: to_pandas_indexes(ds) for key, ds in rusty.items()}, _zarr(str(path)))


def _chunk_as_stored(ds: xr.Dataset) -> xr.Dataset:
    """The workaround `docs/usage/groups.md` prints (`chunk_as_stored`), as ruff formats it."""
    return ds.assign(
        {
            name: var.chunk(var.encoding.get("preferred_chunks", {}))
            for name, var in ds.data_vars.items()
        }
    )


def test_documented_chunk_workaround_matches_open_groups_chunks(tmp_path: Path) -> None:
    """The workaround for xarray's `open_groups(chunks=...)` naming
    same-named variables of different groups alike (docs/usage/groups.md): each data
    variable gets the dask chunks `engine="zarr"`'s `open_groups(chunks={})`
    gives it, a whole-stored dimension coordinate listed after a chunked
    variable included, and the arrays of two groups compute apart."""
    import dask

    path = tmp_path / "chunks.zarr"
    xr.Dataset().to_zarr(str(path), zarr_format=3, consolidated=False, mode="w")
    for group, value in [("a", 0.0), ("b", 1.0)]:
        xr.Dataset(
            {
                "v": ("x", np.full(8, value)),
                "w": (("x", "y"), np.full((8, 6), value + 10)),
                "s": ((), value + 20),
            },
            coords={"x": np.arange(8)},
        ).to_zarr(
            str(path),
            group=group,
            mode="a",
            zarr_format=3,
            consolidated=False,
            encoding={"v": {"chunks": (2,)}, "w": {"chunks": (4, 3)}, "x": {"chunks": (8,)}},
        )
    expected = xr.open_groups(str(path), engine="zarr", consolidated=False, chunks={})
    groups = {key: _chunk_as_stored(ds) for key, ds in _rusty(str(path)).items()}
    for key in ("/a", "/b"):
        for name in ("v", "w", "s", "x"):
            assert groups[key][name].chunks == expected[key][name].chunks, (key, name)
    assert groups["/a"]["v"].chunks == ((2, 2, 2, 2),)
    a, b = groups["/a"]["v"].data, groups["/b"]["v"].data
    assert a.name != b.name
    values_a, values_b = dask.compute(a, b, scheduler="synchronous")
    np.testing.assert_array_equal(values_a, np.zeros(8))
    np.testing.assert_array_equal(values_b, np.ones(8))
