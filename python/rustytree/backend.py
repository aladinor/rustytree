"""xarray backend entrypoint for rustytree.

Registered via ``[project.entry-points."xarray.backends"]`` in
pyproject.toml so that ``xr.open_datatree(url, engine="rustytree")``
resolves here. The Rust core (``rustytree._rustytree``) does the
hierarchy walk and produces a ``dict[str, NodeData]`` keyed by absolute
group path; this entrypoint marshals that into a real ``xr.DataTree``
by:

  1. Wrapping each var's `ZarrsArrayHandle` as a `RustyBackendArray`,
     then `LazilyIndexedArray` so xarray treats it like any other lazy
     backend array.
  2. Building one `xr.Variable` per array (chunk reads still deferred).
  3. Running `xr.conventions.decode_cf_variables(...)` on each group's
     variable map so `mask_and_scale` / `decode_times` / `decode_coords`
     behave the same as `engine="zarr"`.
  4. Splitting decoded variables into data_vars and coord_vars (mirroring
     ``StoreBackendEntrypoint.open_dataset``: a variable is a coord if
     CF flagged it, OR if its name matches its only dim).
  5. Assembling a ``dict[str, xr.Dataset]`` and building the tree from it
     (``_datatree_from_groups``).
"""

from __future__ import annotations

import contextlib
import gc
import json
import re
import sys
import warnings
from collections.abc import Iterable, Iterator
from pathlib import PurePosixPath
from typing import Any

import numpy as np
from xarray.backends.common import (
    AbstractDataStore,
    BackendEntrypoint,
    datatree_from_dict_with_io_cleanup,
)
from xarray.backends.store import StoreBackendEntrypoint
from xarray.backends.zarr import FillValueCoder
from xarray.coding import times as _xtimes
from xarray.conventions import decode_cf_variables
from xarray.core import indexing
from xarray import merge
from xarray.core.dataset import Dataset
from xarray.core.datatree import DataTree
from xarray.core.variable import Variable

from rustytree._array import RustyBackendArray, cast_to_read_dtype
from rustytree._index import attach_lazy_indexes, lazy_indexed_coordinates
from rustytree import _fastopen as _fo
from rustytree._index import LazyIndex, _lazy_index_variable
from xarray.core.variable import calculate_dimensions

ROOT = "/"

#: The `datetime64` dtypes `_metadata_only_datetime_dtype` decoded, by
#: ``(dtype, units, calendar, use_cftime, time_unit)``. Process-wide; emptied
#: when it reaches `_TIME_DTYPE_CACHE_SIZE` entries.
_TIME_DTYPE_CACHE: dict[tuple[Any, ...], np.dtype] = {}
_TIME_DTYPE_CACHE_SIZE = 256

#: The codec keys `_zarr_codec_encoding` gave for each codec setup, by the
#: string `ZarrsArrayHandle.codec_metadata` returns for it; None where they
#: could not be described. Process-wide; emptied when it reaches
#: `_CODEC_ENCODING_CACHE_SIZE` entries. The values are immutable (zarr-python
#: codecs are frozen dataclasses, the rest tuples and numpy scalars), so every
#: variable with that setup shares them.
_CODEC_ENCODING_CACHE: dict[str, dict[str, Any] | None] = {}
_CODEC_ENCODING_CACHE_SIZE = 256


def _zarr_codec_encoding(codec_metadata: str) -> dict[str, Any] | None:
    """The codec keys xarray's zarr backend puts in ``encoding`` for an array
    with this codec setup, from zarr-python itself, or None if zarr-python
    cannot describe it.

    ``codec_metadata`` is the JSON string `ZarrsArrayHandle.codec_metadata`
    returns. Its document is parsed with ``ArrayV3Metadata.from_dict`` and the
    keys are read from a ``zarr.Array`` over it, through the same properties
    ``engine="zarr"`` reads (``compressors``, ``filters``, ``serializer``,
    ``shards``, ``fill_value``), so the values are zarr-python's codec objects
    and compare equal to ``engine="zarr"``'s. For a sharded array ``chunks``,
    the inner chunk shape, is added. No store is read: the array sits on an
    empty in-memory store.

    The only use of zarr-python classes outside its public API is here. None
    when zarr-python is not importable, and when the parse or a property
    raises one of the errors an unknown codec (``UnknownCodecError`` is a
    ``ValueError``; older zarr-python raised ``KeyError``), an unsupported
    chunk grid (``NotImplementedError``) or a
    changed zarr-python API (``ImportError``, ``AttributeError``,
    ``TypeError``) raises: the variable then gets no codec keys, as documented
    in ``docs/usage.md``. ``test_ordinary_codecs_are_described`` fails if
    that happens for an ordinary codec setup.
    """
    try:
        from zarr import Array
        from zarr.core.array import AsyncArray
        from zarr.core.metadata.v3 import ArrayV3Metadata
        from zarr.storage import MemoryStore, StorePath
    except ImportError:
        return None
    document = json.loads(codec_metadata)
    try:
        metadata = ArrayV3Metadata.from_dict(document)
        array = Array(AsyncArray(metadata=metadata, store_path=StorePath(MemoryStore())))
        encoding: dict[str, Any] = {
            "compressors": array.compressors,
            "filters": array.filters,
            "serializer": array.serializer,
            "shards": array.shards,
            "fill_value": array.fill_value,
        }
        if encoding["shards"] is not None:
            encoding["chunks"] = tuple(array.chunks)
    except (AttributeError, KeyError, NotImplementedError, TypeError, ValueError):
        return None
    return encoding


def _codec_encoding(codec_metadata: str | None) -> dict[str, Any] | None:
    """`_zarr_codec_encoding` of ``codec_metadata``, made once per process for
    each codec setup (see `_CODEC_ENCODING_CACHE`). None for None (Zarr v2
    metadata, which the walk refuses anyway)."""
    if codec_metadata is None:
        return None
    try:
        return _CODEC_ENCODING_CACHE[codec_metadata]
    except KeyError:
        pass
    encoding = _zarr_codec_encoding(codec_metadata)
    if len(_CODEC_ENCODING_CACHE) >= _CODEC_ENCODING_CACHE_SIZE:
        _CODEC_ENCODING_CACHE.clear()
    _CODEC_ENCODING_CACHE[codec_metadata] = encoding
    return encoding


class _ArrayOnly:
    """A numpy array behind ``__array__`` alone.

    Given to ``decode_cf_datetime`` in place of the array it holds: xarray's
    ``to_numpy`` converts it with ``np.asarray`` (same values, same dtype)
    without first asking whether it is a dask array, a question that imports
    dask (``dask.base``) when dask is installed and not yet imported.
    """

    __slots__ = ("_array",)

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return self._array if dtype is None else self._array.astype(dtype)


@contextlib.contextmanager
def _metadata_only_datetime_dtype() -> Iterator[None]:
    """Skip xarray's per-time-variable first/last chunk peek.

    `xarray.coding.times._decode_cf_datetime_dtype` peeks the first and
    last element of every CF time variable to infer the result dtype
    (xarray issue #11303 / PR #11304). On cold-cache S3 with hundreds
    of time vars across a multi-group icechunk repo, that's the
    dominant ~17 s tail in `xr.open_datatree(engine="rustytree")`.

    The peek is purely so the function can call
    `decode_cf_datetime(example, units, calendar, ...)` and return
    `result.dtype`. We can substitute synthesised values (two zeros of
    the variable's int dtype, which decode to the reference date)
    instead of peeking real data — same dtype out, no chunk read.

    Falls back to the original (peeking) implementation if the
    synthesised path raises (e.g. malformed units), so error reporting
    stays accurate.

    Defensive: if `_decode_cf_datetime_dtype` is missing (xarray
    refactored or moved it — most likely once PR #11304 lands and
    flips the function name or class structure), the context manager
    becomes a no-op rather than raising at the call site. The parity
    tests against `engine="zarr"` will surface any correctness
    regression; the only cost of a stale patch is the original cold-
    cache slowdown returning until we ship a new release.

    Removable once xarray PR #11304 lands upstream and rustytree's
    xarray floor moves past it. Tracked in issue (TBD).
    """
    original = getattr(_xtimes, "_decode_cf_datetime_dtype", None)
    if original is None:
        # xarray no longer exposes this private helper — assume
        # upstream replaced the peek path and skip patching.
        yield
        return

    def patched(
        data: Any,
        units: str,
        calendar: str | None = None,
        use_cftime: bool | None = None,
        time_unit: Any = "ns",
    ) -> np.dtype:
        try:
            data_dtype = np.dtype(getattr(data, "dtype", np.dtype("int64")))
            # The values decoded are two zeros of `data_dtype`, so the result
            # depends on these arguments alone and is decoded once per
            # process. Only a `datetime64` result is kept, and only for a
            # reference date with a four-digit year: such a decode warns about
            # nothing, so a cached answer drops no warning. (xarray warns when
            # it pads a shorter year, and when it falls back to cftime dates.)
            # Anything else, errors included, is decoded on every call.
            key = (data_dtype, units, calendar, use_cftime, time_unit)
            cached = _TIME_DTYPE_CACHE.get(key)
            if cached is not None:
                return cached
            example_value = _ArrayOnly(np.array([0, 0], dtype=data_dtype))
            result = _xtimes.decode_cf_datetime(
                example_value, units, calendar, use_cftime, time_unit
            )
            dtype = getattr(result, "dtype", np.dtype("object"))
            if dtype.kind == "M" and re.search(r"\d{4}", units.rpartition(" since ")[2]):
                if len(_TIME_DTYPE_CACHE) >= _TIME_DTYPE_CACHE_SIZE:
                    _TIME_DTYPE_CACHE.clear()
                _TIME_DTYPE_CACHE[key] = dtype
            return dtype
        except Exception:
            return original(data, units, calendar, use_cftime, time_unit)

    _xtimes._decode_cf_datetime_dtype = patched  # type: ignore[assignment]
    try:
        yield
    finally:
        _xtimes._decode_cf_datetime_dtype = original  # type: ignore[assignment]


def _build_rust_kwargs(
    *,
    group: str | None,
    branch: str | None,
    storage_options: dict[str, Any] | None,
    max_concurrency: int | None,
    recursive: bool | None = None,
    glob: str | None = None,
    eager_coords: bool | None = None,
    drop_variables: list[Any] | None = None,
) -> dict[str, Any]:
    """Forward only the kwargs the user actually set, so the Rust side
    sees its own defaults (e.g. `max_concurrency=32`, `recursive=true`)
    rather than a sea of `None`s.

    ``eager_coords`` is internal: the entrypoints set it to False only for
    ``lazy_indexes=True`` and leave it None (not forwarded) otherwise.

    ``drop_variables`` is the list `_drop_variables_list` makes of xarray's
    ``drop_variables``: names the Rust walk never pre-fetches (xarray drops
    them from every group, so their values would be fetched for nothing)."""
    kwargs: dict[str, Any] = {}
    if group is not None:
        kwargs["group"] = group
    if branch is not None:
        kwargs["branch"] = branch
    if storage_options is not None:
        kwargs["storage_options"] = storage_options
    if max_concurrency is not None:
        kwargs["max_concurrency"] = max_concurrency
    if recursive is not None:
        kwargs["recursive"] = recursive
    if glob is not None:
        kwargs["glob"] = glob
    if eager_coords is not None:
        kwargs["eager_coords"] = eager_coords
    if drop_variables is not None:
        # Variable names in a store are strings; any other name matches none.
        kwargs["drop_variables"] = sorted(
            {name for name in drop_variables if isinstance(name, str)}
        )
    return kwargs


def _drop_variables_list(drop_variables: str | Iterable[str] | None) -> list[Any] | None:
    """xarray's ``drop_variables`` (a name, an iterable of names, or None) as a
    list, made once per open.

    The entrypoints use it twice, for the Rust walk and for xarray's
    ``decode_cf_variables`` (once per group), so a one-shot iterable such as
    a generator has to be read into a list first: read directly, the first
    use would leave nothing for the others. A name becomes a one-element
    list, as in ``decode_cf_variables``; None stays None.
    """
    if drop_variables is None:
        return None
    if isinstance(drop_variables, str):
        return [drop_variables]
    return list(drop_variables)


def _validate_group_filter(group: str | None, group_filter: str | None) -> None:
    """Validate the ``(group, group_filter)`` pair: they are not both set,
    and ``group_filter`` is non-empty when provided.

    Mirrors xarray PR #11302's ``_check_group_filter_mutex`` (kept under a
    clearer name since it also does the non-empty check): ``group`` selects
    an exact group path (re-rooting), while ``group_filter`` is a glob
    pattern matched against every group path. The two express different
    intents, so combining them is rejected rather than guessed.
    """
    if group is not None and group_filter is not None:
        raise ValueError(
            "group and group_filter are mutually exclusive: group selects an "
            "exact group path while group_filter is a glob pattern over all "
            "group paths."
        )
    if group_filter == "":
        raise ValueError("group_filter must be a non-empty glob pattern")


def _check_zarr_v3_only(zarr_format: int | None, consolidated: bool | None) -> None:
    """Reject xarray kwargs that would imply Zarr v2 mode.

    rustytree currently only supports Zarr v3 (which icechunk uses
    natively). The two kwargs xarray's stock ``engine="zarr"`` accepts
    that imply v2 mode are:

      - ``zarr_format=2``: explicit Zarr v2 store. Reject.
      - ``consolidated=True``: read a ``.zmetadata`` consolidated index.
        That index format is the v2 consolidated-metadata convention
        (and the way it's commonly used today). icechunk's snapshot
        plays the same role for icechunk repos, and v3 stores walk the
        hierarchy directly via ``zarr.json``, so we reject this kwarg
        and direct the user at ``engine="zarr"`` for v2 stores.

    ``zarr_format=3`` / ``None`` and ``consolidated=False`` / ``None``
    pass through silently — those are the v3 path. A store that holds
    Zarr v2 metadata is detected by the Rust walk and refused with the
    same ``NotImplementedError`` wording, naming the offending path.
    """
    # `zarr_format` is checked before `consolidated`: when both v2-implying
    # kwargs are passed together, the user sees the more specific
    # "Zarr v3 only" message first.
    if zarr_format is not None and zarr_format != 3:
        raise NotImplementedError(
            f"rustytree currently supports Zarr v3 only; got "
            f"zarr_format={zarr_format!r}. Use `engine='zarr'` for "
            f"Zarr v{zarr_format} stores."
        )
    if consolidated is True:
        raise NotImplementedError(
            "rustytree does not support consolidated metadata "
            "(`consolidated=True`); that's the Zarr v2 convention and "
            "rustytree currently supports Zarr v3 only. icechunk's "
            "snapshot plays the same role for icechunk repos. Use "
            "`engine='zarr'` if you need consolidated v2 metadata, or "
            "pass `consolidated=False` (or omit the kwarg) for Zarr v3."
        )


def _normalize_literal_group(group: str | None) -> str | None:
    """Normalise a literal group path to absolute, canonical form.

    ``group`` is always an exact path (globs travel through
    ``group_filter``), so there is no pattern to preserve here.

    Rules:
      - ``None`` → ``None`` (no group selection).
      - Empty string → ``"/"`` (treat as root, matching xarray's
        ``open_*`` convention).
      - Otherwise: prepend ``/`` if absent, then canonicalise via
        ``PurePosixPath`` to collapse ``//`` runs and strip trailing
        slashes. icechunk's path validator and our Rust walk both
        emit canonical paths; without normalisation, a user-supplied
        ``/foo//bar`` or ``/foo/`` would miss the lookup.
    """
    if group is None:
        return group
    if group == "":
        return ROOT
    if not group.startswith("/"):
        group = "/" + group
    return str(PurePosixPath(group))


def _to_rust_source(filename_or_obj: Any) -> Any:
    """Translate the user's `filename_or_obj` into the shape the Rust
    `open_datatree` expects.

    Accepts:
      - `icechunk.Session` -> serialise its inner `_session` (a PySession)
        to msgpack bytes via `as_bytes()`. On the Rust side, equal
        session bytes reuse a cached live session; on a miss, or when
        the cache is bypassed (`RUSTYTREE_NO_SESSION_CACHE`),
        `icechunk::session::Session::from_bytes` builds a new one. Both
        crates link the same `icechunk` version so the format
        matches. Snapshot of the session state at call time, which is
        exactly what a read-side metadata walk needs.
      - `icechunk.IcechunkStore` (what `session.store` returns) ->
        reach in through `store._store.session.as_bytes()`. This uses
        the documented-but-underscored attribute path; the parity tests
        catch any breakage when icechunk-python refactors.
      - `str` / `pathlib.Path` -> return `str(...)` unchanged. Treated
        as a URL or local path on the Rust side.

    The cross-extension `bytes` handoff exists because PyO3 type
    extraction can't reach across cdylib boundaries: rustytree's
    `_rustytree.so` and icechunk-python's `_icechunk_python.so` have
    independent `type_object` instances for `PySession` even though
    both link the same Rust crate. Bytes round-trip is the agreed
    workaround until icechunk exposes a stable C-API or PyCapsule.

    `bytes` input is passed through unchanged so callers that already
    serialised once (e.g. the ancestor-merge loop in `open_datatree`)
    can re-enter `open_dataset` without re-encoding the same session
    snapshot per ancestor.
    """
    if isinstance(filename_or_obj, bytes):
        return filename_or_obj

    # Deferred import: only pulls in icechunk at the boundary, not at
    # plugin discovery, so users who never use icechunk don't pay for
    # it. Optional dependency from rustytree's POV.
    try:
        import icechunk
    except ImportError:
        icechunk = None  # type: ignore[assignment]

    if icechunk is not None:
        # An icechunk Session has `._session` (a PySession with as_bytes).
        # `PySession.as_bytes()` already returns `bytes`, so no wrap.
        if isinstance(filename_or_obj, icechunk.Session):
            return filename_or_obj._session.as_bytes()
        # An IcechunkStore (i.e. `session.store`) wraps a PyStore
        # whose `.session` is the same PySession.
        if isinstance(filename_or_obj, icechunk.IcechunkStore):
            return filename_or_obj._store.session.as_bytes()

    # Anything else: assume str/Path-like.
    return str(filename_or_obj)


def _is_python_credentials_fetcher_error(exc: ValueError) -> bool:
    """True if `exc` is icechunk failing to deserialize a Python credentials
    fetcher whose typetag the Rust core doesn't register.

    The Rust core ships a shim (`src/py_credentials.rs`) that re-registers
    icechunk-python's `PythonCredentialsFetcher`, so this normally doesn't fire.
    It's a safety net for *version drift*: if a future icechunk-python renames or
    reshapes that fetcher, `Session::from_bytes` again raises
    ``unknown variant `...`, there are no variants`` and we want to explain the
    mismatch instead of leaking the raw msgpack error. Matched two ways so a
    rename still trips it.
    """
    msg = str(exc)
    return "PythonCredentialsFetcher" in msg or (
        "unknown variant" in msg and "there are no variants" in msg
    )


def _rust_open_or_explain(rust_open: Any, source: Any, **kwargs: Any) -> Any:
    """Call the Rust `open_datatree`, translating the credentials-fetcher
    deserialize failure into an actionable error.

    Only icechunk-via-bytes inputs can hit this; path/URL sources can't carry a
    Python credentials fetcher, so they re-raise unchanged.
    """
    try:
        return rust_open(source, **kwargs)
    except ValueError as exc:
        if isinstance(source, bytes) and _is_python_credentials_fetcher_error(exc):
            raise ValueError(
                "rustytree could not deserialize this icechunk session: it carries "
                "a credentials fetcher the Rust core does not recognize. This usually "
                "means the installed icechunk-python is newer than the icechunk "
                "version rustytree was built against and the credentials format "
                "drifted. Align icechunk / icechunk-python versions, or rebuild the "
                "session with anonymous or static credentials."
            ) from exc
        raise


def _filter_by_glob(tree: dict[str, Any], pattern: str) -> dict[str, Any]:
    """Filter ``{path: NodeData}`` by glob, mirroring xarray PR #11302.

    Uses ``PurePosixPath.match`` and auto-includes every ancestor of a
    matched path, so that each ancestor keeps its own data and attrs and the
    matched groups inherit its coordinates (a missing ancestor would become
    an empty node).
    """
    matched = {p for p in tree if PurePosixPath(p).match(pattern)}
    keep: set[str] = set(matched)
    for p in matched:
        for ancestor in PurePosixPath(p).parents:
            keep.add(str(ancestor))
    return {path: node for path, node in tree.items() if path in keep}


def _reroot(groups: dict[str, Dataset], root: str) -> dict[str, Dataset]:
    """Strip `root` from every absolute path, anchoring the result at "/"
    to match `xr.open_datatree(group=...)`'s subtree contract."""
    root = root.rstrip("/")
    prefix = root + "/"
    out: dict[str, Dataset] = {}
    for path, ds in groups.items():
        if path == root:
            out[ROOT] = ds
        elif path.startswith(prefix):
            out[ROOT + path[len(prefix) :]] = ds
    return out


def _datatree_from_groups(groups: dict[str, Dataset]) -> DataTree:
    """The DataTree of ``groups`` (absolute path -> Dataset), as
    ``datatree_from_dict_with_io_cleanup`` builds it, with one copy per node.

    `DataTree.from_dict` makes each node (a shallow copy of its Dataset) and
    then attaches a second shallow copy of that node. Here each node is made
    once and attached through the public ``children`` setter, one parent at a
    time from the root down, so every node is checked for alignment against
    its ancestors exactly once, as in `from_dict`, and the children keep the
    order of ``groups``. A path whose parent is missing (the walk never
    produces one) falls back to that function, which creates the missing
    nodes. So does any failure: with more than one misaligned group, which
    one an attach error names depends on the attach order, so the error is
    left to `from_dict` (and the helper closes every Dataset once).
    """
    if ROOT not in groups or any(
        str(PurePosixPath(path).parent) not in groups for path in groups if path != ROOT
    ):
        return datatree_from_dict_with_io_cleanup(groups)
    try:
        if "direct" in _fo.FLAGS:
            nodes = {}
            for path, ds in groups.items():
                node = DataTree()
                node._set_node_data(ds)
                nodes[path] = node
        else:
            nodes = {path: DataTree(dataset=ds) for path, ds in groups.items()}
        children: dict[str, dict[str, DataTree]] = {}
        for path in groups:
            if path != ROOT:
                parent = PurePosixPath(path)
                children.setdefault(str(parent.parent), {})[parent.name] = nodes[path]
        # Breadth first, so that a node is in the tree before its own children
        # are attached to it, and each attach checks one node.
        queue = [ROOT]
        for parent in queue:
            if parent in children:
                nodes[parent].children = children[parent]
                queue.extend(f"{parent.rstrip('/')}/{name}" for name in children[parent])
        built = True
    except Exception:
        built = False
    if not built:
        # Outside the `except`, so `from_dict`'s error is raised as it is, not
        # chained to this one. The Datasets are untouched (each node holds a
        # copy), and nothing has been closed yet.
        return datatree_from_dict_with_io_cleanup(groups)
    # A node holds a shallow copy of its Dataset, without the closer, so each
    # node gets its Dataset's closer, or None, exactly as
    # `datatree_from_dict_with_io_cleanup` does (private `Dataset._close`, read
    # there too; `ds.close` would keep the backend Dataset reachable).
    for path, ds in groups.items():
        nodes[path].set_close(ds._close)
    return nodes[ROOT]


class _IndexedBackendTree(DataTree):
    """STUDY PROTOTYPE: the root of a tree whose dimension coordinates all
    carry an index already. `xr.open_datatree` maps its default-index step
    over the backend tree, which rebuilds every node to add nothing; this root
    answers that one call with itself and is a plain `DataTree` from then on."""

    __slots__ = ()

    def map_over_datasets(self, func: Any, *args: Any, kwargs: Any = None) -> Any:
        self.__class__ = DataTree
        from xarray.backends import api as _api

        if func is getattr(_api, "_maybe_create_default_indexes", None) and not args and not kwargs:
            # The pass is not quite a no-op: it copies every node, and a copy
            # re-creates each indexed coordinate from its index. A LazyIndex
            # loaded during the build (the attach's alignment check compares a
            # child's index with its ancestor's, which reads both) then hands
            # back the real PandasIndex's plain IndexVariable. Do the same here.
            for node in self.subtree:
                own = node._node_coord_variables
                for name, index in node._node_indexes.items():
                    if isinstance(index, LazyIndex) and index.loaded and name in own:
                        own.update(index.create_variables({name: own[name]}))
            return self
        return DataTree.map_over_datasets(self, func, *args, kwargs=kwargs)


def _close_nothing() -> None:
    """The closer of every Dataset rustytree opens: there is nothing to close.

    A group's arrays are handles to Rust objects that free themselves when
    the last reference goes, and nothing else is opened per group. A plain
    module-level function, so that a Dataset or DataTree holding it pickles
    it by name instead of pickling the store and its array handles.
    """


_SIG_CACHE: dict[Any, Any] = {}
_NOFILL = object()


class _RustyDataStore(AbstractDataStore):
    """Adapt a Rust ``NodeData`` dict to xarray's ``AbstractDataStore`` so
    ``StoreBackendEntrypoint.open_dataset`` can build the per-group Dataset."""

    __slots__ = ("_node",)

    # xarray keeps `store.close` as each Dataset's closer (`set_close`), and
    # every DataTree node built from it, for as long as the tree lives. A
    # method bound to the store would keep the store's node dict, with its
    # array handles and pre-fetched values, reachable from a loaded tree and
    # put them into its pickle; on a local store the handles refuse to be
    # pickled. As a static method, `store.close` is `_close_nothing` itself.
    close = staticmethod(_close_nothing)

    def __init__(self, node: dict) -> None:
        self._node = node

    def get_variables(self) -> dict[str, Variable]:
        if _fo.FLAGS & {"getvars", "memo", "group"}:
            return self._get_variables_fast()
        return self._get_variables_orig()

    def _get_variables_fast(self) -> dict[str, Variable]:
        out: dict[str, Variable] = {}
        cache = _SIG_CACHE
        for var in self._node["vars"]:
            if "data" in var:
                return self._get_variables_orig()
            dims = tuple(var["dims"])
            handle = var["handle"]
            attrs = dict(var["attrs"])
            sig = var.get("sig")
            if sig is None:
                sig = (var["dtype"], dims, json.dumps(attrs, sort_keys=True), handle.codec_metadata)
            entry = cache.get(sig)
            if entry is None:
                dtype = np.dtype(handle.dtype)
                fv = attrs.get("_FillValue")
                fill = (
                    FillValueCoder.decode(fv, handle.dtype)
                    if isinstance(fv, (str, bytes))
                    else _NOFILL
                )
                entry = cache[sig] = (
                    dtype,
                    np.dtype(handle.read_dtype),
                    fill,
                    _codec_encoding(handle.codec_metadata),
                    sys.intern(str(len(cache))),
                )
            dtype, read_dtype, fill, codecs, sig_id = entry
            if fill is not _NOFILL:
                attrs["_FillValue"] = fill
            chunks = tuple(handle.chunks)
            encoding: dict[str, Any] = {
                "chunks": chunks,
                "preferred_chunks": dict(zip(dims, chunks)),
            }
            if dtype.kind == "T":
                encoding["dtype"] = dtype
            if codecs is not None:
                encoding.update(codecs)
            backend = RustyBackendArray.__new__(RustyBackendArray)
            backend._handle = handle
            backend.shape = tuple(var["shape"])
            backend.dtype = dtype
            backend._read_dtype = read_dtype
            backend._sig = sig_id
            out[var["name"]] = Variable(dims, _fo.lazy(backend), attrs, encoding, fastpath=True)
        return out

    def _get_variables_orig(self) -> dict[str, Variable]:
        out: dict[str, Variable] = {}
        for var in self._node["vars"]:
            dims = tuple(var["dims"])
            # Phase C may have pre-fetched the variable's full contents
            # (1-D self-named dim coords, numeric and vlen string, unless
            # `eager_coords` is false); other vars, CF time-likes and every
            # other vlen string included, stay lazy through
            # `RustyBackendArray`.
            handle = var["handle"]
            if "data" in var:
                # Eager path (Phase C): eager vars bypass `RustyBackendArray`
                # entirely, so the cast of a string read (an `object` array of
                # `str` from Rust) to its `StringDType` has to be applied here
                # explicitly instead.
                #
                # Wrapped in the adapter xarray puts around a bare numpy array
                # itself (CF decoding and the in-memory cache wrap one in it),
                # so the opened variable holds the same layers as before; but
                # xarray takes a wrapped array as it is, where for a bare one
                # it first asks whether it is a dask array, which imports
                # `dask.array` when dask is installed.
                data: Any = indexing.NumpyIndexingAdapter(
                    cast_to_read_dtype(var["data"], np.dtype(handle.read_dtype))
                )
            else:
                data = indexing.LazilyIndexedArray(RustyBackendArray(handle))
            chunks = tuple(handle.chunks)
            attrs = dict(var["attrs"])
            # Mirror xarray's zarr backend: decode a base64 str/bytes `_FillValue`
            # (raw zarr wire form, as icechunk/virtual stores emit) to a numeric
            # sentinel so CF masking sees one fill value, not a str `_FillValue`
            # beside a numeric `missing_value`. Numeric fills, and list/tuple wire
            # forms `FillValueCoder` can't decode (e.g. complex), pass through.
            fv = attrs.get("_FillValue")
            if isinstance(fv, (str, bytes)):
                attrs["_FillValue"] = FillValueCoder.decode(fv, handle.dtype)
            encoding: dict[str, Any] = {
                "chunks": chunks,
                "preferred_chunks": dict(zip(dims, chunks)),
            }
            dtype = np.dtype(handle.dtype)
            if dtype.kind == "T":
                # As `engine="zarr"` does: with `encoding["dtype"]` equal to the
                # variable's `StringDType`, xarray's `Numpy2StringDTypeCoder`
                # keeps it instead of converting it to `object`, so the open
                # needs no read of it (xarray's check for cftime dates samples
                # `object` variables only).
                encoding["dtype"] = dtype
            # The codec keys `engine="zarr"` reports (`compressors`, `filters`,
            # `serializer`, `shards`, `fill_value`; for a sharded array also
            # `chunks`, the inner chunk shape, while `preferred_chunks` keeps
            # the shard shape), so `to_zarr` writes the same codecs. Left out
            # where zarr-python cannot describe them.
            codecs = _codec_encoding(handle.codec_metadata)
            if codecs is not None:
                encoding.update(codecs)
            out[var["name"]] = Variable(dims=dims, data=data, attrs=attrs, encoding=encoding)
        return out

    def get_attrs(self) -> dict[str, Any]:
        return dict(self._node["attrs"])


def _node_to_dataset(
    node: dict,
    *,
    mask_and_scale: bool,
    decode_times: bool,
    concat_characters: bool,
    decode_coords: bool | str,
    drop_variables: str | Iterable[str] | None,
    use_cftime: bool | None,
    decode_timedelta: bool | None,
    lazy_indexes: bool = False,
) -> Dataset:
    """Convert a single ``NodeData`` dict into an ``xr.Dataset`` by
    delegating to xarray's ``StoreBackendEntrypoint`` over a
    ``_RustyDataStore`` shim — inherits CF decode, data/coord promotion,
    and ``encoding``/``set_close`` wiring instead of reimplementing them.

    With ``lazy_indexes`` every dimension coordinate gets a
    :class:`~rustytree._index.LazyIndex`, so xarray's default-index pass
    finds them already indexed and reads nothing. That path repeats the
    steps of ``StoreBackendEntrypoint.open_dataset`` instead of delegating,
    so that the indexes go in when the Dataset is built."""
    store = _RustyDataStore(node)
    decode_kwargs: dict[str, Any] = {
        "mask_and_scale": mask_and_scale,
        "decode_times": decode_times,
        "concat_characters": concat_characters,
        "decode_coords": decode_coords,
        "drop_variables": drop_variables,
        "use_cftime": use_cftime,
        "decode_timedelta": decode_timedelta,
    }
    if not lazy_indexes:
        with _metadata_only_datetime_dtype():
            return StoreBackendEntrypoint().open_dataset(store, **decode_kwargs)
    # The steps of `StoreBackendEntrypoint.open_dataset` (xarray 2026.9), except
    # that the coordinates get their `LazyIndex` objects when the Dataset is
    # built. Giving them afterwards (`attach_lazy_indexes`) costs a
    # `Dataset.assign_coords`, a copy and a merge of the whole Dataset, per
    # group. Keep these lines in step with that method:
    # `test_lazy_group_matches_the_store_entrypoint` compares the two.
    if "direct" in _fo.FLAGS:
        variables, attrs = store.get_variables(), store.get_attrs()
    else:
        variables, attrs = store.load()
    encoding = store.get_encoding()
    with _metadata_only_datetime_dtype():
        if "group" in _fo.FLAGS:
            variables, attrs, coord_names = _fo.decode_group(variables, attrs, decode_kwargs)
        elif "memo" in _fo.FLAGS:
            with _fo.patched_decode():
                variables, attrs, coord_names = decode_cf_variables(
                    variables, attrs, **decode_kwargs
                )
        else:
            variables, attrs, coord_names = decode_cf_variables(variables, attrs, **decode_kwargs)
    data_vars: dict[Any, Variable] = {}
    coord_vars: dict[Any, Variable] = {}
    for name, var in variables.items():
        if name in coord_names or var.dims == (name,):
            coord_vars[name] = var
        else:
            data_vars[name] = var
    if "direct" in _fo.FLAGS:
        indexes: dict[Any, Any] = {}
        for name, var in coord_vars.items():
            if var.dims == (name,):
                coord_vars[name] = _lazy_index_variable(var)
                indexes[name] = LazyIndex(coord_vars[name], name)
        all_vars = data_vars | coord_vars
        return Dataset._construct_direct(
            all_vars,
            set(coord_vars),
            calculate_dimensions(all_vars),
            attrs,
            indexes,
            encoding,
            store.close,
        )
    if "pub2" in _fo.FLAGS:
        # PROTOTYPE (round 2, public API only): every variable as a coordinate
        # (`Coordinates` with the lazy indexes given, so no default index is
        # built and nothing is merged or aligned), then the data variables
        # demoted with `reset_coords`. Same variable order as the merge of
        # `Dataset(data_vars, coords=...)`: data variables first.
        ds = (
            lazy_indexed_coordinates(data_vars | coord_vars)
            .to_dataset()
            .reset_coords(list(data_vars))
        )
        if attrs:
            ds.attrs = attrs
    else:
        ds = Dataset(data_vars, coords=lazy_indexed_coordinates(coord_vars), attrs=attrs)
    ds.set_close(store.close)
    ds.encoding = encoding
    return ds


class _WarmHandle:
    """PROTOTYPE: the attributes the open path reads from a
    `ZarrsArrayHandle`, for the warm-up tree. Never read from."""

    __slots__ = ("dtype", "read_dtype", "shape", "chunks", "codec_metadata")

    def __init__(self, dtype: str, shape: tuple[int, ...], codec_metadata: str) -> None:
        self.dtype = dtype
        self.read_dtype = dtype
        self.shape = shape
        self.chunks = shape
        self.codec_metadata = codec_metadata


#: A codec setup as `ZarrsArrayHandle.codec_metadata` spells it (bytes + zstd).
_WARM_CODECS = (
    '{"zarr_format":3,"node_type":"array","shape":[0],"data_type":"%s",'
    '"chunk_grid":{"name":"regular","configuration":{"chunk_shape":[1]}},'
    '"chunk_key_encoding":{"name":"default","configuration":{"separator":"/"}},'
    '"fill_value":%s,"codecs":[{"name":"bytes","configuration":{"endian":"little"}},'
    '{"name":"zstd","configuration":{"level":0,"checksum":false}}]}'
)
#: Signatures of the warm-up variables: start with a NUL, which no signature
#: built by the walk does (those start with the dtype), so the plan caches
#: never mix the two.
_WARM_SIG = "\0rustytree-warm-up\0"


def _warm_nodes() -> dict[str, dict]:
    def var(name: str, dims: tuple, dtype: str, shape: tuple, attrs: dict, fill: str) -> dict:
        return {
            "name": name,
            "dims": list(dims),
            "dtype": dtype,
            "shape": list(shape),
            "attrs": attrs,
            "sig": f"{_WARM_SIG}{name}",
            "handle": _WarmHandle(dtype, shape, _WARM_CODECS % (dtype, fill)),
        }

    def group(path: str) -> dict:
        return {
            "path": path,
            "attrs": {"title": "warm-up"},
            "vars": [
                var(
                    "t",
                    ("t",),
                    "int64",
                    (3,),
                    {"units": "seconds since 2000-01-01", "standard_name": "time"},
                    "0",
                ),
                var("r", ("r",), "float32", (4,), {"units": "m"}, "0.0"),
                var("lat", (), "float64", (), {"standard_name": "latitude"}, "0.0"),
                var(
                    "v",
                    ("t", "r"),
                    "int16",
                    (3, 4),
                    {
                        "_FillValue": -1,
                        "scale_factor": 0.5,
                        "add_offset": 1.0,
                        "coordinates": "lat",
                    },
                    "0",
                ),
            ],
        }

    return {"/": {"path": "/", "attrs": {}, "vars": []}, "/a": group("/a"), "/b": group("/b")}


def _warm_up(**options: Any) -> None:
    """PROTOTYPE (`RT_PROTO=warm`): run the Python side of an open once, on a
    small synthetic tree, while the walk's snapshot fetch is in flight, so a
    new process pays its first-use costs (imports inside xarray, pandas and
    zarr, codec registry, type caches) then instead of after the fetch. The
    result is discarded. The decode plans it records are keyed by signatures
    no real variable has; `_codec_encoding` and the time-dtype cache are pure
    functions of their keys. Any error is swallowed: the real open reports its
    own."""
    lazy_indexes = options.pop("lazy_indexes")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            groups = {
                path: _node_to_dataset(node, lazy_indexes=lazy_indexes, **options)
                for path, node in _warm_nodes().items()
            }
            tree = _datatree_from_groups(groups)
            for node in tree.subtree:
                node.dataset  # noqa: B018 (builds the node's view)
    except Exception:  # noqa: BLE001
        pass


class RustytreeBackendEntrypoint(BackendEntrypoint):
    """xarray backend that opens Zarr DataTrees via the rustytree Rust core."""

    description = "Open Zarr DataTrees concurrently using the rustytree Rust backend"
    url = "https://github.com/aladinor/rustytree"

    supports_groups = True

    # No `chunks=` kwarg: the rustytree path doesn't return dask arrays
    # from `open_*`; xarray adds dask wrappers itself if asked.
    open_dataset_parameters: tuple[str, ...] = (
        "filename_or_obj",
        "drop_variables",
        "group",
        "group_filter",
        "branch",
        "storage_options",
        "max_concurrency",
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "use_cftime",
        "decode_timedelta",
        # xarray's `engine="zarr"` accepts these; we accept them for
        # call-site compatibility but reject the v2-implying values
        # (see `_check_zarr_v3_only`).
        "zarr_format",
        "consolidated",
        # Opt-in: index each dimension coordinate with a `LazyIndex` that
        # reads the coordinate on first use instead of at open.
        "lazy_indexes",
    )

    def open_datatree(self, filename_or_obj: Any, **kwargs: Any) -> DataTree:
        # PROTOTYPE (`RT_PROTO=gc`): pause the cyclic garbage collector for
        # the open. The tree's objects are all allocated here and live on, so
        # the collector's passes over them find nothing; on a first open they
        # cost 25 to 35 ms. Restored in `finally`; left alone when the caller
        # already disabled it.
        _fo.mark("enter")
        paused = "gc" in _fo.FLAGS and gc.isenabled()
        if paused:
            gc.disable()
        try:
            return self._open_datatree_impl(filename_or_obj, **kwargs)
        finally:
            if paused:
                gc.enable()
            _fo.mark("return")

    def _open_datatree_impl(
        self,
        filename_or_obj: Any,
        *,
        drop_variables: str | Iterable[str] | None = None,
        group: str | None = None,
        group_filter: str | None = None,
        branch: str | None = None,
        storage_options: dict[str, Any] | None = None,
        max_concurrency: int | None = None,
        mask_and_scale: bool = True,
        decode_times: bool = True,
        concat_characters: bool = True,
        decode_coords: bool | str = True,
        use_cftime: bool | None = None,
        decode_timedelta: bool | None = None,
        zarr_format: int | None = None,
        consolidated: bool | None = None,
        include_ancestor_coords: bool = True,
        lazy_indexes: bool = False,
    ) -> DataTree:
        _check_zarr_v3_only(zarr_format, consolidated)
        _validate_group_filter(group, group_filter)
        drop_variables = _drop_variables_list(drop_variables)
        # Lazy-imported so plugin discovery (which only needs the entrypoint
        # class object) doesn't pay the cdylib load cost.
        from rustytree._rustytree import open_datatree as _rust_open

        # `_to_rust_source` returns `bytes` for icechunk Session/Store
        # inputs (cross-extension serialise round-trip) and `str` for
        # path/URL inputs. The Rust side dispatches on type.
        source = _to_rust_source(filename_or_obj)
        # `storage_options` is meaningful only for vanilla S3 URLs; for
        # icechunk-via-bytes the user already encoded credentials into
        # the session before serialising. Drop it on the bytes path so
        # we don't pretend to honour something we can't.
        if isinstance(source, bytes):
            storage_options_arg = None
        else:
            storage_options_arg = storage_options

        # `group_filter` (xarray PR #11302 semantics): a glob pattern
        # matched against every group path, distinct from `group`'s
        # exact-path re-rooting. The Rust walk accepts the pattern as a
        # conservative prefix predicate to prune subtrees that can't match.
        # Python's `_filter_by_glob` is the source of truth — it runs after
        # the walk and drops any over-walked nodes the Rust prune was
        # conservative about. `group` and `group_filter` are mutually
        # exclusive (see `_validate_group_filter`).
        group = _normalize_literal_group(group)

        rust_kwargs = _build_rust_kwargs(
            group=group,
            branch=branch,
            storage_options=storage_options_arg,
            max_concurrency=max_concurrency,
            glob=group_filter,
            eager_coords=False if lazy_indexes else None,
            drop_variables=drop_variables,
        )
        if "async" in _fo.FLAGS and isinstance(source, bytes):
            # PROTOTYPE (`RT_PROTO=async`): start the walk (and its snapshot
            # fetch) on the Rust runtime, do the Python work that needs no
            # metadata while it runs, then wait for it with the GIL released.
            from rustytree._rustytree import start_open_datatree

            rust_kwargs.pop("branch", None)
            pending = start_open_datatree(source, **rust_kwargs)
            _fo.mark("started")
            if "warm" in _fo.FLAGS:
                _warm_up(
                    mask_and_scale=mask_and_scale,
                    decode_times=decode_times,
                    concat_characters=concat_characters,
                    decode_coords=decode_coords,
                    drop_variables=drop_variables,
                    use_cftime=use_cftime,
                    decode_timedelta=decode_timedelta,
                    lazy_indexes=lazy_indexes,
                )
            _fo.mark("warmed")
            tree = _rust_open_or_explain(lambda _source, **_: pending.wait(), source)
            _fo.mark("waited")
        else:
            tree = _rust_open_or_explain(_rust_open, source, **rust_kwargs)

        if group_filter is not None:
            tree = _filter_by_glob(tree, group_filter)
        elif group and group != ROOT and group not in tree:
            # Missing-literal-path: silent-empty is misleading (matches
            # the user-visible behaviour of `open_dataset`, which already
            # raises). `group_filter` is exempt — an empty match is valid
            # for it per xarray PR #11302's semantics.
            raise KeyError(f"rustytree.open_datatree: group {group!r} not found in store")

        # `group_filter` results stay rooted at "/" — matched paths may
        # span ancestors with no common non-root prefix; only a literal
        # `group` subtree gets rerooted and the ancestor merge. (`group`
        # and `group_filter` are mutually exclusive, so a truthy `group`
        # already implies no filter — no need to re-test it here.)
        is_literal_subtree = bool(group) and group != ROOT
        merge_ancestors = include_ancestor_coords and is_literal_subtree
        groups: dict[str, Dataset] = {
            path: _node_to_dataset(
                node,
                mask_and_scale=mask_and_scale,
                decode_times=decode_times,
                concat_characters=concat_characters,
                decode_coords=decode_coords,
                drop_variables=drop_variables,
                use_cftime=use_cftime,
                decode_timedelta=decode_timedelta,
                # The subtree root that takes the ancestor merge gets its
                # lazy indexes after the merge (below).
                lazy_indexes=lazy_indexes and not (merge_ancestors and path == group),
            )
            for path, node in tree.items()
        }
        if is_literal_subtree:
            groups = _reroot(groups, group)
        # Promote ancestor groups onto the new root so a literal subtree
        # open matches `dt_full[group].to_dataset(inherit="all_coords")`.
        # `compat="override"`: new root wins over ancestors; closer
        # ancestors win over farther (`PurePosixPath.parents` is
        # closest-first).
        if merge_ancestors:
            # The merge runs on un-indexed Datasets, as on a default open,
            # so nothing is aligned and the subtree's own coordinates win.
            # Merging Datasets that already carried a `LazyIndex` would
            # outer-join a child's own copy of an ancestor's coordinate with
            # the ancestor's. The ancestors still skip the coordinate
            # pre-fetch (`lazy_coords`), and the merged root gets its lazy
            # indexes after the merge.
            # `source` is reused so each ancestor open skips the
            # icechunk session re-encode in `_to_rust_source`.
            ancestor_dses = [
                self._open_unindexed_dataset(
                    source,
                    group=str(ancestor),
                    group_filter=None,
                    drop_variables=drop_variables,
                    branch=branch,
                    storage_options=storage_options,
                    max_concurrency=max_concurrency,
                    mask_and_scale=mask_and_scale,
                    decode_times=decode_times,
                    concat_characters=concat_characters,
                    decode_coords=decode_coords,
                    use_cftime=use_cftime,
                    decode_timedelta=decode_timedelta,
                    zarr_format=zarr_format,
                    consolidated=consolidated,
                    lazy_coords=lazy_indexes,
                )
                for ancestor in PurePosixPath(group).parents
            ]
            groups[ROOT] = merge([groups[ROOT], *ancestor_dses], compat="override")
            if lazy_indexes:
                groups[ROOT] = attach_lazy_indexes(groups[ROOT])
        # Checked before the tree is built: building it removes from a child the
        # indexed coordinates it shares with an ancestor, and with the private
        # constructors a node shares its Dataset's dicts.
        all_indexed = (
            "skipidx" in _fo.FLAGS
            and lazy_indexes
            and all(
                name in ds._indexes
                for ds in groups.values()
                for name in ds._coord_names
                if ds._variables[name].dims == (name,)
            )
        )
        tree = _datatree_from_groups(groups)
        if all_indexed:
            tree.__class__ = _IndexedBackendTree
        return tree

    def open_dataset(
        self,
        filename_or_obj: Any,
        *,
        drop_variables: str | Iterable[str] | None = None,
        group: str | None = None,
        group_filter: str | None = None,
        branch: str | None = None,
        storage_options: dict[str, Any] | None = None,
        max_concurrency: int | None = None,
        mask_and_scale: bool = True,
        decode_times: bool = True,
        concat_characters: bool = True,
        decode_coords: bool | str = True,
        use_cftime: bool | None = None,
        decode_timedelta: bool | None = None,
        zarr_format: int | None = None,
        consolidated: bool | None = None,
        lazy_indexes: bool = False,
    ) -> Dataset:
        ds = self._open_unindexed_dataset(
            filename_or_obj,
            drop_variables=drop_variables,
            group=group,
            group_filter=group_filter,
            branch=branch,
            storage_options=storage_options,
            max_concurrency=max_concurrency,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
            zarr_format=zarr_format,
            consolidated=consolidated,
            lazy_coords=lazy_indexes,
        )
        return attach_lazy_indexes(ds) if lazy_indexes else ds

    def _open_unindexed_dataset(
        self,
        filename_or_obj: Any,
        *,
        drop_variables: str | Iterable[str] | None,
        group: str | None,
        group_filter: str | None,
        branch: str | None,
        storage_options: dict[str, Any] | None,
        max_concurrency: int | None,
        mask_and_scale: bool,
        decode_times: bool,
        concat_characters: bool,
        decode_coords: bool | str,
        use_cftime: bool | None,
        decode_timedelta: bool | None,
        zarr_format: int | None,
        consolidated: bool | None,
        lazy_coords: bool,
    ) -> Dataset:
        """`open_dataset` without the lazy indexes.

        ``lazy_coords`` skips the Rust coordinate pre-fetch (``eager_coords``)
        but attaches no `LazyIndex`, so `open_datatree` can merge an
        ancestor's Dataset un-indexed, as on a default open, and attach the
        indexes after the merge."""
        _check_zarr_v3_only(zarr_format, consolidated)
        _validate_group_filter(group, group_filter)
        drop_variables = _drop_variables_list(drop_variables)
        # `open_dataset` returns one Dataset, so for literal-path opens
        # (`group=None`/`"/"` or any exact path) we ask the Rust walk to
        # skip recursion past `group` — the descendants would be discarded
        # anyway. On `s3://nexrad-arco/KLOT` that drops a full-tree open
        # (107 nodes when measured) to a single-group open. A non-empty
        # `group_filter` (a glob) is rejected just below — a multi-match pattern has no
        # defined target for a single Dataset (`_validate_group_filter`
        # above already rejected the empty and both-set cases). Use
        # `open_datatree(group_filter="*/sweep_0")` instead. `group` is an
        # exact path — a value containing glob
        # metacharacters is looked up literally (matching xarray's
        # char-class-escape semantics), so it is not special-cased.
        from rustytree._rustytree import open_datatree as _rust_open

        if group_filter is not None:
            raise NotImplementedError(
                f"rustytree.open_dataset: group_filter ({group_filter!r}) is "
                "not supported because `open_dataset` returns a single "
                "Dataset, so a multi-match glob has no defined target. Use "
                "`xr.open_datatree(group_filter=...)` instead."
            )
        group = _normalize_literal_group(group)

        source = _to_rust_source(filename_or_obj)
        storage_options_arg = None if isinstance(source, bytes) else storage_options

        tree = _rust_open_or_explain(
            _rust_open,
            source,
            **_build_rust_kwargs(
                group=group,
                branch=branch,
                storage_options=storage_options_arg,
                max_concurrency=max_concurrency,
                recursive=False,
                eager_coords=False if lazy_coords else None,
                drop_variables=drop_variables,
            ),
        )

        # With `recursive=False` the Rust dict has exactly one entry,
        # keyed by the absolute path of the requested group.
        target_path = group if (group and group != ROOT) else ROOT
        if target_path not in tree:
            raise KeyError(f"rustytree.open_dataset: group {target_path!r} not found in store")
        return _node_to_dataset(
            tree[target_path],
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )

    @classmethod
    def guess_can_open(cls, filename_or_obj: Any) -> bool:
        # rustytree only kicks in when the user explicitly passes
        # `engine="rustytree"` — auto-detection would steal paths the
        # user expected to land on `engine="zarr"`.
        return False
