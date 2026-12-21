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
     variable map (in a tree open, once per group layout: the other groups
     of a layout are rebuilt from a record of it, see `_decode_plan`) so `mask_and_scale` / `decode_times` / `decode_coords`
     behave the same as `engine="zarr"`. Default time decoding infers
     each CF time variable's dtype from its metadata
     (`CFDatetimeCoder(infer_dtype="metadata")`, see `_time_decoding`).
  4. Splitting decoded variables into data_vars and coord_vars (mirroring
     ``StoreBackendEntrypoint.open_dataset``: a variable is a coord if
     CF flagged it, OR if its name matches its only dim).
  5. Assembling a ``dict[str, xr.Dataset]`` and building the tree from it
     (``_datatree_from_groups``).
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from collections.abc import Collection, Hashable, Iterable, Mapping
from pathlib import PurePosixPath
from typing import Any, NamedTuple

import numpy as np
import xarray
from xarray.backends.common import (
    AbstractDataStore,
    BackendEntrypoint,
    datatree_from_dict_with_io_cleanup,
)
from xarray.backends.store import StoreBackendEntrypoint
from xarray.backends.zarr import FillValueCoder
from xarray.coders import CFDatetimeCoder, CFTimedeltaCoder
from xarray.conventions import decode_cf_variables
from xarray.core import indexing
from xarray import Coordinates, merge
from xarray.core.dataset import Dataset
from xarray.core.datatree import DataTree
from xarray.core.variable import Variable

from rustytree._array import RustyBackendArray, cast_to_read_dtype
from rustytree._decode_plan import OpenPlans, record, replay
from rustytree._index import (
    attach_lazy_indexes,
    lazy_indexed_coordinates,
    unindexed_coordinate,
)

ROOT = "/"

logger = logging.getLogger(__name__)

#: The ``decode_times``, ``use_cftime`` and ``decode_timedelta`` that
#: xarray's ``decode_cf_variables`` takes: a value, or a value per variable.
_DecodeTimes = bool | CFDatetimeCoder | Mapping[str, bool | CFDatetimeCoder]
_UseCftime = bool | Mapping[str, bool] | None
_DecodeTimedelta = bool | CFTimedeltaCoder | Mapping[str, bool | CFTimedeltaCoder] | None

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

    A chunk grid that is not ``regular`` (a ``rectilinear`` one) is replaced
    by `_placeholder_grid` first, so that the keys depend neither on the grid
    nor on the caller's zarr config (zarr-python parses a ``rectilinear``
    grid only under ``zarr.config.set({"array.rectilinear_chunks": True})``
    and has no ``shards`` for one, #204). ``shards`` is then the
    placeholder's; `_RustyDataStore.get_variables` replaces it.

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
        if document["chunk_grid"]["name"] != "regular":
            document = _placeholder_grid(document)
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


def _placeholder_grid(document: dict[str, Any]) -> dict[str, Any]:
    """``document`` with a zero shape and a ``regular`` chunk grid that every
    codec accepts, in place of its own: the inner chunk shape of its sharding
    codec if it has one (a shard of that shape holds one inner chunk), else 1
    along every dimension, as `codec_metadata_json` in the Rust core does
    for a ``regular`` grid."""
    ndim = len(document["shape"])
    chunk_shape = next(
        (
            codec["configuration"]["chunk_shape"]
            for codec in document["codecs"]
            if codec["name"] == "sharding_indexed"
        ),
        [1] * ndim,
    )
    return {
        **document,
        "shape": [0] * ndim,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape}},
    }


def _compact_chunk_sizes(
    sizes: Iterable[Iterable[int]],
) -> tuple[int | tuple[int, ...], ...]:
    """The chunk sizes along each dimension as ``engine="zarr"`` reports
    them: one ``int`` where they describe a regular grid (all equal but a
    last one no larger, ``(4, 4, 2)`` is ``4``), else a tuple of the sizes,
    and ``(0,)`` for a dimension of length 0. Mirrors xarray's
    ``_compact_chunk_sizes`` (``xarray/backends/zarr.py``), a private
    function, so it is not imported."""
    compacted: list[int | tuple[int, ...]] = []
    for dim_sizes in map(tuple, sizes):
        if not dim_sizes:
            compacted.append((0,))
        elif len(set(dim_sizes[:-1])) <= 1 and dim_sizes[-1] <= dim_sizes[0]:
            compacted.append(dim_sizes[0])
        else:
            compacted.append(dim_sizes)
    return tuple(compacted)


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


#: xarray's warning for the deprecated ``use_cftime`` keyword, word for word
#: (`xarray.conventions.decode_cf_variable`). `test_time_decoding.py` checks
#: it against the warning `engine="zarr"` issues.
_USE_CFTIME_KEYWORD_WARNING = (
    "Usage of 'use_cftime' as a kwarg is deprecated. "
    "Please pass a 'CFDatetimeCoder' instance initialized "
    "with 'use_cftime' to the 'decode_times' kwarg instead.\n"
    "Example usage:\n"
    "    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)\n"
    "    ds = xr.open_dataset(decode_times=time_coder)\n"
)

#: The frames `_warn_use_cftime_keyword` skips, so that its warning names the
#: caller's line: xarray's (`xr.open_*`) and rustytree's own.
_WARNING_SKIP_PREFIXES = (
    os.path.dirname(xarray.__file__) + os.sep,
    os.path.dirname(__file__) + os.sep,
)


def _is_default_decoding(decode_times: Any) -> bool:
    """Whether one variable's ``decode_times`` asks for default time decoding:
    true, but not a ``CFDatetimeCoder``."""
    return bool(decode_times) and not isinstance(decode_times, CFDatetimeCoder)


def _warn_use_cftime_keyword(decode_times: Any, use_cftime: Any) -> None:
    """Issue xarray's ``FutureWarning`` for the deprecated ``use_cftime``
    keyword once, if default time decoding takes it.

    xarray issues it for every variable it decodes with default time decoding
    and a ``use_cftime`` other than None. rustytree resolves the keyword into
    the coder it passes (`_resolve_time_options`), so xarray does not see it;
    this is called once per ``open_dataset`` and ``open_datatree`` instead.
    It is decided from the options, not from the variables the store holds:
    a ``decode_times`` mapping gives default decoding to the variables it does
    not name. The warning names the caller's line, as xarray's does.
    """
    if isinstance(use_cftime, Mapping):
        uses = any(
            value is not None and _is_default_decoding(_per_variable(decode_times, name, True))
            for name, value in use_cftime.items()
        )
    else:
        uses = use_cftime is not None and (
            isinstance(decode_times, Mapping) or _is_default_decoding(decode_times)
        )
    if uses:
        warnings.warn(
            _USE_CFTIME_KEYWORD_WARNING,
            FutureWarning,
            skip_file_prefixes=_WARNING_SKIP_PREFIXES,
        )


class _FalsyDict(dict):
    """A dict that is false: a ``decode_times`` mapping resolved from an empty
    one. xarray adds time ``units`` to bounds variables
    (``_update_bounds_attributes``) only for a true ``decode_times``, and
    reads a mapping's entries with ``.get``."""

    def __bool__(self) -> bool:
        return False


def _resolve_time_options(
    decode_times: Any, use_cftime: Any, decode_timedelta: Any
) -> tuple[Any, Any, Any]:
    """One variable's ``(decode_times, use_cftime, decode_timedelta)`` with
    default time decoding made to infer the time dtype from metadata.

    Default time decoding is a ``decode_times`` that is true but not a
    ``CFDatetimeCoder``, for which xarray decodes with
    ``CFDatetimeCoder(use_cftime=use_cftime)`` (``infer_dtype="data"``: the
    first and last values are read). It becomes
    ``CFDatetimeCoder(use_cftime=use_cftime, infer_dtype="metadata")``, with
    ``use_cftime`` then None (xarray refuses it next to a coder; the keyword's
    warning is `_warn_use_cftime_keyword`'s). A ``decode_timedelta``
    of None becomes ``CFTimedeltaCoder()``, the coder xarray makes for it next
    to ``decode_times=True``; next to a ``CFDatetimeCoder`` xarray would make
    ``CFTimedeltaCoder(time_unit="ns")`` instead, which changes timedeltas
    stored with a ``dtype`` attribute such as ``"timedelta64[s]"``.

    Anything else is returned as it is: a false ``decode_times`` (no time
    decoding), and a ``CFDatetimeCoder`` the caller made, whose
    ``infer_dtype`` (``"data"`` unless set) is the caller's choice.
    """
    if not _is_default_decoding(decode_times):
        return decode_times, use_cftime, decode_timedelta
    coder = CFDatetimeCoder(use_cftime=use_cftime, infer_dtype="metadata")
    if decode_timedelta is None:
        decode_timedelta = CFTimedeltaCoder()
    return coder, None, decode_timedelta


def _per_variable(option: Any, name: Hashable, default: Any) -> Any:
    """``option``'s value for the variable ``name``, as xarray reads a
    decoding option that may be a per-variable mapping."""
    return option.get(name, default) if isinstance(option, Mapping) else option


def _time_decoding(decode_kwargs: dict[str, Any], names: Iterable[Hashable]) -> dict[str, Any]:
    """``decode_kwargs`` (the keywords of ``decode_cf_variables``) with
    default time decoding made to infer the time dtype from metadata.

    Each variable's options are resolved by `_resolve_time_options`. When
    ``decode_times``, ``use_cftime`` and ``decode_timedelta`` are plain
    values the result is the same for every variable; when one of them is a
    per-variable mapping, the three are returned as mappings over ``names``
    (the group's variables), each variable's entry resolved from its own
    values, with xarray's defaults for a variable a mapping does not name.
    A false ``decode_times`` other than a mapping (no time decoding) is left
    as it is. An empty mapping gives every variable default time decoding in
    xarray, so it is resolved per variable like any other mapping, and the
    result stays false (`_FalsyDict`): xarray then still adds no time
    ``units`` to bounds variables (``_update_bounds_attributes``), as for the
    empty mapping itself.
    """
    decode_times = decode_kwargs["decode_times"]
    use_cftime = decode_kwargs["use_cftime"]
    decode_timedelta = decode_kwargs["decode_timedelta"]
    if not decode_times and not isinstance(decode_times, Mapping):
        return decode_kwargs
    if not any(isinstance(o, Mapping) for o in (decode_times, use_cftime, decode_timedelta)):
        resolved = _resolve_time_options(decode_times, use_cftime, decode_timedelta)
        decode_times, use_cftime, decode_timedelta = resolved
    else:
        per_name = {
            name: _resolve_time_options(
                _per_variable(decode_times, name, True),
                _per_variable(use_cftime, name, None),
                _per_variable(decode_timedelta, name, None),
            )
            for name in names
        }
        decode_times = (dict if decode_times else _FalsyDict)(
            (name, options[0]) for name, options in per_name.items()
        )
        use_cftime = {name: options[1] for name, options in per_name.items()}
        decode_timedelta = {name: options[2] for name, options in per_name.items()}
    return {
        **decode_kwargs,
        "decode_times": decode_times,
        "use_cftime": use_cftime,
        "decode_timedelta": decode_timedelta,
    }


#: Decoding option values the plans accept as they are.
_PLAIN_OPTIONS = (str, bool, type(None))


def _is_plannable_option(value: Any) -> bool:
    """Whether ``value``, one decoding option as `_time_decoding` passes it
    to ``decode_cf_variables``, is of a type the plans recognise.

    Recognised are a plain value (str, bool, None); a ``CFDatetimeCoder``
    whose ``use_cftime``, ``time_unit`` and ``infer_dtype`` are plain values,
    and a ``CFTimedeltaCoder`` whose ``time_unit``, ``decode_via_units`` and
    ``decode_via_dtype`` are (the exact types: a subclass may decode in its
    own way); a per-variable mapping (exactly a `dict`, or the `_FalsyDict`
    `_time_decoding` resolves an empty one to) with str names and recognised
    values; and a list (``drop_variables``) of plain values.
    """
    if isinstance(value, _PLAIN_OPTIONS):
        return True
    kind = type(value)
    if kind is CFDatetimeCoder:
        fields: tuple[Any, ...] = (value.use_cftime, value.time_unit, value.infer_dtype)
    elif kind is CFTimedeltaCoder:
        fields = (value.time_unit, value.decode_via_units, value.decode_via_dtype)
    elif kind is dict or kind is _FalsyDict:
        return all(
            isinstance(name, str) and _is_plannable_option(item) for name, item in value.items()
        )
    elif kind is list:
        fields = tuple(value)
    else:
        return False
    return all(isinstance(field, _PLAIN_OPTIONS) for field in fields)


def _is_plain_mapping_or_not_mapping(option: Any) -> bool:
    """Whether a time decoding option as the caller passed it is not a
    per-variable mapping, or is exactly a `dict`.

    `_time_decoding` rebuilds any Mapping into a `dict`, so
    `_is_plannable_option` never sees the caller's object. A Mapping of
    another type may answer differently each time it is asked for a name;
    with one, every group of the open is decoded by xarray.
    """
    return not isinstance(option, Mapping) or type(option) is dict


def _plannable_options(decode_kwargs: Mapping[str, Any]) -> bool:
    """Whether every decoding option of an open (``decode_kwargs``, as
    `_time_decoding` resolved them for a group's variables) is of a type the
    plans recognise (`_is_plannable_option`). When one is not, every group
    of the open is decoded by xarray.

    The options are not part of a plan's key: every group of one open is
    decoded with the same options, a per-variable mapping resolves by
    variable name, and the names are part of the layout, so two groups of
    one layout in one open are always given equal options for each of their
    variables; plans are never shared between opens.
    """
    return all(_is_plannable_option(value) for value in decode_kwargs.values())


def _build_rust_kwargs(
    *,
    group: str | None,
    branch: str | None,
    storage_options: dict[str, Any] | None,
    max_concurrency: int | None,
    recursive: bool | None = None,
    consolidated: bool | None = None,
    glob: str | None = None,
    eager_coords: bool | None = None,
    drop_variables: list[Any] | None = None,
    root: Any = None,
) -> dict[str, Any]:
    """Forward only the kwargs the user actually set, so the Rust side
    sees its own defaults (e.g. `max_concurrency=32`, `recursive=true`)
    rather than a sea of `None`s.

    ``eager_coords`` is internal: the entrypoints set it to False only for
    ``lazy_indexes=True`` and leave it None (not forwarded) otherwise.

    ``drop_variables`` is the list `_drop_variables_list` makes of xarray's
    ``drop_variables``: names the Rust walk never pre-fetches (xarray drops
    them from every group, so their values would be fetched for nothing).

    ``consolidated`` is forwarded only as ``False`` (xarray's opt-out of
    consolidated metadata); ``None`` is the Rust default, which uses it as
    zarr-python does, and ``True`` was refused before (`_check_zarr_v3_only`).

    ``root`` is the private ``_RootRead`` of one `open_datatree` call, which
    its Rust walks share so that the store's root ``zarr.json`` is read
    once in the call, and every walk takes its nodes from the same
    consolidated metadata (#199)."""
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
    if consolidated is False:
        kwargs["consolidated"] = False
    if glob is not None:
        kwargs["glob"] = glob
    if eager_coords is not None:
        kwargs["eager_coords"] = eager_coords
    if drop_variables is not None:
        # Variable names in a store are strings; any other name matches none.
        kwargs["drop_variables"] = sorted(
            {name for name in drop_variables if isinstance(name, str)}
        )
    if root is not None:
        kwargs["_root"] = root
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
    """Reject the values of xarray's ``zarr_format`` and ``consolidated``
    that rustytree does not accept.

    - ``zarr_format``: ``None`` and ``3`` pass; any other value (``2``, a
      Zarr v2 store) is refused: rustytree reads Zarr v3 only. A store that
      holds Zarr v2 metadata is detected by the Rust walk and refused with
      the same ``NotImplementedError`` wording, naming the offending path.
    - ``consolidated``: ``None`` (the kwarg omitted) uses a plain Zarr v3
      store's consolidated metadata, inline in its ``zarr.json``, as
      zarr-python uses it (#199); ``False`` opts out and reads the store,
      as with ``engine="zarr"``. ``True``, which ``engine="zarr"`` takes to
      require consolidated metadata, is not accepted: whether to accept it
      is an open decision (#199), and omitting the kwarg already uses the
      metadata when the store has some.
    """
    # `zarr_format` is checked before `consolidated`: when both kwargs are
    # refused together, the user sees the "Zarr v3 only" message first.
    if zarr_format is not None and zarr_format != 3:
        raise NotImplementedError(
            f"rustytree currently supports Zarr v3 only; got "
            f"zarr_format={zarr_format!r}. Use `engine='zarr'` for "
            f"Zarr v{zarr_format} stores."
        )
    if consolidated is True:
        raise NotImplementedError(
            "rustytree does not accept `consolidated=True`. Omit the kwarg to "
            "use a Zarr v3 store's consolidated metadata (the default, as "
            "zarr-python uses it), or pass `consolidated=False` to read the "
            "store instead."
        )


def _normalize_literal_group(group: str | None, *, datatree: bool) -> str | None:
    """Normalise a literal ``group=`` to the absolute path ``engine="zarr"``
    opens, or raise ``ValueError`` where it raises.

    The rule is zarr-python's ``normalize_path`` (``zarr/storage/_utils.py``):
    a backslash is a separator, empty segments are dropped, and a ``.`` or
    ``..`` segment is an error. ``datatree=True`` first joins the group onto
    ``/`` as xarray's ``open_datatree`` does, which drops a ``.`` segment
    written with slashes. ``None`` (no group selection) stays ``None``.
    """
    if group is None:
        return None
    # `PurePosixPath` stands in for xarray's `NodePath`, its subclass: they
    # differ only on a leading `//`, an empty segment dropped below anyway.
    path = str(PurePosixPath(ROOT) / group) if datatree else group
    segments = [segment for segment in path.replace("\\", "/").split("/") if segment]
    if {".", ".."} & set(segments):
        raise ValueError(
            f"group {group!r} is invalid because it contains '.' or '..' "
            "segments (as with engine='zarr')"
        )
    return ROOT + "/".join(segments)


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


def _rust_source_and_options(
    filename_or_obj: Any, storage_options: dict[str, Any] | None
) -> tuple[Any, dict[str, Any] | None]:
    """The source the Rust walk takes (`_to_rust_source`) and the
    ``storage_options`` it is given with it.

    ``storage_options`` is meaningful only for vanilla S3 URLs; for an
    icechunk source (bytes) the user already encoded credentials into the
    session before serialising, so it is dropped rather than pretending to
    honour it."""
    source = _to_rust_source(filename_or_obj)
    return source, None if isinstance(source, bytes) else storage_options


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


def _in_subtree(path: str, root: str) -> bool:
    """Whether the absolute ``path`` is ``root`` or under it, by whole path
    segments (``/ab`` is not under ``/a``)."""
    root = root.rstrip("/")
    return path == root or path.startswith(root + "/")


def _reroot(groups: dict[str, Dataset], root: str) -> dict[str, Dataset]:
    """Strip `root` from every absolute path, anchoring the result at "/"
    to match `xr.open_datatree(group=...)`'s subtree contract; a path outside
    `root` is dropped."""
    root = root.rstrip("/")
    return {
        ROOT + path[len(root) + 1 :]: ds for path, ds in groups.items() if _in_subtree(path, root)
    }


def _merge_ancestors(root: Dataset, ancestors: Iterable[Dataset]) -> Dataset:
    """``root`` with the variables of ``ancestors`` (closest first), data
    variables and coordinates, merged in.

    A name is taken from the nearest Dataset that holds it, ``root`` first,
    with its status there, even when that variable is left out: an ancestor
    variable that does not `_fits` beside the variables kept so far (``root``'s
    own, then closer ancestors') is left out (#181, #182), and a farther
    ancestor's variable of the same name does not take its place. So
    ``root``'s own variables stay those of ``engine="zarr"``'s ``group=`` open.
    The result has ``root``'s attrs and no closer.
    """
    seen = set(root.variables)
    sizes = dict(root.sizes)
    blocking = _blocking(root)
    kept = [root]
    for ds in ancestors:
        # Checked against the variables kept before this ancestor: its own
        # variables already fit together.
        drop = [
            name
            for name, var in ds.variables.items()
            if name in seen or not _fits(name, var, name in ds.coords, blocking, sizes)
        ]
        seen.update(ds.variables)
        ds = ds.drop_vars(drop)
        blocking |= _blocking(ds)
        sizes.update(ds.sizes)
        kept.append(ds)
    # No name is in two of `kept`, so nothing is overridden and no status is
    # ambiguous; `compat="override"` only skips the comparison.
    return merge(kept, compat="override")


def _fits(
    name: Hashable,
    var: Variable,
    is_coord: bool,
    blocking: Collection[Hashable],
    sizes: Mapping[Hashable, int],
) -> bool:
    """Whether ``var``, named ``name`` (a coordinate if ``is_coord``), can join
    the variables kept so far (whose dimension sizes are ``sizes``, and of
    which ``blocking`` `_clashes` with a dimension of its name) without an
    error and without a variable changing status. It cannot when:

    - one of its dimensions has another size there;
    - ``name`` is a dimension there and ``var`` `_clashes` with it;
    - one of its dimensions is in ``blocking``.

    These mirror xarray's own rules: `calculate_dimensions` rejects a scalar
    ``t`` beside a variable on ``t`` and a dimension of two sizes, and
    `merge_core` (``xarray.structure.merge``) makes every variable named like
    a dimension a coordinate. A data variable ``t`` on other dimensions beside
    one is therefore ambiguous to `merge` (a ``UserWarning``, the status taken
    from the first Dataset) and becomes a coordinate when xarray next rebuilds
    the Dataset (``assign_coords``, the default-index pass), which a default
    open with ``create_default_indexes=False`` does not do. A non-index
    coordinate ``t`` is a coordinate either way.
    """
    if name in sizes and _clashes(name, var, is_coord):
        return False
    return all(
        sizes.get(dim, size) == size and dim not in blocking for dim, size in var.sizes.items()
    )


def _blocking(ds: Dataset) -> set[Hashable]:
    """The variables of ``ds`` that `_clashes` with a dimension of their name."""
    return {name for name, var in ds.variables.items() if _clashes(name, var, name in ds.coords)}


def _clashes(name: Hashable, var: Variable, is_coord: bool) -> bool:
    """Whether ``var``, named ``name``, cannot sit beside a dimension ``name``:
    it is not on that dimension alone and is a scalar or a data variable."""
    return var.dims != (name,) and (not var.dims or not is_coord)


def _unindex_shadowed_coordinates(groups: dict[str, Dataset]) -> dict[str, Dataset]:
    """``groups`` with the index of each ancestor coordinate that would hide
    a descendant's own variable of the same name dropped.

    A node's dataset view puts the coordinates it inherits over its own
    variables of the same name, and xarray's default-index pass
    (``map_over_datasets``) rebuilds each node from that view: a descendant
    variable named like an indexed ancestor coordinate, on other dimensions,
    would be lost (#152). On a default open no ancestor is indexed before the
    pass, so nothing is hidden. With lazy indexes, only such a coordinate is
    put back as a default open holds it, its unread backend variable without
    an index (`unindexed_coordinate`), and the pass indexes it (a read);
    every other coordinate keeps its unread `LazyIndex`.
    """
    indexed = {path: tuple(ds.xindexes) for path, ds in groups.items()}
    shadowed: dict[str, set[Hashable]] = {}
    for path, ds in groups.items():
        own = ds.variables
        ancestor = path
        # The ancestors by string, not `PurePosixPath.parents`, which costs
        # four times the rest of this function on a 200-group tree.
        while ancestor != ROOT:
            ancestor = ancestor.rpartition("/")[0] or ROOT
            for name in indexed.get(ancestor, ()):
                if name in own and own[name].dims != (name,):
                    shadowed.setdefault(ancestor, set()).add(name)
    if not shadowed:
        return groups
    out = dict(groups)
    for ancestor, names in shadowed.items():
        ds = groups[ancestor]
        # `Coordinates` with no indexes: `assign_coords` would otherwise index
        # (and read) a dimension coordinate.
        unindexed = Coordinates(
            {name: unindexed_coordinate(ds.variables[name]) for name in names}, indexes={}
        )
        out[ancestor] = ds.drop_indexes(list(names)).assign_coords(unindexed)
        out[ancestor].set_close(ds._close)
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


def _close_nothing() -> None:
    """The closer of every Dataset rustytree opens: there is nothing to close.

    A group's arrays are handles to Rust objects that free themselves when
    the last reference goes, and nothing else is opened per group. A plain
    module-level function, so that a Dataset or DataTree holding it pickles
    it by name instead of pickling the store and its array handles.
    """


#: `_VarSetup.fill` of a variable whose `_FillValue` is left as it is.
_NO_FILL = object()


class _VarSetup(NamedTuple):
    """What a variable's setup takes from its array's metadata, apart from the
    shape and chunks: the same for every array with the same signature (see
    `walk::var_signature` in the Rust core), so a tree open makes it once per
    signature (`_RustyDataStore.get_variables`)."""

    #: The dtype the variable declares.
    dtype: np.dtype
    #: The dtype a read materialises (`RustyBackendArray`).
    read_dtype: np.dtype
    #: The decoded `_FillValue`, or `_NO_FILL`.
    fill: Any
    #: The codec keys of ``encoding`` (`_codec_encoding`), or None.
    codecs: dict[str, Any] | None

    @classmethod
    def of(cls, handle: Any, attrs: dict[str, Any]) -> _VarSetup:
        """The setup of the array behind ``handle``, whose attributes are
        ``attrs``."""
        # Mirror xarray's zarr backend: decode a base64 str/bytes `_FillValue`
        # (raw zarr wire form, as icechunk/virtual stores emit) to a numeric
        # sentinel so CF masking sees one fill value, not a str `_FillValue`
        # beside a numeric `missing_value`. Numeric fills, and list/tuple wire
        # forms `FillValueCoder` can't decode (e.g. complex), pass through.
        fv = attrs.get("_FillValue")
        fill = FillValueCoder.decode(fv, handle.dtype) if isinstance(fv, (str, bytes)) else _NO_FILL
        # The codec keys `engine="zarr"` reports (`compressors`, `filters`,
        # `serializer`, `shards`, `fill_value`; for a sharded array also
        # `chunks`, the inner chunk shape, while `preferred_chunks` keeps
        # the shard shape), so `to_zarr` writes the same codecs. Left out
        # where zarr-python cannot describe them.
        return cls(
            np.dtype(handle.dtype),
            np.dtype(handle.read_dtype),
            fill,
            _codec_encoding(handle.codec_metadata),
        )


class _RustyDataStore(AbstractDataStore):
    """Adapt a Rust ``NodeData`` dict to xarray's ``AbstractDataStore`` so
    ``StoreBackendEntrypoint.open_dataset`` can build the per-group Dataset."""

    __slots__ = ("_node", "_plans", "layout")

    # xarray keeps `store.close` as each Dataset's closer (`set_close`), and
    # every DataTree node built from it, for as long as the tree lives. A
    # method bound to the store would keep the store's node dict, with its
    # array handles and pre-fetched values, reachable from a loaded tree and
    # put them into its pickle; on a local store the handles refuse to be
    # pickled. As a static method, `store.close` is `_close_nothing` itself.
    close = staticmethod(_close_nothing)

    def __init__(self, node: dict, plans: OpenPlans | None = None) -> None:
        self._node = node
        self._plans = plans
        #: Set by `get_variables` when ``plans`` is given: the group's layout
        #: key for `_decode_plan.replay`, or None if a variable has no signature.
        self.layout: tuple | None = None

    def get_variables(self) -> dict[str, Variable]:
        # With `plans`, each variable's setup is made once per signature for
        # the whole open (`_VarSetup`), and the group's layout is recorded.
        setups = self._plans.setups if self._plans is not None else None
        layout: list[tuple[Any, ...]] | None = [] if setups is not None else None
        out: dict[str, Variable] = {}
        for var in self._node["vars"]:
            dims = tuple(var["dims"])
            # Phase C may have pre-fetched the variable's full contents
            # (1-D self-named dim coords, numeric and vlen string, unless
            # `eager_coords` is false); other vars, CF time-likes and every
            # other vlen string included, stay lazy through
            # `RustyBackendArray`.
            handle = var["handle"]
            attrs = dict(var["attrs"])
            sig = var.get("sig") if setups is not None else None
            cached = setups.get(sig) if sig is not None else None
            if cached is None:
                setup = _VarSetup.of(handle, attrs)
                if sig is not None:
                    setups[sig] = (len(setups), setup)
            else:
                setup = cached[1]
            if layout is not None:
                if sig is None:
                    layout = None
                else:
                    layout.append((var["name"], setups[sig][0], "data" in var))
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
                    cast_to_read_dtype(var["data"], setup.read_dtype)
                )
            else:
                data = indexing.LazilyIndexedArray(
                    RustyBackendArray(
                        handle,
                        shape=tuple(var["shape"]),
                        dtype=setup.dtype,
                        read_dtype=setup.read_dtype,
                    )
                )
            # The stored chunks (shards): a `regular` grid's chunk shape, or
            # the chunk sizes of any other grid, as `engine="zarr"` gives
            # them (#204).
            sizes = var.get("chunk_sizes")
            chunks = tuple(handle.chunks) if sizes is None else _compact_chunk_sizes(sizes)
            if setup.fill is not _NO_FILL:
                attrs["_FillValue"] = setup.fill
            encoding: dict[str, Any] = {
                "chunks": chunks,
                "preferred_chunks": dict(zip(dims, chunks)),
            }
            if setup.dtype.kind == "T":
                # As `engine="zarr"` does: with `encoding["dtype"]` equal to the
                # variable's `StringDType`, xarray's `Numpy2StringDTypeCoder`
                # keeps it instead of converting it to `object`, so the open
                # needs no read of it (xarray's check for cftime dates samples
                # `object` variables only).
                encoding["dtype"] = setup.dtype
            if setup.codecs is not None:
                encoding.update(setup.codecs)
                if sizes is not None and encoding["shards"] is not None:
                    # Described over a placeholder grid (`_zarr_codec_encoding`).
                    encoding["shards"] = chunks
            # The public constructor: `fastpath=True` is used only in the
            # plan code, which checks it at import (`_decode_plan`).
            out[var["name"]] = Variable(dims, data, attrs, encoding)
        if layout is not None:
            self.layout = tuple(layout)
        return out

    def get_attrs(self) -> dict[str, Any]:
        return dict(self._node["attrs"])


def _group_dataset(
    data_vars: dict[Any, Variable],
    coord_vars: dict[Any, Variable],
    attrs: Any,
    lazy_indexes: bool,
    path: str | None = None,
) -> Dataset:
    """``Dataset(data_vars, coords=..., attrs=attrs)`` as
    ``StoreBackendEntrypoint.open_dataset`` builds it, with less work.

    The coordinates get a `LazyIndex` on each dimension coordinate
    (`lazy_indexed_coordinates`) with ``lazy_indexes``, and no index
    otherwise. The Dataset is built as the coordinates of all the variables,
    with the data variables then demoted to data (`Coordinates.to_dataset`,
    `Dataset.reset_coords`): public API only, without the merge and alignment
    of data and coordinates the constructor does, which have nothing to do
    here. The variables keep the constructor's order (data variables first).

    The constructor refuses a variable named like a dimension that is not
    that dimension's 1-D coordinate, which `Coordinates` does not check; such
    a group, and any failure of the short route (logged at DEBUG level, with
    the group's ``path``), is built by the constructor, which raises its own
    error. So is a group with a variable that repeats a dimension name
    (``v(x, x)``): the short route copies each variable more often than the
    constructor, and xarray warns about the repeated name at every copy.
    """

    def coordinates(variables: dict[Any, Variable]) -> Coordinates:
        if lazy_indexes:
            return lazy_indexed_coordinates(variables)
        return Coordinates(variables, indexes={})

    variables = data_vars | coord_vars
    dims = {dim for var in variables.values() for dim in var.dims}
    if all(
        (name not in dims or var.dims == (name,)) and len(set(var.dims)) == len(var.dims)
        for name, var in variables.items()
    ):
        try:
            ds = coordinates(variables).to_dataset().reset_coords(list(data_vars))
        except Exception:
            logger.debug(
                "building the Dataset of group %r from its coordinates failed; "
                "the Dataset constructor builds it",
                path,
                exc_info=True,
            )
        else:
            ds.attrs = attrs
            return ds
    return Dataset(data_vars, coords=coordinates(coord_vars), attrs=attrs)


def _node_to_dataset(
    node: dict,
    *,
    mask_and_scale: bool,
    decode_times: _DecodeTimes,
    concat_characters: bool,
    decode_coords: bool | str,
    drop_variables: str | Iterable[str] | None,
    use_cftime: _UseCftime,
    decode_timedelta: _DecodeTimedelta,
    lazy_indexes: bool = False,
    plans: OpenPlans | None = None,
) -> Dataset:
    """Convert a single ``NodeData`` dict into an ``xr.Dataset`` by
    delegating to xarray's ``StoreBackendEntrypoint`` over a
    ``_RustyDataStore`` shim — inherits CF decode, data/coord promotion,
    and ``encoding``/``set_close`` wiring instead of reimplementing them.

    Default time decoding infers each CF time variable's dtype from its
    metadata instead of reading its first and last values
    (`_time_decoding`).

    With ``lazy_indexes`` every dimension coordinate gets a
    :class:`~rustytree._index.LazyIndex`, so xarray's default-index pass
    finds them already indexed and reads nothing. That path, and every group
    of a tree open (``plans``, the open's caches), repeats the steps of
    ``StoreBackendEntrypoint.open_dataset`` instead of delegating, so that
    the indexes go in when the Dataset is built and the decode of an earlier
    group of the same layout can be replayed (`_decode_plan.replay`)."""
    if plans is not None and not all(
        _is_plain_mapping_or_not_mapping(option)
        for option in (decode_times, use_cftime, decode_timedelta)
    ):
        # `_time_decoding` asks a per-variable mapping for each name, group
        # by group. Only a `dict` is known to answer the same every time; any
        # other Mapping is asked again for every group, so nothing is replayed.
        plans = None
    store = _RustyDataStore(node, plans)
    decode_kwargs = _time_decoding(
        {
            "mask_and_scale": mask_and_scale,
            "decode_times": decode_times,
            "concat_characters": concat_characters,
            "decode_coords": decode_coords,
            "drop_variables": drop_variables,
            "use_cftime": use_cftime,
            "decode_timedelta": decode_timedelta,
        },
        (var["name"] for var in node["vars"]),
    )
    if not lazy_indexes and plans is None:
        return StoreBackendEntrypoint().open_dataset(store, **decode_kwargs)
    # The steps of `StoreBackendEntrypoint.open_dataset` (xarray 2026.12), except
    # that with `lazy_indexes` the coordinates get their `LazyIndex` objects
    # when the Dataset is built. Giving them afterwards (`attach_lazy_indexes`)
    # costs a `Dataset.assign_coords`, a copy and a merge of the whole Dataset,
    # per group. Keep these lines in step with that method:
    # `test_lazy_group_matches_the_store_entrypoint` and
    # `test_group_matches_the_store_entrypoint` compare the two.
    variables, attrs = store.load()
    encoding = store.get_encoding()
    if plans is not None and not _plannable_options(decode_kwargs):
        plans = None
    decoded, recording = replay(plans, store.layout, variables, attrs, node.get("path"))
    if decoded is None:
        # xarray's decode, once per group it decodes, called from here as
        # without plans: xarray reports its warnings at the first frame
        # outside xarray, this line, and its errors propagate as they are.
        # Its inputs are not used again (xarray may change their attributes
        # in place).
        decoded = decode_cf_variables(variables, attrs, **decode_kwargs)
        if recording is not None:
            record(plans, recording, decoded)
    variables, attrs, coord_names = decoded
    data_vars: dict[Any, Variable] = {}
    coord_vars: dict[Any, Variable] = {}
    for name, var in variables.items():
        if name in coord_names or var.dims == (name,):
            coord_vars[name] = var
        else:
            data_vars[name] = var
    ds = _group_dataset(data_vars, coord_vars, attrs, lazy_indexes, node.get("path"))
    ds.set_close(store.close)
    ds.encoding = encoding
    return ds


class _GroupWalk(NamedTuple):
    """The walk of a tree open (`_walk_groups`)."""

    #: What the Rust walk was given (`_to_rust_source`): `bytes` for an
    #: icechunk Session or Store, `str` otherwise.
    source: Any
    #: The ``group`` keyword in canonical form (`_normalize_literal_group`).
    group: str | None
    #: ``{absolute group path: NodeData}``, filtered by ``group_filter``.
    tree: dict[str, Any]
    #: The ``drop_variables`` keyword as a list (`_drop_variables_list`).
    drop_variables: list[Any] | None


def _walk_groups(
    opener: str,
    filename_or_obj: Any,
    *,
    drop_variables: str | Iterable[str] | None,
    group: str | None,
    group_filter: str | None,
    branch: str | None,
    storage_options: dict[str, Any] | None,
    max_concurrency: int | None,
    decode_times: _DecodeTimes,
    use_cftime: _UseCftime,
    zarr_format: int | None,
    consolidated: bool | None,
    lazy_indexes: bool,
    root: Any = None,
) -> _GroupWalk:
    """The part of a tree open (``open_datatree``, ``open_groups_as_dict``)
    before any group is decoded: the keyword checks, the Rust walk of
    ``group``'s subtree, the ``group_filter`` glob, and the ``KeyError`` of a
    missing ``group`` (on a plain store the Rust walk raises it with its own
    message; otherwise it is raised here and names ``opener``). ``root`` is
    passed on to the Rust walk (`_build_rust_kwargs`)."""
    _check_zarr_v3_only(zarr_format, consolidated)
    _validate_group_filter(group, group_filter)
    _warn_use_cftime_keyword(decode_times, use_cftime)
    drop_variables = _drop_variables_list(drop_variables)
    # Lazy-imported so plugin discovery (which only needs the entrypoint
    # class object) doesn't pay the cdylib load cost.
    from rustytree._rustytree import open_datatree as _rust_open

    # `bytes` for icechunk Session/Store inputs (cross-extension serialise
    # round-trip) and `str` for path/URL inputs. The Rust side dispatches
    # on type.
    source, storage_options_arg = _rust_source_and_options(filename_or_obj, storage_options)

    # `group_filter` (xarray PR #11302 semantics): a glob pattern
    # matched against every group path, distinct from `group`'s
    # exact-path re-rooting. The Rust walk accepts the pattern as a
    # conservative prefix predicate to prune subtrees that can't match.
    # Python's `_filter_by_glob` is the source of truth — it runs after
    # the walk and drops any over-walked nodes the Rust prune was
    # conservative about. `group` and `group_filter` are mutually
    # exclusive (see `_validate_group_filter`).
    group = _normalize_literal_group(group, datatree=True)

    tree = _rust_open_or_explain(
        _rust_open,
        source,
        **_build_rust_kwargs(
            group=group,
            branch=branch,
            storage_options=storage_options_arg,
            max_concurrency=max_concurrency,
            consolidated=consolidated,
            glob=group_filter,
            eager_coords=False if lazy_indexes else None,
            drop_variables=drop_variables,
            root=root,
        ),
    )

    if group_filter is not None:
        tree = _filter_by_glob(tree, group_filter)
    elif group and group != ROOT and group not in tree:
        # Missing-literal-path: silent-empty is misleading (matches
        # the user-visible behaviour of `open_dataset`, which already
        # raises). `group_filter` is exempt — an empty match is valid
        # for it per xarray PR #11302's semantics.
        raise KeyError(f"rustytree.{opener}: group {group!r} not found in store")
    return _GroupWalk(source, group, tree, drop_variables)


def _group_datasets(
    tree: dict[str, Any],
    *,
    mask_and_scale: bool,
    decode_times: _DecodeTimes,
    concat_characters: bool,
    decode_coords: bool | str,
    drop_variables: list[Any] | None,
    use_cftime: _UseCftime,
    decode_timedelta: _DecodeTimedelta,
    lazy_indexes: bool,
    unindexed: str | None = None,
) -> dict[str, Dataset]:
    """One Dataset per group of ``tree``, by absolute path, each decoded on
    its own (no inheritance, no alignment). With ``lazy_indexes``, every
    group but ``unindexed`` gets its `LazyIndex` objects."""
    # One set of caches for the whole open: each variable setup is made
    # once per signature and each group layout decoded once by xarray
    # (`_decode_plan`). Dropped with the open, so nothing is shared
    # between opens or threads. A one-group open has nothing to share.
    plans = OpenPlans() if len(tree) > 1 else None
    return {
        path: _node_to_dataset(
            node,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
            lazy_indexes=lazy_indexes and path != unindexed,
            plans=plans,
        )
        for path, node in tree.items()
    }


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

    def open_datatree(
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
        decode_times: _DecodeTimes = True,
        concat_characters: bool = True,
        decode_coords: bool | str = True,
        use_cftime: _UseCftime = None,
        decode_timedelta: _DecodeTimedelta = None,
        zarr_format: int | None = None,
        consolidated: bool | None = None,
        include_ancestor_coords: bool = True,
        lazy_indexes: bool = False,
    ) -> DataTree:
        from rustytree._rustytree import _RootRead

        # One read of the store's root group for every walk of this open:
        # the subtree's, then each ancestor's (#199).
        root = _RootRead()
        source, group, tree, drop_variables = _walk_groups(
            "open_datatree",
            filename_or_obj,
            drop_variables=drop_variables,
            group=group,
            group_filter=group_filter,
            branch=branch,
            storage_options=storage_options,
            max_concurrency=max_concurrency,
            decode_times=decode_times,
            use_cftime=use_cftime,
            zarr_format=zarr_format,
            consolidated=consolidated,
            lazy_indexes=lazy_indexes,
            root=root,
        )

        # `group_filter` results stay rooted at "/" — matched paths may
        # span ancestors with no common non-root prefix; only a literal
        # `group` subtree gets rerooted and the ancestor merge. (`group`
        # and `group_filter` are mutually exclusive, so a truthy `group`
        # already implies no filter — no need to re-test it here.)
        is_literal_subtree = bool(group) and group != ROOT
        merge_ancestors = include_ancestor_coords and is_literal_subtree
        # Each ancestor's walk (`_merge_ancestors` below), now: they take
        # their nodes from the root's map the subtree's walk read, which is
        # let go before anything is decoded. `PurePosixPath.parents` is
        # closest-first. `source` is reused so each ancestor walk skips the
        # icechunk session re-encode in `_to_rust_source`.
        ancestor_nodes = (
            [
                self._walk_unindexed(
                    source,
                    group=str(ancestor),
                    group_filter=None,
                    drop_variables=drop_variables,
                    branch=branch,
                    storage_options=storage_options,
                    max_concurrency=max_concurrency,
                    zarr_format=zarr_format,
                    consolidated=consolidated,
                    lazy_coords=lazy_indexes,
                    root=root,
                )
                for ancestor in PurePosixPath(group).parents
            ]
            if merge_ancestors
            else []
        )
        del root
        groups = _group_datasets(
            tree,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
            lazy_indexes=lazy_indexes,
            # The subtree root that takes the ancestor merge gets its lazy
            # indexes after the merge (below).
            unindexed=group if merge_ancestors else None,
        )
        if is_literal_subtree:
            groups = _reroot(groups, group)
        # Promote the ancestor groups' variables onto the new root
        # (`_merge_ancestors`): their coordinates, as
        # `dt_full[group].to_dataset(inherit="all_coords")` has them, and,
        # unlike that view, their data variables too, except those that do
        # not fit. `PurePosixPath.parents` is closest-first.
        if merge_ancestors:
            # The merge runs on un-indexed Datasets, as on a default open,
            # so nothing is aligned and the subtree's own coordinates win.
            # Merging Datasets that already carried a `LazyIndex` would
            # outer-join a child's own copy of an ancestor's coordinate with
            # the ancestor's. The ancestors still skip the coordinate
            # pre-fetch (`lazy_coords`), and the merged root gets its lazy
            # indexes after the merge.
            ancestor_dses = [
                _node_to_dataset(
                    node,
                    mask_and_scale=mask_and_scale,
                    decode_times=decode_times,
                    concat_characters=concat_characters,
                    decode_coords=decode_coords,
                    drop_variables=dropped,
                    use_cftime=use_cftime,
                    decode_timedelta=decode_timedelta,
                )
                for node, dropped in ancestor_nodes
            ]
            close = groups[ROOT]._close
            groups[ROOT] = _merge_ancestors(groups[ROOT], ancestor_dses)
            if lazy_indexes:
                groups[ROOT] = attach_lazy_indexes(groups[ROOT])
            # Neither `merge` nor `assign_coords` keeps the closer (#182).
            groups[ROOT].set_close(close)
        if lazy_indexes:
            groups = _unindex_shadowed_coordinates(groups)
        return _datatree_from_groups(groups)

    def open_groups_as_dict(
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
        decode_times: _DecodeTimes = True,
        concat_characters: bool = True,
        decode_coords: bool | str = True,
        use_cftime: _UseCftime = None,
        decode_timedelta: _DecodeTimedelta = None,
        zarr_format: int | None = None,
        consolidated: bool | None = None,
        lazy_indexes: bool = False,
    ) -> dict[str, Dataset]:
        """One Dataset per group, as ``xr.open_groups`` asks of a backend.

        The groups `open_datatree` builds its tree from, before any tree
        step: no group inherits from or is aligned with another, and no
        ancestor is merged in (``engine="zarr"`` merges none either), so
        groups that cannot form a DataTree still open. Keys mirror
        ``engine="zarr"``: absolute paths, or, with a ``group`` (``"/"``
        included), paths relative to it, ``"."`` for the group itself.
        ``group_filter`` keeps the groups ``open_datatree`` would: the
        matches and their ancestors, by absolute path.
        """
        walk = _walk_groups(
            "open_groups",
            filename_or_obj,
            drop_variables=drop_variables,
            group=group,
            group_filter=group_filter,
            branch=branch,
            storage_options=storage_options,
            max_concurrency=max_concurrency,
            decode_times=decode_times,
            use_cftime=use_cftime,
            zarr_format=zarr_format,
            consolidated=consolidated,
            lazy_indexes=lazy_indexes,
        )
        groups = _group_datasets(
            walk.tree,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=walk.drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
            lazy_indexes=lazy_indexes,
        )
        # `group` as passed, as in xarray's zarr backend: `""` gives absolute
        # keys, `"/"` relative ones. The keys are xarray's `"."` and `"b"`, not `_reroot`'s `"/"` and `"/b"`.
        if not group:
            return groups
        parent = PurePosixPath(walk.group)
        return {str(PurePosixPath(path).relative_to(parent)): ds for path, ds in groups.items()}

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
        decode_times: _DecodeTimes = True,
        concat_characters: bool = True,
        decode_coords: bool | str = True,
        use_cftime: _UseCftime = None,
        decode_timedelta: _DecodeTimedelta = None,
        zarr_format: int | None = None,
        consolidated: bool | None = None,
        lazy_indexes: bool = False,
    ) -> Dataset:
        _warn_use_cftime_keyword(decode_times, use_cftime)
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
        decode_times: _DecodeTimes,
        concat_characters: bool,
        decode_coords: bool | str,
        use_cftime: _UseCftime,
        decode_timedelta: _DecodeTimedelta,
        zarr_format: int | None,
        consolidated: bool | None,
        lazy_coords: bool,
    ) -> Dataset:
        """`open_dataset` without the lazy indexes.

        ``lazy_coords`` skips the Rust coordinate pre-fetch (``eager_coords``)
        but attaches no `LazyIndex`, so `open_datatree` can merge an
        ancestor's Dataset un-indexed, as on a default open, and attach the
        indexes after the merge."""
        node, drop_variables = self._walk_unindexed(
            filename_or_obj,
            drop_variables=drop_variables,
            group=group,
            group_filter=group_filter,
            branch=branch,
            storage_options=storage_options,
            max_concurrency=max_concurrency,
            zarr_format=zarr_format,
            consolidated=consolidated,
            lazy_coords=lazy_coords,
        )
        return _node_to_dataset(
            node,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )

    def _walk_unindexed(
        self,
        filename_or_obj: Any,
        *,
        drop_variables: str | Iterable[str] | None,
        group: str | None,
        group_filter: str | None,
        branch: str | None,
        storage_options: dict[str, Any] | None,
        max_concurrency: int | None,
        zarr_format: int | None,
        consolidated: bool | None,
        lazy_coords: bool,
        root: Any = None,
    ) -> tuple[dict[str, Any], list[str]]:
        """The Rust walk of `_open_unindexed_dataset`: the group's node, not
        yet decoded, and the normalised ``drop_variables``. ``root`` is the
        open's private ``_RootRead`` (`_build_rust_kwargs`)."""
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
        group = _normalize_literal_group(group, datatree=False)

        source, storage_options_arg = _rust_source_and_options(filename_or_obj, storage_options)

        tree = _rust_open_or_explain(
            _rust_open,
            source,
            **_build_rust_kwargs(
                group=group,
                branch=branch,
                storage_options=storage_options_arg,
                max_concurrency=max_concurrency,
                recursive=False,
                consolidated=consolidated,
                eager_coords=False if lazy_coords else None,
                drop_variables=drop_variables,
                root=root,
            ),
        )

        # With `recursive=False` the Rust dict has exactly one entry,
        # keyed by the absolute path of the requested group.
        target_path = group if (group and group != ROOT) else ROOT
        if target_path not in tree:
            raise KeyError(f"rustytree.open_dataset: group {target_path!r} not found in store")
        return tree[target_path], drop_variables

    @classmethod
    def guess_can_open(cls, filename_or_obj: Any) -> bool:
        # rustytree only kicks in when the user explicitly passes
        # `engine="rustytree"` — auto-detection would steal paths the
        # user expected to land on `engine="zarr"`.
        return False
