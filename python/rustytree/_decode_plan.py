"""Decode each group layout of a tree open once, and replay it for the others.

A store such as a radar archive holds hundreds of groups with a handful of
layouts: the same variable names, dtypes, dimension names, attributes and
codecs, with different shapes and chunks. xarray's CF decoding of a group
(`decode_cf_variables`) depends on nothing else, apart from the decoding
options and, for a CF time variable whose dtype xarray infers from its
values, those values. The first group of each layout goes through xarray;
from its result this module records, per variable, how the decoded variable
was made from the input one (a "decode plan"): the chain of lazy
element-wise functions xarray put over the input array, and where each
attribute and encoding entry came from. Every later group of that layout in
the open is rebuilt from the plan around its own arrays, attributes and
encodings.

The decode itself is the caller's (`backend._node_to_dataset`): `replay`
returns a replayed group, or None and, for the first group of a layout, a
`Recording` of the inputs taken before the decode; the caller then decodes
the group through xarray exactly once and hands the result to `record`.
Nothing here decodes, so no group's inputs are ever decoded twice (xarray
may change an input variable's attributes in place while decoding it), and
the decode's warnings and errors are xarray's own, issued and raised from
the same function as without plans.

CF times. Default time decoding passes xarray
``CFDatetimeCoder(infer_dtype="metadata")`` (`backend._time_decoding`),
which infers a time variable's dtype from its ``units`` and ``calendar``
(part of the layout) and the coder's ``use_cftime`` and ``time_unit`` (the
same for every group of an open), and wraps the values in a step that
checks each decoded chunk against that dtype (xarray's
``_decode_cf_datetime_as``). A plan replays that step as it is, so a
replayed group whose values need another dtype raises xarray's
``ValueError`` when they are decoded, as without plans. Where metadata
cannot decide (with ``use_cftime`` unset and a standard calendar, a
reference date whose nearby dates need cftime; dates near the reference
date that overflow), and for a caller's ``CFDatetimeCoder`` with
``infer_dtype="data"``, xarray reads the first and last values to infer the
dtype and the step is xarray's ``decode_cf_datetime``, with no check: that
dtype belongs to the group's values, so such a layout is never planned
(`_step_is_plannable`). Timedeltas (``CFTimedeltaCoder``) take their dtype
from the ``dtype`` attribute or the coder's ``time_unit`` alone, and their
step (``decode_cf_timedelta``) is replayed.

Warnings. A layout whose decode warns is planned like any other: the plan
describes its result, which is the same for every group of the layout. The
warnings xarray issues from its CF decode are therefore issued for the
first group of each planned layout in an open only, since replayed groups
do not go through that decode (every group of a layout left to xarray still
warns, which includes every layout whose time dtype is read from values).
Warnings issued when a `Variable` or the group Dataset is constructed (such
as xarray's ``UserWarning`` about duplicate dimension names) are issued for
every group, replayed ones included, from other lines of code than on
earlier releases (a replayed variable is built in `_replay_variable`), so
the number of copies shown can differ from them. Nothing here observes,
filters or records warnings.

The plans live in an `OpenPlans` made for one `open_datatree` call and
dropped with it: nothing is shared between opens or threads, so the caches
need no lock, and they hold at most one entry per group and per variable of
that open. Nothing here touches process-wide state (the `warnings` module's
filters and display functions, and `xarray.coding.times`, included).

Anything a plan cannot reproduce exactly is left to xarray, which then
decodes that group as it would without plans:

- a group whose layout key cannot be built (a variable without a
  signature), and every group of an open with a decoding option
  `backend._plannable_options` does not recognise;
- a decoded variable made by anything but `_ElementwiseFunctionArray`
  wrappers over the input array (a `LazilyIndexedArray`, an endianness or
  boolean wrapper, character-array stacking, ...), the input variable
  itself, or a variable whose attributes or encoding hold a new mutable
  value;
- a step whose dtype was inferred from values, or a step that declares a
  ``datetime64``, ``timedelta64`` or ``object`` dtype and is not one of the
  time steps above (`_step_is_plannable`);
- an input variable of `object` dtype (xarray samples one of its values to
  look for cftime dates, a check that depends on the values);
- any exception while making or replaying a plan, which is logged at DEBUG
  level on this module's logger with its traceback. (An exception from
  xarray's decode itself is not caught: it reaches the caller as it is.)

xarray names the plans rely on that are not part of xarray's public API:

- ``xarray.coding.common._ElementwiseFunctionArray``: its constructor, and
  its ``array``, ``func`` and ``_dtype`` attributes;
- ``Variable._data``;
- the ``fastpath=True`` argument of the `Variable` constructor, used only
  here (`_replay_variable` and the import check); `backend` builds every
  input variable with the public constructor;
- ``xarray.coding.times._decode_cf_datetime_as``, read only, to recognise
  the metadata time step by identity;
- ``xarray.coding.times.decode_cf_datetime`` and ``decode_cf_timedelta``,
  which are not underscore-prefixed, but not part of xarray's exported API
  either, read only, to recognise the other time steps by identity.

The first three are checked once at import (`_private_api_works`): when one is missing or does not behave as expected,
`ENABLED` is False and every group is decoded by xarray. Each of the three
time functions is imported under its own guard: a missing one makes the
time steps it would recognise unplannable (`_step_is_plannable`), and
leaves every other layout planned.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Hashable, Mapping
from typing import Any, NamedTuple

import numpy as np
from xarray.core import indexing
from xarray.core.variable import Variable

try:
    from xarray.coding.common import _ElementwiseFunctionArray
except ImportError:  # pragma: no cover - depends on the installed xarray
    _ElementwiseFunctionArray = None  # type: ignore[assignment,misc]

# The functions time steps are recognised by, each under its own guard: a
# missing one leaves the steps it would recognise unplannable, and nothing
# else (`_step_is_plannable`).
try:
    from xarray.coding.times import decode_cf_datetime
except ImportError:  # pragma: no cover - depends on the installed xarray
    decode_cf_datetime = None  # type: ignore[assignment]

try:
    from xarray.coding.times import decode_cf_timedelta
except ImportError:  # pragma: no cover - depends on the installed xarray
    decode_cf_timedelta = None  # type: ignore[assignment]

try:
    from xarray.coding.times import _decode_cf_datetime_as
except ImportError:  # pragma: no cover - depends on the installed xarray
    _decode_cf_datetime_as = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


def _private_api_works() -> bool:
    """Whether the xarray names every plan relies on exist and behave as the
    plans expect: `_ElementwiseFunctionArray` keeps the wrapped array, the
    function and the dtype as ``array``, ``func`` and ``_dtype``, and a
    `Variable` built with ``fastpath=True`` keeps that array as ``_data``.
    (The time functions are not required: see `_step_is_plannable`.)"""
    if _ElementwiseFunctionArray is None:
        return False
    try:
        inner = indexing.NumpyIndexingAdapter(np.zeros(1))
        wrapper = _ElementwiseFunctionArray(inner, np.negative, np.dtype("float64"))
        variable = Variable(("x",), wrapper, fastpath=True)
        return (
            variable._data is wrapper
            and wrapper.array is inner
            and wrapper.func is np.negative
            and np.dtype(wrapper._dtype) == np.dtype("float64")
        )
    except Exception:  # pragma: no cover - depends on the installed xarray
        return False


#: Whether opens use decode plans. False when the installed xarray lacks a
#: name every plan relies on, or it does not behave as expected
#: (`_private_api_works`). Tests set it to False to force xarray's decode.
ENABLED: bool = _private_api_works()

#: Values a plan may copy from the first group of a layout into the others.
_IMMUTABLE_SCALARS = (str, bytes, int, float, complex, bool, type(None), np.generic, np.dtype)

#: Where a plan takes an attribute or encoding value from.
_FROM_ATTRS = 0
_FROM_ENCODING = 1
_CONSTANT = 2

#: A layout seen with a plan that cannot reproduce it.
_UNPLANNABLE = None


class OpenPlans:
    """The caches of one tree open.

    Attributes
    ----------
    setups : dict
        Per-variable setups (dtypes, decoded fill value, codec encoding) by
        signature, filled by `backend._RustyDataStore.get_variables`. Each
        value carries a small integer id that stands for its signature in
        layout keys.
    decodes : dict
        Decode plans by layout key, or `_UNPLANNABLE` for a layout left to
        xarray.
    """

    __slots__ = ("decodes", "setups")

    def __init__(self) -> None:
        self.setups: dict[str, Any] = {}
        self.decodes: dict[Hashable, Any] = {}


def _is_immutable(value: Any) -> bool:
    """True for a value that can be shared between groups: a scalar, a
    dtype, or a tuple or frozenset of such values."""
    if isinstance(value, _IMMUTABLE_SCALARS):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_is_immutable(item) for item in value)
    return False


def _step_is_plannable(func: Any, dtype: Any) -> bool:
    """Whether a step xarray recorded (``func`` over the input, declaring
    ``dtype``) is the same for every group of a layout.

    xarray's time decoding records a ``functools.partial`` of:

    - ``decode_cf_datetime`` when it inferred the dtype from the first and
      last values (``CFDatetimeCoder(infer_dtype="data")``, and the metadata
      coder where metadata cannot decide): not plannable, another group's
      values may give another dtype;
    - ``_decode_cf_datetime_as`` when it inferred the dtype from metadata,
      with that dtype bound as ``dtype``: plannable, and a replay keeps its
      check of each decoded chunk;
    - ``decode_cf_timedelta`` for timedeltas, whose dtype comes from the
      attributes and the coder: plannable.

    Any other step declaring a ``datetime64``, ``timedelta64`` or ``object``
    dtype is not recognised and not plannable, so that a change to xarray's
    time decoding leaves those layouts to xarray; so is a time step whose
    function this xarray does not have under the name above (the
    comparisons skip a function that is None). Other steps (masking,
    scaling, signedness) depend on the attributes alone and are plannable.
    """
    kind = np.dtype(dtype).kind
    inner = func.func if type(func) is functools.partial else None
    if inner is None:
        return kind not in "mMO"
    if decode_cf_datetime is not None and inner is decode_cf_datetime:
        return False
    if _decode_cf_datetime_as is not None and inner is _decode_cf_datetime_as:
        return np.dtype(func.keywords.get("dtype")) == np.dtype(dtype)
    if decode_cf_timedelta is not None and inner is decode_cf_timedelta:
        return kind == "m"
    return kind not in "mMO"


def _value_sources(
    out: Mapping[Any, Any],
    attrs: Mapping[Any, Any],
    encoding: Mapping[Any, Any] | None,
) -> tuple | None:
    """Where each entry of ``out`` (a decoded variable's attrs or encoding)
    came from: the same key of the input ``attrs`` or ``encoding``, the very
    same object, or a constant. None when an entry is a new mutable value,
    which groups cannot share."""
    sources = []
    for key, value in out.items():
        if key in attrs and attrs[key] is value:
            sources.append((key, _FROM_ATTRS, key))
        elif encoding is not None and key in encoding and encoding[key] is value:
            sources.append((key, _FROM_ENCODING, key))
        elif _is_immutable(value):
            sources.append((key, _CONSTANT, value))
        else:
            return None
    return tuple(sources)


def _variable_plan(
    inp: Variable,
    attrs: Mapping[Any, Any],
    encoding: Mapping[Any, Any],
    out: Variable,
) -> tuple | None:
    """How xarray made ``out`` from ``inp``, or None when a plan cannot
    rebuild it exactly for another group of the layout.

    ``attrs`` and ``encoding`` are copies of ``inp``'s taken before the
    decode: xarray adds a time variable's ``units`` and ``calendar`` to its
    bounds variable's attributes in place, and another group's bounds
    variable will not have them.
    """
    if type(out) is not Variable or out is inp or out.dims != inp.dims:
        return None
    base = inp._data
    steps = []
    node = out._data
    while node is not base:
        if type(node) is not _ElementwiseFunctionArray:
            return None
        if not _step_is_plannable(node.func, node._dtype):
            return None
        steps.append((node.func, node._dtype))
        node = node.array
    steps.reverse()
    attr_sources = _value_sources(out.attrs, attrs, None)
    encoding_sources = _value_sources(out.encoding, attrs, encoding)
    if attr_sources is None or encoding_sources is None:
        return None
    return (tuple(steps), attr_sources, encoding_sources)


def _rebuild(
    sources: tuple, attrs: Mapping[Any, Any], encoding: Mapping[Any, Any]
) -> dict[Any, Any]:
    """The attrs or encoding of a replayed variable, from its input's."""
    out = {}
    for key, kind, source in sources:
        if kind == _FROM_ATTRS:
            out[key] = attrs[source]
        elif kind == _FROM_ENCODING:
            out[key] = encoding[source]
        else:
            out[key] = source
    return out


def _replay_variable(plan: tuple, var: Variable) -> Variable:
    """``var`` decoded by ``plan``, as xarray decoded the plan's variable."""
    steps, attr_sources, encoding_sources = plan
    data: Any = var._data
    for func, dtype in steps:
        data = _ElementwiseFunctionArray(data, func, dtype)
    attrs, encoding = var.attrs, var.encoding
    return Variable(
        var.dims,
        data,
        _rebuild(attr_sources, attrs, encoding),
        encoding=_rebuild(encoding_sources, attrs, encoding),
        fastpath=True,
    )


class Recording(NamedTuple):
    """The inputs of the first group of a layout, taken before its decode.

    xarray may change an input variable's attributes in place while decoding
    it (a time variable's ``units`` and ``calendar`` are added to its bounds
    variable's; with ``concat_characters=False`` its ``_FillValue`` and
    ``missing_value`` are popped), so the plan is made from these copies,
    not from the inputs as the decode left them.
    """

    #: The layout key the plan is stored under.
    key: Hashable
    #: The group's path, for the log message of a failure (None if unknown).
    path: str | None
    #: Per variable name: the input variable, and copies of its attributes
    #: and encoding.
    inputs: dict[Any, tuple[Variable, dict, dict]]
    #: The group attributes passed to the decode, and a copy of them.
    attrs: Mapping[Any, Any]
    attrs_copy: dict[Any, Any]


def _make_plan(recording: Recording, decoded: tuple[dict, Mapping, set]) -> tuple | None:
    """The plan of ``recording``'s layout from xarray's decode of its group,
    or `_UNPLANNABLE`."""
    out_vars, out_attrs, coord_names = decoded
    inputs = recording.inputs
    var_plans = []
    for name, out in out_vars.items():
        inp, inp_attrs, inp_encoding = inputs[name]
        if inp.dtype.kind == "O":
            return _UNPLANNABLE
        var_plan = _variable_plan(inp, inp_attrs, inp_encoding, out)
        if var_plan is None:
            return _UNPLANNABLE
        var_plans.append((name, var_plan))
    # xarray returns the group attributes as they are, or a copy without the
    # `coordinates` it read (by key: only that attribute's value decides).
    attrs = recording.attrs_copy
    if out_attrs is recording.attrs:
        drops_coordinates = False
    elif "coordinates" in attrs and out_attrs.keys() == attrs.keys() - {"coordinates"}:
        if any(out_attrs[k] is not attrs[k] for k in out_attrs):
            return _UNPLANNABLE
        drops_coordinates = True
    else:
        return _UNPLANNABLE
    return (tuple(var_plans), frozenset(coord_names), drops_coordinates)


def _replay(
    plan: tuple, variables: Mapping[Any, Variable], attrs: Mapping[Any, Any]
) -> tuple[dict, Mapping, set]:
    """A group of a planned layout, decoded by its plan. Reads ``variables``
    and ``attrs`` and changes neither."""
    var_plans, coord_names, drops_coordinates = plan
    out_vars = {name: _replay_variable(var_plan, variables[name]) for name, var_plan in var_plans}
    if drops_coordinates:
        attrs = dict(attrs)
        del attrs["coordinates"]
    return out_vars, attrs, set(coord_names)


def replay(
    plans: OpenPlans | None,
    layout: tuple | None,
    variables: Mapping[Any, Variable],
    attrs: Mapping[Any, Any],
    path: str | None = None,
) -> tuple[tuple[dict, Mapping, set] | None, Recording | None]:
    """The group decoded from the plan of an earlier group of its layout,
    or what the caller needs to decode it through xarray and plan it.

    Parameters
    ----------
    plans : OpenPlans or None
        The caches of this open; None leaves the group to xarray (the caller
        passes None when a decoding option is not recognised,
        `backend._plannable_options`).
    layout : tuple or None
        The group's variable names, each with its signature id and whether
        its values are in memory (`backend._RustyDataStore.layout`); None
        when a variable has no signature, which leaves the group to xarray.
    variables, attrs : mapping
        The group's variables and attributes, as ``store.load()`` gives them.
        Never changed here.
    path : str or None
        The group's path, named in the log message of a failure.

    Returns
    -------
    decoded : tuple of (dict, mapping, set) or None
        The decoded variables, the group attributes and the coordinate names,
        as ``decode_cf_variables`` returns them; None when the group is to be
        decoded by ``decode_cf_variables``.
    recording : Recording or None
        For the first group of a layout (``decoded`` is None): pass it to
        `record` with the result of that decode, to plan the layout.

    Notes
    -----
    The key a plan is stored under is the layout and the group's
    ``coordinates`` attribute. The decoding options are not part of it:
    every group of one open is decoded with the same options, and plans are
    never shared between opens.
    """
    if plans is None or layout is None or not variables or not ENABLED:
        return None, None
    group_coordinates = attrs.get("coordinates")
    key = (layout, group_coordinates if isinstance(group_coordinates, str) else None)
    if key in plans.decodes:
        plan = plans.decodes[key]
        if plan is _UNPLANNABLE:
            return None, None
        try:
            return _replay(plan, variables, attrs), None
        except Exception:
            # Never expected; xarray then decodes this group, whose inputs
            # the replay left as they were, and every later one of the layout.
            logger.debug(
                "replaying the decode plan of group %r failed; xarray decodes it "
                "and the later groups of its layout",
                path,
                exc_info=True,
            )
            plans.decodes[key] = _UNPLANNABLE
            return None, None
    inputs = {name: (var, dict(var.attrs), dict(var.encoding)) for name, var in variables.items()}
    return None, Recording(key, path, inputs, attrs, dict(attrs))


def record(plans: OpenPlans, recording: Recording, decoded: tuple[dict, Mapping, set]) -> None:
    """Plan the layout of ``recording`` from ``decoded``, xarray's decode of
    its group. Only reads ``decoded``."""
    try:
        plan = _make_plan(recording, decoded)
    except Exception:
        # A failure making the plan (never expected): the layout is left to
        # xarray. The group itself is already decoded.
        logger.debug(
            "making the decode plan of group %r failed; xarray decodes every group of its layout",
            recording.path,
            exc_info=True,
        )
        plan = _UNPLANNABLE
    plans.decodes[recording.key] = plan
