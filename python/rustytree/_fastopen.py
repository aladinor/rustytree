"""STUDY PROTOTYPE (open < 500 ms): not for merge as is.

Switches are read from RT_PROTO (comma separated): memo, getvars, direct, skipidx.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np
from xarray import conventions as _conv
from xarray.coding.common import _ElementwiseFunctionArray
from xarray.core import indexing
from xarray.core.variable import Variable

import sys
import time

_TIMING = bool(os.environ.get("RT_MARKS"))


def mark(label: str) -> None:
    """PROTOTYPE: print an absolute `perf_counter` stamp (RT_MARKS)."""
    if _TIMING:
        try:
            sys.stderr.write(f"[rustytree mark] {label}: {time.perf_counter():.6f}\n")
            sys.stderr.flush()
        except (OSError, ValueError, AttributeError):
            pass


FLAGS = frozenset(f for f in os.environ.get("RT_PROTO", "").split(",") if f)

_IMMUTABLE = (str, bytes, int, float, bool, type(None), np.generic, np.dtype, tuple, frozenset)

#: (signature, name, decode options) -> replay plan, or False when the decoded
#: variable cannot be rebuilt from a plan.
_DECODE_PLANS: dict[Any, Any] = {}
STATS = {"hit": 0, "miss": 0, "unplannable": 0}


def _make_plan(inp: Variable, out: Variable) -> Any:
    if out is inp:
        return "identity"
    if type(out) is not Variable or out.dims != inp.dims:
        return False
    leaf = inp._data.array
    chain = []
    node = out._data
    while node is not leaf:
        if type(node) is indexing.LazilyIndexedArray:
            if any(k != slice(None) for k in node.key.tuple):
                return False
            chain.append(None)
        elif type(node) is _ElementwiseFunctionArray:
            chain.append((node.func, node._dtype))
        else:
            return False
        node = node.array
    in_attrs, in_enc = inp.attrs, inp.encoding
    attrs_plan = []
    for k, v in out.attrs.items():
        if k in in_attrs and in_attrs[k] is v:
            attrs_plan.append((k, 0, k))
        elif isinstance(v, _IMMUTABLE):
            attrs_plan.append((k, 2, v))
        else:
            return False
    enc_plan = []
    for k, v in out.encoding.items():
        if k in in_enc and in_enc[k] is v:
            enc_plan.append((k, 1, k))
        elif k in in_attrs and in_attrs[k] is v:
            enc_plan.append((k, 0, k))
        elif isinstance(v, _IMMUTABLE):
            enc_plan.append((k, 2, v))
        else:
            return False
    chain.reverse()
    return (tuple(chain), tuple(attrs_plan), tuple(enc_plan))


_FULL_KEYS = [indexing.BasicIndexer((slice(None),) * n) for n in range(8)]


def lazy(array: Any) -> Any:
    """`LazilyIndexedArray(array)` with the shared full-slice key of its rank."""
    ndim = len(array.shape)
    if ndim < 8:
        return indexing.LazilyIndexedArray(array, _FULL_KEYS[ndim])
    return indexing.LazilyIndexedArray(array)


def _replay(plan: Any, var: Variable) -> Variable:
    if plan == "identity":
        return var
    chain, attrs_plan, enc_plan = plan
    data: Any = var._data.array
    for step in chain:
        if step is None:
            data = lazy(data)
        else:
            data = _ElementwiseFunctionArray(data, step[0], step[1])
    in_attrs, in_enc = var.attrs, var.encoding
    attrs = {k: (in_attrs[s] if kind == 0 else s) for k, kind, s in attrs_plan}
    encoding = {
        k: (in_attrs[s] if kind == 0 else in_enc[s] if kind == 1 else s) for k, kind, s in enc_plan
    }
    return Variable(var.dims, data, attrs, encoding=encoding, fastpath=True)


def memo_decode_cf_variable(original: Any) -> Any:
    def decode(name: Any, var: Variable, **kwargs: Any) -> Variable:
        data = var._data
        sig = getattr(getattr(data, "array", None), "_sig", None)
        if sig is None or type(data) is not indexing.LazilyIndexedArray:
            return original(name, var, **kwargs)
        try:
            key = (sig, name, tuple(kwargs.items()))
            plan = _DECODE_PLANS.get(key)
        except TypeError:
            return original(name, var, **kwargs)
        if plan is None:
            out = original(name, var, **kwargs)
            plan = _DECODE_PLANS[key] = _make_plan(var, out)
            STATS["miss" if plan else "unplannable"] += 1
            return out
        if plan is False:
            return original(name, var, **kwargs)
        STATS["hit"] += 1
        return _replay(plan, var)

    return decode


class patched_decode:
    """Context manager: xarray's per-variable decode replaced by the memo."""

    def __enter__(self) -> None:
        self._original = _conv.decode_cf_variable
        _conv.decode_cf_variable = memo_decode_cf_variable(self._original)

    def __exit__(self, *exc: Any) -> None:
        _conv.decode_cf_variable = self._original


#: (variable names and signatures, group `coordinates` attribute, options) ->
#: group plan, or False.
_GROUP_PLANS: dict[Any, Any] = {}


def decode_group(variables: dict, attrs: dict, decode_kwargs: dict) -> tuple[dict, dict, set]:
    """`decode_cf_variables(variables, attrs, **decode_kwargs)`, replayed from
    the plan of an earlier group with the same variables when there is one."""
    try:
        opts = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in decode_kwargs.items())
        group_coords = attrs.get("coordinates")
        key = (
            tuple((name, var._data.array._sig) for name, var in variables.items()),
            group_coords if isinstance(group_coords, str) else None,
            opts,
        )
        plan = _GROUP_PLANS.get(key)
    except (TypeError, AttributeError):
        return _conv.decode_cf_variables(variables, attrs, **decode_kwargs)
    if plan is None:
        # A decode that warns is never planned: a replay would drop the warning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_vars, out_attrs, coord_names = _conv.decode_cf_variables(
                variables, attrs, **decode_kwargs
            )
        for w in caught:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, source=w.source)
        if caught:
            _GROUP_PLANS[key] = False
            STATS["unplannable"] += 1
            return out_vars, out_attrs, coord_names
        var_plans = []
        for name, out in out_vars.items():
            var_plan = _make_plan(variables[name], out)
            if var_plan is False:
                var_plans = None
                break
            var_plans.append((name, var_plan))
        if var_plans is None:
            _GROUP_PLANS[key] = False
            STATS["unplannable"] += 1
        else:
            _GROUP_PLANS[key] = (tuple(var_plans), frozenset(coord_names), out_attrs is not attrs)
            STATS["miss"] += 1
        return out_vars, out_attrs, coord_names
    if plan is False:
        return _conv.decode_cf_variables(variables, attrs, **decode_kwargs)
    STATS["hit"] += 1
    var_plans, coord_names, pops = plan
    out_vars = {name: _replay(var_plan, variables[name]) for name, var_plan in var_plans}
    if pops:
        attrs = dict(attrs)
        del attrs["coordinates"]
    return out_vars, attrs, set(coord_names)
