"""Dump a canonical description of an opened DataTree, and diff two dumps.

Used to check that an open-path change leaves the result identical (issue
#119, P2 and P5). The description covers, per node: node attrs and encoding,
the order, names, dims, dtypes, shapes, attrs and encodings of the node's own
variables, which are coordinates, the inherited coordinates
(``inherit=True`` and ``"all_coords"``), each index's type and coordinate
names, whether each variable is in memory, the chain of array wrapper types
around each variable's data, and, after the open has been described, the
values of every coordinate and of every variable of at most ``--max-values``
elements. Never run by CI or ``pytest``.

Usage::

    python benchmarks/tree_fingerprint.py dump STORE OUT.pkl [--engine E] [--lazy]
    python benchmarks/tree_fingerprint.py diff A.pkl B.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
from typing import Any

import numpy as np


def _wrappers(data: Any) -> list[str]:
    chain = []
    seen = 0
    while data is not None and seen < 12:
        chain.append(type(data).__name__)
        nxt = getattr(data, "array", None)
        if nxt is None or nxt is data or isinstance(data, np.ndarray):
            break
        if type(data).__name__ in ("PandasIndexingAdapter", "_LazyIndexingAdapter"):
            break
        data = nxt
        seen += 1
    return chain


def _enc(enc: dict) -> dict:
    out = {}
    for k, v in enc.items():
        if k == "source":
            continue
        out[k] = repr(v)
    return out


def describe(dt, max_values: int) -> dict:
    nodes = {}
    for node in dt.subtree:
        ds_own = node.to_dataset(inherit=False)
        ds_inh = node.to_dataset(inherit=True)
        ds_all = node.to_dataset(inherit="all_coords")
        d = {
            "attrs": repr(dict(node.attrs)),
            "encoding": _enc(dict(node.encoding)),
            "order": list(ds_own.variables),
            "coords": sorted(map(str, ds_own.coords)),
            "inherited": sorted(map(str, ds_inh.coords)),
            "all_coords": sorted(map(str, ds_all.coords)),
            "dims_inh": dict(ds_inh.sizes),
            "indexes": {str(k): (type(v).__name__,) for k, v in ds_inh.xindexes.items()},
            "vars": {},
        }
        for name, var in ds_own.variables.items():
            d["vars"][str(name)] = {
                "type": type(var).__name__,
                "dims": var.dims,
                "dtype": repr(var.dtype),
                "shape": var.shape,
                "attrs": repr(dict(var.attrs)),
                "encoding": _enc(var.encoding),
                "in_memory": var._in_memory,
                "wrappers": _wrappers(var._data),
            }
        nodes[node.path] = d
    if max_values < 0:
        return nodes
    # Values last, so the reads above saw the state right after the open.
    for node in dt.subtree:
        ds_own = node.to_dataset(inherit=False)
        for name, var in ds_own.variables.items():
            if name in ds_own.coords or var.size <= max_values:
                vals = np.asarray(var.values)
                nodes[node.path]["vars"][str(name)]["values"] = (repr(vals.dtype), vals.tolist())
    return nodes


def diff(a: dict, b: dict, label_a: str = "A", label_b: str = "B", limit: int = 40) -> int:
    n = 0

    def report(msg: str) -> None:
        nonlocal n
        n += 1
        if n <= limit:
            print(msg)

    for p in sorted(set(a) | set(b)):
        if p not in a or p not in b:
            report(f"{p}: node only in {label_a if p in a else label_b}")
            continue
        na, nb = a[p], b[p]
        for k in sorted(set(na) | set(nb)):
            if k == "vars":
                continue
            if na.get(k) != nb.get(k):
                report(f"{p} [{k}]: {na.get(k)!r} != {nb.get(k)!r}")
        for v in sorted(set(na["vars"]) | set(nb["vars"])):
            va, vb = na["vars"].get(v), nb["vars"].get(v)
            if va is None or vb is None:
                report(f"{p}/{v}: only in {label_a if va else label_b}")
                continue
            for k in sorted(set(va) | set(vb)):
                if k == "values":
                    xa, xb = va.get(k), vb.get(k)
                    same = (
                        xa is not None
                        and xb is not None
                        and xa[0] == xb[0]
                        and (
                            np.array_equal(
                                np.asarray(xa[1], dtype=object), np.asarray(xb[1], dtype=object)
                            )
                            or np.array_equal(np.asarray(xa[1]), np.asarray(xb[1]), equal_nan=True)
                        )
                    )
                    if not same and (xa is not None or xb is not None):
                        report(f"{p}/{v} [values] differ: {str(xa)[:80]} != {str(xb)[:80]}")
                elif va.get(k) != vb.get(k):
                    report(f"{p}/{v} [{k}]: {va.get(k)!r} != {vb.get(k)!r}")
    print(f"{n} difference(s)")
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("store")
    d.add_argument("out")
    d.add_argument("--engine", default="rustytree")
    d.add_argument("--lazy", action="store_true")
    d.add_argument("--max-values", type=int, default=2000)
    d.add_argument("--group", default=None)
    d.add_argument("--no-default-indexes", action="store_true")
    d.add_argument("--kw", default=None, help="extra open_datatree kwargs as JSON")
    df = sub.add_parser("diff")
    df.add_argument("a")
    df.add_argument("b")
    a = p.parse_args(argv)
    if a.cmd == "diff":
        da, db = pickle.load(open(a.a, "rb")), pickle.load(open(a.b, "rb"))
        sys.exit(1 if diff(da, db, a.a, a.b) else 0)

    import xarray as xr

    if a.store.endswith(".icechunk"):
        import icechunk

        repo = icechunk.Repository.open(icechunk.local_filesystem_storage(a.store))
        source = repo.readonly_session(branch="main").store
    else:
        source = a.store
    kwargs: dict = {"engine": a.engine}
    if a.lazy:
        kwargs["lazy_indexes"] = True
    if a.engine == "zarr":
        kwargs["consolidated"] = False
    if a.group:
        kwargs["group"] = a.group
    if a.no_default_indexes:
        kwargs["create_default_indexes"] = False
    if a.kw:
        import json

        kwargs.update(json.loads(a.kw))
    dt = xr.open_datatree(source, **kwargs)
    pickle.dump(describe(dt, a.max_values), open(a.out, "wb"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
