"""Compare cold tree opens of the public KLOT store between rustytree builds.

Made for the per-open speedup of the group decode plans
(`rustytree._decode_plan`): run the same opens under several Python
interpreters, for example one with the build under test and one with a
baseline build, and compare their times and the trees they give. Every open
timed is cold: the first open of a fresh interpreter.

``--disable plans`` turns the plans off in a variant, by the module's private
``ENABLED`` switch, for an ablation; a build whose rustytree lacks that
module runs unchanged. It turns off only the record and replay of decodes:
the rest of the branch's code path stays on (the variable signatures of the
walk, the per-signature variable setups, the group Dataset built from its
coordinates), so a ``--disable plans`` run is not ``main``. Measure ``main``
with its own interpreter, through ``--python``.

Each run starts one fresh interpreter per interpreter given, which opens the
repository anonymously and read-only and times, separately:

- ``repo_session``: ``icechunk.Repository.open`` plus one read-only session;
- ``cold_lazy``: the first ``xr.open_datatree(session.store,
  engine="rustytree", chunks=None, lazy_indexes=True)`` of the process.

With ``--default``, each run also starts a second fresh interpreter per
interpreter given, which times ``cold_default``: an open without
``lazy_indexes`` as the first open of its process.

Each process prints one JSON line with its times, the node count and the
total variable count; the interpreters take turns run by run (the order
flips every run). The summary per interpreter comes last: the minimum, first
quartile, median and third quartile of each cold open, and of
``repo_session``.

``--store PATH`` opens a local store instead of the S3 repository: an
icechunk repository (a directory holding ``snapshots``), opened like the S3
one, or a Zarr v3 directory, opened by path (no ``repo_session``).

``--fingerprint`` instead prints, per interpreter, a hash of the tree's
structure at a pinned snapshot (``--snapshot-id``; a ``--store`` needs none),
of the lazy open and, with ``--default``, of the default open too: for
every node its path, and for each variable its name, dims, dtype, shape,
sorted attributes, the encoding keys listed in `ENCODING_KEYS`, plus the
node's coordinate names and its index names and classes; and, read off the
tree's own objects rather than copies (the ``DataTree.dataset`` view,
inherited coordinates included), the class of the root, each variable's
class and data class, and each index's class and, for a `LazyIndex`,
whether it is loaded. No values are read. Both opens run in one process:
the fingerprint is not timed.

Reads only; writes nothing but stdout. Never run by CI or ``pytest``.

Example::

    python benchmarks/open_group_plan.py --python new=.venv/bin/python \\
        --python main=.venv-main/bin/python --runs 8 --default \\
        --snapshot-id 9JHRY6CP5T3DQP6K861G
    python benchmarks/open_group_plan.py --python new=.venv/bin/python \\
        --python noplans=.venv/bin/python --disable noplans=plans --runs 10
    python benchmarks/open_group_plan.py --python new=.venv/bin/python \\
        --python main=.venv-main/bin/python --fingerprint --default \\
        --snapshot-id 9JHRY6CP5T3DQP6K861G
    python benchmarks/open_group_plan.py --python new=.venv/bin/python \\
        --store /path/to/tree.zarr --runs 5 --default
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

#: The timings a run reports, in seconds: each open is the first of its
#: process.
TIMINGS = ("repo_session", "cold_lazy", "cold_default")

#: What ``--disable`` can turn off: the module whose ``ENABLED`` it sets False.
SWITCHES = {
    "plans": "rustytree._decode_plan",
}

#: The encoding keys the fingerprint includes.
ENCODING_KEYS = (
    "dtype",
    "units",
    "calendar",
    "_FillValue",
    "missing_value",
    "scale_factor",
    "add_offset",
    "coordinates",
    "chunks",
    "preferred_chunks",
    "shards",
    "compressors",
    "filters",
    "serializer",
    "fill_value",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters
    ----------
    argv
        Arguments to parse; ``None`` reads ``sys.argv``.

    Returns
    -------
    argparse.Namespace
        The parsed options.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Time cold tree opens of an icechunk store on S3 (or a local store) under "
            "several interpreters, or compare the trees they give (--fingerprint). "
            "Read-only."
        ),
    )
    parser.add_argument(
        "--python",
        action="append",
        default=[],
        metavar="[LABEL=]PATH",
        help="An interpreter to run; repeat for each (at least one)",
    )
    parser.add_argument(
        "--disable",
        action="append",
        default=[],
        metavar="[LABEL=]NAMES",
        help=(
            "Comma-separated speedups to turn off (" + ", ".join(SWITCHES) + ") in the "
            "interpreter LABEL, or in every interpreter without LABEL; repeatable"
        ),
    )
    parser.add_argument("--runs", type=int, default=8, help="Runs per interpreter (default: 8)")
    parser.add_argument(
        "--default",
        action="store_true",
        help=(
            "Also time an open without lazy_indexes in each run, as the first open "
            "of a process of its own"
        ),
    )
    parser.add_argument(
        "--fingerprint",
        action="store_true",
        help="Print each interpreter's tree fingerprint instead of timing",
    )
    parser.add_argument("--snapshot-id", help="Open this snapshot instead of --branch")
    parser.add_argument("--branch", default="main", help="Branch to open (default: main)")
    parser.add_argument("--bucket", default="nexrad-arco", help="S3 bucket (default: nexrad-arco)")
    parser.add_argument("--prefix", default="KLOT", help="Repository prefix (default: KLOT)")
    parser.add_argument("--region", default="us-east-1", help="S3 region (default: us-east-1)")
    parser.add_argument(
        "--store",
        metavar="PATH",
        help=(
            "A local icechunk repository or Zarr v3 directory to open instead of the S3 repository"
        ),
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--child-open", choices=("lazy", "default"), default="lazy", help=argparse.SUPPRESS
    )
    parser.add_argument("--child-disable", default="", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


# -- child: one fresh interpreter ---------------------------------------------


def _is_local_zarr(args: argparse.Namespace) -> bool:
    """Whether ``--store`` is a Zarr directory (not an icechunk repository)."""
    return args.store is not None and not (Path(args.store) / "snapshots").is_dir()


def _open_repository(args: argparse.Namespace) -> Any:
    """The icechunk repository to open, or None for a local Zarr directory."""
    if _is_local_zarr(args):
        return None
    import icechunk

    if args.store is not None:
        storage = icechunk.local_filesystem_storage(args.store)
    else:
        storage = icechunk.s3_storage(
            bucket=args.bucket, prefix=args.prefix, region=args.region, anonymous=True
        )
    return icechunk.Repository.open(storage)


def _session_store(repo: Any, args: argparse.Namespace) -> Any:
    if repo is None:
        return args.store
    if args.snapshot_id:
        return repo.readonly_session(snapshot_id=args.snapshot_id).store
    return repo.readonly_session(args.branch).store


def _counts(tree: Any) -> tuple[int, int]:
    nodes = list(tree.subtree)
    return len(nodes), sum(len(node.to_dataset(inherit=False).variables) for node in nodes)


def _plain(value: Any) -> Any:
    """``value`` as a JSON-friendly, process-independent value."""
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and value != value:
        return "nan"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _live_objects(node: Any) -> dict[str, Any]:
    """The classes of the objects ``node`` holds or inherits, read through the
    ``DataTree.dataset`` view, which copies nothing (`to_dataset` would remake
    each indexed coordinate from its index)."""
    view = node.dataset
    return {
        "variables": [
            [str(name), type(var).__name__, type(var._data).__name__]
            for name, var in view.variables.items()
        ],
        "indexes": [
            [str(name), type(index).__name__, getattr(index, "loaded", None)]
            for name, index in view.xindexes.items()
        ],
    }


def _fingerprint(tree: Any) -> dict[str, Any]:
    """A stable hash of the structure of ``tree`` (no values read)."""
    nodes: list[dict[str, Any]] = [{"root_class": type(tree).__name__}]
    for node in sorted(tree.subtree, key=lambda n: n.path):
        live = _live_objects(node)
        ds = node.to_dataset(inherit=False)
        nodes.append(
            {
                "path": node.path,
                "live": live,
                "vars": [
                    {
                        "name": str(name),
                        "dims": list(var.dims),
                        "dtype": str(var.dtype),
                        "shape": list(var.shape),
                        "attrs": _plain(dict(var.attrs)),
                        "encoding": _plain(
                            {k: var.encoding[k] for k in ENCODING_KEYS if k in var.encoding}
                        ),
                    }
                    for name, var in ds.variables.items()
                ],
                "coords": sorted(str(name) for name in ds.coords),
                "indexes": sorted(
                    f"{name}:{type(index).__name__}" for name, index in ds.xindexes.items()
                ),
            }
        )
    blob = json.dumps(nodes, sort_keys=True).encode()
    return {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "nodes": len(nodes) - 1,
        "variables": sum(len(n["vars"]) for n in nodes[1:]),
        "index_classes": sorted(
            {f"{index[1]}:{index[2]}" for n in nodes[1:] for index in n["live"]["indexes"]}
        ),
    }


def _disable(names: str) -> list[str]:
    """Set ``ENABLED = False`` in the module of each switch in ``names``
    (comma-separated) that this rustytree has; return those it had."""
    import importlib

    applied = []
    for name in filter(None, names.split(",")):
        try:
            module = importlib.import_module(SWITCHES[name])
        except ImportError:
            continue
        if hasattr(module, "ENABLED"):
            module.ENABLED = False
            applied.append(name)
    return applied


def child(args: argparse.Namespace) -> dict[str, Any]:
    """The work of one process: one cold open (``--child-open``), or the
    fingerprints."""
    import xarray as xr

    import rustytree

    def open_tree(store: Any, **kwargs: Any) -> Any:
        return xr.open_datatree(store, engine="rustytree", chunks=None, **kwargs)

    result: dict[str, Any] = {"python": sys.executable, "rustytree": rustytree.__file__}
    result["disabled"] = _disable(args.child_disable)
    start = time.perf_counter()
    repo = _open_repository(args)
    store = _session_store(repo, args)
    if repo is not None:
        result["repo_session"] = time.perf_counter() - start
    if args.fingerprint:
        result.update(_fingerprint(open_tree(store, lazy_indexes=True)))
        if args.default:
            default = _fingerprint(open_tree(_session_store(repo, args)))
            result["default_sha256"] = default["sha256"]
            result["default_index_classes"] = default["index_classes"]
        return result

    lazy = args.child_open == "lazy"
    start = time.perf_counter()
    tree = open_tree(store, lazy_indexes=True) if lazy else open_tree(store)
    result["cold_lazy" if lazy else "cold_default"] = time.perf_counter() - start
    result["nodes"], result["variables"] = _counts(tree)
    return result


# -- parent: start the runs and summarise -------------------------------------


def _interpreters(specs: list[str]) -> list[tuple[str, str]]:
    out = []
    for i, spec in enumerate(specs):
        label, sep, path = spec.partition("=")
        out.append((label, path) if sep else (f"python{i + 1}", spec))
    return out


def _disabled_by_label(specs: list[str], labels: list[str]) -> dict[str, str]:
    """The ``--disable`` options as comma-separated switch names per label."""
    out: dict[str, list[str]] = {label: [] for label in labels}
    for spec in specs:
        label, sep, names = spec.rpartition("=")
        targets = [label] if sep else labels
        for target in targets:
            if target not in out:
                raise SystemExit(f"--disable {spec!r}: no interpreter labelled {target!r}")
            for name in filter(None, names.split(",")):
                if name not in SWITCHES:
                    raise SystemExit(f"--disable {spec!r}: unknown switch {name!r}")
                out[target].append(name)
    return {label: ",".join(names) for label, names in out.items()}


def _child_argv(
    python: str, args: argparse.Namespace, disable: str = "", open_: str = "lazy"
) -> list[str]:
    argv = [python, __file__, "--child", "--bucket", args.bucket, "--prefix", args.prefix]
    if disable:
        argv += ["--child-disable", disable]
    argv += ["--region", args.region, "--branch", args.branch, "--child-open", open_]
    if args.snapshot_id:
        argv += ["--snapshot-id", args.snapshot_id]
    if args.store is not None:
        argv += ["--store", str(Path(args.store).resolve())]
    if args.default:
        argv.append("--default")
    if args.fingerprint:
        argv.append("--fingerprint")
    return argv


def _run_child(
    label: str, python: str, args: argparse.Namespace, disable: str = "", open_: str = "lazy"
) -> dict[str, Any]:
    proc = subprocess.run(
        _child_argv(python, args, disable, open_), capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise SystemExit(f"{label}: run failed ({proc.returncode}):\n{proc.stderr}")
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result["label"] = label
    return result


def _quartiles(values: list[float]) -> tuple[float, float, float, float]:
    """The minimum, first quartile, median and third quartile of ``values``
    (``statistics.quantiles``, inclusive method)."""
    if len(values) == 1:
        return (values[0],) * 4
    q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return min(values), q1, median, q3


def _summary(results: list[dict[str, Any]], labels: list[str]) -> None:
    print("\nsummary (seconds, every open the first of its process): min / q1 / median / q3")
    for label in labels:
        runs = [r for r in results if r["label"] == label]
        print(f"  {label}:")
        for key in TIMINGS:
            values = [r[key] for r in runs if key in r]
            if values:
                stats = " / ".join(f"{v:.3f}" for v in _quartiles(values))
                print(f"    {key} (n={len(values)}): {stats}")


def main(argv: list[str] | None = None) -> None:
    """Run the comparison the command line asks for."""
    args = parse_args(argv)
    if args.child:
        print(json.dumps(child(args)))
        return
    interpreters = _interpreters(args.python)
    if not interpreters:
        raise SystemExit("give at least one --python")
    disabled = _disabled_by_label(args.disable, [label for label, _ in interpreters])
    if args.fingerprint:
        if not args.snapshot_id and args.store is None:
            raise SystemExit("--fingerprint needs --snapshot-id (or a local --store)")
        results = [
            _run_child(label, python, args, disabled[label]) for label, python in interpreters
        ]
        for result in results:
            print(json.dumps(result))
        differ = False
        # Only the hashes that were computed: `default_sha256` needs --default.
        for key in ("sha256", "default_sha256"):
            hashes = {result.get(key) for result in results}
            if hashes == {None}:
                continue
            verdict = "match" if len(hashes) == 1 else "DIFFER"
            differ = differ or len(hashes) != 1
            print(f"\n{key}: fingerprints {verdict} at {args.snapshot_id or args.store}")
        if differ:
            raise SystemExit(1)
        return
    opens = ("lazy", "default") if args.default else ("lazy",)
    results = []
    for run in range(args.runs):
        order = interpreters if run % 2 == 0 else interpreters[::-1]
        for open_ in opens:
            for label, python in order:
                result = _run_child(label, python, args, disabled[label], open_)
                result["run"] = run
                print(json.dumps(result), flush=True)
                results.append(result)
    _summary(results, [label for label, _ in interpreters])


if __name__ == "__main__":
    main()
