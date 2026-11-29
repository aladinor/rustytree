"""Time ``xr.open_datatree(engine="rustytree")`` against an icechunk store on S3.

A standalone, read-only benchmark for the open path (issue #104). It opens the
repository, takes one read-only session on ``--branch`` and opens the tree
``--repeats`` times through ``session.store``, printing each time. Run one
``--mode`` per process so the first open is cold. Set ``RUSTYTREE_TIMING=1``
to add rustytree's per-span breakdown (printed to stderr) to every open.

Never run by CI or ``pytest``; see ``benchmarks/README.md``.

Example::

    RUSTYTREE_TIMING=1 python benchmarks/open_store.py --mode default
"""

from __future__ import annotations

import argparse
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any

#: Distribution names whose installed versions are printed with the results.
PACKAGES = ("rustytree-xarray", "xarray", "icechunk", "zarr")

#: ``--mode`` value -> extra keyword arguments for ``xr.open_datatree``.
MODES: dict[str, dict[str, Any]] = {
    "default": {},
    "no-indexes": {"create_default_indexes": False},
}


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
            "Time xr.open_datatree(engine='rustytree') on an icechunk store on S3. "
            "Read-only. Run one --mode per process so the first open is cold; set "
            "RUSTYTREE_TIMING=1 for the per-span breakdown."
        ),
    )
    parser.add_argument("--bucket", default="nexrad-arco", help="S3 bucket (default: %(default)s)")
    parser.add_argument("--prefix", default="KLOT", help="Repository prefix (default: %(default)s)")
    parser.add_argument("--region", default="us-east-1", help="S3 region (default: %(default)s)")
    parser.add_argument(
        "--anonymous",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use unsigned (anonymous) requests (default: %(default)s)",
    )
    parser.add_argument(
        "--endpoint-url", default=None, help="S3-compatible endpoint URL (default: AWS)"
    )
    parser.add_argument("--branch", default="main", help="Branch to open (default: %(default)s)")
    parser.add_argument(
        "--repeats", type=int, default=4, help="Number of opens to time (default: %(default)s)"
    )
    parser.add_argument(
        "--mode",
        choices=sorted(MODES),
        default="default",
        help=(
            "default: plain open; no-indexes: create_default_indexes=False (default: %(default)s)"
        ),
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    return args


def installed_versions() -> dict[str, str]:
    """Return the installed version of each package in :data:`PACKAGES`.

    Returns
    -------
    dict[str, str]
        Distribution name to version, or ``"not installed"``.
    """
    out: dict[str, str] = {}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def main(argv: list[str] | None = None) -> None:
    """Run the benchmark and print the results.

    Parameters
    ----------
    argv
        Arguments to parse; ``None`` reads ``sys.argv``.
    """
    args = parse_args(argv)
    # Imported here so `--help` works without opening anything.
    import icechunk
    import xarray as xr

    for name, ver in installed_versions().items():
        print(f"{name}: {ver}")
    print(
        f"store: s3://{args.bucket}/{args.prefix} region={args.region} "
        f"anonymous={args.anonymous} endpoint_url={args.endpoint_url} "
        f"branch={args.branch} mode={args.mode}",
        flush=True,
    )

    storage = icechunk.s3_storage(
        bucket=args.bucket,
        prefix=args.prefix,
        region=args.region,
        anonymous=args.anonymous,
        endpoint_url=args.endpoint_url,
    )
    start = time.perf_counter()
    repo = icechunk.Repository.open(storage)
    print(f"Repository.open: {time.perf_counter() - start:.3f}s", flush=True)

    session = repo.readonly_session(branch=args.branch)
    open_kwargs = MODES[args.mode]
    for i in range(1, args.repeats + 1):
        start = time.perf_counter()
        tree = xr.open_datatree(session.store, engine="rustytree", **open_kwargs)
        elapsed = time.perf_counter() - start
        n_nodes = sum(1 for _ in tree.subtree)
        print(f"open {i}: {elapsed:.3f}s ({n_nodes} nodes)", flush=True)


if __name__ == "__main__":
    main()
