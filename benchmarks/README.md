# Benchmarks

Standalone scripts for measuring rustytree. They are never run by CI or by
`pytest`. They only read, except `synthetic_tree.py`, which writes a local
store into the directory it is given.

## `open_store.py`: time an open

Opens an icechunk store on S3 with `xr.open_datatree(session.store,
engine="rustytree")` several times and prints the `Repository.open` time, each
open time, the node count, and the installed versions of rustytree, xarray,
icechunk and zarr. The defaults target the public, anonymous
`s3://nexrad-arco/KLOT` store in `us-east-1`.

```bash
# Run one mode per process, so the first open of each run is cold.
python benchmarks/open_store.py --mode default
python benchmarks/open_store.py --mode no-indexes   # create_default_indexes=False

# Add rustytree's per-span breakdown (printed to stderr, once per open):
RUSTYTREE_TIMING=1 python benchmarks/open_store.py --mode default

python benchmarks/open_store.py --help              # all options
```

Options: `--bucket`, `--prefix`, `--region`, `--anonymous/--no-anonymous`,
`--endpoint-url` (for an S3-compatible service), `--branch` (default `main`),
`--repeats` (default 4) and `--mode` (`default` or `no-indexes`).

With `RUSTYTREE_TIMING=1` each open prints four spans:

| Span | What it covers |
| --- | --- |
| `session build` | Looking up the session bytes `session.store` hands over in rustytree's session cache and, on a miss (or with `RUSTYTREE_NO_SESSION_CACHE` set), building a new session from them with `Session::from_bytes` (no network I/O; fetches land in the later spans) |
| `walk (metadata)` | The metadata walk over the groups and arrays being opened; on a new session it includes fetching the snapshot, on a cached one the snapshot is already in memory |
| `eager phase` | The parallel pre-fetch of the small values xarray reads at open (self-named 1-D coordinates, unless `lazy_indexes=True`) |
| `marshal` | Converting the walk result into Python objects |

The rest of an open time (open time minus the four spans) is xarray building
the `DataTree`: decoding, index construction, and the backend's Python code.

### Reading the numbers

Results depend on the network path to the bucket. A VPN or a home link can
dominate every span that touches S3, so compare runs made from the same
machine and network, and say which one you used when you report numbers.
The first open of a process is cold: rustytree has no live session for the
session bytes yet, so `session build` creates one, `walk (metadata)` fetches
the snapshot, and the open also pays one-off process costs such as starting
rustytree's runtime. The script takes one read-only session before the loop
and passes its `session.store` to every open, so opens 2 to N hand rustytree
equal session bytes and reuse the cached live session (see "Session cache" in
`docs/usage/tuning.md`): they are warm, with no snapshot fetch and the session's
connections already open. To make every open cold, set
`RUSTYTREE_NO_SESSION_CACHE=1`: each open then builds a new session and
fetches the snapshot again, though the one-off process costs are still paid
only by the first. Report every open time, and say whether the cache was on.

## `open_group_plan.py`: compare cold opens between two builds

Runs the same opens of the public `s3://nexrad-arco/KLOT` store (or of a
local store, `--store PATH`: an icechunk repository or a Zarr v3 directory)
under two (or more) Python interpreters, for example this checkout's build
and a build of `main` in another virtualenv, taking turns run by run. Every
open it times is cold: the first open of a fresh interpreter. Each run
starts one interpreter per build that times the repository open plus one
read-only session and a first `lazy_indexes=True` tree open (`cold_lazy`)
and, with `--default`, a second interpreter per build whose first open is a
default open (`cold_default`). Each process prints one JSON line; the
summary per build comes last: the minimum, first quartile, median and third
quartile of each cold open. `--fingerprint` instead prints a hash of each
build's tree structure (paths, variables, dims, dtypes, shapes, variable attributes,
the main encoding keys, coordinate and index names; no values) at a pinned
`--snapshot-id` (a local `--store` needs none), of the lazy open and, with
`--default`, of the default open, so two builds can be checked to give the
same tree. The fingerprint also records, from the tree's own objects rather
than copies, the class of the root, of each variable and its data, and of
each index, and whether each `LazyIndex` is loaded.

`--disable [LABEL=]plans` turns off, in the interpreter `LABEL` (or in all),
the decode plans through `rustytree._decode_plan`'s private `ENABLED`
switch, for an ablation; a build without that module runs as it is. It
turns off only the record and replay of decodes: the rest of the branch's
open path stays on (the walk's variable signatures, the variable setups
made once per signature, the group Dataset built from its coordinates), so
it is not `main`. Measure `main` with its own interpreter, through
`--python`. The plans change only the Python decode step of each group a
tree open replays; the network part of an open is the same with and
without them.

```bash
python benchmarks/open_group_plan.py --python new=.venv/bin/python \
    --python main=../main/.venv/bin/python --runs 8 --default --snapshot-id ID
python benchmarks/open_group_plan.py --python new=.venv/bin/python \
    --python main=../main/.venv/bin/python --fingerprint --default --snapshot-id ID
python benchmarks/open_group_plan.py --python new=.venv/bin/python \
    --python noplans=.venv/bin/python --disable noplans=plans --runs 10 \
    --default --snapshot-id ID
python benchmarks/open_group_plan.py --python new=.venv/bin/python \
    --python main=../main/.venv/bin/python --store /path/to/tree.zarr \
    --runs 5 --default
```

## `synthetic_tree.py`: a local store shaped like KLOT

Writes a local tree with the layout of `s3://nexrad-arco/KLOT`, for timing the
Python side of an open without the network: an empty root, top-level groups
that each hold a CF time `vcp_time` coordinate, scalar numeric and vlen string
coordinates and a 1-D variable, and under each of them sweep groups with 3-D
`(vcp_time, azimuth, range)` moments, `azimuth` and `range` dimension
coordinates and the other sweep variables, with KLOT's attributes (including
the base64 `_FillValue` wire form). The coordinates are written; the moments
are left unwritten, so the store stays small (about 11 MB as an Icechunk
repository and 23 MB as a Zarr directory at 185 groups).

```bash
# Writes /tmp/synth/tree185.zarr and /tmp/synth/tree185.icechunk (185 groups,
# as KLOT has: the root, 12 top-level groups and 172 sweeps).
python benchmarks/synthetic_tree.py --groups 185 --out /tmp/synth

# Time an open, one process per measurement so the first open is cold:
python -c '
import time, icechunk, xarray as xr
repo = icechunk.Repository.open(icechunk.local_filesystem_storage("/tmp/synth/tree185.icechunk"))
store = repo.readonly_session("main").store
for i in range(6):
    t = time.perf_counter()
    xr.open_datatree(store, engine="rustytree", lazy_indexes=True)
    print(f"open {i + 1}: {time.perf_counter() - t:.3f} s")
'
```

An existing `tree<N>.zarr` or `tree<N>.icechunk` in `--out` is deleted and
written again.

Options: `--groups` (default 185, at least 3), `--out` (required), `--kind`
(`zarr`, `icechunk` or `both`, the default), and the sizes `--ntime`
(default 4), `--nazimuth` (360) and `--nrange` (64).
