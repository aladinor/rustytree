# Benchmarks

Standalone scripts for measuring rustytree. They are never run by CI or by
`pytest`, and they only read.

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
`docs/usage.md`): they are warm, with no snapshot fetch and the session's
connections already open. To make every open cold, set
`RUSTYTREE_NO_SESSION_CACHE=1`: each open then builds a new session and
fetches the snapshot again, though the one-off process costs are still paid
only by the first. Report every open time, and say whether the cache was on.
