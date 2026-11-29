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
| `session build` | Rebuilding the icechunk session from the bytes `session.store` hands over (no network I/O; fetches land in the later spans) |
| `walk (metadata)` | The metadata walk over the groups and arrays being opened |
| `eager phase` | The parallel pre-fetch of the small values xarray reads at open (self-named 1-D coordinates and `object`-dtype scalars) |
| `marshal` | Converting the walk result into Python objects |

The rest of an open time (open time minus the four spans) is xarray building
the `DataTree`: decoding, index construction, and the backend's Python code.

### Reading the numbers

Results depend on the network path to the bucket. A VPN or a home link can
dominate every span that touches S3, so compare runs made from the same
machine and network, and say which one you used when you report numbers.
The first open of a process is the cold one: it also pays one-off process
costs such as starting rustytree's runtime. Whether later opens in the same
process are warmer depends on the rustytree version and its session cache,
so report every open time rather than only the first or only the later ones.
