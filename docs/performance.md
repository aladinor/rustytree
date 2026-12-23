# Performance

The win profile depends on backend and workload:

- **icechunk on S3**: dominant win on metadata. icechunk's snapshot
  is fetched once and parsed in Rust; the per-group Python `SyncMixin`
  + GIL ping-pong of `engine="zarr"` is gone. The
  [KLOT measurements](#klot-measurements) are below.

- **vanilla Zarr v3 on object storage**: discovery walk runs
  concurrently in async; `engine="zarr"`'s sequential per-group open
  is the bottleneck we collapse.

- **Lazy chunk reads** (post-open data fetches) release the GIL, so
  concurrent loads from a thread pool overlap. One read that touches
  several chunks (`ds["x"].isel(time=slice(0, 64)).values`) fetches and
  decodes them in parallel on rustytree's runtime, up to 32 chunks in
  flight and one decode per logical CPU (at most 16) at once per read, so a
  single read is no longer limited to one core (#97). Those limits are
  fixed. `max_concurrency=` bounds group discovery during the open and
  how many eager coordinate pre-fetches run at once; it does not bound the
  per-group metadata requests of the open, lazy reads after the open, nor
  the chunks within one read. On a local store every file operation runs on
  one of at most 64 threads, a fixed cap (#146). A read of one chunk runs on
  the calling thread, except that a shard read inner chunk by inner chunk is
  decoded on the decode threads, also when it is the only chunk touched
  (#210).

A formal benchmark suite (with reproducible methodology, p95 timings,
and side-by-side `engine="zarr"` baselines) is planned as a follow-up.

## KLOT measurements

Headline measurements against `s3://nexrad-arco/KLOT` (anonymous
radar DataTree; measured when the tree had 107 nodes, and the store
keeps growing: 185 nodes as of 2026-11-29) via the public-API entrypoint
`xr.open_datatree(session.store, engine="rustytree", ...)`. Cold-
cache from a US-East home connection unless noted. These figures are
network-bound. The full-tree ~2.0 s is from a release build (PR #19);
the builds behind the glob and single-Dataset figures (PRs #25 and #22)
were not recorded, and the `engine="zarr"` column runs no rustytree
code. To reproduce an open timing, run `benchmarks/open_store.py` (see
`benchmarks/README.md`);
set `RUSTYTREE_TIMING=1` for the per-span breakdown.

| Workload | `engine="rustytree"` | `engine="zarr"` | Speedup |
| --- | --- | --- | --- |
| Full tree (107 nodes when measured) | ~2.0 s | ~50 s | **~25×** |
| Glob `/*/sweep_0` (15 matched) | ~1.4 s | n/a* | — |
| Single-Dataset `open_dataset(group="/VCP-12/sweep_0")` | ~1.3 s | n/a* | — |

\* Glob filtering and non-recursive single-Dataset opens are
rustytree-specific surface (xarray PR #11302's glob support is
not yet upstream); the comparison is against the full-tree open
that would otherwise be required.

## Session cache

Opening an icechunk `session.store` (or a `Session`) hands rustytree the
session's serialized bytes, which carry the snapshot id and storage
configuration but no fetched snapshot, manifests or connections. To avoid
fetching the snapshot again on every open, rustytree keeps the live Rust-side
sessions it builds in a process-wide cache keyed by those exact bytes:

- Opening the same session again in the same process reuses the live session,
  so the metadata walk skips the snapshot fetch and reuses warm connections and
  icechunk's asset cache. Reviving a pickled array handle (see
  [Distributed compute](usage/dask.md#distributed-compute-daskdistributed--coiled))
  goes through the same cache.
- Up to **8** sessions are kept; the least recently used one is dropped when a
  ninth is opened.
- Sessions with equal bytes share one live session. Separate
  `Repository.open` calls of the same snapshot usually serialize identically,
  but can differ (for example for a repository with several virtual chunk
  containers); each such session then gets its own entry and gains nothing
  from the cache, which stays bounded at 8 entries either way. Sessions taken
  from one already-open `Repository` object serialize identically, so opening
  the repository once and calling `readonly_session(...)` on it for each open
  keeps the cache effective, also for such repositories:

  ```python
  import icechunk
  import xarray as xr

  storage = icechunk.s3_storage(
      bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
  )
  repo = icechunk.Repository.open(storage)  # open the repository once
  tree1 = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
  # same bytes as tree1's session, so this reuses its live session
  tree2 = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
  ```
- A different snapshot, branch tip or credentials configuration is a different
  entry, so a session opened with new credentials is never served from an old
  one. Refreshable credentials keep refreshing inside a cached session.
  rustytree only reads through cached sessions.
- Set the environment variable `RUSTYTREE_NO_SESSION_CACHE` (to any value) to
  bypass the cache: every open then builds a fresh session.
- Call `rustytree.clear_session_cache()` to drop every cached session. Arrays
  already opened keep their own reference to their session.

```python
import icechunk
import rustytree
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")

tree1 = xr.open_datatree(session.store, engine="rustytree")  # fetches the snapshot
tree2 = xr.open_datatree(session.store, engine="rustytree")  # reuses the live session
rustytree.clear_session_cache()                               # next open starts cold
```

Like the tokio runtimes, cached sessions are not fork-safe: a process forked
after an open must not reuse them (use the `spawn` start-method, see
[Distributed compute](usage/dask.md#distributed-compute-daskdistributed--coiled)).

## Timing an open (`RUSTYTREE_TIMING`)

Set the environment variable `RUSTYTREE_TIMING` (to any value) to have
each open print where its time went to stderr, one line per span in the
form `[rustytree timing] <span>: <seconds>s`:

```bash
RUSTYTREE_TIMING=1 python my_open_script.py
```

| Span | What it covers |
| --- | --- |
| `session build` | Looking up the session in rustytree's session cache and, on a miss (or with `RUSTYTREE_NO_SESSION_CACHE` set), building a new one with `Session::from_bytes` (only for an icechunk `Session` or `session.store` input; no network I/O) |
| `walk (metadata)` | The metadata walk over the groups and arrays being opened; on a new session it includes fetching the snapshot (see [Session cache](#session-cache)) |
| `eager phase` | The parallel pre-fetch of the small values xarray reads at open (self-named 1-D coordinates, unless `lazy_indexes=True`) |
| `marshal` | Converting the walk result into Python objects |

The variable is read once per process, the first time an open reaches a
span, and cached; changing it later in the same process has no effect.
A line that cannot be written (stderr closed or a broken pipe) is
dropped and never fails the open. When the variable is unset nothing
is printed and opens behave as before. An `open_datatree(group=...)` subtree
open walks each ancestor group in the same call (unless
`include_ancestor_coords=False`), so it prints one set of spans. `benchmarks/open_store.py` times repeated opens of a
store on S3; see `benchmarks/README.md`.

## Logging Icechunk requests (`RUSTYTREE_LOG`)

rustytree links its own copy of Icechunk, so the requests it makes do not
appear in the Icechunk Python package's `ICECHUNK_LOG` output. Set
`RUSTYTREE_LOG` to have rustytree print Icechunk's events to stderr:

```bash
RUSTYTREE_LOG=icechunk=debug python my_open_script.py
```

`icechunk=debug` shows the repository file, snapshot and manifest fetches.
Chunk fetches are logged at TRACE, so seeing them needs `icechunk=trace`.

When `RUSTYTREE_LOG` is unset or empty, `ICECHUNK_LOG` is used instead, so
`ICECHUNK_LOG=icechunk=debug` alone shows the requests of both packages. To
keep `ICECHUNK_LOG` for the Icechunk Python package but silence rustytree,
set `RUSTYTREE_LOG=off`. The rules below govern rustytree's output only: the
Icechunk Python package reads `ICECHUNK_LOG` through its own filter, which
applies a bare level to every crate, so on the usual `session.store` path
`ICECHUNK_LOG=debug` or `ICECHUNK_LOG=trace` makes that package print AWS
SDK lines, including custom header values and, depending on its AWS SDK
version, the session token. When the
output may be shared, prefer `RUSTYTREE_LOG`, or `ICECHUNK_LOG=icechunk=<level>`.

**Accepted values.** The value is a comma-separated list of entries; each
entry is trimmed, and an empty entry (a trailing or doubled comma) is
skipped. Every other entry must be one of:

- a level: `off`, `error`, `warn`, `info`, `debug` or `trace`, in any case.
  At most one per value (`debug,trace` is invalid).
- `target=level`, where `level` is one of those words and `target` is a Rust
  path: one or more identifiers (letters, digits and `_`, not starting with a
  digit) joined by `::`, such as `icechunk`, `icechunk::asset_manager` or
  `aws_sigv4`. Each target at most once per value.

Anything else makes the whole value invalid: an empty target (`=trace`), a
word that is not a level (a misspelled level such as `debgu`, a bare target
such as `icechunk`, or a number), whitespace inside an entry
(`icechunk =debug`), more than one `=`, or the span and field directives of
`tracing-subscriber`'s `EnvFilter` (`[`, `]`, `{`, `}`). An invalid value
prints one line naming the variable and the reason to stderr, and logging
stays off; the open still succeeds. Icechunk's documented forms
(`icechunk=info`, `trace`, `icechunk=trace`,
`debug,icechunk=trace,rustls=info,h2=info,hyper=info`) are all valid.

**Which crates are logged.** A target applies to its own events and to
those of its `::` sub-paths, never to a crate whose name merely starts with
it: `aws=trace` enables a crate named `aws` only, not `aws_sigv4`, and
`aws_smithy_runtime=debug` does not enable `aws_smithy_runtime_api`. Two
names are special:

- `icechunk` stands for the Icechunk family: `icechunk` and every crate
  whose name starts with `icechunk_` (`icechunk_s3`, `icechunk_storage`, ...).
- `rustytree` is an alias for rustytree's own target, `_rustytree` (the name
  the compiled library is built under).

A bare level applies only to those two: `RUSTYTREE_LOG=trace` means
`icechunk=trace,rustytree=trace` and nothing else, and the same holds for a
bare level in `ICECHUNK_LOG` as far as rustytree's output goes. The Icechunk
Python package applies a bare `ICECHUNK_LOG` level to every crate, so its
own lines can include custom header values and, depending on its AWS SDK
version, the session token; prefer
`RUSTYTREE_LOG`, or `ICECHUNK_LOG=icechunk=<level>`, when the output may be
shared. A level written for one of them by name wins
over the bare level (`debug,icechunk=trace` logs Icechunk at `trace`). When
several entries apply to an event, the one with the longest target decides,
so `trace,icechunk::asset_manager=info` or `icechunk=debug,icechunk_s3=off`
narrow one part of Icechunk. Any other crate is logged only when the value
names it, for example `aws_config=debug` or `hyper_util=debug`; rustytree
then prints whatever that crate emits. Name such a crate only on purpose:
the AWS SDK and HTTP crates can print credentials, such as the values of
custom headers passed with
`icechunk.s3_storage(headers=..., read_headers=..., write_headers=...)`,
which appear in the span context of their events. The AWS SDK crates linked
since the Icechunk 2.4 bump print the session token of a signed request
(`aws_sigv4` at `trace`) and an ECS/EKS container authorization token
(`aws_config` at `warn`) as a length only, where earlier versions printed
the values; that redaction is the SDK's, not rustytree's, and other crates
or later versions may differ. Do not share such output.

To diagnose a slow or stalled request on S3, name the crates that report
attempts, retries and connections next to Icechunk's own events:

```bash
# Prints AWS SDK and connection-pool lines too; they include request details
# such as the access key id, and can include credentials. Do not share.
RUSTYTREE_LOG=icechunk=trace,aws_smithy_runtime=debug,hyper_util=debug python my_open_script.py
```

The variable is read once per process, when rustytree's compiled extension
is first loaded (the first open, or the first array unpickled on a dask
worker); changing it later has no effect. A value that cannot be parsed
prints one line naming the variable to stderr and leaves logging off; the
open still succeeds. When neither variable is set (or both are empty),
nothing is installed and nothing is printed. A log line that cannot be
written (stderr closed or a broken pipe) is dropped. rustytree adds no
fields to the lines it prints. `RUSTYTREE_TIMING` is separate and unchanged.
