# Performance

## KLOT measurements

Headline measurements against `s3://nexrad-arco/KLOT` (anonymous
radar DataTree; measured when the tree had 107 nodes, and the store
keeps growing: 185 nodes as of 2026-11-29) via the public-API entrypoint
`xr.open_datatree(session.store, engine="rustytree", ...)`. Cold-
cache from a US-East home connection unless noted.

| Workload | `engine="rustytree"` | `engine="zarr"` | Speedup |
| --- | --- | --- | --- |
| Full tree (107 nodes when measured) | ~2.0 s | ~50 s | **~25×** |
| Glob `/*/sweep_0` (15 matched) | ~1.4 s | n/a* | — |
| Single-Dataset `open_dataset(group="/VCP-12/sweep_0")` | ~1.3 s | n/a* | — |

\* Glob filtering and non-recursive single-Dataset opens are
rustytree-specific surface (xarray PR #11302's glob support is
not yet upstream); the comparison is against the full-tree open
that would otherwise be required.

These figures are
network-bound. The full-tree ~2.0 s is from a release build (PR #19);
the builds behind the glob and single-Dataset figures (PRs #25 and #22)
were not recorded, and the `engine="zarr"` column runs no rustytree
code. To reproduce an open timing, run `benchmarks/open_store.py` (see
`benchmarks/README.md`);
set `RUSTYTREE_TIMING=1` for the per-span breakdown.

## Where the gain comes from

The win profile depends on backend and workload:

- **icechunk on S3**: dominant win on metadata. icechunk's snapshot
  is fetched once and parsed in Rust; the per-group Python `SyncMixin`
  + GIL ping-pong of `engine="zarr"` is gone. The
  [KLOT measurements](#klot-measurements) are above.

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

## Tuning and debugging

These topics are on [Tuning and debugging](usage/tuning.md):

- <a id="session-cache"></a>[Session cache](usage/tuning.md#session-cache)
- <a id="timing-an-open-rustytree-timing"></a><a id="timing-an-open-rustytree_timing"></a>[Timing an open (`RUSTYTREE_TIMING`)](usage/tuning.md#timing-an-open-rustytree_timing)
- <a id="logging-icechunk-requests-rustytree-log"></a><a id="logging-icechunk-requests-rustytree_log"></a>[Logging Icechunk requests (`RUSTYTREE_LOG`)](usage/tuning.md#logging-icechunk-requests-rustytree_log)
