# Opening KLOT in under 500 ms, and under 200 ms (study, 2026-12-05)

Study only: no pull request, no commit, nothing upstream. The prototype is uncommitted
in the worktree `~/python/rustytree-open-500ms` (branch `study/open-500ms`, from `main`
at b080f79). Every number below is marked **(measured)** or **(estimated)**. The goal
was to cut the time of `xr.open_datatree(session.store, engine="rustytree",
lazy_indexes=True)` without changing what it returns; architecture changes were allowed.

## Answer

1. **Under 500 ms** is reachable for every open except a cold one of a snapshot that is
   not available locally. That case is limited by the network to about 0.55 to 0.6 s
   (estimated) unless the store's snapshot gets smaller.
2. **Under 200 ms cold** is reachable only when the snapshot is already local. With
   KLOT's real snapshot on local disk the prototype opens in 152 to 178 ms in a fresh
   process (measured). Any download adds at least 0.15 s (time to first byte on a new
   connection, measured) to about 0.12 s of Python, so a downloading open cannot go
   below about 0.28 s, even if the snapshot were 20 KB.
3. A first open today is 1.27 to 1.38 s and a repeat open 0.47 s (measured). Two things
   make up that time: one 2.7 MB snapshot download (0.55 s alone, more on a bad moment)
   and 0.43 s of Python that builds xarray objects group by group.
4. The Python part drops from 0.43 s to 0.18 s with public xarray constructors and to
   0.13 s with private ones (measured on KLOT, output identical to `main`).
5. The snapshot is 2.7 MB because it lists 65,965 manifest files. The metadata an open
   needs (2,494 `zarr.json` documents) compresses to 11 KB (measured).

## Setup

- Laptop, 12 CPUs, wired, no VPN (`ip route get 52.216.0.1` names the wired NIC).
  Round trip to `nexrad-arco.s3.us-east-1.amazonaws.com`: 37 ms (measured, `ping`).
- Python 3.12.12, xarray 2026.9.0, icechunk 2.4.1 (Python and crate), dask 2026.11.0,
  zarr 3.4.2. rustytree `main` at b080f79, release build.
- Store: `s3://nexrad-arco/KLOT`, anonymous, read-only. 185 groups, 2,309 arrays.
- **KLOT runs**: one fresh process per measurement, `RUSTYTREE_TIMING=1`, variants
  alternated within each round. "Python" is the open time minus rustytree's Rust spans.
- **Local KLOT-shaped store**: `benchmarks/synthetic_tree.py --groups 185` (185 groups,
  2,096 variables), a local Icechunk repository. Local timings pinned with
  `taskset -c 4-7`. Its Python part matches KLOT's (0.43 s lazy, 0.30 s with
  `create_default_indexes=False`, measured), so it is a fair proxy.
- **Local KLOT mirror**: KLOT's own `repo` file and tip snapshot copied to a local
  directory and opened with `local_filesystem_storage`. It has the real 2.7 MB snapshot
  and no chunks or manifests. It stands in for a disk-cache hit; the cache itself is not
  built. Opened with manifest preload off, because the preload fails on the mirror and
  its error logging disturbs the timing.
- **Phase timer**: wraps the functions of each phase with `perf_counter` accumulators
  (exclusive time), no profiler. cProfile inflates this code about 2.4 times, so it was
  used only to find call sites.
- **Equality**: the fingerprint tool from the #119 study (`tree_fingerprint.py`): per
  node the attrs, encoding, variable order, names, dims, dtypes, shapes, attrs,
  encodings, which are coordinates, inherited coordinates, index types, `_in_memory`,
  the chain of array wrapper types, then the values of every coordinate and of every
  variable of at most 2,000 elements.

## Baseline

KLOT, `main`, medians (measured):

| Mode | First open | of which walk | of which Python | Repeat open |
|---|---|---|---|---|
| `lazy_indexes=True` (5 rounds) | 1.384 s | 0.965 s | 0.432 s | 0.461 s |
| plus `create_default_indexes=False` (5 rounds) | 1.079 s | 0.785 s | 0.297 s | 0.324 s |
| `lazy_indexes=True` (second run, 6 rounds) | 1.271 s | 0.819 s | 0.425 s | 0.471 s |

Before the open, `Repository.open` took 0.575 s and `readonly_session` 0.159 s
(medians, measured). `Repository.open` downloads the `repo` file, which is 1,137,483
bytes on KLOT. That time is outside `open_datatree` and nothing in this study changes it.

## Part 1: the snapshot download

### What the walk does on a first open

One request: the snapshot file, 2,726,766 bytes. In a traced run the download took
0.556 s of a 0.609 s walk (measured, `RUSTYTREE_LOG=trace`). The rest is decompression
and building the arrays. The walk varies from 0.54 to 1.3 s between runs; that is
network variance.

### The download is network-bound

`curl` to the same object on a new connection (measured, 4 runs after the DNS answer was
cached): TCP connected at 37 ms, TLS done at 83 ms, first byte at 150 ms, complete at
0.54 s. rustytree's 0.556 s is the same thing. Decompressing the file locally takes
6.3 ms (2.7 MB to 8.0 MB, measured).

### Parallel range requests

Raw sockets, one connection per range, all started together, 6 runs each (measured):

| Ranges | Median | Min | Max |
|---|---|---|---|
| 1 | 0.548 s | 0.514 s | 0.609 s |
| 2 | 0.542 s | 0.462 s | 0.798 s |
| 4 | 0.429 s | 0.391 s | 0.575 s |
| 8 | 0.371 s | 0.328 s | 0.496 s |
| 16 | 0.562 s | 0.385 s | 0.736 s |
| 32 | 4.683 s | 0.938 s | 4.799 s |

Eight ranges is the best point: 0.37 s. The floor is the 0.15 to 0.17 s every connection
needs before its first byte.

### Fetch time against object size

The first N bytes of the snapshot, new connection each time, 5 runs (measured):

| Size | Time |
|---|---|
| 20 KB | 0.15 to 0.25 s (typically 0.16) |
| 100 KB | 0.21 to 0.23 s |
| 300 KB | 0.28 to 0.31 s |
| 600 KB | 0.34 to 0.41 s |
| 1 MB | 0.40 to 0.54 s |
| 2.7 MB (all) | 0.49 to 0.54 s |

### What is in the snapshot

From `repo.inspect_snapshot` and the store's own `zarr.json` documents (measured):

- 185 groups, 2,309 arrays, **65,965 manifest files**, one reference per manifest in
  the nodes.
- Manifest references per array: median 1, maximum 155; 1,104 arrays have more than
  one, 269 more than 100. The split is every 2,016 steps along `vcp_time` (for example
  `/VCP-35/sweep_0/DBZH`, 312,139 chunks, 155 manifests).
- The manifests themselves: 2,589.6 MB in total, median 36,960 bytes, 103,178,693 chunk
  references, median 2,000 per manifest.
- All 2,494 `zarr.json` documents: 2,060 KB raw, **11 KB** with zstd. The commit
  metadata: 34 KB raw, 5 KB with zstd.

So the open downloads 2.7 MB to use what would fit in about 20 KB. Manifest ids are
random, so they do not compress; they are listed twice (the manifest table and the
per-array references).

### Options for the fetch

| Option | Fetch time | What it needs | Catch |
|---|---|---|---|
| Disk cache of snapshots by id | about 0.03 s (estimated; mirror walk 0.041 s measured) | A storage wrapper (below) | KLOT commits about every 6 minutes, so it only hits for pinned snapshots or within that window |
| 8 parallel ranges | 0.37 s (measured) | The same wrapper | Still above the 0.15 s connection floor |
| Metadata from the caller's icechunk session | 0.13 to 0.14 s (measured) | A second metadata path in rustytree | See "The caller's session" below |
| Coarser manifest splits in the store | 0.29 s for a 300 KB snapshot (time measured by size; the 300 KB is estimated for a split ten times larger) | A store rewrite (`rewrite_manifests`) and a writer config change | Each manifest grows about tenfold (about 370 KB), so the first read of an array region gets slower |

Ruled out (measured): icechunk-python's background preload does not slow rustytree's own
snapshot fetch. Walk with the open right after `readonly_session`: 0.54 to 0.79 s; after
a 2 s pause: 0.57 to 1.0 s (6 runs each).

### The storage wrapper

What was read in icechunk 2.4.1's source, not built:

- `AssetManager::fetch_snapshot` gets the whole object in one `get_object(path, None)`
  and keeps it in a private cache. There is no public way to put a snapshot into that
  cache.
- `Session` has no accessor for its storage or asset manager.
- `icechunk_format::serializers::deserialize_snapshot` and `Snapshot::from_buffer` are
  public.
- So the route is a `Storage` implementation of rustytree's own that wraps the
  session's storage and answers `snapshots/<id>` from a local file or with parallel
  ranges, passing everything else through. Building a session over it needs
  `Session::create_readonly_session`, whose virtual chunk resolver is private; the
  #119 P4 study read it from the session bytes by position. That couples rustytree to
  icechunk's private field order, which the exact version pin already does for session
  bytes.

### The caller's session

icechunk-python downloads the snapshot itself, in a background task that starts at
`readonly_session`. About 0.5 s later the user's session holds it in memory. Reading
the metadata from there through the store (measured):

| Route | Time |
|---|---|
| `store.list_dir` per group and `store.get` per node (public zarr Store API) | 0.24 s |
| `list_dir` per group and one `get_partial_values` per level (KLOT) | 0.14 to 0.15 s |
| The same on the local mirror | 0.130 to 0.135 s: listing 0.103 to 0.107 s (185 calls), fetching 0.020 to 0.022 s |
| One `get_partial_values` for all 2,494 documents | 0.020 s |
| `repo.inspect_snapshot` (no `zarr.json` content in it) | 0.27 s |

Listing is the cost. Each `list_dir` on a group runs icechunk's recursive metadata
listing over the whole subtree and filters it (`Store::list_dir_items`,
`icechunk/src/store.rs`). That recursive listing, `Store::list_metadata_prefix`, exists
in Rust and is not exposed to Python. Exposed, the transfer would be about 25 ms
(estimated: one listing call plus the 20 ms bulk read).

Catches of this route:

- The session must already hold the snapshot. A script that opens right after
  `readonly_session` waits for icechunk-python's download instead of its own.
- rustytree's own session still needs the snapshot for chunk reads. Its fetch moves to
  the background; a read issued right after the open waits for it.
- A second metadata path to maintain, and a writable session shows uncommitted changes
  through its store where the session bytes do not.

## Part 2: the Python side

### Where the time goes on `main`

Local KLOT-shaped store, repeat open, phase timer (measured, ms):

| Phase | `lazy_indexes=True` | plus `create_default_indexes=False` |
|---|---|---|
| xarray's default-index pass (`map_over_datasets`, rebuilds the tree) | 140 to 150 | 0 |
| `decode_cf_variables` | 108 | 112 |
| Dataset construction (with the lazy coordinates) | 60 | 68 |
| `get_variables` | 44 | 45 |
| Tree build (`_datatree_from_groups`) | 39 to 40 | 39 |
| Rust open | 20 to 30 | 19 |
| xarray's copy-on-write wrapping | 10 | 10 |
| Other | 2 | 2 |
| **Total** | **423 to 447** | **292 to 296** |

### The prototype

Switches in `RT_PROTO` (comma separated); with none set the code path is `main`'s. It
covers only the `lazy_indexes=True` path.

- **`group`: decode each group layout once.** A group's layout is its variable names
  and a signature per variable (dtype, dimension names, attributes, codec setup). The
  first group of a layout goes through xarray's `decode_cf_variables`; the prototype
  then records, per variable, how the decoded variable was made from the input: the
  chain of lazy wrappers, and where each attribute and encoding entry came from. Every
  later group with the same layout and decode options is rebuilt from that plan with its
  own arrays, attributes and encodings. On the 185-group store, 6 layouts are decoded
  and 179 groups replayed (measured). A decode whose wrappers the prototype does not
  recognise, or one that emits a warning, is never planned and goes through xarray every
  time.
- **Per-variable setup cached by signature.** The numpy dtypes, the decoded fill value
  and the codec encoding are made once per signature. The signature is a string built
  in Rust (`src/lib.rs`, `var_to_pydict`).
- **`skipidx`: skip the default-index pass.** When every dimension coordinate already
  has a `LazyIndex`, the backend returns a root of a `DataTree` subclass that answers
  xarray's one `map_over_datasets(_maybe_create_default_indexes)` call with itself and
  is a plain `DataTree` from then on.
- **`direct`: private constructors.** `Dataset._construct_direct` instead of
  `Dataset(...)`, and `DataTree()` plus `_set_node_data` instead of
  `DataTree(dataset=ds)`.

Not in the prototype, measured separately: pausing Python's garbage collector for the
duration of the open (below).

### Results

Local KLOT-shaped store, repeat open, `lazy_indexes=True` and nothing else (measured, ms):

| Phase | `main` | `group,skipidx` | `group,direct,skipidx` |
|---|---|---|---|
| Default-index pass | 150 | 2 | 2 |
| Decode | 109 | in the next row | in the next row |
| Dataset construction (and replay) | 61 | 94 | 28 |
| `get_variables` | 45 | 13 | 13 |
| Tree build | 40 | 32 | 30 |
| Rust open | 30 | 30 | 37 |
| Copy-on-write wrapping | 10 | 16 | 10 |
| **Total** | **447** | **191** | **123** |

KLOT, 6 rounds, medians (measured):

| Variant | First open | of which walk | of which Python | Repeat open |
|---|---|---|---|---|
| `main` | 1.271 s | 0.819 s | 0.425 s | 0.471 s |
| `group,skipidx` (public constructors) | 0.939 s | 0.736 s | 0.182 s | 0.177 s |
| `group,direct,skipidx` | 0.857 s | 0.717 s | 0.127 s | 0.124 s |

Without the index-pass skip the public variant is about 0.32 s (estimated: 0.18 s plus
the 0.14 s pass).

### Equality and tests

- Local store, `main` against `group,skipidx` and against `group,direct,skipidx`:
  0 differences in each of 12 configurations (measured). The configurations: the plain
  lazy open; `decode_times=False`; `mask_and_scale=False`; `decode_coords=False`;
  `decode_coords="all"`; `drop_variables=["DBZH", "vcp_time", "azimuth"]`;
  `group_filter="*/sweep_1"`; `create_default_indexes=False`;
  `concat_characters=False`; `decode_timedelta=False`; `group="VCP-101"`; and a default
  (non-lazy) open, which the prototype leaves on `main`'s path.
- KLOT pinned to snapshot `9JHRY6CP5T3DQP6K861G`, `main` against both variants:
  0 differences over 185 nodes and 2,309 variables (measured, no values read).
- Test suite with `RT_PROTO=group,direct,skipidx`: 2,109 passed, 187 skipped, the
  `distributed` test left out (measured, 159 s). The first run failed
  `test_padded_reference_year_warns_on_every_open`: a replayed plan dropped a warning.
  That is why a decode that warns is never planned.

## Part 3: cold open with the snapshot on disk

Local KLOT mirror, fresh process, first open, `lazy_indexes=True`, 5 runs (measured):

| Variant | First open | Repeat | First open, collector paused | Repeat, collector paused |
|---|---|---|---|---|
| `main` | 477 to 487 ms | 473 to 491 ms | not measured | not measured |
| `group,skipidx` | 237 to 248 ms | 176 to 192 ms | 205 to 214 ms | 170 to 178 ms |
| `group,direct,skipidx` | 177 to 183 ms | 122 to 126 ms | 149 to 152 ms | 116 to 118 ms |

- The walk of a cold process with the snapshot on disk is 40 to 41 ms; on a repeat open
  19 to 22 ms (measured).
- Pausing the garbage collector (`gc.disable()` before the open) saves 25 to 35 ms on a
  first open: the collector runs full passes while the tree's objects are allocated.
- Under 200 ms needs the private constructors: the public variant stays above 200 ms.

The 151 ms of a cold open, `group,direct,skipidx`, collector paused (measured, ms):

| Phase | Time |
|---|---|
| Rust open (walk 40, marshal 15) | 57 |
| Tree build | 32 |
| Dataset construction and decode replay | 28 |
| `get_variables` | 17 |
| Copy-on-write wrapping | 10 |
| Other | 7 |

What is left to take (estimated):

- The signature is built in the marshal step, under the GIL: marshal is 15 ms against
  4 ms on `main`. Built in the walk it saves about 11 ms.
- Tree build checks alignment once per attached child, building the parent's view each
  time. Checking once per parent saves about 15 ms and uses more private xarray.
- A realistic floor is about 110 to 120 ms.

## What each target needs

### Under 500 ms

| Case | Today | After | Needs |
|---|---|---|---|
| Repeat open in the same process | 0.47 s | 0.18 s (0.12 s with private constructors) (measured) | Decode plan, index-pass skip |
| New process, snapshot on disk | 1.3 s | 0.24 s public, 0.18 s private (measured on the mirror) | Plus the storage wrapper with a disk cache |
| New process, snapshot in the caller's session | 1.3 s | 0.3 to 0.35 s (estimated) | Plus the session metadata route |
| New process, snapshot nowhere local | 1.3 s | 0.55 to 0.6 s (estimated: 0.37 fetch, 0.03 walk, 0.13 to 0.18 Python) | Plus parallel ranges |
| The same, with a snapshot of about 300 KB | 1.3 s | 0.45 to 0.5 s (estimated) | Plus coarser manifest splits in the store |

### Under 200 ms cold

| Case | After | Needs |
|---|---|---|
| Snapshot on disk | 152 ms (measured on the mirror) | Decode plan, index-pass skip, private constructors, collector pause, disk cache |
| Snapshot in the caller's session, today's icechunk-python | 250 to 280 ms (estimated: 130 transfer, 20 Rust, 100 to 130 Python) | Not enough |
| The same, with icechunk-python exposing its recursive metadata listing | 150 to 175 ms (estimated) | An upstream icechunk-python change |
| Snapshot downloaded by rustytree | at least 0.28 s | Not reachable |

## Priority order

1. **Group decode plan and cached variable setup.** The largest safe win; helps every
   open. Python part 0.43 s to about 0.32 s. Prototyped. To merge: build the signature
   in the walk, not in the marshal step, and cover the default (non-lazy) path.
2. **Skip the no-op default-index pass.** Another 0.14 s; every warm open is then about
   0.18 s. Needs a decision between the class swap, an upstream xarray fix, or the
   documented `create_default_indexes=False` flag.
3. **Storage wrapper with a snapshot disk cache.** A new process opening a snapshot it
   has seen skips the download.
4. **Parallel range requests for unseen snapshots.** Same wrapper. Fetch 0.55 s to
   0.37 s. As far as rustytree alone takes a truly cold open.
5. **Coarser manifest splits in the store.** The only lever that takes a truly cold
   open under 500 ms without item 6. A store decision, with slower first reads.
6. **Metadata from the caller's icechunk session.** Defers rustytree's own fetch
   rather than removing it, and adds a second metadata path. With an upstream
   icechunk-python change it is the only route to under 200 ms for an unseen snapshot.
7. **Private xarray constructors.** About 60 ms. Not needed for 500 ms; required for
   200 ms.
8. **Garbage-collector pause during the open.** 25 to 35 ms on a first open. Only
   matters for the 200 ms target.
9. **Small leftovers.** Keep the built node list per session so a repeat walk does not
   rebuild 2,309 arrays (about 15 ms, estimated); cheaper tree linking (about 15 ms,
   estimated).

## Owner decisions needed

1. The index-pass skip: the class swap (it matches on xarray's private
   `_maybe_create_default_indexes` and reassigns `__class__` once), an upstream xarray
   change, or the flag only.
2. Whether to use `Dataset._construct_direct` and `DataTree._set_node_data`. The #119
   study recommended against the first. They are optional for 500 ms and required for
   200 ms.
3. Whether the decode plan's dependence on xarray's `LazilyIndexedArray` and
   `_ElementwiseFunctionArray` is acceptable. It falls back to xarray for anything else.
4. Which cold-path options to build: disk cache and parallel ranges (one wrapper), the
   session route, or both.
5. Whether to change KLOT's manifest split size.
6. Whether to ask xarray to skip the default-index pass when nothing needs an index,
   and icechunk-python to expose `list_metadata_prefix`.
7. Whether the 200 ms target is worth the private xarray API it needs.

## What I could not verify

- The disk cache and the parallel-range fetch inside rustytree: the storage wrapper was
  designed from icechunk's source, not built. Their numbers come from the local mirror
  and from raw-socket downloads.
- The session metadata route end to end: only the transfer was timed; rustytree has no
  entry point that takes metadata from Python.
- The 300 KB snapshot size after a coarser split, and the read-latency cost of larger
  manifests.
- Python 3.13 and 3.14, any xarray other than 2026.9.0, macOS and Windows.
- The collector pause inside the backend: it was measured with `gc.disable()` in the
  calling script.
- The prototype on the default (non-lazy) path, which it leaves unchanged.
- Thread safety of the plan caches under concurrent opens.

## Where things are

- Worktree `~/python/rustytree-open-500ms`, branch `study/open-500ms`, uncommitted:
  - new `python/rustytree/_fastopen.py` (decode plans);
  - modified `python/rustytree/backend.py` (cached variable setup, the switches, the
    index-pass skip), `python/rustytree/_array.py` (a `_sig` slot), `src/lib.rs` (the
    signature string);
  - untracked `benchmarks/study_open_500ms/`: the scripts behind every table here. They
    hold hard-coded paths to the session scratchpad and need editing before reuse.
- Its extension was built with the main checkout's `target/` as the cargo cache.
- The local KLOT-shaped store and the KLOT mirror were in the session scratchpad and are
  not kept. `benchmarks/synthetic_tree.py --groups 185 --out DIR --kind icechunk`
  rebuilds the first; for the second, download `KLOT/repo` and
  `KLOT/snapshots/<branch tip id>` into a directory with the same layout.
