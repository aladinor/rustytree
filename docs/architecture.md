# Architecture

## Why a Rust backend

`xr.open_datatree(engine="zarr")` is sequential at every level that matters
for object-storage latency:

- Per-group decode: `open_groups_as_dict` decodes one group at a time
  (xarray issue #10579, PR #10742).
- Per-coordinate index creation: one round-trip per coord.
- Per-time-variable dtype inference: two extra reads per time variable for
  CF datetime decoding (issue #11303, PR #11304).
- No subtree pruning: `group=` is a literal path, not a glob pattern
  (issue #11196, PR #11302).

xarray's PRs above all fight Python-side: `asyncio.gather` + thread-pool
wrappers + `max_concurrency` semaphores reentering the GIL. `rustytree`
collapses that stack by owning the read path in Rust: one tokio runtime,
one FFI crossing with the GIL released, and `try_join_all` over async
store operations under the hood. The recursive multi-node walk, lazy
chunk reads via `RustyBackendArray`, the icechunk snapshot fast-path,
glob `group=` filtering with pre-discovery prune, and non-recursive
single-Dataset opens are all shipped — see [`CHANGELOG.md`](../CHANGELOG.md)
for the per-PR breakdown.

## Primary target: icechunk-backed Zarr v3

The dominant use case is icechunk-backed Zarr v3. icechunk is **not** a
regular Zarr v3 store — chunks live at content-addressed hashed paths and
metadata lives inline in snapshot files, not at canonical `c/0/0` keys.
Reading icechunk requires icechunk's storage layer.

The official Rust adapter [`zarrs_icechunk`](https://github.com/zarrs/zarrs_icechunk)
exposes `AsyncIcechunkStore::new(session)` returning an
`AsyncReadableStorageTraits` impl. `rustytree` pins `icechunk = "=2.3.1"`,
`zarrs = "0.23"`, `zarrs_icechunk = "0.6"`.

icechunk reframes the bottleneck profile:

- **Snapshot file IS the consolidated metadata.** One GET fetches every
  group's `zarr.json` inline. Earthmover explicitly recommends
  `consolidated=False` against icechunk because the snapshot already plays
  that role.
- The N-groups × RTT problem (#10579) shrinks to N-groups × *parse* —
  parallelizable in Rust without GIL ping-pong.
- Per-coord round-trips and CF datetime decoding round-trips should remain
  real wins (to be confirmed by the eventual benchmark suite).

## Polymorphic engine

`engine="rustytree"` resolves both icechunk and vanilla Zarr v3 stores
polymorphically at the store boundary, the same way `engine="zarr"` does
today. The input contract is **symmetric with
xarray's stock `engine="zarr"`**: users construct an icechunk
`Session` themselves and pass `session.store`. URL dispatch for
*remote* icechunk has been removed — users have full control over
branch / credentials / cache via the icechunk Python API.

| `filename_or_obj` | Rust store impl |
| --- | --- |
| `icechunk.IcechunkStore` (i.e. `session.store`) | `PySession.as_bytes()` → session cache (equal bytes reuse a live session; `Session::from_bytes` on a miss or when bypassed) → `AsyncIcechunkStore` |
| `icechunk.Session` directly | same path; `session._session.as_bytes()` |
| Local path to an icechunk repo (auto-detected) | `Repository::open` → `readonly_session` → `AsyncIcechunkStore` |
| Local path / `s3://` URL to a plain Zarr v3 store | `zarrs_object_store::AsyncObjectStore` |

Detection cues:
- **Python object**: `isinstance(obj, icechunk.{Session,IcechunkStore})` → bytes-roundtrip path.
- **Local string**: `<root>/repo` file + `<root>/snapshots/` directory → icechunk; otherwise vanilla Zarr v3.
- **`s3://` string**: vanilla Zarr v3 only. Remote icechunk requires an explicit `Session`.
- **GCS / Azure / HTTP**: not yet supported.

The cross-extension Session unwrap goes through `PySession.as_bytes()`
(msgpack-serde) and, on a session-cache miss or with the cache bypassed,
`icechunk::session::Session::from_bytes()`. Both
crates link the same icechunk minor so the format matches. PyO3 type
extraction can't reach across cdylibs, so the bytes path is the only
way to hand a live Session from icechunk-python to rustytree without
re-opening the repo.

## Module map (target layout)

```
rustytree/
├── Cargo.toml                # rust-version = "1.95", edition = "2024"
├── pyproject.toml            # maturin build, xarray.backends entry point
├── CHANGELOG.md              # Keep a Changelog
├── README.md
├── docs/                     # this folder
├── src/                      # Rust sources
│   ├── lib.rs                # PyO3 module: registers open_datatree
│   ├── runtime.rs            # Shared tokio multi-thread runtime (OnceLock)
│   ├── store.rs              # filename_or_obj → AsyncReadableListableStorage
│   ├── icechunk_store.rs     # icechunk dispatch: unwrap Python Session, Repository::open
│   ├── url.rs                # Parse `s3://` / path inputs
│   ├── walk.rs               # Async hierarchy walk + glob prune
│   ├── node.rs               # NodeData / VarMeta: per-group metadata snapshot
│   ├── array.rs              # ZarrsArrayHandle: lazy chunk reads via zarrs
│   ├── glob.rs               # group= glob predicate (pre-discovery prune)
│   ├── dtype_dispatch.rs     # for_each_supported_dtype! macro
│   └── error.rs              # RustytreeError (thiserror) + impl From → PyErr
├── python/rustytree/         # Python package
│   ├── __init__.py
│   ├── backend.py            # RustytreeBackendEntrypoint + _RustyDataStore shim
│   └── _array.py             # RustyBackendArray (xarray BackendArray adapter)
├── tests/
└── notebooks/                # KLOT demo + future tutorials
```

The Python decode path is inline in `backend.py` via the
`_RustyDataStore(AbstractDataStore)` shim — `StoreBackendEntrypoint`
handles the CF decode + data/coord split + `set_close` / `encoding`
plumbing, so there's no separate `_decode.py`.

## Concurrency model

- One process-global `tokio::runtime::Runtime` (multi-thread, default workers)
  created in `runtime.rs` via `OnceLock`. Reused for both the discovery walk
  and lazy chunk reads.
- A `tokio::sync::Semaphore` caps in-flight `Group::async_open` /
  `Array::async_open` requests during the walk. Default permits = **32**.
  Exposed as `max_concurrency=` kwarg on `xr.open_datatree`.
- The whole walk is one `runtime.block_on(...)` from the PyO3 boundary;
  the GIL is held only for the final dict marshalling.

- A process-global session cache (`icechunk_store.rs`) keeps up to **8** live
  icechunk sessions, keyed by the exact session bytes, with least-recently-used
  eviction. `store::build_store_from_spec` goes through it, so a repeat open of
  the same `bytes` source and every per-array reopen after unpickling share one
  `Arc<RwLock<Session>>`: a new session (`Session::from_bytes` on a miss or
  when the cache is bypassed) fetches the snapshot on its first `list_nodes`,
  and a reused one already holds it. Sessions with equal bytes share one live
  session. Separate `Repository.open` calls of the same snapshot usually
  serialize to equal bytes, but can differ (for example for a repository with
  several virtual chunk containers, whose containers and credentials icechunk
  serializes from `HashMap`s); such sessions each get their own entry and gain
  nothing, and the cache stays bounded at 8 either way. The cache is a
  `std::sync::Mutex` that is never held across `Session::from_bytes` or an
  `.await`; a poisoned lock is recovered. `RUSTYTREE_NO_SESSION_CACHE` bypasses
  it and `rustytree.clear_session_cache()` empties it. Like the tokio runtime,
  cached sessions are not fork-safe.

## Open path

```text
Python: xr.open_datatree(filename_or_obj, engine="rustytree", ...)
   │
   ▼  (xarray plugin loader → entry point)
RustytreeBackendEntrypoint.open_datatree           [python/rustytree/backend.py]
   │  • Detect glob in `group=` (PurePosixPath chars `* ? [`)
   │  • Normalise literal paths via PurePosixPath (collapse `//`,
   │    strip trailing `/`, prepend leading `/` if missing)
   │  • Translate Session/IcechunkStore inputs to bytes via
   │    PySession.as_bytes() — cross-extension handoff
   │
   ▼  (one PyO3 call, GIL released around `Python::detach` + block_on)
_rustytree.open_datatree(source, *, group, branch, storage_options,
                         max_concurrency, recursive, glob, eager_coords)
   │
   ▼  Rust: runtime.block_on(...)
1. Build WalkSource:
     • bytes      → cached_bundle_from_session_bytes (session cache,
                    else Session::from_bytes)
     • local path → auto-detect icechunk vs vanilla
     • s3:// URL  → vanilla S3 (icechunk-on-S3 requires a Session)
2. walk::walk_recursive(source, root, max_concurrency, recursive, glob,
                         eager_coords)
     • Icechunk: snapshot walk via Session::list_nodes (fetches the
       snapshot on a new session; in memory on a cached one)
       (one parse per group from `user_data`)
     • Vanilla: discover_paths (recursive Box::pin + try_join_all),
       gated on a 32-permit semaphore
     • Glob predicate prunes subtrees that can't match (vanilla:
       skips Group::async_open; icechunk: skips
       Array::new_with_metadata)
     • recursive=False short-circuits to a single NodeData
3. eager_phase: parallel try_join_all over 1-D self-named coords
     (gated on the same semaphore); numeric coords only when
     eager_coords is true, object-dtype (vlen string) scalars and
     self-named coords on either setting, both within their element
     caps; fixed-width <U string coords never
4. Build PyDict[path → {path, attrs, vars: [{name, dims, dtype,
   shape, attrs, handle, eager_data?}]}]
   │
   ▼  Back in Python (RustytreeBackendEntrypoint)
5. If glob → _filter_by_glob(tree, pattern) — PurePosixPath.match
   plus auto-include ancestors
6. If literal `group=` not in tree → KeyError
7. For each (path, node):
     • _RustyDataStore(node) — AbstractDataStore shim
     • StoreBackendEntrypoint.open_dataset(store, ...)
        → decode_cf_variables, data/coord split, set_close, encoding
8. datatree_from_dict_with_io_cleanup(groups)        → xr.DataTree
```

When the caller passes a literal `group=/foo`, the rust walk
surfaces absolute paths (`/foo`, `/foo/bar`, …) and the entrypoint
re-roots them at `/` to match xarray's subtree contract. Glob
results stay rooted at `/` — matched paths can span siblings without
a common non-root prefix.

## Lazy indexes

`lazy_indexes=True` (on `open_datatree` and `open_dataset`) changes two
steps of the open path above. The Rust call gets `eager_coords=False`, so
step 3 skips the numeric 1-D self-named coordinates and they stay lazy
behind their handles. Step 7 then runs
`attach_lazy_indexes` (`python/rustytree/_index.py`) on each Dataset: every
coordinate xarray's default pass would index (`coord.dims == (name,)` and
not yet in `ds.xindexes`) gets a `LazyIndex`. With them already indexed,
xarray's `_maybe_create_default_indexes` reads nothing.

On a literal `group=` subtree open with `include_ancestor_coords=True`,
`open_datatree` (`python/rustytree/backend.py`) merges the ancestors'
Datasets onto the subtree root. That merge runs on un-indexed Datasets
(the ancestors come from `_open_unindexed_dataset`, which skips the
pre-fetch but attaches no index, and the subtree root is built without
one), exactly as on a default open, and `attach_lazy_indexes` runs on the
merged root afterwards. Merging Datasets that already carried a `LazyIndex`
would align them, and outer-join a child's own copy of an ancestor's
coordinate with the ancestor's, where the default open lets the child's
copy win.

Reads can remain at open from one place that compares coordinates by
value: DataTree's parent/child alignment check in `DataTree.from_dict`.
Each node gets its own `LazyIndex`, so when a child group stores its own
copy of an ancestor's dimension coordinate, the check calls
`LazyIndex.equals` on two different objects and both coordinates are read.
Only coordinates stored once, at the level the children inherit from, stay
unread at a tree open. Vlen string (`object`-dtype) dimension coordinates
are pre-fetched by the walk on either setting (see the `eager_coords` doc
comment in `src/lib.rs`), so their `LazyIndex` builds from data already in
memory; one too large for that pre-fetch, and fixed-width (`<U`) string
coordinates, are not pre-fetched and stay lazy like numeric ones. The lazy
coordinate takes the dtype its read produces, not the declared one: for an
unread vlen string coordinate `RustyBackendArray` declares `object` but
reads `StringDType` (its `_read_dtype`), which `attach_lazy_indexes` finds
through the `LazilyIndexedArray` around the backend array, so the
coordinate, its selections and its index report the dtype of
`engine="zarr"` and of a default open without `chunks`, without a read. A
selection that keeps no label builds its empty `pandas.Index` from one
placeholder value of that dtype (`_no_labels`), so it keeps the pandas
dtype (`str` for strings) that a selection of read labels keeps, and a
scalar selection of an unread vlen string coordinate declares the read
dtype too.

That dtype is a prediction from metadata, and the read decides: once the
labels are read, the coordinate reports the dtype of the values the read
gave (`_LazyLabels.read_dtype`), which is what a default open, built from
those values, reports. The two differ only for a CF time in a standard
calendar, where xarray decodes every date to `datetime64` or, when one does
not fit, every date to cftime, while this backend declares the dtype from
the reference date alone (`backend._metadata_only_datetime_dtype`): a
reference date out of range with dates in range is declared `object`, a
reference date in range with a date out of range `datetime64[ns]`. Because a
part of such a coordinate can decode to another kind than the whole, its
selections take their labels from the whole coordinate's shared read
(`_kind_depends_on_values`, `_SharedLabelsArray`) instead of reading their
own range.

`attach_lazy_indexes` replaces each such coordinate with a real
`xarray.IndexVariable`, as on a default open, and puts the laziness inside
its data object. Four small classes in `_index.py` do this:

- `_LazyLabels` is the one read of one coordinate: it holds the backend
  array until the first access, then the `pandas.Index` built from it, and
  drops the backend array. Data already in memory (a pre-fetched vlen string
  coordinate) and a length-0 array are taken as read when the holder is
  made, so the backend is never called for them. It is not locked (a race
  costs a duplicate read, not a wrong answer) and pickles with whichever of
  the two it holds. It records the dtype of the values its read gave
  (`read_dtype`).
- `_LazyIndexingAdapter` is a `PandasIndexingAdapter`, the data object of
  every `IndexVariable`, whose `pandas.Index` comes from a shared
  `_LazyLabels`. It overrides only what would otherwise read or would cast
  the read labels to the predicted dtype: the `array` attribute itself (the
  read), `dtype` (the prediction until the read, then the read's, or, for a
  selection of a standard-calendar CF time, the whole coordinate's read's as
  soon as that is made), `__array__` (reads before it takes the dtype, which
  the base takes first), `shape`, `nbytes`, `_in_memory` and the
  reprs (answered from metadata while unread, for sizes, `repr`, HTML and
  `open_dataset(chunks=...)`), positional selection (indexes the backend
  array lazily while unread, so a slice taken before the read has its own
  `_LazyLabels` and, when its labels are used, makes one backend read of
  the range that covers them (only those labels for a step of 1; from the
  first selected position to the last, gaps included, for any other step,
  since the backend applies the step in memory); a slice that keeps every
  label shares the parent's `_LazyLabels`; an out-of-range integer raises
  `IndexError` at the selection, as on a default open, from a check of the
  key alone (the lazy backend would raise only at the read, or wrap a
  negative integer around); a key that selects nothing (an empty slice of
  any step, or an array of size 0 of any number of dimensions, including a
  dask array of known shape) is applied to empty in-memory labels of the
  same dtype without a backend call, since xarray cannot read an empty
  negative-step slice, and those labels are an empty `CFTimeIndex` when
  xarray's CF time decoding declared cftime dates (`_reads_cftime`: an
  `object` dtype on the `decode_cf_datetime` wrapper), as a default open's
  are; a slice of any step stays lazy, since the backend
  reads a stepped slice (#111); any other key the backend cannot take, a
  multi-dimensional (vectorized) key or a dask array (one of unknown length
  included), reads the shared labels and selects in memory, as the base
  class does),
  `transpose` (the identity in 1-D), and `copy`, `__deepcopy__` and
  `__reduce__` (every copy and every pickle shares the `_LazyLabels`, since
  a `pandas.Index` is immutable).
- `_SharedLabelsArray` is the lazy source of the positional selections of a
  standard-calendar CF time: an explicitly indexed array over the whole
  coordinate's `_LazyLabels`, wrapped in a `LazilyIndexedArray` that
  composes keys without reading. When a selection's labels are used it reads
  the whole coordinate (the shared read) and selects from those labels with
  the base class's selection, as a default open selects, so the selection
  has a default open's values, dtype and index type.
- `_LazyIndexVariable` is an `IndexVariable` whose `load` and `load_async`
  perform the shared read. `IndexVariable.load` is a no-op, because an
  `IndexVariable`'s data is normally in memory; without the override
  `Dataset.load`, `compute` and `xr.load_dataset` would leave the
  coordinate backed by the store.

Because the coordinate is an `IndexVariable`, xarray's own code makes it
read-only (element writes raise `TypeError`, `.values =` and `.data =`
raise `ValueError`, and `.values` returns a read-only array), keeps it out
of dask (`IndexVariable.chunk` returns a shallow copy, so `Dataset.chunk`
and `open_dataset(chunks=...)` leave it unchunked), and makes copies share
the immutable index. The one read is shared by the Dataset, its copies
(`create_variables` hands each a new `_LazyIndexVariable` over the same
`_LazyLabels`), the `LazyIndex` and every DataTree node that inherits the
coordinate. xarray's backend post-processing adds its in-memory cache only
to un-indexed variables; `_LazyLabels` is that cache here.

A few operations need the labels themselves and so read the coordinate
(once, like every other read): `Dataset.equals` and `Variable.equals`
compare them, `dask.base.tokenize` hashes them, and `load` and `compute`
read them. The design relies on two xarray internals,
`PandasIndexingAdapter` and `IndexVariable`, and is tested with xarray
2026.9.0.

`LazyIndex` holds the variable and builds `PandasIndex.from_variables`
on first need (`materialize()`, which reads the labels first because
`from_variables` takes the variable's dtype before it reads; unlocked so the object stays picklable;
a race costs a duplicate read, not a wrong answer). `create_variables`
(a new `_LazyIndexVariable` over the same `_LazyLabels` on each call,
owning its attrs and encoding as `PandasIndex`'s result does, so a copied
Dataset does not alias the original's attrs and encoding),
`isel` (slices and arrays become a new `LazyIndex` over the sliced
variable; a slice that keeps every label returns `self`; scalars and
re-dimensioning indexers drop it), `rename` that leaves the name and
dimension alone, `copy` (returns `self`) and `repr` never read. The
exception is an `isel` key along the dimension that makes the coordinate
read (above, and not one that selects nothing): it builds the index from
that read, as `PandasIndex.isel` would. `sel`, `equals`,
`join`, `reindex_like`, `roll`, `concat` and `to_pandas_index` read and
delegate. Every method that returns an index
returns a `LazyIndex`, because xarray keys alignment on the exact index
type: objects derived from one lazy open must all carry the same type.
The cost follows from the same rule: xarray does not join indexes of
different types, so a lazily indexed object cannot be combined with a
`PandasIndex`-indexed one where labels have to be joined (and new labels
passed to `reindex` get a `PandasIndex`).
[`usage.md`](usage.md#lazy-indexes-lazy_indexestrue) lists the operations
this affects and the way out (`to_pandas_indexes`).

## Glob `group=` filtering

Glob detection mirrors xarray PR #11302's `_is_glob_pattern`: any of
`*`, `?`, `[` in `group=` triggers glob handling. Matching uses
`pathlib.PurePosixPath.match` as the source of truth, with every
ancestor of a matched path auto-included so `DataTree.from_dict` sees
a well-formed hierarchy.

The Rust `GlobPredicate` (`src/glob.rs`) is a *conservative* prefix
predicate: it parses absolute `*`-only patterns into per-segment
matchers and prunes subtrees that can't match before the walk
descends into them. Patterns containing `?` or `[` (which our hand-
rolled per-segment matcher doesn't fully implement) fall back to
"no prune" — the Python post-filter still applies them correctly,
just without the structural speedup.

The `//`-collapse rule applies on both sides: `parse` filters empty
pattern segments to mirror `PurePosixPath`'s coalescing of `//`
runs, and `_normalize_literal_group` routes literal paths through
`PurePosixPath` so canonical-form mismatches can't produce a missing-
key lookup.

## Performance

Headline measurements against `s3://nexrad-arco/KLOT` (anonymous,
107-node radar DataTree) via the public-API entrypoint
`xr.open_datatree(session.store, engine="rustytree", ...)`. Cold-
cache from a US-East home connection unless noted. To reproduce an
open timing, run `benchmarks/open_store.py` (see `benchmarks/README.md`);
set `RUSTYTREE_TIMING=1` for the per-span breakdown.

| Workload | `engine="rustytree"` | `engine="zarr"` | Speedup |
| --- | --- | --- | --- |
| Full tree (107 nodes) | ~2.0 s | ~50 s | **~25×** |
| Glob `/*/sweep_0` (15 matched) | ~1.4 s | n/a* | — |
| Single-Dataset `open_dataset(group="/VCP-12/sweep_0")` | ~1.3 s | n/a* | — |

\* Glob filtering and non-recursive single-Dataset opens are
rustytree-specific surface (xarray PR #11302's glob support is
not yet upstream); the comparison is against the full-tree open
that would otherwise be required.

The S3 win has multiple stacked drivers, each shipped as its own PR
(see `CHANGELOG.md`):

- **Cross-group parallelism** ([#12]): xarray opens 107 groups
  sequentially through `IcechunkStore`'s `SyncMixin`, paying ~470 ms
  per group. The recursive walk fans them out through one tokio
  runtime with `try_join_all` and a 32-permit semaphore.
- **Probe pipelining** ([#13]): the icechunk-vs-vanilla auto-detect
  HEAD on `<prefix>/repo` races alongside `Repository::open` rather
  than running before it.
- **Parallel eager fanout for self-named dim coords** ([#15]):
  xarray's `_maybe_create_default_indexes` post-pass reads every
  self-named 1-D coord on every node to build pandas Index objects.
  Pre-fetched in parallel from Rust (gated on the same semaphore)
  it's resident memory by the time xarray touches it.
- **Metadata-only datetime dtype inference** ([#15]): a context-
  manager monkey-patch swaps xarray's `_decode_cf_datetime_dtype`
  for a version that synthesises example values instead of peeking
  `arr[0]` and `arr[-1]`. Mirrors xarray PR #11304's idea;
  removable once that lands upstream.
- **icechunk snapshot fast path** ([#19]): for icechunk inputs,
  metadata is read from the session's snapshot (fetched on a new
  session's first `list_nodes`, in memory on a cached one) rather than via
  per-node `Group::async_open` / `Array::async_open` round-trips —
  ~1.5 s → ~350 ms on KLOT.
- **Non-recursive walk for `open_dataset(group=literal)`** ([#22]):
  skip walking siblings/descendants when the user wants only one
  group as a flat Dataset.
- **Glob pre-discovery prune** ([#25]): glob `group=` patterns
  compile to a conservative prefix predicate; subtrees that can't
  match are skipped before `Group::async_open` (vanilla) or
  `Array::new_with_metadata` (icechunk). On KLOT glob, ~1.8× over
  the post-walk-only filter.

## Lazy chunk reads

Every var dict produced by `_rustytree.open_datatree(...)` carries a
`handle` field — a `ZarrsArrayHandle` PyO3 class wrapping the opened
`zarrs::Array`. The walk was already paying for the `Array::async_open`
calls (to populate `VarMeta`); the handle keeps the resulting
`Arc<Array>` alive instead of dropping it.

`ZarrsArrayHandle` exposes:

- `shape`, `dtype` (canonical NumPy string), `chunks`
- `read_subset(ranges)` where `ranges = list[tuple[int, int]]` (one
  `(start, stop)` per dim, exclusive stop). Runs
  `runtime.block_on(array.async_retrieve_array_subset::<Vec<T>>(...))`
  with the GIL released via `Python::detach`. Returns a 1-D NumPy
  array of the matching primitive type.

  Ranges must arrive **already normalised**: `0 <= start <= stop <=
  shape[i]`. Translating Python slice semantics — reversed, negative or
  out-of-range endpoints — is the Python adapter's job (see
  `_raw_indexing_method` below), so that a malformed range from any
  other caller still raises rather than being silently read as empty.
  An empty selection (`start == stop` on any axis) is answered without
  fetching a chunk.

Python-side, `RustyBackendArray(BackendArray)` adapts xarray's
indexing protocol to the handle:

- Advertises `IndexingSupport.BASIC` (slice + scalar-int per axis).
  Fancy indexing flows through xarray's
  `explicit_indexing_adapter` which decomposes it into a sequence of
  basic reads.
- `_raw_indexing_method` translates xarray's tuple-of-(slice|int)
  into `(start, stop)` ranges, calls `handle.read_subset(ranges)`,
  reshapes, and squeezes axes selected by integer indexers. This is
  the normalisation layer for the contract above: `slice.indices()`
  clamps the endpoints, and a reversed slice (`v[5:3]`) is folded to
  an empty range here rather than reaching Rust.
- Slices can arrive with any step: `explicit_indexing_adapter` passes
  a `BasicIndexer`'s slices through with their step
  (`isel(t=slice(None, None, 2))`, `thin`, and dask's fused chunk reads
  on a `chunks={}` open). xarray's `_decompose_slice` normally rewrites
  a negative step first into a positive-step slice plus an in-memory
  reversal, which is why a step of -1 already arrived as step 1. For a
  step other than 1, `_raw_indexing_method` reads the unit-step range
  from the first to the last selected position, applies the step to
  the returned array and copies the result. The gaps inside that range
  are read, but the selection is never split into one read per
  element. An empty stepped selection becomes a `(0, 0)` range, which
  reads no chunk.

The `RustytreeBackendEntrypoint` builds a `_RustyDataStore` shim
around each `NodeData` and delegates to xarray's
`StoreBackendEntrypoint.open_dataset`, which runs the standard
`decode_cf_variables` + data/coord split + encoding/`set_close`
plumbing — no decode logic is reimplemented in rustytree.
