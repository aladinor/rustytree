# Architecture

## Why a Rust backend

`xr.open_datatree(engine="zarr")` is sequential at every level that matters
for object-storage latency:

- Per-group decode: `open_groups_as_dict` decodes one group at a time
  (xarray issue #10579, PR #10742).
- Per-coordinate index creation: one round-trip per coord.
- Per-time-variable dtype inference: two extra reads per time variable for
  CF datetime decoding (issue #11303, PR #11304; xarray 2026.12.0 made the
  metadata inference available as `CFDatetimeCoder(infer_dtype="metadata")`,
  which rustytree uses by default).
- No subtree pruning: `group=` is a literal path, not a glob pattern
  (issue #11196, PR #11302).

xarray's PRs above all fight Python-side: `asyncio.gather` + thread-pool
wrappers + `max_concurrency` semaphores reentering the GIL. `rustytree`
collapses that stack by owning the read path in Rust: one tokio runtime
for I/O (plus a second one that only decodes chunks, see *Concurrency
model*), one FFI crossing with the GIL released, and `try_join_all` over async
store operations under the hood. The recursive multi-node walk, lazy
chunk reads via `RustyBackendArray`, the icechunk snapshot fast-path,
glob `group_filter=` filtering with pre-discovery prune, and non-recursive
single-Dataset opens are all shipped — see [`CHANGELOG.md`](https://github.com/AtmoScale/rustytree/blob/main/CHANGELOG.md)
for the per-PR breakdown.

## Primary target: icechunk-backed Zarr v3

The dominant use case is icechunk-backed Zarr v3. icechunk is **not** a
regular Zarr v3 store — chunks live at content-addressed hashed paths and
metadata lives inline in snapshot files, not at canonical `c/0/0` keys.
Reading icechunk requires icechunk's storage layer.

The official Rust adapter [`zarrs_icechunk`](https://github.com/zarrs/zarrs_icechunk)
exposes `AsyncIcechunkStore::new(session)` returning an
`AsyncReadableStorageTraits` impl. `rustytree` pins `icechunk = "=2.5.0"`,
`zarrs = "0.23.15"`, `zarrs_icechunk = "0.8"`.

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
`Session` themselves and pass `session.store`, with full control over
branch / credentials / cache via the icechunk Python API. An icechunk
repository on S3 also opens from its URL when the caller names the version
(`branch=`, `tag=` or `snapshot_id=`, #289); no remote URL is ever probed to
find out what it holds.

| `filename_or_obj` | Rust store impl |
| --- | --- |
| `icechunk.IcechunkStore` (i.e. `session.store`) | `PySession.as_bytes()` → session cache (equal bytes reuse a live session; `Session::from_bytes` on a miss or when bypassed) → `AsyncIcechunkStore` |
| `icechunk.Session` directly | same path; `session._session.as_bytes()` |
| Local path to an icechunk repo (auto-detected) | `Repository::open` → `readonly_session` → `AsyncIcechunkStore` |
| `s3://` URL with `branch=`, `tag=` or `snapshot_id=` | `icechunk::storage::new_s3_storage` → `Repository::open` → `readonly_session` → `AsyncIcechunkStore`: one client, and one asset manager shared by the walk and icechunk's manifest preload, so one snapshot download. Handles carry `Session::as_bytes` of that session, except with static keys (`Pickling::StaticKeys`): those handles carry no `ReopenSpec` and refuse to pickle |
| Local path to a plain Zarr v3 store | `RangedReads` over `LocalFileSystem` wrapped in `LiteralNames` (`zarrs_object_store::AsyncObjectStore` for every read but one of a whole value or of a single byte range) |
| `s3://` URL to a plain Zarr v3 store | `RangedReads` over `AmazonS3` wrapped in `LiteralKeys` and, under a prefix, `object_store::prefix::PrefixStore` (as above) |

The four icechunk rows read one snapshot and the two plain rows a store
another process can rewrite: that is the store's `StoreContents`
(`src/store.rs`), decided where it is built (`WalkSource::contents`) and
carried to every array handle, and it decides how long a handle keeps the
shard indexes it reads (see *Sharded arrays* below). For the icechunk rows
it carries the session the store reads through, which tells, per shard,
the virtual ones that can still change (#166).

Detection cues:
- **Python object**: `isinstance(obj, icechunk.{Session,IcechunkStore})` → bytes-roundtrip path.
- **Local string**: `<root>/repo` file + `<root>/snapshots/` directory → icechunk; otherwise vanilla Zarr v3.
- **`s3://` string**: an icechunk repository when `branch=`, `tag=` or `snapshot_id=` is given, vanilla Zarr v3 otherwise. Decided by the keywords alone, with no request.
- **GCS / Azure / HTTP**: not yet supported.

Vanilla stores are Zarr v3 only, and Zarr v2 metadata the walk reaches is
refused: when the walk opens a group or lists an array whose metadata zarrs
read from `.zgroup` / `.zarray` (its `GroupMetadata::V2` / `ArrayMetadata::V2`
variant), the open raises `NotImplementedError` naming the path and pointing
to `engine="zarr"`, before any chunk is read. The check inspects metadata
zarrs has already read, so a v3 store pays no extra request. icechunk cannot
hold v2 metadata, so its snapshot path has no such check. A store whose root
is a bare v2 array has no root group for the walk to open and raises
`KeyError` instead.

Node names on a local plain store: `zarrs_object_store` turns a key into an
`object_store` path with `Path::from`, which percent-encodes non-ASCII bytes
and the characters `object_store` reserves (`` % # [ ] { } ^ ~ * ? | < > " ` ``,
the backslash, control characters), and `LocalFileSystem` keeps that
encoding in the file name it opens, while its listings report names as they
are on disk. `LiteralNames` (`src/store.rs`) decodes each path before it
reaches `LocalFileSystem`, so a key reads the file of the same name, as
zarr-python writes it (issue #123). `LocalFileSystem` cannot address a name
holding an ASCII control character at all, and the walk never drops such a
node silently. A walk that lists its parent fails the open with
`RuntimeError` naming it. A walk that takes it from consolidated metadata
(#199) builds it without a read, as `engine="zarr"` does, and the first read
of its chunks fails with the read's `ValueError` naming the key: at open
when the node is or holds a dimension coordinate of its own (the pre-fetch
of that coordinate; at load with `lazy_indexes=True`), otherwise at load. A
read of such a name that does not exist is "not found", so an absent
`group=` stays a `KeyError`.

Node names starting with `__` (issue #153): the Zarr v3 specification
reserves the prefix, and zarrs refuses such a node path (`NodePath::new`), so
`Group::async_open`, `Array::async_open` and `Array::new_with_metadata` fail
on such a node, and zarrs's child listing drops a child of the root named so
(`async_discover_children` filters prefixes starting with `__`) and fails on
a deeper one. zarr-python and icechunk read and list these nodes, and xarray
writes one: a variable named `None` is stored as the array `__values__`
(`NONE_VAR_NAME`), which `engine="zarr"` reads back as `None`; so does
rustytree, through the `AbstractDataStore` it subclasses. `src/node_location.rs`
holds the two pieces the walk uses instead:

- `locate(store, path)` returns `store` and `path` unchanged for every path
  zarrs accepts. For a path zarrs refuses only because a name in it starts
  with `__`, it returns `NodeRooted`, a read-only store rooted at the node
  (each key `k` reads `prefix + k` of the store; listings drop the prefix;
  every method of the store traits is forwarded, the ones with a default
  included), and the path `/`. The vanilla walk's group opens and builds,
  its array opens and builds, the icechunk walk's array builds and the
  reopen of a pickled handle go through it. The array handle keeps the node's own path, which
  it pickles (the state is still `(ReopenSpec, path)`) and names in errors,
  and roots its icechunk snapshot at the node, so the shard-index check of
  #166 looks up the chunk the read names under the node's path.
- `child_nodes(store, path, group)` finds a group's children as zarrs's
  `async_children(false)` does, with the same requests in the same order:
  the group's consolidated metadata when zarrs's
  `use_consolidated_metadata` policy uses it (`Children::Consolidated`,
  nested, see below), otherwise `listed_child_nodes`: one `list_dir` and,
  one child after the other, the child's metadata read as zarrs reads it
  (`zarr.json`, then `.zarray` / `.zgroup` with `.zattrs`); a prefix with no
  metadata is skipped, and a `__` name is kept (`Children::Listed`). An open of a
  store without such names sends the requests of
  `test_an_open_sends_the_requests_it_sent` in
  `tests/test_s3_plain_store.py`; one with them sends, name for name, the
  requests of the same tree with ordinary names. The icechunk walk lists from
  the snapshot and does not use it.
- The vanilla walk (`walk_with_ancestors`) reads each node's `zarr.json` once
  per open (#177). It opens the root group (`Group::async_open`), then
  lists every group it visits once (`discover_groups`, under the
  `max_concurrency` semaphore) and keeps the metadata the listing read: a
  child group is built from it (`Group::new_with_metadata`), and so is
  each array once every group is listed (`Array::new_with_metadata`, in
  `ListedGroup::into_node`). Both are first checked as zarrs's own open
  checks what it read (the node path, then any additional field marked
  `must_understand`; zarrs's check is private), so a node fails with the
  error its open gave. Before #177 the walk listed every group twice (to
  find the groups, then to open each) and opened every node again: on a
  store without consolidated metadata, each array's `zarr.json` was read
  three times and each group's four (the root's twice); zarr-python 3.4
  reads each array's twice and each group's three times (the root's
  twice).
- Consolidated metadata is trusted as zarr-python trusts it (#199). Where
  the walk starts (`start`, `Origin`): a walk from the root opens it; a
  walk from a group below the root (`group=`) reads the root's `zarr.json`
  first (one request, `node_location::read_root`), as xarray's zarr engine
  opens the root (`open_consolidated`) and then the group
  (`Group.__getitem__`). A root that is missing, does not parse, is not a
  Zarr v3 group, or that the store refuses for want of permission
  (`access_denied`: `object_store`'s 403 and 401, a local file the
  operating system refuses to open or to read) has no map, and the group is read from the store as before;
  any other storage error fails the open. That refusal is told by its kind,
  not its text (#211): `RangedReads::get` reads a whole value itself, with
  the one `GET` `zarrs_object_store` sends, and gives a refusal of it, or
  of its read of one byte range, as `StorageError::IOError` of kind
  `PermissionDenied` with the same text
  (`store::storage_error`), where `zarrs_object_store` hands every error on
  as `StorageError::Other` text. Each store says what a refusal is
  (`Refusals`): `object_store`'s `PermissionDenied` and `Unauthenticated`;
  on the local store also a generic error caused by the operating system's
  `PermissionDenied` (`EACCES` or `EPERM`) at any step, as
  `LocalFileSystem` reports a file it may not open or read. Before #211
  only an `EACCES` refusal of the open counted; a root refused with
  `EPERM`, or one that opens but whose read is refused, failed the open.
  An icechunk store's reads do not pass through `RangedReads`
  (`zarrs_icechunk` hands errors on as text), and its root is never taken
  as refused. The read is kept in a `RootCell`
  (a `tokio::sync::OnceCell`) of the Rust call, which a default
  `open_datatree(group=...)` makes once for the group and every ancestor
  it merges (the private `_ancestors=True`, #200; `walk_with_ancestors`):
  the first walk that needs the root reads it, and a walk that starts at
  the root builds it from that read (`group_from_metadata`), so the root's
  `zarr.json` is read once per open and every walk takes its nodes from
  the same map. That call makes the walks the open made before #200, a
  Python call each, in the same order: the subtree, then each ancestor
  alone (`recursive=false`: its arrays, and its children read to tell
  groups from arrays), closest first, each failing where it failed, with
  the same requests. One read is left out: each walk keeps the metadata of
  the group it started at (`read_start`), and the next ancestor's listing
  takes that child as read (`Earlier.known`, `listed_child_nodes`), where
  it read it again; so on a store without consolidated metadata each
  `zarr.json` is read once. On icechunk (`walk_icechunk_with_ancestors`)
  the call takes the ancestors from the session it already holds, where
  a repository path built a session per walk. When the start group
  has consolidated metadata, its own or the root's entry for it, every
  node below it is built from there (`Origin::Consolidated`,
  `consolidated_subtree`) and nothing else is read or listed; a `group=`
  the root's map does not hold is `RustytreeError::NotInConsolidated` (a
  `KeyError` that `store::name_s3_not_found` does not rewrite), and one it
  names as an array is opened, failing as before. The read of the root
  for a `group=` keeps only the part of the map the open's walks need
  (`node_location::Cover`: the children of each group from the root down
  to the group, and every node of the group's subtree for a walk of it);
  `covered_root` parses the document with a `serde` visitor that skips
  every other entry as JSON (`IgnoredAny`), never as metadata, and the
  kept map is nested from the owned value. A later walk of the same open
  that the cover does not hold reads the root again for itself. A key of
  the map holding a name no node can have (empty, `.`, `..`) is never a
  node: it is kept at the group it names a child of, its names before the
  first such one, and refused with zarrs's error by a walk that takes that
  group's children (`Consolidated::refused`), as zarr-python refuses the
  opens of that group; an ancestor's walk within the open of a group below
  it leaves it out. `node_location::Consolidated`
  keeps the map in an arena (`Vec` of nodes, each child an index): one
  `zarr.json` can name a chain of groups thousands deep, and neither the
  build of the map, its lookup (`find`), its drop, nor the walk of a
  subtree taken from it (`consolidated_subtree`, a loop with an explicit
  stack, pre-order) recurses over that depth. Only the nesting of maps
  inside entries recurses, which `serde_json` bounds at 128 levels. Each
  group's own `consolidated_metadata` field is taken out of its metadata
  once nested (unless marked `must_understand`, which the group's build
  then refuses as zarrs's open does), so the map's values are held once.
  It nests the map as zarr-python's
  `ConsolidatedMetadata.from_dict` does: zarr-python writes it flat, one
  key per descendant, a group's entry with an empty map of its own, so a
  group's children are the keys one level below it; a nested entry no key
  names a child of keeps its own map, a top-level entry's is always
  replaced. Without consolidated metadata at the start, the walk lists as
  above, and a group below it with consolidated metadata of its own takes
  its arrays from it, and its child groups are named by it at every depth,
  each read from the store (`Origin::Named`, which carries the group's
  node in that map): xarray finds the groups by walking the ones that
  map built (`_iter_zarr_groups`) and reads each from the store
  (`Group.__getitem__` of the group it opens). A group named so takes its
  arrays from its own map, else from a listing; the listing's child groups
  are not walked, but a child the map names that the listing read is built
  from the metadata the listing read, not read again. So a map older than the store opens as it was written, as with
  `engine="zarr"`: a node added later is missing, a removed one is still
  there (its chunks read as the fill value), and shapes and attributes are
  the map's. `consolidated=False` (`Origin::Start { trust: false }`) does
  not read the root's map and lists the start group, its own map dropped,
  as xarray's `consolidated=False` does; a group below it keeps its own.
  Every node built from consolidated metadata is checked as one built from
  a listing (the node path, `must_understand`, Zarr v2). Before #199 the
  walk used consolidated metadata only to list a group's children and
  opened each child, reading every node's `zarr.json` and listing every
  group below the root (xarray writes the map on the root only): 41 reads
  and 10 listings for the 41-node store of #199, against zarr-python's one
  read.

  A `__` directory is read as one with any other name, where zarrs skipped
  it unread (a child of the root) or failed on it (deeper down). One with no
  metadata costs the three metadata reads (`zarr.json`, `.zarray`, `.zgroup`)
  each time its parent is listed (once per open), and is skipped. One holding Zarr v2 metadata or a
  bad `zarr.json` fails as under an ordinary name
  (`test_zarr_v2_metadata_under_a_reserved_name_is_refused_as_under_any`):
  a `.zgroup` fails a tree open (the Zarr v2 `NotImplementedError`) but not
  `open_dataset` of its parent, which skips child groups; a
  `.zarray` fails both; so does a `zarr.json` that does not parse or holds
  Zarr v2 metadata (`RuntimeError`). `engine="zarr"` ignores the `.zgroup`
  and `.zarray` in a v3 tree. These names are deliberately not
  special-cased.

`s3://bucket/prefix` stores (issue #135): `AmazonS3Builder` takes only the
bucket from an `s3://` URL, so `build_vanilla_s3` gives it `s3://bucket` and
applies the prefix with `PrefixStore`, built from the literal prefix
(`Path::parse`). Listings come back relative to the store's root; a store at
the bucket root has no `PrefixStore`. Names have the same `Path::from` problem
as local ones, with a different last step: the S3 client percent-encodes the
path again for the request, so S3 was asked for the key with the first
encoding in it (`é/zarr.json` became the key `%C3%A9/zarr.json`).
`LiteralKeys` decodes each path before it reaches `PrefixStore` and the S3
client, which then encodes the literal key once. A key `object_store` cannot
represent (an ASCII control character) raises `RuntimeError`, and a prefix it
cannot represent (`a//b`, `.`, `..`, a control character) raises
`ValueError`. When the requested group is missing, the `KeyError` names the
object, `s3://bucket/prefix/<group>/zarr.json`.

The cross-extension Session unwrap goes through `PySession.as_bytes()`
(msgpack-serde) and, on a session-cache miss or with the cache bypassed,
`icechunk::session::Session::from_bytes()`. Both
crates link the same icechunk minor so the format matches. PyO3 type
extraction can't reach across cdylibs, so the bytes path is the only
way to hand a live Session from icechunk-python to rustytree without
re-opening the repo.

## Module map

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
│   ├── logging.rs            # Opt-in stderr logging of icechunk requests (RUSTYTREE_LOG)
│   ├── store.rs              # filename_or_obj → AsyncReadableListableStorage
│   ├── icechunk_store.rs     # icechunk dispatch: unwrap Python Session, Repository::open
│   ├── url.rs                # Parse `s3://` / path inputs
│   ├── walk.rs               # Async hierarchy walk + glob prune
│   ├── node_location.rs      # Reading nodes whose names start with `__`
│   ├── positions.rs          # The listed positions of a read, 2 bytes each
│   ├── node.rs               # NodeData / VarMeta: per-group metadata snapshot
│   ├── array.rs              # ZarrsArrayHandle: lazy chunk reads via zarrs
│   ├── chunk_tasks.rs        # Chunks of one read as tasks; the decode runtime
│   ├── shards.rs             # Reads of part of a shard
│   ├── py_credentials.rs     # Refreshable credentials of icechunk-python sessions
│   ├── glob.rs               # group_filter= glob predicate (pre-discovery prune)
│   ├── dtype_dispatch.rs     # for_each_supported_dtype! macro
│   ├── error.rs              # RustytreeError (thiserror) + impl From → PyErr
│   ├── fixed_scale_offset.rs # numcodecs.fixedscaleoffset, as numcodecs decodes it
│   ├── transpose.rs          # transpose codec of fixed-size dtypes, decoded in tiles
│   └── test_support.rs       # Helpers shared by the unit tests
├── python/rustytree/         # Python package
│   ├── __init__.py
│   ├── backend.py            # RustytreeBackendEntrypoint + _RustyDataStore shim
│   ├── _decode_plan.py       # per-open decode plans (one decode per group layout)
│   ├── _index.py             # LazyIndex (lazy_indexes=True) and to_pandas_indexes
│   └── _array.py             # RustyBackendArray (xarray BackendArray adapter)
├── tests/
└── notebooks/                # KLOT demo + future tutorials
```

The Python decode path is inline in `backend.py` via the
`_RustyDataStore(AbstractDataStore)` shim — `StoreBackendEntrypoint`
handles the CF decode + data/coord split + `set_close` / `encoding`
plumbing, so there's no separate `_decode.py`. In an `open_datatree` of
more than one group, and with `lazy_indexes=True`, `_node_to_dataset`
repeats those steps itself (see *Decode plans* and *Lazy indexes*).

## Concurrency model

- Two process-global `tokio::runtime::Runtime`s, each created via
  `OnceLock` and never torn down: the main runtime (`runtime.rs`,
  multi-thread, default workers, at most `BLOCKING_THREADS` = **64**
  blocking threads, see below) runs the discovery walk and the I/O of
  lazy chunk reads; the decode runtime (`chunk_tasks.rs`, one worker per
  logical CPU, at most 16) runs only CPU work, chunk decodes and the
  icechunk walk's array builds, and is built on the first read of several
  chunks or of a shard inner chunk by inner chunk, or the first icechunk
  open of a group holding arrays.
  Neither is fork-safe.
- The icechunk walk builds each group's arrays from the snapshot
  (`Array::new_with_metadata`: CPU work, no I/O) as one job per group on
  the decode runtime, at most one per logical CPU (and 16) at once (#137).
  Before #137 each group was a `spawn_blocking` job, all started at once,
  and tokio's blocking pool started a thread for nearly every group: 236
  threads in the process right after an open of a 185-group remote tree,
  on a 12-CPU laptop. On a local 200-group icechunk repository opened by
  path (1200 arrays, same laptop, release builds, medians of 8 fresh
  processes) the peak during the first open went from 261 to 82 threads;
  the walk took 9 ms instead of 12 ms, and the open as a whole (0.37 to
  0.38 s) did not
  change. On a local store the eager pre-fetch still starts blocking
  threads (16 to 71 `rustytree-tokio` threads in that case, 12 of them the
  workers): `object_store`'s `LocalFileSystem` runs every file read on
  tokio's blocking pool, which a remote store's reads do not use. The
  vanilla walk of a local plain Zarr store reads its metadata files the
  same way; #146 caps that pool (next item).
- The main runtime's blocking pool keeps at most `BLOCKING_THREADS`
  (**64**, a constant in `runtime.rs`) threads (#146); tokio's default is
  512. `object_store`'s `LocalFileSystem` runs every file operation of a
  local store (plain Zarr or Icechunk) as a `spawn_blocking` job on it, a
  `get` as two (open, then read). The vanilla walk's listings read each
  child's `zarr.json`, as many listings at once as the walk semaphore
  allows (below); below consolidated metadata it reads nothing. Before
  #146 and #177 the walk read the
  `zarr.json` of every discovered group and array at once, so a local open
  started a thread for most of those reads. Jobs beyond the cap wait in
  tokio's queue, which they share with icechunk's own `spawn_blocking`
  jobs (asset decodes) and hyper's DNS lookups. zarr-python runs all local
  file I/O on one executor of `min(32, CPUs + 4)` threads
  (`zarr.core.sync`, `threading.max_workers`). The cap is at least
  `READ_CONCURRENCY` (a compile-time assertion), so the up to 32 chunk
  fetches of one read of an unsharded array never wait for a thread when
  nothing else runs. A read of a sharded array by inner chunk keeps at
  most 40 ranged requests in flight (4 shards of `RANGE_CONCURRENCY` = 10,
  from zarrs's split of the 32 between shards and inner chunks, checked by
  a test in `runtime.rs`), also under the cap.
  Measured on a 12-CPU laptop (release builds, medians of 8 fresh
  processes, main and the cap alternated): the first open of a local
  200-group plain store (`benchmarks/synthetic_tree.py`) peaked at 112
  threads instead of 253 (226 to 360 over 16 runs), of a 61-group one at
  112 instead of 122 (103 to 221); open and walk times did not change
  beyond run-to-run noise (0.84 to 0.87 s and about 0.2 s of walk at 200
  groups), nor did caps of 32 or 128. A 64-chunk read of 84 MB from a local
  Zarr v3, sharded or Icechunk array read at the same speed (3.9 to 4.6
  GB/s, one thread or eight at once). Peak threads with eight reads at
  once: Zarr v3 132 instead of 300, Icechunk 132 instead of 249, sharded
  114.5 instead of 107; with one read, Icechunk 124 instead of 237, Zarr v3
  106.5 against 104 and sharded 67 on both.
- A `tokio::sync::Semaphore` (`max_concurrency=` kwarg of
  `xr.open_datatree`, default permits = **32**) caps the vanilla walk's
  group discovery (in-flight group opens and child listings) and how many
  eager pre-fetches of self-named coordinates run at once. It does not
  gate the build of each group's arrays once every group is listed (no
  request: each is built from the metadata its group's listing read or
  consolidated metadata gave), lazy reads after the open, or the chunks of
  one read.
- The whole walk is one `runtime.block_on(...)` from the PyO3 boundary;
  the GIL is held only for the final dict marshalling.
- A lazy read (`read_subset`) is one `runtime.block_on(...)` on the calling
  Python thread, with the GIL released. A future polled by `block_on` runs
  on that thread, so a read of several chunks does not stay in that future:
  each chunk is fetched in its own runtime task (`src/chunk_tasks.rs`) and
  decoded on a second runtime of rustytree's own, the decode runtime (one
  worker thread per logical CPU up to `MAX_DECODERS` = 16,
  `rustytree-decode`, built on the first read of several chunks or of a
  shard inner chunk by inner chunk, or the first icechunk open of a group
  holding arrays, see above), and the calling thread only waits and collects
  (#97). The main runtime's workers never decode, so they stay free to poll
  I/O. Decoding on tokio's blocking pool kept the workers free too, but
  spread the decodes over every pool thread, and each thread's allocator
  arena kept its last decode's buffers (measured on a
  12-CPU laptop: reading 0.9 MB cut from 200 chunks of 480 KB grew peak RSS by
  60 to 89 MB); on the decode runtime they stay on a fixed set of
  threads. At most `READ_CONCURRENCY` (**32**, a constant) chunks of one
  read are in flight at once, fewer for a codec chain that zarrs decodes in
  parallel within a chunk (sharding; a shard read by inner chunk has up to
  10 byte-range requests in flight, see *Sharded arrays*), and at most one
  decode per logical
  CPU (`available_parallelism()`, which follows cgroup CPU quotas), and
  never more than 16, of one read is running or queued at once (`Decoder`,
  a per-read semaphore, so one read's decodes never queue far ahead of
  another's). The cap of 16 bounds what a read holds in decoded form on
  any host; on a 12-CPU laptop, under the cap, it costs nothing, and its
  cost above 16 CPUs was not measured.
- What one read holds besides its output: the encoded bytes of the chunks
  in flight (up to 32), and per decode slot one chunk being decoded with
  its intermediate buffers. On the cut and stepped paths a decoded chunk
  that the selection takes only part of never leaves its decode thread:
  the elements the read selects are gathered there, and only they go back
  to be copied into the output; a decoded chunk that lies wholly inside a
  cut goes back as it is, being all selected (#193).
  Measured on a 12-CPU laptop: reading 48 MiB as 192 whole chunks grew peak
  RSS by about 60 MiB (`main`: 98 MiB, which holds the decoded bytes and a
  converted copy at once); reading 0.9 MB cut from 200 chunks of 480 KB, by
  11 to 17 MB (`main`: 3 MB, one decode at a time). The overhead scales with
  the number of decoders (one per logical CPU, at most 16), not with the
  size of the read: about 1 MB per decoder for that cut, so about 19 MB at
  the cap (extrapolated from the 12-CPU runs, not measured on a larger
  host). A read of exactly one whole chunk or shard of an integer or float
  dtype holds its output and the encoded chunk, not a second, converted
  copy (#179); `bool` and strings are still converted, as before. Reading
  one 32 MiB chunk, or one shard of 256 KiB inner chunks, of compressible
  `float32` grew peak RSS by 37 to 41 MiB from a local plain store and 42
  to 46 MiB from a local icechunk repository, against 64 to 68 and 69 to
  73 MiB before (release builds, 12-CPU laptop, a fresh process per read,
  three runs each; `tests/test_one_chunk_reads.py`). A shard's inner
  chunks decode on zarrs's rayon pool, one thread per logical CPU, and
  each thread adds a little to that peak (about 0.3 MiB here). A
  by-chunk read of several shards (one that is not exactly a set of whole
  shards) of an array whose only codec is `sharding_indexed` does not hold
  a decoded shard when the shard's inner chunks hold at least 4 KiB
  decoded each (#193, #208): a shard whose inner chunks it all touches is
  then decoded inner chunk by inner chunk. A shard of smaller inner chunks
  is still decoded whole, as is a shard read alone and exactly, one read
  alone in part that would not hold less by inner chunk (#210, below), each
  shard of a read of exactly whole shards, a shard of an array with a codec
  around
  `sharding_indexed`, and each shard of a whole-chunk read of a
  variable-length (`string`) dtype. A chunk that lies wholly inside a by-chunk read is copied into the
  output from its decoded buffer, not gathered into a new one first. The
  parts of such a shard go to the calling future batch by batch as they are
  decoded, and are copied into the output while the rest of the shard
  decodes, when what the read takes from the shard exceeds the fetched shard
  by more than the batches that can wait to be copied: the channel's 4
  (`PARTS_IN_FLIGHT`), the one being sent and one per decode slot
  (`streams_batches`, `Decoder::most_parts_waiting`; #212). What the read
  takes is counted from the selection, inner chunk by inner chunk
  (`ChunkSelection::selected_in`, `held_bytes`), not from the decoded inner
  chunks: a stepped or cut selection that touches every inner chunk but
  takes a small share of each holds only that share collected. Streamed, the
  read holds, besides its output, the fetched shard (until its last inner
  chunk is decoded) and those waiting batches, not every part. A shard whose
  taken elements do not outgrow its stored size by that margin, such as an
  uncompressed shard, or in the measured zstd and lz4 stores (64 MiB shards
  of 1 MiB inner chunks stored in 17.0 to 19.1 MiB) every 4th element or
  fewer, sends all its parts together once the last is decoded, as #208 did:
  streamed, it gained nothing and peaked higher, because the calling thread
  copies into the output more slowly than the decode threads decode, so
  batches wait, and each decode thread's allocator arena keeps the buffers
  it decoded. Measured on a 12-thread laptop (release builds of this change
  at `4c7a2d2`, of `main` at `b5711c9` and of `0d2c91d` before #208,
  `float32` from a local store, the growth of peak RSS in a fresh process,
  five runs each, builds alternating), this change against `main` and before
  #208: a shard plus one element, zstd, a 64 MiB shard of 1 MiB inner chunks
  94.7 to 103.4 (144.8; 142.2 to 142.5) MiB, of 4 KiB inner chunks 104.9 to
  112.9 (137.5 to 138.1; 131.3 to 131.5), a 32 MiB shard of 512 KiB inner
  chunks 50.5 to 51.6 (74.7; 72.9 to 73.4); blosc lz4 with shuffle, 64 MiB
  of 1 MiB inner chunks 101.3 to 109.3 (154.2 to 154.3; 148.5 to 148.8);
  every 2nd element of two such 64 MiB shards, zstd 112.3 to 118.4 (149.1 to
  151.1; 265.5 to 267.2), lz4 121.9 to 129.2 (153.6; 269.5 to 271.3);
  columns 0:512 of 1024 of two 64 MiB 2-D shards, zstd 113.1 to 116.2 (149.2
  to 152.1; 258.7 to 269.0), lz4 115.9 to 124.6 (153.7; 268.6 to 274.1). In
  these stores every 4th, 8th, 16th and 64th element and columns 0:64
  collect, as `main` does; zstd every 4th element peaked 88.3 to 89.9 (83.6
  to 88.2; 265.2 to 268.4) in those runs and 81.4 to 90.1 against 81.2 to
  89.9 in 20 more, the builds' order swapped each run. Uncompressed shards
  stay as with #208 and above their figure before it: 64 MiB of 1 MiB inner
  chunks 152.4 to 153.5 (153.0 to 153.3; 129.0 to 129.4), of 4 KiB inner
  chunks 135.7 to 136.7 (135.7 to 137.0; 130.5 to 130.8), 32 MiB of 512 KiB
  inner chunks 76.6 to 77.9 (77.4 to 77.8; 66.4 to 66.7). Decoding the inner
  chunks straight into the output, as `read_whole_chunks` decodes whole
  chunks, would leave no parts and no per-inner-chunk buffers, but needs a
  shared output and new `unsafe` (not done). A read of part of one shard
  that touches its every inner chunk is decoded the same way when that is
  estimated to hold at least 2 MiB less than zarrs's whole decode
  (`LoneShard`, `LONE_SHARD_MARGIN`; #210). The whole decode holds the
  decoded shard and, beside it, the larger of the fetched shard and a
  converted copy; by inner chunk, the read holds what it takes of the shard,
  the fetched shard and the parts that wait to be copied, or, where those are
  not streamed, all of them (of a pointwise read, with the row of each point
  once an inner chunk along the other axes), and the inner chunks being
  decoded. The waiting batches and the decode slots follow the CPU count (17
  and 12 on 12 CPUs), so the choice depends on the host, and on how large the
  shard is next to its inner chunks. On 12 CPUs, of zstd shards stored in
  27 to 30% of their size, all but the last element of a shard is read
  by inner chunk from 64 MiB of 1 MiB inner chunks, 32 MiB of 512 KiB, 16 MiB
  of 64 KiB and 8 MiB of 64 KiB, but decoded whole, as before, from 32 or 16
  MiB of 1 MiB, 8 MiB of 256 KiB and 4 MiB of 64 or 256 KiB; every 8th element
  is read by inner chunk from 32 MiB of 1 MiB, 8 MiB of 256 KiB and 4 MiB of
  64 KiB, and decoded whole from 16 MiB of 1 MiB and 4 MiB of 256 KiB. On 4
  CPUs all but the last element of 32 MiB of 1 MiB, and every 8th element of
  any of these, is read by inner chunk. Decoded whole on any host: nearly all
  of an uncompressed shard, any part of a shard of about 1 MiB or less, and
  over half of a shard of strings (the estimate leaves their text out, and all
  but one of 2,097,152 strings peaked higher by inner chunk).
  Measured (release builds of this change and of `main` at `df1da1a`,
  `float32` in a plain store on local disk, 12-thread Intel i7-9750H laptop
  also running other work, five runs each, the builds alternating), the growth
  of peak RSS over one read in a fresh process, this change (`main`), in MiB:
  all but the last element of a shard, zstd, 64 MiB of 1 MiB inner chunks 95.5
  to 97.9 (139.2 to 139.7), 32 MiB of 512 KiB 49.7 to 53.1 (70.2 to 70.7), 64
  MiB of 4 KiB 106.0 to 110.3 (129.1 to 129.6); blosc lz4 with shuffle, 64 MiB
  of 1 MiB 105.1 to 110.1 (145.0 to 145.4); every 8th element, 64 MiB of 1
  MiB, zstd 50.1 to 56.1 (139.5 to 139.7), lz4 58.1 to 58.3 (144.6 to 145.3),
  uncompressed 95.9 to 96.6 (128.2 to 128.3); every 2nd, uncompressed, 112.5
  to 116.0 (127.9 to 128.3). Every 16th row of two
  32 MiB shards grows 24 to 26 MiB instead of
  132 to 134 (release builds, 12-CPU laptop, three to five runs each). On icechunk, a
  chunk or shard stored in more than 12 MiB is held twice while it is
  fetched: icechunk splits the request (its `ideal_concurrent_request_size`,
  12 MiB by default) and collects every part before copying them into one
  buffer (icechunk 2.5.0; measured with icechunk-python alone, 31.8 MiB of
  growth for a 16 MiB uncompressed chunk, 16.4 MiB with the request left
  whole; #194).
- A read of one chunk, and a whole-chunk read of a variable-length dtype
  (vlen `string`), run on the calling thread as before, except that the
  inner chunks of a shard read inner chunk by inner chunk are decoded on the
  decode runtime, also when it is the only chunk touched. `max_concurrency`
  bounds group discovery and how many eager coordinate pre-fetches run at
  once; it does not bound the per-group metadata phase of the open, lazy
  reads after the open, nor the chunks within one read, and there is no setting for the read
  limit. Before #97 every chunk of a read was decoded on the calling
  thread, which capped one read at one core whatever `max_concurrency` was.

- A process-global session cache (`icechunk_store.rs`) keeps up to **8** live
  icechunk sessions, keyed by the exact session bytes, with least-recently-used
  eviction. `store::build_store_from_spec` goes through it, so a repeat open of
  the same `bytes` source and every per-array reopen after unpickling share one
  `Arc<RwLock<Session>>`: a new session (`Session::from_bytes` on a miss or
  when the cache is bypassed) fetches the snapshot on its first `list_nodes`,
  and a reused one already holds it. An `s3://` URL opened as an icechunk
  repository with anonymous or environment credentials also puts the session
  it opened in the cache, under that session's bytes, for the handles revived
  from its pickles: an anonymous open reuses an entry with equal bytes, and an
  environment one replaces it (`SessionCache::replace`), because the bytes say
  `from_env` and not which keys were resolved. So sessions with equal bytes
  share one live session, except that a URL open with environment credentials
  reads through its own. Separate `Repository.open` calls of the same snapshot usually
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
        (or xr.open_groups(...): the same path up to step 7)
   │
   ▼  (xarray plugin loader → entry point)
RustytreeBackendEntrypoint.open_datatree           [python/rustytree/backend.py]
  (.open_groups_as_dict; both walk with _walk_groups, steps 1 to 6)
   │  • Globs come only through `group_filter=`; `group=` is literal
   │  • Normalise `group=` with zarr-python's `normalize_path` rule
   │    (backslash is a separator, empty segments dropped, `ValueError`
   │    on a `.`/`..` segment), joined onto `/` first for open_datatree
   │    and open_groups, not open_dataset (docs/usage/groups.md, `group=` and
   │    `group_filter=`)
   │  • Translate Session/IcechunkStore inputs to bytes via
   │    PySession.as_bytes() — cross-extension handoff
   │
   ▼  (one PyO3 call, GIL released around `Python::detach` + block_on)
_rustytree.open_datatree(source, *, group, branch, tag, snapshot_id,
                         storage_options, max_concurrency, recursive, glob,
                         eager_coords, drop_variables, consolidated,
                         _ancestors)
   │  • _ancestors: private, open_datatree(group=) with
   │    include_ancestor_coords only: walk each ancestor of `group`
   │    too (recursive=False), in the same call
   │
   ▼  Rust: runtime.block_on(...)
1. Build WalkSource:
     • bytes      → cached_bundle_from_session_bytes (session cache,
                    else Session::from_bytes)
     • local path → auto-detect icechunk vs vanilla
     • s3:// URL  → with branch / tag / snapshot_id: icechunk
                    (Repository::open + readonly_session);
                    otherwise vanilla S3
2. walk::walk_recursive(source, root, max_concurrency, recursive,
                         consolidated, ancestors, glob, eager_coords,
                         drop_variables)
     • Icechunk: snapshot walk via Session::list_nodes (fetches the
       snapshot on a new session; in memory on a cached one)
       (one parse per group from `user_data`)
     • Vanilla: start (root's zarr.json first for a group= below the
       root, read once per call through the RootCell; its map parsed as
       JSON whole, but only the entries the walk's Cover needs built:
       the group's subtree and its ancestors' children); below a start
       group with consolidated metadata every node is built from it,
       nothing else read; a map key no node can have refuses the walks
       that take its group's children alone; otherwise discover_groups
       (recursive Box::pin + try_join_all), gated on a 32-permit
       semaphore, then each group's arrays built from the metadata the
       listing read (each zarr.json read once)
     • Glob predicate prunes subtrees that can't match (vanilla:
       skips their listings; icechunk: skips
       Array::new_with_metadata)
     • recursive=False short-circuits to a single NodeData
     • ancestors: the subtree, then each ancestor alone, closest
       first, its listing taking the group the walk before read as
       read; nodes returned in that order
3. eager_phase: parallel try_join_all over 1-D self-named coords
     (gated on the same semaphore), numeric and vlen string, only when
     eager_coords is true and within their element caps; never a
     dropped var (drop_variables), a var in a group the glob
     post-filter drops (step 5), any other vlen string var, or a
     fixed-width <U string coord
4. Build PyDict[path → {path, attrs, vars: [{name, dims, dtype,
   shape, attrs, sig?, handle, eager_data?}]}]
   │
   ▼  Back in Python (RustytreeBackendEntrypoint)
5. If glob → _filter_by_glob(tree, pattern) — PurePosixPath.match
   plus auto-include ancestors
6. If literal `group=` not in tree → KeyError; open_datatree takes the
   ancestors it merges (step 8) out of the same tree (an ancestor not
   in it → KeyError); the Rust call has returned, so the root's map is
   let go before anything is decoded
7. _group_datasets: for each (path, node):
     • _RustyDataStore(node, plans) — AbstractDataStore shim
     • one group: StoreBackendEntrypoint.open_dataset(store, ...)
        → decode_cf_variables, data/coord split, set_close, encoding
     • more than one group: the same steps in `_node_to_dataset`, the
        decode replayed or recorded (see *Decode plans*)
8. open_groups_as_dict returns the groups          → dict[str, Dataset]
     (keys relative to a given `group=`, "." for the group itself).
   open_datatree re-roots a literal `group=`, merges (by default) its ancestors'
   variables that fit (`_merge_ancestors`), then
   _datatree_from_groups(groups)                     → xr.DataTree
     (one node per group, attached to its parent through the
     `children` setter; as `datatree_from_dict_with_io_cleanup`,
     without its second copy of every node; on any error it rebuilds
     with that helper, so the error is `from_dict`'s own)
```

When the caller passes a literal `group=/foo`, the rust walk
surfaces absolute paths (`/foo`, `/foo/bar`, …) and the entrypoint
re-roots them at `/` to match xarray's subtree contract. Glob
results stay rooted at `/` — matched paths can span siblings without
a common non-root prefix.

## Decode plans

A radar store holds hundreds of groups with a handful of layouts, and
xarray's CF decoding of a group depends on its layout and the decoding
options alone (the variable names, and each variable's dtype, dimension
names, attributes and codec setup), except where xarray infers a CF time
dtype from the stored values. The walk gives every variable a signature
string holding those (`var_signature` in `src/walk.rs`, built off the GIL;
the shape and chunk shape are left out, except that a sharded array on a
`regular` grid keeps its shard shape). An `open_datatree` or `open_groups`
of more than one group makes one `OpenPlans` (`python/rustytree/_decode_plan.py`) and drops
it with the open:

- `_RustyDataStore.get_variables` makes each variable's setup (its dtypes,
  decoded `_FillValue` and codec keys of `encoding`) once per signature, and
  records the group's layout key: its variable names with their signatures,
  and whether each one's values are in memory.
- `_node_to_dataset` resolves the group's decoding options as without plans
  (`_time_decoding`: default time decoding becomes
  `CFDatetimeCoder(infer_dtype="metadata")`, see *CF time decoding* in
  `docs/usage/times.md`) and asks `_decode_plan.replay` for the group, keyed by
  its layout and its `coordinates` attribute. For a group of a planned layout
  it gets the group rebuilt from the plan around its own arrays, attributes
  and encoding. Otherwise it decodes the group itself through
  `decode_cf_variables`, exactly once, and for the first group of a layout
  hands the result to `_decode_plan.record`, together with
  copies of the inputs `replay` took before the decode. `record` notes how
  each decoded variable was made from its input: the
  `_ElementwiseFunctionArray` functions xarray put over the input array, and
  where each attribute and encoding entry came from (the input's own attrs
  or encoding, or a constant).

The decoding options are not part of the key. Every group of one open is
decoded with the same options, as `_time_decoding` resolves them for the
group's variable names: a per-variable mapping resolves by name, and the
names are part of the layout, so two groups of one layout in one open are
always given equal options for each of their variables; and plans are never
shared between opens. The options only decide whether an open uses plans at
all (`_plannable_options`): it does when every option is of a type the
plans recognise, that is a plain value (str, bool, None), exactly a
`CFDatetimeCoder` or `CFTimedeltaCoder` whose settings are plain values, a
per-variable mapping (exactly a `dict`, or the false `_FalsyDict` an empty
`decode_times` mapping resolves to) with str names and recognised values, or
a list of plain values (`drop_variables`). Every default open carries the
two coders, so plans are used on default opens. A coder subclass, which may
decode in its own way, or any value not listed, leaves every group of the
open to xarray.

CF times: with metadata inference xarray wraps a time variable in
`functools.partial(_decode_cf_datetime_as, dtype=...)`, which checks every
decoded chunk against the dtype metadata gave. A replay puts the same
function over the group's own array, so a replayed group whose values need
another dtype raises xarray's `ValueError` when they are decoded (at open
for a dimension coordinate on a default open, whose index decodes it, and at
the first read otherwise), as without plans. Where xarray infers the dtype
from the first and last values instead (a caller's
`CFDatetimeCoder(infer_dtype="data")`, and the metadata coder where metadata
cannot decide, such as `days since 0001-01-01` with a standard calendar),
the step is `xarray.coding.times.decode_cf_datetime`, and that
dtype belongs to the group's values: such a layout is not planned. A
timedelta's dtype comes from its `dtype` attribute or the coder's
`time_unit`, and its step (`decode_cf_timedelta`) is replayed. Any other
step that declares a `datetime64`, `timedelta64` or `object` dtype is not
recognised and its layout is not planned, so a change to xarray's time
decoding falls back to xarray rather than to a wrong dtype.

No group's inputs are decoded twice: xarray may change an input variable's
attributes in place while decoding it (it pops `_FillValue` and
`missing_value` when `concat_characters=False`, and adds a time variable's
`units` and `calendar` to its bounds variable), so a second decode of the
same inputs would give another result; the plan is made from the copies.
An error raised by xarray's decode reaches the caller as it is, as without
plans. Nothing in the plans touches process-wide state: no warning filter,
registry or display function is used or replaced, nothing in xarray is
replaced, and no lock is shared between opens.

Decode warnings: xarray issues them from its decode, at the first frame
outside xarray, which is the `decode_cf_variables` call in
`_node_to_dataset` (`rustytree/backend.py`), the same function as without
plans. A layout whose decode warns is planned like any other, since the
plan describes the decode's result, which is the same for every group of
the layout. Replayed groups do not go through xarray's decode, so a warning
xarray issues from its CF decode (for example "Ambiguous reference date
string" from metadata inference of `days since 1-1-1` with a non-standard
calendar, or a `SerializationWarning` about several fill values) is issued
for the first group of each planned layout in an open, not for every group:
fewer copies of the same warning than without plans. Warnings issued later,
when values are decoded (an index built, a variable read), are issued as
without plans. A layout whose time dtype is read from values is not
planned, so its warnings (such as "Unable to decode time axis") are all
issued as without plans. The `FutureWarning` for the deprecated
`use_cftime` keyword is issued by rustytree once per open before any
decode, with or without plans.

Warnings issued when a `Variable` or a group Dataset is constructed, such as
xarray's `UserWarning` "Duplicate dimension names" for a variable `v(x, x)`,
are issued for every group, replayed groups included, but from other lines
of code than on earlier releases (a replayed group's variable is built in
`_decode_plan`, and the Dataset in `_group_dataset`). So the number of
copies shown can differ from earlier releases: under an "always" filter,
because a replayed group skips the copies the decode itself makes (for that
warning on a local tree of three such groups: 24 copies on `main` and with
plans off, 22 with plans on), and under Python's default filters, which show
a warning once per location, because the locations differ. A group with a
variable that repeats a dimension name is built by the Dataset constructor,
as on earlier releases (the coordinates route copies each variable more
often, and xarray warns at every copy).

Anything a plan cannot reproduce exactly is decoded by xarray, as without
plans: another wrapper than `_ElementwiseFunctionArray` (a boolean or
endianness wrapper, character stacking), a new mutable attribute or encoding
value, an `object`-dtype input, a time step whose dtype was inferred from
values or that is not recognised (above), and any exception while making or
replaying a plan (a replay changes none of its inputs, so xarray then
decodes them as they came from the store); and every group of an open with a
decoding option `_plannable_options` does not recognise. An exception while
making or replaying a plan, or while building a group Dataset from its
coordinates, is logged at DEBUG level (loggers `rustytree._decode_plan` and
`rustytree.backend`) with its traceback and the group's path, so that a bug
in that code shows as more than a lost speed-up.

The plans rely on these xarray names that are not part of xarray's public
API:

- `xarray.coding.common._ElementwiseFunctionArray`: its constructor, and
  its `array`, `func` and `_dtype` attributes;
- `Variable._data`;
- the `fastpath=True` argument of the `Variable` constructor, used only in
  `_decode_plan` (a replayed variable). `backend.py` builds every input
  variable of every open (`open_dataset`, one-group and tree opens) with the
  public constructor, as `main` did; `_index.py` uses `fastpath=True` for
  its lazy index variables, as before;
- `xarray.coding.times._decode_cf_datetime_as`, read only, to recognise the
  metadata time step by identity;
- `xarray.coding.times.decode_cf_datetime` and `decode_cf_timedelta`, which
  are not underscore-prefixed, but not part of xarray's exported API either,
  read only, to recognise the other time steps by identity.

`_decode_plan` imports each under a guard. The first three are checked at
import (the wrapper keeps what the plans read, and a `Variable` built with
`fastpath=True` keeps the wrapper as `_data`); when one is missing or
behaves otherwise, `_decode_plan.ENABLED` is False and every group is
decoded by xarray. A missing time function only makes the time steps it
would recognise unplannable, so those layouts are decoded by xarray for
every group and the others are still replayed.

In every `open_datatree` of more than one group, with or without plans
(`ENABLED` False included), and in every `lazy_indexes=True` `open_datatree`, the
group Dataset is built as the `Coordinates` of all its variables with the
data variables demoted (`Coordinates.to_dataset().reset_coords(...)`),
which skips the constructor's merge; a group with a variable named like a
dimension it is not the 1-D coordinate of, or with a variable that repeats
a dimension name, is built by the constructor, which checks that.

What plans cost where they save nothing: on a local tree of 2,000 groups
that all have different layouts, so that every group is recorded and none
replayed, an open took about 3 to 6 percent longer and held about 10 MB
more transient memory than with plans off (measured in review, build not
recorded; the open does not stop recording after a number of layouts that
do not repeat).

How much a plan saves is in the Python decode step of each replayed group;
the pull request (#149) reports the measurements.

## Lazy indexes

`lazy_indexes=True` (on `open_datatree`, `open_groups_as_dict` and
`open_dataset`) changes two
steps of the open path above. The Rust call gets `eager_coords=False`, so
step 3 skips the numeric 1-D self-named coordinates and they stay lazy
behind their handles. Step 7 then builds each Dataset with its indexes in
place: `_node_to_dataset` repeats the steps of
`StoreBackendEntrypoint.open_dataset` (`decode_cf_variables`, the data/coord
split, `set_close`, `encoding`) and hands the coordinates to the `Dataset`
constructor as `lazy_indexed_coordinates` (`python/rustytree/_index.py`)
builds them: every coordinate xarray's default pass would index
(`coord.dims == (name,)`) gets a `LazyIndex`. With them already indexed,
xarray's `_maybe_create_default_indexes` reads nothing, except a shadowed
coordinate (below), which is left un-indexed for it. (Attaching the
indexes afterwards with `attach_lazy_indexes`, as `open_dataset` and the
merged subtree root below still do, costs a `Dataset.assign_coords` per
group: a copy and a merge of the whole Dataset.)

On a literal `group=` subtree open with `include_ancestor_coords=True`,
`open_datatree` (`python/rustytree/backend.py`) merges the ancestors'
Datasets onto the subtree root (`_merge_ancestors`): every ancestor
variable, coordinate or data variable, except one whose name a nearer group
(the root, then closer ancestors) holds, kept or left out, and one that does
not fit beside the variables kept so far (`_fits`): a dimension of another
length there; a name that is a dimension there it is not on alone, for a
scalar or a data variable; a dimension named like a variable there that is
not on it alone and is a scalar or a data variable. xarray rejects a scalar
`t` beside a variable on `t` (#181). It finds a data variable `t` on other
dimensions beside one ambiguous (a `UserWarning`) and makes it a coordinate
when it next rebuilds the Dataset, which an open does only when the merged
root has an indexed coordinate: `assign_coords` on a lazy open, the
default-index pass on a default open with `create_default_indexes=True`,
and nothing on one with `create_default_indexes=False` (#182); a non-index coordinate
`t` stays a coordinate either way and is merged in. Leaving those variables
out keeps each of the root's own variables as `engine="zarr"` has it. Since
no name is then in two of the merged Datasets, xarray's merge overrides
nothing and never has to pick a status; the merged root keeps the subtree
root's attrs and closer. That merge runs on un-indexed Datasets (the
ancestors' nodes come from the open's one Rust call, their coordinates
pre-fetched as the subtree's (not with `lazy_indexes=True`), and are
decoded with no index, and the subtree root is built without one), exactly as on a default open, and `attach_lazy_indexes` runs on the
merged root afterwards. Merging Datasets that already carried a `LazyIndex`
would align them, and outer-join a child's own copy of an ancestor's
coordinate with the ancestor's, where the default open lets the child's
copy win.

So xarray's default-index pass does read one kind of coordinate: a
shadowed one. A node's dataset view puts an inherited coordinate over the
node's own variable of the same name, and the pass
(`map_over_datasets(_maybe_create_default_indexes)` in
`xarray/backends/api.py`) rebuilds each node from that view. When a
descendant group has its own variable `name` on dimensions other than
`(name,)` and an ancestor's `name` is already indexed when the pass runs,
the descendant's variable is lost (#152); on a default open and with
`engine="zarr"` no ancestor is indexed yet, so it survives. Right before
building the tree, `open_datatree` therefore calls
`_unindex_shadowed_coordinates` (`python/rustytree/backend.py`), which
puts every such ancestor coordinate back as a default open holds it (after
the merged subtree root got its indexes): its unread backend variable,
from `unindexed_coordinate` (`_index.py`), with no index and the group's
closer kept. The pass then gives it a `PandasIndex`, which reads it, and
every node comes out as on a default open; with
`create_default_indexes=False` it stays unread, and a selection or dask
chunk of it reads only its own range. The check
looks up each indexed name of each group's ancestors among the group's
variables: about 0.6 ms on a 205-group tree with 2,338 variables
(coordinates included), 0.9 ms with one clash to put back (release build of
96ce70b, 12-thread i7-9750H, local disk, medians of 30 opens after a
warm-up in each of 3 fresh processes: 0.62 to 0.63 ms and 0.93 to 0.94 ms).
`open_dataset` builds no tree and needs no such step.

Besides a shadowed coordinate (read by xarray's pass, so only with
`create_default_indexes=True`), reads can remain at open from one place
that compares coordinates by value: DataTree's parent/child alignment
check, made when step 8 attaches
each node to its parent (as in `DataTree.from_dict`).
Each node gets its own `LazyIndex`, so when a child group stores its own
copy of an ancestor's dimension coordinate, the check calls
`LazyIndex.equals` on two different objects and both coordinates are read.
Only coordinates stored once, at the level the children inherit from, stay
unread at a tree open. String dimension coordinates, vlen and fixed-width
(`<U`), are not pre-fetched with `lazy_indexes=True` and stay lazy like
numeric ones. Before its read the lazy coordinate reports the dtype its read
is predicted to produce (`_read_dtype`, which `attach_lazy_indexes` finds
through the `LazilyIndexedArray` around the backend array): an unread vlen
string coordinate is declared and read as `StringDType`, so the coordinate,
its selections and its index report the dtype of `engine="zarr"` and of a
default open, without a read. A
selection that keeps no label, used before the read, builds its empty
`pandas.Index` from one placeholder value of that dtype (`_no_labels`), so
it keeps the pandas dtype (`str` for strings) that a selection of read
labels keeps, and it is an empty `CFTimeIndex` where the coordinate is
predicted to decode to cftime dates (`_reads_cftime`: declared `object`,
with CF `units` in its `encoding`).

That dtype is a prediction, and the read decides: once the coordinate is
read, it and every selection of it report the dtype of the values the read
gave (`_LazyLabels.read_dtype`), which is what a default open, built from
those values, reports. The two differ where xarray picks the decoded dtype
from more values than the prediction saw: a CF datetime whose dtype xarray
inferred from the first and last values (a caller's
`CFDatetimeCoder(infer_dtype="data")`, or default decoding where metadata
cannot decide) while a value between them needs `cftime` or a finer
resolution; and a CF timedelta decoded with a `time_unit` coarser than its
values need, which xarray decodes to a finer resolution. Default time
decoding (`backend._time_decoding`) infers a CF datetime's dtype from
metadata, and a decode of values that need another dtype raises
`ValueError` (xarray checks every decoded chunk), so there the read
cannot report another dtype.

**One rule for selections.** A positional selection taken before the read
never reads its own range. Its `_LazyLabels` holds a reference to the
coordinate's `_LazyLabels` and the positions it selects in the coordinate
(a `range` for slices of slices, an integer array once an array key is
involved; a selection of a selection composes its key onto those positions,
`_LazyLabels.select`). When its labels are first needed, it reads the whole
coordinate through the coordinate's holder (the one shared read) and takes
`index[positions]` from the read `pandas.Index`, in memory, as a default
open selects from its index; then it drops the reference. Because xarray
then always decodes the whole coordinate, the values, dtype, index type and
`.sel` results of every selection after the read are a default open's by
construction, whatever the dtype and the decoding options, with no case
that depends on how xarray decodes. The cost is that the first use of a
slice of an unread coordinate reads the whole coordinate (once), not only
the covering range.

`attach_lazy_indexes` replaces each such coordinate with a real
`xarray.IndexVariable`, as on a default open, and puts the laziness inside
its data object. Four small classes in `_index.py` do this:

- `_LazyLabels` holds the labels of a coordinate or of a selection of it.
  A coordinate's holder (`_LazyLabels.of`) keeps the backend variable until
  the first access, then the `pandas.Index` built from it, and drops the
  variable. Data already in memory and a length-0 array are taken as read
  when the holder is made, so the backend is never called for them. A selection's holder keeps the
  coordinate's holder and its positions, as above. It is not locked (a race
  costs a duplicate read, not a wrong answer) and pickles with whatever it
  holds, so objects pickled before the read read once per unpickled
  process. It records the dtype of the values the coordinate's read gave
  (`read_dtype`).
- `_LazyIndexingAdapter` is a `PandasIndexingAdapter`, the data object of
  every `IndexVariable`, whose `pandas.Index` comes from a shared
  `_LazyLabels`. It overrides only what would otherwise read or would cast
  the read labels to the predicted dtype: the `array` attribute itself (the
  read; for an empty selection of an unread coordinate, the predicted empty
  labels, with no read), `dtype` (the prediction until the coordinate's
  read, then the read's), `__array__` (reads before it takes the dtype,
  which the base takes first), `shape`, `nbytes`, `_in_memory` and the
  reprs (answered from metadata while unread, for sizes, `repr`, HTML and
  `open_dataset(chunks=...)`), positional selection (`_index_get`: while
  the coordinate is unread a slice or a 1-D integer array composes a new
  selection holder, a slice that keeps every label shares this one, an
  integer or a multi-dimensional key gives a `_LabelsAt`, and an
  out-of-range integer raises `IndexError` at the selection, as on a
  default open, from a check of the key alone; only a dask (or other
  non-numpy) array, which cannot be composed without computing it, reads
  the shared labels and selects in memory as the base class does, unless
  its known shape selects nothing; once the labels are known every key
  takes the base class's selection), `transpose` (the identity in 1-D), and
  `copy`, `__deepcopy__` and `__reduce__` (every copy and every pickle
  shares the `_LazyLabels`, since a `pandas.Index` is immutable).
- `_LabelsAt` is the data of a selection that leaves the `IndexVariable`,
  taken before the read: a scalar or a multi-dimensional (vectorized) key.
  It holds an adapter over the coordinate's holder and the positions; when
  used it reads the whole coordinate (the shared read) and takes the labels
  with the base class's selection, as a default open does, so it has a
  default open's values and dtype. It keeps no labels of its own: each
  `get_duck_array` call takes them from the shared read again and returns
  a new array, so a deep copy, which shares this object
  (`CopyOnWriteArray.__deepcopy__`), still gets labels of its own. It sits
  under `CopyOnWriteArray` and, unless it selects nothing,
  `MemoryCachedArray`, as xarray wraps a lazy backend variable; one that
  selects nothing is not cached, so it reports the prediction until the
  read and the read's dtype after it.
- `_LazyIndexVariable` is an `IndexVariable` whose `load` and `load_async`
  perform the shared read. `IndexVariable.load` is a no-op, because an
  `IndexVariable`'s data is normally in memory; without the override
  `Dataset.load`, `compute` and `xr.load_dataset` would leave the
  coordinate backed by the store.

Because the coordinate is an `IndexVariable`, xarray's own code makes it
read-only (element writes raise `TypeError`, `.values =` and `.data =`
raise `ValueError`, and under pandas >= 3 `.values` returns a read-only
array; under pandas 2 a write into it is accepted on every engine, see
`docs/usage/lazy.md`, *Read-only coordinates*), keeps it out
of dask (`IndexVariable.chunk` returns a shallow copy, so `Dataset.chunk`
and `open_dataset(chunks=...)` leave it unchunked), and makes copies share
the immutable index. The one read is shared by the Dataset, its copies
(`create_variables` hands each a new `_LazyIndexVariable` over the same
`_LazyLabels`), the `LazyIndex`, every selection and every DataTree node
that inherits the coordinate. xarray's backend post-processing adds its
in-memory cache only to un-indexed variables; `_LazyLabels` is that cache
here.

A few operations need the labels themselves and so read the coordinate
(once, like every other read): `Dataset.equals` and `Variable.equals`
compare them, `dask.base.tokenize` hashes them, and `load` and `compute`
read them.

The design is tested with xarray 2026.12.0 and uses these non-public parts
of xarray (the module docstring of `_index.py` says what each is used for),
all from `xarray.core.indexing` unless named otherwise:
`PandasIndexingAdapter` (subclassed: its `array` slot and `dtype`, `shape`,
`nbytes`, `_in_memory`, `_index_get`, `__array__`, `transpose`, `copy`,
`_repr_inline_` and `__repr__` overridden, its `_dtype` slot set, its base
`_index_get` and `_convert_scalar` used on read labels, its constructor
used to build every in-memory index); `xarray.IndexVariable` (subclassed)
with its `fastpath=True` constructor, and `Variable._data` and
`Variable._in_memory`; `LazilyIndexedArray`; `ExplicitlyIndexedNDArrayMixin`
(with `vindex`), `NumpyIndexingAdapter`, `MemoryCachedArray`,
`CopyOnWriteArray`, `ExplicitIndexer`, `BasicIndexer` and
`VectorizedIndexer`; the `Index` hooks `_copy` and `_repr_inline_`; and the
CF decoding's move of a decoded time's `units` into `encoding`, which
`_reads_cftime` reads (if that changes, it answers False and an empty
selection used before the read is a plain `pandas.Index`; nothing raises).

`LazyIndex` holds the variable and builds `PandasIndex.from_variables`
when an index operation first needs it (`materialize()`, which reads the
labels first, or reuses the shared read, because
`from_variables` takes the variable's dtype before it reads; unlocked so
the object stays picklable; a race costs a duplicate read, not a wrong
answer). Reading the labels alone (`.values`, or using a selection's
labels) performs the shared read without building the index, so `loaded`
reports whether the index was built, not whether the coordinate was read.
The index of an empty selection of an unread coordinate is built
from the predicted empty labels and not kept, so after the read it is built
from the read. `create_variables`
(a new `_LazyIndexVariable` over the same `_LazyLabels` on each call,
owning its attrs and encoding as `PandasIndex`'s result does, so a copied
Dataset does not alias the original's attrs and encoding),
`isel` (slices and 1-D arrays become a new `LazyIndex` over the selected
variable, which takes its labels from the coordinate's one read; a slice
that keeps every label returns `self`; scalars and re-dimensioning indexers
drop it), `rename` that leaves the name and dimension alone, `copy`
(returns `self`) and `repr` never read. The exception is a dask indexer
along the dimension (one that does not select nothing): it builds the
index from the shared read, as `PandasIndex.isel` would. `sel`, `equals`,
`join`, `reindex_like`, `roll`, `concat` and `to_pandas_index` read and
delegate. Every method that returns an index
returns a `LazyIndex`, because xarray keys alignment on the exact index
type: objects derived from one lazy open must all carry the same type.
The cost follows from the same rule: xarray does not join indexes of
different types, so a lazily indexed object cannot be combined with a
`PandasIndex`-indexed one where labels have to be joined (and new labels
passed to `reindex` get a `PandasIndex`).
[Lazy indexes](usage/lazy.md#lazy-indexes-lazy_indexestrue) lists the operations
this affects and the way out (`to_pandas_indexes`).

## Glob `group_filter=` filtering

Globs come only through `group_filter=` (xarray PR #11302's keyword);
`group=` is always a literal path, metacharacters included. Matching uses
`pathlib.PurePosixPath.match` as the source of truth, with every
ancestor of a matched path auto-included, so that each ancestor keeps its
own data and attrs and the matched groups inherit its coordinates (a
missing ancestor would become an empty node).

The Rust `GlobPredicate` (`src/glob.rs`) is a *conservative* prefix
predicate: it parses absolute `*`-only patterns into per-segment
matchers and prunes subtrees that can't match before the walk
descends into them. Patterns containing `?` or `[` (which our hand-
rolled per-segment matcher doesn't fully implement) fall back to
"no prune" — the Python post-filter still applies them correctly,
just without the structural speedup.

The `//`-collapse rule applies on both sides: `parse` filters empty
pattern segments to mirror `PurePosixPath`'s coalescing of `//`
runs, and `_normalize_literal_group` drops empty segments of a literal
`group=` (zarr-python's `normalize_path` rule, see docs/usage/groups.md) so
canonical-form mismatches can't produce a missing-key lookup.

## Performance

The KLOT measurements are in
[Performance](performance.md#klot-measurements).

The S3 win has multiple stacked drivers, each shipped as its own PR
(see `CHANGELOG.md`):

- **Cross-group parallelism** ([#12]): xarray opens the groups (107
  when measured) sequentially through `IcechunkStore`'s `SyncMixin`,
  paying ~470 ms per group (xarray's own cost over the network; no
  rustytree build involved). The recursive walk fans them out through
  one tokio runtime with `try_join_all` and a 32-permit semaphore.
- **Probe pipelining** ([#13]): the icechunk-vs-vanilla auto-detect
  HEAD on `<prefix>/repo` races alongside `Repository::open` rather
  than running before it.
- **Parallel eager fanout for self-named dim coords** ([#15]):
  xarray's `_maybe_create_default_indexes` post-pass reads every
  self-named 1-D coord on every node to build pandas Index objects.
  Pre-fetched in parallel from Rust (gated on the same semaphore)
  it's resident memory by the time xarray touches it.
- **Metadata-only datetime dtype inference** ([#15]): default time
  decoding infers each CF time variable's dtype from its `units`,
  `calendar`, `use_cftime` and `time_unit` instead of reading its first and
  last values. Since xarray 2026.12.0 (xarray PR #11304) this is xarray's
  own `CFDatetimeCoder(infer_dtype="metadata")`, which `backend._time_decoding`
  passes for default time decoding; xarray still reads the two values where
  metadata cannot decide. Releases up to 0.6.x got the effect by swapping
  xarray's private `_decode_cf_datetime_dtype` for a version that decoded
  two synthesised zeros, around each group's decode, with a process-wide
  cache of the results (PR #125); that swap was not thread-safe and is gone.
- **One decode per group layout** (PR #149): an `open_datatree` of more
  than one group runs xarray's `decode_cf_variables` once per distinct
  group layout and replays it for the other groups of
  that layout (see *Decode plans*); a layout whose CF time dtype xarray
  reads from values is decoded group by group.
- **No `dask.array` import from eager values** (PR #125): eager values
  reach xarray wrapped in `NumpyIndexingAdapter` (which xarray wraps a
  bare array in anyway), so xarray never asks whether one is a dask array,
  a check that imports `dask.array` when dask is installed. No open
  imports dask (with xarray >= 2026.12.0; before it, xarray's default-index
  pass converted every dimension coordinate with `to_numpy`, which asked
  whether it is a dask collection and so imported `dask` on a default
  open). xarray's own checks still import
  dask later, at the first read of a coordinate (`dask`) or the first
  label-based selection (`dask.array`), so the import is moved out of the
  open, not removed.
- **icechunk snapshot fast path** ([#19]): for icechunk inputs,
  metadata is read from the session's snapshot (fetched on a new
  session's first `list_nodes`, in memory on a cached one) rather than via
  per-node `Group::async_open` / `Array::async_open` round-trips —
  ~1.5 s → ~350 ms on KLOT (release build, network-bound).
- **Non-recursive walk for `open_dataset(group=literal)`** ([#22]):
  skip walking siblings/descendants when the user wants only one
  group as a flat Dataset.
- **Glob pre-discovery prune** ([#25]): glob `group_filter=` patterns
  compile to a conservative prefix predicate; subtrees that can't
  match are skipped before they are listed (vanilla) or built with
  `Array::new_with_metadata` (icechunk).

## Lazy chunk reads

Every var dict produced by `_rustytree.open_datatree(...)` carries a
`handle` field — a `ZarrsArrayHandle` PyO3 class wrapping the opened
`zarrs::Array`. The walk already holds a built `zarrs::Array` per
variable to populate `VarMeta` (`Array::new_with_metadata` from the
metadata its group's listing read or consolidated metadata gave; from the
snapshot for icechunk); the handle keeps that `Arc<Array>` alive instead of
dropping it.

A var dict of an array whose chunk grid is not `regular` (a `rectilinear`
one) also carries `chunk_sizes` (#204): per dimension, the size of each
chunk, clipped to the array's shape, without a chunk that starts past its
end, as zarr-python's `Array.write_chunk_sizes` gives them
(`walk::grid_chunk_sizes`, made in the walk with the rest of `VarMeta`
from the grid's configuration). Each dimension is read as runs of equal
chunks, whatever its spelling (a `rectilinear` scalar or a
`zarrs.regular_bounded` size is one run as long as the dimension, an edge a
run of one), clipped to the shape run by run (`walk::clipped_runs`), with
no work per chunk. Where the clipped sizes are regular in effect by
xarray's `_compact_chunk_sizes` rule (all equal but a last one no larger,
`walk::regular_size`), the dimension gets only its first size (none if the
dimension is empty), which compacts to the same value (#218): listing its
chunks would cost one entry per chunk, and a dimension of 2**40 chunks of 1
is a valid grid. Only a dimension that is not regular in effect is listed,
one entry per chunk, as it is reported. zarrs itself lists a run-length
dimension's chunks with their offsets when it builds the array, so opening
1e7 run-length chunks (`[[1, 10000000]]`) still costs what that takes
(72 to 92 ms and a 231 MB peak in zarrs): 199 to 208 ms and a 339 MB peak,
against 130 to 136 ms and 110 MB for the same dimension declared uniform
(`engine="zarr"` takes 10.1 s and 703 MB). These are release builds
(`maturin develop --release`) on a 12-thread Intel i7-9750H laptop, the
store on local disk, a fresh process per open, three runs each, peak RSS;
the zarrs step was timed in Rust on the same build.
`_RustyDataStore.get_variables` reports them as `engine="zarr"` does
(`_compact_chunk_sizes`, a copy of xarray's): `chunks` and
`preferred_chunks` from them, and `shards` too for a sharded array, whose
`chunks` is then the inner chunk shape. For a `regular` grid the key is
absent and the handle's `chunks` gives the chunk (shard) shape, as before.

Before zarrs builds an array, its chunk grid is checked
(`walk::check_chunk_grid`, #219). zarrs lists every chunk that a
`rectilinear` or `rectangular` axis given by edges declares, run-length runs
expanded, whatever the array's shape (zarrs 0.23.15,
`RectilinearChunkGrid::new`, `RectangularChunkGrid::new`): a run of 2**40
chunks made that allocation fail and the process abort, with no Python
exception. A grid zarrs would list more than 2**25 (33,554,432) chunks of,
along all its axes together (`walk::MAX_LISTED_CHUNKS`), or whose chunks
along an axis end past 2**64 - 1, where zarrs's chunk offsets wrap, is
refused with `ValueError` (`RustytreeError::ChunkGrid`): the first names
the array, the axis and the count, the second the array and the axis. The
check reads the declaration run by run, with no work per chunk, and leaves
the grids zarrs builds without a list (`regular`, `zarrs.regular_bounded`,
an axis given by one size) alone. It
runs wherever rustytree hands an array's metadata to zarrs: the plain walk
(`walk::array_from_metadata`, from a listing or consolidated metadata), the
icechunk walk (`walk::build_var_meta_from_snapshot`) and the reopen of a
pickled handle (`walk::open_array`, which reads `zarr.json` as zarrs's
`Array::async_open` does, for `array::reopen_handle`).

The arrays of one open also share a budget of listed chunks
(`walk::ChunkBudget`, #226): 2**25 in total
(`walk::MAX_LISTED_CHUNKS_PER_OPEN`), as arrays each within their own bound
add up. Each array's count, which the check above returns, is added to an
atomic counter before zarrs builds the array, and the array that would take
the total over the budget is refused with `ValueError`
(`GridRefusal::OverBudget`), before its list is allocated; the counter is
shared by the threads that build an icechunk walk's groups, so there the
array named may differ between opens. It counts the arrays one
`walk_recursive` call builds: the ancestors a `group=` open merges, dropped
variables, and groups the glob predicate cannot prune (`GlobPredicate`) but
Python filters out later are included, and arrays outside the group are not. An array on a grid built without a list
counts nothing. The reopen of a pickled handle builds one array and has no
budget. Growth of peak RSS over `open_datatree` of arrays of 2**25 chunks,
without the budget (the same to 1 MiB in three fresh processes each, release
build `.so` md5 `01a6e0d7d07872bc82386d2aa9035ff9`, 12-thread Intel
i7-9750H, local disk):

| Arrays | Regular in effect (a run of chunks of 1) | Not regular (half of 300, half of 301) |
| --- | --- | --- |
| 1 | 797 MiB | 2,337 MiB |
| 1.5 (one of 2**25, one of 2**24) | not measured | 3,235 MiB |
| 2 | 1,309 MiB | 4,389-4,390 MiB |
| 2, opened with `group=` naming one's group | not measured | 2,338 MiB |

Sizes that are not regular in effect are also reported to Python one by
one, which is most of their cost. The budget was to be 2**26 if two arrays
opened within 2 GB; those that are not regular do not, so it is 2**25. Two
arrays of 2**25 chunks on a `regular` grid grow it by 30 MiB, as a small
store does.

`ZarrsArrayHandle` exposes:

- `shape`, `dtype` (canonical NumPy string), `chunks`. A vlen `string`
  array is `"T"`, numpy-2 `StringDType`, and `_RustyDataStore` puts that
  dtype in the variable's `encoding["dtype"]` too, as `engine="zarr"` does:
  xarray's `Numpy2StringDTypeCoder` then keeps it instead of converting it
  to `object`, and xarray's open-time check for cftime dates, which samples
  the first element of every `object`-dtype variable, never reads it.
- `codec_metadata` (#128): the array's Zarr v3 metadata as a JSON string,
  without attributes and dimension names, with the shape zeroed and a
  `regular` placeholder for the chunk grid, whatever the array's own
  (`placeholder_chunk_grid` in `src/array.rs`, #217): chunks of 1 for an
  unsharded array; for a sharded one its own grid if that is `regular`
  (zarr-python reads `shards` from it), else the sharding codec's inner
  chunk shape. So arrays that share a codec setup share the string whatever
  their grid, except that sharded arrays on `regular` grids share it only
  with the same shard shape, and the keys depend neither on the grid nor on
  zarr-python's `array.rectilinear_chunks` switch.
  `_RustyDataStore.get_variables` sets the `shards` of an array on a
  non-`regular` grid from its `chunk_sizes` (#204).
  `_RustyDataStore` uses it as a cache key: `_zarr_codec_encoding`, the one
  place that uses zarr-python classes outside its public API
  (`ArrayV3Metadata.from_dict`, `AsyncArray`, `StorePath`, `MemoryStore`),
  parses each distinct string once per process and reads `compressors`,
  `filters`, `serializer`, `shards` and `fill_value` (and, when sharded,
  the inner `chunks`) from a `zarr.Array` over it, the properties
  `engine="zarr"` reads, so the values are equal to that engine's. No store
  is read. Where zarr-python is not importable, or raises one of the errors
  an unknown codec, an unsupported chunk grid or a changed API raises, the
  keys are left out (`docs/usage/times.md`, *Encoding*);
  `test_ordinary_codecs_are_described` fails if that happens for an
  ordinary codec setup.
- `read_subset(ranges, steps=None, *, positions=None, points=None)` where `ranges =
  list[tuple[int, int]]` (one `(start, stop)` per dim, exclusive stop),
  `steps`, when given, is one positive step per dim, and `positions`, when
  given, is one entry per dim: `None`, or a contiguous 1-D `uint64` NumPy
  array of strictly increasing positions inside the dim, which stands in
  for that dim's range and step (#162). It is taken as a read-only borrow
  (`PyReadonlyArray1<u64>`) and copied once into a `Positions`
  (`src/positions.rs`, 2 bytes per position, #216), with no Python object
  per position. Each dim becomes an `AxisSelection`
  (`src/shards.rs`): `Stepped { start, stop, step }`, or `Positions` for a
  dim with positions. Runs
  `runtime.block_on(read_stepped_selection_with::<T>(&array, shards, &axes))`
  (with `points`, `read_points_output`, below)
  with the GIL released via `Python::detach`; with every dim a step-1 range
  that is `read_selection`. Returns a 1-D NumPy array of the matching
  primitive type, holding the selected elements only: every combination of
  one selected position per dim (an outer, or orthogonal, selection).

  `points` (keyword-only, #176), when given, is one entry per dim: `None`,
  or a contiguous 1-D `uint64` NumPy array, all of one length `n`, in any
  order and with repeats; point `i` is the element at `points[d][i]` along
  each dim `d` with an array, and those dims are read pointwise (NumPy's
  `vindex`). Each is borrowed and copied once into an `Arc<[u64]>` (a
  `Points`). A wrong number of entries or a position past the dim raises
  `IndexError`; an array that is not 1-D `uint64` raises `TypeError`; a
  non-contiguous array, arrays of unequal lengths, or a dim
  with both `positions` and `points` raise `ValueError`, before any chunk
  is read. The other dims keep their range, step or positions. The result
  is `n` rows, in the order of the points, each the outer selection of the
  other dims. `read_points_output` reads it: a `PointSelection` sorts the
  points by the chunk that holds them (a sort of the triples `(chunk key,
  inner-chunk key, index)`, which the index makes all distinct, so their
  order is fixed and the points of a chunk keep the caller's order; a
  chunk's points are then found by binary search), fetches every combination of a chunk holding a point and the
  chunks the other dims select, concurrently with the same limits as
  `read_selection`, and copies each point's row into its place in the
  output (`Part::rows`). Of a sharded array, a shard is read whole when
  its points and the other dims touch every inner chunk, and otherwise its
  index and only the inner chunks holding a point
  (`Shards::inner_chunks_with_cells`), joined as for any other partial
  read. A chunk or inner chunk with no point is never requested, as in
  zarr-python's `CoordinateIndexer` and its sharding codec's partial
  decode.

  A point's chunk is its position divided by the chunk length on a
  `regular` grid. On any other grid (`rectilinear`, zarrs's `rectangular`
  and `zarrs.regular_bounded`) `AxisGrid` holds the start of chunks along
  each point dim and searches them: of every chunk when the dim has no more
  chunks than there are points, and otherwise only of the chunks that hold
  a point, which zarrs finds (`axis_chunks`, the lookup lists of positions
  use too). So what the lookup builds is bounded by the number of points,
  not of the dim's chunks (#220). The grid's declaration is not parsed for this: doing it
  on every read costs more than listing the chunks did where the dim is
  given edge by edge. xarray itself still makes an index array as long as
  each dim before it hands over the points of a lazy variable
  (`_arrayize_vectorized_indexer`), with either engine.

  `read_selection` (`src/array.rs`, also used by the walk's eager
  pre-fetch) reads every chunk the selection touches whole, with one
  request each, and no other chunk (of a sharded array, see *Sharded
  arrays* below). zarrs reads a whole chunk through a
  path that returns the array's `fill_value` for a chunk that was never
  written; a read of part of a chunk does not have that fallback, and on
  icechunk it raises `ChunkNotFound` (#66). When the touched chunks lie
  wholly inside the selection, each chunk is decoded straight into its
  part of the output. For several chunks of a fixed-size dtype, each is
  fetched by its own runtime task and decoded on the decode runtime, writing
  through a zarrs `ArrayBytesFixedDisjointView` into the shared output
  bytes (`OutputBytes` in `src/chunk_tasks.rs`, freed only when the last
  task has let go of them), or the fill value for a chunk that was never
  written; `read_subset` hands those bytes to NumPy as a view of the
  array's dtype, without a copy (a `bool` array goes through zarrs's
  conversion, which checks every byte is 0 or 1). For exactly one whole
  chunk (or one whole shard) of a fixed-size dtype, zarrs's own one-chunk
  read runs on the calling thread, its fetch and decode made by rustytree,
  and its decoded bytes (`ArrayBytes`) are kept as they are (`read_chunk_bytes`, #179). For an
  integer or float dtype NumPy gets them the same way, as a view; `bool`
  bytes are converted as above, and those of a fixed-width string array
  (`<U`) into Python `str` objects, as for several chunks. Asked for a
  typed `Vec`, zarrs copies them into it; decoding into the output as `read_whole_chunks` does would
  decompress into a temporary and copy that. Either way that is a second
  buffer the size of the result. For a variable-length dtype, zarrs's own
  read runs on the calling thread; of a sharded array, rustytree's copy of
  it (`read_whole_vlen_chunks`: each chunk fetched and decoded on the
  calling thread, as many in flight as zarrs has).
  Otherwise (a selection that cuts through a chunk, or reaches a ragged
  edge, where the last chunk runs past the array) the output, the size of
  the selection, starts out holding the fill value; the chunks are fetched
  in runtime tasks and decoded on the decode runtime (one chunk: on the
  calling thread, unless it is a shard read inner chunk by inner chunk);
  there each chunk's overlap with the selection is gathered, in contiguous runs (from zarrs's
  `contiguous_linearised_indices`), and only that overlap goes back to be
  copied into the output. A chunk that was never written is skipped. Peak
  memory is the selection plus what is in flight (see *Concurrency
  model*). The first chunk that fails fails the read with its error: the other
  tasks are aborted and awaited before the read returns (a decode already
  running on the decode runtime cannot be interrupted; it finishes on its
  own and frees what it holds), and a panic in a task is resumed on the
  calling thread (a `PanicException` in Python). No partial output is
  returned.

  Ranges must arrive **already normalised**: `0 <= start <= stop <=
  shape[i]`. Translating Python slice semantics — reversed, negative or
  out-of-range endpoints — is the Python adapter's job (see
  `_raw_indexing_method` below), so that a malformed range from any
  other caller still raises rather than being silently read as empty.
  An empty selection (`start == stop` on any axis) is answered without
  fetching a chunk.

  `read_stepped_selection_with` (#118) selects `range(start, stop, step)`
  along each axis, or, along an axis of `AxisSelection::Positions`, the
  listed positions (#162). It finds, axis by axis, the chunks along that
  axis that hold a selected position (for a list, by binary search for the
  first position at or after each chunk's start), and fetches every
  combination of them, each whole with one request (of a sharded array, see
  *Sharded arrays* below), concurrently with the same limits as
  `read_selection`; a chunk that lies wholly in the gaps between selected
  positions is never requested. Each fetched chunk's selected elements are
  copied into an output the size of the selection that starts out holding
  the fill value: trailing unit-step axes in contiguous runs, a stepped or
  listed last axis element by element. The positions of a list that fall in
  one chunk are a run of the list, so they fill a run of the output along
  that axis; when they are consecutive in the chunk (a block of a boolean
  mask) they are copied as a unit-step run. A chunk that was never written is skipped. The covering range
  from the first to the last selected position is never allocated, so peak
  memory is the selection plus the chunks being decoded at once. When the
  chunks along a stepped axis are longer than the step, every chunk of the
  covering range holds a selected position and the same chunks are fetched
  as for the covering range.

  *`numcodecs.fixedscaleoffset`* (#281, #284, #285, #302). An array with this
  filter is decoded by `src/fixed_scale_offset.rs`, a codec that rustytree
  registers at import and that zarrs then prefers to its own; encoding stays
  zarrs's. It differs from zarrs 0.23.15 in three ways. For an integer dtype
  numcodecs truncates `stored / scale + offset`, where zarrs rounds it.
  zarr-python does not apply the filter to the fill value, where zarrs does:
  with the filter before a sharding codec, an inner chunk that was left out is
  decoded from the fill value, converted to the stored type. And zarrs appends
  the decoded elements to a `Vec` one at a time, which is not vectorized. The
  filter's `dtype` and `astype` may also be spelled as names (#302): zarr-python
  writes `float32` where `dtype` was left out, and zarrs knows only type
  strings such as `<f4`. rustytree takes the names and one-letter codes of
  `numpy.dtype` for the types this filter supports, except `long` and `ulong`
  (platform-dependent) and a letter with a byte order (`>h`); a filter spelled
  so fails to open. As
  in NumPy, `float32` stored values are computed in `float32` and all others
  in `float64`. A value that does not fit an integer dtype is converted as
  NumPy converts it on x86-64, except one past the upper end of a `uint32` (or
  below -2^31): rustytree takes the low 32 bits, where NumPy's vector loop
  gives 0 (or 2^31). That conversion checks the range of each element and is
  not vectorized either, so integer dtypes decode more slowly than float ones.
  A float fill value that the stored type cannot hold is converted in the same
  way, which gives what zarr-python reads for an unsigned stored type (300 is
  44 as `uint8`) and for a float one (1e300 is infinity as `float32`). For a
  signed one (NaN, or 300 for `int8`) zarr-python fails to read an inner chunk
  that was left out, and rustytree reads it from the converted value; with one
  filter, zarr-python never leaves out such a chunk. All this is for one
  filter: a chain of several before a sharding codec is not covered, see #301.
  There an inner chunk that was left out reads wrong where a stored type
  between two filters cannot hold the fill value.

  *`transpose`* (#288). `src/transpose.rs` is registered in the same way and
  replaces zarrs's decode of a fixed-size dtype. zarrs 0.23.15 copies a chunk
  through ndarray's iterator over a dynamic number of dimensions, one element
  at a time (timings in #292). rustytree drops the axes of length 1, joins
  neighbours that stay neighbours, and hands the bytes over without a copy if
  nothing is left to move. Else it copies elements, or the runs of elements
  that stay together: those of 1, 2, 4, 8, 12 or 16 bytes in tiles as long
  as a cache line, and those of another size one at a time. Encoding, partial
  decoders, and dtypes of a variable size or optional ones are zarrs's. To be
  removed once zarrs decodes as fast (zarrs/zarrs#529).

  *Sharded arrays* (#160). An array whose only codec is `sharding_indexed`
  is read shard by shard, as zarr-python 3.4 reads it (`src/shards.rs`). A
  shard whose inner chunks the selection all touches (it need not cover
  them whole) is read whole with one request, as any other chunk. When the
  read touches other shards too without being exactly a set of whole
  shards (a whole shard plus a slot of the next, or every inner chunk of
  two shards cut by a stepped or listed selection or by points) and an
  inner chunk holds at least 4 KiB decoded (counted in the read's element
  type, a `String` as its own 24 bytes), the shard's index is taken from
  the fetched bytes and each inner chunk is decoded on the decode runtime,
  as the inner chunks of a partial read are, in at most 64
  tasks a shard, a batch of inner chunks one after the other in each
  (`read_whole_shard`, #193, #208); zarrs is not asked to decode the shard
  whole, which made a buffer the size of the shard, converted it into a
  second and gathered the selected elements into a third. The parts of
  each batch go to the calling future as soon as the batch is decoded,
  through a channel of at most 4 waiting values (`Parts`,
  `PARTS_IN_FLIGHT` in `src/chunk_tasks.rs`), and are copied into the
  output while the rest of the shard decodes, when what the read takes
  from the shard outgrows it by more than the batches that can wait
  (`streams_batches`); otherwise, as for an uncompressed shard or a small
  share of a compressed one, all together once the last is decoded (#212). A shard of
  smaller inner chunks is decoded whole by zarrs on the decode runtime, as
  before: many
  small inner chunks decode faster that way than as tasks. A sweep of
  `float32` shards of 64 to 16,384 inner chunks of 32 B to 1 MiB (shards up
  to 64 MiB, uncompressed and zstd), each read as a shard plus one element
  from a local-disk store, timed as the median of 15 reads in one fresh
  process, three runs, on release builds of this change and of the commit
  before it on a 12-thread Intel i7-9750H laptop: by inner chunk, batched,
  was as fast or faster from 4 KiB up, and up to 3 times slower at 256 B
  and below. A shard that is the read's only one, touched in every inner
  chunk but not covered, is fetched on the calling thread and its inner
  chunks are decoded as above when that holds less memory by the estimate of
  `LoneShard` (`read_lone_shard`, #210; measured in the memory notes above).
  When it does not, when the read covers its only shard exactly, when the
  read is exactly a set of whole shards, and for any read of an array with a codec around
  `sharding_indexed`, zarrs decodes each shard whole. An index entry that
  puts an inner chunk outside its shard fails such a read with a
  `ValueError`, in zarrs's words, also for the inner shards of a shard of
  shards. zarrs before 0.23.15 panicked on an entry whose end wraps `u64`,
  so rustytree used to decode and check every index before zarrs did (#210);
  `Cargo.toml` now asks for 0.23.15 instead. A read of
  exactly whole shards of a variable-length dtype, which zarrs's own read
  served, is read by `read_whole_vlen_chunks` in the same way, on the
  calling thread. Of any
  other shard the read fetches the shard index (a suffix range of the
  index's size, or a range from the start when `index_location` is
  `start`) and then only the inner chunks holding a selected position,
  stepped selections and lists of positions included: their byte ranges, sorted by offset, are
  joined into one request while the gap between two is at most 1 MiB and
  the joined request at most 16 MiB (zarr-python's
  `sharding_coalesce_max_gap_bytes` and `sharding_coalesce_max_bytes`), and
  up to 10 such requests of a shard run at once. Each inner chunk is
  decoded on the decode runtime with the inner codec chain, and only its
  selected elements come back. The index is decoded here
  (`Shards::decode_index`), not by zarrs, which refuses all of it for one
  entry whose end wraps `u64`: as in zarr-python, a corrupt entry fails
  only a read of its own inner chunk. Two cases are stricter than
  zarr-python, before and after that change: in a shard of shards, zarrs
  decodes an inner shard whole, so a corrupt entry in the inner shard's
  index fails every read of that inner shard; and an entry of an
  uncompressed inner chunk whose length runs past the shard's end raises,
  where zarr-python may read to the end instead. An inner chunk the index marks as never
  written, a shard with no index (never written) and a shard that is gone
  by the time its inner chunks are read all read as the fill value. Before
  #160 a read of one 0.26 MB inner chunk of a 16.8 MB shard read the whole
  shard (measured on a 12-CPU laptop with release builds, local store,
  medians of 15 fresh opens: 16.8 MB and 11 to 12 ms, against 0.26 MB and
  0.5 ms after, and 0.27 MB and 1.5 ms for `engine="zarr"`).

  Within one read each shard's index is read once (a read asks for each
  shard once). Whether it is kept after the read depends on the store
  (`StoreContents`, decided where the store is built; see the store table
  above):

  - On icechunk (a repository path, a session, or a handle revived from a
    pickle of one) a `ZarrsArrayHandle` keeps the indexes it reads for its
    life, so a time series read one slot at a time through one handle reads
    each index once (zarr-python reads it on every read). rustytree's
    session reads one snapshot: it opens its own (a read-only session at
    the requested branch tip, tag or snapshot for a local path or an
    `s3://` URL, `Session::from_bytes` of the session's bytes otherwise) and never writes through it, and icechunk writes every chunk
    to a new object, never over an old one, so a commit made since leaves
    what the handle reads, indexes included, as it was. A session's bytes,
    taken when the dataset is opened, carry its uncommitted writes as they
    were then; writes made on the live session after that do not reach the
    handle. The exception is a virtual shard (part of an object outside the
    repository), whose object can be rewritten like a plain store (#166).
    The decision is made per shard when its index is read
    (`Snapshot::chunk_is_fixed` and `payload_is_fixed` in `src/store.rs`):
    the handle looks the shard's reference up in the session it reads
    through (after the index read, which loaded the manifest into
    icechunk's cache, so the lookup normally sends no request: only if
    icechunk evicted that manifest from its cache since the index read),
    and keeps the index of a native or inline shard, of a virtual shard
    whose reference pins its object's `ETag`, and of one whose reference
    pins a modification time `T`, when the index read started more than
    `LAST_MODIFIED_MARGIN` (an hour) after `T + 1 s` by this machine's
    clock. icechunk refuses to
    read an object modified after the pinned second (with
    `the checksum of the object owning the virtual chunk has changed`), and
    its HTTP-style and storage-backed fetchers compare the modification time
    floored to a second, so a rewrite stamped at or before `T`, or within
    the second after it, still reads with no error; past the margin, any
    later rewrite is stamped later than that. The guarantee assumes that
    how far the store's clock lags this machine's plus how long a write
    takes to become visible after the store stamps it (S3 stamps an upload
    when it starts) is no more than the margin: the two share the one hour
    (a 15-minute skew leaves about 45 minutes of upload); an object whose
    modification time is set back on purpose (a local file with a forged
    mtime) is outside what a last-modified pin protects, for icechunk as for
    rustytree. Every other virtual shard (no pin, or a pin within the margin
    or in the future), a failed lookup and a reference of an unknown kind
    keep nothing: the index is read on every read, as on a plain store. The
    decision is not remembered, so a pin too recent for one index read is
    kept by a read that starts once it is old enough. Through a kept index,
    any read that fetches a rewritten pinned shard's bytes fails instead of
    reading them at old offsets; a read the kept index answers alone (an
    inner chunk it lists as never written) reads the fill value,
    as the referenced version of the object holds it. The indexes are kept
    up to 1 MiB per handle, each counted with 256 bytes for keeping it, the
    least recently used dropped first (the one just read is always kept).
    They are not pickled: a handle revived on a worker starts with none,
    and decides per shard through the session it reopens.
  - On a plain store (local or `s3://`), which another process can rewrite
    while the dataset is open, each read reads the indexes it needs again,
    as zarr-python does, and drops them after. Kept across reads, an index
    read before a rewrite would read the inner chunks at their old offsets:
    another inner chunk's values, with no error (the review of #161
    reproduced it). This costs one ranged request per shard per read, of
    16 bytes per inner chunk plus a checksum: for one slot of the 64-slot
    shard of the issue's case, read 64 times through one handle, 1028
    bytes and at most 0.06 ms more per read on a 12-CPU laptop (release
    builds, per-read medians of 12 opens, 3 rounds: 0.37 to 0.42 ms
    against 0.36 to 0.37 ms for a build patched to keep the index);
    on object storage, one more round trip per read.

  `read_selection` on its own (the walk's eager pre-fetch) keeps the
  indexes for the one read.

  zarrs's own partial shard read (`AsyncShardingPartialDecoder`) was not
  used: it fetches each inner chunk with its own request, decodes them on
  the polling thread, and keeps nothing between reads unless its unbounded
  per-shard cache is held.

  On a plain `object_store` store (local or `s3://`), `zarrs_object_store`
  asks for an object's size (a `HEAD` request) before every read of part
  of it, so a partial shard read was four requests where zarr-python sends
  two. `RangedReads` (`src/store.rs`) sends a read of one byte range as one
  ranged `GET` instead (an offset and length, an offset, or a suffix, as
  zarr-python sends them), with a missing object read as absent, and a
  read of a whole value as `zarrs_object_store` sends it (one `GET`), so
  that a refused read keeps its kind (#211); every other read goes through
  `zarrs_object_store`. On icechunk each byte range
  is one ranged read of the chunk's object (icechunk translates it into the
  object's own offsets).

Python-side, `RustyBackendArray(BackendArray)` adapts xarray's
indexing protocol to the handle:

- Advertises `IndexingSupport.OUTER` (#162): per axis a slice, a scalar
  int, or a 1-D integer array of positions, the axes combined as outer
  (orthogonal) indexing. xarray turns a boolean mask into its positions
  before the backend. Only a basic key (ints and slices) goes through
  `explicit_indexing_adapter`. An outer key (`OuterIndexer`) goes to
  `_raw_indexing_method` as it is (#206), which reads every outer key
  itself: the adapter would first copy each array of positions to make it
  non-negative (`np.where`) and take its differences to see whether it is
  sorted, more than the read of a boolean mask's positions then holds
  (see the memory of a read of positions, below). A vectorized
  (pointwise) key does not go through the adapter either, which would
  read the outer selection of the distinct positions along each axis and
  pick the points from it in memory: `__getitem__` hands a `VectorizedIndexer` to
  `_vectorized_indexing_method` (#176), below. With
  `IndexingSupport.BASIC`, before #162, xarray read a list such as
  `isel(t=[0, 63])` as the slice `0:64` and picked the positions in memory:
  every chunk between the positions was fetched and the covering range
  allocated.
- `_raw_indexing_method` translates xarray's tuple of slices, ints and
  arrays into a `(start, stop)` range and a positive step per entry, calls
  `handle.read_subset(ranges)` or, when any step is not 1,
  `handle.read_subset(ranges, steps)`, or, when any entry is a list read as
  positions, `handle.read_subset(ranges, steps, positions=positions)`, then
  reshapes, flips the axes of negative-step slices, puts the positions of
  an array key back in its own order and repeats, and squeezes axes
  selected by integer indexers.
- An array key is checked as NumPy checks one (`IndexError` for a position
  outside the axis, negative positions counted from the end) and reduced to
  its distinct positions, ascending (`np.unique(..., return_inverse=True)`
  when it is not ascending already; a boolean mask's positions ascend, a
  list may come in any order and repeat). One position, or evenly spaced
  ones, are read as a range with a step, through the stepped path above;
  any other list is passed as `positions`, the `uint64` view of the array,
  with no Python object per position: a boolean mask can name millions.
  For a key already ascending, the check is one comparison pass, the
  bounds and the even spacing are read off its ends in O(1), and the
  spacing is checked gap by gap only when the ends allow it and the step
  is longer than 1 (`n` strictly increasing integers that span `n - 1` are
  consecutive), a block of 65,536 gaps at a time (#206).
  The key's order and repeats are restored with `np.take`
  along the axis, a copy the size of the result, only when they differ
  from the distinct ascending positions.
  This is the normalisation layer for the contract above: `slice.indices()`
  clamps the endpoints, and a reversed slice (`v[5:3]`) is folded to
  an empty range here rather than reaching Rust.
- Memory of a read of positions (#206). xarray holds the positions of a
  boolean mask as an `int64` array (8 bytes each) from the `isel` on,
  before any read. A read of an uneven list then adds, at its peak, the
  copy of the positions in the Rust `AxisSelection::Positions` (2 bytes
  each, 8 before #216, held through the read: the chunk tasks run on the
  decode threads without the GIL, so they cannot borrow NumPy's array
  without `unsafe`) and the result (its itemsize per position); before it, the check that
  the positions ascend takes 1 byte each and is freed before Rust is
  entered. An evenly spaced list is read as a step: the result, and that
  check. A first read in a fresh process also starts its decode threads, a
  few MiB whatever it selects. Before #206 an outer key went through
  `explicit_indexing_adapter`, whose copy and differences of the positions
  held 17 bytes per position at its peak, and a key whose ends allowed
  even spacing then had the differences of the whole key taken (9 bytes
  per position).
  `tests/test_stepped_reads.py::test_stepped_read_memory_follows_the_selection`
  bounds it. #206, measured on release builds (`maturin develop --release` of
  #215 and of the `main` it was based on) on a 12-thread Intel i7-9750H
  laptop, from local-disk stores, plain Zarr v3 and icechunk, of 2,000,000
  `int8` in chunks of 100,000: peak memory as the growth of peak RSS over
  `.values` in a fresh process with the selection loaded from a file, 5
  runs per store; read time as the median of 21 warm reads, 3 processes
  per store and build, the builds alternated. Each range covers both
  stores.

  | Selection | Peak growth, before (MiB) | after (MiB) | Read, before (ms) | after (ms) |
  | --- | --- | --- | --- | --- |
  | Half, by a random mask (999,589 positions) | 19.4-22.5 | 12.7-14.1 | 7.55-8.93 | 2.48-2.62 |
  | The same positions as a sorted list | 20.5-22.4 | 12.2-14.1 | 6.12-7.02 | 2.45-2.78 |
  | 0.1%, by a random mask | 2.2-3.9 | 2.5-4.2 | 0.37-0.41 | 0.27-0.36 |
  | 90%, by a random mask | 35.2-36.6 | 20.3-21.5 | 13.03-13.57 | 4.03-4.39 |
  | All, by a mask (read as a range) | 33.5-34.5 | 3.7-5.0 | 12.72-13.91 | 1.23-1.35 |
  | `slice(None, None, 7)` (a basic key, path unchanged) | | | 0.39-0.46 | 0.32-0.44 |

  `engine="zarr"` grows 14.2-14.9 MiB on the half mask and 14.4-15.1 MiB
  on the list.
- How the copy of the positions is held (#216, `src/positions.rs`). The
  axis is cut into blocks of 65,536 elements, whatever the chunk grid, and
  each position is held as its `u16` offset in its block, beside one
  16-byte entry (origin, index of the first position) per block that holds
  a position. A chunk's positions are a run of that list, found by two
  binary searches, one over the blocks and one in a block. It costs more
  than 8 bytes per position only when positions lie over 24,000 elements
  apart on average, where the chunks that hold them cost far more.
  Alternatives considered: `u32` positions save 4 of the 8 bytes and need a
  second form for a dimension of 2**32 elements or more; a bitmap of the
  axis (built and measured, build named below) saves all but 0.3 bytes per
  position of a half mask, but setting two million bits takes longer than
  copying the positions, and the dense-mask read of `int8` took 7.3-7.4 ms
  against 5.4-5.5 on `main`, and it needs a second form for sparse lists;
  borrowing NumPy's array needs `unsafe`.
  A chunk's selected elements are gathered by walking each axis in order,
  block by block (`copy_axes` in `src/array.rs`), so no position is
  searched for on its own, on a leading axis as on the last.
  Measured on release builds of `main` at 24d5a86 (v0.8.0, `.so` md5
  `0999ab0e`) and of #216 (`40bead32`), on the laptop above: 4,000,000
  elements in chunks of 100,000 (sharded: ten to a shard), peak memory as
  the growth of peak RSS over the first read in a fresh process, read time
  as the median of the reads after it (15 to 100 of them); range and
  median of 5 processes per build, the builds alternated, all with
  `RAYON_NUM_THREADS=4`. The copy of these positions takes 15.3 MiB at 8
  bytes each and 3.8 at 2.

  | Half mask of 4,000,000 (1,999,159 positions) | Peak growth, `main` (MiB) | #216 (MiB) | Read, `main` (ms) | #216 (ms) |
  | --- | --- | --- | --- | --- |
  | int8, plain, unsharded | 25.9-27.1 (26.2) | 14.0-15.4 (15.1) | 5.60-7.11 (6.35) | 5.28-6.84 (6.23) |
  | int8, plain, sharded | 26.9-27.1 (27.0) | 15.2-15.5 (15.5) | 5.45-5.79 (5.56) | 5.37-5.90 (5.43) |
  | int8, icechunk, unsharded | 26.7-27.7 (27.2) | 15.6-16.6 (16.0) | 9.10-9.58 (9.53) | 9.02-9.84 (9.09) |
  | int8, icechunk, sharded | 29.2-30.0 (29.9) | 16.4-18.3 (17.3) | 7.02-7.77 (7.10) | 6.86-7.06 (6.95) |
  | float64, plain, unsharded | 62.5-64.1 (63.8) | 52.3-53.8 (52.7) | 16.86-19.51 (17.59) | 16.73-18.30 (17.82) |
  | float64, plain, sharded | 67.0-68.6 (68.1) | 57.0-57.5 (57.0) | 17.16-17.84 (17.68) | 16.93-17.77 (17.49) |
  | float64, icechunk, unsharded | 62.6-68.0 (66.5) | 52.6-55.9 (54.5) | 20.27-23.33 (20.39) | 20.43-25.70 (22.12) |
  | float64, icechunk, sharded | 71.7-75.3 (73.9) | 59.9-62.5 (61.4) | 20.38-22.03 (20.69) | 20.05-22.66 (21.08) |

  A mask of the rows of an array of two columns, `int8`, uncompressed, on a
  plain store, where a chunk of 100,000 rows or more holds several blocks:

  | Half mask of the rows: rows by rows a chunk, columns read | Peak growth, `main` (MiB) | #216 (MiB) | Read, `main` (ms) | #216 (ms) |
  | --- | --- | --- | --- | --- |
  | 4,000,000 by 2,000,000, one | 35.5-35.5 (35.5) | 23.8-24.1 (24.1) | 13.82-14.87 (14.29) | 6.62-7.46 (7.07) |
  | 4,000,000 by 2,000,000, both | 39.1-39.3 (39.3) | 27.6-27.9 (27.9) | 15.23-17.31 (15.64) | 12.44-20.82 (15.55) |
  | 8,000,000 by 8,000,000, one | 65.4-65.4 (65.4) | 42.2-42.5 (42.5) | 47.04-55.04 (47.76) | 15.20-16.69 (16.23) |
  | 8,000,000 by 8,000,000, both | 69.2-69.2 (69.2) | 46.0-46.3 (46.3) | 45.39-49.53 (47.05) | 34.88-39.12 (37.65) |
  | 8,000,000 by 1,000,000, one | 70.1-70.1 (70.1) | 45.2-47.1 (46.8) | 19.47-20.52 (20.26) | 12.72-14.40 (13.16) |
  | 8,000,000 by 1,000,000, both | 77.7-77.8 (77.7) | 54.5-54.8 (54.5) | 19.53-20.03 (19.61) | 17.37-17.82 (17.54) |
  | 8,000,000 by 100,000, one | 50.0-52.6 (51.8) | 28.3-29.1 (28.9) | 17.01-20.10 (18.34) | 10.68-13.16 (11.25) |
  | 8,000,000 by 100,000, both | 56.3-58.8 (57.2) | 33.8-35.1 (34.1) | 16.90-20.65 (17.49) | 15.13-16.92 (16.10) |

  No cell was worse, in peak or in time, "worse" and "better" meaning that
  the ranges do not overlap. Of 24 cells of such tall arrays (these, on
  icechunk too, and `float64` for the first and third), 24 peaks and 12
  times were better. Of 64 others (the stores of the first table, and a 3%
  mask, a sorted list of 2,000, a million unsorted positions with repeats,
  a mask beside a slice, an integer or a whole axis, and 500,000 points),
  11 peaks and 2 times were better. Ranges that overlap can hide a small
  difference, so six of the cells whose medians rose were run again in 20
  alternated pairs each. #216 was slower in 8 (`int8`, plain, unsharded, the
  unsorted positions), 11 (`int8`, plain, sharded, a mask beside an
  integer), 10 (the same on icechunk) and 16 (`float64`, icechunk,
  unsharded, the half mask) of 20; and, measured in the review of #255 with
  the same builds, in 5 (`int8`, icechunk, unsharded, the unsorted
  positions) and 11 (`int8`, icechunk, sharded, the points). The `float64`
  half mask stayed slower in 25 of 40 further pairs, by 0.22 ms of 21 (1%)
  at the median; the same read on the plain store was slower in 15 of 40.
  The bitmap's figures above are those of a build of its own (`7e6e2295`) in
  3 processes, on the plain unsharded `int8` store; its peak was 11.3-11.8
  MiB.
- Slices can arrive with any step: `explicit_indexing_adapter` passes
  a `BasicIndexer`'s slices through with their step
  (`isel(t=slice(None, None, 2))`, `thin`, and dask's fused chunk reads
  on a `chunks={}` open), and an `OuterIndexer`'s arrive as xarray made
  them. For a basic key, xarray's `_decompose_slice` rewrites a negative
  step first into a positive-step slice plus an in-memory reversal, which
  is why a step of -1 arrives as step 1 there. For a
  step other than 1, `_raw_indexing_method` passes the range from the
  lowest to the highest selected position with the step's magnitude, so
  `read_subset` reads only the selected positions and fetches only the
  chunks that hold one; the gaps are neither fetched nor allocated, and the
  selection is never split into one read per element. A negative step
  selects the same positions in reverse, so its axis is reversed (a view)
  after the read. A slice that selects one position is read as a plain
  one-element range, and an empty stepped selection becomes a `(0, 0)`
  range, which reads no chunk.
- `_vectorized_indexing_method` (#176) reads a `VectorizedIndexer` as
  NumPy's `vindex` defines it. xarray hands one over for `isel`/`sel` with
  `DataArray` indexers that share a dimension, indexers of two or more
  dimensions, and selections of a selection. Its arrays already have the
  broadcast shape of the result (`_arrayize_vectorized_indexer` turns the
  slices of a lazy selection into arrays too), so the backend cannot avoid
  the key's own size. Each entry is turned into an array (a slice into its
  `arange`, on a dimension after the broadcast ones, as NumPy places it),
  and the method finds the result dimensions each array varies along (it
  compares the array with its first slice along each dimension). Arrays
  that vary along a common dimension, joined transitively, select points:
  their axes are passed as `points=`, one row per combination of the
  dimensions they vary along. The positions are checked and normalised as
  for a list: `IndexError` as in NumPy, negatives counted from the end, and
  any integer dtype and byte order, read-only or strided, copied to a
  contiguous `uint64` array. Every other array varies along dimensions of
  its own: it is read as a list of positions along its axis, as an outer
  key is, and its order and repeats are restored with `np.take`. A
  dimension no array varies along is a broadcast copy, made only when one
  exists. The result is then reshaped and transposed into the broadcast
  order. A key with no point axes passes no points: it is the outer read
  xarray would have made, without the pick. A broadcast shape with a 0
  reads nothing.

The `RustytreeBackendEntrypoint` builds a `_RustyDataStore` shim
around each `NodeData` and delegates to xarray's
`StoreBackendEntrypoint.open_dataset`, which runs the standard
`decode_cf_variables` + data/coord split + encoding/`set_close`
plumbing — no decode logic is reimplemented in rustytree. An
`open_datatree` of more than one group, and one with `lazy_indexes=True`,
repeats those few steps of `StoreBackendEntrypoint.open_dataset` itself for
each group, decoding through the plans (see *Decode plans*), so that
replayed decodes and the `LazyIndex` objects go into the `Dataset`. Tests
compare an open with plans and one without for every decoding option they
cover, and compare each group with what `StoreBackendEntrypoint` builds
with the default options.
`open_dataset(lazy_indexes=True)` and the merged root of a literal `group=`
subtree open still delegate and then call `attach_lazy_indexes` (see *Lazy
indexes* above).
