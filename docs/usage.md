# Usage

`rustytree` registers as a backend for `xr.open_datatree` /
`xr.open_dataset` via xarray's plugin discovery. After install,
`engine="rustytree"` is available with no further configuration.

## Install

The simplest path while we're pre-PyPI is `uv sync` from a clone:

```bash
git clone https://github.com/aladinor/rustytree
cd rustytree
uv sync --extra dev
```

`uv sync` runs maturin's PEP 517 hook to compile the Rust extension
and installs the Python deps in one step. Requirements: Rust 1.95+
(matches `Cargo.toml` `rust-version`), Python 3.12+.

For development iterations on the Rust core, rebuild in-place after
edits:

```bash
.venv/bin/maturin develop --release
```

Verify the plugin registered:

```bash
.venv/bin/python -c "import xarray as xr; assert 'rustytree' in xr.backends.list_engines()"
```

## Inputs

`engine="rustytree"` accepts the same `filename_or_obj` shapes as
`engine="zarr"`, plus the icechunk Session/Store handoff:

```python
import icechunk
import xarray as xr

# (a) Pre-opened icechunk Session — pass session.store. Same shape
#     as engine="zarr" against icechunk.
storage = icechunk.local_filesystem_storage("/path/to/repo")
repo = icechunk.Repository.open(storage)
session = repo.readonly_session("main")
dt = xr.open_datatree(session.store, engine="rustytree")

# (b) Local-FS icechunk repo by path — convenience for zero-credential
#     dev. Auto-detected via the `<root>/repo` + `<root>/snapshots/`
#     layout heuristic.
dt = xr.open_datatree("/path/to/repo", engine="rustytree", branch="main")

# (c) Vanilla Zarr v3 (path or s3:// URL).
dt = xr.open_datatree("s3://bucket/store.zarr", engine="rustytree",
                      storage_options={"region": "us-east-1"})

# (d) Pre-constructed icechunk Session object (not session.store).
dt = xr.open_datatree(session, engine="rustytree")
```

For remote icechunk repos (S3, GCS, Azure), construct the
`icechunk.Repository` and `Session` yourself and pass `session.store`
as in (a). rustytree does **not** auto-detect remote icechunk URLs —
the user controls the credentials, branch, and cache config via
icechunk's own API.

## `group=` and `group_filter=`

`group=` selects an exact path (re-roots the tree) or `None` (root).
`group_filter=` applies a glob pattern across the whole hierarchy. The
two are **mutually exclusive** — passing both raises `ValueError`.

```python
# Literal subtree — Rust skips walking siblings/descendants outside
# this path. Leading slash is optional (we normalise). `group=` is an
# exact path: a name that literally contains *, ?, or [ is matched
# verbatim, not as a glob.
dt = xr.open_datatree(session.store, engine="rustytree",
                      group="/VCP-12")

# Glob via `group_filter=` (xarray PR #11302 semantics, PurePosixPath.match):
#   *  zero or more non-slash chars
#   ?  one char
#   [...]  character class
# Matched paths plus their ancestors are kept so the result tree is
# well-formed.
dt = xr.open_datatree(session.store, engine="rustytree",
                      group_filter="/*/sweep_0")   # one sweep per VCP
dt = xr.open_datatree(session.store, engine="rustytree",
                      group_filter="*/sweep_[01]")  # sweep_0 and sweep_1
```

`xr.open_dataset` accepts only a literal `group=` — a single Dataset is
the wrong return shape for a multi-match glob. Passing `group_filter=`
to `open_dataset` raises `NotImplementedError` pointing at
`open_datatree`.

## Lazy reads

Variables come back as `LazilyIndexedArray(RustyBackendArray)` —
chunks are not fetched until xarray asks for them (e.g.
`ds.foo.values`, `ds.compute()`, indexing, dask scheduling). The
exception: 1-D self-named dim coords are **eagerly** fetched during
the walk (the eager-fetch step) so xarray's `_maybe_create_default_indexes`
doesn't fan out N serial chunk reads on open. With `lazy_indexes=True`
(below) the numeric coordinates skip that step and are not read at open
(except, on a tree open, a child group's own copy of an ancestor's
coordinate, see below).

## Lazy indexes (`lazy_indexes=True`)

By default every dimension coordinate is read at open and indexed with a
`PandasIndex`. On a large tree (hundreds of groups) that is most of the
open time, although a session usually selects on one or two coordinates.
`lazy_indexes=True` opens without reading the dimension coordinates (with
one exception, below). Vlen string (`object`-dtype) dimension coordinates
(up to 4096 values and 8 MiB) are still pre-fetched during the walk, as on a
default open, because xarray's CF decode samples every `object`-dtype
variable at open; they too get a `LazyIndex`, which then builds from the
values already in memory. Nothing reads them again: every selection of them
works on those values, their `repr` shows them as on a default open, and
their `LazyIndex` reports `loaded` as `False` only until an operation builds
it. A larger vlen string coordinate is not kept and stays lazy like a
numeric one (one of up to 4096 values but over 8 MiB is fetched by the walk
and then dropped, on either setting), except that when `cftime` is
installed xarray's CF decode reads its first value at open (on either
setting) to check for cftime dates.
Before and after its read it reports `StringDType`, the dtype its read
produces although the backend declares `object`, as `engine="zarr"` and a
default open without `chunks` do (a default `chunks={}` open reports
`object` for it). Fixed-width (`<U`) string coordinates are not pre-fetched
on either setting and stay lazy like numeric ones.

```python
import xarray as xr
import rustytree

dt = xr.open_datatree(session.store, engine="rustytree", lazy_indexes=True)
ds = xr.open_dataset(session.store, engine="rustytree",
                     group="/VCP-12/sweep_0", lazy_indexes=True)

ds.xindexes["azimuth"]                   # <LazyIndex 'azimuth' (not loaded)>
ds.sel(azimuth=90.0, method="nearest")   # reads azimuth, once
```

Each dimension coordinate gets a `rustytree.LazyIndex`. It reads its
coordinate the first time an operation needs real labels (`.sel`,
alignment, `concat`, `ds.indexes`, `ds["x"].values`), builds the
`PandasIndex` it stands for and reuses it from then on. Opening, `repr`
(text and HTML), `sizes`, `nbytes`, `.isel` (except the two kinds of key
below), `copy` (shallow and deep), `chunk()`, `open_dataset(chunks={})`,
pickling and renames that leave the coordinate alone read nothing. The coordinate read once is shared by the
Dataset, its copies, the index and every node that inherits it: a
coordinate inherited through the tree is one `LazyIndex` shared by the
parent and every child, so it is read once. A slice taken before the read
reads nothing at the selection, whatever its step, and then makes one
backend read when its labels are used, of the range that covers the
selected labels: only those labels for a step of 1, and for any other step
(`ds.isel(x=slice(None, None, 2))`, `ds.thin(x=2)`, `ds["x"][::2]`) the
whole range from the first selected position to the last, gaps included,
since the backend's stepped read applies the step in memory. A slice that
keeps every label (which xarray takes internally in `rolling` and
`cumulative`) shares the parent's read. The exception is a CF time
coordinate in a standard calendar (below), whose selections take their
labels from the whole coordinate's read (the shared one, once).
Two kinds of positional selection taken before the read read the whole
coordinate (the shared read, once) and select from it in memory, as a
default open does, and the index they keep, if any, is built from that
read:

- a multi-dimensional (vectorized) key, such as
  `ds.isel(x=xr.Variable(("a", "b"), [[0, 1], [2, 3]]))`, whose result
  leaves the `IndexVariable` (as on a default open, it has no index);
- a dask (or other non-numpy) array indexer, for example on an
  `open_dataset(chunks={})` open; a default open computes it against its
  in-memory labels.

A selection that keeps no label reads nothing, whatever its kind: an empty
slice of any step (such as `ds.isel(x=slice(1, 3, -1))`), an empty list, an
all-`False` mask, or any other array of size 0 of any number of dimensions
(such as `xr.Variable(("a", "b"), np.zeros((0, 2), int))`), including a
dask array whose shape is known. A dask indexer of unknown (NaN) length,
such as the result of boolean indexing a dask array, still reads, since
whether it is empty is known only by computing it. Every other key
(slices of any step, integers, lists, numpy arrays and masks, and a 1-D key
along another dimension) reads nothing at the selection.

An empty selection taken before the read has the index a default open gives
it: an empty `CFTimeIndex` for a CF time coordinate that decodes to cftime
dates (a non-standard calendar such as `noleap` or `360_day`,
`use_cftime=True`, or dates `datetime64` cannot hold), an empty
`DatetimeIndex` for one that decodes to `datetime64`. For a CF time in a
standard calendar that type is predicted, as described next.

**CF times in a standard calendar.** Whether a CF time coordinate in a
standard calendar (`standard`, `gregorian`, `proleptic_gregorian`, or no
`calendar` attribute) decodes to `datetime64` or to cftime dates depends on
every stored date: xarray decodes them all to `datetime64` when it can, and
otherwise all to cftime dates. A default open reads the coordinate at open
and reports what the decode gave. A lazy open reads nothing at open, and this
backend decides the dtype it declares at open from the reference date of the
units alone (it decodes the reference date, not the stored values), so until
the read the lazy coordinate reports a prediction, which differs from a
default open's in two cases:

- the reference date alone decodes to cftime dates and the stored dates to
  `datetime64`: `units="days since 0001-01-01"` (a common convention in
  climate data) with dates in 2000 reports `object` before the read, where a
  default open reports `datetime64[ns]`;
- the reference date decodes to `datetime64` and a stored date does not:
  `units="days since 2000-01-01"` with a value of 400000 (a date in 3095)
  reports `datetime64[ns]` before the read, where a default open reports
  `object` (cftime dates).

Before the read, the coordinate's dtype, the dtype of a selection taken
then, and the dtype and empty index type of an empty selection taken then
are that prediction. The first operation that reads the coordinate
(`.values`, `.sel`, `load`, `to_index`, `ds.indexes`, or using the labels of
a selection of it) decides: from then on the coordinate's dtype, `.values`,
index type and `.sel` results are a default open's, and so are those of
every non-empty selection of it, one taken before the read included. An
empty selection taken before the read holds no label to read and keeps the
predicted dtype and index type; one taken after the read follows the read.
In every other case (another calendar, `use_cftime=True`, or a reference
date and stored dates that decode alike) the prediction is a default open's
dtype.

Because a part of such a coordinate can decode to another kind than the
whole (in the second example, the dates before the one in 3095 decode to
`datetime64` by themselves), a selection of a standard-calendar CF time
taken before the read does not read the range that covers its labels: when
its labels are used, it reads the whole coordinate (the shared read, which
every later operation reuses) and selects from it, as a default open does.

Without cftime installed, a coordinate whose dates need cftime fails on a
default open at open. The lazy open of the second example opens (the
prediction is `datetime64`) and raises the same exception, `ImportError`, at
the first operation that reads the coordinate, the use of a selection of its
in-range dates included; the other cases that need cftime fail at open on
both, as on `engine="zarr"`.

The keyword works on
`xr.open_datatree` (including a literal `group=` subtree open) and on
`xr.open_dataset`. The default (`lazy_indexes=False`) is unchanged.

A few operations need the labels themselves and so read the coordinate
(once; later operations reuse that read): `ds.equals(other)` and
`Variable.equals` compare them, `dask.base.tokenize(ds)` hashes them, and
`ds.load()`, `ds.compute()` and `xr.load_dataset(...)` read them, so the
loaded result no longer depends on the store.

On a tree open, only coordinates stored once, at the level the children
inherit from, stay unread at open. A child group that stores its own copy of
an ancestor's dimension coordinate (for example a store written group by
group with `ds.to_zarr(group=...)` from Datasets that each carry it) has
both copies read at open, because `DataTree` checks that the child's
coordinate matches its parent's, which compares two different `LazyIndex`
objects by value. Those reads go one at a time through the lazy backend,
where the default open pre-fetches the coordinates during the walk. A
literal `group=` subtree open rooted at such a child does not read them: the
merge that brings the ancestors' coordinates onto the subtree root
(`include_ancestor_coords=True`, the default) runs before the lazy indexes
are attached, as on a default open, so it compares nothing and the child's
own coordinate wins.

**Read-only coordinates.** A lazily indexed coordinate is a real
`xarray.IndexVariable`, as on a default open, so it is read-only by
xarray's own rules: `ds["x"][0] = v` raises `TypeError`, and
`ds["x"].values[0] = v`, `ds["x"].values = new` and `ds["x"].data = new`
raise `ValueError`, before and after the read, on the Dataset, its copies,
a slice of it and every node that inherits the coordinate. It is never
turned into a dask array (`Dataset.chunk`, `open_dataset(chunks=...)`).
To change the labels, assign new ones with `assign_coords`,
for example `ds.assign_coords(x=ds["x"].values * 2)` (the new coordinate
gets a `PandasIndex`), or convert with
`rustytree.to_pandas_indexes(ds)`, after which the coordinates behave
exactly as on a default open.

**Limitation.** xarray groups indexes for alignment by their exact type.
A `LazyIndex`-indexed object aligns with a `PandasIndex`-indexed one (for
example a default open, or a Dataset built in memory) only when the labels
are equal; when a join is needed xarray raises
`AlignmentError: conflicting indexes`. For the same reason
`Dataset.identical` is `False` against a default open, while
`Dataset.equals` is `True`. Objects derived from one lazy open (slices,
selections, arithmetic results) all keep `LazyIndex`, so they align and
concat with each other.

The same rule catches two more operations:

- `Dataset.reindex` and `DataArray.reindex` to labels that differ from the
  current ones (a subset, new labels, `method="nearest"`, `fill_value`)
  raise `AlignmentError: conflicting indexes` even on a single lazily
  indexed object, because xarray builds a `PandasIndex` from the new
  labels. So does `reindex_like` against a `PandasIndex`-indexed object.
  Reindexing to the current labels, or `reindex_like` against an object
  from the same lazy open, works.
- `xr.concat` along the indexed dimension works when a lazily indexed
  object comes first (the result keeps a `LazyIndex`), but raises
  `AttributeError: 'LazyIndex' object has no attribute 'dim'` when a
  `PandasIndex`-indexed object comes first.

To combine with objects indexed elsewhere, or to reindex to new labels,
convert first:

```python
ds = rustytree.to_pandas_indexes(ds)  # reads every lazily indexed coordinate
```

`to_pandas_indexes` replaces every `LazyIndex` of a Dataset with its
`PandasIndex` and returns the Dataset unchanged when there is none.

The laziness lives in the coordinate's data object, a subclass of xarray's
internal `PandasIndexingAdapter`, under a subclass of `IndexVariable` (see
[`architecture.md`](architecture.md#lazy-indexes)). Both are xarray
internals; the feature is tested with xarray 2026.9.0.

## Session cache

Opening an icechunk `session.store` (or a `Session`) hands rustytree the
session's serialized bytes, which carry the snapshot id and storage
configuration but no fetched snapshot, manifests or connections. To avoid
fetching the snapshot again on every open, rustytree keeps the live Rust-side
sessions it builds in a process-wide cache keyed by those exact bytes:

- Opening the same session again in the same process reuses the live session,
  so the metadata walk skips the snapshot fetch and reuses warm connections and
  icechunk's asset cache. Reviving a pickled array handle (see below) goes
  through the same cache.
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
  repo = icechunk.Repository.open(storage)  # open the repository once
  dt1 = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
  # same bytes as dt1's session, so this reuses its live session
  dt2 = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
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
import rustytree

dt1 = xr.open_datatree(session.store, engine="rustytree")  # fetches the snapshot
dt2 = xr.open_datatree(session.store, engine="rustytree")  # reuses the live session
rustytree.clear_session_cache()                             # next open starts cold
```

Like the tokio runtime, cached sessions are not fork-safe: a process forked
after an open must not reuse them (use the `spawn` start-method, as below).

## Distributed compute (`dask.distributed` / Coiled)

rustytree-backed arrays are picklable, so they compute under a
`dask.distributed` cluster (`LocalCluster`, Coiled, …), not only the threaded
scheduler. When distributed serialises the task graph, each lazy chunk carries
the icechunk **session** it was opened from and re-opens the store on the worker.
rustytree stores icechunk's own `Session` bytes verbatim and adds **no**
credential handling of its own.

Two requirements for a remote cluster:

- **Workers must use the `spawn` start-method** (the `dask.distributed` default).
  rustytree's tokio runtime is not fork-safe.
- **Workers need `rustytree` and a matching `icechunk` installed** — the same
  icechunk minor as the client (currently 2.3; the session-bytes format is
  version-coupled). On Coiled, put both in the cluster's software environment.

### Credentials — don't ship secrets to workers

The pickled task graph is sent to every worker (and through the scheduler), so
**how you supply credentials decides whether a secret travels with it.**
rustytree carries icechunk's credential *mode* exactly as icechunk encodes it,
so the guidance is icechunk's own:

| Credentials | Secret in the task graph? | Remote cluster? |
|---|---|---|
| `s3_from_env_credentials()` / `from_env=True` | no — each worker reads its own env / instance role | ✅ recommended |
| `s3_refreshable_credentials(fn)` | no — the picklable `fn` runs on each worker | ✅ |
| `s3_anonymous_credentials()` | no — public store | ✅ |
| `s3_static_credentials(key, secret)` | **yes — the secret is embedded** | ❌ avoid |

For a remote cluster, open the session with `from_env` (and make sure the
workers have credentials — forwarded env vars, an instance role, or a
refreshable callback), **not** static keys:

```python
import icechunk
import xarray as xr

# `from_env` => workers authenticate themselves; no secret is serialized.
storage = icechunk.s3_storage(bucket="my-bucket", prefix="",
                              region="us-east-1", from_env=True)
session = icechunk.Repository.open(storage).readonly_session("main")
dt = xr.open_datatree(session.store, engine="rustytree", chunks={})

# On a Coiled / distributed cluster this ships NO secret in the graph:
dt["VOL_A/sweep_0"].DBZH.mean().compute()
```

Static credentials still work (the secret is embedded in the graph, exactly as
icechunk does) — fine for a `LocalCluster` on your own machine, but avoid them on
a remote cluster.

## Errors

| Condition | Error |
|---|---|
| `group=` literal path not present in the store | `KeyError` |
| `open_dataset(group=)` with a glob pattern | `NotImplementedError` |
| `s3://` URL with malformed `storage_options` (unknown key) | `ValueError` |
| `bytes` input that's not a valid icechunk session blob | `ValueError` |
| Filesystem / network I/O failure | `OSError` |
| Other Rust-side failure (catch-all) | `RuntimeError` |

Glob patterns that match no paths return a DataTree with just an
empty root node — empty match is valid for globs (mirrors xarray PR
#11302).

## Performance

The win profile depends on backend and workload:

- **icechunk on S3**: dominant win on metadata. icechunk's snapshot
  is fetched once and parsed in Rust; the per-group Python `SyncMixin`
  + GIL ping-pong of `engine="zarr"` is gone. Headline KLOT
  cold-cache: full tree (107 nodes) ≈ 2 s; glob `/*/sweep_0`
  (15 nodes) ≈ 1.4 s. `engine="zarr"` on the same workload is ~50 s.

- **vanilla Zarr v3 on object storage**: discovery walk runs
  concurrently in async; `engine="zarr"`'s sequential per-group open
  is the bottleneck we collapse.

- **Lazy chunk reads** (post-open data fetches) inherit zarrs's
  internal chunk-decode parallelism and release the GIL inside
  `block_on`, so concurrent loads from a thread pool actually
  overlap.

A formal benchmark suite (with reproducible methodology, p95 timings,
and side-by-side `engine="zarr"` baselines) is planned as a follow-up.

### Timing an open (`RUSTYTREE_TIMING`)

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
| `eager phase` | The parallel pre-fetch of the small values xarray reads at open (self-named 1-D coordinates and `object`-dtype scalars) |
| `marshal` | Converting the walk result into Python objects |

The variable is read once per process, the first time an open reaches a
span, and cached; changing it later in the same process has no effect.
A line that cannot be written (stderr closed or a broken pipe) is
dropped and never fails the open. When the variable is unset nothing
is printed and opens behave as before. An `open_datatree(group=...)` subtree
open also opens each ancestor group (unless `include_ancestor_coords=False`),
and each of those prints its own spans. `benchmarks/open_store.py` times repeated opens of a
store on S3; see `benchmarks/README.md`.

## Run the test suite

```bash
.venv/bin/pytest tests/        # Python integration tests
cargo test --lib               # Rust unit tests
```
