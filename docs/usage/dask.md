# Dask and clusters

Open without `chunks`, select what you need and call `.chunk()` on the selection. If you
chunk at open on a store with very many small chunks along one dimension, pass
`chunks={"<dim>": N}`, not `chunks={}`.

On a remote cluster:

- arrays of an icechunk session compute under `dask.distributed`;
- workers need the `spawn` start-method and `rustytree` with a matching `icechunk`.

A fork after an open is unsupported. Open the session with `from_env` credentials, not
static keys, which would travel in the task graph. `session` is as in
[Getting started](../getting-started.md#open-a-store).

```python
tree = xr.open_datatree(session.store, engine="rustytree")
recent = tree.isel(vcp_time=slice(-288, None)).chunk({"vcp_time": 24})
```

## Dask and `chunks`

Open without `chunks` (xarray's default, `chunks=None`). rustytree returns
no dask arrays itself: the variables come back lazy (see
[Lazy reads](lazy.md#lazy-reads)) and are read when xarray asks for them. Add dask
after selecting, as below.

`chunks={}` asks xarray for one dask chunk per stored chunk: rustytree
reports each variable's stored chunks (the shard shape for a sharded array)
as its `preferred_chunks`, as `engine="zarr"` does. On a store with very
many small chunks along one dimension this is expensive at open, although
no data is read.

### Two ways to use dask

The measured runs are under [Measurements](#measurements).

Two ways to use dask on such a store:

**Select, then chunk.** Open without `chunks`, select what you need, and
call `.chunk()` on the selection. The dask arrays are then built for the
selection only.
Here, and in the next snippet, `session` is the KLOT session of
[Getting started](../getting-started.md#open-a-store).

```python
import xarray as xr

# No `chunks`: no dask arrays, and no variable is read yet.
tree = xr.open_datatree(session.store, engine="rustytree")

# The last 288 scans of every node with a `vcp_time` dimension, as dask
# arrays of 24 scans per dask chunk.
recent = tree.isel(vcp_time=slice(-288, None)).chunk({"vcp_time": 24})
```

Nothing is read until `.compute()`. On KLOT the selection of one sweep is about 7.6 GB if
fully computed. So compute a reduction or a further selection rather than the whole thing.

**Group the stored chunks at open.** Pass `chunks={"<dim>": N}` for the
dimension with many small chunks. N is the dask chunk size along that
dimension. Where the stored chunk along it is 1, as for `vcp_time` on KLOT,
each dask chunk covers N stored chunks. A sliced read still fetches only the
selected stored chunks. On KLOT, `isel(vcp_time=-1).compute()` on a
variable opened this way issued one backend read of one scan (5 MB).

```python
import xarray as xr

# 24 stored chunks per dask chunk along `vcp_time`. `lazy_indexes=True`
# matches the measured runs below.
tree = xr.open_datatree(
    session.store,
    engine="rustytree",
    lazy_indexes=True,
    chunks={"vcp_time": 24},
)

# Fetches one stored chunk (one scan, 5 MB on KLOT), not the 24 scans of
# its dask chunk.
dbzh = tree["VCP-212/sweep_0"]["DBZH"]
last = dbzh.isel(vcp_time=-1).compute()
```

On KLOT, xarray warns at this open: `The specified chunks separate the
stored chunks along dimension "vcp_time"`. The scan variables store one
scan per chunk, but the `vcp_time` coordinate itself has a stored chunk of
1,000,000, which `{"vcp_time": 24}` splits. The read is correct.

N trades task-graph size against memory per task. A larger N gives:

- fewer dask chunks, so a smaller graph and a cheaper open;
- more memory for a task that computes a whole dask chunk.

On KLOT, N = 24 gives `DBZH` dask chunks of 127 MB, close to dask's default
`array.chunk-size` of 128 MiB, and `chunks={"vcp_time": -1}` gives one dask
chunk along time.

Where the stored chunk along the dimension is larger than 1, choose N as a whole
multiple of it. Then no dask chunk splits a stored chunk, and xarray raises no
chunk-alignment warning.

`chunks="auto"`, or `chunks={"<dim>": "auto"}`, also keeps the graph small:
dask picks dask chunks near `array.chunk-size` (25 scans, 132 MB, for
`DBZH`). It is slower to open, because dask still works through the stored
chunks of every variable to choose them.

It also fails on variable-length strings. When `"auto"` applies to a dimension
of a string variable that is still lazy after the open, dask raises
`NotImplementedError: Can not use auto rechunking with object dtype`, with
`engine="zarr"` too. Those still lazy after the open are all string variables
except index coordinates; with `lazy_indexes=True`, index coordinates too.

Prefer an explicit N.

:::{warning}
xarray names dask arrays from the path or URL, the engine, `chunks` and the
keywords of the open. Two opens of an icechunk repository by the same
`s3://` URL and `branch=`, before and after a commit, therefore share their
dask names. One graph (or one cluster) holding both then returns one
version's values for both. Pass `snapshot_id=` to tell versions apart; see
[Icechunk repository on S3, by URL](../getting-started.md#icechunk-repository-on-s3-by-url).
:::

## Distributed compute (`dask.distributed` / Coiled)

rustytree-backed arrays are picklable, so they compute under a
`dask.distributed` cluster (`LocalCluster`, Coiled, …), not only the threaded
scheduler. When distributed serialises the task graph, each lazy chunk carries
the icechunk **session** it was opened from and re-opens the store on the worker.
rustytree stores icechunk's own `Session` bytes verbatim and adds **no**
credential handling of its own. That is so in both cases:

- for a session you pass;
- for a repository rustytree opens from an `s3://` URL (`branch=`, `tag=` or
  `snapshot_id=`) with anonymous or environment credentials.

The following lazy arrays are not picklable:

- those of a vanilla local or `s3://` store (pickling one raises a `ValueError`
  that says so);
- those of an icechunk repository opened from an `s3://` URL with static keys in
  `storage_options` ([below](#credentials--dont-ship-secrets-to-workers)).

A tree whose values are all in memory, after `.load()`, pickles from any store,
as with `engine="zarr"`.

Two requirements for a remote cluster:

- **Workers must use the `spawn` start-method** (the `dask.distributed` default).
  :::{warning}
  rustytree's threads are not fork-safe, so no read is safe in a process
  forked after an open. Forked right after the open, every read tried on a
  local store hung:

  - several chunks;
  - one chunk;
  - a shard read inner chunk by inner chunk or decoded whole.

  Which reads hang depends on when the fork comes and what the parent read
  before it. Some small reads returned when forked 15 s later, so do not rely
  on any of them. Fork after an open is unsupported.
  :::
- **Workers need `rustytree` and a matching `icechunk` installed** — the same
  icechunk minor as the client (currently 2.5; the session-bytes format is
  version-coupled). On Coiled, put both in the cluster's software environment.

### Credentials — don't ship secrets to workers

The pickled task graph is sent to every worker (and through the scheduler), so
**how you supply credentials decides whether a secret travels with it.**
rustytree carries icechunk's credential *mode* exactly as icechunk encodes it,
so the guidance is icechunk's own:

| Credentials | Secret in the task graph? | Remote cluster? |
|---|---|---|
| `s3_from_env_credentials()` / `from_env=True` | no — each worker reads its own env / instance role | yes (recommended) |
| `s3_refreshable_credentials(fn)` | no — the picklable `fn` runs on each worker | yes |
| `s3_anonymous_credentials()` | no — public store | yes |
| `s3_static_credentials(key, secret)` | **yes — the secret is embedded** | no (avoid) |

The table is about a session you build with icechunk and pass as
`session.store`. For a repository opened from its `s3://` URL (`branch=`,
`tag=` or `snapshot_id=`), where rustytree builds the session from
`storage_options`, the rule is stricter:

| `storage_options` of the URL open | Secret in the task graph? | Lazy arrays pickle? |
|---|---|---|
| `anon: True` | no | yes |
| no key (credentials from the environment, as `from_env=True`) | no: each worker reads its own environment or role | yes |
| `access_key_id` and `secret_access_key` (and `session_token`) | no: nothing is written | **no**: pickling raises `ValueError` |

With static keys in `storage_options` the open and the reads work, with the
threaded scheduler too. But rustytree never writes those keys into a pickle,
so a `dask.distributed` cluster cannot be used. To use one, do one of these:

- leave the keys out and give the credentials through the environment of every
  process;
- open through a session.

A session and a URL differ on purpose:

- With a session, static keys are in the pickle, because icechunk puts them in
  the session's bytes, which rustytree carries as they are.
- With a URL it would be rustytree writing them, and it does not.

For a remote cluster, open the session with `from_env`, **not** static keys. Make
sure the workers have credentials: forwarded env vars, an instance role, or a
refreshable callback. `my-bucket` stands for your own private repository, and
`VCP-212/sweep_0` for one of its groups:

```python
import icechunk
import xarray as xr

# `from_env` => workers authenticate themselves; no secret is serialized.
storage = icechunk.s3_storage(bucket="my-bucket", prefix="",
                              region="us-east-1", from_env=True)
session = icechunk.Repository.open(storage).readonly_session("main")
tree = xr.open_datatree(session.store, engine="rustytree", chunks={})

# On a Coiled / distributed cluster this ships NO secret in the graph:
tree["VCP-212/sweep_0"].DBZH.mean().compute()
```

On a store with many small chunks along one dimension, use
`chunks={"<dim>": N}` in this open instead of `chunks={}` (see
[Dask and `chunks`](#dask-and-chunks)).

:::{warning}
Static credentials work (the secret is embedded in the graph, exactly as
icechunk does). They are fine for a `LocalCluster` on your own machine, but avoid
them on a remote cluster.
:::

## Measurements

### Select, then chunk

The first snippet of [Two ways to use dask](#two-ways-to-use-dask) (open without
`chunks`, then `.isel(vcp_time=slice(-288, None)).chunk({"vcp_time": 24})`):

On the full KLOT tree with xarray 2026.9.0 this took 1.4 s and 0.30 GB of
process memory, and gave `DBZH` 12 dask chunks along time. It was run on
2026-11-30, on a 30 GB laptop (build not recorded; network-bound).

### `chunks="auto"` at open

On KLOT, a full-tree open with `lazy_indexes=True` took 21.6 to 29.1 s with
`"auto"`, against 2.9 s with `{"vcp_time": 24}`. It was run on 2026-12-19 (the
versions below, icechunk 2.5.0, same laptop; build not recorded;
network-bound).

### What a `chunks={}` open costs

Dask keeps a list of chunk sizes and a list of chunk start offsets per
dimension, for every variable. It builds them when xarray creates the dask
arrays, before any scheduler runs.

The public KLOT store (`s3://nexrad-arco/KLOT`) stores each moment with one scan
per chunk: `VCP-212/sweep_0/DBZH` has shape `(230198, 720, 1832)` and chunks
`(1, 720, 1832)`. With 230,198 chunks along `vcp_time` that is about 11 MB per
variable, repeated for every variable of every node. rustytree 0.5.3, `main` and
`engine="zarr"` behave the same.

The cost follows the number of chunks along a single dimension, not the
total number of chunks. For comparison, the public MRMS store of
dynamical.org (chunks `(648, 100, 100)`, 164 x 35 x 70 = 401,800 chunks per
variable) opens with `chunks={}` in 1.1 s and 42 MB (build not recorded;
network-bound).

Measured on KLOT on 2026-11-30, on a 30 GB laptop, anonymous read-only,
each run under a memory cap (build not recorded; network-bound). These are
measurements of that store on that machine, not guarantees:

| Open | Result |
|---|---|
| one sweep group, `chunks={}` | about 1.5 s, 100 to 130 MB added (same with `engine="zarr"`) |
| full tree (185 nodes), `chunks={}`, 0.5.3 / `main` default / `main` lazy (`main` of 2026-11-30) | memory grows about 0.3 GB/s, over 5 GB at 20 s, never finishes; an uncapped run was killed by the kernel at 13.9 GB (see below: a later run finished) |
| full tree, `lazy_indexes=True`, `chunks={"vcp_time": 24}` | 3.4 s, 0.53 GB; `DBZH` has 9,592 dask chunks of 127 MB |
| full tree, `lazy_indexes=True`, `chunks={"vcp_time": -1}` | 2.35 s, 0.26 GB; one dask chunk along time |

Dask versions 2023.12 to 2026.11 and the Frisky scheduler gave the same
numbers.

A later run finished. On 2026-12-02, with `lazy_indexes=True`, the full-tree
`chunks={}` open took 21 s (build not recorded). Its `main` had
eleven more merged pull requests than the one of 2026-11-30.

The process held 6.5 GB once the open returned. Its peak was not recorded, and
under a 3 GB cap it was killed. That is the same growth of about 0.3 GB/s as the
runs above.

The record does not say:

- why the runs of 2026-11-30 did not finish;
- which version, mode or memory figure the 13.9 GB run had.

One of those eleven pull requests only moved the icechunk pin. None of the eleven is
described as changing what a `chunks={}` open builds. The 13.9 GB is
unexplained.

To estimate the cost before opening, add up, over every variable, its number of
dask chunks along each dimension (a sum over dimensions, not a product). Per unit
of that sum:

- The open takes about 0.15 to 0.2 µs. That range is from the run whose build was
  not recorded; in a release build on local disk it is 0.125 to 0.138 µs (see
  below).
- The process holds about 48 bytes once the open returns, the same with
  `engine="zarr"`.

That is the memory held, not a bound on the peak:

- on small stores (1.6 million dask chunks, 84 MB) the process peak during the
  open was no higher than what it held;
- at KLOT's size the peak was not measured and can be higher.

Do not size a machine for a `chunks={}` open of such a store; use one of the
[two ways to use dask](#two-ways-to-use-dask).

KLOT has 1,709 variables along `vcp_time` (of 2,309 in 185 nodes), with 135.9
million stored chunks along it in total. That gives about 6.5 GB held and 20 to
27 s, as measured on 2026-12-02.

A computation then materialises the task graph of the arrays it touches, at about
1 kB per task. Computing all of `DBZH` opened with `chunks={}` builds about
230,000 tasks, about 0.2 GB, before any data is read.

Dropping the tree does not give all of that memory back: dask keeps recent
chunk tuples in two private caches (`dask.utils._cumsum` and
`dask.utils._max`, 128 entries each) until they are evicted or the process
exits. The per-chunk figures were measured on 2026-12-19 with dask 2026.11.0, xarray
2026.12.0 and zarr 3.4.2 on small metadata-only stores. The KLOT counts were read
from its metadata the same day. The build of those figures was not recorded; the
time is dask's and xarray's, not set by the rustytree build.

The time per dask chunk was measured again in a release build:

- 12-thread i7-9750H, local disk;
- 10 variables of 80,000 or 160,000 chunks of 1;
- best of 3 opens with `{}` less best of 3 with `{"t": 1000}`;
- one process per store.

It was 0.125 to 0.138 µs per dask chunk with either engine.
