# rustytree

`rustytree` is a read-only xarray engine, written in Rust, that opens Zarr v3
and [Icechunk](https://icechunk.io) stores with many groups. You call xarray
as usual and pass `engine="rustytree"`.

::::{tab-set}
:sync-group: installer

:::{tab-item} pip
:sync: pip

```bash
pip install rustytree-xarray
```
:::

:::{tab-item} uv
:sync: uv

```bash
uv add rustytree-xarray          # in a uv project
uv pip install rustytree-xarray  # into an existing environment
```
:::
::::

To open Icechunk repositories, as the example below does, install icechunk
too: [Install](getting-started.md#install) gives the version.

```python
import icechunk
import xarray as xr

# A public weather radar archive on S3; it needs no AWS account.
storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")

tree = xr.open_datatree(session.store, engine="rustytree")
```

Data variables are read only when you use them. With the same `session`, there
are other ways to open it:

```python
# One group, as a Dataset
ds = xr.open_dataset(session.store, engine="rustytree", group="/VCP-12/sweep_0")

# Only the groups that match a pattern, and their parents
sweeps = xr.open_datatree(session.store, engine="rustytree", group_filter="/*/sweep_0")

# A dict with one Dataset per group, for groups that do not fit in one tree
groups = xr.open_groups(session.store, engine="rustytree")

# Read most dimension coordinates on first use, not at open
lazy = xr.open_datatree(session.store, engine="rustytree", lazy_indexes=True)
```

The last one has some limits: see
[Lazy indexes](usage/lazy.md#lazy-indexes-lazy_indexestrue).

A plain Zarr v3 store needs no session: pass its local path or `s3://` URL in
place of `session.store`. See
[Inputs](getting-started.md#inputs)
for the `storage_options` keys. An icechunk repository on S3 needs none
either when you name the version to read:
`xr.open_datatree("s3://bucket/prefix", engine="rustytree", branch="main")`.

## Common tasks

- [Open one group, or only the groups that match a pattern](usage/groups.md#group-and-group_filter)
- [Get one Dataset per group](usage/groups.md#open_groups)
- [Open with Dask arrays](usage/dask.md#dask-and-chunks)
- [Set S3 credentials for an `s3://` URL](getting-started.md#inputs)
- [Keep secrets away from Dask workers](usage/dask.md#credentials--dont-ship-secrets-to-workers)
- [Look up an error](usage/errors.md)

The [User guide](usage.md) lists more tasks.

## Documentation

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: getting-started
:link-type: doc

Install rustytree and open a store.
:::

:::{grid-item-card} User guide
:link: usage
:link-type: doc

Find your task and the page that covers it.
:::

:::{grid-item-card} Performance
:link: performance
:link-type: doc

Measurements, and which workloads gain.
:::

:::{grid-item-card} API
:link: api
:link-type: doc

The open functions and their keywords.
:::

:::{grid-item-card} Architecture
:link: architecture
:link-type: doc

Why the backend is in Rust, and how it works.
:::
::::

## About

The [README](https://github.com/AtmoScale/rustytree/blob/main/README.md) says when to use it
and when to use `engine="zarr"` instead.

The `latest` version of this site is built from `main`, which can be ahead of
the last release on PyPI. Versions built from release tags, `stable` among
them, start with the first release after 0.8.0. The
[changelog](changelog.md) lists the changes of each release.

```{toctree}
:caption: Documentation
:maxdepth: 1
:hidden:

getting-started
usage
performance
api
```

```{toctree}
:caption: Development
:maxdepth: 1
:hidden:

architecture
contributing
release-process
changelog
```
