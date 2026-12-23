# Usage

`rustytree` registers as a backend for `xr.open_datatree`,
`xr.open_groups` and `xr.open_dataset` via xarray's plugin discovery.
After install, `engine="rustytree"` is available with no further
configuration.

This page links to the pages that hold each subject. Start with
[Getting started](getting-started.md).

## Install

See [Install in Getting started](getting-started.md#install).

## Inputs

See [Inputs in Getting started](getting-started.md#inputs).

## Data types

See [Data types in Getting started](getting-started.md#data-types).

## `group=` and `group_filter=`

See [Groups and trees](usage/groups.md#group-and-group_filter).

## Consolidated metadata

See [Consolidated metadata](usage/consolidated.md).

## `open_groups`

See [Groups and trees](usage/groups.md#open_groups).

## Lazy reads

See [Lazy reads and indexes](usage/lazy.md#lazy-reads).

## CF time decoding

See [CF times and encoding](usage/times.md#cf-time-decoding).

## Encoding

See [CF times and encoding](usage/times.md#encoding).

## Lazy indexes (`lazy_indexes=True`)

See [Lazy reads and indexes](usage/lazy.md#lazy-indexes-lazy_indexestrue).

## Session cache

See [Session cache in Performance](performance.md#session-cache).

## Dask and `chunks`

See [Dask and clusters](usage/dask.md#dask-and-chunks).

## Distributed compute (`dask.distributed` / Coiled)

See [Dask and clusters](usage/dask.md#distributed-compute-daskdistributed--coiled).

### Credentials — don't ship secrets to workers

See [Credentials in Dask and clusters](usage/dask.md#credentials--dont-ship-secrets-to-workers).

## Errors

See [Errors](usage/errors.md).

## Performance

See [Performance](performance.md).

### Timing an open (`RUSTYTREE_TIMING`)

See [Timing an open in Performance](performance.md#timing-an-open-rustytree_timing).

### Logging Icechunk requests (`RUSTYTREE_LOG`)

See [Logging Icechunk requests in Performance](performance.md#logging-icechunk-requests-rustytree_log).

```{toctree}
:hidden:

usage/groups
usage/lazy
usage/times
usage/consolidated
usage/dask
usage/errors
```
