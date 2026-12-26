<a id="usage"></a>

# User guide

`rustytree` registers as a backend for `xr.open_datatree`,
`xr.open_groups` and `xr.open_dataset` via xarray's plugin discovery.
After install, `engine="rustytree"` is available with no further
configuration.

Find your task below. New to rustytree? Start with
[Getting started](getting-started.md).

## Set up and open

- <a id="install"></a>Install rustytree: [Install](getting-started.md#install)
- <a id="inputs"></a>Pass a path, a URL or an Icechunk session: [Inputs](getting-started.md#inputs)
- <a id="data-types"></a>Check which data types are read: [Data types](getting-started.md#data-types)
- <a id="faster-first-open"></a>Make the first open of a process faster: [Faster first open](usage/tuning.md#faster-first-open)

## Choose groups

- <a id="group-and-group-filter"></a><a id="group-and-group_filter"></a>Open one group, or only the groups that match a pattern: [`group=` and `group_filter=`](usage/groups.md#group-and-group_filter)
- <a id="open-groups"></a><a id="open_groups"></a>Get one Dataset per group: [`open_groups`](usage/groups.md#open_groups)
- <a id="consolidated-metadata"></a>Open a store that has consolidated metadata: [Consolidated metadata](usage/consolidated.md)

## Read data

- <a id="lazy-reads"></a>See when data is read: [Lazy reads](usage/lazy.md#lazy-reads)
- <a id="cf-time-decoding"></a>Decode CF times: [CF time decoding](usage/times.md#cf-time-decoding)
- <a id="encoding"></a>See each variable's `encoding`: [Encoding](usage/times.md#encoding)
- <a id="lazy-indexes-lazy-indexes-true"></a><a id="lazy-indexes-lazy_indexestrue"></a>Read most dimension coordinates on first use: [Lazy indexes (`lazy_indexes=True`)](usage/lazy.md#lazy-indexes-lazy_indexestrue)
- <a id="session-cache"></a>Open the same Icechunk session again: [Session cache](usage/tuning.md#session-cache)

## Use Dask

- <a id="dask-and-chunks"></a>Open with Dask arrays: [Dask and `chunks`](usage/dask.md#dask-and-chunks)
- <a id="distributed-compute-dask-distributed-coiled"></a><a id="distributed-compute-daskdistributed--coiled"></a>Compute on a cluster: [Distributed compute (`dask.distributed` / Coiled)](usage/dask.md#distributed-compute-daskdistributed--coiled)
- <a id="credentials-don-t-ship-secrets-to-workers"></a><a id="credentials--dont-ship-secrets-to-workers"></a>Keep secrets away from workers: [Credentials](usage/dask.md#credentials--dont-ship-secrets-to-workers)

## Errors and performance

- <a id="errors"></a>Look up an error: [Errors](usage/errors.md)
- <a id="performance"></a>See the measurements: [Performance](performance.md)
- <a id="timing-an-open-rustytree-timing"></a><a id="timing-an-open-rustytree_timing"></a>Time an open: [Timing an open (`RUSTYTREE_TIMING`)](usage/tuning.md#timing-an-open-rustytree_timing)
- <a id="logging-icechunk-requests-rustytree-log"></a><a id="logging-icechunk-requests-rustytree_log"></a>Log Icechunk requests: [Logging Icechunk requests (`RUSTYTREE_LOG`)](usage/tuning.md#logging-icechunk-requests-rustytree_log)

```{toctree}
:hidden:

usage/groups
usage/lazy
usage/times
usage/consolidated
usage/dask
usage/tuning
usage/errors
```
