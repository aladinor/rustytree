# API

You do not need to import `rustytree` to open a store: xarray finds the engine
by its name.

## Example

This opens an Icechunk repository; [Install](getting-started.md#install) gives
the version of icechunk to use.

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

## Opening a store

Pass `engine="rustytree"` to one of xarray's functions. Each calls one method of
`rustytree.RustytreeBackendEntrypoint`:

| Function | Returns | Method |
|---|---|---|
| {py:func}`xr.open_datatree <xarray.open_datatree>` | a {py:class}`DataTree <xarray.DataTree>` | `open_datatree` |
| {py:func}`xr.open_groups <xarray.open_groups>` | a `dict` of one {py:class}`Dataset <xarray.Dataset>` per group | `open_groups_as_dict` |
| {py:func}`xr.open_dataset <xarray.open_dataset>` | one group, as a {py:class}`Dataset <xarray.Dataset>` | `open_dataset` |

They take these keywords. xarray handles its own, such as `chunks`, before or
after it calls the engine (see [Dask and `chunks`](usage/dask.md#dask-and-chunks)).

| Keyword | Type | Default | Meaning |
|---|---|---|---|
| `filename_or_obj` | `str`, {py:class}`Path <pathlib.Path>`, `bytes` or icechunk object | required | The store: a local path or `file://` URL, an `s3://` URL (a plain store, or an icechunk repository with `branch`, `tag` or `snapshot_id`), an icechunk {py:class}`Session <icechunk.session.Session>`, its `session.store`, or the serialized session `bytes`. See [Inputs](getting-started.md#inputs). |
| `drop_variables` | `str` or iterable of `str` | `None` | A variable name, or several, to leave out. See [Lazy reads](usage/lazy.md#lazy-reads). |
| `group` | `str` | `None` | Exact path of the group to open; `None` is the root. See [`group=` and `group_filter=`](usage/groups.md#group-and-group_filter). |
| `group_filter` | `str` | `None` | Glob pattern of the groups to keep, with their parents. Not together with `group`; `open_dataset` raises {py:exc}`NotImplementedError` for it. See [`group=` and `group_filter=`](usage/groups.md#group-and-group_filter). |
| `branch` | `str` | `None` | Branch of an icechunk repository given as a local path or an `s3://` URL, read at its tip. On an `s3://` URL, `branch`, `tag` or `snapshot_id` is what makes the URL an icechunk repository: without one it is a plain Zarr store. With all three `None`, a local repository opens at `main`. Ignored for a session and a plain local store. See [Icechunk repository on S3, by URL](getting-started.md#icechunk-repository-on-s3-by-url). |
| `tag` | `str` | `None` | Tag of an icechunk repository given as a local path or an `s3://` URL. At most one of `branch`, `tag` and `snapshot_id`; {py:exc}`ValueError` with a session or a plain local store. |
| `snapshot_id` | `str` | `None` | Snapshot of an icechunk repository given as a local path or an `s3://` URL. At most one of `branch`, `tag` and `snapshot_id`; {py:exc}`ValueError` with a session or a plain local store. |
| `storage_options` | `dict` | `None` | Options for an `s3://` URL, a plain store or an icechunk repository. See [Inputs](getting-started.md#inputs) for its keys. |
| `max_concurrency` | `int` | `None` | How many group listings, and how many coordinate reads, run at the same time during the open; `None` is 32. It does not limit later reads. See [Performance](performance.md). |
| `mask_and_scale` | `bool` | `True` | Replace `_FillValue` by NaN and apply `scale_factor` and `add_offset`, as in xarray. See [Encoding](usage/times.md#encoding). |
| `decode_times` | `bool`, {py:class}`CFDatetimeCoder <xarray.coders.CFDatetimeCoder>` or mapping | `True` | Decode CF times; a mapping gives the choice by variable. See [CF time decoding](usage/times.md#cf-time-decoding). |
| `concat_characters` | `bool` | `True` | Join character arrays into strings, as in xarray. |
| `decode_coords` | `bool` or `str` | `True` | Which variables the `coordinates` attributes make coordinates, as in xarray. |
| `use_cftime` | `bool` or mapping | `None` | Decode times to cftime dates. xarray deprecates it: use `decode_times=CFDatetimeCoder(use_cftime=...)`. See [CF time decoding](usage/times.md#cf-time-decoding). |
| `decode_timedelta` | `bool`, {py:class}`CFTimedeltaCoder <xarray.coding.times.CFTimedeltaCoder>` or mapping | `None` | Decode variables with time units, such as `"seconds"`, to `timedelta64`, as in xarray. See [CF time decoding](usage/times.md#cf-time-decoding). |
| `zarr_format` | `int` | `None` | Only `None` and `3` are accepted: rustytree reads Zarr v3 only. See [Errors](usage/errors.md). |
| `consolidated` | `bool` | `None` | `None` uses the store's consolidated metadata if it has some; `False` reads the store instead; `True` raises {py:exc}`NotImplementedError`. See [Consolidated metadata](usage/consolidated.md). |
| `include_ancestor_coords` | `bool` | `True` | `open_datatree` only: with `group`, also bring in the variables of the parent groups that fit. See [`group=` and `group_filter=`](usage/groups.md#group-and-group_filter). |
| `lazy_indexes` | `bool` | `False` | Read dimension coordinates on first use, not at open. See [Lazy indexes](usage/lazy.md#lazy-indexes-lazy_indexestrue). |

```{eval-rst}
.. autoclass:: rustytree.RustytreeBackendEntrypoint()

   .. automethod:: open_datatree

      Open the store as a ``DataTree``.

   .. automethod:: open_groups_as_dict

   .. automethod:: open_dataset

      Open one group as a ``Dataset``.
```

## Lazy indexes

What `lazy_indexes=True` puts on the coordinates. See
[Lazy indexes](usage/lazy.md#lazy-indexes-lazy_indexestrue) for what reads them.

```{eval-rst}
.. py:class:: rustytree.LazyIndex

   The index of a dimension coordinate that is read on first use. It stands in
   for xarray's :class:`~xarray.indexes.PandasIndex`. The engine creates it; do not construct it
   yourself.

   .. autoproperty:: rustytree.LazyIndex.loaded

   .. automethod:: rustytree.LazyIndex.materialize

.. autofunction:: rustytree.to_pandas_indexes
```

## Session cache

See [Session cache](usage/tuning.md#session-cache).

```{eval-rst}
.. autofunction:: rustytree.clear_session_cache
```
