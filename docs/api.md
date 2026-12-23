# API

You do not need to import `rustytree` to open a store: xarray finds the engine
by its name.

## Opening a store

Pass `engine="rustytree"` to one of xarray's functions. Each calls one method of
`rustytree.RustytreeBackendEntrypoint`:

| Function | Returns | Method |
|---|---|---|
| `xr.open_datatree` | a `DataTree` | `open_datatree` |
| `xr.open_groups` | a `dict` of one `Dataset` per group | `open_groups_as_dict` |
| `xr.open_dataset` | one group, as a `Dataset` | `open_dataset` |

They take these keywords. xarray handles its own, such as `chunks`, before or
after it calls the engine (see [Dask and `chunks`](usage/dask.md#dask-and-chunks)).

| Keyword | Type | Default | Meaning |
|---|---|---|---|
| `filename_or_obj` | `str`, `Path`, `bytes` or icechunk object | required | The store: a local path or `file://` URL, an `s3://` URL, an icechunk `Session`, its `session.store`, or the serialized session `bytes`. See [Inputs](getting-started.md#inputs). |
| `drop_variables` | `str` or iterable of `str` | `None` | A variable name, or several, to leave out. |
| `group` | `str` | `None` | Exact path of the group to open; `None` is the root. See [`group=` and `group_filter=`](usage/groups.md#group-and-group_filter). |
| `group_filter` | `str` | `None` | Glob pattern of the groups to keep, with their parents. Not together with `group`; `open_dataset` raises `NotImplementedError` for it. |
| `branch` | `str` | `None` | Branch of an icechunk repository opened by its local path; `None` is `main`. Not used for other inputs. |
| `storage_options` | `dict` | `None` | Options for an `s3://` URL. See [Inputs](getting-started.md#inputs) for its keys. |
| `max_concurrency` | `int` | `None` | How many group listings, and how many coordinate reads, run at the same time during the open; `None` is 32. It does not limit later reads. See [Performance](performance.md). |
| `mask_and_scale` | `bool` | `True` | Replace `_FillValue` by NaN and apply `scale_factor` and `add_offset`, as in xarray. |
| `decode_times` | `bool`, `CFDatetimeCoder` or mapping | `True` | Decode CF times; a mapping gives the choice by variable. See [CF time decoding](usage/times.md#cf-time-decoding). |
| `concat_characters` | `bool` | `True` | Join character arrays into strings, as in xarray. |
| `decode_coords` | `bool` or `str` | `True` | Which variables the `coordinates` attributes make coordinates, as in xarray. |
| `use_cftime` | `bool` or mapping | `None` | Decode times to cftime dates. xarray deprecates it: use `decode_times=CFDatetimeCoder(use_cftime=...)`. |
| `decode_timedelta` | `bool`, `CFTimedeltaCoder` or mapping | `None` | Decode variables with time units, such as `"seconds"`, to `timedelta64`, as in xarray. |
| `zarr_format` | `int` | `None` | Only `None` and `3` are accepted: rustytree reads Zarr v3 only. |
| `consolidated` | `bool` | `None` | `None` uses the store's consolidated metadata if it has some; `False` reads the store instead; `True` raises `NotImplementedError`. See [Consolidated metadata](usage/consolidated.md). |
| `include_ancestor_coords` | `bool` | `True` | `open_datatree` only: with `group`, also bring in the variables of the parent groups that fit. |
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
   for xarray's ``PandasIndex``. The engine creates it; do not construct it
   yourself.

   .. autoproperty:: rustytree.LazyIndex.loaded

   .. automethod:: rustytree.LazyIndex.materialize

.. autofunction:: rustytree.to_pandas_indexes
```

## Session cache

See [Session cache](performance.md#session-cache).

```{eval-rst}
.. autofunction:: rustytree.clear_session_cache
```
