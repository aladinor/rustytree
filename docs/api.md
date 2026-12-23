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
after it calls the engine (see [Dask and `chunks`](usage.md#dask-and-chunks)).

| Keyword | Default | Meaning |
|---|---|---|
| `filename_or_obj` | required | The store: a local path, an `s3://` URL, an icechunk `session.store` or an icechunk `Session`. See [Inputs](usage.md#inputs). |
| `drop_variables` | `None` | A variable name, or several, to leave out. |
| `group` | `None` | Exact path of the group to open; `None` is the root. See [`group=` and `group_filter=`](usage.md#group-and-group_filter). |
| `group_filter` | `None` | Glob pattern of the groups to keep, with their parents. Not together with `group`; `open_dataset` raises `NotImplementedError` for it. |
| `branch` | `None` | Branch of an icechunk repository opened by its local path; `None` is `main`. Not used for other inputs. |
| `storage_options` | `None` | `dict` of options for an `s3://` URL. See [Inputs](usage.md#inputs) for its keys. |
| `max_concurrency` | `None` | How many group listings, and how many coordinate reads, run at the same time during the open; `None` is 32. It does not limit later reads. See [Performance](usage.md#performance). |
| `mask_and_scale` | `True` | Replace `_FillValue` by NaN and apply `scale_factor` and `add_offset`, as in xarray. |
| `decode_times` | `True` | Decode CF times: a boolean, a `CFDatetimeCoder`, or a mapping by variable. See [CF time decoding](usage.md#cf-time-decoding). |
| `concat_characters` | `True` | Join character arrays into strings, as in xarray. |
| `decode_coords` | `True` | Which variables the `coordinates` attributes make coordinates, as in xarray. |
| `use_cftime` | `None` | Decode times to cftime dates. xarray deprecates it: use `decode_times=CFDatetimeCoder(use_cftime=...)`. |
| `decode_timedelta` | `None` | Decode variables with time units, such as `"seconds"`, to `timedelta64`, as in xarray. |
| `zarr_format` | `None` | Only `None` and `3` are accepted: rustytree reads Zarr v3 only. |
| `consolidated` | `None` | `None` uses the store's consolidated metadata if it has some; `False` reads the store instead; `True` raises `NotImplementedError`. See [Consolidated metadata](usage.md#consolidated-metadata). |
| `include_ancestor_coords` | `True` | `open_datatree` only: with `group`, also bring in the variables of the parent groups that fit. |
| `lazy_indexes` | `False` | Read dimension coordinates on first use, not at open. See [Lazy indexes](usage.md#lazy-indexes-lazy_indexestrue). |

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
[Lazy indexes](usage.md#lazy-indexes-lazy_indexestrue) for what reads them.

```{eval-rst}
.. autoclass:: rustytree.LazyIndex()
   :members: loaded, materialize

.. autofunction:: rustytree.to_pandas_indexes
```

## Session cache

See [Session cache](usage.md#session-cache).

```{eval-rst}
.. autofunction:: rustytree.clear_session_cache
```
