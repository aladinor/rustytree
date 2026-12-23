# Groups and trees

Pass `group=` to select an exact path (the tree is re-rooted there), or
`group_filter=` to keep the groups that match a glob, with their ancestors; passing both
raises `ValueError`. By default `open_datatree(group=)` also merges the ancestors' variables
onto the new root, except those that cannot sit beside the ones kept
(`include_ancestor_coords=False` turns that off). `open_dataset` accepts
only a literal `group=`. For groups that do not align into a DataTree, `xr.open_groups`
returns one Dataset per group. `session` is as in [Getting started](../getting-started.md#open-a-store).

```python
tree = xr.open_datatree(session.store, engine="rustytree",
                        group="/VCP-12")
tree = xr.open_datatree(session.store, engine="rustytree",
                        group_filter="/*/sweep_0")   # one sweep per VCP
```

## `group=` and `group_filter=`

`group=` selects an exact path (re-roots the tree) or `None` (root).
`group_filter=` applies a glob pattern across the whole hierarchy. The
two are **mutually exclusive** — passing both raises `ValueError`.

Here `session` is the icechunk session of the public KLOT store, as in
[Getting started](../getting-started.md#open-a-store):

```python
# Literal subtree — Rust skips walking siblings/descendants outside
# this path. Leading slash is optional (we normalise). `group=` is an
# exact path: a name that literally contains *, ?, or [ is matched
# verbatim, not as a glob.
tree = xr.open_datatree(session.store, engine="rustytree",
                        group="/VCP-12")

# Glob via `group_filter=` (xarray PR #11302 semantics, PurePosixPath.match):
#   *  zero or more non-slash chars
#   ?  one char
#   [...]  character class
# Matched paths plus their ancestors are kept so the result tree is
# well-formed.
tree = xr.open_datatree(session.store, engine="rustytree",
                        group_filter="/*/sweep_0")   # one sweep per VCP
tree = xr.open_datatree(session.store, engine="rustytree",
                        group_filter="*/sweep_[01]")  # sweep_0 and sweep_1
```

`xr.open_dataset` accepts only a literal `group=` — a single Dataset is
the wrong return shape for a multi-match glob. Passing `group_filter=`
to `open_dataset` raises `NotImplementedError` pointing at
`open_datatree`.

**Ancestor variables on a `group=` root.** Unlike `engine="zarr"`, an
`xr.open_datatree` with a literal `group=` merges the variables of the
group's ancestors onto the new root, unless `include_ancestor_coords=False`:
their coordinates, as the full tree's
`tree[group].to_dataset(inherit="all_coords")` has them, and their data
variables too, which that view leaves out. The new root's own variables are
those of `engine="zarr"`'s `group=` open, each a coordinate or a data
variable as there. Each name is taken from the nearest group that holds it,
the new root first, then the closest ancestor, with its status there. An
ancestor variable is left out when it cannot sit beside the variables kept
so far (the root's own, then closer ancestors') without an error, a
`UserWarning`, or a variable becoming a coordinate on some opens only:

- one of its dimensions has another length there;
- it is named like a dimension there that it is not on alone, and it is a
  scalar or a data variable;
- one of its dimensions is named like a variable there that is not on it
  alone and is a scalar or a data variable (the root's scalar `t`, or its
  data variable `t` on `k`, leaves out every ancestor variable on `t`).

A farther ancestor's variable of the same name does not take the place of
one left out. A non-index coordinate named like a dimension it is not on is
merged in. With `include_ancestor_coords=False` the new root holds only its
own variables, as with `engine="zarr"`.

## `open_groups`

`xr.open_groups` returns a `dict` of one Dataset per group, for stores
whose groups do not align into a DataTree (`open_datatree` raises
`ValueError: group '/...' is not aligned with its parents` on those). Each
group is decoded on its own, as `open_datatree` decodes it, but nothing is
inherited, aligned or merged: no ancestor coordinates, so
`include_ancestor_coords` is not accepted. It takes the other keywords of
`open_datatree`, `lazy_indexes` included. The keys are those of
`engine="zarr"`: absolute paths (`"/"`, `"/VCP-12"`, ...), or, with a
`group=` (`"/"` too), paths relative to it, `"."` for the group itself.
With `group_filter=` the keys are the groups `open_datatree` would keep,
the matches and their ancestors, by absolute path; no match gives an empty
`dict`. A missing `group=` raises `KeyError` as for the other entry points
(`engine="zarr"` raises `GroupNotFoundError`, or `KeyError` on a plain store
opened with its defaults), and one that names an array raises `ValueError`
(see [Errors](errors.md#errors)).

```python
groups = xr.open_groups(session.store, engine="rustytree")
groups["/VCP-12/sweep_0"]
sub = xr.open_groups(session.store, engine="rustytree", group="/VCP-12")
sorted(sub)  # ['.', 'sweep_0', 'sweep_1', ...]
```

:::{warning}
An xarray limitation, with every engine (`engine="zarr"` included):
`xr.open_groups(chunks=...)` gives same-named variables of different groups
the same dask name, so computing them together (`dask.compute(a, b)`, or one
graph holding both) returns the first one's values for both. Open without
`chunks` and chunk each Dataset afterwards, which names each group's arrays
apart, or use `xr.open_datatree(chunks=...)`.
:::

`ds.chunk()` with no
argument puts each variable in one dask block. To give each data variable
its own stored chunks, the dask chunks `open_groups(chunks={})` gives it,
chunk it by its `encoding["preferred_chunks"]` (a variable without them
gets one block; a 0-d variable stays as it is, as with `chunks={}`):

```python
def chunk_as_stored(ds):
    return ds.assign({name: var.chunk(var.encoding.get("preferred_chunks", {}))
                      for name, var in ds.data_vars.items()})

groups = {path: chunk_as_stored(ds) for path, ds in
          xr.open_groups(session.store, engine="rustytree").items()}
```

This chunks data variables only. Dimension coordinates are not chunked
(`chunks={}` does not chunk them either); other coordinates stay lazy, not
dask arrays, where `chunks={}` would chunk them too.

## Edge cases: `group=` paths and backslashes

A literal `group=` is normalised as `engine="zarr"` normalises it
(zarr-python's `normalize_path`): a backslash is a separator, so
`group="a\\b"` opens `/a/b`; leading, trailing and repeated slashes are
dropped; a `.` or `..` segment raises `ValueError`. `xr.open_datatree`
and `xr.open_groups` first join the group onto `/` as xarray does, which drops a `.`
segment, so `open_datatree(group="a/./b")` opens `/a/b` where
`open_dataset(group="a/./b")` raises, as with `engine="zarr"`. One
deliberate difference: a group made only of separators other than `""`
and `"/"` (`"\\"`, `"/\\"`, `"\\\\"`) opens the root, while on a store
with consolidated metadata `engine="zarr"` raises `KeyError` for these
(and for `"//"` in `open_dataset`) through a zarr-python lookup quirk.
As a backslash is a separator, a node whose name holds one cannot be
selected with `group=`.

**A backslash in a node name.** zarr-python's group API cannot create one, so
only a store written by another tool, or renamed on disk, holds one. On a
store without consolidated metadata, a full-tree open with rustytree lists
the node under its own name (`/a\b`) with its data, and `group_filter=`
matches it (`group_filter="/a\\b"`). `engine="zarr"` differs, and on purpose
rustytree does not copy it (#183):

- with no nested `a/b` beside it, `engine="zarr"` leaves the node out, with
  a warning;
- with a nested `a/b` beside it, the whole open raises `KeyError: 'b'`.

:::{warning}
Do not write such a tree back with `to_zarr`: the backslash is read as a
separator, so `/a\b` is saved as `/a/b`. If the tree also holds a real
`/a/b`, both are written into that one group, which keeps the real node's
attributes. With no error, a variable of the same name keeps only the real
node's values, and one that only `/a\b` holds ends up in `/a/b`. If the two
nodes give a dimension different sizes, `to_zarr` raises `ValueError` when
they also share a variable name along it; otherwise it succeeds, and the
written store then fails to open.
:::

On a store whose root
holds consolidated metadata the tree is the map's, as with
`engine="zarr"` (#199): for a group `x` renamed on disk to `a\b` beside a
nested `a/b`, then consolidated with `zarr.consolidate_metadata`, both
engines open `/`, `/a`, `/a/b` and a `/b` that only the map holds (#183).
