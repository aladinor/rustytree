# Consolidated metadata

Where a plain Zarr v3 store's root holds consolidated metadata, rustytree uses it as
`engine="zarr"` does: with `consolidated` omitted, an open of the root reads the root's
`zarr.json` and nothing else but the chunks it pre-fetches. Metadata older than the store is
trusted, so after writing to the store in place pass `consolidated=False` to read what the
store holds (a group below the opened one with consolidated metadata of its own still uses
it). `consolidated=True` raises `NotImplementedError`, on an icechunk store too; icechunk stores
otherwise ignore `consolidated`.

```python
# After writing to a consolidated store in place (a new group, new
# attributes), read what the store holds, not the consolidated metadata.
tree = xr.open_datatree("store.zarr", engine="rustytree", consolidated=False)
```

## What an open reads

A plain Zarr v3 store can hold consolidated metadata: the root's
`zarr.json` (`DataTree.to_zarr(consolidated=True)`, xarray's default, or
`zarr.consolidate_metadata`) carries the metadata of every node below it.
rustytree uses it as `engine="zarr"` does (#199). With `consolidated`
omitted:

- An open of the root reads the root's `zarr.json` and nothing else but
  the chunks it pre-fetches: every group and array comes from that
  metadata, with no listing. An open of a group below the root
  (`group=`) reads the root's `zarr.json` first and takes the group and
  everything below it from there. A group the metadata does not hold
  raises `KeyError: group /g3 is not in the consolidated metadata of /;
  pass consolidated=False to read the store`.
- An `open_datatree(group=...)` that merges its ancestors' variables (the
  default, see [`group=` and `group_filter=`](groups.md#group-and-group_filter))
  walks the group's subtree and each ancestor in one call, and reads the root's `zarr.json` once for all of them: on a
  consolidated store every one comes from that read (one metadata request
  at any depth). On a store without
  consolidated metadata it reads each `zarr.json` once: the root's, each
  child's of each ancestor (a sibling's too, as only its metadata tells a
  group from an array, but nothing below a sibling), and each node's of
  the subtree. That is 26, 24 and 22 metadata requests for a group
  1, 2 and 3 deep in the 9-group store of
  `test_a_group_open_reads_the_root_once`.
- Any other open of a group below the root of a store without
  consolidated metadata at its root (`open_dataset(group=)`,
  `open_groups(group=)`, `open_datatree(group=, include_ancestor_coords=False)`)
  reads the root's `zarr.json` first, as zarr-python does. A root that is
  missing, does not parse, is not a Zarr v3 group, or that the credentials may not read (HTTP 403 or 401, a
  local file the process may not open) has no map to use, and the group is
  read from the store, as is one whose map zarrs cannot read;
  any other error reading it (a server error after the store's retries,
  any other refusal) fails the open with `RuntimeError: failed to read the
  consolidated metadata of /: ...`.
- **A `group=` open of a consolidated store reads and parses the root's
  whole `zarr.json`**, as zarr-python does, however small the group: its
  time and memory grow with the store's map. Only the nodes the open needs
  are built (the group's subtree and its ancestors' children; every other
  entry is parsed as JSON and skipped), and the map is let go before
  anything is decoded. For a store of 2,000 groups of 10 arrays (a root
  `zarr.json` of 8.9 MB), `open_dataset(group="/g1")` takes 0.028 s and
  peaks at 127 MiB in a fresh interpreter of 81 MiB (2.9 s and 195 MiB
  with `engine="zarr"`; release builds, 12-thread i7-9750H, local disk,
  median of 3 fresh processes, second open). Pass `consolidated=False` to read the group from
  the store instead. An entry the open does not need is not checked, so
  one zarrs could not read does not make the open ignore the map.

:::{warning}
**Consolidated metadata older than the store is trusted**, as by
`engine="zarr"`: the tree is the map's. A node added after the store was
consolidated is not in the tree, and a `group=` naming it raises the
`KeyError` above; a removed one is still there (its chunks read as the
fill value); shapes, data types, dimensions and attributes are the
map's.
:::

- `consolidated=False` opts out, as with `engine="zarr"`: the root's
  consolidated metadata is not read, the opened group's own is not used,
  and the store is listed and every node read from it. A group below it
  keeps the consolidated metadata of its own `zarr.json`, as with
  `engine="zarr"` (xarray writes consolidated metadata on the root only).
  On a consolidated store an
  `open_dataset()` of the root then sends 6 metadata requests (5 reads
  and a listing) and an `open_datatree()` 28 (an
  `open_datatree(group="/a/b/c")` sends 22, in the store above);
  zarr-python reads 5, 45 and 13 `zarr.json` for the same opens with
  `consolidated=False` (the last without the ancestors rustytree merges).
- `consolidated=True` raises `NotImplementedError` (see [Errors](errors.md#errors)):
  omit the keyword to use the consolidated metadata. icechunk stores ignore
  `consolidated`.

## Edge cases

With `consolidated` omitted:

- A store whose root has no consolidated metadata but a group has
  (`zarr.consolidate_metadata(path, path="g")`) is read node by node,
  except that the group takes its arrays from its map, its child
  groups are those the map names (each read from the store), and an open
  of that group (`group=`) takes its whole subtree from the map.
- A key of the map holding a name no node can have (empty, `.` or `..`:
  `g/..`, `g//w`, `../w`) is never read as a path. It fails, with zarrs's
  error (``RuntimeError: failed to list arrays in /g: invalid node path
  invalid node name `..` in 'g/..'``), only the opens that take the
  children of the group it names a child of: its names before the first
  such one (`/g` for `g/..` and `g/../w`, the root for `..`), by an
  `open_dataset`, `open_groups` or `open_datatree` (with or without the
  ancestors' coordinates) of that group, or a tree or groups open of a
  group above it. Every other open succeeds; the ancestors a default
  `open_datatree(group=)` merges leave the key out. `engine="zarr"` refuses
  the opens of that group for `g/..`,
  every open of the store for `g/../w`, and opens `g/` with a child named
  "".
