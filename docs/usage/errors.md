# Errors

| Condition | Error |
|---|---|
| `group=` literal path not present in the store | `KeyError` |
| `group=` literal path that names a Zarr v3 array, or an open of the root (no `group=`, `"/"`, `group_filter=`) of a store whose root is one, from every entry point, on local, `s3://` and icechunk stores (#191) | `ValueError: group '/a/v' is an array, not a group` (zarr-python's `ContainsArrayError` is a `ValueError` too). A Zarr v2 array there is a `KeyError`, as a missing group |
| Another group that an open of a plain store reads and that is a Zarr v3 array: one that a group's own out-of-date consolidated metadata names as a group (`open_datatree` and `open_groups` of a group above that one), or an array with a group stored below it (`open_datatree(group="/v/x")` with the array `/v`, unless `include_ancestor_coords=False`) (#191) | The same `ValueError`, naming the array's path; other opens succeed |
| `group=` literal path not in the consolidated metadata of a store whose root has some (`consolidated` omitted) | `KeyError: group /g is not in the consolidated metadata of /; pass consolidated=False to read the store` |
| A root `zarr.json` the store fails to serve for another reason than a missing key or a refused permission, on an open of a group below the root (`consolidated` omitted) | `RuntimeError: failed to read the consolidated metadata of /: ...` |
| A key of the root's consolidated metadata holding an empty, `.` or `..` name (`g/..`), on an open that takes the children of the group it names a child of (`open_dataset`, `open_groups` or `open_datatree`, with or without ancestors, of `/g`; a tree or groups open of a group above it; `consolidated` omitted) | ``RuntimeError: failed to list arrays in /g: invalid node path invalid node name `..` in 'g/..'`` (`child groups` for a tree or groups open); other opens succeed |
| `s3://bucket/prefix` with no Zarr group at `prefix` (or at `group=` below it) | `KeyError` naming the missing object, `s3://bucket/prefix/zarr.json` |
| `s3://` URL whose prefix an object key path cannot hold (`a//b`, a `.` or `..` segment, an ASCII control character) | `ValueError` |
| `group=` with a `.` or `..` segment in `open_dataset`, or a `..` segment in `open_datatree` (as with `engine="zarr"`) | `ValueError` |
| `open_dataset(group_filter=...)` (a glob pattern) | `NotImplementedError` |
| `zarr_format=2` (any value other than 3) | `NotImplementedError` (rustytree reads Zarr v3 only) |
| `consolidated=True` | `NotImplementedError`: omit the keyword to use a store's consolidated metadata, or pass `consolidated=False` to read the store |
| Zarr v2 metadata (`.zgroup` / `.zarray`) reached by the walk | `NotImplementedError` naming the path |
| An array whose `rectilinear` (or zarrs's `rectangular`) chunk grid declares more than 33,554,432 (2**25) chunks along its axes together, counting each chunk a run-length run declares, also past the array's shape; or chunks along an axis that end past 2**64 - 1 (#219) | `ValueError` at open naming the array, the axis and the count (the array and the axis for chunks ending past 2**64 - 1), such as `array /g/v: its rectilinear chunk grid declares 1099511627776 chunks along axis 0, more than the 33554432 chunks rustytree lets zarrs list for one array ...`. zarrs lists every declared chunk when it opens an array, and such a grid made the process abort; `engine="zarr"` lists them too and raises `MemoryError` on the largest |
| Arrays that each pass the bound above but whose `rectilinear` (or `rectangular`) chunk grids declare more than 33,554,432 (2**25) chunks together, over every array the open builds: those of the groups it opens; with `open_datatree(group=)`, of the ancestors it merges; those `drop_variables=` names; and those of groups that `group_filter=` drops only after the walk: any group, for a relative pattern or one with `?` or `[` (an absolute pattern whose only wildcard is `*` leaves out first only the groups whose path cannot lead to a match: with `/*/x`, a group `/h` that has no `x` is still built and counts). A dimension given by one chunk size, and every `regular` grid, counts nothing (#226) | `ValueError` at open naming the array that crosses the total, such as `array /g/w: its chunk grid declares 20000000 chunks, 40000000 with the arrays opened before it, more than the 33554432 chunks rustytree lets zarrs list for all the arrays of one open ...`. `group=` helps only if the large arrays are in different groups; if one is in an ancestor of the group, `open_datatree` needs `include_ancestor_coords=False` too. Arrays of one group that are over the total together cannot be opened with rustytree. `engine="zarr"` has no such limit, and lists them all in memory |
| `s3://` URL with malformed `storage_options` (unknown key) | `ValueError` |
| `bytes` input that's not a valid icechunk session blob | `ValueError` |
| Local or `s3://` plain Zarr store holding a group or array whose name has an ASCII control character (tab, newline, ...), without consolidated metadata at the root (or with `consolidated=False`) | `RuntimeError` at open, naming the name (a `group=` name that does not exist is a `KeyError`, as above) |
| The same, with consolidated metadata at the root, and the node is or holds a dimension coordinate of its own (its 1-D self-named coordinate, read at open) | `ValueError` at open, naming the key the store cannot address; with `lazy_indexes=True` the open succeeds and the `ValueError` comes at load |
| The same, with consolidated metadata at the root, and no such coordinate | The open succeeds (the tree is `engine="zarr"`'s); reading the node's values raises `ValueError` naming the key |
| Filesystem / network I/O failure | `OSError` |
| Other Rust-side failure (catch-all) | `RuntimeError` |

Glob patterns that match no paths return a DataTree with just an
empty root node — empty match is valid for globs (mirrors xarray PR
#11302).
