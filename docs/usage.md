# Usage

`rustytree` registers as a backend for `xr.open_datatree`,
`xr.open_groups` and `xr.open_dataset` via xarray's plugin discovery.
After install, `engine="rustytree"` is available with no further
configuration.

## Install

Install from PyPI (the distribution is `rustytree-xarray`, the import
name is `rustytree`):

```bash
pip install rustytree-xarray
```

icechunk is not a dependency. To open icechunk repositories, install it
too:

```bash
pip install rustytree-xarray "icechunk>=2.5,<2.6"
```

To build from source, see [Local setup](contributing.md#local-setup).

Check that xarray finds the engine:

```bash
python -c "import xarray as xr; assert 'rustytree' in xr.backends.list_engines()"
```

## Inputs

`engine="rustytree"` accepts these `filename_or_obj` shapes: a local path
(`str` or `pathlib.Path`) or `file://` URL, an `s3://` URL, an icechunk
`Session`, its `session.store`, or the serialized session `bytes`.

```python
import icechunk
import xarray as xr

# (a) Pre-opened icechunk Session — pass session.store. Same shape
#     as engine="zarr" against icechunk.
storage = icechunk.local_filesystem_storage("/path/to/repo")
repo = icechunk.Repository.open(storage)
session = repo.readonly_session("main")
dt = xr.open_datatree(session.store, engine="rustytree")

# (b) Local-FS icechunk repo by path — convenience for zero-credential
#     dev. Auto-detected via the `<root>/repo` + `<root>/snapshots/`
#     layout heuristic.
dt = xr.open_datatree("/path/to/repo", engine="rustytree", branch="main")

# (c) Vanilla Zarr v3 (path or s3:// URL). Zarr v2 metadata the walk
#     reaches is refused at open with NotImplementedError (a store whose
#     root is a bare v2 array raises KeyError instead); use engine="zarr".
#     The path of an s3:// URL is the store's key prefix in the bucket,
#     used literally: "s3://bucket/a/é.zarr" reads the keys under
#     "a/é.zarr/". Node names are read as the keys zarr-python writes,
#     names starting with "__" included: as with engine="zarr", the array
#     "__values__" (xarray's name for a variable named None) reads as the
#     variable None.
dt = xr.open_datatree("s3://bucket/store.zarr", engine="rustytree",
                      storage_options={"region": "us-east-1"})

# (d) Pre-constructed icechunk Session object (not session.store).
dt = xr.open_datatree(session, engine="rustytree")
```

For remote icechunk repos (S3, GCS, Azure), construct the
`icechunk.Repository` and `Session` yourself and pass `session.store`
as in (a). rustytree does **not** auto-detect remote icechunk URLs —
the user controls the credentials, branch, and cache config via
icechunk's own API.

A plain (non-icechunk) Zarr store opens only from a local path (bare or
`file://`) or an `s3://` URL. Other schemes, such as `gs://`, `az://` and
`https://`, raise `ValueError: unsupported URL scheme`. An icechunk
repository on another cloud opens through `session.store`.

For an `s3://` URL, `storage_options` takes these keys and no others:

| Key | Value |
|---|---|
| `region` | AWS region |
| `endpoint` | endpoint URL of an S3-compatible service |
| `access_key_id` | access key |
| `secret_access_key` | secret key |
| `session_token` | token of temporary credentials |
| `allow_http` | boolean; allow a plain `http://` endpoint |
| `skip_signature` (alias `anon`) | boolean; unsigned (anonymous) requests |

Other s3fs names, such as `key`, `secret` and `client_kwargs`, raise
`ValueError: unknown s3 storage option`. Credentials, region and endpoint
can also come from the environment (`AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION` or
`AWS_DEFAULT_REGION`, `AWS_ENDPOINT_URL`); `storage_options` overrides
them. `AWS_PROFILE` and the `~/.aws` files are not read.

## Data types

rustytree reads arrays of these Zarr v3 data types: `bool`, `int8` to
`int64`, `uint8` to `uint64`, `float32`, `float64`, and strings, of variable
length (`string`) or fixed length (numpy `<U`). CF times stored as numbers
with a `units` attribute, as xarray writes them, are arrays of these types.

Use `engine="zarr"` for a store with other types. On these:

| Data type | What happens |
|---|---|
| `float16`, `complex64`, `complex128` | the open succeeds; reading the values raises `NotImplementedError` |
| numpy `datetime64` and `timedelta64` stored as such, not as CF numbers | the open raises `TypeError` |
| fixed-length bytes (numpy `S`), raw bytes (numpy `V`), structured types | the open raises `RuntimeError` |

Where the open raises, one such array in any opened group is enough, and
naming it in `drop_variables` does not help.

## `group=` and `group_filter=`

`group=` selects an exact path (re-roots the tree) or `None` (root).
`group_filter=` applies a glob pattern across the whole hierarchy. The
two are **mutually exclusive** — passing both raises `ValueError`.

```python
# Literal subtree — Rust skips walking siblings/descendants outside
# this path. Leading slash is optional (we normalise). `group=` is an
# exact path: a name that literally contains *, ?, or [ is matched
# verbatim, not as a glob.
dt = xr.open_datatree(session.store, engine="rustytree",
                      group="/VCP-12")

# Glob via `group_filter=` (xarray PR #11302 semantics, PurePosixPath.match):
#   *  zero or more non-slash chars
#   ?  one char
#   [...]  character class
# Matched paths plus their ancestors are kept so the result tree is
# well-formed.
dt = xr.open_datatree(session.store, engine="rustytree",
                      group_filter="/*/sweep_0")   # one sweep per VCP
dt = xr.open_datatree(session.store, engine="rustytree",
                      group_filter="*/sweep_[01]")  # sweep_0 and sweep_1
```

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

Do not write such a tree back with `to_zarr`: the backslash is read as a
separator, so `/a\b` is saved as `/a/b`. If the tree also holds a real
`/a/b`, both are written into that one group, which keeps the real node's
attributes. With no error, a variable of the same name keeps only the real
node's values, and one that only `/a\b` holds ends up in `/a/b`. If the two
nodes give a dimension different sizes, `to_zarr` raises `ValueError` when
they also share a variable name along it; otherwise it succeeds, and the
written store then fails to open.

On a store whose root
holds consolidated metadata the tree is the map's, as with
`engine="zarr"` (#199): for a group `x` renamed on disk to `a\b` beside a
nested `a/b`, then consolidated with `zarr.consolidate_metadata`, both
engines open `/`, `/a`, `/a/b` and a `/b` that only the map holds (before
#199 rustytree raised `KeyError` there, #183).

**Ancestor variables on a `group=` root.** Unlike `engine="zarr"`, an
`xr.open_datatree` with a literal `group=` merges the variables of the
group's ancestors onto the new root, unless `include_ancestor_coords=False`:
their coordinates, as the full tree's
`dt[group].to_dataset(inherit="all_coords")` has them, and their data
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

`xr.open_dataset` accepts only a literal `group=` — a single Dataset is
the wrong return shape for a multi-match glob. Passing `group_filter=`
to `open_dataset` raises `NotImplementedError` pointing at
`open_datatree`.

## Consolidated metadata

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
  default, see above) walks the group's subtree and each ancestor in one
  call, and reads the root's `zarr.json` once for all of them: on a
  consolidated store every one comes from that read (one metadata request
  at any depth, where the walk before #199 sent 24, 23 and 22 for a group
  1, 2 and 3 deep in the 9-group store of
  `test_a_group_open_reads_the_root_once`). On a store without
  consolidated metadata it reads each `zarr.json` once: the root's, each
  child's of each ancestor (a sibling's too, as only its metadata tells a
  group from an array, but nothing below a sibling), and each node's of
  the subtree. That is 26, 24 and 22 metadata requests in that store,
  where it sent 27, 26 and 25 before #200, reading the group's
  `zarr.json` and each ancestor's below the root twice.
- Any other open of a group below the root of a store without
  consolidated metadata at its root (`open_dataset(group=)`,
  `open_groups(group=)`, `open_datatree(group=, include_ancestor_coords=False)`)
  reads the root's `zarr.json` first, as zarr-python does: one request
  more than before #199. A root that is missing, does not parse, is not a
  Zarr v3 group, or that the credentials may not read (HTTP 403 or 401, a
  local file the process may not open) has no map to use, and the group is
  read from the store as before, as is one whose map zarrs cannot read;
  any other error reading it (a server error after the store's retries,
  any other refusal) fails the open with `RuntimeError: failed to read the
  consolidated metadata of /: ...`, where the walk before #199, which did
  not read the root, opened the group.
- **A `group=` open of a consolidated store reads and parses the root's
  whole `zarr.json`**, as zarr-python does, however small the group: its
  time and memory grow with the store's map. Only the nodes the open needs
  are built (the group's subtree and its ancestors' children; every other
  entry is parsed as JSON and skipped), and the map is let go before
  anything is decoded. For a store of 2,000 groups of 10 arrays (a root
  `zarr.json` of 8.9 MB), `open_dataset(group="/g1")` takes 0.028 s and
  peaks at 127 MiB in a fresh interpreter of 81 MiB (0.0014 s and 110 MiB
  before #199, which read the group's own `zarr.json`; 2.9 s and 195 MiB
  with `engine="zarr"`; release builds, 12-thread i7-9750H, local disk,
  median of 3 fresh processes, second open). Pass `consolidated=False` to read the group from
  the store instead. An entry the open does not need is not checked, so
  one zarrs could not read does not make the open ignore the map.
- A key of the map holding a name no node can have (empty, `.` or `..`:
  `g/..`, `g//w`, `../w`) is never read as a path. It fails, with zarrs's
  error (``RuntimeError: failed to list arrays in /g: invalid node path
  invalid node name `..` in 'g/..'``), only the opens that take the
  children of the group it names a child of: its names before the first
  such one (`/g` for `g/..` and `g/../w`, the root for `..`), by an
  `open_dataset`, `open_groups` or `open_datatree` (with or without the
  ancestors' coordinates) of that group, or a tree or groups open of a
  group above it. Every other open succeeds; the ancestors a default
  `open_datatree(group=)` merges leave the key out. Before #199,
  `open_dataset`, `open_groups` and `open_datatree(include_ancestor_coords=False)`
  of `/g` opened (they read `/g` from the store), and every default
  `open_datatree(group=)`, of `/g` or of any other group, raised that
  error. `engine="zarr"` refuses the opens of that group for `g/..`,
  every open of the store for `g/../w`, and opens `g/` with a child named
  "".
- A store whose root has no consolidated metadata but a group has
  (`zarr.consolidate_metadata(path, path="g")`) is read node by node, as
  before, except that the group takes its arrays from its map, its child
  groups are those the map names (each read from the store), and an open
  of that group (`group=`) takes its whole subtree from the map.
- **Consolidated metadata older than the store is trusted**, as by
  `engine="zarr"`: the tree is the map's. A node added after the store was
  consolidated is not in the tree, and a `group=` naming it raises the
  `KeyError` above; a removed one is still there (its chunks read as the
  fill value); shapes, data types, dimensions and attributes are the
  map's. Before #199 the walk used the root's map only to name the root's
  direct children: it read each of them from the store and listed every group
  below them. So a group added below the first level was in its tree (a
  `/g1/new` added after consolidation was in the tree and is missing now),
  and a removed group failed the open (with `/g2` deleted, it raised
  `KeyError: not found: group /g2 not found in store`; now `/g2` opens from
  the map, its values the fill value).
- `consolidated=False` opts out, as with `engine="zarr"`: the root's
  consolidated metadata is not read, the opened group's own is not used,
  and the store is listed and every node read from it. A group below it
  keeps the consolidated metadata of its own `zarr.json`, as with
  `engine="zarr"` (xarray writes consolidated metadata on the root only).
  On a store without consolidated metadata it sends the requests it sent
  before #199. On a consolidated store it sends more than before, when the
  walk named the root's children from the map instead of listing the root: an
  `open_dataset()` of the root 6 metadata requests instead of 3 (5 reads
  and a listing) and an `open_datatree()` 28 instead of 27 (an
  `open_datatree(group="/a/b/c")` sends 22, as before: 25 between #199 and
  #200, in the store above);
  zarr-python reads 5, 45 and 13 `zarr.json` for the same opens with
  `consolidated=False` (the last without the ancestors rustytree merges).
- `consolidated=True` raises `NotImplementedError` (see [Errors](#errors)):
  omit the keyword to use the consolidated metadata. icechunk stores ignore
  `consolidated`.

```python
# After writing to a consolidated store in place (a new group, new
# attributes), read what the store holds, not the consolidated metadata.
tree = xr.open_datatree("store.zarr", engine="rustytree", consolidated=False)
```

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
(see [Errors](#errors)).

```python
groups = xr.open_groups(session.store, engine="rustytree")
groups["/VCP-12/sweep_0"]
sub = xr.open_groups(session.store, engine="rustytree", group="/VCP-12")
sorted(sub)  # ['.', 'sweep_0', 'sweep_1', ...]
```

An xarray limitation, with every engine (`engine="zarr"` included):
`xr.open_groups(chunks=...)` gives same-named variables of different groups
the same dask name, so computing them together (`dask.compute(a, b)`, or one
graph holding both) returns the first one's values for both. Open without
`chunks` and chunk each Dataset afterwards, which names each group's arrays
apart, or use `xr.open_datatree(chunks=...)`. `ds.chunk()` with no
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

## Lazy reads

Variables come back as `LazilyIndexedArray(RustyBackendArray)` —
chunks are not fetched until xarray asks for them (e.g.
`ds.foo.values`, `ds.compute()`, indexing, dask scheduling). The
exception: 1-D self-named dim coords are **eagerly** fetched during
the walk (the eager-fetch step) so xarray's `_maybe_create_default_indexes`
doesn't fan out N serial chunk reads on open. With `lazy_indexes=True`
(below) the coordinates skip that step and are not read at open
(except, on a tree open, a child group's own copy of an ancestor's
coordinate, see below). A variable named in `drop_variables`, and every
variable of a group that `group_filter` leaves out, is never fetched. A
one-shot iterable (a generator, `iter(list)`, `map`) given as
`drop_variables` drops its names in every group of a tree open, unlike
`engine="zarr"` and earlier releases, which drop them only in the first
group. (The walk decides which groups `group_filter` keeps as
`PurePosixPath.match` does on Python 3.14; Python 3.12 matches a few relative
patterns differently, for example one with `**` or one whose first segment is
a character class. There a group that the filter leaves out can still have
its coordinates fetched, and a group that Python 3.12's filter keeps but the
walk's matcher does not, for example `/sweep_0` for `**/sweep_0`, is not
pre-fetched by the walk, so xarray reads its coordinates at open.)

**What a read fetches.** A read fetches only the chunks that hold a
selected element, and allocates only the result. A slice reads the chunks
it overlaps. A stepped slice (`isel(t=slice(None, None, 24))`, `thin`) and
a list of positions (`isel(t=[0, 63])`, a boolean mask, `.sel` with a list
of labels) read only the chunks that hold a selected position, not the
ones between them (#118, #162); lists on several dimensions select every
combination of their positions, as `engine="zarr"` does. Of a sharded
array whose only codec is `sharding_indexed`, a read of part of a shard
reads the shard's index and then only the inner chunks that hold a
selected position, nearby ones joined into one request, as zarr-python
does; a shard with a selected position in every inner chunk is read whole,
with one request. A pointwise selection (`isel(t=xr.Variable("p", [1, 20]),
y=xr.Variable("p", [0, 15]))`, `.sel(..., method="nearest")` with
`DataArray` indexers, indexers of two or more dimensions) reads only the
chunks, and of a sharded array only the inner chunks, that hold a point,
as zarr-python's `vindex` does, and allocates an output of the points
alone (#176). An
indexer that shares no dimension with another one (a list on one
dimension, a slice, a scalar) is read as above, along its own dimension. On a
`chunks=` open, dask reads a list or pointwise selection by reading each
dask chunk that holds a selected position whole, one backend read each,
and picking the positions from it, with either engine; the dask chunks
between are not read.

Variable-length string variables (Zarr v3 `string`) are declared as numpy
2's `StringDType`, with `encoding["dtype"]` set to it, as `engine="zarr"`
declares them on xarray 2026.9, and they stay lazy: no chunk of one is read
at open, whether or not `cftime` is installed, except a self-named 1-D one
on a default open, whose index needs its values. Reads return `StringDType`
arrays. Earlier releases declared them `object` and read them at open.

## CF time decoding

CF times are decoded by xarray's own coders, as with `engine="zarr"`, with
one difference in the default. Where you ask for default time decoding
(`decode_times` not given, `True`, or `None` on `xr.open_*`), rustytree
passes xarray `xr.coders.CFDatetimeCoder(infer_dtype="metadata")` instead
of xarray's default `CFDatetimeCoder()` (`infer_dtype="data"`). xarray then
infers each CF time variable's decoded dtype from its `units`, `calendar`,
`use_cftime` and `time_unit` instead of reading its first and last values,
so an open reads no chunk of an ordinary time variable; on a remote tree
with hundreds of time variables those reads were most of an open's time.
This is why rustytree needs xarray 2026.12.0 or later, the first release
with `infer_dtype`.

What rustytree passes to xarray for each form of `decode_times`:

| `decode_times` | Passed to xarray |
|---|---|
| not given, `True`, or `None` (which `xr.open_*` turns into the default) | `CFDatetimeCoder(use_cftime=use_cftime, infer_dtype="metadata")` and `use_cftime=None`; a `decode_timedelta` left unset becomes `CFTimedeltaCoder()` |
| `False`, or `decode_cf=False` | unchanged: no time decoding |
| a `CFDatetimeCoder` you made | unchanged, its `infer_dtype` included (`"data"` unless you set it) |
| a per-variable mapping (`{"time": True, ...}`) | each variable's entry by the rows above, with `use_cftime` and `decode_timedelta` taken per variable too and the default for a variable the mapping does not name; an empty mapping (`{}`) too, so every variable gets the default; as xarray does for an empty mapping, a bounds variable then does not take its time variable's `units` |

- `use_cftime=` on its own, which xarray deprecates in favour of
  `CFDatetimeCoder(use_cftime=...)`, goes into the coder. xarray's
  `FutureWarning` about it, with the same text, is issued once per
  `open_dataset` or `open_datatree` call, at your line. This differs from
  `engine="zarr"` on purpose: xarray issues it once for every variable it
  decodes, time or not, so under an "always" filter `engine="zarr"` gives
  one per variable where rustytree gives one per open. rustytree decides
  it from the arguments, before reading the store, so it also warns where
  xarray decodes no variable with the keyword and stays silent (an empty
  group, every variable dropped, a `use_cftime` mapping naming no variable
  of the opened group, an open that then fails). With a warning filter
  that turns `FutureWarning` into an error, such an open raises. An open
  that decodes a CF time variable prints the warning again when the same
  line opens again.
- `CFTimedeltaCoder()` is what xarray uses beside `decode_times=True`.
  Beside a `CFDatetimeCoder` xarray would decode timedeltas at the coder's
  `time_unit` (`ns`) instead, so a timedelta stored with a `dtype` attribute
  such as `"timedelta64[s]"` stays `timedelta64[s]`, as on a default
  `engine="zarr"` open. (`engine="zarr"` given
  `decode_times=CFDatetimeCoder(infer_dtype="metadata")` alone gives
  `timedelta64[ns]` there.)
- To get xarray's default inference back, pass
  `decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data")`, with any
  `use_cftime` and `time_unit` you need inside it. There is no other
  switch. A coder you pass is used as given, so
  `CFDatetimeCoder(time_unit="s")` reads the first and last values of each
  time variable at open; add `infer_dtype="metadata"` to avoid that.

**Where metadata cannot decide**, xarray reads the first and last values,
as with `"data"`: with `use_cftime` unset and a standard calendar, when
dates near the reference date need cftime (a reference date
`datetime64[ns]` cannot hold, such as `days since 0001-01-01`, or one
before 1582-10-15), and when decoding dates near the reference date fails
(`days since 2262-04-11`, whose next day is past `datetime64[ns]`). Such a
variable is read at open, also with `lazy_indexes=True`. A zero-length
one has no values to read, so with cftime installed xarray's decode raises
`ValueError` ("unable to decode time units ... with 'the default
calendar'") at open, on a lazy open too, and the open of the whole tree
fails, as on `engine="zarr"` (an array created empty to be appended to,
with `days since 0001-01-01`). Pass
`decode_times=xr.coders.CFDatetimeCoder(use_cftime=True,
infer_dtype="metadata")`, which decodes every CF time variable to cftime
dates, or `decode_times=False`.

**Warnings for an ambiguous reference date.** For a reference date such as
`days since 1-1-1`, which xarray reads as year 1 and warns about
(`SerializationWarning: Ambiguous reference date string`), you see that
warning several times per time variable under Python's default warning
filters: from xarray's metadata inference, from the read of the first and
last values that follows, as metadata cannot decide such a reference date,
and once more for a time variable that is a dimension coordinate, when its
index is built. xarray's time decoding enters
`warnings.catch_warnings()` between them, which resets Python's
once-per-location record, so they are not deduplicated: expect two to three per time variable, 80 to 120 on a tree
with 40 of them. `engine="zarr"` given
`decode_times=CFDatetimeCoder(infer_dtype="metadata")` prints about the
same; rustytree does not filter xarray's warnings. With
`decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data")`, xarray's
default inference, an open prints about one per dimension coordinate, as
earlier releases did on a default open, and reads the first and last
values of every CF time variable at open. Writing the reference date in
full (`days since 0001-01-01`) avoids this warning.

A second warning of xarray's repeats the same way when the dates
themselves need cftime (dates in year 1, say), with the reference date
written in full or not: `SerializationWarning: Unable to decode time axis
into full numpy.datetime64 objects, continuing using cftime.datetime
objects instead`, once or twice per time variable. Dates that fit
`datetime64[ns]` after such a reference date give no such warning.

**Groups of one layout.** An `open_datatree` of more than one group runs
xarray's decode once per group layout (same variable names, dtypes,
dimension names, attributes and codecs) and replays it for the other
groups of that layout (see *Decode plans* in `docs/architecture.md`). The
tree is the same. A warning xarray issues from its CF decode of a group
(not while it decodes values) is then issued for the first group of each
such layout only: with a reference date metadata can decide, for example
`days since 1-1-1` with `CFDatetimeCoder(time_unit="s",
infer_dtype="metadata")`, the open warns once per layout instead of once
per group, and each read still warns. A layout whose time dtype xarray reads
from values (the cases above where metadata cannot decide, and a coder with
`infer_dtype="data"`) is decoded group by group, so the warnings described
above for default decoding are unchanged. Warnings issued when a variable or
a group Dataset is constructed (such as xarray's "Duplicate dimension names")
still come for every group, from other lines of code than on earlier
releases, so the number of copies shown can differ (see *Decode plans* in
`docs/architecture.md`).

**Values that need another dtype** than the one inferred raise
`ValueError` when they are decoded (`time values with units 'days since
2000-01-01' decode to object, not to datetime64[ns] as inferred from
metadata. Open the dataset with
decode_times=CFDatetimeCoder(infer_dtype='data'), ...`): a date that does
not fit `datetime64[ns]` after a reference date that does (`days since
2000-01-01` with a value of 400000, a date in 3095, which xarray's default
inference decodes to cftime dates), or, with a coarser `time_unit` and
`infer_dtype="metadata"` in a coder you pass, float values with fractions
finer than it. A dimension coordinate is decoded when a default open
builds its index, so the open raises; with `lazy_indexes=True`, and for
every other variable, the first read raises. Open such data with
`decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data")`, or with
`use_cftime=True` or a coarser `time_unit` in the coder.

## Encoding

Each variable's `encoding` holds what `engine="zarr"` reports for it, so
`to_zarr` to a Zarr v3 store writes the source's codecs, fill values and
shards (for a Zarr v2 store, see *Writing* below):

- `chunks` and `preferred_chunks`; `dtype` for a variable-length string;
  and the CF keys xarray's decoding moves there (`_FillValue`,
  `scale_factor`, `add_offset`, `units`, `calendar`, `dtype`).
- `compressors`, `filters`, `serializer`, `shards` and `fill_value`, as
  zarr-python's own objects (for example `(ZstdCodec(level=3,
  checksum=True),)`, `BytesCodec(endian='little')`, `np.float32(nan)`), equal
  to those of `engine="zarr"` (#128). Earlier releases left these five out,
  so `to_zarr` used xarray's default codecs.
- For a sharded array, `chunks` is the inner chunk shape and `shards` the
  shard shape, as with `engine="zarr"`. Earlier releases gave the shard
  shape as `chunks`. `preferred_chunks` stays the shard shape, so
  `chunks={}` gives one dask chunk per shard, as before, and as
  `engine="zarr"` does.
- For an array whose chunk grid is not regular (a `rectilinear` grid,
  whose chunks along a dimension have different sizes), `chunks`,
  `preferred_chunks` and `shards` give per dimension an `int` where the
  chunks are regular in effect (all of one size but a last one no larger,
  such as `[4, 4, 2]`) and the tuple of the chunk sizes where they are not
  (`(4, 3, 1, 1, 1)`), as `engine="zarr"` does, so `chunks={}` gives one
  dask chunk per stored chunk (shard) (#204). Earlier releases gave the
  first chunk's shape, as if the grid were regular. xarray cannot write a
  rectilinear grid yet: `to_zarr` of such a variable raises xarray's
  `TypeError`, as from `engine="zarr"`. To write it with a regular grid,
  drop its `chunks` (and `shards`) from `encoding` and, if it was opened
  with dask chunks (`chunks={}` gives the stored, uneven ones), rechunk it
  to chunks of one size but a last one no larger first, such as
  `ds.chunk({"t": 4})`: xarray's `ValueError` "Zarr requires uniform chunk
  sizes except for final chunk" says so too. The codec keys are given for these arrays
  whatever the zarr config; `engine="zarr"` opens them only under
  `zarr.config.set({"array.rectilinear_chunks": True})`. A grid that
  declares more than 33,554,432 chunks along its axes together is refused
  with `ValueError`, and so is an open whose arrays on such grids declare
  more than that together (see [Errors](#errors), #219, #226).

The five keys come from zarr-python, which rustytree imports at the first
open that has an array (an open already imports it when `icechunk` is
installed, since `icechunk` imports it). zarr-python parses each distinct
codec setup once per process, whatever the shape and chunks of the arrays
that share it (sharded arrays on a `regular` grid share it only with the
same shard shape), and the variables share the resulting objects. They are
left out, with no warning, where they cannot be described:

- zarr-python is not installed (it is not a dependency of rustytree; xarray
  needs it for `to_zarr` anyway);
- zarr-python cannot parse an array's codecs, for example `packbits`, which
  rustytree reads and zarr-python does not know (`engine="zarr"` cannot open
  such an array at all).

The open succeeds and reads work in both cases. `to_zarr` then writes that
variable with xarray's defaults, unless you set its `encoding` yourself. A
Dataset or DataTree that holds the codec objects pickles like one opened
with `engine="zarr"`: unpickling it needs zarr-python.

**Writing.** With these keys a write behaves as it does after an
`engine="zarr"` open, which differs from earlier releases in these cases
(measured with xarray 2026.12 and zarr-python 3.4.2):

- `to_zarr(..., zarr_format=2)`, of a Dataset or a DataTree, raises
  `ValueError` (for example ``Zarr format 2 arrays do not support
  `serializer` `` or, for a sharded array, ``Zarr format 2 arrays can only
  be created with `shard_shape` set to `None` ``), because Zarr v2 arrays
  cannot take v3 codecs. So does `to_zarr(..., mode="a")` when it adds a new
  variable to an existing Zarr v2 store. Earlier releases wrote these with
  xarray's defaults. Drop the encoding first: `ds.drop_encoding()` for a
  Dataset, and for a DataTree
  `tree.map_over_datasets(lambda ds: ds.drop_encoding())`, which drops it on
  every node. (To keep the other keys, remove `compressors`, `filters`,
  `serializer`, `shards` and `fill_value` from each variable's `encoding`
  instead.)
- An `encoding=` argument of `to_zarr` replaces the whole encoding of each
  variable it names, as xarray always does, so those variables are written
  with the keys given there and xarray's defaults for the rest; every other
  variable is written with its source's codecs.
- `to_zarr` with `append_dim`, or `region`, onto an existing store keeps
  writing with the codecs that store already has, as before.
- `to_netcdf` (`netcdf4`, `h5netcdf` and `scipy` engines) ignores the five
  keys and the sharded `chunks`: the files are the same as before and as
  after an `engine="zarr"` open.

## Lazy indexes (`lazy_indexes=True`)

By default every dimension coordinate is read at open and indexed with a
`PandasIndex`. On a large tree (hundreds of groups) that is most of the
open time, although a session usually selects on one or two coordinates.
`lazy_indexes=True` opens without reading the dimension coordinates (with
two exceptions on a tree open, below: a child group's own copy of an
ancestor's coordinate, and, with the default `create_default_indexes=True`,
a shadowed coordinate), string ones included: a
vlen string coordinate stays
lazy like a numeric one and reports `StringDType` before and after its read,
as `engine="zarr"` and a default open do, with or without `chunks`.
Fixed-width (`<U`) string coordinates stay lazy too.

```python
import xarray as xr
import rustytree

dt = xr.open_datatree(session.store, engine="rustytree", lazy_indexes=True)
ds = xr.open_dataset(session.store, engine="rustytree",
                     group="/VCP-12/sweep_0", lazy_indexes=True)

ds.xindexes["azimuth"]                   # <LazyIndex 'azimuth' (not loaded)>
ds.sel(azimuth=90.0, method="nearest")   # reads azimuth, once
```

Each dimension coordinate gets a `rustytree.LazyIndex`. The coordinate is
read, once, the first time an operation needs real labels (`.sel`,
alignment, `concat`, `ds.indexes`, `ds["x"].values`, or using the labels of
a selection of it). The `PandasIndex` the `LazyIndex` stands for is built
from that read when an index operation first needs it (`.sel`, alignment,
`concat`, `ds.indexes`; `LazyIndex.materialize()`), and reused from then
on. So `LazyIndex.loaded` says whether that index was built, not whether
the coordinate was read: after `ds["x"].values` alone it is still `False`,
and building the index later reads nothing more. Opening, `repr`
(text and HTML), `sizes`, `nbytes`, `.isel` (except a dask indexer, below),
`copy` (shallow and deep), `chunk()`, `open_dataset(chunks={})`, pickling
and renames that leave the coordinate alone read nothing. The coordinate
read once is shared by the Dataset, its copies, the index, every node that
inherits it and every selection of it: a coordinate inherited through the
tree is one `LazyIndex` shared by the parent and every child, so it is read
once.

**Selections follow one rule.** A positional selection taken before the
read (`ds.isel(x=slice(1, 3))`, `ds.isel(x=[3, 0])`, `ds.isel(x=2)`,
`ds.thin(x=2)`, `ds["x"][::-1]`, a multi-dimensional key, and a selection
of a selection) reads nothing at the selection. It never reads its own
range: it remembers the coordinate and the positions it selects, and when
its labels are first needed the whole coordinate is read, once (the same
read the coordinate and every other selection of it share), and the
selection is taken from those labels in memory, as a default open selects
from its in-memory index. Using the coordinate or another selection
afterwards reads nothing more, in either order. So after the read the
values, dtype, index type and `.sel` results of the coordinate and of every
selection of it are a default open's, for every dtype and decoding option.
A slice that keeps every label (which xarray takes internally in `rolling`
and `cumulative`) is the coordinate itself. The cost: the first use of a
slice of an unread coordinate reads the whole coordinate (once), not only
the selected range; coordinates are 1-D, and a default open reads every one
of them at open.

The one key that reads the coordinate at the selection is a dask (or other
non-numpy) array indexer, for example on an `open_dataset(chunks={})`
open: the positions it selects are known only by computing it, and a
default open computes it against its in-memory labels. It reads the whole
coordinate (the shared read) and selects in memory, and the index it keeps,
if any, is built from that read. Every other key reads nothing at the
selection. An out-of-range integer raises `IndexError` at the selection, as
on a default open, without a read.

A selection that keeps no label reads nothing, whatever its kind: an empty
slice of any step (such as `ds.isel(x=slice(1, 3, -1))`), an empty list, an
all-`False` mask, or any other array of size 0 of any number of dimensions
(such as `xr.Variable(("a", "b"), np.zeros((0, 2), int))`), including a
dask array whose shape is known. A dask indexer of unknown (NaN) length,
such as the result of boolean indexing a dask array, still reads, since
whether it is empty is known only by computing it.

**The dtype before the read.** Until the coordinate is read, it and its
selections report the dtype CF decoding declared at open (see
[CF time decoding](#cf-time-decoding)), and an empty selection used before
the read is built from it: an empty `CFTimeIndex` for a coordinate declared
to decode to cftime dates (a non-standard calendar such as `noleap` or
`360_day`, `use_cftime=True`, or dates that need cftime), an empty
`DatetimeIndex` for one declared `datetime64`. Once the coordinate is read,
everything reports the read labels, an empty selection taken before the
read (and its index) included. For most coordinates the declared dtype is
a default open's dtype. It differs where xarray decides the decoded dtype
from more stored values than were read at open:

- A CF datetime whose dtype xarray inferred from its first and last values
  (with a `CFDatetimeCoder` you pass, whose `infer_dtype` is `"data"` unless
  you set it, or where metadata cannot decide) when a value between them
  needs another dtype: a date that needs cftime in a standard calendar, or a
  fraction finer than `time_unit`. Float values `[0, 1.5, 2, 3]` with
  `units="seconds since 2000-01-01"` and
  `decode_times=xr.coders.CFDatetimeCoder(time_unit="s")` report
  `datetime64[s]` before the read, where a default open reports
  `datetime64[ms]`.
- A CF timedelta decoded with a `time_unit` coarser than its values need
  (`units="seconds"`,
  `decode_timedelta=xr.coders.CFTimedeltaCoder(time_unit="s")` with
  `decode_via_units=True` or a `dtype` attribute such as `timedelta64[s]`,
  float values `[0, 1, 2, 3.5]`): it reports `timedelta64[s]` before the
  read and `timedelta64[ms]` after it.

With default time decoding a CF datetime's dtype is inferred from metadata,
and values that need another dtype raise `ValueError` at the read instead
of reporting it (see [CF time decoding](#cf-time-decoding)).

**Decoding that fails.** A coordinate whose decode fails on a default open
at open (dates that need cftime where cftime is not installed, or with
`use_cftime=False`) opens lazily wherever the declared dtype does not need
the values, as for `days since 2000-01-01` with a date in 3095: the lazy
open then raises the default open's exception (`ImportError` without
cftime, `OutOfBoundsTimedelta` with `use_cftime=False`, and the
`ValueError` above with cftime installed and default time decoding) at the
first operation that reads the coordinate, the use of any selection of it
included. In the other cases that need cftime
where it is not installed (a non-standard calendar such as `noleap`, or a
reference date `datetime64` cannot hold), deciding the dtype itself needs
cftime, so the lazy open fails at open with the default open's exception.

The keyword works on
`xr.open_datatree` (including a literal `group=` subtree open), on
`xr.open_groups` and on `xr.open_dataset`. The default
(`lazy_indexes=False`) is unchanged.

**Pass `create_default_indexes=False` with it.** `create_default_indexes`
is an xarray keyword of `xr.open_datatree`, `xr.open_groups` and
`xr.open_dataset` (default
`True`). After the backend returns, xarray goes over every group and gives
each 1-D dimension coordinate that has no index yet a default
`PandasIndex`. With `lazy_indexes=True` the backend has already given
every such coordinate its `LazyIndex`, except a shadowed one (below). So
that pass changes nothing else, but it still costs time, because xarray
rebuilds every group, and the tree, to run it. Skipping it gives the same
tree, unless a coordinate is shadowed:

```python
dt = xr.open_datatree(session.store, engine="rustytree",
                      lazy_indexes=True, create_default_indexes=False)
```

It has the same `LazyIndex` objects on the same coordinates, the same
inherited coordinates and the same variables, and `.sel` gives the same
results. Measured on 2026-12-01 against `s3://nexrad-arco/KLOT` (185
groups, anonymous, from a laptop; fresh processes, 3 with the keyword and
5 without, each doing one first open and three repeat opens of one
`session.store`; medians): a repeat open took 0.399 s with the keyword and
0.535 s without it (build not recorded; network-bound). On a local
185-group store with KLOT's layout, in a release build: 0.404 s against
0.525 s.

Do not pass it without `lazy_indexes=True` unless you want no indexes at
all. On a default open it leaves every dimension coordinate without an
index: `ds.xindexes` is empty, and a child group no longer inherits its
ancestors' coordinates, because a DataTree inherits only indexed
coordinates (in a tree shaped like KLOT, a sweep then has no `vcp_time`
coordinate). It does not save the reads either: a default open still reads
every dimension coordinate at open, for the indexes it then does not
build.

**A descendant variable named like an ancestor's dimension coordinate.**
When a group holds its own variable `time` on other dimensions than
`("time",)` (a data variable, scalar or not, or a non-index coordinate)
and an ancestor group has the dimension coordinate `time`, the ancestor's
coordinate is *shadowed*: a node's dataset view shows the inherited
`time`, not the group's own. xarray's default-index pass rebuilds each
group from that view, so an ancestor `time` that already had an index
when the pass ran would lose the group's own `time` from the tree. With
`lazy_indexes=True` the backend therefore leaves a shadowed coordinate as
`engine="zarr"` and a default open hold it before that pass: its unread
backend variable, with no index. The pass gives it a `PandasIndex`, which
reads it at open, and every node has the variables of `engine="zarr"`.
Every other coordinate keeps its unread `LazyIndex`. With
`create_default_indexes=False` (no pass) a shadowed coordinate stays
un-indexed and unread, as with `engine="zarr"`: a selection or a dask
chunk of it reads only its own range, and the groups below it do not
inherit it.

The same loss happens later, on every engine, `engine="zarr"` included,
once the ancestor's `time` is indexed: `chunks=` at open (xarray rebuilds
the chunked tree with `DataTree.from_dict` from each group's dataset view)
and any `map_over_datasets` on the tree drop the group's own `time`. This
is xarray behaviour, not rustytree's; rename one of the two variables if
you need both.

A few operations need the labels themselves and so read the coordinate
(once; later operations reuse that read): `ds.equals(other)` and
`Variable.equals` compare them, `dask.base.tokenize(ds)` hashes them, and
`ds.load()`, `ds.compute()` and `xr.load_dataset(...)` read them, so the
loaded result no longer depends on the store.

On a tree open, only coordinates stored once, at the level the children
inherit from, stay unread at open. A child group that stores its own copy of
an ancestor's dimension coordinate (for example a store written group by
group with `ds.to_zarr(group=...)` from Datasets that each carry it) has
both copies read at open, because `DataTree` checks that the child's
coordinate matches its parent's, which compares two different `LazyIndex`
objects by value. Those reads go one at a time through the lazy backend,
where the default open pre-fetches the coordinates during the walk. A
literal `group=` subtree open rooted at such a child does not read them: the
merge that brings the ancestors' variables onto the subtree root
(`include_ancestor_coords=True`, the default) runs before the lazy indexes
are attached, as on a default open, so it compares nothing and the child's
own coordinate wins.

**Read-only coordinates.** A lazily indexed coordinate is a real
`xarray.IndexVariable`, as on a default open, so it is read-only by
xarray's own rules: `ds["x"][0] = v` raises `TypeError`, and
`ds["x"].values[0] = v` (under pandas >= 3, see below),
`ds["x"].values = new` and `ds["x"].data = new` raise `ValueError`, before
and after the read, on the Dataset, its copies, a slice of it and every
node that inherits the coordinate. It is never turned into a dask array
(`Dataset.chunk`, `open_dataset(chunks=...)`).
To change the labels, assign new ones with `assign_coords`,
for example `ds.assign_coords(x=ds["x"].values * 2)` (the new coordinate
gets a `PandasIndex`), or convert with
`rustytree.to_pandas_indexes(ds)`, after which the coordinates behave
exactly as on a default open.

Read-only labels (`ds["x"].values[0] = v` raising `ValueError`) are
pandas >= 3 behaviour, as in xarray itself: pandas 3 makes index arrays
read-only. Under pandas 2 a write into `.values` of an index coordinate is
accepted on every engine (`engine="zarr"`, a default open and a lazy one):
it changes the labels in place, and a write through a copy (deep ones
included), a slice or a node that inherits the coordinate changes the
original Dataset's labels and index too. One difference from a default
open remains under pandas 2: after such a write through a deep copy
(`ds.copy(deep=True)` or `copy.deepcopy(ds)`), the copy's own index
(`copy.xindexes["x"]`) shows the written label on a lazy open, while on a
default open and on `engine="zarr"` it keeps the original label.
Converting with `rustytree.to_pandas_indexes(ds)` first, or running
pandas 3, avoids it. The other refusals above hold under pandas 2 as well.

**Limitation.** xarray groups indexes for alignment by their exact type.
A `LazyIndex`-indexed object aligns with a `PandasIndex`-indexed one (for
example a default open, or a Dataset built in memory) only when the labels
are equal; when a join is needed xarray raises
`AlignmentError: conflicting indexes`. For the same reason
`Dataset.identical` is `False` against a default open, while
`Dataset.equals` is `True`. Objects derived from one lazy open (slices,
selections, arithmetic results) all keep `LazyIndex`, so they align and
concat with each other.

The same rule catches two more operations:

- `Dataset.reindex` and `DataArray.reindex` to labels that differ from the
  current ones (a subset, new labels, `method="nearest"`, `fill_value`)
  raise `AlignmentError: conflicting indexes` even on a single lazily
  indexed object, because xarray builds a `PandasIndex` from the new
  labels. So does `reindex_like` against a `PandasIndex`-indexed object.
  Reindexing to the current labels, or `reindex_like` against an object
  from the same lazy open, works.
- `xr.concat` along the indexed dimension works when a lazily indexed
  object comes first (the result keeps a `LazyIndex`), but raises
  `AttributeError: 'LazyIndex' object has no attribute 'dim'` when a
  `PandasIndex`-indexed object comes first.

To combine with objects indexed elsewhere, or to reindex to new labels,
convert first:

```python
ds = rustytree.to_pandas_indexes(ds)  # reads every lazily indexed coordinate
```

`to_pandas_indexes` replaces every `LazyIndex` of a Dataset with its
`PandasIndex` and returns the Dataset unchanged when there is none.

The laziness lives in the coordinate's data object, a subclass of xarray's
internal `PandasIndexingAdapter`, under a subclass of `IndexVariable` (see
[`architecture.md`](architecture.md#lazy-indexes)). The feature is tested
with xarray 2026.12.0 and uses these non-public parts of xarray, all from
`xarray.core.indexing` unless named otherwise, so an xarray upgrade can
break it:

- `PandasIndexingAdapter`: subclassed, with its `array` slot and its
  `dtype`, `shape`, `nbytes`, `_in_memory`, `_index_get`, `__array__`,
  `transpose`, `copy`, `_repr_inline_` and `__repr__` overridden, its
  `_dtype` slot set, and its base `_index_get` (with `_convert_scalar`) used
  to select from read labels; its constructor builds every in-memory index;
- `xarray.IndexVariable` (subclassed), its `fastpath=True` constructor, and
  `Variable._data` and `Variable._in_memory`;
- `LazilyIndexedArray` (looked through to find the backend array's read
  dtype);
- `ExplicitlyIndexedNDArrayMixin` (with its `vindex`), `NumpyIndexingAdapter`,
  `MemoryCachedArray` and `CopyOnWriteArray` (the data of a scalar or
  multi-dimensional selection), and the `ExplicitIndexer`, `BasicIndexer`
  and `VectorizedIndexer` classes;
- the `Index` hooks `_copy` and `_repr_inline_`;
- the CF time decoding's move of a decoded coordinate's `units` into its
  `encoding` (read to predict cftime dates for an empty selection; if it
  changes, such a selection used before the read is a plain `pandas.Index`
  until the read, and nothing fails).

The selections do not depend on how xarray decodes CF times, since they
always take their labels from a decode of the whole coordinate.

## Session cache

Opening an icechunk `session.store` (or a `Session`) hands rustytree the
session's serialized bytes, which carry the snapshot id and storage
configuration but no fetched snapshot, manifests or connections. To avoid
fetching the snapshot again on every open, rustytree keeps the live Rust-side
sessions it builds in a process-wide cache keyed by those exact bytes:

- Opening the same session again in the same process reuses the live session,
  so the metadata walk skips the snapshot fetch and reuses warm connections and
  icechunk's asset cache. Reviving a pickled array handle (see below) goes
  through the same cache.
- Up to **8** sessions are kept; the least recently used one is dropped when a
  ninth is opened.
- Sessions with equal bytes share one live session. Separate
  `Repository.open` calls of the same snapshot usually serialize identically,
  but can differ (for example for a repository with several virtual chunk
  containers); each such session then gets its own entry and gains nothing
  from the cache, which stays bounded at 8 entries either way. Sessions taken
  from one already-open `Repository` object serialize identically, so opening
  the repository once and calling `readonly_session(...)` on it for each open
  keeps the cache effective, also for such repositories:

  ```python
  repo = icechunk.Repository.open(storage)  # open the repository once
  dt1 = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
  # same bytes as dt1's session, so this reuses its live session
  dt2 = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
  ```
- A different snapshot, branch tip or credentials configuration is a different
  entry, so a session opened with new credentials is never served from an old
  one. Refreshable credentials keep refreshing inside a cached session.
  rustytree only reads through cached sessions.
- Set the environment variable `RUSTYTREE_NO_SESSION_CACHE` (to any value) to
  bypass the cache: every open then builds a fresh session.
- Call `rustytree.clear_session_cache()` to drop every cached session. Arrays
  already opened keep their own reference to their session.

```python
import rustytree

dt1 = xr.open_datatree(session.store, engine="rustytree")  # fetches the snapshot
dt2 = xr.open_datatree(session.store, engine="rustytree")  # reuses the live session
rustytree.clear_session_cache()                             # next open starts cold
```

Like the tokio runtimes, cached sessions are not fork-safe: a process forked
after an open must not reuse them (use the `spawn` start-method, as below).

## Dask and `chunks`

Open without `chunks` (xarray's default, `chunks=None`). rustytree returns
no dask arrays itself: the variables come back lazy (see
[Lazy reads](#lazy-reads)) and are read when xarray asks for them. Add dask
after selecting, as below.

`chunks={}` asks xarray for one dask chunk per stored chunk: rustytree
reports each variable's stored chunks (the shard shape for a sharded array)
as its `preferred_chunks`, as `engine="zarr"` does. On a store with very
many small chunks along one dimension this is expensive at open, although
no data is read. Dask keeps a list of chunk sizes and a list of
chunk start offsets per dimension, for every variable, and builds them when
xarray creates the dask arrays, before any scheduler runs. The public KLOT
store (`s3://nexrad-arco/KLOT`) stores each moment with one scan per chunk:
`VCP-212/sweep_0/DBZH` has shape `(230198, 720, 1832)` and chunks
`(1, 720, 1832)`. With 230,198 chunks along `vcp_time` that is about 11 MB
per variable, repeated for every variable of every node. rustytree 0.5.3,
`main` and `engine="zarr"` behave the same.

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

A later run finished. On 2026-12-02, with `main` after #130 and
`lazy_indexes=True`, the full-tree `chunks={}` open took 21 s (build not
recorded), and the process held 6.5 GB once it returned (#136); its peak
was not recorded, and under a 3 GB cap it was killed. That is the same
growth of about 0.3 GB/s as
the runs above. The record does not say why the runs of 2026-11-30 did not
finish, nor which version, mode or memory figure the 13.9 GB run had. Eleven
pull requests were merged in between (#116 to #130); #130 only moved the
icechunk pin, and none of them is described as changing what a `chunks={}`
open builds. The 13.9 GB is unexplained.

To estimate the cost before opening, add up, over every variable, its number
of dask chunks along each dimension (a sum over dimensions, not a product).
Per unit of that sum the open takes about 0.15 to 0.2 µs (0.125 to 0.138 µs
in a release build on local disk, see below; the range above is from the run
whose build was not recorded) and the process holds about 48 bytes once the
open returns, the same with `engine="zarr"`.
That is the memory held, not a bound on the peak: on small stores (1.6
million dask chunks, 84 MB) the process peak during the open was no higher
than what it held, but at KLOT's size the peak was not measured and can be
higher. Do not size a machine for a `chunks={}` open of such a store; use
one of the two ways below. KLOT has 1,709 variables along `vcp_time` (of
2,309 in 185 nodes), with 135.9 million stored chunks along it in total,
which gives about 6.5 GB held and 20 to 27 s, as measured on 2026-12-02. A
computation then materialises the task graph of the arrays it touches, at
about 1 kB per task: computing all of `DBZH` opened with `chunks={}` builds
about 230,000 tasks, about 0.2 GB, before any data is read.

Dropping the tree does not give all of that memory back: dask keeps recent
chunk tuples in two private caches (`dask.utils._cumsum` and
`dask.utils._max`, 128 entries each) until they are evicted or the process
exits. The per-chunk figures were measured on 2026-12-19 with dask
2026.11.0, xarray 2026.12.0 and zarr 3.4.2 on small metadata-only stores,
and the KLOT counts were read from its metadata the same day. Their build
was not recorded; the time is dask's and xarray's, not set by the rustytree
build. Re-measured in a release build at 96ce70b (12-thread i7-9750H, local
disk, 10 variables of 80,000 or 160,000 chunks of 1, best of 3 opens with
`{}` less best of 3 with `{"t": 1000}`, one process per store), it was
0.125 to 0.138 µs per dask chunk with either engine.

Two ways to use dask on such a store:

**Select, then chunk.** Open without `chunks`, select what you need, and
call `.chunk()` on the selection. The dask arrays are then built for the
selection only.

```python
import xarray as xr

# No `chunks`: no dask arrays, and no variable is read yet.
dt = xr.open_datatree(session.store, engine="rustytree")

# The last 288 scans of every node with a `vcp_time` dimension, as dask
# arrays of 24 scans per dask chunk.
recent = dt.isel(vcp_time=slice(-288, None)).chunk({"vcp_time": 24})
```

On the full KLOT tree with xarray 2026.9.0 (2026-11-30, same laptop; build
not recorded; network-bound) this took 1.4 s and 0.30 GB of process memory,
and gave `DBZH` 12 dask chunks along time. Nothing is read until
`.compute()`, and on KLOT the selection of
one sweep is about 7.6 GB if fully computed, so compute a reduction or a
further selection rather than the whole thing.

**Group the stored chunks at open.** Pass `chunks={"<dim>": N}` for the
dimension with many small chunks. N is the dask chunk size along that
dimension; where the stored chunk along it is 1, as for `vcp_time` on KLOT,
each dask chunk covers N stored chunks. A sliced read still fetches only the
selected stored chunks: on KLOT, `isel(vcp_time=-1).compute()` on a
variable opened this way issued one backend read of one scan (5 MB).

```python
import xarray as xr

# 24 stored chunks per dask chunk along `vcp_time`. `lazy_indexes=True`
# matches the measured runs above.
dt = xr.open_datatree(
    session.store,
    engine="rustytree",
    lazy_indexes=True,
    chunks={"vcp_time": 24},
)

# Fetches one stored chunk (one scan, 5 MB on KLOT), not the 24 scans of
# its dask chunk.
dbzh = dt["VCP-212/sweep_0"]["DBZH"]
last = dbzh.isel(vcp_time=-1).compute()
```

On KLOT, xarray warns at this open: `The specified chunks separate the
stored chunks along dimension "vcp_time"`. The scan variables store one
scan per chunk, but the `vcp_time` coordinate itself has a stored chunk of
1,000,000, which `{"vcp_time": 24}` splits. The read is correct.

N trades task-graph size against memory per task: a larger N gives fewer
dask chunks, so a smaller graph and a cheaper open, and more memory for a
task that computes a whole dask chunk. On KLOT, N = 24 gives `DBZH` dask
chunks of 127 MB, close to dask's default `array.chunk-size` of 128 MiB,
and `chunks={"vcp_time": -1}` gives one dask chunk along time. Where the
stored chunk along the dimension is larger than 1, choose N as a whole
multiple of it, so that no dask chunk splits a stored chunk and xarray
raises no chunk-alignment warning.

`chunks="auto"`, or `chunks={"<dim>": "auto"}`, also keeps the graph small:
dask picks dask chunks near `array.chunk-size` (25 scans, 132 MB, for
`DBZH`). It is slower to open, because dask still works through the stored
chunks of every variable to choose them: on KLOT on 2026-12-19 (the versions
above, icechunk 2.5.0, same laptop; build not recorded; network-bound), a
full-tree open with `lazy_indexes=True` took 21.6 to 29.1 s with `"auto"`,
against 2.9 s with `{"vcp_time": 24}`. It also fails on variable-length
strings: when `"auto"`
applies to a dimension of a string variable that is still lazy after the
open (any but an index coordinate, and with `lazy_indexes=True` an index
coordinate too), dask raises `NotImplementedError: Can not use auto
rechunking with object dtype`, with `engine="zarr"` too. Prefer an explicit
N.

## Distributed compute (`dask.distributed` / Coiled)

rustytree-backed arrays are picklable, so they compute under a
`dask.distributed` cluster (`LocalCluster`, Coiled, …), not only the threaded
scheduler. When distributed serialises the task graph, each lazy chunk carries
the icechunk **session** it was opened from and re-opens the store on the worker.
rustytree stores icechunk's own `Session` bytes verbatim and adds **no**
credential handling of its own.

Lazy arrays of a vanilla local or `s3://` store are not picklable (pickling
one raises a `ValueError` that says so). A tree whose values are all in
memory, after `.load()`, pickles from any store, as with `engine="zarr"`.

Two requirements for a remote cluster:

- **Workers must use the `spawn` start-method** (the `dask.distributed` default).
  rustytree's threads are not fork-safe, so no read is safe in a process
  forked after an open. Forked right after the open, every read tried on a
  local store hung: several chunks, one chunk, and a shard read inner chunk by
  inner chunk or decoded whole. Which reads hang depends on when the fork
  comes and what the parent read before it (some small reads returned when
  forked 15 s later), so do not rely on any of them. Fork after an open is
  unsupported.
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

For a remote cluster, open the session with `from_env` (and make sure the
workers have credentials — forwarded env vars, an instance role, or a
refreshable callback), **not** static keys:

```python
import icechunk
import xarray as xr

# `from_env` => workers authenticate themselves; no secret is serialized.
storage = icechunk.s3_storage(bucket="my-bucket", prefix="",
                              region="us-east-1", from_env=True)
session = icechunk.Repository.open(storage).readonly_session("main")
dt = xr.open_datatree(session.store, engine="rustytree", chunks={})

# On a Coiled / distributed cluster this ships NO secret in the graph:
dt["VOL_A/sweep_0"].DBZH.mean().compute()
```

On a store with many small chunks along one dimension, use
`chunks={"<dim>": N}` in this open instead of `chunks={}` (see
[Dask and `chunks`](#dask-and-chunks)).

Static credentials still work (the secret is embedded in the graph, exactly as
icechunk does) — fine for a `LocalCluster` on your own machine, but avoid them on
a remote cluster.

## Errors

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
| An icechunk session whose bytes the icechunk crate in rustytree cannot decode, on an open or where a pickled array is reopened (a Dask worker): most likely the Python icechunk that made the session and the crate are of different versions, or the array was pickled by another rustytree version (#259) | `ValueError` naming the versions of rustytree, its icechunk crate and the installed Python icechunk, with the text of icechunk's own error as its `__cause__`. A value that error quotes from the session is shown as `<redacted>` unless it looks like a type or field name, since it could be a credential. Versions that differ but whose sessions decode open with no warning |
| Local or `s3://` plain Zarr store holding a group or array whose name has an ASCII control character (tab, newline, ...), without consolidated metadata at the root (or with `consolidated=False`) | `RuntimeError` at open, naming the name (a `group=` name that does not exist is a `KeyError`, as above) |
| The same, with consolidated metadata at the root, and the node is or holds a dimension coordinate of its own (its 1-D self-named coordinate, read at open) | `ValueError` at open, naming the key the store cannot address; with `lazy_indexes=True` the open succeeds and the `ValueError` comes at load |
| The same, with consolidated metadata at the root, and no such coordinate | The open succeeds (the tree is `engine="zarr"`'s); reading the node's values raises `ValueError` naming the key |
| Filesystem / network I/O failure | `OSError` |
| Other Rust-side failure (catch-all) | `RuntimeError` |

Glob patterns that match no paths return a DataTree with just an
empty root node — empty match is valid for globs (mirrors xarray PR
#11302).

## Performance

The win profile depends on backend and workload:

- **icechunk on S3**: dominant win on metadata. icechunk's snapshot
  is fetched once and parsed in Rust; the per-group Python `SyncMixin`
  + GIL ping-pong of `engine="zarr"` is gone. Headline KLOT
  cold-cache: full tree (107 nodes when measured; the store keeps
  growing, 185 nodes as of 2026-11-29) ≈ 2 s (release build); glob
  `/*/sweep_0` (15 nodes) ≈ 1.4 s (build not recorded). `engine="zarr"` on
  the same workload is ~50 s. All three are network-bound.

- **vanilla Zarr v3 on object storage**: discovery walk runs
  concurrently in async; `engine="zarr"`'s sequential per-group open
  is the bottleneck we collapse.

- **Lazy chunk reads** (post-open data fetches) release the GIL, so
  concurrent loads from a thread pool overlap. One read that touches
  several chunks (`ds["x"].isel(time=slice(0, 64)).values`) fetches and
  decodes them in parallel on rustytree's runtime, up to 32 chunks in
  flight and one decode per logical CPU (at most 16) at once per read, so a
  single read is no longer limited to one core (#97). Those limits are
  fixed. `max_concurrency=` bounds group discovery during the open and
  how many eager coordinate pre-fetches run at once; it does not bound the
  per-group metadata requests of the open, lazy reads after the open, nor
  the chunks within one read. On a local store every file operation runs on
  one of at most 64 threads, a fixed cap (#146). A read of one chunk runs on
  the calling thread, except that a shard read inner chunk by inner chunk is
  decoded on the decode threads, also when it is the only chunk touched
  (#210).

A formal benchmark suite (with reproducible methodology, p95 timings,
and side-by-side `engine="zarr"` baselines) is planned as a follow-up.

### Timing an open (`RUSTYTREE_TIMING`)

Set the environment variable `RUSTYTREE_TIMING` (to any value) to have
each open print where its time went to stderr, one line per span in the
form `[rustytree timing] <span>: <seconds>s`:

```bash
RUSTYTREE_TIMING=1 python my_open_script.py
```

| Span | What it covers |
| --- | --- |
| `session build` | Looking up the session in rustytree's session cache and, on a miss (or with `RUSTYTREE_NO_SESSION_CACHE` set), building a new one with `Session::from_bytes` (only for an icechunk `Session` or `session.store` input; no network I/O) |
| `walk (metadata)` | The metadata walk over the groups and arrays being opened; on a new session it includes fetching the snapshot (see [Session cache](#session-cache)) |
| `eager phase` | The parallel pre-fetch of the small values xarray reads at open (self-named 1-D coordinates, unless `lazy_indexes=True`) |
| `marshal` | Converting the walk result into Python objects |

The variable is read once per process, the first time an open reaches a
span, and cached; changing it later in the same process has no effect.
A line that cannot be written (stderr closed or a broken pipe) is
dropped and never fails the open. When the variable is unset nothing
is printed and opens behave as before. An `open_datatree(group=...)` subtree
open walks each ancestor group in the same call (unless
`include_ancestor_coords=False`), so it prints one set of spans. `benchmarks/open_store.py` times repeated opens of a
store on S3; see `benchmarks/README.md`.

### Logging Icechunk requests (`RUSTYTREE_LOG`)

rustytree links its own copy of Icechunk, so the requests it makes do not
appear in the Icechunk Python package's `ICECHUNK_LOG` output. Set
`RUSTYTREE_LOG` to have rustytree print Icechunk's events to stderr:

```bash
RUSTYTREE_LOG=icechunk=debug python my_open_script.py
```

`icechunk=debug` shows the repository file, snapshot and manifest fetches.
Chunk fetches are logged at TRACE, so seeing them needs `icechunk=trace`.

When `RUSTYTREE_LOG` is unset or empty, `ICECHUNK_LOG` is used instead, so
`ICECHUNK_LOG=icechunk=debug` alone shows the requests of both packages. To
keep `ICECHUNK_LOG` for the Icechunk Python package but silence rustytree,
set `RUSTYTREE_LOG=off`. The rules below govern rustytree's output only: the
Icechunk Python package reads `ICECHUNK_LOG` through its own filter, which
applies a bare level to every crate, so on the usual `session.store` path
`ICECHUNK_LOG=debug` or `ICECHUNK_LOG=trace` makes that package print AWS
SDK lines, including custom header values and, depending on its AWS SDK
version, the session token. When the
output may be shared, prefer `RUSTYTREE_LOG`, or `ICECHUNK_LOG=icechunk=<level>`.

**Accepted values.** The value is a comma-separated list of entries; each
entry is trimmed, and an empty entry (a trailing or doubled comma) is
skipped. Every other entry must be one of:

- a level: `off`, `error`, `warn`, `info`, `debug` or `trace`, in any case.
  At most one per value (`debug,trace` is invalid).
- `target=level`, where `level` is one of those words and `target` is a Rust
  path: one or more identifiers (letters, digits and `_`, not starting with a
  digit) joined by `::`, such as `icechunk`, `icechunk::asset_manager` or
  `aws_sigv4`. Each target at most once per value.

Anything else makes the whole value invalid: an empty target (`=trace`), a
word that is not a level (a misspelled level such as `debgu`, a bare target
such as `icechunk`, or a number), whitespace inside an entry
(`icechunk =debug`), more than one `=`, or the span and field directives of
`tracing-subscriber`'s `EnvFilter` (`[`, `]`, `{`, `}`). An invalid value
prints one line naming the variable and the reason to stderr, and logging
stays off; the open still succeeds. Icechunk's documented forms
(`icechunk=info`, `trace`, `icechunk=trace`,
`debug,icechunk=trace,rustls=info,h2=info,hyper=info`) are all valid.

**Which crates are logged.** A target applies to its own events and to
those of its `::` sub-paths, never to a crate whose name merely starts with
it: `aws=trace` enables a crate named `aws` only, not `aws_sigv4`, and
`aws_smithy_runtime=debug` does not enable `aws_smithy_runtime_api`. Two
names are special:

- `icechunk` stands for the Icechunk family: `icechunk` and every crate
  whose name starts with `icechunk_` (`icechunk_s3`, `icechunk_storage`, ...).
- `rustytree` is an alias for rustytree's own target, `_rustytree` (the name
  the compiled library is built under).

A bare level applies only to those two: `RUSTYTREE_LOG=trace` means
`icechunk=trace,rustytree=trace` and nothing else, and the same holds for a
bare level in `ICECHUNK_LOG` as far as rustytree's output goes. The Icechunk
Python package applies a bare `ICECHUNK_LOG` level to every crate, so its
own lines can include custom header values and, depending on its AWS SDK
version, the session token; prefer
`RUSTYTREE_LOG`, or `ICECHUNK_LOG=icechunk=<level>`, when the output may be
shared. A level written for one of them by name wins
over the bare level (`debug,icechunk=trace` logs Icechunk at `trace`). When
several entries apply to an event, the one with the longest target decides,
so `trace,icechunk::asset_manager=info` or `icechunk=debug,icechunk_s3=off`
narrow one part of Icechunk. Any other crate is logged only when the value
names it, for example `aws_config=debug` or `hyper_util=debug`; rustytree
then prints whatever that crate emits. Name such a crate only on purpose:
the AWS SDK and HTTP crates can print credentials, such as the values of
custom headers passed with
`icechunk.s3_storage(headers=..., read_headers=..., write_headers=...)`,
which appear in the span context of their events. The AWS SDK crates linked
since the Icechunk 2.4 bump print the session token of a signed request
(`aws_sigv4` at `trace`) and an ECS/EKS container authorization token
(`aws_config` at `warn`) as a length only, where earlier versions printed
the values; that redaction is the SDK's, not rustytree's, and other crates
or later versions may differ. Do not share such output.

To diagnose a slow or stalled request on S3, name the crates that report
attempts, retries and connections next to Icechunk's own events:

```bash
# Prints AWS SDK and connection-pool lines too; they include request details
# such as the access key id, and can include credentials. Do not share.
RUSTYTREE_LOG=icechunk=trace,aws_smithy_runtime=debug,hyper_util=debug python my_open_script.py
```

The variable is read once per process, when rustytree's compiled extension
is first loaded (the first open, or the first array unpickled on a dask
worker); changing it later has no effect. A value that cannot be parsed
prints one line naming the variable to stderr and leaves logging off; the
open still succeeds. When neither variable is set (or both are empty),
nothing is installed and nothing is printed. A log line that cannot be
written (stderr closed or a broken pipe) is dropped. rustytree adds no
fields to the lines it prints. `RUSTYTREE_TIMING` is separate and unchanged.

To run the test suite, see [Local setup](contributing.md#local-setup).
