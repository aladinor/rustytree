# Getting started

## Install

Install from PyPI (the distribution is `rustytree-xarray`, the import
name is `rustytree`):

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

icechunk is not a dependency. To open icechunk repositories, install it
too:

::::{tab-set}
:sync-group: installer

:::{tab-item} pip
:sync: pip

```bash
pip install rustytree-xarray "icechunk>=2.5,<2.6"
```
:::

:::{tab-item} uv
:sync: uv

```bash
uv add rustytree-xarray "icechunk>=2.5,<2.6"          # in a uv project
uv pip install rustytree-xarray "icechunk>=2.5,<2.6"  # into an existing environment
```
:::
::::

To build from source or run the test suite, see
[Local setup](contributing.md#local-setup).

Check that xarray finds the engine:

```bash
python -c "import xarray as xr; assert 'rustytree' in xr.backends.list_engines()"
```

## Open a store

This opens a public weather radar archive on S3. It needs no AWS account.

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")

tree = xr.open_datatree(session.store, engine="rustytree")
print(len(tree.groups))
print(tree)
```

The output below is trimmed (`...`). It was captured on 2026-12-23 with
rustytree-xarray 0.8.0. The store keeps growing, so your numbers can differ.

```text
185
<xarray.DataTree>
Group: /
├── Group: /VCP-11
│   │   Dimensions:        (vcp_time: 2494)
│   │   Coordinates:
│   │     * vcp_time       (vcp_time) datetime64[ns] 20kB 2015-03-30T02:38:47.1600000...
│   │       altitude       float64 8B ...
...
│   ├── Group: /VCP-11/sweep_0
│   │       Dimensions:              (vcp_time: 2494, azimuth: 720, range: 1832)
│   │       Coordinates:
│   │         * azimuth              (azimuth) float64 6kB 0.25 0.75 1.25 ... 359.2 359.8
...
│   │       Data variables:
│   │           DBZH                 (vcp_time, azimuth, range) float32 13GB ...
...
```

Data variables are read only when you use them.

## Open one group

`group=` makes one group the root of the tree:

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")

tree = xr.open_datatree(session.store, engine="rustytree", group="/VCP-12/sweep_0")
print(tree)
```

Output, trimmed, from the same day:

```text
<xarray.DataTree>
Group: /
    Dimensions:              (vcp_time: 43391, azimuth: 720, range: 1832)
    Coordinates:
      * vcp_time             (vcp_time) datetime64[ns] 347kB 2015-03-30T02:52:09....
      * azimuth              (azimuth) float64 6kB 0.25 0.75 1.25 ... 359.2 359.8
...
      * range                (range) float32 7kB 2.125e+03 2.375e+03 ... 4.599e+05
...
    Data variables:
        CCORH                (vcp_time, azimuth, range) float32 229GB ...
        DBZH                 (vcp_time, azimuth, range) float32 229GB ...
...
```

## Select and load

Select before you load: `DBZH` here is far larger than one scan. `.load()`
reads the selection, and `.values` gives it as a NumPy array.

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")
tree = xr.open_datatree(session.store, engine="rustytree", group="/VCP-12/sweep_0")

scan = tree["DBZH"].isel(vcp_time=0).load()  # the first scan only
print(scan.values.shape)
print(scan.max().values)
```

Output, from the same day:

```text
(720, 1832)
53.0
```

## Next steps

- [Open one group, or only the groups that match a pattern](usage/groups.md#group-and-group_filter)
- [Get one Dataset per group](usage/groups.md#open_groups)
- [See what a read fetches](usage/lazy.md#lazy-reads)
- [Open with Dask arrays](usage/dask.md#dask-and-chunks)
- The [User guide](usage.md) lists more tasks.

## Inputs

`engine="rustytree"` accepts these `filename_or_obj` shapes: a local path
(`str` or `pathlib.Path`) or `file://` URL, an `s3://` URL, an icechunk
`Session`, its `session.store`, or the serialized session `bytes`.

### Icechunk `Session`

A pre-constructed icechunk `Session` object (not `session.store`):

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")

tree = xr.open_datatree(session, engine="rustytree")
```

### Plain Zarr stores

On a vanilla Zarr v3 store (path or `s3://` URL), Zarr v2 metadata the walk
reaches is refused at open with `NotImplementedError` (a store whose root is a
bare v2 array raises `KeyError` instead); use `engine="zarr"`. Node names are
read as the keys zarr-python writes, names starting with `__` included: as
with `engine="zarr"`, the array `__values__` (xarray's name for a variable
named None) reads as the variable None.

A plain (non-icechunk) Zarr store opens only from a local path (bare or
`file://`) or an `s3://` URL. Other schemes, such as `gs://`, `az://` and
`https://`, raise `ValueError: unsupported URL scheme`. An icechunk
repository on S3 opens from its URL too, when you name the version to read
([Icechunk repository on S3, by URL](#icechunk-repository-on-s3-by-url)); on
another cloud it opens through [`session.store`](#sessionstore).

::::{tab-set}
:::{tab-item} Local path
:name: local-path

A plain Zarr v3 store:

```python
import xarray as xr

tree = xr.open_datatree("/path/to/store.zarr", engine="rustytree")
```

A local-FS icechunk repo also opens by its path, a convenience for
zero-credential dev. It is auto-detected via the `<root>/repo` +
`<root>/snapshots/` layout heuristic.

```python
import xarray as xr

tree = xr.open_datatree("/path/to/repo", engine="rustytree", branch="main")
```

`tag="v1"` or `snapshot_id="..."` in place of `branch` opens that version
(at most one of the three; none is the tip of `main`). A branch, tag or
snapshot that is not there raises `KeyError`, and so does a path that does
not exist when one of the three is given. On a plain store a `branch` is
ignored and the other two raise `ValueError`.
:::

:::{tab-item} `s3://` URL
:name: s3-url

```python
import xarray as xr

tree = xr.open_datatree("s3://bucket/store.zarr", engine="rustytree",
                        storage_options={"region": "us-east-1"})
```
:::

:::{tab-item} `file://` URL
:name: file-url

```python
import xarray as xr

tree = xr.open_datatree("file:///path/to/store.zarr", engine="rustytree")
```
:::
::::

The path of an `s3://` URL is the store's key prefix in the bucket, used
literally: `s3://bucket/a/é.zarr` reads the keys under `a/é.zarr/`.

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
them. `AWS_PROFILE` and the `~/.aws` files are not read. This paragraph is
about a plain store; an icechunk repository opened by its URL reads the
environment differently (next section).

### Icechunk repository on S3, by URL

An `s3://` URL given with `branch=`, `tag=` or `snapshot_id=` is an icechunk
repository. rustytree opens it itself, with icechunk's own
`Repository::open` and `readonly_session`, so the Icechunk Python package is
not imported and the snapshot is downloaded once (through a session it is
downloaded twice, once by each package).

```python
import xarray as xr

tree = xr.open_datatree(
    "s3://nexrad-arco/KLOT",
    engine="rustytree",
    branch="main",
    storage_options={"region": "us-east-1", "anon": True},
)
```

- Pass at most one of `branch`, `tag` and `snapshot_id`; two together raise
  `ValueError`. A branch, tag, snapshot or repository that is not there
  raises `KeyError`.
- Nothing is detected. Without one of the three keywords the URL is read as
  a plain Zarr store, and for a repository that open raises a `KeyError`
  that names the missing `zarr.json` and these keywords. (Before this
  form existed, `branch=` on an `s3://` URL was ignored.)
- It works with `xr.open_datatree`, `xr.open_groups` and `xr.open_dataset`,
  with and without `group=`, and gives the tree a session open of the same
  snapshot gives.

`storage_options` takes the keys of the table above, with these
differences from a plain store:

| | Plain `s3://` store | Icechunk repository by URL |
|---|---|---|
| No key and no `anon` | the environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`), then web identity, container and instance roles; `AWS_PROFILE` and the `~/.aws` files are not read | the AWS SDK's default chain, as `icechunk.s3_storage(from_env=True)`: the same, and also `AWS_PROFILE` and the `~/.aws` files |
| `region` | `AWS_REGION` or `AWS_DEFAULT_REGION` when left out, else `us-east-1` | needed when no `endpoint` option is given: from the same variables, then the profile, then the instance metadata service; none found is an error. With an `endpoint` option it may be left out, but give one anyway (see below) |
| `endpoint` | used as given | used with path-style addressing (`https://host/bucket/key`), which S3-compatible services expect. `AWS_ENDPOINT_URL` is read when the option is left out, but then requests are not path-style: for an S3-compatible service give `endpoint` in `storage_options` |
| `allow_http` | needed for an `http://` endpoint | the same, for the `endpoint` option; an `http://` URL in `AWS_ENDPOINT_URL` is not checked |

Without an `endpoint` option, give `region` (or set `AWS_REGION`). The AWS
SDK needs one: when it finds none in `storage_options`, the environment or
the profile, it asks the instance metadata service, and on a machine that is
not in AWS the open then fails with `RuntimeError: ... dispatch failure`,
after about 2 s of waiting (measured; at once with
`AWS_EC2_METADATA_DISABLED=true`). The error says that no `region` was
given. A plain `s3://` store defaults to `us-east-1` instead. With an
`endpoint` option the open works without a region, but the SDK still looks
for one in the same places first, the instance metadata service last, so
outside AWS the open may wait for that service before it goes on. Giving any
`region` (or `AWS_REGION`, or `AWS_EC2_METADATA_DISABLED=true`) avoids the
lookup. With neither
keys nor `anon`, the search for credentials can end at the same service; for
a public bucket pass `anon: True`.

:::{warning}
With `chunks=`, do not put two versions opened by `branch=` in one dask
graph. xarray names the dask arrays from the URL, the engine, `chunks` and
the keywords, not from the snapshot a branch pointed at. Two opens of the
same URL and `branch=`, one before and one after a commit, give their arrays
the same names, so computing them together (`after - before`, or
`dask.compute(a, b)`), or on one `dask.distributed` cluster that still holds
the first, returns one version's values for both, with no error. Each one
computed alone, with the default scheduler, is right. To compare or
combine versions, or to reopen a branch that moved, pass `snapshot_id=`
(or `tag=`): the keyword is part of the name, so each version gets its
own. Or open through a session, or open without `chunks` and call
`.chunk()` afterwards. A plain `s3://` store that is rewritten between two
opens has the same limit, with every engine (`engine="zarr"` included).
:::

What needs a session instead ([`session.store`](#sessionstore), below):

- **Virtual chunks.** The repository opens, but its virtual chunks cannot
  be read: reading them takes credentials for their containers, which only
  `icechunk.Repository.open(..., authorize_virtual_chunk_access=...)` gives.
- **Refreshable credentials** (a function that returns new keys).
- **A repository configuration of your own** (cache sizes, manifest
  preload, storage settings): the URL open uses the stored one.
- **Other clouds** (GCS, Azure) and other S3 services icechunk has a
  constructor of its own for (R2, Tigris).

Lazy arrays of a repository opened this way pickle (for `dask.distributed`)
when the credentials are anonymous or come from the environment. With
`access_key_id` and `secret_access_key` in `storage_options` the open and
every read work, but pickling a lazy array raises `ValueError`: see
[Credentials](usage/dask.md#credentials--dont-ship-secrets-to-workers).

### `session.store`

A pre-opened icechunk `Session`: pass `session.store`. Same shape as
`engine="zarr"` against icechunk.

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
repo = icechunk.Repository.open(storage)
session = repo.readonly_session("main")

tree = xr.open_datatree(session.store, engine="rustytree")
```

A session works for every remote icechunk repository (S3, GCS, Azure) and
gives you all of icechunk's own API: credentials of any kind, virtual chunk
containers, cache and repository configuration. rustytree does **not**
auto-detect remote icechunk URLs; a repository on S3 also opens from its
URL when you name the version
([Icechunk repository on S3, by URL](#icechunk-repository-on-s3-by-url)).
`tag=` and `snapshot_id=` raise `ValueError` with a session, which already
reads one version; `branch=` is ignored there.

### Session bytes

The serialized session `bytes` are passed as they are. icechunk has no public
method that returns them; `_session` is a private attribute, which a later
icechunk release can change.

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")
data = session._session.as_bytes()

tree = xr.open_datatree(data, engine="rustytree")
```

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
