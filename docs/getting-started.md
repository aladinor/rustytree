# Getting started

## Install

Install from PyPI (the distribution is `rustytree-xarray`, the import
name is `rustytree`):

```bash
pip install rustytree-xarray
# or, with uv
uv add rustytree-xarray          # in a uv project
uv pip install rustytree-xarray  # into an existing environment
```

icechunk is not a dependency. To open icechunk repositories, install it
too:

```bash
pip install rustytree-xarray "icechunk>=2.5,<2.6"
# or, with uv
uv add rustytree-xarray "icechunk>=2.5,<2.6"          # in a uv project
uv pip install rustytree-xarray "icechunk>=2.5,<2.6"  # into an existing environment
```

To build from source or run the test suite, see
[Local setup](contributing.md#local-setup).

Check that xarray finds the engine:

```bash
python -c "import xarray as xr; assert 'rustytree' in xr.backends.list_engines()"
```

## Example

This opens a public weather radar archive on S3. It needs no AWS account.

```python
import icechunk
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")

tree = xr.open_datatree(session.store, engine="rustytree")
print(tree["VCP-12/sweep_0"])
```

Data variables are read only when you use them.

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
