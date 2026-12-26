<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/aladinor/rustytree/main/assets/logo-banner-dark.png">
  <img src="https://raw.githubusercontent.com/aladinor/rustytree/main/assets/logo-banner-light.png" alt="rustytree: Rust-backed xarray DataTree backend" width="720">
</picture>

[![CI](https://github.com/aladinor/rustytree/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/aladinor/rustytree/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/rustytree-xarray.svg)](https://pypi.org/project/rustytree-xarray/)
[![Python versions](https://img.shields.io/pypi/pyversions/rustytree-xarray.svg)](https://pypi.org/project/rustytree-xarray/)
[![License](https://img.shields.io/pypi/l/rustytree-xarray.svg)](https://github.com/aladinor/rustytree/blob/main/LICENSE)

`rustytree` is a read-only xarray engine, written in Rust, that opens Zarr v3
and [Icechunk](https://icechunk.io) stores with many groups. You call xarray
as usual and pass `engine="rustytree"` instead of `engine="zarr"`.

The project is in alpha: behaviour can still change between releases. The
[changelog](https://github.com/aladinor/rustytree/blob/main/CHANGELOG.md)
lists every change.

## Install

```bash
pip install rustytree-xarray "icechunk>=2.5,<2.6"
# or, in a uv project (into an existing environment: uv pip install)
uv add rustytree-xarray "icechunk>=2.5,<2.6"
```

If you do not use Icechunk, `pip install rustytree-xarray` is enough. The
import name is `rustytree`, but you do not need to import it: xarray finds the
engine by itself.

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

Data variables are read only when you use them. With the same `session`, there
are other ways to open it:

```python
# One group, as a Dataset
ds = xr.open_dataset(session.store, engine="rustytree", group="/VCP-12/sweep_0")

# Only the groups that match a pattern, and their parents
sweeps = xr.open_datatree(session.store, engine="rustytree", group_filter="/*/sweep_0")

# A dict with one Dataset per group, for groups that do not fit in one tree
groups = xr.open_groups(session.store, engine="rustytree")

# Pass the class, not the name: a faster first open where other engine plugins are installed
from rustytree import RustytreeBackendEntrypoint
fast = xr.open_datatree(session.store, engine=RustytreeBackendEntrypoint)

# Read most dimension coordinates on first use, not at open
lazy = xr.open_datatree(session.store, engine="rustytree", lazy_indexes=True)
```

The last one has some limits: see
[Lazy indexes](https://rustytree.readthedocs.io/en/latest/usage/lazy.html#lazy-indexes-lazy-indexes-true).

A plain Zarr v3 store needs no session: pass its local path or `s3://` URL in
place of `session.store`. See
[Inputs](https://rustytree.readthedocs.io/en/latest/getting-started.html#inputs)
for the `storage_options` keys.

## When to use it

Use `engine="rustytree"` to read trees with many groups, above all from object
storage. `engine="zarr"` opens the groups one after the other; rustytree reads
their metadata at the same time. The gain depends on the store and on your network:
[Performance](https://rustytree.readthedocs.io/en/latest/performance.html)
has the measurements.

Use `engine="zarr"` for:

- Zarr v2 stores.
- Plain Zarr stores on `gs://`, `az://` or `https://`. Icechunk repositories
  on other clouds do work with rustytree, through `session.store`.
- Icechunk versions other than 2.5.
- [Data types](https://rustytree.readthedocs.io/en/latest/getting-started.html#data-types)
  other than bool, integers, `float32`, `float64` and strings. CF times stored
  as numbers do work.

rustytree does not write. To write, use xarray's `to_zarr` or Icechunk.

## Differences from `engine="zarr"`

- [CF times](https://rustytree.readthedocs.io/en/latest/usage/times.html#cf-time-decoding):
  by default, the dtype of a time variable comes from its metadata, not from
  its first and last values.
- [`group=`](https://rustytree.readthedocs.io/en/latest/usage/groups.html#group-and-group-filter)
  in `open_datatree` also brings in the variables of the parent groups that fit.
  Pass `include_ancestor_coords=False` to leave them out.
- [Consolidated metadata](https://rustytree.readthedocs.io/en/latest/usage/consolidated.html)
  is used when the store has it, but `consolidated=True` raises an error: omit
  it.
- [`storage_options`](https://rustytree.readthedocs.io/en/latest/getting-started.html#inputs)
  takes its own short list of keys. Of the s3fs names, only `anon` works.

## Compatibility

| | Supported |
|---|---|
| Python | 3.12, 3.13, 3.14 |
| xarray | 2026.12.0 or newer |
| Zarr format | v3 |
| Icechunk | 2.5 (`icechunk>=2.5,<2.6`) |
| Wheels | Linux x86_64 and aarch64 (glibc), macOS arm64 |

There are no wheels for Windows, Intel Macs or musl Linux. There, `pip` builds
the package from source, which needs Rust 1.95 or newer. We do not test these
platforms.

## Documentation

- [User guide](https://rustytree.readthedocs.io/en/latest/usage.html):
  inputs, groups, lazy reads, Dask, errors.
- [Architecture](https://rustytree.readthedocs.io/en/latest/architecture.html):
  how it works inside.
- [Demo notebook](https://github.com/aladinor/rustytree/blob/main/notebooks/klot_demo.ipynb):
  the radar archive opened with both engines.
- [Contributing](https://rustytree.readthedocs.io/en/latest/contributing.html):
  build from source, run the tests, open a pull request.

## License

[Apache License 2.0](https://github.com/aladinor/rustytree/blob/main/LICENSE).

## Acknowledgements

Built on [zarrs](https://github.com/zarrs/zarrs),
[zarrs_icechunk](https://github.com/zarrs/zarrs_icechunk) and
[icechunk](https://github.com/earth-mover/icechunk). The sibling project
[radish](https://github.com/aladinor/radish) first tried the same mix of PyO3
and an xarray backend.
