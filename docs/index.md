# rustytree

`rustytree` is a read-only xarray engine, written in Rust, that opens Zarr v3
and [Icechunk](https://icechunk.io) stores with many groups. You call xarray
as usual and pass `engine="rustytree"`. See [Install](getting-started.md#install) to
install it.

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

The [README](https://github.com/aladinor/rustytree/blob/main/README.md) says when to use it
and when to use `engine="zarr"` instead.

The `latest` version of this site is built from `main`, which can be ahead of
the last release on PyPI; `stable` and numbered versions are built from release
tags. The [changelog](changelog.md) lists the changes of each release.

```{toctree}
:caption: User guide
:maxdepth: 1

getting-started
usage
performance
api
changelog
```

```{toctree}
:caption: Development
:maxdepth: 1

architecture
contributing
release-process
```
