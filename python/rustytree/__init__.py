"""rustytree — Rust-backed xarray DataTree backend for fast Zarr access from object storage.

The Rust extension (``rustytree._rustytree``) is loaded lazily by
``RustytreeBackendEntrypoint`` so that ``import rustytree`` (and xarray's
plugin discovery) doesn't pay the cdylib load cost upfront.
"""

from rustytree._index import LazyIndex, to_pandas_indexes
from rustytree.backend import RustytreeBackendEntrypoint

__all__ = ["LazyIndex", "RustytreeBackendEntrypoint", "to_pandas_indexes"]
__version__ = "0.5.3"
