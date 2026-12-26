"""rustytree — Rust-backed xarray DataTree backend for fast Zarr access from object storage.

The Rust extension (``rustytree._rustytree``) is loaded lazily by
``RustytreeBackendEntrypoint`` so that ``import rustytree`` (and xarray's
plugin discovery) doesn't pay the cdylib load cost upfront.
"""

from importlib import metadata as _metadata

from rustytree._index import LazyIndex, to_pandas_indexes
from rustytree.backend import RustytreeBackendEntrypoint


def clear_session_cache() -> None:
    """Drop every live icechunk session held by rustytree's session cache.

    Opening an icechunk ``session.store`` (or reviving a pickled array handle)
    reuses one live Rust-side session per distinct session, up to 8, so repeat
    opens skip the snapshot fetch. The session of a repository opened from its
    ``s3://`` URL with anonymous or environment credentials is kept there too,
    for the handles revived from its pickles. This releases them; the next open of the
    same session builds a fresh one. Arrays already opened keep their own
    reference to the session alive. Set ``RUSTYTREE_NO_SESSION_CACHE`` to
    bypass the cache entirely.

    The extension is imported here rather than at module level so that
    ``import rustytree`` stays free of the cdylib load.
    """
    from rustytree._rustytree import clear_session_cache as _clear

    _clear()


__all__ = ["LazyIndex", "RustytreeBackendEntrypoint", "clear_session_cache", "to_pandas_indexes"]


def _installed_version() -> str:
    """The installed distribution's version, which maturin takes from Cargo.toml (#187).

    ``"0+unknown"`` when imported from a source tree that is not installed.
    """
    try:
        return _metadata.version("rustytree-xarray")
    except _metadata.PackageNotFoundError:
        return "0+unknown"


__version__ = _installed_version()
