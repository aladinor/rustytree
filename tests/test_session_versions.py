"""The error for icechunk session bytes the Rust core cannot decode (#259).

Those bytes are icechunk's own format, which can change between versions, so
the error names the icechunk crate rustytree links and the Python icechunk
installed, on an open and where a pickled handle is reopened (a Dask worker).
One icechunk is installed here, so the bytes are damaged instead.
"""

from __future__ import annotations

import importlib.metadata
import pickle
import shutil
import tomllib
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
from conftest import handle_of

import rustytree
from rustytree._rustytree import ICECHUNK_VERSION

INSTALLED = importlib.metadata.version("icechunk")


def _session(repo_path: Path) -> icechunk.Session:
    storage = icechunk.local_filesystem_storage(str(repo_path))
    return icechunk.Repository.open(storage).readonly_session("main")


def _set_installed_icechunk(monkeypatch: pytest.MonkeyPatch, version: str | None) -> None:
    """Make the package metadata say icechunk is at `version`, or absent."""
    real = importlib.metadata.version

    def fake(name: str) -> str:
        if name != "icechunk":
            return real(name)
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(importlib.metadata, "version", fake)


def _assert_explained(error: BaseException, installed: str) -> None:
    message = str(error)
    assert "icechunk version mismatch" in message
    assert f"built with the icechunk crate {ICECHUNK_VERSION}," in message
    assert f"Python icechunk installed here is {installed}." in message
    # icechunk's own error is the cause, and its first line is repeated.
    assert type(error.__cause__) is ValueError
    original = str(error.__cause__)
    assert original.startswith("icechunk session: ")
    assert message.endswith(f"Original error: {original.splitlines()[0]}")


def test_icechunk_version_is_the_locked_crate() -> None:
    lock = tomllib.loads((Path(__file__).parents[1] / "Cargo.lock").read_text())
    locked = [p["version"] for p in lock["package"] if p["name"] == "icechunk"]
    assert locked == [ICECHUNK_VERSION]


@pytest.mark.parametrize("open_", [xr.open_datatree, xr.open_dataset, xr.open_groups])
@pytest.mark.parametrize(
    "damage",
    [lambda b: b[:-20], lambda _: b"\x00not msgpack"],
    ids=["truncated", "not-msgpack"],
)
def test_open_of_undecodable_session_names_both_versions(
    tiny_icechunk_repo: Path, open_: Callable[..., Any], damage: Callable[[bytes], bytes]
) -> None:
    blob = damage(_session(tiny_icechunk_repo)._session.as_bytes())
    with pytest.raises(ValueError) as excinfo:
        open_(blob, engine="rustytree")
    _assert_explained(excinfo.value, INSTALLED)


@pytest.mark.parametrize("installed", ["2.1.2", None])
def test_unpickling_an_undecodable_session_names_both_versions(
    tiny_icechunk_repo: Path, monkeypatch: pytest.MonkeyPatch, installed: str | None
) -> None:
    """As on a Dask worker, which may have no Python icechunk at all."""
    msgpack = pytest.importorskip("msgpack")
    tree = xr.open_datatree(_session(tiny_icechunk_repo).store, engine="rustytree")
    reopen, (state,) = handle_of(tree["temp"]).__reduce__()
    _, path = msgpack.unpackb(state)
    damaged = msgpack.packb([{"IcechunkSession": [list(b"\x00not msgpack")]}, path])

    class DamagedHandle:
        def __reduce__(self) -> tuple[Any, tuple[bytes]]:
            return reopen, (damaged,)

    blob = pickle.dumps(DamagedHandle())
    _set_installed_icechunk(monkeypatch, installed)
    with pytest.raises(ValueError) as excinfo:
        pickle.loads(blob)
    _assert_explained(excinfo.value, installed or "not found")


def test_unknown_credentials_fetcher_keeps_its_own_explanation(tmp_path: Path) -> None:
    prefix = "s3://bucket/"
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(prefix, icechunk.s3_store(region="us-east-1"))
    )
    credentials = icechunk.s3_credentials(get_credentials=_static_credentials)
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "repo")),
        config=config,
        authorize_virtual_chunk_access=icechunk.containers_credentials({prefix: credentials}),
    )
    blob = repo.readonly_session("main")._session.as_bytes()
    renamed = blob.replace(b"PythonCredentialsFetcher", b"PythonCredentialsFetchXX")
    assert renamed != blob

    with pytest.raises(ValueError, match="a credentials fetcher the Rust core") as excinfo:
        xr.open_datatree(renamed, engine="rustytree")
    assert str(excinfo.value.__cause__).startswith("icechunk session: ")
    assert "PythonCredentialsFetchXX" in str(excinfo.value.__cause__)


def _static_credentials() -> icechunk.S3StaticCredentials:
    return icechunk.S3StaticCredentials(access_key_id="a", secret_access_key="b")


def test_store_failure_of_a_decodable_session_is_not_explained(tiny_icechunk_repo: Path) -> None:
    blob = _session(tiny_icechunk_repo)._session.as_bytes()
    rustytree.clear_session_cache()
    shutil.rmtree(tiny_icechunk_repo / "snapshots")
    with pytest.raises(RuntimeError) as excinfo:
        xr.open_datatree(blob, engine="rustytree")
    assert "mismatch" not in str(excinfo.value)


def test_other_version_that_opens_does_not_warn(
    tiny_icechunk_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _session(tiny_icechunk_repo)
    expected = xr.open_datatree(session.store, engine="zarr", consolidated=False)["temp"].values
    _set_installed_icechunk(monkeypatch, "9.9.9")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tree = xr.open_datatree(session.store, engine="rustytree")
        np.testing.assert_array_equal(tree["temp"].values, expected)
