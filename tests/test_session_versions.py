"""The error for icechunk session bytes the Rust core cannot decode (#259).

Those bytes are icechunk's own format, which can change between versions, so
the error names the icechunk crate rustytree links and the Python icechunk
installed, on an open and where a pickled handle is reopened (a Dask worker).
The bytes are a real session of Python icechunk 2.1.2, or damaged ones.
"""

from __future__ import annotations

import base64
import importlib.metadata
import shutil
import tomllib
import traceback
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
from rustytree._rustytree import ICECHUNK_VERSION, _reopen_array_handle

INSTALLED = importlib.metadata.version("icechunk")

#: `_session.as_bytes()` of an empty repository, from Python icechunk 2.1.2.
SESSION_2_1_2 = base64.b64decode(
    "mpvAwMDAwJqSBc0QAJMBAADAwsDCwMDAwMDAwMDAmpIFzRAAkwEAAMDCwMLAwMDAgqR0eXBlrU9iamVjdFN0b3Jh"
    "Z2WnYmFja2VuZIK6b2JqZWN0X3N0b3JlX3Byb3ZpZGVyX3R5cGXZJ2xvY2FsX2ZpbGVfc3lzdGVtX29iamVjdF9z"
    "dG9yZV9wcm92aWRlcqRwYXRorC90bXAvcmVwbzI1OZuCpHR5cGWtT2JqZWN0U3RvcmFnZadiYWNrZW5kgrpvYmpl"
    "Y3Rfc3RvcmVfcHJvdmlkZXJfdHlwZdknbG9jYWxfZmlsZV9zeXN0ZW1fb2JqZWN0X3N0b3JlX3Byb3ZpZGVypHBh"
    "dGisL3RtcC9yZXBvMjU5mpIFzRAAkwEAAMDCwMLAwMDAolYyzgAHoSDOAOThwAAAAAPNAQDDk5CAmpIFzRAAkwEA"
    "AMDCwMLAwMDAw8CSxAwLHMjWeHWA8OM6ZTSQgaRFZGl0moCAgICAAMKAkJCA"
)

#: Made-up static S3 credentials: access key id, secret and session token.
CREDENTIALS = ("AKIAFAKEACCESSKEY000", "SECRETKEYSECRETKEYSECRETKEY0123456789abc", "TOKENTOKEN123")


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


def _reopen(session_bytes: bytes) -> None:
    """What unpickling an array handle of this session does, on a worker say."""
    msgpack = pytest.importorskip("msgpack")
    _reopen_array_handle(msgpack.packb([{"IcechunkSession": [list(session_bytes)]}, "/temp"]))


def _virtual_session_bytes(tmp_path: Path, credentials: Any) -> bytes:
    """The bytes of a session with `credentials` for a virtual chunk container."""
    prefix = "s3://bucket/"
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(
        icechunk.VirtualChunkContainer(prefix, icechunk.s3_store(region="us-east-1"))
    )
    repo = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "repo")),
        config=config,
        authorize_virtual_chunk_access=icechunk.containers_credentials({prefix: credentials}),
    )
    return repo.readonly_session("main")._session.as_bytes()


def _versions(installed: str) -> str:
    return (
        f"Versions here: rustytree {rustytree.__version__}, "
        f"its icechunk crate {ICECHUNK_VERSION}, Python icechunk {installed}."
    )


def _assert_explained(error: BaseException, installed: str = INSTALLED) -> None:
    message = str(error)
    assert "The likely cause is a version mismatch." in message
    assert _versions(installed) in message
    # The session was made here, or the array was pickled by another rustytree.
    assert "a Python icechunk of the same minor version as the crate" in message
    assert "the same rustytree version where it is pickled and where it is reopened" in message
    # Equal versions here say nothing about who wrote the bytes.
    assert (
        "If the two icechunk versions here match, the session was written by another "
        "icechunk version elsewhere, or the bytes are damaged"
    ) in message
    # icechunk's own error is the cause, and the message repeats it.
    assert type(error.__cause__) is ValueError
    original = str(error.__cause__)
    assert original.startswith("icechunk session: ")
    assert message.endswith(f"Original error: {original}")


def test_icechunk_version_is_the_locked_crate() -> None:
    lock = tomllib.loads((Path(__file__).parents[1] / "Cargo.lock").read_text())
    locked = [p["version"] for p in lock["package"] if p["name"] == "icechunk"]
    assert locked == [ICECHUNK_VERSION]


@pytest.mark.parametrize("open_", [xr.open_datatree, xr.open_dataset, xr.open_groups])
@pytest.mark.parametrize(
    "damage",
    [lambda b: b[:-20], lambda _: b"\x00not msgpack", lambda _: SESSION_2_1_2],
    ids=["truncated", "not-msgpack", "icechunk-2.1.2"],
)
def test_open_of_undecodable_session_names_both_versions(
    tiny_icechunk_repo: Path, open_: Callable[..., Any], damage: Callable[[bytes], bytes]
) -> None:
    blob = damage(_session(tiny_icechunk_repo)._session.as_bytes())
    with pytest.raises(ValueError) as excinfo:
        open_(blob, engine="rustytree")
    _assert_explained(excinfo.value)


def test_a_handle_is_unpickled_by_the_function_these_tests_call(tiny_icechunk_repo: Path) -> None:
    tree = xr.open_datatree(_session(tiny_icechunk_repo).store, engine="rustytree")
    assert handle_of(tree["temp"]).__reduce__()[0] is _reopen_array_handle


@pytest.mark.parametrize("installed", ["2.1.2", INSTALLED, None])
def test_reopen_of_another_versions_session_names_the_versions(
    monkeypatch: pytest.MonkeyPatch, installed: str | None
) -> None:
    """An array pickled by a rustytree that could read its session, reopened
    by this one, which cannot. The worker's Python icechunk may equal the
    crate, or be absent."""
    _set_installed_icechunk(monkeypatch, installed)
    with pytest.raises(ValueError) as excinfo:
        _reopen(SESSION_2_1_2)
    _assert_explained(excinfo.value, installed or "not found")
    assert "wrong msgpack marker FixArray(2)" in str(excinfo.value)


def test_unknown_credentials_fetcher_keeps_its_own_explanation(tmp_path: Path) -> None:
    blob = _virtual_session_bytes(
        tmp_path, icechunk.s3_credentials(get_credentials=_static_credentials)
    )
    renamed = blob.replace(b"PythonCredentialsFetcher", b"PythonCredentialsFetchXX")
    assert renamed != blob

    with pytest.raises(ValueError, match="a credentials fetcher the Rust core") as excinfo:
        xr.open_datatree(renamed, engine="rustytree")
    assert _versions(INSTALLED) in str(excinfo.value)
    assert str(excinfo.value.__cause__).startswith("icechunk session: ")
    assert "PythonCredentialsFetchXX" in str(excinfo.value.__cause__)


def _static_credentials() -> icechunk.S3StaticCredentials:
    return icechunk.S3StaticCredentials(access_key_id="a", secret_access_key="b")


@pytest.fixture
def static_session(tmp_path: Path) -> bytes:
    key, secret, token = CREDENTIALS
    credentials = icechunk.s3_credentials(
        access_key_id=key, secret_access_key=secret, session_token=token
    )
    blob = _virtual_session_bytes(tmp_path, credentials)
    assert blob.count(b"\xa6static") == 1
    return blob


@pytest.mark.parametrize("value", CREDENTIALS, ids=["key-id", "secret", "token"])
@pytest.mark.parametrize(
    "open_", [lambda b: xr.open_datatree(b, engine="rustytree"), _reopen], ids=["open", "reopen"]
)
def test_a_credential_in_the_place_of_a_tag_is_redacted(
    static_session: bytes, open_: Callable[[bytes], Any], value: str
) -> None:
    """Credentials are stored by position, so a layout of another version can
    put one where a tag is expected, and serde quotes the tag it rejects."""
    msgpack = pytest.importorskip("msgpack")
    shifted = static_session.replace(b"\xa6static", msgpack.packb(value))
    with pytest.raises(ValueError) as excinfo:
        open_(shifted)
    _assert_explained(excinfo.value)
    assert "unknown variant `<redacted>`, expected one of `from_env`" in str(excinfo.value)
    chain, error = [], excinfo.value
    while error is not None:
        chain += [str(error), repr(error)]
        error = error.__cause__ or error.__context__
    # What a log of the error holds, without the source lines of this test.
    chain += traceback.format_exception(excinfo.value, limit=0)
    for credential in CREDENTIALS:
        assert credential not in "".join(chain)


def test_an_unknown_credential_type_is_still_named(static_session: bytes) -> None:
    """As requester-pays credentials of Python icechunk 2.6 were (#258)."""
    renamed = static_session.replace(b"\xa6static", b"\xb1s3_requester_pays")
    with pytest.raises(ValueError) as excinfo:
        xr.open_datatree(renamed, engine="rustytree")
    assert "unknown variant `s3_requester_pays`, expected" in str(excinfo.value)
    _assert_explained(excinfo.value)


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
