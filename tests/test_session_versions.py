"""The error for icechunk session bytes the Rust core cannot decode (#259).

Those bytes are icechunk's own format, which can change between versions, so
the error names the icechunk crate rustytree links and the Python icechunk
installed, on an open and where a pickled handle is reopened (a Dask worker).
The bytes are a real session of Python icechunk 2.1.2, or damaged ones.
"""

from __future__ import annotations

import base64
import importlib.metadata
import pickle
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

#: Made-up secrets with the shape of a serde tag, which a rule on the shape of
#: a value would show (#262): a default password, a lowercase hex key, a short
#: capitalised password, a passphrase, an id with an underscore.
TAG_SHAPED_SECRETS = (
    "minioadmin",
    "a3f1c29e8b7d4e6f9012ab34cd56ef78",
    "Hunter",
    "correcthorsebatterystaple",
    "tid_abc",
)

#: Made-up secrets that hold what serde's message puts around a value. Each
#: half is searched for on its own.
HALVES = ("Zq9XkP2m", "Lw8RtY5v")
HOSTILE_SECRETS = {
    "backquote": "Zq9XkP2m`Lw8RtY5v",
    "expected": "Zq9XkP2m, expected Lw8RtY5v",
    "backquote-expected": "Zq9XkP2m`, expected `Lw8RtY5v",
    "there-are-no": "Zq9XkP2m`, there are no Lw8RtY5v",
    "double-quote": 'Zq9XkP2m"Lw8RtY5v',
    "double-quote-expected": 'Zq9XkP2m", expected Lw8RtY5v',
    "newline": "Zq9XkP2m\nLw8RtY5v",
    "non-ascii": "Zq9XkP2m\u00e9\u2713Lw8RtY5v",
    "leading-backquote": "`Zq9XkP2m Lw8RtY5v",
    "trailing-backquote": "Zq9XkP2m Lw8RtY5v`",
    "known-tag-then-secret": "static`, expected `Zq9XkP2m Lw8RtY5v",
    "secret-then-known-tag": "Zq9XkP2m Lw8RtY5v`, expected `static",
    "long": "Zq9XkP2m" + "x" * 5000 + "Lw8RtY5v",
}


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


def _msgpack_str(value: str) -> bytes:
    """`value` as a msgpack string, written by hand: these tests must not be
    skipped where the optional `msgpack` package is missing."""
    data = value.encode()
    if len(data) < 32:
        return bytes([0xA0 | len(data)]) + data
    if len(data) < 256:
        return bytes([0xD9, len(data)]) + data
    return b"\xda" + len(data).to_bytes(2, "big") + data


def _reopen(session_bytes: bytes) -> None:
    """What unpickling an array handle of this session does, on a worker say.

    The state is msgpack of `[{"IcechunkSession": [[byte, ...]]}, "/temp"]`.
    """
    numbers = b"".join(bytes([b]) if b < 0x80 else bytes([0xCC, b]) for b in session_bytes)
    session = b"\xdd" + len(session_bytes).to_bytes(4, "big") + numbers
    _reopen_array_handle(
        b"\x92\x81" + _msgpack_str("IcechunkSession") + b"\x91" + session + _msgpack_str("/temp")
    )


def _open(session_bytes: bytes) -> None:
    xr.open_datatree(session_bytes, engine="rustytree")


def _all_text_of(error: BaseException) -> str:
    """Every text a log, a traceback or a pickle of `error` can hold, without
    the source lines of this file."""
    texts = traceback.format_exception(error, limit=0)
    pickled = pickle.dumps(error)
    texts.append(pickled.decode("latin-1"))
    link: BaseException | None
    for start in (error, pickle.loads(pickled)):
        link = start
        while link is not None:
            texts += [str(link), repr(link), repr(link.args)]
            link = link.__cause__ or link.__context__
    return "\n".join(texts)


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


def test_an_error_that_quotes_no_value_is_shown_whole() -> None:
    with pytest.raises(ValueError) as excinfo:
        _open(SESSION_2_1_2)
    assert str(excinfo.value).endswith(
        "Original error: icechunk session: unknown error: wrong msgpack marker FixArray(2)"
    )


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
    assert str(excinfo.value).endswith(
        "Original error: icechunk session: unknown error: wrong msgpack marker FixArray(2)"
    )


def test_unknown_credentials_fetcher_keeps_its_own_explanation(tmp_path: Path) -> None:
    blob = _virtual_session_bytes(
        tmp_path, icechunk.s3_credentials(get_credentials=_static_credentials)
    )
    renamed = blob.replace(b"PythonCredentialsFetcher", b"PythonCredentialsFetchXX")
    assert renamed != blob

    with pytest.raises(ValueError, match="a credentials fetcher the Rust core") as excinfo:
        _open(renamed)
    assert _versions(INSTALLED) in str(excinfo.value)
    cause = str(excinfo.value.__cause__)
    assert cause.startswith("icechunk session: ")
    # The name the session holds is not a known one, so it is not shown.
    assert "unknown variant `<redacted>`, expected `PythonCredentialsFetcher`" in cause
    assert "PythonCredentialsFetchXX" not in _all_text_of(excinfo.value)


def _static_credentials() -> icechunk.S3StaticCredentials:
    return icechunk.S3StaticCredentials(access_key_id="a", secret_access_key="b")


@pytest.fixture(scope="module")
def static_session(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """Session bytes with static S3 credentials; each test edits a copy."""
    tmp_path = tmp_path_factory.mktemp("static-session")
    key, secret, token = CREDENTIALS
    credentials = icechunk.s3_credentials(
        access_key_id=key, secret_access_key=secret, session_token=token
    )
    blob = _virtual_session_bytes(tmp_path, credentials)
    assert blob.count(b"\xa6static") == 1
    return blob


OPEN_AND_REOPEN = pytest.mark.parametrize("open_", [_open, _reopen], ids=["open", "reopen"])


@pytest.mark.parametrize("value", CREDENTIALS + TAG_SHAPED_SECRETS)
@OPEN_AND_REOPEN
def test_a_credential_in_the_place_of_a_tag_is_redacted(
    static_session: bytes, open_: Callable[[bytes], Any], value: str
) -> None:
    """Credentials are stored by position, so a layout of another version can
    put one where a tag is expected, and serde quotes the tag it rejects.
    Whatever the value looks like, it is not one of icechunk's tag names."""
    shifted = static_session.replace(b"\xa6static", _msgpack_str(value))
    with pytest.raises(ValueError) as excinfo:
        open_(shifted)
    _assert_explained(excinfo.value)
    assert "unknown variant `<redacted>`, expected one of `from_env`" in str(excinfo.value)
    text = _all_text_of(excinfo.value)
    for secret in CREDENTIALS + TAG_SHAPED_SECRETS:
        assert secret not in text


@pytest.mark.parametrize("value", HOSTILE_SECRETS.values(), ids=HOSTILE_SECRETS.keys())
@OPEN_AND_REOPEN
def test_a_value_holding_the_text_around_a_value_is_redacted(
    static_session: bytes, open_: Callable[[bytes], Any], value: str
) -> None:
    shifted = static_session.replace(b"\xa6static", _msgpack_str(value))
    with pytest.raises(ValueError) as excinfo:
        open_(shifted)
    _assert_explained(excinfo.value)
    assert str(excinfo.value).endswith(
        "unknown variant `<redacted>`, expected one of "
        "`from_env`, `anonymous`, `static`, `refreshable`"
    )
    text = _all_text_of(excinfo.value)
    for secret in HALVES + CREDENTIALS:
        assert secret not in text


@pytest.mark.parametrize(
    "tag", ["s3_requester_pays", "gcs_requester_pays", "http_access", "ObjectStorage"]
)
@OPEN_AND_REOPEN
def test_a_known_tag_is_still_named(
    static_session: bytes, open_: Callable[[bytes], Any], tag: str
) -> None:
    """Tags of icechunk 2.6 that this crate does not know, as requester-pays
    credentials were (#258), and tags it knows, in another place."""
    renamed = static_session.replace(b"\xa6static", _msgpack_str(tag))
    with pytest.raises(ValueError) as excinfo:
        open_(renamed)
    assert f"unknown variant `{tag}`, expected one of `from_env`" in str(excinfo.value)
    _assert_explained(excinfo.value)
    restored = pickle.loads(pickle.dumps(excinfo.value))
    assert str(restored) == str(excinfo.value)


def test_the_fetcher_tag_is_still_named_where_a_pickled_array_is_reopened(
    static_session: bytes,
) -> None:
    """The name the Python side looks for on an open
    (`_is_python_credentials_fetcher_error`)."""
    renamed = static_session.replace(b"\xa6static", _msgpack_str("PythonCredentialsFetcher"))
    with pytest.raises(ValueError) as excinfo:
        _reopen(renamed)
    assert "unknown variant `PythonCredentialsFetcher`, expected one of" in str(excinfo.value)
    with pytest.raises(ValueError, match="a credentials fetcher the Rust core") as excinfo:
        _open(renamed)
    assert "unknown variant `PythonCredentialsFetcher`" in str(excinfo.value.__cause__)


#: Made-up secrets for the place of a URL, whose error ends with the value:
#: nothing after it is text of the code, whatever the value says.
URL_SECRETS = {
    "plain": "Zq9XkP2mLw8RtY5v",
    "expected": "Zq9XkP2m, expected Lw8RtY5v",
    "there-are-no": "Zq9XkP2m, there are no Lw8RtY5v",
    "double-quote-expected": 'Zq9XkP2m", expected Lw8RtY5v',
    "known-tag-expected": "static, expected Zq9XkP2m Lw8RtY5v",
    "known-tag-double-quote-expected": 'static", expected Zq9XkP2m Lw8RtY5v',
    "serde-message": "unknown variant `static`, expected Zq9XkP2m Lw8RtY5v",
}


@pytest.fixture(scope="module")
def local_session(tmp_path_factory: pytest.TempPathFactory) -> tuple[bytes, bytes]:
    """Session bytes of a local repository, and its storage as they hold it."""
    path = tmp_path_factory.mktemp("local-session") / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    blob = repo.readonly_session("main")._session.as_bytes()
    storage = (
        b"\x82"
        + _msgpack_str("type")
        + _msgpack_str("ObjectStorage")
        + _msgpack_str("backend")
        + b"\x82"
        + _msgpack_str("object_store_provider_type")
        + _msgpack_str("local_file_system_object_store_provider")
        + _msgpack_str("path")
        + _msgpack_str(str(path))
    )
    assert storage in blob
    return blob, storage


@pytest.mark.parametrize("value", URL_SECRETS.values(), ids=URL_SECRETS.keys())
@OPEN_AND_REOPEN
def test_a_value_that_ends_an_error_of_another_crate_is_redacted_to_the_end(
    local_session: tuple[bytes, bytes], open_: Callable[[bytes], Any], value: str
) -> None:
    """The url crate quotes the URL it cannot parse last (`RedirectStorage`),
    so a value there that holds serde's `, expected ` has no text after it."""
    blob, storage = local_session
    redirect = (
        b"\x82"
        + _msgpack_str("type")
        + _msgpack_str("RedirectStorage")
        + _msgpack_str("url")
        + _msgpack_str(value)
    )
    with pytest.raises(ValueError) as excinfo:
        open_(blob.replace(storage, redirect))
    _assert_explained(excinfo.value)
    assert str(excinfo.value).endswith('relative URL without a base: "<redacted>"')
    text = _all_text_of(excinfo.value)
    for secret in HALVES:
        assert secret not in text


def test_store_failure_of_a_decodable_session_is_not_explained(tiny_icechunk_repo: Path) -> None:
    blob = _session(tiny_icechunk_repo)._session.as_bytes()
    rustytree.clear_session_cache()
    shutil.rmtree(tiny_icechunk_repo / "snapshots")
    with pytest.raises(RuntimeError) as excinfo:
        _open(blob)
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
