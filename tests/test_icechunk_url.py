"""Icechunk repositories on S3 opened from their URL (issue #289).

``xr.open_datatree("s3://bucket/prefix", engine="rustytree", branch="main")``
opens the repository in Rust, through icechunk's own ``Repository::open``
and ``readonly_session``: one client, and one download of the snapshot. An
``s3://`` URL is an icechunk repository when ``branch=``, ``tag=`` or
``snapshot_id=`` is given, and a plain Zarr store otherwise; nothing is
detected.

No real S3 here: the `s3` fixture of `conftest.py` serves a local repository's
files on 127.0.0.1 and records each request. Every open is compared with the
open of an icechunk-python session on the same stand-in at the same snapshot.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

import icechunk
import numpy as np
import pytest
import xarray as xr
from conftest import S3_BUCKET as BUCKET
from conftest import (
    S3Stub,
    backend_array_of,
    handle_of,
    rustytree_requests,
    s3_endpoint,
    s3_options,
    same_value,
)

#: Where the repository sits in the bucket.
PREFIX = "data/repo"
URL = f"s3://{BUCKET}/{PREFIX}"

#: Static credentials no pickle, error, log line or repr may hold.
KEY_ID = "AKIDMARKER289KEYID"
SECRET = "SECRETMARKER289secretaccesskey"
TOKEN = "TOKENMARKER289sessiontoken"
MARKERS = (KEY_ID, SECRET, TOKEN)


def _assert_no_marker(text: str | bytes) -> None:
    """None of the static credentials is in `text`."""
    for marker in MARKERS:
        found = marker.encode() if isinstance(text, bytes) else marker
        assert found not in text, marker


class Repo(NamedTuple):
    """The repository `repo` serves: its directory and three snapshot ids."""

    path: Path
    #: The first commit of `main`, tagged `v1`.
    first: str
    #: The tip of `main`.
    main: str
    #: The tip of the branch `dev`, made from `first`.
    dev: str


#: Values that do not compress, so that their chunks are not inlined.
_BIG = np.random.default_rng(289).random(2000)


def _tree(scale: float) -> xr.DataTree:
    """Three groups, each with its own dimension coordinate; a chunked
    variable, a time coordinate and a string variable among them."""
    root = xr.Dataset(
        {
            "temp": (("x", "y"), scale * np.arange(12.0).reshape(4, 3)),
            # Too large for icechunk to keep in a manifest (its inline limit
            # is 512 bytes): each of its two chunks is an object under
            # `chunks/`.
            "big": ("w", scale * _BIG),
        },
        coords={"x": np.arange(4), "y": [10.0, 20.0, 30.0]},
        attrs={"title": "root", "scale": scale},
    ).chunk(x=2, w=1000)
    a = xr.Dataset(
        {"v": ("t", scale * np.arange(6, dtype="float32"))},
        coords={"t": np.arange("2026-01-01", "2026-01-07", dtype="datetime64[D]")},
        attrs={"title": "a"},
    ).chunk(t=4)
    b = xr.Dataset(
        {"name": ("z", np.array(["one", "two"], dtype=np.dtypes.StringDType()))},
        coords={"z": [1, 2]},
        attrs={"nested": {"k": [1, 2]}},
    )
    return xr.DataTree.from_dict({"/": root, "/a": a, "/a/b": b})


def _commit(repo: icechunk.Repository, branch: str, scale: float, mode: str) -> str:
    session = repo.writable_session(branch)
    _tree(scale).to_zarr(session.store, zarr_format=3, consolidated=False, mode=mode)
    return session.commit(f"scale {scale}")


@pytest.fixture
def repo(s3: S3Stub, tmp_path: Path) -> Repo:
    """A repository with two commits on `main`, a tag `v1` on the first and
    a branch `dev` from it, uploaded to `s3` under `PREFIX`."""
    path = tmp_path / "repo"
    repository = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    first = _commit(repository, "main", 1.0, "w")
    repository.create_tag("v1", first)
    repository.create_branch("dev", first)
    main = _commit(repository, "main", 2.0, "w")
    dev = _commit(repository, "dev", 3.0, "w")
    s3.put_tree(path, PREFIX)
    return Repo(path, first, main, dev)


def _session_store(s3: S3Stub, **version: str) -> Any:
    """The store of an icechunk-python session on the stand-in: what a user
    passes today, and what every URL open is compared with."""
    storage = icechunk.s3_storage(
        bucket=BUCKET,
        prefix=PREFIX,
        endpoint_url=s3_endpoint(s3),
        allow_http=True,
        anonymous=True,
        force_path_style=True,
        region="us-east-1",
    )
    return icechunk.Repository.open(storage).readonly_session(**version).store


def _static_options(s3: S3Stub) -> dict[str, object]:
    """`storage_options` with static keys (the stand-in checks no signature)."""
    return {
        "endpoint": s3_endpoint(s3),
        "allow_http": True,
        "region": "us-east-1",
        "access_key_id": KEY_ID,
        "secret_access_key": SECRET,
        "session_token": TOKEN,
    }


def _keys(s3: S3Stub, kind: str) -> list[str]:
    """The keys under `PREFIX` requested so far, relative to it, whose first
    segment is `kind` (`"snapshots"`, `"repo"`, ...)."""
    root = f"{PREFIX}/"
    keys = [read.key.removeprefix(root) for read in s3.reads if read.key.startswith(root)]
    return [key for key in keys if key.split("/")[0] == kind]


# ---- Requests -------------------------------------------------------------


@pytest.mark.parametrize(
    "open_kwargs",
    [{}, {"lazy_indexes": True}, {"group": "/a"}],
    ids=["default", "lazy", "group"],
)
def test_first_open_downloads_the_snapshot_once(
    s3: S3Stub, repo: Repo, open_kwargs: dict[str, Any]
) -> None:
    """One client: the walk and icechunk's manifest preload share one asset
    manager, so the snapshot is requested once. The session path requests
    it twice (once by icechunk-python's preload, once by rustytree)."""
    tree = xr.open_datatree(
        URL, engine="rustytree", branch="main", storage_options=s3_options(s3), **open_kwargs
    )
    tree.load()
    assert _keys(s3, "snapshots") == [f"snapshots/{repo.main}"]
    # `Repository::open` and `readonly_session` each read the repository
    # file; step 2 of #289 is to read it once.
    assert _keys(s3, "repo") == ["repo", "repo"]
    # Path-style addressing, as an endpoint asks for: the bucket is in the
    # path of every request.
    assert all(line.split()[1].startswith(f"/{BUCKET}/") for line in s3.requests), s3.requests

    s3.reads.clear()
    xr.open_datatree(_session_store(s3, branch="main"), engine="rustytree", **open_kwargs).load()
    assert _keys(s3, "snapshots") == [f"snapshots/{repo.main}"] * 2


def test_plain_url_sends_the_requests_it_sent_before(s3: S3Stub, tmp_path: Path) -> None:
    """Without a version keyword an `s3://` URL is a plain Zarr store: no
    request for a repository file, and the requests of a consolidated open."""
    path = tmp_path / "store.zarr"
    _tree(1.0).to_zarr(path, zarr_format=3, consolidated=True)
    s3.put_tree(path, "plain.zarr")
    sent = rustytree_requests(s3, "plain.zarr", xr.open_datatree, lazy_indexes=True)
    assert sent == Counter({"get zarr.json": 1})
    sent = rustytree_requests(s3, "plain.zarr", xr.open_datatree, lazy_indexes=True, branch=None)
    assert sent == Counter({"get zarr.json": 1})


def test_repeat_open_and_in_process_pickle_reuse_the_live_session(s3: S3Stub, repo: Repo) -> None:
    """A handle unpickled in the process that opened it reads through the
    live session (the session cache holds it under the session's bytes), so
    no second snapshot download."""
    tree = xr.open_datatree(
        URL, engine="rustytree", branch="main", storage_options=s3_options(s3), chunks={}
    )
    revived = pickle.loads(pickle.dumps(tree["a/v"]))
    np.testing.assert_array_equal(revived.values, 2.0 * np.arange(6, dtype="float32"))
    assert _keys(s3, "snapshots") == [f"snapshots/{repo.main}"]


# ---- The same tree as a session open ---------------------------------------


def _assert_same_dataset(actual: xr.Dataset, expected: xr.Dataset, what: str) -> None:
    """Names, dims, dtypes, attrs, encodings (but `source`), index types, and
    the bytes of every variable."""
    assert list(actual.variables) == list(expected.variables), what
    assert dict(actual.sizes) == dict(expected.sizes), what
    assert actual.attrs == expected.attrs, what
    drop_source = lambda encoding: {k: v for k, v in encoding.items() if k != "source"}  # noqa: E731
    assert drop_source(actual.encoding) == drop_source(expected.encoding), what
    assert {name: type(index) for name, index in actual.xindexes.items()} == {
        name: type(index) for name, index in expected.xindexes.items()
    }, what
    for name, variable in expected.variables.items():
        got = actual.variables[name]
        assert got.dims == variable.dims, (what, name)
        assert got.dtype == variable.dtype, (what, name)
        assert got.attrs == variable.attrs, (what, name)
        assert got.encoding.keys() == variable.encoding.keys(), (what, name)
        for key, value in variable.encoding.items():
            assert same_value(got.encoding[key], value), (what, name, key)
        if variable.dtype.kind == "T":
            assert got.values.tolist() == variable.values.tolist(), (what, name)
        else:
            assert got.values.tobytes() == variable.values.tobytes(), (what, name)
    xr.testing.assert_identical(actual, expected)


_VERSIONS = {
    "branch-main": lambda repo: {"branch": "main"},
    "branch-dev": lambda repo: {"branch": "dev"},
    "tag": lambda repo: {"tag": "v1"},
    "snapshot": lambda repo: {"snapshot_id": repo.first},
    "snapshot-of-dev": lambda repo: {"snapshot_id": repo.dev},
}


@pytest.mark.parametrize("version", list(_VERSIONS))
@pytest.mark.parametrize("group", [None, "/a"], ids=["root", "group"])
@pytest.mark.parametrize("lazy_indexes", [False, True], ids=["eager", "lazy"])
def test_tree_is_the_session_tree_at_the_same_snapshot(
    s3: S3Stub, repo: Repo, version: str, group: str | None, lazy_indexes: bool
) -> None:
    kwargs = _VERSIONS[version](repo)
    open_kwargs: dict[str, Any] = {"engine": "rustytree", "lazy_indexes": lazy_indexes}
    if group is not None:
        open_kwargs["group"] = group
    url_kwargs = {**open_kwargs, **kwargs, "storage_options": s3_options(s3)}

    # The session reads the snapshot the URL open resolved to.
    session_store = _session_store(s3, **kwargs)
    assert (
        session_store.session.snapshot_id
        == {
            "branch-main": repo.main,
            "branch-dev": repo.dev,
            "tag": repo.first,
            "snapshot": repo.first,
            "snapshot-of-dev": repo.dev,
        }[version]
    )

    actual = xr.open_datatree(URL, **url_kwargs)
    expected = xr.open_datatree(session_store, **open_kwargs)
    assert list(actual.groups) == list(expected.groups)
    for path in expected.groups:
        _assert_same_dataset(
            actual[path].to_dataset(inherit=False),
            expected[path].to_dataset(inherit=False),
            f"open_datatree {path}",
        )
    xr.testing.assert_identical(actual, expected)

    actual_groups = xr.open_groups(URL, **url_kwargs)
    expected_groups = xr.open_groups(session_store, **open_kwargs)
    assert list(actual_groups) == list(expected_groups)
    for path, dataset in expected_groups.items():
        _assert_same_dataset(actual_groups[path], dataset, f"open_groups {path}")

    _assert_same_dataset(
        xr.open_dataset(URL, **url_kwargs),
        xr.open_dataset(session_store, **open_kwargs),
        "open_dataset",
    )


def test_versions_differ(s3: S3Stub, repo: Repo) -> None:
    """Each keyword reads its own snapshot, not the tip of `main`."""
    options = s3_options(s3)
    scale = lambda **version: xr.open_dataset(  # noqa: E731
        URL, engine="rustytree", storage_options=options, **version
    ).attrs["scale"]
    assert scale(branch="main") == 2.0
    assert scale(branch="dev") == 3.0
    assert scale(tag="v1") == 1.0
    assert scale(snapshot_id=repo.first) == 1.0


def test_repository_at_the_bucket_root(s3: S3Stub, tmp_path: Path) -> None:
    """`s3://bucket` with no prefix: icechunk finds the key layout itself."""
    path = tmp_path / "root-repo"
    repository = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    _commit(repository, "main", 1.0, "w")
    s3.put_tree(path, "")
    tree = xr.open_datatree(
        f"s3://{BUCKET}", engine="rustytree", branch="main", storage_options=s3_options(s3)
    )
    assert tree.attrs["scale"] == 1.0
    np.testing.assert_array_equal(tree["temp"].values, np.arange(12.0).reshape(4, 3))


# ---- Keywords and errors ----------------------------------------------------


@pytest.mark.parametrize(
    "version",
    [
        {"branch": "main", "tag": "v1"},
        {"branch": "main", "snapshot_id": "X"},
        {"tag": "v1", "snapshot_id": "X"},
        {"branch": "main", "tag": "v1", "snapshot_id": "X"},
    ],
    ids=["branch-tag", "branch-snapshot", "tag-snapshot", "all"],
)
@pytest.mark.parametrize("open_", [xr.open_datatree, xr.open_groups, xr.open_dataset])
def test_two_versions_together_are_refused(
    s3: S3Stub, repo: Repo, open_: Any, version: dict[str, str]
) -> None:
    version = {k: (repo.first if k == "snapshot_id" else v) for k, v in version.items()}
    with pytest.raises(ValueError, match="at most one of `branch`, `tag` and `snapshot_id`"):
        open_(URL, engine="rustytree", storage_options=s3_options(s3), **version)
    assert not s3.requests


#: Versions the repository of `repo` does not have, and how an error names each.
_MISSING_VERSIONS = [
    pytest.param({"branch": "nope"}, 'branch "nope"', id="branch"),
    pytest.param({"tag": "v9"}, 'tag "v9"', id="tag"),
    pytest.param({"snapshot_id": "0" * 19 + "G"}, f"snapshot {'0' * 19}G", id="snapshot"),
]


def _key_error_of(source: str, **kwargs: Any) -> str:
    """The message of the `KeyError` that opening `source` raises."""
    with pytest.raises(KeyError) as excinfo:
        xr.open_datatree(source, engine="rustytree", **kwargs)
    return excinfo.value.args[0]


@pytest.mark.parametrize(("version", "name"), _MISSING_VERSIONS)
def test_missing_version_is_a_key_error_that_names_it(
    s3: S3Stub, repo: Repo, version: dict[str, str], name: str
) -> None:
    message = _key_error_of(URL, storage_options=s3_options(s3), **version)
    assert f"{name} not found in the icechunk repository at {URL}" in message


def test_malformed_snapshot_id_is_refused_before_any_request(s3: S3Stub, repo: Repo) -> None:
    with pytest.raises(ValueError, match="is not an icechunk snapshot id"):
        xr.open_datatree(
            URL, engine="rustytree", snapshot_id="not-an-id", storage_options=s3_options(s3)
        )
    assert not s3.requests


def test_missing_repository_is_a_key_error_that_names_the_url(s3: S3Stub, repo: Repo) -> None:
    with pytest.raises(KeyError, match=f"no icechunk repository at s3://{BUCKET}/nothing/here"):
        xr.open_datatree(
            f"s3://{BUCKET}/nothing/here",
            engine="rustytree",
            branch="main",
            storage_options=s3_options(s3),
        )


def test_missing_group_is_a_key_error(s3: S3Stub, repo: Repo) -> None:
    with pytest.raises(KeyError, match="not found in store"):
        xr.open_datatree(
            URL, engine="rustytree", branch="main", group="/nope", storage_options=s3_options(s3)
        )


@pytest.mark.parametrize("open_", [xr.open_datatree, xr.open_groups, xr.open_dataset])
def test_repository_url_without_a_version_hints_at_the_keywords(
    s3: S3Stub, repo: Repo, open_: Any
) -> None:
    """Nothing is detected: without a version keyword the URL is read as a
    plain store, and the error for its missing `zarr.json` says how to open
    an icechunk repository."""
    with pytest.raises(KeyError) as excinfo:
        open_(URL, engine="rustytree", storage_options=s3_options(s3))
    message = str(excinfo.value)
    assert f"no object {URL}/zarr.json" in message
    assert "pass `branch=`, `tag=` or `snapshot_id=`" in message
    # Only the plain store's metadata was asked for: no probe of the
    # repository.
    assert not _keys(s3, "repo")


def test_storage_options_are_checked(s3: S3Stub, repo: Repo) -> None:
    with pytest.raises(ValueError, match="unknown s3 storage option: `regin`") as excinfo:
        xr.open_datatree(URL, engine="rustytree", branch="main", storage_options={"regin": SECRET})
    assert SECRET not in str(excinfo.value)
    with pytest.raises(ValueError, match="`allow_http: True`") as excinfo:
        xr.open_datatree(
            URL,
            engine="rustytree",
            branch="main",
            storage_options={"endpoint": s3_endpoint(s3), "anon": True},
        )
    assert s3_endpoint(s3) not in str(excinfo.value)
    with pytest.raises(ValueError, match="`access_key_id` and `secret_access_key` go together"):
        xr.open_datatree(
            URL,
            engine="rustytree",
            branch="main",
            storage_options={**s3_options(s3), "anon": False, "secret_access_key": SECRET},
        )
    assert not s3.requests


def test_open_without_a_region_says_so(s3: S3Stub, monkeypatch: pytest.MonkeyPatch) -> None:
    """The AWS SDK has no default region: with none in the options, the
    environment (cleared by `s3`) or a profile, it fails before any request,
    and the error names the missing option."""
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    with pytest.raises(RuntimeError, match="No `region` was given in `storage_options`"):
        xr.open_datatree(URL, engine="rustytree", branch="main", storage_options={"anon": True})
    assert not s3.requests


def test_tag_and_snapshot_id_with_a_session_are_refused(s3: S3Stub, repo: Repo) -> None:
    """A session already reads one version; `branch` stays ignored there, as
    it always was."""
    store = _session_store(s3, branch="main")
    for version in ({"tag": "v1"}, {"snapshot_id": repo.first}):
        with pytest.raises(ValueError, match="cannot be given with an icechunk session"):
            xr.open_datatree(store, engine="rustytree", **version)
    assert xr.open_datatree(store, engine="rustytree", branch="dev").attrs["scale"] == 2.0


def test_local_paths_take_the_version_keywords(repo: Repo, tmp_path: Path) -> None:
    """A local repository opens at a tag or a snapshot too; a plain
    directory has no versions."""
    local = str(repo.path)
    scale = lambda **version: xr.open_dataset(local, engine="rustytree", **version).attrs["scale"]  # noqa: E731
    assert scale() == 2.0
    assert scale(branch="dev") == 3.0
    assert scale(tag="v1") == 1.0
    assert scale(snapshot_id=repo.first) == 1.0

    plain = tmp_path / "plain.zarr"
    _tree(1.0).to_zarr(plain, zarr_format=3)
    assert xr.open_dataset(str(plain), engine="rustytree", branch="main").attrs["scale"] == 1.0
    for version in ({"tag": "v1"}, {"snapshot_id": repo.first}):
        with pytest.raises(ValueError, match="select a version of an icechunk repository"):
            xr.open_dataset(str(plain), engine="rustytree", **version)


@pytest.mark.parametrize(("version", "name"), _MISSING_VERSIONS)
def test_missing_version_or_repository_is_one_key_error_on_s3_and_on_a_local_path(
    s3: S3Stub, repo: Repo, tmp_path: Path, version: dict[str, str], name: str
) -> None:
    """The same mistake gives the same error wherever the repository is
    (#297): only the location in the message differs."""
    options = s3_options(s3)
    local = _key_error_of(str(repo.path), **version)
    assert f"{name} not found in the icechunk repository at {repo.path}" in local
    remote = _key_error_of(URL, storage_options=options, **version)
    assert local.replace(str(repo.path), URL) == remote

    absent, absent_url = str(tmp_path / "absent"), f"s3://{BUCKET}/absent"
    local = _key_error_of(absent, **version)
    assert f"no icechunk repository at {absent}" in local
    remote = _key_error_of(absent_url, storage_options=options, **version)
    assert local.replace(absent, absent_url) == remote


def test_other_failures_of_a_local_path_keep_their_type(repo: Repo, tmp_path: Path) -> None:
    """Only a repository or version that is not there is a `KeyError`."""
    # Without a version keyword nothing says a repository was meant.
    with pytest.raises(OSError, match="failed to open local filesystem"):
        xr.open_datatree(str(tmp_path / "absent"), engine="rustytree")
    # A directory that is there and holds no repository may be a plain store.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="select a version of an icechunk repository"):
        xr.open_datatree(str(empty), engine="rustytree", tag="v1")
    # A path that cannot be checked (here, below a regular file) is not known
    # to be absent.
    file = tmp_path / "file"
    file.write_text("x")
    with pytest.raises(OSError, match="failed to open local filesystem"):
        xr.open_datatree(str(file / "repo"), engine="rustytree", branch="main")
    with pytest.raises(ValueError, match="select a version of an icechunk repository"):
        xr.open_datatree(str(file / "repo"), engine="rustytree", tag="v1")
    # A repository that cannot be read.
    (repo.path / "repo").write_bytes(b"junk")
    with pytest.raises(RuntimeError, match="failed to open repository at"):
        xr.open_datatree(str(repo.path), engine="rustytree", branch="main")


# ---- Pickles and secrets ------------------------------------------------------

#: Unpickles the DataArray in argv[1] and prints its values.
_REVIVE = """
import pickle, sys
with open(sys.argv[1], "rb") as f:
    array = pickle.load(f)
print(array.values.tolist())
"""


def _revive_in_a_new_process(blob: bytes, tmp_path: Path, env: dict[str, str]) -> str:
    """The output of a fresh interpreter (not a fork) that unpickles `blob`
    and reads it."""
    path = tmp_path / "array.pickle"
    path.write_bytes(blob)
    result = subprocess.run(
        [sys.executable, "-c", _REVIVE, str(path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_anonymous_arrays_pickle_and_reopen_in_another_process(
    s3: S3Stub, repo: Repo, tmp_path: Path
) -> None:
    tree = xr.open_datatree(
        URL, engine="rustytree", tag="v1", storage_options=s3_options(s3), chunks={}
    )
    blob = pickle.dumps(tree["temp"])
    expected = np.arange(12.0).reshape(4, 3).tolist()
    assert _revive_in_a_new_process(blob, tmp_path, dict(os.environ)) == str(expected)


def test_environment_credentials_pickle_without_the_secret(
    s3: S3Stub, repo: Repo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no key in `storage_options` the credentials are icechunk's
    `FromEnv`: each process reads its own environment, and the pickle holds
    the word, not the keys."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", KEY_ID)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("AWS_SESSION_TOKEN", TOKEN)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    options = {"endpoint": s3_endpoint(s3), "allow_http": True, "region": "us-east-1"}
    tree = xr.open_datatree(
        URL, engine="rustytree", branch="main", storage_options=options, chunks={}
    )
    blob = pickle.dumps(tree["temp"])
    _assert_no_marker(blob)
    assert b"from_env" in blob
    expected = (2.0 * np.arange(12.0).reshape(4, 3)).tolist()
    assert _revive_in_a_new_process(blob, tmp_path, dict(os.environ)) == str(expected)


def _chain(exc: BaseException | None) -> str:
    """The text of `exc` and of every exception it chains to."""
    parts = []
    while exc is not None:
        parts += [str(exc), repr(exc)]
        exc = exc.__cause__ or exc.__context__
    return "\n".join(parts)


def test_static_keys_open_and_read_but_refuse_to_pickle(s3: S3Stub, repo: Repo) -> None:
    def open_(**kwargs: Any) -> xr.DataTree:
        return xr.open_datatree(
            URL, engine="rustytree", branch="main", storage_options=_static_options(s3), **kwargs
        )

    tree, dask_tree = open_(), open_(chunks={})
    expected = 2.0 * np.arange(12.0).reshape(4, 3)
    np.testing.assert_array_equal(dask_tree["temp"].values, expected)

    # Lazy arrays, with and without dask, alone or in a Dataset or a tree.
    for target in (tree["temp"], tree["a"].to_dataset(), tree, dask_tree["temp"], dask_tree):
        with pytest.raises(ValueError) as excinfo:
            pickle.dumps(target)
        message = _chain(excinfo.value)
        assert "static keys in `storage_options`" in message
        assert "through the environment" in message
        assert "icechunk session" in message
        _assert_no_marker(message)
    # The Rust handle itself carries no way to reopen the store, so it
    # refuses too, with the message of every handle that has none.
    with pytest.raises(ValueError, match="not picklable") as excinfo:
        pickle.dumps(handle_of(tree["temp"]))
    _assert_no_marker(_chain(excinfo.value))

    # Nothing a user prints holds a key either.
    shown = repr(tree) + repr(tree["temp"]) + repr(handle_of(tree["temp"]))
    shown += repr([node.to_dataset().encoding for node in tree.subtree])
    shown += repr([var.encoding for node in tree.subtree for var in node.variables.values()])
    _assert_no_marker(shown)

    # Loaded, the tree holds no handle and pickles, without the keys.
    blob = pickle.dumps(tree.load())
    _assert_no_marker(blob)
    xr.testing.assert_identical(pickle.loads(blob), tree)
    np.testing.assert_array_equal(tree["temp"].values, expected)


def test_static_keys_with_lazy_indexes_refuse_to_pickle(s3: S3Stub, repo: Repo) -> None:
    tree = xr.open_datatree(
        URL,
        engine="rustytree",
        branch="main",
        storage_options=_static_options(s3),
        lazy_indexes=True,
    )
    with pytest.raises(ValueError, match="static keys in `storage_options`") as excinfo:
        pickle.dumps(tree)
    _assert_no_marker(_chain(excinfo.value))


@pytest.mark.parametrize("kind", ["manifests", "chunks"])
def test_no_error_of_a_read_with_static_keys_holds_a_key(s3: S3Stub, repo: Repo, kind: str) -> None:
    """A read the server refuses after the open, echoing the credentials: of
    a manifest, or of a chunk object."""
    # Refused from the start, so that icechunk's manifest preload cannot
    # have fetched a manifest the read then would not ask for.
    s3.echo_credentials = True
    refused = [key for key in s3.objects if key.startswith(f"{PREFIX}/{kind}/")]
    assert refused
    s3.refused.update(dict.fromkeys(refused, 403))
    tree = xr.open_datatree(
        URL,
        engine="rustytree",
        branch="main",
        storage_options=_static_options(s3),
        lazy_indexes=True,
    )
    s3.reads.clear()
    with pytest.raises(Exception) as excinfo:  # noqa: PT011 (any error; its text is the point)
        tree["big"].values
    assert {read.key for read in s3.reads} & set(refused), s3.reads
    _assert_no_marker(_chain(excinfo.value))


def test_static_key_array_copies(s3: S3Stub, repo: Repo) -> None:
    """The refusal is for pickling: a shallow copy of the backend array, which
    `copy` also makes through `__reduce_ex__`, still works."""
    import copy

    tree = xr.open_datatree(
        URL, engine="rustytree", branch="main", storage_options=_static_options(s3)
    )
    array = backend_array_of(tree["temp"])
    copied = copy.copy(array)
    assert copied._handle is array._handle
    with pytest.raises(ValueError, match="static keys"):
        pickle.dumps(copied)
    np.testing.assert_array_equal(tree["temp"].copy().values, 2.0 * np.arange(12.0).reshape(4, 3))


@pytest.mark.parametrize(
    "failure",
    ["missing-branch", "missing-repository", "refused", "refused-snapshot", "bad-option"],
)
def test_no_error_of_a_static_key_open_holds_a_key(s3: S3Stub, repo: Repo, failure: str) -> None:
    """Also when the server echoes the credentials it was sent, as S3 does
    with the access key id of a refused request."""
    options = _static_options(s3)
    url, version = URL, {"branch": "main"}
    s3.echo_credentials = True
    if failure == "missing-branch":
        version = {"branch": "nope"}
    elif failure == "missing-repository":
        url = f"s3://{BUCKET}/nothing"
    elif failure == "refused":
        s3.refused[f"{PREFIX}/repo"] = 403
    elif failure == "refused-snapshot":
        s3.refused[f"{PREFIX}/snapshots/{repo.main}"] = 403
    else:
        options["anon"] = SECRET
    with pytest.raises((KeyError, ValueError, RuntimeError, OSError)) as excinfo:
        xr.open_datatree(url, engine="rustytree", storage_options=options, **version)
    message = _chain(excinfo.value)
    _assert_no_marker(message)


#: Opens the repository at argv[1] (endpoint) with static keys, reads an
#: array, tries to pickle it, and fails an open, with logging on.
_LOGGED = f"""
import pickle, sys
import xarray as xr

options = {{
    "endpoint": sys.argv[1], "allow_http": True, "region": "us-east-1",
    "access_key_id": {KEY_ID!r}, "secret_access_key": {SECRET!r}, "session_token": {TOKEN!r},
}}
tree = xr.open_datatree({URL!r}, engine="rustytree", branch="main", storage_options=options)
tree.load()
lazy = xr.open_datatree(
    {URL!r}, engine="rustytree", branch="main", storage_options=options, chunks={{}}
)
try:
    pickle.dumps(lazy)
except ValueError as exc:
    print("refused", exc)
try:
    xr.open_datatree({URL!r}, engine="rustytree", branch="nope", storage_options=options)
except KeyError as exc:
    print("missing", exc)
print("ok")
"""


@pytest.mark.parametrize("level", ["trace", "icechunk=trace", "debug"])
def test_no_log_line_or_timing_line_holds_a_secret(s3: S3Stub, repo: Repo, level: str) -> None:
    """With every log target at its most verbose, and the timing lines on,
    no credential is printed anywhere."""
    env = {k: v for k, v in os.environ.items() if k not in ("RUSTYTREE_LOG", "ICECHUNK_LOG")}
    env.update(RUSTYTREE_LOG=level, RUSTYTREE_TIMING="1")
    result = subprocess.run(
        [sys.executable, "-c", _LOGGED, s3_endpoint(s3)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok"), result.stdout
    assert "session build" in result.stderr
    if level != "debug":
        assert "icechunk" in result.stderr
    _assert_no_marker(result.stdout + result.stderr)


# ---- Environment credentials, and versions under dask ---------------------------


def _chunk_signers(s3: S3Stub) -> set[str | None]:
    """The access key ids that signed the chunk object requests so far."""
    return {signer for key, signer in s3.signers if key.startswith(f"{PREFIX}/chunks/")}


def test_reopen_with_new_environment_credentials_reads_with_them(
    s3: S3Stub, repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session's bytes say `from_env`, not which keys: a second open
    after the environment changed must not read through the first open's
    cached session, which would sign with the old keys."""
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    options = {"endpoint": s3_endpoint(s3), "allow_http": True, "region": "us-east-1"}

    def read_big(key_id: str) -> np.ndarray:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", key_id)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
        s3.signers.clear()
        tree = xr.open_datatree(
            URL, engine="rustytree", branch="main", storage_options=options, lazy_indexes=True
        )
        return tree["big"].values

    np.testing.assert_array_equal(read_big("OLDKEYID289"), 2.0 * _BIG)
    assert _chunk_signers(s3) == {"OLDKEYID289"}
    np.testing.assert_array_equal(read_big("NEWKEYID289"), 2.0 * _BIG)
    assert _chunk_signers(s3) == {"NEWKEYID289"}
    assert {signer for _, signer in s3.signers} == {"NEWKEYID289"}


def _move_main(s3: S3Stub, repo: Repo, scale: float) -> str:
    """Commit a new tree to `main` and upload the repository again."""
    repository = icechunk.Repository.open(icechunk.local_filesystem_storage(str(repo.path)))
    snapshot = _commit(repository, "main", scale, "w")
    s3.put_tree(repo.path, PREFIX)
    return snapshot


def test_dask_names_do_not_tell_two_tips_of_a_branch_apart(s3: S3Stub, repo: Repo) -> None:
    """Pinned, because it is documented: with `chunks=`, xarray names the
    dask arrays from the URL and the keywords, not from the snapshot a
    branch resolved to. Two opens of one branch around a commit share their
    names, so one graph holding both computes one version for both;
    `snapshot_id=` (a keyword) gives each its own."""
    options = s3_options(s3)

    def open_(**version: str) -> xr.DataArray:
        return xr.open_datatree(
            URL, engine="rustytree", storage_options=options, chunks={}, **version
        )["temp"]

    before = open_(branch="main")
    moved = _move_main(s3, repo, 5.0)
    after = open_(branch="main")
    expected = np.arange(12.0).reshape(4, 3)
    # Each alone reads its own version.
    np.testing.assert_array_equal(before.values, 2.0 * expected)
    np.testing.assert_array_equal(after.values, 5.0 * expected)
    assert before.data.name == after.data.name

    pinned_before = open_(snapshot_id=repo.main)
    pinned_after = open_(snapshot_id=moved)
    assert pinned_before.data.name != pinned_after.data.name
    np.testing.assert_array_equal((pinned_after - pinned_before).values, 3.0 * expected)
    assert open_(tag="v1").data.name != pinned_before.data.name


def test_missing_snapshot_of_a_version_1_repository_is_a_key_error(
    s3: S3Stub, tmp_path: Path
) -> None:
    """A version-1 repository has no list of snapshots: icechunk fetches the
    one asked for, and the missing object is the missing snapshot."""
    path = tmp_path / "v1"
    repository = icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(path)), spec_version=1
    )
    first = _commit(repository, "main", 1.0, "w")
    s3.put_tree(path, "data/v1")
    url, options = f"s3://{BUCKET}/data/v1", s3_options(s3)
    assert xr.open_dataset(url, engine="rustytree", snapshot_id=first, storage_options=options)
    for version, message in (
        ({"snapshot_id": "0000000000000000000G"}, "snapshot 0000000000000000000G not found"),
        ({"branch": "nope"}, "branch .*nope.* not found"),
        ({"tag": "v9"}, "tag .*v9.* not found"),
    ):
        with pytest.raises(KeyError, match=message):
            xr.open_dataset(url, engine="rustytree", storage_options=options, **version)


# ---- No import of icechunk ---------------------------------------------------

#: Opens argv[1] with the keywords in argv[2:] (`name=value`) and reports
#: whether the Icechunk Python package got imported.
_NO_IMPORT = """
import sys
import xarray as xr

kwargs = dict(arg.split("=", 1) for arg in sys.argv[2:])
options = {}
if "endpoint" in kwargs:
    options = {"endpoint": kwargs.pop("endpoint"), "allow_http": True, "anon": True}
tree = xr.open_datatree(sys.argv[1], engine="rustytree", storage_options=options or None, **kwargs)
tree.load()
print(sorted(tree.groups), "icechunk" in sys.modules)
"""


@pytest.mark.parametrize("source", ["s3-repository", "s3-plain", "local-repository", "local-plain"])
def test_a_string_source_does_not_import_icechunk(
    s3: S3Stub, repo: Repo, tmp_path: Path, source: str
) -> None:
    plain = tmp_path / "plain.zarr"
    _tree(1.0).to_zarr(plain, zarr_format=3)
    s3.put_tree(plain, "plain.zarr")
    endpoint = f"endpoint={s3_endpoint(s3)}"
    argv = {
        "s3-repository": [URL, "branch=main", endpoint],
        "s3-plain": [f"s3://{BUCKET}/plain.zarr", endpoint],
        "local-repository": [str(repo.path), "tag=v1"],
        "local-plain": [str(plain)],
    }[source]
    result = subprocess.run(
        [sys.executable, "-c", _NO_IMPORT, *argv],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['/', '/a', '/a/b'] False"
