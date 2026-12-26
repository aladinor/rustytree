//! icechunk-backed Zarr v3 store.
//!
//! Both entry points return an [`IcechunkBundle`] holding a live
//! `Arc<RwLock<Session>>` paired with a zarrs-compatible store. The
//! session powers the snapshot fast-path metadata walker (see
//! `walk::walk_icechunk_session_snapshot`); the store powers lazy
//! chunk reads via zarrs's `Array::async_retrieve_*` API. They wrap
//! the same underlying `Session` object — `AsyncIcechunkStore`
//! consumes it on construction and we ask for it back via
//! `store.session()`.
//!
//! Three construction paths:
//!   - [`open_local_icechunk`]: open an icechunk repository from a
//!     local-filesystem path. Convenience for zero-credential local dev.
//!   - [`open_s3_icechunk`]: open an icechunk repository on S3 from its
//!     bucket and prefix (#289), for an `s3://` URL given with `branch=`,
//!     `tag=` or `snapshot_id=`. One `Repository::open` and one
//!     `readonly_session`, so one client, and one snapshot download shared
//!     by the walk and icechunk's manifest preload.
//!   - [`bundle_from_session_bytes`]: rehydrate a `Session` from msgpack
//!     bytes produced by `icechunk-python`'s `PySession.as_bytes()`. The
//!     primary path: users construct the icechunk Session themselves
//!     (with whatever branch / credentials / cache config they want),
//!     then hand `session.store` to xarray; we cross the FFI boundary by
//!     unwrapping the Python `IcechunkStore` to bytes.
//!
//! [`cached_bundle_from_session_bytes`] puts the second path behind a
//! process-wide LRU cache keyed by the session bytes, so repeat opens of
//! the same session (and the per-array reopen after unpickling a handle)
//! reuse one live session instead of fetching its snapshot again.
//!
//! The `s3://` URL path that lived here through PR #15 guessed the kind of
//! store with a probe request, always opened `main`, and was removed in
//! PR #16. [`open_s3_icechunk`] is not that: nothing is detected, the caller
//! says the URL is an icechunk repository by naming the version to open, and
//! a session stays the way to use virtual chunks, a custom repository
//! configuration or refreshable credentials.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use icechunk::Repository;
use icechunk::format::{IcechunkFormatErrorKind, SnapshotId};
use icechunk::refs::RefErrorKind;
use icechunk::repository::{RepositoryError, RepositoryErrorKind, VersionInfo};
use icechunk::session::Session;
use icechunk::storage::{
    S3Credentials, S3Options, S3StaticCredentials, StorageErrorKind, new_local_filesystem_storage,
    new_s3_storage,
};
use tokio::sync::RwLock;
use zarrs_icechunk::AsyncIcechunkStore;
use zarrs_storage::AsyncReadableListableStorage;

use crate::error::{Result, RustytreeError};

/// A pre-opened icechunk session paired with the zarrs-compatible store
/// that wraps it. The session is what powers the snapshot fast-path
/// walker (in-memory metadata traversal); the store is what powers
/// lazy chunk reads via zarrs's `Array::async_retrieve_*` API.
///
/// Both wrap the same underlying `icechunk::session::Session` —
/// `AsyncIcechunkStore` consumes it and we ask for it back via
/// `store.session()`, which returns the `Arc<RwLock<Session>>` it
/// holds internally. Two handles, one source of truth.
///
/// Both fields are `Arc`s, so a clone shares the live session and store
/// rather than copying them; the session cache below relies on that.
#[derive(Clone)]
pub(crate) struct IcechunkBundle {
    pub session: Arc<RwLock<Session>>,
    pub store: AsyncReadableListableStorage,
}

/// Wrap an icechunk `Session` so both the snapshot fast-path and the
/// lazy chunk-read path can share it.
fn bundle(session: Session) -> IcechunkBundle {
    let store = AsyncIcechunkStore::new(session);
    let session = store.session();
    IcechunkBundle {
        session,
        store: Arc::new(store),
    }
}

/// Heuristic detector for an on-disk icechunk repository.
///
/// icechunk's local-filesystem layout (as of `icechunk = "2"`) places a
/// `repo` manifest file at the root and a `snapshots/` directory holding
/// immutable snapshot files. Their joint presence is a strong signal —
/// vanilla Zarr v3 stores do not produce either. Branch/tag refs live
/// inside the `repo` file, not in a `refs/` directory.
pub(crate) fn looks_like_icechunk_repo(path: &Path) -> bool {
    path.join("repo").is_file() && path.join("snapshots").is_dir()
}

/// The version of an icechunk repository an open reads, from the `branch`,
/// `tag` and `snapshot_id` keywords: `None` when none is given, an error
/// when more than one is.
pub(crate) fn requested_version(
    branch: Option<&str>,
    tag: Option<&str>,
    snapshot_id: Option<&str>,
) -> Result<Option<VersionInfo>> {
    match (branch, tag, snapshot_id) {
        (None, None, None) => Ok(None),
        (Some(branch), None, None) => Ok(Some(VersionInfo::BranchTipRef(branch.to_string()))),
        (None, Some(tag), None) => Ok(Some(VersionInfo::TagRef(tag.to_string()))),
        (None, None, Some(id)) => SnapshotId::try_from(id)
            .map(|id| Some(VersionInfo::SnapshotId(id)))
            .map_err(|_| {
                RustytreeError::InvalidInput(format!(
                    "snapshot_id {id:?} is not an icechunk snapshot id"
                ))
            }),
        _ => Err(RustytreeError::InvalidInput(
            "pass at most one of `branch`, `tag` and `snapshot_id`".to_string(),
        )),
    }
}

/// `version` as the keyword that asked for it, for error messages.
fn describe_version(version: &VersionInfo) -> String {
    match version {
        VersionInfo::BranchTipRef(branch) => format!("branch {branch:?}"),
        VersionInfo::TagRef(tag) => format!("tag {tag:?}"),
        VersionInfo::SnapshotId(id) => format!("snapshot {id}"),
        // `VersionInfo` is non-exhaustive; no keyword asks for another kind.
        _ => "the requested version".to_string(),
    }
}

/// The two steps of an open, for its errors.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenStep {
    /// `Repository::open`.
    Repository,
    /// `Repository::readonly_session`, which resolves the version.
    Session,
}

impl OpenStep {
    /// What the step failed to do, for a message.
    fn failed_to(self) -> &'static str {
        match self {
            OpenStep::Repository => "open repository",
            OpenStep::Session => "open a read-only session",
        }
    }
}

/// The "not found" error of a `version` the repository at `location` lacks.
fn version_not_found(version: &VersionInfo, location: &str) -> RustytreeError {
    RustytreeError::NotFound(format!(
        "{} not found in the icechunk repository at {location}",
        describe_version(version)
    ))
}

/// The error of an icechunk repository open at `location` (a path or URL)
/// that failed with `err` at `step`.
///
/// A repository, branch, tag or snapshot that is not there is
/// [`RustytreeError::NotFound`] (a `KeyError`), named by `location` and
/// `version`; anything else keeps icechunk's own text. Only the error's kind
/// is printed, not its span trace, and every string of `secrets` in it is
/// replaced, so a credential a server echoes back never reaches the message.
fn open_error(
    err: &RepositoryError,
    step: OpenStep,
    location: &str,
    version: &VersionInfo,
    secrets: &[String],
) -> RustytreeError {
    match &err.kind {
        RepositoryErrorKind::RepositoryDoesntExist => {
            RustytreeError::NotFound(format!("no icechunk repository at {location}"))
        }
        // A version-2 repository looks a version up in its `repo` file (a
        // format error when it is not there), a version-1 one looks a branch
        // or tag up in its ref objects.
        RepositoryErrorKind::Ref(RefErrorKind::RefNotFound(_))
        | RepositoryErrorKind::SnapshotNotFound { .. }
        | RepositoryErrorKind::FormatError(
            IcechunkFormatErrorKind::BranchNotFound { .. }
            | IcechunkFormatErrorKind::TagNotFound { .. }
            | IcechunkFormatErrorKind::SnapshotIdNotFound { .. },
        ) => version_not_found(version, location),
        // A version-1 repository has no list of its snapshots: it fetches
        // the snapshot asked for, and a missing one is a missing object.
        // (icechunk 2.5.0 declares `SnapshotNotFound` and never builds it.)
        RepositoryErrorKind::StorageError(StorageErrorKind::ObjectNotFound)
            if matches!(version, VersionInfo::SnapshotId(_)) && step == OpenStep::Session =>
        {
            version_not_found(version, location)
        }
        kind => RustytreeError::Other(format!(
            "icechunk: failed to {} at {location}: {}",
            step.failed_to(),
            redact_secrets(&kind.to_string(), secrets)
        )),
    }
}

/// `text` with every occurrence of each non-empty string of `secrets`
/// replaced by `<redacted>`.
fn redact_secrets(text: &str, secrets: &[String]) -> String {
    secrets
        .iter()
        .filter(|secret| !secret.is_empty())
        .fold(text.to_string(), |text, secret| {
            text.replace(secret, "<redacted>")
        })
}

/// Open `storage` as an icechunk repository and a read-only session on
/// `version` of it: icechunk's own `Repository::open` and
/// `readonly_session`, so the session shares the repository's client and
/// asset manager, and the snapshot the walk lists is the one icechunk's
/// manifest preload fetches (one download).
async fn open_session(
    storage: Arc<dyn icechunk::Storage + Send + Sync>,
    version: &VersionInfo,
    location: &str,
    secrets: &[String],
) -> Result<Session> {
    let repo = Repository::open(storage)
        .execute()
        .await
        .map_err(|err| open_error(&err, OpenStep::Repository, location, version, secrets))?;
    repo.readonly_session(version)
        .await
        .map_err(|err| open_error(&err, OpenStep::Session, location, version, secrets))
}

/// Open an icechunk repository on local filesystem at `path` and produce
/// an [`IcechunkBundle`] (session + zarrs store) on `version` of it.
pub(crate) async fn open_local_icechunk(
    path: &Path,
    version: &VersionInfo,
) -> Result<IcechunkBundle> {
    let location = path.display().to_string();
    let storage = new_local_filesystem_storage(path).await.map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to open local-filesystem storage at {location}: {err}"
        ))
    })?;
    let session = open_session(storage, version, &location, &[])
        .await
        // A missing repository, branch, tag or snapshot of a local path
        // stays the `RuntimeError` it always was; only an `s3://` open
        // raises `KeyError` for it (#289).
        .map_err(|err| match err {
            RustytreeError::NotFound(message) => {
                RustytreeError::Other(format!("icechunk: {message}"))
            }
            err => err,
        })?;
    Ok(bundle(session))
}

/// The `storage_options` of an icechunk repository on S3, as icechunk takes
/// them: its options and the credentials to sign requests with.
///
/// The keys are those of a plain `s3://` store (`crate::store`'s
/// `apply_s3_option`): `region`, `endpoint`, `allow_http`, `skip_signature`
/// (alias `anon`), `access_key_id`, `secret_access_key`, `session_token`.
/// Unknown keys are refused. No message quotes a value.
///
/// - `anon` gives [`S3Credentials::Anonymous`], whatever keys come with it.
/// - `access_key_id` and `secret_access_key` (both, with or without
///   `session_token`) give [`S3Credentials::Static`].
/// - Neither gives [`S3Credentials::FromEnv`]: the AWS SDK's default chain
///   (environment variables, shared profile, web identity, container and
///   instance roles), read by whichever process makes the requests.
///
/// With an `endpoint`, requests use path-style addressing
/// (`http://host/bucket/key`), which S3-compatible servers expect, and an
/// `http://` endpoint needs `allow_http`, as on a plain store. The stream
/// timeout is the one `icechunk.s3_storage` sets by default (60 s).
fn s3_repository_options(options: &HashMap<String, String>) -> Result<(S3Options, S3Credentials)> {
    /// `network_stream_timeout_seconds` of `icechunk.s3_storage` (Python).
    const STREAM_TIMEOUT_SECONDS: u32 = 60;

    let mut config =
        S3Options::default().with_network_stream_timeout_seconds(STREAM_TIMEOUT_SECONDS);
    let mut anonymous = false;
    let (mut access_key_id, mut secret_access_key, mut session_token) = (None, None, None);
    for (key, value) in options {
        match key.as_str() {
            "region" => config = config.with_region(value),
            "endpoint" => config = config.with_endpoint_url(value).with_force_path_style(true),
            "allow_http" => config = config.with_allow_http(s3_bool_option(key, value)?),
            // `anon` is the fsspec spelling of `skip_signature`.
            "skip_signature" | "anon" => anonymous = s3_bool_option(key, value)?,
            "access_key_id" => access_key_id = Some(value.clone()),
            "secret_access_key" => secret_access_key = Some(value.clone()),
            "session_token" => session_token = Some(value.clone()),
            other => {
                return Err(RustytreeError::InvalidInput(format!(
                    "unknown s3 storage option: `{other}`"
                )));
            }
        }
    }
    if !config.allow_http
        && config
            .endpoint_url
            .as_deref()
            .is_some_and(|endpoint| endpoint.starts_with("http://"))
    {
        return Err(RustytreeError::InvalidInput(
            "s3 storage option `endpoint` is an http:// URL: pass `allow_http: True` to use it"
                .to_string(),
        ));
    }
    let credentials = match (anonymous, access_key_id, secret_access_key, session_token) {
        (true, ..) => S3Credentials::Anonymous,
        (false, Some(access_key_id), Some(secret_access_key), session_token) => {
            S3Credentials::Static(S3StaticCredentials {
                access_key_id,
                secret_access_key,
                session_token,
                expires_after: None,
            })
        }
        (false, None, None, None) => S3Credentials::FromEnv,
        (false, ..) => {
            return Err(RustytreeError::InvalidInput(
                "s3 storage options `access_key_id` and `secret_access_key` go together \
                 (`session_token` only with both)"
                    .to_string(),
            ));
        }
    };
    Ok((config.with_anonymous(anonymous), credentials))
}

/// `err`, the error of an S3 repository open, with a hint at `region` when
/// none was given (`region_unset`) and the failure is not a missing
/// repository or version. The AWS SDK needs a region: without the option it
/// looks in the environment, the shared profile and the instance metadata
/// service, and when it finds none every request fails before it is sent,
/// with an error that does not say why (`dispatch failure`).
fn hint_at_region(err: RustytreeError, region_unset: bool) -> RustytreeError {
    match err {
        RustytreeError::Other(message) if region_unset => RustytreeError::Other(format!(
            "{message}. No `region` was given in `storage_options`: if the AWS SDK found none \
             in the environment either, that is the cause; pass the bucket's region, such as \
             `storage_options={{\"region\": \"us-east-1\"}}`, or set `AWS_REGION`"
        )),
        err => err,
    }
}

/// A boolean `storage_options` value, as Python's `str()` writes one or as
/// fsspec users spell it. The message names the key, never the value.
pub(crate) fn s3_bool_option(key: &str, value: &str) -> Result<bool> {
    match value {
        "true" | "True" | "1" | "yes" => Ok(true),
        "false" | "False" | "0" | "no" => Ok(false),
        _ => Err(RustytreeError::InvalidInput(format!(
            "s3 storage option `{key}` expects a boolean"
        ))),
    }
}

/// Open the icechunk repository at `s3://bucket/prefix` and a read-only
/// session on `version` of it (#289).
///
/// The storage is the one `icechunk.s3_storage` builds
/// (`icechunk::storage::new_s3_storage`, key layout detected by icechunk),
/// with `options` mapped by [`s3_repository_options`]; the repository
/// configuration is the stored one. So a repository with virtual chunks
/// opens, but its virtual chunks cannot be read (no container is authorized),
/// and credentials cannot be refreshed: both need a session.
///
/// Returns the open session and, with anonymous or environment
/// credentials, its bytes as icechunk serializes them (`Session::as_bytes`,
/// what `icechunk-python` pickles), for a handle to reopen the store from in
/// another process; the live session is then also put in the session cache
/// under them, so a handle revived from a pickle in this process reads
/// through it. With environment credentials it replaces an entry cached
/// under equal bytes, which may hold older credentials; an anonymous open
/// returns the cached session instead. With static keys there are no bytes: they would hold the
/// keys, and rustytree puts no secret of its own making into a pickle.
pub(crate) async fn open_s3_icechunk(
    bucket: &str,
    prefix: &str,
    version: &VersionInfo,
    options: &HashMap<String, String>,
) -> Result<(IcechunkBundle, Option<Vec<u8>>)> {
    let location = crate::store::s3_url(bucket, prefix);
    let (config, credentials) = s3_repository_options(options)?;
    let region_unset = config.region.is_none() && config.endpoint_url.is_none();
    // What no error text may repeat, should a server echo it.
    let secrets: Vec<String> = match &credentials {
        S3Credentials::Static(keys) => [
            Some(keys.access_key_id.clone()),
            Some(keys.secret_access_key.clone()),
            keys.session_token.clone(),
        ]
        .into_iter()
        .flatten()
        .collect(),
        _ => Vec::new(),
    };
    // Only credentials known to hold no secret may be serialized: anything
    // else, static keys today, gets no session bytes.
    let serializable = matches!(
        credentials,
        S3Credentials::Anonymous | S3Credentials::FromEnv
    );
    let from_env = matches!(credentials, S3Credentials::FromEnv);
    let storage = new_s3_storage(
        config,
        bucket.to_string(),
        (!prefix.is_empty()).then(|| prefix.to_string()),
        Some(credentials),
        Vec::new(),
        Vec::new(),
        None,
    )
    .map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to build S3 storage for {location}: {}",
            redact_secrets(&err.kind.to_string(), &secrets)
        ))
    })?;
    let session = open_session(storage, version, &location, &secrets)
        .await
        .map_err(|err| hint_at_region(err, region_unset))?;
    if !serializable {
        return Ok((bundle(session), None));
    }
    let bytes = session.as_bytes().map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to serialize the session of {location}: {}",
            err.kind
        ))
    })?;
    let bundle = bundle(session);
    let bundle = if !session_cache_enabled() {
        bundle
    } else if from_env {
        // The bytes of an environment session say `from_env`, not which
        // keys the environment held: an entry already cached under them may
        // sign with the keys of an earlier open. The session just opened
        // resolved today's, so it takes the entry's place.
        SESSION_CACHE.replace(&bytes, bundle.clone());
        bundle
    } else {
        // Anonymous sessions with equal bytes are interchangeable: the
        // cached one, if any, is kept and used.
        SESSION_CACHE.insert(&bytes, bundle)
    };
    Ok((bundle, Some(bytes)))
}

/// Rehydrate an `icechunk::session::Session` from the msgpack bytes
/// produced by `icechunk-python`'s `PySession.as_bytes()` and wrap it
/// as a zarrs-compatible store.
///
/// This is the cross-extension handoff: `PyO3` type extraction can't reach
/// across cdylibs, but the bytes serialisation is `pub` icechunk API
/// (using `rmp_serde`). We deserialise with `Session::from_bytes` —
/// which is the inverse of what `PySession::as_bytes` calls — so the
/// reconstructed session is byte-identical to the user's. Read-only:
/// the bytes carry the session's uncommitted writes as they were when
/// `as_bytes` was called (icechunk serialises its change set), and writes
/// the user makes on the live session afterwards never reach this copy.
///
/// Caveats:
///   - The bytes format is icechunk-internal (rmp_serde-encoded
///     `Session`). Format stability is bounded by icechunk's semver;
///     we pin `icechunk` exactly (see `Cargo.toml`) and CI must keep `icechunk` and
///     `icechunk-python` versions matched.
///   - Sessions built by `icechunk-python` with *refreshable* credentials
///     (e.g. arraylake / Earthmover) embed a `PythonCredentialsFetcher` typetag
///     that the vanilla icechunk crate doesn't register. `crate::py_credentials`
///     re-registers it inside our cdylib so `Session::from_bytes` here resolves
///     it instead of failing with "unknown variant `PythonCredentialsFetcher`".
pub(crate) fn bundle_from_session_bytes(bytes: &[u8]) -> Result<IcechunkBundle> {
    // Becomes a Python `ValueError` that names the versions involved, with any
    // credential icechunk's error quotes redacted (`crate::error`).
    let session =
        Session::from_bytes(bytes).map_err(|err| RustytreeError::undecodable_session(&err))?;
    Ok(bundle(session))
}

/// Number of live sessions the process-wide cache keeps.
const SESSION_CACHE_CAPACITY: usize = 8;

/// Environment variable that, when set to any value, bypasses the session
/// cache: every open then builds a fresh session as before the cache existed.
const NO_SESSION_CACHE_ENV: &str = "RUSTYTREE_NO_SESSION_CACHE";

/// Session bytes paired with the live bundle they opened.
type SessionCacheEntry = (Vec<u8>, IcechunkBundle);

/// A least-recently-used cache of live icechunk sessions, keyed by the exact
/// session bytes.
///
/// `Session::from_bytes` yields a cold session: the bytes carry the snapshot
/// id and storage config but no fetched snapshot, manifests or connections, so
/// the first `list_nodes` on a new session fetches the snapshot. Sessions with
/// equal bytes share one live session. Separate `Repository.open` calls of the
/// same snapshot usually serialize identically, but can differ: for a
/// repository with several virtual chunk containers, icechunk serializes the
/// containers and their credentials from `HashMap`s, whose order can change
/// between opens. Such sessions each get their own entry and gain nothing, and
/// the cache stays bounded at [`SESSION_CACHE_CAPACITY`] entries either way.
/// Reusing the bundle keeps the fetched snapshot, icechunk's asset cache and
/// the HTTP connection pool warm across repeat opens and across the per-array
/// reopen used after unpickling a handle.
///
/// The key includes the session's credentials configuration, so a session
/// opened with another kind of credentials, or other static keys, is a
/// different entry; refreshable credentials keep refreshing inside the cached
/// session. The configuration of environment credentials (`from_env`) does
/// not say which keys the environment held, so two such sessions have equal
/// bytes whatever keys each resolved, and a lookup returns the one cached
/// first, signing with the keys it resolved (the AWS SDK keeps them until
/// they expire). A session rustytree opens itself from a URL takes the
/// entry's place instead ([`SessionCache::replace`]); for a session the user
/// passes, the older one is reused until the cache is cleared. rustytree only
/// reads through a cached session and never mutates it.
///
/// Entries are ordered least to most recently used: a hit moves its entry to
/// the back, and an insert into a full cache evicts the front. The capacity is
/// small, so a linear scan of a `Vec` is cheaper than a map plus a list. The
/// lock is never held across `Session::from_bytes` or an `.await`.
struct SessionCache {
    entries: Mutex<Vec<SessionCacheEntry>>,
}

/// Return the bundle for `key` from the locked entries and move its entry to
/// the back (most recently used).
fn touch(entries: &mut Vec<SessionCacheEntry>, key: &[u8]) -> Option<IcechunkBundle> {
    let index = entries.iter().position(|(k, _)| k == key)?;
    let entry = entries.remove(index);
    let bundle = entry.1.clone();
    entries.push(entry);
    Some(bundle)
}

impl SessionCache {
    const fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
        }
    }

    /// Lock the entries, recovering from a poisoned lock: a panic in another
    /// thread cannot leave the `Vec` in a state that breaks a later lookup.
    fn lock(&self) -> MutexGuard<'_, Vec<SessionCacheEntry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Return the cached bundle for `key` and mark it most recently used.
    fn get(&self, key: &[u8]) -> Option<IcechunkBundle> {
        touch(&mut self.lock(), key)
    }

    /// Insert `bundle` under `key` as the most recently used entry and return
    /// the bundle callers should use.
    ///
    /// When another thread inserted the same key between our miss and this
    /// call, its bundle wins and is returned, so every caller shares one live
    /// session. An entry evicted to make room is dropped after the lock is
    /// released.
    fn insert(&self, key: &[u8], bundle: IcechunkBundle) -> IcechunkBundle {
        let mut entries = self.lock();
        if let Some(existing) = touch(&mut entries, key) {
            return existing;
        }
        let evicted = (entries.len() >= SESSION_CACHE_CAPACITY).then(|| entries.remove(0));
        entries.push((key.to_vec(), bundle.clone()));
        drop(entries);
        drop(evicted);
        bundle
    }

    /// Put `bundle` under `key` as the most recently used entry, in place of
    /// any entry already there: later lookups of `key` get `bundle`. The
    /// replaced (or evicted) entry is dropped after the lock is released;
    /// arrays opened through it keep their own reference to it.
    ///
    /// For a session just opened whose bytes do not tell which credentials
    /// it holds (environment credentials, #289): an older entry under the
    /// same bytes may hold the credentials the environment had before.
    fn replace(&self, key: &[u8], bundle: IcechunkBundle) {
        let mut entries = self.lock();
        let replaced = entries
            .iter()
            .position(|(k, _)| k == key)
            .map(|index| entries.remove(index));
        let evicted = (replaced.is_none() && entries.len() >= SESSION_CACHE_CAPACITY)
            .then(|| entries.remove(0));
        entries.push((key.to_vec(), bundle));
        drop(entries);
        drop((replaced, evicted));
    }

    /// Return the bundle for `bytes`, opening and caching it on a miss. With
    /// `enabled == false` the cache is bypassed and a fresh session is built.
    fn get_or_open(&self, bytes: &[u8], enabled: bool) -> Result<IcechunkBundle> {
        if !enabled {
            return bundle_from_session_bytes(bytes);
        }
        if let Some(bundle) = self.get(bytes) {
            return Ok(bundle);
        }
        // Built outside the lock: a slow or failing open must not block other
        // lookups, and a failed open caches nothing.
        let bundle = bundle_from_session_bytes(bytes)?;
        Ok(self.insert(bytes, bundle))
    }

    /// Drop every cached session. The entries are released after the lock.
    fn clear(&self) {
        let drained = std::mem::take(&mut *self.lock());
        drop(drained);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.lock().len()
    }
}

/// The process-wide session cache. Like the tokio runtime (`crate::runtime`),
/// its live sessions are not fork-safe: a forked child must not reuse them.
static SESSION_CACHE: SessionCache = SessionCache::new();

/// Whether the session cache is in use: true unless the
/// `RUSTYTREE_NO_SESSION_CACHE` environment variable is set (to any value).
/// Read on every call, so it can be toggled at runtime.
pub(crate) fn session_cache_enabled() -> bool {
    std::env::var_os(NO_SESSION_CACHE_ENV).is_none()
}

/// [`bundle_from_session_bytes`] through the process-wide session cache.
///
/// Equal session bytes return bundles sharing one live session; on a miss, or
/// when [`session_cache_enabled`] is false, `Session::from_bytes` builds a new
/// one.
pub(crate) fn cached_bundle_from_session_bytes(bytes: &[u8]) -> Result<IcechunkBundle> {
    SESSION_CACHE.get_or_open(bytes, session_cache_enabled())
}

/// Drop every session held by the process-wide session cache. Bundles already
/// handed out (for example to open arrays) stay alive until their last user
/// drops them; only the cache's references are released.
pub(crate) fn clear_session_cache() {
    SESSION_CACHE.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{session_bytes_for_new_repo, unique_temp_dir};

    #[test]
    fn detects_icechunk_layout() {
        let tmp = unique_temp_dir("icechunk-detect");
        std::fs::create_dir_all(tmp.join("snapshots")).expect("create snapshots/");
        std::fs::write(tmp.join("repo"), b"placeholder").expect("create repo file");
        assert!(looks_like_icechunk_repo(&tmp));
    }

    #[test]
    fn rejects_non_icechunk_dirs() {
        let tmp = unique_temp_dir("icechunk-reject");
        std::fs::create_dir_all(&tmp).expect("create tmp dir");
        assert!(!looks_like_icechunk_repo(&tmp));
        // snapshots/ alone is not enough.
        std::fs::create_dir(tmp.join("snapshots")).expect("create snapshots/ only");
        assert!(!looks_like_icechunk_repo(&tmp));
        // repo as a directory (not a file) is not enough.
        std::fs::create_dir(tmp.join("repo")).expect("create repo/ as dir");
        assert!(!looks_like_icechunk_repo(&tmp));
    }

    #[test]
    fn rejects_missing_path() {
        let path = Path::new("/this/path/does/not/exist/rustytree");
        assert!(!looks_like_icechunk_repo(path));
    }

    #[test]
    fn open_local_icechunk_opens_freshly_created_repo() {
        // End-to-end open of a real on-disk repo.
        let tmp = unique_temp_dir("icechunk-open");
        crate::runtime::handle().block_on(async {
            let storage = new_local_filesystem_storage(&tmp)
                .await
                .expect("create local storage");
            Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let bundle = open_local_icechunk(&tmp, &main())
                .await
                .expect("open freshly created repository");
            assert!(bundle.session.read().await.read_only());
        });
    }

    fn main() -> VersionInfo {
        VersionInfo::BranchTipRef("main".to_string())
    }

    /// The error of `result`, which must be one (`IcechunkBundle` has no
    /// `Debug` impl for `expect_err`).
    fn error_of<T>(result: Result<T>) -> RustytreeError {
        result.err().expect("expected an error")
    }

    #[test]
    fn open_local_icechunk_names_a_missing_version() {
        let (tmp, _bytes) = session_bytes_for_new_repo("open-version");
        let id = SnapshotId::random();
        for (version, expected) in [
            (
                VersionInfo::BranchTipRef("nope".to_string()),
                "icechunk: branch \"nope\" not found".to_string(),
            ),
            (
                VersionInfo::TagRef("v1".to_string()),
                "icechunk: tag \"v1\" not found".to_string(),
            ),
            (
                VersionInfo::SnapshotId(id.clone()),
                format!("icechunk: snapshot {id} not found"),
            ),
        ] {
            let err =
                error_of(crate::runtime::handle().block_on(open_local_icechunk(&tmp, &version)));
            let RustytreeError::Other(msg) = &err else {
                panic!("expected Other for {expected}, got {err:?}");
            };
            assert!(msg.starts_with(&expected), "{msg}");
        }
    }

    #[test]
    fn requested_version_takes_one_keyword_at_most() {
        assert!(matches!(requested_version(None, None, None), Ok(None)));
        assert!(matches!(
            requested_version(Some("dev"), None, None),
            Ok(Some(VersionInfo::BranchTipRef(branch))) if branch == "dev"
        ));
        assert!(matches!(
            requested_version(None, Some("v1"), None),
            Ok(Some(VersionInfo::TagRef(tag))) if tag == "v1"
        ));
        let id = SnapshotId::random();
        assert!(matches!(
            requested_version(None, None, Some(&id.to_string())),
            Ok(Some(VersionInfo::SnapshotId(parsed))) if parsed == id
        ));
        for (branch, tag, snapshot) in [
            (Some("a"), Some("b"), None),
            (Some("a"), None, Some("c")),
            (None, Some("b"), Some("c")),
            (Some("a"), Some("b"), Some("c")),
        ] {
            let err = error_of(requested_version(branch, tag, snapshot));
            assert!(
                matches!(&err, RustytreeError::InvalidInput(msg) if msg.contains("at most one")),
                "{err:?}"
            );
        }
        let err = error_of(requested_version(None, None, Some("not an id")));
        assert!(matches!(err, RustytreeError::InvalidInput(_)), "{err:?}");
    }

    fn options(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
            .collect()
    }

    #[test]
    fn s3_options_without_keys_use_the_environment() {
        let (config, credentials) = s3_repository_options(&HashMap::new()).expect("no options");
        assert!(matches!(credentials, S3Credentials::FromEnv));
        assert_eq!(config.region, None);
        assert_eq!(config.endpoint_url, None);
        assert!(!config.anonymous);
        assert!(!config.force_path_style, "virtual-hosted style on AWS");
        assert_eq!(config.network_stream_timeout_seconds, Some(60));
    }

    #[test]
    fn s3_options_anon_is_anonymous_under_both_spellings() {
        for key in ["anon", "skip_signature"] {
            let (config, credentials) =
                s3_repository_options(&options(&[(key, "True"), ("region", "us-east-1")]))
                    .expect("anonymous");
            assert!(matches!(credentials, S3Credentials::Anonymous), "{key}");
            assert!(config.anonymous);
            assert_eq!(config.region.as_deref(), Some("us-east-1"));
        }
        // Anonymous wins over keys given with it, as on a plain store.
        let (_, credentials) = s3_repository_options(&options(&[
            ("anon", "true"),
            ("access_key_id", "id"),
            ("secret_access_key", "secret"),
        ]))
        .expect("anonymous with keys");
        assert!(matches!(credentials, S3Credentials::Anonymous));
        // `anon: False` is not anonymous.
        let (config, credentials) =
            s3_repository_options(&options(&[("anon", "False")])).expect("not anonymous");
        assert!(matches!(credentials, S3Credentials::FromEnv));
        assert!(!config.anonymous);
    }

    #[test]
    fn s3_options_static_keys_with_and_without_a_token() {
        let (_, credentials) = s3_repository_options(&options(&[
            ("access_key_id", "id"),
            ("secret_access_key", "secret"),
        ]))
        .expect("static keys");
        let S3Credentials::Static(keys) = credentials else {
            panic!("expected static credentials");
        };
        assert_eq!(
            (keys.access_key_id.as_str(), keys.secret_access_key.as_str()),
            ("id", "secret")
        );
        assert_eq!(keys.session_token, None);

        let (_, credentials) = s3_repository_options(&options(&[
            ("access_key_id", "id"),
            ("secret_access_key", "secret"),
            ("session_token", "token"),
        ]))
        .expect("static keys with a token");
        let S3Credentials::Static(keys) = credentials else {
            panic!("expected static credentials");
        };
        assert_eq!(keys.session_token.as_deref(), Some("token"));
    }

    /// The marker every refused value below holds: no message may repeat it.
    const MARKER: &str = "MARKER-VALUE";

    #[test]
    fn s3_options_refuse_partial_keys_unknown_keys_and_bad_booleans_without_quoting_values() {
        for pairs in [
            &[("access_key_id", MARKER)][..],
            &[("secret_access_key", MARKER)],
            &[("session_token", MARKER)],
            &[("access_key_id", MARKER), ("session_token", MARKER)],
            &[("regin", MARKER)],
            &[("anon", MARKER)],
            &[("allow_http", MARKER)],
        ] {
            let err = error_of(s3_repository_options(&options(pairs)));
            let RustytreeError::InvalidInput(msg) = &err else {
                panic!("expected InvalidInput for {pairs:?}, got {err:?}");
            };
            assert!(!msg.contains(MARKER), "{msg}");
        }
    }

    #[test]
    fn s3_options_endpoint_is_path_style_and_http_needs_allow_http() {
        let (config, _) = s3_repository_options(&options(&[
            ("endpoint", "http://127.0.0.1:9000"),
            ("allow_http", "true"),
        ]))
        .expect("http endpoint with allow_http");
        assert!(config.force_path_style);
        assert!(config.allow_http);
        assert_eq!(
            config.endpoint_url.as_deref(),
            Some("http://127.0.0.1:9000")
        );

        let (config, _) = s3_repository_options(&options(&[("endpoint", "https://minio.example")]))
            .expect("https endpoint");
        assert!(config.force_path_style);

        let endpoint = format!("http://{MARKER}:9000");
        let err = error_of(s3_repository_options(&options(&[("endpoint", &endpoint)])));
        let RustytreeError::InvalidInput(msg) = &err else {
            panic!("expected InvalidInput, got {err:?}");
        };
        assert!(msg.contains("allow_http") && !msg.contains(MARKER), "{msg}");
    }

    #[test]
    fn open_error_makes_a_missing_repository_or_version_not_found() {
        let branch = VersionInfo::BranchTipRef("dev".to_string());
        let error = |kind| {
            open_error(
                &RepositoryError::capture(kind),
                OpenStep::Repository,
                "s3://b/p",
                &branch,
                &[],
            )
        };
        let err = error(RepositoryErrorKind::RepositoryDoesntExist);
        assert!(
            matches!(&err, RustytreeError::NotFound(m) if m == "no icechunk repository at s3://b/p"),
            "{err:?}"
        );
        let err = error(RepositoryErrorKind::Ref(RefErrorKind::RefNotFound(
            "dev".to_string(),
        )));
        assert!(
            matches!(&err, RustytreeError::NotFound(m)
                if m == "branch \"dev\" not found in the icechunk repository at s3://b/p"),
            "{err:?}"
        );
        // Anything else keeps icechunk's text, without the secrets.
        let err = open_error(
            &RepositoryError::capture(RepositoryErrorKind::Other("denied to AKIA1".to_string())),
            OpenStep::Repository,
            "s3://b/p",
            &branch,
            &["AKIA1".to_string()],
        );
        assert!(
            matches!(&err, RustytreeError::Other(m) if m
                == "icechunk: failed to open repository at s3://b/p: \
                    unexpected error: denied to <redacted>"),
            "{err:?}"
        );
    }

    /// A version-1 repository fetches the snapshot asked for, so a missing one
    /// is a missing object, but only for a snapshot id at the session step.
    #[test]
    fn open_error_makes_a_missing_object_a_missing_snapshot_only() {
        let missing = || {
            RepositoryError::capture(RepositoryErrorKind::StorageError(
                StorageErrorKind::ObjectNotFound,
            ))
        };
        let id = SnapshotId::random();
        let snapshot = VersionInfo::SnapshotId(id.clone());
        let err = open_error(&missing(), OpenStep::Session, "s3://b/p", &snapshot, &[]);
        assert!(
            matches!(&err, RustytreeError::NotFound(m) if m
                == &format!("snapshot {id} not found in the icechunk repository at s3://b/p")),
            "{err:?}"
        );
        let err = open_error(&missing(), OpenStep::Repository, "s3://b/p", &snapshot, &[]);
        assert!(matches!(err, RustytreeError::Other(_)), "{err:?}");
        let branch = VersionInfo::BranchTipRef("main".to_string());
        let err = open_error(&missing(), OpenStep::Session, "s3://b/p", &branch, &[]);
        assert!(matches!(err, RustytreeError::Other(_)), "{err:?}");
    }

    #[test]
    fn session_cache_replace_puts_the_new_bundle_in_place_of_the_old() {
        let (_repo, bytes) = session_bytes_for_new_repo("replace");
        let cache = SessionCache::new();
        let old = open(&cache, &bytes, true);
        let new = open(&cache, &bytes, false);
        cache.replace(&bytes, new.clone());
        assert_eq!(cache.len(), 1);
        let found = cache.get(&bytes).expect("an entry");
        assert!(Arc::ptr_eq(&found.session, &new.session));
        assert!(!Arc::ptr_eq(&found.session, &old.session));

        // In a full cache a new key evicts the least recently used entry,
        // and a replaced key evicts nothing.
        let key = |i: usize| format!("key-{i}").into_bytes();
        for i in 1..SESSION_CACHE_CAPACITY {
            cache.replace(&key(i), new.clone());
        }
        assert_eq!(cache.len(), SESSION_CACHE_CAPACITY);
        cache.replace(&key(1), old.clone());
        assert_eq!(cache.len(), SESSION_CACHE_CAPACITY);
        assert!(cache.get(&bytes).is_some());
        cache.replace(&key(SESSION_CACHE_CAPACITY), new);
        assert_eq!(cache.len(), SESSION_CACHE_CAPACITY);
        assert!(cache.get(&key(2)).is_none(), "LRU entry must be evicted");
    }

    #[test]
    fn region_hint_is_added_to_other_errors_only_when_no_region_was_given() {
        let failure = || RustytreeError::Other("dispatch failure".to_string());
        let hinted = hint_at_region(failure(), true).to_string();
        assert!(
            hinted.starts_with("dispatch failure. No `region` was given"),
            "{hinted}"
        );
        assert_eq!(
            hint_at_region(failure(), false).to_string(),
            "dispatch failure"
        );
        let missing = hint_at_region(RustytreeError::NotFound("x".to_string()), true);
        assert!(matches!(missing, RustytreeError::NotFound(m) if m == "x"));
    }

    #[test]
    fn redact_secrets_replaces_every_occurrence_and_skips_empty_strings() {
        assert_eq!(
            redact_secrets(
                "key AKIA1 and AKIA1, token T0K",
                &["AKIA1".to_string(), String::new(), "T0K".to_string()]
            ),
            "key <redacted> and <redacted>, token <redacted>"
        );
        assert_eq!(
            redact_secrets("nothing here", &["AKIA1".to_string()]),
            "nothing here"
        );
    }

    /// The serialized session of an anonymous or environment open holds the
    /// kind of credentials and no key; a static one would hold the keys,
    /// which is why [`open_s3_icechunk`] returns no bytes for it.
    #[test]
    fn serialized_s3_credentials_hold_a_secret_only_when_static() {
        let pack = |credentials: &S3Credentials| {
            String::from_utf8_lossy(&rmp_serde::to_vec(credentials).expect("serialize"))
                .into_owned()
        };
        let (_, anonymous) = s3_repository_options(&options(&[("anon", "true")])).expect("anon");
        assert!(pack(&anonymous).contains("anonymous"));
        let (_, from_env) = s3_repository_options(&HashMap::new()).expect("environment");
        assert!(pack(&from_env).contains("from_env"));
        let (_, keys) = s3_repository_options(&options(&[
            ("access_key_id", "id"),
            ("secret_access_key", MARKER),
        ]))
        .expect("static");
        assert!(pack(&keys).contains(MARKER));
    }

    #[test]
    fn open_local_icechunk_errors_when_no_repo_exists() {
        let tmp = unique_temp_dir("icechunk-open-missing");
        std::fs::create_dir_all(&tmp).expect("create tmp dir");
        let result = crate::runtime::handle().block_on(open_local_icechunk(&tmp, &main()));
        let Err(RustytreeError::Other(msg)) = result else {
            panic!("expected RustytreeError::Other for a dir with no repo");
        };
        assert!(
            msg.starts_with("icechunk: no icechunk repository at "),
            "unexpected message: {msg}"
        );
    }

    #[test]
    fn bundle_from_session_bytes_rejects_garbage() {
        // `IcechunkBundle` doesn't implement Debug (its inner store is a
        // `dyn` trait object), so we can't `{:?}` the whole `Result` —
        // discriminate the variant by hand.
        match bundle_from_session_bytes(b"not msgpack") {
            Err(RustytreeError::IcechunkSession(_)) => {}
            Err(other) => panic!("expected IcechunkSession variant, got: {other:?}"),
            Ok(_) => panic!("expected error for garbage bytes, got Ok"),
        }
    }

    /// Open `bytes` through `cache`. Unwraps by hand because `IcechunkBundle`
    /// has no `Debug` impl.
    fn open(cache: &SessionCache, bytes: &[u8], enabled: bool) -> IcechunkBundle {
        match cache.get_or_open(bytes, enabled) {
            Ok(bundle) => bundle,
            Err(err) => panic!("open session bytes: {err:?}"),
        }
    }

    #[test]
    fn session_cache_shares_one_session_for_equal_bytes() {
        let (_repo, bytes) = session_bytes_for_new_repo("share");
        let cache = SessionCache::new();
        let first = open(&cache, &bytes, true);
        let second = open(&cache, &bytes, true);
        assert!(Arc::ptr_eq(&first.session, &second.session));
        assert!(Arc::ptr_eq(&first.store, &second.store));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn session_cache_disabled_builds_fresh_sessions() {
        let (_repo, bytes) = session_bytes_for_new_repo("disabled");
        let cache = SessionCache::new();
        let first = open(&cache, &bytes, false);
        let second = open(&cache, &bytes, false);
        assert!(!Arc::ptr_eq(&first.session, &second.session));
        assert_eq!(
            cache.len(),
            0,
            "a bypassed lookup must not populate the cache"
        );
    }

    #[test]
    fn session_cache_does_not_cache_failed_opens() {
        let cache = SessionCache::new();
        assert!(cache.get_or_open(b"not msgpack", true).is_err());
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn session_cache_evicts_least_recently_used() {
        let (_repo, bytes) = session_bytes_for_new_repo("evict");
        let cache = SessionCache::new();
        let bundle = open(&cache, &bytes, false);
        // The eviction logic only compares keys, so synthetic keys sharing one
        // bundle exercise it without opening eight more repositories.
        let key = |i: usize| format!("key-{i}").into_bytes();
        for i in 0..SESSION_CACHE_CAPACITY {
            cache.insert(&key(i), bundle.clone());
        }
        assert_eq!(cache.len(), SESSION_CACHE_CAPACITY);

        // A hit on the oldest entry makes key-1 the least recently used.
        assert!(cache.get(&key(0)).is_some());
        cache.insert(&key(SESSION_CACHE_CAPACITY), bundle.clone());
        assert_eq!(cache.len(), SESSION_CACHE_CAPACITY);
        assert!(cache.get(&key(1)).is_none(), "LRU entry must be evicted");
        assert!(cache.get(&key(0)).is_some(), "a hit must refresh recency");
        assert!(cache.get(&key(SESSION_CACHE_CAPACITY)).is_some());
    }

    #[test]
    fn session_cache_insert_of_existing_key_keeps_first_bundle() {
        // Two threads that both miss on the same key each build a bundle; the
        // second insert must hand back the first so both share one session.
        let (_repo, bytes) = session_bytes_for_new_repo("race");
        let cache = SessionCache::new();
        let first = open(&cache, &bytes, false);
        let second = open(&cache, &bytes, false);
        let kept = cache.insert(&bytes, first.clone());
        let returned = cache.insert(&bytes, second);
        assert!(Arc::ptr_eq(&kept.session, &first.session));
        assert!(Arc::ptr_eq(&returned.session, &first.session));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn session_cache_clear_drops_every_entry() {
        let (_repo, bytes) = session_bytes_for_new_repo("clear");
        let cache = SessionCache::new();
        let before = open(&cache, &bytes, true);
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert_eq!(cache.len(), 0);
        let after = open(&cache, &bytes, true);
        assert!(!Arc::ptr_eq(&before.session, &after.session));
    }

    #[test]
    fn session_cache_recovers_from_poisoned_lock() {
        let cache = SessionCache::new();
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = cache.lock();
            panic!("poison the session cache lock");
        }));
        assert!(poisoned.is_err());
        assert!(cache.entries.is_poisoned());
        assert_eq!(cache.len(), 0);
        cache.clear();
    }
}
