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
//! Two construction paths:
//!   - [`open_local_icechunk`]: open an icechunk repository from a
//!     local-filesystem path. Convenience for zero-credential local dev.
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
//! The remote-S3 icechunk URL dispatch that lived here through PR #15
//! has been removed (Phase 7 redesign): users construct an
//! `icechunk.Repository.open(s3_storage_factory)` themselves rather
//! than passing a `s3://` URL to rustytree.

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use icechunk::Repository;
use icechunk::repository::VersionInfo;
use icechunk::session::Session;
use icechunk::storage::new_local_filesystem_storage;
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
    /// PROTOTYPE: the snapshot-fetch wrapper's shared state, when the
    /// session reads its snapshot through it (`RT_PROTO=fetch`).
    pub fast: Option<Arc<crate::fast_snapshot::Shared>>,
}

/// Wrap an icechunk `Session` so both the snapshot fast-path and the
/// lazy chunk-read path can share it.
fn bundle(session: Session) -> IcechunkBundle {
    let store = AsyncIcechunkStore::new(session);
    let session = store.session();
    IcechunkBundle {
        session,
        store: Arc::new(store),
        fast: None,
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

/// Open an icechunk repository on local filesystem at `path` and produce
/// an [`IcechunkBundle`] (session + zarrs store).
///
/// `branch` defaults to `"main"` when callers don't specify one.
pub(crate) async fn open_local_icechunk(path: &Path, branch: &str) -> Result<IcechunkBundle> {
    let storage = new_local_filesystem_storage(path).await.map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to open local-filesystem storage at {}: {err}",
            path.display()
        ))
    })?;

    let repo = Repository::open(storage).execute().await.map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to open repository at {}: {err}",
            path.display()
        ))
    })?;

    let version = VersionInfo::BranchTipRef(branch.to_string());
    let session = repo.readonly_session(&version).await.map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to open readonly session on branch {branch} at {}: {err}",
            path.display()
        ))
    })?;

    Ok(bundle(session))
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
/// any uncommitted writes the user made on the live session are
/// discarded by `as_bytes` (they're not part of the serialised state),
/// which is exactly what we want for a read-side metadata walk.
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
    // Typed `?` propagation — `Session::from_bytes` returns
    // `SessionResult<Self>`, which converts to `RustytreeError` via the
    // `#[from] SessionError` arm. The `IcechunkSession` variant maps to
    // Python's `ValueError` so callers see "you handed us bad bytes"
    // rather than "internal RuntimeError".
    // PROTOTYPE: with `RT_PROTO=fetch` the asset manager reads its snapshot
    // with parallel range requests (`crate::fast_snapshot`). The cache key
    // stays the caller's bytes.
    if crate::fast_snapshot::enabled()
        && let Some((wrapped, token)) = crate::fast_snapshot::wrap_session_bytes(bytes)
    {
        let session = Session::from_bytes(&wrapped)?;
        let mut bundle = bundle(session);
        bundle.fast = crate::fast_snapshot::claim(token);
        return Ok(bundle);
    }
    let session = Session::from_bytes(bytes)?;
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
/// opened with different credentials is a different entry; refreshable
/// credentials keep refreshing inside the cached session. rustytree only reads
/// through a cached session and never mutates it.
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

/// Create a fresh local repository under a temp dir named after `name`
/// and return the bytes of a read-only session on its `main` branch.
#[cfg(test)]
pub(crate) fn session_bytes_for_new_repo(name: &str) -> (std::path::PathBuf, Vec<u8>) {
    let tmp = std::env::temp_dir().join(format!("rustytree-session-cache-{name}"));
    let _ = std::fs::remove_dir_all(&tmp);
    let bytes = crate::runtime::handle().block_on(async {
        let storage = new_local_filesystem_storage(&tmp)
            .await
            .expect("create local storage");
        let repo = Repository::create(storage)
            .execute()
            .await
            .expect("create repository");
        let session = repo
            .readonly_session(&VersionInfo::BranchTipRef("main".to_string()))
            .await
            .expect("open readonly session");
        session.as_bytes().expect("serialize session")
    });
    (tmp, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_icechunk_layout() {
        let tmp = std::env::temp_dir().join("rustytree-icechunk-detect-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("snapshots")).expect("create snapshots/");
        std::fs::write(tmp.join("repo"), b"placeholder").expect("create repo file");
        assert!(looks_like_icechunk_repo(&tmp));
        std::fs::remove_dir_all(&tmp).expect("cleanup");
    }

    #[test]
    fn rejects_non_icechunk_dirs() {
        let tmp = std::env::temp_dir().join("rustytree-icechunk-reject-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create tmp dir");
        assert!(!looks_like_icechunk_repo(&tmp));
        // snapshots/ alone is not enough.
        std::fs::create_dir(tmp.join("snapshots")).expect("create snapshots/ only");
        assert!(!looks_like_icechunk_repo(&tmp));
        // repo as a directory (not a file) is not enough.
        std::fs::create_dir(tmp.join("repo")).expect("create repo/ as dir");
        assert!(!looks_like_icechunk_repo(&tmp));
        std::fs::remove_dir_all(&tmp).expect("cleanup");
    }

    #[test]
    fn rejects_missing_path() {
        let path = Path::new("/this/path/does/not/exist/rustytree");
        assert!(!looks_like_icechunk_repo(path));
    }

    #[test]
    fn open_local_icechunk_opens_freshly_created_repo() {
        // End-to-end open of a real on-disk repo.
        let tmp = std::env::temp_dir().join("rustytree-icechunk-open-test");
        let _ = std::fs::remove_dir_all(&tmp);
        crate::runtime::handle().block_on(async {
            let storage = new_local_filesystem_storage(&tmp)
                .await
                .expect("create local storage");
            Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let bundle = open_local_icechunk(&tmp, "main")
                .await
                .expect("open freshly created repository");
            assert!(bundle.session.read().await.read_only());
        });
        std::fs::remove_dir_all(&tmp).expect("cleanup");
    }

    #[test]
    fn open_local_icechunk_errors_when_no_repo_exists() {
        let tmp = std::env::temp_dir().join("rustytree-icechunk-open-missing-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("create tmp dir");
        let result = crate::runtime::handle().block_on(open_local_icechunk(&tmp, "main"));
        let Err(RustytreeError::Other(msg)) = result else {
            panic!("expected RustytreeError::Other for a dir with no repo");
        };
        assert!(
            msg.contains("failed to open repository"),
            "unexpected message: {msg}"
        );
        std::fs::remove_dir_all(&tmp).expect("cleanup");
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
        let (tmp, bytes) = session_bytes_for_new_repo("share");
        let cache = SessionCache::new();
        let first = open(&cache, &bytes, true);
        let second = open(&cache, &bytes, true);
        assert!(Arc::ptr_eq(&first.session, &second.session));
        assert!(Arc::ptr_eq(&first.store, &second.store));
        assert_eq!(cache.len(), 1);
        std::fs::remove_dir_all(&tmp).expect("cleanup");
    }

    #[test]
    fn session_cache_disabled_builds_fresh_sessions() {
        let (tmp, bytes) = session_bytes_for_new_repo("disabled");
        let cache = SessionCache::new();
        let first = open(&cache, &bytes, false);
        let second = open(&cache, &bytes, false);
        assert!(!Arc::ptr_eq(&first.session, &second.session));
        assert_eq!(
            cache.len(),
            0,
            "a bypassed lookup must not populate the cache"
        );
        std::fs::remove_dir_all(&tmp).expect("cleanup");
    }

    #[test]
    fn session_cache_does_not_cache_failed_opens() {
        let cache = SessionCache::new();
        assert!(cache.get_or_open(b"not msgpack", true).is_err());
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn session_cache_evicts_least_recently_used() {
        let (tmp, bytes) = session_bytes_for_new_repo("evict");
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
        std::fs::remove_dir_all(&tmp).expect("cleanup");
    }

    #[test]
    fn session_cache_insert_of_existing_key_keeps_first_bundle() {
        // Two threads that both miss on the same key each build a bundle; the
        // second insert must hand back the first so both share one session.
        let (tmp, bytes) = session_bytes_for_new_repo("race");
        let cache = SessionCache::new();
        let first = open(&cache, &bytes, false);
        let second = open(&cache, &bytes, false);
        let kept = cache.insert(&bytes, first.clone());
        let returned = cache.insert(&bytes, second);
        assert!(Arc::ptr_eq(&kept.session, &first.session));
        assert!(Arc::ptr_eq(&returned.session, &first.session));
        assert_eq!(cache.len(), 1);
        std::fs::remove_dir_all(&tmp).expect("cleanup");
    }

    #[test]
    fn session_cache_clear_drops_every_entry() {
        let (tmp, bytes) = session_bytes_for_new_repo("clear");
        let cache = SessionCache::new();
        let before = open(&cache, &bytes, true);
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert_eq!(cache.len(), 0);
        let after = open(&cache, &bytes, true);
        assert!(!Arc::ptr_eq(&before.session, &after.session));
        std::fs::remove_dir_all(&tmp).expect("cleanup");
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
