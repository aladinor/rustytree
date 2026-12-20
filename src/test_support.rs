//! Helpers shared by the unit tests of several modules.

use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use icechunk::Repository;
use icechunk::repository::VersionInfo;
use icechunk::storage::new_local_filesystem_storage;
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs_storage::store::AsyncMemoryStore;
use zarrs_storage::{
    AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncReadableStorageTraits,
    AsyncWritableStorageTraits, MaybeBytes, StorageError, StoreKey, StoreKeys, StoreKeysPrefixes,
    StorePrefix,
};

/// A test's own directory under the system temp dir, from
/// [`unique_temp_dir`]. It derefs to its [`Path`]; dropping it removes the
/// directory and everything in it, also when the test panics.
pub(crate) struct TempDir(PathBuf);

impl Deref for TempDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A [`TempDir`] under the system temp dir, named after `name`, the process
/// id and a per-process count, so no two calls, and no two concurrent test
/// runs, share one (#167). A leftover at the path (from a killed run whose
/// process id came back) is removed; the directory itself is not created.
#[expect(
    clippy::disallowed_methods,
    reason = "the one place that may call std::env::temp_dir: the name it builds is unique"
)]
pub(crate) fn unique_temp_dir(name: &str) -> TempDir {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::SeqCst);
    let tmp = std::env::temp_dir().join(format!("rustytree-{name}-{}-{call}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    TempDir(tmp)
}

/// Create a fresh local repository under a temp dir of its own (see
/// [`unique_temp_dir`]) named after `name` and return the dir, which removes
/// the repository when dropped, and the bytes of a read-only session on its
/// `main` branch.
pub(crate) fn session_bytes_for_new_repo(name: &str) -> (TempDir, Vec<u8>) {
    let tmp = unique_temp_dir(&format!("session-cache-{name}"));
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

/// A memory store that records every call made of it, with its key or
/// prefix, in order.
pub(crate) struct Recording {
    inner: AsyncMemoryStore,
    calls: Mutex<Vec<String>>,
    /// The text of the error every `get` fails with, once set.
    failing: Mutex<Option<String>>,
}

impl Recording {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: AsyncMemoryStore::new(),
            calls: Mutex::new(Vec::new()),
            failing: Mutex::new(None),
        })
    }

    fn record(&self, call: &str, at: &str) {
        self.calls
            .lock()
            .expect("not poisoned")
            .push(format!("{call} {at}"));
    }

    pub(crate) fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.calls.lock().expect("not poisoned"))
    }

    /// Fail every `get` from now on with [`StorageError::Other`] of `text`.
    pub(crate) fn fail_gets(&self, text: &str) {
        *self.failing.lock().expect("not poisoned") = Some(text.to_string());
    }

    pub(crate) async fn put(&self, key: &str, value: &str) {
        self.inner
            .set(
                &StoreKey::new(key).expect("key"),
                value.as_bytes().to_vec().into(),
            )
            .await
            .expect("store");
    }
}

#[async_trait::async_trait]
impl AsyncReadableStorageTraits for Recording {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.record("get", key.as_str());
        if let Some(text) = self.failing.lock().expect("not poisoned").clone() {
            return Err(StorageError::Other(text));
        }
        self.inner.get(key).await
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        self.record("get_partial_many", key.as_str());
        self.inner.get_partial_many(key, byte_ranges).await
    }

    async fn get_partial<'a>(
        &'a self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        self.record("get_partial", key.as_str());
        self.inner.get_partial(key, byte_range).await
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.record("size_key", key.as_str());
        self.inner.size_key(key).await
    }

    fn supports_get_partial(&self) -> bool {
        self.inner.supports_get_partial()
    }
}

#[async_trait::async_trait]
impl AsyncListableStorageTraits for Recording {
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        self.record("list", "");
        self.inner.list().await
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        self.record("list_prefix", prefix.as_str());
        self.inner.list_prefix(prefix).await
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        self.record("list_dir", prefix.as_str());
        self.inner.list_dir(prefix).await
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.record("size_prefix", prefix.as_str());
        self.inner.size_prefix(prefix).await
    }

    async fn size(&self) -> Result<u64, StorageError> {
        self.record("size", "");
        self.inner.size().await
    }
}

#[test]
fn each_call_gets_its_own_dir_which_drop_removes() {
    let first = unique_temp_dir("support");
    let second = unique_temp_dir("support");
    assert_ne!(&*first, &*second);
    std::fs::create_dir_all(first.join("nested")).expect("create dir");
    let path = first.to_path_buf();
    drop(first);
    assert!(!path.exists(), "{}", path.display());
}
