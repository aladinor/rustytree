//! Helpers shared by the unit tests of several modules.

use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use icechunk::Repository;
use icechunk::repository::VersionInfo;
use icechunk::storage::new_local_filesystem_storage;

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
