//! Build a zarrs `AsyncReadableListableStorage` from a path or URL.
//!
//! Local-filesystem inputs auto-detect between icechunk repositories
//! (`<root>/repo` file + `<root>/snapshots/` dir → routed through
//! `icechunk_store::open_local_icechunk`) and vanilla Zarr v3 directories
//! (routed through [`RangedReads`] over `LocalFileSystem`, which reads one
//! byte range with one ranged `GET`, a whole value with one `GET`, and
//! everything else through `zarrs_object_store::AsyncObjectStore`).
//!
//! `s3://` URLs go through `AmazonS3Builder` for a vanilla Zarr v3 store,
//! with the same [`RangedReads`] wrapper. Given with a `branch`, `tag` or
//! `snapshot_id`, an `s3://` URL is an icechunk repository instead
//! ([`build_icechunk_s3`], #289); nothing is detected.
//!
//! Each source is a [`WalkSource`], whose [`StoreContents`] says whether it
//! can change while it is read: icechunk cannot (outside its virtual chunks
//! whose references pin nothing), a plain store can.
//! Other remote schemes (`gs://`, `az://`, `http(s)://`) are not yet
//! supported.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::stream::{self, BoxStream, StreamExt};
use icechunk::format::manifest::{Checksum, ChunkPayload, SecondsSinceEpoch, VirtualChunkRef};
use icechunk::format::{ChunkIndices, Path as IcechunkPath};
use icechunk::repository::VersionInfo;
use icechunk::session::Session;
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use zarrs_object_store::AsyncObjectStore;
use zarrs_object_store::object_store::{
    self, CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, aws::AmazonS3Builder,
    local::LocalFileSystem, path::Path as ObjPath, prefix::PrefixStore,
};
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs_storage::{
    AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncReadableListableStorage,
    AsyncReadableStorageTraits, Bytes, MaybeBytes, StorageError, StoreKey, StoreKeys,
    StoreKeysPrefixes, StorePrefix,
};

use crate::error::{Result, RustytreeError};
use crate::icechunk_store::{
    IcechunkBundle, cached_bundle_from_session_bytes, looks_like_icechunk_repo,
    open_local_icechunk, open_s3_icechunk, repository_not_found, s3_bool_option,
};

/// A serializable recipe for reopening a store on a fresh process — the state
/// a [`crate::array::ZarrsArrayHandle`] carries so it can survive a pickle
/// round-trip and reopen on a `dask.distributed` worker (see issue #44).
///
/// v1 covers only icechunk sessions, and does so as a **pure mirror of
/// icechunk's own serialization**: we retain the msgpack bytes icechunk makes
/// of a session (`icechunk-python`'s `PySession.as_bytes()` for a session the
/// user passed; the same `Session::as_bytes` for a repository rustytree
/// opened from an `s3://` URL, #289) and reopen through the session
/// cache ([`crate::icechunk_store::cached_bundle_from_session_bytes`]), which
/// reuses a cached live session for equal bytes and runs `Session::from_bytes`
/// on a miss or when the cache is bypassed. rustytree adds
/// **no** credential handling of its own — icechunk's typed credential enum
/// rides along inside the bytes exactly as icechunk stores it.
///
/// Credential exposure is therefore exactly icechunk's: `from_env` / `anonymous`
/// sessions carry **no** secret into the task graph, whereas **static**
/// credentials (and the scattered `initial` creds of a refreshable session) are
/// embedded in these bytes and so travel to every worker in the pickled graph —
/// identical to distributing an icechunk `Session` directly. For distributed use
/// prefer `from_env` / `anonymous` / `refreshable` credentials.
///
/// That holds for a session the user built. Where rustytree builds the session
/// itself, from an `s3://` URL and `storage_options`, static keys never get
/// into a spec: such handles carry none ([`Pickling::StaticKeys`]) and refuse
/// to pickle.
///
/// Vanilla `s3://` / local stores have no icechunk `Session` to reuse and are a
/// deliberate follow-up (a non-icechunk credential mechanism would not be a
/// literal mirror). Handles built from those inputs carry no spec and refuse to
/// pickle.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) enum ReopenSpec {
    /// The msgpack bytes from `PySession.as_bytes()`. Kept as a plain `Vec<u8>`
    /// so `serde` needs no `rc` feature; handles wrap the spec in an `Arc` to
    /// share these (potentially large) bytes across a tree's arrays in memory.
    // Follow-up: `#[serde(with = "serde_bytes")]` would encode this as a msgpack
    // `bin` instead of an int array, shrinking the pickled state. Deferred with
    // the other wire-size work (per-array duplication) — see issue #44.
    IcechunkSession { bytes: Vec<u8> },
}

/// What the array handles of an open carry to be pickled with.
pub(crate) enum Pickling {
    /// The recipe to reopen the store in another process.
    Reopen(Arc<ReopenSpec>),
    /// Nothing: the store is an icechunk repository opened from an `s3://`
    /// URL with static keys in `storage_options` (#289). The session's
    /// bytes would hold the keys, and rustytree writes no secret into a
    /// pickle, so the handles get no spec and refuse to pickle; the Python
    /// arrays refuse first, with [`STATIC_KEYS_REFUSAL`].
    StaticKeys,
    /// Nothing: a local or vanilla `s3://` store, which has no icechunk
    /// session to mirror. The handles refuse to pickle.
    Unsupported,
}

impl Pickling {
    /// The reopen spec the handles carry, if any.
    pub(crate) fn spec(&self) -> Option<&Arc<ReopenSpec>> {
        match self {
            Pickling::Reopen(spec) => Some(spec),
            Pickling::StaticKeys | Pickling::Unsupported => None,
        }
    }

    /// Why the arrays are not pickled, when the reason is one the Python
    /// arrays give themselves.
    pub(crate) fn refusal(&self) -> Option<&'static str> {
        match self {
            Pickling::StaticKeys => Some(STATIC_KEYS_REFUSAL),
            Pickling::Reopen(_) | Pickling::Unsupported => None,
        }
    }
}

/// Why an array of an icechunk repository opened from an `s3://` URL with
/// static keys is not pickled, and what to do instead.
pub(crate) const STATIC_KEYS_REFUSAL: &str = "rustytree: this array is not picklable: its store \
     was opened from an s3:// URL with static keys in `storage_options` (`access_key_id`, \
     `secret_access_key`, `session_token`), and rustytree does not write a secret into a \
     pickle. To pickle it (for dask.distributed, say), leave the keys out of `storage_options` \
     and give the credentials through the environment of every process (the AWS environment \
     variables, a shared profile or a role), or open the store through an icechunk session. \
     The threaded scheduler (`dask.config.set(scheduler=\"threads\")`) needs no pickle.";

/// Build a [`WalkSource`] from a [`ReopenSpec`]. The single entry point shared
/// by the initial open and the per-worker reopen, so both reconstruct the store
/// exactly the same way. Sync today because the only variant
/// (session cache, else `Session::from_bytes`) is sync; add `async`
/// back when a variant needs it (e.g. the vanilla-store follow-up).
///
/// Icechunk sessions go through the process-wide session cache
/// ([`cached_bundle_from_session_bytes`]): equal session bytes share one live
/// session, so a repeat open or a revived array handle skips the snapshot
/// fetch. `RUSTYTREE_NO_SESSION_CACHE` bypasses the cache.
pub(crate) fn build_store_from_spec(spec: &ReopenSpec) -> Result<WalkSource> {
    match spec {
        ReopenSpec::IcechunkSession { bytes } => Ok(WalkSource::Icechunk(
            cached_bundle_from_session_bytes(bytes)?,
        )),
    }
}

/// Open the icechunk repository at `s3://bucket/prefix` on `version` (#289):
/// the source to walk, and what its array handles carry to be pickled with.
///
/// See [`open_s3_icechunk`] for the open. With anonymous or environment
/// credentials the handles carry the session's bytes, as for a session the
/// user passed; with static keys they carry nothing and refuse to pickle.
pub(crate) async fn build_icechunk_s3(
    bucket: &str,
    prefix: &str,
    version: &VersionInfo,
    options: &HashMap<String, String>,
) -> Result<(WalkSource, Pickling)> {
    let (bundle, session_bytes) = open_s3_icechunk(bucket, prefix, version, options).await?;
    let pickling = match session_bytes {
        Some(bytes) => Pickling::Reopen(Arc::new(ReopenSpec::IcechunkSession { bytes })),
        None => Pickling::StaticKeys,
    };
    Ok((WalkSource::Icechunk(bundle), pickling))
}

/// What kind of store the walk should consume.
///
/// `Icechunk` carries both the live `Session` (used by the snapshot
/// fast-path metadata walker) and the matching zarrs store (used for
/// lazy chunk reads). `Vanilla` is the generic-zarrs path for
/// non-icechunk Zarr v3 stores; only the store handle is needed.
pub(crate) enum WalkSource {
    Icechunk(IcechunkBundle),
    Vanilla(AsyncReadableListableStorage),
}

/// Whether the values a store holds can change while an array handle reads
/// them: what decides how long a handle keeps the shard indexes it reads
/// (#160).
///
/// A handle that reads part of a shard reads the shard's index first, to
/// find its inner chunks. Kept across reads, an index is only right while
/// the shard is not rewritten; read with it after a rewrite, another inner
/// chunk's bytes, or the wrong number of bytes, come back. So a handle keeps
/// indexes past a read only on a [`StoreContents::Snapshot`] store, and only
/// of the shards [`Snapshot::chunk_is_fixed`] says cannot change; it reads
/// every other index again on every read, as zarr-python does.
#[derive(Clone)]
pub(crate) enum StoreContents {
    /// An icechunk session, which reads one snapshot. rustytree opens its
    /// own session (a read-only one at the branch tip for a repository path;
    /// for session bytes, `Session::from_bytes` of them, or the cached
    /// session for equal bytes) and never writes through it, and icechunk
    /// writes each chunk to a new object and never rewrites one, so a commit
    /// made since leaves what the handle reads as it was. The exception is a
    /// virtual chunk, read from an object outside the repository, which can
    /// change: [`Snapshot::chunk_is_fixed`] tells the chunks that cannot
    /// change unnoticed.
    Snapshot(Snapshot),
    /// Any other store: a plain local directory or `s3://` prefix, which
    /// another process can rewrite at any time.
    Mutable,
}

impl StoreContents {
    /// These contents as seen through a store rooted at `prefix` (a node
    /// whose name starts with `__`, #153; see
    /// [`crate::node_location::locate`]), whose keys are relative to it.
    pub(crate) fn rooted_at(self, prefix: &StorePrefix) -> Self {
        match self {
            StoreContents::Snapshot(Snapshot { session, .. }) => {
                StoreContents::Snapshot(Snapshot {
                    session,
                    root: prefix.clone(),
                })
            }
            StoreContents::Mutable => StoreContents::Mutable,
        }
    }
}

/// The icechunk session a [`StoreContents::Snapshot`] store reads through:
/// the one its zarrs store wraps, so a lookup here sees the chunk references
/// the reads use, the session's uncommitted ones included.
#[derive(Clone)]
pub(crate) struct Snapshot {
    session: Arc<RwLock<Session>>,
    /// The prefix of the session's keys that the keys this snapshot is
    /// asked about are relative to: the root, except for the handle of an
    /// array read through a store rooted at it ([`StoreContents::rooted_at`],
    /// which replaces it).
    root: StorePrefix,
}

impl Snapshot {
    fn new(session: Arc<RwLock<Session>>) -> Self {
        Self {
            session,
            root: StorePrefix::root(),
        }
    }

    /// Whether the chunk stored under `key` reads the same bytes for as long
    /// as the session is open, or else fails, so an index read from it from
    /// `read_from` on can be kept (#166). `read_from` is when that index
    /// read started.
    ///
    /// Anything uncertain answers `false`, so the caller reads the index
    /// again on the next read: a key icechunk would not read as a chunk
    /// key, a failed lookup, no reference, or a kind of reference this
    /// version of icechunk does not have. See [`payload_is_fixed`] for the
    /// kinds.
    pub(crate) async fn chunk_is_fixed(&self, key: &StoreKey, read_from: SystemTime) -> bool {
        let key = format!("{}{}", self.root.as_str(), key.as_str());
        let Some((path, coords)) = icechunk_chunk(&key) else {
            return false;
        };
        let payload = self
            .session
            .read()
            .await
            .get_chunk_ref(&path, &coords)
            .await;
        matches!(payload, Ok(Some(payload)) if payload_is_fixed(&payload, read_from))
    }
}

/// How long after the second a last-modified pin records a virtual chunk's
/// index must have started to be read for the index to be kept (#166).
///
/// icechunk reads an object pinned to second `T` with no error as long as
/// its modification time, as the store stamps it, is not after `T`: S3's
/// `If-Unmodified-Since` and `object_store`'s `if_unmodified_since` compare
/// it with `T`, and icechunk's HTTP-style and storage-backed fetchers
/// compare it floored to a whole second, so an object stamped within the
/// second after `T` passes those too. An index whose read started more
/// than this margin after `T + 1 s`, by this machine's clock, comes from
/// the object as it was then, and a later rewrite is stamped after
/// `T + 1 s` and refused, as long as the store's clock lags this machine's
/// by no more than the margin less the longest time between the stamp a
/// write gets and the moment it becomes visible (S3 stamps an upload when
/// it starts): the two share the one margin. An hour is wide: NTP keeps
/// clocks within seconds, which leaves nearly the hour for an upload, and
/// a clock 15 minutes off (where S3 starts refusing signed requests) still
/// leaves about 45 minutes. An object whose modification time is set
/// back on purpose (a local file with a forged mtime) is outside what a
/// last-modified pin protects, for icechunk as for rustytree. The cost of
/// the margin: the index of a shard pinned within the last hour is read on
/// every read, as an unpinned shard's, until a read from an hour on keeps
/// it.
pub(crate) const LAST_MODIFIED_MARGIN: Duration = Duration::from_hours(1);

/// Whether a chunk read through `payload` reads the same bytes for as long
/// as the session is open, or else fails, for an index read started at
/// `read_from`.
///
/// A native chunk is an object icechunk wrote and never rewrites, and an
/// inline chunk is held in the manifest: both are fixed. A virtual chunk is
/// part of an object outside the repository, which can be rewritten at any
/// time. If its reference pins the object's `ETag`, icechunk refuses to
/// read the object once it has changed, with an error: fixed. If it pins a
/// modification time `T`, icechunk refuses only an object modified after
/// `T`: fixed only once `read_from` is [`LAST_MODIFIED_MARGIN`] past the
/// end of second `T`, and not for a `T` in the future or a `read_from`
/// before the epoch. If it pins neither, icechunk reads whatever the object
/// holds now: not fixed. Each index read decides anew, so a pin too recent
/// for one read is kept by a read that starts once it is old enough.
fn payload_is_fixed(payload: &ChunkPayload, read_from: SystemTime) -> bool {
    match payload {
        ChunkPayload::Ref(_)
        | ChunkPayload::Inline(_)
        | ChunkPayload::Virtual(VirtualChunkRef {
            checksum: Some(Checksum::ETag(_)),
            ..
        }) => true,
        ChunkPayload::Virtual(VirtualChunkRef {
            checksum: Some(Checksum::LastModified(SecondsSinceEpoch(pinned))),
            ..
        }) => {
            let Ok(read_from) = read_from.duration_since(UNIX_EPOCH) else {
                return false;
            };
            Duration::from_secs(u64::from(*pinned) + 1)
                .checked_add(LAST_MODIFIED_MARGIN)
                .is_some_and(|safe| read_from > safe)
        }
        _ => false,
    }
}

/// The array path and chunk coordinates icechunk reads for the store key
/// `key`, as `icechunk::Store` parses a chunk key (its private `Key::parse`
/// in icechunk 2.5.0, `src/store.rs`): the text before the last `c` is the
/// array, the `/`-separated numbers after it the coordinates. `None` for a
/// key it would not read as a chunk key with coordinates (a metadata key,
/// Zarr v2 keys, `.` separators), which no shard read here sends.
fn icechunk_chunk(key: &str) -> Option<(IcechunkPath, ChunkIndices)> {
    let (array, coords) = key.rsplit_once('c')?;
    let array = array.strip_suffix('/').unwrap_or(array);
    let coords = coords
        .strip_prefix('/')?
        .split('/')
        .map(|n| n.parse::<u32>().ok())
        .collect::<Option<Vec<u32>>>()?;
    let path = IcechunkPath::new(&format!("/{array}")).ok()?;
    Some((path, ChunkIndices(coords)))
}

impl WalkSource {
    /// Whether what this source holds can change while it is read.
    pub(crate) fn contents(&self) -> StoreContents {
        match self {
            WalkSource::Icechunk(bundle) => {
                StoreContents::Snapshot(Snapshot::new(Arc::clone(&bundle.session)))
            }
            WalkSource::Vanilla(_) => StoreContents::Mutable,
        }
    }

    /// The zarrs store backing this source. Used when reopening a single array
    /// by path (the pickle-revive path) where the session's metadata walker is
    /// not needed — only lazy chunk reads.
    pub(crate) fn into_store(self) -> AsyncReadableListableStorage {
        match self {
            WalkSource::Icechunk(bundle) => bundle.store,
            WalkSource::Vanilla(store) => store,
        }
    }
}

/// Build a [`WalkSource`] for a local-filesystem path.
///
/// Detects icechunk repositories automatically and opens them at the given
/// `version` (the tip of `main` when `None`); other directories are
/// opened as vanilla Zarr v3 stores. A branch is silently ignored on the
/// vanilla path, as it always was; a tag or a snapshot id, which no plain
/// store has, is refused there. With a `version`, a path that does not exist
/// is a missing repository, as on `s3://` (#297).
pub(crate) async fn build_local_store(
    path: &Path,
    version: Option<&VersionInfo>,
) -> Result<WalkSource> {
    if looks_like_icechunk_repo(path) {
        let main = VersionInfo::BranchTipRef("main".to_string());
        let bundle = open_local_icechunk(path, version.unwrap_or(&main)).await?;
        return Ok(WalkSource::Icechunk(bundle));
    }
    // Only a path known to be absent: one that cannot be checked (permission)
    // keeps the error it gets below.
    if version.is_some() && matches!(path.try_exists(), Ok(false)) {
        return Err(repository_not_found(&path.display().to_string()));
    }
    if matches!(
        version,
        Some(VersionInfo::TagRef(_) | VersionInfo::SnapshotId(_))
    ) {
        return Err(RustytreeError::InvalidInput(format!(
            "`tag` and `snapshot_id` select a version of an icechunk repository, and {} is \
             not one",
            path.display()
        )));
    }
    Ok(WalkSource::Vanilla(build_vanilla_local(path)?))
}

/// Open a directory as a vanilla Zarr v3 store via `LocalFileSystem`.
///
/// The filesystem is wrapped in [`LiteralNames`] so a store key reaches the
/// disk as the same file name the directory listing reports (issue #123).
fn build_vanilla_local(path: &Path) -> Result<AsyncReadableListableStorage> {
    let local = LocalFileSystem::new_with_prefix(path).map_err(|err| {
        RustytreeError::Io(std::io::Error::other(format!(
            "failed to open local filesystem at {}: {err}",
            path.display()
        )))
    })?;
    Ok(Arc::new(RangedReads::new(LiteralNames {
        fs: local,
        root: path.to_path_buf(),
    })))
}

/// A read-only `LocalFileSystem` that maps each Zarr key to the file of the
/// same name (issue #123).
///
/// `zarrs_object_store` turns a key into an `object_store` [`ObjPath`] with
/// `Path::from`, which percent-encodes every non-ASCII byte and the ASCII
/// characters `object_store` reserves (`` % # [ ] { } ^ ~ * ? | < > " ` ``,
/// the backslash, and control characters). `LocalFileSystem` keeps that
/// encoding in the file name it opens, so the key `é/zarr.json` opens
/// `%C3%A9/zarr.json`, while its listings report names as they are on disk
/// (`é`). zarr-python names directories literally, so a group or array whose
/// name holds such a character was listed but never found: with consolidated
/// metadata at the root the open raised `KeyError`, otherwise the node was
/// left out of the tree with no error.
///
/// Each path is decoded back to the key before it reaches `LocalFileSystem`.
/// `Path::from` encodes every `%` it is given, so decoding is the exact
/// inverse and a literal `%41` in a name stays `%41`.
///
/// `LocalFileSystem` cannot address a key segment holding an ASCII control
/// character. A read of a key with such a segment is "not found" when no
/// file of that name exists, so an absent group raises `KeyError` as with
/// `engine="zarr"`; when the file does exist, the read is an error naming
/// the key, so the node is never dropped or reported missing. A key with a
/// NUL byte, or with an empty, `.` or `..` segment (which Zarr forbids), is
/// never looked up on disk: no file can have that name, so its read is
/// always "not found". A listing under a prefix `LocalFileSystem` cannot
/// address is always the error naming the key.
///
/// `s3://` stores get the same decoding from [`LiteralKeys`] (issue #135).
#[derive(Debug)]
struct LiteralNames {
    fs: LocalFileSystem,
    /// The store's directory, to look for a file `fs` cannot address.
    root: std::path::PathBuf,
}

impl std::fmt::Display for LiteralNames {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LiteralNames({})", self.fs)
    }
}

/// The error for a key `LocalFileSystem` cannot address; quotes the key.
fn unaddressable(source: &object_store::path::Error) -> object_store::Error {
    object_store::Error::Generic {
        store: "LocalFileSystem",
        source: format!("a local directory store cannot hold this Zarr key: {source}").into(),
    }
}

/// Undo the percent-encoding `Path::from` applied to a Zarr prefix, for a
/// listing. The error quotes the decoded key.
fn literal_path(location: &ObjPath) -> object_store::Result<ObjPath> {
    ObjPath::from_url_path(location.as_ref()).map_err(|source| unaddressable(&source))
}

impl LiteralNames {
    /// The path to read for `location`: the decoded key when
    /// `LocalFileSystem` can address it. Otherwise "not found", except for a
    /// key whose unaddressable segment is a control character and whose file
    /// exists on disk, which is an error naming the key. A key with a NUL
    /// byte or an empty, `.` or `..` segment is never looked up and is always
    /// "not found".
    async fn read_path(&self, location: &ObjPath) -> object_store::Result<ObjPath> {
        let source = match ObjPath::from_url_path(location.as_ref()) {
            Ok(path) => return Ok(path),
            Err(source) => source,
        };
        // `BadSegment` carries the decoded key. No file name holds a NUL
        // byte, so such a key cannot exist (and `try_exists` would refuse
        // it). An empty, `.` or `..` segment is never a Zarr key, and joining
        // it would name another file.
        let file = match &source {
            object_store::path::Error::BadSegment { path, .. } if !path.contains('\0') => {
                let segments: Vec<&str> = path.split('/').collect();
                let addressable = !segments
                    .iter()
                    .any(|s| s.is_empty() || *s == "." || *s == "..");
                addressable.then(|| {
                    segments
                        .iter()
                        .fold(self.root.clone(), |dir, s| dir.join(s))
                })
            }
            _ => None,
        };
        let exists = match file {
            Some(file) => tokio::task::spawn_blocking(move || file.try_exists())
                .await
                .map_err(|err| object_store::Error::JoinError { source: err })?
                .map_err(|err| object_store::Error::Generic {
                    store: "LocalFileSystem",
                    source: Box::new(err),
                })?,
            None => false,
        };
        if exists {
            Err(unaddressable(&source))
        } else {
            Err(object_store::Error::NotFound {
                path: location.to_string(),
                source: Box::new(source),
            })
        }
    }
}

/// The error every write method returns: rustytree only reads stores.
fn read_only(operation: &str) -> object_store::Error {
    object_store::Error::NotImplemented {
        operation: operation.to_string(),
        implementer: "rustytree's read-only store".to_string(),
    }
}

#[async_trait::async_trait]
impl ObjectStore for LiteralNames {
    async fn put_opts(
        &self,
        _location: &ObjPath,
        _payload: PutPayload,
        _opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        Err(read_only("put"))
    }

    async fn put_multipart_opts(
        &self,
        _location: &ObjPath,
        _opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(read_only("put_multipart"))
    }

    async fn get_opts(
        &self,
        location: &ObjPath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.fs
            .get_opts(&self.read_path(location).await?, options)
            .await
    }

    async fn get_ranges(
        &self,
        location: &ObjPath,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.fs
            .get_ranges(&self.read_path(location).await?, ranges)
            .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<ObjPath>>,
    ) -> BoxStream<'static, object_store::Result<ObjPath>> {
        locations.map(|_| Err(read_only("delete"))).boxed()
    }

    fn list(
        &self,
        prefix: Option<&ObjPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        match prefix.map(literal_path).transpose() {
            Ok(prefix) => self.fs.list(prefix.as_ref()),
            Err(err) => stream::once(async { Err(err) }).boxed(),
        }
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjPath>,
        offset: &ObjPath,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        match (prefix.map(literal_path).transpose(), literal_path(offset)) {
            (Ok(prefix), Ok(offset)) => self.fs.list_with_offset(prefix.as_ref(), &offset),
            (Err(err), _) | (_, Err(err)) => stream::once(async { Err(err) }).boxed(),
        }
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjPath>,
    ) -> object_store::Result<ListResult> {
        let prefix = prefix.map(literal_path).transpose()?;
        self.fs.list_with_delimiter(prefix.as_ref()).await
    }

    async fn copy_opts(
        &self,
        _from: &ObjPath,
        _to: &ObjPath,
        _options: CopyOptions,
    ) -> object_store::Result<()> {
        Err(read_only("copy"))
    }
}

/// Build a vanilla Zarr v3 store rooted at an S3 bucket + prefix.
///
/// `options` accepts the standard fsspec/xarray-style S3 keys: `region`,
/// `endpoint`, `access_key_id`, `secret_access_key`, `session_token`,
/// `allow_http` (bool string), `skip_signature` (bool string; `anon` is an
/// alias). Unknown keys are rejected so typos surface immediately rather
/// than silently disabling auth.
///
/// `AmazonS3Builder::from_env()` is the base, so `AWS_REGION` /
/// `AWS_ACCESS_KEY_ID` / etc. are picked up automatically; anything in
/// `options` overrides.
///
/// `prefix` is the key of the store's root inside the bucket, used
/// literally: `s3://bucket/a/é.zarr` reads the objects whose keys start with
/// `a/é.zarr/`. A prefix `object_store` cannot represent (an empty segment as
/// in `a//b`, a `.` or `..` segment, an ASCII control character) is refused
/// with `InvalidInput`.
pub(crate) fn build_vanilla_s3(
    bucket: &str,
    prefix: &str,
    options: &HashMap<String, String>,
) -> Result<AsyncReadableListableStorage> {
    let url = s3_url(bucket, prefix);
    let prefix = store_prefix(&url, prefix)?;

    // The URL names the bucket only. `AmazonS3Builder` takes the bucket from
    // an `s3://` URL's host and ignores its path, so a prefix in the URL was
    // dropped (issue #135); `remote_store` applies it instead.
    let mut builder = AmazonS3Builder::from_env().with_url(format!("s3://{bucket}"));
    for (key, value) in options {
        builder = apply_s3_option(builder, key, value)?;
    }

    let store = builder.build().map_err(|err| {
        RustytreeError::Other(format!("failed to build S3 store for {url}: {err}"))
    })?;
    Ok(remote_store(Arc::new(store), prefix))
}

/// The `s3://` URL of a store, as the user would write it.
pub(crate) fn s3_url(bucket: &str, prefix: &str) -> String {
    if prefix.is_empty() {
        format!("s3://{bucket}")
    } else {
        format!("s3://{bucket}/{prefix}")
    }
}

/// The store's root key inside its bucket, kept literal (`Path::parse`, not
/// `Path::from`, which would percent-encode it the way issue #135 describes
/// for node names). `None` for a store at the bucket root.
fn store_prefix(url: &str, prefix: &str) -> Result<Option<ObjPath>> {
    if prefix.is_empty() {
        return Ok(None);
    }
    ObjPath::parse(prefix).map(Some).map_err(|err| {
        RustytreeError::InvalidInput(format!(
            "cannot open {url}: `{prefix}` is not a usable object key prefix ({err})"
        ))
    })
}

/// Wrap a remote object store as a Zarr store rooted at `prefix`.
///
/// [`LiteralKeys`] sits outside the [`PrefixStore`], so the prefix and the
/// decoded key join as the literal strings they are, and listings come back
/// relative to the store's root. A store at the bucket root has no
/// `PrefixStore`, so its requests are the ones `object_store` sends for the
/// key itself.
fn remote_store(
    inner: Arc<dyn ObjectStore>,
    prefix: Option<ObjPath>,
) -> AsyncReadableListableStorage {
    let inner: Arc<dyn ObjectStore> = match prefix {
        Some(prefix) => Arc::new(PrefixStore::new(inner, prefix)),
        None => inner,
    };
    Arc::new(RangedReads::new(LiteralKeys(inner)))
}

/// A Zarr store over an `object_store` store that reads one byte range of a
/// value with one ranged `GET` (#160).
///
/// `zarrs_object_store` asks for a value's size (a `HEAD` request) before
/// every read of part of it, to turn its byte ranges into offsets, so each
/// such read was two requests. The reads of part of a shard (its index, its
/// inner chunks) are one byte range each, which `object_store` can request
/// directly: an offset and length, an offset to the end, or the last bytes
/// (a suffix range), as zarr-python requests them. A value that is not there
/// reads as `None`, as through `zarrs_object_store`. A read of a whole value
/// is made here too, with the one `GET` `zarrs_object_store` sends for it:
/// `zarrs_object_store` hands every error on as text alone, and a read the
/// store refused for want of permission must keep that kind
/// ([`storage_error`], #211), as both reads made here do. Everything else,
/// reads of several ranges at once included, goes through
/// `zarrs_object_store`.
struct RangedReads<T: ObjectStore> {
    store: Arc<T>,
    zarr: AsyncObjectStore<Arc<T>>,
}

impl<T: ObjectStore + Refusals> RangedReads<T> {
    fn new(store: T) -> Self {
        let store = Arc::new(store);
        Self {
            zarr: AsyncObjectStore::new(Arc::clone(&store)),
            store,
        }
    }

    /// One range of the value at `key`, with one request. As through
    /// `zarrs_object_store`, the bytes must be all the range asks for: a
    /// range from an offset with a length that runs past the end of the
    /// value is an error, not cut short.
    async fn get_range(
        &self,
        key: &StoreKey,
        range: ByteRange,
    ) -> std::result::Result<MaybeBytes, StorageError> {
        let (range, wanted) = match range {
            ByteRange::FromStart(offset, None) => (GetRange::Offset(offset), None),
            ByteRange::FromStart(offset, Some(length)) => {
                let end = offset.checked_add(length).ok_or_else(|| {
                    StorageError::Other(format!(
                        "the byte range {offset}+{length} of {key} overflows"
                    ))
                })?;
                (GetRange::Bounded(offset..end), Some(offset..end))
            }
            ByteRange::Suffix(length) => (GetRange::Suffix(length), None),
        };
        let options = GetOptions {
            range: Some(range),
            ..GetOptions::default()
        };
        // `Path::from`, as `zarrs_object_store` makes a key into a path.
        let path = ObjPath::from(key.as_str());
        let fetched = match self.store.get_opts(&path, options).await {
            Ok(result) => {
                let got = result.range.clone();
                result.bytes().await.map(|bytes| (got, bytes))
            }
            Err(err) => Err(err),
        };
        let (got, bytes) = match fetched {
            Ok(fetched) => fetched,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(err) => return Err(storage_error::<T>(err)),
        };
        let expected = got.end.saturating_sub(got.start);
        if wanted.as_ref().is_some_and(|wanted| *wanted != got) || bytes.len() as u64 != expected {
            return Err(StorageError::Other(format!(
                "Unexpected length of bytes returned for {key}: asked for {wanted:?}, got {} bytes \
                 of {got:?}",
                bytes.len()
            )));
        }
        Ok(Some(bytes))
    }
}

/// How an `object_store` store under [`RangedReads`] says that it refused a
/// read for want of permission or credentials.
trait Refusals {
    /// Whether `err` is such a refusal: by default `object_store`'s
    /// [`refused`], as its remote stores report one.
    fn refuses(err: &object_store::Error) -> bool {
        refused(err)
    }
}

impl Refusals for LiteralKeys {}

impl Refusals for LiteralNames {
    /// `LocalFileSystem` reports a file the operating system refuses to open
    /// or to read as a generic error caused by that refusal
    /// (`io::ErrorKind::PermissionDenied`: `EACCES` or `EPERM`, Windows's
    /// `ERROR_ACCESS_DENIED`), whichever step it came from: a file that
    /// opens but whose read is refused (a FUSE or network filesystem, an
    /// LSM or fanotify hook) is a refusal too. A generic error of another
    /// store could carry such a cause from elsewhere (a connection the
    /// system refused), which is why only this store looks for it.
    fn refuses(err: &object_store::Error) -> bool {
        let object_store::Error::Generic { source, .. } = err else {
            return refused(err);
        };
        let source: &(dyn std::error::Error + 'static) = source.as_ref();
        std::iter::successors(Some(source), |err| err.source())
            .filter_map(|err| err.downcast_ref::<std::io::Error>())
            .any(|err| err.kind() == std::io::ErrorKind::PermissionDenied)
    }
}

/// Whether `err` is `object_store`'s refusal of a request for want of
/// permission (HTTP 403, `PermissionDenied`) or of valid credentials (HTTP
/// 401, `Unauthenticated`).
fn refused(err: &object_store::Error) -> bool {
    matches!(
        err,
        object_store::Error::PermissionDenied { .. } | object_store::Error::Unauthenticated { .. }
    )
}

/// `err` as a Zarr storage error, with the text `zarrs_object_store` gives
/// it. `zarrs_object_store` hands every error on as `StorageError::Other`,
/// text alone; a read the store `T` refused for want of permission or
/// credentials ([`Refusals`]) is an I/O error of kind `PermissionDenied`
/// instead, holding `err`, so that the walk tells it by that kind
/// (`node_location::access_denied`, #211). Its text is `err`'s all the same.
fn storage_error<T: Refusals>(err: object_store::Error) -> StorageError {
    if T::refuses(&err) {
        let err = std::io::Error::new(std::io::ErrorKind::PermissionDenied, err);
        StorageError::IOError(Arc::new(err))
    } else {
        StorageError::Other(err.to_string())
    }
}

#[async_trait::async_trait]
impl<T: ObjectStore + Refusals> AsyncReadableStorageTraits for RangedReads<T> {
    /// The value at `key`, read as `zarrs_object_store` reads it (one `GET`,
    /// `None` when it is not there, its length checked), its errors given
    /// by [`storage_error`].
    async fn get(&self, key: &StoreKey) -> std::result::Result<MaybeBytes, StorageError> {
        // `Path::from`, as `zarrs_object_store` makes a key into a path.
        let path = ObjPath::from(key.as_str());
        let result = match self.store.get_opts(&path, GetOptions::default()).await {
            Ok(result) => result,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(err) => return Err(storage_error::<T>(err)),
        };
        let expected = result.meta.size;
        let bytes = result.bytes().await.map_err(storage_error::<T>)?;
        if bytes.len() as u64 != expected {
            return Err(StorageError::Other(format!(
                "Unexpected length of bytes returned, expected {expected}, got {}",
                bytes.len()
            )));
        }
        Ok(Some(bytes))
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        mut byte_ranges: ByteRangeIterator<'a>,
    ) -> std::result::Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        let Some(first) = byte_ranges.next() else {
            return self.zarr.get_partial_many(key, byte_ranges).await;
        };
        let second = byte_ranges.next();
        // `object_store` refuses an empty range; `zarrs_object_store` reads it.
        let empty = matches!(
            first,
            ByteRange::FromStart(_, Some(0)) | ByteRange::Suffix(0)
        );
        if second.is_none() && !empty {
            let bytes = self.get_range(key, first).await?;
            return Ok(bytes.map(|bytes| stream::iter([Ok(bytes)]).boxed()));
        }
        let ranges = std::iter::once(first).chain(second).chain(byte_ranges);
        self.zarr.get_partial_many(key, Box::new(ranges)).await
    }

    async fn size_key(&self, key: &StoreKey) -> std::result::Result<Option<u64>, StorageError> {
        self.zarr.size_key(key).await
    }

    fn supports_get_partial(&self) -> bool {
        self.zarr.supports_get_partial()
    }
}

#[async_trait::async_trait]
impl<T: ObjectStore> AsyncListableStorageTraits for RangedReads<T> {
    async fn list(&self) -> std::result::Result<StoreKeys, StorageError> {
        self.zarr.list().await
    }

    async fn list_prefix(
        &self,
        prefix: &StorePrefix,
    ) -> std::result::Result<StoreKeys, StorageError> {
        self.zarr.list_prefix(prefix).await
    }

    async fn list_dir(
        &self,
        prefix: &StorePrefix,
    ) -> std::result::Result<StoreKeysPrefixes, StorageError> {
        self.zarr.list_dir(prefix).await
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> std::result::Result<u64, StorageError> {
        self.zarr.size_prefix(prefix).await
    }
}

/// A read-only remote store that addresses each Zarr key as the object of the
/// same key (issue #135).
///
/// `zarrs_object_store` turns a key into an `object_store` [`ObjPath`] with
/// `Path::from`, which percent-encodes every non-ASCII byte and the ASCII
/// characters `object_store` reserves (see [`LiteralNames`]). The S3 client
/// then percent-encodes the path again for the request, so S3 was asked for
/// the key with the first encoding in it: `é/zarr.json` was sent as
/// `%25C3%25A9/zarr.json`, the key `%C3%A9/zarr.json`, while zarr-python
/// writes `é/zarr.json`. Listings report keys as they are, so such a node was
/// listed but never found, as on local stores before #123.
///
/// Each path is decoded back to the key before it reaches the inner store,
/// which encodes it once for the request. A literal `%41` in a name stays
/// `%41`. A key `object_store` cannot represent (a segment holding an ASCII
/// control character) is refused with an error naming the key, never
/// reported as not found.
#[derive(Debug)]
struct LiteralKeys(Arc<dyn ObjectStore>);

impl std::fmt::Display for LiteralKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LiteralKeys({})", self.0)
    }
}

/// Undo the percent-encoding `Path::from` applied to a Zarr key, for a remote
/// store. The error quotes the decoded key.
fn literal_key(location: &ObjPath) -> object_store::Result<ObjPath> {
    ObjPath::from_url_path(location.as_ref()).map_err(|source| object_store::Error::Generic {
        store: "S3",
        source: format!("an object store key cannot hold this Zarr key: {source}").into(),
    })
}

#[async_trait::async_trait]
impl ObjectStore for LiteralKeys {
    async fn put_opts(
        &self,
        _location: &ObjPath,
        _payload: PutPayload,
        _opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        Err(read_only("put"))
    }

    async fn put_multipart_opts(
        &self,
        _location: &ObjPath,
        _opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(read_only("put_multipart"))
    }

    async fn get_opts(
        &self,
        location: &ObjPath,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.0.get_opts(&literal_key(location)?, options).await
    }

    async fn get_ranges(
        &self,
        location: &ObjPath,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.0.get_ranges(&literal_key(location)?, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<ObjPath>>,
    ) -> BoxStream<'static, object_store::Result<ObjPath>> {
        locations.map(|_| Err(read_only("delete"))).boxed()
    }

    fn list(
        &self,
        prefix: Option<&ObjPath>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        match prefix.map(literal_key).transpose() {
            Ok(prefix) => self.0.list(prefix.as_ref()),
            Err(err) => stream::once(async { Err(err) }).boxed(),
        }
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjPath>,
        offset: &ObjPath,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        match (prefix.map(literal_key).transpose(), literal_key(offset)) {
            (Ok(prefix), Ok(offset)) => self.0.list_with_offset(prefix.as_ref(), &offset),
            (Err(err), _) | (_, Err(err)) => stream::once(async { Err(err) }).boxed(),
        }
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjPath>,
    ) -> object_store::Result<ListResult> {
        let prefix = prefix.map(literal_key).transpose()?;
        self.0.list_with_delimiter(prefix.as_ref()).await
    }

    async fn copy_opts(
        &self,
        _from: &ObjPath,
        _to: &ObjPath,
        _options: CopyOptions,
    ) -> object_store::Result<()> {
        Err(read_only("copy"))
    }
}

/// Name the store and the missing object in the walk's "not found" error of
/// an `s3://` open. When the requested group itself is missing (the store is
/// absent, or `group=` names no group), the message gives the full key of its
/// metadata, `s3://bucket/prefix/group/zarr.json`. Only
/// [`RustytreeError::NotFound`] is named: a group missing from the root's
/// consolidated metadata ([`RustytreeError::NotInConsolidated`]) is no
/// missing object, and is passed on as it is.
pub(crate) fn name_s3_not_found(
    err: RustytreeError,
    bucket: &str,
    prefix: &str,
    group: &str,
) -> RustytreeError {
    let RustytreeError::NotFound(message) = err else {
        return err;
    };
    let url = s3_url(bucket, prefix);
    if message != crate::walk::group_not_found_message(group) {
        return RustytreeError::NotFound(format!("{message} {url}"));
    }
    let key = [prefix, group.trim_matches('/'), "zarr.json"]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("/");
    RustytreeError::NotFound(format!(
        "{message} {url}: no object s3://{bucket}/{key}. {ICECHUNK_URL_HINT}"
    ))
}

/// What the "not found" error of a plain `s3://` open adds when the group it
/// starts at is missing: an `s3://` URL is read as a plain Zarr store unless
/// a version of an icechunk repository is asked for (#289), and an icechunk
/// repository has no `zarr.json` objects.
const ICECHUNK_URL_HINT: &str = "If this is an icechunk repository, pass `branch=`, `tag=` or \
     `snapshot_id=` to open it as one";

/// Apply one fsspec/xarray-style S3 option to the builder.
fn apply_s3_option(builder: AmazonS3Builder, key: &str, value: &str) -> Result<AmazonS3Builder> {
    let bool_opt = || s3_bool_option(key, value);
    match key {
        "region" => Ok(builder.with_region(value)),
        "endpoint" => Ok(builder.with_endpoint(value)),
        "access_key_id" => Ok(builder.with_access_key_id(value)),
        "secret_access_key" => Ok(builder.with_secret_access_key(value)),
        "session_token" => Ok(builder.with_token(value)),
        "allow_http" => Ok(builder.with_allow_http(bool_opt()?)),
        // `anon` is the fsspec spelling; map it to skip_signature.
        "skip_signature" | "anon" => Ok(builder.with_skip_signature(bool_opt()?)),
        other => Err(RustytreeError::InvalidInput(format!(
            "unknown s3 storage option: `{other}`"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reopen_spec_round_trips_through_rmp_serde() {
        // Pin the exact pickle-state wire format `ZarrsArrayHandle::__reduce__`
        // serialises and `_reopen_array_handle` decodes: the `(ReopenSpec, path)`
        // tuple, not just the spec. A tuple-shape or enum-tag drift would corrupt
        // every worker's reopen — and the Python E2E test wouldn't localise it
        // here.
        let state = (
            ReopenSpec::IcechunkSession {
                bytes: vec![1, 2, 3, 4, 250, 128, 0],
            },
            "/volume_a/sweep_0/dbz".to_string(),
        );
        let encoded = rmp_serde::to_vec(&state).expect("serialize pickle state");
        let (ReopenSpec::IcechunkSession { bytes }, path): (ReopenSpec, String) =
            rmp_serde::from_slice(&encoded).expect("deserialize pickle state");
        assert_eq!(bytes, vec![1, 2, 3, 4, 250, 128, 0]);
        assert_eq!(path, "/volume_a/sweep_0/dbz");
    }

    /// Only a reopen spec reaches the handles, and only the static-keys
    /// case has a refusal of its own, which names both ways out.
    #[test]
    fn pickling_gives_a_spec_or_a_refusal() {
        let spec = Arc::new(ReopenSpec::IcechunkSession { bytes: vec![1] });
        let reopen = Pickling::Reopen(Arc::clone(&spec));
        assert!(reopen.spec().is_some_and(|held| Arc::ptr_eq(held, &spec)));
        assert_eq!(reopen.refusal(), None);
        assert!(Pickling::Unsupported.spec().is_none());
        assert_eq!(Pickling::Unsupported.refusal(), None);
        assert!(Pickling::StaticKeys.spec().is_none());
        let refusal = Pickling::StaticKeys.refusal().expect("a refusal");
        assert!(refusal.contains("environment") && refusal.contains("icechunk session"));
    }

    /// The hint of a plain `s3://` open that finds no group to start at: the
    /// URL may be an icechunk repository, which is never detected (#289).
    #[test]
    fn missing_start_group_of_a_plain_s3_open_hints_at_icechunk() {
        let missing = RustytreeError::NotFound(crate::walk::group_not_found_message("/"));
        let RustytreeError::NotFound(msg) = name_s3_not_found(missing, "bucket", "prefix", "/")
        else {
            panic!("expected NotFound");
        };
        assert!(
            msg.contains("no object s3://bucket/prefix/zarr.json. If this is an icechunk"),
            "{msg}"
        );
        assert!(msg.contains("`branch=`, `tag=` or `snapshot_id=`"), "{msg}");
    }

    /// A plain directory has no versions: a branch is ignored there, as it
    /// always was, and a tag or a snapshot id is refused.
    #[test]
    fn plain_directory_ignores_a_branch_and_refuses_a_tag_or_snapshot() {
        let plain = crate::test_support::unique_temp_dir("plain-version");
        std::fs::create_dir_all(&plain).expect("create directory");
        let runtime = crate::runtime::handle();
        let branch = VersionInfo::BranchTipRef("dev".to_string());
        assert!(
            runtime
                .block_on(build_local_store(&plain, Some(&branch)))
                .is_ok()
        );
        for version in [
            VersionInfo::TagRef("v1".to_string()),
            VersionInfo::SnapshotId(icechunk::format::SnapshotId::random()),
        ] {
            assert!(matches!(
                runtime.block_on(build_local_store(&plain, Some(&version))),
                Err(RustytreeError::InvalidInput(_))
            ));
        }
    }

    /// Whether `source` is a snapshot whose lookups go to the very session
    /// its zarrs store reads through.
    fn reads_its_own_snapshot(source: &WalkSource) -> bool {
        match (source, source.contents()) {
            (WalkSource::Icechunk(bundle), StoreContents::Snapshot(snapshot)) => {
                Arc::ptr_eq(&bundle.session, &snapshot.session)
            }
            _ => false,
        }
    }

    /// Every way a store is built gets the kind that decides how long its
    /// handles keep shard indexes (#160): icechunk, from a repository path
    /// or from session bytes (an open, and a handle revived from a pickle),
    /// cannot change while it is read, outside its virtual chunks, which
    /// its own session tells apart (#166); a plain directory or `s3://`
    /// prefix can.
    #[test]
    fn store_contents_follow_how_the_store_was_built() {
        let (repo, bytes) = crate::test_support::session_bytes_for_new_repo("store-contents");
        let spec = ReopenSpec::IcechunkSession { bytes };
        let source = build_store_from_spec(&spec).expect("session bytes");
        assert!(reads_its_own_snapshot(&source));
        let runtime = crate::runtime::handle();
        let source = runtime
            .block_on(build_local_store(&repo, None))
            .expect("repository path");
        assert!(reads_its_own_snapshot(&source));

        let plain = crate::test_support::unique_temp_dir("store-contents-plain");
        std::fs::create_dir_all(&plain).expect("create directory");
        let source = runtime
            .block_on(build_local_store(&plain, None))
            .expect("plain directory");
        assert!(matches!(source.contents(), StoreContents::Mutable));
        let s3 = build_vanilla_s3("bucket", "prefix", &HashMap::new()).expect("s3 store");
        assert!(matches!(
            WalkSource::Vanilla(s3).contents(),
            StoreContents::Mutable
        ));
    }

    /// A chunk key maps to the array and coordinates icechunk's own store
    /// reads for it; any key it would not read as a chunk with coordinates
    /// maps to nothing, which a lookup treats as a chunk that can change.
    #[test]
    fn chunk_keys_map_as_icechunk_parses_them() {
        let chunk =
            |key: &str| icechunk_chunk(key).map(|(path, coords)| (path.to_string(), coords.0));
        assert_eq!(chunk("a/c/1/0"), Some(("/a".to_owned(), vec![1, 0])));
        assert_eq!(
            chunk("VCP-212/sweep_0/DBZH/c/0/0/0"),
            Some(("/VCP-212/sweep_0/DBZH".to_owned(), vec![0, 0, 0]))
        );
        // A `c` in the array's name: the last `c` is the separator.
        assert_eq!(chunk("c/cc/c/3"), Some(("/c/cc".to_owned(), vec![3])));
        assert_eq!(chunk("c/7"), Some(("/".to_owned(), vec![7])));
        for key in [
            "a/zarr.json",
            "zarr.json",
            "a/c",
            "c",
            "a/c.0.0",
            "a/0.0",
            "a/c/0/x",
            "a/c/4294967296",
            "a/.zarray",
        ] {
            assert_eq!(chunk(key), None, "{key}");
        }
    }

    /// Which chunks a snapshot keeps an index for, by the reference the
    /// session holds for them (here in its change set, uncommitted): a
    /// native object, an inline chunk, a virtual chunk whose reference pins
    /// its object's `ETag`, and one whose reference pins a modification time
    /// more than [`LAST_MODIFIED_MARGIN`] (plus its second) before the index
    /// read are fixed; an unpinned virtual chunk, a last-modified pin within
    /// the margin or in the future, a chunk with no reference, a failed
    /// lookup (a group has no chunks) and a key icechunk does not read as a
    /// chunk are not.
    #[test]
    fn a_snapshot_keeps_only_chunks_that_cannot_change() {
        use icechunk::format::ChunkId;
        use icechunk::format::manifest::{ChunkRef, VirtualChunkLocation};
        use zarrs_storage::AsyncWritableStorageTraits;

        let now = SystemTime::now();
        let this_second = u32::try_from(
            now.duration_since(UNIX_EPOCH)
                .expect("after the epoch")
                .as_secs(),
        )
        .expect("before 2106");
        // As a handle that lives on reads the index again: past the margin.
        let later = now + LAST_MODIFIED_MARGIN + Duration::from_secs(2);
        let tmp = crate::test_support::unique_temp_dir("chunk-is-fixed");
        crate::runtime::handle().block_on(async {
            let storage = icechunk::new_local_filesystem_storage(&tmp)
                .await
                .expect("create local storage");
            let repo = icechunk::Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let store = zarrs_icechunk::AsyncIcechunkStore::new(
                repo.writable_session("main")
                    .await
                    .expect("writable session"),
            );
            for (key, metadata) in [
                ("zarr.json", r#"{"zarr_format": 3, "node_type": "group"}"#),
                (
                    "a/zarr.json",
                    r#"{"zarr_format": 3, "node_type": "array", "shape": [8],
                        "data_type": "uint8",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
                        "chunk_key_encoding": {"name": "default"},
                        "fill_value": 0,
                        "codecs": [{"name": "bytes"}]}"#,
                ),
            ] {
                store
                    .set(&StoreKey::new(key).expect("key"), metadata.into())
                    .await
                    .expect("store metadata");
            }
            let virtual_ref = |checksum| {
                ChunkPayload::Virtual(VirtualChunkRef {
                    location: VirtualChunkLocation::from_url("s3://bucket/object")
                        .expect("location"),
                    offset: 0,
                    length: 1,
                    checksum,
                })
            };
            let payloads = [
                ChunkPayload::Ref(ChunkRef {
                    id: ChunkId::random(),
                    offset: 0,
                    length: 1,
                }),
                ChunkPayload::Inline(vec![1].into()),
                virtual_ref(Some(Checksum::LastModified(SecondsSinceEpoch(1)))),
                virtual_ref(Some(Checksum::ETag(icechunk::storage::ETag("e".into())))),
                virtual_ref(None),
                virtual_ref(Some(Checksum::LastModified(SecondsSinceEpoch(this_second)))),
                virtual_ref(Some(Checksum::LastModified(SecondsSinceEpoch(u32::MAX)))),
            ];
            let session = store.session();
            for (i, payload) in (0_u32..).zip(payloads) {
                session
                    .write()
                    .await
                    .set_chunk_ref(
                        IcechunkPath::new("/a").expect("path"),
                        ChunkIndices(vec![i]),
                        Some(payload),
                    )
                    .await
                    .expect("set the reference");
            }
            let snapshot = Snapshot::new(session);
            // The key, then whether it is fixed now and an hour on.
            for (key, expected) in [
                ("a/c/0", [true, true]),
                ("a/c/1", [true, true]),
                ("a/c/2", [true, true]),
                ("a/c/3", [true, true]),
                ("a/c/4", [false, false]),
                ("a/c/5", [false, true]),
                ("a/c/6", [false, false]),
                ("a/c/7", [false, false]),
                ("a/c/9", [false, false]),
                ("c/0", [false, false]),
                ("a/zarr.json", [false, false]),
            ] {
                let key = StoreKey::new(key).expect("key");
                let fixed = [
                    snapshot.chunk_is_fixed(&key, now).await,
                    snapshot.chunk_is_fixed(&key, later).await,
                ];
                assert_eq!(fixed, expected, "{key}");
            }
        });
    }

    /// Issue #153: the handle of an array whose name starts with `__` reads
    /// through a store rooted at the array, so the chunk keys it asks about
    /// are relative to the array. Its snapshot, rooted there too, looks them
    /// up under the array's own path, and finds the chunk the unrooted
    /// snapshot would miss (the key relative to the array names a chunk of
    /// the root group, which has none).
    #[test]
    fn a_rooted_snapshot_looks_up_chunks_below_its_root() {
        use icechunk::format::ChunkId;
        use icechunk::format::manifest::ChunkRef;
        use zarrs_storage::AsyncWritableStorageTraits;

        let tmp = crate::test_support::unique_temp_dir("rooted-snapshot");
        crate::runtime::handle().block_on(async {
            let storage = icechunk::new_local_filesystem_storage(&tmp)
                .await
                .expect("create local storage");
            let repo = icechunk::Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let store = zarrs_icechunk::AsyncIcechunkStore::new(
                repo.writable_session("main")
                    .await
                    .expect("writable session"),
            );
            let group = r#"{"zarr_format": 3, "node_type": "group"}"#;
            for (key, metadata) in [
                ("zarr.json", group),
                ("c/zarr.json", group),
                (
                    "c/__a/zarr.json",
                    r#"{"zarr_format": 3, "node_type": "array", "shape": [2],
                        "data_type": "uint8",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
                        "chunk_key_encoding": {"name": "default"},
                        "fill_value": 0,
                        "codecs": [{"name": "bytes"}]}"#,
                ),
            ] {
                store
                    .set(&StoreKey::new(key).expect("key"), metadata.into())
                    .await
                    .expect("store metadata");
            }
            let session = store.session();
            session
                .write()
                .await
                .set_chunk_ref(
                    IcechunkPath::new("/c/__a").expect("path"),
                    ChunkIndices(vec![0]),
                    Some(ChunkPayload::Ref(ChunkRef {
                        id: ChunkId::random(),
                        offset: 0,
                        length: 1,
                    })),
                )
                .await
                .expect("set the reference");
            let now = SystemTime::now();
            let fixed = |contents: &StoreContents, key: &str| {
                let StoreContents::Snapshot(snapshot) = contents else {
                    panic!("a snapshot");
                };
                let (snapshot, key) = (snapshot.clone(), StoreKey::new(key).expect("key"));
                async move { snapshot.chunk_is_fixed(&key, now).await }
            };
            let contents = StoreContents::Snapshot(Snapshot::new(session));
            let rooted = contents
                .clone()
                .rooted_at(&StorePrefix::new("c/__a/").expect("prefix"));
            assert!(fixed(&rooted, "c/0").await);
            assert!(!fixed(&rooted, "c/1").await);
            assert!(fixed(&contents, "c/__a/c/0").await);
            assert!(!fixed(&contents, "c/0").await);
            assert!(matches!(
                StoreContents::Mutable.rooted_at(&StorePrefix::new("c/__a/").expect("prefix")),
                StoreContents::Mutable
            ));
        });
    }

    /// A last-modified pin of second `T` is fixed for an index read started
    /// strictly later than `T + 1 s` plus the margin, by any clock given,
    /// up to the last second `u32` holds; not at or before it, nor before
    /// the epoch. An `ETag` pin is fixed whatever the time.
    #[test]
    fn a_last_modified_pin_is_fixed_only_past_the_margin() {
        let pinned = |checksum| {
            ChunkPayload::Virtual(VirtualChunkRef {
                location: icechunk::format::manifest::VirtualChunkLocation::from_url(
                    "s3://bucket/object",
                )
                .expect("location"),
                offset: 0,
                length: 1,
                checksum: Some(checksum),
            })
        };
        let modified = |seconds| pinned(Checksum::LastModified(SecondsSinceEpoch(seconds)));
        let t = 1_000_000_u32;
        let edge = UNIX_EPOCH + Duration::from_secs(u64::from(t) + 1) + LAST_MODIFIED_MARGIN;
        let before_epoch = UNIX_EPOCH - Duration::from_secs(1);
        for (read_from, expected) in [
            (UNIX_EPOCH + Duration::from_secs(u64::from(t)), false),
            (edge - Duration::from_secs(1), false),
            (edge, false),
            (edge + Duration::from_nanos(1), true),
            (edge + Duration::from_hours(24 * 365), true),
        ] {
            assert_eq!(
                payload_is_fixed(&modified(t), read_from),
                expected,
                "{read_from:?}"
            );
        }
        assert!(!payload_is_fixed(&modified(0), before_epoch));
        let last_edge =
            UNIX_EPOCH + Duration::from_secs(u64::from(u32::MAX) + 1) + LAST_MODIFIED_MARGIN;
        assert!(!payload_is_fixed(&modified(u32::MAX), last_edge));
        assert!(payload_is_fixed(
            &modified(u32::MAX),
            last_edge + Duration::from_nanos(1)
        ));
        let e_tag = pinned(Checksum::ETag(icechunk::storage::ETag("e".into())));
        for read_from in [before_epoch, UNIX_EPOCH, edge] {
            assert!(payload_is_fixed(&e_tag, read_from), "{read_from:?}");
        }
    }

    #[test]
    fn build_store_from_spec_rejects_garbage_session_bytes() {
        // The reopen seam must surface bad session bytes as the icechunk-session
        // error variant (→ Python ValueError), not panic on the worker.
        let spec = ReopenSpec::IcechunkSession {
            bytes: b"not a real icechunk session".to_vec(),
        };
        match build_store_from_spec(&spec) {
            Err(RustytreeError::IcechunkSession(_)) => {}
            Err(other) => panic!("expected IcechunkSession error, got {other:?}"),
            Ok(_) => panic!("expected error for garbage session bytes"),
        }
    }

    #[test]
    fn build_store_from_spec_shares_cached_session_for_equal_bytes() {
        // The open and the pickle-revive path both go through this seam, so
        // equal session bytes must yield one live session. The process-wide
        // cache honours `RUSTYTREE_NO_SESSION_CACHE`; this test never sets it
        // (the bypass is covered in `icechunk_store`), but follows it if the
        // environment running the tests does.
        let (_repo, bytes) = crate::test_support::session_bytes_for_new_repo("store-spec");
        let spec = ReopenSpec::IcechunkSession { bytes };
        let session = |spec: &ReopenSpec| match build_store_from_spec(spec) {
            Ok(WalkSource::Icechunk(bundle)) => bundle.session,
            Ok(WalkSource::Vanilla(_)) => panic!("expected an icechunk source"),
            Err(err) => panic!("build_store_from_spec failed: {err:?}"),
        };
        let first = session(&spec);
        let second = session(&spec);
        let cache_enabled = crate::icechunk_store::session_cache_enabled();
        assert_eq!(Arc::ptr_eq(&first, &second), cache_enabled);
    }

    #[test]
    fn vanilla_local_succeeds_for_existing_dir() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(build_vanilla_local(path).is_ok());
    }

    /// Issue #123: a key whose segment `object_store` would percent-encode
    /// reads the file of the same name, and a listing reports it under the
    /// same key. `%C3%A9` is a literal name too, not an encoded `é`.
    #[test]
    fn vanilla_local_reads_and_lists_literal_names() {
        use zarrs_storage::{
            AsyncListableStorageTraits, AsyncReadableStorageTraits, StoreKey, StorePrefix,
        };

        let names = [
            "é", "日本", "a[b", "x#1", "p%q", "%41", "%C3%A9", "k{l}", "a b",
        ];
        let tmp = crate::test_support::unique_temp_dir("literal-names");
        for name in names {
            std::fs::create_dir_all(tmp.join(name)).expect("create dir");
            std::fs::write(tmp.join(name).join("zarr.json"), name).expect("write file");
        }
        let store = build_vanilla_local(&tmp).expect("open store");
        crate::runtime::handle().block_on(async {
            for name in names {
                let key = StoreKey::new(format!("{name}/zarr.json")).expect("key");
                let value = store.get(&key).await.expect("get");
                assert_eq!(value.as_deref(), Some(name.as_bytes()), "{name}");
            }
            let listed = store
                .list_dir(&StorePrefix::root())
                .await
                .expect("list_dir");
            let mut listed: Vec<&str> = listed.prefixes().iter().map(StorePrefix::as_str).collect();
            listed.sort_unstable();
            let mut expected: Vec<String> = names.iter().map(|n| format!("{n}/")).collect();
            expected.sort_unstable();
            assert_eq!(listed, expected);
        });
    }

    /// Issue #123: a key `LocalFileSystem` cannot address (a control
    /// character) reads as missing when no such file exists, and is an error
    /// that quotes the key when one does, never a missing key.
    #[test]
    fn vanilla_local_control_characters_missing_or_refused() {
        use zarrs_storage::{
            AsyncListableStorageTraits, AsyncReadableStorageTraits, StoreKey, StorePrefix,
        };

        let tmp = crate::test_support::unique_temp_dir("control-char");
        std::fs::create_dir_all(tmp.join("a\tb")).expect("create dir");
        std::fs::write(tmp.join("a\tb").join("zarr.json"), "{}").expect("write file");
        let store = build_vanilla_local(&tmp).expect("open store");
        crate::runtime::handle().block_on(async {
            // A NUL byte is never looked up: no file name can hold one.
            for absent in [
                "nope\tx/zarr.json",
                "a\tb/c/0",
                "a\tb/../a\tb/zarr.json",
                "nope\0x/zarr.json",
                "a\tb/\0/zarr.json",
            ] {
                let key = StoreKey::new(absent).expect("key");
                assert_eq!(store.get(&key).await.expect(absent), None, "{absent:?}");
            }
            let key = StoreKey::new("a\tb/zarr.json").expect("key");
            let err = store
                .get(&key)
                .await
                .expect_err("an existing file must be refused");
            let message = err.to_string();
            assert!(message.contains("cannot hold this Zarr key"), "{message}");
            assert!(message.contains("a\tb"), "{message}");
            // A listing under a prefix with a NUL byte is the same error,
            // never a panic.
            let prefix = StorePrefix::new("nope\0x/").expect("prefix");
            let err = store.list_dir(&prefix).await.expect_err("NUL prefix");
            assert!(
                err.to_string().contains("cannot hold this Zarr key"),
                "{err}"
            );
        });
    }

    #[test]
    fn vanilla_local_fails_for_missing_dir() {
        let path = Path::new("/this/path/does/not/exist/rustytree-test");
        match build_vanilla_local(path) {
            Err(RustytreeError::Io(_)) => {}
            Err(other) => panic!("expected Io variant, got {other:?}"),
            Ok(_) => panic!("expected Err for non-existent dir"),
        }
    }

    /// Names whose keys `Path::from` percent-encodes, plus some it does not.
    /// `%41` and `%C3%A9` are literal names, not encoded ones.
    const REMOTE_NAMES: [&str; 12] = [
        "é", "日本", "a[b", "q?", "x#1", "p%q", "t~", "c{d}", "%41", "%C3%A9", "a b", "u+v",
    ];

    /// An in-memory bucket holding `REMOTE_NAMES` as groups of a store under
    /// `prefix`, plus objects outside it that must stay invisible. Like S3,
    /// `InMemory` keys each object by the path's text, so `Path::parse` puts
    /// it under the literal key zarr-python would write.
    fn bucket_with_store(prefix: &str) -> Arc<dyn ObjectStore> {
        use zarrs_object_store::object_store::{ObjectStoreExt, memory::InMemory};

        let bucket = InMemory::new();
        let under = |key: &str| {
            if prefix.is_empty() {
                key.to_string()
            } else {
                format!("{prefix}/{key}")
            }
        };
        let mut objects = vec![(under("zarr.json"), "root".to_string())];
        for name in REMOTE_NAMES {
            objects.push((under(&format!("{name}/zarr.json")), name.to_string()));
        }
        // Siblings of the prefix: `{prefix}x` shares its first characters.
        if !prefix.is_empty() {
            objects.push((format!("{prefix}x/zarr.json"), "sibling".to_string()));
            objects.push(("outside/zarr.json".to_string(), "outside".to_string()));
        }
        crate::runtime::handle().block_on(async {
            for (key, value) in objects {
                let path = ObjPath::parse(&key).expect("literal key");
                bucket
                    .put(&path, PutPayload::from(value.into_bytes()))
                    .await
                    .expect("put");
            }
        });
        Arc::new(bucket)
    }

    /// Issue #135: the store honours its prefix, reads each name's object
    /// under its literal key, lists relative to the store root, and serves
    /// range reads, for a store at the bucket root and under prefixes of
    /// one segment, several segments, and characters `Path::from` encodes.
    #[test]
    fn remote_store_reads_literal_keys_under_prefix() {
        use zarrs_storage::byte_range::ByteRange;
        use zarrs_storage::{
            AsyncListableStorageTraits, AsyncReadableStorageTraits, StoreKey, StorePrefix,
        };

        for raw in ["", "store.zarr", "a/b/store.zarr", "dir é/%41/s[1]#x.zarr"] {
            let prefix = store_prefix("s3://test", raw).expect("prefix");
            let store = remote_store(bucket_with_store(raw), prefix);
            crate::runtime::handle().block_on(async {
                let root = store
                    .get(&StoreKey::new("zarr.json").expect("key"))
                    .await
                    .expect("get root");
                assert_eq!(root.as_deref(), Some(b"root".as_slice()), "{raw:?}");
                for name in REMOTE_NAMES {
                    let key = StoreKey::new(format!("{name}/zarr.json")).expect("key");
                    let value = store.get(&key).await.expect("get");
                    assert_eq!(value.as_deref(), Some(name.as_bytes()), "{raw:?} {name}");
                    let tail = store
                        .get_partial(&key, ByteRange::new(1..))
                        .await
                        .expect("range read");
                    assert_eq!(
                        tail.as_deref(),
                        Some(&name.as_bytes()[1..]),
                        "{raw:?} {name}"
                    );
                }
                let listed = store
                    .list_dir(&StorePrefix::root())
                    .await
                    .expect("list_dir");
                let mut groups: Vec<&str> =
                    listed.prefixes().iter().map(StorePrefix::as_str).collect();
                groups.sort_unstable();
                let mut expected: Vec<String> =
                    REMOTE_NAMES.iter().map(|n| format!("{n}/")).collect();
                expected.sort_unstable();
                assert_eq!(groups, expected, "{raw:?}");
                let keys: Vec<&str> = listed.keys().iter().map(StoreKey::as_str).collect();
                assert_eq!(keys, ["zarr.json"], "{raw:?}");
                let all = store.list().await.expect("list");
                assert_eq!(all.len(), REMOTE_NAMES.len() + 1, "{raw:?}: {all:?}");
            });
        }
    }

    /// The defect `remote_store` fixes, shown on the same bucket: the store
    /// `build_vanilla_s3` used to return asks for the encoded key, so `日本`
    /// is missing and `é` reads the object of the literal name `%C3%A9`.
    #[test]
    fn unwrapped_remote_store_reads_encoded_keys() {
        use zarrs_storage::{AsyncReadableStorageTraits, StoreKey};

        let store = AsyncObjectStore::new(bucket_with_store(""));
        crate::runtime::handle().block_on(async {
            for (name, read) in [("日本", None), ("é", Some("%C3%A9")), ("a b", Some("a b"))] {
                let key = StoreKey::new(format!("{name}/zarr.json")).expect("key");
                let value = store.get(&key).await.expect("get");
                assert_eq!(value.as_deref(), read.map(str::as_bytes), "{name}");
            }
        });
    }

    /// A key `object_store` cannot represent is an error naming the key, not
    /// a missing object.
    #[test]
    fn remote_store_refuses_control_characters() {
        use zarrs_storage::{AsyncReadableStorageTraits, StoreKey};

        let store = remote_store(bucket_with_store(""), None);
        let key = StoreKey::new("a\tb/zarr.json").expect("key");
        let err = crate::runtime::handle()
            .block_on(store.get(&key))
            .expect_err("control character must be refused");
        let message = err.to_string();
        assert!(message.contains("cannot hold this Zarr key"), "{message}");
        assert!(message.contains("a\tb"), "{message}");
    }

    #[test]
    fn store_prefix_refuses_what_a_path_cannot_hold() {
        assert!(store_prefix("s3://b", "").expect("empty").is_none());
        for bad in ["a//b", "a/./b", "a/../b", "a\tb"] {
            match store_prefix("s3://b/x", bad) {
                Err(RustytreeError::InvalidInput(message)) => {
                    assert!(message.contains("s3://b/x"), "{message}");
                }
                Err(other) => panic!("{bad:?}: expected InvalidInput, got {other:?}"),
                Ok(_) => panic!("{bad:?}: expected an error"),
            }
        }
    }

    #[test]
    fn s3_not_found_names_the_metadata_key() {
        let not_found =
            |path: &str| RustytreeError::NotFound(crate::walk::group_not_found_message(path));
        let message = |err: RustytreeError| err.to_string();
        assert_eq!(
            message(name_s3_not_found(not_found("/"), "b", "a/s.zarr", "/")),
            format!(
                "not found: group / not found in store s3://b/a/s.zarr: \
                 no object s3://b/a/s.zarr/zarr.json. {ICECHUNK_URL_HINT}"
            )
        );
        assert_eq!(
            message(name_s3_not_found(not_found("/g/é"), "b", "", "/g/é")),
            format!(
                "not found: group /g/é not found in store s3://b: \
                 no object s3://b/g/é/zarr.json. {ICECHUNK_URL_HINT}"
            )
        );
        // A descendant that went missing during the walk: the store, no key.
        assert_eq!(
            message(name_s3_not_found(not_found("/g/h"), "b", "p", "/")),
            "not found: group /g/h not found in store s3://b/p"
        );
        let other = name_s3_not_found(RustytreeError::Other("boom".into()), "b", "p", "/");
        assert!(matches!(other, RustytreeError::Other(m) if m == "boom"));
    }

    /// `RangedReads` reads each kind of byte range, alone, as the bytes
    /// `zarrs_object_store` returns for it, and a missing value as `None`;
    /// several ranges at once go through `zarrs_object_store`.
    #[test]
    fn ranged_reads_match_zarrs_object_store() {
        use object_store::ObjectStoreExt;
        use object_store::memory::InMemory;

        crate::runtime::handle().block_on(async {
            let memory = Arc::new(InMemory::new());
            let value: Vec<u8> = (0..=255).collect();
            memory
                .put(&ObjPath::from("a/c/0"), value.clone().into())
                .await
                .expect("put");
            let ranged = RangedReads::new(Arc::clone(&memory));
            let reference = AsyncObjectStore::new(memory);
            let key = StoreKey::new("a/c/0").expect("valid key");
            let missing = StoreKey::new("a/c/1").expect("valid key");
            for range in [
                ByteRange::FromStart(0, Some(10)),
                ByteRange::FromStart(100, Some(56)),
                ByteRange::FromStart(250, None),
                ByteRange::Suffix(12),
            ] {
                let got = ranged.get_partial(&key, range).await.expect("read");
                let want = reference.get_partial(&key, range).await.expect("read");
                assert_eq!(got, want, "{range:?}");
                assert_eq!(
                    got.expect("present").as_ref(),
                    &value[range.to_range_usize(256)],
                    "{range:?}"
                );
                assert_eq!(
                    ranged.get_partial(&missing, range).await.expect("read"),
                    None,
                    "{range:?}"
                );
            }
            // Past the end, and empty: as `zarrs_object_store` answers them.
            for range in [
                ByteRange::FromStart(250, Some(10)),
                ByteRange::FromStart(256, Some(1)),
                ByteRange::FromStart(10, Some(0)),
                ByteRange::FromStart(256, None),
            ] {
                let got = ranged.get_partial(&key, range).await;
                let want = reference.get_partial(&key, range).await;
                match (&got, &want) {
                    (Ok(got), Ok(want)) => assert_eq!(got, want, "{range:?}"),
                    (Err(_), Err(_)) => {}
                    _ => panic!("{range:?}: {got:?} where zarrs_object_store gives {want:?}"),
                }
            }
            // Where `zarrs_object_store` overflows (a panic in a debug build).
            assert!(
                ranged
                    .get_partial(&key, ByteRange::FromStart(u64::MAX, Some(2)))
                    .await
                    .is_err()
            );
            let both = [ByteRange::FromStart(1, Some(2)), ByteRange::Suffix(3)];
            let mut many = ranged
                .get_partial_many(&key, Box::new(both.into_iter()))
                .await
                .expect("read")
                .expect("present");
            for range in both {
                let bytes = many.next().await.expect("one per range").expect("read");
                assert_eq!(bytes.as_ref(), &value[range.to_range_usize(256)]);
            }
            // A whole value, and a missing one, as `zarrs_object_store` reads them.
            for key in [&key, &missing] {
                let got = ranged.get(key).await.expect("read");
                assert_eq!(got, reference.get(key).await.expect("read"), "{key}");
            }
        });
    }

    impl Refusals for Arc<object_store::memory::InMemory> {}

    /// A read an `object_store` store refuses for want of permission or
    /// credentials is told by its kind (`node_location::access_denied`),
    /// with the text `zarrs_object_store` gives it; any other error is
    /// `Other`, as there. A refusal is HTTP 403 or 401, and on the local
    /// store a generic `LocalFileSystem` error with a `PermissionDenied`
    /// cause from any step, the open or the read of a file that opened,
    /// directly or below the step's own error (as `LocalFileSystem`'s
    /// `UnableToOpenFile` and `UnableToReadBytes` hold it). A generic error
    /// is a refusal only of the local store: a remote store's could carry an
    /// operating-system refusal from elsewhere.
    #[test]
    fn access_denied_is_object_store_permission_errors() {
        use crate::node_location::access_denied;
        use std::io::{Error as IoError, ErrorKind};

        fn generic(store: &'static str, kind: ErrorKind) -> object_store::Error {
            object_store::Error::Generic {
                store,
                source: Box::new(IoError::new(kind, "the cause")),
            }
        }
        /// A step of `LocalFileSystem` that failed with `cause`, shaped as
        /// its own error is: the step's text, the cause as its source.
        #[derive(Debug)]
        struct Step(&'static str, IoError);
        impl std::fmt::Display for Step {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{} /x/zarr.json: {}", self.0, self.1)
            }
        }
        impl std::error::Error for Step {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.1)
            }
        }
        fn local(step: &'static str, cause: &'static str) -> object_store::Error {
            object_store::Error::Generic {
                store: "LocalFileSystem",
                source: Box::new(Step(step, IoError::new(ErrorKind::PermissionDenied, cause))),
            }
        }
        /// An error, and whether the remote and the local store refuse it.
        type Case = (fn() -> object_store::Error, bool, bool);
        let errors: [Case; 9] = [
            (
                || object_store::Error::PermissionDenied {
                    path: "zarr.json".into(),
                    source: "HTTP 403".into(),
                },
                true,
                true,
            ),
            (
                || object_store::Error::Unauthenticated {
                    path: "zarr.json".into(),
                    source: "HTTP 401".into(),
                },
                true,
                true,
            ),
            (
                || generic("LocalFileSystem", ErrorKind::PermissionDenied),
                false,
                true,
            ),
            (|| generic("S3", ErrorKind::PermissionDenied), false, true),
            // The open refused (`EACCES`), and the read of a file that
            // opened refused (`EPERM`): both refusals of the local store.
            (
                || local("Unable to open file", "Permission denied (os error 13)"),
                false,
                true,
            ),
            (
                || {
                    local(
                        "Unable to read data from file",
                        "Operation not permitted (os error 1)",
                    )
                },
                false,
                true,
            ),
            (
                || generic("LocalFileSystem", ErrorKind::Other),
                false,
                false,
            ),
            (
                || object_store::Error::Generic {
                    store: "S3",
                    source: "Error after 10 retries: HTTP 503".into(),
                },
                false,
                false,
            ),
            (
                || object_store::Error::NotModified {
                    path: "zarr.json".into(),
                    source: "HTTP 304".into(),
                },
                false,
                false,
            ),
        ];
        for (error, remote, local) in errors {
            let text = error().to_string();
            for (got, refused) in [
                (storage_error::<LiteralKeys>(error()), remote),
                (storage_error::<LiteralNames>(error()), local),
            ] {
                assert_eq!(access_denied(&got), refused, "{text}");
                assert_eq!(got.to_string(), text);
            }
        }
    }

    /// A local file the process may not open reads as a refusal
    /// (`node_location::access_denied`) with the text `zarrs_object_store`
    /// gives it, through the store `build_vanilla_local` makes. Skipped
    /// where the process can open it anyway (as root). The directory, file
    /// included, is removed when `tmp` is dropped: removing a file needs
    /// write permission on its directory, not on the file.
    #[cfg(unix)]
    #[test]
    fn a_local_file_the_process_may_not_open_is_refused() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = crate::test_support::unique_temp_dir("refused-file");
        std::fs::create_dir_all(&tmp).expect("create dir");
        let file = tmp.join("zarr.json");
        std::fs::write(&file, "{}").expect("write file");
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).expect("chmod");
        if std::fs::File::open(&file).is_ok() {
            return;
        }
        let store = build_vanilla_local(&tmp).expect("open store");
        let reference = AsyncObjectStore::new(LiteralNames {
            fs: LocalFileSystem::new_with_prefix(&*tmp).expect("local"),
            root: tmp.to_path_buf(),
        });
        let key = StoreKey::new("zarr.json").expect("key");
        crate::runtime::handle().block_on(async {
            let err = store.get(&key).await.expect_err("refused");
            assert!(crate::node_location::access_denied(&err), "{err}");
            let want = reference.get(&key).await.expect_err("refused");
            assert_eq!(err.to_string(), want.to_string());
            assert!(!crate::node_location::access_denied(&want));
        });
    }
}
