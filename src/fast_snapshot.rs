//! PROTOTYPE (cold open under 400 ms): fetch a session's snapshot file with
//! parallel range requests through the session's own storage, and hand the
//! walk the snapshot's nodes as soon as the part of the file that holds them
//! has arrived.
//!
//! icechunk's `AssetManager::fetch_snapshot` downloads `snapshots/<id>` with one
//! whole-object `get_object(path, None)`. [`FastSnapshotStorage`] wraps the
//! session's storage and answers that one call with ranged reads through the
//! wrapped storage, then hands the concatenated bytes back to icechunk, which
//! decodes and caches the snapshot exactly as before. Every other call passes
//! straight through.
//!
//! # Snapshot file layout (icechunk-format 2.4.1)
//!
//! A 39-byte header (`format_constants`: 12 magic bytes, 24 bytes of
//! implementation name, spec version, file type, compression) followed by one
//! zstd frame whose content is a flatbuffer of root type `Snapshot`
//! (`flatbuffers/snapshot.fbs`). `Snapshot::from_iter` builds it with a
//! `FlatBufferBuilder`, which writes back to front: it creates
//! `manifest_files(_v2)`, then the metadata items, then the message, then every
//! node in path order, then the `nodes` vector and the root table. So in the
//! final buffer the root table and the `nodes` vector come first, then the
//! nodes (the last node in path order first), then the message, the metadata
//! and the manifest-file table at the end. On KLOT the node part ends at
//! decoded byte 5,548,010 of 7,959,120, which zstd reaches after 1,294,375 of
//! the 2,727,351 compressed bytes (`benchmarks/study_cold_400ms/round2/layout.py`).
//!
//! # What is read from a prefix, and why it is the same as the full file
//!
//! zstd decodes a frame front to back, so the bytes decoded from a prefix of
//! the compressed file are a prefix of the decoded buffer. [`nodes_verified`]
//! runs the flatbuffers verifier, with icechunk's own limits, over the root
//! table's `nodes` field only (every node, its union and all their vectors and
//! strings; the vtables they use included) with the decoded prefix as the whole
//! buffer: any offset that points past the prefix fails the check. If it
//! passes, every byte a node accessor can reach lies in the prefix, and those
//! bytes are the full buffer's bytes at the same offsets, so the nodes are the
//! ones the full snapshot gives. They are converted with icechunk's own
//! `NodeSnapshot::try_from`, and listed with the same iteration as
//! `Snapshot::iter_arc` (see [`Prefix::nodes_under`]). Anything unexpected
//! (header, compression, file type, a verifier error once all bytes are in)
//! publishes `Unavailable` and the walk takes `Session::list_nodes`, which waits
//! for the full snapshot as before. `RT_PROTO=verify` checks the prefix bytes
//! and nodes against the full decode on every open.
//!
//! # Session-bytes rewrite
//!
//! The wrapper is put into the session by rewriting the session bytes
//! ([`wrap_session_bytes`]): the asset manager's storage entry is replaced by
//! a `RustytreeFastSnapshotStorage` entry holding the original one and a token
//! under which the deserialized wrapper registers its shared state, so the
//! walk can find it. That reads icechunk 2.4.1's private serialized layout of
//! `Session` (field 3 is the asset manager) and `AssetManager` (field 0 is its
//! storage); the crate is pinned exactly. Any surprise in the layout returns
//! `None` and the caller uses the original bytes.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::future::Future;
use std::io::Write as _;
use std::ops::Range;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use chrono::{DateTime, Utc};
use flatbuffers::{ForwardsUOffset, Vector, Verifiable, Verifier, VerifierOptions};
use futures::stream::BoxStream;
use futures::{Stream, StreamExt as _};
use icechunk::format::flatbuffers::generated;
use icechunk::format::format_constants::{
    CompressionAlgorithmBin, FileTypeBin, ICECHUNK_FILE_HEADER_LEN, SpecVersionBin,
    parse_file_header,
};
use icechunk::format::snapshot::NodeSnapshot;
use icechunk::format::{IcechunkFormatError, Path as IcePath, lookup_index_by_key};
use icechunk::storage::{
    DeleteObjectsResult, GetModifiedResult, ListInfo, RepositoryCreation, Settings, Storage,
    StorageContext, StorageError, StorageInfo, StorageResult, VersionInfo, VersionedUpdateResult,
};
use icechunk_storage::{AttributionLabels, RequestAttribution};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncBufRead;
use tokio::sync::watch;

/// Name of the typetag entry for the wrapper in rewritten session bytes.
const TAG: &str = "RustytreeFastSnapshotStorage";

// ---------------------------------------------------------------------------
// Switches and debug output
// ---------------------------------------------------------------------------

/// The comma-separated `RT_PROTO` switches, read once.
fn flags() -> &'static HashSet<String> {
    static FLAGS: OnceLock<HashSet<String>> = OnceLock::new();
    FLAGS.get_or_init(|| {
        std::env::var("RT_PROTO")
            .unwrap_or_default()
            .split(',')
            .filter(|f| !f.is_empty())
            .map(str::to_string)
            .collect()
    })
}

/// Whether the `RT_PROTO` switch `name` is on.
pub(crate) fn flag(name: &str) -> bool {
    flags().contains(name)
}

/// Whether the prototype's parallel snapshot fetch is switched on (`fetch`).
pub(crate) fn enabled() -> bool {
    flag("fetch")
}

/// Whether the walk may take its nodes from a prefix of the snapshot (`prefix`).
pub(crate) fn prefix_enabled() -> bool {
    enabled() && flag("prefix")
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

fn debug_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RT_FETCH_DEBUG").is_some())
}

/// The instant `start_open_datatree` was called (debug times are relative to it).
static OPEN_T0: Mutex<Option<Instant>> = Mutex::new(None);

/// Record the start of an open, for the debug and timing lines.
pub(crate) fn mark_open_start() {
    *OPEN_T0.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
}

/// Seconds since [`mark_open_start`] (0 if never marked).
pub(crate) fn since_open() -> f64 {
    OPEN_T0
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .map_or(0.0, |t| t.elapsed().as_secs_f64())
}

/// A debug line on stderr (`RT_FETCH_DEBUG`); a failed write is dropped.
pub(crate) fn debug_line(line: impl FnOnce() -> String) {
    if debug_enabled() {
        let _ = writeln!(
            std::io::stderr().lock(),
            "[fetch {:.4}] {}",
            since_open(),
            line()
        );
    }
}

/// A prototype-only timing span, printed in the `RUSTYTREE_TIMING` format but
/// only when `RT_PROTO_TIMING` is set, so the spans `RUSTYTREE_TIMING` prints
/// stay `main`'s.
pub(crate) fn proto_timing(label: &str, start: Instant) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("RT_PROTO_TIMING").is_some()) {
        let _ = writeln!(
            std::io::stderr().lock(),
            "[rustytree timing] {label}: {:.3}s",
            start.elapsed().as_secs_f64()
        );
    }
}

/// PROTOTYPE (`RT_PROTO=tlswarm`): initialize aws-lc's random number generator
/// on a background thread. Its first use in a process seeds a process-wide
/// Jitter Entropy source, about 36 ms of CPU (measured on the laptop with
/// strace and the `hyper_util` trace). Without this, that happens inside the
/// first TLS handshake of the snapshot fetch, on the task that also drives the
/// other connections, so every connection's TLS starts 36 ms late.
pub(crate) fn warm_tls_in_background() {
    static STARTED: OnceLock<()> = OnceLock::new();
    if !flag("tlswarm") {
        return;
    }
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("rustytree-tlswarm".into())
            .spawn(|| {
                let start = Instant::now();
                let mut buf = [0_u8; 32];
                let _ = aws_lc_rs::rand::fill(&mut buf);
                let rng = aws_lc_rs::rand::SystemRandom::new();
                let _ = aws_lc_rs::agreement::EphemeralPrivateKey::generate(
                    &aws_lc_rs::agreement::X25519,
                    &rng,
                );
                proto_timing("tls warm-up (background)", start);
            });
    });
}

// ---------------------------------------------------------------------------
// Shared state between the wrapper (inside the session) and the walk
// ---------------------------------------------------------------------------

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Deserialized wrappers by token, until the bundle builder claims theirs.
static REGISTRY: LazyLock<Mutex<HashMap<u64, Weak<Shared>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The shared state of one deserialized wrapper, claimed by token.
pub(crate) fn claim(token: u64) -> Option<Arc<Shared>> {
    REGISTRY
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&token)
        .and_then(|w| w.upgrade())
}

/// What a wrapper shares with the walk: its downloads in flight.
pub(crate) struct Shared {
    downloads: Mutex<HashMap<String, Arc<Download>>>,
}

impl Shared {
    /// The download of `path`, created if none is in flight.
    pub(crate) fn download_for(&self, path: &str) -> Arc<Download> {
        let mut map = self
            .downloads
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(map.entry(path.to_string()).or_insert_with(|| {
            Arc::new(Download {
                state: watch::channel(PrefixState::Pending).0,
            })
        }))
    }

    pub(crate) fn forget(&self, path: &str, dl: &Arc<Download>) {
        let mut map = self
            .downloads
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if map.get(path).is_some_and(|d| Arc::ptr_eq(d, dl)) {
            map.remove(path);
        }
    }
}

/// Where the node part of one snapshot download stands.
#[derive(Clone)]
pub(crate) enum PrefixState {
    Pending,
    Ready(Arc<Prefix>),
    Unavailable,
}

/// One snapshot download, as the walk sees it.
pub(crate) struct Download {
    state: watch::Sender<PrefixState>,
}

impl Download {
    /// The node part once it is in, or `None` when the download cannot give
    /// it (the caller then lists the nodes through the session).
    pub(crate) async fn prefix(&self) -> Option<Arc<Prefix>> {
        let mut rx = self.state.subscribe();
        let state = rx
            .wait_for(|s| !matches!(s, PrefixState::Pending))
            .await
            .ok()?
            .clone();
        match state {
            PrefixState::Ready(p) => Some(p),
            _ => None,
        }
    }

    fn publish(&self, state: PrefixState) {
        self.state.send_if_modified(|s| {
            if matches!(s, PrefixState::Pending) {
                *s = state;
                true
            } else {
                false
            }
        });
    }

    fn is_pending(&self) -> bool {
        matches!(*self.state.borrow(), PrefixState::Pending)
    }
}

// ---------------------------------------------------------------------------
// The node part of a snapshot, from a prefix of its decoded buffer
// ---------------------------------------------------------------------------

/// icechunk 2.4.1's verifier limits for snapshot buffers (`ROOT_OPTIONS` in
/// `icechunk-format/src/snapshot.rs`, private there).
static VERIFIER_OPTIONS: LazyLock<VerifierOptions> = LazyLock::new(|| VerifierOptions {
    max_depth: 64,
    max_tables: 50_000_000,
    max_apparent_size: icechunk::format::serializers::MAX_APPARENT_SIZE_INFLATION
        .saturating_mul(flatbuffers::FLATBUFFERS_MAX_BUFFER_SIZE),
    ignore_missing_null_terminator: true,
});

/// The root `Snapshot` table, verified for its `nodes` field only.
struct NodesOnly;

impl Verifiable for NodesOnly {
    fn run_verifier(
        v: &mut Verifier<'_, '_>,
        pos: usize,
    ) -> Result<(), flatbuffers::InvalidFlatbuffer> {
        v.visit_table(pos)?
            .visit_field::<ForwardsUOffset<Vector<'_, ForwardsUOffset<generated::NodeSnapshot<'_>>>>>(
                "nodes",
                generated::Snapshot::VT_NODES,
                true,
            )?
            .finish();
        Ok(())
    }
}

/// Whether every node of the snapshot is readable from `decoded` alone.
fn nodes_verified(decoded: &[u8]) -> Result<(), flatbuffers::InvalidFlatbuffer> {
    let mut v = Verifier::new(&VERIFIER_OPTIONS, decoded);
    <ForwardsUOffset<NodesOnly>>::run_verifier(&mut v, 0)
}

/// A verified prefix of a decoded snapshot buffer that holds every node.
pub(crate) struct Prefix {
    decoded: Vec<u8>,
}

impl Prefix {
    pub(crate) fn len(&self) -> usize {
        self.decoded.len()
    }

    #[expect(
        unsafe_code,
        reason = "the nodes field was verified on this very buffer"
    )]
    fn nodes(&self) -> Vector<'_, ForwardsUOffset<generated::NodeSnapshot<'_>>> {
        // SAFETY: `StreamDecoder::try_prefix` ran the flatbuffers verifier over the root
        // offset, the root table and its `nodes` field (every node and all it
        // points to) with `self.decoded` as the whole buffer. Only those are
        // read here and by the accessors `nodes_under` calls.
        unsafe { flatbuffers::root_unchecked::<generated::Snapshot<'_>>(&self.decoded) }.nodes()
    }

    /// The nodes `Snapshot::iter_arc(parent)` yields on the full snapshot:
    /// the same start (the index of `parent`, or 0) and the same loop as
    /// icechunk's `NodeIterator::next`, the same conversion.
    pub(crate) fn nodes_under(
        &self,
        parent: &IcePath,
    ) -> Result<Vec<NodeSnapshot>, IcechunkFormatError> {
        let nodes = self.nodes();
        let parent = parent.to_string();
        let mut next =
            lookup_index_by_key(nodes, parent.as_str(), |node, path| node.path().cmp(path))
                .unwrap_or_default();
        let prefix = if parent == "/" { "" } else { parent.as_str() };
        // Which nodes (path comparisons only), then their conversion.
        let mut picked = Vec::new();
        while next < nodes.len() {
            let node_path = nodes.get(next).path();
            if let Some(after) = node_path.strip_prefix(prefix)
                && (after.is_empty() || after.starts_with('/'))
            {
                picked.push(next);
                next += 1;
            } else if node_path > prefix && !node_path.starts_with(prefix) {
                break;
            } else {
                next += 1;
            }
        }
        // `NodeSnapshot::try_from` allocates every manifest reference (66k
        // on KLOT): with `RT_PAR_NODES` the conversion is split over threads.
        let threads = std::env::var("RT_PAR_NODES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        if threads == 1 || picked.len() < 256 {
            return picked
                .iter()
                .map(|&i| NodeSnapshot::try_from(nodes.get(i)))
                .collect();
        }
        let chunk = picked.len().div_ceil(threads);
        let parts: Vec<Result<Vec<NodeSnapshot>, IcechunkFormatError>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = picked
                    .chunks(chunk)
                    .map(|idx| {
                        scope.spawn(move || {
                            idx.iter()
                                .map(|&i| NodeSnapshot::try_from(nodes.get(i)))
                                .collect::<Result<Vec<_>, _>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect()
            });
        let mut out = Vec::with_capacity(picked.len());
        for part in parts {
            out.extend(part?);
        }
        Ok(out)
    }
}

/// Decodes a snapshot file front to back as its bytes arrive.
pub(crate) struct StreamDecoder {
    header: Vec<u8>,
    zstd: Option<zstd::stream::write::Decoder<'static, Vec<u8>>>,
    /// The decoded size the frame declares (`None` until seen, or if absent).
    content_size: Option<u64>,
    failed: bool,
}

impl StreamDecoder {
    pub(crate) fn new() -> Self {
        Self {
            header: Vec::with_capacity(ICECHUNK_FILE_HEADER_LEN),
            zstd: None,
            content_size: None,
            failed: false,
        }
    }

    /// Feed the next compressed bytes. Returns `false` once the input is not
    /// a zstd snapshot file this code reads (the decoder then stays failed).
    pub(crate) fn feed(&mut self, mut bytes: &[u8]) -> bool {
        if self.failed {
            return false;
        }
        if self.zstd.is_none() {
            let need = ICECHUNK_FILE_HEADER_LEN - self.header.len();
            let take = need.min(bytes.len());
            self.header.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.header.len() < ICECHUNK_FILE_HEADER_LEN {
                return true;
            }
            let ok = parse_file_header(&self.header).is_ok_and(|h| {
                h.file_type == FileTypeBin::Snapshot
                    && h.compression == CompressionAlgorithmBin::Zstd
                    && matches!(h.spec_version, SpecVersionBin::V1 | SpecVersionBin::V2)
            });
            if !ok {
                self.failed = true;
                return false;
            }
            self.content_size = zstd::zstd_safe::get_frame_content_size(bytes)
                .ok()
                .flatten();
            // A declared size above 1 GiB is not trusted for the allocation.
            let capacity = self
                .content_size
                .filter(|s| *s <= 1 << 30)
                .and_then(|s| usize::try_from(s).ok())
                .unwrap_or(0);
            let Ok(d) = zstd::stream::write::Decoder::new(Vec::with_capacity(capacity)) else {
                self.failed = true;
                return false;
            };
            self.zstd = Some(d);
        }
        let Some(d) = self.zstd.as_mut() else {
            return false;
        };
        if d.write_all(bytes).and_then(|()| d.flush()).is_err() {
            self.failed = true;
            return false;
        }
        true
    }

    pub(crate) fn decoded(&self) -> &[u8] {
        self.zstd.as_ref().map_or(&[], |d| d.get_ref().as_slice())
    }

    pub(crate) fn content_size(&self) -> Option<u64> {
        self.content_size
    }

    /// The decoded bytes so far as a [`Prefix`], if they hold every node.
    /// Consumes the decoder on success.
    pub(crate) fn try_prefix(&mut self) -> Option<Prefix> {
        if self.failed {
            return None;
        }
        nodes_verified(self.decoded()).ok()?;
        let decoded = self.zstd.take()?.into_inner();
        Some(Prefix { decoded })
    }
}

// ---------------------------------------------------------------------------
// The storage wrapper
// ---------------------------------------------------------------------------

/// Serialized form of [`FastSnapshotStorage`].
#[derive(Serialize, Deserialize)]
struct RawFast {
    inner: Arc<dyn Storage + Send + Sync>,
    token: u64,
}

/// Storage that serves `snapshots/<id>` whole-object reads with parallel
/// range requests through `inner`, and passes every other call through.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "RawFast", into = "RawFast")]
pub(crate) struct FastSnapshotStorage {
    inner: Arc<dyn Storage + Send + Sync>,
    token: u64,
    shared: Arc<Shared>,
}

impl fmt::Debug for Shared {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Shared")
    }
}

impl From<RawFast> for FastSnapshotStorage {
    fn from(raw: RawFast) -> Self {
        let shared = Arc::new(Shared {
            downloads: Mutex::new(HashMap::new()),
        });
        REGISTRY
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(raw.token, Arc::downgrade(&shared));
        Self {
            inner: raw.inner,
            token: raw.token,
            shared,
        }
    }
}

impl From<FastSnapshotStorage> for RawFast {
    fn from(f: FastSnapshotStorage) -> Self {
        Self {
            inner: f.inner,
            token: f.token,
        }
    }
}

impl fmt::Display for FastSnapshotStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

impl icechunk_storage::sealed::Sealed for FastSnapshotStorage {}

/// An owned copy of the asset manager's request context, so each ranged
/// read can run as its own task (its TLS handshake then runs on any worker
/// instead of all of them on one task).
struct OwnedCtx {
    settings: Settings,
    labels: AttributionLabels,
}

impl OwnedCtx {
    fn ctx(&self) -> StorageContext<'_> {
        StorageContext::new(
            &self.settings,
            RequestAttribution::without_node(&self.labels),
        )
    }
}

/// Read a range to the end (no hedging).
async fn read_range(
    inner: &(dyn Storage + Send + Sync),
    ctx: &StorageContext<'_>,
    path: &str,
    range: Range<u64>,
) -> StorageResult<(Vec<u8>, VersionInfo)> {
    let (mut stream, version) = inner.get_object_range(ctx, path, Some(&range)).await?;
    let mut out = Vec::new();
    while let Some(chunk) = stream.next().await {
        out.extend_from_slice(&chunk?);
    }
    Ok((out, version))
}

/// Progress shared by the parts of one wave, for the hedging decision.
struct Wave {
    parts: usize,
    done: AtomicUsize,
    /// When half of the parts had finished.
    half_done: OnceLock<Instant>,
    hedge_after: Duration,
}

impl Wave {
    fn finished_one(&self) {
        let done = self.done.fetch_add(1, Ordering::SeqCst) + 1;
        if done * 2 >= self.parts {
            let _ = self.half_done.set(Instant::now());
        }
    }

    fn should_hedge(&self) -> bool {
        self.half_done
            .get()
            .is_some_and(|t| t.elapsed() >= self.hedge_after)
    }
}

type PartResult = StorageResult<(Vec<u8>, VersionInfo)>;

/// Read one ranged part to the end. Once half of the wave's parts are done and
/// `hedge_after` has passed, a part still running gets a second request for
/// the bytes it has not received yet (served from an idle, already-open
/// connection of the pool); the first of the two to finish is used.
async fn read_part(
    inner: Arc<dyn Storage + Send + Sync>,
    owned: Arc<OwnedCtx>,
    path: Arc<str>,
    range: Range<u64>,
    wave: Arc<Wave>,
    label: &'static str,
) -> PartResult {
    let ctx = owned.ctx();
    let inner = inner.as_ref();
    let path: &str = &path;
    let started = since_open();
    let buf = Mutex::new(Vec::<u8>::new());
    let lock = || buf.lock().unwrap_or_else(PoisonError::into_inner);
    let head = Mutex::new(None::<f64>);
    let primary = async {
        let (mut stream, version) = inner.get_object_range(&ctx, path, Some(&range)).await?;
        *head.lock().unwrap_or_else(PoisonError::into_inner) = Some(since_open());
        while let Some(chunk) = stream.next().await {
            lock().extend_from_slice(&chunk?);
        }
        Ok::<_, StorageError>(version)
    };
    tokio::pin!(primary);
    let mut hedge: Option<Pin<Box<dyn Future<Output = PartResult> + Send + '_>>> = None;
    let mut hedge_from = 0_usize;
    let mut hedge_failed = false;
    let result = loop {
        tokio::select! {
            r = &mut primary => match r {
                Ok(version) => break Ok((std::mem::take(&mut *lock()), version, false)),
                Err(err) => match hedge.take() {
                    Some(h) => match h.await {
                        Ok((rest, version)) => {
                            let mut b = std::mem::take(&mut *lock());
                            b.truncate(hedge_from);
                            b.extend_from_slice(&rest);
                            break Ok((b, version, true));
                        }
                        Err(_) => break Err(err),
                    },
                    None => break Err(err),
                },
            },
            r = async { match hedge.as_mut() { Some(h) => h.await, None => std::future::pending().await } }, if hedge.is_some() => {
                if let Ok((rest, version)) = r {
                    let mut b = std::mem::take(&mut *lock());
                    b.truncate(hedge_from);
                    b.extend_from_slice(&rest);
                    break Ok((b, version, true));
                }
                hedge = None;
                hedge_failed = true;
            },
            () = tokio::time::sleep(Duration::from_millis(5)), if hedge.is_none() && !hedge_failed => {
                if wave.should_hedge() {
                    hedge_from = lock().len();
                    let rest = range.start + hedge_from as u64..range.end;
                    hedge = Some(Box::pin(read_range(inner, &ctx, path, rest)));
                }
            },
        }
    };
    // Only parts that returned data count: past-the-end parts fail at once.
    if result.is_ok() {
        wave.finished_one();
    }
    debug_line(|| {
        let h = *head.lock().unwrap_or_else(PoisonError::into_inner);
        match &result {
            Ok((b, _, hedged)) => format!(
                "{label} part start {} len {} sent {started:.4} headers {} done {:.4}{}",
                range.start,
                b.len(),
                h.map_or_else(|| "-".into(), |h| format!("{h:.4}")),
                since_open(),
                if *hedged {
                    format!(" (hedge won, from {hedge_from})")
                } else {
                    String::new()
                }
            ),
            Err(_) => format!(
                "{label} part start {} error at {:.4}",
                range.start,
                since_open()
            ),
        }
    });
    result.map(|(b, v, _)| (b, v))
}

/// Whether `err` is the answer to a range that starts at or past the end.
fn is_past_end(err: &StorageError) -> bool {
    let msg = format!("{err:?}");
    msg.contains("InvalidRange") || msg.contains("416")
}

/// Spawn one wave of parts on the current runtime.
fn spawn_wave(
    inner: &Arc<dyn Storage + Send + Sync>,
    owned: &Arc<OwnedCtx>,
    path: &Arc<str>,
    ranges: &[Range<u64>],
    label: &'static str,
) -> Vec<tokio::task::JoinHandle<PartResult>> {
    let wave = Arc::new(Wave {
        parts: ranges.len(),
        done: AtomicUsize::new(0),
        half_done: OnceLock::new(),
        hedge_after: Duration::from_millis(env_u64("RT_FETCH_HEDGE_MS", 30)),
    });
    ranges
        .iter()
        .map(|r| {
            tokio::spawn(read_part(
                Arc::clone(inner),
                Arc::clone(owned),
                Arc::clone(path),
                r.clone(),
                Arc::clone(&wave),
                label,
            ))
        })
        .collect()
}

/// How a wave's parts ended.
enum WaveEnd {
    /// Every part came back full: the object continues past the wave.
    Continues,
    /// A part came back short, or past the end: the object ends here.
    Ended,
}

/// Consume a wave's parts in order: append each to `pieces`, feed `decoder`
/// while the prefix is still wanted, publish it once it is in. `None` on an
/// error that is not the end of the object, or a changed object.
#[expect(
    clippy::too_many_arguments,
    reason = "prototype: the download loop's state is passed piecewise"
)]
async fn collect_wave(
    handles: Vec<tokio::task::JoinHandle<PartResult>>,
    part_sizes: &[u64],
    first_wave: bool,
    pieces: &mut Vec<Vec<u8>>,
    version: &mut Option<VersionInfo>,
    decoder: &mut Option<StreamDecoder>,
    progress: &mut (Option<u64>, u64),
    dl: &Download,
    on_ready: &mut (dyn FnMut((Option<u64>, u64)) + Send),
) -> Option<WaveEnd> {
    let mut end = WaveEnd::Continues;
    for (i, h) in handles.into_iter().enumerate() {
        if matches!(end, WaveEnd::Ended) {
            // Parts past the end: let them finish in the background.
            drop(h);
            continue;
        }
        match h.await.ok()? {
            Ok((chunk, v)) => {
                if let Some(prev) = version.as_ref()
                    && prev.etag() != v.etag()
                {
                    return None;
                }
                version.get_or_insert(v);
                if chunk.is_empty() && first_wave && i == 0 {
                    return None;
                }
                if (chunk.len() as u64) < part_sizes[i] {
                    end = WaveEnd::Ended;
                }
                if let Some(d) = decoder.as_mut() {
                    let t = Instant::now();
                    let fed = d.feed(&chunk);
                    *progress = (d.content_size(), d.decoded().len() as u64);
                    if !fed {
                        *decoder = None;
                        dl.publish(PrefixState::Unavailable);
                    } else if let Some(prefix) = d.try_prefix() {
                        debug_line(|| {
                            format!(
                                "prefix ready: {} decoded bytes after {} compressed ({:.1} ms decode+verify)",
                                prefix.len(),
                                pieces.iter().map(Vec::len).sum::<usize>() + chunk.len(),
                                t.elapsed().as_secs_f64() * 1e3
                            )
                        });
                        dl.publish(PrefixState::Ready(Arc::new(prefix)));
                        on_ready(*progress);
                        *decoder = None;
                    }
                }
                pieces.push(chunk);
            }
            Err(err) if (i > 0 || !first_wave) && is_past_end(&err) => end = WaveEnd::Ended,
            Err(_) => return None,
        }
    }
    Some(end)
}

/// Spawn the tail: the object from `offset` on. Its size is unknown; the
/// decoded size the frame declares bounds what is left (a zstd frame is never
/// much larger than its content), and the last range is open-ended.
fn spawn_tail(
    inner: &Arc<dyn Storage + Send + Sync>,
    owned: &Arc<OwnedCtx>,
    path: &Arc<str>,
    offset: u64,
    (content_size, decoded_so_far): (Option<u64>, u64),
) -> (Vec<tokio::task::JoinHandle<PartResult>>, Vec<u64>) {
    let left = content_size.map_or(offset, |s| s.saturating_sub(decoded_so_far) + 64 * 1024);
    let tail_parts = env_u64("RT_TAIL_PARTS", 8);
    let tail_size = left.div_ceil(tail_parts).max(64 * 1024);
    let mut ranges: Vec<Range<u64>> = (0..tail_parts)
        .map(|i| offset + i * tail_size..offset + (i + 1) * tail_size)
        .collect();
    if let Some(last) = ranges.last_mut() {
        last.end = offset + (1_u64 << 40);
    }
    let sizes: Vec<u64> = ranges.iter().map(|r| r.end - r.start).collect();
    debug_line(|| format!("tail: {tail_parts} parts of {tail_size} from {offset}"));
    (spawn_wave(inner, owned, path, &ranges, "tail"), sizes)
}

impl FastSnapshotStorage {
    /// The whole object at `path`, read with parallel ranges, publishing the
    /// node part to `dl` as soon as it is in. `None` when the object's bytes
    /// could not be established that way (the caller then reads it in one
    /// request).
    async fn read_parallel(
        &self,
        ctx: &StorageContext<'_>,
        path: &str,
        dl: &Download,
    ) -> Option<(Vec<u8>, VersionInfo)> {
        let start = Instant::now();
        debug_line(|| format!("get_object {path}"));
        let owned = Arc::new(OwnedCtx {
            settings: ctx.settings.clone(),
            labels: ctx.attribution.labels.clone(),
        });
        let path_arc: Arc<str> = Arc::from(path);
        let parts = env_u64("RT_FETCH_PARTS", 8);
        let part_size = env_u64("RT_FETCH_PART_KB", 192) * 1024;
        let mut decoder = (prefix_enabled() && dl.is_pending()).then(StreamDecoder::new);
        // (declared decoded size, decoded so far) as last seen by the decoder.
        let mut progress: (Option<u64>, u64) = (None, 0);
        let mut pieces: Vec<Vec<u8>> = Vec::new();
        let mut version: Option<VersionInfo> = None;

        // First wave: the head of the file (on KLOT, the node part).
        let ranges: Vec<Range<u64>> = (0..parts)
            .map(|i| i * part_size..(i + 1) * part_size)
            .collect();
        let sizes = vec![part_size; ranges.len()];
        let handles = spawn_wave(&self.inner, &owned, &path_arc, &ranges, "head");
        let mut requests = ranges.len();
        let offset = parts * part_size;
        // Tail: started once the node part is in (`earlytail`) or once the
        // whole head is in, on the connections the head warmed up, so it
        // never competes with the node part.
        let mut tail: Option<(Vec<tokio::task::JoinHandle<PartResult>>, Vec<u64>)> = None;
        let early = flag("earlytail");
        let mut on_ready = |p: (Option<u64>, u64)| {
            if early && tail.is_none() {
                tail = Some(spawn_tail(&self.inner, &owned, &path_arc, offset, p));
            }
        };
        let end = collect_wave(
            handles,
            &sizes,
            true,
            &mut pieces,
            &mut version,
            &mut decoder,
            &mut progress,
            dl,
            &mut on_ready,
        )
        .await?;

        if matches!(end, WaveEnd::Continues) {
            let (handles, sizes) = tail
                .take()
                .unwrap_or_else(|| spawn_tail(&self.inner, &owned, &path_arc, offset, progress));
            requests += handles.len();
            match collect_wave(
                handles,
                &sizes,
                false,
                &mut pieces,
                &mut version,
                &mut decoder,
                &mut progress,
                dl,
                &mut |_| {},
            )
            .await?
            {
                WaveEnd::Ended => {}
                WaveEnd::Continues => return None,
            }
        }

        let total = pieces.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for p in &pieces {
            out.extend_from_slice(p);
        }
        proto_timing(
            &format!("parallel snapshot fetch ({requests} requests, {total} bytes)"),
            start,
        );
        debug_line(|| format!("full object in: {total} bytes"));
        if flag("verify") {
            verify_against_full(&out, dl);
        }
        Some((out, version.unwrap_or_else(VersionInfo::for_creation)))
    }
}

/// `RT_PROTO=verify`: check the published prefix against the full file: the
/// decoded prefix must be the first bytes of the full decode, and its nodes
/// the full snapshot's (`Snapshot::from_buffer` + `iter`). Prints the outcome.
fn verify_against_full(compressed: &[u8], dl: &Download) {
    let line = (|| -> Result<String, String> {
        let PrefixState::Ready(prefix) = dl.state.borrow().clone() else {
            return Ok("no prefix was published".into());
        };
        let header = parse_file_header(compressed).map_err(|e| e.to_string())?;
        let full = zstd::stream::decode_all(&compressed[ICECHUNK_FILE_HEADER_LEN..])
            .map_err(|e| e.to_string())?;
        let bytes_same = full.starts_with(&prefix.decoded);
        let snapshot = icechunk::format::snapshot::Snapshot::from_buffer(header.spec_version, full)
            .map_err(|e| e.to_string())?;
        let from_full: Vec<NodeSnapshot> = snapshot
            .iter()
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let from_prefix = prefix
            .nodes_under(&IcePath::root())
            .map_err(|e| e.to_string())?;
        Ok(format!(
            "prefix bytes identical: {bytes_same}; nodes identical: {} ({} nodes; prefix {} of {} decoded bytes)",
            from_full == from_prefix,
            from_full.len(),
            prefix.len(),
            snapshot.bytes().len()
        ))
    })();
    verify_line(&line.unwrap_or_else(|e| format!("error: {e}")));
}

/// One `[fast snapshot verify]` line on stderr.
pub(crate) fn verify_line(line: &str) {
    let _ = writeln!(std::io::stderr().lock(), "[fast snapshot verify] {line}");
}

#[async_trait]
#[typetag::serde(name = "RustytreeFastSnapshotStorage")]
impl Storage for FastSnapshotStorage {
    fn storage_info(&self) -> StorageInfo {
        self.inner.storage_info()
    }

    async fn default_settings(&self) -> StorageResult<Settings> {
        self.inner.default_settings().await
    }

    async fn can_write(&self) -> StorageResult<bool> {
        self.inner.can_write().await
    }

    async fn can_create_repository(&self) -> StorageResult<RepositoryCreation> {
        self.inner.can_create_repository().await
    }

    async fn create_location_if_needed(&self) -> StorageResult<()> {
        self.inner.create_location_if_needed().await
    }

    async fn get_object(
        &self,
        ctx: &StorageContext<'_>,
        path: &str,
        range: Option<&Range<u64>>,
    ) -> StorageResult<(Pin<Box<dyn AsyncBufRead + Send>>, VersionInfo)> {
        if range.is_none() && path.starts_with("snapshots/") {
            let dl = self.shared.download_for(path);
            let got = self.read_parallel(ctx, path, &dl).await;
            // Whatever happened, a walk waiting on this download moves on.
            dl.publish(PrefixState::Unavailable);
            self.shared.forget(path, &dl);
            if let Some((bytes, version)) = got {
                return Ok((Box::pin(std::io::Cursor::new(bytes)), version));
            }
            debug_line(|| format!("{path}: falling back to one whole-object read"));
        }
        self.inner.get_object(ctx, path, range).await
    }

    async fn get_object_range_read(
        &self,
        ctx: &StorageContext<'_>,
        path: &str,
        range: Option<&Range<u64>>,
    ) -> StorageResult<(Pin<Box<dyn AsyncBufRead + Send>>, VersionInfo)> {
        self.inner.get_object_range_read(ctx, path, range).await
    }

    async fn get_object_range(
        &self,
        ctx: &StorageContext<'_>,
        path: &str,
        range: Option<&Range<u64>>,
    ) -> StorageResult<(
        Pin<Box<dyn Stream<Item = Result<Bytes, StorageError>> + Send>>,
        VersionInfo,
    )> {
        self.inner.get_object_range(ctx, path, range).await
    }

    async fn put_object(
        &self,
        ctx: &StorageContext<'_>,
        path: &str,
        bytes: Bytes,
        content_type: Option<&str>,
        metadata: Vec<(String, String)>,
        previous_version: Option<&VersionInfo>,
    ) -> StorageResult<VersionedUpdateResult> {
        self.inner
            .put_object(ctx, path, bytes, content_type, metadata, previous_version)
            .await
    }

    async fn copy_object(
        &self,
        ctx: &StorageContext<'_>,
        from: &str,
        to: &str,
        content_type: Option<&str>,
        version: &VersionInfo,
    ) -> StorageResult<VersionedUpdateResult> {
        self.inner
            .copy_object(ctx, from, to, content_type, version)
            .await
    }

    async fn list_objects<'a>(
        &'a self,
        ctx: &StorageContext<'_>,
        prefix: &str,
    ) -> StorageResult<BoxStream<'a, StorageResult<ListInfo<String>>>> {
        self.inner.list_objects(ctx, prefix).await
    }

    async fn list_objects_with_id_prefixes<'a>(
        &'a self,
        ctx: &StorageContext<'_>,
        prefix: &str,
        id_prefixes: &[String],
    ) -> StorageResult<BoxStream<'a, StorageResult<ListInfo<String>>>> {
        self.inner
            .list_objects_with_id_prefixes(ctx, prefix, id_prefixes)
            .await
    }

    fn lists_id_prefixes_natively(&self) -> bool {
        self.inner.lists_id_prefixes_natively()
    }

    async fn delete_batch(
        &self,
        ctx: &StorageContext<'_>,
        prefix: &str,
        batch: Vec<(String, u64)>,
    ) -> StorageResult<DeleteObjectsResult> {
        self.inner.delete_batch(ctx, prefix, batch).await
    }

    async fn get_object_last_modified(
        &self,
        ctx: &StorageContext<'_>,
        path: &str,
    ) -> StorageResult<DateTime<Utc>> {
        self.inner.get_object_last_modified(ctx, path).await
    }

    async fn get_object_conditional(
        &self,
        ctx: &StorageContext<'_>,
        path: &str,
        previous_version: Option<&VersionInfo>,
    ) -> StorageResult<GetModifiedResult> {
        self.inner
            .get_object_conditional(ctx, path, previous_version)
            .await
    }

    async fn delete_objects(
        &self,
        ctx: &StorageContext<'_>,
        prefix: &str,
        ids: BoxStream<'_, (String, u64)>,
    ) -> StorageResult<DeleteObjectsResult> {
        self.inner.delete_objects(ctx, prefix, ids).await
    }

    async fn root_is_clean(&self, ctx: &StorageContext<'_>) -> StorageResult<bool> {
        self.inner.root_is_clean(ctx).await
    }

    async fn get_object_concurrently_multiple(
        &self,
        ctx: &StorageContext<'_>,
        key: &str,
        parts: Vec<Range<u64>>,
    ) -> StorageResult<(Pin<Box<dyn AsyncBufRead + Send>>, VersionInfo)> {
        self.inner
            .get_object_concurrently_multiple(ctx, key, parts)
            .await
    }

    async fn get_object_concurrently(
        &self,
        ctx: &StorageContext<'_>,
        key: &str,
        range: &Range<u64>,
    ) -> StorageResult<(Pin<Box<dyn AsyncBufRead + Send>>, VersionInfo)> {
        self.inner.get_object_concurrently(ctx, key, range).await
    }
}

// ---------------------------------------------------------------------------
// Session-bytes rewrite (couples to icechunk 2.4.1's private serialized layout)
// ---------------------------------------------------------------------------

/// The end offset of the msgpack value starting at `pos`.
fn skip_value(buf: &[u8], pos: usize) -> Option<usize> {
    let b = *buf.get(pos)?;
    let p = pos + 1;
    let be = |at: usize, n: usize| -> Option<usize> {
        let s = buf.get(at..at + n)?;
        Some(
            s.iter()
                .fold(0_usize, |acc, x| (acc << 8) | usize::from(*x)),
        )
    };
    let items = |mut at: usize, n: usize| -> Option<usize> {
        for _ in 0..n {
            at = skip_value(buf, at)?;
        }
        Some(at)
    };
    match b {
        0x00..=0x7f | 0xe0..=0xff | 0xc0 | 0xc2 | 0xc3 => Some(p),
        0x80..=0x8f => items(p, usize::from(b & 0x0f) * 2),
        0x90..=0x9f => items(p, usize::from(b & 0x0f)),
        0xa0..=0xbf => Some(p + usize::from(b & 0x1f)),
        0xc4 | 0xd9 => Some(p + 1 + be(p, 1)?),
        0xc5 | 0xda => Some(p + 2 + be(p, 2)?),
        0xc6 | 0xdb => Some(p + 4 + be(p, 4)?),
        0xc7 => Some(p + 2 + be(p, 1)?),
        0xc8 => Some(p + 3 + be(p, 2)?),
        0xc9 => Some(p + 5 + be(p, 4)?),
        // float32/uint32/int32, float64/uint64/int64, uint8/int8,
        // uint16/int16/fixext1.
        0xca | 0xce | 0xd2 => Some(p + 4),
        0xcb | 0xcf | 0xd3 => Some(p + 8),
        0xcc | 0xd0 => Some(p + 1),
        0xcd | 0xd1 | 0xd4 => Some(p + 2),
        0xd5 => Some(p + 3),
        0xd6 => Some(p + 5),
        0xd7 => Some(p + 9),
        0xd8 => Some(p + 17),
        0xdc => items(p + 2, be(p, 2)?),
        0xdd => items(p + 4, be(p, 4)?),
        0xde => items(p + 2, be(p, 2)? * 2),
        0xdf => items(p + 4, be(p, 4)? * 2),
        0xc1 => None,
    }
}

/// The element count and first-element offset of the msgpack array at `pos`.
fn array_header(buf: &[u8], pos: usize) -> Option<(usize, usize)> {
    let b = *buf.get(pos)?;
    match b {
        0x90..=0x9f => Some((usize::from(b & 0x0f), pos + 1)),
        0xdc => Some((
            usize::from(u16::from_be_bytes(
                buf.get(pos + 1..pos + 3)?.try_into().ok()?,
            )),
            pos + 3,
        )),
        _ => None,
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    // Short strings only (fixstr): both keys and the tag are under 32 bytes.
    debug_assert!(s.len() < 32);
    #[expect(clippy::cast_possible_truncation, reason = "checked above")]
    out.push(0xa0 | s.len() as u8);
    out.extend_from_slice(s.as_bytes());
}

/// Session bytes whose asset manager reads snapshots through
/// [`FastSnapshotStorage`], with the token its shared state registers under
/// ([`claim`]), or `None` when the layout is not the expected one.
///
/// Layout read (icechunk 2.4.1, `rmp_serde::to_vec`, structs as arrays):
/// `Session` is a 10-element array whose element 3 is the `AssetManager`, itself
/// an array whose element 0 is the typetag map of its `Storage`.
pub(crate) fn wrap_session_bytes(bytes: &[u8]) -> Option<(Vec<u8>, u64)> {
    let (n, mut pos) = array_header(bytes, 0)?;
    if n != 10 {
        return None;
    }
    for _ in 0..3 {
        pos = skip_value(bytes, pos)?;
    }
    let (_, storage_start) = array_header(bytes, pos)?;
    let storage_end = skip_value(bytes, storage_start)?;
    // The storage entry must be a typetag map (`{"type": ..., ...}`).
    let first = *bytes.get(storage_start)?;
    if !(0x80..=0x8f).contains(&first) && first != 0xde && first != 0xdf {
        return None;
    }
    if skip_value(bytes, 0)? != bytes.len() {
        return None;
    }
    let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let mut out = Vec::with_capacity(bytes.len() + 64);
    out.extend_from_slice(&bytes[..storage_start]);
    out.push(0x83);
    write_str(&mut out, "type");
    write_str(&mut out, TAG);
    write_str(&mut out, "inner");
    out.extend_from_slice(&bytes[storage_start..storage_end]);
    write_str(&mut out, "token");
    out.push(0xcf);
    out.extend_from_slice(&token.to_be_bytes());
    out.extend_from_slice(&bytes[storage_end..]);
    Some((out, token))
}

#[cfg(test)]
mod tests {
    use super::*;
    use icechunk::format::manifest::{ManifestExtents, ManifestRef};
    use icechunk::format::snapshot::{
        ArrayShape, DimensionName, ManifestFileInfo, NodeData, Snapshot,
    };
    use icechunk::format::{ManifestId, NodeId};

    /// A snapshot file (header + zstd frame) shaped like a radar tree: groups
    /// with arrays, shared dimension names, many manifest references, and a
    /// large manifest-file table at the end.
    fn snapshot_file(groups: usize, manifests_per_array: usize) -> (Vec<u8>, Snapshot) {
        let mut nodes = Vec::new();
        let group = |p: &str| NodeSnapshot {
            id: NodeId::random(),
            path: p.try_into().expect("test setup"),
            user_data: Bytes::from(format!(
                r#"{{"zarr_format":3,"node_type":"group","attributes":{{"p":"{p}"}}}}"#
            )),
            node_data: NodeData::Group,
        };
        let mut manifest_files = Vec::new();
        nodes.push(group("/"));
        for g in 0..groups {
            let gp = format!("/VCP-{g}");
            nodes.push(group(&gp));
            for v in ["DBZH", "azimuth", "range", "vcp_time"] {
                let mut manifests = Vec::new();
                for m in 0..manifests_per_array {
                    let id = ManifestId::random();
                    manifest_files.push(ManifestFileInfo {
                        id: id.clone(),
                        size_bytes: 1000 + m as u64,
                        num_chunk_refs: 7,
                    });
                    #[expect(clippy::cast_possible_truncation)]
                    let m = m as u32;
                    manifests.push(ManifestRef {
                        object_id: id,
                        extents: ManifestExtents::new(&[m * 10, 0], &[(m + 1) * 10, 4]),
                    });
                }
                nodes.push(NodeSnapshot {
                    id: NodeId::random(),
                    path: format!("{gp}/{v}").as_str().try_into().expect("test setup"),
                    user_data: Bytes::from(format!(
                        r#"{{"zarr_format":3,"node_type":"array","name":"{v}","pad":"{}"}}"#,
                        "x".repeat(g * 7 % 300)
                    )),
                    node_data: NodeData::Array {
                        shape: ArrayShape::new([(100, 10), (4, 1)]).expect("test setup"),
                        dimension_names: Some(vec![
                            DimensionName::from(Some("vcp_time")),
                            DimensionName::from(Some(v)),
                        ]),
                        manifests,
                    },
                });
            }
        }
        nodes.sort_by_key(|n| n.path.to_string());
        let snap = Snapshot::from_iter(
            None,
            None,
            SpecVersionBin::V2,
            "a message",
            None,
            manifest_files,
            None,
            nodes.into_iter().map(Ok),
        )
        .expect("test setup");
        let mut file = Vec::new();
        file.extend_from_slice(icechunk::format::format_constants::ICECHUNK_FORMAT_MAGIC_BYTES);
        file.extend_from_slice(format!("{:<24}", "ic-test").as_bytes());
        file.extend_from_slice(&[
            SpecVersionBin::V2 as u8,
            FileTypeBin::Snapshot as u8,
            CompressionAlgorithmBin::Zstd as u8,
        ]);
        let mut enc = zstd::stream::write::Encoder::new(&mut file, 3).expect("test setup");
        enc.set_pledged_src_size(Some(snap.bytes().len() as u64))
            .expect("test setup");
        enc.write_all(snap.bytes()).expect("test setup");
        enc.finish().expect("test setup");
        assert_eq!(file.len(), file.len());
        (file, snap)
    }

    fn reference(snap: &Arc<Snapshot>, parent: &str) -> Vec<NodeSnapshot> {
        Arc::clone(snap)
            .iter_arc(&parent.try_into().expect("test setup"))
            .collect::<Result<_, _>>()
            .expect("test setup")
    }

    /// Every prefix length: the decoder either declines, or gives exactly the
    /// nodes of the full snapshot, under the root and under a group; and the
    /// whole file always works.
    #[test]
    fn prefix_nodes_equal_full_nodes_at_every_cut() {
        for (groups, per_array) in [(3, 1), (40, 3), (120, 12)] {
            let (file, snap) = snapshot_file(groups, per_array);
            let snap = Arc::new(snap);
            let full_root = reference(&snap, "/");
            let full_group = reference(&snap, "/VCP-1");
            let step = (file.len() / 400).max(1);
            let mut first_ok = None;
            let mut cut = 1;
            loop {
                let cut_at = cut.min(file.len());
                let mut d = StreamDecoder::new();
                // Feed in uneven pieces, as ranged reads arrive.
                let mut fed = 0;
                let mut k = 1;
                while fed < cut_at {
                    let n = (k * 977).min(cut_at - fed);
                    assert!(d.feed(&file[fed..fed + n]));
                    fed += n;
                    k += 1;
                }
                if let Some(p) = d.try_prefix() {
                    assert!(snap.bytes().starts_with(&p.decoded));
                    assert_eq!(
                        p.nodes_under(&IcePath::root()).expect("test setup"),
                        full_root
                    );
                    assert_eq!(
                        p.nodes_under(&"/VCP-1".try_into().expect("test setup"))
                            .expect("test setup"),
                        full_group
                    );
                    first_ok.get_or_insert(cut_at);
                } else {
                    assert!(first_ok.is_none(), "a longer prefix must also work");
                }
                if cut_at == file.len() {
                    break;
                }
                cut += step;
            }
            let first_ok = first_ok.expect("the whole file must give the nodes");
            eprintln!(
                "groups {groups}: nodes complete after {first_ok} of {} compressed bytes",
                file.len()
            );
            // A tiny file is one zstd block, decoded only once it is all in.
            if groups >= 100 {
                assert!(
                    first_ok < file.len(),
                    "the node part should end before the file does"
                );
            }
        }
    }

    #[test]
    fn a_non_snapshot_header_is_refused() {
        let (mut file, _) = snapshot_file(2, 1);
        file[ICECHUNK_FILE_HEADER_LEN - 2] = FileTypeBin::Manifest as u8;
        let mut d = StreamDecoder::new();
        assert!(!d.feed(&file));
        assert!(d.try_prefix().is_none());
        let (mut file, _) = snapshot_file(2, 1);
        file[0] ^= 0xff;
        let mut d = StreamDecoder::new();
        assert!(!d.feed(&file));
    }

    #[test]
    fn a_corrupt_frame_is_refused() {
        let (mut file, _) = snapshot_file(5, 2);
        let mid = file.len() / 2;
        for b in &mut file[ICECHUNK_FILE_HEADER_LEN + 20..mid] {
            *b ^= 0x5a;
        }
        let mut d = StreamDecoder::new();
        let _ = d.feed(&file);
        assert!(d.try_prefix().is_none());
    }

    /// The real KLOT snapshot when `RT_TEST_SNAPSHOT_FILE` names a copy.
    #[test]
    fn real_snapshot_file() {
        let Some(path) = std::env::var_os("RT_TEST_SNAPSHOT_FILE") else {
            return;
        };
        let file = std::fs::read(path).expect("test setup");
        let header = parse_file_header(&file).expect("test setup");
        let full = zstd::stream::decode_all(&file[ICECHUNK_FILE_HEADER_LEN..]).expect("test setup");
        let snap = Arc::new(Snapshot::from_buffer(header.spec_version, full).expect("test setup"));
        let full_root = reference(&snap, "/");
        let full_group = reference(&snap, "/VCP-212");
        let mut first_ok = None;
        for cut in (0..=file.len()).step_by(16 * 1024).chain([file.len()]) {
            let mut d = StreamDecoder::new();
            assert!(d.feed(&file[..cut]));
            if let Some(p) = d.try_prefix() {
                if first_ok.is_none() {
                    assert_eq!(
                        p.nodes_under(&IcePath::root()).expect("test setup"),
                        full_root
                    );
                    assert_eq!(
                        p.nodes_under(&"/VCP-212".try_into().expect("test setup"))
                            .expect("test setup"),
                        full_group
                    );
                    assert!(snap.bytes().starts_with(&p.decoded));
                }
                first_ok.get_or_insert(cut);
            } else {
                assert!(first_ok.is_none());
            }
        }
        eprintln!(
            "real snapshot: {} nodes complete after {:?} of {} compressed bytes",
            full_root.len(),
            first_ok,
            file.len()
        );
        assert!(first_ok.is_some());
    }
}
