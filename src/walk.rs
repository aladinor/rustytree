//! Async metadata walk for Zarr v3 groups.
//!
//! Three entry points:
//!   - [`open_single`] reads metadata for one group only.
//!   - [`walk_recursive`] is the public dispatcher. For icechunk inputs
//!     it routes to [`walk_icechunk_session_snapshot`] (the in-memory
//!     snapshot fast-path); for vanilla Zarr v3 it routes to the
//!     generic [`walk_via_zarrs`] which does per-node `Group::async_open`
//!     + `Array::async_open` round-trips.
//!   - Phase C eager-fetch runs after either path produces `NodeData`.
//!
//! No chunk data is fetched at the metadata stage; the lazy chunk-read
//! path lands alongside the `BackendArray` adapter.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use futures::future::try_join_all;
use icechunk::format::Path as IcePath;
use icechunk::format::snapshot::NodeData as IceNodeData;
use icechunk::session::Session;
use tokio::sync::{RwLock, Semaphore};
use zarrs::array::{Array, ArrayMetadata, data_type};
use zarrs::group::{Group, GroupCreateError, GroupMetadata};
use zarrs::node::NodeMetadata;
use zarrs_storage::{AsyncReadableListableStorage, AsyncReadableListableStorageTraits};

use crate::array::{read_selection, zarrs_dtype_to_numpy_str, zarrs_dtype_zarr_name};
use crate::dtype_dispatch::for_each_supported_dtype;
use crate::error::{Result, RustytreeError};
use crate::glob::GlobPredicate;
use crate::node::{EagerElements, NodeData, VarMeta};
use crate::store::WalkSource;

/// Cap on element count for eager pre-fetching numeric vars. Coords
/// larger than this stay lazy (CF time-likes stay lazy at any size) —
/// at 1 M elements an int64 coord is 8 MB, already a meaningful
/// cold-cache cost we don't want to pay unconditionally during open.
/// Tunable later if profiles say so.
const EAGER_FETCH_MAX_ELEMENTS: u64 = 1 << 20;

/// Coarse element-count cap for eager pre-fetching `object`-dtype (vlen
/// `string`) vars. Unlike the fixed-width numeric cap above, per-element
/// size for strings is unbounded, so this alone doesn't bound memory — see
/// [`EAGER_FETCH_MAX_OBJECT_BYTES`], the real guard, enforced in
/// `fetch_all_elements` after retrieval.
const EAGER_FETCH_MAX_OBJECT_ELEMENTS: u64 = 4096;

/// Real memory bound for eager-fetched `string` payloads: total UTF-8 bytes
/// across all elements. A store could otherwise have <=
/// `EAGER_FETCH_MAX_OBJECT_ELEMENTS` elements that are each multi-MB blobs.
/// Checked in `fetch_all_elements` only *after* the full `Vec<String>` is
/// already retrieved and resident (zarrs exposes no per-element size ahead
/// of the read to check cheaper) — this bounds long-term residency (the var
/// degrades to lazy, same contract as an unsupported dtype, rather than
/// keeping an oversized buffer attached to the node), not the transient
/// network/allocation cost of the one fetch that trips it. A store that
/// pathologically matches this cap pays that cost once per open, then falls
/// back to lazy for the rest of the session.
const EAGER_FETCH_MAX_OBJECT_BYTES: usize = 8 * 1024 * 1024;

/// Map a `zarrs` group-open failure onto our error type.
///
/// A group whose metadata is simply absent (`MissingMetadata`) is "not
/// found", not a hard error: map it to [`RustytreeError::NotFound`] (→
/// `PyKeyError`) so vanilla Zarr stores raise the same `KeyError` as the
/// icechunk walker (which returns empty and lets the Python presence check
/// raise). Every other variant — storage/IO, corrupt or unsupported
/// metadata — is a genuine failure and stays [`RustytreeError::Other`] (→
/// `PyRuntimeError`). `ctx` is a short suffix (e.g. `" during walk"`)
/// inserted after the path in the `Other` message.
///
/// This lives in one place because the `NotFound` arm is a store-parity
/// contract shared by both vanilla open sites; duplicating it risks the two
/// copies drifting and only one backend keeping the `KeyError` behaviour.
/// Absent metadata means the group is genuinely gone: at the requested root
/// it never existed; at a discovered descendant (pre-verified during
/// enumeration) it can only mean a concurrent deletion, for which "not
/// found" is still the right report.
fn map_group_open_err(path: &str, ctx: &str, err: GroupCreateError) -> RustytreeError {
    match err {
        GroupCreateError::MissingMetadata => {
            RustytreeError::NotFound(format!("group {path} not found in store"))
        }
        other => RustytreeError::Other(format!("failed to open group {path}{ctx}: {other}")),
    }
}

/// Refuse a group whose metadata zarrs read from Zarr v2 keys
/// (`.zgroup`). `Group::async_open` tries `zarr.json` first and falls back
/// to `.zgroup` only when it is absent, and records which one it read in
/// the metadata variant, so the check reads no key of its own.
fn refuse_v2_group<TStorage: ?Sized>(group: &Group<TStorage>, path: &str) -> Result<()> {
    match group.metadata() {
        GroupMetadata::V3(_) => Ok(()),
        GroupMetadata::V2(_) => Err(RustytreeError::ZarrV2 {
            kind: "group",
            path: path.to_string(),
        }),
    }
}

/// Open a single group and capture its metadata + that of its child arrays.
///
/// Raises [`RustytreeError::ZarrV2`] if the group or any of its child
/// arrays carries Zarr v2 metadata.
pub(crate) async fn open_single(
    store: &AsyncReadableListableStorage,
    path: &str,
) -> Result<NodeData> {
    let group = Group::async_open(store.clone(), path)
        .await
        .map_err(|err| map_group_open_err(path, "", err))?;
    refuse_v2_group(&group, path)?;

    // `async_children` is what `async_child_array_paths` calls: it reads
    // each child's metadata to tell arrays from groups. Calling it directly
    // keeps that metadata, so a Zarr v2 array is refused here, before
    // `Array::async_open`, at no extra request. Child groups are skipped:
    // the recursive walk opens (and checks) the ones it visits.
    let children = group
        .async_children(false)
        .await
        .map_err(|err| RustytreeError::Other(format!("failed to list arrays in {path}: {err}")))?;
    let mut array_paths = Vec::new();
    for child in children {
        match child.metadata() {
            NodeMetadata::Array(ArrayMetadata::V3(_)) => array_paths.push(child.path().clone()),
            NodeMetadata::Array(ArrayMetadata::V2(_)) => {
                return Err(RustytreeError::ZarrV2 {
                    kind: "array",
                    path: child.path().to_string(),
                });
            }
            NodeMetadata::Group(_) => {}
        }
    }

    // Opening each array's metadata is independent of the others — fan out
    // with `try_join_all`. Bounded by `array_paths.len()`, so no semaphore
    // needed at this level (the recursive walk gates the total in-flight
    // work via its own semaphore).
    let vars = try_join_all(
        array_paths
            .into_iter()
            .map(|array_path| open_array_meta(store, array_path.to_string())),
    )
    .await?;

    Ok(NodeData {
        path: path.to_string(),
        attrs: clone_attrs(group.attributes()),
        vars,
    })
}

/// Recursively walk every descendant group starting at `root_path` and
/// return one [`NodeData`] per group, root first.
///
/// Discovery and metadata-fetch are split into two phases:
///   1. Walk the group tree from `root_path` to discover every descendant
///      group path. The walk is async and parallel; concurrent
///      `Group::async_open` calls are gated by `max_concurrency`.
///   2. Fan out [`open_single`] across every discovered path via
///      `try_join_all`. Each per-group call internally fans out array
///      opens, so the total parallelism is approximately
///      `min(num_groups * max_arrays_per_group, OS network limit)`,
///      with `max_concurrency` capping the per-call concurrency at the
///      group level.
///
/// `max_concurrency` defaults to **32** when `None` — empirically a good
/// balance for object-storage backends that pipeline ~16 in-flight
/// requests per HTTP client. Override with `max_concurrency=` from the
/// Python boundary.
///
/// `recursive` (default `true`) controls whether we walk past
/// `root_path`. With `recursive=false` we return exactly one
/// [`NodeData`] — the requested group plus its arrays.
///
/// `glob` (optional) is a conservative prefix predicate compiled
/// from the user's glob pattern. When provided, both walkers prune
/// subtrees that cannot match — saving `Group::async_open` calls on
/// vanilla and `Array::new_with_metadata` work on icechunk. The
/// Python `_filter_by_glob` post-filter is the source of truth for
/// matching, so this predicate is purely an optimisation.
///
/// `eager_coords` (default `true` at the Python boundary) controls
/// whether Phase C pre-fetches numeric 1-D self-named dim coords. With
/// `false` they stay lazy; `object`-dtype scalars and self-named
/// `object`-dtype coords (vlen `string`) are pre-fetched regardless,
/// within their element caps. Fixed-width string coords (`<U`) are not
/// pre-fetched on either setting. See [`should_eager_fetch`].
///
/// With `RUSTYTREE_TIMING` set, prints the `walk (metadata)` and
/// `eager phase` spans (see [`crate::runtime::timing`]).
pub(crate) async fn walk_recursive(
    source: WalkSource,
    root_path: &str,
    max_concurrency: Option<usize>,
    recursive: bool,
    glob: Option<&GlobPredicate>,
    eager_coords: bool,
) -> Result<Vec<NodeData>> {
    let semaphore = Arc::new(Semaphore::new(max_concurrency.unwrap_or(32).max(1)));
    let walk_start = Instant::now();
    let mut nodes = match source {
        WalkSource::Icechunk(bundle) => {
            // Snapshot fast-path: read group + array metadata directly
            // from the session's snapshot (fetched on a new session's
            // first `list_nodes`, in memory on a cached one) instead of
            // issuing per-node `Group::async_open` / `Array::async_open`
            // round-trips through the session.
            walk_icechunk_session_snapshot(
                &bundle.session,
                &bundle.store,
                root_path,
                recursive,
                glob,
            )
            .await?
        }
        WalkSource::Vanilla(store) => {
            walk_via_zarrs(&store, root_path, &semaphore, recursive, glob).await?
        }
    };
    crate::runtime::timing("walk (metadata)", walk_start);

    // Phase C: eager-fetch values for vars that xarray's per-node CF
    // decoders + Index construction will read anyway (1-D self-named
    // numeric dim coords, unless `eager_coords` is false, and
    // `object`-dtype scalars and self-named coords; CF time-likes stay
    // lazy). Doing it here in parallel turns hundreds of serialised
    // lazy-backend reads into one bounded `try_join_all` against the
    // same tokio runtime. See `should_eager_fetch` for the predicate.
    let eager_start = Instant::now();
    eager_phase(&semaphore, &mut nodes, eager_coords).await?;
    crate::runtime::timing("eager phase", eager_start);

    Ok(nodes)
}

/// Generic zarrs-based walker for vanilla Zarr v3 stores. Discovers
/// every descendant group via async `list_dir` + `Group::async_open`,
/// then fans out per-group metadata fetches via `open_single`. With
/// `recursive=false` the discovery step is skipped: only `root_path`
/// itself is opened.
///
/// Every group the walk opens and every array it lists is checked for Zarr
/// v2 metadata, which raises [`RustytreeError::ZarrV2`] before any chunk is
/// read. The checks inspect metadata zarrs has already read, so a v3 store
/// costs no extra request.
async fn walk_via_zarrs(
    store: &AsyncReadableListableStorage,
    root_path: &str,
    semaphore: &Arc<Semaphore>,
    recursive: bool,
    glob: Option<&GlobPredicate>,
) -> Result<Vec<NodeData>> {
    let paths: Vec<String> = if recursive {
        let mut paths = Vec::new();
        discover_paths(store, root_path.to_string(), semaphore, glob, &mut paths).await?;
        paths
    } else {
        vec![root_path.to_string()]
    };

    // All groups' metadata in parallel. Each `open_single` itself fans
    // out per-array work via `try_join_all`, so this gives true two-level
    // concurrency.
    try_join_all(paths.iter().map(|p| open_single(store, p))).await
}

/// Snapshot-fast-path walker for icechunk sessions.
///
/// `Session::list_nodes(parent)` enumerates every descendant group +
/// array inline from the session's snapshot manifest. Each
/// `NodeSnapshot` carries `user_data: Bytes` — the on-disk `zarr.json`
/// payload — which we deserialise into zarrs's `ArrayMetadata` /
/// `GroupMetadata` types and then construct an `Arc<Array>` /
/// `Group` from via `new_with_metadata` (synchronous; no I/O).
///
/// This bypasses zarrs's `Group::async_open` + `Array::async_open`
/// round-trips through the session for every node. On
/// `s3://nexrad-arco/KLOT` (107 groups + 1300 arrays when measured)
/// the generic walker pays ~1.6 s wall on this work.
///
/// The snapshot is not in memory on a new session: a session rebuilt
/// from bytes (`Session::from_bytes`) carries only the snapshot id, so
/// its first `list_nodes` fetches the snapshot (0.8 to 1.0 s on KLOT).
/// Only a reused session, served by the session cache in
/// `icechunk_store`, already holds it; the walk then takes ~16 ms.
async fn walk_icechunk_session_snapshot(
    session: &Arc<RwLock<Session>>,
    store: &AsyncReadableListableStorage,
    root_path: &str,
    recursive: bool,
    glob: Option<&GlobPredicate>,
) -> Result<Vec<NodeData>> {
    let parent = IcePath::new(root_path).map_err(|err| {
        RustytreeError::InvalidInput(format!("icechunk: invalid root path {root_path:?}: {err}"))
    })?;

    // Hold the read lock just long enough to gather the node list. The
    // iterator borrows from the session, so we collect into an owned
    // Vec before releasing the guard.
    let session_guard = session.read().await;
    let nodes_iter = session_guard.list_nodes(&parent).await.map_err(|err| {
        RustytreeError::Other(format!("icechunk: list_nodes({root_path}) failed: {err}"))
    })?;
    let snapshots: Vec<icechunk::format::snapshot::NodeSnapshot> = nodes_iter
        .collect::<icechunk::session::SessionResult<Vec<_>>>()
        .map_err(|err| {
            RustytreeError::Other(format!("icechunk: snapshot enumeration failed: {err}"))
        })?;
    drop(session_guard);

    // Two passes: build a map of group-path -> NodeData (with empty
    // vars list), then attach each Array node as a VarMeta on its
    // parent group. The second pass needs the first's keys, so we
    // can't fuse them.
    //
    // Two filters apply during materialisation. icechunk's
    // `list_nodes` always returns the full subtree (from the snapshot,
    // fetched on a new session's first call and in memory on a cached
    // one), so we filter at construction time — the win is skipping
    // the CPU-bound `Array::new_with_metadata` for nodes we'd
    // otherwise drop.
    //   - `recursive=false`: keep only the root group itself + arrays
    //     whose immediate parent is `root_path`.
    //   - `glob=Some(_)`: keep only groups whose path could be an
    //     ancestor of (or equal to) a glob match, and arrays whose
    //     parent group survives the same predicate. Conservative
    //     bias: false positives are safe because Python's
    //     `_filter_by_glob` post-filter is authoritative.
    let root_normalized = normalize_path(root_path);
    let mut groups: BTreeMap<String, NodeData> = BTreeMap::new();
    let mut arrays: Vec<icechunk::format::snapshot::NodeSnapshot> = Vec::new();
    for snap in snapshots {
        match &snap.node_data {
            IceNodeData::Group => {
                let path = ice_path_to_string(&snap.path);
                if !recursive && path != root_normalized {
                    continue;
                }
                if let Some(g) = glob
                    && !g.could_descendant_match(&path)
                {
                    continue;
                }
                let attrs = parse_group_attrs(&snap.user_data, &path)?;
                groups.insert(
                    path.clone(),
                    NodeData {
                        path,
                        attrs,
                        vars: Vec::new(),
                    },
                );
            }
            IceNodeData::Array { .. } => {
                let array_path = ice_path_to_string(&snap.path);
                let parent = parent_of(&array_path);
                if !recursive && parent != root_normalized {
                    continue;
                }
                if let Some(g) = glob
                    && !g.could_descendant_match(&parent)
                {
                    continue;
                }
                arrays.push(snap);
            }
        }
    }

    // Build VarMetas in parallel, batched by parent group.
    // `Array::new_with_metadata` is synchronous CPU work
    // (codec/chunk-grid construction); for 1300+ arrays in a
    // multi-VCP radar tree it's the dominant cost of the fast-path.
    // Spawning one blocking task per array drowned in scheduling
    // overhead (μs of work per task vs μs of spawn cost) — batching
    // by group amortises the spawn while still letting up to N_cores
    // groups build concurrently.
    let mut by_parent: BTreeMap<String, Vec<icechunk::format::snapshot::NodeSnapshot>> =
        BTreeMap::new();
    for snap in arrays {
        let array_path = ice_path_to_string(&snap.path);
        by_parent
            .entry(parent_of(&array_path))
            .or_default()
            .push(snap);
    }

    let group_jobs: Vec<(String, Vec<VarMeta>)> =
        try_join_all(by_parent.into_iter().map(|(parent_path, snaps)| {
            let store = store.clone();
            tokio::task::spawn_blocking(move || -> Result<(String, Vec<VarMeta>)> {
                let mut vars = Vec::with_capacity(snaps.len());
                for snap in snaps {
                    let array_path = ice_path_to_string(&snap.path);
                    vars.push(build_var_meta_from_snapshot(
                        &snap,
                        &array_path,
                        store.clone(),
                    )?);
                }
                Ok((parent_path, vars))
            })
        }))
        .await
        .map_err(|err| RustytreeError::Other(format!("icechunk: array build join failed: {err}")))?
        .into_iter()
        .collect::<Result<Vec<_>>>()?;

    for (parent_path, vars) in group_jobs {
        if let Some(node) = groups.get_mut(&parent_path) {
            node.vars = vars;
        } else if !vars.is_empty() {
            return Err(RustytreeError::Other(format!(
                "icechunk: arrays under {parent_path} have no parent group"
            )));
        }
    }

    // Pre-order traversal: BTreeMap sorts by path, which gives us
    // root-first ordering compatible with `xr.DataTree.from_dict`'s
    // expectation that parents land before children.
    Ok(groups.into_values().collect())
}

/// Convert icechunk's `Path` to a `/`-rooted string. icechunk's
/// `Display` on `Path` yields the same shape (`"/foo/bar"`).
fn ice_path_to_string(p: &IcePath) -> String {
    p.to_string()
}

/// Strip a trailing slash from a non-root path so two equivalent shapes
/// (`/foo` and `/foo/`) compare equal. Empty input is treated as root.
fn normalize_path(path: &str) -> String {
    if path.is_empty() {
        return "/".to_string();
    }
    if path.len() > 1 && path.ends_with('/') {
        path.trim_end_matches('/').to_string()
    } else {
        path.to_string()
    }
}

/// Return the parent directory of an absolute Zarr path. The root's
/// parent is the root itself.
fn parent_of(path: &str) -> String {
    match path.rsplit_once('/') {
        Some(("", _)) | None => "/".to_string(),
        Some((parent, _)) => parent.to_string(),
    }
}

/// Parse a group's `user_data` bytes (the `zarr.json` payload) into a
/// `GroupMetadata` and project the user attrs into a `BTreeMap`.
fn parse_group_attrs(user_data: &[u8], path: &str) -> Result<BTreeMap<String, serde_json::Value>> {
    if user_data.is_empty() {
        // Root or implicit groups have no user-data; treat as empty
        // attrs rather than failing.
        return Ok(BTreeMap::new());
    }
    let metadata: GroupMetadata = serde_json::from_slice(user_data).map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to parse group zarr.json at {path}: {err}"
        ))
    })?;
    let attrs_map = match &metadata {
        GroupMetadata::V3(v3) => &v3.attributes,
        GroupMetadata::V2(v2) => &v2.attributes,
    };
    Ok(attrs_map
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect())
}

/// Build a `VarMeta` from a snapshot's array node — both the on-disk
/// `zarr.json` (parsed via zarrs's `ArrayMetadata`) and the
/// pre-projected snapshot fields (`shape`, `dimension_names`).
///
/// The resulting `Arc<Array>` is constructed via
/// `Array::new_with_metadata` which is synchronous and does no I/O.
fn build_var_meta_from_snapshot(
    snap: &icechunk::format::snapshot::NodeSnapshot,
    array_path: &str,
    store: AsyncReadableListableStorage,
) -> Result<VarMeta> {
    let metadata: ArrayMetadata = serde_json::from_slice(&snap.user_data).map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to parse array zarr.json at {array_path}: {err}"
        ))
    })?;

    let array = Array::new_with_metadata(store, array_path, metadata).map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to construct Array from snapshot for {array_path}: {err}"
        ))
    })?;

    let name = array_path
        .rsplit_once('/')
        .map_or_else(|| array_path.to_string(), |(_, last)| last.to_string());

    let dims = array.dimension_names().as_ref().map_or_else(
        || {
            (0..array.shape().len())
                .map(|i| format!("dim_{i}"))
                .collect()
        },
        |names| {
            names
                .iter()
                .enumerate()
                .map(|(i, n)| n.clone().unwrap_or_else(|| format!("dim_{i}")))
                .collect()
        },
    );

    let dtype = zarrs_dtype_to_numpy_str(array.data_type());
    let shape = array.shape().to_vec();
    let attrs = clone_attrs(array.attributes());

    Ok(VarMeta {
        name,
        dims,
        dtype,
        shape,
        attrs,
        array: Arc::new(array),
        eager: None,
    })
}

/// Depth-first descent that records every group path beneath `path`
/// (inclusive). Each level's `Group::async_open` + child-listing happens
/// concurrently with siblings; the semaphore caps total in-flight work.
///
/// The result is in pre-order traversal order so that `from_dict`-style
/// consumers see parents before children — matters for xarray's
/// `DataTree.from_dict` which auto-creates intermediate nodes but works
/// best with a topologically sorted input.
///
/// The semaphore permit is released **before** recursing into children.
/// Holding a permit across the recursive `try_join_all` would deadlock at
/// any `max_concurrency` smaller than the tree depth — children fight the
/// parent for permits the parent has no intent to drop until children
/// return. The acquire/release window covers exactly the I/O that needs
/// bounding (`Group::async_open` + `async_child_group_paths`).
fn discover_paths<'a>(
    store: &'a AsyncReadableListableStorage,
    path: String,
    semaphore: &'a Arc<Semaphore>,
    glob: Option<&'a GlobPredicate>,
    out: &'a mut Vec<String>,
) -> futures::future::BoxFuture<'a, Result<()>> {
    Box::pin(async move {
        let child_paths = {
            let _permit = semaphore
                .acquire()
                .await
                .map_err(|_| RustytreeError::Other("walk semaphore closed unexpectedly".into()))?;

            let group = Group::async_open(store.clone(), &path)
                .await
                .map_err(|err| map_group_open_err(&path, " during walk", err))?;
            refuse_v2_group(&group, &path)?;

            group.async_child_group_paths().await.map_err(|err| {
                RustytreeError::Other(format!("failed to list child groups in {path}: {err}"))
            })?
        };
        // permit dropped here; safe to recurse.

        out.push(path);

        // Prune child subtrees the glob predicate proves can't match
        // anything. Conservative: when `glob` is `None` or the
        // predicate can't reason about the pattern, every child is
        // walked (false positives are safe — Python's
        // `_filter_by_glob` post-filter is authoritative).
        let child_strs: Vec<String> = child_paths
            .into_iter()
            .map(|p| p.to_string())
            .filter(|p| glob.is_none_or(|g| g.could_descendant_match(p)))
            .collect();
        let mut sub_results: Vec<Vec<String>> = try_join_all(child_strs.into_iter().map(|c| {
            let store = store.clone();
            let sem = Arc::clone(semaphore);
            async move {
                let mut sub = Vec::new();
                discover_paths(&store, c, &sem, glob, &mut sub).await?;
                Ok::<_, RustytreeError>(sub)
            }
        }))
        .await?;
        for sub in sub_results.drain(..) {
            out.extend(sub);
        }
        Ok(())
    })
}

/// Clone a `serde_json::Map` of attributes into a `BTreeMap`.
///
/// We use `BTreeMap` (not `HashMap`) so callers — and the Python dict the
/// `lib.rs` marshalling produces — see attrs in deterministic alphabetical
/// order rather than `HashMap`'s randomised iteration order.
fn clone_attrs(
    map: &serde_json::Map<String, serde_json::Value>,
) -> BTreeMap<String, serde_json::Value> {
    map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// Open one array and project its metadata into a `VarMeta`. The opened
/// array is kept alive in an `Arc` so `ZarrsArrayHandle` can read chunks
/// later without re-opening.
async fn open_array_meta(
    store: &AsyncReadableListableStorage,
    array_path: String,
) -> Result<VarMeta> {
    let array = Array::async_open(store.clone(), &array_path)
        .await
        .map_err(|err| {
            RustytreeError::Other(format!("failed to open array {array_path}: {err}"))
        })?;

    let name = array_path
        .rsplit_once('/')
        .map_or_else(|| array_path.clone(), |(_, last)| last.to_string());

    let dims = array.dimension_names().as_ref().map_or_else(
        || {
            (0..array.shape().len())
                .map(|i| format!("dim_{i}"))
                .collect()
        },
        |names| {
            // `DimensionName` is `Option<String>` — replace `None` with a
            // synthetic `dim_<i>` placeholder so xarray always has a name.
            names
                .iter()
                .enumerate()
                .map(|(i, n)| n.clone().unwrap_or_else(|| format!("dim_{i}")))
                .collect()
        },
    );

    let dtype = zarrs_dtype_to_numpy_str(array.data_type());
    let shape = array.shape().to_vec();
    let attrs = clone_attrs(array.attributes());

    Ok(VarMeta {
        name,
        dims,
        dtype,
        shape,
        attrs,
        array: Arc::new(array),
        eager: None,
    })
}

/// Decide whether a var's values should be pre-fetched during the walk
/// rather than deferred to xarray's lazy backend.
///
/// Triggers:
///   - **1-D self-named dim coord** (`var.dims == [var.name]`): xarray
///     promotes these into `Index` objects; index construction reads
///     the values, which would otherwise hit our lazy backend
///     once-per-coord-per-node. (CF time-likes are a related, formerly
///     eager-fetched case — see the comment in the function body, they
///     stay lazy today.)
///   - **`object`-dtype scalar or self-named 1-D coord** (vlen `string`,
///     and incidentally `Bytes`): xarray's `_contains_datetime_like_objects`
///     samples one element of *every* `object`-dtype variable at decode
///     time to rule out `cftime.datetime`, independently of the
///     trigger above. Scoped to scalars/self-named coords (not arbitrary
///     N-D object data vars) so an ordinary small string data variable
///     doesn't lose its dask laziness just because it's small.
///
/// Skip if total elements > `EAGER_FETCH_MAX_ELEMENTS` (1 M) for numeric
/// vars, or > `EAGER_FETCH_MAX_OBJECT_ELEMENTS` (4096) for `object`-dtype
/// vars — guards against accidentally pulling a multi-GB array that just
/// happens to match the heuristic. The object-dtype cap is coarse (count
/// only); the real byte-size bound is enforced post-retrieval in
/// `fetch_all_elements`.
///
/// `eager_coords=false` drops only the first trigger for numeric vars:
/// numeric self-named 1-D coords stay lazy, while the `object`-dtype
/// trigger is unaffected (xarray's CF decode would sample those at open
/// anyway). A fixed-width string coord (`<U`) is not `object`, so it
/// takes the numeric path: with `true` the fetch is attempted, but
/// `fetch_all_elements` has no fixed-width string arm, so it stays lazy
/// on either setting.
fn should_eager_fetch(var: &VarMeta, eager_coords: bool) -> bool {
    // `shape` is empty for 0-D scalars; `iter().product()` gives 1.
    let n_elements: u64 = if var.shape.is_empty() {
        1
    } else {
        var.shape.iter().product()
    };
    if var.dtype == "object" {
        if n_elements > EAGER_FETCH_MAX_OBJECT_ELEMENTS {
            return false;
        }
        return var.shape.is_empty() || is_self_named_1d(var);
    }
    if n_elements > EAGER_FETCH_MAX_ELEMENTS {
        return false;
    }
    // xarray's `_maybe_create_default_indexes` post-pass reads self-named
    // 1-D dim coords on every node to construct pandas Index objects.
    // Pre-fetching here turns N×serial into one bounded `try_join_all`
    // against the same tokio runtime. CF time-likes are NOT pre-fetched
    // anymore — the metadata-only patch in `backend.py` handles them
    // without reading any chunks.
    eager_coords && is_self_named_1d(var)
}

/// A var is a self-named 1-D dim coord when its only dimension shares its
/// name (e.g. `x` with `dims == ["x"]`) — the shape xarray's
/// `_maybe_create_default_indexes` promotes into an `Index`.
fn is_self_named_1d(var: &VarMeta) -> bool {
    var.dims.len() == 1 && var.dims[0] == var.name
}

/// Read the entire array's elements eagerly. Used by Phase C to
/// materialise small coord and string arrays so xarray's CF decoders and
/// `_contains_datetime_like_objects` sniff see resident numpy data instead
/// of triggering chunk reads through our lazy backend. Bounded by the same
/// semaphore the walk uses, so this can't stampede the underlying
/// `object_store` client.
async fn fetch_all_elements(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
) -> Result<EagerElements> {
    // The whole array, read by chunk index through the lazy path's
    // `read_selection`, so an unwritten chunk reads as `fill_value` here too
    // (issue #66) rather than failing the pre-fetch.
    let whole: Vec<(u64, u64)> = array.shape().iter().map(|&n| (0, n)).collect();
    // `String` is handled outside `for_each_supported_dtype!` (numeric-only,
    // `Vec<T: Copy>`-shaped) — same split `array.rs::read_string_subset`
    // already uses for the lazy path. Checked before the macro so `Bytes`
    // (also declared `object`, not implemented here) falls through cleanly
    // to the macro's `other` arm below with no I/O attempted.
    if array.data_type().is::<data_type::StringDataType>() {
        let strings: Vec<String> = read_selection::<String>(array, &whole)
            .await
            .map_err(|err| RustytreeError::Other(format!("eager fetch failed: {err}")))?;
        // Count cap (`should_eager_fetch`) is coarse; bound the actual
        // resident bytes here — a 4096-element array of multi-MB strings
        // would otherwise sail through the count check uncapped.
        let total_bytes: usize = strings.iter().map(String::len).sum();
        if total_bytes > EAGER_FETCH_MAX_OBJECT_BYTES {
            return Err(RustytreeError::Other(format!(
                "eager fetch: string payload {total_bytes} bytes exceeds \
                 {EAGER_FETCH_MAX_OBJECT_BYTES}-byte cap"
            )));
        }
        return Ok(EagerElements::Str(strings));
    }
    for_each_supported_dtype!(array.data_type(), T => {
        let elements: Vec<T> = read_selection::<T>(array, &whole)
            .await
            .map_err(|err| {
                RustytreeError::Other(format!("eager fetch failed: {err}"))
            })?;
        Ok(eager_from_vec(elements))
    }, other => {
        // Unsupported dtype (includes `Bytes`) — skip eagerly; the var
        // stays lazy. The caller treats this `Err` as "leave eager=None
        // and continue".
        let name = zarrs_dtype_zarr_name(other);
        Err(RustytreeError::Other(format!(
            "eager fetch: dtype {name} not yet supported"
        )))
    })
}

/// One eager-fetch task: source coords + the array to read.
type EagerTask = (
    usize,
    usize,
    Arc<Array<dyn AsyncReadableListableStorageTraits>>,
);

/// Run the eager fetch over every eligible (node, var) pair, in
/// parallel, and assign the results back into `nodes` in place.
async fn eager_phase(
    semaphore: &Arc<Semaphore>,
    nodes: &mut [NodeData],
    eager_coords: bool,
) -> Result<()> {
    // Build the work list while still holding `&nodes` immutably; we
    // assign results via (node_idx, var_idx) so the borrow doesn't
    // need to outlive the await points.
    let mut work: Vec<EagerTask> = Vec::new();
    for (ni, node) in nodes.iter().enumerate() {
        for (vi, var) in node.vars.iter().enumerate() {
            if should_eager_fetch(var, eager_coords) {
                work.push((ni, vi, var.array.clone()));
            }
        }
    }
    if work.is_empty() {
        return Ok(());
    }

    // Each task acquires a permit so total in-flight reads (across
    // discover_paths, open_single, and Phase C) stay bounded by
    // `max_concurrency`. The permit is held for the full read.
    let results = try_join_all(work.into_iter().map(|(ni, vi, array)| {
        let sem = Arc::clone(semaphore);
        async move {
            let _permit = sem
                .acquire()
                .await
                .map_err(|_| RustytreeError::Other("eager phase: semaphore closed".into()))?;
            // Best-effort: ANY error here (unsupported dtype, over the
            // object-dtype byte cap, a transient read failure, ...) just
            // means the var stays lazy — `Err(_)` doesn't distinguish
            // causes. The open call itself only fails on a genuine
            // semaphore/task-join error, not on a per-var fetch failure.
            match fetch_all_elements(&array).await {
                Ok(elements) => Ok::<_, RustytreeError>((ni, vi, Some(elements))),
                Err(_) => Ok::<_, RustytreeError>((ni, vi, None)),
            }
        }
    }))
    .await?;

    for (ni, vi, eager) in results {
        if let Some(eager) = eager {
            nodes[ni].vars[vi].eager = Some(eager);
        }
    }
    Ok(())
}

/// Wrap a typed `Vec<T>` in the matching `EagerElements` variant. The
/// dispatch is by Rust type, so the caller sees `EagerElements` without
/// having to inspect the original `DataType` again.
fn eager_from_vec<T: EagerElementType>(v: Vec<T>) -> EagerElements {
    T::wrap(v)
}

trait EagerElementType: Sized {
    fn wrap(v: Vec<Self>) -> EagerElements;
}

macro_rules! impl_eager_element {
    ($t:ty, $variant:ident) => {
        impl EagerElementType for $t {
            fn wrap(v: Vec<Self>) -> EagerElements {
                EagerElements::$variant(v)
            }
        }
    };
}

impl_eager_element!(bool, Bool);
impl_eager_element!(i8, I8);
impl_eager_element!(i16, I16);
impl_eager_element!(i32, I32);
impl_eager_element!(i64, I64);
impl_eager_element!(u8, U8);
impl_eager_element!(u16, U16);
impl_eager_element!(u32, U32);
impl_eager_element!(u64, U64);
impl_eager_element!(f32, F32);
impl_eager_element!(f64, F64);

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use super::{map_group_open_err, normalize_path, parent_of, should_eager_fetch};
    use crate::error::RustytreeError;
    use crate::node::VarMeta;
    use zarrs::array::{Array, ArrayMetadata};
    use zarrs::group::GroupCreateError;
    use zarrs_object_store::AsyncObjectStore;
    use zarrs_object_store::object_store::memory::InMemory;
    use zarrs_storage::{AsyncReadableListableStorage, StorageError};

    /// Build a `VarMeta` without I/O. `should_eager_fetch` reads only
    /// `name` / `dims` / `dtype` / `shape`, so the backing array is a
    /// throwaway 1-element float64 array over an empty in-memory store.
    fn var_meta(name: &str, dims: &[&str], dtype: &str, shape: &[u64]) -> VarMeta {
        let store: AsyncReadableListableStorage = Arc::new(AsyncObjectStore::new(InMemory::new()));
        let metadata: ArrayMetadata = serde_json::from_str(
            r#"{"zarr_format": 3, "node_type": "array", "shape": [1],
                "data_type": "float64",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
                "chunk_key_encoding": {"name": "default"},
                "fill_value": 0.0,
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}"#,
        )
        .expect("valid array metadata");
        let array = Array::new_with_metadata(store, "/a", metadata).expect("array builds");
        VarMeta {
            name: name.to_string(),
            dims: dims.iter().map(|d| (*d).to_string()).collect(),
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            attrs: BTreeMap::new(),
            array: Arc::new(array),
            eager: None,
        }
    }

    #[test]
    fn numeric_self_named_coord_follows_eager_coords() {
        let x = var_meta("x", &["x"], "float64", &[10]);
        assert!(should_eager_fetch(&x, true));
        assert!(!should_eager_fetch(&x, false));
    }

    #[test]
    fn object_vars_are_fetched_regardless_of_eager_coords() {
        let scalar = var_meta("sweep_mode", &[], "object", &[]);
        let coord = var_meta("label", &["label"], "object", &[4]);
        for eager_coords in [true, false] {
            assert!(should_eager_fetch(&scalar, eager_coords));
            assert!(should_eager_fetch(&coord, eager_coords));
        }
    }

    #[test]
    fn non_coord_numeric_vars_are_never_fetched() {
        let data = var_meta("temp", &["x"], "float64", &[10]);
        let scalar = var_meta("n", &[], "int64", &[]);
        for eager_coords in [true, false] {
            assert!(!should_eager_fetch(&data, eager_coords));
            assert!(!should_eager_fetch(&scalar, eager_coords));
        }
    }

    #[test]
    fn missing_metadata_maps_to_not_found() {
        // The one classification this diff makes: an absent group is
        // NotFound (→ PyKeyError), so vanilla stores match icechunk. The
        // `ctx` suffix must not leak into the NotFound message.
        let err = map_group_open_err("/g", " during walk", GroupCreateError::MissingMetadata);
        assert!(matches!(err, RustytreeError::NotFound(_)));
        assert_eq!(err.to_string(), "not found: group /g not found in store");
    }

    #[test]
    fn other_group_errors_stay_other() {
        // Anything that is NOT absence (storage/IO, corrupt metadata, ...)
        // must stay Other (→ PyRuntimeError) and carry the `ctx` suffix —
        // guards the two open sites from drifting into calling a real
        // failure "not found".
        let err = map_group_open_err(
            "/g",
            " during walk",
            GroupCreateError::StorageError(StorageError::ReadOnly),
        );
        assert!(matches!(err, RustytreeError::Other(_)));
        assert!(err.to_string().contains("during walk"));
    }

    #[test]
    fn normalize_path_handles_root_and_trailing_slash() {
        assert_eq!(normalize_path("/"), "/");
        assert_eq!(normalize_path("/foo"), "/foo");
        assert_eq!(normalize_path("/foo/"), "/foo");
        assert_eq!(normalize_path("/foo/bar"), "/foo/bar");
        assert_eq!(normalize_path("/foo/bar/"), "/foo/bar");
        assert_eq!(normalize_path(""), "/");
    }

    #[test]
    fn parent_of_root_and_descendants() {
        assert_eq!(parent_of("/"), "/");
        assert_eq!(parent_of("/foo"), "/");
        assert_eq!(parent_of("/foo/bar"), "/foo");
        assert_eq!(parent_of("/a/b/c"), "/a/b");
    }
}
