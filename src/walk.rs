//! Async metadata walk for Zarr v3 groups.
//!
//! Two stages:
//!   - [`walk_recursive`] is the public dispatcher. For icechunk inputs
//!     it routes to [`walk_icechunk_session_snapshot`] (the in-memory
//!     snapshot fast-path); for vanilla Zarr v3 it routes to the
//!     generic [`walk_with_ancestors`], which lists each group and builds every
//!     node from the metadata its parent's listing read (#177), or, below
//!     a start group with consolidated metadata, from that metadata alone
//!     (#199). With `recursive=false` it visits the one group. With
//!     `ancestors`, the walk of a group below the root also visits each of
//!     the group's ancestors for its arrays, in the same call (#200).
//!   - Phase C eager-fetch runs after either path produces `NodeData`.
//!
//! No chunk data is fetched at the metadata stage; the lazy chunk-read
//! path lands alongside the `BackendArray` adapter.

use std::collections::{BTreeMap, BTreeSet};
use std::iter::once;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use futures::future::try_join_all;
use icechunk::format::Path as IcePath;
use icechunk::format::snapshot::NodeData as IceNodeData;
use icechunk::session::Session;
use tokio::sync::{RwLock, Semaphore};
use zarrs::array::chunk_grid::{
    ChunkEdgeLengths, RectangularChunkGrid, RectangularChunkGridConfiguration,
    RectangularChunkGridDimensionConfiguration, RectilinearChunkGrid,
    RectilinearChunkGridConfiguration, RegularBoundedChunkGridConfiguration, RunLengthElement,
};
use zarrs::array::{
    AdditionalFieldUnsupportedError, Array, ArrayCreateError, ArrayError, ArrayMetadata,
    ArrayMetadataV3, data_type,
};
use zarrs::config::MetadataRetrieveVersion;
use zarrs::group::{Group, GroupCreateError, GroupMetadata};
use zarrs::metadata::v3::AdditionalFieldsV3;
use zarrs::node::{NodeCreateError, NodeMetadata, NodePath, meta_key_v3};
use zarrs::plugin::ExtensionAliasesV3;
use zarrs_storage::{
    AsyncReadableListableStorage, AsyncReadableListableStorageTraits, StorageError,
};

use crate::array::{
    codec_metadata_json, read_selection, zarrs_dtype_to_numpy_str, zarrs_dtype_zarr_name,
};
use crate::chunk_tasks::Decoder;
use crate::dtype_dispatch::for_each_supported_dtype;
use crate::error::{Result, RustytreeError};
use crate::glob::GlobPredicate;
use crate::node::{EagerElements, NodeData, VarMeta};
use crate::node_location::{
    At, Children, Consolidated, Cover, KnownChild, MAP_ROOT, Root, child_nodes, child_path,
    listed_child_nodes, locate, parsed, read_root,
};
use crate::store::WalkSource;

/// Cap on element count for eager pre-fetching numeric vars. Coords
/// larger than this stay lazy (CF time-likes stay lazy at any size) —
/// at 1 M elements an int64 coord is 8 MB, already a meaningful
/// cold-cache cost we don't want to pay unconditionally during open.
/// Tunable later if profiles say so.
const EAGER_FETCH_MAX_ELEMENTS: u64 = 1 << 20;

/// Coarse element-count cap for eager pre-fetching variable-length vars
/// (vlen `string` self-named coords, and `object`-dtype `bytes` vars, which
/// `fetch_all_elements` declines without I/O). Unlike the fixed-width numeric
/// cap above, per-element size for strings is unbounded, so this alone
/// doesn't bound memory — see [`EAGER_FETCH_MAX_OBJECT_BYTES`], the real
/// guard, enforced in `fetch_all_elements` after retrieval.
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
/// it never existed; at a descendant (only one its parent's consolidated
/// metadata named is opened, the others are built from the metadata the
/// listing read) it was named but has no metadata of its own, for which
/// "not found" is still the right report.
fn map_group_open_err(path: &str, ctx: &str, err: GroupCreateError) -> RustytreeError {
    match err {
        GroupCreateError::MissingMetadata => {
            RustytreeError::NotFound(group_not_found_message(path))
        }
        other => RustytreeError::Other(format!("failed to open group {path}{ctx}: {other}")),
    }
}

/// The [`RustytreeError::NotFound`] message for a group with no metadata.
/// The `s3://` open recognises its requested group's by this text, to add
/// the store's URL and key (`store::name_s3_not_found`).
pub(crate) fn group_not_found_message(path: &str) -> String {
    format!("group {path} not found in store")
}

/// The part of a `zarr.json` that tells an array from a group.
#[derive(serde::Deserialize)]
struct NodeKind {
    node_type: String,
}

/// Whether `err`, the failure to open a group of `store`, is that its
/// `zarr.json` holds an array (#191). zarrs reports metadata that does not
/// parse as a group's by its key alone, so the key is read again: one more
/// request, made only by an open that has failed. If that read fails too,
/// the answer is no and the caller reports `err` itself.
async fn is_array(store: &AsyncReadableListableStorage, err: &GroupCreateError) -> bool {
    let GroupCreateError::StorageError(StorageError::InvalidMetadata(key, _)) = err else {
        return false;
    };
    matches!(
        parsed::<NodeKind>(store, key.clone()).await,
        Ok(Some(kind)) if kind.node_type == "array"
    )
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

/// zarrs's check of the metadata `Group::async_open` read (private in
/// zarrs): Zarr v3 metadata may not hold an additional field marked
/// `must_understand`. A group built from metadata a listing read is checked
/// with it, so that it fails where `Group::async_open` would have.
///
/// This and [`validate_array_metadata`] copy zarrs's `validate_metadata` of
/// `Group` and `Array` as of zarrs 0.23.15: re-check them on every zarrs
/// bump. The test `nodes_built_from_a_listing_fail_as_their_open_would`
/// compares the walk with the open and is what notices a drift.
fn validate_group_metadata(metadata: &GroupMetadata) -> std::result::Result<(), GroupCreateError> {
    match metadata {
        GroupMetadata::V3(v3) => match unsupported_field(&v3.additional_fields) {
            Some(err) => Err(GroupCreateError::AdditionalFieldUnsupportedError(err)),
            None => Ok(()),
        },
        GroupMetadata::V2(_) => Ok(()),
    }
}

/// zarrs's check of the metadata `Array::async_open` read (private in
/// zarrs), as [`validate_group_metadata`] for groups. A copy of zarrs
/// 0.23.15's: re-check it on every zarrs bump (see
/// [`validate_group_metadata`]).
fn validate_array_metadata(metadata: &ArrayMetadata) -> std::result::Result<(), ArrayCreateError> {
    match metadata {
        ArrayMetadata::V3(v3) => match unsupported_field(&v3.additional_fields) {
            Some(err) => Err(ArrayCreateError::AdditionalFieldUnsupportedError(err)),
            None => Ok(()),
        },
        ArrayMetadata::V2(_) => Ok(()),
    }
}

/// The first additional field marked `must_understand`, in zarrs's order
/// (by name), as the error zarrs reports for it.
fn unsupported_field(fields: &AdditionalFieldsV3) -> Option<AdditionalFieldUnsupportedError> {
    fields
        .iter()
        .find(|(_, field)| field.must_understand())
        .map(|(name, field)| {
            AdditionalFieldUnsupportedError::new(name.clone(), field.as_value().clone())
        })
}

/// Open the group at `path`, reading its metadata, and refuse it if it is
/// Zarr v2 or an array ([`RustytreeError::GroupIsArray`]). `ctx` is the
/// suffix of [`map_group_open_err`].
async fn open_group(
    store: &AsyncReadableListableStorage,
    path: &str,
    ctx: &str,
) -> Result<VanillaGroup> {
    let (group_store, group_path) = locate(store, path);
    let group = match Group::async_open(Arc::clone(&group_store), group_path).await {
        Ok(group) => group,
        Err(err) if is_array(&group_store, &err).await => {
            return Err(RustytreeError::GroupIsArray(path.to_string()));
        }
        Err(err) => return Err(map_group_open_err(path, ctx, err)),
    };
    refuse_v2_group(&group, path)?;
    Ok(group)
}

/// The group at `path` built from `metadata`, which its parent's listing
/// read from the store or consolidated metadata gave: no request. It fails
/// as `Group::async_open` would have on the same metadata (the path, then
/// `must_understand` fields), and is refused if it is Zarr v2. `ctx` is the
/// suffix of [`map_group_open_err`].
fn group_from_metadata(
    store: &AsyncReadableListableStorage,
    path: &str,
    metadata: GroupMetadata,
    ctx: &str,
) -> Result<VanillaGroup> {
    let (group_store, group_path) = locate(store, path);
    let group = Group::new_with_metadata(group_store, group_path, metadata)
        .and_then(|group| validate_group_metadata(group.metadata()).map(|()| group))
        .map_err(|err| map_group_open_err(path, ctx, err))?;
    refuse_v2_group(&group, path)?;
    Ok(group)
}

/// The suffix of a walk's group-open errors ([`map_group_open_err`]): a
/// `recursive` walk's (`" during walk"`), or none for `recursive=false`.
fn walk_ctx(recursive: bool) -> &'static str {
    if recursive { " during walk" } else { "" }
}

/// A group opened by the vanilla walk.
type VanillaGroup = Group<dyn AsyncReadableListableStorageTraits>;

/// What a read of the store's root group found ([`Root`]), kept for the
/// other walks of one call of [`walk_recursive`] (#199, #200): an
/// `open_datatree(group=...)` walks the group's subtree and each of its
/// ancestors ([`walk_with_ancestors`]), and the root's `zarr.json` (on a
/// store with consolidated metadata, the part of the map the subtree's
/// [`Cover`] holds, which holds every ancestor's) is read by the first walk
/// that needs it and, when it is a Zarr v3 group, by no other, so that
/// every walk takes its nodes from the same map. A root that is not
/// (missing, unreadable, not a v3 group) is read again by the walk that
/// opens it, for its error. A walk the cover does not hold reads the root
/// again for itself.
type RootCell = tokio::sync::OnceCell<Root>;

/// A node of consolidated metadata: the map, shared, and the node in it.
type InMap = (Arc<Consolidated>, At);

/// What the earlier walks of a [`walk_with_ancestors`] read of the group a
/// walk starts at (#200): the group itself (`opened`), and a child group of
/// it (`known`, the group the walk before started at), which its listing
/// takes as read.
#[derive(Default)]
struct Earlier {
    opened: Option<VanillaGroup>,
    known: Option<KnownChild>,
}

/// Where the vanilla walk takes a group's metadata from, and so its
/// children's: the rules of zarr-python's open, which xarray's
/// `engine="zarr"` makes of the group it starts at (#199).
///
/// zarr-python trusts consolidated metadata wherever it finds it. When the
/// group a walk starts at has some (its own, or the root's, which holds
/// every descendant's), every node below it is taken from there, with no
/// request. Otherwise xarray reads each group below it from the store
/// (`Group.__getitem__` of the start group, which reads the group's
/// `zarr.json`). A group with consolidated metadata of its own takes its
/// arrays from it, and its child groups are named by it at every depth
/// (xarray's `_iter_zarr_groups` walks the groups that metadata built),
/// each read from the store.
enum Origin {
    /// The group the walk starts at, read from the store, unless an earlier
    /// walk `read` it. With `trust`, its consolidated metadata, if it has
    /// some, gives its whole subtree; else it is listed (xarray's
    /// `consolidated=False`).
    Start { trust: bool, read: Box<Earlier> },
    /// Named by the consolidated metadata of an ancestor the walk read from
    /// the store (`names`, the group's node there): read from the store
    /// too, or built from the metadata its parent's listing read (`listed`),
    /// with no second read; its arrays taken from its own consolidated
    /// metadata or a listing, its child groups named by its children in
    /// `names`.
    Named {
        names: InMap,
        listed: Option<GroupMetadata>,
    },
    /// Its metadata, read by its parent's listing (#177).
    Listed(GroupMetadata),
    /// Its node in the consolidated metadata of the group the walk starts at
    /// (or the root's): it and every node below it are taken from there.
    Consolidated(InMap),
}

/// How the walk starts at the group at `path`: as zarr-python's open does.
/// For a group below the root, it reads the root's `zarr.json` first (one
/// request, unless an earlier walk of the same open read it, see
/// [`RootCell`]); when the root holds consolidated metadata, the group and
/// every node below it are taken from there, a group it does not hold is
/// [`RustytreeError::NotInConsolidated`], and nothing else is read. Without
/// it, or with `trust` off (`consolidated=False`), the group itself is
/// read, as before #199. A `path` the root's metadata names as an array is
/// read too, so that its open reports it as before: unlike zarr-python,
/// which fails on it, the walk opens the group the store holds there, if
/// any.
async fn start(
    store: &AsyncReadableListableStorage,
    path: &str,
    trust: bool,
    recursive: bool,
    root: &RootCell,
) -> Result<Origin> {
    let relative = path.trim_matches('/');
    let read_store = Origin::Start {
        trust,
        read: Box::default(),
    };
    if !trust || relative.is_empty() {
        return Ok(read_store);
    }
    let read = |cover| async move {
        read_root(store, cover).await.map_err(|err| {
            RustytreeError::Other(format!(
                "failed to read the consolidated metadata of /: {err}"
            ))
        })
    };
    let cover = Cover::new(relative, recursive);
    let shared = root.get_or_try_init(|| read(cover.clone())).await?;
    let own;
    let root = if shared.cover.covers(relative, recursive) {
        shared
    } else {
        own = read(cover).await?;
        &own
    };
    let Some(map) = &root.map else {
        return Ok(read_store);
    };
    match map.find(relative) {
        Some(at) if matches!(map.metadata(at), Some(NodeMetadata::Group(_))) => {
            Ok(Origin::Consolidated((Arc::clone(map), at)))
        }
        Some(_) => Ok(read_store),
        None => Err(RustytreeError::NotInConsolidated(path.to_string())),
    }
}

/// A group the vanilla walk visits, with what its listing found: enough to
/// build its [`NodeData`] without reading any node's metadata again.
struct ListedGroup {
    path: String,
    attrs: BTreeMap<String, serde_json::Value>,
    /// Its child arrays, each with the metadata the listing or consolidated
    /// metadata gave.
    arrays: Arrays,
}

/// A group's child arrays, each with its path and metadata.
type Arrays = Vec<(String, ArrayMetadata)>;

/// The child arrays of the node `at` of `map`, the group at `path`, each
/// with its metadata.
fn map_arrays(path: &str, map: &Consolidated, at: At) -> Arrays {
    map.children(at, path)
        .filter_map(|(child, node)| match map.metadata(node) {
            Some(NodeMetadata::Array(metadata)) => Some((child, metadata.clone())),
            _ => None,
        })
        .collect()
}

/// The child groups of the node `at` of `map`, the group at `path`, each
/// with its node in `map`.
fn map_groups(path: &str, map: &Consolidated, at: At) -> Vec<(String, At)> {
    map.children(at, path)
        .filter(|&(_, node)| matches!(map.metadata(node), Some(NodeMetadata::Group(_))))
        .collect()
}

/// Refuse, with zarrs's error, a group whose children `map` names with a
/// name no node can have at its node `at` ([`Consolidated::refused`]). An
/// ancestor's walk ([`Cover::is_ancestor`]) does not: it leaves such a key
/// out, as the open of the group below it never reaches it (`lenient`).
fn refuse(path: &str, map: &Consolidated, at: At, recursive: bool) -> Result<()> {
    map.refused(at)
        .map_err(|err| children_err(path, recursive, err))
}

/// The error of a group whose children could not be taken, as a listing's
/// (`visit`'s texts).
fn children_err(path: &str, recursive: bool, err: impl std::fmt::Display) -> RustytreeError {
    let what = if recursive { "child groups" } else { "arrays" };
    RustytreeError::Other(format!("failed to list {what} in {path}: {err}"))
}

/// The group at `path`, the node `at` of `map`, built from the map with no
/// request, with its arrays and, for a `recursive` walk, its child groups'
/// nodes (`lenient`: see [`refuse`]).
fn from_map(
    store: &AsyncReadableListableStorage,
    path: String,
    map: &Consolidated,
    at: At,
    recursive: bool,
    lenient: bool,
) -> Result<(ListedGroup, Vec<(String, At)>)> {
    let ctx = walk_ctx(recursive);
    let Some(NodeMetadata::Group(metadata)) = map.metadata(at) else {
        return Err(RustytreeError::Other(format!(
            "consolidated metadata names {path} as a group and holds no group there"
        )));
    };
    let group = group_from_metadata(store, &path, metadata.clone(), ctx)?;
    let (arrays, groups) = map_children(&path, map, at, recursive, lenient)?;
    Ok((ListedGroup::new(path, &group, arrays), groups))
}

/// The children of the node `at` of `map`, the group at `path`: its arrays
/// and, for a `recursive` walk, its child groups' nodes (`lenient`: see
/// [`map_arrays`]).
fn map_children(
    path: &str,
    map: &Consolidated,
    at: At,
    recursive: bool,
    lenient: bool,
) -> Result<(Arrays, Vec<(String, At)>)> {
    if !lenient {
        refuse(path, map, at, recursive)?;
    }
    let arrays = map_arrays(path, map, at);
    let groups = if recursive {
        map_groups(path, map, at)
    } else {
        Vec::new()
    };
    Ok((arrays, groups))
}

/// The group at `path` taken from `map` (its node `at`) and every group
/// below it there that `glob` may select, in pre-order, with no request
/// (#199). A loop, not a recursion: the depth of the map's tree is what one
/// `zarr.json` says, thousands of groups deep if it likes.
fn consolidated_subtree(
    store: &AsyncReadableListableStorage,
    path: String,
    (map, at): InMap,
    glob: Option<&GlobPredicate>,
    out: &mut Vec<ListedGroup>,
) -> Result<()> {
    let mut pending = vec![(path, at)];
    while let Some((path, at)) = pending.pop() {
        let (listed, groups) = from_map(store, path, &map, at, true, false)?;
        out.push(listed);
        // Reversed, so that the first child is taken next: pre-order.
        pending.extend(
            groups
                .into_iter()
                .rev()
                .filter(|(child, _)| glob.is_none_or(|g| g.could_descendant_match(child))),
        );
    }
    Ok(())
}

/// The children a listing found, each child group taken from the metadata
/// the listing read (#177).
fn split_listing(nodes: Vec<(String, NodeMetadata)>) -> (Arrays, Vec<(String, GroupMetadata)>) {
    let mut arrays = Vec::new();
    let mut groups = Vec::new();
    for (child, metadata) in nodes {
        match metadata {
            NodeMetadata::Array(metadata) => arrays.push((child, metadata)),
            NodeMetadata::Group(metadata) => groups.push((child, metadata)),
        }
    }
    (arrays, groups)
}

impl ListedGroup {
    fn new(path: String, group: &VanillaGroup, arrays: Arrays) -> Self {
        Self {
            path,
            attrs: clone_attrs(group.attributes()),
            arrays,
        }
    }

    /// The group's [`NodeData`], with no request: each array is built from
    /// the metadata the listing read (#177) or consolidated metadata gave
    /// (#199). A Zarr v2 array is refused before any array is built.
    fn into_node(
        self,
        store: &AsyncReadableListableStorage,
        budget: &ChunkBudget,
    ) -> Result<NodeData> {
        if let Some((path, _)) = self
            .arrays
            .iter()
            .find(|(_, metadata)| matches!(metadata, ArrayMetadata::V2(_)))
        {
            return Err(RustytreeError::ZarrV2 {
                kind: "array",
                path: path.clone(),
            });
        }
        let vars = self
            .arrays
            .into_iter()
            .map(|(path, metadata)| array_from_metadata(store, path, metadata, budget))
            .collect::<Result<Vec<_>>>()?;
        Ok(NodeData {
            path: self.path,
            attrs: self.attrs,
            vars,
        })
    }
}

/// The child groups of the group at `path` that consolidated metadata names
/// at its node (`names`), for a recursive walk: each read from the store,
/// or built from the metadata `listed` holds for it (see
/// [`Origin::Named`]). The group is refused for a key there that no node
/// can have ([`refuse`]).
fn named(
    path: &str,
    (map, at): InMap,
    mut listed: BTreeMap<String, GroupMetadata>,
) -> Result<Vec<(String, Origin)>> {
    refuse(path, &map, at, true)?;
    Ok(map_groups(path, &map, at)
        .into_iter()
        .map(|(child, at)| {
            let listed = listed.remove(&child);
            let names = (Arc::clone(&map), at);
            (child, Origin::Named { names, listed })
        })
        .collect())
}

/// Visit the group at `path`: open or build it as `origin` says and find
/// its children, the arrays kept in the [`ListedGroup`] and the groups
/// returned with where to take each from (see [`Origin`]). A group is
/// listed only when it was read from the store (`Start`, `Named`) or by its
/// parent's listing (`Listed`) and has no consolidated metadata of its own,
/// or its own is not to be used (`consolidated=False`). The root group, when
/// an earlier walk of the same call read it ([`RootCell`]), is built from
/// that read; a start group whose metadata was read already, from it.
///
/// `recursive` picks the error texts of the walk (`" during walk"`, "child
/// groups") or of `recursive=false` (none, "arrays"), as before #199.
async fn visit(
    store: &AsyncReadableListableStorage,
    path: String,
    origin: Origin,
    recursive: bool,
    root: &RootCell,
) -> Result<(ListedGroup, Vec<(String, Origin)>)> {
    let ctx = walk_ctx(recursive);
    let listing_err = |err: NodeCreateError| children_err(&path, recursive, err);
    // An ancestor's walk within an open of a group below it takes its
    // arrays only, and leaves out a key of the map it cannot use.
    let lenient = !recursive && root.get().is_some_and(|root| root.cover.is_ancestor(&path));
    let (group, children, names) = match origin {
        Origin::Consolidated((map, at)) => {
            let (listed, groups) = from_map(store, path, &map, at, recursive, lenient)?;
            return Ok((listed, consolidated(&map, groups)));
        }
        Origin::Start { trust, mut read } => {
            let cached = match root.get() {
                Some(Root {
                    group: Some(metadata),
                    map,
                    cover,
                }) if path == "/" && cover.covers(&path, recursive) => {
                    Some((metadata.clone(), map.clone()))
                }
                _ => None,
            };
            let (group, children) = if let Some((metadata, map)) = cached {
                // The root, as an earlier walk of the open read it.
                let group = group_from_metadata(store, &path, metadata, ctx)?;
                (group, map.filter(|_| trust).map(Children::Consolidated))
            } else {
                let group = match read.opened.take() {
                    Some(group) => group,
                    None => open_group(store, &path, ctx).await?,
                };
                let children = if trust {
                    Some(
                        child_nodes(store, &path, &group, read.known.take())
                            .await
                            .map_err(listing_err)?,
                    )
                } else {
                    None
                };
                (group, children)
            };
            let children = match children {
                // The start group's own consolidated metadata: every node
                // below it is taken from there.
                Some(Children::Consolidated(map)) => {
                    let (arrays, groups) = map_children(&path, &map, MAP_ROOT, recursive, lenient)?;
                    let groups = consolidated(&map, groups);
                    return Ok((ListedGroup::new(path, &group, arrays), groups));
                }
                Some(children) => children,
                // xarray's `consolidated=False` drops the start group's own
                // consolidated metadata, and only that group's.
                None => Children::Listed(
                    listed_child_nodes(store, &path, read.known.take())
                        .await
                        .map_err(listing_err)?,
                ),
            };
            (group, children, None)
        }
        Origin::Listed(metadata) => {
            let group = group_from_metadata(store, &path, metadata, ctx)?;
            let children = child_nodes(store, &path, &group, None)
                .await
                .map_err(listing_err)?;
            (group, children, None)
        }
        Origin::Named { names, listed } => {
            let group = match listed {
                Some(metadata) => group_from_metadata(store, &path, metadata, ctx)?,
                None => open_group(store, &path, ctx).await?,
            };
            let children = child_nodes(store, &path, &group, None)
                .await
                .map_err(listing_err)?;
            (group, children, Some(names))
        }
    };
    // Its arrays from its own consolidated metadata, else from its listing;
    // its child groups likewise, unless an ancestor's consolidated metadata
    // named this group: then they are the groups that metadata names, each
    // built from the metadata its listing read, if it did.
    let (arrays, groups) = match children {
        Children::Consolidated(map) => {
            if !lenient {
                refuse(&path, &map, MAP_ROOT, recursive)?;
            }
            let arrays = map_arrays(&path, &map, MAP_ROOT);
            let groups = if recursive {
                let names = names.unwrap_or((map, MAP_ROOT));
                named(&path, names, BTreeMap::new())?
            } else {
                Vec::new()
            };
            (arrays, groups)
        }
        Children::Listed(nodes) => {
            let (arrays, groups) = split_listing(nodes);
            let groups = match names {
                Some(names) => named(&path, names, groups.into_iter().collect())?,
                None => groups
                    .into_iter()
                    .map(|(child, metadata)| (child, Origin::Listed(metadata)))
                    .collect(),
            };
            (arrays, groups)
        }
    };
    Ok((ListedGroup::new(path, &group, arrays), groups))
}

/// Child groups taken from consolidated metadata, with every node below.
fn consolidated(map: &Arc<Consolidated>, groups: Vec<(String, At)>) -> Vec<(String, Origin)> {
    groups
        .into_iter()
        .map(|(child, at)| (child, Origin::Consolidated((Arc::clone(map), at))))
        .collect()
}

/// Recursively walk every descendant group starting at `root_path` and
/// return one [`NodeData`] per group, root first.
///
/// On a vanilla store, discovery and the build of the nodes are split into
/// two phases:
///   1. Walk the group tree from `root_path`, listing every descendant
///      group. The walk is async and parallel; concurrent listings (and
///      group opens) are gated by `max_concurrency`. A listing reads each
///      child's metadata, which is kept. Where the start group has
///      consolidated metadata, nothing is listed or read: every node comes
///      from it (#199, see [`Origin`]).
///   2. Build every group's arrays, once every group is listed, from the
///      metadata the listing read or consolidated metadata gave, with no
///      request.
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
/// `consolidated` (default `true` at the Python boundary) is xarray's
/// `consolidated` of a plain store: with `false` the start group's
/// consolidated metadata is not used and the root's is not read (see
/// [`start`]). An icechunk walk has none and ignores it.
///
/// `glob` (optional) is a conservative prefix predicate compiled
/// from the user's glob pattern. When provided, both walkers prune
/// subtrees that cannot match — saving the listing of every group in
/// them on vanilla and `Array::new_with_metadata` work on icechunk. The
/// Python `_filter_by_glob` post-filter is the source of truth for
/// matching, so this predicate is purely an optimisation.
///
/// `eager_coords` (default `true` at the Python boundary) controls
/// whether Phase C pre-fetches 1-D self-named dim coords (numeric, and
/// vlen `string` within their element caps). With `false` they stay
/// lazy, and so does every vlen `string` var. Fixed-width string coords
/// (`<U`) are not pre-fetched on either setting. See
/// [`should_eager_fetch`].
///
/// `drop_variables` names vars Phase C never pre-fetches (xarray drops
/// them from every group). With a `glob`, Phase C also skips every group
/// the Python `_filter_by_glob` post-filter will drop (one that neither
/// matches the pattern nor is an ancestor of a match), since the walk's
/// conservative prune keeps some of those; see [`GlobPredicate::selects`].
///
/// `ancestors` also visits each ancestor of `root_path` for its arrays, as
/// a `recursive=false` walk of it would, in the same call (#200): the
/// nodes of `root_path`'s walk come first, then each ancestor's, closest
/// first. See [`walk_with_ancestors`] and [`walk_icechunk_with_ancestors`].
/// The call fails as those walks did, one call each: `root_path`'s walk,
/// then each ancestor's, closest first (the pre-fetch fails no walk: a
/// value it cannot read stays lazy).
///
/// A vanilla walk reads the store's root `zarr.json` at most once per call
/// ([`RootCell`]), for every walk of the call.
///
/// Every array the call builds, the ancestors' too, draws on one
/// [`ChunkBudget`] (#226).
///
/// With `RUSTYTREE_TIMING` set, prints the `walk (metadata)` and
/// `eager phase` spans (see [`crate::runtime::timing`]).
#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "the options of the Python open, passed through from `open_datatree`"
)]
pub(crate) async fn walk_recursive(
    source: WalkSource,
    root_path: &str,
    max_concurrency: Option<usize>,
    recursive: bool,
    consolidated: bool,
    ancestors: bool,
    glob: Option<&GlobPredicate>,
    eager_coords: bool,
    drop_variables: &BTreeSet<String>,
) -> Result<Vec<NodeData>> {
    let semaphore = Arc::new(Semaphore::new(max_concurrency.unwrap_or(32).max(1)));
    let budget = ChunkBudget::default();
    let walk_start = Instant::now();
    let mut nodes = match source {
        WalkSource::Icechunk(bundle) if ancestors => {
            walk_icechunk_with_ancestors(
                &bundle.session,
                &bundle.store,
                root_path,
                recursive,
                glob,
                &budget,
            )
            .await?
        }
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
                &budget,
            )
            .await?
        }
        WalkSource::Vanilla(store) => {
            walk_with_ancestors(
                &store,
                root_path,
                &semaphore,
                recursive,
                consolidated,
                ancestors,
                glob,
                &RootCell::default(),
                &budget,
            )
            .await?
        }
    };
    crate::runtime::timing("walk (metadata)", walk_start);

    // Phase C: eager-fetch values for vars that xarray's Index
    // construction will read anyway (1-D self-named dim coords, unless
    // `eager_coords` is false; CF time-likes stay lazy). Doing it here in
    // parallel turns hundreds of serialised lazy-backend reads into one
    // bounded `try_join_all` against the same tokio runtime. See
    // `should_eager_fetch` for the predicate. Groups the glob post-filter
    // drops are left out.
    let selected = glob.map(|g| g.selects(nodes.iter().map(|n| n.path.as_str())));
    let eager_start = Instant::now();
    eager_phase(
        &semaphore,
        &mut nodes,
        eager_coords,
        drop_variables,
        selected.as_ref(),
    )
    .await?;
    crate::runtime::timing("eager phase", eager_start);

    Ok(nodes)
}

/// Generic zarrs-based walker for vanilla Zarr v3 stores. Finds where to
/// start ([`start`]), lists every descendant group ([`discover_groups`]),
/// then builds each group's arrays ([`ListedGroup::into_node`]). When the
/// start group has consolidated metadata (its own, or the root's), every
/// node is taken from it and nothing else is read (#199). Otherwise each
/// node's metadata is read once: the start group's by its open, every other
/// node's by its parent's listing, or by its own open when an ancestor's
/// consolidated metadata named it and no listing read it. The root's
/// `zarr.json` is read once for every walk handed the same `root` (see
/// [`RootCell`]). With `recursive=false` only `root_path` itself is visited.
///
/// Every group the walk visits and every array it lists is checked for Zarr
/// v2 metadata, which raises [`RustytreeError::ZarrV2`] before any chunk is
/// read. The checks inspect metadata zarrs has already read, so a v3 store
/// costs no extra request.
///
/// With `ancestors`, each ancestor of `root_path` is walked too, for its
/// arrays, closest first, as a `recursive=false` walk of it gives them, in
/// one call (#200): what an `open_datatree(group=...)` that merges its
/// ancestors' variables (`include_ancestor_coords`) opens. These are the
/// walks that open made before #200, one call each, in the same order, so
/// it fails where they failed, with the same error and requests: the
/// group's walk first, then each ancestor's.
///
/// One read is left out: on a store without consolidated metadata, an
/// ancestor's listing reads the metadata of each of its children, and the
/// child on the path to `root_path` is the group the walk before read
/// ([`read_start`]): its listing takes it as read ([`Earlier`]). So each
/// `zarr.json` is read once. The siblings of each group on the path are
/// read: a listing tells a group from an array only by its metadata, and
/// the ancestors' arrays are what the merge needs.
#[expect(
    clippy::too_many_arguments,
    reason = "a walk's options and the root read it shares (`walk_recursive`)"
)]
async fn walk_with_ancestors(
    store: &AsyncReadableListableStorage,
    root_path: &str,
    semaphore: &Arc<Semaphore>,
    recursive: bool,
    consolidated: bool,
    ancestors: bool,
    glob: Option<&GlobPredicate>,
    root: &RootCell,
    budget: &ChunkBudget,
) -> Result<Vec<NodeData>> {
    let paths = if ancestors {
        ancestors_of(root_path)
    } else {
        Vec::new()
    };
    let mut origin = start(store, root_path, consolidated, recursive, root).await?;
    let mut below = if paths.is_empty() {
        None
    } else {
        read_start(store, root_path, &mut origin, None, recursive).await?
    };
    let mut nodes = walk_from(
        store, root_path, origin, semaphore, recursive, glob, root, budget,
    )
    .await?;
    for ancestor in paths.into_iter().rev() {
        let mut origin = start(store, &ancestor, consolidated, false, root).await?;
        below = read_start(store, &ancestor, &mut origin, below, false).await?;
        nodes.extend(
            walk_from(
                store, &ancestor, origin, semaphore, false, None, root, budget,
            )
            .await?,
        );
    }
    Ok(nodes)
}

/// Ready the walk from the group at `path` that `origin` starts
/// ([`walk_with_ancestors`]): its listing is to take `known`, the group the
/// walk before started at, as read; the group itself is opened now, with
/// the request and error its visit would have made (see [`visit`]), and
/// returned as the known child of the next walk's listing. The root is left
/// to its visit, which builds it from the [`RootCell`] read: nothing lists
/// it. A group taken from consolidated metadata is not listed: nothing is
/// read and `known` is dropped.
async fn read_start(
    store: &AsyncReadableListableStorage,
    path: &str,
    origin: &mut Origin,
    known: Option<KnownChild>,
    recursive: bool,
) -> Result<Option<KnownChild>> {
    let Origin::Start { read, .. } = origin else {
        return Ok(None);
    };
    read.known = known;
    if path == "/" {
        return Ok(None);
    }
    let group = open_group(store, path, walk_ctx(recursive)).await?;
    let metadata = group.metadata().clone();
    read.opened = Some(group);
    Ok(Some((normalize_path(path), metadata)))
}

/// Each ancestor of the group at the absolute path `path`, from the root
/// down: `["/", "/a"]` for `/a/b`, none for the root.
fn ancestors_of(path: &str) -> Vec<String> {
    let mut ancestors = Vec::new();
    let mut group = "/".to_string();
    for name in path.split('/').filter(|name| !name.is_empty()) {
        let child = child_path(&group, name);
        ancestors.push(std::mem::replace(&mut group, child));
    }
    ancestors
}

/// The group whose walk failed with `err` in a [`walk_recursive`] of
/// `root_path` (with its `ancestors`): the ancestor `err` says is not
/// found, else `root_path`. The `s3://` open names the key of that group's
/// `zarr.json` in its not-found error ([`crate::store::name_s3_not_found`]),
/// as when each ancestor's walk was a call of its own.
pub(crate) fn failed_walk(err: &RustytreeError, root_path: &str, ancestors: bool) -> String {
    let missing = match err {
        RustytreeError::NotFound(message) if ancestors => ancestors_of(root_path)
            .into_iter()
            .find(|ancestor| *message == group_not_found_message(ancestor)),
        _ => None,
    };
    missing.unwrap_or_else(|| root_path.to_string())
}

/// The walk of [`walk_with_ancestors`] from the group at `root_path`, once
/// [`start`] has found where to take it from (`origin`).
#[expect(
    clippy::too_many_arguments,
    reason = "a walk's options and what the walks of one call share (`walk_with_ancestors`)"
)]
async fn walk_from(
    store: &AsyncReadableListableStorage,
    root_path: &str,
    origin: Origin,
    semaphore: &Arc<Semaphore>,
    recursive: bool,
    glob: Option<&GlobPredicate>,
    root: &RootCell,
    budget: &ChunkBudget,
) -> Result<Vec<NodeData>> {
    if !recursive {
        // The group and its arrays; its child groups are skipped.
        let (listed, _groups) = visit(store, root_path.to_string(), origin, false, root).await?;
        return Ok(vec![listed.into_node(store, budget)?]);
    }
    let mut groups = Vec::new();
    discover_groups(
        store,
        root_path.to_string(),
        origin,
        semaphore,
        glob,
        root,
        &mut groups,
    )
    .await?;

    // Every group's arrays, once every group is listed (so a listing error
    // is reported before a Zarr v2 array, as before #177), each built with
    // no request.
    groups
        .into_iter()
        .map(|group| group.into_node(store, budget))
        .collect()
}

/// [`walk_icechunk_session_snapshot`] of the group at `root_path`, then of
/// each of its ancestors with `recursive=false`, closest first, on the same
/// session (#200): what [`walk_with_ancestors`] gives on a plain store.
/// The walks are those the Python open made, one per call, before #200,
/// in the same order, with the same errors; the session
/// is now built once for all of them, which on a local repository path
/// saves a build (and a read of the snapshot) per ancestor. An ancestor
/// walk is made only when the walks before it found their group: without
/// it the Python open raises `KeyError` naming the missing group, as when
/// the walks were its own.
async fn walk_icechunk_with_ancestors(
    session: &Arc<RwLock<Session>>,
    store: &AsyncReadableListableStorage,
    root_path: &str,
    recursive: bool,
    glob: Option<&GlobPredicate>,
    budget: &ChunkBudget,
) -> Result<Vec<NodeData>> {
    let mut nodes =
        walk_icechunk_session_snapshot(session, store, root_path, recursive, glob, budget).await?;
    let group = normalize_path(root_path);
    if !nodes.iter().any(|node| node.path == group) {
        return Ok(nodes);
    }
    for ancestor in ancestors_of(&group).iter().rev() {
        let found =
            walk_icechunk_session_snapshot(session, store, ancestor, false, None, budget).await?;
        if found.is_empty() {
            break;
        }
        nodes.extend(found);
    }
    Ok(nodes)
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
    budget: &ChunkBudget,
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
    // icechunk's `list_nodes` always returns the full subtree (from the
    // snapshot, fetched on a new session's first call and in memory on a
    // cached one), so we filter at construction time — the win is
    // skipping the CPU-bound `Array::new_with_metadata` for nodes we'd
    // otherwise drop. A group is kept, and an array kept with its parent
    // group, when `keeps_group` holds for that group's path:
    //   - `recursive=true`: the root group or a descendant of it
    //     (`in_subtree`). On a writable session, icechunk 2.5's
    //     `list_nodes` also returns every uncommitted node of the session
    //     wherever it lies (`updated_nodes` chains the change set's new
    //     nodes without a parent filter; its own callers filter them), so
    //     a `group=` walk would otherwise keep new groups outside the root
    //     and fail on a new array whose parent group is outside it (#178).
    //   - `recursive=false`: the root group itself.
    //   - `glob=Some(_)`: also a path that could be an ancestor of (or
    //     equal to) a glob match. Conservative bias: false positives are
    //     safe because Python's `_filter_by_glob` post-filter is
    //     authoritative.
    let root_normalized = normalize_path(root_path);
    let keeps_group = |group: &str| {
        (if recursive {
            in_subtree(group, &root_normalized)
        } else {
            group == root_normalized
        }) && glob.is_none_or(|g| g.could_descendant_match(group))
    };
    let mut groups: BTreeMap<String, NodeData> = BTreeMap::new();
    let mut arrays: Vec<icechunk::format::snapshot::NodeSnapshot> = Vec::new();
    for snap in snapshots {
        match &snap.node_data {
            IceNodeData::Group => {
                let path = ice_path_to_string(&snap.path);
                if !keeps_group(&path) {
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
                // `list_nodes(root)` also returns the node at `root`: an
                // array there, committed or not, is what `group=` names, or
                // the store's root node (#191).
                if array_path == root_normalized {
                    return Err(RustytreeError::GroupIsArray(array_path));
                }
                if !keeps_group(&parent_of(&array_path)) {
                    continue;
                }
                arrays.push(snap);
            }
        }
    }

    // Build VarMetas in parallel, one job per parent group.
    // `Array::new_with_metadata` is synchronous CPU work with no I/O
    // (codec/chunk-grid construction); for a tree of 1300+ arrays it is
    // the dominant cost of the fast-path. One job per array drowned in
    // scheduling overhead (μs of work per job vs μs of spawn cost), so
    // the jobs are batched by group. They run on the decode runtime
    // (`chunk_tasks`), at most one per logical CPU (and 16) at once:
    // its threads already exist or are started once per process. Run
    // as one `spawn_blocking` job per group instead, as before #137,
    // tokio's blocking pool started a thread for nearly every group (about
    // 240 threads in the process after an open of a 185-group tree).
    // Built inline on the calling thread instead, the walk of a local
    // 200-group tree of 1200 arrays took 14 to 17 ms against 6 to 9 ms
    // here (medians of 8 fresh processes on a 12-CPU laptop).
    let mut by_parent: BTreeMap<String, Vec<icechunk::format::snapshot::NodeSnapshot>> =
        BTreeMap::new();
    for snap in arrays {
        let array_path = ice_path_to_string(&snap.path);
        by_parent
            .entry(parent_of(&array_path))
            .or_default()
            .push(snap);
    }

    let decoder = Decoder::for_tasks(by_parent.len());
    let group_jobs: Vec<(String, Vec<VarMeta>)> =
        try_join_all(by_parent.into_iter().map(|(parent_path, snaps)| {
            let store = store.clone();
            let budget = budget.clone();
            decoder.run(move || -> Result<(String, Vec<VarMeta>)> {
                let mut vars = Vec::with_capacity(snaps.len());
                for snap in snaps {
                    let array_path = ice_path_to_string(&snap.path);
                    vars.push(build_var_meta_from_snapshot(
                        &snap,
                        &array_path,
                        &store,
                        &budget,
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

/// Whether the absolute, normalised `path` is `root` or a descendant of
/// it, by whole path segments: `/ab` is not under `/a`. The rule icechunk's
/// own snapshot iterator applies to the nodes under a group, and the one
/// `_in_subtree` applies in Python.
fn in_subtree(path: &str, root: &str) -> bool {
    root == "/"
        || path
            .strip_prefix(root)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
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
    store: &AsyncReadableListableStorage,
    budget: &ChunkBudget,
) -> Result<VarMeta> {
    let metadata: ArrayMetadata = serde_json::from_slice(&snap.user_data).map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to parse array zarr.json at {array_path}: {err}"
        ))
    })?;
    budget.admit(&metadata, array_path)?;

    let (array_store, at) = locate(store, array_path);
    let array = Array::new_with_metadata(array_store, at, metadata).map_err(|err| {
        RustytreeError::Other(format!(
            "icechunk: failed to construct Array from snapshot for {array_path}: {err}"
        ))
    })?;
    var_meta_of(array_path.to_string(), array)
}

/// The signature of an array: its `NumPy` dtype, dimension names and
/// attributes as one JSON array, then a NUL, then its codec setup as
/// [`codec_metadata_json`] spells it (JSON escapes every control character,
/// so the NUL cannot occur in either part and the split is unambiguous).
///
/// It holds everything the Python side reads from an array's metadata to set
/// up its variable and decode it, apart from the name, the shape and the
/// chunk shape, which it reads per array: the dtypes (`dtype`, and
/// `read_dtype`, which follows from the stored data type in the codec
/// setup), the decoded `_FillValue` (attributes and dtype), the codec keys
/// of `encoding` (codec setup) and everything xarray's CF decoding reads
/// (attributes, dtype, dimension names). A sharded array on a `regular` grid
/// keeps its shard shape in the codec setup, which `shards` is read from.
/// `None` when the codec setup cannot
/// be described: Zarr v2 metadata, or a setup that does not serialise.
fn var_signature(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    dtype: &str,
    dims: &[String],
    attrs: &BTreeMap<String, serde_json::Value>,
) -> Option<String> {
    let ArrayMetadata::V3(metadata) = array.metadata() else {
        return None;
    };
    let codecs = codec_metadata_json(metadata).ok()?;
    let head = serde_json::to_string(&(dtype, dims, attrs)).ok()?;
    Some(format!("{head}\u{0}{codecs}"))
}

/// Depth-first descent that lists every group beneath `path` (inclusive).
/// Each level's child-listing happens concurrently with siblings; the
/// semaphore caps total in-flight work.
///
/// Each node's metadata is read at most once (#177), and not at all below
/// a start group with consolidated metadata (#199): `origin` says where the
/// group's metadata, and its children's, come from ([`visit`]).
///
/// A subtree taken from consolidated metadata is built in a loop
/// ([`consolidated_subtree`]); the descent recurses only through groups it
/// reads from the store, as deep as the store's own tree.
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
/// bounding (the group's open, if any, and its listing, if any).
fn discover_groups<'a>(
    store: &'a AsyncReadableListableStorage,
    path: String,
    origin: Origin,
    semaphore: &'a Arc<Semaphore>,
    glob: Option<&'a GlobPredicate>,
    root: &'a RootCell,
    out: &'a mut Vec<ListedGroup>,
) -> futures::future::BoxFuture<'a, Result<()>> {
    Box::pin(async move {
        if let Origin::Consolidated(node) = origin {
            // No request below here: the subtree is built in a loop, not by
            // a future per level (see `consolidated_subtree`).
            return consolidated_subtree(store, path, node, glob, out);
        }
        let (listed, child_groups) = {
            let _permit = semaphore
                .acquire()
                .await
                .map_err(|_| RustytreeError::Other("walk semaphore closed unexpectedly".into()))?;
            visit(store, path, origin, true, root).await?
        };
        // permit dropped here; safe to recurse.
        out.push(listed);

        // Prune child subtrees the glob predicate proves can't match
        // anything. Conservative: when `glob` is `None` or the
        // predicate can't reason about the pattern, every child is
        // walked (false positives are safe — Python's
        // `_filter_by_glob` post-filter is authoritative).
        let child_groups = child_groups
            .into_iter()
            .filter(|(child, _)| glob.is_none_or(|g| g.could_descendant_match(child)));
        let sub_results: Vec<Vec<ListedGroup>> =
            try_join_all(child_groups.map(|(child, origin)| async move {
                let mut sub = Vec::new();
                discover_groups(store, child, origin, semaphore, glob, root, &mut sub).await?;
                Ok::<_, RustytreeError>(sub)
            }))
            .await?;
        out.extend(sub_results.into_iter().flatten());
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

/// Build one array from `metadata`, which its group's listing read from the
/// store or consolidated metadata gave, with no request, and project it
/// into a `VarMeta`. It fails as
/// `Array::async_open` would have on the same metadata, with the same
/// error: the path is checked first, then `must_understand` fields, then
/// the array is built, if its chunk grid and `budget` allow it.
fn array_from_metadata(
    store: &AsyncReadableListableStorage,
    array_path: String,
    metadata: ArrayMetadata,
    budget: &ChunkBudget,
) -> Result<VarMeta> {
    let (array_store, at) = locate(store, &array_path);
    NodePath::new(at)
        .map_err(ArrayCreateError::from)
        .and_then(|_| validate_array_metadata(&metadata))
        .map_err(|err| array_open_err(&array_path, &err))?;
    budget.admit(&metadata, &array_path)?;
    let array = Array::new_with_metadata(array_store, at, metadata)
        .map_err(|err| array_open_err(&array_path, &err))?;
    var_meta_of(array_path, array)
}

/// The error an open raises for the array at `path` (its absolute path in
/// the store), whose chunk grid is refused.
fn chunk_grid_err(path: &str, refusal: GridRefusal) -> RustytreeError {
    RustytreeError::ChunkGrid {
        path: path.to_string(),
        refusal,
    }
}

/// Open the array at `path` of `store` as zarrs's `Array::async_open` does,
/// with its chunk grid checked ([`check_chunk_grid`]) before zarrs builds
/// it: `zarr.json` read and parsed as zarrs reads it, its `must_understand`
/// fields checked, then the array built. Without `zarr.json`, zarrs opens
/// the array from Zarr v2 metadata alone, whose chunk grid is regular. A
/// failure of zarrs's is returned as `on_error` makes it; a refused grid as
/// [`RustytreeError::ChunkGrid`] naming `path`.
///
/// `store` and `at` are what [`locate`] gives for `path`.
pub(crate) async fn open_array(
    store: AsyncReadableListableStorage,
    at: &str,
    path: &str,
    on_error: impl Fn(ArrayCreateError) -> RustytreeError,
) -> Result<Array<dyn AsyncReadableListableStorageTraits>> {
    let key = meta_key_v3(&NodePath::new(at).map_err(|err| on_error(err.into()))?);
    let Some(metadata) = parsed::<ArrayMetadataV3>(&store, key)
        .await
        .map_err(|err| on_error(err.into()))?
    else {
        return Array::async_open_opt(store, at, &MetadataRetrieveVersion::V2)
            .await
            .map_err(on_error);
    };
    let metadata = ArrayMetadata::V3(metadata);
    validate_array_metadata(&metadata).map_err(&on_error)?;
    // One array: its own bound alone, with no budget to draw on.
    check_chunk_grid(&metadata).map_err(|refusal| chunk_grid_err(path, refusal))?;
    Array::new_with_metadata(store, at, metadata).map_err(on_error)
}

/// The error of an array the vanilla walk could not open.
fn array_open_err(array_path: &str, err: &ArrayCreateError) -> RustytreeError {
    RustytreeError::Other(format!("failed to open array {array_path}: {err}"))
}

/// The chunk sizes along each axis of `array`, from its chunk grid's
/// declaration, for a grid that declares chunks of different sizes
/// (`rectilinear`, and zarrs's `rectangular` and `zarrs.regular_bounded`);
/// `None` for a `regular` grid, which is reported by its chunk shape as
/// before, and for Zarr v2 metadata (which the walk refuses anyway). A grid
/// zarrs may come to know beyond these has its chunks listed one by one
/// ([`listed_chunk_sizes`]).
///
/// Each axis is read from its declaration in runs of equal chunks
/// ([`axis_chunk_sizes`]): an axis given by its edges (run-length encoded or
/// not) or declared uniform by one size, as a `rectilinear` scalar or every
/// axis of `zarrs.regular_bounded` is. It gets the size of each chunk,
/// clipped to the axis, without a chunk that starts at or past its end (a
/// `rectilinear` grid may declare edges beyond the shape): zarr-python's
/// `Array.write_chunk_sizes`, which `engine="zarr"` reports such a grid by
/// (#204). Where those sizes are regular in effect, the axis gets the first
/// of them alone, which compacts to the same value; no size if the axis is
/// empty. Nothing proportional to the number of chunks is built for such an
/// axis (#218).
fn grid_chunk_sizes(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
) -> std::result::Result<Option<Vec<Vec<u64>>>, Box<dyn std::error::Error + Send + Sync>> {
    let ArrayMetadata::V3(metadata) = array.metadata() else {
        return Ok(None);
    };
    let grid = &metadata.chunk_grid;
    let shape = array.shape();
    let sizes = match grid.name() {
        "regular" => return Ok(None),
        "rectilinear" => {
            let RectilinearChunkGridConfiguration::Inline { chunk_shapes } =
                grid.to_typed_configuration()?;
            std::iter::zip(&chunk_shapes, shape)
                .map(|(axis, &extent)| match axis {
                    ChunkEdgeLengths::Scalar(size) => {
                        axis_chunk_sizes(once(uniform(*size)), extent)
                    }
                    ChunkEdgeLengths::Varying(runs) => {
                        axis_chunk_sizes(runs.iter().map(declared_run), extent)
                    }
                })
                .collect()
        }
        "rectangular" => {
            let config: RectangularChunkGridConfiguration = grid.to_typed_configuration()?;
            std::iter::zip(&config.chunk_shape, shape)
                .map(|(axis, &extent)| match axis {
                    RectangularChunkGridDimensionConfiguration::Fixed(size) => {
                        axis_chunk_sizes(once(uniform(*size)), extent)
                    }
                    RectangularChunkGridDimensionConfiguration::Varying(edges) => {
                        axis_chunk_sizes(edges.iter().copied().map(edge_run), extent)
                    }
                })
                .collect()
        }
        "zarrs.regular_bounded" => {
            let config: RegularBoundedChunkGridConfiguration = grid.to_typed_configuration()?;
            std::iter::zip(&config.chunk_shape, shape)
                .map(|(&size, &extent)| axis_chunk_sizes(once(uniform(size)), extent))
                .collect()
        }
        _ => listed_chunk_sizes(array)?,
    };
    Ok(Some(sizes))
}

/// The size of each chunk along each axis of `array`, clipped to its shape,
/// up to the first chunk that starts at or past the end, asked of zarrs
/// chunk by chunk: one entry per chunk, however the grid declares them. For
/// a grid [`grid_chunk_sizes`] does not read the declaration of.
fn listed_chunk_sizes(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
) -> std::result::Result<Vec<Vec<u64>>, ArrayError> {
    let shape = array.shape();
    let mut indices = vec![0; shape.len()];
    let mut sizes = Vec::with_capacity(shape.len());
    for (axis, (&extent, &count)) in shape.iter().zip(array.chunk_grid_shape()).enumerate() {
        let mut axis_sizes = Vec::new();
        for chunk in 0..count {
            indices[axis] = chunk;
            let start = array.chunk_origin(&indices)?[axis];
            if start >= extent {
                break;
            }
            let len = array.chunk_shape(&indices)?[axis].get();
            axis_sizes.push(len.min(extent - start));
        }
        indices[axis] = 0;
        sizes.push(axis_sizes);
    }
    Ok(sizes)
}

/// A run of chunks along an axis: their size and how many there are.
type Run = (NonZeroU64, NonZeroU64);

/// The run of an axis declared uniform by `size`: as many chunks of that
/// size as the axis takes.
fn uniform(size: NonZeroU64) -> Run {
    (size, NonZeroU64::MAX)
}

/// The run of one edge.
fn edge_run(edge: NonZeroU64) -> Run {
    (edge, NonZeroU64::MIN)
}

/// The run of one run-length element of a `rectilinear` axis.
fn declared_run(element: &RunLengthElement) -> Run {
    match *element {
        RunLengthElement::Single(edge) => edge_run(edge),
        RunLengthElement::Repeated([edge, count]) => (edge, count),
    }
}

/// The chunk sizes of an axis of length `extent` declared by `runs`, as
/// [`grid_chunk_sizes`] reports them: each chunk's size clipped to the axis,
/// up to the first chunk that starts at or past its end, or the first size
/// alone where those sizes are regular in effect ([`regular_size`]). Takes
/// as long as the declaration has runs, plus the chunks of an axis that is
/// not regular in effect, whose every size is reported.
fn axis_chunk_sizes(runs: impl IntoIterator<Item = Run>, extent: u64) -> Vec<u64> {
    let clipped = clipped_runs(runs, extent);
    if let Some(size) = regular_size(&clipped) {
        return vec![size];
    }
    // Each count is at most the extent, and zarrs has listed as many chunks
    // of its own to build the grid, so the list fits in memory.
    let len = |count: u64| usize::try_from(count).unwrap_or(usize::MAX);
    let mut sizes = Vec::with_capacity(len(clipped.iter().map(|&(_, count)| count).sum()));
    sizes.extend(
        clipped
            .into_iter()
            .flat_map(|(size, count)| std::iter::repeat_n(size, len(count))),
    );
    sizes
}

/// The chunks of `runs` along an axis of length `extent`, clipped to it, up
/// to the first chunk that starts at or past its end, as `(size, count)`
/// runs with a count of at least one. Each run is split into its chunks but
/// the last, and that last one alone, the one the end may clip.
fn clipped_runs(runs: impl IntoIterator<Item = Run>, extent: u64) -> Vec<(u64, u64)> {
    let mut clipped = Vec::new();
    let mut left = extent;
    for (size, count) in runs {
        if left == 0 {
            break;
        }
        // The chunks of the run that start before the end (at least one):
        // every one but the last ends before it, so is whole.
        let within = count.get().min(left.div_ceil(size.get()));
        let whole = (within - 1) * size.get();
        let last = size.get().min(left - whole);
        if within > 1 {
            clipped.push((size.get(), within - 1));
        }
        clipped.push((last, 1));
        left -= whole + last;
    }
    clipped
}

/// The one size the chunks of `clipped` (as [`clipped_runs`] gives them,
/// the last chunk a run of its own) compact to: the first, if every chunk
/// but the last has that size and the last is no larger. This is the rule
/// of xarray's `_compact_chunk_sizes`, by which `engine="zarr"` reports a
/// dimension by one int, and which `_compact_chunk_sizes` in `backend.py`
/// mirrors. `None` for an empty axis.
fn regular_size(clipped: &[(u64, u64)]) -> Option<u64> {
    let (&(last, _), init) = clipped.split_last()?;
    let first = init.first().map_or(last, |&(size, _)| size);
    (init.iter().all(|&(size, _)| size == first) && last <= first).then_some(first)
}

/// The most chunks zarrs may list to build the chunk grid of one array,
/// along all its axes together: 2**25, 33,554,432 (#219).
///
/// zarrs builds a `rectilinear` or `rectangular` axis given by edges as a
/// list of every declared chunk (16 bytes each, after an 8-byte one per
/// chunk of a `rectilinear` axis while it expands the runs), whatever the
/// array's shape: a run of 2**40 chunks makes the allocation fail and the
/// process abort. A run of this many chunks of 1 opens in 0.37 to 0.38 s
/// with an 877 MB peak RSS, about 0.8 GB above the interpreter's own,
/// nearly all of it zarrs's list, on an array of shape `[10]` or
/// `[33554432]` alike. `engine="zarr"` (zarr-python, which also lists every
/// declared chunk) takes 24 to 26 s and 1.67 GB on `[10]`, and on
/// `[33554432]` is killed under a 2 GB cap (it opens it with 6 GB, in 36
/// to 38 s at 2.14 GB); it is killed under 2 GB on a run of 2**26 on
/// `[10]` too. Those are `open_datatree` in a fresh process under a
/// `systemd-run` memory cap without swap, three runs each, release build
/// (`.so` md5 `dd3dec72f0f37934679d338e1501bf44`), 12-thread Intel
/// i7-9750H, local disk. The largest grids known to be in use have about
/// 1e7 chunks along an axis (#221), under a third of the bound.
const MAX_LISTED_CHUNKS: u128 = 1 << 25;

/// The most chunks zarrs may list for all the arrays of one open together:
/// 2**25, 33,554,432, as many as for one (#226).
///
/// Arrays each within [`MAX_LISTED_CHUNKS`] add up. An array whose chunk
/// sizes are not regular in effect costs most: each size is also reported
/// to Python, as an `int` of its own past 256. The open of one such array
/// of 2**25 chunks (of 300, then 301) grew peak RSS by 2.3 GiB, of one and
/// a half by 3.2 GiB and of two by 4.3 GiB; of one or two arrays of 2**25
/// chunks regular in effect, by 0.8 and 1.3 GiB. Those are
/// `open_datatree`, the same to 1 MiB in three fresh processes each,
/// release build (`.so` md5 `01a6e0d7d07872bc82386d2aa9035ff9`), 12-thread
/// Intel i7-9750H, local disk. Two arrays were to open within 2 GB for a
/// budget of 2**26.
const MAX_LISTED_CHUNKS_PER_OPEN: u64 = 1 << 25;

/// What one call of [`walk_recursive`] may still have zarrs list (#226):
/// the chunks listed for the arrays built so far, against
/// [`MAX_LISTED_CHUNKS_PER_OPEN`]. An array draws on it before zarrs builds
/// it ([`ChunkBudget::admit`]), so the one that would cross it is refused
/// before its list is allocated.
///
/// A clone shares the count: the icechunk walk builds its groups on several
/// threads. Which array crosses the budget may then differ between opens
/// of the same store, but not whether one does: the counts add up to the
/// same total in any order.
#[derive(Clone)]
struct ChunkBudget {
    limit: u64,
    listed: Arc<AtomicU64>,
}

impl Default for ChunkBudget {
    fn default() -> Self {
        Self::new(MAX_LISTED_CHUNKS_PER_OPEN)
    }
}

impl ChunkBudget {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            listed: Arc::default(),
        }
    }

    /// Let zarrs build the array at `path` from `metadata`: its chunk grid
    /// passes [`check_chunk_grid`] and the chunks zarrs will list for it fit
    /// in the budget, which they are taken from.
    fn admit(&self, metadata: &ArrayMetadata, path: &str) -> Result<()> {
        check_chunk_grid(metadata)
            .and_then(|count| self.take(count))
            .map_err(|refusal| chunk_grid_err(path, refusal))
    }

    /// Count the `count` chunks zarrs is about to list for an array, or
    /// refuse it, counting nothing, if they would take the total over the
    /// limit. An array zarrs lists no chunk of always passes.
    fn take(&self, count: u64) -> std::result::Result<(), GridRefusal> {
        // Relaxed: the count is all the threads share.
        self.listed
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |listed| {
                listed
                    .checked_add(count)
                    .filter(|&total| total <= self.limit)
            })
            .map(drop)
            .map_err(|listed| GridRefusal::OverBudget {
                count,
                total: listed.saturating_add(count),
                budget: self.limit,
            })
    }
}

/// Why the chunk grid of an array is refused before zarrs builds it
/// ([`check_chunk_grid`], [`ChunkBudget::take`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum GridRefusal {
    /// zarrs would list more than [`MAX_LISTED_CHUNKS`] chunks: `count`
    /// along `axis`, `total` along the axes up to it.
    TooManyChunks {
        grid: &'static str,
        axis: usize,
        count: u128,
        total: u128,
    },
    /// The chunks declared along `axis` end past `u64::MAX`, where zarrs's
    /// chunk offsets wrap (or panic, in a debug build).
    EndsPastU64 { grid: &'static str, axis: usize },
    /// The array's `count` listed chunks would take those of its open to
    /// `total`, over the `budget` ([`ChunkBudget`]).
    OverBudget { count: u64, total: u64, budget: u64 },
}

impl std::fmt::Display for GridRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::TooManyChunks {
                grid,
                axis,
                count,
                total,
            } => {
                write!(
                    f,
                    "its {grid} chunk grid declares {count} chunks along axis {axis}"
                )?;
                if total != count {
                    write!(f, " and {total} along axes 0 to {axis}")?;
                }
                write!(
                    f,
                    ", more than the {MAX_LISTED_CHUNKS} chunks rustytree lets zarrs list for \
                     one array (zarrs lists every declared chunk when it opens the array)"
                )
            }
            Self::EndsPastU64 { grid, axis } => write!(
                f,
                "its {grid} chunk grid declares chunks along axis {axis} that end past {}, the \
                 largest offset zarrs can hold",
                u64::MAX
            ),
            Self::OverBudget {
                count,
                total,
                budget,
            } => write!(
                f,
                "its chunk grid declares {count} chunks, {total} with the arrays opened before \
                 it, more than the {budget} chunks rustytree lets zarrs list for all the arrays \
                 of one open (zarrs lists every declared chunk when it opens an array; `group=` \
                 opens fewer arrays, if they are in different groups)"
            ),
        }
    }
}

/// Refuse the chunk grid of `metadata` where zarrs could not build it
/// safely (#219), before it does: zarrs lists every chunk an axis given by
/// edges declares, run-length runs expanded, whatever the array's shape
/// (zarrs 0.23.15, `RectilinearChunkGrid::new` and
/// `RectangularChunkGrid::new`). A grid is refused if that list would hold
/// more than [`MAX_LISTED_CHUNKS`] chunks along its axes together, or if the
/// chunks declared along an axis end past `u64::MAX`.
///
/// Grids of the names zarrs builds those two from, aliases included; an
/// axis given by one size, and every other grid, are built without a list.
/// A configuration that does not parse passes, for zarrs to report as it
/// does. The check takes as long as the declaration has runs, with nothing
/// per declared chunk. Zarr v2 metadata has a regular grid.
///
/// Returns how many chunks zarrs will list: none for a grid built without a
/// list.
pub(crate) fn check_chunk_grid(metadata: &ArrayMetadata) -> std::result::Result<u64, GridRefusal> {
    let ArrayMetadata::V3(metadata) = metadata else {
        return Ok(0);
    };
    let grid = &metadata.chunk_grid;
    let name = grid.name();
    if RectilinearChunkGrid::matches_name_v3(name) {
        let Ok(config) = grid.to_typed_configuration::<RectilinearChunkGridConfiguration>() else {
            return Ok(0);
        };
        let RectilinearChunkGridConfiguration::Inline { chunk_shapes } = config;
        listed_chunks(
            "rectilinear",
            chunk_shapes.iter().map(|axis| match axis {
                ChunkEdgeLengths::Scalar(_) => None,
                ChunkEdgeLengths::Varying(runs) => Some(runs.iter().map(declared_run)),
            }),
        )
    } else if RectangularChunkGrid::matches_name_v3(name) {
        let Ok(config) = grid.to_typed_configuration::<RectangularChunkGridConfiguration>() else {
            return Ok(0);
        };
        listed_chunks(
            "rectangular",
            config.chunk_shape.iter().map(|axis| match axis {
                RectangularChunkGridDimensionConfiguration::Fixed(_) => None,
                RectangularChunkGridDimensionConfiguration::Varying(edges) => {
                    Some(edges.iter().copied().map(edge_run))
                }
            }),
        )
    } else {
        Ok(0)
    }
}

/// [`check_chunk_grid`] of a `grid` whose axes zarrs lists as `axes` give
/// them: the runs of an axis zarrs lists the chunks of, `None` for one it
/// does not. No sum can overflow: counts add up in a `u128` (it would take
/// 2**64 runs), and an axis's end is checked as it grows.
fn listed_chunks<R: IntoIterator<Item = Run>>(
    grid: &'static str,
    axes: impl IntoIterator<Item = Option<R>>,
) -> std::result::Result<u64, GridRefusal> {
    let mut total: u128 = 0;
    for (axis, runs) in axes.into_iter().enumerate() {
        let Some(runs) = runs else { continue };
        let mut count: u128 = 0;
        let mut end = Some(0u64);
        for (size, chunks) in runs {
            count += u128::from(chunks.get());
            end = end.and_then(|end| end.checked_add(size.get().checked_mul(chunks.get())?));
        }
        total += count;
        if total > MAX_LISTED_CHUNKS {
            return Err(GridRefusal::TooManyChunks {
                grid,
                axis,
                count,
                total,
            });
        }
        if end.is_none() {
            return Err(GridRefusal::EndsPastU64 { grid, axis });
        }
    }
    // At most `MAX_LISTED_CHUNKS`, as checked at each listed axis.
    Ok(u64::try_from(total).unwrap_or(u64::MAX))
}

/// Project an array's metadata into a `VarMeta`. The array is kept alive
/// in an `Arc` so `ZarrsArrayHandle` can read chunks later without
/// re-opening. Fails only if the chunk grid's configuration does not
/// parse, which zarrs has already parsed to build the array, or a grid
/// cannot list its chunks ([`grid_chunk_sizes`]).
fn var_meta_of(
    array_path: String,
    array: Array<dyn AsyncReadableListableStorageTraits>,
) -> Result<VarMeta> {
    let dims: Vec<String> = array.dimension_names().as_ref().map_or_else(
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
    let sig = var_signature(&array, &dtype, &dims, &attrs);
    let chunk_sizes = grid_chunk_sizes(&array)
        .map_err(|err| RustytreeError::Other(format!("chunk grid of array {array_path}: {err}")))?;

    Ok(VarMeta {
        path: array_path,
        dims,
        dtype,
        shape,
        attrs,
        array: Arc::new(array),
        eager: None,
        sig,
        chunk_sizes,
    })
}

/// Decide whether a var's values should be pre-fetched during the walk
/// rather than deferred to xarray's lazy backend.
///
/// The one trigger is a **1-D self-named dim coord**
/// (`var.dims == [var.name()]`), and only while `eager_coords` is true:
/// xarray promotes these into `Index` objects, and index construction
/// reads the values, which would otherwise hit our lazy backend
/// once-per-coord-per-node. (CF time-likes are a related, formerly
/// eager-fetched case — see the comment in the function body, they stay
/// lazy today.) With `eager_coords=false` (`lazy_indexes=True`) nothing
/// is pre-fetched for the index build.
///
/// A variable-length `string` var, decided from the stored data type
/// alone, follows the same rule: a self-named 1-D one is pre-fetched for
/// the default index build, and nothing else is. It is declared numpy-2
/// `StringDType`, not `object`, so xarray's open-time check for cftime
/// dates (which samples the first element of every `object`-dtype
/// variable) never reads it. A `bytes` var is still declared `object` and
/// keeps the older rule (scalar or self-named 1-D, on either setting),
/// though `fetch_all_elements` has no `bytes` arm and declines it without
/// I/O.
///
/// A var named in `drop_variables` is never pre-fetched: xarray drops it
/// from the Dataset, so its values would be fetched for nothing.
///
/// Skip if total elements > `EAGER_FETCH_MAX_ELEMENTS` (1 M) for numeric
/// vars, or > `EAGER_FETCH_MAX_OBJECT_ELEMENTS` (4096) for vlen `string`
/// and `bytes` vars — guards against accidentally pulling a multi-GB
/// array that just happens to match the heuristic. The variable-length
/// cap is coarse (count only); the real byte-size bound is enforced
/// post-retrieval in `fetch_all_elements`. A fixed-width string coord
/// (`<U`) takes the numeric path: with `eager_coords` true the fetch is
/// attempted, but `fetch_all_elements` has no fixed-width string arm, so
/// it stays lazy on either setting.
fn should_eager_fetch(
    var: &VarMeta,
    eager_coords: bool,
    drop_variables: &BTreeSet<String>,
) -> bool {
    if drop_variables.contains(var.name()) {
        return false;
    }
    // `shape` is empty for 0-D scalars; `iter().product()` gives 1.
    let n_elements: u64 = if var.shape.is_empty() {
        1
    } else {
        var.shape.iter().product()
    };
    if var.array.data_type().is::<data_type::StringDataType>() {
        return eager_coords
            && n_elements <= EAGER_FETCH_MAX_OBJECT_ELEMENTS
            && is_self_named_1d(var);
    }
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
    // against the same tokio runtime. A CF time variable that is not a
    // self-named 1-D coord is not pre-fetched: default time decoding passes
    // xarray
    // `CFDatetimeCoder(infer_dtype="metadata")` (`backend._time_decoding`),
    // which infers their dtype without reading any chunks.
    eager_coords && is_self_named_1d(var)
}

/// A var is a self-named 1-D dim coord when its only dimension shares its
/// name (e.g. `x` with `dims == ["x"]`) — the shape xarray's
/// `_maybe_create_default_indexes` promotes into an `Index`.
fn is_self_named_1d(var: &VarMeta) -> bool {
    var.dims.len() == 1 && var.dims[0] == var.name()
}

/// Read the entire array's elements eagerly. Used by Phase C to
/// materialise small self-named coords (numeric and vlen `string`) so
/// xarray's index construction sees resident numpy data instead of
/// triggering chunk reads through our lazy backend. Bounded by the same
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
    // (declared `object`, not implemented here) falls through cleanly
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
/// `selected`, when given, holds the only group paths whose vars are
/// eligible.
async fn eager_phase(
    semaphore: &Arc<Semaphore>,
    nodes: &mut [NodeData],
    eager_coords: bool,
    drop_variables: &BTreeSet<String>,
    selected: Option<&BTreeSet<String>>,
) -> Result<()> {
    // Build the work list while still holding `&nodes` immutably; we
    // assign results via (node_idx, var_idx) so the borrow doesn't
    // need to outlive the await points.
    let mut work: Vec<EagerTask> = Vec::new();
    for (ni, node) in nodes.iter().enumerate() {
        if selected.is_some_and(|paths| !paths.contains(&node.path)) {
            continue;
        }
        for (vi, var) in node.vars.iter().enumerate() {
            if should_eager_fetch(var, eager_coords, drop_variables) {
                work.push((ni, vi, var.array.clone()));
            }
        }
    }
    if work.is_empty() {
        return Ok(());
    }

    // Each task acquires a permit so at most `max_concurrency` pre-fetches
    // run at once (the same semaphore gates `discover_groups`; the build of
    // the arrays is not gated). The permit is held for the full read.
    let results = try_join_all(work.into_iter().map(|(ni, vi, array)| {
        let sem = Arc::clone(semaphore);
        async move {
            let _permit = sem
                .acquire()
                .await
                .map_err(|_| RustytreeError::Other("eager phase: semaphore closed".into()))?;
            // Best-effort: ANY error here (unsupported dtype, over the
            // string byte cap, a transient read failure, ...) just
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
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use super::{
        ChunkBudget, GridRefusal, MAX_LISTED_CHUNKS, RootCell, Run, ancestors_of, axis_chunk_sizes,
        check_chunk_grid, eager_phase, edge_run, failed_walk, grid_chunk_sizes,
        group_not_found_message, in_subtree, listed_chunk_sizes, map_group_open_err,
        normalize_path, open_array, open_group, parent_of, should_eager_fetch, uniform,
        var_signature, walk_icechunk_session_snapshot, walk_icechunk_with_ancestors,
        walk_recursive, walk_with_ancestors,
    };
    use crate::array::zarrs_dtype_to_numpy_str;
    use crate::error::RustytreeError;
    use crate::glob::GlobPredicate;
    use crate::node::{NodeData, VarMeta};
    use crate::store::WalkSource;
    use crate::test_support::{Recording, unique_temp_dir};
    use icechunk::Repository;
    use icechunk::repository::VersionInfo;
    use icechunk::session::Session;
    use icechunk::storage::new_local_filesystem_storage;
    use tokio::sync::RwLock;
    use tokio::sync::Semaphore;
    use zarrs::array::{Array, ArrayCreateError, ArrayMetadata};
    use zarrs::group::{Group, GroupCreateError};
    use zarrs_icechunk::AsyncIcechunkStore;
    use zarrs_object_store::AsyncObjectStore;
    use zarrs_object_store::object_store::memory::InMemory;
    use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
    use zarrs_storage::store::AsyncMemoryStore;
    use zarrs_storage::{
        AsyncReadableListableStorage, AsyncReadableListableStorageTraits,
        AsyncWritableStorageTraits, StorageError, StoreKey,
    };

    /// Zarr v3 array metadata for `data_type` (`"float64"`, `"string"`, ...)
    /// with one chunk covering `shape` and the given dimension names.
    fn array_metadata(data_type: &str, shape: &[u64], dims: &[&str]) -> ArrayMetadata {
        let (fill, codec) = match data_type {
            "string" => (r#""""#, r#"{"name": "vlen-utf8"}"#),
            "variable_length_bytes" => ("[]", r#"{"name": "vlen-bytes"}"#),
            _ => (
                "0",
                r#"{"name": "bytes", "configuration": {"endian": "little"}}"#,
            ),
        };
        serde_json::from_str(&format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": {shape:?},
                "data_type": "{data_type}",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": {shape:?}}}}},
                "chunk_key_encoding": {{"name": "default"}},
                "fill_value": {fill},
                "codecs": [{codec}],
                "dimension_names": {dims:?}}}"#
        ))
        .expect("valid array metadata")
    }

    /// Build a `VarMeta` without I/O, over an empty in-memory store, with
    /// the stored `data_type` and the `NumPy` dtype the walk derives from it.
    fn var_meta(name: &str, dims: &[&str], data_type: &str, shape: &[u64]) -> VarMeta {
        let store: AsyncReadableListableStorage = Arc::new(AsyncObjectStore::new(InMemory::new()));
        let metadata = array_metadata(data_type, shape, dims);
        let path = format!("/{name}");
        let array = Array::new_with_metadata(store, &path, metadata).expect("array builds");
        VarMeta {
            path,
            dims: dims.iter().map(|d| (*d).to_string()).collect(),
            dtype: zarrs_dtype_to_numpy_str(array.data_type()),
            shape: shape.to_vec(),
            attrs: BTreeMap::new(),
            array: Arc::new(array),
            eager: None,
            sig: None,
            chunk_sizes: None,
        }
    }

    fn no_drops() -> BTreeSet<String> {
        BTreeSet::new()
    }

    #[test]
    fn numeric_self_named_coord_follows_eager_coords() {
        let x = var_meta("x", &["x"], "float64", &[10]);
        assert!(should_eager_fetch(&x, true, &no_drops()));
        assert!(!should_eager_fetch(&x, false, &no_drops()));
    }

    #[test]
    fn vlen_string_self_named_coord_follows_eager_coords() {
        let coord = var_meta("label", &["label"], "string", &[4]);
        assert_eq!(coord.dtype, "T");
        assert!(should_eager_fetch(&coord, true, &no_drops()));
        assert!(!should_eager_fetch(&coord, false, &no_drops()));
    }

    #[test]
    fn vlen_string_scalars_and_data_vars_are_never_fetched() {
        let scalar = var_meta("mode", &[], "string", &[]);
        let data = var_meta("names", &["n"], "string", &[4]);
        for eager_coords in [true, false] {
            assert!(!should_eager_fetch(&scalar, eager_coords, &no_drops()));
            assert!(!should_eager_fetch(&data, eager_coords, &no_drops()));
        }
    }

    #[test]
    fn bytes_vars_keep_the_object_rule() {
        let scalar = var_meta("blob", &[], "variable_length_bytes", &[]);
        let coord = var_meta("key", &["key"], "variable_length_bytes", &[4]);
        assert_eq!(scalar.dtype, "object");
        for eager_coords in [true, false] {
            assert!(should_eager_fetch(&scalar, eager_coords, &no_drops()));
            assert!(should_eager_fetch(&coord, eager_coords, &no_drops()));
        }
    }

    #[test]
    fn non_coord_numeric_vars_are_never_fetched() {
        let data = var_meta("temp", &["x"], "float64", &[10]);
        let scalar = var_meta("n", &[], "int64", &[]);
        for eager_coords in [true, false] {
            assert!(!should_eager_fetch(&data, eager_coords, &no_drops()));
            assert!(!should_eager_fetch(&scalar, eager_coords, &no_drops()));
        }
    }

    #[test]
    fn dropped_vars_are_never_fetched() {
        let drops: BTreeSet<String> = ["x".to_string(), "label".to_string()].into();
        let x = var_meta("x", &["x"], "float64", &[10]);
        let label = var_meta("label", &["label"], "string", &[4]);
        let blob = var_meta("label", &[], "variable_length_bytes", &[]);
        for eager_coords in [true, false] {
            assert!(!should_eager_fetch(&x, eager_coords, &drops));
            assert!(!should_eager_fetch(&label, eager_coords, &drops));
            assert!(!should_eager_fetch(&blob, eager_coords, &drops));
        }
    }

    /// Write `zarr.json` for a group at `path` (`""` for the root, else
    /// `/a/b`).
    async fn put_group(store: &AsyncMemoryStore, path: &str) {
        store
            .set(&zarr_json_key(path), GROUP_ZARR_JSON.into())
            .await
            .expect("store group");
    }

    const GROUP_ZARR_JSON: &str = r#"{"zarr_format": 3, "node_type": "group", "attributes": {}}"#;

    /// The `zarr.json` key of the node at `path` (`""` or `/` for the root,
    /// else `/a/b`).
    fn zarr_json_key(path: &str) -> StoreKey {
        let prefix = path.trim_start_matches('/');
        let key = if prefix.is_empty() {
            "zarr.json".to_string()
        } else {
            format!("{prefix}/zarr.json")
        };
        StoreKey::new(&key).expect("valid key")
    }

    /// A group holding every kind of variable the eager predicate
    /// distinguishes, each with its one chunk written: a 0-D vlen string,
    /// a self-named 1-D vlen string coord, a 1-D vlen string data var, and
    /// two self-named numeric coords.
    async fn put_mixed_group(store: &Arc<AsyncMemoryStore>, group: &str) {
        put_group(store, group).await;
        let strings = [
            ("mode", &[][..], &[][..]),
            ("label", &[3][..], &["label"][..]),
            ("names", &[3][..], &["n"][..]),
        ];
        for (name, shape, dims) in strings {
            let array = Array::new_with_metadata(
                store.clone(),
                &format!("{group}/{name}"),
                array_metadata("string", shape, dims),
            )
            .expect("create array");
            array.async_store_metadata().await.expect("store metadata");
            let n = usize::try_from(shape.iter().product::<u64>()).expect("fits");
            let values: Vec<String> = (0..n).map(|i| format!("{name}{i}")).collect();
            let chunk = vec![0; shape.len()];
            array
                .async_store_chunk(&chunk, values)
                .await
                .expect("store chunk");
        }
        for name in ["x", "y"] {
            let array = Array::new_with_metadata(
                store.clone(),
                &format!("{group}/{name}"),
                array_metadata("float64", &[3], &[name]),
            )
            .expect("create array");
            array.async_store_metadata().await.expect("store metadata");
            array
                .async_store_chunk(&[0], vec![1.0_f64, 2.0, 3.0])
                .await
                .expect("store chunk");
        }
    }

    /// The vars of `node` that the eager phase filled, by name.
    fn eager_names(node: &NodeData) -> Vec<&str> {
        node.vars
            .iter()
            .filter(|v| v.eager.is_some())
            .map(VarMeta::name)
            .collect()
    }

    /// Issue #119 (P1, P8): count the store requests the eager phase makes.
    /// No chunk of a vlen string variable is requested on either
    /// `eager_coords` setting, except the self-named coord the default
    /// index build needs; a dropped variable is never requested.
    #[test]
    fn eager_phase_requests_no_string_chunk_and_no_dropped_var() {
        crate::runtime::handle().block_on(async {
            let memory = Arc::new(AsyncMemoryStore::new());
            put_mixed_group(&memory, "").await;
            let store = Arc::new(PerformanceMetricsStorageAdapter::new(memory));
            let walk_store: AsyncReadableListableStorage = store.clone();
            let semaphore = Arc::new(Semaphore::new(4));
            let drop_y: BTreeSet<String> = ["y".to_string()].into();
            for (eager_coords, drops, expected) in [
                (true, no_drops(), vec!["label", "x", "y"]),
                (true, drop_y.clone(), vec!["label", "x"]),
                (false, no_drops(), vec![]),
                (false, drop_y, vec![]),
            ] {
                let mut nodes = walk_fresh(&walk_store, "/", &semaphore, true, true, None)
                    .await
                    .expect("walk");
                store.reset();
                eager_phase(&semaphore, &mut nodes, eager_coords, &drops, None)
                    .await
                    .expect("eager phase");
                let mut fetched = eager_names(&nodes[0]);
                fetched.sort_unstable();
                let case = format!("eager_coords={eager_coords} drops={drops:?}");
                assert_eq!(fetched, expected, "{case}");
                // One request per fetched variable (each is one chunk), so
                // nothing else, no string scalar or data var, is requested.
                assert_eq!(store.reads(), expected.len(), "{case}");
            }
        });
    }

    /// Issue #119 (P8): with a glob, the eager phase reads nothing in a
    /// group the Python post-filter drops, including the groups the walk's
    /// conservative prune keeps (a relative pattern prunes nothing).
    #[test]
    fn eager_phase_skips_groups_the_glob_filter_drops() {
        crate::runtime::handle().block_on(async {
            let memory = Arc::new(AsyncMemoryStore::new());
            put_group(&memory, "").await;
            for group in ["/A", "/A/sweep_0", "/A/sweep_1", "/B"] {
                put_mixed_group(&memory, group).await;
            }
            for pattern in ["/*/sweep_0", "*/sweep_0", "/?/sweep_[0]"] {
                let glob = GlobPredicate::parse(pattern);
                let nodes = walk_recursive(
                    WalkSource::Vanilla(memory.clone()),
                    "/",
                    None,
                    true,
                    true,
                    false,
                    Some(&glob),
                    true,
                    &no_drops(),
                )
                .await
                .expect("walk");
                for node in &nodes {
                    let mut fetched = eager_names(node);
                    fetched.sort_unstable();
                    if ["/A", "/A/sweep_0"].contains(&node.path.as_str()) {
                        assert_eq!(fetched, ["label", "x", "y"], "{pattern} {}", node.path);
                    } else {
                        assert_eq!(fetched, [] as [&str; 0], "{pattern} {}", node.path);
                    }
                }
            }
        });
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

    /// Only a `zarr.json` that says it is an array makes the open
    /// [`RustytreeError::GroupIsArray`] (#191), also of a node with a name
    /// zarrs reserves; one that does not parse stays `Other`.
    #[test]
    fn open_group_says_when_the_node_is_an_array() {
        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            recording
                .put("v/zarr.json", &array_json().to_string())
                .await;
            recording
                .put("__v/zarr.json", &array_json().to_string())
                .await;
            recording.put("bad/zarr.json", "{not json").await;
            recording
                .put(
                    "group/zarr.json",
                    r#"{"zarr_format": 3, "node_type": "group", "attributes": 1}"#,
                )
                .await;
            let store: AsyncReadableListableStorage = recording.clone();
            for path in ["/v", "/__v"] {
                let err = open_group(&store, path, "")
                    .await
                    .map(drop)
                    .expect_err("an array");
                assert!(
                    matches!(&err, RustytreeError::GroupIsArray(named) if named == path),
                    "{path}: {err}"
                );
            }
            for path in ["/bad", "/group"] {
                let err = open_group(&store, path, "")
                    .await
                    .map(drop)
                    .expect_err("invalid");
                assert!(matches!(err, RustytreeError::Other(_)), "{path}: {err}");
            }
        });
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

    /// The `var_signature` of an array over an empty in-memory store.
    fn signature(
        data_type: &str,
        shape: &[u64],
        dims: &[&str],
        attrs: &serde_json::Value,
    ) -> Option<String> {
        let store: AsyncReadableListableStorage = Arc::new(AsyncObjectStore::new(InMemory::new()));
        let metadata = array_metadata(data_type, shape, dims);
        let array = Array::new_with_metadata(store, "/a", metadata).expect("array builds");
        let attrs: BTreeMap<String, serde_json::Value> =
            serde_json::from_value(attrs.clone()).expect("an attribute map");
        let dims: Vec<String> = dims.iter().map(|d| (*d).to_string()).collect();
        var_signature(
            &array,
            &zarrs_dtype_to_numpy_str(array.data_type()),
            &dims,
            &attrs,
        )
    }

    /// An int32 array of `shape` on `chunk_grid` (JSON), over an empty
    /// in-memory store.
    fn array_on(shape: &[u64], chunk_grid: &str) -> Array<dyn AsyncReadableListableStorageTraits> {
        let store: AsyncReadableListableStorage = Arc::new(AsyncObjectStore::new(InMemory::new()));
        Array::new_with_metadata(store, "/v", metadata_on(shape, chunk_grid)).expect("array builds")
    }

    /// The metadata of an int32 array of `shape` on `chunk_grid` (JSON).
    fn metadata_on(shape: &[u64], chunk_grid: &str) -> ArrayMetadata {
        serde_json::from_str(&format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": {shape:?},
                "data_type": "int32", "chunk_grid": {chunk_grid},
                "chunk_key_encoding": {{"name": "default"}}, "fill_value": 0,
                "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}]}}"#
        ))
        .expect("valid array metadata")
    }

    /// The `grid_chunk_sizes` of an array of `shape` on `chunk_grid` (JSON).
    fn chunk_sizes_on(shape: &[u64], chunk_grid: &str) -> Option<Vec<Vec<u64>>> {
        grid_chunk_sizes(&array_on(shape, chunk_grid)).expect("the grid gives its chunk sizes")
    }

    /// A `rectilinear` grid lists each chunk's size along each axis, as
    /// zarr-python's `write_chunk_sizes` does (#204): run-length encoded
    /// spellings expanded, sizes clipped to the shape, chunks that start
    /// past its end left out. An axis regular in effect, whether declared by
    /// one size or by edges, gets its first size alone (#218). A `regular`
    /// grid lists none.
    #[test]
    fn rectilinear_grids_list_each_chunk_clipped_to_the_shape() {
        let rectilinear = |shape: &[u64], chunk_shapes: &str| {
            chunk_sizes_on(shape, &rectilinear_grid(chunk_shapes))
        };
        let plain = rectilinear(&[10, 4], "[[4, 3, 1, 1, 1], [4]]");
        assert_eq!(plain, Some(vec![vec![4, 3, 1, 1, 1], vec![4]]));
        let run_length = rectilinear(&[10, 4], "[[[2, 3], [1, 4]], 4]");
        assert_eq!(run_length, Some(vec![vec![2, 2, 2, 1, 1, 1, 1], vec![4]]));
        let mixed = rectilinear(&[10, 4], "[[[2, 3], 1, [1, 3]], [1, 3]]");
        assert_eq!(mixed, Some(vec![vec![2, 2, 2, 1, 1, 1, 1], vec![1, 3]]));
        let edge_past_end = rectilinear(&[10], "[[4, 3, 5]]");
        assert_eq!(edge_past_end, Some(vec![vec![4, 3, 3]]));
        let chunk_past_end = rectilinear(&[10], "[[4, 6, 3]]");
        assert_eq!(chunk_past_end, Some(vec![vec![4, 6]]));
        let bare_int_past_end = rectilinear(&[3], "[5]");
        assert_eq!(bare_int_past_end, Some(vec![vec![3]]));
        // Not listed per chunk: `[4, 4, 2]` and `[4]` compact alike.
        let bare_int = rectilinear(&[10], "[4]");
        assert_eq!(bare_int, Some(vec![vec![4]]));
        let bare_int_empty = rectilinear(&[0, 4], "[4, [1, 3]]");
        assert_eq!(bare_int_empty, Some(vec![vec![], vec![1, 3]]));
        let huge = rectilinear(&[1 << 40, 3], "[1, [1, 2]]");
        assert_eq!(huge, Some(vec![vec![1], vec![1, 2]]));
        // Regular in effect, given by edges: one size, not one per chunk.
        let run_past_end = rectilinear(&[5], "[[[2, 10]]]");
        assert_eq!(run_past_end, Some(vec![vec![2]]));
        let regular_edges = rectilinear(&[10, 4], "[[4, 4, 2], [[2, 2]]]");
        assert_eq!(regular_edges, Some(vec![vec![4], vec![2]]));
        let huge_run = rectilinear(&[1 << 20], "[[[1, 1048576]]]");
        assert_eq!(huge_run, Some(vec![vec![1]]));
        let empty = rectilinear(&[0], "[[4]]");
        assert_eq!(empty, Some(vec![vec![]]));
        let zero_d = rectilinear(&[], "[]");
        assert_eq!(zero_d, Some(vec![]));
        assert_eq!(
            chunk_sizes_on(
                &[10, 4],
                r#"{"name": "regular", "configuration": {"chunk_shape": [4, 4]}}"#
            ),
            None
        );
    }

    /// A `zarrs.regular_bounded` grid gives each axis its chunk size,
    /// clipped to the shape, without listing its chunks, and nothing for an
    /// empty axis (zarrs has no chunk shape for any chunk of such an array).
    #[test]
    fn regular_bounded_grids_give_each_axis_its_clipped_chunk_size() {
        let regular_bounded = |shape: &[u64], chunk_shape: &str| {
            chunk_sizes_on(
                shape,
                &format!(
                    r#"{{"name": "zarrs.regular_bounded",
                        "configuration": {{"chunk_shape": {chunk_shape}}}}}"#
                ),
            )
        };
        let plain = regular_bounded(&[10, 3], "[4, 5]");
        assert_eq!(plain, Some(vec![vec![4], vec![3]]));
        let empty_axis = regular_bounded(&[0, 10], "[4, 4]");
        assert_eq!(empty_axis, Some(vec![vec![], vec![4]]));
        let huge = regular_bounded(&[1 << 40], "[1]");
        assert_eq!(huge, Some(vec![vec![1]]));
    }

    /// A `rectangular` grid (zarrs's) gives a fixed axis its clipped chunk
    /// size and a varying one each chunk's size.
    #[test]
    fn rectangular_grids_give_fixed_axes_one_size_and_list_varying_ones() {
        let rectangular = |shape: &[u64], chunk_shape: &str| {
            chunk_sizes_on(
                shape,
                &format!(
                    r#"{{"name": "rectangular", "configuration": {{"chunk_shape": {chunk_shape}}}}}"#
                ),
            )
        };
        let mixed = rectangular(&[10, 10], "[4, [3, 3, 4]]");
        assert_eq!(mixed, Some(vec![vec![4], vec![3, 3, 4]]));
        let varying_regular = rectangular(&[10, 10], "[4, [3, 3, 3, 1]]");
        assert_eq!(varying_regular, Some(vec![vec![4], vec![3]]));
        let fixed_past_end = rectangular(&[3, 10], "[5, [10]]");
        assert_eq!(fixed_past_end, Some(vec![vec![3], vec![10]]));
        let fixed_empty = rectangular(&[0, 10], "[4, [10]]");
        assert_eq!(fixed_empty, Some(vec![vec![], vec![10]]));
    }

    /// `n` as the size or count of a run.
    fn size(n: u64) -> NonZeroU64 {
        NonZeroU64::new(n).expect("non-zero")
    }

    /// `axis_chunk_sizes` against the chunk-by-chunk reference, for every
    /// declaration of one to three runs of sizes 1 to 3 and counts 1 to 3,
    /// and every axis declared uniform by a size of 1 to 4, on every extent
    /// up to past the declared end: each chunk's size clipped to the axis,
    /// without a chunk that starts at or past its end (zarr-python's
    /// `write_chunk_sizes`), or its first size alone where xarray's
    /// `_compact_chunk_sizes` reports it by one int.
    #[test]
    fn axis_chunk_sizes_list_the_chunks_or_the_one_size_they_compact_to() {
        /// Each chunk's size, one by one.
        fn listed(runs: &[Run], extent: u64) -> Vec<u64> {
            let edges = runs.iter().flat_map(|&(size, count)| {
                std::iter::repeat_n(
                    size.get(),
                    usize::try_from(count.get()).unwrap_or(usize::MAX),
                )
            });
            let mut sizes = Vec::new();
            let mut start = 0;
            for edge in edges {
                if start >= extent {
                    break;
                }
                sizes.push(edge.min(extent - start));
                start += edge;
            }
            sizes
        }
        /// xarray's rule, as it is written there.
        fn compacts(sizes: &[u64]) -> bool {
            let Some((last, init)) = sizes.split_last() else {
                return false;
            };
            init.iter().collect::<BTreeSet<_>>().len() <= 1 && *last <= sizes[0]
        }
        let options: Vec<Run> = (1..=3)
            .flat_map(|n| (1..=3).map(move |count| (size(n), size(count))))
            .collect();
        let mut declarations: Vec<Vec<Run>> = Vec::new();
        let mut longest: Vec<Vec<Run>> = vec![Vec::new()];
        for _ in 0..3 {
            longest = longest
                .iter()
                .flat_map(|runs| {
                    options
                        .iter()
                        .map(|&run| [runs.as_slice(), &[run]].concat())
                })
                .collect();
            declarations.extend(longest.iter().cloned());
        }
        assert_eq!(declarations.len(), 9 + 81 + 729);
        let (mut regular, mut irregular) = (0, 0);
        for runs in &declarations {
            let end: u64 = runs
                .iter()
                .map(|&(size, count)| size.get() * count.get())
                .sum();
            for extent in 0..=end + 2 {
                let expected = listed(runs, extent);
                let got = axis_chunk_sizes(runs.iter().copied(), extent);
                if compacts(&expected) {
                    regular += 1;
                    assert_eq!(got, vec![expected[0]], "{runs:?} on {extent}");
                } else {
                    irregular += u64::from(!expected.is_empty());
                    assert_eq!(got, expected, "{runs:?} on {extent}");
                }
            }
        }
        for n in 1..=4 {
            for extent in 0..=12 {
                let expected = listed(&[(size(n), size(extent.max(1)))], extent);
                let got = axis_chunk_sizes([uniform(size(n))], extent);
                let one = expected.first().map(|&first| vec![first]);
                assert_eq!(got, one.unwrap_or_default(), "uniform {n} on {extent}");
            }
        }
        // Both branches are taken often.
        assert!(regular > 1000 && irregular > 1000, "{regular} {irregular}");
    }

    /// An axis regular in effect is reported by its first size however many
    /// chunks it has: nothing is built per chunk, so a run of 2**62 chunks,
    /// whose list would not fit in any memory, takes no longer than one.
    /// (zarrs builds a list of its own for a run-length axis when it opens
    /// the array, so a whole open of such a run is bounded by zarrs.)
    #[test]
    fn an_axis_regular_in_effect_is_not_listed_however_many_chunks_it_has() {
        let huge = 1 << 62;
        assert_eq!(axis_chunk_sizes([(size(1), size(huge))], huge), vec![1]);
        assert_eq!(axis_chunk_sizes([(size(4), size(huge))], huge - 1), vec![4]);
        let quarter = (size(4), size(huge / 4));
        let runs = [quarter, quarter, (size(2), size(1))];
        assert_eq!(axis_chunk_sizes(runs, 2 * huge + 2), vec![4]);
        assert_eq!(axis_chunk_sizes([uniform(size(3))], u64::MAX), vec![3]);
        let one_edge = edge_run(size(u64::MAX));
        assert_eq!(axis_chunk_sizes([one_edge], u64::MAX), vec![u64::MAX]);
        // Not regular in effect: every chunk is listed, as it is reported.
        let runs = [
            (size(2), size(1)),
            (size(4), size(2)),
            (size(1), size(huge)),
        ];
        assert_eq!(axis_chunk_sizes(runs, 12), vec![2, 4, 4, 1, 1]);
    }

    /// The chunk-by-chunk listing, kept for a grid `grid_chunk_sizes` does
    /// not read the declaration of, lists every chunk of every axis, clipped
    /// to the shape and without one past the end: what the declaration
    /// gives, before compaction.
    #[test]
    fn listed_chunk_sizes_list_every_chunk_clipped_to_the_shape() {
        let listed = |shape: &[u64], chunk_shapes: &str| {
            let array = array_on(shape, &rectilinear_grid(chunk_shapes));
            listed_chunk_sizes(&array).expect("the grid lists its chunks")
        };
        assert_eq!(
            listed(&[10, 4], "[4, [1, 3]]"),
            vec![vec![4, 4, 2], vec![1, 3]]
        );
        assert_eq!(listed(&[10], "[[4, 6, 3]]"), vec![vec![4, 6]]);
        assert_eq!(listed(&[10], "[[4, 3, 5]]"), vec![vec![4, 3, 3]]);
        assert_eq!(listed(&[3], "[5]"), vec![vec![3]]);
        assert_eq!(listed(&[0], "[4]"), vec![Vec::<u64>::new()]);
        assert_eq!(listed(&[], "[]"), Vec::<Vec<u64>>::new());
    }

    /// The JSON of an inline `rectilinear` grid of `chunk_shapes` (JSON).
    fn rectilinear_grid(chunk_shapes: &str) -> String {
        format!(
            r#"{{"name": "rectilinear", "configuration": {{"kind": "inline",
                "chunk_shapes": {chunk_shapes}}}}}"#
        )
    }

    /// The `check_chunk_grid` of an int32 array of `shape` on a
    /// `rectilinear` grid of `chunk_shapes` (JSON).
    fn check_rectilinear(shape: &[u64], chunk_shapes: &str) -> Result<u64, GridRefusal> {
        check_chunk_grid(&metadata_on(shape, &rectilinear_grid(chunk_shapes)))
    }

    /// The `check_chunk_grid` of an int32 array of `shape` on a
    /// `rectangular` grid of `chunk_shape` (JSON).
    fn check_rectangular(shape: &[u64], chunk_shape: &str) -> Result<u64, GridRefusal> {
        check_chunk_grid(&metadata_on(
            shape,
            &format!(
                r#"{{"name": "rectangular", "configuration": {{"chunk_shape": {chunk_shape}}}}}"#
            ),
        ))
    }

    fn too_many(grid: &'static str, axis: usize, count: u128, total: u128) -> GridRefusal {
        GridRefusal::TooManyChunks {
            grid,
            axis,
            count,
            total,
        }
    }

    /// #219: zarrs lists every chunk an axis given by edges declares, runs
    /// expanded, whatever the shape. A grid it would list more than
    /// `MAX_LISTED_CHUNKS` chunks of, along all axes together, is refused
    /// before zarrs builds it; one of exactly that many passes. An axis given
    /// by one size is not listed, so it never counts. A grid that passes gives
    /// its count.
    #[test]
    fn a_grid_zarrs_would_list_too_many_chunks_of_is_refused() {
        let max = MAX_LISTED_CHUNKS;
        let half = max / 2;
        let all = Ok(1 << 25);
        // The issue's grid, and the same declared to match the shape.
        assert_eq!(
            check_rectilinear(&[10], "[[[1, 1099511627776]]]"),
            Err(too_many("rectilinear", 0, 1 << 40, 1 << 40))
        );
        assert_eq!(
            check_rectilinear(&[1 << 40], "[[[1, 1099511627776]]]"),
            Err(too_many("rectilinear", 0, 1 << 40, 1 << 40))
        );
        assert_eq!(check_rectilinear(&[10], &format!("[[[1, {max}]]]")), all);
        assert_eq!(
            check_rectilinear(&[10], &format!("[[[1, {max}], 2]]")),
            Err(too_many("rectilinear", 0, max + 1, max + 1))
        );
        // Runs and edges add up along an axis, and axes add up.
        assert_eq!(
            check_rectilinear(&[10], &format!("[[[1, {half}], 3, [2, {}]]]", half - 1)),
            all
        );
        assert_eq!(
            check_rectilinear(&[10, 10], &format!("[[[1, {half}]], [[1, {half}]]]")),
            all
        );
        assert_eq!(
            check_rectilinear(&[10, 10], &format!("[[[1, {half}]], [[1, {half}], 1]]")),
            Err(too_many("rectilinear", 1, half + 1, max + 1))
        );
        // Axes given by one size: no list, whatever the shape.
        assert_eq!(
            check_rectilinear(&[u64::MAX, u64::MAX], &format!("[1, [[1, {max}]]]")),
            all
        );
        assert_eq!(check_rectangular(&[u64::MAX, 7], "[1, [3, 4]]"), Ok(2));
        // Counts past `u64::MAX` along an axis are counted exactly.
        let u64_max = u128::from(u64::MAX);
        assert_eq!(
            check_rectilinear(&[10], &format!("[[[1, {u64_max}], [1, {u64_max}], 1]]")),
            Err(too_many("rectilinear", 0, 2 * u64_max + 1, 2 * u64_max + 1))
        );
    }

    /// zarrs adds the sizes of an axis's declared chunks into `u64`
    /// offsets, which wrap past `u64::MAX` in a release build, leaving its
    /// grid's offsets out of order, and panic in a debug one. A grid
    /// whose chunks along an axis end past it is refused; one that ends at
    /// it passes. The check's own sums do not overflow.
    #[test]
    fn a_grid_whose_chunks_end_past_u64_max_is_refused() {
        let past = |grid, axis| Err(GridRefusal::EndsPastU64 { grid, axis });
        let max = u64::MAX;
        let half = 1u64 << 63;
        assert_eq!(check_rectilinear(&[10], &format!("[[{max}]]")), Ok(1));
        assert_eq!(
            check_rectilinear(&[10], &format!("[[{half}, {}]]", half - 1)),
            Ok(2)
        );
        assert_eq!(
            check_rectilinear(&[10], &format!("[[{max}, 1]]")),
            past("rectilinear", 0)
        );
        assert_eq!(
            check_rectilinear(&[10], &format!("[[[{half}, 2]]]")),
            past("rectilinear", 0)
        );
        // The product of a run's size and count overflows.
        assert_eq!(
            check_rectilinear(&[10], "[[[4611686018427387904, 4]]]"),
            past("rectilinear", 0)
        );
        assert_eq!(
            check_rectilinear(&[10, 10], &format!("[[1], [[{max}, 1], [{max}, 1]]]")),
            past("rectilinear", 1)
        );
        assert_eq!(
            check_rectangular(&[10, 10], &format!("[5, [{max}, 1]]")),
            past("rectangular", 1)
        );
        // An axis given by one size has no end of its own.
        assert_eq!(check_rectilinear(&[10], &format!("[{max}]")), Ok(0));
        assert_eq!(check_rectangular(&[10], &format!("[{max}]")), Ok(0));
        // Too many chunks is reported first.
        assert_eq!(
            check_rectilinear(&[10], &format!("[[[{half}, 1099511627776]]]")),
            Err(too_many("rectilinear", 0, 1 << 40, 1 << 40))
        );
    }

    /// Grids zarrs builds without a list pass whatever their shape, as do a
    /// configuration zarrs refuses itself (it reports it as before) and
    /// Zarr v2 metadata: they list no chunk. Every grid the walk's own tests
    /// build passes.
    #[test]
    fn grids_zarrs_builds_without_a_list_pass() {
        let huge = [u64::MAX, u64::MAX];
        for grid in [
            r#"{"name": "regular", "configuration": {"chunk_shape": [1, 1]}}"#,
            r#"{"name": "zarrs.regular_bounded", "configuration": {"chunk_shape": [1, 1]}}"#,
            r#"{"name": "rectilinear", "configuration": {"kind": "other", "chunk_shapes": []}}"#,
            r#"{"name": "rectangular", "configuration": {"chunk_shape": "no"}}"#,
            r#"{"name": "no-such-grid", "configuration": {}}"#,
        ] {
            assert_eq!(check_chunk_grid(&metadata_on(&huge, grid)), Ok(0), "{grid}");
        }
        let v2: ArrayMetadata = serde_json::from_str(
            r#"{"zarr_format": 2, "shape": [18446744073709551615], "chunks": [1],
                "dtype": "<i4", "compressor": null, "fill_value": 0, "order": "C",
                "filters": null}"#,
        )
        .expect("v2 metadata");
        assert_eq!(check_chunk_grid(&v2), Ok(0));
        assert_eq!(
            check_rectilinear(&[10, 4], "[[[2, 3], 1, [1, 3]], [[2, 2]]]"),
            Ok(9)
        );
        assert_eq!(check_rectilinear(&[0], "[[4]]"), Ok(1));
        assert_eq!(check_rectilinear(&[], "[]"), Ok(0));
        assert_eq!(check_rectangular(&[10, 4], "[[4, 3, 3], 4]"), Ok(3));
    }

    /// The error names the grid, the axis and its count, and the count along
    /// the axes up to it when other axes add to it.
    #[test]
    fn a_refused_grid_says_why() {
        let err = RustytreeError::ChunkGrid {
            path: "/g/v".into(),
            refusal: too_many("rectilinear", 0, 1 << 40, 1 << 40),
        };
        assert_eq!(
            err.to_string(),
            "array /g/v: its rectilinear chunk grid declares 1099511627776 chunks along axis 0, \
             more than the 33554432 chunks rustytree lets zarrs list for one array (zarrs lists \
             every declared chunk when it opens the array)"
        );
        assert_eq!(
            too_many("rectilinear", 2, 20, 33_554_433).to_string(),
            "its rectilinear chunk grid declares 20 chunks along axis 2 and 33554433 along axes \
             0 to 2, more than the 33554432 chunks rustytree lets zarrs list for one array \
             (zarrs lists every declared chunk when it opens the array)"
        );
        assert_eq!(
            GridRefusal::EndsPastU64 {
                grid: "rectangular",
                axis: 1
            }
            .to_string(),
            "its rectangular chunk grid declares chunks along axis 1 that end past \
             18446744073709551615, the largest offset zarrs can hold"
        );
        let budget = ChunkBudget::new(10);
        budget.take(6).expect("within the budget");
        let refusal = budget.take(5).expect_err("over the budget");
        assert_eq!(
            refusal.to_string(),
            "its chunk grid declares 5 chunks, 11 with the arrays opened before it, \
             more than the 10 chunks rustytree lets zarrs list for all the arrays of one open \
             (zarrs lists every declared chunk when it opens an array; `group=` opens fewer \
             arrays, if they are in different groups)"
        );
        // A refused array counts nothing: one that still fits passes.
        budget.take(4).expect("fills the budget");
        budget.take(0).expect("nothing to list");
    }

    #[test]
    fn signature_leaves_out_only_the_shape_and_chunk_shape() {
        let units = serde_json::json!({"units": "m"});
        let base = signature("float32", &[4, 3], &["t", "r"], &units).expect("a v3 array");
        // The shape (and with it the chunk shape of these one-chunk arrays)
        // is read per array, so it is not part of the signature.
        assert_eq!(
            signature("float32", &[9, 7], &["t", "r"], &units).as_deref(),
            Some(base.as_str())
        );
        for other in [
            signature("float64", &[4, 3], &["t", "r"], &units),
            signature("float32", &[4, 3], &["t", "x"], &units),
            signature(
                "float32",
                &[4, 3],
                &["t", "r"],
                &serde_json::json!({"units": "km"}),
            ),
            signature(
                "float32",
                &[4, 3],
                &["t", "r"],
                &serde_json::json!({"units": "m", "_FillValue": 1}),
            ),
            signature(
                "float32",
                &[4, 3],
                &["t", "r"],
                &serde_json::json!({"units": 1}),
            ),
        ] {
            assert_ne!(other.as_deref(), Some(base.as_str()));
        }
        // Dimension names are JSON strings, so no name can pass for two.
        assert_ne!(
            signature("float32", &[4], &["t\", \"r"], &units),
            signature("float32", &[4, 3], &["t", "r"], &units)
        );
    }

    /// The `var_signature` of an array whose metadata is `metadata` (JSON),
    /// with no attributes.
    fn signature_of(metadata: &serde_json::Value) -> Option<String> {
        let store: AsyncReadableListableStorage = Arc::new(AsyncObjectStore::new(InMemory::new()));
        let metadata: ArrayMetadata =
            serde_json::from_value(metadata.clone()).expect("valid array metadata");
        let array = Array::new_with_metadata(store, "/a", metadata).expect("array builds");
        var_signature(
            &array,
            &zarrs_dtype_to_numpy_str(array.data_type()),
            &["t".to_string()],
            &BTreeMap::new(),
        )
    }

    /// Zarr v3 metadata of a one-chunk `int16` array of shape `[4]`, with
    /// the given `fill_value` and codec chain.
    fn v3_metadata(fill_value: i64, codecs: &serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "zarr_format": 3, "node_type": "array", "shape": [4], "data_type": "int16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": fill_value, "codecs": codecs, "dimension_names": ["t"],
        })
    }

    #[test]
    fn signature_holds_the_codecs_and_fill_value_and_is_none_for_zarr_v2() {
        let bytes = serde_json::json!([{"name": "bytes", "configuration": {"endian": "little"}}]);
        let zstd = serde_json::json!([
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 1, "checksum": false}},
        ]);
        let base = signature_of(&v3_metadata(0, &bytes)).expect("a v3 array");
        // The codec chain and the Zarr `fill_value` decide the codec keys of
        // `encoding`, so either one gives another signature.
        let other_codecs = signature_of(&v3_metadata(0, &zstd)).expect("a v3 array");
        let other_fill = signature_of(&v3_metadata(-1, &bytes)).expect("a v3 array");
        assert_ne!(other_codecs, base);
        assert_ne!(other_fill, base);
        assert_ne!(other_codecs, other_fill);
        // Zarr v2 metadata has no signature: its variable is set up on its
        // own and its group is decoded by xarray.
        let v2 = serde_json::json!({
            "zarr_format": 2, "shape": [4], "chunks": [4], "dtype": "<i2",
            "compressor": null, "fill_value": 0, "order": "C", "filters": null,
        });
        assert_eq!(signature_of(&v2), None);
    }

    #[test]
    fn in_subtree_matches_whole_path_segments() {
        for (path, root, expected) in [
            ("/a", "/a", true),
            ("/a/b", "/a", true),
            ("/a/b/c", "/a", true),
            ("/ab", "/a", false),
            ("/ab/c", "/a", false),
            ("/", "/a", false),
            ("/b", "/a", false),
            ("/a", "/a/b", false),
            ("/a/bc", "/a/b", false),
            ("/", "/", true),
            ("/ab", "/", true),
        ] {
            assert_eq!(in_subtree(path, root), expected, "{path} under {root}");
        }
    }

    /// Write, through an icechunk store, the `zarr.json` of each group
    /// (`/` for the root) and of each one-chunk `int32` array of shape `[2]`.
    async fn put_icechunk_nodes(store: &AsyncIcechunkStore, groups: &[&str], arrays: &[&str]) {
        let array =
            serde_json::to_vec(&array_metadata("int32", &[2], &["x"])).expect("array metadata");
        for (paths, metadata) in [(groups, GROUP_ZARR_JSON.as_bytes()), (arrays, &array[..])] {
            for path in paths {
                store
                    .set(&zarr_json_key(path), metadata.to_vec().into())
                    .await
                    .expect("store node");
            }
        }
    }

    /// Each group the icechunk walk of `root` returns, with the names of its
    /// arrays.
    async fn walk_session(
        session: &Arc<RwLock<Session>>,
        root: &str,
        recursive: bool,
    ) -> crate::error::Result<Vec<(String, Vec<String>)>> {
        let store: AsyncReadableListableStorage =
            Arc::new(AsyncIcechunkStore::from(session.clone()));
        let nodes = walk_icechunk_session_snapshot(
            session,
            &store,
            root,
            recursive,
            None,
            &ChunkBudget::default(),
        )
        .await?;
        Ok(walked(&nodes))
    }

    /// A walk that starts at an array, committed or not, recursive or not
    /// (`open_dataset`), says what the node is (#191).
    async fn assert_array_root_errors(session: &Arc<RwLock<Session>>, array: &str) {
        for recursive in [true, false] {
            let err = walk_session(session, array, recursive)
                .await
                .expect_err("an array is not a group");
            assert!(
                matches!(&err, RustytreeError::GroupIsArray(path) if path == array),
                "recursive={recursive}: {err}"
            );
        }
    }

    fn tree(expected: &[(&str, &[&str])]) -> Vec<(String, Vec<String>)> {
        expected
            .iter()
            .map(|(path, vars)| {
                (
                    (*path).to_string(),
                    vars.iter().map(|v| (*v).to_string()).collect(),
                )
            })
            .collect()
    }

    /// #178: on a writable session, icechunk's `list_nodes(root)` also
    /// returns every uncommitted node of the session, wherever it lies. The
    /// walk keeps only `root` and its descendants: no uncommitted group
    /// outside it (`/ab` beside `/a`, `/d/e`), and no failure on an
    /// uncommitted array whose parent group is outside it (`/b/u` under a
    /// committed group, `/a/v2` and `/r` in the ancestors of `/a/c`), which
    /// raised "arrays under ... have no parent group". Uncommitted nodes
    /// inside `root` are kept, and a read-only session walks as before.
    #[test]
    fn icechunk_walk_keeps_only_the_subtree_of_a_writable_session() {
        let dir = unique_temp_dir("walk-uncommitted");
        crate::runtime::handle().block_on(async {
            let storage = new_local_filesystem_storage(&dir)
                .await
                .expect("create local storage");
            let repo = Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let first = AsyncIcechunkStore::new(
                repo.writable_session("main")
                    .await
                    .expect("writable session"),
            );
            put_icechunk_nodes(&first, &["/", "/a", "/a/c", "/b"], &["/a/v", "/a/c/cv"]).await;
            first
                .session()
                .write()
                .await
                .commit("init")
                .execute()
                .await
                .expect("commit");

            let readonly = Arc::new(RwLock::new(
                repo.readonly_session(&VersionInfo::BranchTipRef("main".to_string()))
                    .await
                    .expect("read-only session"),
            ));
            let committed_a = tree(&[("/a", &["v"]), ("/a/c", &["cv"])]);
            assert_eq!(
                walk_session(&readonly, "/a", true).await.expect("walk"),
                committed_a
            );
            assert_eq!(
                walk_session(&readonly, "/", true).await.expect("walk"),
                tree(&[("/", &[]), ("/a", &["v"]), ("/a/c", &["cv"]), ("/b", &[]),])
            );
            assert_array_root_errors(&readonly, "/a/v").await;

            let second = AsyncIcechunkStore::new(
                repo.writable_session("main")
                    .await
                    .expect("writable session"),
            );
            put_icechunk_nodes(
                &second,
                &["/ab", "/d", "/d/e", "/a/n"],
                &["/ab/w", "/b/u", "/d/e/de", "/a/n/nv", "/a/v2", "/r"],
            )
            .await;
            let writable = second.session();
            assert_array_root_errors(&writable, "/a/v").await;
            assert_array_root_errors(&writable, "/a/v2").await;
            for (root, recursive, expected) in [
                (
                    "/a",
                    true,
                    tree(&[("/a", &["v", "v2"]), ("/a/c", &["cv"]), ("/a/n", &["nv"])]),
                ),
                ("/a", false, tree(&[("/a", &["v", "v2"])])),
                ("/a/c", true, tree(&[("/a/c", &["cv"])])),
                ("/a/n", true, tree(&[("/a/n", &["nv"])])),
                ("/b", true, tree(&[("/b", &["u"])])),
                ("/d", true, tree(&[("/d", &[]), ("/d/e", &["de"])])),
                (
                    "/",
                    true,
                    tree(&[
                        ("/", &["r"]),
                        ("/a", &["v", "v2"]),
                        ("/a/c", &["cv"]),
                        ("/a/n", &["nv"]),
                        ("/ab", &["w"]),
                        ("/b", &["u"]),
                        ("/d", &[]),
                        ("/d/e", &["de"]),
                    ]),
                ),
            ] {
                assert_eq!(
                    walk_session(&writable, root, recursive)
                        .await
                        .expect("walk"),
                    expected,
                    "root={root} recursive={recursive}"
                );
            }
        });
    }

    /// A repository whose root node is an array fails every walk of `/` as
    /// a `group=` naming an array does (#191).
    #[test]
    fn icechunk_walk_of_a_root_array_says_so() {
        let dir = unique_temp_dir("walk-root-array");
        crate::runtime::handle().block_on(async {
            let storage = new_local_filesystem_storage(&dir)
                .await
                .expect("create local storage");
            let repo = Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let store = AsyncIcechunkStore::new(
                repo.writable_session("main")
                    .await
                    .expect("writable session"),
            );
            put_icechunk_nodes(&store, &[], &["/"]).await;
            assert_array_root_errors(&store.session(), "/").await;
        });
    }

    /// The paths of the groups a walk returned, each with its arrays' names.
    fn walked(nodes: &[NodeData]) -> Vec<(String, Vec<String>)> {
        nodes
            .iter()
            .map(|node| {
                let mut vars: Vec<String> =
                    node.vars.iter().map(|v| v.name().to_string()).collect();
                vars.sort_unstable();
                (node.path.clone(), vars)
            })
            .collect()
    }

    /// The JSON of a one-chunk `float64` array of shape `[3]` along `x`.
    fn array_json() -> serde_json::Value {
        serde_json::to_value(array_metadata("float64", &[3], &["x"])).expect("array metadata")
    }

    /// A plain store of nested groups and arrays, names with `__` included,
    /// and a prefix holding no metadata.
    async fn plain_tree() -> Arc<Recording> {
        let store = Recording::new();
        let array = array_json().to_string();
        for group in ["", "g/", "g/h/", "__r/"] {
            store
                .put(&format!("{group}zarr.json"), GROUP_ZARR_JSON)
                .await;
        }
        for array_key in ["x", "g/a", "g/b", "g/h/c", "__r/__v"] {
            store.put(&format!("{array_key}/zarr.json"), &array).await;
        }
        store.put("junk/data", "not a node").await;
        store
    }

    /// [`walk_with_ancestors`] of the group at `root_path` alone.
    async fn walk_via_zarrs(
        store: &AsyncReadableListableStorage,
        root_path: &str,
        semaphore: &Arc<Semaphore>,
        recursive: bool,
        consolidated: bool,
        glob: Option<&GlobPredicate>,
        root: &RootCell,
    ) -> crate::error::Result<Vec<NodeData>> {
        walk_with_ancestors(
            store,
            root_path,
            semaphore,
            recursive,
            consolidated,
            false,
            glob,
            root,
            &ChunkBudget::default(),
        )
        .await
    }

    /// [`walk_via_zarrs`] as one walk of its own open (a [`RootCell`] of
    /// its own).
    async fn walk_fresh(
        store: &AsyncReadableListableStorage,
        root_path: &str,
        semaphore: &Arc<Semaphore>,
        recursive: bool,
        consolidated: bool,
        glob: Option<&GlobPredicate>,
    ) -> crate::error::Result<Vec<NodeData>> {
        let root = RootCell::default();
        walk_via_zarrs(
            store,
            root_path,
            semaphore,
            recursive,
            consolidated,
            glob,
            &root,
        )
        .await
    }

    /// Each call a store recorded, with how many times it was made.
    fn counted(calls: &[String]) -> BTreeMap<&str, usize> {
        let mut counted = BTreeMap::new();
        for call in calls {
            *counted.entry(call.as_str()).or_insert(0) += 1;
        }
        counted
    }

    /// The keys a walk read (`get`), each with how many times.
    fn reads(calls: &[String]) -> BTreeMap<&str, usize> {
        counted(calls)
            .into_iter()
            .filter_map(|(call, n)| call.strip_prefix("get ").map(|key| (key, n)))
            .collect()
    }

    /// #177: the walk of a plain store reads each node's metadata once:
    /// the listing of its parent (the root: its open) reads it, and the
    /// node is built from that. Before, each array's `zarr.json` was read
    /// three times and each group's four. A walk from a group below the
    /// root reads the root's `zarr.json` first, for its consolidated
    /// metadata, as zarr-python does (#199), unless `consolidated` is off.
    #[test]
    fn vanilla_walk_reads_each_node_metadata_once() {
        crate::runtime::handle().block_on(async {
            let recording = plain_tree().await;
            let store: AsyncReadableListableStorage = recording.clone();
            let semaphore = Arc::new(Semaphore::new(2));
            let glob = GlobPredicate::parse("/g");
            for (root, recursive, glob, tree_expected, metadata) in [
                (
                    "/",
                    true,
                    None,
                    tree(&[
                        ("/", &["x"]),
                        ("/__r", &["__v"]),
                        ("/g", &["a", "b"]),
                        ("/g/h", &["c"]),
                    ]),
                    &[
                        "", "x/", "g/", "g/a/", "g/b/", "g/h/", "g/h/c/", "__r/", "__r/__v/",
                        "junk/",
                    ][..],
                ),
                (
                    "/g",
                    true,
                    None,
                    tree(&[("/g", &["a", "b"]), ("/g/h", &["c"])]),
                    &["g/", "g/a/", "g/b/", "g/h/", "g/h/c/"][..],
                ),
                (
                    "/g",
                    false,
                    None,
                    tree(&[("/g", &["a", "b"])]),
                    &["g/", "g/a/", "g/b/", "g/h/"][..],
                ),
                (
                    "/",
                    true,
                    Some(&glob),
                    tree(&[("/", &["x"]), ("/g", &["a", "b"])]),
                    &["", "x/", "g/", "g/a/", "g/b/", "g/h/", "__r/", "junk/"][..],
                ),
            ] {
                for consolidated in [true, false] {
                    recording.take();
                    let nodes = walk_fresh(&store, root, &semaphore, recursive, consolidated, glob)
                        .await
                        .expect("walk");
                    let case = format!(
                        "root={root} recursive={recursive} glob={} consolidated={consolidated}",
                        glob.is_some()
                    );
                    assert_eq!(walked(&nodes), tree_expected, "{case}");
                    let calls = recording.take();
                    let reads = reads(&calls);
                    assert!(reads.values().all(|&n| n == 1), "{case}: {reads:?}");
                    let mut read: Vec<&str> = reads
                        .keys()
                        .filter_map(|key| key.strip_suffix("zarr.json"))
                        .collect();
                    read.sort_unstable();
                    let mut metadata = metadata.to_vec();
                    if consolidated && root != "/" {
                        metadata.push("");
                    }
                    metadata.sort_unstable();
                    assert_eq!(read, metadata, "{case}");
                }
            }
        });
    }

    /// The consolidated metadata of a root group: `entries` (relative path,
    /// metadata JSON) as zarr-python writes them, flat, each group's entry
    /// with an empty map of its own.
    fn consolidated_root(entries: &[(&str, serde_json::Value)]) -> String {
        let mut metadata = serde_json::Map::new();
        for (path, entry) in entries {
            let mut entry = entry.clone();
            if entry["node_type"] == "group" {
                entry["consolidated_metadata"] =
                    serde_json::json!({"kind": "inline", "must_understand": false, "metadata": {}});
            }
            metadata.insert((*path).to_string(), entry);
        }
        serde_json::json!({
            "zarr_format": 3, "node_type": "group", "attributes": {},
            "consolidated_metadata": {
                "kind": "inline", "must_understand": false, "metadata": metadata,
            },
        })
        .to_string()
    }

    fn group_json() -> serde_json::Value {
        serde_json::from_str(GROUP_ZARR_JSON).expect("group")
    }

    /// #199: a walk that starts at a group with consolidated metadata, the
    /// root's or the root's entry for the group, takes every node from it
    /// and reads only the root's `zarr.json`, as zarr-python does: here no
    /// other node has metadata in the store, and `/g/a` is named only by a
    /// flat key (its group's entry holds an empty map). The glob still
    /// prunes; a group the map does not hold is not found; one it names as
    /// an array is opened, and refused as one.
    #[test]
    fn a_consolidated_start_reads_only_the_root_zarr_json() {
        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            let array = array_json();
            recording
                .put(
                    "zarr.json",
                    &consolidated_root(&[
                        ("x", array.clone()),
                        ("g", group_json()),
                        ("g/a", array.clone()),
                        ("g/h", group_json()),
                        ("g/h/c", array.clone()),
                        ("__r", group_json()),
                        ("__r/__v", array.clone()),
                    ]),
                )
                .await;
            let store: AsyncReadableListableStorage = recording.clone();
            let semaphore = Arc::new(Semaphore::new(2));
            let glob = GlobPredicate::parse("/g");
            for (root, recursive, glob, expected) in [
                (
                    "/",
                    true,
                    None,
                    tree(&[
                        ("/", &["x"]),
                        ("/__r", &["__v"]),
                        ("/g", &["a"]),
                        ("/g/h", &["c"]),
                    ]),
                ),
                ("/g", true, None, tree(&[("/g", &["a"]), ("/g/h", &["c"])])),
                ("/g/h", true, None, tree(&[("/g/h", &["c"])])),
                ("/g", false, None, tree(&[("/g", &["a"])])),
                ("/", false, None, tree(&[("/", &["x"])])),
                (
                    "/",
                    true,
                    Some(&glob),
                    tree(&[("/", &["x"]), ("/g", &["a"])]),
                ),
                ("/__r", true, None, tree(&[("/__r", &["__v"])])),
            ] {
                recording.take();
                let nodes = walk_fresh(&store, root, &semaphore, recursive, true, glob)
                    .await
                    .expect("walk");
                let case = format!("root={root} recursive={recursive}");
                assert_eq!(walked(&nodes), expected, "{case}");
                assert_eq!(recording.take(), ["get zarr.json"], "{case}");
            }
            for missing in ["/nope", "/g/nope", "/x/y"] {
                let err = walk_fresh(&store, missing, &semaphore, true, true, None)
                    .await
                    .map(drop)
                    .expect_err("missing");
                assert!(
                    matches!(err, RustytreeError::NotInConsolidated(_)),
                    "{missing}: {err}"
                );
                assert_eq!(
                    err.to_string(),
                    format!(
                        "group {missing} is not in the consolidated metadata of /; pass \
                         consolidated=False to read the store"
                    )
                );
                assert_eq!(recording.take(), ["get zarr.json"], "{missing}");
            }
            // A `group=` naming an array: its open fails, and the second read
            // of its metadata says why (#191).
            recording.put("x/zarr.json", &array.to_string()).await;
            recording.take();
            let err = walk_fresh(&store, "/x", &semaphore, true, true, None)
                .await
                .map(drop)
                .expect_err("an array");
            assert!(
                matches!(&err, RustytreeError::GroupIsArray(path) if path == "/x"),
                "{err}"
            );
            assert_eq!(
                recording.take(),
                ["get zarr.json", "get x/zarr.json", "get x/zarr.json"]
            );
        });
    }

    /// With `consolidated` off (xarray's `consolidated=False`) the start
    /// group's consolidated metadata is not used and the root's is not
    /// read: the walk lists the store, and its own metadata wins over a
    /// map gone stale (here `/g`'s attributes, and `/new`, which the map
    /// does not hold).
    #[test]
    fn consolidated_off_lists_the_store() {
        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            let array = array_json();
            let mut old = group_json();
            old["attributes"] = serde_json::json!({"title": "old"});
            recording
                .put(
                    "zarr.json",
                    &consolidated_root(&[("g", old), ("g/a", array.clone())]),
                )
                .await;
            let mut new = group_json();
            new["attributes"] = serde_json::json!({"title": "new"});
            recording.put("g/zarr.json", &new.to_string()).await;
            recording.put("g/a/zarr.json", &array.to_string()).await;
            recording.put("new/zarr.json", GROUP_ZARR_JSON).await;
            let store: AsyncReadableListableStorage = recording.clone();
            let semaphore = Arc::new(Semaphore::new(2));
            let title = |nodes: &[NodeData]| {
                nodes
                    .iter()
                    .find(|node| node.path == "/g")
                    .map(|node| node.attrs["title"].clone())
            };

            let trusted = walk_fresh(&store, "/", &semaphore, true, true, None)
                .await
                .expect("walk");
            assert_eq!(walked(&trusted), tree(&[("/", &[]), ("/g", &["a"])]));
            assert_eq!(title(&trusted), Some("old".into()));
            assert_eq!(recording.take(), ["get zarr.json"]);

            let listed = walk_fresh(&store, "/", &semaphore, true, false, None)
                .await
                .expect("walk");
            assert_eq!(
                walked(&listed),
                tree(&[("/", &[]), ("/g", &["a"]), ("/new", &[])])
            );
            assert_eq!(title(&listed), Some("new".into()));
            let calls = recording.take();
            assert_eq!(
                reads(&calls),
                BTreeMap::from([
                    ("g/a/zarr.json", 1),
                    ("g/zarr.json", 1),
                    ("new/zarr.json", 1),
                    ("zarr.json", 1),
                ]),
                "{calls:?}"
            );
            for consolidated in [true, false] {
                let one = walk_fresh(&store, "/g", &semaphore, false, consolidated, None)
                    .await
                    .expect("walk");
                let expected = if consolidated { "old" } else { "new" };
                assert_eq!(title(&one), Some(expected.into()), "{consolidated}");
                let first = recording.take().into_iter().next();
                let expected = if consolidated {
                    "get zarr.json"
                } else {
                    "get g/zarr.json"
                };
                assert_eq!(first.as_deref(), Some(expected), "{consolidated}");
            }
        });
    }

    /// Below a start group without consolidated metadata, a group with
    /// consolidated metadata of its own takes its arrays from it and names
    /// its child groups by it at every depth, each read from the store, as
    /// xarray reads them (`Group.__getitem__` of the start group): `/g/a`
    /// has no metadata in the store, `/g/h` is read and listed for its
    /// arrays, and its child group `/g/h/new`, which the metadata does not
    /// name, is not in the tree; a group it names that the store lacks is
    /// not found. Started at `/g`, the walk takes `/g`'s whole subtree from
    /// that metadata.
    #[test]
    fn a_group_map_below_the_start_names_its_children() {
        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            let array = array_json();
            recording.put("zarr.json", GROUP_ZARR_JSON).await;
            let mut g: serde_json::Value = serde_json::from_str(&consolidated_root(&[
                ("a", array.clone()),
                ("h", group_json()),
                ("h/c", array.clone()),
            ]))
            .expect("g");
            g["attributes"] = serde_json::json!({"title": "g"});
            recording.put("g/zarr.json", &g.to_string()).await;
            recording.put("g/h/zarr.json", GROUP_ZARR_JSON).await;
            recording.put("g/h/c/zarr.json", &array.to_string()).await;
            recording.put("g/h/d/zarr.json", &array.to_string()).await;
            recording.put("g/h/new/zarr.json", GROUP_ZARR_JSON).await;
            let store: AsyncReadableListableStorage = recording.clone();
            let semaphore = Arc::new(Semaphore::new(2));

            let nodes = walk_fresh(&store, "/", &semaphore, true, true, None)
                .await
                .expect("walk");
            assert_eq!(
                walked(&nodes),
                tree(&[("/", &[]), ("/g", &["a"]), ("/g/h", &["c", "d"])])
            );
            let calls = recording.take();
            assert_eq!(
                reads(&calls),
                BTreeMap::from([
                    ("g/h/c/zarr.json", 1),
                    ("g/h/d/zarr.json", 1),
                    ("g/h/new/zarr.json", 1),
                    ("g/h/zarr.json", 1),
                    ("g/zarr.json", 1),
                    ("zarr.json", 1),
                ]),
                "{calls:?}"
            );
            assert!(!calls.contains(&"list_dir g/".to_string()), "{calls:?}");
            assert!(calls.contains(&"list_dir g/h/".to_string()), "{calls:?}");

            let nodes = walk_fresh(&store, "/g", &semaphore, true, true, None)
                .await
                .expect("walk");
            assert_eq!(walked(&nodes), tree(&[("/g", &["a"]), ("/g/h", &["c"])]));
            assert_eq!(recording.take(), ["get zarr.json", "get g/zarr.json"]);

            let mut g: serde_json::Value = serde_json::from_str(&consolidated_root(&[
                ("h", group_json()),
                ("h/k", group_json()),
            ]))
            .expect("g");
            g["attributes"] = serde_json::json!({});
            recording.put("g/zarr.json", &g.to_string()).await;
            let err = walk_fresh(&store, "/", &semaphore, true, true, None)
                .await
                .map(drop)
                .expect_err("/g/h/k is not in the store");
            assert!(matches!(err, RustytreeError::NotFound(_)), "{err}");
            assert_eq!(
                err.to_string(),
                "not found: group /g/h/k not found in store"
            );

            // A group the map names below a group without a map of its own
            // is built from the metadata its parent's listing read, not read
            // again.
            recording.put("g/h/k/zarr.json", GROUP_ZARR_JSON).await;
            recording.take();
            let nodes = walk_fresh(&store, "/", &semaphore, true, true, None)
                .await
                .expect("walk");
            assert_eq!(
                walked(&nodes),
                tree(&[
                    ("/", &[]),
                    ("/g", &[]),
                    ("/g/h", &["c", "d"]),
                    ("/g/h/k", &[])
                ])
            );
            let calls = recording.take();
            let reads = reads(&calls);
            assert!(reads.values().all(|&n| n == 1), "{calls:?}");
            assert_eq!(reads.get("g/h/k/zarr.json"), Some(&1), "{calls:?}");
        });
    }

    /// The walks of one open that share a [`RootCell`] read the root's
    /// `zarr.json` once between them (#199): the first walk that needs it
    /// reads it, and the root group is built from that read.
    #[test]
    fn the_walks_of_one_open_read_the_root_once() {
        crate::runtime::handle().block_on(async {
            let semaphore = Arc::new(Semaphore::new(2));
            let array = array_json();
            let consolidated = Recording::new();
            consolidated
                .put(
                    "zarr.json",
                    &consolidated_root(&[
                        ("x", array.clone()),
                        ("g", group_json()),
                        ("g/h", group_json()),
                        ("g/h/c", array.clone()),
                    ]),
                )
                .await;
            let plain = plain_tree().await;
            // The consolidated store holds no node but its root's
            // `zarr.json`: it is opened with the map trusted only.
            for (recording, consolidated, trust) in [
                (consolidated, true, true),
                (plain.clone(), false, true),
                (plain, false, false),
            ] {
                let store: AsyncReadableListableStorage = recording.clone();
                {
                    let root = RootCell::default();
                    recording.take();
                    let mut calls = Vec::new();
                    // `open_datatree(group="/g/h")`: the subtree, then each
                    // ancestor, closest first.
                    let subtree =
                        walk_via_zarrs(&store, "/g/h", &semaphore, true, trust, None, &root)
                            .await
                            .expect("subtree");
                    assert_eq!(walked(&subtree)[0].0, "/g/h");
                    calls.extend(recording.take());
                    for ancestor in ["/g", "/"] {
                        let nodes =
                            walk_via_zarrs(&store, ancestor, &semaphore, false, trust, None, &root)
                                .await
                                .expect("ancestor");
                        assert_eq!(walked(&nodes)[0].0, ancestor);
                        calls.extend(recording.take());
                    }
                    let case = format!("consolidated={consolidated} trust={trust}");
                    let reads = reads(&calls);
                    assert_eq!(reads.get("zarr.json"), Some(&1), "{case}: {calls:?}");
                    if consolidated && trust {
                        assert_eq!(calls, ["get zarr.json"], "{case}");
                    }
                }
            }
        });
    }

    /// A walk the cover of the shared root read does not hold (here a
    /// subtree beside the group the first walk opened) reads the root again
    /// for itself and finds its whole subtree (#199).
    #[test]
    fn a_walk_the_cover_does_not_hold_reads_the_root_again() {
        crate::runtime::handle().block_on(async {
            let semaphore = Arc::new(Semaphore::new(2));
            let recording = Recording::new();
            let root = consolidated_root(&[
                ("g", group_json()),
                ("g/a", array_json()),
                ("q", group_json()),
                ("q/r", group_json()),
                ("q/r/b", array_json()),
            ]);
            recording.put("zarr.json", &root).await;
            let store: AsyncReadableListableStorage = recording.clone();
            let cell = RootCell::default();
            let first = walk_via_zarrs(&store, "/g", &semaphore, false, true, None, &cell)
                .await
                .expect("first");
            assert_eq!(walked(&first), tree(&[("/g", &["a"])]));
            let other = walk_via_zarrs(&store, "/q", &semaphore, true, true, None, &cell)
                .await
                .expect("other");
            assert_eq!(walked(&other), tree(&[("/q", &[]), ("/q/r", &["b"])]));
            assert_eq!(recording.take(), ["get zarr.json", "get zarr.json"]);
        });
    }

    /// A key of the root's map holding a name no node can have fails only
    /// the walks that take the children of its group (#199), as zarr-python
    /// refuses the opens of that group: a walk of another group opens, even
    /// one below it. An ancestor's walk within an open of a group below it
    /// (`include_ancestor_coords`) leaves such a key out. No such key is
    /// ever read from the store.
    #[test]
    fn a_key_no_node_can_have_fails_only_the_walks_that_reach_it() {
        crate::runtime::handle().block_on(async {
            let semaphore = Arc::new(Semaphore::new(2));
            let recording = Recording::new();
            let root = consolidated_root(&[
                ("g1", group_json()),
                ("g1/a", array_json()),
                ("g2", group_json()),
                ("g2/a", array_json()),
                ("g2/..", group_json()),
                ("g2/h", group_json()),
                ("g2/h/..", array_json()),
                ("g2/h/k", group_json()),
                ("g2/h/k/c", array_json()),
            ]);
            recording.put("zarr.json", &root).await;
            let store: AsyncReadableListableStorage = recording.clone();
            let invalid = |what: &str, path: &str, name: &str, key: &str| {
                format!(
                    "failed to list {what} in {path}: invalid node path invalid node name \
                     `{name}` in '{key}'"
                )
            };
            for (path, recursive, expected) in [
                ("/g1", true, Ok(tree(&[("/g1", &["a"])]))),
                ("/g1", false, Ok(tree(&[("/g1", &["a"])]))),
                ("/", false, Ok(tree(&[("/", &[])]))),
                ("/g2/h/k", true, Ok(tree(&[("/g2/h/k", &["c"])]))),
                ("/g2", false, Err(invalid("arrays", "/g2", "..", "g2/.."))),
                (
                    "/g2",
                    true,
                    Err(invalid("child groups", "/g2", "..", "g2/..")),
                ),
                (
                    "/",
                    true,
                    Err(invalid("child groups", "/g2", "..", "g2/..")),
                ),
                (
                    "/g2/h",
                    false,
                    Err(invalid("arrays", "/g2/h", "..", "g2/h/..")),
                ),
                (
                    "/g2/h",
                    true,
                    Err(invalid("child groups", "/g2/h", "..", "g2/h/..")),
                ),
            ] {
                let walked = walk_fresh(&store, path, &semaphore, recursive, true, None)
                    .await
                    .map(|nodes| walked(&nodes))
                    .map_err(|err| err.to_string());
                assert_eq!(walked, expected, "{path} recursive={recursive}");
            }
            // `open_datatree(group="/g2/h/k")`: the subtree, then each
            // ancestor for its arrays; `/g2/h`'s refused array is left out.
            let cell = RootCell::default();
            walk_via_zarrs(&store, "/g2/h/k", &semaphore, true, true, None, &cell)
                .await
                .expect("subtree");
            for (ancestor, arrays) in [("/g2/h", &[][..]), ("/g2", &["a"][..]), ("/", &[][..])] {
                let nodes = walk_via_zarrs(&store, ancestor, &semaphore, false, true, None, &cell)
                    .await
                    .expect("ancestor");
                assert_eq!(walked(&nodes), tree(&[(ancestor, arrays)]), "{ancestor}");
            }
            let calls = recording.take();
            assert!(
                calls.iter().all(|call| call == "get zarr.json"),
                "{calls:?}"
            );
        });
    }

    /// Groups taken from consolidated metadata come in pre-order, siblings
    /// by name, as a walk of the store gives them: below a group the map
    /// gives, `/g/h` and its child before `/g/i` (#199).
    #[test]
    fn groups_from_a_map_come_in_pre_order() {
        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            let root = consolidated_root(&[
                ("g", group_json()),
                ("g/h", group_json()),
                ("g/h/k", group_json()),
                ("g/i", group_json()),
                ("g/i/a", array_json()),
            ]);
            recording.put("zarr.json", &root).await;
            let store: AsyncReadableListableStorage = recording.clone();
            let semaphore = Arc::new(Semaphore::new(2));
            for start in ["/", "/g"] {
                let nodes = walk_fresh(&store, start, &semaphore, true, true, None)
                    .await
                    .expect("walk");
                let paths: Vec<&str> = nodes.iter().map(|node| node.path.as_str()).collect();
                let below = ["/g", "/g/h", "/g/h/k", "/g/i"];
                let expected = if start == "/" {
                    [&["/"][..], &below].concat()
                } else {
                    below.to_vec()
                };
                assert_eq!(paths, expected, "start={start}");
            }
        });
    }

    /// A map of a chain of groups thousands deep (one `zarr.json` can name
    /// one) is walked in a loop: the walk does not recurse over the depth
    /// of the map's tree, here on a thread of a 256 KiB stack, nor does the
    /// map, built or dropped (#199).
    #[test]
    fn a_deep_map_is_walked_without_recursion() {
        const DEPTH: usize = 3000;
        let entries: Vec<(String, serde_json::Value)> = (1..=DEPTH)
            .map(|depth| (vec!["a"; depth].join("/"), group_json()))
            .collect();
        let entries: Vec<(&str, serde_json::Value)> = entries
            .iter()
            .map(|(key, json)| (key.as_str(), json.clone()))
            .collect();
        let root = consolidated_root(&entries);
        let walked = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || {
                crate::runtime::handle().block_on(async {
                    let recording = Recording::new();
                    recording.put("zarr.json", &root).await;
                    let store: AsyncReadableListableStorage = recording.clone();
                    let semaphore = Arc::new(Semaphore::new(2));
                    let mut counts = Vec::new();
                    for start in ["/", "/a/a"] {
                        let nodes = walk_fresh(&store, start, &semaphore, true, true, None)
                            .await
                            .expect("walk");
                        let deepest = nodes.last().map(|node| node.path.matches('/').count());
                        counts.push((nodes.len(), deepest));
                    }
                    counts
                })
            })
            .expect("thread")
            .join()
            .expect("no overflow");
        assert_eq!(walked, [(DEPTH + 1, Some(DEPTH)), (DEPTH - 1, Some(DEPTH))]);
    }

    /// A node built from the metadata a listing read, or from consolidated
    /// metadata (#199), fails as opening it would have, with the same
    /// error: an array whose metadata holds a field marked
    /// `must_understand`, an unknown codec or data type; a group with such
    /// a field.
    ///
    /// The walk's checks mirror zarrs's private `validate_metadata` (see
    /// [`validate_group_metadata`]), so this test is what notices when a
    /// zarrs release changes it. One change zarrs has in waiting: its check
    /// of `extensions[*].must_understand` is commented out in 0.23.15, which
    /// reads `extensions` as an additional field and refuses it whatever its
    /// `must_understand` (an array is not an object that can say `false`).
    /// The `extensions` cases ask only that the walk and the open agree,
    /// built or refused, so they hold today and fail if a release makes the
    /// open refuse what the walk builds, or the reverse.
    #[test]
    fn nodes_built_from_a_listing_fail_as_their_open_would() {
        crate::runtime::handle().block_on(async {
            let field = serde_json::json!({"must_understand": true, "k": 1});
            let mut must_understand = array_json();
            must_understand["ext"] = field.clone();
            let mut codec = array_json();
            codec["codecs"][0]["name"] = "no-such-codec".into();
            let mut dtype = array_json();
            dtype["data_type"] = "float1024".into();
            let group_json =
                || -> serde_json::Value { serde_json::from_str(GROUP_ZARR_JSON).expect("group") };
            let mut group = group_json();
            group["ext"] = field;
            let extended = |mut metadata: serde_json::Value, must_understand: bool| {
                metadata["extensions"] =
                    serde_json::json!([{"name": "foo", "must_understand": must_understand}]);
                metadata
            };
            let semaphore = Arc::new(Semaphore::new(2));
            // The key, its metadata, and whether the open must refuse it.
            for (key, metadata, refused) in [
                ("g/a", must_understand, true),
                ("g/a", codec, true),
                ("g/a", dtype, true),
                ("g/h", group, true),
                ("g/a", extended(array_json(), true), false),
                ("g/a", extended(array_json(), false), false),
                ("g/h", extended(group_json(), true), false),
                ("g/h", extended(group_json(), false), false),
            ] {
                let recording = Recording::new();
                recording.put("zarr.json", GROUP_ZARR_JSON).await;
                recording.put("g/zarr.json", GROUP_ZARR_JSON).await;
                recording
                    .put(&format!("{key}/zarr.json"), &metadata.to_string())
                    .await;
                let store: AsyncReadableListableStorage = recording.clone();
                let path = format!("/{key}");
                let opened = if key == "g/h" {
                    Group::async_open(store.clone(), &path)
                        .await
                        .map(drop)
                        .map_err(|err| map_group_open_err(&path, " during walk", err).to_string())
                } else {
                    Array::async_open(store.clone(), &path)
                        .await
                        .map(drop)
                        .map_err(|err| {
                            RustytreeError::Other(format!("failed to open array {path}: {err}"))
                                .to_string()
                        })
                };
                let case = format!("{key} {metadata}");
                assert!(!refused || opened.is_err(), "{case}: opened");
                // `recursive=false` does not visit `/g/h`.
                let walks: &[(&str, bool)] = if key == "g/h" {
                    &[("/", true), ("/g", true)]
                } else {
                    &[("/", true), ("/g", true), ("/g", false)]
                };
                // The same node taken from the root's consolidated metadata
                // (#199), which the walk trusts: nothing else is read.
                let consolidated = Recording::new();
                consolidated
                    .put(
                        "zarr.json",
                        &consolidated_root(&[("g", group_json()), (key, metadata.clone())]),
                    )
                    .await;
                let from_map: AsyncReadableListableStorage = consolidated.clone();
                for (store, source) in [(&store, "listing"), (&from_map, "consolidated")] {
                    for &(root, recursive) in walks {
                        let walk = walk_fresh(store, root, &semaphore, recursive, true, None)
                            .await
                            .map(drop)
                            .map_err(|err| {
                                assert!(matches!(err, RustytreeError::Other(_)), "{err}");
                                err.to_string()
                            });
                        assert_eq!(
                            walk, opened,
                            "{case} {source} root={root} recursive={recursive}"
                        );
                    }
                }
                let calls = consolidated.take();
                assert!(
                    calls.iter().all(|c| c == "get zarr.json"),
                    "{case}: {calls:?}"
                );
            }
        });
    }

    /// A field not marked `must_understand` is accepted, on a node built from
    /// a listing or from consolidated metadata.
    #[test]
    fn fields_not_marked_must_understand_are_accepted() {
        crate::runtime::handle().block_on(async {
            let ignored = serde_json::json!({"must_understand": false, "k": 1});
            let semaphore = Arc::new(Semaphore::new(2));
            let recording = Recording::new();
            let mut array = array_json();
            array["ext"] = ignored.clone();
            let mut group: serde_json::Value =
                serde_json::from_str(GROUP_ZARR_JSON).expect("group");
            group["ext"] = ignored;
            recording.put("zarr.json", GROUP_ZARR_JSON).await;
            recording.put("g/zarr.json", &group.to_string()).await;
            recording.put("g/a/zarr.json", &array.to_string()).await;
            let consolidated = Recording::new();
            consolidated
                .put(
                    "zarr.json",
                    &consolidated_root(&[("g", group), ("g/a", array)]),
                )
                .await;
            for recording in [recording, consolidated] {
                let store: AsyncReadableListableStorage = recording.clone();
                let nodes = walk_fresh(&store, "/", &semaphore, true, true, None)
                    .await
                    .expect("walk");
                assert_eq!(walked(&nodes), tree(&[("/", &[]), ("/g", &["a"])]));
            }
        });
    }

    /// The `zarr.json` of an int32 array of shape `[10]` whose `rectilinear`
    /// grid declares a run of 2**40 chunks, which zarrs would list (#219).
    fn huge_run_json() -> serde_json::Value {
        let grid = rectilinear_grid("[[[1, 1099511627776]]]");
        serde_json::to_value(metadata_on(&[10], &grid)).expect("array metadata")
    }

    /// The error a walk or open gave is the refused grid of the array at
    /// `path`.
    fn assert_refused(err: &RustytreeError, path: &str) {
        assert!(
            matches!(err, RustytreeError::ChunkGrid { path: at, .. } if at == path),
            "{err}"
        );
    }

    /// #219: an array whose grid zarrs would list too many chunks of fails
    /// the walk with the refusal, before zarrs builds it, from a listing or
    /// from consolidated metadata, recursive or not.
    #[test]
    fn a_walk_refuses_a_grid_zarrs_would_list_too_many_chunks_of() {
        crate::runtime::handle().block_on(async {
            let semaphore = Arc::new(Semaphore::new(2));
            let listing = Recording::new();
            listing.put("zarr.json", GROUP_ZARR_JSON).await;
            listing.put("g/zarr.json", GROUP_ZARR_JSON).await;
            listing
                .put("g/a/zarr.json", &huge_run_json().to_string())
                .await;
            let group: serde_json::Value = serde_json::from_str(GROUP_ZARR_JSON).expect("group");
            let consolidated = Recording::new();
            consolidated
                .put(
                    "zarr.json",
                    &consolidated_root(&[("g", group), ("g/a", huge_run_json())]),
                )
                .await;
            for (store, trust) in [(listing, false), (consolidated, true)] {
                let store: AsyncReadableListableStorage = store;
                for (root, recursive) in [("/", true), ("/g", true), ("/g", false)] {
                    let err = walk_fresh(&store, root, &semaphore, recursive, trust, None)
                        .await
                        .err()
                        .expect("a refused grid");
                    assert_refused(&err, "/g/a");
                }
            }
        });
    }

    /// #219, on an icechunk repository: the walk of a session refuses the
    /// grid as the plain walk does.
    #[test]
    fn an_icechunk_walk_refuses_a_grid_zarrs_would_list_too_many_chunks_of() {
        let dir = unique_temp_dir("walk-huge-run");
        crate::runtime::handle().block_on(async {
            let storage = new_local_filesystem_storage(&dir)
                .await
                .expect("create local storage");
            let repo = Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let store = AsyncIcechunkStore::new(
                repo.writable_session("main")
                    .await
                    .expect("writable session"),
            );
            put_icechunk_nodes(&store, &["/", "/g"], &[]).await;
            store
                .set(
                    &zarr_json_key("/g/a"),
                    huge_run_json().to_string().into_bytes().into(),
                )
                .await
                .expect("store the array");
            let session = store.session();
            for (root, recursive) in [("/", true), ("/g", false)] {
                let err = walk_session(&session, root, recursive)
                    .await
                    .expect_err("a refused grid");
                assert_refused(&err, "/g/a");
            }
        });
    }

    /// Arrays by path for the tests of the budget of one open (#226): `/v`
    /// and `/g/v` list 4 chunks each, `/g/h/v` 5, and `/g/r`, on a regular
    /// grid of 2**40 chunks, none.
    fn budget_arrays() -> [(&'static str, serde_json::Value); 4] {
        let on = |shape: u64, grid: &str| {
            serde_json::to_value(metadata_on(&[shape], grid)).expect("array metadata")
        };
        let four = on(10, &rectilinear_grid("[[4, [2, 3]]]"));
        let regular = r#"{"name": "regular", "configuration": {"chunk_shape": [1]}}"#;
        [
            ("v", four.clone()),
            ("g/v", four),
            ("g/r", on(1 << 40, regular)),
            ("g/h/v", on(10, &rectilinear_grid("[[[2, 5]]]"))),
        ]
    }

    /// Check opens of a store of `budget_arrays` against the chunks each
    /// lists: of `(root, recursive, ancestors)`, the open passes with a
    /// budget of exactly that many and fails with one less, with an error
    /// giving the total and the budget. `walk` opens the store with a budget.
    /// Returns the arrays the failed opens named.
    async fn assert_opens_count(
        walk: impl AsyncFn(&str, bool, bool, &ChunkBudget) -> crate::error::Result<Vec<NodeData>>,
    ) -> Vec<String> {
        let mut named = Vec::new();
        for (root, recursive, ancestors, listed) in [
            ("/", true, false, 13),
            // A part of the store counts what it opens, ancestors included.
            ("/g", true, false, 9),
            ("/g", false, false, 4),
            ("/g/h", true, false, 5),
            ("/g/h", true, true, 13),
        ] {
            let case = format!("{root} recursive={recursive} ancestors={ancestors}");
            let budget = ChunkBudget::new(listed);
            if let Err(err) = walk(root, recursive, ancestors, &budget).await {
                panic!("{case}: {err}");
            }
            assert_eq!(budget.listed.load(Ordering::Relaxed), listed, "{case}");
            let err = walk(root, recursive, ancestors, &ChunkBudget::new(listed - 1))
                .await
                .err()
                .unwrap_or_else(|| panic!("{case}: opened over the budget"));
            let RustytreeError::ChunkGrid {
                path,
                refusal: GridRefusal::OverBudget { total, budget, .. },
            } = err
            else {
                panic!("{case}: {err}");
            };
            assert_eq!((total, budget), (listed, listed - 1), "{case}");
            named.push(path);
        }
        named
    }

    /// #226: the arrays of one open, each within `MAX_LISTED_CHUNKS`, share
    /// a budget of listed chunks: the one that crosses it is refused, from a
    /// listing or from consolidated metadata. A regular grid takes none of
    /// it, however many chunks it has.
    #[test]
    fn a_walk_refuses_the_array_that_crosses_the_budget() {
        crate::runtime::handle().block_on(async {
            let semaphore = Arc::new(Semaphore::new(2));
            let group: serde_json::Value = serde_json::from_str(GROUP_ZARR_JSON).expect("group");
            let mut nodes = vec![("g", group.clone()), ("g/h", group)];
            nodes.extend(budget_arrays());
            let listing = Recording::new();
            listing.put("zarr.json", GROUP_ZARR_JSON).await;
            for (path, metadata) in &nodes {
                listing
                    .put(&format!("{path}/zarr.json"), &metadata.to_string())
                    .await;
            }
            let consolidated = Recording::new();
            consolidated
                .put("zarr.json", &consolidated_root(&nodes))
                .await;
            for (store, trust) in [(listing, false), (consolidated, true)] {
                let store: AsyncReadableListableStorage = store;
                let named = assert_opens_count(async |root, recursive, ancestors, budget| {
                    walk_with_ancestors(
                        &store,
                        root,
                        &semaphore,
                        recursive,
                        trust,
                        ancestors,
                        None,
                        &RootCell::default(),
                        budget,
                    )
                    .await
                })
                .await;
                // The walk builds in a fixed order: the last array crosses.
                assert_eq!(named, ["/g/h/v", "/g/h/v", "/g/v", "/g/h/v", "/v"]);
            }
        });
    }

    /// #226, on an icechunk repository, whose walk builds the groups on
    /// several threads: whichever array crosses the budget, the open fails
    /// with the same total.
    #[test]
    fn an_icechunk_walk_refuses_an_array_that_crosses_the_budget() {
        let dir = unique_temp_dir("walk-budget");
        crate::runtime::handle().block_on(async {
            let storage = new_local_filesystem_storage(&dir)
                .await
                .expect("create local storage");
            let repo = Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let store = AsyncIcechunkStore::new(
                repo.writable_session("main")
                    .await
                    .expect("writable session"),
            );
            put_icechunk_nodes(&store, &["/", "/g", "/g/h"], &[]).await;
            for (path, metadata) in budget_arrays() {
                store
                    .set(
                        &zarr_json_key(&format!("/{path}")),
                        metadata.to_string().into_bytes().into(),
                    )
                    .await
                    .expect("store the array");
            }
            let session = store.session();
            let store: AsyncReadableListableStorage =
                Arc::new(AsyncIcechunkStore::from(session.clone()));
            assert_opens_count(async |root, recursive, ancestors, budget| {
                if ancestors {
                    walk_icechunk_with_ancestors(&session, &store, root, recursive, None, budget)
                        .await
                } else {
                    walk_icechunk_session_snapshot(&session, &store, root, recursive, None, budget)
                        .await
                }
            })
            .await;
        });
    }

    /// `open_array`, the open of a pickled array handle, opens an array as
    /// zarrs's `Array::async_open` does, with the same requests, the same
    /// metadata and the same errors, and refuses a grid zarrs would list
    /// too many chunks of before zarrs builds it.
    #[test]
    fn open_array_opens_as_zarrs_does_and_refuses_a_huge_grid() {
        let on_error = |err: ArrayCreateError| RustytreeError::Other(err.to_string());
        crate::runtime::handle().block_on(async {
            let mut must_understand = array_json();
            must_understand["ext"] = serde_json::json!({"must_understand": true});
            let v2 = r#"{"zarr_format": 2, "shape": [3], "chunks": [3], "dtype": "<f8",
                "compressor": null, "fill_value": 0, "order": "C", "filters": null}"#;
            let cases: [(&str, String); 6] = [
                ("a/zarr.json", array_json().to_string()),
                ("a/zarr.json", must_understand.to_string()),
                ("a/zarr.json", "{not json".to_string()),
                ("a/zarr.json", GROUP_ZARR_JSON.to_string()),
                ("a/.zarray", v2.to_string()),
                ("b/zarr.json", array_json().to_string()),
            ];
            for (key, value) in cases {
                let store = Recording::new();
                store.put(key, &value).await;
                let readable: AsyncReadableListableStorage = store.clone();
                let opened = |array: Array<dyn AsyncReadableListableStorageTraits>| {
                    serde_json::to_value(array.metadata()).expect("metadata")
                };
                let zarrs = Array::async_open(readable.clone(), "/a")
                    .await
                    .map(opened)
                    .map_err(|err| err.to_string());
                let zarrs_calls = store.take();
                let ours = open_array(readable, "/a", "/a", on_error)
                    .await
                    .map(opened)
                    .map_err(|err| err.to_string());
                assert_eq!(ours, zarrs, "{key} {value}");
                assert_eq!(store.take(), zarrs_calls, "{key} {value}");
            }
            let store = Recording::new();
            store.put("a/zarr.json", &huge_run_json().to_string()).await;
            let store: AsyncReadableListableStorage = store;
            let err = open_array(store, "/a", "/a", on_error)
                .await
                .err()
                .expect("a refused grid");
            assert_refused(&err, "/a");
        });
    }

    /// The walks an `open_datatree(group=path)` made before #200, one call
    /// of the Python open each, sharing the open's root read: `path`'s
    /// subtree, then each ancestor with `recursive=false`, closest first.
    async fn walks_one_by_one(
        store: &AsyncReadableListableStorage,
        path: &str,
        semaphore: &Arc<Semaphore>,
        trust: bool,
    ) -> crate::error::Result<Vec<NodeData>> {
        let root = RootCell::default();
        let mut nodes = walk_via_zarrs(store, path, semaphore, true, trust, None, &root).await?;
        for ancestor in ancestors_of(path).iter().rev() {
            nodes.extend(
                walk_via_zarrs(store, ancestor, semaphore, false, trust, None, &root).await?,
            );
        }
        Ok(nodes)
    }

    /// Everything a walk gives of each node, in order: its path and attrs,
    /// and each array's path, dims, dtype, shape, attrs, signature and
    /// metadata.
    fn described(nodes: &[NodeData]) -> Vec<String> {
        nodes
            .iter()
            .map(|node| {
                let vars: Vec<String> = node
                    .vars
                    .iter()
                    .map(|var| {
                        format!(
                            "{} {:?} {} {:?} {:?} {:?} {}",
                            var.path,
                            var.dims,
                            var.dtype,
                            var.shape,
                            var.attrs,
                            var.sig,
                            serde_json::to_string(var.array.metadata()).expect("metadata"),
                        )
                    })
                    .collect();
                format!("{} {:?} {vars:?}", node.path, node.attrs)
            })
            .collect()
    }

    /// The store the ancestor walks of #200 are checked on: below the root
    /// (array `x`), `/g` (array `a`) beside `/s`, `/g/h` (array `c`) beside
    /// `/g/t`, and `/g/h/k` (array `e`); each of `/s` and `/g/t` holds an
    /// array too. By key, the metadata of each node.
    fn ancestor_store() -> BTreeMap<String, String> {
        let group = GROUP_ZARR_JSON.to_string();
        let array = array_json().to_string();
        let mut store = BTreeMap::new();
        for key in ["", "g/", "s/", "g/h/", "g/t/", "g/h/k/"] {
            store.insert(format!("{key}zarr.json"), group.clone());
        }
        for key in ["x/", "g/a/", "s/b/", "g/h/c/", "g/t/d/", "g/h/k/e/"] {
            store.insert(format!("{key}zarr.json"), array.clone());
        }
        store
    }

    /// The root's consolidated metadata of [`ancestor_store`], each node's
    /// entry its metadata there, and `extra` entries.
    fn ancestor_map(extra: &[(&str, serde_json::Value)]) -> String {
        let mut entries: Vec<(&str, serde_json::Value)> = vec![
            ("x", array_json()),
            ("g", group_json()),
            ("g/a", array_json()),
            ("s", group_json()),
            ("s/b", array_json()),
            ("g/h", group_json()),
            ("g/h/c", array_json()),
            ("g/t", group_json()),
            ("g/t/d", array_json()),
            ("g/h/k", group_json()),
            ("g/h/k/e", array_json()),
        ];
        entries.retain(|(key, _)| extra.iter().all(|(other, _)| other != key));
        entries.extend(extra.iter().cloned());
        consolidated_root(&entries)
    }

    /// A store's metadata, changed by `edits`: each key set to a value, or
    /// removed (`None`).
    fn edited(edits: &[(&str, Option<String>)]) -> BTreeMap<String, String> {
        let mut store = ancestor_store();
        for (key, value) in edits {
            match value {
                Some(value) => store.insert((*key).to_string(), value.clone()),
                None => store.remove(*key),
            };
        }
        store
    }

    /// The variants of [`ancestor_store`] the #200 walk is checked on: each
    /// broken or changed in one or two places, by name.
    #[expect(clippy::too_many_lines, reason = "one table of cases")]
    fn ancestor_cases() -> Vec<(&'static str, BTreeMap<String, String>)> {
        let invalid = || Some("{not json".to_string());
        let array = || Some(array_json().to_string());
        let v2 = || Some(r#"{"zarr_format": 2}"#.to_string());
        let must_understand = |mut metadata: serde_json::Value| {
            metadata["ext"] = serde_json::json!({"must_understand": true});
            Some(metadata.to_string())
        };
        let v2_array = r#"{"zarr_format": 2, "shape": [3], "chunks": [3], "dtype": "<f8",
            "compressor": null, "fill_value": 0, "order": "C", "filters": null}"#;
        let mut stale = group_json();
        stale["attributes"] = serde_json::json!({"title": "old"});
        let mut fresh = group_json();
        fresh["attributes"] = serde_json::json!({"title": "new"});
        let mut g_map: serde_json::Value = serde_json::from_str(&consolidated_root(&[
            ("a", array_json()),
            ("h", group_json()),
            ("h/c", array_json()),
        ]))
        .expect("map");
        g_map["attributes"] = serde_json::json!({"title": "g"});
        vec![
            ("clean", edited(&[])),
            ("root invalid", edited(&[("zarr.json", invalid())])),
            ("root missing", edited(&[("zarr.json", None)])),
            (
                "root zarr v2",
                edited(&[("zarr.json", None), (".zgroup", v2())]),
            ),
            ("root is an array", edited(&[("zarr.json", array())])),
            (
                "root's array invalid",
                edited(&[("x/zarr.json", invalid())]),
            ),
            ("sibling invalid", edited(&[("s/zarr.json", invalid())])),
            (
                "sibling zarr v2 in zarr.json",
                edited(&[("s/zarr.json", v2())]),
            ),
            (
                "parent's sibling invalid",
                edited(&[("g/t/zarr.json", invalid())]),
            ),
            ("parent missing", edited(&[("g/zarr.json", None)])),
            ("parent invalid", edited(&[("g/zarr.json", invalid())])),
            (
                "parent zarr v2 in zarr.json",
                edited(&[("g/zarr.json", v2())]),
            ),
            (
                "parent must_understand",
                edited(&[("g/zarr.json", must_understand(group_json()))]),
            ),
            (
                "parent's array must_understand",
                edited(&[("g/a/zarr.json", must_understand(array_json()))]),
            ),
            (
                "parent's array zarr v2",
                edited(&[
                    ("g/a/zarr.json", None),
                    ("g/a/.zarray", Some(v2_array.to_string())),
                ]),
            ),
            ("group missing", edited(&[("g/h/zarr.json", None)])),
            ("group is an array", edited(&[("g/h/zarr.json", array())])),
            ("group invalid", edited(&[("g/h/zarr.json", invalid())])),
            (
                "group must_understand",
                edited(&[("g/h/zarr.json", must_understand(group_json()))]),
            ),
            (
                "subtree broken",
                edited(&[("g/h/k/e/zarr.json", invalid())]),
            ),
            (
                "subtree and an ancestor broken",
                edited(&[("g/h/k/e/zarr.json", invalid()), ("s/zarr.json", invalid())]),
            ),
            (
                "group and its parent's listing broken",
                edited(&[("g/h/zarr.json", invalid()), ("g/t/zarr.json", invalid())]),
            ),
            (
                "group missing, its parent's listing broken",
                edited(&[("g/h/zarr.json", None), ("g/t/zarr.json", invalid())]),
            ),
            (
                "parent and root broken",
                edited(&[("g/zarr.json", invalid()), ("x/zarr.json", invalid())]),
            ),
            (
                "parent with a map",
                edited(&[("g/zarr.json", Some(g_map.to_string()))]),
            ),
            (
                "root map",
                edited(&[("zarr.json", Some(ancestor_map(&[])))]),
            ),
            (
                "root map, stale",
                edited(&[
                    ("zarr.json", Some(ancestor_map(&[("g", stale)]))),
                    ("g/zarr.json", Some(fresh.to_string())),
                    ("g/new/zarr.json", Some(GROUP_ZARR_JSON.to_string())),
                ]),
            ),
            (
                "root map, keys no node can have",
                edited(&[(
                    "zarr.json",
                    Some(ancestor_map(&[
                        ("g/..", group_json()),
                        ("g/h/..", array_json()),
                        ("..", array_json()),
                    ])),
                )]),
            ),
            (
                "root map without the group",
                edited(&[(
                    "zarr.json",
                    Some(consolidated_root(&[
                        ("x", array_json()),
                        ("g", group_json()),
                        ("g/a", array_json()),
                    ])),
                )]),
            ),
            (
                "root map names the group an array",
                edited(&[("zarr.json", Some(ancestor_map(&[("g/h", array_json())])))]),
            ),
            (
                "root map, broken parent in the store",
                edited(&[
                    ("zarr.json", Some(ancestor_map(&[]))),
                    ("g/zarr.json", invalid()),
                    ("s/zarr.json", invalid()),
                ]),
            ),
        ]
    }

    /// #200: the walk of a group and its ancestors in one call gives what
    /// the walks it replaces gave, one after the other: the same nodes, or
    /// the same error (the subtree's first, then each ancestor's, closest
    /// first), on every case of [`ancestor_cases`], at every depth, with
    /// and without consolidated metadata. It sends no request those walks
    /// did not, failing or not (so a failing open costs what it did); when
    /// it opens, it reads each `zarr.json` once.
    #[test]
    fn a_walk_with_ancestors_is_the_walks_it_replaces() {
        crate::runtime::handle().block_on(async {
            let semaphore = Arc::new(Semaphore::new(2));
            for (case, contents) in ancestor_cases() {
                let recording = Recording::new();
                for (key, value) in &contents {
                    recording.put(key, value).await;
                }
                let store: AsyncReadableListableStorage = recording.clone();
                for path in ["/g", "/g/h", "/g/h/k"] {
                    for trust in [true, false] {
                        let case = format!("{case}: {path} trust={trust}");
                        let before = walks_one_by_one(&store, path, &semaphore, trust)
                            .await
                            .map(|nodes| described(&nodes))
                            .map_err(|err| format!("{err:?}"));
                        let before_calls = recording.take();
                        let calls_before = counted(&before_calls);
                        let root = RootCell::default();
                        let after = walk_with_ancestors(
                            &store,
                            path,
                            &semaphore,
                            true,
                            trust,
                            true,
                            None,
                            &root,
                            &ChunkBudget::default(),
                        )
                        .await
                        .map(|nodes| described(&nodes))
                        .map_err(|err| format!("{err:?}"));
                        let calls = recording.take();
                        assert_eq!(after, before, "{case}");
                        for (call, n) in counted(&calls) {
                            let was = calls_before.get(call).copied().unwrap_or(0);
                            assert!(n <= was, "{case}: {call} {n} > {was}: {calls:?}");
                        }
                        if after.is_ok() {
                            let reads = reads(&calls);
                            assert!(reads.values().all(|&n| n == 1), "{case}: {calls:?}");
                        }
                    }
                }
            }
        });
    }

    /// #200: on a store without consolidated metadata, the walk of `/g/h`
    /// and its ancestors reads the root's `zarr.json`, each child of each
    /// ancestor (the siblings `/s` and `/g/t` too: only its metadata tells
    /// a group from an array) and the subtree's nodes, each once, and lists
    /// each ancestor and each group of the subtree once; nothing below a
    /// sibling. The walks it replaces read `/g`'s and `/g/h`'s twice.
    #[test]
    fn a_walk_with_ancestors_reads_each_zarr_json_once() {
        crate::runtime::handle().block_on(async {
            let semaphore = Arc::new(Semaphore::new(2));
            let recording = Recording::new();
            for (key, value) in &ancestor_store() {
                recording.put(key, value).await;
            }
            let store: AsyncReadableListableStorage = recording.clone();
            for trust in [true, false] {
                let root = RootCell::default();
                let nodes = walk_with_ancestors(
                    &store,
                    "/g/h",
                    &semaphore,
                    true,
                    trust,
                    true,
                    None,
                    &root,
                    &ChunkBudget::default(),
                )
                .await
                .expect("walk");
                assert_eq!(
                    walked(&nodes),
                    tree(&[
                        ("/g/h", &["c"]),
                        ("/g/h/k", &["e"]),
                        ("/g", &["a"]),
                        ("/", &["x"]),
                    ])
                );
                let calls = recording.take();
                let expected: BTreeMap<&str, usize> = [
                    "zarr.json",
                    "x/zarr.json",
                    "g/zarr.json",
                    "s/zarr.json",
                    "g/a/zarr.json",
                    "g/h/zarr.json",
                    "g/t/zarr.json",
                    "g/h/c/zarr.json",
                    "g/h/k/zarr.json",
                    "g/h/k/e/zarr.json",
                ]
                .into_iter()
                .map(|key| (key, 1))
                .collect();
                assert_eq!(reads(&calls), expected, "trust={trust}: {calls:?}");
                let mut listed: Vec<&str> = calls
                    .iter()
                    .filter_map(|call| call.strip_prefix("list_dir "))
                    .collect();
                listed.sort_unstable();
                assert_eq!(listed, ["", "g/", "g/h/", "g/h/k/"], "trust={trust}");

                walks_one_by_one(&store, "/g/h", &semaphore, trust)
                    .await
                    .expect("walks");
                let before = recording.take();
                let twice: Vec<&str> = reads(&before)
                    .into_iter()
                    .filter_map(|(key, n)| (n > 1).then_some(key))
                    .collect();
                assert_eq!(twice, ["g/h/zarr.json", "g/zarr.json"], "trust={trust}");
            }
        });
    }

    /// #200: `walk_recursive` walks the ancestors of a group below the
    /// root only when asked, after the group's subtree, closest first.
    #[test]
    fn walk_recursive_walks_the_ancestors_when_asked() {
        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            for (key, value) in &ancestor_store() {
                recording.put(key, value).await;
            }
            for ancestors in [false, true] {
                let nodes = walk_recursive(
                    WalkSource::Vanilla(recording.clone()),
                    "/g/h",
                    None,
                    true,
                    true,
                    ancestors,
                    None,
                    false,
                    &no_drops(),
                )
                .await
                .expect("walk");
                let paths: Vec<&str> = nodes.iter().map(|node| node.path.as_str()).collect();
                let expected: &[&str] = if ancestors {
                    &["/g/h", "/g/h/k", "/g", "/"]
                } else {
                    &["/g/h", "/g/h/k"]
                };
                assert_eq!(paths, expected, "ancestors={ancestors}");
            }
        });
    }

    #[test]
    fn ancestors_of_goes_from_the_root_down() {
        assert_eq!(ancestors_of("/"), Vec::<String>::new());
        assert_eq!(ancestors_of(""), Vec::<String>::new());
        assert_eq!(ancestors_of("/a"), ["/"]);
        assert_eq!(ancestors_of("/a/"), ["/"]);
        assert_eq!(ancestors_of("/a/__b/c"), ["/", "/a", "/a/__b"]);
    }

    /// The `s3://` open names the key of the group whose walk failed: an
    /// ancestor's when it is the one not found (#200).
    #[test]
    fn failed_walk_names_the_missing_ancestor() {
        let not_found = |path: &str| RustytreeError::NotFound(group_not_found_message(path));
        for (err, ancestors, expected) in [
            (not_found("/a"), true, "/a"),
            (not_found("/"), true, "/"),
            (not_found("/a/b"), true, "/a/b"),
            (not_found("/a/b/c"), true, "/a/b"),
            (not_found("/a"), false, "/a/b"),
            (not_found("/x"), true, "/a/b"),
            (
                RustytreeError::Other(group_not_found_message("/a")),
                true,
                "/a/b",
            ),
        ] {
            assert_eq!(failed_walk(&err, "/a/b", ancestors), expected, "{err:?}");
        }
    }

    /// #200, icechunk: the walk of a group and its ancestors on one session
    /// gives what the walks it replaces gave, one call each: the subtree,
    /// then each ancestor with `recursive=false`, closest first, stopping
    /// at a group not found (the Python open raises `KeyError` there).
    #[test]
    fn icechunk_walk_with_ancestors_is_the_walks_it_replaces() {
        let dir = unique_temp_dir("walk-ancestors");
        let budget = &ChunkBudget::default();
        crate::runtime::handle().block_on(async {
            let storage = new_local_filesystem_storage(&dir)
                .await
                .expect("create local storage");
            let repo = Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            let writer = AsyncIcechunkStore::new(
                repo.writable_session("main")
                    .await
                    .expect("writable session"),
            );
            put_icechunk_nodes(
                &writer,
                &["/", "/g", "/s", "/g/h", "/g/t", "/g/h/k", "/n/m"],
                &[
                    "/x", "/g/a", "/s/b", "/g/h/c", "/g/t/d", "/g/h/k/e", "/n/m/f",
                ],
            )
            .await;
            writer
                .session()
                .write()
                .await
                .commit("init")
                .execute()
                .await
                .expect("commit");
            let session = Arc::new(RwLock::new(
                repo.readonly_session(&VersionInfo::BranchTipRef("main".to_string()))
                    .await
                    .expect("read-only session"),
            ));
            let store: AsyncReadableListableStorage =
                Arc::new(AsyncIcechunkStore::from(session.clone()));
            for path in ["/g", "/g/h", "/g/h/k", "/nope", "/g/a", "/n/m", "/n"] {
                let mut before =
                    walk_icechunk_session_snapshot(&session, &store, path, true, None, budget)
                        .await
                        .map(|nodes| walked(&nodes))
                        .map_err(|err| format!("{err:?}"));
                if let Ok(nodes) = &mut before
                    && nodes.iter().any(|(node, _)| node == path)
                {
                    for ancestor in ancestors_of(path).iter().rev() {
                        let found = walk_icechunk_session_snapshot(
                            &session, &store, ancestor, false, None, budget,
                        )
                        .await
                        .expect("ancestor");
                        if found.is_empty() {
                            break;
                        }
                        nodes.extend(walked(&found));
                    }
                }
                let after =
                    walk_icechunk_with_ancestors(&session, &store, path, true, None, budget)
                        .await
                        .map(|nodes| walked(&nodes))
                        .map_err(|err| format!("{err:?}"));
                assert_eq!(after, before, "{path}");
            }
            assert_eq!(
                walk_icechunk_with_ancestors(&session, &store, "/g/h", true, None, budget)
                    .await
                    .map(|nodes| walked(&nodes))
                    .expect("walk"),
                tree(&[
                    ("/g/h", &["c"]),
                    ("/g/h/k", &["e"]),
                    ("/g", &["a"]),
                    ("/", &["x"]),
                ])
            );
        });
    }

    #[test]
    fn parent_of_root_and_descendants() {
        assert_eq!(parent_of("/"), "/");
        assert_eq!(parent_of("/foo"), "/");
        assert_eq!(parent_of("/foo/bar"), "/foo");
        assert_eq!(parent_of("/a/b/c"), "/a/b");
    }
}
