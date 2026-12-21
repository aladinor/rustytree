//! Nodes whose names start with `__` (issue #153).
//!
//! The Zarr v3 specification reserves the `__` prefix of node names, and
//! zarrs enforces it on every node path: `NodePath::new` refuses
//! `/c/__values__`, so `Group::async_open`, `Array::async_open` and
//! `Array::new_with_metadata` fail on such a node, and zarrs's child listing
//! drops a root child named so and fails on a deeper one. zarr-python and
//! icechunk read and list these nodes, and xarray writes one: a variable
//! named `None` is stored as the array `__values__`
//! (`xarray.backends.common.NONE_VAR_NAME`), which `engine="zarr"` reads
//! back as `None`.
//!
//! rustytree reads them as zarr-python does, with two pieces:
//!   - [`locate`] hands zarrs such a node through [`NodeRooted`], a store
//!     rooted at the node, where its path is `/`. Every other path, which
//!     is every node zarrs can open, goes to zarrs unchanged, on the store it
//!     was given.
//!   - [`child_nodes`] lists a group's children as zarrs's `async_children`
//!     does, with the same requests, without making a `NodePath` of them.
//!
//! It also holds [`Consolidated`], a group's consolidated metadata nested as
//! zarr-python nests it (#199), which takes its names as they are too.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::Deserialize;
use serde::de::value::SeqAccessDeserializer;
use serde::de::{
    DeserializeOwned, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor,
};
use serde_json::{Map, Value};
use zarrs::array::ArrayMetadata;
use zarrs::config::{UseConsolidatedMetadata, global_config};
use zarrs::group::{Group, GroupMetadata};
use zarrs::metadata::v2::{ArrayMetadataV2, GroupMetadataV2};
use zarrs::metadata::v3::{AdditionalFieldV3, AdditionalFieldsV3};
use zarrs::metadata_ext::group::consolidated_metadata::ConsolidatedMetadata;
use zarrs::node::{NodeCreateError, NodeMetadata, NodePath};
use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs_storage::{
    AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncReadableListableStorage,
    AsyncReadableStorageTraits, MaybeBytes, StorageError, StoreKey, StoreKeys, StoreKeysPrefixes,
    StorePrefix, StorePrefixes,
};

/// The store prefix of the node at `path` when zarrs refuses `path` only
/// because a name in it starts with `__`; `None` for a path zarrs accepts,
/// and for one it refuses for another reason (no leading `/`, an empty
/// name, a name made of periods only), which keeps zarrs's error.
pub(crate) fn reserved_name_prefix(path: &str) -> Option<StorePrefix> {
    if NodePath::validate(path) {
        return None;
    }
    let names = path.strip_prefix('/')?;
    if !names.split('/').all(well_formed) {
        return None;
    }
    StorePrefix::new(format!("{names}/")).ok()
}

/// Whether zarrs accepts `name` as a node name, its reserved `__` prefix
/// aside: not empty, and not made of periods only (`NodeName::validate`).
fn well_formed(name: &str) -> bool {
    !name.is_empty() && !name.chars().all(|c| c == '.')
}

/// The store and node path to give zarrs for the node at `path` of `store`:
/// `store` and `path` themselves when zarrs accepts `path`; for a node with
/// a name zarrs reserves (see [`reserved_name_prefix`]), a [`NodeRooted`]
/// store rooted at the node, and `/`.
///
/// An array opened this way has the path `/` in zarrs (`Array::path`), so
/// whatever needs the node's own path (a pickle, an error message) keeps
/// `path` itself.
pub(crate) fn locate<'a>(
    store: &AsyncReadableListableStorage,
    path: &'a str,
) -> (AsyncReadableListableStorage, &'a str) {
    match reserved_name_prefix(path) {
        None => (Arc::clone(store), path),
        Some(prefix) => (
            Arc::new(NodeRooted {
                inner: Arc::clone(store),
                prefix,
            }),
            "/",
        ),
    }
}

/// A read-only view of a store below `prefix`: the key `k` reads the key
/// `prefix` + `k` of `inner`, and listings name keys and prefixes without
/// `prefix`. Every method of the store traits is forwarded, the ones with a
/// default included, so each read reaches `inner` as the method it was
/// called as (a store such as `RangedReads` reads a single byte range its
/// own way).
struct NodeRooted {
    inner: AsyncReadableListableStorage,
    prefix: StorePrefix,
}

impl NodeRooted {
    fn key(&self, key: &StoreKey) -> Result<StoreKey, StorageError> {
        key_in(&self.prefix, key.as_str())
    }

    fn prefix(&self, prefix: &StorePrefix) -> Result<StorePrefix, StorageError> {
        let full = format!("{}{}", self.prefix.as_str(), prefix.as_str());
        StorePrefix::new(full).map_err(|err| StorageError::Other(err.to_string()))
    }

    fn strip_keys(&self, keys: &StoreKeys) -> StoreKeys {
        keys.iter()
            .filter_map(|key| key.as_str().strip_prefix(self.prefix.as_str()))
            .filter_map(|key| StoreKey::new(key).ok())
            .collect()
    }

    fn strip_prefixes(&self, prefixes: &StorePrefixes) -> StorePrefixes {
        prefixes
            .iter()
            .filter_map(|prefix| prefix.as_str().strip_prefix(self.prefix.as_str()))
            .filter_map(|prefix| StorePrefix::new(prefix).ok())
            .collect()
    }
}

#[async_trait::async_trait]
impl AsyncReadableStorageTraits for NodeRooted {
    async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        self.inner.get(&self.key(key)?).await
    }

    async fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
        self.inner
            .get_partial_many(&self.key(key)?, byte_ranges)
            .await
    }

    async fn get_partial<'a>(
        &'a self,
        key: &StoreKey,
        byte_range: ByteRange,
    ) -> Result<MaybeBytes, StorageError> {
        self.inner.get_partial(&self.key(key)?, byte_range).await
    }

    async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        self.inner.size_key(&self.key(key)?).await
    }

    fn supports_get_partial(&self) -> bool {
        self.inner.supports_get_partial()
    }
}

#[async_trait::async_trait]
impl AsyncListableStorageTraits for NodeRooted {
    async fn list(&self) -> Result<StoreKeys, StorageError> {
        Ok(self.strip_keys(&self.inner.list_prefix(&self.prefix).await?))
    }

    async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
        Ok(self.strip_keys(&self.inner.list_prefix(&self.prefix(prefix)?).await?))
    }

    async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
        let listed = self.inner.list_dir(&self.prefix(prefix)?).await?;
        Ok(StoreKeysPrefixes::new(
            self.strip_keys(listed.keys()),
            self.strip_prefixes(listed.prefixes()),
        ))
    }

    async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
        self.inner.size_prefix(&self.prefix(prefix)?).await
    }

    async fn size(&self) -> Result<u64, StorageError> {
        self.inner.size_prefix(&self.prefix).await
    }
}

/// The store prefix of the node at `path` (`/` or `/a/b`): `""` or `a/b/`.
fn node_prefix(path: &str) -> Result<StorePrefix, NodeCreateError> {
    let names = path.strip_prefix('/').unwrap_or(path);
    let prefix = if names.is_empty() {
        String::new()
    } else {
        format!("{names}/")
    };
    Ok(StorePrefix::new(prefix)?)
}

/// The path of the child `name` of the group at `parent`.
pub(crate) fn child_path(parent: &str, name: &str) -> String {
    if parent == "/" {
        format!("/{name}")
    } else {
        format!("{parent}/{name}")
    }
}

/// The children of a group, as [`child_nodes`] finds them.
#[derive(Debug)]
pub(crate) enum Children {
    /// Found by listing the group: each child's path and its own metadata,
    /// read from the store.
    Listed(Vec<(String, NodeMetadata)>),
    /// The group's consolidated metadata, nested (no request): it can be
    /// older than a child's own metadata.
    Consolidated(Arc<Consolidated>),
}

/// The children of the group at `path` of `store`, as zarrs's
/// `Group::async_children(false)` finds them, with the same requests: the
/// group's consolidated metadata when zarrs's policy uses it (no request),
/// otherwise [`listed_child_nodes`]. `group` is the group opened at `path`
/// (through [`locate`]), for its consolidated metadata. `known` is a child
/// group already read, which a listing takes as read ([`listed_child_nodes`]).
///
/// Unlike zarrs, a name starting with `__` is kept (see the module docs).
pub(crate) async fn child_nodes<TStorage: ?Sized>(
    store: &AsyncReadableListableStorage,
    path: &str,
    group: &Group<TStorage>,
    known: Option<KnownChild>,
) -> Result<Children, NodeCreateError> {
    if let Some(consolidated) = Consolidated::of(group.metadata())? {
        return Ok(Children::Consolidated(Arc::new(consolidated)));
    }
    // zarrs's `resolve_consolidated_policy`.
    if global_config().use_consolidated_metadata() == UseConsolidatedMetadata::Must {
        return Err(NodeCreateError::MissingMetadata(format!(
            "Consolidated metadata required but missing on group {path}"
        )));
    }
    listed_child_nodes(store, path, known)
        .await
        .map(Children::Listed)
}

/// A child group already read, by its path: a listing of its parent takes
/// its metadata from here instead of reading it again (#200). The walk that
/// passes one (an ancestor's, `recursive=false`) keeps only the group's
/// arrays: the metadata tells the listing the child is a group.
pub(crate) type KnownChild = (String, GroupMetadata);

/// A key of consolidated metadata as a path relative to its group, a leading
/// `/` tolerated (as zarrs's `expand_consolidated_metadata` does); `None`
/// for the group's own entry (`""`). A key zarrs refuses for another reason
/// than a `__` name (an empty name, one of periods only) is zarrs's error.
fn consolidated_key(key: &str) -> Result<Option<&str>, NodeCreateError> {
    let relative = key.strip_prefix('/').unwrap_or(key);
    if relative.is_empty() {
        return Ok(None);
    }
    if let Some(name) = relative.split('/').find(|name| !well_formed(name)) {
        // zarrs's own error (`NodePath::join`): a `NodePathError` with
        // this text, which `NodePath::new` returns for any text that does
        // not start with `/`.
        let text = format!("invalid node name `{name}` in '{relative}'");
        return Err(match NodePath::new(&text) {
            Err(err) => err.into(),
            Ok(_) => StorageError::Other(text).into(),
        });
    }
    Ok(Some(relative))
}

/// The group a key of consolidated metadata names a child of, relative to
/// the map's group (`""` for that group): the names before its last, or,
/// for a key holding a name no node can have (see [`consolidated_key`]),
/// the names before the first such one.
fn owner(relative: &str) -> &str {
    // The end of the names kept so far, and of the names before the last.
    let (mut kept, mut parent) = (0, 0);
    for name in relative.split('/') {
        if !well_formed(name) {
            return &relative[..kept];
        }
        parent = kept;
        kept = if kept == 0 {
            name.len()
        } else {
            kept + 1 + name.len()
        };
    }
    &relative[..parent]
}

/// The consolidated metadata of a group, nested as zarr-python nests it
/// (#199): each direct child of the group by name, a child group with its
/// own children. It is the whole subtree's metadata: a walk that trusts it
/// reads nothing more.
///
/// zarr-python writes the map flat (`ConsolidatedMetadata.to_dict`): one
/// entry per descendant, keyed by its path relative to the group, and a
/// group's entry carries a consolidated map of its own with no entries
/// (`"metadata": {}`), though the group has children. Reading it,
/// `ConsolidatedMetadata.from_dict` nests the flat keys under their parents
/// (`_flat_to_nested`): a group's children are the keys one level below
/// its own. A group's own map is kept only for a nested entry (one whose
/// key holds a `/`) that no key names a child of; a top-level entry's is
/// always replaced, by an empty map when no key names a child of it. Within
/// a map kept so the same rules apply, recursively, and a key can name a
/// child of a group such a kept map holds. A key whose parent is not a group
/// the map reaches is dropped: zarr-python fails on a parent the map does
/// not hold, and leaves a key below an array at the top of the map.
///
/// The nodes are kept in one arena, each node an index into it ([`At`]),
/// node 0 the group the map belongs to: one `zarr.json` of a few megabytes
/// can name a chain of thousands of groups, and a map kept as nested values
/// would be built, walked and dropped by recursion over that depth, which
/// overflows the stack. Here nothing recurses over the depth of the tree;
/// only the nesting of maps inside entries recurses, which the JSON parser
/// bounds (`serde_json` refuses more than 128 levels of nesting).
#[derive(Debug)]
pub(crate) struct Consolidated {
    nodes: Vec<Node>,
}

/// A node of [`Consolidated`] metadata, by its index in the map. An index is
/// only meaningful in the map that gave it (`find`, `children`, `MAP_ROOT`);
/// another map's may be out of range, and indexing panics.
pub(crate) type At = usize;

/// The name of the field of a group's metadata that holds its consolidated
/// metadata.
const FIELD: &str = "consolidated_metadata";

/// The group a [`Consolidated`] map belongs to.
pub(crate) const MAP_ROOT: At = 0;

/// A node of [`Consolidated`] metadata: its metadata (none for the group the
/// map belongs to) and, for a group, its children by name, and the keys of
/// the map that name a child of it no node can have.
///
/// Such a key (an empty name, `.`, `..`; see [`consolidated_key`]) is kept
/// at the group it names a child of ([`owner`]) and refused, with zarrs's
/// error, by a walk that takes that group's children
/// ([`Consolidated::refused`]), as zarr-python refuses an open of that
/// group: it fails no open that does not reach the group. It is never a
/// node, so never a path the walk reads.
#[derive(Debug, Default)]
struct Node {
    metadata: Option<NodeMetadata>,
    children: BTreeMap<String, At>,
    refused: Vec<String>,
}

/// A map's top-level nodes by name, and the keys it refuses at its group.
type Nested = (BTreeMap<String, At>, Vec<String>);

impl Consolidated {
    /// The consolidated metadata in `metadata`, nested, when it holds some
    /// zarrs reads (`Group::consolidated_metadata`; a map zarrs cannot read
    /// is ignored, as zarrs ignores it) and zarrs's policy does not turn it
    /// off. A key zarrs refuses is its error where a walk reaches it
    /// ([`Node`]).
    pub(crate) fn of(metadata: &GroupMetadata) -> Result<Option<Self>, NodeCreateError> {
        match Self::field(metadata) {
            Some(field) => Self::with_root(|nodes| Self::nest_into(nodes, field.as_value())),
            None => Ok(None),
        }
    }

    /// The consolidated metadata `field` of the Zarr v3 group `group`, taken
    /// out of its metadata, nested from the value itself (which is freed as
    /// it is read), when zarrs's policy uses it. A field marked
    /// `must_understand` (as zarrs reads the mark: anything but `false`) is
    /// put back too, so that the group is refused as zarrs refuses it; so is
    /// a field the policy does not use.
    fn take_owned(
        group: &mut zarrs::metadata::v3::GroupMetadataV3,
        mut field: Value,
    ) -> Result<Option<Self>, NodeCreateError> {
        if global_config().use_consolidated_metadata() == UseConsolidatedMetadata::Never {
            group
                .additional_fields
                .insert(FIELD.to_string(), field.into());
            return Ok(None);
        }
        // `AdditionalFieldV3::from`: the mark is taken out of the value.
        let must_understand = field.as_object_mut().is_none_or(|object| {
            !matches!(object.remove("must_understand"), Some(Value::Bool(false)))
        });
        if must_understand {
            group.additional_fields.insert(
                FIELD.to_string(),
                AdditionalFieldV3::new(field.clone(), true),
            );
        }
        Self::with_root(|nodes| Self::nest_into(nodes, field))
    }

    /// The `consolidated_metadata` field of `metadata`, when zarrs's policy
    /// uses consolidated metadata.
    fn field(metadata: &GroupMetadata) -> Option<&AdditionalFieldV3> {
        if global_config().use_consolidated_metadata() == UseConsolidatedMetadata::Never {
            return None;
        }
        let GroupMetadata::V3(group) = metadata else {
            return None;
        };
        group.additional_fields.get(FIELD)
    }

    /// The map whose top-level nodes `nest` adds to its arena, below the
    /// node of the group the map belongs to; `None` when `nest` finds none.
    fn with_root(
        nest: impl FnOnce(&mut Vec<Node>) -> Result<Option<Nested>, NodeCreateError>,
    ) -> Result<Option<Self>, NodeCreateError> {
        let mut nodes = vec![Node::default()];
        let Some((children, refused)) = nest(&mut nodes)? else {
            return Ok(None);
        };
        nodes[MAP_ROOT].children = children;
        nodes[MAP_ROOT].refused = refused;
        Ok(Some(Self { nodes }))
    }

    /// The consolidated metadata in `fields`, nested into `nodes` (see
    /// [`Consolidated::nest_into`]), then taken out of `fields`, so that its
    /// values are held once, by the map. A field marked `must_understand`
    /// is left in place: the group is then refused as zarrs refuses it.
    fn take_field(
        nodes: &mut Vec<Node>,
        fields: &mut AdditionalFieldsV3,
    ) -> Result<Option<Nested>, NodeCreateError> {
        let Some(field) = fields.get(FIELD) else {
            return Ok(None);
        };
        let nested = Self::nest_into(nodes, field.as_value())?;
        if !field.must_understand() {
            fields.remove(FIELD);
        }
        Ok(nested)
    }

    /// The map `value` nested by zarr-python's rules (see [`Consolidated`])
    /// into `nodes`, step by step as `ConsolidatedMetadata.from_dict` takes
    /// them: each group's own map is nested first (and taken out of the
    /// group's metadata); then, shallowest first, each key one level below
    /// another takes that key's place in the map, moved under its parent,
    /// whose map it replaces with the other keys of its level
    /// (`_flat_to_nested`). A top-level key is its own parent there, so a
    /// top-level group's map is always replaced. A key whose parent is not a
    /// group the map reaches is dropped, where zarr-python fails. A key
    /// holding a name no node can have is kept at its group ([`Node`]).
    /// Returns the map's top-level nodes and the keys it refuses at its
    /// group, or `None` for a map zarrs cannot read.
    fn nest_into<'de>(
        nodes: &mut Vec<Node>,
        value: impl Deserializer<'de>,
    ) -> Result<Option<Nested>, NodeCreateError> {
        let Ok(consolidated) = ConsolidatedMetadata::deserialize(value) else {
            return Ok(None);
        };
        let mut entries = Vec::with_capacity(consolidated.metadata.len());
        let mut refused = Vec::new();
        for (key, mut metadata) in consolidated.metadata {
            let relative = match consolidated_key(&key).map(|relative| relative.map(str::to_string))
            {
                Ok(Some(relative)) => relative,
                Ok(None) => continue,
                Err(_) => {
                    refused.push(key);
                    continue;
                }
            };
            let (children, own_refused) = match &mut metadata {
                NodeMetadata::Group(GroupMetadata::V3(group)) => {
                    Self::take_field(nodes, &mut group.additional_fields)?.unwrap_or_default()
                }
                NodeMetadata::Group(GroupMetadata::V2(_)) | NodeMetadata::Array(_) => {
                    Nested::default()
                }
            };
            nodes.push(Node {
                metadata: Some(metadata),
                children,
                refused: own_refused,
            });
            entries.push((
                relative.matches('/').count(),
                relative,
                key,
                nodes.len() - 1,
            ));
        }
        // Shallowest first, as zarr-python sorts them; of one depth, by key,
        // so that of two keys for one node (`g` and `/g`) the same one is
        // kept on every open (zarrs reads the map into a `HashMap`).
        entries.sort_by(|(a_depth, _, a_key, _), (b_depth, _, b_key, _)| {
            (a_depth, a_key).cmp(&(b_depth, b_key))
        });
        // Each key under its parent's. A parent comes before every key below
        // it (its path is a prefix of theirs), so it is moved under its own
        // parent before its children are moved under it.
        let mut parents: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut flat = BTreeMap::new();
        for (_, relative, _, at) in entries {
            let parent = relative
                .rsplit_once('/')
                .map_or(&*relative, |(parent, _)| parent);
            parents
                .entry(parent.to_string())
                .or_default()
                .push(relative.clone());
            flat.insert(relative, at);
        }
        for (parent, keys) in parents {
            let moved: BTreeMap<_, _> = keys
                .iter()
                .filter(|key| **key != parent)
                .filter_map(|key| {
                    let at = flat.remove(key)?;
                    let name = key.rsplit_once('/').map_or(key.as_str(), |(_, name)| name);
                    Some((name.to_string(), at))
                })
                .collect();
            if let Some(at) = Self::group_at(nodes, &flat, &parent) {
                nodes[at].children = moved;
            }
        }
        // Every key below the top level was moved: one whose parent is not
        // a group the map reaches went with `moved`, dropped. A refused key
        // goes to its group likewise, and is dropped with no group to go to.
        let mut top = Vec::new();
        for key in refused {
            let owner = owner(key.strip_prefix('/').unwrap_or(&key));
            if owner.is_empty() {
                top.push(key);
            } else if let Some(at) = Self::group_at(nodes, &flat, owner) {
                nodes[at].refused.push(key);
            }
        }
        Ok(Some((flat, top)))
    }

    /// The group at `path` (names joined by `/`, below the map's group) as
    /// the nesting has placed it so far: `flat` holds the map's top-level
    /// nodes.
    fn group_at(nodes: &[Node], flat: &BTreeMap<String, At>, path: &str) -> Option<At> {
        let mut names = path.split('/');
        let mut node = names.next().and_then(|first| flat.get(first).copied());
        for name in names {
            node = node.and_then(|at| nodes[at].children.get(name).copied());
        }
        node.filter(|&at| matches!(nodes[at].metadata, Some(NodeMetadata::Group(_))))
    }

    /// The node at `relative` (names joined by `/`), as zarr-python's
    /// `_getitem_consolidated` finds it: `None` when the map does not hold
    /// it.
    pub(crate) fn find(&self, relative: &str) -> Option<At> {
        relative.split('/').try_fold(MAP_ROOT, |at, name| {
            // An array has no children: a path through one is not found.
            self.nodes[at].children.get(name).copied()
        })
    }

    /// The metadata of the node `at` (none for [`MAP_ROOT`]).
    pub(crate) fn metadata(&self, at: At) -> Option<&NodeMetadata> {
        self.nodes[at].metadata.as_ref()
    }

    /// zarrs's error for a key of the map that names a child of the node
    /// `at` no node can have (see [`Node`]): the first such key by name, so
    /// that every open reports the same one.
    pub(crate) fn refused(&self, at: At) -> Result<(), NodeCreateError> {
        match self.nodes[at].refused.iter().min() {
            None => Ok(()),
            Some(key) => consolidated_key(key).map(drop),
        }
    }

    /// The direct children of the node `at`, at `parent`, each with its path,
    /// sorted by name.
    pub(crate) fn children<'a>(
        &'a self,
        at: At,
        parent: &'a str,
    ) -> impl Iterator<Item = (String, At)> + 'a {
        self.nodes[at]
            .children
            .iter()
            .map(move |(name, &child)| (child_path(parent, name), child))
    }
}

/// The children of the group at `path` found by listing it, whatever
/// consolidated metadata the group holds: zarrs's `async_get_child_nodes`
/// without its `__` filter, with the same requests: one `list_dir` of the
/// group and, one child after the other, its metadata read as zarrs reads it
/// (`zarr.json`, then the Zarr v2 keys), but for the `known` child, read
/// already. A listed prefix with no metadata is skipped. Each child comes
/// with its path, sorted by path.
pub(crate) async fn listed_child_nodes(
    store: &AsyncReadableListableStorage,
    path: &str,
    mut known: Option<KnownChild>,
) -> Result<Vec<(String, NodeMetadata)>, NodeCreateError> {
    let listed = store.list_dir(&node_prefix(path)?).await?;
    let mut children = Vec::new();
    // One child after the other, as zarrs reads them.
    for prefix in listed.prefixes() {
        let names = prefix.as_str().strip_suffix('/').unwrap_or(prefix.as_str());
        let child = format!("/{names}");
        // zarrs makes a `NodePath` of each listed prefix, and fails the
        // listing on one it refuses; here only a `__` name is let through.
        if !names.split('/').all(well_formed) {
            return Err(StorageError::Other(format!("invalid node path {child}")).into());
        }
        if let Some((_, metadata)) = known.take_if(|(path, _)| *path == child) {
            children.push((child, NodeMetadata::Group(metadata)));
            continue;
        }
        match node_metadata(store, prefix, &child).await {
            Ok(metadata) => children.push((child, metadata)),
            Err(NodeCreateError::MissingMetadata(_)) => {}
            Err(err) => return Err(err),
        }
    }
    Ok(children)
}

/// What one read of the store's root group (its `zarr.json`) found
/// (#199): the group's metadata, when it is a Zarr v3 group, and its
/// consolidated metadata, nested and taken out of it, as far as `cover`
/// reaches.
#[derive(Debug)]
pub(crate) struct Root {
    pub(crate) group: Option<GroupMetadata>,
    pub(crate) map: Option<Arc<Consolidated>>,
    pub(crate) cover: Cover,
}

/// The part of a store's consolidated metadata the walks of one open need
/// (#199): the children of each group from the root down to the group the
/// open starts at (`anchor`, names joined by `/`, `""` for the root) and,
/// for a walk of its subtree (`subtree`), every node below it. An
/// `open_datatree(group=...)` walks the group's subtree, then each of its
/// ancestors for its arrays: all of it within the cover of the first walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cover {
    anchor: String,
    subtree: bool,
}

impl Cover {
    /// The cover of a walk of the group at `path` (and, when `subtree`, of
    /// its subtree).
    pub(crate) fn new(path: &str, subtree: bool) -> Self {
        Self {
            anchor: path.trim_matches('/').to_string(),
            subtree,
        }
    }

    /// Whether the group at `group` (relative) is the anchor or above it.
    fn on_path(&self, group: &str) -> bool {
        at_or_below(&self.anchor, group)
    }

    /// Whether the group at `group` (relative) is the anchor or below it.
    fn in_subtree(&self, group: &str) -> bool {
        at_or_below(group, &self.anchor)
    }

    /// Whether the cover holds the children of the group at `group`.
    fn holds_children_of(&self, group: &str) -> bool {
        self.on_path(group) || (self.subtree && self.in_subtree(group))
    }

    /// Whether a walk of the group at `path` (and of its subtree, when
    /// `recursive`) needs only what the cover holds.
    pub(crate) fn covers(&self, path: &str, recursive: bool) -> bool {
        let path = path.trim_matches('/');
        if recursive {
            self.subtree && self.in_subtree(path)
        } else {
            self.holds_children_of(path)
        }
    }

    /// Whether the group at `path` is strictly above the anchor: a walk of
    /// it within an open of the anchor is one of an ancestor, for its
    /// arrays (`include_ancestor_coords`).
    pub(crate) fn is_ancestor(&self, path: &str) -> bool {
        let path = path.trim_matches('/');
        path != self.anchor && self.on_path(path)
    }

    /// Whether the map's entry `key` is one the cover holds: the map's own
    /// group's (`""`), or a child of a group whose children it holds (see
    /// [`owner`]).
    fn keeps(&self, key: &str) -> bool {
        let relative = key.strip_prefix('/').unwrap_or(key);
        relative.is_empty() || self.holds_children_of(owner(relative))
    }
}

/// Whether the relative path `path` (names joined by `/`, `""` for the root)
/// is `group` or below it, by whole names (`ab` is not below `a`), as
/// `walk::in_subtree` says of absolute paths.
fn at_or_below(path: &str, group: &str) -> bool {
    group.is_empty()
        || path
            .strip_prefix(group)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// Read the store's root group with one request (its `zarr.json`), as
/// zarr-python's open of a group below the root reads it first
/// (`open_consolidated` of the root, then `Group.__getitem__`).
///
/// Only the entries of the root's consolidated metadata that `cover` holds
/// are kept, the others skipped as the document is parsed (each still
/// parsed as JSON, none as metadata): a `group=` open of a store with a map
/// of thousands of nodes builds the nodes of its group's subtree and of its
/// ancestors' children, not the store's. An entry the cover skips is not
/// checked: one zarrs could not read there no longer makes the open ignore
/// the map.
///
/// A root with nothing to use is a [`Root`] with no group: no `zarr.json`,
/// one that does not parse or is not a Zarr v3 group, and a root the
/// credentials may not read ([`access_denied`]: a key scoped to the group's
/// prefix, with which main opened any group below the root); whoever reads
/// the group itself then reports what is wrong with it, as before #199. Any
/// other storage error (a server error after the store's retries, a
/// timeout) is the open's error: going on would open the store's tree in
/// place of the map's, a different one when the map is older than the store.
pub(crate) async fn read_root(
    store: &AsyncReadableListableStorage,
    cover: Cover,
) -> Result<Root, NodeCreateError> {
    let nothing = |cover| Root {
        group: None,
        map: None,
        cover,
    };
    let key = StoreKey::new("zarr.json").map_err(|err| StorageError::Other(err.to_string()))?;
    let bytes = match store.get(&key).await {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return Ok(nothing(cover)),
        Err(err) if access_denied(&err) => return Ok(nothing(cover)),
        Err(err) => return Err(err.into()),
    };
    // Not JSON, not an object, not a Zarr v3 group: nothing to use.
    let Ok(Value::Object(mut object)) = covered_root(&bytes, &cover) else {
        return Ok(nothing(cover));
    };
    let field = object.remove(FIELD);
    let Ok(NodeMetadata::Group(GroupMetadata::V3(mut group))) =
        serde_json::from_value(Value::Object(object))
    else {
        return Ok(nothing(cover));
    };
    let map = match field {
        Some(field) => Consolidated::take_owned(&mut group, field)?.map(Arc::new),
        None => None,
    };
    Ok(Root {
        group: Some(GroupMetadata::V3(group)),
        map,
        cover,
    })
}

/// The root's `zarr.json` as a JSON value, with only the entries of its
/// consolidated metadata (`consolidated_metadata.metadata`) that `cover`
/// keeps ([`Cover::keeps`]); every other part as it is.
fn covered_root(bytes: &[u8], cover: &Cover) -> serde_json::Result<Value> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let value = Covered {
        level: Level::Root,
        cover,
    }
    .deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(value)
}

/// Where [`Covered`] is in the root's `zarr.json`.
#[derive(Debug, Clone, Copy)]
enum Level {
    /// The document.
    Root,
    /// Its `consolidated_metadata` field.
    Field,
    /// That field's `metadata`: the entries, by key.
    Entries,
}

/// A JSON value read as `serde_json::Value` reads it, the entries of the
/// root's consolidated metadata the cover does not keep skipped.
#[derive(Debug, Clone, Copy)]
struct Covered<'a> {
    level: Level,
    cover: &'a Cover,
}

impl<'de> DeserializeSeed<'de> for Covered<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Covered<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut object = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let value = match (self.level, key.as_str()) {
                (Level::Root, FIELD) => map.next_value_seed(Self {
                    level: Level::Field,
                    ..self
                })?,
                (Level::Field, "metadata") => map.next_value_seed(Self {
                    level: Level::Entries,
                    ..self
                })?,
                (Level::Entries, _) if !self.cover.keeps(&key) => {
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
                _ => map.next_value::<Value>()?,
            };
            object.insert(key, value);
        }
        Ok(Value::Object(object))
    }

    // Anything but an object, as `serde_json::Value` takes it.
    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_string()))
    }

    fn visit_string<E>(self, value: String) -> Result<Value, E> {
        Ok(Value::String(value))
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        Value::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Value, A::Error> {
        Value::deserialize(SeqAccessDeserializer::new(seq))
    }
}

/// Whether `err` is `object_store`'s refusal of a request for want of
/// permission or credentials: HTTP 403 or 401 from an object store, or a
/// local file the process may not open. `zarrs_object_store` hands every
/// `object_store` error on as [`StorageError::Other`] with its text, so it
/// is told by that text. The test `access_denied_is_object_store_permission_errors`
/// pins the 403 and 401 texts against the `object_store` this crate builds
/// with; `object_store`'s local error cannot be built outside it, so the
/// local text is pinned end to end by the Python test
/// `test_a_group_below_a_local_root_it_may_not_read_opens` (skipped when the
/// suite runs as root).
fn access_denied(err: &StorageError) -> bool {
    let StorageError::Other(text) = err else {
        return false;
    };
    text.starts_with("The operation lacked the necessary privileges to complete")
        || text.starts_with("The operation lacked valid authentication credentials")
        || (text.starts_with("Generic LocalFileSystem error: Unable to open file ")
            && text.ends_with(&local_access_denied().to_string()))
}

/// The error the operating system gives for a file the process may not
/// open (`EACCES`, Windows's `ERROR_ACCESS_DENIED`).
fn local_access_denied() -> std::io::Error {
    std::io::Error::from_raw_os_error(if cfg!(windows) { 5 } else { 13 })
}

/// A key below `prefix`.
fn key_in(prefix: &StorePrefix, name: &str) -> Result<StoreKey, StorageError> {
    StoreKey::new(format!("{}{name}", prefix.as_str()))
        .map_err(|err| StorageError::Other(err.to_string()))
}

/// The metadata of the node at `prefix` (path `path`), read as zarrs's
/// `Node::async_get_metadata` reads it: `zarr.json` (Zarr v2 metadata
/// there is a version mismatch), else `.zarray`, else `.zgroup`, each Zarr
/// v2 one with its `.zattrs`.
async fn node_metadata(
    store: &AsyncReadableListableStorage,
    prefix: &StorePrefix,
    path: &str,
) -> Result<NodeMetadata, NodeCreateError> {
    if let Some(metadata) = parsed::<NodeMetadata>(store, key_in(prefix, "zarr.json")?).await? {
        return match metadata {
            NodeMetadata::Array(ArrayMetadata::V3(_))
            | NodeMetadata::Group(GroupMetadata::V3(_)) => Ok(metadata),
            NodeMetadata::Array(ArrayMetadata::V2(_))
            | NodeMetadata::Group(GroupMetadata::V2(_)) => {
                Err(NodeCreateError::MetadataVersionMismatch)
            }
        };
    }
    let array = v2_metadata(store, prefix, ".zarray", |m: &mut ArrayMetadataV2, a| {
        m.attributes = a;
    });
    if let Some(metadata) = array.await? {
        return Ok(NodeMetadata::Array(ArrayMetadata::V2(metadata)));
    }
    let group = v2_metadata(store, prefix, ".zgroup", |m: &mut GroupMetadataV2, a| {
        m.attributes = a;
    });
    if let Some(metadata) = group.await? {
        return Ok(NodeMetadata::Group(GroupMetadata::V2(metadata)));
    }
    Err(NodeCreateError::MissingMetadata(path.to_string()))
}

/// The Zarr v2 metadata `name` below `prefix`, if there is one, with the
/// attributes of the `.zattrs` beside it, if there is one, set by
/// `set_attributes`.
async fn v2_metadata<T: DeserializeOwned>(
    store: &AsyncReadableListableStorage,
    prefix: &StorePrefix,
    name: &str,
    set_attributes: fn(&mut T, Map<String, Value>),
) -> Result<Option<T>, StorageError> {
    let Some(mut metadata) = parsed::<T>(store, key_in(prefix, name)?).await? else {
        return Ok(None);
    };
    if let Some(attributes) = parsed(store, key_in(prefix, ".zattrs")?).await? {
        set_attributes(&mut metadata, attributes);
    }
    Ok(Some(metadata))
}

/// The JSON value at `key` parsed as a `T`, if there is one; a value that
/// does not parse is invalid metadata at `key`.
pub(crate) async fn parsed<T: DeserializeOwned>(
    store: &AsyncReadableListableStorage,
    key: StoreKey,
) -> Result<Option<T>, StorageError> {
    let Some(bytes) = store.get(&key).await? else {
        return Ok(None);
    };
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|err| StorageError::InvalidMetadata(key, err.to_string()))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::TryStreamExt;
    use zarrs::array::ArrayMetadata;
    use zarrs::group::{Group, GroupMetadata};
    use zarrs::node::{NodeCreateError, NodeMetadata};
    use zarrs_storage::byte_range::ByteRange;
    use zarrs_storage::{
        AsyncListableStorageTraits, AsyncReadableListableStorage, AsyncReadableStorageTraits,
        StoreKey, StoreKeys, StorePrefix,
    };

    use super::{
        At, Children, Consolidated, Cover, MAP_ROOT, NodeRooted, child_nodes, covered_root, locate,
        owner, read_root, reserved_name_prefix,
    };
    use crate::test_support::Recording;

    const GROUP: &str = r#"{"zarr_format": 3, "node_type": "group", "attributes": {}}"#;

    /// Zarr v3 metadata of a 1-D `uint8` array of 4 elements in one chunk,
    /// with `name` as an attribute so that two arrays tell apart.
    fn array(name: &str) -> String {
        format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": [4],
                "data_type": "uint8",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [4]}}}},
                "chunk_key_encoding": {{"name": "default"}},
                "fill_value": 0, "codecs": [{{"name": "bytes"}}],
                "attributes": {{"name": "{name}"}}}}"#
        )
    }

    /// A root group whose consolidated metadata holds `entries` (relative
    /// path, metadata JSON).
    fn consolidated_group(entries: &[(&str, String)]) -> String {
        let metadata: Vec<String> = entries
            .iter()
            .map(|(path, json)| format!("{path:?}: {json}"))
            .collect();
        format!(
            r#"{{"zarr_format": 3, "node_type": "group", "attributes": {{}},
                "consolidated_metadata": {{"kind": "inline", "must_understand": false,
                "metadata": {{{}}}}}}}"#,
            metadata.join(", ")
        )
    }

    fn paths(children: &[(String, NodeMetadata)]) -> Vec<&str> {
        children.iter().map(|(path, _)| path.as_str()).collect()
    }

    /// The direct children of the group at `path` in `children`, each with
    /// its path, and whether consolidated metadata gave them.
    fn direct(children: Children, path: &str) -> (Vec<(String, NodeMetadata)>, bool) {
        match children {
            Children::Listed(nodes) => (nodes, false),
            Children::Consolidated(map) => (
                map.children(MAP_ROOT, path)
                    .map(|(path, at)| (path, map.metadata(at).expect("a node").clone()))
                    .collect(),
                true,
            ),
        }
    }

    #[test]
    fn reserved_name_prefix_only_for_names_zarrs_reserves() {
        for (path, prefix) in [
            ("/__values__", "__values__/"),
            ("/c/__x", "c/__x/"),
            ("/__g/v", "__g/v/"),
            ("/__", "__/"),
            ("/a/__b/__c", "a/__b/__c/"),
        ] {
            let found = reserved_name_prefix(path).map(|p| p.as_str().to_string());
            assert_eq!(found.as_deref(), Some(prefix), "{path}");
        }
        // Paths zarrs accepts, and paths it refuses for another reason,
        // which keep zarrs's own error.
        for path in [
            "/", "/c", "/c/_x", "/c/x__", "/a/b", "", "c/__x", "/c/__x/", "/c//__x", "/./__x",
            "/__x/..", "//",
        ] {
            assert!(reserved_name_prefix(path).is_none(), "{path:?}");
        }
    }

    #[test]
    fn locate_gives_zarrs_the_store_itself_for_paths_it_accepts() {
        let store: AsyncReadableListableStorage = Recording::new();
        for path in ["/", "/c", "/c/x", "/c/__x/", ""] {
            let (located, at) = locate(&store, path);
            assert!(Arc::ptr_eq(&located, &store), "{path:?}");
            assert_eq!(at, path);
        }
        let (located, at) = locate(&store, "/c/__x");
        assert!(!Arc::ptr_eq(&located, &store));
        assert_eq!(at, "/");
    }

    /// Every method of the rooted store reads the key below the prefix as
    /// the same method of the store under it, and listings name keys and
    /// prefixes relative to the node.
    #[test]
    fn a_rooted_store_reads_and_lists_below_its_node() {
        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            for (key, value) in [
                ("c/__x/zarr.json", "node"),
                ("c/__x/c/0", "0123456789"),
                ("c/__x/sub/zarr.json", "sub"),
                ("c/__xy/zarr.json", "sibling"),
                ("__x/zarr.json", "root's __x"),
                ("zarr.json", "root"),
            ] {
                recording.put(key, value).await;
            }
            let rooted = NodeRooted {
                inner: recording.clone(),
                prefix: StorePrefix::new("c/__x/").expect("prefix"),
            };
            let key = |k: &str| StoreKey::new(k).expect("key");
            let prefix = |p: &str| StorePrefix::new(p).expect("prefix");

            let got = rooted.get(&key("zarr.json")).await.expect("get");
            assert_eq!(got.as_deref(), Some(&b"node"[..]));
            assert_eq!(rooted.get(&key("absent")).await.expect("get"), None);
            let got = rooted
                .get_partial(&key("c/0"), ByteRange::FromStart(2, Some(3)))
                .await
                .expect("get_partial");
            assert_eq!(got.as_deref(), Some(&b"234"[..]));
            let ranges = [ByteRange::Suffix(2), ByteRange::FromStart(0, Some(1))];
            let parts: Vec<_> = rooted
                .get_partial_many(&key("c/0"), Box::new(ranges.into_iter()))
                .await
                .expect("get_partial_many")
                .expect("present")
                .try_collect()
                .await
                .expect("parts");
            assert_eq!(parts, [&b"89"[..], &b"0"[..]]);
            assert_eq!(rooted.size_key(&key("c/0")).await.expect("size"), Some(10));
            assert_eq!(
                recording.take(),
                [
                    "get c/__x/zarr.json",
                    "get c/__x/absent",
                    "get_partial c/__x/c/0",
                    "get_partial_many c/__x/c/0",
                    "size_key c/__x/c/0",
                ]
            );

            let names = |keys: &StoreKeys| -> Vec<String> {
                keys.iter().map(|k| k.as_str().to_string()).collect()
            };
            let all = rooted.list().await.expect("list");
            assert_eq!(names(&all), ["c/0", "sub/zarr.json", "zarr.json"]);
            let sub = rooted.list_prefix(&prefix("sub/")).await.expect("list");
            assert_eq!(names(&sub), ["sub/zarr.json"]);
            let dir = rooted.list_dir(&prefix("")).await.expect("list_dir");
            assert_eq!(names(dir.keys()), ["zarr.json"]);
            let dirs: Vec<&str> = dir.prefixes().iter().map(StorePrefix::as_str).collect();
            assert_eq!(dirs, ["c/", "sub/"]);
            assert_eq!(rooted.size_prefix(&prefix("c/")).await.expect("size"), 10);
            assert_eq!(rooted.size().await.expect("size"), 17);
            assert_eq!(
                recording.take(),
                [
                    "list_prefix c/__x/",
                    "list_prefix c/__x/sub/",
                    "list_dir c/__x/",
                    "size_prefix c/__x/c/",
                    "size_prefix c/__x/",
                ]
            );
        });
    }

    /// The children of the group at `path`, and the requests that found
    /// them, by `child_nodes` and by zarrs's `async_children`.
    async fn both_listings(
        recording: &Arc<Recording>,
        path: &str,
    ) -> (
        ((Vec<(String, NodeMetadata)>, bool), Vec<String>),
        (Vec<(String, NodeMetadata)>, Vec<String>),
    ) {
        let store: AsyncReadableListableStorage = recording.clone();
        let group = Group::async_open(store.clone(), path)
            .await
            .expect("open group");
        recording.take();
        let native = direct(
            child_nodes(&store, path, &group, None)
                .await
                .expect("children"),
            path,
        );
        let native_calls = recording.take();
        let zarrs = group
            .async_children(false)
            .await
            .expect("zarrs children")
            .into_iter()
            .map(|node| (node.path().to_string(), node.metadata().clone()))
            .collect();
        ((native, native_calls), (zarrs, recording.take()))
    }

    /// On a store without reserved names, `child_nodes` finds what zarrs
    /// finds, with the same requests in the same order: by listing (Zarr v2
    /// children and a prefix with no metadata included) and from
    /// consolidated metadata (no request).
    #[test]
    fn child_nodes_match_zarrs_without_reserved_names() {
        crate::runtime::handle().block_on(async {
            let listed = Recording::new();
            listed.put("zarr.json", GROUP).await;
            listed.put("g/zarr.json", GROUP).await;
            listed.put("g/a/zarr.json", &array("g/a")).await;
            listed.put("g/a/c/0", "....").await;
            listed.put("g/h/zarr.json", GROUP).await;
            listed.put("g/v2a/.zarray", r#"{"zarr_format": 2, "shape": [4], "chunks": [4], "dtype": "<i2", "compressor": null, "fill_value": 0, "order": "C", "filters": null}"#).await;
            listed.put("g/v2a/.zattrs", r#"{"k": 1}"#).await;
            listed.put("g/v2g/.zgroup", r#"{"zarr_format": 2}"#).await;
            listed.put("g/junk/data", "not a node").await;
            listed.put("b/zarr.json", &array("b")).await;
            for path in ["/", "/g", "/g/h"] {
                let ((native, native_calls), (zarrs, zarrs_calls)) =
                    both_listings(&listed, path).await;
                assert_eq!(native.0, zarrs, "{path}");
                assert!(!native.1, "{path}");
                assert_eq!(native_calls, zarrs_calls, "{path}");
            }
            let ((native, calls), _) = both_listings(&listed, "/g").await;
            assert_eq!(paths(&native.0), ["/g/a", "/g/h", "/g/v2a", "/g/v2g"]);
            assert!(calls.contains(&"get g/junk/.zgroup".to_string()), "{calls:?}");

            let consolidated = Recording::new();
            consolidated
                .put(
                    "zarr.json",
                    &consolidated_group(&[
                        ("g", GROUP.to_string()),
                        ("g/a", array("g/a")),
                        ("/b", array("b")),
                    ]),
                )
                .await;
            let ((native, native_calls), (zarrs, zarrs_calls)) =
                both_listings(&consolidated, "/").await;
            assert_eq!(native.0, zarrs);
            assert!(native.1);
            assert_eq!(paths(&native.0), ["/b", "/g"]);
            assert_eq!((native_calls.len(), zarrs_calls.len()), (0, 0));

            // A subgroup with consolidated metadata of its own.
            consolidated
                .put(
                    "g/zarr.json",
                    &consolidated_group(&[
                        ("a", array("g/a")),
                        ("h", GROUP.to_string()),
                        ("h/z", array("g/h/z")),
                    ]),
                )
                .await;
            let ((native, native_calls), (zarrs, zarrs_calls)) =
                both_listings(&consolidated, "/g").await;
            assert_eq!(native.0, zarrs);
            assert!(native.1);
            assert_eq!(paths(&native.0), ["/g/a", "/g/h"]);
            assert_eq!((native_calls.len(), zarrs_calls.len()), (0, 0));
        });
    }

    /// A child name zarrs refuses for another reason than `__` (a name of
    /// periods only) fails with zarrs's own error: a listing, at once; a
    /// key of consolidated metadata, where a walk takes the children of its
    /// group (`Consolidated::refused`, #199).
    #[test]
    fn child_nodes_refuse_what_zarrs_refuses_with_its_error() {
        crate::runtime::handle().block_on(async {
            let consolidated = Recording::new();
            consolidated
                .put(
                    "zarr.json",
                    &consolidated_group(&[("g", GROUP.to_string()), ("g/..", GROUP.to_string())]),
                )
                .await;
            let listed = Recording::new();
            listed.put("zarr.json", GROUP).await;
            listed.put("g/zarr.json", GROUP).await;
            listed.put("g/../zarr.json", GROUP).await;
            for (recording, path) in [(consolidated, "/"), (listed, "/g")] {
                let store: AsyncReadableListableStorage = recording.clone();
                let group = Group::async_open(store.clone(), path).await.expect("open");
                let native = match child_nodes(&store, path, &group, None).await {
                    Ok(Children::Consolidated(map)) => {
                        map.refused(map.find("g").expect("g")).expect_err("refused")
                    }
                    Ok(Children::Listed(_)) => panic!("{path}: listed"),
                    Err(err) => err,
                };
                let zarrs = group.async_children(false).await.expect_err("refused");
                assert_eq!(native.to_string(), zarrs.to_string(), "{path}");
                assert_eq!(
                    std::mem::discriminant(&native),
                    std::mem::discriminant(&zarrs),
                    "{path}"
                );
            }
        });
    }

    /// A child named with `__` is found at the root and below it, by listing
    /// and from consolidated metadata, where zarrs drops it at the root and
    /// fails below it.
    #[test]
    fn child_nodes_find_reserved_names_at_every_depth() {
        crate::runtime::handle().block_on(async {
            let listed = Recording::new();
            listed.put("zarr.json", GROUP).await;
            listed.put("__x/zarr.json", &array("/__x")).await;
            listed.put("__g/zarr.json", GROUP).await;
            listed.put("c/zarr.json", GROUP).await;
            listed.put("c/__x/zarr.json", &array("/c/__x")).await;
            listed.put("c/y/zarr.json", &array("/c/y")).await;
            let store: AsyncReadableListableStorage = listed.clone();
            for (path, expected) in [
                ("/", &["/__g", "/__x", "/c"][..]),
                ("/c", &["/c/__x", "/c/y"][..]),
            ] {
                let (group_store, at) = locate(&store, path);
                let group = Group::async_open(group_store, at).await.expect("open");
                let children = child_nodes(&store, path, &group, None)
                    .await
                    .expect("children");
                assert_eq!(paths(&direct(children, path).0), expected, "{path}");
            }
            // `/__x` and `/c/__x` are different nodes, each with its own metadata.
            let group = Group::async_open(store.clone(), "/c").await.expect("open");
            let children = child_nodes(&store, "/c", &group, None)
                .await
                .expect("children");
            let (children, _) = direct(children, "/c");
            let NodeMetadata::Array(ArrayMetadata::V3(nested)) = &children[0].1 else {
                panic!("an array: {:?}", children[0]);
            };
            assert_eq!(nested.attributes["name"], "/c/__x");
            // What zarrs does with them.
            let root = Group::async_open(store.clone(), "/").await.expect("open");
            let dropped = root.async_children(false).await.expect("zarrs children");
            let dropped: Vec<String> = dropped.iter().map(|n| n.path().to_string()).collect();
            assert_eq!(dropped, ["/c"]);
            assert!(group.async_children(false).await.is_err());

            let consolidated = Recording::new();
            consolidated
                .put(
                    "zarr.json",
                    &consolidated_group(&[
                        ("__x", array("/__x")),
                        ("c", GROUP.to_string()),
                        ("c/__x", array("/c/__x")),
                        ("__g", GROUP.to_string()),
                        ("__g/__v", array("/__g/__v")),
                    ]),
                )
                .await;
            let store: AsyncReadableListableStorage = consolidated.clone();
            let root = Group::async_open(store.clone(), "/").await.expect("open");
            let children = child_nodes(&store, "/", &root, None)
                .await
                .expect("children");
            assert_eq!(paths(&direct(children, "/").0), ["/__g", "/__x", "/c"]);
            assert!(root.async_children(false).await.is_err());
        });
    }

    /// The consolidated metadata of a root group whose map is `metadata`.
    fn nested(metadata: &serde_json::Value) -> Option<Consolidated> {
        let root: GroupMetadata = serde_json::from_value(serde_json::json!({
            "zarr_format": 3, "node_type": "group", "attributes": {},
            "consolidated_metadata": {
                "kind": "inline", "must_understand": false, "metadata": metadata.clone(),
            },
        }))
        .expect("group metadata");
        Consolidated::of(&root).expect("nested")
    }

    /// Every node of `consolidated` below the root of the map, pre-order:
    /// its path, then `/` for a group.
    fn nodes_of(consolidated: &Consolidated, path: &str) -> Vec<String> {
        nodes_below(consolidated, MAP_ROOT, path)
    }

    /// Every node of `consolidated` below its node `at`, at `path`.
    fn nodes_below(consolidated: &Consolidated, at: At, path: &str) -> Vec<String> {
        let mut nodes = Vec::new();
        for (child, node) in consolidated.children(at, path) {
            let group = matches!(consolidated.metadata(node), Some(NodeMetadata::Group(_)));
            nodes.push(if group {
                format!("{child}/")
            } else {
                child.clone()
            });
            nodes.extend(nodes_below(consolidated, node, &child));
        }
        nodes
    }

    fn group_json(map: Option<serde_json::Value>) -> serde_json::Value {
        let mut group: serde_json::Value = serde_json::from_str(GROUP).expect("group");
        if let Some(map) = map {
            group["consolidated_metadata"] =
                serde_json::json!({"kind": "inline", "must_understand": false, "metadata": map});
        }
        group
    }

    fn array_json(name: &str) -> serde_json::Value {
        serde_json::from_str(&array(name)).expect("array")
    }

    /// Consolidated metadata is nested as zarr-python 3.4 nests it
    /// (`ConsolidatedMetadata.from_dict`, `_flat_to_nested`); the Python
    /// test `test_opens_match_engine_zarr` compares the opens of such stores
    /// (its `e_*` and `g_*` kinds) with `engine="zarr"`'s.
    #[test]
    fn consolidated_metadata_nests_as_zarr_python_nests_it() {
        let empty = || Some(serde_json::json!({}));
        // As zarr-python writes it: flat keys, each group's own map empty.
        let written = nested(&serde_json::json!({
            "x": array_json("x"),
            "g": group_json(empty()),
            "g/a": array_json("g/a"),
            "g/h": group_json(empty()),
            "g/h/b": array_json("g/h/b"),
        }));
        assert_eq!(
            nodes_of(&written.expect("map"), "/"),
            ["/g/", "/g/a", "/g/h/", "/g/h/b", "/x"]
        );
        // A top-level entry's own map is replaced by its flat children,
        // none here.
        let top = nested(&serde_json::json!({"g": group_json(Some(serde_json::json!({
            "a": array_json("g/a"),
        })))}));
        assert_eq!(nodes_of(&top.expect("map"), "/"), ["/g/"]);
        // A nested entry no key names a child of keeps its own map, nested
        // by the same rules (its own top-level `k` loses its map).
        let kept = nested(&serde_json::json!({
            "g": group_json(empty()),
            "g/h": group_json(Some(serde_json::json!({
                "b": array_json("g/h/b"),
                "k": group_json(Some(serde_json::json!({"lost": array_json("lost")}))),
                "k/c": array_json("g/h/k/c"),
            }))),
        }));
        assert_eq!(
            nodes_of(&kept.expect("map"), "/"),
            ["/g/", "/g/h/", "/g/h/b", "/g/h/k/", "/g/h/k/c"]
        );
        // One a key names a child of takes its flat children instead; one
        // with no map of its own has no children.
        let replaced = nested(&serde_json::json!({
            "g": group_json(empty()),
            "g/h": group_json(Some(serde_json::json!({"z": array_json("z")}))),
            "g/h/b": array_json("g/h/b"),
            "g/n": group_json(None),
        }));
        assert_eq!(
            nodes_of(&replaced.expect("map"), "/"),
            ["/g/", "/g/h/", "/g/h/b", "/g/n/"]
        );
        // A leading `/` is tolerated and the group's own entry skipped, as
        // by zarrs; a key below no group of the map is dropped.
        let odd = nested(&serde_json::json!({
            "": group_json(None),
            "/g": group_json(empty()),
            "/g/a": array_json("g/a"),
            "q/r": array_json("q/r"),
            "g/a/s": array_json("g/a/s"),
        }));
        assert_eq!(nodes_of(&odd.expect("map"), "/"), ["/g/", "/g/a"]);
        // A key can name a child of a group a kept map holds: `g/h` keeps
        // its own map, which holds `k`, the parent of `g/h/k/c`.
        let deeper = nested(&serde_json::json!({
            "g": group_json(empty()),
            "g/h": group_json(Some(serde_json::json!({"k": group_json(empty())}))),
            "g/h/k/c": array_json("g/h/k/c"),
        }));
        assert_eq!(
            nodes_of(&deeper.expect("map"), "/"),
            ["/g/", "/g/h/", "/g/h/k/", "/g/h/k/c"]
        );
        // Of two keys for one node, `g` wins over `/g` on every open.
        let group = |key: &str| serde_json::json!({"zarr_format": 3, "node_type": "group", "attributes": {"key": key}});
        for _ in 0..8 {
            let twice =
                nested(&serde_json::json!({"/g": group("/g"), "g": group("g")})).expect("map");
            let Some(NodeMetadata::Group(GroupMetadata::V3(kept))) =
                twice.find("g").and_then(|at| twice.metadata(at))
            else {
                panic!("a group");
            };
            assert_eq!(kept.attributes["key"], "g");
        }
        // `__` names are kept, at every depth.
        let reserved = nested(&serde_json::json!({
            "__g": group_json(empty()),
            "__g/__v": array_json("__g/__v"),
        }));
        assert_eq!(
            nodes_of(&reserved.expect("map"), "/"),
            ["/__g/", "/__g/__v"]
        );
    }

    /// A group's own consolidated metadata is taken out of its metadata once
    /// nested, unless it is marked `must_understand` (as a field without
    /// `"must_understand": false` is): that one stays, for the build of the
    /// group to refuse it as zarrs's open does.
    #[test]
    fn a_map_marked_must_understand_stays_in_its_group() {
        let marked = serde_json::json!({
            "zarr_format": 3, "node_type": "group", "attributes": {},
            "consolidated_metadata": {"kind": "inline", "metadata": {}},
        });
        let map = nested(&serde_json::json!({
            "g": marked,
            "h": group_json(Some(serde_json::json!({}))),
        }))
        .expect("map");
        for (name, kept) in [("g", true), ("h", false)] {
            let Some(NodeMetadata::Group(GroupMetadata::V3(group))) =
                map.find(name).and_then(|at| map.metadata(at))
            else {
                panic!("a group");
            };
            assert_eq!(
                group
                    .additional_fields
                    .contains_key("consolidated_metadata"),
                kept,
                "{name}"
            );
        }
    }

    /// The node at a path of the map, as zarr-python's
    /// `_getitem_consolidated` finds it; none through an array or for a
    /// name the map does not hold.
    #[test]
    fn consolidated_metadata_finds_a_node_by_its_path() {
        let map = || {
            nested(&serde_json::json!({
                "x": array_json("x"),
                "g": group_json(Some(serde_json::json!({}))),
                "g/h": group_json(Some(serde_json::json!({}))),
                "g/h/b": array_json("g/h/b"),
            }))
            .expect("map")
        };
        let map = map();
        let found = map.find("g/h").expect("g/h");
        assert!(matches!(map.metadata(found), Some(NodeMetadata::Group(_))));
        assert_eq!(nodes_below(&map, found, "/g/h"), ["/g/h/b"]);
        let array = map.find("g/h/b").expect("g/h/b");
        assert!(matches!(map.metadata(array), Some(NodeMetadata::Array(_))));
        for absent in ["nope", "g/nope", "x/y", "g/h/b/c", ""] {
            assert!(map.find(absent).is_none(), "{absent:?}");
        }
    }

    /// A group without consolidated metadata, or with a map zarrs cannot
    /// read, has none, as zarrs's `Group::consolidated_metadata` says; a
    /// key zarrs refuses is its error, as from `child_nodes`.
    #[test]
    fn consolidated_metadata_is_what_zarrs_reads() {
        let plain: GroupMetadata = serde_json::from_str(GROUP).expect("group");
        assert!(Consolidated::of(&plain).expect("none").is_none());
        let other_kind: GroupMetadata = serde_json::from_value(serde_json::json!({
            "zarr_format": 3, "node_type": "group", "attributes": {},
            "consolidated_metadata": {"kind": "other", "metadata": {}},
        }))
        .expect("group");
        assert!(Consolidated::of(&other_kind).expect("none").is_none());
        let v2: GroupMetadata = serde_json::from_str(r#"{"zarr_format": 2}"#).expect("v2");
        assert!(Consolidated::of(&v2).expect("none").is_none());

        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            recording
                .put(
                    "zarr.json",
                    &consolidated_group(&[("g", GROUP.to_string()), ("g/..", GROUP.to_string())]),
                )
                .await;
            let store: AsyncReadableListableStorage = recording.clone();
            let group = Group::async_open(store.clone(), "/").await.expect("open");
            let zarrs = group.async_children(false).await.expect_err("refused");
            let nested = Consolidated::of(group.metadata())
                .expect("nested")
                .expect("map");
            let refused = nested
                .refused(nested.find("g").expect("g"))
                .expect_err("refused");
            assert_eq!(refused.to_string(), zarrs.to_string());
        });
    }

    /// A key of consolidated metadata holding a name no node can have is
    /// kept at the group it names a child of and refused only there (#199):
    /// every other group of the map is whole. One below an array, or below
    /// no node of the map, is dropped.
    #[test]
    fn a_key_no_node_can_have_is_refused_at_its_group() {
        let map = nested(&serde_json::json!({
            "g1": group_json(Some(serde_json::json!({}))),
            "g1/a": array_json("g1/a"),
            "g2": group_json(Some(serde_json::json!({}))),
            "g2/..": array_json("g2/.."),
            "g2/h": group_json(Some(serde_json::json!({}))),
            "g2/h/./w": group_json(None),
            "g2/h/b": array_json("g2/h/b"),
            "..": group_json(None),
            "g1/a/": array_json("g1/a/"),
            "nope/../x": array_json("x"),
            "/g3//w": array_json("w"),
        }))
        .expect("map");
        assert_eq!(
            nodes_of(&map, "/"),
            ["/g1/", "/g1/a", "/g2/", "/g2/h/", "/g2/h/b"]
        );
        let refused = |path: &str| {
            let at = if path.is_empty() {
                MAP_ROOT
            } else {
                map.find(path).expect("a node")
            };
            map.refused(at).err().map(|err| err.to_string())
        };
        let invalid = |name: &str, key: &str| {
            Some(format!(
                "invalid node path invalid node name `{name}` in '{key}'"
            ))
        };
        assert_eq!(refused(""), invalid("..", ".."));
        assert_eq!(refused("g1"), None);
        assert_eq!(refused("g2"), invalid("..", "g2/.."));
        assert_eq!(refused("g2/h"), invalid(".", "g2/h/./w"));
    }

    /// A key's group is the names before its last, or before its first name
    /// no node can have.
    #[test]
    fn owner_is_the_group_a_key_names_a_child_of() {
        for (key, group) in [
            ("a", ""),
            ("a/b", "a"),
            ("a/b/c", "a/b"),
            ("..", ""),
            ("../w", ""),
            ("a/..", "a"),
            ("a/./w", "a"),
            ("a//w", "a"),
            ("a/", "a"),
            ("a/b/", "a/b"),
            ("a/b/../c/d", "a/b"),
        ] {
            assert_eq!(owner(key), group, "{key}");
        }
    }

    /// A cover holds a walk of its anchor and, when it covers the subtree,
    /// of any group below it; a walk of an ancestor for its arrays alone,
    /// and no walk of a group beside its path.
    #[test]
    fn a_cover_covers_its_walks() {
        let subtree = Cover::new("/a/b", true);
        let group = Cover::new("/a/b", false);
        for (path, recursive, by_subtree, by_group) in [
            ("/a/b", true, true, false),
            ("/a/b", false, true, true),
            ("/a/b/c", true, true, false),
            ("/a/b/c", false, true, false),
            ("/a", false, true, true),
            ("/", false, true, true),
            ("/a", true, false, false),
            ("/", true, false, false),
            ("/a/bc", false, false, false),
            ("/x", false, false, false),
        ] {
            assert_eq!(
                subtree.covers(path, recursive),
                by_subtree,
                "{path} {recursive}"
            );
            assert_eq!(
                group.covers(path, recursive),
                by_group,
                "{path} {recursive}"
            );
        }
        assert!(Cover::new("/", true).covers("/x/y", true));
        assert!(subtree.is_ancestor("/a") && subtree.is_ancestor("/"));
        assert!(!subtree.is_ancestor("/a/b") && !subtree.is_ancestor("/a/b/c"));
    }

    /// The root's `zarr.json` read through a cover is the document
    /// `serde_json` reads, every kind of value included, but for the entries
    /// of the map the cover does not hold; a document that is not JSON is
    /// an error, as `serde_json`'s.
    #[test]
    fn covered_root_reads_what_serde_json_reads() {
        let document = serde_json::json!({
            "zarr_format": 3, "node_type": "group", "big": 18_446_744_073_709_551_615_u64,
            "neg": -3, "float": 1.5, "null": null, "list": [1, "two", [3.0], {"four": false}],
            "attributes": {"consolidated_metadata": {"metadata": {"x": 1}}},
            "consolidated_metadata": {
                "kind": "inline", "must_understand": false,
                "metadata": {"a": {"k": [1, null]}, "a/b": true, "c": "c", "c/d": 2},
            },
        });
        let bytes = serde_json::to_vec(&document).expect("bytes");
        let whole = covered_root(&bytes, &Cover::new("/", true)).expect("parsed");
        assert_eq!(whole, document);
        let mut expected = document.clone();
        expected["consolidated_metadata"]["metadata"]
            .as_object_mut()
            .expect("map")
            .retain(|key, _| key != "c/d");
        let part = covered_root(&bytes, &Cover::new("/a", true)).expect("parsed");
        assert_eq!(part, expected);
        assert!(covered_root(b"{not json", &Cover::new("/", true)).is_err());
        assert!(covered_root(b"{} trailing", &Cover::new("/", true)).is_err());
    }

    /// A walk's cover keeps the entries of the root's map that the walks of
    /// its open need, no others: for every group of a map, a cover of its
    /// subtree (or of the group alone) holds the same children, at the
    /// group, below it and at each of its ancestors, as the whole map.
    #[test]
    fn a_cover_holds_what_its_walks_need() {
        let empty = || Some(serde_json::json!({}));
        let metadata = serde_json::json!({
            "x": array_json("x"),
            "g": group_json(empty()),
            "g/a": array_json("g/a"),
            "g/h": group_json(Some(serde_json::json!({"z": array_json("z")}))),
            "g/h/b": array_json("g/h/b"),
            "g/k": group_json(Some(serde_json::json!({
                "c": array_json("g/k/c"),
                "m": group_json(Some(serde_json::json!({"d": array_json("d")}))),
            }))),
            "/g/n": group_json(empty()),
            "g/n/e": array_json("g/n/e"),
            "q": group_json(empty()),
            "q/r": group_json(empty()),
            "q/r/f": array_json("q/r/f"),
            "q/..": array_json("bad"),
        });
        let whole = nested(&metadata).expect("map");
        let root = serde_json::json!({
            "zarr_format": 3, "node_type": "group", "attributes": {},
            "consolidated_metadata": {
                "kind": "inline", "must_understand": false, "metadata": metadata,
            },
        })
        .to_string();
        let groups = ["", "g", "g/h", "g/k", "g/k/m", "g/n", "q", "q/r"];
        let children = |map: &Consolidated, path: &str| {
            let at = if path.is_empty() {
                MAP_ROOT
            } else {
                map.find(path).expect("a node")
            };
            let refused = map.refused(at).is_err();
            (nodes_below(map, at, &format!("/{path}")), refused)
        };
        let direct = |map: &Consolidated, path: &str| {
            let at = if path.is_empty() {
                MAP_ROOT
            } else {
                map.find(path).expect("a node")
            };
            map.children(at, path)
                .map(|(child, _)| child)
                .collect::<Vec<_>>()
        };
        crate::runtime::handle().block_on(async {
            for anchor in groups {
                for subtree in [false, true] {
                    let recording = Recording::new();
                    recording.put("zarr.json", &root).await;
                    let store: AsyncReadableListableStorage = recording.clone();
                    let cover = Cover::new(anchor, subtree);
                    let read = read_root(&store, cover).await.expect("read");
                    let map = read.map.expect("map");
                    let case = format!("anchor={anchor:?} subtree={subtree}");
                    if subtree {
                        assert_eq!(children(&map, anchor), children(&whole, anchor), "{case}");
                    }
                    let mut path = anchor;
                    loop {
                        assert_eq!(direct(&map, path), direct(&whole, path), "{case} at {path}");
                        if path.is_empty() {
                            break;
                        }
                        path = path.rsplit_once('/').map_or("", |(parent, _)| parent);
                    }
                    if anchor == "g/h" && !subtree {
                        // Not the other groups' children: `q`'s are left out.
                        assert!(map.find("q/r").is_none(), "{case}");
                    }
                }
            }
        });
    }

    /// The root is read with one request. It gives nothing when it has no
    /// `zarr.json`, one that does not parse, or one that is not a Zarr v3
    /// group, or when the store refuses it for want of permission; its
    /// metadata alone when it holds no consolidated metadata; its map,
    /// taken out of its metadata, when it does. Any other storage error is
    /// the read's error.
    #[test]
    fn read_root_reads_the_root_zarr_json_once() {
        crate::runtime::handle().block_on(async {
            for root in [
                None,
                Some("{not json"),
                Some(&array("x") as &str),
                Some(r#"{"zarr_format": 2}"#),
                Some(r#"{"zarr_format": 3, "node_type": "group", "attributes": 1}"#),
            ] {
                let recording = Recording::new();
                if let Some(root) = root {
                    recording.put("zarr.json", root).await;
                }
                let store: AsyncReadableListableStorage = recording.clone();
                let found = read_root(&store, Cover::new("/", true))
                    .await
                    .expect("read");
                assert!(found.group.is_none() && found.map.is_none(), "{root:?}");
                assert_eq!(recording.take(), ["get zarr.json"], "{root:?}");
            }
            let recording = Recording::new();
            recording.put("zarr.json", GROUP).await;
            let store: AsyncReadableListableStorage = recording.clone();
            let found = read_root(&store, Cover::new("/", true))
                .await
                .expect("read");
            assert!(found.group.is_some() && found.map.is_none());
            assert_eq!(recording.take(), ["get zarr.json"]);

            let recording = Recording::new();
            recording
                .put(
                    "zarr.json",
                    &consolidated_group(&[("g", GROUP.to_string()), ("g/a", array("g/a"))]),
                )
                .await;
            let store: AsyncReadableListableStorage = recording.clone();
            let found = read_root(&store, Cover::new("/", true))
                .await
                .expect("read");
            assert_eq!(
                nodes_of(found.map.as_ref().expect("map"), "/"),
                ["/g/", "/g/a"]
            );
            let Some(GroupMetadata::V3(group)) = found.group else {
                panic!("a v3 group");
            };
            assert!(
                !group
                    .additional_fields
                    .contains_key("consolidated_metadata")
            );
            assert_eq!(recording.take(), ["get zarr.json"]);

            for (error, denied) in [
                (denied_error(), true),
                (unauthenticated_error(), true),
                (
                    "Generic S3 error: Error after 10 retries: HTTP 503".to_string(),
                    false,
                ),
            ] {
                let recording = Recording::new();
                recording.fail_gets(&error);
                let store: AsyncReadableListableStorage = recording.clone();
                let found = read_root(&store, Cover::new("/", true)).await;
                match found {
                    Ok(root) => {
                        assert!(denied, "{error}");
                        assert!(root.group.is_none() && root.map.is_none());
                    }
                    Err(err) => {
                        assert!(!denied, "{error}");
                        assert!(err.to_string().contains(&error), "{err}");
                    }
                }
                assert_eq!(recording.take(), ["get zarr.json"], "{error}");
            }
        });
    }

    /// The text `zarrs_object_store` hands on for `object_store`'s refusal
    /// of a read for want of permission (HTTP 403).
    fn denied_error() -> String {
        zarrs_object_store::object_store::Error::PermissionDenied {
            path: "zarr.json".into(),
            source: "HTTP 403".into(),
        }
        .to_string()
    }

    /// As [`denied_error`], for want of credentials (HTTP 401).
    fn unauthenticated_error() -> String {
        zarrs_object_store::object_store::Error::Unauthenticated {
            path: "zarr.json".into(),
            source: "HTTP 401".into(),
        }
        .to_string()
    }

    /// The text of a local file the process may not read, as
    /// `object_store`'s `LocalFileSystem` reports it.
    fn local_denied_error() -> String {
        zarrs_object_store::object_store::Error::Generic {
            store: "LocalFileSystem",
            source: format!(
                "Unable to open file /x/zarr.json: {}",
                super::local_access_denied()
            )
            .into(),
        }
        .to_string()
    }

    /// `access_denied` tells `object_store`'s permission errors by the
    /// text `zarrs_object_store` hands on, pinned here against the
    /// `object_store` this crate builds with.
    #[test]
    fn access_denied_is_object_store_permission_errors() {
        use zarrs_storage::StorageError;
        for (text, denied) in [
            (denied_error(), true),
            (unauthenticated_error(), true),
            (local_denied_error(), true),
            ("Generic S3 error: HTTP 500".to_string(), false),
            ("Object at location zarr.json not found".to_string(), false),
        ] {
            assert_eq!(
                super::access_denied(&StorageError::Other(text.clone())),
                denied,
                "{text}"
            );
        }
    }

    /// Zarr v2 metadata is returned as such, for the walk to refuse it,
    /// and Zarr v2 metadata in a `zarr.json` is an error, as with zarrs.
    #[test]
    fn child_nodes_report_zarr_v2_children() {
        crate::runtime::handle().block_on(async {
            let recording = Recording::new();
            recording.put("zarr.json", GROUP).await;
            recording.put("__a/.zarray", r#"{"zarr_format": 2, "shape": [4], "chunks": [4], "dtype": "<i2", "compressor": null, "fill_value": 0, "order": "C", "filters": null}"#).await;
            recording.put("__g/.zgroup", r#"{"zarr_format": 2}"#).await;
            let store: AsyncReadableListableStorage = recording.clone();
            let root = Group::async_open(store.clone(), "/").await.expect("open");
            let children = child_nodes(&store, "/", &root, None).await.expect("children");
            let (children, _) = direct(children, "/");
            assert_eq!(paths(&children), ["/__a", "/__g"]);
            assert!(matches!(
                children[0].1,
                NodeMetadata::Array(ArrayMetadata::V2(_))
            ));
            assert!(matches!(
                children[1].1,
                NodeMetadata::Group(GroupMetadata::V2(_))
            ));

            recording
                .put("__b/zarr.json", r#"{"zarr_format": 2, "node_type": "group"}"#)
                .await;
            let err = child_nodes(&store, "/", &root, None).await.expect_err("mismatch");
            assert!(
                matches!(err, NodeCreateError::MetadataVersionMismatch),
                "{err}"
            );
        });
    }
}
