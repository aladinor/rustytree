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

use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use zarrs::array::ArrayMetadata;
use zarrs::config::{UseConsolidatedMetadata, global_config};
use zarrs::group::{Group, GroupMetadata};
use zarrs::metadata::v2::{ArrayMetadataV2, GroupMetadataV2};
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
fn child_path(parent: &str, name: &str) -> String {
    if parent == "/" {
        format!("/{name}")
    } else {
        format!("{parent}/{name}")
    }
}

/// The children of the group at `path` of `store`, each with its path and
/// metadata, as zarrs's `Group::async_children(false)` returns them, with
/// the same requests: the direct children in the group's consolidated
/// metadata when zarrs's policy uses it (no request), otherwise one
/// `list_dir` of the group and, one child after the other, its metadata
/// read as zarrs reads it (`zarr.json`, then the Zarr v2 keys). A listed
/// prefix with no metadata is skipped. `group` is the group opened at
/// `path` (through [`locate`]), for its consolidated metadata.
///
/// Unlike zarrs, a name starting with `__` is kept (see the module docs).
pub(crate) async fn child_nodes<TStorage: ?Sized>(
    store: &AsyncReadableListableStorage,
    path: &str,
    group: &Group<TStorage>,
) -> Result<Vec<(String, NodeMetadata)>, NodeCreateError> {
    // zarrs's `resolve_consolidated_policy`.
    let policy = global_config().use_consolidated_metadata();
    let consolidated = match policy {
        UseConsolidatedMetadata::Never => None,
        UseConsolidatedMetadata::Auto | UseConsolidatedMetadata::Must => {
            group.consolidated_metadata()
        }
    };
    match (consolidated, policy) {
        (Some(consolidated), _) => consolidated_children(path, consolidated),
        (None, UseConsolidatedMetadata::Must) => Err(NodeCreateError::MissingMetadata(format!(
            "Consolidated metadata required but missing on group {path}"
        ))),
        (None, _) => listed_children(store, path).await,
    }
}

/// The direct children of the group at `path` in its consolidated metadata,
/// sorted by path, as zarrs's `expand_consolidated_metadata` and
/// `direct_children_from_flat` give them. A key is a path relative to the
/// group, a leading `/` tolerated; the group's own entry (`""`) is skipped.
/// A key zarrs refuses for another reason than a `__` name (an empty name,
/// one of periods only) is still an error.
fn consolidated_children(
    path: &str,
    consolidated: ConsolidatedMetadata,
) -> Result<Vec<(String, NodeMetadata)>, NodeCreateError> {
    let mut children = Vec::new();
    for (relative, metadata) in consolidated.metadata {
        let relative = relative.strip_prefix('/').unwrap_or(&relative);
        if relative.is_empty() {
            continue;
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
        if !relative.contains('/') {
            children.push((child_path(path, relative), metadata));
        }
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(children)
}

/// The children of the group at `path` found by listing it: zarrs's
/// `async_get_child_nodes` without its `__` filter.
async fn listed_children(
    store: &AsyncReadableListableStorage,
    path: &str,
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
        match node_metadata(store, prefix, &child).await {
            Ok(metadata) => children.push((child, metadata)),
            Err(NodeCreateError::MissingMetadata(_)) => {}
            Err(err) => return Err(err),
        }
    }
    Ok(children)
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
async fn parsed<T: DeserializeOwned>(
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
    use std::sync::{Arc, Mutex};

    use futures::TryStreamExt;
    use zarrs::array::ArrayMetadata;
    use zarrs::group::{Group, GroupMetadata};
    use zarrs::node::{NodeCreateError, NodeMetadata};
    use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
    use zarrs_storage::store::AsyncMemoryStore;
    use zarrs_storage::{
        AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncReadableListableStorage,
        AsyncReadableStorageTraits, AsyncWritableStorageTraits, MaybeBytes, StorageError, StoreKey,
        StoreKeys, StoreKeysPrefixes, StorePrefix,
    };

    use super::{NodeRooted, child_nodes, locate, reserved_name_prefix};

    /// A memory store that records every call made of it, with its key or
    /// prefix, in order.
    struct Recording {
        inner: AsyncMemoryStore,
        calls: Mutex<Vec<String>>,
    }

    impl Recording {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: AsyncMemoryStore::new(),
                calls: Mutex::new(Vec::new()),
            })
        }

        fn record(&self, call: &str, at: &str) {
            self.calls
                .lock()
                .expect("not poisoned")
                .push(format!("{call} {at}"));
        }

        fn take(&self) -> Vec<String> {
            std::mem::take(&mut *self.calls.lock().expect("not poisoned"))
        }

        async fn put(&self, key: &str, value: &str) {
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
        (Vec<(String, NodeMetadata)>, Vec<String>),
        (Vec<(String, NodeMetadata)>, Vec<String>),
    ) {
        let store: AsyncReadableListableStorage = recording.clone();
        let group = Group::async_open(store.clone(), path)
            .await
            .expect("open group");
        recording.take();
        let native = child_nodes(&store, path, &group).await.expect("children");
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
                assert_eq!(native, zarrs, "{path}");
                assert_eq!(native_calls, zarrs_calls, "{path}");
            }
            let ((native, calls), _) = both_listings(&listed, "/g").await;
            assert_eq!(paths(&native), ["/g/a", "/g/h", "/g/v2a", "/g/v2g"]);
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
            assert_eq!(native, zarrs);
            assert_eq!(paths(&native), ["/b", "/g"]);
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
            assert_eq!(native, zarrs);
            assert_eq!(paths(&native), ["/g/a", "/g/h"]);
            assert_eq!((native_calls.len(), zarrs_calls.len()), (0, 0));
        });
    }

    /// A child name zarrs refuses for another reason than `__` (a name of
    /// periods only) fails the listing with zarrs's own error, from
    /// consolidated metadata and from a listing alike.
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
                let native = child_nodes(&store, path, &group)
                    .await
                    .expect_err("refused");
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
                let children = child_nodes(&store, path, &group).await.expect("children");
                assert_eq!(paths(&children), expected, "{path}");
            }
            // `/__x` and `/c/__x` are different nodes, each with its own metadata.
            let group = Group::async_open(store.clone(), "/c").await.expect("open");
            let children = child_nodes(&store, "/c", &group).await.expect("children");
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
            let children = child_nodes(&store, "/", &root).await.expect("children");
            assert_eq!(paths(&children), ["/__g", "/__x", "/c"]);
            assert!(root.async_children(false).await.is_err());
        });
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
            let children = child_nodes(&store, "/", &root).await.expect("children");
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
            let err = child_nodes(&store, "/", &root).await.expect_err("mismatch");
            assert!(
                matches!(err, NodeCreateError::MetadataVersionMismatch),
                "{err}"
            );
        });
    }
}
