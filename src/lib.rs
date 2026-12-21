//! rustytree — Rust-backed xarray `DataTree` backend.
//!
//! `xr.open_datatree(engine="rustytree")` resolves through this module's
//! `open_datatree` `PyO3` function. Supported inputs today: local-filesystem
//! paths (icechunk + vanilla Zarr v3) and `s3://` URLs (icechunk + vanilla,
//! auto-detected via a HEAD probe on `<prefix>/repo`). The walk is
//! recursive and parallel; each variable carries a `ZarrsArrayHandle`
//! that defers chunk reads until xarray asks for them.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use numpy::PyArray1;
use pyo3::Bound;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use serde_json::Value as JsonValue;

mod array;
mod chunk_tasks;
mod dtype_dispatch;
mod error;
mod glob;
mod icechunk_store;
mod logging;
mod node;
mod node_location;
// No direct callers: the `#[typetag::serde]` impls in this module register
// themselves into `inventory` at link time so icechunk's `Session` deserializer
// can resolve arraylake/Earthmover credential fetchers. Declaring the module is
// what compiles those registrations into the cdylib. See the module docs.
mod py_credentials;
mod runtime;
mod shards;
mod store;
#[cfg(test)]
mod test_support;
mod url;
mod walk;

use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::array::{ZarrsArrayHandle, strings_to_pyobject_array};
use crate::error::Result;
use crate::node::{EagerElements, NodeData, VarMeta};
use crate::store::{ReopenSpec, StoreContents};
use crate::url::StoreSpec;

/// Open a Zarr v3 store and return a metadata snapshot of every group
/// in the tree rooted at `group` (default `"/"`).
///
/// `source` is one of:
///   - **`bytes`**: msgpack-serialised `icechunk::session::Session`,
///     produced by `icechunk-python`'s `PySession.as_bytes()`. The
///     primary cross-extension handoff for icechunk: users construct
///     the Session in icechunk-python with whatever branch / creds /
///     cache config they want, then hand the bytes to us.
///   - **`str`**: a local-filesystem path, `file://` URL, or `s3://`
///     URL pointing at a **vanilla Zarr v3** store, OR a local-fs path
///     pointing at an icechunk repository (auto-detected via the
///     `<root>/repo` + `<root>/snapshots/` heuristic). Remote icechunk
///     URL dispatch (the old `s3://...icechunk_repo` path) is no
///     longer supported — pass session bytes instead.
///
/// `branch` selects the icechunk branch on local-fs icechunk paths
/// (default `"main"`); silently ignored on every other input.
///
/// `storage_options` accepts the fsspec/xarray-style keys for `s3://`
/// vanilla Zarr v3 inputs (`region`, `endpoint`, `access_key_id`,
/// `secret_access_key`, `session_token`, `allow_http`,
/// `skip_signature` / alias `anon`). Unknown keys are rejected.
/// Ignored for `bytes` inputs (icechunk owns its own credentials via
/// the user's session).
///
/// `max_concurrency` caps the number of concurrent group-discovery I/O
/// operations (default 32). Per-array fan-out within each group is
/// independent of this cap.
///
/// `consolidated` (default `true`) is xarray's `consolidated` for a plain
/// Zarr v3 store, `None` and `True` alike: by default the walk takes every
/// node below a start group with consolidated metadata (its own, or the
/// root's, which it reads first for a `group` below the root) from that
/// metadata, as zarr-python does, even where it is older than a node's own
/// `zarr.json`. With `false` the start group's consolidated metadata is
/// not used and the root's is not read, as xarray's `consolidated=False`.
/// Ignored for icechunk inputs.
///
/// `_root` (private, default none) is a [`RootRead`] the Python entrypoint
/// makes for one `open_datatree` call and passes to each of the call's
/// walks (the subtree of `group`, then each of its ancestors), so that the
/// store's root `zarr.json` is read by the first walk that reads it and,
/// when it is a Zarr v3 group, by no other, and every walk takes its nodes
/// from the same consolidated metadata (#199). A walk without one makes its own. Every walk handed one
/// `RootRead` must open the same store; icechunk inputs ignore it.
///
/// `recursive` (default `true`) controls whether the walk descends past
/// `group`. With `recursive=false` the result contains exactly one
/// node — the requested group itself, with its arrays. The Python
/// `open_dataset` path auto-selects `recursive=false` for literal-group
/// opens so a single-Dataset request doesn't pay for siblings it
/// discards. Glob `group=` patterns require `recursive=true`.
///
/// `eager_coords` (default `true`) controls whether the walk pre-fetches
/// the values of 1-D self-named dimension coordinates (e.g. `x` with
/// `dims == ["x"]`), numeric and vlen `string` (declared `StringDType`).
/// With `eager_coords=false` those variables are left lazy: their var
/// dicts carry no `"data"` key and are read on demand through their
/// `handle`. No other vlen `string` variable is pre-fetched on either
/// setting. The pre-fetch is capped (1 Mi elements numeric; 4096 elements
/// and 8 MiB for vlen `string`): a variable over its cap stays lazy, as
/// does a vlen `bytes` variable. Fixed-width string coords (`<U`) are not
/// pre-fetched on either setting.
///
/// `drop_variables` (default none) names variables the walk never
/// pre-fetches, in any group: the Python entrypoint passes xarray's
/// `drop_variables`, so a variable xarray drops is never fetched. They
/// are still listed in the result, as xarray drops them itself.
///
/// Warning: with `eager_coords=false`, a caller that lets xarray build
/// its default indexes triggers one serial read per coordinate (measured
/// on the 185-node KLOT store: 46 s instead of 4 s). Pass
/// `eager_coords=false` only together with an index strategy that does
/// not read coordinate values at open.
///
/// The returned dict is keyed by absolute group path:
///
/// ```text
/// {
///     "/":          {"path", "attrs", "vars": [...]},
///     "/group_a":   {"path", "attrs", "vars": [...]},
///     "/group_a/x": {"path", "attrs", "vars": [...]},
///     ...
/// }
/// ```
#[pyfunction]
#[pyo3(signature = (source, *, group = None, branch = None, storage_options = None, max_concurrency = None, recursive = None, consolidated = None, glob = None, eager_coords = None, drop_variables = None, _root = None))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 kwargs surface; bundling would change the user-facing signature."
)]
#[expect(
    clippy::used_underscore_binding,
    reason = "`_root` is the private keyword's Python name, which PyO3 takes from the binding"
)]
fn open_datatree<'py>(
    py: Python<'py>,
    source: &Bound<'_, PyAny>,
    group: Option<&str>,
    branch: Option<&str>,
    storage_options: Option<&Bound<'_, PyDict>>,
    max_concurrency: Option<usize>,
    recursive: Option<bool>,
    consolidated: Option<bool>,
    glob: Option<&str>,
    eager_coords: Option<bool>,
    drop_variables: Option<Vec<String>>,
    _root: Option<&RootRead>,
) -> PyResult<Bound<'py, PyDict>> {
    let group_path = group.unwrap_or("/").to_string();
    let max_concurrency_val = max_concurrency;
    let recursive_val = recursive.unwrap_or(true);
    let consolidated_val = consolidated.unwrap_or(true);
    let eager_coords_val = eager_coords.unwrap_or(true);
    let drop_variables: BTreeSet<String> = drop_variables.unwrap_or_default().into_iter().collect();
    let glob_predicate = glob.map(crate::glob::GlobPredicate::parse);
    let root = _root.map_or_else(Arc::default, |root| Arc::clone(&root.cell));

    // Branch on input type: `bytes` = icechunk session handoff;
    // `str`/`Path` = local path or vanilla Zarr v3 URL.
    if let Ok(bytes) = source.cast::<PyBytes>() {
        // Reopen spec = a pure mirror of icechunk's own serialization: retain the
        // `PySession.as_bytes()` msgpack and reopen through the session cache
        // (a cached live session for equal bytes, else `Session::from_bytes`).
        // One `Arc`, shared: the walk borrows it and every array's handle clones
        // the `Arc` (not the bytes), so the session bytes are copied once.
        let spec = Arc::new(store::ReopenSpec::IcechunkSession {
            bytes: bytes.as_bytes().to_vec(),
        });
        let glob_predicate = glob_predicate.clone();
        let spec_for_walk = Arc::clone(&spec);
        let (nodes, contents) = py.detach(move || -> Result<_> {
            runtime::handle().block_on(async {
                let session_start = Instant::now();
                let walk_source = store::build_store_from_spec(&spec_for_walk)?;
                runtime::timing("session build", session_start);
                let contents = walk_source.contents();
                let nodes = walk::walk_recursive(
                    walk_source,
                    &group_path,
                    max_concurrency_val,
                    recursive_val,
                    consolidated_val,
                    &root,
                    glob_predicate.as_ref(),
                    eager_coords_val,
                    &drop_variables,
                )
                .await?;
                Ok((nodes, contents))
            })
        })?;
        return nodes_to_pydict(py, &nodes, Some(&spec), &contents);
    }

    // Fall through: string-shaped input (URL or path).
    let path: String = source.extract().map_err(|_| {
        PyValueError::new_err(
            "rustytree.open_datatree: `source` must be either `bytes` (icechunk session) or \
             `str`/`Path` (URL or local path); got an object of an unsupported type",
        )
    })?;
    let spec = url::parse_store_spec(&path)?;
    let options = storage_options
        .map(parse_storage_options)
        .transpose()?
        .unwrap_or_default();
    let branch = branch.map(str::to_string);
    if let Some(read) = _root {
        read.bind(store_identity(&spec, &options, branch.as_deref()))?;
    }

    let (nodes, contents) = py.detach(move || -> Result<_> {
        runtime::handle().block_on(async {
            let walk_source = match &spec {
                StoreSpec::Local(p) => store::build_local_store(p, branch.as_deref()).await?,
                StoreSpec::S3 { bucket, prefix } => {
                    // Vanilla Zarr v3 only. icechunk-on-S3 used to live
                    // here as an auto-detected URL dispatch; Phase 7
                    // dropped it — users construct the icechunk Session
                    // themselves and pass the session bytes instead.
                    store::WalkSource::Vanilla(store::build_vanilla_s3(bucket, prefix, &options)?)
                }
            };
            let contents = walk_source.contents();
            let nodes = walk::walk_recursive(
                walk_source,
                &group_path,
                max_concurrency_val,
                recursive_val,
                consolidated_val,
                &root,
                glob_predicate.as_ref(),
                eager_coords_val,
                &drop_variables,
            )
            .await
            .map_err(|err| match &spec {
                StoreSpec::S3 { bucket, prefix } => {
                    store::name_s3_not_found(err, bucket, prefix, &group_path)
                }
                StoreSpec::Local(_) => err,
            })?;
            Ok((nodes, contents))
        })
    })?;

    // Vanilla `s3://` / local stores are not picklable yet (no icechunk Session
    // to mirror) — hand the handles no reopen spec, so they refuse to pickle.
    nodes_to_pydict(py, &nodes, None, &contents)
}

/// What one `open_datatree` call of the Python entrypoint has read of the
/// store's root group, shared by the call's walks (see `_root` of
/// [`open_datatree`]). Private: made and passed by `rustytree.backend`.
///
/// It is bound to the store of the first walk handed it (`store`, see
/// [`store_identity`]); a walk of another store is refused with
/// `ValueError`, so that no walk takes its nodes from another store's
/// root. It cannot be pickled (`TypeError`): it belongs to one call, never
/// to a task graph.
#[pyclass(module = "rustytree._rustytree", name = "_RootRead", frozen)]
#[derive(Default)]
struct RootRead {
    cell: Arc<walk::RootCell>,
    store: OnceLock<u64>,
}

#[pymethods]
impl RootRead {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[expect(
        clippy::unused_self,
        reason = "`__reduce__` is a method; it refuses every instance alike"
    )]
    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "rustytree's _RootRead cannot be pickled: it belongs to one open_datatree call",
        ))
    }
}

impl RootRead {
    /// Bind to the store `identity` on first use; refuse another store.
    fn bind(&self, identity: u64) -> PyResult<()> {
        if *self.store.get_or_init(|| identity) == identity {
            Ok(())
        } else {
            Err(PyValueError::new_err(ROOT_READ_MISMATCH))
        }
    }
}

/// [`RootRead::bind`]'s refusal: it names neither store.
const ROOT_READ_MISMATCH: &str = "rustytree: a _RootRead was handed walks of two different \
                                  stores; make one per open_datatree call";

/// The identity of a plain store, for [`RootRead::bind`]: a hash of where it
/// is, its options and its branch. The options can hold credentials, so
/// only the hash is kept, never their text, and no message shows it.
fn store_identity(
    spec: &StoreSpec,
    options: &HashMap<String, String>,
    branch: Option<&str>,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    spec.hash(&mut hasher);
    options.iter().collect::<BTreeMap<_, _>>().hash(&mut hasher);
    branch.hash(&mut hasher);
    hasher.finish()
}

/// Convert a Python dict of `storage_options` into an owned
/// `HashMap<String, String>`.
///
/// Values are passed through Python's `str()` so the user can write
/// `{"anon": True}` or `{"timeout": 30}` instead of having to stringify
/// themselves — matches the fsspec / xarray convention. The downstream
/// per-key parsers (e.g. `apply_s3_option`) recognise `"True"` / `"False"`
/// alongside `"true"` / `"false"` so the round-trip is lossless.
fn parse_storage_options(dict: &Bound<'_, PyDict>) -> PyResult<HashMap<String, String>> {
    let mut out = HashMap::with_capacity(dict.len());
    for (key, value) in dict.iter() {
        let key: String = key.extract()?;
        let value: String = value.str()?.extract()?;
        out.insert(key, value);
    }
    Ok(out)
}

/// Marshal a list of `NodeData` into a Python dict keyed by absolute path.
///
/// `spec` is the reopen recipe for this tree's store (issue #44): its `Arc` is
/// cloned onto every array's `ZarrsArrayHandle` so it can pickle onto a dask
/// worker, all sharing one copy of the (possibly large) session bytes. `None`
/// for store types not yet picklable — those handles refuse to pickle.
/// `contents` is whether the store can change while the handles read it,
/// which decides how long each handle keeps the shard indexes it reads
/// ([`StoreContents`]).
///
/// Called once per `open_datatree`; with `RUSTYTREE_TIMING` set it prints the
/// `marshal` span covering the whole conversion.
fn nodes_to_pydict<'py>(
    py: Python<'py>,
    nodes: &[NodeData],
    spec: Option<&Arc<ReopenSpec>>,
    contents: &StoreContents,
) -> PyResult<Bound<'py, PyDict>> {
    let start = Instant::now();
    let dict = PyDict::new(py);
    for node in nodes {
        dict.set_item(&node.path, node_to_pydict(py, node, spec, contents)?)?;
    }
    runtime::timing("marshal", start);
    Ok(dict)
}

/// Marshal a `NodeData` into a Python dict using xarray-friendly key names.
fn node_to_pydict<'py>(
    py: Python<'py>,
    node: &NodeData,
    spec: Option<&Arc<ReopenSpec>>,
    contents: &StoreContents,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("path", &node.path)?;
    dict.set_item("attrs", attrs_to_pydict(py, &node.attrs)?)?;

    let vars = PyList::empty(py);
    for var in &node.vars {
        vars.append(var_to_pydict(py, var, spec, contents)?)?;
    }
    dict.set_item("vars", vars)?;
    Ok(dict)
}

fn var_to_pydict<'py>(
    py: Python<'py>,
    var: &VarMeta,
    spec: Option<&Arc<ReopenSpec>>,
    contents: &StoreContents,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", var.name())?;
    dict.set_item("dims", &var.dims)?;
    dict.set_item("dtype", &var.dtype)?;
    dict.set_item("shape", &var.shape)?;
    dict.set_item("attrs", attrs_to_pydict(py, &var.attrs)?)?;
    if let Some(sig) = &var.sig {
        dict.set_item("sig", sig)?;
    }
    if let Some(sizes) = &var.chunk_sizes {
        dict.set_item("chunk_sizes", sizes)?;
    }
    let handle = ZarrsArrayHandle::new(
        var.array.clone(),
        var.path.clone(),
        runtime::handle().handle().clone(),
        spec.map(Arc::clone),
        contents.clone(),
    );
    dict.set_item("handle", Py::new(py, handle)?)?;
    if let Some(eager) = &var.eager {
        let arr = eager_to_pyarray(py, eager, &var.shape)?;
        dict.set_item("data", arr)?;
    }
    Ok(dict)
}

/// Marshal an `EagerElements` into a Python numpy ndarray reshaped to
/// the variable's full shape. Called from `var_to_pydict` when the
/// walk's Phase C pre-fetched the array's contents.
fn eager_to_pyarray<'py>(
    py: Python<'py>,
    eager: &EagerElements,
    shape: &[u64],
) -> PyResult<Bound<'py, PyAny>> {
    // 1-D `PyArray1::from_slice` materialises the data; numpy's
    // `reshape` then gives us the natural N-D view that xarray expects
    // when constructing a `Variable` with this as `data`.
    let flat: Bound<'py, PyAny> = match eager {
        EagerElements::Bool(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::I8(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::I16(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::I32(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::I64(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::U8(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::U16(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::U32(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::U64(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::F32(v) => PyArray1::from_slice(py, v).into_any(),
        EagerElements::F64(v) => PyArray1::from_slice(py, v).into_any(),
        // `object` array of `PyString`s — reshape below is what gives it
        // the N-D shape; `backend.py` casts to the declared read dtype
        // (`StringDType`) the same way it already does for lazy string reads.
        EagerElements::Str(v) => strings_to_pyobject_array(py, v)?,
    };
    let shape_tuple = PyTuple::new(py, shape)?;
    flat.call_method1("reshape", (shape_tuple,))
}

fn attrs_to_pydict<'py>(
    py: Python<'py>,
    attrs: &BTreeMap<String, JsonValue>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (k, v) in attrs {
        dict.set_item(k, json_to_py(py, v)?)?;
    }
    Ok(dict)
}

/// Convert a `serde_json::Value` to a Python object. Numbers that don't fit
/// `i64` fall back to `f64`; arbitrary-precision integers aren't preserved
/// (none of Zarr v3's metadata uses them today).
fn json_to_py<'py>(py: Python<'py>, value: &JsonValue) -> PyResult<Bound<'py, PyAny>> {
    match value {
        JsonValue::Null => Ok(py.None().into_bound(py)),
        JsonValue::Bool(b) => b.into_bound_py_any(py),
        JsonValue::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_bound_py_any(py)
            } else if let Some(u) = n.as_u64() {
                u.into_bound_py_any(py)
            } else if let Some(f) = n.as_f64() {
                f.into_bound_py_any(py)
            } else {
                Err(PyValueError::new_err(format!(
                    "unrepresentable JSON number: {n}"
                )))
            }
        }
        JsonValue::String(s) => s.into_bound_py_any(py),
        JsonValue::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        JsonValue::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

/// Drop every live icechunk session held by the process-wide session cache.
///
/// Opens of `bytes` sources reuse a cached session for equal session bytes (up
/// to 8, least recently used evicted first). Call this to release them; the
/// next open of the same bytes then builds a fresh session. Arrays already
/// opened keep their own reference to the session alive.
#[pyfunction]
fn clear_session_cache() {
    icechunk_store::clear_session_cache();
}

#[pymodule(name = "_rustytree")]
fn rustytree(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Opt-in request logging (`RUSTYTREE_LOG` / `ICECHUNK_LOG`); does nothing
    // when neither is set and never fails the import.
    logging::init_from_env();
    m.add_function(wrap_pyfunction!(open_datatree, m)?)?;
    m.add_function(wrap_pyfunction!(clear_session_cache, m)?)?;
    // Pickle reconstructor for `ZarrsArrayHandle.__reduce__` (issue #44). Public
    // so `pickle` can import it by name on a dask worker.
    m.add_function(wrap_pyfunction!(array::reopen_array_handle, m)?)?;
    m.add_class::<ZarrsArrayHandle>()?;
    m.add_class::<RootRead>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use super::{ROOT_READ_MISMATCH, RootRead, StoreSpec, store_identity};

    /// A `_RootRead` is bound to the store of its first walk and refuses
    /// another (#199), with an error that shows neither store nor option:
    /// the options can hold credentials.
    #[test]
    fn a_root_read_refuses_a_second_store() {
        let s3 = |prefix: &str| StoreSpec::S3 {
            bucket: "bucket".to_string(),
            prefix: prefix.to_string(),
        };
        let secret = HashMap::from([("secret_access_key".to_string(), "hunter2".to_string())]);
        let other = HashMap::from([("secret_access_key".to_string(), "other".to_string())]);
        let none = HashMap::new();
        let first = store_identity(&s3("a"), &secret, None);
        assert_eq!(first, store_identity(&s3("a"), &secret, None));
        for different in [
            store_identity(&s3("b"), &secret, None),
            store_identity(&s3("a"), &other, None),
            store_identity(&s3("a"), &none, None),
            store_identity(&s3("a"), &secret, Some("main")),
            store_identity(&StoreSpec::Local(PathBuf::from("a")), &secret, None),
        ] {
            assert_ne!(first, different);
        }
        let read = RootRead::default();
        read.bind(first).expect("first store");
        read.bind(first).expect("the same store");
        assert!(read.bind(store_identity(&s3("b"), &secret, None)).is_err());
        read.bind(first).expect("still the first store");
        for shown in ["hunter2", "bucket", &first.to_string()] {
            assert!(!ROOT_READ_MISMATCH.contains(shown));
        }
    }
}
