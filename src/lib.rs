//! rustytree — Rust-backed xarray `DataTree` backend.
//!
//! `xr.open_datatree(engine="rustytree")` resolves through this module's
//! `open_datatree` `PyO3` function. Supported inputs today: icechunk session
//! bytes, local-filesystem paths (icechunk + vanilla Zarr v3, told apart by
//! the directory's layout) and `s3://` URLs (vanilla Zarr v3, or an icechunk
//! repository when a `branch`, `tag` or `snapshot_id` is given). The walk is
//! recursive and parallel; each variable carries a `ZarrsArrayHandle`
//! that defers chunk reads until xarray asks for them.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use numpy::PyArray1;
use pyo3::Bound;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use serde_json::Value as JsonValue;

mod array;
mod chunk_tasks;
mod dtype_dispatch;
mod error;
mod fixed_scale_offset;
mod glob;
mod icechunk_store;
mod logging;
mod node;
mod node_location;
mod positions;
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
mod transpose;
mod url;
mod walk;

use std::sync::Arc;
use std::time::Instant;

use crate::array::{ZarrsArrayHandle, strings_to_pyobject_array};
use crate::error::Result;
use crate::node::{EagerElements, NodeData, VarMeta};
use crate::store::{Pickling, StoreContents};
use crate::url::StoreSpec;

/// The version of the icechunk crate linked into this extension, which
/// decides the session bytes it can read. Python sees it as
/// `_rustytree.ICECHUNK_VERSION`.
///
/// The constant is the package version of `icechunk-format`, the only crate of
/// the family that exports one. icechunk releases both with the same version,
/// but Cargo could resolve a newer `icechunk-format`: a test compares this
/// with the `icechunk` entry of `Cargo.lock`.
pub(crate) const ICECHUNK_VERSION: &str = icechunk::format::format_constants::ICECHUNK_LIB_VERSION;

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
///     `<root>/repo` + `<root>/snapshots/` heuristic), OR an `s3://` URL
///     pointing at an icechunk repository, which is never detected: the
///     URL is one when `branch`, `tag` or `snapshot_id` is given (#289).
///
/// `branch`, `tag` and `snapshot_id` (at most one) select the version of
/// an icechunk repository given as a `str`: the tip of a branch, a tag or
/// a snapshot. On an `s3://` URL any of them makes the URL an icechunk
/// repository, opened here with one client (`Repository::open` and
/// `readonly_session`); without one the URL is a vanilla store. On a
/// local path they select the version of a detected repository (default:
/// the tip of `main`); on a plain local directory a branch is silently
/// ignored and the other two are refused. Refused for `bytes` inputs,
/// `tag` and `snapshot_id` (the session already is one version); a
/// `branch` is silently ignored there.
///
/// `storage_options` accepts the fsspec/xarray-style keys for `s3://`
/// inputs (`region`, `endpoint`, `access_key_id`,
/// `secret_access_key`, `session_token`, `allow_http`,
/// `skip_signature` / alias `anon`). Unknown keys are rejected.
/// Ignored for `bytes` inputs (icechunk owns its own credentials via
/// the user's session). For an icechunk `s3://` URL, array handles can
/// be pickled when the credentials are anonymous or come from the
/// environment, and refuse when static keys are given here
/// (`store::Pickling`).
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
/// `_ancestors` (private, default `false`) also returns each ancestor of
/// `group` (from its parent up to the root), each as a `recursive=false`
/// walk of it alone returns it: its own arrays, no child group. The Python
/// entrypoint sets it for an `open_datatree(group=...)` that merges its
/// ancestors' variables (`include_ancestor_coords`), so that one walk reads
/// each node's metadata once, the store's root `zarr.json` included (#200):
/// the group's nodes come first, then each ancestor's, closest first. On an
/// icechunk input an ancestor is left out, with every ancestor above it,
/// when the group or a closer ancestor is not found.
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
#[pyo3(signature = (source, *, group = None, branch = None, tag = None, snapshot_id = None, storage_options = None, max_concurrency = None, recursive = None, consolidated = None, glob = None, eager_coords = None, drop_variables = None, _ancestors = None))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 kwargs surface; bundling would change the user-facing signature."
)]
#[expect(
    clippy::used_underscore_binding,
    reason = "`_ancestors` is the private keyword's Python name, which PyO3 takes from the binding"
)]
fn open_datatree<'py>(
    py: Python<'py>,
    source: &Bound<'_, PyAny>,
    group: Option<&str>,
    branch: Option<&str>,
    tag: Option<&str>,
    snapshot_id: Option<&str>,
    storage_options: Option<&Bound<'_, PyDict>>,
    max_concurrency: Option<usize>,
    recursive: Option<bool>,
    consolidated: Option<bool>,
    glob: Option<&str>,
    eager_coords: Option<bool>,
    drop_variables: Option<Vec<String>>,
    _ancestors: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let group_path = group.unwrap_or("/").to_string();
    let max_concurrency_val = max_concurrency;
    let recursive_val = recursive.unwrap_or(true);
    let consolidated_val = consolidated.unwrap_or(true);
    let eager_coords_val = eager_coords.unwrap_or(true);
    let drop_variables: BTreeSet<String> = drop_variables.unwrap_or_default().into_iter().collect();
    let glob_predicate = glob.map(crate::glob::GlobPredicate::parse);
    let ancestors = _ancestors.unwrap_or(false);
    let version = icechunk_store::requested_version(branch, tag, snapshot_id)?;

    // Branch on input type: `bytes` = icechunk session handoff;
    // `str`/`Path` = local path or `s3://` URL (vanilla, or icechunk when a
    // version is given).
    if let Ok(bytes) = source.cast::<PyBytes>() {
        if tag.is_some() || snapshot_id.is_some() {
            return Err(PyValueError::new_err(
                "`tag` and `snapshot_id` cannot be given with an icechunk session: the session \
                 already reads one version of its repository",
            ));
        }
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
                    ancestors,
                    glob_predicate.as_ref(),
                    eager_coords_val,
                    &drop_variables,
                )
                .await?;
                Ok((nodes, contents))
            })
        })?;
        return nodes_to_pydict(py, &nodes, &Pickling::Reopen(spec), &contents);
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

    let (nodes, contents, pickling) = py.detach(move || -> Result<_> {
        runtime::handle().block_on(async {
            // The source, and what its handles carry to be pickled with:
            // nothing for a local or vanilla `s3://` store (no icechunk
            // session to mirror), so those refuse to pickle.
            let (walk_source, pickling) = match (&spec, &version) {
                (StoreSpec::Local(p), version) => (
                    store::build_local_store(p, version.as_ref()).await?,
                    Pickling::Unsupported,
                ),
                // An icechunk repository, because a version of one is asked
                // for (#289). Nothing is detected.
                (StoreSpec::S3 { bucket, prefix }, Some(version)) => {
                    let session_start = Instant::now();
                    let opened =
                        store::build_icechunk_s3(bucket, prefix, version, &options).await?;
                    runtime::timing("session build", session_start);
                    opened
                }
                (StoreSpec::S3 { bucket, prefix }, None) => (
                    store::WalkSource::Vanilla(store::build_vanilla_s3(bucket, prefix, &options)?),
                    Pickling::Unsupported,
                ),
            };
            let contents = walk_source.contents();
            let nodes = walk::walk_recursive(
                walk_source,
                &group_path,
                max_concurrency_val,
                recursive_val,
                consolidated_val,
                ancestors,
                glob_predicate.as_ref(),
                eager_coords_val,
                &drop_variables,
            )
            .await
            .map_err(|err| match (&spec, &version) {
                // A vanilla store: name the missing object.
                (StoreSpec::S3 { bucket, prefix }, None) => {
                    let group = walk::failed_walk(&err, &group_path, ancestors);
                    store::name_s3_not_found(err, bucket, prefix, &group)
                }
                _ => err,
            })?;
            Ok((nodes, contents, pickling))
        })
    })?;

    nodes_to_pydict(py, &nodes, &pickling, &contents)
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
/// `pickling` holds the reopen recipe for this tree's store (issue #44): its
/// `Arc` is cloned onto every array's `ZarrsArrayHandle` so it can pickle onto
/// a dask worker, all sharing one copy of the (possibly large) session bytes.
/// It holds none for store types not yet picklable, and for an icechunk URL
/// open with static keys (#289) — those handles refuse to pickle, and in the
/// second case each node's dict says why under `"pickle_refusal"`, for the
/// Python arrays to raise.
/// `contents` is whether the store can change while the handles read it,
/// which decides how long each handle keeps the shard indexes it reads
/// ([`StoreContents`]).
///
/// Called once per `open_datatree`; with `RUSTYTREE_TIMING` set it prints the
/// `marshal` span covering the whole conversion.
fn nodes_to_pydict<'py>(
    py: Python<'py>,
    nodes: &[NodeData],
    pickling: &Pickling,
    contents: &StoreContents,
) -> PyResult<Bound<'py, PyDict>> {
    let start = Instant::now();
    let dict = PyDict::new(py);
    for node in nodes {
        dict.set_item(&node.path, node_to_pydict(py, node, pickling, contents)?)?;
    }
    runtime::timing("marshal", start);
    Ok(dict)
}

/// Marshal a `NodeData` into a Python dict using xarray-friendly key names.
fn node_to_pydict<'py>(
    py: Python<'py>,
    node: &NodeData,
    pickling: &Pickling,
    contents: &StoreContents,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("path", &node.path)?;
    dict.set_item("attrs", attrs_to_pydict(py, &node.attrs)?)?;
    if let Some(refusal) = pickling.refusal() {
        dict.set_item("pickle_refusal", refusal)?;
    }

    let vars = PyList::empty(py);
    for var in &node.vars {
        vars.append(var_to_pydict(py, var, pickling, contents)?)?;
    }
    dict.set_item("vars", vars)?;
    Ok(dict)
}

fn var_to_pydict<'py>(
    py: Python<'py>,
    var: &VarMeta,
    pickling: &Pickling,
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
        pickling.spec().map(Arc::clone),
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

/// The rustytree and icechunk versions in use here, as the error for an
/// unreadable session gives them, for the messages Python writes.
#[pyfunction(name = "_versions_here")]
fn versions_here(py: Python<'_>) -> String {
    error::versions_here(py)
}

#[pymodule(name = "_rustytree")]
fn rustytree(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Opt-in request logging (`RUSTYTREE_LOG` / `ICECHUNK_LOG`); does nothing
    // when neither is set and never fails the import.
    logging::init_from_env();
    fixed_scale_offset::register();
    transpose::register();
    m.add("ICECHUNK_VERSION", ICECHUNK_VERSION)?;
    m.add_function(wrap_pyfunction!(open_datatree, m)?)?;
    m.add_function(wrap_pyfunction!(clear_session_cache, m)?)?;
    m.add_function(wrap_pyfunction!(versions_here, m)?)?;
    // Pickle reconstructor for `ZarrsArrayHandle.__reduce__` (issue #44). Public
    // so `pickle` can import it by name on a dask worker.
    m.add_function(wrap_pyfunction!(array::reopen_array_handle, m)?)?;
    m.add_class::<ZarrsArrayHandle>()?;
    Ok(())
}
