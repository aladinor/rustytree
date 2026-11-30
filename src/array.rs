//! `ZarrsArrayHandle`: `PyO3` wrapper around an opened `zarrs::Array` that
//! defers chunk reads until Python asks for them.
//!
//! The walk eagerly opens every array (one `Array::async_open` per array,
//! which reads `<path>/zarr.json` from the store). That gives us shape,
//! dtype, dims, and attributes without having to fetch any chunks. The
//! resulting `Array` is then handed out wrapped in a `ZarrsArrayHandle`
//! so xarray can call back through `read_subset` whenever it needs data.
//!
//! `read_subset` runs `runtime.block_on(read_selection::<T>(&array, &ranges))`
//! with the GIL released (`Python::detach`) so concurrent loads from a
//! Python thread pool overlap on the network rather than serialising
//! through the GIL.

use std::borrow::Cow;
use std::sync::Arc;

use numpy::PyArray1;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString, PyTuple};
use tokio::runtime::Handle;
use zarrs::array::{Array, ArrayError, ArraySubset, DataType, FromArrayBytes, data_type};
use zarrs::plugin::ExtensionName;
use zarrs_storage::AsyncReadableListableStorageTraits;

use crate::dtype_dispatch::for_each_supported_dtype;
use crate::store::ReopenSpec;

/// A handle to an already-opened `zarrs::Array` that can read array
/// subsets back to `NumPy`.
///
/// Constructed by the walk; consumed by `RustyBackendArray` on the
/// Python side. The `Array` is shared via `Arc` so multiple handles can
/// alias the same underlying array without re-opening it.
#[pyclass(module = "rustytree._rustytree", name = "ZarrsArrayHandle")]
pub(crate) struct ZarrsArrayHandle {
    array: Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    runtime: Handle,
    /// How to reopen this array's store on a fresh process, so the handle can
    /// survive a pickle round-trip onto a `dask.distributed` worker (issue #44).
    /// `None` for store types not yet picklable (vanilla `s3://` / local) —
    /// `__reduce__` then raises a clear error rather than a panic. `Arc` so all
    /// handles in one tree share one copy of the (potentially large) spec. The
    /// array's own path (`array.path()`) supplies the other half of the pickle
    /// state, so we don't store it separately.
    spec: Option<Arc<ReopenSpec>>,
}

impl ZarrsArrayHandle {
    pub(crate) fn new(
        array: Arc<Array<dyn AsyncReadableListableStorageTraits>>,
        runtime: Handle,
        spec: Option<Arc<ReopenSpec>>,
    ) -> Self {
        Self {
            array,
            runtime,
            spec,
        }
    }

    /// Read a string-like dtype (`string` / `fixed_length_utf32`) as a 1-D numpy
    /// `object` array of `str`, or `Ok(None)` when the dtype isn't string-like
    /// (the numeric macro handles those). Both flavours reduce to a
    /// `Vec<String>` from zarrs; the Python adapter casts the `object` array to
    /// the declared `StringDType` / `<U…` dtype. Split out of `read_subset` so
    /// that method stays within the line budget.
    fn read_string_subset<'py>(
        &self,
        py: Python<'py>,
        ranges: &[(u64, u64)],
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let dtype = self.array.data_type();
        let is_string = dtype.is::<data_type::StringDataType>();
        let is_utf32 = dtype.is::<data_type::FixedLengthUTF32DataType>();
        if !is_string && !is_utf32 {
            return Ok(None);
        }
        let array = self.array.clone();
        let runtime = self.runtime.clone();
        let strings = py.detach(|| -> PyResult<Vec<String>> {
            if is_string {
                runtime
                    .block_on(read_selection::<String>(&array, ranges))
                    .map_err(|err| read_failed(&err))
            } else {
                // zarrs decodes `fixed_length_utf32` into one `Vec<char>`
                // per element (trailing U+0000 padding trimmed). Known
                // limitation: Rust `char` can't hold lone surrogate code
                // points (U+D800–U+DFFF), so zarrs drops them — unlike numpy
                // `<U`, which keeps the raw bytes. That diverges from
                // `engine="zarr"` only for malformed Unicode; valid content
                // round-trips exactly (see `test_utf32_lone_surrogate_dropped`).
                let rows: Vec<Vec<char>> = runtime
                    .block_on(read_selection::<Vec<char>>(&array, ranges))
                    .map_err(|err| read_failed(&err))?;
                Ok(rows
                    .into_iter()
                    .map(|chars| chars.into_iter().collect())
                    .collect())
            }
        })?;
        Ok(Some(strings_to_pyobject_array(py, &strings)?))
    }
}

/// The `PyErr` for a failed chunk read in `read_subset`.
fn read_failed(err: &ArrayError) -> PyErr {
    PyValueError::new_err(format!("zarrs read failed: {err}"))
}

/// Read the hyperrectangle `ranges` of `array` as a flat row-major `Vec`.
///
/// `ranges` must already be validated: one `(start, stop)` per dimension with
/// `start <= stop <= shape[i]`. An empty selection (`start == stop` on any
/// axis, e.g. `isel(time=slice(1, 1))`) returns no elements without touching
/// the store; a 0-D array (no ranges) reads its one element.
///
/// The read is made by chunk index: `async_retrieve_chunks` over exactly the
/// chunks the selection touches, then [`slice_nd`] cuts the selection out of
/// the decoded block. zarrs answers a read of whole chunks through its
/// `async_retrieve_chunk_*` paths, which fall back to the array's
/// `fill_value` when a chunk was never written. Any read of only part of a
/// chunk goes through `AsyncStoragePartialDecoder` instead, which has no such
/// fallback: on icechunk, whose partial reads report a missing chunk as
/// `ChunkNotFound`, it raises where `engine="zarr"` returns the fill value
/// (issue #66). An earlier version expanded the request to chunk boundaries
/// but clamped them to the array shape, so the last chunk of a dimension that
/// is not a multiple of its chunk length was still read in part. The block
/// zarrs returns here is the chunks' full extent, past the array edge where
/// the last chunk is ragged; [`slice_nd`] (or a truncation, see below) drops
/// that padding.
///
/// This reads the same chunks the selection touches, no more, and reads each
/// whole, which over-fetches when a selection is much smaller than a chunk
/// (as the clamped read already did away from the array edge). A compressed
/// chunk is fetched whole either way; for an uncompressed or sharded chunk
/// at a ragged edge it fetches the whole stored chunk where a partial read
/// fetched only the in-bounds part. A read that reaches the end of a ragged
/// axis other than the first is now sliced out of the padded block by
/// [`slice_nd`], a copy the clamped read did not need.
pub(crate) async fn read_selection<E>(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    ranges: &[(u64, u64)],
) -> Result<Vec<E>, ArrayError>
where
    E: Clone,
    Vec<E>: FromArrayBytes,
{
    let request_ranges: Vec<std::ops::Range<u64>> = ranges.iter().map(|&(s, e)| s..e).collect();
    let request = ArraySubset::new_with_ranges(&request_ranges);
    if request.is_empty() {
        return Ok(Vec::new());
    }
    let chunks = array
        .chunks_in_array_subset(&request)?
        .ok_or_else(|| ArrayError::InvalidArraySubset(request.clone(), array.shape().to_vec()))?;
    let window = array.chunks_subset(&chunks)?;
    let offsets: Vec<u64> = request
        .start()
        .iter()
        .zip(window.start())
        .map(|(r, w)| r - w)
        .collect();
    let mut elements: Vec<E> = array.async_retrieve_chunks(&chunks).await?;
    // When the block extends past the selection only at the end of the first
    // axis, the selection is the block's leading run: truncate it instead of
    // copying it out element by element. This is the common read to the end of
    // an array ragged only along its first axis (a whole-array read included),
    // which the clamped read used to return without a copy.
    if offsets.iter().all(|&o| o == 0) && request.shape().get(1..) == window.shape().get(1..) {
        elements.truncate(request.num_elements_usize());
        elements.shrink_to_fit();
        return Ok(elements);
    }
    Ok(slice_nd(
        elements,
        window.shape(),
        &offsets,
        request.shape(),
    ))
}

#[pymethods]
impl ZarrsArrayHandle {
    /// The array's shape as a tuple of `int`.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.array.shape())
    }

    /// The array's chunk shape as a tuple of `int` (one per dimension).
    /// Used by the Python entrypoint to populate
    /// `Variable.encoding["chunks"]` and `["preferred_chunks"]`, which
    /// xarray reads when the user passes `chunks={}` to
    /// `xr.open_datatree` so dask gets the on-disk chunk shape rather
    /// than a single big chunk per array.
    #[getter]
    fn chunks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let chunk_shape = self
            .array
            .chunk_shape(&vec![0; self.array.dimensionality()])
            .map_err(|err| {
                PyValueError::new_err(format!("zarrs: chunk_shape lookup failed: {err}"))
            })?;
        let dims: Vec<u64> = chunk_shape.iter().map(|n| n.get()).collect();
        PyTuple::new(py, dims)
    }

    /// The array's dtype as a `NumPy` dtype string (e.g. `"float64"`,
    /// `"int8"`). Naming is broader than reading: a dtype can be named
    /// here and still be refused by `read_subset` until it is added to
    /// `for_each_supported_dtype!`. Dtypes we can neither read nor name
    /// safely yield a string `numpy.dtype()` rejects — see
    /// [`zarrs_dtype_to_numpy_str`] for why that is deliberate.
    #[getter]
    fn dtype(&self) -> String {
        zarrs_dtype_to_numpy_str(self.array.data_type())
    }

    /// The `NumPy` dtype the read materialises, which `RustyBackendArray` casts
    /// the returned buffer to. Differs from [`Self::dtype`] only for vlen
    /// `string` (declared `object`, read as numpy-2 `StringDType`), mirroring
    /// `engine="zarr"`. See [`zarrs_dtype_read_numpy_str`].
    #[getter]
    fn read_dtype(&self) -> String {
        zarrs_dtype_read_numpy_str(self.array.data_type())
    }

    /// Pickle support (issue #44): make the handle survive a `dask.distributed`
    /// task-graph serialization by reducing it to `(reconstructor, (state,))`,
    /// where `state` is the msgpack of `(reopen_spec, array_path)`. The worker
    /// calls [`reopen_array_handle`] (`_reopen_array_handle` in Python) to rebuild the
    /// store and re-open the array.
    ///
    /// Only handles that carry a reopen spec (icechunk-session stores) are
    /// picklable; others raise a clear error rather than the opaque default
    /// `cannot pickle 'ZarrsArrayHandle'`. No credential handling lives here —
    /// the spec is icechunk's own serialized session (see [`ReopenSpec`]).
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let Some(spec) = &self.spec else {
            return Err(PyValueError::new_err(
                "rustytree: this array is not picklable — pickling (e.g. for \
                 dask.distributed) is currently supported only for stores opened via an \
                 icechunk Session, not vanilla s3:// / local Zarr stores. Either open the \
                 store through an icechunk Session, or compute with the threaded scheduler \
                 (`dask.config.set(scheduler=\"threads\")`).",
            ));
        };
        let state =
            rmp_serde::to_vec(&(spec.as_ref(), self.array.path().as_str())).map_err(|err| {
                PyValueError::new_err(format!(
                    "rustytree: failed to serialise array handle: {err}"
                ))
            })?;
        let reconstructor = py
            .import("rustytree._rustytree")?
            .getattr("_reopen_array_handle")?;
        Ok((reconstructor, (PyBytes::new(py, &state),)))
    }

    /// Read a hyperrectangular slab of the array.
    ///
    /// `ranges` is a list of already-normalised half-open `(start, stop)`
    /// tuples, one per dimension, satisfying
    /// `0 <= start <= stop <= shape[i]`. Translating Python slice
    /// semantics — reversed, negative or out-of-range endpoints — is the
    /// caller's job; `RustyBackendArray._raw_indexing_method` is where
    /// that happens. A reversed range is rejected here rather than
    /// silently read as empty, so a malformed range from any other caller
    /// still surfaces.
    ///
    /// Returns a 1-D `NumPy` array of length `prod(stop_i - start_i)`;
    /// the Python adapter (`RustyBackendArray`) reshapes to the
    /// requested shape.
    ///
    /// Releases the GIL while the chunk read is in flight so concurrent
    /// loads from a `concurrent.futures` thread pool actually overlap on
    /// the network instead of serialising through Python.
    // PyO3's argument extraction needs an owned `Vec`; clippy then complains
    // it isn't consumed (we only iterate). The Vec is what Python hands over,
    // so the by-value signature is forced by the FFI boundary — `expect` so
    // we'd notice if PyO3 ever grew slice support and the silencer became
    // unnecessary.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "PyO3 argument extraction requires owned types; cannot take &[(u64, u64)]"
    )]
    fn read_subset<'py>(
        &self,
        py: Python<'py>,
        ranges: Vec<(u64, u64)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if ranges.len() != self.array.dimensionality() {
            return Err(PyIndexError::new_err(format!(
                "expected {} ranges, got {}",
                self.array.dimensionality(),
                ranges.len()
            )));
        }
        let shape = self.array.shape();
        for (i, (start, stop)) in ranges.iter().enumerate() {
            if start > stop {
                return Err(PyValueError::new_err(format!(
                    "range[{i}]: start {start} > stop {stop}"
                )));
            }
            if *stop > shape[i] {
                return Err(PyIndexError::new_err(format!(
                    "range[{i}] stop {stop} exceeds dim size {}",
                    shape[i]
                )));
            }
        }

        // String-like dtypes (`string`, `fixed_length_utf32`) are handled ahead
        // of the numeric `for_each_supported_dtype!` macro (which is shared with
        // the eager-fetch path and stays numeric-only).
        if let Some(result) = self.read_string_subset(py, &ranges)? {
            return Ok(result);
        }

        let array = self.array.clone();
        let runtime = self.runtime.clone();

        // Dispatch on dtype via the shared macro: each branch decodes
        // into the matching primitive type and hands a 1-D `NumPy`
        // array back to Python. The Python adapter reshapes; doing it
        // here would force every dtype to materialise an ndarray crate
        // type, which costs an extra dependency for no benefit.
        for_each_supported_dtype!(self.array.data_type(), T => {
            // An empty selection reads nothing (`read_selection` returns
            // before the store) but still flows through this one dispatch,
            // so the returned array carries the same dtype a non-empty read
            // would, from a single code path.
            let elements: Vec<T> = py.detach(|| -> PyResult<Vec<T>> {
                runtime
                    .block_on(read_selection::<T>(&array, &ranges))
                    .map_err(|err| read_failed(&err))
            })?;
            PyArray1::from_vec(py, elements).into_bound_py_any(py)
        }, other => {
            // The store's own spelling — see `zarrs_dtype_zarr_name`.
            let name = zarrs_dtype_zarr_name(other);
            Err(PyNotImplementedError::new_err(format!(
                "rustytree: dtype {name} is not yet supported by ZarrsArrayHandle.read_subset; \
                 supported today: bool, int{{8,16,32,64}}, uint{{8,16,32,64}}, float{{32,64}}"
            )))
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "ZarrsArrayHandle(shape={:?}, dtype={})",
            self.array.shape(),
            zarrs_dtype_to_numpy_str(self.array.data_type())
        )
    }
}

/// Slice an N-dimensional row-major buffer down to a hyperrectangle.
///
/// `elements` is a flat row-major buffer of shape `aligned_shape`; we
/// extract a contiguous-in-the-trailing-axes sub-rectangle starting at
/// `offsets` with shape `out_shape`. Used by `read_subset` to slice a
/// chunk-aligned read down to the actually-requested ranges.
// `T: Clone` (not `Copy`) so the same slicer serves the numeric arms and the
// `String` buffers produced by the string-like arms. Zero-cost for numeric `T`:
// the identity fast-path still moves `elements`, and cloning a `Copy` value is
// a bit copy.
fn slice_nd<T: Clone>(
    elements: Vec<T>,
    aligned_shape: &[u64],
    offsets: &[u64],
    out_shape: &[u64],
) -> Vec<T> {
    debug_assert_eq!(aligned_shape.len(), offsets.len());
    debug_assert_eq!(aligned_shape.len(), out_shape.len());
    // Fast path: the aligned read already matches the request (common
    // when the request is itself chunk-aligned, e.g. full-array reads).
    let identity = aligned_shape == out_shape && offsets.iter().all(|o| *o == 0);
    if identity {
        return elements;
    }
    // Use usize internally — we're indexing into a `Vec<T>` so values
    // fit usize by construction (zarrs allocated this Vec, so it cannot
    // be larger than the address space).
    let aligned_shape: Vec<usize> = aligned_shape
        .iter()
        .map(|n| usize::try_from(*n).expect("aligned_shape fits usize"))
        .collect();
    let offsets: Vec<usize> = offsets
        .iter()
        .map(|n| usize::try_from(*n).expect("offset fits usize"))
        .collect();
    let out_shape: Vec<usize> = out_shape
        .iter()
        .map(|n| usize::try_from(*n).expect("out_shape fits usize"))
        .collect();
    let total_out: usize = out_shape.iter().product();
    let mut out: Vec<T> = Vec::with_capacity(total_out);
    // Row-major strides for the aligned (source) buffer.
    let n = aligned_shape.len();
    let mut src_strides = vec![1_usize; n];
    for i in (0..n.saturating_sub(1)).rev() {
        src_strides[i] = src_strides[i + 1] * aligned_shape[i + 1];
    }
    // Walk the output in row-major order, computing the source index for
    // each destination element. Count-driven rather than exiting on a
    // carry rollover, so an empty request is zero iterations and the loop
    // is total by construction — that was #65.
    let mut idx = vec![0_usize; n];
    for _ in 0..total_out {
        let mut src = 0_usize;
        for i in 0..n {
            src += (offsets[i] + idx[i]) * src_strides[i];
        }
        out.push(elements[src].clone());
        // Increment the multidim index, last axis first, carrying into
        // the next axis up when one wraps.
        for axis in (0..n).rev() {
            idx[axis] += 1;
            if idx[axis] < out_shape[axis] {
                break;
            }
            idx[axis] = 0;
        }
    }
    out
}

/// Build a flat 1-D numpy `object` array of `PyString`s from a string slice.
/// Shared tail of [`ZarrsArrayHandle::read_string_subset`] (the lazy read
/// path) and Phase C's eager-fetch path (`lib.rs::eager_to_pyarray`).
pub(crate) fn strings_to_pyobject_array<'py>(
    py: Python<'py>,
    strings: &[String],
) -> PyResult<Bound<'py, PyAny>> {
    // `from_slice` (not `from_vec`): for object dtype it clones each ref into a
    // numpy-owned buffer, so numpy and the local `objs` Vec own their
    // references independently — no double-decref hazard if the array is later
    // mutated. One incref/element, negligible at coord/scalar sizes.
    let objs: Vec<Py<PyAny>> = strings
        .iter()
        .map(|s| PyString::new(py, s).into_any().unbind())
        .collect();
    PyArray1::from_slice(py, &objs).into_bound_py_any(py)
}

/// Reconstruct a `ZarrsArrayHandle` from its pickled state (see
/// [`ZarrsArrayHandle::__reduce__`]). Called on a `dask.distributed` worker to
/// revive a handle: rebuild the store from the reopen spec through
/// `build_store_from_spec`, which reuses a cached live session for equal
/// session bytes and runs icechunk's `Session::from_bytes` on a miss or when
/// the cache is bypassed, and re-open the single array by path. This mirrors
/// the initial open — reusing icechunk's own serde, with no rustytree-side
/// credential handling.
#[pyfunction(name = "_reopen_array_handle")]
pub(crate) fn reopen_array_handle(py: Python<'_>, state: &[u8]) -> PyResult<ZarrsArrayHandle> {
    let (spec, path): (ReopenSpec, String) = rmp_serde::from_slice(state).map_err(|err| {
        PyValueError::new_err(format!(
            "rustytree: corrupt ZarrsArrayHandle pickle state: {err}"
        ))
    })?;

    let runtime = crate::runtime::handle();
    // Release the GIL while rebuilding the store + reading `<path>/zarr.json`
    // over the network, matching `read_subset`.
    let array = py.detach(|| -> crate::error::Result<_> {
        runtime.block_on(async {
            let store = crate::store::build_store_from_spec(&spec)?.into_store();
            let array = Array::async_open(store, &path).await.map_err(|err| {
                crate::error::RustytreeError::Other(format!(
                    "rustytree: failed to reopen array {path:?} on worker: {err}"
                ))
            })?;
            Ok(Arc::new(array))
        })
    })?;

    Ok(ZarrsArrayHandle::new(
        array,
        runtime.handle().clone(),
        Some(Arc::new(spec)),
    ))
}

/// Translate `zarrs::array::DataType` to the canonical `NumPy` dtype
/// string.
///
/// The Zarr V3 name *is* the `NumPy` name for every dtype we support
/// (`float64`, `int8`, `complex128`, …), so this is a lookup rather than
/// a table. `maps_every_named_dtype_to_its_numpy_name` pins the sixteen
/// names we actually care about, so an upstream alias rename on any of
/// those fails a test; zarrs registers ~45 dtypes in total and the rest
/// pass through unchecked. rustytree is V3-only, so the V3 spelling is
/// the one the metadata actually used.
///
/// Deliberately does *not* use `Display`: zarrs 0.23 renders both Zarr
/// spellings when they differ, so `float64` comes out as
/// `"float64 / <f8"` — which `numpy.dtype()` rejects.
///
/// Two behaviours worth knowing:
///
/// - `bytes` and variable-length `string` are both declared `object`.
///   `np.dtype("bytes")` is `|S0` (fixed-width, zero itemsize), so passing the
///   V3 name through would mislabel a vlen binary array. `string` is declared
///   `object` *even though the read materialises numpy-2 `StringDType`*
///   ([`zarrs_dtype_read_numpy_str`]): that mirrors `engine="zarr"`, whose
///   variable is `object` while its values are `StringDType`. Declaring
///   `object` up-front is load-bearing — xarray's CF-decode flattens a
///   `StringDType`-declared variable's *values* to `object`, so declaring
///   `object` is the only way to keep the values as `StringDType`.
/// - `fixed_length_utf32` (numpy `<U…`) → `"<U{n}"`, fixed-width unicode with
///   `n` = the element capacity in code points — matching what `engine="zarr"`
///   materialises for that dtype (declared and read alike).
/// - Names we can't read and can't safely rename (`numpy.datetime64`, `r32`, …)
///   pass through and make `np.dtype()` raise `TypeError` at open. That loud
///   failure is intended.
pub(crate) fn zarrs_dtype_to_numpy_str(dtype: &DataType) -> String {
    if dtype.is::<data_type::BytesDataType>() || dtype.is::<data_type::StringDataType>() {
        return "object".to_owned();
    }
    if let Some(utf32) = dtype.downcast_ref::<data_type::FixedLengthUTF32DataType>() {
        return format!("<U{}", utf32.capacity_code_points().get());
    }
    zarrs_dtype_zarr_name(dtype)
}

/// The `NumPy` dtype the *read* materialises — what `RustyBackendArray` casts the
/// returned buffer to. Identical to [`zarrs_dtype_to_numpy_str`] except for
/// variable-length `string`, which reads back as numpy-2 `StringDType` (`"T"`)
/// while being *declared* `object`. This declared/read split is exactly how
/// `engine="zarr"` surfaces vlen strings on numpy≥2 (numpy collapses a 0-D
/// `StringDType` to `<U` by itself, matching zarr's scalar behaviour). This is
/// why the package floor is `numpy>=2.0`: `StringDType` did not exist before.
pub(crate) fn zarrs_dtype_read_numpy_str(dtype: &DataType) -> String {
    if dtype.is::<data_type::StringDataType>() {
        return "T".to_owned();
    }
    zarrs_dtype_to_numpy_str(dtype)
}

/// The dtype's Zarr V3 name — the spelling that appears in the store's
/// own `zarr.json`.
///
/// Use this for *diagnostics*, not for handing a dtype to `NumPy`.
/// [`zarrs_dtype_to_numpy_str`] deliberately renames `bytes` to `object`,
/// which is right for `np.dtype()` but wrong in an error message: a user
/// whose metadata says `"variable_length_bytes"` should not be told that
/// "dtype object is not supported" — that name appears nowhere in their
/// store.
pub(crate) fn zarrs_dtype_zarr_name(dtype: &DataType) -> String {
    dtype
        .name_v3()
        .map_or_else(|| dtype.to_string(), Cow::into_owned)
}

#[cfg(test)]
mod tests {
    use super::{slice_nd, zarrs_dtype_read_numpy_str, zarrs_dtype_to_numpy_str};
    use crate::dtype_dispatch::for_each_supported_dtype;
    use zarrs::array::{DataType, data_type};

    /// Regression tests for #65: the walk used to push an element before
    /// it could test the bounds.
    ///
    /// `read_subset` now skips the read for an empty selection, so these
    /// arrangements are the ones it *would* build absent that skip. They
    /// are kept deliberately: `slice_nd` is a `pub(crate)` helper whose
    /// totality should not depend on one caller's fast path, and the
    /// failure mode was an out-of-bounds panic.
    mod empty_selection {
        use super::slice_nd;

        /// `read_subset([(1, 1)])` on shape 12 / chunks 4.
        #[test]
        fn at_unaligned_offset_yields_no_elements() {
            assert_eq!(
                slice_nd(vec![0.0, 1.0, 2.0, 3.0], &[4], &[1], &[0]),
                Vec::<f64>::new()
            );
        }

        /// `read_subset([(13, 13)])` on shape 13 / chunks 4 — the
        /// arrangement that panicked rather than returning a wrong length.
        #[test]
        fn at_end_of_clamped_ragged_chunk_yields_no_elements() {
            assert_eq!(slice_nd(vec![12.0], &[1], &[1], &[0]), Vec::<f64>::new());
        }

        /// Correct even before the fix, via the identity fast path.
        #[test]
        fn at_chunk_aligned_offset_yields_no_elements() {
            assert_eq!(
                slice_nd(Vec::<f64>::new(), &[0], &[0], &[0]),
                Vec::<f64>::new()
            );
        }

        #[test]
        fn with_one_empty_axis_of_two_yields_no_elements() {
            assert_eq!(
                slice_nd(vec![0.0, 1.0, 2.0, 3.0], &[2, 2], &[0, 1], &[2, 0]),
                Vec::<f64>::new()
            );
        }

        #[test]
        fn with_every_axis_empty_yields_no_elements() {
            assert_eq!(
                slice_nd(vec![0.0, 1.0, 2.0, 3.0], &[2, 2], &[1, 1], &[0, 0]),
                Vec::<f64>::new()
            );
        }
    }

    /// A 0-D scalar has an *empty* `out_shape` — no axes — which is not
    /// the same as a zero-extent axis, and must still yield one element.
    /// It reaches the walk with `total_out == 1`, so it no longer depends
    /// on the identity fast path intercepting it first.
    #[test]
    fn scalar_read_still_yields_one_element() {
        assert_eq!(slice_nd(vec![7.0_f64], &[], &[], &[]), vec![7.0]);
    }

    /// Stride arithmetic beyond 2-D. The suite otherwise only reads 3-D
    /// arrays whole, which takes the identity fast path and never
    /// exercises the per-axis strides.
    #[test]
    fn slices_a_subrectangle_out_of_a_3d_buffer() {
        let buf: Vec<i32> = (0..24).collect();
        assert_eq!(
            slice_nd(buf, &[2, 3, 4], &[1, 1, 1], &[1, 2, 2]),
            vec![17, 18, 21, 22]
        );
    }

    /// Non-empty slicing must be unaffected by the rewrite.
    #[test]
    fn slices_a_subrectangle_out_of_a_2d_buffer() {
        // 3x4 row-major buffer, take rows 1..3 x cols 1..3.
        let buf: Vec<i32> = (0..12).collect();
        assert_eq!(slice_nd(buf, &[3, 4], &[1, 1], &[2, 2]), vec![5, 6, 9, 10]);
    }

    /// zarrs 0.22's `DataType` was an enum, so the compiler checked the
    /// dtype dispatch for us. In 0.23 it is a newtype over
    /// `Arc<dyn DataTypeTraits>`, and we now lean on zarrs's own V3
    /// aliases for the names — so this table is what guarantees an
    /// upstream alias rename shows up as a failing test rather than as a
    /// dtype string numpy can't parse. Needs no store and no Python, so
    /// it also covers the dtypes our pytest fixtures never create.
    #[test]
    fn maps_every_named_dtype_to_its_numpy_name() {
        for (dtype, expected) in [
            (data_type::bool(), "bool"),
            (data_type::int8(), "int8"),
            (data_type::int16(), "int16"),
            (data_type::int32(), "int32"),
            (data_type::int64(), "int64"),
            (data_type::uint8(), "uint8"),
            (data_type::uint16(), "uint16"),
            (data_type::uint32(), "uint32"),
            (data_type::uint64(), "uint64"),
            (data_type::float32(), "float32"),
            (data_type::float64(), "float64"),
            (data_type::complex64(), "complex64"),
            (data_type::complex128(), "complex128"),
            // `np.dtype("bytes")` is `|S0`, so the V3 name must not pass
            // through; both `bytes` and vlen `string` are *declared* `object`
            // (`string`'s values still read back as `StringDType` — see
            // `zarrs_dtype_read_numpy_str`).
            (data_type::bytes(), "object"),
            (data_type::string(), "object"),
            // Readable-name-only fallthrough that numpy does accept.
            (data_type::float16(), "float16"),
        ] {
            assert_eq!(zarrs_dtype_to_numpy_str(&dtype), expected);
        }
        // vlen `string` is *declared* `object` but *read* as numpy-2
        // `StringDType` ("T"); every other dtype's read name equals its
        // declared name.
        assert_eq!(zarrs_dtype_read_numpy_str(&data_type::string()), "T");
        assert_eq!(zarrs_dtype_read_numpy_str(&data_type::float64()), "float64");
    }

    /// The macro's marker→primitive pairings, pinned the same way. A
    /// swapped arm here would silently reinterpret the chunk bytes at a
    /// wrong element width, so it matters more than the name table.
    #[test]
    fn dispatch_macro_binds_the_matching_primitive_type() {
        fn primitive_for(dtype: &DataType) -> &'static str {
            for_each_supported_dtype!(dtype, T => {
                std::any::type_name::<T>()
            }, _other => {
                "unsupported"
            })
        }

        for (dtype, expected) in [
            (data_type::bool(), "bool"),
            (data_type::int8(), "i8"),
            (data_type::int16(), "i16"),
            (data_type::int32(), "i32"),
            (data_type::int64(), "i64"),
            (data_type::uint8(), "u8"),
            (data_type::uint16(), "u16"),
            (data_type::uint32(), "u32"),
            (data_type::uint64(), "u64"),
            (data_type::float32(), "f32"),
            (data_type::float64(), "f64"),
        ] {
            assert_eq!(primitive_for(&dtype), expected);
        }

        // complex64 is nameable but not readable — it must reach the
        // fallback arm, not silently pick a primitive.
        assert_eq!(primitive_for(&data_type::complex64()), "unsupported");
    }

    /// `read_selection` over arrays whose chunks are not all written (#66).
    ///
    /// Every array here is the issue's layout: shape 7x5, chunks 3x2, so the
    /// chunk grid is 3x3 and ragged along both axes (the last chunk row
    /// holds one array row, the last chunk column one array column).
    mod unwritten_chunks {
        use std::path::PathBuf;
        use std::sync::Arc;

        use icechunk::Repository;
        use icechunk::storage::new_local_filesystem_storage;
        use zarrs::array::{Array, ArrayMetadata};
        use zarrs_icechunk::AsyncIcechunkStore;
        use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
        use zarrs_storage::store::AsyncMemoryStore;
        use zarrs_storage::{
            AsyncReadableListableStorageTraits, AsyncReadableWritableListableStorageTraits,
            AsyncWritableStorageTraits, StoreKey,
        };

        use super::super::read_selection;

        const SHAPE: [usize; 2] = [7, 5];
        const CHUNK: [usize; 2] = [3, 2];

        /// The chunks written, by chunk index: one interior-corner chunk and
        /// the ragged corner chunk, so both a written and an unwritten edge
        /// chunk are read. Chunk `(c0, c1)` holds `100 * c0 + 10 * c1 + k`
        /// at its `k`-th element (row-major over the full chunk shape).
        const WRITTEN: [[u64; 2]; 2] = [[0, 0], [2, 2]];

        /// Selections as `(start, stop)` per axis. Each touches at least one
        /// unwritten chunk on the ragged edge, except the first.
        const SELECTIONS: [[(u64, u64); 2]; 8] = [
            [(0, 3), (0, 2)], // exactly the written chunk (0, 0)
            [(0, 7), (0, 5)], // the whole array
            [(0, 3), (4, 5)], // the issue's failing chunk, `dbz/c/0/2`
            [(6, 7), (0, 5)], // the ragged last row, across three chunks
            [(1, 2), (0, 5)], // one row, written and unwritten chunks
            [(3, 6), (2, 4)], // the interior unwritten chunk (1, 1)
            [(2, 7), (1, 5)], // part of all nine chunks
            [(6, 7), (4, 5)], // the written ragged corner, one element
        ];

        fn metadata() -> ArrayMetadata {
            serde_json::from_str(
                r#"{"zarr_format": 3, "node_type": "array", "shape": [7, 5],
                    "data_type": "float64",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [3, 2]}},
                    "chunk_key_encoding": {"name": "default"},
                    "fill_value": "NaN",
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}"#,
            )
            .expect("valid array metadata")
        }

        #[expect(clippy::cast_precision_loss, reason = "small test indices")]
        fn chunk_values(chunk: [u64; 2]) -> Vec<f64> {
            let base = 100 * chunk[0] + 10 * chunk[1];
            (0..CHUNK[0] * CHUNK[1])
                .map(|k| (base + k as u64) as f64)
                .collect()
        }

        /// The whole array as `engine="zarr"` reads it: written chunks'
        /// values, `NaN` (the fill value) everywhere else.
        fn expected_full() -> Vec<f64> {
            let mut full = vec![f64::NAN; SHAPE[0] * SHAPE[1]];
            for chunk in WRITTEN {
                let values = chunk_values(chunk);
                for (k, value) in values.into_iter().enumerate() {
                    let row = usize::try_from(chunk[0]).expect("fits") * CHUNK[0] + k / CHUNK[1];
                    let col = usize::try_from(chunk[1]).expect("fits") * CHUNK[1] + k % CHUNK[1];
                    if row < SHAPE[0] && col < SHAPE[1] {
                        full[row * SHAPE[1] + col] = value;
                    }
                }
            }
            full
        }

        fn expected(selection: [(u64, u64); 2]) -> Vec<f64> {
            let full = expected_full();
            let [(r0, r1), (c0, c1)] = selection.map(|(a, b)| {
                (
                    usize::try_from(a).expect("fits"),
                    usize::try_from(b).expect("fits"),
                )
            });
            (r0..r1)
                .flat_map(|r| (c0..c1).map(move |c| (r, c)))
                .map(|(r, c)| full[r * SHAPE[1] + c])
                .collect()
        }

        /// Bitwise equality, so `NaN` matches `NaN`.
        fn assert_same(actual: &[f64], expected: &[f64], what: &str) {
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(actual),
                bits(expected),
                "{what}: {actual:?} != {expected:?}"
            );
        }

        /// Write the group and array metadata and the `WRITTEN` chunks.
        async fn populate(store: Arc<dyn AsyncReadableWritableListableStorageTraits>) {
            store
                .set(
                    &StoreKey::new("zarr.json").expect("valid key"),
                    r#"{"zarr_format": 3, "node_type": "group", "attributes": {}}"#.into(),
                )
                .await
                .expect("store root group");
            let array = Array::new_with_metadata(store, "/dbz", metadata()).expect("create array");
            array
                .async_store_metadata()
                .await
                .expect("store array metadata");
            for chunk in WRITTEN {
                array
                    .async_store_chunk(&chunk, chunk_values(chunk))
                    .await
                    .expect("store chunk");
            }
        }

        async fn open(
            store: Arc<dyn AsyncReadableListableStorageTraits>,
        ) -> Array<dyn AsyncReadableListableStorageTraits> {
            Array::async_open(store, "/dbz").await.expect("open array")
        }

        fn temp_dir(name: &str) -> PathBuf {
            let tmp = std::env::temp_dir().join(format!("rustytree-unwritten-chunks-{name}"));
            let _ = std::fs::remove_dir_all(&tmp);
            tmp
        }

        /// The issue: icechunk reports a missing chunk read in part as
        /// `ChunkNotFound`, so every selection touching an unwritten ragged
        /// edge chunk raised. Each must read the fill value instead.
        #[test]
        fn icechunk_reads_unwritten_chunks_as_fill_value() {
            let tmp = temp_dir("icechunk");
            crate::runtime::handle().block_on(async {
                let storage = new_local_filesystem_storage(&tmp)
                    .await
                    .expect("create local storage");
                let repo = Repository::create(storage)
                    .execute()
                    .await
                    .expect("create repository");
                let session = repo
                    .writable_session("main")
                    .await
                    .expect("writable session");
                let store = Arc::new(AsyncIcechunkStore::new(session));
                populate(store.clone()).await;
                let array = open(store).await;
                for selection in SELECTIONS {
                    let actual = read_selection::<f64>(&array, &selection)
                        .await
                        .unwrap_or_else(|err| panic!("{selection:?}: {err}"));
                    assert_same(&actual, &expected(selection), &format!("{selection:?}"));
                }
            });
            std::fs::remove_dir_all(&tmp).expect("cleanup");
        }

        /// The read is made by chunk index, so it must fetch exactly the
        /// chunks the selection touches: one store request per chunk (an
        /// unwritten chunk is a request that finds nothing), and none for an
        /// empty selection.
        #[test]
        fn reads_only_the_chunks_the_selection_touches() {
            crate::runtime::handle().block_on(async {
                let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
                    AsyncMemoryStore::new(),
                )));
                populate(store.clone()).await;
                let array = open(store.clone()).await;
                for (selection, chunks_touched) in
                    SELECTIONS.into_iter().zip([1, 9, 1, 3, 3, 1, 9, 1])
                {
                    store.reset();
                    let actual = read_selection::<f64>(&array, &selection)
                        .await
                        .expect("read");
                    assert_same(&actual, &expected(selection), &format!("{selection:?}"));
                    assert_eq!(store.reads(), chunks_touched, "{selection:?}");
                }
                store.reset();
                let empty = read_selection::<f64>(&array, &[(2, 2), (0, 5)])
                    .await
                    .expect("read");
                assert_eq!(empty, [] as [f64; 0]);
                assert_eq!(
                    store.reads(),
                    0,
                    "an empty selection must not reach the store"
                );
            });
        }

        /// A 0-D array has no ranges and one element; unwritten, it reads as
        /// its fill value.
        #[test]
        fn zero_d_unwritten_reads_its_fill_value() {
            crate::runtime::handle().block_on(async {
                let store = Arc::new(AsyncMemoryStore::new());
                let metadata: ArrayMetadata = serde_json::from_str(
                    r#"{"zarr_format": 3, "node_type": "array", "shape": [],
                        "data_type": "int32",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
                        "chunk_key_encoding": {"name": "default"},
                        "fill_value": -7,
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}"#,
                )
                .expect("valid array metadata");
                Array::new_with_metadata(store.clone(), "/s", metadata)
                    .expect("create array")
                    .async_store_metadata()
                    .await
                    .expect("store array metadata");
                let store: Arc<dyn AsyncReadableListableStorageTraits> = store;
                let array = Array::async_open(store, "/s").await.expect("open array");
                assert_eq!(
                    read_selection::<i32>(&array, &[]).await.expect("read"),
                    vec![-7]
                );
            });
        }
    }

    /// Pins the upstream behaviour that forced this mapper to exist. If
    /// a future zarrs makes `Display` numpy-safe, this fails and the
    /// workaround can go.
    #[test]
    fn zarrs_display_is_not_a_numpy_dtype_string() {
        assert_eq!(data_type::float64().to_string(), "float64 / <f8");
    }
}
