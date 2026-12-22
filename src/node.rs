//! Per-group metadata snapshot.
//!
//! `NodeData` is what the async walk produces for each Zarr group: enough
//! information for the Python side to assemble an `xr.Dataset`. `VarMeta`
//! carries one entry per array (data variable or coordinate) inside the
//! group, plus a live `Arc<zarrs::Array>` so the lazy chunk-read path
//! (`ZarrsArrayHandle`) can read chunks through it without re-opening the
//! array.
//!
//! `VarMeta::eager` carries already-materialised element values for vars
//! that the walk pre-fetched in parallel during Phase C (1-D self-named
//! dim coords, numeric and vlen `string`, unless `eager_coords` is false or
//! the var is dropped; CF time-likes and every other vlen `string` var stay
//! lazy). The Python
//! entrypoint uses this to build `xr.Variable`s with resident numpy data,
//! bypassing xarray's per-node serial decoder calls back through our lazy
//! backend.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::Value as JsonValue;
use zarrs::array::Array;
use zarrs_storage::AsyncReadableListableStorageTraits;

/// Element-typed eager-fetched array contents. One variant per dtype that
/// `ZarrsArrayHandle::read_subset` already supports, plus `Str` for vlen
/// `string` (handled outside `for_each_supported_dtype!`, same split as the
/// lazy `read_subset` path).
pub(crate) enum EagerElements {
    Bool(Vec<bool>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Str(Vec<String>),
}

/// Metadata snapshot for a single array within a group, plus a live
/// `Arc<Array>` so subsequent reads don't re-open the array.
pub(crate) struct VarMeta {
    /// The array's node path in the store (`/g/name`), whose last name is
    /// [`VarMeta::name`]. Not always zarrs's `Array::path` of `array`: a
    /// node whose name starts with `__` is opened at `/` of a store rooted
    /// at it (see `node_location::locate`).
    pub path: String,
    /// Dimension names from the array's `dimension_names` (synthesised as
    /// `dim_0`, `dim_1`, ... when the array doesn't declare them).
    pub dims: Vec<String>,
    /// Canonical `NumPy` dtype name (e.g. `"float64"`, `"int32"`), as
    /// produced by `array::zarrs_dtype_to_numpy_str` — not the Zarr V2
    /// spelling (`"<f8"`) and not zarrs's `Display`, which renders both
    /// spellings at once and is not parseable by `numpy.dtype()`.
    pub dtype: String,
    /// Array shape in elements.
    pub shape: Vec<u64>,
    /// User-attribute map from `zarr.json` `attributes`.
    pub attrs: BTreeMap<String, JsonValue>,
    /// Live array handle for lazy chunk reads. Wrapped in `Arc` so the
    /// `ZarrsArrayHandle` produced for Python can keep the underlying
    /// array alive independently of the `NodeData` lifetime.
    pub array: Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    /// Eagerly-fetched element values, populated by `walk::eager_phase`
    /// for variables that match the eager-fetch predicate. `None` means
    /// the Python side will build a lazy `RustyBackendArray` instead.
    pub eager: Option<EagerElements>,
    /// Everything the Python side's per-variable setup and CF decoding read
    /// from the array's metadata, except its name, shape and chunk shape (a
    /// sharded array on a `regular` grid keeps its shard shape), as one
    /// string (see `walk::var_signature`). Two arrays with equal
    /// signatures are set up and decoded alike. Built in the walk, off the
    /// GIL. `None` when the codec setup cannot be described (Zarr v2
    /// metadata, which the walk refuses anyway): such a variable is set up
    /// on its own and its group is decoded by xarray.
    pub sig: Option<String>,
    /// For an array whose chunk grid is not `regular` (a `rectilinear`
    /// one), the chunk sizes along each axis, as `walk::grid_chunk_sizes`
    /// gives them (each chunk's size where the sizes vary, the first size
    /// alone where they are regular in effect, #218); `None` for a `regular`
    /// grid, whose chunk shape the handle's `chunks` gives. The Python side
    /// reports the grid in `encoding` from it (#204).
    pub chunk_sizes: Option<Vec<Vec<u64>>>,
}

impl VarMeta {
    /// Array name as it appears under the parent group (no leading slash):
    /// the last name of [`VarMeta::path`].
    pub(crate) fn name(&self) -> &str {
        self.path
            .rsplit_once('/')
            .map_or(self.path.as_str(), |(_, last)| last)
    }
}

/// Metadata snapshot for a single group.
pub(crate) struct NodeData {
    /// Group path (e.g. `"/"`, `"/sweep_0"`).
    pub path: String,
    /// User-attribute map from the group's `zarr.json`.
    pub attrs: BTreeMap<String, JsonValue>,
    /// Arrays found directly under this group.
    pub vars: Vec<VarMeta>,
}
