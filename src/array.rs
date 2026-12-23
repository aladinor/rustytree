//! `ZarrsArrayHandle`: `PyO3` wrapper around an opened `zarrs::Array` that
//! defers chunk reads until Python asks for them.
//!
//! The walk eagerly builds every array (from one read of its metadata,
//! which reads `<path>/zarr.json` from the store). That gives us shape,
//! dtype, dims, and attributes without having to fetch any chunks. The
//! resulting `Array` is then handed out wrapped in a `ZarrsArrayHandle`
//! so xarray can call back through `read_subset` whenever it needs data.
//!
//! `read_subset` runs
//! `runtime.block_on(read_output::<T>(&array, shards, &axes, points))`
//! with the GIL released (`Python::detach`) so concurrent loads from a
//! Python thread pool overlap on the network rather than serialising
//! through the GIL.

use std::borrow::Cow;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::{Arc, OnceLock};

use futures::stream::FuturesUnordered;
use futures::{StreamExt, TryStreamExt};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString, PyTuple};
use tokio::runtime::Handle;
use zarrs::array::concurrency::concurrency_chunks_and_codec;
use zarrs::array::iterators::ContiguousLinearisedIndices;
use zarrs::array::{
    Array, ArrayBytes, ArrayBytesDecodeIntoTarget, ArrayBytesFixedDisjointView, ArrayBytesRaw,
    ArrayCodecTraits, ArrayError, ArrayMetadata, ArrayMetadataV3, ArrayShardedExt, ArraySubset,
    ChunkShapeTraits, CodecChain, CodecError, CodecOptions, DataType, FromArrayBytes, IndexerError,
    copy_fill_value_into, data_type,
};
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::ExtensionName;
use zarrs_storage::byte_range::ByteRange;
use zarrs_storage::{AsyncReadableListableStorageTraits, Bytes};

use crate::chunk_tasks::{
    Decoder, OutputBytes, Parts, READ_CONCURRENCY, outlived_read, run_chunk_tasks,
};
use crate::dtype_dispatch::for_each_supported_dtype;
use crate::positions::Run;
use crate::shards::{
    AxisSelection, RANGE_CONCURRENCY, ShardIndex, Shards, coalesce, decode_checked,
    decode_into_checked, out_of_bounds, row_major, with_cells,
};
use crate::store::{ReopenSpec, StoreContents};

/// A handle to an already-opened `zarrs::Array` that can read array
/// subsets back to `NumPy`.
///
/// Constructed by the walk; consumed by `RustyBackendArray` on the
/// Python side. The `Array` is shared via `Arc` so multiple handles can
/// alias the same underlying array without re-opening it.
#[pyclass(module = "rustytree._rustytree", name = "ZarrsArrayHandle")]
pub(crate) struct ZarrsArrayHandle {
    array: Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    /// The array's node path in the store (`/g/name`), the other half of the
    /// pickle state. Not `array.path()`: an array whose name, or a group's
    /// above it, starts with `__` is opened at `/` of a store rooted at it
    /// (#153, see [`crate::node_location::locate`]).
    path: String,
    runtime: Handle,
    /// How to reopen this array's store on a fresh process, so the handle can
    /// survive a pickle round-trip onto a `dask.distributed` worker (issue #44).
    /// `None` for store types not yet picklable (vanilla `s3://` / local) —
    /// `__reduce__` then raises a clear error rather than a panic. `Arc` so all
    /// handles in one tree share one copy of the (potentially large) spec.
    spec: Option<Arc<ReopenSpec>>,
    /// Whether the store can change while this handle reads it, decided
    /// where the store was built: on a [`StoreContents::Snapshot`] store the
    /// handle keeps the shard indexes it reads for its life, except those
    /// of shards that can still change unnoticed (an icechunk virtual shard
    /// whose reference pins neither its `ETag` nor a modification time past
    /// [`crate::store::LAST_MODIFIED_MARGIN`], #166); on any
    /// other, each read reads them again.
    contents: StoreContents,
    /// For a sharded array, what a read of part of a shard needs, with the
    /// shard indexes this handle keeps (#160); `None` for an array whose
    /// chunks are read whole. Built on the first read. Not pickled: a
    /// handle revived on a worker starts with no indexes.
    shards: OnceLock<Option<Arc<Shards>>>,
}

impl ZarrsArrayHandle {
    /// A handle on `array`, the array at `path` of its store, opened through
    /// [`crate::node_location::locate`]. On a store rooted at the array, the
    /// handle's snapshot is rooted there too, so that it looks up the chunks
    /// its reads name (`array.chunk_key`, relative to the array) under the
    /// array's own path.
    pub(crate) fn new(
        array: Arc<Array<dyn AsyncReadableListableStorageTraits>>,
        path: String,
        runtime: Handle,
        spec: Option<Arc<ReopenSpec>>,
        contents: StoreContents,
    ) -> Self {
        let contents = match crate::node_location::reserved_name_prefix(&path) {
            Some(prefix) => {
                debug_assert!(array.path().is_root(), "{path} opened through `locate`");
                contents.rooted_at(&prefix)
            }
            None => contents,
        };
        Self {
            array,
            path,
            runtime,
            spec,
            contents,
            shards: OnceLock::new(),
        }
    }

    /// The array this handle reads.
    #[cfg(test)]
    pub(crate) fn array(&self) -> &Arc<Array<dyn AsyncReadableListableStorageTraits>> {
        &self.array
    }

    /// The [`Shards`] one read uses: the handle's own, which keep the shard
    /// indexes for the next read (of the shards that cannot change), on a
    /// store that cannot change while the handle is open; otherwise a copy
    /// with no index, so the read reads each index it needs once and drops it
    /// after, as zarr-python does.
    pub(crate) fn shards_for_read(&self) -> Option<Arc<Shards>> {
        let shards = self
            .shards
            .get_or_init(|| {
                let shards = Shards::new(&self.array)?;
                Some(Arc::new(match &self.contents {
                    StoreContents::Snapshot(snapshot) => shards.keeping(snapshot.clone()),
                    StoreContents::Mutable => shards,
                }))
            })
            .as_ref()?;
        Some(match self.contents {
            StoreContents::Snapshot(_) => Arc::clone(shards),
            StoreContents::Mutable => Arc::new(shards.for_read()),
        })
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
        axes: &[AxisSelection],
        points: Option<&Points>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let dtype = self.array.data_type();
        let is_string = dtype.is::<data_type::StringDataType>();
        let is_utf32 = dtype.is::<data_type::FixedLengthUTF32DataType>();
        if !is_string && !is_utf32 {
            return Ok(None);
        }
        let array = self.array.clone();
        let shards = self.shards_for_read();
        let shards = shards.as_ref();
        let runtime = self.runtime.clone();
        let strings = py.detach(|| -> PyResult<Vec<String>> {
            if is_string {
                runtime
                    .block_on(read_elements::<String>(&array, shards, axes, points))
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
                    .block_on(read_elements::<Vec<char>>(&array, shards, axes, points))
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

/// The selection `read_subset` reads: along a dimension with positions,
/// those positions, which stand in for that dimension's range and step;
/// along any other, the range of `ranges` stepped by `steps` (already
/// checked, one per dimension). Each array of positions must be contiguous,
/// strictly increasing and inside the dimension (`shape`). Its values are
/// copied once, in 2 bytes each ([`AxisSelection::listed`]), with no Python
/// object per position.
fn selection_axes(
    shape: &[u64],
    ranges: &[(u64, u64)],
    steps: &[u64],
    positions: Option<Vec<Option<PyReadonlyArray1<'_, u64>>>>,
) -> PyResult<Vec<AxisSelection>> {
    let positions = match positions {
        None => ranges.iter().map(|_| None).collect(),
        Some(positions) if positions.len() != ranges.len() => {
            return Err(PyIndexError::new_err(format!(
                "expected {} position arrays, got {}",
                ranges.len(),
                positions.len()
            )));
        }
        Some(positions) => positions,
    };
    positions
        .into_iter()
        .zip(ranges.iter().zip(steps))
        .enumerate()
        .map(|(i, (listed, (&(start, stop), &step)))| {
            let Some(listed) = listed else {
                return Ok(AxisSelection::Stepped { start, stop, step });
            };
            let listed = listed.as_slice().map_err(|_| {
                PyValueError::new_err(format!("positions[{i}] must be a contiguous array"))
            })?;
            if !listed.is_sorted_by(|a, b| a < b) {
                return Err(PyValueError::new_err(format!(
                    "positions[{i}] must be strictly increasing"
                )));
            }
            if let Some(&last) = listed.last()
                && last >= shape[i]
            {
                return Err(PyIndexError::new_err(format!(
                    "positions[{i}] reach {last}, past dim size {}",
                    shape[i]
                )));
            }
            Ok(AxisSelection::listed(listed))
        })
        .collect()
}

/// The points `read_subset` reads (#176), or `None` when `points` names
/// none: along each dimension whose entry is an array, every point's
/// position. Each array must be contiguous and inside the dimension
/// (`shape`), all must be equally long, and a dimension cannot have both
/// points and `positions`. The values are copied once, with no Python
/// object per position.
fn selection_points(
    shape: &[u64],
    points: Option<Vec<Option<PyReadonlyArray1<'_, u64>>>>,
    positions: Option<&[Option<PyReadonlyArray1<'_, u64>>]>,
) -> PyResult<Option<Points>> {
    let Some(points) = points else {
        return Ok(None);
    };
    if points.len() != shape.len() {
        return Err(PyIndexError::new_err(format!(
            "expected {} point arrays, got {}",
            shape.len(),
            points.len()
        )));
    }
    let mut axes = Vec::new();
    let mut coords: Vec<Arc<[u64]>> = Vec::new();
    for (i, listed) in points.iter().enumerate() {
        let Some(listed) = listed else {
            continue;
        };
        if positions.is_some_and(|positions| positions.get(i).is_some_and(Option::is_some)) {
            return Err(PyValueError::new_err(format!(
                "dimension {i} has both positions and points"
            )));
        }
        let listed = listed.as_slice().map_err(|_| {
            PyValueError::new_err(format!("points[{i}] must be a contiguous array"))
        })?;
        if let Some(&last) = listed.iter().max()
            && last >= shape[i]
        {
            return Err(PyIndexError::new_err(format!(
                "points[{i}] reach {last}, past dim size {}",
                shape[i]
            )));
        }
        if let (Some(&axis), Some(first)) = (axes.first(), coords.first())
            && first.len() != listed.len()
        {
            return Err(PyValueError::new_err(format!(
                "points[{i}] holds {} points, points[{axis}] {}",
                listed.len(),
                first.len()
            )));
        }
        axes.push(i);
        coords.push(listed.into());
    }
    Ok((!axes.is_empty()).then_some(Points { axes, coords }))
}

/// Read the hyperrectangle `ranges` of `array` as a flat row-major `Vec`.
///
/// `ranges` must already be validated: one `(start, stop)` per dimension with
/// `start <= stop <= shape[i]`. An empty selection (`start == stop` on any
/// axis, e.g. `isel(time=slice(1, 1))`) returns no elements without touching
/// the store; a 0-D array (no ranges) reads its one element.
///
/// Every chunk the selection touches is read whole, with one request, and no
/// other chunk is read, except the shard of a sharded array that the
/// selection touches only part of (see below). zarrs reads a whole chunk
/// through a path that treats a chunk that was never written as
/// `fill_value`; a read of part of a chunk goes through
/// `AsyncStoragePartialDecoder`, which does not, and on icechunk it raised
/// `ChunkNotFound` where `engine="zarr"` returns the fill value (issue #66).
/// A chunk on a ragged edge (the last chunk along a dimension that is not a
/// multiple of its chunk length) extends past the array, so a selection
/// reaching that edge can never cover it whole.
///
/// There are two ways in:
///
/// - When the touched chunks lie wholly inside the selection (a selection
///   aligned to chunk boundaries that reaches no ragged edge, the usual case
///   for whole-chunk reads of an array whose shape is a multiple of its chunk
///   shape), each chunk is decoded straight into its part of a buffer the
///   size of the selection: by zarrs itself for one chunk or a
///   variable-length dtype (for one chunk of a fixed-size dtype, that buffer
///   is the output, [`read_chunk_bytes`], handed to `NumPy` as it is for an
///   integer or float dtype and converted for `bool` and `<U` strings), and
///   in runtime tasks otherwise
///   ([`read_whole_chunks`]).
/// - Otherwise the selection is assembled chunk by chunk
///   ([`read_selection_by_chunk`]): each touched chunk is fetched whole, and
///   only its overlap with the selection is copied, in contiguous runs, into
///   an output buffer the size of the selection that starts out holding the
///   fill value. A chunk that was never written is not decoded or
///   materialised: its overlap keeps the fill value.
///
/// A read that touches more than one chunk fetches them in runtime tasks, up
/// to [`READ_CONCURRENCY`] at once, and decodes them on rustytree's decode
/// runtime ([`Decoder`]), not on the calling thread (#97); a one-chunk read and a
/// whole-chunk read of a variable-length dtype run on the calling thread, as
/// before, but for a shard read inner chunk by inner chunk, which is decoded
/// on the decode runtime also when it is the only chunk touched.
///
/// Either way peak memory is the selection plus what is in flight: the
/// encoded bytes of up to [`READ_CONCURRENCY`] chunks, and one chunk being
/// decoded per [`Decoder`] slot (on the by-chunk path a decoded chunk the
/// selection takes part of stays on its decode thread and only the selected
/// elements come back; one that lies wholly inside a cut comes back as it is,
/// [`ChunkSelection::owned_part`]). A selection
/// much smaller than a chunk still fetches and decodes the whole chunk; for
/// an uncompressed chunk that is more bytes than a partial read would fetch.
///
/// A sharded array (whose only codec is `sharding_indexed`) is read on the
/// by-chunk path shard by shard, as zarr-python 3.4 reads it (#160). A shard
/// with every inner chunk touched is fetched whole, with one request; when
/// the read touches more than one shard, its index is read from those bytes
/// and, if its inner chunks hold at least 4 KiB decoded each, they are
/// decoded one by one on the decode runtime, else zarrs decodes the shard
/// whole there ([`read_whole_shard`], #193, #208); when it touches only that
/// shard, the same way or whole by zarrs on the calling thread, as
/// [`lone_shard_decoder`] decides (#210). Of any other shard the read
/// fetches the index (once per read here; an array handle on icechunk
/// keeps the indexes it has read for its later reads, see
/// [`ZarrsArrayHandle::shards_for_read`]) and then only the byte ranges of
/// the inner chunks it touches, nearby ranges joined into one request
/// ([`coalesce`]); each inner chunk is decoded on the decode runtime and only
/// its selected elements come back. An inner chunk or a shard that was never
/// written reads as the fill value. See [`crate::shards`].
pub(crate) async fn read_selection<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    ranges: &[(u64, u64)],
) -> Result<Vec<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    let shards = Shards::new(array).map(Arc::new);
    read_selection_output(array, shards.as_ref(), ranges)
        .await?
        .into_elements(array.data_type())
}

/// [`read_selection`], returning the bytes as they were decoded when the read
/// decoded whole chunks of a fixed-size dtype into a byte buffer
/// ([`read_chunk_bytes`], [`read_whole_chunks`]), so that `read_subset` can
/// hand them to `NumPy` without converting them (for an integer or float
/// dtype; `bool` and `<U` strings are converted from them).
async fn read_selection_output<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: Option<&Arc<Shards>>,
    ranges: &[(u64, u64)],
) -> Result<ReadOutput<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    let request_ranges: Vec<std::ops::Range<u64>> = ranges.iter().map(|&(s, e)| s..e).collect();
    let request = ArraySubset::new_with_ranges(&request_ranges);
    if request.is_empty() {
        return Ok(ReadOutput::Elements(Vec::new()));
    }
    let chunks = array
        .chunks_in_array_subset(&request)?
        .ok_or_else(|| ArrayError::InvalidArraySubset(request.clone(), array.shape().to_vec()))?;
    if array.chunks_subset(&chunks)? == request {
        let data_type = array.data_type();
        if !data_type.is_optional()
            && let Some(element_size) = data_type.fixed_size()
        {
            let bytes = if chunks.num_elements() == 1 {
                read_chunk_bytes(array, chunks.start()).await?
            } else {
                read_whole_chunks(array, &request, &chunks, element_size).await?
            };
            return Ok(ReadOutput::Bytes(bytes));
        }
        if array.is_sharded() {
            return Ok(ReadOutput::Elements(
                read_whole_vlen_chunks(array, &request, &chunks).await?,
            ));
        }
        return Ok(ReadOutput::Elements(
            array.async_retrieve_array_subset(&request).await?,
        ));
    }
    Ok(ReadOutput::Elements(
        read_selection_by_chunk(array, shards, &request, &chunks).await?,
    ))
}

/// Read the chunk (or shard) at `indices` whole, of an array with a
/// fixed-size, non-optional dtype: the bytes its codecs decoded, row-major
/// and native-endian, or the fill value for a chunk that was never written.
///
/// zarrs's own one-chunk read (`async_retrieve_chunk_opt`), its decoded
/// `ArrayBytes` kept as they are, instead of a `Vec<E>`, which zarrs would
/// fill with a copy of them, a second buffer the size of the result (#179).
/// Its fetch and decode are made here so that a shard's index is checked
/// first ([`decode_checked`], #210).
async fn read_chunk_bytes(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    indices: &[u64],
) -> Result<Vec<u8>, ArrayError> {
    let shape = array.chunk_shape(indices)?;
    let (data_type, fill_value) = (array.data_type(), array.fill_value());
    let encoded = array
        .async_retrieve_encoded_chunk(indices)
        .await
        .map_err(ArrayError::StorageError)?;
    let bytes = match encoded {
        Some(encoded) => decode_checked(
            array,
            &array.codecs(),
            Cow::Owned(encoded.into()),
            &shape,
            &CodecOptions::default(),
        )?,
        None => ArrayBytes::new_fill_value(data_type, shape.num_elements_u64(), fill_value)
            .map_err(CodecError::from)?,
    };
    Ok(bytes.into_fixed().map_err(CodecError::from)?.into_owned())
}

/// Read `request`, which `chunks` cover exactly, of a sharded array of a
/// variable-length dtype, as zarrs's own read (`async_retrieve_array_subset`)
/// reads it: on the calling thread, with zarrs's number of chunks in flight
/// at once, each fetched whole and decoded there; here each is decoded
/// through [`decode_chunk`], so that its index is checked before zarrs
/// decodes the shard (#210). A chunk that was never written keeps the fill
/// value.
async fn read_whole_vlen_chunks<E>(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    request: &ArraySubset,
    chunks: &ArraySubset,
) -> Result<Vec<E>, ArrayError>
where
    E: Clone,
    Vec<E>: FromArrayBytes,
{
    let (chunk_limit, options) = split_concurrency(
        array,
        &array.codecs(),
        &array.chunk_shape(chunks.start())?,
        CodecOptions::default().concurrent_target(),
        chunks.num_elements_usize(),
    )?;
    let options = &options;
    let fill = fill_element::<E>(array)?;
    if chunks.num_elements() == 1 {
        // The chunk is the request: its elements are the output.
        return Ok(retrieve_chunk_if_exists(array, chunks.start(), options)
            .await?
            .unwrap_or_else(|| vec![fill; request.num_elements_usize()]));
    }
    let mut out = vec![fill; request.num_elements_usize()];
    let mut decoded = futures::stream::iter(chunks.indices())
        .map(|indices| async move {
            let chunk = retrieve_chunk_if_exists::<E>(array, &indices, options).await?;
            Ok::<_, ArrayError>((indices, chunk))
        })
        .buffered(chunk_limit);
    while let Some((indices, chunk)) = decoded.try_next().await? {
        if let Some(mut chunk) = chunk {
            move_overlap(
                &array.chunk_subset(&indices)?,
                &mut chunk,
                request,
                &mut out,
            )?;
        }
    }
    Ok(out)
}

/// The chunk at `indices`, fetched whole and decoded as a `Vec`, or `None`
/// for a chunk that was never written: zarrs's
/// `async_retrieve_chunk_if_exists_opt`, with a shard's index checked before
/// zarrs decodes the shard ([`decode_chunk`], #210).
async fn retrieve_chunk_if_exists<E>(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    indices: &[u64],
    options: &CodecOptions,
) -> Result<Option<Vec<E>>, ArrayError>
where
    Vec<E>: FromArrayBytes,
{
    array
        .async_retrieve_encoded_chunk(indices)
        .await
        .map_err(ArrayError::StorageError)?
        .map(|encoded| decode_chunk::<E>(array, indices, encoded, options))
        .transpose()
}

/// What a read produced: the selected elements, or, when whole chunks were
/// decoded straight into a byte buffer ([`read_whole_chunks`],
/// [`read_chunk_bytes`]), their bytes (row-major, native-endian, as zarrs
/// decodes them).
pub(crate) enum ReadOutput<E> {
    Elements(Vec<E>),
    Bytes(Vec<u8>),
}

impl<E> ReadOutput<E>
where
    Vec<E>: FromArrayBytes,
{
    /// The elements, converting bytes with zarrs's `FromArrayBytes`: one copy,
    /// with the checks zarrs makes (a `bool` byte must be 0 or 1), exactly
    /// as zarrs's own read converts its decoded bytes.
    pub(crate) fn into_elements(self, data_type: &DataType) -> Result<Vec<E>, ArrayError> {
        match self {
            Self::Elements(elements) => Ok(elements),
            Self::Bytes(bytes) => {
                let len = data_type.fixed_size().map_or(0, |size| bytes.len() / size);
                Vec::<E>::from_array_bytes(ArrayBytes::new_flen(bytes), &[len as u64], data_type)
            }
        }
    }
}

/// Read `request`, which `chunks` cover exactly (each lies wholly inside it),
/// of an array with a fixed-size, non-optional dtype of `element_size` bytes.
///
/// Each chunk is fetched in its own runtime task (see [`run_chunk_tasks`])
/// and decoded on the decode runtime ([`Decoder`]), straight into
/// its part of the output through a zarrs `ArrayBytesFixedDisjointView`, as
/// zarrs's own multi-chunk read decodes on one thread; a chunk that was never
/// written gets the fill value there. Returns the decoded bytes of the
/// selection, row-major and native-endian.
async fn read_whole_chunks(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    request: &ArraySubset,
    chunks: &ArraySubset,
    element_size: usize,
) -> Result<Vec<u8>, ArrayError> {
    let (chunk_limit, options) =
        chunk_concurrency(array, chunks.start(), chunks.num_elements_usize())?;
    let options = Arc::new(options);
    let output = Arc::new(OutputBytes::zeroed(
        request.num_elements_usize() * element_size,
    ));
    let start: Arc<[u64]> = request.start().into();
    let shape: Arc<[u64]> = request.shape().into();
    let decoder = Decoder::for_tasks(chunk_limit);
    run_chunk_tasks(
        chunks.indices(),
        chunk_limit,
        |indices, _| {
            let array = Arc::clone(array);
            let options = Arc::clone(&options);
            let output = Arc::clone(&output);
            let (start, shape) = (Arc::clone(&start), Arc::clone(&shape));
            let decoder = decoder.clone();
            async move {
                let encoded = array
                    .async_retrieve_encoded_chunk(&indices)
                    .await
                    .map_err(ArrayError::StorageError)?;
                decoder
                    .decode(move || {
                        let part = array.chunk_subset(&indices)?.relative_to(&start)?;
                        // SAFETY: `part` is this chunk's place in the output. The
                        // chunks of one read are distinct chunks of the grid,
                        // which do not overlap, and each lies wholly inside
                        // `request` (the caller checked that they cover it
                        // exactly), so no two tasks' views overlap.
                        let mut view = unsafe {
                            ArrayBytesFixedDisjointView::new(
                                output.cells(),
                                element_size,
                                &shape,
                                part,
                            )
                        }
                        .map_err(|err| ArrayError::CodecError(err.into()))?;
                        decode_chunk_into(&array, &indices, encoded, (&mut view).into(), &options)
                    })
                    .await
            }
        },
        |()| Ok(()),
    )
    .await?;
    // Every task has finished and dropped its `Arc`.
    let output = Arc::into_inner(output).ok_or_else(outlived_read)?;
    Ok(output.into_vec())
}

/// How many chunks a read of `num_chunks` chunks (the first at `first`) has
/// in flight at once, and the codec options each chunk is decoded with.
///
/// zarrs's own split (`concurrency_chunks_and_codec`) of a concurrency target
/// between chunks and the codec's concurrency within one chunk. The target is
/// [`READ_CONCURRENCY`] for a read of several chunks, which run in tasks, and
/// zarrs's default (the number of cores) for one chunk, as before #97. For a
/// codec chain that recommends no concurrency within a chunk (the usual
/// compressors) every chunk up to the target is in flight; for one that
/// decodes in parallel within a chunk (sharding) fewer are.
fn chunk_concurrency(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    first: &[u64],
    num_chunks: usize,
) -> Result<(usize, CodecOptions), ArrayError> {
    let target = if num_chunks > 1 {
        READ_CONCURRENCY
    } else {
        CodecOptions::default().concurrent_target()
    };
    split_concurrency(
        array,
        &array.codecs(),
        &array.chunk_shape(first)?,
        target,
        num_chunks,
    )
}

/// zarrs's split (`concurrency_chunks_and_codec`) of `target` between
/// `count` chunks of `shape`, decoded with `codecs`, and the codecs'
/// concurrency within one chunk: how many chunks to have in flight at once,
/// and the codec options to decode each with.
fn split_concurrency(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    codecs: &CodecChain,
    shape: &[NonZeroU64],
    target: usize,
    count: usize,
) -> Result<(usize, CodecOptions), ArrayError> {
    let options = CodecOptions::default();
    let codec_concurrency = codecs
        .recommended_concurrency(shape, array.data_type())
        .map_err(ArrayError::CodecError)?;
    Ok(concurrency_chunks_and_codec(
        target,
        count,
        &options,
        &codec_concurrency,
    ))
}

/// Decode the chunk at `indices`, fetched as `encoded` (`None`: never
/// written), into `target`, which must hold exactly the chunk's elements.
/// zarrs's own whole-chunk decode into a target, which it keeps private,
/// with a shard's index checked first ([`decode_into_checked`], #210).
fn decode_chunk_into(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    indices: &[u64],
    encoded: Option<zarrs_storage::Bytes>,
    target: ArrayBytesDecodeIntoTarget<'_>,
    options: &CodecOptions,
) -> Result<(), ArrayError> {
    match encoded {
        Some(encoded) => decode_into_checked(
            array,
            &array.codecs(),
            Cow::Owned(encoded.into()),
            &array.chunk_shape(indices)?,
            target,
            options,
        ),
        None => copy_fill_value_into(array.data_type(), array.fill_value(), target)
            .map_err(ArrayError::CodecError),
    }
}

/// Decode the chunk at `indices`, fetched as `encoded`, as a `Vec`: zarrs's
/// `async_retrieve_chunk_if_exists_opt` after its fetch, with a shard's
/// index checked first ([`decode_checked`], #210).
fn decode_chunk<E>(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    indices: &[u64],
    encoded: zarrs_storage::Bytes,
    options: &CodecOptions,
) -> Result<Vec<E>, ArrayError>
where
    Vec<E>: FromArrayBytes,
{
    decode_elements(
        array,
        &array.codecs(),
        &array.chunk_shape(indices)?,
        Cow::Owned(encoded.into()),
        options,
    )
}

/// Decode `encoded`, `shape` elements of `array`'s dtype encoded with
/// `codecs`, as a `Vec`: a chunk of `array`, or an inner chunk of a shard.
/// A shard's index is checked first ([`decode_checked`], #210).
fn decode_elements<E>(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    codecs: &CodecChain,
    shape: &[NonZeroU64],
    encoded: ArrayBytesRaw<'_>,
    options: &CodecOptions,
) -> Result<Vec<E>, ArrayError>
where
    Vec<E>: FromArrayBytes,
{
    let bytes = decode_checked(array, codecs, encoded, shape, options)?;
    let shape: Vec<u64> = shape.iter().map(|n| n.get()).collect();
    Vec::<E>::from_array_bytes(bytes.into_owned(), &shape, array.data_type())
}

/// Assemble `request` from whole-chunk reads of `chunks` (the chunks it
/// touches), copying each chunk's overlap with `request` into a buffer the
/// size of `request`. See [`read_selection`].
async fn read_selection_by_chunk<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: Option<&Arc<Shards>>,
    request: &ArraySubset,
    chunks: &ArraySubset,
) -> Result<Vec<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    let mut out = vec![fill_element::<E>(array)?; request.num_elements_usize()];
    let axes = request
        .start()
        .iter()
        .zip(request.end_exc())
        .map(|(&start, stop)| AxisSelection::range(start, stop))
        .collect();
    let selection = CutSelection {
        request: request.clone(),
        axes,
    };
    fetch_chunks_into(
        array,
        shards,
        chunks.start(),
        chunks.num_elements_usize(),
        chunks.indices().into_iter(),
        selection,
        request,
        &mut out,
    )
    .await?;
    Ok(out)
}

/// Read a stepped selection, or a selection of positions, of `array` as a
/// flat row-major `Vec`: along axis `i`, the positions `axes[i]` selects
/// (`start, start + step, ...` below `stop`, or a list of positions), every
/// combination of one position per axis (an outer, or orthogonal,
/// selection).
///
/// Every axis must be validated as for [`read_selection`]: a stepped one
/// with `start <= stop <= shape` and a step of at least 1, a list with
/// strictly increasing positions below the shape. With every axis a step-1
/// range this is [`read_selection`]. Otherwise
/// only the chunks that hold a selected position are fetched, each whole and
/// with one request (of a sharded array, the inner chunks that hold one, as
/// [`read_selection`] reads them), and the selected elements of each are
/// copied into an output the size of the selection that starts out holding
/// the fill value;
/// the chunks that lie wholly between selected positions are never
/// requested. A chunk that was never written is skipped, as in
/// [`read_selection`]. Peak memory is the selection plus what is in flight,
/// as for [`read_selection`]: the covering range from the first to the last
/// selected position is never allocated.
///
/// The chunks holding a selected position are found one axis at a time, so
/// the chunk grid must be separable along the axes (the start and extent of
/// a chunk along an axis depend only on its index along that axis), which
/// holds for every chunk grid zarrs reads.
///
/// `shards` is [`Shards::new`] of `array` (`None` for an array that is not
/// sharded), with the indexes the read may use and add to: an array handle
/// passes [`ZarrsArrayHandle::shards_for_read`].
pub(crate) async fn read_stepped_selection_with<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: Option<&Arc<Shards>>,
    axes: &[AxisSelection],
) -> Result<Vec<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    read_stepped_selection_output(array, shards, axes)
        .await?
        .into_elements(array.data_type())
}

/// The stepped selection `range(start, stop, step)` along each axis, as
/// [`AxisSelection`]s.
#[cfg(test)]
pub(crate) fn stepped_axes(ranges: &[(u64, u64)], steps: &[u64]) -> Vec<AxisSelection> {
    ranges
        .iter()
        .zip(steps)
        .map(|(&(start, stop), &step)| AxisSelection::Stepped { start, stop, step })
        .collect()
}

/// [`read_stepped_selection_with`] of `range(start, stop, step)` along each
/// axis, with shard indexes kept for this read only.
#[cfg(test)]
pub(crate) async fn read_stepped_selection<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    ranges: &[(u64, u64)],
    steps: &[u64],
) -> Result<Vec<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    read_axes(array, &stepped_axes(ranges, steps)).await
}

/// [`read_stepped_selection_with`] with shard indexes kept for this read only.
#[cfg(test)]
pub(crate) async fn read_axes<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    axes: &[AxisSelection],
) -> Result<Vec<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    let shards = Shards::new(array).map(Arc::new);
    read_stepped_selection_with(array, shards.as_ref(), axes).await
}

/// [`read_stepped_selection_with`], returning bytes where
/// [`read_selection_output`] does.
async fn read_stepped_selection_output<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: Option<&Arc<Shards>>,
    axes: &[AxisSelection],
) -> Result<ReadOutput<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    let axes = shortened_steps(axes);
    let ranges: Option<Vec<(u64, u64)>> = axes.iter().map(AxisSelection::as_range).collect();
    if let Some(ranges) = ranges {
        return read_selection_output(array, shards, &ranges).await;
    }
    let out_shape: Vec<u64> = axes.iter().map(AxisSelection::len).collect();
    if out_shape.contains(&0) {
        return Ok(ReadOutput::Elements(Vec::new()));
    }
    // Per axis, the chunks along it that hold a selected position. The
    // chunks fetched are every combination of one from each axis.
    let runs = axes
        .iter()
        .enumerate()
        .map(|(axis, selection)| axis_chunks(array, axis, selection))
        .collect::<Result<Vec<_>, _>>()?;
    let first: Vec<u64> = runs.iter().map(|axis| axis[0]).collect();
    let num_chunks = runs.iter().map(Vec::len).product();
    let chunks = row_major(runs);

    let fill = fill_element::<E>(array)?;
    let out_subset = ArraySubset::new_with_shape(out_shape);
    let mut out = vec![fill.clone(); out_subset.num_elements_usize()];
    let selection = SteppedSelection {
        axes,
        out_shape: out_subset.shape().to_vec(),
        fill,
    };
    fetch_chunks_into(
        array,
        shards,
        &first,
        num_chunks,
        chunks,
        selection,
        &out_subset,
        &mut out,
    )
    .await?;
    Ok(ReadOutput::Elements(out))
}

/// `axes`, each step at least as long as its range read as the one-element
/// range of `start`, which is all it selects, so that every remaining step is
/// shorter than its range and the step arithmetic of a read cannot overflow
/// (#120 review).
fn shortened_steps(axes: &[AxisSelection]) -> Vec<AxisSelection> {
    axes.iter()
        .map(|axis| match *axis {
            AxisSelection::Stepped { start, stop, step } if step >= stop - start => {
                AxisSelection::range(start, stop.min(start + 1))
            }
            AxisSelection::Stepped { .. } | AxisSelection::Positions(_) => axis.clone(),
        })
        .collect()
}

/// A pointwise (vectorized) selection (#176): points, each a position along
/// every axis of `axes`, in the caller's order, repeats and all.
#[derive(Debug)]
pub(crate) struct Points {
    /// The point axes, ascending.
    pub(crate) axes: Vec<usize>,
    /// Per point axis, the position of every point along it.
    pub(crate) coords: Vec<Arc<[u64]>>,
}

impl Points {
    /// How many points there are.
    fn len(&self) -> usize {
        self.coords.first().map_or(0, |coords| coords.len())
    }
}

/// [`read_stepped_selection_output`], or with `points`, [`read_points_output`].
async fn read_output<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: Option<&Arc<Shards>>,
    axes: &[AxisSelection],
    points: Option<&Points>,
) -> Result<ReadOutput<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    match points {
        Some(points) => read_points_output(array, shards, axes, points).await,
        None => read_stepped_selection_output(array, shards, axes).await,
    }
}

/// [`read_output`] as elements: [`read_points_output`]'s, or
/// [`read_stepped_selection_with`]'s.
async fn read_elements<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: Option<&Arc<Shards>>,
    axes: &[AxisSelection],
    points: Option<&Points>,
) -> Result<Vec<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    match points {
        Some(points) => read_points_output(array, shards, axes, points)
            .await?
            .into_elements(array.data_type()),
        None => read_stepped_selection_with(array, shards, axes).await,
    }
}

/// Read a pointwise selection of `array` (#176) as a flat row-major `Vec`
/// of shape `[points.len(), ...]`: one row per point, in the points' order,
/// holding every combination of one selected position per other axis (the
/// positions `axes` selects along each axis that is not a point axis, in
/// axis order). The entries of `axes` at the point axes are not used.
///
/// Only the chunks that hold a point (and a selected position along each
/// other axis) are fetched, each whole and once, however many points it
/// holds; of a sharded array, only the inner chunks that do, as
/// [`read_stepped_selection_with`] reads them: an index request per shard
/// and the inner chunks' byte ranges coalesced, or the shard whole when
/// every inner chunk holds a point. These are the chunks zarr-python's
/// `vindex` reads. A chunk that was never written is skipped, so its points
/// read as the fill value. Each point is copied from its chunk on the decode
/// runtime, so peak memory is the output, the points (three words each
/// besides their positions) and what is in flight.
pub(crate) async fn read_points_output<E>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: Option<&Arc<Shards>>,
    axes: &[AxisSelection],
    points: &Points,
) -> Result<ReadOutput<E>, ArrayError>
where
    E: Clone + Send + Sync + 'static,
    Vec<E>: FromArrayBytes,
{
    debug_assert!(points.axes.is_sorted(), "point axes ascending");
    let axes = shortened_steps(axes);
    let others: Vec<usize> = (0..axes.len())
        .filter(|axis| !points.axes.contains(axis))
        .collect();
    let mut out_shape = vec![points.len() as u64];
    out_shape.extend(others.iter().map(|&axis| axes[axis].len()));
    if out_shape.contains(&0) {
        return Ok(ReadOutput::Elements(Vec::new()));
    }
    let fill = fill_element::<E>(array)?;
    let selection = PointSelection::new(
        array,
        shards.map(Arc::as_ref),
        axes,
        points,
        out_shape,
        fill.clone(),
    )?;
    // The chunks that hold a point, along the point axes, combined with the
    // chunks along each other axis that hold a selected position.
    let runs = others
        .iter()
        .map(|&axis| axis_chunks(array, axis, &selection.axes[axis]))
        .collect::<Result<Vec<_>, _>>()?;
    let chunks = with_cells(&points.axes, &selection.chunk_cells(), runs);
    let Some(first) = chunks.first().cloned() else {
        return Ok(ReadOutput::Elements(Vec::new()));
    };
    let num_chunks = chunks.len();
    let out_subset = ArraySubset::new_with_shape(selection.out_shape.clone());
    let mut out = vec![fill; out_subset.num_elements_usize()];
    fetch_chunks_into(
        array,
        shards,
        &first,
        num_chunks,
        chunks.into_iter(),
        selection,
        &out_subset,
        &mut out,
    )
    .await?;
    Ok(ReadOutput::Elements(out))
}

/// Where the chunks along one axis of an array that hold a point start.
enum AxisGrid {
    /// A regular grid's chunk length.
    Regular(u64),
    /// On any other grid zarrs reads, such as a rectilinear one: the start
    /// of each chunk that holds a point, and its index along the axis,
    /// ascending. Chunks that hold none may be listed too.
    Starts(Vec<(u64, u64)>),
}

impl AxisGrid {
    /// The grid along `axis`, of `count` chunks, for points at `coords`
    /// along it, all inside the array. What this takes and holds is bounded
    /// by the number of points, however many chunks the axis has (#220):
    /// with no more chunks than points, every chunk is listed; otherwise
    /// zarrs finds the ones that hold a point ([`axis_chunks`]). Listing the
    /// few chunks of many points spares sorting the points.
    fn new(
        array: &Array<dyn AsyncReadableListableStorageTraits>,
        axis: usize,
        count: u64,
        coords: &[u64],
    ) -> Result<Self, ArrayError> {
        let mut indices = vec![0; array.dimensionality()];
        if matches!(array.metadata(), ArrayMetadata::V3(metadata) if metadata.chunk_grid.name() == "regular")
        {
            return Ok(Self::Regular(array.chunk_shape(&indices)?[axis].get()));
        }
        let chunks = if count <= coords.len() as u64 {
            (0..count).collect()
        } else {
            let mut positions = coords.to_vec();
            positions.sort_unstable();
            positions.dedup();
            axis_chunks(array, axis, &AxisSelection::listed(&positions))?
        };
        let starts = chunks
            .into_iter()
            .map(|chunk| {
                indices[axis] = chunk;
                Ok((array.chunk_origin(&indices)?[axis], chunk))
            })
            .collect::<Result<_, ArrayError>>()?;
        Ok(Self::Starts(starts))
    }

    /// The index along the axis of the chunk holding `position`, which must
    /// lie in a chunk that holds a point.
    fn chunk(&self, position: u64) -> u64 {
        match self {
            Self::Regular(len) => position / len,
            Self::Starts(starts) => {
                let after = starts.partition_point(|&(start, _)| start <= position);
                starts[after.checked_sub(1).expect("in a chunk holding a point")].1
            }
        }
    }
}

/// A pointwise selection as a by-chunk read takes it from each chunk (see
/// [`read_points_output`]). The points are sorted by the chunk that holds
/// them and, of a sharded array, by the inner chunk, so that the points of a
/// chunk or an inner chunk are found by a binary search.
struct PointSelection<E> {
    /// Per axis, the selected positions; those of the point axes unused.
    axes: Vec<AxisSelection>,
    point_axes: Vec<usize>,
    coords: Vec<Arc<[u64]>>,
    /// Per point axis: its chunk grid, and how many chunks it has.
    grids: Vec<AxisGrid>,
    chunk_counts: Vec<u64>,
    /// Of a sharded array, per point axis, the inner chunk length and how
    /// many inner chunks the axis has.
    inner: Option<(Vec<u64>, Vec<u64>)>,
    /// Every point as `(chunk, inner chunk, point)`: the row-major numbers,
    /// over the point axes, of the chunk and the inner chunk (0 for an array
    /// that is not sharded) that hold it, and its place in the caller's
    /// order. Sorted.
    sorted: Vec<(u64, u64, usize)>,
    /// `[points, len of each other axis...]`.
    out_shape: Vec<u64>,
    fill: E,
}

impl<E> PointSelection<E> {
    fn new(
        array: &Array<dyn AsyncReadableListableStorageTraits>,
        shards: Option<&Shards>,
        axes: Vec<AxisSelection>,
        points: &Points,
        out_shape: Vec<u64>,
        fill: E,
    ) -> Result<Self, ArrayError> {
        let grid_shape = array.chunk_grid_shape();
        let chunk_counts: Vec<u64> = points.axes.iter().map(|&axis| grid_shape[axis]).collect();
        let grids = points
            .axes
            .iter()
            .zip(&chunk_counts)
            .zip(&points.coords)
            .map(|((&axis, &count), coords)| AxisGrid::new(array, axis, count, coords))
            .collect::<Result<_, _>>()?;
        let inner = shards.map(|shards| {
            points
                .axes
                .iter()
                .map(|&axis| {
                    let len = shards.inner_shape()[axis].get();
                    (len, array.shape()[axis].div_ceil(len))
                })
                .unzip()
        });
        let mut selection = Self {
            axes,
            point_axes: points.axes.clone(),
            coords: points.coords.clone(),
            grids,
            chunk_counts,
            inner,
            sorted: Vec::new(),
            out_shape,
            fill,
        };
        let sorted = (0..points.len())
            .map(|point| {
                let (chunk, inner) = selection.keys(|i| selection.coords[i][point])?;
                Ok((chunk, inner, point))
            })
            .collect::<Result<Vec<_>, ArrayError>>()?;
        selection.sorted = sorted;
        selection.sorted.sort_unstable();
        Ok(selection)
    }

    /// The numbers of the chunk and of the inner chunk that hold the
    /// element at `position(i)` along the `i`-th point axis.
    fn keys(&self, position: impl Fn(usize) -> u64) -> Result<(u64, u64), ArrayError> {
        let overflow = || ArrayError::Other("rustytree: too many chunks to number".to_owned());
        let mut chunk: u64 = 0;
        let mut inner: u64 = 0;
        for (i, grid) in self.grids.iter().enumerate() {
            let p = position(i);
            chunk = chunk
                .checked_mul(self.chunk_counts[i])
                .and_then(|k| k.checked_add(grid.chunk(p)))
                .ok_or_else(overflow)?;
            if let Some((lens, counts)) = &self.inner {
                inner = inner
                    .checked_mul(counts[i])
                    .and_then(|k| k.checked_add(p / lens[i]))
                    .ok_or_else(overflow)?;
            }
        }
        Ok((chunk, inner))
    }

    /// The points in the box `subset`: a chunk, or an inner chunk of a
    /// shard, of the array. A box the size of an inner chunk along every
    /// point axis holds the points of one inner chunk there (also when it
    /// is a whole shard of that size: then all its points share it); any
    /// other holds the points of its chunk.
    fn points_in(&self, subset: &ArraySubset) -> Result<&[(u64, u64, usize)], ArrayError> {
        let start = subset.start();
        let (chunk, inner) = self.keys(|i| start[self.point_axes[i]])?;
        let one_inner = self.inner.as_ref().is_some_and(|(lens, _)| {
            self.point_axes
                .iter()
                .zip(lens)
                .all(|(&axis, &len)| subset.shape()[axis] == len)
        });
        // Where a point is sorted relative to those of the box.
        let order = |&(c, i, _): &(u64, u64, usize)| {
            let by_chunk = c.cmp(&chunk);
            if one_inner {
                by_chunk.then(i.cmp(&inner))
            } else {
                by_chunk
            }
        };
        let low = self.sorted.partition_point(|point| order(point).is_lt());
        let rest = &self.sorted[low..];
        Ok(&rest[..rest.partition_point(|point| order(point).is_eq())])
    }

    /// The chunks that hold a point, each once, by their indices along the
    /// point axes, in order.
    fn chunk_cells(&self) -> Vec<Vec<u64>> {
        self.sorted
            .chunk_by(|(a, ..), (b, ..)| a == b)
            .map(|points| {
                let (_, _, point) = points[0];
                self.grids
                    .iter()
                    .zip(&self.coords)
                    .map(|(grid, coords)| grid.chunk(coords[point]))
                    .collect()
            })
            .collect()
    }
}

impl<E: Clone + Send + Sync + 'static> ChunkSelection<E> for PointSelection<E> {
    fn inner_chunks(
        &self,
        shards: &Shards,
        shard: &ArraySubset,
    ) -> Result<Option<Vec<Vec<u64>>>, ArrayError> {
        let Some((lens, _)) = &self.inner else {
            return Err(ArrayError::Other(
                "rustytree: a pointwise read of a shard without its inner chunk shape".to_owned(),
            ));
        };
        // The inner chunks holding a point, each once: the points of the
        // shard are sorted by inner chunk.
        let cells: Vec<Vec<u64>> = self
            .points_in(shard)?
            .chunk_by(|(_, a, _), (_, b, _)| a == b)
            .map(|points| {
                let (_, _, point) = points[0];
                self.point_axes
                    .iter()
                    .zip(lens)
                    .zip(&self.coords)
                    .map(|((&axis, &len), coords)| coords[point] / len - shard.start()[axis] / len)
                    .collect()
            })
            .collect();
        shards.inner_chunks_with_cells(shard, &self.axes, &self.point_axes, &cells)
    }

    /// Each point in `subset` takes the positions the other axes select.
    fn selected_in(&self, subset: &ArraySubset) -> Result<u64, ArrayError> {
        let (start, end) = (subset.start(), subset.end_exc());
        let across: u64 = self
            .axes
            .iter()
            .enumerate()
            .filter(|(axis, _)| !self.point_axes.contains(axis))
            .map(|(axis, selection)| pick(selection, start[axis], end[axis]).count)
            .product();
        Ok(self.points_in(subset)?.len() as u64 * across)
    }

    /// The part of an inner chunk names the row of each of its points, so a
    /// point's row is held once an inner chunk along the other axes.
    fn rows_in(&self, shards: &Shards, shard: &ArraySubset) -> Result<u64, ArrayError> {
        let across = shard
            .shape()
            .iter()
            .zip(shards.inner_shape())
            .enumerate()
            .filter(|(axis, _)| !self.point_axes.contains(axis))
            .fold(1, |n: u64, (_, (len, inner))| {
                n.saturating_mul(len.div_ceil(inner.get()))
            });
        Ok((self.points_in(shard)?.len() as u64).saturating_mul(across))
    }

    fn part(&self, subset: &ArraySubset, chunk: &[E]) -> Result<Part<E>, ArrayError> {
        let points = self.points_in(subset)?;
        let (start, end) = (subset.start(), subset.end_exc());
        let strides = row_major_strides(subset.shape());
        // Along each axis, what the chunk gives every one of its points: one
        // position along a point axis (the point's own, added below), the
        // selected positions along any other.
        let mut picks: Vec<Pick<'_>> = Vec::with_capacity(self.axes.len());
        let mut place_start = Vec::new();
        let mut place_shape = Vec::new();
        for (axis, selection) in self.axes.iter().enumerate() {
            if self.point_axes.contains(&axis) {
                picks.push(Pick {
                    out_start: 0,
                    count: 1,
                    source: Source::Stepped { first: 0, step: 1 },
                });
            } else {
                let mut pick = pick(selection, start[axis], end[axis]);
                place_start.push(pick.out_start);
                place_shape.push(pick.count);
                pick.out_start = 0;
                picks.push(pick);
            }
        }
        let place = ArraySubset::new_with_start_shape(place_start, place_shape)?;
        let size = place.num_elements_usize();
        // Where a point's own element lies in the chunk, as an offset.
        let offset = |point: usize| -> usize {
            self.point_axes
                .iter()
                .zip(&self.coords)
                .map(|(&axis, coords)| {
                    usize::try_from(coords[point] - start[axis]).expect("inside the chunk")
                        * strides[axis]
                })
                .sum()
        };
        let rows: Vec<usize> = points.iter().map(|&(_, _, point)| point).collect();
        debug_assert!(
            rows.iter().all(|&point| self
                .point_axes
                .iter()
                .zip(&self.coords)
                .all(|(&axis, coords)| (start[axis]..end[axis]).contains(&coords[point]))),
            "every point of a chunk lies in it"
        );
        let elements = if size == 1 {
            // One element per point (no other axis, or one position along
            // each): gathered straight.
            let fixed: usize = picks
                .iter()
                .zip(&strides)
                .map(|(pick, stride)| pick.offset(0) * stride)
                .sum();
            rows.iter()
                .map(|&point| chunk[fixed + offset(point)].clone())
                .collect()
        } else {
            let shape: Vec<u64> = picks.iter().map(|pick| pick.count).collect();
            let mut elements = vec![self.fill.clone(); rows.len() * size];
            for (out, &point) in elements.chunks_exact_mut(size.max(1)).zip(&rows) {
                copy_stepped(&chunk[offset(point)..], subset.shape(), &picks, out, &shape);
            }
            elements
        };
        Ok(Part {
            place,
            rows: Some(rows),
            elements,
        })
    }

    fn copy_into(
        &self,
        subset: &ArraySubset,
        chunk: &[E],
        out: &mut [E],
    ) -> Result<(), ArrayError> {
        self.part(subset, chunk)?
            .copy_to(&ArraySubset::new_with_shape(self.out_shape.clone()), out)
    }
}

/// The row-major strides, in elements, of a buffer of `shape`.
fn row_major_strides(shape: &[u64]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1]
            * usize::try_from(shape[axis + 1]).expect("indexes an allocated buffer");
    }
    strides
}

/// The chunks along `axis` that hold a position `selection` selects, by
/// their index along the axis, in order. One chunk-grid lookup per chunk.
fn axis_chunks(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    axis: usize,
    selection: &AxisSelection,
) -> Result<Vec<u64>, ArrayError> {
    let dims = array.dimensionality();
    let mut chunks = Vec::new();
    let mut position = selection.first_from(0);
    while let Some(p) = position {
        // The chunk holding `p`, with index 0 along every other axis.
        let mut probe = vec![0..1; dims];
        probe[axis] = p..p + 1;
        let probe = ArraySubset::new_with_ranges(&probe);
        let chunk = array
            .chunks_in_array_subset(&probe)?
            .ok_or_else(|| ArrayError::InvalidArraySubset(probe, array.shape().to_vec()))?
            .start()[axis];
        let mut indices = vec![0; dims];
        indices[axis] = chunk;
        chunks.push(chunk);
        // The first selected position past this chunk; none once the
        // positions run out (a step too long for `u64` ends the walk too).
        position = selection.first_from(array.chunk_subset(&indices)?.end_exc()[axis]);
    }
    Ok(chunks)
}

/// The selected elements of one chunk along one axis: `count` elements of
/// the chunk, at the offsets `source` gives, go to `out_start, out_start + 1,
/// ...` in the output.
struct Pick<'a> {
    out_start: u64,
    count: u64,
    source: Source<'a>,
}

/// Where the selected elements of a [`Pick`] lie in the chunk, as offsets
/// from the chunk's start along the axis.
enum Source<'a> {
    /// `first, first + step, ...`.
    Stepped { first: u64, step: u64 },
    /// `run.get(j) - origin` for the `j`-th element: the positions of a
    /// [`AxisSelection::Positions`] that fall in the chunk, which starts at
    /// `origin` along the axis.
    Positions { run: Run<'a>, origin: u64 },
}

impl Pick<'_> {
    /// Whether the selected elements are consecutive in the chunk.
    fn is_unit(&self) -> bool {
        matches!(self.source, Source::Stepped { step: 1, .. })
    }

    /// The offset in the chunk, along the axis, of the `j`-th selected
    /// element (`j < count`).
    fn offset(&self, j: usize) -> usize {
        let offset = match self.source {
            Source::Stepped { first, step } => first + j as u64 * step,
            Source::Positions { ref run, origin } => run.get(j) - origin,
        };
        usize::try_from(offset).expect("indexes an allocated buffer")
    }

    /// Call `f(j, offset)` for each selected element in order: `j` counts
    /// them, and `offset` is [`Pick::offset`] of `j`, with nothing searched
    /// for each one.
    fn for_each(&self, mut f: impl FnMut(usize, usize)) {
        let as_usize = |n: u64| usize::try_from(n).expect("indexes an allocated buffer");
        match &self.source {
            &Source::Stepped { first, step } => {
                let (first, step) = (as_usize(first), as_usize(step));
                for j in 0..as_usize(self.count) {
                    f(j, first + j * step);
                }
            }
            Source::Positions { run, origin } => {
                for (at, block, offsets) in run.parts() {
                    for (j, &offset) in offsets.iter().enumerate() {
                        f(at + j, as_usize(block + u64::from(offset) - origin));
                    }
                }
            }
        }
    }
}

/// Copy the selected elements of a decoded chunk into the output.
///
/// `chunk` is the whole chunk (row-major, its full extent `chunk_shape`, past
/// the array edge for a ragged chunk); `out` is the selection (row-major,
/// `out_shape`); `picks` says, per axis, which elements of the chunk are
/// selected and where they go. Trailing unit-step axes are copied as one
/// contiguous run per position of the leading axes, as far back as the
/// trailing axes are whole in both buffers (the same runs
/// [`copy_overlap`] copies); the other axes are walked by [`copy_axes`].
fn copy_stepped<E: Clone>(
    chunk: &[E],
    chunk_shape: &[u64],
    picks: &[Pick<'_>],
    out: &mut [E],
    out_shape: &[u64],
) {
    let as_usize = |n: u64| usize::try_from(n).expect("indexes an allocated buffer");
    let (src_strides, dst_strides) = (row_major_strides(chunk_shape), row_major_strides(out_shape));

    // Absorb trailing unit-step axes into one run; stop after the first one
    // that is not whole in both buffers.
    let mut inner = picks.len();
    let mut run = 1;
    while inner > 0 && picks[inner - 1].is_unit() {
        inner -= 1;
        let pick = &picks[inner];
        run *= as_usize(pick.count);
        if pick.count != chunk_shape[inner] || pick.count != out_shape[inner] {
            break;
        }
    }
    // Where the run starts in both buffers.
    let (src, dst) = (inner..picks.len()).fold((0, 0), |(src, dst), axis| {
        let pick = &picks[axis];
        (
            src + pick.offset(0) * src_strides[axis],
            dst + as_usize(pick.out_start) * dst_strides[axis],
        )
    });
    let axes: Vec<_> = (0..inner)
        .map(|axis| (&picks[axis], src_strides[axis], dst_strides[axis]))
        .collect();
    copy_axes(&axes, run, &chunk[src..], &mut out[dst..]);
}

/// Copy `run` consecutive elements for every combination of one selected
/// element per axis of `axes`, each a pick with its strides in `chunk` and in
/// `out`, the first axis outermost. Each axis is walked in order, so an
/// element costs no search and no division whatever the number of axes.
fn copy_axes<E: Clone>(axes: &[(&Pick<'_>, usize, usize)], run: usize, chunk: &[E], out: &mut [E]) {
    let Some((&(pick, src_stride, dst_stride), rest)) = axes.split_first() else {
        out[..run].clone_from_slice(&chunk[..run]);
        return;
    };
    let start = usize::try_from(pick.out_start).expect("indexes an allocated buffer") * dst_stride;
    if rest.is_empty() && run == 1 {
        // Element by element, with no slice made for each.
        pick.for_each(|j, offset| {
            out[start + j * dst_stride].clone_from(&chunk[offset * src_stride]);
        });
    } else {
        pick.for_each(|j, offset| {
            let out = &mut out[start + j * dst_stride..];
            copy_axes(rest, run, &chunk[offset * src_stride..], out);
        });
    }
}

/// One chunk's share of a by-chunk read: the elements of the chunk that the
/// read selects, row-major and contiguous, and `place`, the box of the
/// output (in the output's own index space) that they fill.
struct Part<E> {
    place: ArraySubset,
    /// For a pointwise selection ([`PointSelection`]), whose output is one
    /// row per point: the rows (the points' places in the caller's order)
    /// whose elements this part holds, each filling `place` of its row (the
    /// output without its first axis), one after another. `None`: `place`
    /// is a box of the whole output.
    rows: Option<Vec<usize>>,
    elements: Vec<E>,
}

impl<E: Clone> Part<E> {
    /// Copy the part into `out`, the whole output (row-major over
    /// `out_subset`).
    fn copy_to(&self, out_subset: &ArraySubset, out: &mut [E]) -> Result<(), ArrayError> {
        let Some(rows) = &self.rows else {
            return copy_overlap(&self.place, &self.elements, out_subset, out);
        };
        let row_shape = &out_subset.shape()[1..];
        if row_shape.is_empty() {
            // One element per point.
            for (element, &row) in self.elements.iter().zip(rows) {
                out[row].clone_from(element);
            }
            return Ok(());
        }
        let size = self.place.num_elements_usize();
        if size == 0 {
            return Ok(());
        }
        let row_len: usize = row_shape
            .iter()
            .map(|&n| usize::try_from(n).expect("indexes an allocated buffer"))
            .product();
        // Where `place`'s runs start in a row: the same in every row.
        let runs = self
            .place
            .contiguous_linearised_indices(row_shape)
            .map_err(|err| indexer_error(&err))?;
        let run = runs.contiguous_elements_usize();
        let starts: Vec<usize> = run_starts(&runs, run).collect();
        for (elements, &row) in self.elements.chunks_exact(size).zip(rows) {
            let row = &mut out[row * row_len..(row + 1) * row_len];
            for (source, &start) in elements.chunks_exact(run).zip(&starts) {
                row[start..start + run].clone_from_slice(source);
            }
        }
        Ok(())
    }
}

/// What a by-chunk read takes from each decoded chunk. A chunk here is any
/// box of the array decoded whole: a chunk of the array, or an inner chunk
/// of a shard. `subset` is that box (past the array edge for a ragged
/// chunk), and `chunk` its elements, row-major.
trait ChunkSelection<E>: Send + Sync + 'static {
    /// The inner chunks of the shard at `shard` (its box in the array) that
    /// hold a selected element, or `None` when that is every one of them
    /// ([`Shards::inner_chunks`]).
    fn inner_chunks(
        &self,
        shards: &Shards,
        shard: &ArraySubset,
    ) -> Result<Option<Vec<Vec<u64>>>, ArrayError>;

    /// How many elements the selection takes from the box `subset` of the
    /// array: what the parts of the chunks in it hold.
    fn selected_in(&self, subset: &ArraySubset) -> Result<u64, ArrayError>;

    /// How many rows of the output ([`Part::rows`]) the parts of the inner
    /// chunks of the shard at `shard` (its box in the array) name besides
    /// their elements, when the selection touches every one of them: none,
    /// but for a pointwise selection.
    fn rows_in(&self, _shards: &Shards, _shard: &ArraySubset) -> Result<u64, ArrayError> {
        Ok(0)
    }

    /// The chunk's [`Part`], gathered into a new buffer. Runs on a decode
    /// thread, so the whole decoded chunk never leaves it.
    fn part(&self, subset: &ArraySubset, chunk: &[E]) -> Result<Part<E>, ArrayError>;

    /// [`ChunkSelection::part`] of a decoded chunk that is no longer needed
    /// once its part is made: a selection may make the chunk itself its part,
    /// with no copy, when it takes all of it in order.
    fn owned_part(&self, subset: &ArraySubset, chunk: Vec<E>) -> Result<Part<E>, ArrayError> {
        self.part(subset, &chunk)
    }

    /// Copy the chunk's selected elements straight into `out`, the whole
    /// output, row-major. Runs on the calling thread when the read touches
    /// one chunk, which saves the copy through a [`Part`].
    fn copy_into(&self, subset: &ArraySubset, chunk: &[E], out: &mut [E])
    -> Result<(), ArrayError>;
}

/// A selection that cuts through chunks or reaches a ragged edge: each
/// chunk's overlap with `request`. The output is `request`.
struct CutSelection {
    request: ArraySubset,
    /// `request`, axis by axis, with a step of 1.
    axes: Vec<AxisSelection>,
}

impl<E: Clone> ChunkSelection<E> for CutSelection {
    fn inner_chunks(
        &self,
        shards: &Shards,
        shard: &ArraySubset,
    ) -> Result<Option<Vec<Vec<u64>>>, ArrayError> {
        shards.inner_chunks(shard, &self.axes)
    }

    fn selected_in(&self, subset: &ArraySubset) -> Result<u64, ArrayError> {
        Ok(subset.overlap(&self.request)?.num_elements())
    }

    fn part(&self, subset: &ArraySubset, chunk: &[E]) -> Result<Part<E>, ArrayError> {
        let place = subset.overlap(&self.request)?;
        let elements = gather_overlap(subset, chunk, &place)?;
        Ok(Part {
            place,
            rows: None,
            elements,
        })
    }

    /// A chunk that lies wholly inside the request is its own part (#193).
    fn owned_part(&self, subset: &ArraySubset, chunk: Vec<E>) -> Result<Part<E>, ArrayError> {
        if subset.inbounds(&self.request) {
            return Ok(Part {
                place: subset.clone(),
                rows: None,
                elements: chunk,
            });
        }
        self.part(subset, &chunk)
    }

    fn copy_into(
        &self,
        subset: &ArraySubset,
        chunk: &[E],
        out: &mut [E],
    ) -> Result<(), ArrayError> {
        copy_overlap(subset, chunk, &self.request, out)
    }
}

/// A stepped selection, or one of listed positions: the positions of `axes`
/// in each chunk. The output has `out_shape`, one element per selected
/// position.
struct SteppedSelection<E> {
    axes: Vec<AxisSelection>,
    out_shape: Vec<u64>,
    /// The fill value, which a part's buffer starts out holding.
    fill: E,
}

impl<E> SteppedSelection<E> {
    /// The selected elements of the chunk at `subset`, per axis, with their
    /// place in the output.
    fn picks(&self, subset: &ArraySubset) -> Vec<Pick<'_>> {
        self.axes
            .iter()
            .zip(subset.start())
            .zip(subset.end_exc())
            .map(|((axis, &start), end)| pick(axis, start, end))
            .collect()
    }
}

/// The elements `axis` selects of a chunk that spans `start..end` along the
/// axis, with their place in the output.
fn pick(axis: &AxisSelection, start: u64, end: u64) -> Pick<'_> {
    match *axis {
        AxisSelection::Stepped {
            start: first_selected,
            stop,
            step,
        } => {
            let end = end.min(stop);
            match axis.first_from(start).filter(|&p| p < end) {
                Some(p) => Pick {
                    out_start: (p - first_selected) / step,
                    count: (end - p).div_ceil(step),
                    source: Source::Stepped {
                        first: p - start,
                        step,
                    },
                },
                None => Pick {
                    out_start: 0,
                    count: 0,
                    source: Source::Stepped { first: 0, step },
                },
            }
        }
        // The positions in the chunk are a run of the list, and so are
        // their places in the output: from the first at or after `start`
        // to the last before `end`. Consecutive ones (a block of a boolean
        // mask) are picked as a step of 1, so they are copied in runs.
        AxisSelection::Positions(ref positions) => {
            let run = positions.between(start, end);
            let (out_start, count) = (run.rank() as u64, run.len() as u64);
            let first = (count > 0).then(|| run.get(0));
            let source = match first {
                Some(first) if run.get(run.len() - 1) - first == count - 1 => Source::Stepped {
                    first: first - start,
                    step: 1,
                },
                _ => Source::Positions { run, origin: start },
            };
            Pick {
                out_start,
                count,
                source,
            }
        }
    }
}

impl<E: Clone + Send + Sync + 'static> ChunkSelection<E> for SteppedSelection<E> {
    fn inner_chunks(
        &self,
        shards: &Shards,
        shard: &ArraySubset,
    ) -> Result<Option<Vec<Vec<u64>>>, ArrayError> {
        shards.inner_chunks(shard, &self.axes)
    }

    fn selected_in(&self, subset: &ArraySubset) -> Result<u64, ArrayError> {
        Ok(self.picks(subset).iter().map(|pick| pick.count).product())
    }

    fn part(&self, subset: &ArraySubset, chunk: &[E]) -> Result<Part<E>, ArrayError> {
        // The chunk's selected elements form one box of the output: along
        // each axis, `count` positions from `out_start`. Gather them into a
        // buffer of that box's shape.
        let mut picks = self.picks(subset);
        let start: Vec<u64> = picks.iter().map(|pick| pick.out_start).collect();
        let shape: Vec<u64> = picks.iter().map(|pick| pick.count).collect();
        for pick in &mut picks {
            pick.out_start = 0;
        }
        let place = ArraySubset::new_with_start_shape(start, shape)?;
        let mut elements = vec![self.fill.clone(); place.num_elements_usize()];
        copy_stepped(chunk, subset.shape(), &picks, &mut elements, place.shape());
        Ok(Part {
            place,
            rows: None,
            elements,
        })
    }

    fn copy_into(
        &self,
        subset: &ArraySubset,
        chunk: &[E],
        out: &mut [E],
    ) -> Result<(), ArrayError> {
        copy_stepped(
            chunk,
            subset.shape(),
            &self.picks(subset),
            out,
            &self.out_shape,
        );
        Ok(())
    }
}

/// Fetch `chunks` (`num_chunks` of them, the first at `first`) whole, and
/// copy what `selection` takes from each into `out` (the output, row-major
/// over `out_subset`). A chunk that was never written is not decoded or
/// materialised, and `selection` never sees it. A shard that `selection`
/// touches only part of is read by inner chunk ([`read_inner_chunks`]).
///
/// Several chunks are fetched in runtime tasks, with the limits of
/// [`chunk_concurrency`], and each is decoded and reduced to its [`Part`] on
/// the decode runtime ([`Decoder`]). A whole decoded chunk therefore lives only
/// inside its decode slot, on one decode thread, and at most as many exist at
/// once as the [`Decoder`] allows; what comes back to the calling future is
/// the part, no larger than the chunk's share of the output (the decoded
/// chunk itself when the selection takes all of it,
/// [`ChunkSelection::owned_part`]). A shard that `selection` touches all of
/// is fetched whole and, when its inner chunks hold at least
/// [`MIN_INNER_CHUNK_BYTES`](crate::shards::MIN_INNER_CHUNK_BYTES) decoded
/// each, decoded inner chunk by inner chunk rather than whole
/// ([`read_whole_shard`]). One chunk is read on the calling
/// thread and copied straight into `out`, as before #97, unless it is a
/// shard read by inner chunk, whose inner chunks are decoded on the decode
/// runtime: one read in part ([`read_inner_chunks`]), or one of which every
/// inner chunk is touched, when [`lone_shard_decoder`] says so
/// ([`read_lone_shard`]).
#[expect(
    clippy::too_many_arguments,
    reason = "the read's array, shards, chunks, selection and output, passed through"
)]
async fn fetch_chunks_into<E, C, S>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: Option<&Arc<Shards>>,
    first: &[u64],
    num_chunks: usize,
    chunks: impl Iterator<Item = C>,
    selection: S,
    out_subset: &ArraySubset,
    out: &mut [E],
) -> Result<(), ArrayError>
where
    E: Clone + Send + 'static,
    Vec<E>: FromArrayBytes,
    C: AsRef<[u64]> + Send + 'static,
    S: ChunkSelection<E>,
{
    let (chunk_limit, options) = chunk_concurrency(array, first, num_chunks)?;
    let selection = Arc::new(selection);
    if num_chunks > 1 {
        // The inner chunks of a shard read by inner chunk are decoded one per
        // decode slot, however few shards are in flight.
        let decoder = Decoder::for_tasks(if shards.is_some() {
            READ_CONCURRENCY
        } else {
            chunk_limit
        });
        let options = Arc::new(options);
        let shards = shards.cloned();
        return run_chunk_tasks(
            chunks,
            chunk_limit,
            |indices, parts| {
                let array = Arc::clone(array);
                let shards = shards.clone();
                let options = Arc::clone(&options);
                let selection = Arc::clone(&selection);
                let decoder = decoder.clone();
                async move {
                    let indices = indices.as_ref();
                    if let Some(shards) = &shards {
                        return match selection
                            .inner_chunks(shards, &array.chunk_subset(indices)?)?
                        {
                            Some(inner) => {
                                let read = read_inner_chunks(
                                    &array, shards, indices, inner, &selection, &decoder,
                                );
                                parts.send(read.await?).await
                            }
                            None => {
                                read_whole_shard(
                                    &array, shards, indices, &selection, &decoder, &options, &parts,
                                )
                                .await
                            }
                        };
                    }
                    let Some(encoded) = array
                        .async_retrieve_encoded_chunk(indices)
                        .await
                        .map_err(ArrayError::StorageError)?
                    else {
                        return Ok(());
                    };
                    let indices = indices.to_vec();
                    let part = decoder
                        .decode(move || {
                            let chunk = decode_chunk::<E>(&array, &indices, encoded, &options)?;
                            selection.owned_part(&array.chunk_subset(&indices)?, chunk)
                        })
                        .await?;
                    parts.send(vec![part]).await
                }
            },
            |parts: Vec<Part<E>>| copy_parts(&parts, out_subset, out),
        )
        .await;
    }

    for indices in chunks {
        let indices = indices.as_ref();
        let subset = array.chunk_subset(indices)?;
        if let Some(shards) = shards
            && let Some(inner) = selection.inner_chunks(shards, &subset)?
        {
            let decoder = Decoder::for_tasks(READ_CONCURRENCY);
            let parts = read_inner_chunks(array, shards, indices, inner, &selection, &decoder);
            copy_parts(&parts.await?, out_subset, out)?;
            continue;
        }
        let Some(encoded) = array
            .async_retrieve_encoded_chunk(indices)
            .await
            .map_err(ArrayError::StorageError)?
        else {
            continue;
        };
        if let Some(shards) = shards
            && let Some(decoder) =
                lone_shard_decoder::<E, S>(shards, &subset, encoded.len(), &selection)?
        {
            read_lone_shard(
                array, shards, indices, encoded, &selection, &decoder, out_subset, out,
            )
            .await?;
            continue;
        }
        let chunk = decode_chunk::<E>(array, indices, encoded, &options)?;
        selection.copy_into(&subset, &chunk, out)?;
    }
    Ok(())
}

/// Copy each of `parts` into `out`, the output for the box `out_subset`.
fn copy_parts<E: Clone>(
    parts: &[Part<E>],
    out_subset: &ArraySubset,
    out: &mut [E],
) -> Result<(), ArrayError> {
    parts
        .iter()
        .try_for_each(|part| part.copy_to(out_subset, out))
}

/// The decoder to read the shard `shard` (its box in the array), fetched in
/// `encoded` bytes, inner chunk by inner chunk with ([`read_lone_shard`]),
/// or `None` for zarrs to decode it whole on the calling thread: for a shard
/// that is the only chunk a read touches, every inner chunk of which
/// `selection` touches. It is read by inner chunk when its inner chunks are
/// large enough ([`decodes_by_inner_chunk`]) and [`LoneShard`] estimates that
/// to hold less.
///
/// A shard too small for the estimate to say so is told by its size alone,
/// before anything is counted or a decoder made (which asks the system for
/// its CPU count the first time), so a small read costs what it did.
fn lone_shard_decoder<E, S: ChunkSelection<E>>(
    shards: &Shards,
    shard: &ArraySubset,
    encoded: usize,
    selection: &S,
) -> Result<Option<Decoder>, ArrayError> {
    let whole = LoneShard::whole(saturating_bytes::<E>(shard.num_elements()), encoded);
    if whole <= LONE_SHARD_MARGIN
        || !decodes_by_inner_chunk::<E>(shards.inner_shape(), shards.min_inner_chunk_bytes())
    {
        return Ok(None);
    }
    let lone = LoneShard::new::<E, S>(shards, shard, encoded, selection)?;
    let decoder = Decoder::for_tasks(READ_CONCURRENCY);
    let by_inner_chunk = lone.reads_by_inner_chunk(decoder.slots(), decoder.most_parts_waiting());
    Ok(by_inner_chunk.then_some(decoder))
}

/// Copy what `selection` takes from the shard at `indices`, fetched as
/// `bytes`, into `out`, when [`lone_shard_decoder`] has it read inner chunk
/// by inner chunk (#210): as a read of several shards reads one
/// ([`send_inner_chunks`]), in a single chunk task, the parts copied into
/// `out` by the calling future.
#[expect(
    clippy::too_many_arguments,
    reason = "the read's array, shard, selection and output, passed through"
)]
async fn read_lone_shard<E, S>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: &Arc<Shards>,
    indices: &[u64],
    bytes: Bytes,
    selection: &Arc<S>,
    decoder: &Decoder,
    out_subset: &ArraySubset,
    out: &mut [E],
) -> Result<(), ArrayError>
where
    E: Clone + Send + 'static,
    Vec<E>: FromArrayBytes,
    S: ChunkSelection<E>,
{
    run_chunk_tasks(
        [bytes],
        1,
        |bytes, parts| {
            let (array, shards) = (Arc::clone(array), Arc::clone(shards));
            let (selection, decoder) = (Arc::clone(selection), decoder.clone());
            let indices = indices.to_vec();
            async move {
                send_inner_chunks(
                    &array, &shards, &indices, bytes, &selection, &decoder, &parts,
                )
                .await
            }
        },
        |parts: Vec<Part<E>>| copy_parts(&parts, out_subset, out),
    )
    .await
}

/// The sizes, in bytes, that decide how a shard is decoded that is the only
/// chunk a read touches, every inner chunk of which the read touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LoneShard {
    /// The shard, decoded (counted as `E`, a `String` as its own size).
    decoded: usize,
    /// The shard as fetched.
    encoded: usize,
    /// What the parts of its inner chunks hold: the elements the read takes
    /// from it, and of a pointwise read the row of each point, once in the
    /// part of every inner chunk that holds it ([`ChunkSelection::rows_in`]).
    held: usize,
    /// One inner chunk, decoded.
    inner: usize,
    /// How many inner chunks the shard has.
    count: usize,
    /// Whether the read is pointwise: its points may all lie in one inner
    /// chunk, so one batch may hold all of `held`.
    pointwise: bool,
    /// Whether an element owns memory these sizes do not count (the text of
    /// a `String`).
    owning: bool,
}

/// How much less, in bytes, a lone shard must be estimated to hold read inner
/// chunk by inner chunk than decoded whole to be read that way: room for what
/// the estimate leaves out, the decode runtime's threads, which a read of one
/// chunk otherwise never starts, and their allocator arenas. In one run of a
/// build that read every such shard by inner chunk, 1 MiB shards of 64 KiB
/// inner chunks peaked up to 1.8 MiB higher than decoded whole (#210).
const LONE_SHARD_MARGIN: usize = 2 << 20;

impl LoneShard {
    /// The sizes of a read of the shard `shard` (its box in the array),
    /// fetched in `encoded` bytes, of which `selection` takes every inner
    /// chunk.
    fn new<E, S: ChunkSelection<E>>(
        shards: &Shards,
        shard: &ArraySubset,
        encoded: usize,
        selection: &S,
    ) -> Result<Self, ArrayError> {
        let elements = shard.num_elements();
        let inner = inner_chunk_elements(shards.inner_shape());
        let rows = selection.rows_in(shards, shard)?;
        Ok(Self {
            decoded: saturating_bytes::<E>(elements),
            encoded,
            held: saturating_bytes::<E>(selection.selected_in(shard)?)
                .saturating_add(saturating_bytes::<usize>(rows)),
            inner: saturating_bytes::<E>(inner.get()),
            count: usize::try_from(elements / inner).unwrap_or(usize::MAX),
            pointwise: rows > 0,
            owning: std::mem::needs_drop::<E>(),
        })
    }

    /// What zarrs's whole decode holds at least: the decoded shard with the
    /// fetched one, then with its copy converted to `E`.
    fn whole(decoded: usize, encoded: usize) -> usize {
        decoded.saturating_add(decoded.max(encoded))
    }

    /// What a read of the shard inner chunk by inner chunk
    /// ([`send_inner_chunks`]) holds at most, `slots` inner chunks decoding
    /// at once and `waiting` batches decoded and not yet copied
    /// ([`Decoder::most_parts_waiting`]). Streamed ([`streams_batches`],
    /// asked with the most a batch holds, so that a shard estimated to stream
    /// does): the output, the fetched shard, the batches waiting and one
    /// decoded inner chunk a slot. Collected: the fetched shard and the
    /// parts, then the parts and the output, and two inner chunks a slot
    /// (decoded, and converted to `E`), which the decode threads' allocator
    /// arenas keep.
    fn by_inner_chunk(&self, slots: usize, waiting: usize) -> usize {
        let batch = decode_batch(self.count).get();
        let batch_held = if self.pointwise {
            self.held
        } else {
            self.held.min(self.inner.saturating_mul(batch))
        };
        let batches = self.count.div_ceil(batch);
        let decoding = slots.min(batches).saturating_mul(self.inner);
        if streams_batches(self.encoded, self.held, batch_held, waiting) {
            self.held
                .saturating_add(self.encoded)
                .saturating_add(batch_held.saturating_mul(waiting))
                .saturating_add(decoding)
        } else {
            self.held
                .saturating_add(self.encoded.max(self.held))
                .saturating_add(decoding.saturating_mul(2))
        }
    }

    /// Whether to read the shard inner chunk by inner chunk: when that is
    /// estimated to hold less than zarrs's whole decode by more than
    /// [`LONE_SHARD_MARGIN`]. An uncompressed shard the read takes nearly
    /// all of is not, nor is a shard of few inner chunks for the slots and
    /// the batches that wait; a compressed shard of many that streams, or a
    /// small share of one, is.
    ///
    /// Of strings, whose text the estimate leaves out, only a read of at most
    /// half the shard is: every 2nd and every 8th of 2,097,152 strings peaked
    /// lower by inner chunk than decoded whole, all but one of them higher.
    fn reads_by_inner_chunk(&self, slots: usize, waiting: usize) -> bool {
        if self.owning && self.held > self.decoded / 2 {
            return false;
        }
        self.by_inner_chunk(slots, waiting)
            .saturating_add(LONE_SHARD_MARGIN)
            < Self::whole(self.decoded, self.encoded)
    }
}

/// Read the inner chunks `inner` (by their indices within the shard) of the
/// shard at `shard_indices`, and return what `selection` takes from each.
///
/// The shard's index comes from `shards` ([`Shards::index`], one request the
/// first time). An inner chunk the index lists as never written, or every
/// inner chunk of a shard that was never written, is not fetched and keeps
/// the fill value. The byte ranges of the others are grouped into requests
/// with [`coalesce`], up to [`RANGE_CONCURRENCY`] of them in flight at once,
/// and each inner chunk is decoded on the decode runtime, where only its
/// selected elements are gathered. A request that finds the shard gone (it
/// was deleted after its index was read) makes the whole shard read as the
/// fill value, as zarr-python does.
async fn read_inner_chunks<E, S>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: &Arc<Shards>,
    shard_indices: &[u64],
    inner: Vec<Vec<u64>>,
    selection: &Arc<S>,
    decoder: &Decoder,
) -> Result<Vec<Part<E>>, ArrayError>
where
    E: Clone + Send + 'static,
    Vec<E>: FromArrayBytes,
    S: ChunkSelection<E>,
{
    let Some(index) = shards.index(array, shard_indices).await? else {
        return Ok(Vec::new());
    };
    let ranges = written_inner_chunks(array, shards, shard_indices, &index, inner)?;
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let options = inner_chunk_options(array, shards, ranges.len())?;
    let storage = crate::shards::storage(array).await?;
    let key = array.chunk_key(shard_indices);
    // `None` once a group finds the shard gone: then all of it reads as the
    // fill value, as zarr-python reads a shard that is not there.
    let parts: Option<Vec<Part<E>>> = futures::stream::iter(coalesce(ranges))
        .map(|group| {
            let (storage, key, options) = (&storage, &key, &options);
            async move {
                let length = group.end - group.start;
                let Some(bytes) = storage
                    .get_partial(key, ByteRange::FromStart(group.start, Some(length)))
                    .await?
                else {
                    return Ok(None);
                };
                if bytes.len() as u64 != length {
                    return Err(ArrayError::Other(format!(
                        "rustytree: asked {key} for {length} bytes at {}, got {}",
                        group.start,
                        bytes.len()
                    )));
                }
                // The members' offsets in the fetched bytes.
                let members = group
                    .members
                    .into_iter()
                    .map(|(subset, offset, length)| (subset, offset - group.start, length));
                let batches = inner_chunk_batches(&bytes, members, NonZeroUsize::MIN)?;
                // Freed with the last inner chunk decoded, as in a whole shard.
                drop(bytes);
                let batch_reads =
                    decode_inner_chunks(array, shards, batches, selection, decoder, options);
                futures::future::try_join_all(batch_reads)
                    .await
                    .map(|per_batch| Some(per_batch.into_iter().flatten().collect::<Vec<_>>()))
            }
        })
        .buffer_unordered(RANGE_CONCURRENCY)
        .try_fold(Some(Vec::new()), |parts, group| async move {
            Ok(parts.zip(group).map(|(mut parts, group)| {
                parts.extend(group);
                parts
            }))
        })
        .await?;
    Ok(parts.unwrap_or_default())
}

/// Read the shard at `shard_indices`, every inner chunk of which holds an
/// element `selection` selects, and send what `selection` takes from each
/// inner chunk to `parts`, as it is decoded.
///
/// The shard is fetched whole, with one request, as zarr-python fetches a
/// shard whose every inner chunk a read touches (`_is_total_shard`). When its
/// inner chunks are large enough ([`decodes_by_inner_chunk`] of
/// [`Shards::min_inner_chunk_bytes`]), its index is decoded from those bytes
/// and each inner chunk the index lists as written is decoded on the decode
/// runtime, in at most [`MAX_DECODE_TASKS_PER_SHARD`] batches, as
/// [`read_inner_chunks`] decodes the inner chunks it fetches, so the decoded
/// shard is never held whole (#193). A shard of smaller inner chunks is
/// decoded whole by zarrs on the decode runtime, as before #193; there, in
/// the same decode task, its index is first decoded and checked to hold only
/// byte ranges inside the shard ([`decode_checked`]: zarrs's decode panics on
/// one whose end overflows `u64`), and dropped before zarrs decodes the
/// shard, so no decoded index is held while the task waits for a decode slot
/// or while zarrs decodes. A shard that was never written, and an inner chunk
/// the index lists as never written, keep the fill value.
///
/// The batches go to `parts` one by one as each is decoded, or all together
/// once the last is, as [`streams_batches`] decides (#212). Either way the
/// fetched shard is freed once its last inner chunk is decoded.
async fn read_whole_shard<E, S>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: &Arc<Shards>,
    shard_indices: &[u64],
    selection: &Arc<S>,
    decoder: &Decoder,
    options: &Arc<CodecOptions>,
    parts: &Parts<Vec<Part<E>>>,
) -> Result<(), ArrayError>
where
    E: Clone + Send + 'static,
    Vec<E>: FromArrayBytes,
    S: ChunkSelection<E>,
{
    let Some(bytes) = array
        .async_retrieve_encoded_chunk(shard_indices)
        .await
        .map_err(ArrayError::StorageError)?
    else {
        return Ok(());
    };
    if decodes_by_inner_chunk::<E>(shards.inner_shape(), shards.min_inner_chunk_bytes()) {
        return send_inner_chunks(
            array,
            shards,
            shard_indices,
            bytes,
            selection,
            decoder,
            parts,
        )
        .await;
    }
    let array = Arc::clone(array);
    let indices = shard_indices.to_vec();
    let selection = Arc::clone(selection);
    let options = Arc::clone(options);
    let part = decoder
        .decode(move || {
            // `decode_chunk` checks the index before zarrs decodes the
            // shard (#210).
            let shard = decode_chunk::<E>(&array, &indices, bytes, &options)?;
            selection.owned_part(&array.chunk_subset(&indices)?, shard)
        })
        .await?;
    parts.send(vec![part]).await
}

/// Decode the shard at `shard_indices`, fetched as `bytes`, inner chunk by
/// inner chunk and send what `selection` takes from it to `parts`: how
/// [`read_whole_shard`] and [`read_lone_shard`] read a shard of large enough
/// inner chunks.
async fn send_inner_chunks<E, S>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: &Arc<Shards>,
    shard_indices: &[u64],
    bytes: Bytes,
    selection: &Arc<S>,
    decoder: &Decoder,
    parts: &Parts<Vec<Part<E>>>,
) -> Result<(), ArrayError>
where
    E: Clone + Send + 'static,
    Vec<E>: FromArrayBytes,
    S: ChunkSelection<E>,
{
    let ranges = {
        let index = shards.index_in(array, shard_indices, &bytes)?;
        written_inner_chunks(array, shards, shard_indices, &index, index.inner_chunks())?
    };
    if ranges.is_empty() {
        return Ok(());
    }
    let batch = decode_batch(ranges.len());
    let options = inner_chunk_options(array, shards, ranges.len().div_ceil(batch.get()))?;
    let batches = inner_chunk_batches(&bytes, ranges, batch)?;
    let (held, largest) = held_bytes::<E, S>(selection, &batches)?;
    let streams = streams_batches(bytes.len(), held, largest, decoder.most_parts_waiting());
    // From here only the inner chunks' slices keep the fetched shard, which
    // is freed once its last inner chunk is decoded, not when this read of it
    // ends.
    drop(bytes);
    let batch_reads = decode_inner_chunks(array, shards, batches, selection, decoder, &options);
    if streams {
        // In the order the batches finish.
        batch_reads
            .collect::<FuturesUnordered<_>>()
            .try_for_each(|batch| parts.send(batch))
            .await
    } else {
        // In order, as #208 collected them.
        let all = futures::future::try_join_all(batch_reads).await?;
        parts.send(all.into_iter().flatten().collect()).await
    }
}

/// Whether [`read_whole_shard`] sends a shard's decoded batches to the read
/// one by one as they are decoded (#212), rather than all together once the
/// last is decoded, as #208 did.
///
/// `encoded` is the fetched shard's size, `held` that of all its parts and
/// `batch` that of the largest batch's ([`held_bytes`]), and `waiting` the
/// most batches decoded and not yet copied while the shard streams
/// ([`Decoder::most_parts_waiting`]). Streaming saves
/// `held - min(encoded, held)`: collected, the parts and the fetched shard,
/// then the parts and the output (as large as the parts), are held at once.
/// It costs the batches that wait, which pile up when the calling thread
/// copies more slowly than the decode threads decode. An uncompressed shard,
/// or a small share of a compressed one, saves nothing and peaked higher
/// streamed (`docs/architecture.md`, *Memory*).
fn streams_batches(encoded: usize, held: usize, batch: usize, waiting: usize) -> bool {
    held.saturating_sub(encoded) > batch.saturating_mul(waiting)
}

/// What the parts of `batches` of inner chunks hold, in bytes counted as `E`:
/// all of them, and the largest batch's. Each inner chunk's part holds what
/// `selection` takes from its box. Saturates at `usize::MAX`.
fn held_bytes<E, S: ChunkSelection<E>>(
    selection: &S,
    batches: &[Vec<(ArraySubset, Bytes)>],
) -> Result<(usize, usize), ArrayError> {
    let (mut all, mut largest) = (0u64, 0u64);
    for batch in batches {
        let mut held = 0u64;
        for (subset, _) in batch {
            held = held.saturating_add(selection.selected_in(subset)?);
        }
        all = all.saturating_add(held);
        largest = largest.max(held);
    }
    Ok((saturating_bytes::<E>(all), saturating_bytes::<E>(largest)))
}

/// The bytes `elements` values of `E` take, or `usize::MAX` past it.
fn saturating_bytes<E>(elements: u64) -> usize {
    usize::try_from(elements).map_or(usize::MAX, |n| n.saturating_mul(size_of::<E>()))
}

/// The elements of an inner chunk of `inner_shape`, or `u64::MAX` past it.
fn inner_chunk_elements(inner_shape: &[NonZeroU64]) -> NonZeroU64 {
    inner_shape
        .iter()
        .fold(NonZeroU64::MIN, |n, len| n.saturating_mul(*len))
}

/// How many of a shard's `count` inner chunks [`read_whole_shard`] decodes
/// in one decode task: as few as keep the tasks at most
/// [`MAX_DECODE_TASKS_PER_SHARD`].
pub(crate) fn decode_batch(count: usize) -> NonZeroUsize {
    NonZeroUsize::new(count.div_ceil(MAX_DECODE_TASKS_PER_SHARD)).unwrap_or(NonZeroUsize::MIN)
}

/// The most decode tasks [`read_whole_shard`] makes of one shard: its inner
/// chunks are decoded in this many batches or fewer, however many there
/// are, so the tasks and futures in flight for a shard stay bounded (four
/// per decode slot at the cap of 16 slots, more per slot below it).
const MAX_DECODE_TASKS_PER_SHARD: usize = 64;

/// Whether a shard of inner chunks of `inner_shape`, every one of which a
/// read touches, is decoded inner chunk by inner chunk ([`read_whole_shard`]):
/// when an inner chunk holds at least `min_bytes` decoded, counted as `E` (a
/// `String` counts its own size, not its text).
fn decodes_by_inner_chunk<E>(inner_shape: &[NonZeroU64], min_bytes: usize) -> bool {
    saturating_bytes::<E>(inner_chunk_elements(inner_shape).get()) >= min_bytes
}

/// The inner chunks `inner` (by their indices within the shard) of the shard
/// at `shard_indices` that `index` lists as written, each with its box in the
/// array and its offset and length in the shard.
fn written_inner_chunks(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    shards: &Shards,
    shard_indices: &[u64],
    index: &ShardIndex,
    inner: impl IntoIterator<Item = Vec<u64>>,
) -> Result<Vec<(ArraySubset, u64, u64)>, ArrayError> {
    let origin = array.chunk_origin(shard_indices)?;
    let inner_shape: Vec<u64> = shards.inner_shape().iter().map(|n| n.get()).collect();
    let mut ranges = Vec::new();
    for indices in inner {
        if let Some((offset, length)) = index.range(&indices)? {
            let start = origin
                .iter()
                .zip(&indices)
                .zip(&inner_shape)
                .map(|((&o, &j), &len)| o + j * len)
                .collect();
            let subset = ArraySubset::new_with_start_shape(start, inner_shape.clone())?;
            ranges.push((subset, offset, length));
        }
    }
    Ok(ranges)
}

/// The codec options each of `count` inner chunks of one shard read is
/// decoded with: every inner chunk read is decoded at once, as zarrs splits
/// its concurrency target between the chunks of an array.
fn inner_chunk_options(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
    shards: &Shards,
    count: usize,
) -> Result<Arc<CodecOptions>, ArrayError> {
    let (_, options) = split_concurrency(
        array,
        shards.inner_codecs(),
        shards.inner_shape(),
        CodecOptions::default().concurrent_target(),
        count,
    )?;
    Ok(Arc::new(options))
}

/// The inner chunks `members` (each with its box in the array and its offset
/// and length in `bytes`) as slices of `bytes`, in order, in batches of
/// `batch` (the last one shorter). The slices share `bytes`'s buffer, which
/// stays until the last of them is dropped. An inner chunk that reaches past
/// `bytes` fails the read before any is decoded, as zarrs's own shard decode
/// fails it.
fn inner_chunk_batches(
    bytes: &Bytes,
    members: impl IntoIterator<Item = (ArraySubset, u64, u64)>,
    batch: NonZeroUsize,
) -> Result<Vec<Vec<(ArraySubset, Bytes)>>, ArrayError> {
    let encoded = members.into_iter().map(|(subset, offset, length)| {
        usize::try_from(offset)
            .ok()
            .zip(usize::try_from(length).ok())
            .and_then(|(start, length)| start.checked_add(length).map(|end| start..end))
            .filter(|range| range.end <= bytes.len())
            .map(|range| (subset, bytes.slice(range)))
            .ok_or_else(out_of_bounds)
    });
    in_batches(encoded, batch)
}

/// Decode `batches` of inner chunks ([`inner_chunk_batches`]) on the decode
/// runtime, a batch one inner chunk after the other in each decode task: one
/// future per batch, in order, of what `selection` takes from each of its
/// inner chunks. Each inner chunk is
/// dropped once its part is made, so a task holds one decoded inner chunk at
/// a time, and the fetched bytes go with the last slice of them decoded.
fn decode_inner_chunks<E, S>(
    array: &Arc<Array<dyn AsyncReadableListableStorageTraits>>,
    shards: &Arc<Shards>,
    batches: Vec<Vec<(ArraySubset, Bytes)>>,
    selection: &Arc<S>,
    decoder: &Decoder,
    options: &Arc<CodecOptions>,
) -> impl Iterator<Item = impl Future<Output = Result<Vec<Part<E>>, ArrayError>>>
where
    E: Clone + Send + 'static,
    Vec<E>: FromArrayBytes,
    S: ChunkSelection<E>,
{
    batches.into_iter().map(|members| {
        let array = Arc::clone(array);
        let shards = Arc::clone(shards);
        let options = Arc::clone(options);
        let selection = Arc::clone(selection);
        decoder.decode(move || {
            members
                .into_iter()
                .map(|(subset, encoded)| {
                    let chunk = decode_elements::<E>(
                        &array,
                        shards.inner_codecs(),
                        shards.inner_shape(),
                        Cow::Borrowed(&encoded),
                        &options,
                    )?;
                    selection.owned_part(&subset, chunk)
                })
                .collect::<Result<Vec<_>, ArrayError>>()
        })
    })
}

/// `items` in order, in batches of `batch`, the last one shorter when
/// `batch` does not divide their number, or the first error among them.
fn in_batches<T, Err>(
    items: impl IntoIterator<Item = Result<T, Err>>,
    batch: NonZeroUsize,
) -> Result<Vec<Vec<T>>, Err> {
    let mut batches: Vec<Vec<T>> = Vec::new();
    for item in items {
        match batches.last_mut() {
            Some(last) if last.len() < batch.get() => last.push(item?),
            _ => {
                let mut next = Vec::with_capacity(batch.get());
                next.push(item?);
                batches.push(next);
            }
        }
    }
    Ok(batches)
}

/// The elements of `chunk` (row-major over `chunk_subset`) that lie in
/// `subset`, row-major: the runs [`copy_overlap`] copies, gathered into a new
/// buffer. `subset` must lie inside `chunk_subset`.
fn gather_overlap<E: Clone>(
    chunk_subset: &ArraySubset,
    chunk: &[E],
    subset: &ArraySubset,
) -> Result<Vec<E>, ArrayError> {
    if subset.is_empty() {
        return Ok(Vec::new());
    }
    let runs = subset
        .relative_to(chunk_subset.start())?
        .contiguous_linearised_indices(chunk_subset.shape())
        .map_err(|err| indexer_error(&err))?;
    let run = runs.contiguous_elements_usize();
    let mut elements = Vec::with_capacity(subset.num_elements_usize());
    for start in run_starts(&runs, run) {
        elements.extend_from_slice(&chunk[start..start + run]);
    }
    Ok(elements)
}

/// One element holding the array's fill value, as `E`.
fn fill_element<E>(array: &Array<dyn AsyncReadableListableStorageTraits>) -> Result<E, ArrayError>
where
    Vec<E>: FromArrayBytes,
{
    let bytes = ArrayBytes::new_fill_value(array.data_type(), 1, array.fill_value())
        .map_err(CodecError::from)?;
    Vec::<E>::from_array_bytes(bytes, &[1], array.data_type())?
        .pop()
        .ok_or_else(|| {
            ArrayError::CodecError(CodecError::Other(
                "the fill value decoded to no element".to_owned(),
            ))
        })
}

/// Copy the overlap of a decoded chunk with the selection into the output.
///
/// `chunk` is the whole chunk `chunk_subset` (row-major, its full extent,
/// past the array edge for a ragged chunk); `out` is the selection `request`
/// (row-major). The overlap is copied in contiguous runs: zarrs's
/// `contiguous_linearised_indices` gives the runs of the overlap within each
/// buffer, and the copy steps through both at the shorter of the two run
/// lengths. Both are products of the overlap's trailing extents, so the
/// shorter divides the longer.
fn copy_overlap<E: Clone>(
    chunk_subset: &ArraySubset,
    chunk: &[E],
    request: &ArraySubset,
    out: &mut [E],
) -> Result<(), ArrayError> {
    for_each_overlap_run(chunk_subset, request, |s, d, run| {
        out[d..d + run].clone_from_slice(&chunk[s..s + run]);
    })
}

/// [`copy_overlap`] of a chunk that is not needed afterwards: its elements
/// are moved into `out`, which gets `chunk`'s elements in exchange, rather
/// than cloned (for a `String`, no allocation per element).
fn move_overlap<E>(
    chunk_subset: &ArraySubset,
    chunk: &mut [E],
    request: &ArraySubset,
    out: &mut [E],
) -> Result<(), ArrayError> {
    for_each_overlap_run(chunk_subset, request, |s, d, run| {
        out[d..d + run].swap_with_slice(&mut chunk[s..s + run]);
    })
}

/// Call `run_at(s, d, run)` for every run of `run` elements of the overlap
/// of `chunk_subset` (a chunk, row-major) and `request` (the output,
/// row-major): its start `s` in the chunk and `d` in the output.
fn for_each_overlap_run(
    chunk_subset: &ArraySubset,
    request: &ArraySubset,
    mut run_at: impl FnMut(usize, usize, usize),
) -> Result<(), ArrayError> {
    let overlap = chunk_subset.overlap(request)?;
    if overlap.is_empty() {
        return Ok(());
    }
    let src = overlap
        .relative_to(chunk_subset.start())?
        .contiguous_linearised_indices(chunk_subset.shape())
        .map_err(|err| indexer_error(&err))?;
    let dst = overlap
        .relative_to(request.start())?
        .contiguous_linearised_indices(request.shape())
        .map_err(|err| indexer_error(&err))?;
    let run = src
        .contiguous_elements_usize()
        .min(dst.contiguous_elements_usize());
    for (s, d) in run_starts(&src, run).zip(run_starts(&dst, run)) {
        run_at(s, d, run);
    }
    Ok(())
}

/// The start of every `run`-element piece of the runs in `indices`, in order.
/// `run` divides `indices`'s own run length.
fn run_starts(indices: &ContiguousLinearisedIndices, run: usize) -> impl Iterator<Item = usize> {
    let len = indices.contiguous_elements_usize();
    indices.iter().flat_map(move |(start, _)| {
        let start = usize::try_from(start).expect("a run start indexes an allocated buffer");
        (start..start + len).step_by(run)
    })
}

/// `contiguous_linearised_indices` fails only when the subset is outside the
/// shape it is linearised in, which `copy_overlap` rules out by construction.
fn indexer_error(err: &IndexerError) -> ArrayError {
    ArrayError::CodecError(CodecError::Other(err.to_string()))
}

#[pymethods]
impl ZarrsArrayHandle {
    /// The array's shape as a tuple of `int`.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.array.shape())
    }

    /// The array's chunk shape as a tuple of `int` (one per dimension); for a
    /// sharded array, the shard shape. Used by the Python entrypoint to
    /// populate `Variable.encoding["preferred_chunks"]`, which xarray reads
    /// when the user passes `chunks={}` to `xr.open_datatree` so dask gets
    /// the on-disk chunk shape rather than a single big chunk per array, and
    /// `["chunks"]`, which a sharded array then takes from its sharding codec
    /// instead (the inner chunk shape, as with `engine="zarr"`).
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

    /// Whether this handle keeps the shard indexes it reads for its life
    /// (its store cannot change while it is open: an icechunk session; even
    /// then not those of shards that can, #166) or reads them again on every
    /// read (#160). For tests and debugging.
    #[getter(_keeps_shard_indexes)]
    pub(crate) fn keeps_shard_indexes(&self) -> bool {
        matches!(self.contents, StoreContents::Snapshot(_))
    }

    /// The `NumPy` dtype the read materialises, which `RustyBackendArray` casts
    /// the returned buffer to. Equal to [`Self::dtype`] for every dtype (vlen
    /// `string` is declared and read as numpy-2 `StringDType`, as with
    /// `engine="zarr"`). See [`zarrs_dtype_read_numpy_str`].
    #[getter]
    fn read_dtype(&self) -> String {
        zarrs_dtype_read_numpy_str(self.array.data_type())
    }

    /// The array's codec setup as a JSON string of Zarr v3 array metadata,
    /// or `None` for Zarr v2 metadata (which the walk refuses before any
    /// handle is made). See [`codec_metadata_json`] for what it keeps. The
    /// Python entrypoint uses it as a cache key and has zarr-python parse
    /// each distinct string once to fill the codec keys of
    /// `Variable.encoding`.
    #[getter]
    fn codec_metadata(&self) -> PyResult<Option<String>> {
        match self.array.metadata() {
            ArrayMetadata::V3(metadata) => codec_metadata_json(metadata).map(Some).map_err(|err| {
                PyValueError::new_err(format!("codec metadata of {}: {err}", self.path))
            }),
            ArrayMetadata::V2(_) => Ok(None),
        }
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
        let state = rmp_serde::to_vec(&(spec.as_ref(), self.path.as_str())).map_err(|err| {
            PyValueError::new_err(format!(
                "rustytree: failed to serialise array handle: {err}"
            ))
        })?;
        let reconstructor = py
            .import("rustytree._rustytree")?
            .getattr("_reopen_array_handle")?;
        Ok((reconstructor, (PyBytes::new(py, &state),)))
    }

    /// Read a hyperrectangular slab of the array, or a stepped selection of
    /// one.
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
    /// `steps`, when given, holds one positive step per dimension: along
    /// dimension `i` the read selects `range(start_i, stop_i, steps[i])`, and
    /// fetches only the chunks that hold a selected position (see
    /// [`read_stepped_selection_with`]). Omitted, or all 1, it reads the slab
    /// exactly as without it. A negative step is the caller's to express as
    /// a positive one plus a reversal.
    ///
    /// `positions`, keyword-only, when given, holds one entry per dimension:
    /// `None`, or a contiguous 1-D `uint64` `NumPy` array of strictly
    /// increasing positions inside the dimension (#162), which stands in
    /// for `ranges[i]` and `steps[i]` (those are then only checked as any
    /// range is, not used). Along such a dimension the read selects those
    /// positions, and the result is every combination of one selected
    /// position per dimension (an outer, or orthogonal, selection). Only the
    /// chunks, and of a sharded array the inner chunks, that hold a selected
    /// position are fetched. Sorting, removing duplicates and the order the
    /// caller asked for are the caller's. An array of another dtype or byte
    /// order (`int64`, `>u8`) is refused by the argument conversion with a
    /// `TypeError`; `RustyBackendArray` always passes the native `uint64`
    /// view.
    ///
    /// `points`, keyword-only, when given, holds one entry per dimension:
    /// `None`, or a contiguous 1-D `uint64` `NumPy` array, all of one length
    /// `n`, of positions inside the dimension, in any order and with
    /// repeats (#176). Point `j` is the element at the `j`-th position of
    /// every such array (a pointwise, or vectorized, selection); its
    /// dimensions' `ranges` and `steps` are then only checked, not used, and
    /// none of them may also have `positions`. The result is `n` rows, one
    /// per point in order, each the outer selection of the other
    /// dimensions. Only the chunks, and of a sharded array the inner chunks,
    /// that hold a point are fetched (see [`read_points_output`]).
    ///
    /// Returns a 1-D `NumPy` array of length `prod(len(selected_i))`, where
    /// `selected_i` is `range(start_i, stop_i, step_i)` or `positions[i]`
    /// (times `n` over the point dimensions, which count once); the Python
    /// adapter (`RustyBackendArray`) reshapes to the requested shape.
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
    #[pyo3(signature = (ranges, steps=None, *, positions=None, points=None))]
    fn read_subset<'py>(
        &self,
        py: Python<'py>,
        ranges: Vec<(u64, u64)>,
        steps: Option<Vec<u64>>,
        positions: Option<Vec<Option<PyReadonlyArray1<'py, u64>>>>,
        points: Option<Vec<Option<PyReadonlyArray1<'py, u64>>>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if ranges.len() != self.array.dimensionality() {
            return Err(PyIndexError::new_err(format!(
                "expected {} ranges, got {}",
                self.array.dimensionality(),
                ranges.len()
            )));
        }
        let steps = steps.unwrap_or_else(|| vec![1; ranges.len()]);
        if steps.len() != ranges.len() {
            return Err(PyIndexError::new_err(format!(
                "expected {} steps, got {}",
                ranges.len(),
                steps.len()
            )));
        }
        if let Some(i) = steps.iter().position(|&step| step == 0) {
            return Err(PyValueError::new_err(format!(
                "steps[{i}] must be positive"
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
        let points = selection_points(shape, points, positions.as_deref())?;
        let axes = selection_axes(shape, &ranges, &steps, positions)?;
        let points = points.as_ref();

        // String-like dtypes (`string`, `fixed_length_utf32`) are handled ahead
        // of the numeric `for_each_supported_dtype!` macro (which is shared with
        // the eager-fetch path and stays numeric-only).
        if let Some(result) = self.read_string_subset(py, &axes, points)? {
            return Ok(result);
        }

        let array = self.array.clone();
        let shards = self.shards_for_read();
        let shards = shards.as_ref();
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
            let output = py.detach(|| -> PyResult<ReadOutput<T>> {
                runtime
                    .block_on(read_output::<T>(&array, shards, &axes, points))
                    .map_err(|err| read_failed(&err))
            })?;
            match output {
                ReadOutput::Elements(elements) => PyArray1::from_vec(py, elements).into_bound_py_any(py),
                // Every bit pattern of these dtypes is a value, so the decoded
                // bytes are viewed as `T` without a copy. A `bool` byte must be
                // 0 or 1, which the conversion below checks.
                ReadOutput::Bytes(bytes) if !array.data_type().is::<data_type::BoolDataType>() => {
                    PyArray1::from_vec(py, bytes).call_method1("view", (numpy::dtype::<T>(py),))
                }
                output @ ReadOutput::Bytes(_) => {
                    let elements = output
                        .into_elements(array.data_type())
                        .map_err(|err| read_failed(&err))?;
                    PyArray1::from_vec(py, elements).into_bound_py_any(py)
                }
            }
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

    // Release the GIL while rebuilding the store + reading `<path>/zarr.json`
    // over the network, matching `read_subset`.
    Ok(py.detach(|| reopen_handle(spec, &path))?)
}

/// Reopen the array at `path` of the store `spec` describes, as a handle:
/// [`reopen_array_handle`] without Python. The handle keeps shard indexes as
/// a handle opened on that store does: the store's kind is decided where it
/// is built ([`crate::store::WalkSource::contents`]).
pub(crate) fn reopen_handle(
    spec: ReopenSpec,
    path: &str,
) -> crate::error::Result<ZarrsArrayHandle> {
    let runtime = crate::runtime::handle();
    let (array, contents) = runtime.block_on(async {
        let source = crate::store::build_store_from_spec(&spec)?;
        let contents = source.contents();
        let (store, at) = crate::node_location::locate(&source.into_store(), path);
        let array = crate::walk::open_array(store, at, path, |err| {
            crate::error::RustytreeError::Other(format!(
                "rustytree: failed to reopen array {path:?} on worker: {err}"
            ))
        })
        .await?;
        Ok::<_, crate::error::RustytreeError>((Arc::new(array), contents))
    })?;
    Ok(ZarrsArrayHandle::new(
        array,
        path.to_string(),
        runtime.handle().clone(),
        Some(Arc::new(spec)),
        contents,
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
/// - `bytes` is declared `object`: `np.dtype("bytes")` is `|S0` (fixed-width,
///   zero itemsize), so passing the V3 name through would mislabel a vlen
///   binary array.
/// - variable-length `string` is declared numpy-2 `StringDType` (`"T"`), as
///   `engine="zarr"` declares it on xarray 2026.9. The Python backend also
///   sets `encoding["dtype"]` to it, which is what keeps xarray's
///   `Numpy2StringDTypeCoder` from converting the variable to `object`.
/// - `fixed_length_utf32` (numpy `<U…`) → `"<U{n}"`, fixed-width unicode with
///   `n` = the element capacity in code points — matching what `engine="zarr"`
///   materialises for that dtype (declared and read alike).
/// - Names we can't read and can't safely rename (`numpy.datetime64`, `r32`, …)
///   pass through and make `np.dtype()` raise `TypeError` at open. That loud
///   failure is intended.
pub(crate) fn zarrs_dtype_to_numpy_str(dtype: &DataType) -> String {
    if dtype.is::<data_type::BytesDataType>() {
        return "object".to_owned();
    }
    if dtype.is::<data_type::StringDataType>() {
        return "T".to_owned();
    }
    if let Some(utf32) = dtype.downcast_ref::<data_type::FixedLengthUTF32DataType>() {
        return format!("<U{}", utf32.capacity_code_points().get());
    }
    zarrs_dtype_zarr_name(dtype)
}

/// The `NumPy` dtype the *read* materialises — what `RustyBackendArray` casts the
/// returned buffer to (string-like reads come back from Rust as an `object`
/// array of `str`). It equals the declared [`zarrs_dtype_to_numpy_str`] for
/// every dtype; variable-length `string` reads as numpy-2 `StringDType`
/// (`"T"`), which is why the package floor is `numpy>=2.0`.
pub(crate) fn zarrs_dtype_read_numpy_str(dtype: &DataType) -> String {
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

/// The codec name zarr-python and zarrs give the sharding codec.
pub(crate) const SHARDING_CODEC: &str = "sharding_indexed";

/// The part of an array's metadata that decides its codec keys in xarray's
/// `encoding` (`compressors`, `filters`, `serializer`, `shards`,
/// `fill_value`, and `chunks` when sharded), as a JSON string of Zarr v3
/// array metadata that zarr-python's `ArrayV3Metadata.from_dict` accepts.
///
/// Attributes and dimension names are left out, the shape is zeroed and the
/// chunk grid is a placeholder ([`placeholder_chunk_grid`]). So arrays that
/// share a codec setup share one string, whatever their shape and chunks
/// (a sharded array on a `regular` grid also keeps its shard shape), and
/// zarr-python parses it once.
///
/// Map keys are not sorted: zarrs enables `serde_json`'s `preserve_order`, so the
/// top-level keys keep the order inserted here and each configuration keeps
/// the key order of the stored metadata. Two arrays whose metadata writes
/// the same configuration with its keys in a different order therefore get
/// two strings; both describe the same codecs, and the setup is parsed once
/// per string.
pub(crate) fn codec_metadata_json(metadata: &ArrayMetadataV3) -> serde_json::Result<String> {
    let mut out = serde_json::Map::new();
    out.insert("zarr_format".into(), 3.into());
    out.insert("node_type".into(), "array".into());
    out.insert("shape".into(), vec![0u64; metadata.shape.len()].into());
    out.insert(
        "data_type".into(),
        serde_json::to_value(&metadata.data_type)?,
    );
    out.insert("chunk_grid".into(), placeholder_chunk_grid(metadata)?);
    out.insert(
        "chunk_key_encoding".into(),
        named_object(&metadata.chunk_key_encoding)?,
    );
    out.insert(
        "fill_value".into(),
        serde_json::to_value(&metadata.fill_value)?,
    );
    out.insert("codecs".into(), named_objects(&metadata.codecs)?);
    if !metadata.storage_transformers.is_empty() {
        out.insert(
            "storage_transformers".into(),
            named_objects(&metadata.storage_transformers)?,
        );
    }
    serde_json::to_string(&out)
}

/// The `regular` chunk grid [`codec_metadata_json`] writes for an array,
/// whatever the array's own: one zarr-python parses without its
/// `array.rectilinear_chunks` switch, and every codec accepts.
///
/// - Not sharded: chunks of 1 along every dimension, as no codec key depends
///   on the grid.
/// - Sharded, on a `regular` grid: that grid, since zarr-python reads the
///   `shards` key from it.
/// - Sharded, on any other grid: the inner chunk shape of the sharding codec
///   (the outermost one, if they nest), a shard of one inner chunk. The
///   Python side replaces the `shards` that gives by the array's own shard
///   sizes (`VarMeta::chunk_sizes`).
fn placeholder_chunk_grid(metadata: &ArrayMetadataV3) -> serde_json::Result<serde_json::Value> {
    let sharding = metadata.codecs.iter().find(|c| c.name() == SHARDING_CODEC);
    if sharding.is_some() && metadata.chunk_grid.name() == "regular" {
        return named_object(&metadata.chunk_grid);
    }
    // zarrs builds no array whose sharding codec lacks a `chunk_shape`.
    let chunk_shape = sharding
        .and_then(|codec| codec.configuration()?.get("chunk_shape").cloned())
        .unwrap_or_else(|| vec![1u64; metadata.shape.len()].into());
    Ok(serde_json::json!({"name": "regular", "configuration": {"chunk_shape": chunk_shape}}))
}

/// `metadata` as a `{"name": ...}` object. zarrs writes an entry without a
/// configuration as its bare name (`"bytes"`), a short form the Zarr v3
/// spec allows and zarr-python's `ArrayV3Metadata.from_dict` refuses.
fn named_object(metadata: &MetadataV3) -> serde_json::Result<serde_json::Value> {
    match serde_json::to_value(metadata)? {
        serde_json::Value::String(name) => Ok(serde_json::json!({ "name": name })),
        other => Ok(other),
    }
}

/// [`named_object`] of each entry.
fn named_objects(metadata: &[MetadataV3]) -> serde_json::Result<serde_json::Value> {
    metadata
        .iter()
        .map(named_object)
        .collect::<serde_json::Result<Vec<_>>>()
        .map(serde_json::Value::Array)
}

#[cfg(test)]
mod tests {
    use super::{zarrs_dtype_read_numpy_str, zarrs_dtype_to_numpy_str};
    use crate::dtype_dispatch::for_each_supported_dtype;
    use zarrs::array::{ArraySubset, DataType, data_type};

    /// A subset from `(start, stop)` per axis.
    fn subset(ranges: &[(u64, u64)]) -> ArraySubset {
        let ranges: Vec<_> = ranges.iter().map(|&(start, stop)| start..stop).collect();
        ArraySubset::new_with_ranges(&ranges)
    }

    /// A [`LoneShard`] of `[decoded, encoded, held, inner chunk]` KiB.
    fn lone(kib: [usize; 4], pointwise: bool) -> super::LoneShard {
        let [decoded, encoded, held, inner] = kib.map(|n| n << 10);
        super::LoneShard {
            decoded,
            encoded,
            held,
            inner,
            count: decoded / inner,
            pointwise,
            owning: false,
        }
    }

    /// A shard of strings is read by inner chunk when the read takes at most
    /// half of it, and of numbers of the same sizes also past that.
    #[test]
    fn a_lone_shard_of_strings_is_read_by_inner_chunk_up_to_half() {
        let (slots, waiting) = (12, 17);
        for (held, strings, numbers) in [(24576, true, true), (24577, false, true)] {
            let numeric = lone([49152, 4096, held, 768], false);
            let owning = super::LoneShard {
                owning: true,
                ..numeric
            };
            assert_eq!(owning.reads_by_inner_chunk(slots, waiting), strings);
            assert_eq!(numeric.reads_by_inner_chunk(slots, waiting), numbers);
        }
    }

    /// A shard that is a read's only chunk is read inner chunk by inner chunk
    /// only when that is estimated to hold less than zarrs's whole decode of
    /// it, by more than the margin (#210): on the sizes of the measured
    /// stores (64 MiB zstd shards of 1 MiB inner chunks are stored in about
    /// 17.1 MiB, of 4 KiB in 27 MiB, an uncompressed shard in its size and
    /// 16 bytes an inner chunk), with 12 decode slots and 17 batches that can
    /// wait.
    #[test]
    fn a_lone_shard_is_read_by_inner_chunk_when_that_holds_less() {
        let (slots, waiting) = (12, 17);
        for (what, lone, by_inner_chunk) in [
            // Compressed, all but one element: streamed.
            (
                "zstd 64M/1M, all",
                lone([65536, 17510, 65535, 1024], false),
                true,
            ),
            (
                "zstd 64M/4K, all",
                lone([65536, 27578, 65535, 4], false),
                true,
            ),
            (
                "zstd 32M/512K, all",
                lone([32768, 8901, 32767, 512], false),
                true,
            ),
            // Uncompressed, all but one element: the shard and its parts.
            (
                "raw 64M/1M, all",
                lone([65536, 65537, 65535, 1024], false),
                false,
            ),
            (
                "raw 64M/4K, all",
                lone([65536, 65792, 65535, 4], false),
                false,
            ),
            (
                "raw 32M/512K, all",
                lone([32768, 32769, 32767, 512], false),
                false,
            ),
            // Uncompressed, every 2nd and every 8th element.
            (
                "raw 64M/1M, every 2nd",
                lone([65536, 65537, 32768, 1024], false),
                true,
            ),
            (
                "raw 32M/512K, every 2nd",
                lone([32768, 32769, 16384, 512], false),
                true,
            ),
            (
                "raw 64M/1M, every 8th",
                lone([65536, 65537, 8192, 1024], false),
                true,
            ),
            // Small shards stay with zarrs.
            (
                "zstd 1M/64K, every 8th",
                lone([1024, 308, 128, 64], false),
                false,
            ),
            ("raw 64K/4K, every 16th", lone([64, 65, 4, 4], false), false),
            // Points never stream: a point every 4th element, its row (8 B)
            // and element; and one in every element.
            (
                "raw 64M/1M, points",
                lone([65536, 65537, 49152, 1024], true),
                false,
            ),
            (
                "zstd 64M/1M, points",
                lone([65536, 17510, 196_608, 1024], true),
                false,
            ),
        ] {
            let estimate = lone.by_inner_chunk(slots, waiting);
            assert_eq!(
                lone.reads_by_inner_chunk(slots, waiting),
                by_inner_chunk,
                "{what}: {lone:?}, {estimate} against {}",
                super::LoneShard::whole(lone.decoded, lone.encoded)
            );
        }
    }

    /// A lone shard is read by inner chunk only when its estimate is below
    /// the whole decode's by more than the margin, not at it.
    #[test]
    fn a_lone_shard_at_the_margin_is_decoded_whole() {
        use super::{LONE_SHARD_MARGIN, LoneShard};
        let (slots, waiting) = (12, 17);
        // Uncompressed, 64 MiB of 1 MiB inner chunks, collected: the
        // estimate grows by a byte a byte held.
        let empty = lone([65536, 65536, 0, 1024], false);
        let held = LoneShard::whole(empty.decoded, empty.encoded)
            - LONE_SHARD_MARGIN
            - empty.by_inner_chunk(slots, waiting);
        let at = |held: usize| LoneShard { held, ..empty };
        assert!(!at(held).reads_by_inner_chunk(slots, waiting));
        assert!(at(held - 1).reads_by_inner_chunk(slots, waiting));
    }

    /// A shard's batches are sent one by one only when its parts outgrow the
    /// fetched shard by more than the batches that may wait (#212): never
    /// for an uncompressed shard, whose encoded size is its decoded size and
    /// its index, and for a compressed one only past that margin.
    #[test]
    fn a_shard_streams_its_batches_only_when_its_parts_outgrow_it_enough() {
        use super::streams_batches;
        const MIB: usize = 1 << 20;
        // 12 decode slots, 4 waiting in the channel and 1 being sent.
        let waiting = 17;
        // Uncompressed, 64 MiB of 1 MiB or of 4 KiB inner chunks (a batch of
        // 256 is 1 MiB), the index (16 bytes an inner chunk and a crc32c)
        // included in the fetched bytes.
        assert!(!streams_batches(64 * MIB + 1028, 64 * MIB, MIB, waiting));
        assert!(!streams_batches(64 * MIB + 262_148, 64 * MIB, MIB, waiting));
        // zstd, 64 MiB fetched as about 17 MiB: streamed, on any host.
        assert!(streams_batches(17 * MIB, 64 * MIB, MIB, waiting));
        assert!(streams_batches(17 * MIB, 64 * MIB, MIB, 4 + 1 + 16));
        // Exactly at the margin, collected; one byte past it, streamed.
        assert!(!streams_batches(47 * MIB, 64 * MIB, MIB, waiting));
        assert!(streams_batches(47 * MIB - 1, 64 * MIB, MIB, waiting));
        // Every 2nd element of that zstd shard: 32 MiB of parts in batches of
        // half a MiB, streamed; every 8th, 8 MiB, less than the fetched
        // shard, collected.
        assert!(streams_batches(17 * MIB, 32 * MIB, MIB / 2, waiting));
        assert!(!streams_batches(17 * MIB, 8 * MIB, MIB / 8, waiting));
        // A shard larger encoded than decoded, and a margin past `usize`.
        assert!(!streams_batches(2 * MIB, MIB, 1, waiting));
        assert!(!streams_batches(0, usize::MAX, usize::MAX, 2));
    }

    /// What the parts of each batch of inner chunks hold: what the selection
    /// takes from each inner chunk's box, counted as `E`.
    #[test]
    fn the_parts_of_inner_chunks_hold_what_the_selection_takes() {
        use super::{SteppedSelection, held_bytes};
        use crate::shards::AxisSelection;
        use zarrs_storage::Bytes;
        let inner = |start: u64| (subset(&[(start, start + 16)]), Bytes::new());
        // Inner chunks of 16 at 0, 16, 32 and the ragged 48 (the array ends
        // at 56), in batches of 2 and 1.
        let batches = vec![vec![inner(0), inner(16)], vec![inner(32)], vec![inner(48)]];
        let every = |step| SteppedSelection {
            axes: vec![AxisSelection::Stepped {
                start: 0,
                stop: 56,
                step,
            }],
            out_shape: vec![56_u64.div_ceil(step)],
            fill: 0_f32,
        };
        // Every element: 16 + 16, 16 and the 8 left of the ragged one.
        let held = held_bytes::<f32, _>(&every(1), &batches).expect("held");
        assert_eq!(held, (56 * 4, 32 * 4));
        // Every 4th: 4 + 4, 4 and 2.
        let held = held_bytes::<f32, _>(&every(4), &batches).expect("held");
        assert_eq!(held, (14 * 4, 8 * 4));
        // A cut of 10..40: 6 + 16, 8 and none of the last.
        let cut = super::CutSelection {
            request: subset(&[(10, 40)]),
            axes: vec![AxisSelection::range(10, 40)],
        };
        let held = held_bytes::<f32, _>(&cut, &batches).expect("held");
        assert_eq!(held, (30 * 4, 22 * 4));
    }

    /// The rule for a shard read whole (#208): decoded inner chunk by inner
    /// chunk when an inner chunk holds at least 4 KiB decoded, in at most 64
    /// tasks (batches) however many inner chunks there are.
    #[test]
    fn a_whole_shard_is_decoded_by_inner_chunk_when_they_are_large() {
        use super::{decode_batch, decodes_by_inner_chunk, in_batches};
        use crate::shards::MIN_INNER_CHUNK_BYTES;
        use std::convert::Infallible;
        use std::num::NonZeroU64;
        let shape = |dims: &[u64]| -> Vec<NonZeroU64> {
            dims.iter()
                .map(|&n| NonZeroU64::new(n).expect("nonzero"))
                .collect()
        };
        assert!(decodes_by_inner_chunk::<f32>(
            &shape(&[1, 1024]),
            MIN_INNER_CHUNK_BYTES
        ));
        assert!(!decodes_by_inner_chunk::<f32>(
            &shape(&[1, 1023]),
            MIN_INNER_CHUNK_BYTES
        ));
        assert!(!decodes_by_inner_chunk::<i64>(
            &shape(&[1]),
            MIN_INNER_CHUNK_BYTES
        ));
        // A `String` counts as its own 24 bytes.
        assert!(decodes_by_inner_chunk::<String>(
            &shape(&[171]),
            MIN_INNER_CHUNK_BYTES
        ));
        assert!(!decodes_by_inner_chunk::<String>(
            &shape(&[170]),
            MIN_INNER_CHUNK_BYTES
        ));
        // Too many elements to count: large.
        assert!(decodes_by_inner_chunk::<u8>(
            &shape(&[u64::MAX, 2]),
            MIN_INNER_CHUNK_BYTES
        ));
        for (count, batch, tasks) in [
            (1, 1, 1),
            (64, 1, 64),
            (65, 2, 33),
            (200, 4, 50),
            (16_384, 256, 64),
            (100_000, 1563, 64),
        ] {
            let got = decode_batch(count);
            let batches = in_batches((0..count).map(Ok::<_, Infallible>), got).expect("no error");
            assert_eq!((got.get(), batches.len()), (batch, tasks), "{count}");
            // Full batches, the last one holding the rest, in order.
            let (last, full) = batches.split_last().expect("a batch");
            assert!(full.iter().all(|b| b.len() == batch), "{count}");
            assert_eq!(last.len(), count - batch * full.len(), "{count}");
            assert!(batches.concat().into_iter().eq(0..count), "{count}");
        }
    }

    /// `in_batches` keeps the items' order, makes every batch full but the
    /// last, and returns the first error, whichever batch it falls in.
    #[test]
    fn in_batches_keeps_order_and_returns_the_first_error() {
        use super::in_batches;
        use std::convert::Infallible;
        use std::num::NonZeroUsize;
        let three = NonZeroUsize::new(3).expect("3");
        assert_eq!(
            in_batches((1..=7).map(Ok::<_, Infallible>), three).expect("no error"),
            vec![vec![1, 2, 3], vec![4, 5, 6], vec![7]]
        );
        assert_eq!(
            in_batches(std::iter::empty::<Result<u8, Infallible>>(), three).expect("no error"),
            Vec::<Vec<u8>>::new()
        );
        assert_eq!(
            in_batches([Ok(1), Ok(2), Ok(3), Ok(4), Err("e"), Err("f")], three),
            Err("e")
        );
    }

    /// `copy_overlap`: the run-wise copy of a chunk's overlap with the
    /// selection (it replaced `slice_nd`, #69).
    mod copy_overlap {
        use super::super::copy_overlap;
        use super::subset;

        fn copied(chunk: &[(u64, u64)], request: &[(u64, u64)]) -> Vec<i32> {
            let chunk = subset(chunk);
            let request = subset(request);
            let values: Vec<i32> =
                (0..i32::try_from(chunk.num_elements()).expect("small")).collect();
            let mut out = vec![-1; request.num_elements_usize()];
            copy_overlap(&chunk, &values, &request, &mut out).expect("copy");
            out
        }

        /// A sub-rectangle inside the chunk, 2-D and 3-D (the strides
        /// beyond 2-D that the old per-element walk computed by hand).
        #[test]
        fn copies_a_subrectangle_inside_the_chunk() {
            assert_eq!(
                copied(&[(0, 3), (0, 4)], &[(1, 3), (1, 3)]),
                vec![5, 6, 9, 10]
            );
            assert_eq!(
                copied(&[(0, 2), (0, 3), (0, 4)], &[(1, 2), (1, 3), (1, 3)]),
                vec![17, 18, 21, 22]
            );
        }

        /// The chunk covers only part of the selection: the rest of the
        /// output is left as it was (the fill value, in `read_selection`).
        #[test]
        fn copies_only_the_overlap_and_leaves_the_rest() {
            // Chunk rows 2..4, cols 0..2 holds [[0, 1], [2, 3]]; the selection
            // is rows 1..4, cols 1..3, so it overlaps the chunk's column 1.
            assert_eq!(
                copied(&[(2, 4), (0, 2)], &[(1, 4), (1, 3)]),
                vec![-1, -1, 1, -1, 3, -1]
            );
        }

        /// The overlap is one run in the chunk (the whole chunk) but two in
        /// the wider selection, so the copy steps at the shorter run.
        #[test]
        fn steps_at_the_shorter_of_the_two_run_lengths() {
            assert_eq!(
                copied(&[(0, 2), (0, 3)], &[(0, 2), (0, 5)]),
                vec![0, 1, 2, -1, -1, 3, 4, 5, -1, -1]
            );
            // And the other way round: two runs in the chunk, one in the
            // selection.
            assert_eq!(
                copied(&[(0, 2), (0, 5)], &[(0, 2), (1, 4)]),
                vec![1, 2, 3, 6, 7, 8]
            );
        }

        /// A ragged chunk extends past the array; only the part inside the
        /// selection is copied.
        #[test]
        fn copies_the_in_bounds_part_of_a_ragged_chunk() {
            assert_eq!(copied(&[(4, 8)], &[(3, 6)]), vec![-1, 0, 1]);
        }

        #[test]
        fn copies_a_zero_d_chunk() {
            assert_eq!(copied(&[], &[]), vec![0]);
        }

        #[test]
        fn leaves_the_output_alone_when_nothing_overlaps() {
            assert_eq!(copied(&[(0, 2)], &[(4, 6)]), vec![-1, -1]);
        }

        /// The #65 arrangement: an empty selection at the array bound (shape
        /// 13, chunks 4, `[13:13]`) against the ragged last chunk. zarrs's
        /// `contiguous_linearised_indices` rejects an empty subset at the
        /// bound, so the copy must return before asking for it (#69). It
        /// never gets here from `read_selection`, which answers an empty
        /// selection first; this pins the copy's own totality.
        #[test]
        fn copies_nothing_for_an_empty_selection_at_the_array_bound() {
            assert_eq!(copied(&[(12, 16)], &[(13, 13)]), Vec::<i32>::new());
            assert_eq!(
                copied(&[(0, 2), (4, 8)], &[(0, 2), (5, 5)]),
                Vec::<i32>::new()
            );
        }
    }

    /// What `read_whole_shard` sends of a shard decoded by inner chunk, as
    /// `streams_batches` decides (#212), and that every element arrives.
    mod whole_shard_sends {
        use std::sync::Arc;

        use zarrs::array::{Array, ArrayMetadata, CodecOptions};
        use zarrs_storage::AsyncReadableListableStorageTraits;
        use zarrs_storage::store::AsyncMemoryStore;

        use super::super::{Part, SteppedSelection, read_whole_shard};
        use super::subset;
        use crate::chunk_tasks::{Decoder, READ_CONCURRENCY, run_chunk_tasks};
        use crate::shards::{AxisSelection, Shards};

        /// One shard of 64 inner chunks of 1024 `int32` (4 KiB each: decoded
        /// by inner chunk, one inner chunk a batch).
        const LEN: u64 = 64 * 1024;

        const RAW: &str = r#"[{"name": "bytes", "configuration": {"endian": "little"}}]"#;
        const ZSTD: &str = r#"[{"name": "bytes", "configuration": {"endian": "little"}},
                               {"name": "zstd", "configuration": {"level": 1, "checksum": false}}]"#;

        /// The sizes of the values `read_whole_shard` sends for the shard,
        /// stored with the inner codecs `inner_codecs` (JSON), when every
        /// `step`th element is read, in the order they arrive, after
        /// checking every element read.
        fn sent(inner_codecs: &str, step: u64) -> Vec<usize> {
            let metadata: ArrayMetadata = serde_json::from_str(&format!(
                r#"{{"zarr_format": 3, "node_type": "array", "shape": [{LEN}],
                    "data_type": "int32",
                    "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [{LEN}]}}}},
                    "chunk_key_encoding": {{"name": "default"}},
                    "fill_value": -1,
                    "codecs": [{{"name": "sharding_indexed", "configuration": {{
                        "chunk_shape": [1024],
                        "codecs": {inner_codecs},
                        "index_codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}},
                                         {{"name": "crc32c"}}],
                        "index_location": "end"}}}}]}}"#
            ))
            .expect("valid array metadata");
            let values: Vec<i32> = (0..LEN)
                .map(|i| i32::try_from(i % 100).expect("small"))
                .collect();
            let expected: Vec<i32> = values
                .iter()
                .step_by(usize::try_from(step).expect("small"))
                .copied()
                .collect();
            crate::runtime::handle().block_on(async {
                let memory = Arc::new(AsyncMemoryStore::new());
                let written =
                    Array::new_with_metadata(memory.clone(), "/a", metadata).expect("array");
                written.async_store_metadata().await.expect("metadata");
                written
                    .async_store_chunk(&[0], values)
                    .await
                    .expect("shard");
                let store: Arc<dyn AsyncReadableListableStorageTraits> = memory;
                let array = Arc::new(Array::async_open(store, "/a").await.expect("open"));
                let shards = Arc::new(Shards::new(array.as_ref()).expect("sharded"));
                let request = subset(&[(0, expected.len() as u64)]);
                let selection = Arc::new(SteppedSelection {
                    axes: vec![AxisSelection::Stepped {
                        start: 0,
                        stop: LEN,
                        step,
                    }],
                    out_shape: request.shape().to_vec(),
                    fill: -1,
                });
                let decoder = Decoder::for_tasks(READ_CONCURRENCY);
                let options = Arc::new(CodecOptions::default());
                let mut out = vec![0_i32; expected.len()];
                let mut sizes = Vec::new();
                run_chunk_tasks(
                    [[0_u64]],
                    1,
                    |indices, parts| {
                        let (array, shards, selection, decoder, options) = (
                            Arc::clone(&array),
                            Arc::clone(&shards),
                            Arc::clone(&selection),
                            decoder.clone(),
                            Arc::clone(&options),
                        );
                        async move {
                            read_whole_shard(
                                &array, &shards, &indices, &selection, &decoder, &options, &parts,
                            )
                            .await
                        }
                    },
                    |parts: Vec<Part<i32>>| {
                        sizes.push(parts.len());
                        parts
                            .iter()
                            .try_for_each(|part| part.copy_to(&request, &mut out))
                    },
                )
                .await
                .expect("read");
                assert_eq!(out, expected, "{inner_codecs} by {step}");
                sizes
            })
        }

        #[test]
        fn an_uncompressed_shard_is_sent_whole() {
            assert_eq!(sent(RAW, 1), vec![64]);
        }

        /// zstd stores the shard's 256 KiB in about 12 KiB, less by far than
        /// what the parts of a read of all of it or of every 2nd element
        /// hold beyond the at most 21 batches that may wait.
        #[test]
        fn a_compressed_shard_is_sent_batch_by_batch() {
            assert_eq!(sent(ZSTD, 1), vec![1; 64]);
            assert_eq!(sent(ZSTD, 2), vec![1; 64]);
        }

        /// Every 64th element of that shard: parts of 4 KiB in all, less
        /// than the fetched shard, so streaming would save nothing.
        #[test]
        fn a_small_share_of_a_compressed_shard_is_sent_whole() {
            assert_eq!(sent(ZSTD, 64), vec![64]);
        }
    }

    /// `CutSelection::owned_part` (#193): a decoded chunk that lies wholly
    /// inside the request becomes its part as it is; any other chunk gives
    /// its overlap with the request, gathered into a new buffer.
    mod cut_parts {
        use super::super::{AxisSelection, ChunkSelection, CutSelection};
        use super::subset;
        use zarrs::array::ArraySubset;

        /// The request rows 0..4 and columns 0..6.
        fn selection() -> CutSelection {
            CutSelection {
                request: subset(&[(0, 4), (0, 6)]),
                axes: vec![AxisSelection::range(0, 4), AxisSelection::range(0, 6)],
            }
        }

        /// Copy `chunk`'s part into an output of the request, `-1` elsewhere.
        fn copied(chunk_subset: &ArraySubset, chunk: Vec<i32>) -> (Vec<i32>, bool, ArraySubset) {
            let at = chunk.as_ptr();
            let selection = selection();
            let part = selection.owned_part(chunk_subset, chunk).expect("part");
            let kept = std::ptr::eq(part.elements.as_ptr(), at);
            let mut out = vec![-1; 24];
            part.copy_to(&selection.request, &mut out).expect("copy");
            (out, kept, part.place)
        }

        #[test]
        fn a_chunk_inside_the_request_is_its_own_part() {
            let chunk = subset(&[(2, 4), (3, 6)]);
            let (out, kept, place) = copied(&chunk, (0..6).collect());
            assert!(kept, "the chunk's own buffer");
            assert_eq!(place, chunk);
            let mut expected = vec![-1; 24];
            expected[15..18].copy_from_slice(&[0, 1, 2]);
            expected[21..24].copy_from_slice(&[3, 4, 5]);
            assert_eq!(out, expected);
        }

        /// A chunk that runs past the request (here past its last row, as a
        /// ragged edge chunk or a chunk cut by the selection does) is
        /// gathered.
        #[test]
        fn a_chunk_across_the_request_gives_its_overlap() {
            let chunk = subset(&[(2, 6), (0, 3)]);
            let (out, kept, place) = copied(&chunk, (0..12).collect());
            assert!(!kept, "a new buffer of the overlap");
            assert_eq!(place, subset(&[(2, 4), (0, 3)]));
            let mut expected = vec![-1; 24];
            expected[12..15].copy_from_slice(&[0, 1, 2]);
            expected[18..21].copy_from_slice(&[3, 4, 5]);
            assert_eq!(out, expected);
        }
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
            // through: `bytes` is declared `object`.
            (data_type::bytes(), "object"),
            // vlen `string` is declared numpy-2 `StringDType`, as
            // `engine="zarr"` declares it.
            (data_type::string(), "T"),
            // Readable-name-only fallthrough that numpy does accept.
            (data_type::float16(), "float16"),
        ] {
            assert_eq!(zarrs_dtype_to_numpy_str(&dtype), expected);
            // Every dtype reads as the dtype it is declared.
            assert_eq!(zarrs_dtype_read_numpy_str(&dtype), expected);
        }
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

        use super::super::{
            ReadOutput, read_selection, read_selection_output, read_stepped_selection,
        };
        use crate::test_support::unique_temp_dir;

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
        ) -> Arc<Array<dyn AsyncReadableListableStorageTraits>> {
            Arc::new(Array::async_open(store, "/dbz").await.expect("open array"))
        }

        /// The issue: icechunk reports a missing chunk read in part as
        /// `ChunkNotFound`, so every selection touching an unwritten ragged
        /// edge chunk raised. Each must read the fill value instead.
        #[test]
        fn icechunk_reads_unwritten_chunks_as_fill_value() {
            let tmp = unique_temp_dir("unwritten-chunks-icechunk");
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
                // Every kind of empty selection: at the start, inside, at the
                // array bound (past the last chunk's in-bounds part), on each
                // axis and on both.
                for empty in [
                    [(0, 0), (0, 5)],
                    [(2, 2), (0, 5)],
                    [(7, 7), (0, 5)],
                    [(0, 7), (0, 0)],
                    [(1, 6), (3, 3)],
                    [(0, 7), (5, 5)],
                    [(7, 7), (5, 5)],
                ] {
                    store.reset();
                    let actual = read_selection::<f64>(&array, &empty).await.expect("read");
                    assert_eq!(actual, [] as [f64; 0], "{empty:?}");
                    assert_eq!(store.reads(), 0, "{empty:?} must not reach the store");
                }
            });
        }

        /// A read of exactly one whole chunk returns the bytes its codecs
        /// decoded (the fill value for an unwritten chunk), with no
        /// conversion into a `Vec<f64>` (#179). A read of all of a ragged
        /// edge chunk that lies inside the array covers only part of the
        /// chunk's shape, so it is not a whole-chunk read and is assembled
        /// element by element as before.
        #[test]
        fn one_whole_chunk_comes_back_as_its_decoded_bytes() {
            crate::runtime::handle().block_on(async {
                let store = Arc::new(AsyncMemoryStore::new());
                populate(store.clone()).await;
                let array = open(store).await;
                // The written chunk (0, 0) and the unwritten chunk (1, 1).
                for selection in [[(0, 3), (0, 2)], [(3, 6), (2, 4)]] {
                    let output = read_selection_output::<f64>(&array, None, &selection)
                        .await
                        .expect("read");
                    let ReadOutput::Bytes(bytes) = output else {
                        panic!("{selection:?}: not returned as decoded bytes");
                    };
                    let expected: Vec<u8> = expected(selection)
                        .iter()
                        .flat_map(|value| value.to_ne_bytes())
                        .collect();
                    assert_eq!(bytes, expected, "{selection:?}");
                }
                // The written ragged corner chunk (2, 2): one row and one
                // column of its 3 x 2.
                let corner = [(6, 7), (4, 5)];
                let output = read_selection_output::<f64>(&array, None, &corner)
                    .await
                    .expect("read");
                let ReadOutput::Elements(elements) = output else {
                    panic!("a ragged edge chunk was read as a whole chunk");
                };
                assert_same(&elements, &expected(corner), "ragged corner");
            });
        }

        /// A selection as `(start, stop)` per axis.
        type Selection = [(u64, u64); 2];

        /// Stepped selections as `(start, stop)` and a step per axis (#118):
        /// a step on either axis and on both, with and without the ends, and
        /// a step larger than the axis.
        const STEPPED: [(Selection, [u64; 2]); 9] = [
            ([(0, 7), (0, 5)], [2, 1]),
            ([(0, 7), (0, 5)], [1, 2]),
            ([(0, 7), (0, 5)], [3, 3]),
            ([(1, 7), (0, 5)], [5, 4]), // rows 1, 6; columns 0, 4
            ([(0, 7), (1, 5)], [7, 3]), // row 0; columns 1, 4
            ([(2, 7), (0, 5)], [4, 1]), // rows 2, 6
            ([(0, 7), (0, 5)], [6, 4]), // the four corners
            ([(4, 5), (1, 4)], [3, 2]), // row 4; columns 1, 3
            ([(6, 7), (0, 5)], [2, 2]), // the ragged last row
        ];

        /// The positions `range(start, stop, step)` of each axis.
        fn positions(selection: [(u64, u64); 2], steps: [u64; 2]) -> [Vec<usize>; 2] {
            [0, 1].map(|axis| {
                let (start, stop) = selection[axis];
                (start..stop)
                    .step_by(usize::try_from(steps[axis]).expect("fits"))
                    .map(|p| usize::try_from(p).expect("fits"))
                    .collect()
            })
        }

        fn expected_stepped(selection: [(u64, u64); 2], steps: [u64; 2]) -> Vec<f64> {
            let full = &expected_full();
            let [rows, cols] = positions(selection, steps);
            rows.iter()
                .flat_map(|&r| cols.iter().map(move |&c| full[r * SHAPE[1] + c]))
                .collect()
        }

        /// The chunks that hold a selected position, counted directly.
        fn chunks_holding(selection: [(u64, u64); 2], steps: [u64; 2]) -> usize {
            let [rows, cols] = positions(selection, steps);
            let chunks: std::collections::BTreeSet<_> = rows
                .iter()
                .flat_map(|&r| cols.iter().map(move |&c| (r / CHUNK[0], c / CHUNK[1])))
                .collect();
            chunks.len()
        }

        /// A stepped read returns the selected positions, fetches exactly the
        /// chunks that hold one (an unwritten chunk is a request that finds
        /// nothing and reads as the fill value), and none for an empty
        /// selection. All steps 1 is the plain read.
        #[test]
        fn stepped_reads_fetch_only_the_chunks_holding_a_selected_position() {
            crate::runtime::handle().block_on(async {
                let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
                    AsyncMemoryStore::new(),
                )));
                populate(store.clone()).await;
                let array = open(store.clone()).await;
                for (selection, steps) in STEPPED {
                    store.reset();
                    let actual = read_stepped_selection::<f64>(&array, &selection, &steps)
                        .await
                        .expect("read");
                    let what = format!("{selection:?} by {steps:?}");
                    assert_same(&actual, &expected_stepped(selection, steps), &what);
                    assert_eq!(store.reads(), chunks_holding(selection, steps), "{what}");
                }
                // Rows 1 and 6 by columns 0 and 4 lie in four of the nine
                // chunks: the chunks between them are skipped.
                assert_eq!(chunks_holding([(1, 7), (0, 5)], [5, 4]), 4);
                for (selection, chunks_touched) in
                    SELECTIONS.into_iter().zip([1, 9, 1, 3, 3, 1, 9, 1])
                {
                    store.reset();
                    let actual = read_stepped_selection::<f64>(&array, &selection, &[1, 1])
                        .await
                        .expect("read");
                    assert_same(&actual, &expected(selection), &format!("{selection:?}"));
                    assert_eq!(store.reads(), chunks_touched, "{selection:?}");
                }
                for (empty, steps) in [
                    ([(3, 3), (0, 5)], [2, 1]),
                    ([(0, 7), (5, 5)], [1, 3]),
                    ([(7, 7), (5, 5)], [2, 2]),
                ] {
                    store.reset();
                    let actual = read_stepped_selection::<f64>(&array, &empty, &steps)
                        .await
                        .expect("read");
                    assert_eq!(actual, [] as [f64; 0], "{empty:?}");
                    assert_eq!(store.reads(), 0, "{empty:?} must not reach the store");
                }
            });
        }

        /// The same stepped selections on icechunk, where an unwritten chunk
        /// is the case that raised in #66.
        #[test]
        fn icechunk_stepped_reads_unwritten_chunks_as_fill_value() {
            let tmp = unique_temp_dir("unwritten-chunks-icechunk-stepped");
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
                for (selection, steps) in STEPPED {
                    let what = format!("{selection:?} by {steps:?}");
                    let actual = read_stepped_selection::<f64>(&array, &selection, &steps)
                        .await
                        .unwrap_or_else(|err| panic!("{what}: {err}"));
                    assert_same(&actual, &expected_stepped(selection, steps), &what);
                }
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
                let array = Arc::new(Array::async_open(store, "/s").await.expect("open array"));
                assert_eq!(
                    read_selection::<i32>(&array, &[]).await.expect("read"),
                    vec![-7]
                );
            });
        }
    }

    /// `read_stepped_selection` on fully written arrays (#118): the chunks it
    /// fetches, by count, and the values it copies, against a direct walk of
    /// the selected positions.
    mod stepped {
        use std::sync::Arc;

        use zarrs::array::{Array, ArrayCreateError, ArrayMetadata};
        use zarrs_storage::storage_adapter::performance_metrics::PerformanceMetricsStorageAdapter;
        use zarrs_storage::store::AsyncMemoryStore;
        use zarrs_storage::{
            AsyncReadableListableStorageTraits, AsyncReadableWritableListableStorageTraits,
        };

        use super::super::{
            AxisGrid, AxisSelection, ChunkSelection, Pick, PointSelection, Points, Source,
            copy_stepped, read_axes, read_points_output, read_stepped_selection, stepped_axes,
        };
        use super::subset;
        use crate::positions::Positions;
        use crate::shards::Shards;

        type Counted = PerformanceMetricsStorageAdapter<AsyncMemoryStore>;

        fn as_usize(n: u64) -> usize {
            usize::try_from(n).expect("small")
        }

        /// An `int32` array holding its own row-major linear index, written
        /// whole, in a memory store that counts its requests.
        async fn array(
            shape: &[u64],
            chunks: &[u64],
        ) -> (
            Arc<Counted>,
            Arc<Array<dyn AsyncReadableListableStorageTraits>>,
        ) {
            array_on_grid(
                shape,
                &format!(
                    r#"{{"name": "regular", "configuration": {{"chunk_shape": {chunks:?}}}}}"#
                ),
            )
            .await
        }

        /// The metadata of an int32 array of `shape` on `chunk_grid` (JSON).
        fn metadata_on(shape: &[u64], chunk_grid: &str) -> ArrayMetadata {
            serde_json::from_str(&format!(
                r#"{{"zarr_format": 3, "node_type": "array", "shape": {shape:?},
                    "data_type": "int32",
                    "chunk_grid": {chunk_grid},
                    "chunk_key_encoding": {{"name": "default"}},
                    "fill_value": -1,
                    "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}]}}"#,
            ))
            .expect("valid array metadata")
        }

        /// [`array`] on the chunk grid of the metadata `grid`.
        async fn array_on_grid(
            shape: &[u64],
            grid: &str,
        ) -> (
            Arc<Counted>,
            Arc<Array<dyn AsyncReadableListableStorageTraits>>,
        ) {
            let store = Arc::new(PerformanceMetricsStorageAdapter::new(Arc::new(
                AsyncMemoryStore::new(),
            )));
            let writable: Arc<dyn AsyncReadableWritableListableStorageTraits> = store.clone();
            let array = Array::new_with_metadata(writable, "/a", metadata_on(shape, grid))
                .expect("create array");
            array
                .async_store_metadata()
                .await
                .expect("store array metadata");
            let len: u64 = shape.iter().product();
            let values: Vec<i32> = (0..i32::try_from(len).expect("small")).collect();
            array
                .async_store_array_subset(&array.subset_all(), values)
                .await
                .expect("store values");
            let readable: Arc<dyn AsyncReadableListableStorageTraits> = store.clone();
            let array = Array::async_open(readable, "/a").await.expect("open array");
            (store, Arc::new(array))
        }

        /// The selected positions' linear indices, which are their values.
        fn expected(shape: &[u64], ranges: &[(u64, u64)], steps: &[u64]) -> Vec<i32> {
            expected_axes(shape, &stepped_axes(ranges, steps))
        }

        /// The values of `array(shape, ..)` that `axes` selects: each element
        /// holds its own row-major index.
        fn expected_axes(shape: &[u64], axes: &[AxisSelection]) -> Vec<i32> {
            let selected = axes.iter().map(|axis| axis.positions().collect()).collect();
            super::super::row_major(selected)
                .map(|p| {
                    let index = p.iter().zip(shape).fold(0, |flat, (&p, &n)| flat * n + p);
                    i32::try_from(index).expect("small")
                })
                .collect()
        }

        /// The issue's acceptance criterion: with one chunk per position along
        /// the stepped axis, `range(a, b, k)` costs `len(range(a, b, k))`
        /// requests, not `b - a`.
        #[test]
        fn chunk_size_one_fetches_one_chunk_per_selected_position() {
            crate::runtime::handle().block_on(async {
                let shape = [60, 3, 4];
                let (store, array) = array(&shape, &[1, 3, 4]).await;
                for (a, b, k) in [(0, 60, 24), (5, 50, 7), (1, 59, 3), (59, 60, 2), (0, 60, 2)] {
                    let ranges = [(a, b), (0, 3), (0, 4)];
                    let steps = [k, 1, 1];
                    store.reset();
                    let actual = read_stepped_selection::<i32>(&array, &ranges, &steps)
                        .await
                        .expect("read");
                    assert_eq!(actual, expected(&shape, &ranges, &steps), "{ranges:?}");
                    let selected = (a..b).step_by(as_usize(k)).count();
                    assert_eq!(store.reads(), selected, "range({a}, {b}, {k})");
                }
            });
        }

        /// A step past `u64::MAX - start`, which only a direct `read_subset`
        /// call can pass, selects `start` alone: one request, one element,
        /// no wrap-around (#120 review).
        #[test]
        fn a_step_near_u64_max_selects_the_start_alone() {
            crate::runtime::handle().block_on(async {
                let (store, array) = array(&[10], &[3]).await;
                for step in [u64::MAX, u64::MAX - 5, u64::MAX - 4, 5] {
                    store.reset();
                    let actual = read_stepped_selection::<i32>(&array, &[(5, 10)], &[step])
                        .await
                        .expect("read");
                    assert_eq!(actual, vec![5], "step {step}");
                    assert_eq!(store.reads(), 1, "step {step}");
                }
                // Two axes, one of them with the huge step.
                let (_, array) = self::array(&[4, 6], &[2, 3]).await;
                let actual =
                    read_stepped_selection::<i32>(&array, &[(1, 4), (2, 6)], &[2, u64::MAX])
                        .await
                        .expect("read");
                assert_eq!(actual, vec![6 + 2, 3 * 6 + 2]);
            });
        }

        /// Steps on two axes at once, each with one chunk per position:
        /// one request per selected pair, none for the rest of the grid.
        #[test]
        fn steps_on_two_axes_fetch_one_chunk_per_selected_pair() {
            crate::runtime::handle().block_on(async {
                let shape = [12, 10];
                let (store, array) = array(&shape, &[1, 1]).await;
                let (ranges, steps) = ([(1, 12), (0, 10)], [5, 3]);
                store.reset();
                let actual = read_stepped_selection::<i32>(&array, &ranges, &steps)
                    .await
                    .expect("read");
                assert_eq!(actual, expected(&shape, &ranges, &steps));
                assert_eq!(store.reads(), 3 * 4);
            });
        }

        /// Chunks longer than the step: every chunk of the covering range
        /// holds a selected position, so all of them are fetched, as before.
        /// Covers ragged edges, a step on the last axis and steps on all
        /// three, and, last, steps longer than the chunks for contrast.
        #[test]
        fn chunks_longer_than_the_step_fetch_the_covering_range() {
            crate::runtime::handle().block_on(async {
                let shape = [23, 9, 7];
                let (store, array) = array(&shape, &[5, 4, 3]).await;
                for (ranges, steps, chunks) in [
                    ([(0, 23), (0, 9), (0, 7)], [2, 1, 1], 5 * 3 * 3),
                    ([(1, 23), (0, 9), (0, 7)], [3, 1, 1], 5 * 3 * 3),
                    ([(0, 23), (2, 9), (1, 7)], [4, 3, 2], 5 * 3 * 2),
                    ([(3, 4), (0, 9), (0, 7)], [1, 1, 2], 3 * 3),
                    // Steps longer than the chunks: rows 0, 7, 14, 21 skip
                    // chunk 3, columns 0 and 8 chunk 1, columns 0 and 6
                    // chunk 1.
                    ([(0, 23), (0, 9), (0, 7)], [7, 8, 6], 4 * 2 * 2),
                ] {
                    store.reset();
                    let actual = read_stepped_selection::<i32>(&array, &ranges, &steps)
                        .await
                        .expect("read");
                    assert_eq!(actual, expected(&shape, &ranges, &steps), "{ranges:?}");
                    assert_eq!(store.reads(), chunks, "{ranges:?} by {steps:?}");
                }
            });
        }

        /// `copy_stepped` alone: a 3x4 chunk holding `0..12`, picked into a
        /// wider output that starts at -1.
        fn copied(picks: &[Pick], out_shape: &[u64]) -> Vec<i32> {
            let chunk: Vec<i32> = (0..12).collect();
            let mut out = vec![-1; as_usize(out_shape.iter().product())];
            copy_stepped(&chunk, &[3, 4], picks, &mut out, out_shape);
            out
        }

        fn pick(first: u64, out_start: u64, count: u64, step: u64) -> Pick<'static> {
            Pick {
                out_start,
                count,
                source: Source::Stepped { first, step },
            }
        }

        /// `positions`, all in a chunk starting at `origin`, to
        /// `out_start, out_start + 1, ...`.
        fn listed(positions: &Positions, origin: u64, out_start: u64) -> Pick<'_> {
            Pick {
                out_start,
                count: positions.len() as u64,
                source: Source::Positions {
                    run: positions.between(origin, u64::MAX),
                    origin,
                },
            }
        }

        #[test]
        fn gathers_listed_positions() {
            let at = |positions: &[u64]| Positions::from(positions);
            // Rows 0 and 2 (as positions 10 and 12 of a chunk at 10),
            // columns 0, 1 and 3 (positions 4, 5, 7 of a chunk at 4).
            assert_eq!(
                copied(
                    &[listed(&at(&[10, 12]), 10, 0), listed(&at(&[4, 5, 7]), 4, 0)],
                    &[2, 3]
                ),
                vec![0, 1, 3, 8, 9, 11]
            );
            // Listed rows, whole: two runs of four, at an offset.
            assert_eq!(
                copied(&[listed(&at(&[1, 2]), 0, 1), pick(0, 0, 4, 1)], &[3, 4]),
                vec![-1, -1, -1, -1, 4, 5, 6, 7, 8, 9, 10, 11]
            );
            // Every row, listed columns 1 and 2 into columns 1..3 of a 3x3
            // output.
            assert_eq!(
                copied(&[pick(0, 0, 3, 1), listed(&at(&[1, 2]), 0, 1)], &[3, 3]),
                vec![-1, 1, 2, -1, 5, 6, -1, 9, 10]
            );
        }

        /// `pick` of a list of positions: the run of the list that falls in
        /// the chunk, as offsets in the chunk, with its place in the output,
        /// at chunk boundaries and for a chunk holding none. Consecutive
        /// positions are picked as a run.
        #[test]
        fn picks_the_listed_positions_in_a_chunk() {
            let axis = AxisSelection::listed(&[0, 7, 8, 15, 30, 40, 41, 42]);
            let picked = |start: u64, end: u64| {
                let p = super::super::pick(&axis, start, end);
                let offsets: Vec<usize> = (0..as_usize(p.count)).map(|j| p.offset(j)).collect();
                let mut walked = Vec::new();
                p.for_each(|j, offset| walked.push((j, offset)));
                assert!(walked.into_iter().eq(offsets.iter().copied().enumerate()));
                (p.out_start, offsets, p.is_unit())
            };
            // Chunks of 8: the first and last element of a chunk.
            assert_eq!(picked(0, 8), (0, vec![0, 7], false));
            assert_eq!(picked(8, 16), (2, vec![0, 7], false));
            // None between them; the one position alone; three in a row.
            assert_eq!(picked(16, 24), (4, vec![], false));
            assert_eq!(picked(24, 32), (4, vec![6], true));
            assert_eq!(picked(40, 48), (5, vec![0, 1, 2], true));
            // Past the last; two of the three, up to the chunk's end.
            assert_eq!(picked(48, 56), (8, vec![], false));
            assert_eq!(picked(38, 42), (5, vec![2, 3], true));
        }

        /// Uneven positions on both sides of a block of 65,536 elements
        /// (#216), in chunks that lie across it, that end or start at it,
        /// and that hold several blocks: gathered along the only axis, along
        /// the first of two (every column, one, and two apart), along the
        /// last of two, and along two axes ahead of a third, where the
        /// second is gone over again for each row of the first.
        #[test]
        fn positions_across_blocks_are_read_from_any_chunk() {
            crate::runtime::handle().block_on(async {
                let n = 140_000;
                let mut rows: Vec<u64> = (65_500..65_570).filter(|p| p % 3 != 1).collect();
                rows.extend([0, 131_071, 131_072, 131_075, n - 1]);
                rows.sort_unstable();
                let listed = || AxisSelection::listed(&rows);
                let whole = |n: u64| AxisSelection::range(0, n);
                let few = |p: &[u64]| AxisSelection::listed(p);
                for chunk in [1000, 65_536, 100_000, n] {
                    for (shape, chunks, axes) in [
                        (vec![n], vec![chunk], vec![listed()]),
                        (vec![n, 2], vec![chunk, 2], vec![listed(), whole(2)]),
                        (vec![n, 2], vec![chunk, 2], vec![listed(), few(&[1])]),
                        (vec![n, 3], vec![chunk, 3], vec![listed(), few(&[0, 2])]),
                        (vec![2, n], vec![2, chunk], vec![whole(2), listed()]),
                        (
                            vec![4, n, 2],
                            vec![4, chunk, 2],
                            vec![few(&[0, 1, 3]), listed(), whole(2)],
                        ),
                    ] {
                        let (_, array) = array(&shape, &chunks).await;
                        let actual = read_axes::<i32>(&array, &axes).await.expect("read");
                        assert_eq!(
                            actual,
                            expected_axes(&shape, &axes),
                            "{shape:?} by {chunks:?}"
                        );
                    }
                }
            });
        }

        /// A list of positions fetches exactly the chunks that hold one, and
        /// returns their values in order: chunk size one, chunks longer than
        /// the gaps, a position at each end of the array, a single position,
        /// lists on two axes at once, and a list beside a stepped axis.
        #[test]
        fn listed_positions_fetch_only_the_chunks_holding_one() {
            crate::runtime::handle().block_on(async {
                let shape = [60, 9, 7];
                let (store, array) = array(&shape, &[1, 4, 3]).await;
                let whole = |n: u64| AxisSelection::range(0, n);
                let list = |p: &[u64]| AxisSelection::listed(p);
                let uneven: Vec<u64> = (0..60).filter(|p| p % 3 != 1).collect();
                for (axes, chunks) in [
                    // Rows 0, 3, 59 of 60 one-row chunks: three of 60.
                    (vec![list(&[0, 3, 59]), whole(9), whole(7)], 3 * 3 * 3),
                    (vec![list(&[17]), whole(9), whole(7)], 3 * 3),
                    // Columns 0 and 8: chunks 0 and 2 of three; 1 and 6:
                    // chunks 0 and 2 of three.
                    (vec![list(&[5, 6]), list(&[0, 8]), list(&[1, 6])], 2 * 2 * 2),
                    // Columns 4 and 7 share chunk 1.
                    (vec![list(&[2]), list(&[4, 7]), whole(7)], 3),
                    (
                        vec![
                            AxisSelection::Stepped {
                                start: 1,
                                stop: 60,
                                step: 29,
                            },
                            list(&[1, 2]),
                            list(&[6]),
                        ],
                        3,
                    ),
                    // Many to a chunk: on each axis alone, the last one
                    // beside single positions, and on all three.
                    (vec![list(&uneven), whole(9), whole(7)], 40 * 3 * 3),
                    (vec![list(&[5]), list(&[4]), list(&[0, 2, 3, 5, 6])], 3),
                    (vec![whole(60), whole(9), list(&[0, 2, 3, 5])], 60 * 3 * 2),
                    (
                        vec![list(&uneven), list(&[0, 1, 3, 8]), list(&[0, 2, 4, 5])],
                        40 * 2 * 2,
                    ),
                ] {
                    store.reset();
                    let actual = read_axes::<i32>(&array, &axes).await.expect("read");
                    assert_eq!(actual, expected_axes(&shape, &axes), "{axes:?}");
                    assert_eq!(store.reads(), chunks, "{axes:?}");
                }
                // An empty list reads nothing.
                store.reset();
                let actual = read_axes::<i32>(&array, &[list(&[]), whole(9), whole(7)])
                    .await
                    .expect("read");
                assert_eq!(actual, Vec::<i32>::new());
                assert_eq!(store.reads(), 0);
            });
        }

        /// The values of `array(shape, ..)` that `points` and, along each
        /// other axis, `axes` select: one row per point, in order, each row
        /// the other axes' positions in row-major order. Built element by
        /// element, with none of the helpers the read uses to order them.
        fn expected_points(shape: &[u64], axes: &[AxisSelection], points: &Points) -> Vec<i32> {
            let others: Vec<(usize, Vec<u64>)> = (0..shape.len())
                .filter(|axis| !points.axes.contains(axis))
                .map(|axis| (axis, axes[axis].positions().collect()))
                .collect();
            let row: usize = others
                .iter()
                .map(|(_, positions)| positions.len())
                .product();
            let count = points.coords.first().map_or(0, |coords| coords.len());
            let mut values = Vec::new();
            for point in 0..count {
                for mut flat in 0..row {
                    let mut index = vec![0; shape.len()];
                    // The other axes, last fastest.
                    for (axis, positions) in others.iter().rev() {
                        index[*axis] = positions[flat % positions.len()];
                        flat /= positions.len();
                    }
                    for (axis, coords) in points.axes.iter().zip(&points.coords) {
                        index[*axis] = coords[point];
                    }
                    let linear = index
                        .iter()
                        .zip(shape)
                        .fold(0, |linear, (&p, &n)| linear * n + p);
                    values.push(i32::try_from(linear).expect("small"));
                }
            }
            values
        }

        /// Points on a rectilinear chunk grid (#176), whose chunks along an
        /// axis differ in length, are found in their chunks by the chunks'
        /// starts (`AxisGrid::Starts`): each chunk holding one is fetched
        /// once, and no other.
        #[test]
        fn points_find_their_chunks_on_a_rectilinear_grid() {
            crate::runtime::handle().block_on(async {
                let shape = [20, 6];
                let (store, array) = array_on_grid(
                    &shape,
                    r#"{"name": "rectilinear", "configuration": {"kind": "inline",
                        "chunk_shapes": [[2, 3, 5, 10], [4, 2]]}}"#,
                )
                .await;
                let axes = vec![AxisSelection::range(0, 20), AxisSelection::range(0, 6)];
                // Rows 1, 2, 4, 5, 9, 10, 19 are in chunks 0, 1, 1, 2, 2, 3,
                // 3; columns 3 and 4 in chunks 0 and 1. Chunks (0, 0), (1, 0),
                // (1, 1), (2, 1), (3, 0), (3, 1): six reads, of eight.
                let points = Points {
                    axes: vec![0, 1],
                    coords: vec![[1, 2, 4, 5, 9, 10, 19].into(), [3, 3, 4, 4, 5, 3, 4].into()],
                };
                store.reset();
                let actual = read_points_output::<i32>(&array, None, &axes, &points)
                    .await
                    .and_then(|output| output.into_elements(array.data_type()))
                    .expect("read");
                assert_eq!(actual, expected_points(&shape, &axes, &points));
                assert_eq!(store.reads(), 6);
            });
        }

        /// An int32 array of `shape` on `chunk_grid` (JSON), with no chunk
        /// written, or zarrs's error.
        fn unwritten(
            shape: &[u64],
            chunk_grid: &str,
        ) -> Result<Array<dyn AsyncReadableListableStorageTraits>, ArrayCreateError> {
            let store: Arc<dyn AsyncReadableListableStorageTraits> =
                Arc::new(AsyncMemoryStore::new());
            Array::new_with_metadata(store, "/a", metadata_on(shape, chunk_grid))
        }

        /// The metadata of a `rectilinear` grid of these `chunk_shapes`.
        fn rectilinear(chunk_shapes: &str) -> String {
            format!(
                r#"{{"name": "rectilinear", "configuration": {{"kind": "inline",
                    "chunk_shapes": {chunk_shapes}}}}}"#
            )
        }

        /// Every position of an axis is found in its chunk (#220), on every
        /// kind of grid zarrs reads: against the chunks' edges written out
        /// by hand, for every pair of points (so at both ends of every chunk
        /// and run, and fewer points than most of these axes have chunks),
        /// and for repeated points at every position, out of order. The last
        /// chunk is clipped where the edges end past the axis, and a declared
        /// chunk may lie past it.
        #[test]
        fn a_point_is_found_in_its_chunk_on_every_kind_of_grid() {
            let named = |name: &str, chunk_shape: &str| {
                format!(
                    r#"{{"name": "{name}", "configuration": {{"chunk_shape": {chunk_shape}}}}}"#
                )
            };
            for (extent, grid, edges) in [
                (10, named("regular", "[2, 4]"), vec![4, 4, 4]),
                (10, named("zarrs.regular_bounded", "[2, 4]"), vec![4, 4, 4]),
                (10, named("rectangular", "[2, 4]"), vec![4, 4, 4]),
                (10, named("rectangular", "[2, [1, 5, 4]]"), vec![1, 5, 4]),
                (10, rectilinear("[2, 4]"), vec![4, 4, 4]),
                (10, rectilinear("[2, [1, 5, 4]]"), vec![1, 5, 4]),
                (10, rectilinear("[2, [[3, 4]]]"), vec![3, 3, 3, 3]),
                (
                    20,
                    rectilinear("[2, [[2, 3], 1, [5, 2], [1, 3]]]"),
                    vec![2, 2, 2, 1, 5, 5, 1, 1, 1],
                ),
                (5, rectilinear("[2, [[2, 2], [3, 10]]]"), vec![2, 2, 3]),
            ] {
                let array = unwritten(&[2, extent], &grid).expect("a valid grid");
                let expected: Vec<u64> = (0u64..)
                    .zip(&edges)
                    .flat_map(|(chunk, &edge)| std::iter::repeat_n(chunk, edge))
                    .take(as_usize(extent))
                    .collect();
                let every: Vec<u64> = (0..extent).collect();
                let shuffled: Vec<u64> = every.iter().rev().chain(&every).copied().collect();
                let pairs = every
                    .iter()
                    .flat_map(|&one| every.iter().map(move |&other| vec![one, other]));
                for coords in pairs.chain([shuffled]) {
                    let count = array.chunk_grid_shape()[1];
                    let axis = AxisGrid::new(&array, 1, count, &coords).expect("lookup");
                    for &position in &coords {
                        assert_eq!(
                            axis.chunk(position),
                            expected[as_usize(position)],
                            "{position} of {coords:?} on {grid}"
                        );
                    }
                }
            }
        }

        /// A run of no chunks, or of chunks of no length, is not a grid:
        /// zarrs refuses it, so no lookup meets one.
        #[test]
        fn a_grid_with_an_empty_run_is_refused() {
            for runs in ["[[[2, 5], [3, 0]]]", "[[[2, 5], [0, 3]]]", "[[2, 0, 8]]"] {
                assert!(unwritten(&[10], &rectilinear(runs)).is_err(), "{runs}");
            }
        }

        /// What is held for an axis follows the points, not the chunks
        /// (#220): on an axis of 2**40 chunks declared by one size, which
        /// could not be listed, and on a run of 2**20.
        #[test]
        fn an_axis_of_many_chunks_is_not_listed_for_a_few_points() {
            const FEW: u64 = 1 << 20;
            const MANY: u64 = 1 << 40;
            let bounded =
                r#"{"name": "zarrs.regular_bounded", "configuration": {"chunk_shape": [3]}}"#;
            for (count, grid) in [
                (MANY, bounded.to_owned()),
                (MANY, rectilinear("[3]")),
                (FEW, rectilinear(&format!("[[[3, {FEW}]]]"))),
            ] {
                let array = unwritten(&[3 * count], &grid).expect("a valid grid");
                let coords = [3 * count - 1, 0, 2, 3 * (count / 2), 3 * count - 2];
                let axis = AxisGrid::new(&array, 0, count, &coords).expect("lookup");
                let AxisGrid::Starts(starts) = &axis else {
                    panic!("{grid} is not regular");
                };
                let last = count - 1;
                let middle = count / 2;
                assert_eq!(starts, &[(0, 0), (3 * middle, middle), (3 * last, last)]);
                assert_eq!(
                    coords.map(|position| axis.chunk(position)),
                    [last, 0, 0, middle, last]
                );
            }
        }

        /// Points (#176) fetch each chunk that holds one once, however many
        /// it holds, and no other; along any other axis, the chunks that
        /// hold a selected position, as a list of positions does.
        #[test]
        fn points_fetch_only_the_chunks_holding_one() {
            crate::runtime::handle().block_on(async {
                let shape = [60, 9, 7];
                let (store, array) = array(&shape, &[1, 4, 3]).await;
                let whole = |n: u64| AxisSelection::range(0, n);
                let points = |axes: &[usize], coords: &[&[u64]]| Points {
                    axes: axes.to_vec(),
                    coords: coords.iter().map(|&c| c.into()).collect(),
                };
                let every = vec![whole(60), whole(9), whole(7)];
                for (axes, points, chunks) in [
                    // Chunks (0, 0), (59, 2) and (3, 1), each with every
                    // chunk along the third axis; (0, 0) twice, unsorted.
                    (
                        every.clone(),
                        points(&[0, 1], &[&[0, 59, 3, 0], &[0, 8, 4, 0]]),
                        3 * 3,
                    ),
                    // Two points in chunk (5, 0, 0) and one in (6, 2, 2):
                    // the outer selection would read 2 x 2 x 2.
                    (
                        every.clone(),
                        points(&[0, 1, 2], &[&[5, 5, 6], &[1, 2, 8], &[0, 1, 6]]),
                        2,
                    ),
                    // Points on the first and last axes, positions 1 and 8
                    // (chunks 0 and 2) along the middle one.
                    (
                        vec![whole(60), AxisSelection::listed(&[1, 8]), whole(7)],
                        points(&[0, 2], &[&[2, 40], &[6, 0]]),
                        2 * 2,
                    ),
                    // The same beside two positions in one chunk.
                    (
                        vec![whole(60), AxisSelection::listed(&[0, 2, 8]), whole(7)],
                        points(&[0, 2], &[&[2, 40, 2], &[6, 0, 6]]),
                        2 * 2,
                    ),
                    // A stepped middle axis selecting one position, and two
                    // points in one chunk.
                    (
                        vec![
                            whole(60),
                            AxisSelection::Stepped {
                                start: 4,
                                stop: 9,
                                step: 9,
                            },
                            whole(7),
                        ],
                        points(&[0, 2], &[&[59, 59], &[5, 3]]),
                        1,
                    ),
                    // No point: nothing is read.
                    (every.clone(), points(&[0, 1], &[&[], &[]]), 0),
                ] {
                    store.reset();
                    let actual = read_points_output::<i32>(&array, None, &axes, &points)
                        .await
                        .and_then(|output| output.into_elements(array.data_type()))
                        .expect("read");
                    assert_eq!(
                        actual,
                        expected_points(&shape, &axes, &points),
                        "{points:?}"
                    );
                    assert_eq!(store.reads(), chunks, "{points:?}");
                }
            });
        }

        /// How a pointwise selection groups its points (#203), on 2 x 2
        /// shards of 2 x 2 inner chunks of 2 x 2: every chunk and inner
        /// chunk that holds a point once, in row-major order, and the points
        /// of a box by inner chunk, those of one inner chunk in the caller's
        /// order, also when a point repeats, when the box is before, between
        /// or after those that hold one, and when it is the first or the
        /// last.
        #[test]
        fn points_are_grouped_by_the_chunk_and_inner_chunk_holding_them() {
            let metadata: ArrayMetadata = serde_json::from_str(
                r#"{"zarr_format": 3, "node_type": "array", "shape": [8, 8],
                    "data_type": "int32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 4]}},
                    "chunk_key_encoding": {"name": "default"},
                    "fill_value": -1,
                    "codecs": [{"name": "sharding_indexed", "configuration": {
                        "chunk_shape": [2, 2],
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_location": "end"}}]}"#,
            )
            .expect("valid array metadata");
            let store: Arc<dyn AsyncReadableListableStorageTraits> =
                Arc::new(AsyncMemoryStore::new());
            let array = Array::new_with_metadata(store, "/a", metadata).expect("array");
            let shards = Shards::new(&array).expect("sharded");
            let select = |rows: &[u64], columns: &[u64]| {
                let points = Points {
                    axes: vec![0, 1],
                    coords: vec![rows.into(), columns.into()],
                };
                let axes = vec![AxisSelection::range(0, 8); 2];
                let shape = vec![points.len() as u64];
                PointSelection::new(&array, Some(&shards), axes, &points, shape, -1_i32)
                    .expect("selection")
            };
            // Shard (0, 1) holds points 0, 2, 4 and 6: 2, 4 and 6 in its
            // inner chunk (0, 1), 0 in (1, 0). Shard (1, 0) holds 1, 3 and 5:
            // 3 in (0, 1), 1 and 5 in (1, 1).
            let selection = select(&[3, 7, 0, 5, 1, 7, 0], &[4, 3, 6, 2, 7, 3, 6]);
            assert_eq!(selection.chunk_cells(), [[0, 1], [1, 0]]);
            for (rows, columns, points) in [
                ((0, 4), (0, 4), vec![]),
                ((0, 4), (4, 8), vec![2, 4, 6, 0]),
                ((4, 8), (0, 4), vec![3, 1, 5]),
                ((4, 8), (4, 8), vec![]),
                ((0, 2), (4, 6), vec![]),
                ((0, 2), (6, 8), vec![2, 4, 6]),
                ((2, 4), (4, 6), vec![0]),
                ((2, 4), (6, 8), vec![]),
                ((4, 6), (0, 2), vec![]),
                ((4, 6), (2, 4), vec![3]),
                ((6, 8), (2, 4), vec![1, 5]),
            ] {
                let held: Vec<usize> = selection
                    .points_in(&subset(&[rows, columns]))
                    .expect("points")
                    .iter()
                    .map(|&(_, _, point)| point)
                    .collect();
                assert_eq!(held, points, "{rows:?} {columns:?}");
            }
            for (rows, columns, inner) in [
                ((0, 4), (4, 8), vec![vec![0, 1], vec![1, 0]]),
                ((4, 8), (0, 4), vec![vec![0, 1], vec![1, 1]]),
                ((4, 8), (4, 8), vec![]),
            ] {
                let shard = subset(&[rows, columns]);
                let read = selection.inner_chunks(&shards, &shard).expect("inner");
                assert_eq!(read, Some(inner), "{rows:?} {columns:?}");
            }
            // No point at all.
            let none = select(&[], &[]);
            assert_eq!(none.chunk_cells(), Vec::<Vec<u64>>::new());
            let shard = subset(&[(0, 4), (0, 4)]);
            assert_eq!(none.points_in(&shard).expect("points"), []);
        }

        #[test]
        fn copies_whole_rows_of_a_stepped_leading_axis() {
            // Rows 0 and 2, whole: two runs of four.
            assert_eq!(
                copied(&[pick(0, 0, 2, 2), pick(0, 0, 4, 1)], &[2, 4]),
                vec![0, 1, 2, 3, 8, 9, 10, 11]
            );
            // Into the second half of a taller output.
            assert_eq!(
                copied(&[pick(1, 1, 1, 2), pick(0, 0, 4, 1)], &[2, 4]),
                vec![-1, -1, -1, -1, 4, 5, 6, 7]
            );
        }

        #[test]
        fn copies_part_rows_into_a_wider_output() {
            // Rows 0 and 2, columns 1..3, into columns 2..4 of a 2x5 output.
            assert_eq!(
                copied(&[pick(0, 0, 2, 2), pick(1, 2, 2, 1)], &[2, 5]),
                vec![-1, -1, 1, 2, -1, -1, -1, 9, 10, -1]
            );
        }

        #[test]
        fn gathers_a_stepped_last_axis() {
            // Every row, columns 1 and 3.
            assert_eq!(
                copied(&[pick(0, 0, 3, 1), pick(1, 0, 2, 2)], &[3, 2]),
                vec![1, 3, 5, 7, 9, 11]
            );
            // Rows 0 and 2, columns 0 and 3, at an offset in both axes.
            assert_eq!(
                copied(&[pick(0, 1, 2, 2), pick(0, 1, 2, 3)], &[3, 3]),
                vec![-1, -1, -1, -1, 0, 3, -1, 8, 11]
            );
        }
    }

    /// Where a read requests its chunks (#97). A read of several chunks
    /// fetches each in a runtime task (and decodes it on the decode runtime),
    /// so no chunk is requested on the thread that called the read; a read
    /// of one chunk, and a whole-chunk read of a variable-length dtype, stay
    /// on the calling thread.
    mod where_chunks_are_read {
        use std::sync::{Arc, Mutex};
        use std::thread::ThreadId;

        use zarrs::array::{Array, ArrayError, ArrayMetadata, ArraySubset};
        use zarrs_storage::byte_range::ByteRangeIterator;
        use zarrs_storage::store::AsyncMemoryStore;
        use zarrs_storage::{
            AsyncListableStorageTraits, AsyncMaybeBytesIterator,
            AsyncReadableListableStorageTraits, AsyncReadableStorageTraits,
            AsyncReadableWritableListableStorageTraits, AsyncWritableStorageTraits, MaybeBytes,
            StorageError, StoreKey, StoreKeys, StoreKeysPrefixes, StorePrefix,
        };

        use super::super::{
            ChunkSelection, LoneShard, PointSelection, Points, read_points_output, read_selection,
            read_stepped_selection,
        };
        use crate::shards::{AxisSelection, Shards};

        /// A memory store that records the thread each chunk request
        /// resumed on.
        struct Recording {
            inner: Arc<AsyncMemoryStore>,
            threads: Mutex<Vec<ThreadId>>,
        }

        impl Recording {
            fn record(&self, key: &StoreKey) {
                if key.as_str().contains("/c/") {
                    self.threads
                        .lock()
                        .expect("not poisoned")
                        .push(std::thread::current().id());
                }
            }

            fn take(&self) -> Vec<ThreadId> {
                std::mem::take(&mut *self.threads.lock().expect("not poisoned"))
            }
        }

        #[async_trait::async_trait]
        impl AsyncReadableStorageTraits for Recording {
            async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
                let bytes = self.inner.get(key).await;
                self.record(key);
                bytes
            }

            async fn get_partial_many<'a>(
                &'a self,
                key: &StoreKey,
                byte_ranges: ByteRangeIterator<'a>,
            ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
                let bytes = self.inner.get_partial_many(key, byte_ranges).await;
                self.record(key);
                bytes
            }

            async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
                self.inner.size_key(key).await
            }

            fn supports_get_partial(&self) -> bool {
                self.inner.supports_get_partial()
            }
        }

        #[async_trait::async_trait]
        impl AsyncListableStorageTraits for Recording {
            async fn list(&self) -> Result<StoreKeys, StorageError> {
                self.inner.list().await
            }

            async fn list_prefix(&self, prefix: &StorePrefix) -> Result<StoreKeys, StorageError> {
                self.inner.list_prefix(prefix).await
            }

            async fn list_dir(
                &self,
                prefix: &StorePrefix,
            ) -> Result<StoreKeysPrefixes, StorageError> {
                self.inner.list_dir(prefix).await
            }

            async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
                self.inner.size_prefix(prefix).await
            }
        }

        /// An 8 x 6 `int32` array in 2 x 3 chunks (8 of them) and an 8-long
        /// vlen `string` array in chunks of 2, both written whole, read
        /// through a recording store.
        type Shared = Arc<Array<dyn AsyncReadableListableStorageTraits>>;

        /// A case: what is read, how many chunk requests it makes, and the
        /// calling thread with the threads its requests resumed on.
        type Case = (&'static str, usize, (ThreadId, Vec<ThreadId>));

        fn arrays() -> (Arc<Recording>, Shared, Shared) {
            crate::runtime::handle().block_on(async {
                let memory = Arc::new(AsyncMemoryStore::new());
                let writable: Arc<dyn AsyncReadableWritableListableStorageTraits> = memory.clone();
                for (path, dtype, shape, chunks, fill) in [
                    ("/n", "int32", "[8, 6]", "[2, 3]", "0"),
                    ("/s", "string", "[8]", "[2]", r#""""#),
                ] {
                    let metadata: ArrayMetadata = serde_json::from_str(&format!(
                        r#"{{"zarr_format": 3, "node_type": "array", "shape": {shape},
                            "data_type": "{dtype}",
                            "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": {chunks}}}}},
                            "chunk_key_encoding": {{"name": "default"}},
                            "fill_value": {fill},
                            "codecs": [{codec}]}}"#,
                        codec = if dtype == "string" {
                            r#"{"name": "vlen-utf8"}"#
                        } else {
                            r#"{"name": "bytes", "configuration": {"endian": "little"}}"#
                        },
                    ))
                    .expect("valid array metadata");
                    let array = Array::new_with_metadata(writable.clone(), path, metadata)
                        .expect("create array");
                    array
                        .async_store_metadata()
                        .await
                        .expect("store array metadata");
                    if dtype == "string" {
                        let values: Vec<String> = (0..8).map(|i| format!("s{i}")).collect();
                        array
                            .async_store_array_subset(&array.subset_all(), values)
                            .await
                            .expect("store strings");
                    } else {
                        let values: Vec<i32> = (0..48).collect();
                        array
                            .async_store_array_subset(&array.subset_all(), values)
                            .await
                            .expect("store numbers");
                    }
                }
                let store = Arc::new(Recording {
                    inner: memory,
                    threads: Mutex::new(Vec::new()),
                });
                let readable: Arc<dyn AsyncReadableListableStorageTraits> = store.clone();
                let numbers = Array::async_open(readable.clone(), "/n")
                    .await
                    .expect("open");
                let strings = Array::async_open(readable, "/s").await.expect("open");
                (store, Arc::new(numbers), Arc::new(strings))
            })
        }

        /// Run `read` with `block_on` on a fresh thread, as `read_subset`
        /// does; return that thread and the threads the read's chunk requests
        /// resumed on.
        fn threads_of<R>(
            store: &Recording,
            read: impl std::future::Future<Output = Result<R, ArrayError>> + Send,
        ) -> (ThreadId, Vec<ThreadId>) {
            store.take();
            let caller = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        crate::runtime::handle().block_on(read).expect("read");
                        std::thread::current().id()
                    })
                    .join()
                    .expect("read thread")
            });
            (caller, store.take())
        }

        #[test]
        fn several_chunks_are_read_off_the_calling_thread() {
            let (store, numbers, strings) = arrays();
            let cases: [Case; 4] = [
                (
                    "whole chunks",
                    8,
                    threads_of(&store, read_selection::<i32>(&numbers, &[(0, 8), (0, 6)])),
                ),
                (
                    "cut chunks",
                    8,
                    threads_of(&store, read_selection::<i32>(&numbers, &[(1, 7), (1, 5)])),
                ),
                (
                    "stepped",
                    6,
                    threads_of(
                        &store,
                        read_stepped_selection::<i32>(&numbers, &[(0, 8), (0, 6)], &[3, 1]),
                    ),
                ),
                (
                    "cut strings",
                    4,
                    threads_of(&store, read_selection::<String>(&strings, &[(1, 7)])),
                ),
            ];
            for (what, requests, (caller, threads)) in cases {
                assert_eq!(threads.len(), requests, "{what}");
                assert!(
                    threads.iter().all(|thread| *thread != caller),
                    "{what}: a chunk was read on the calling thread"
                );
            }
        }

        #[test]
        fn one_chunk_and_whole_vlen_chunks_stay_on_the_calling_thread() {
            let (store, numbers, strings) = arrays();
            let cases: [Case; 3] = [
                (
                    "one whole chunk",
                    1,
                    threads_of(&store, read_selection::<i32>(&numbers, &[(2, 4), (0, 3)])),
                ),
                (
                    "part of one chunk",
                    1,
                    threads_of(&store, read_selection::<i32>(&numbers, &[(2, 3), (1, 2)])),
                ),
                (
                    "whole vlen chunks",
                    4,
                    threads_of(&store, read_selection::<String>(&strings, &[(0, 8)])),
                ),
            ];
            for (what, requests, (caller, threads)) in cases {
                assert_eq!(threads, vec![caller; requests], "{what}");
            }
        }

        /// Two 2048 x 1024 `int32` arrays in two shards of 1024 x 1024
        /// (4 MiB), uncompressed, written whole, read through a recording
        /// store: `/w` of inner chunks of 1 x 1024 (4 KiB, decoded inner chunk
        /// by inner chunk), `/t` of inner chunks of 8 x 64 (2 KiB, decoded
        /// whole by zarrs). The index of each array's shard 1 gives its first
        /// inner chunk an offset whose sum with its length wraps `u64`.
        fn sharded() -> (Arc<Recording>, Shared, Shared) {
            crate::runtime::handle().block_on(async {
                let memory = Arc::new(AsyncMemoryStore::new());
                let writable: Arc<dyn AsyncReadableWritableListableStorageTraits> = memory.clone();
                for (path, inner, entries) in [("w", "[1, 1024]", 1024), ("t", "[8, 64]", 2048)] {
                    let metadata: ArrayMetadata = serde_json::from_str(&format!(
                        r#"{{"zarr_format": 3, "node_type": "array", "shape": [2048, 1024],
                            "data_type": "int32",
                            "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [1024, 1024]}}}},
                            "chunk_key_encoding": {{"name": "default"}},
                            "fill_value": -1,
                            "codecs": [{{"name": "sharding_indexed", "configuration": {{
                                "chunk_shape": {inner},
                                "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                                "index_codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                                "index_location": "end"}}}}]}}"#
                    ))
                    .expect("valid array metadata");
                    let array = Array::new_with_metadata(writable.clone(), &format!("/{path}"), metadata)
                        .expect("create array");
                    array
                        .async_store_metadata()
                        .await
                        .expect("store array metadata");
                    let values: Vec<i32> = (0..2048 * 1024).collect();
                    array
                        .async_store_array_subset(&array.subset_all(), values)
                        .await
                        .expect("store numbers");
                    // The index is the last 16 bytes an inner chunk.
                    let key = StoreKey::new(format!("{path}/c/1/0")).expect("valid key");
                    let mut shard = memory.get(&key).await.expect("get").expect("written").to_vec();
                    let at = shard.len() - 16 * entries;
                    shard[at..at + 8].copy_from_slice(&(u64::MAX - 1).to_le_bytes());
                    memory.set(&key, shard.into()).await.expect("set");
                }
                let store = Arc::new(Recording {
                    inner: memory,
                    threads: Mutex::new(Vec::new()),
                });
                let readable: Arc<dyn AsyncReadableListableStorageTraits> = store.clone();
                let wide = Array::async_open(readable.clone(), "/w")
                    .await
                    .expect("open");
                let small = Array::async_open(readable, "/t").await.expect("open");
                (store, Arc::new(wide), Arc::new(small))
            })
        }

        /// A read of one shard that touches every inner chunk of it without
        /// covering it fetches the shard with one request on the calling
        /// thread, as before. Every 8th column of a shard of 4 KiB inner
        /// chunks is then read inner chunk by inner chunk (#210): it holds an
        /// eighth of the shard, where zarrs's whole decode holds the shard
        /// twice. Every column but the first is decoded whole by zarrs, as
        /// before: by inner chunk it would hold the uncompressed shard and
        /// nearly all of it again ([`LoneShard`]). So is any read of a shard
        /// of smaller inner chunks. Which way a shard was read shows in the
        /// error a wrapping index entry gives: rustytree's "invalid byte
        /// range" for a shard read by inner chunk, zarrs's "out-of-bounds
        /// bytes" for one checked before zarrs decodes it whole.
        #[test]
        fn a_lone_shard_is_read_by_inner_chunk_only_when_that_holds_less() {
            let (store, wide, small) = sharded();
            let cases = [
                (
                    "4 KiB inner chunks, every 8th column",
                    &wide,
                    [1, 8],
                    (0, 1024),
                    "invalid byte range",
                ),
                (
                    "4 KiB inner chunks, all but a column",
                    &wide,
                    [1, 1],
                    (1, 1024),
                    "out-of-bounds bytes",
                ),
                (
                    "2 KiB inner chunks, every 8th column",
                    &small,
                    [1, 8],
                    (0, 1024),
                    "out-of-bounds bytes",
                ),
                (
                    "2 KiB inner chunks, all but a column",
                    &small,
                    [1, 1],
                    (1, 1024),
                    "out-of-bounds bytes",
                ),
                (
                    "4 KiB inner chunks, exactly the shard",
                    &wide,
                    [1, 1],
                    (0, 1024),
                    "out-of-bounds bytes",
                ),
            ];
            for (what, array, steps, columns, error) in cases {
                let (caller, threads) = threads_of(
                    &store,
                    read_stepped_selection::<i32>(array, &[(0, 1024), columns], &steps),
                );
                assert_eq!(
                    threads,
                    vec![caller],
                    "{what}: one request, on the calling thread"
                );
                let err = crate::runtime::handle()
                    .block_on(read_stepped_selection::<i32>(
                        array,
                        &[(1024, 2048), columns],
                        &steps,
                    ))
                    .expect_err("a wrapping index entry");
                assert!(err.to_string().contains(error), "{what}: {err}");
            }
        }

        /// A pointwise read of one shard counts the row of each point (8 B)
        /// besides its element: 65,536 points of the 4 MiB shard, in every
        /// inner chunk, are read by inner chunk (#210); 262,144, whose
        /// elements alone would be too, are not.
        #[test]
        fn a_lone_shard_of_points_counts_their_rows() {
            let (_, wide, _) = sharded();
            let shards = Arc::new(Shards::new(wide.as_ref()).expect("sharded"));
            let axes = [AxisSelection::range(0, 2048), AxisSelection::range(0, 1024)];
            for (step, error) in [(16, "invalid byte range"), (4, "out-of-bounds bytes")] {
                let (rows, columns): (Vec<u64>, Vec<u64>) = (1024..2048)
                    .flat_map(|row| (0..1024).step_by(step).map(move |column| (row, column)))
                    .unzip();
                let points = Points {
                    axes: vec![0, 1],
                    coords: vec![rows.into(), columns.into()],
                };
                let read = read_points_output::<i32>(&wide, Some(&shards), &axes, &points);
                let Err(err) = crate::runtime::handle().block_on(read) else {
                    panic!("every {step}th column: a wrapping index entry was read");
                };
                assert!(err.to_string().contains(error), "every {step}th: {err}");
            }
        }

        /// The 3-D array of one shard of `shape`, in `inner` chunks,
        /// uncompressed `float32`, never written.
        fn cube(shape: [u64; 3], inner: [u64; 3]) -> Shared {
            let metadata: ArrayMetadata = serde_json::from_str(&format!(
                r#"{{"zarr_format": 3, "node_type": "array", "shape": {shape:?},
                    "data_type": "float32",
                    "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": {shape:?}}}}},
                    "chunk_key_encoding": {{"name": "default"}},
                    "fill_value": 0.0,
                    "codecs": [{{"name": "sharding_indexed", "configuration": {{
                        "chunk_shape": {inner:?},
                        "codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                        "index_codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                        "index_location": "end"}}}}]}}"#
            ))
            .expect("valid array metadata");
            let store: Arc<dyn AsyncReadableListableStorageTraits> =
                Arc::new(AsyncMemoryStore::new());
            Arc::new(Array::new_with_metadata(store, "/v", metadata).expect("create array"))
        }

        /// Every `step`th position along the first axis of `array` (one
        /// shard) at the first `count` points of the other two, in row-major
        /// order.
        fn points_across(
            array: &Shared,
            shards: &Shards,
            step: u64,
            count: u64,
        ) -> PointSelection<f32> {
            let [across, _, width] = *array.shape() else {
                panic!("3-D")
            };
            let (y, x): (Vec<u64>, Vec<u64>) = (0..count).map(|p| (p / width, p % width)).unzip();
            let points = Points {
                axes: vec![1, 2],
                coords: vec![y.into(), x.into()],
            };
            let along = AxisSelection::Stepped {
                start: 0,
                stop: across,
                step,
            };
            let out_shape = vec![count, along.len()];
            // The selections of the point axes are unused.
            let axes = vec![
                along,
                AxisSelection::range(0, 1),
                AxisSelection::range(0, 1),
            ];
            PointSelection::new(array, Some(shards), axes, &points, out_shape, 0.0)
                .expect("points in the array")
        }

        /// A pointwise read that also spans another axis holds the row of
        /// each point (8 B) once an inner chunk along that axis, all of it or
        /// every 2nd position, as the parts do.
        #[test]
        fn a_lone_shard_of_points_counts_their_rows_in_every_inner_chunk() {
            for (inner, step) in [([1, 32, 32], 1), ([4, 32, 32], 1), ([4, 32, 32], 2)] {
                let array = cube([16, 32, 32], inner);
                let shards = Shards::new(array.as_ref()).expect("sharded");
                let selection = points_across(&array, &shards, step, 100);
                let lone = LoneShard::new(&shards, &array.subset_all(), 65536, &selection)
                    .expect("sizes of the read");
                let held: usize = (0..16 / inner[0])
                    .map(|t| {
                        let start = vec![t * inner[0], 0, 0];
                        let chunk = ArraySubset::new_with_start_shape(start, inner.to_vec())
                            .expect("an inner chunk");
                        let part = selection.part(&chunk, &[0.0; 4096]).expect("its part");
                        4 * part.elements.len() + 8 * part.rows.expect("rows").len()
                    })
                    .sum();
                assert_eq!(lone.held, held, "{inner:?}, step {step}");
            }
        }

        /// Half the points of a 64 MiB shard at every position of a third
        /// axis are decoded whole: the rows named in the part of every inner
        /// chunk (64 MiB) outweigh the elements (32 MiB), and by inner chunk
        /// the read peaked 26 to 37% higher uncompressed. A 64th of the points
        /// are read by inner chunk.
        #[test]
        fn a_lone_shard_of_many_points_across_an_axis_is_decoded_whole() {
            let (slots, waiting) = (12, 17);
            for shape in [[64, 512, 512], [4096, 64, 64]] {
                let array = cube(shape, [1, shape[1], shape[2]]);
                let shards = Shards::new(array.as_ref()).expect("sharded");
                let points = shape[1] * shape[2];
                for encoded in [64 << 20, 17 << 20] {
                    let by_inner_chunk = |count| {
                        let selection = points_across(&array, &shards, 1, count);
                        LoneShard::new(&shards, &array.subset_all(), encoded, &selection)
                            .expect("sizes of the read")
                            .reads_by_inner_chunk(slots, waiting)
                    };
                    assert!(!by_inner_chunk(points / 2), "{shape:?}, {encoded} B");
                    assert!(by_inner_chunk(points / 64), "{shape:?}, {encoded} B");
                }
            }
        }
    }

    /// Pins the upstream behaviour that forced this mapper to exist. If
    /// a future zarrs makes `Display` numpy-safe, this fails and the
    /// workaround can go.
    #[test]
    fn zarrs_display_is_not_a_numpy_dtype_string() {
        assert_eq!(data_type::float64().to_string(), "float64 / <f8");
    }

    /// `codec_metadata_json`: the key the Python side caches zarr-python's
    /// codec description under (#128).
    mod codec_metadata {
        use super::super::codec_metadata_json;
        use serde_json::{Value, json};
        use zarrs::array::ArrayMetadataV3;

        fn metadata(shape: &[u64], chunk_grid: &Value, codecs: &Value, extra: &Value) -> String {
            let mut doc = json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": shape,
                "data_type": "float32",
                "chunk_grid": chunk_grid,
                "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
                "fill_value": "NaN",
                "codecs": codecs,
            });
            if let (Value::Object(doc), Value::Object(extra)) = (&mut doc, extra) {
                doc.extend(extra.clone());
            }
            let parsed: ArrayMetadataV3 = serde_json::from_value(doc).expect("valid metadata");
            codec_metadata_json(&parsed).expect("serialisable")
        }

        fn regular(chunk_shape: &[u64]) -> Value {
            json!({"name": "regular", "configuration": {"chunk_shape": chunk_shape}})
        }

        fn zstd(level: i64) -> Value {
            json!([
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "zstd", "configuration": {"level": level, "checksum": false}},
            ])
        }

        #[test]
        fn ignores_shape_chunks_attributes_and_dimension_names() {
            let a = metadata(&[10, 4], &regular(&[5, 4]), &zstd(3), &json!({}));
            let b = metadata(
                &[300, 7],
                &regular(&[300, 1]),
                &zstd(3),
                &json!({"attributes": {"units": "m"}, "dimension_names": ["x", "y"]}),
            );
            assert_eq!(a, b);
            let doc: Value = serde_json::from_str(&a).expect("JSON");
            assert_eq!(doc["shape"], json!([0, 0]));
            assert_eq!(doc["chunk_grid"], regular(&[1, 1]));
            assert_eq!(doc["fill_value"], json!("NaN"));
            assert!(doc.get("attributes").is_none());
            assert!(doc.get("dimension_names").is_none());
        }

        #[test]
        fn writes_every_codec_as_a_name_object() {
            // zarrs reads `{"name": "bytes"}` and would write it back as the
            // bare string, which zarr-python refuses.
            let codecs =
                json!([{"name": "bytes"}, {"name": "zstd", "configuration": {"level": 0}}]);
            let doc: Value =
                serde_json::from_str(&metadata(&[4], &regular(&[4]), &codecs, &json!({})))
                    .expect("JSON");
            assert_eq!(doc["codecs"][0], json!({"name": "bytes"}));
            assert_eq!(
                doc["codecs"][1],
                json!({"name": "zstd", "configuration": {"level": 0}})
            );
            assert_eq!(
                doc["chunk_key_encoding"],
                json!({"name": "default", "configuration": {"separator": "/"}})
            );
        }

        #[test]
        fn keeps_the_codecs_apart() {
            let a = metadata(&[10], &regular(&[5]), &zstd(3), &json!({}));
            let b = metadata(&[10], &regular(&[5]), &zstd(4), &json!({}));
            assert_ne!(a, b);
        }

        #[test]
        fn keeps_the_shard_grid_of_a_sharded_array() {
            let sharded = json!([{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [5],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "end",
                },
            }]);
            let a = metadata(&[40], &regular(&[20]), &sharded, &json!({}));
            let b = metadata(&[80], &regular(&[20]), &sharded, &json!({}));
            let c = metadata(&[40], &regular(&[10]), &sharded, &json!({}));
            assert_eq!(a, b);
            assert_ne!(a, c);
            let doc: Value = serde_json::from_str(&a).expect("JSON");
            assert_eq!(doc["chunk_grid"], regular(&[20]));
        }

        /// Every kind of chunk grid zarrs builds, but `regular`, for a 2-D
        /// array of shape `[8, 4]`.
        fn other_grids() -> [(&'static str, Value); 5] {
            let grid = |name: &str, configuration: Value| json!({"name": name, "configuration": configuration});
            let rectilinear = |chunk_shapes: Value| {
                grid(
                    "rectilinear",
                    json!({"kind": "inline", "chunk_shapes": chunk_shapes}),
                )
            };
            [
                ("edges", rectilinear(json!([[2, 6], [4]]))),
                ("runs", rectilinear(json!([[[2, 4]], [[2, 2]]]))),
                ("one size", rectilinear(json!([2, 4]))),
                (
                    "rectangular",
                    grid("rectangular", json!({"chunk_shape": [[2, 6], 4]})),
                ),
                (
                    "regular_bounded",
                    grid("zarrs.regular_bounded", json!({"chunk_shape": [6, 4]})),
                ),
            ]
        }

        /// A sharding codec of inner chunks of `chunk_shape`, around `codecs`.
        fn sharding(chunk_shape: &[u64], codecs: &Value) -> Value {
            json!({
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": chunk_shape,
                    "codecs": codecs,
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "end",
                },
            })
        }

        #[test]
        fn every_grid_of_an_unsharded_array_gives_one_string() {
            let on_regular = metadata(&[10, 4], &regular(&[5, 4]), &zstd(3), &json!({}));
            for (what, grid) in other_grids() {
                let on_grid = metadata(&[8, 4], &grid, &zstd(3), &json!({}));
                assert_eq!(on_grid, on_regular, "{what}");
            }
            let doc: Value = serde_json::from_str(&on_regular).expect("JSON");
            assert_eq!(doc["shape"], json!([0, 0]));
            assert_eq!(doc["chunk_grid"], regular(&[1, 1]));
        }

        #[test]
        fn a_sharded_array_off_a_regular_grid_gets_shards_of_one_inner_chunk() {
            let nested = sharding(&[2, 4], &json!([sharding(&[1, 2], &zstd(3))]));
            let transpose = json!({"name": "transpose", "configuration": {"order": [1, 0]}});
            for codecs in [
                json!([sharding(&[2, 4], &zstd(3))]),
                json!([nested]),
                json!([transpose, sharding(&[2, 4], &zstd(3))]),
            ] {
                // The shard of one inner chunk is a `regular` grid like any
                // other: an array stored on it has the same string.
                let expected = metadata(&[2, 4], &regular(&[2, 4]), &codecs, &json!({}));
                let doc: Value = serde_json::from_str(&expected).expect("JSON");
                assert_eq!(doc["shape"], json!([0, 0]));
                assert_eq!(doc["chunk_grid"], regular(&[2, 4]));
                for (what, grid) in other_grids() {
                    let on_grid = metadata(&[8, 4], &grid, &codecs, &json!({}));
                    assert_eq!(on_grid, expected, "{what}: {codecs}");
                }
            }
        }

        #[test]
        fn a_rectilinear_grid_of_no_dimensions_gets_an_empty_chunk_shape() {
            let grid = json!({
                "name": "rectilinear",
                "configuration": {"kind": "inline", "chunk_shapes": []},
            });
            let doc: Value =
                serde_json::from_str(&metadata(&[], &grid, &zstd(3), &json!({}))).expect("JSON");
            assert_eq!(doc["shape"], json!([]));
            assert_eq!(doc["chunk_grid"], regular(&[]));
        }
    }
}
