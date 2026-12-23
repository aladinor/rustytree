//! Reads of part of a shard (#160).
//!
//! A sharded array's chunk is a shard: an object holding many inner chunks,
//! each encoded on its own, and an index of where each one lies in it. A
//! read that selects part of a shard reads the index and only the byte
//! ranges of the inner chunks it touches, as zarr-python 3.4 does
//! (`ShardingCodec._load_partial_shard_maybe`). A read that touches every
//! inner chunk of a shard still fetches the shard whole, with one request,
//! as zarr-python does (`_is_total_shard`) and as rustytree did before; a
//! read of several shards then takes the index from those bytes
//! ([`Shards::index_in`]) and decodes the inner chunks one by one, as it
//! decodes the inner chunks of a partial read (#193).
//!
//! - [`Shards`] holds what a partial read of one array needs: the inner
//!   chunk shape and codecs, the index layout, and the indexes read so far.
//! - [`Shards::inner_chunks`] says which inner chunks of a shard a selection
//!   touches, or that it touches all of them.
//! - [`coalesce`] groups the byte ranges of those inner chunks into requests,
//!   with zarr-python's rule and limits.
//!
//! Only an array whose sole codec is `sharding_indexed` is read this way,
//! as zarr-python does (`pipeline_supports_partial_decode`): a codec before
//! or after the sharding codec changes which bytes hold which elements.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use tokio::sync::OnceCell;
use zarrs::array::codec::{
    CodecChain, ShardingCodec, ShardingCodecConfiguration, ShardingIndexLocation,
};
use zarrs::array::{
    Array, ArrayBytes, ArrayBytesDecodeIntoTarget, ArrayBytesRaw, ArrayCodecTraits, ArrayError,
    ArrayMetadata, ArrayShardedExt, ArraySubset, ArrayToBytesCodecTraits, BytesRepresentation,
    ChunkShapeTraits, CodecError, CodecMetadataOptions, CodecOptions, CodecTraits, DataType,
    FillValue, data_type, ravel_indices,
};
use zarrs_storage::byte_range::ByteRange;
use zarrs_storage::{AsyncReadableListableStorageTraits, AsyncReadableStorage, StorageHandle};

use crate::array::SHARDING_CODEC;
use crate::positions::Positions;
use crate::store::Snapshot;

/// Two inner chunks of a shard whose byte ranges are at most this many bytes
/// apart are fetched with one request: zarr-python's default
/// `sharding_coalesce_max_gap_bytes` (1 MiB).
pub(crate) const COALESCE_MAX_GAP_BYTES: u64 = 1 << 20;

/// The longest request that coalescing makes: zarr-python's default
/// `sharding_coalesce_max_bytes` (16 MiB). A single inner chunk longer than
/// this is still fetched, with a request of its own.
pub(crate) const COALESCE_MAX_BYTES: u64 = 16 << 20;

/// How many coalesced requests of one shard are in flight at once:
/// zarr-python's default `max_concurrency` of `Store.get_ranges`.
pub(crate) const RANGE_CONCURRENCY: usize = 10;

/// How many bytes of shard indexes one array handle keeps (only a handle on
/// a store that cannot change while it is open keeps any past a read; see
/// [`Shards`]).
///
/// An index is 16 bytes per inner chunk (offset and length), plus
/// [`SLOT_OVERHEAD_BYTES`] to keep it, so 1 MiB holds the indexes of 215
/// shards of 288 inner chunks, or 63 of 1024. Past the budget the least
/// recently used indexes are dropped, but the one read last is always kept,
/// whatever its size, so a series of reads through one shard reads its
/// index once.
const INDEX_CACHE_BYTES: usize = 1 << 20;

/// What keeping one index costs besides its entries, counted against
/// [`INDEX_CACHE_BYTES`]: the map entries, the slot and the index's own
/// allocation, about 200 bytes, rounded up. A shard of a few inner chunks
/// has an index of a few dozen bytes, so without it the budget could hold
/// tens of thousands of them.
const SLOT_OVERHEAD_BYTES: usize = 256;

/// The selected positions along one axis.
#[derive(Clone, Debug)]
pub(crate) enum AxisSelection {
    /// `start, start + step, ...` below `stop`. A selection that is not
    /// stepped has a `step` of 1.
    Stepped { start: u64, stop: u64, step: u64 },
    /// These positions, strictly increasing (#162): a list of positions,
    /// such as `isel(t=[0, 63])`, that is not evenly spaced.
    Positions(Positions),
}

impl AxisSelection {
    /// The strictly increasing `positions`.
    pub(crate) fn listed(positions: &[u64]) -> Self {
        Self::Positions(positions.into())
    }

    /// The positions `start..stop`, every one of them.
    pub(crate) fn range(start: u64, stop: u64) -> Self {
        Self::Stepped {
            start,
            stop,
            step: 1,
        }
    }

    /// How many positions it selects.
    pub(crate) fn len(&self) -> u64 {
        match *self {
            Self::Stepped { start, stop, step } => (stop - start).div_ceil(step),
            Self::Positions(ref positions) => positions.len() as u64,
        }
    }

    /// `(start, stop)` when it selects every position of that range.
    pub(crate) fn as_range(&self) -> Option<(u64, u64)> {
        match *self {
            Self::Stepped {
                start,
                stop,
                step: 1,
            } => Some((start, stop)),
            Self::Stepped { .. } | Self::Positions(_) => None,
        }
    }

    /// Every selected position, ascending.
    #[cfg(test)]
    pub(crate) fn positions(&self) -> impl Iterator<Item = u64> + '_ {
        std::iter::successors(self.first_from(0), |&p| self.first_from(p + 1))
    }

    /// The first selected position at or after `position`, if any.
    pub(crate) fn first_from(&self, position: u64) -> Option<u64> {
        match *self {
            Self::Stepped { start, stop, step } => {
                let first = if position <= start {
                    start
                } else {
                    let steps = (position - start).div_ceil(step);
                    start.checked_add(steps.checked_mul(step)?)?
                };
                (first < stop).then_some(first)
            }
            Self::Positions(ref positions) => positions.first_from(position),
        }
    }
}

/// The decoded size, in bytes, an inner chunk must reach for a shard whose
/// inner chunks a read all touches to be decoded inner chunk by inner chunk
/// (`read_whole_shard` in [`crate::array`]); a shard of smaller inner chunks
/// is decoded whole by zarrs, as before #193, which decodes many small inner
/// chunks faster than a task per batch of them can. Chosen from a sweep of
/// inner chunk sizes and counts (#208). Every read uses it
/// ([`Shards::min_inner_chunk_bytes`]).
pub(crate) const MIN_INNER_CHUNK_BYTES: usize = 4096;

/// What a partial read of a sharded array needs: the layout of its shards
/// (the inner chunk shape and codecs, and how the index is stored), built
/// once per array handle, and the indexes read so far ([`Shards::index`]).
///
/// How long the indexes are kept is the caller's choice: an array handle on
/// a store that cannot change while it is open (an icechunk session) keeps
/// one [`Shards`] for every read, made with [`Shards::keeping`], which keeps
/// only the indexes of shards that cannot change; any other read starts
/// from [`Shards::for_read`], whose indexes last for that read only.
pub(crate) struct Shards {
    layout: Arc<Layout>,
    indexes: IndexCache,
    /// For the [`Shards`] a handle keeps across reads: the snapshot that
    /// says, as each index is read, whether its shard can change
    /// ([`Snapshot::chunk_is_fixed`]). The index of a shard that can is
    /// used by the reads waiting for it and then dropped, so the next read
    /// reads it again. `None`: every index is kept for this [`Shards`]'s
    /// life (one read).
    snapshot: Option<Snapshot>,
    /// [`MIN_INNER_CHUNK_BYTES`] for every read; tests set another
    /// ([`Shards::with_min_inner_chunk_bytes`]) to run both decodes of a
    /// shard read whole on the same small arrays.
    min_inner_chunk_bytes: usize,
}

/// The layout of an array's shards, from its sharding codec.
struct Layout {
    inner_shape: Vec<NonZeroU64>,
    inner_codecs: Arc<CodecChain>,
    /// Decodes an index ([`ShardingCodec::decode_index`]).
    codec: ShardingCodec,
    index_codecs: CodecChain,
    index_location: ShardingIndexLocation,
}

impl Shards {
    /// The partial-read setup of `array`, or `None` when its chunks are read
    /// whole: it is not sharded, or a codec comes before or after the
    /// sharding codec, or the sharding configuration is one zarrs does not
    /// know.
    pub(crate) fn new<S: ?Sized>(array: &Array<S>) -> Option<Self> {
        if !array.is_exclusively_sharded() {
            return None;
        }
        let ArrayMetadata::V3(metadata) = array.metadata() else {
            return None;
        };
        let [codec] = metadata.codecs.as_slice() else {
            return None;
        };
        let configuration = codec
            .to_typed_configuration::<ShardingCodecConfiguration>()
            .ok()?;
        let ShardingCodecConfiguration::V1(v1) = &configuration else {
            return None;
        };
        let layout = Layout {
            inner_shape: v1.chunk_shape.clone(),
            inner_codecs: Arc::new(CodecChain::from_metadata(&v1.codecs).ok()?),
            codec: ShardingCodec::new_with_configuration(&configuration).ok()?,
            index_codecs: CodecChain::from_metadata(&v1.index_codecs).ok()?,
            index_location: v1.index_location,
        };
        Some(Self {
            layout: Arc::new(layout),
            indexes: IndexCache::new(INDEX_CACHE_BYTES),
            snapshot: None,
            min_inner_chunk_bytes: MIN_INNER_CHUNK_BYTES,
        })
    }

    /// These [`Shards`] with [`Shards::min_inner_chunk_bytes`] `bytes`.
    #[cfg(test)]
    pub(crate) fn with_min_inner_chunk_bytes(self, bytes: usize) -> Self {
        Self {
            min_inner_chunk_bytes: bytes,
            ..self
        }
    }

    /// These [`Shards`], to be kept across the reads of a handle on
    /// `snapshot`: an index is kept past the read that read it only when
    /// `snapshot` says its shard cannot change.
    pub(crate) fn keeping(self, snapshot: Snapshot) -> Self {
        Self {
            snapshot: Some(snapshot),
            ..self
        }
    }

    /// The same layout with no index read yet: for one read, whose indexes
    /// are dropped with it.
    pub(crate) fn for_read(&self) -> Self {
        Self {
            layout: Arc::clone(&self.layout),
            indexes: IndexCache::new(INDEX_CACHE_BYTES),
            snapshot: None,
            min_inner_chunk_bytes: self.min_inner_chunk_bytes,
        }
    }

    /// The shape of every inner chunk.
    pub(crate) fn inner_shape(&self) -> &[NonZeroU64] {
        &self.layout.inner_shape
    }

    /// The codecs of every inner chunk.
    pub(crate) fn inner_codecs(&self) -> &Arc<CodecChain> {
        &self.layout.inner_codecs
    }

    /// The decoded size an inner chunk must reach for a shard read whole to
    /// be decoded inner chunk by inner chunk: [`MIN_INNER_CHUNK_BYTES`],
    /// unless a test set another.
    pub(crate) fn min_inner_chunk_bytes(&self) -> usize {
        self.min_inner_chunk_bytes
    }

    /// How many inner chunks the shard of `shard_shape` holds along each
    /// axis. zarrs refuses an inner chunk shape that does not divide the
    /// shard shape when the array is opened.
    fn chunks_per_shard(&self, shard_shape: &[NonZeroU64]) -> Result<Vec<NonZeroU64>, ArrayError> {
        chunks_per_shard(shard_shape, &self.layout.inner_shape)
    }

    /// The inner chunks of the shard at `shard` (its box in the array) that
    /// hold a selected position, by their indices within the shard in
    /// row-major order, or `None` when that is every one of them, so the
    /// shard is read whole.
    ///
    /// An inner chunk wholly past the array edge (in the last shard along an
    /// axis whose length is not a multiple of the shard's) holds no position,
    /// so a read of such a shard is never whole.
    pub(crate) fn inner_chunks(
        &self,
        shard: &ArraySubset,
        axes: &[AxisSelection],
    ) -> Result<Option<Vec<Vec<u64>>>, ArrayError> {
        self.inner_chunks_with_cells(shard, axes, &[], &[Vec::new()])
    }

    /// [`Shards::inner_chunks`] of a pointwise selection (#176). Along the
    /// axes `point_axes` (ascending), the inner chunks that hold a point are
    /// not combined axis by axis: they are `cells`, each the indices within
    /// the shard, along `point_axes`, of an inner chunk that holds a point
    /// (distinct, so none is read twice). Along every other axis they are
    /// the ones `axes` selects, whose entries at `point_axes` are not used.
    /// The inner chunks are every combination of one cell and one inner
    /// chunk along each other axis, cells outermost, or `None` when that is
    /// every inner chunk of the shard, as zarr-python's `_is_total_shard`
    /// counts them.
    pub(crate) fn inner_chunks_with_cells(
        &self,
        shard: &ArraySubset,
        axes: &[AxisSelection],
        point_axes: &[usize],
        cells: &[Vec<u64>],
    ) -> Result<Option<Vec<Vec<u64>>>, ArrayError> {
        let shard_shape: Vec<NonZeroU64> = shard
            .shape()
            .iter()
            .map(|&n| {
                NonZeroU64::new(n)
                    .ok_or_else(|| ArrayError::Other("rustytree: empty shard".to_owned()))
            })
            .collect::<Result<_, _>>()?;
        let per_shard = self.chunks_per_shard(&shard_shape)?;
        let hits: Vec<Vec<u64>> = axes
            .iter()
            .zip(shard.start())
            .zip(&self.layout.inner_shape)
            .zip(&per_shard)
            .enumerate()
            .filter(|(i, _)| !point_axes.contains(i))
            .map(|(_, (((axis, &origin), inner), count))| {
                axis_hits(axis, origin, inner.get(), count.get())
            })
            .collect();
        // The cells and the hits along each other axis are distinct inner
        // chunks of the shard, so they cover it when they are as many.
        let touched = hits
            .iter()
            .map(|hit| hit.len() as u64)
            .fold(cells.len() as u64, u64::saturating_mul);
        let in_shard = per_shard
            .iter()
            .fold(1, |product: u64, n| product.saturating_mul(n.get()));
        if touched == in_shard {
            return Ok(None);
        }
        Ok(Some(with_cells(point_axes, cells, hits)))
    }

    /// The index of the shard at `shard_indices`, read from the store on the
    /// first call for that shard and kept for later calls on this [`Shards`]
    /// (see [`INDEX_CACHE_BYTES`]), or `None` for a shard that was never
    /// written.
    /// Concurrent calls for one shard make one request that finds the index
    /// or finds the shard missing; after a request that fails, the next
    /// waiting call makes its own. A shard found missing is not remembered
    /// past those calls, so a later read finds it once written; neither is
    /// the index of a shard that can change under a kept [`Shards`] (see
    /// [`Shards::keeping`]), so a later read reads it again.
    pub(crate) async fn index(
        &self,
        array: &Array<dyn AsyncReadableListableStorageTraits>,
        shard_indices: &[u64],
    ) -> Result<Option<Arc<ShardIndex>>, ArrayError> {
        self.indexes
            .get_or_fetch(shard_indices, || async {
                // Taken before the index read: a last-modified pin is
                // judged against the time the bytes may first have been
                // read.
                let read_from = std::time::SystemTime::now();
                let Some(index) = self.fetch_index(array, shard_indices).await? else {
                    return Ok(None);
                };
                // After the index read, which loaded the reference's
                // manifest into icechunk's cache: the lookup normally sends
                // no request of its own (only if that manifest was evicted
                // from the cache in between).
                let keep = match &self.snapshot {
                    Some(snapshot) => {
                        snapshot
                            .chunk_is_fixed(&array.chunk_key(shard_indices), read_from)
                            .await
                    }
                    None => true,
                };
                Ok(Some(Found {
                    index: Arc::new(index),
                    keep,
                }))
            })
            .await
    }

    /// Read and decode the index of the shard at `shard_indices`: one
    /// request for the index's bytes, at the start of the shard or at its end
    /// (a suffix range), as zarr-python requests it.
    async fn fetch_index(
        &self,
        array: &Array<dyn AsyncReadableListableStorageTraits>,
        shard_indices: &[u64],
    ) -> Result<Option<ShardIndex>, ArrayError> {
        let chunks_per_shard = self.chunks_per_shard(&array.chunk_shape(shard_indices)?)?;
        let mut index_shape = chunks_per_shard.clone();
        index_shape.push(NonZeroU64::new(2).expect("2 is not zero"));
        let BytesRepresentation::FixedSize(size) =
            self.layout.index_codecs.encoded_representation(
                &index_shape,
                &data_type::uint64(),
                &FillValue::from(u64::MAX.to_ne_bytes()),
            )?
        else {
            return Err(ArrayError::CodecError(CodecError::Other(
                "the shard index codecs must have a fixed-size output".to_owned(),
            )));
        };
        let range = match self.layout.index_location {
            ShardingIndexLocation::Start => ByteRange::FromStart(0, Some(size)),
            ShardingIndexLocation::End => ByteRange::Suffix(size),
        };
        let Some(bytes) = storage(array)
            .await?
            .get_partial(&array.chunk_key(shard_indices), range)
            .await?
        else {
            return Ok(None);
        };
        // These bytes are the index alone, so `decode_index` takes all of
        // them, wherever the index lies.
        self.decode_index(&bytes, &chunks_per_shard).map(Some)
    }

    /// The index of the shard at `shard_indices`, decoded from `shard`, the
    /// whole shard's bytes (#193). Not kept: a read that fetches a shard
    /// whole reads no index of its own.
    pub(crate) fn index_in(
        &self,
        array: &Array<dyn AsyncReadableListableStorageTraits>,
        shard_indices: &[u64],
        shard: &[u8],
    ) -> Result<ShardIndex, ArrayError> {
        let chunks_per_shard = self.chunks_per_shard(&array.chunk_shape(shard_indices)?)?;
        self.decode_index(shard, &chunks_per_shard)
    }

    /// Decode the index of a shard of `chunks_per_shard` inner chunks from
    /// `bytes`. zarrs's `decode_index` takes it from the start or the end of
    /// `bytes`, by the index location, as zarrs's own shard decode does.
    fn decode_index(
        &self,
        bytes: &[u8],
        chunks_per_shard: &[NonZeroU64],
    ) -> Result<ShardIndex, ArrayError> {
        ShardIndex::decode(
            &self.layout.codec,
            bytes,
            chunks_per_shard,
            &CodecOptions::default(),
        )
    }
}

/// How many inner chunks of `inner_shape` a shard of `shard_shape` holds
/// along each axis. zarrs refuses an inner chunk shape that does not divide
/// the shard shape when the array is opened.
fn chunks_per_shard(
    shard_shape: &[NonZeroU64],
    inner_shape: &[NonZeroU64],
) -> Result<Vec<NonZeroU64>, ArrayError> {
    shard_shape
        .iter()
        .zip(inner_shape)
        .map(|(shard, inner)| {
            NonZeroU64::new(shard.get() / inner.get())
                .filter(|_| shard.get() % inner.get() == 0)
                .ok_or_else(|| {
                    ArrayError::Other(format!(
                        "rustytree: inner chunk shape {inner_shape:?} does not divide shard shape {shard_shape:?}"
                    ))
                })
        })
        .collect()
}

/// Decode `encoded`, a chunk of `shape` of `array` encoded with `codecs`
/// (the array's, or the inner codecs of its shards), whole, as zarrs's
/// `CodecChain::decode` does, after [`check_shard_index`], and validate the
/// result as zarrs's own reads do.
pub(crate) fn decode_checked<'a, S: ?Sized>(
    array: &Array<S>,
    codecs: &CodecChain,
    encoded: ArrayBytesRaw<'a>,
    shape: &[NonZeroU64],
    options: &CodecOptions,
) -> Result<ArrayBytes<'a>, ArrayError> {
    let (data_type, fill_value) = (array.data_type(), array.fill_value());
    let (encoded, codecs) = check_shard_index(
        codecs,
        encoded,
        shape,
        data_type,
        fill_value,
        options,
        Nested::Ask(array.metadata()),
    )?;
    let bytes = codecs.decode(encoded, shape, data_type, fill_value, options)?;
    bytes.validate(shape.num_elements_u64(), data_type)?;
    Ok(bytes)
}

/// Decode `encoded`, a chunk of `shape` of `array` encoded with `codecs`,
/// whole into `target`, as zarrs's `CodecChain::decode_into` does, after
/// [`check_shard_index`].
pub(crate) fn decode_into_checked<S: ?Sized>(
    array: &Array<S>,
    codecs: &CodecChain,
    encoded: ArrayBytesRaw<'_>,
    shape: &[NonZeroU64],
    target: ArrayBytesDecodeIntoTarget<'_>,
    options: &CodecOptions,
) -> Result<(), ArrayError> {
    let (data_type, fill_value) = (array.data_type(), array.fill_value());
    let (encoded, codecs) = check_shard_index(
        codecs,
        encoded,
        shape,
        data_type,
        fill_value,
        options,
        Nested::Ask(array.metadata()),
    )?;
    Ok(codecs.decode_into(encoded, shape, data_type, fill_value, target, options)?)
}

/// Which inner shards [`check_shard_index`] checks, under the shard whose
/// index it checks.
#[derive(Clone, Copy)]
enum Nested<'m> {
    /// The array's own codecs: ask its metadata ([`nests_sharding`]), once
    /// the index has passed, whether its shards hold shards, and if so
    /// rebuild the codecs of each level ([`nested_levels`]).
    Ask(&'m ArrayMetadata),
    /// One level down: the codecs of the inner shards of each level below,
    /// outermost first (none: the inner chunks are not shards).
    Levels(&'m [CodecChain]),
}

/// Whether a sharding codec of the array of `metadata` lists
/// `sharding_indexed` among its inner codecs: its shards hold shards (nested
/// sharding). A look at the raw metadata, which allocates nothing, so that
/// an array without nested sharding pays only this for it.
fn nests_sharding(metadata: &ArrayMetadata) -> bool {
    let ArrayMetadata::V3(metadata) = metadata else {
        return false;
    };
    metadata
        .codecs
        .iter()
        .filter(|codec| codec.name() == SHARDING_CODEC)
        .filter_map(|codec| codec.configuration()?.get("codecs")?.as_array())
        .flatten()
        .any(|inner| inner.get("name").and_then(serde_json::Value::as_str) == Some(SHARDING_CODEC))
}

/// zarrs's sharding codec, decoding a shard whole, adds each inner chunk's
/// offset and length from the index without checking for overflow, and
/// panics on an entry whose end wraps `u64` (zarrs 0.23.14,
/// `sharding_codec.rs`, `decode` and `decode_into`; #210). When the
/// array-to-bytes codec of `codecs` is `sharding_indexed`, decode the index
/// of `encoded` (a chunk of `shape`) and check that every inner chunk it
/// lists as written lies inside the shard ([`ShardIndex::check_within`],
/// with zarrs's own error), as zarrs checks every one that does not wrap.
/// The index is dropped before zarrs decodes the shard (and its index
/// again). When the shard's inner chunks are shards themselves (nested
/// sharding, [`Nested`]), every one the index lists as written has its own
/// index checked the same way, to the depth the codecs nest: zarrs decodes
/// each whole within the shard. A compressor around an inner shard is then
/// decoded here and again by zarrs.
///
/// Returns the bytes left to decode and the codecs that decode them:
/// `encoded` and `codecs`, unless bytes-to-bytes codecs follow the sharding
/// codec (a compressor around it). Those are decoded here first, as zarrs's
/// chain decodes them, to reach the index, and the rest of the chain is
/// returned, so nothing is decoded twice.
fn check_shard_index<'a, 'c>(
    codecs: &'c CodecChain,
    encoded: ArrayBytesRaw<'a>,
    shape: &[NonZeroU64],
    data_type: &DataType,
    fill_value: &FillValue,
    options: &CodecOptions,
    nested: Nested<'_>,
) -> Result<(ArrayBytesRaw<'a>, Cow<'c, CodecChain>), ArrayError> {
    let Some(sharding) = codecs
        .array_to_bytes_codec()
        .as_any()
        .downcast_ref::<ShardingCodec>()
    else {
        return Ok((encoded, Cow::Borrowed(codecs)));
    };
    // The shard as the sharding codec sees it, past any array-to-array
    // codecs before it (a transpose), as zarrs's chain computes it.
    let (shard_shape, shard_data_type, shard_fill_value) =
        codecs.array_to_array_codecs().iter().try_fold(
            (shape.to_vec(), data_type.clone(), fill_value.clone()),
            |(shape, data_type, fill_value), codec| {
                codec.encoded_representation(&shape, &data_type, &fill_value)
            },
        )?;
    let (shard_shape, shard_data_type, shard_fill_value) =
        (shard_shape.as_slice(), &shard_data_type, &shard_fill_value);
    let outer = codecs.bytes_to_bytes_codecs();
    let (shard, rest) = if outer.is_empty() {
        (encoded, Cow::Borrowed(codecs))
    } else {
        // What each bytes-to-bytes codec decodes to, as zarrs's chain
        // computes it, innermost first.
        let mut decoded = Vec::with_capacity(outer.len());
        let mut next =
            sharding.encoded_representation(shard_shape, shard_data_type, shard_fill_value)?;
        for codec in outer {
            let encoded = codec.encoded_representation(&next);
            decoded.push(std::mem::replace(&mut next, encoded));
        }
        let mut bytes = encoded;
        for (codec, representation) in outer.iter().rev().zip(decoded.iter().rev()) {
            bytes = codec.decode(bytes, representation, options)?;
        }
        let rest = CodecChain::new(
            codecs.array_to_array_codecs().to_vec(),
            Arc::clone(codecs.array_to_bytes_codec()),
            Vec::new(),
        );
        (bytes, Cow::Owned(rest))
    };
    // zarrs's sharding codec divides a shard into inner chunks of its
    // partial decode granularity, which is its inner chunk shape.
    let inner_shape = sharding.partial_decode_granularity(shard_shape);
    let chunks_per_shard = chunks_per_shard(shard_shape, &inner_shape)?;
    let index = ShardIndex::decode(sharding, &shard, &chunks_per_shard, options)?;
    index.check_within(shard.len())?;
    let built;
    let levels = match nested {
        Nested::Ask(metadata) if nests_sharding(metadata) => {
            built = nested_levels(sharding)?;
            built.as_slice()
        }
        Nested::Ask(_) => &[],
        Nested::Levels(levels) => levels,
    };
    if let Some((inner, deeper)) = levels.split_first() {
        for range in index.written() {
            let bytes = shard.get(range?).ok_or_else(out_of_bounds)?;
            check_shard_index(
                inner,
                Cow::Borrowed(bytes),
                &inner_shape,
                shard_data_type,
                shard_fill_value,
                options,
                Nested::Levels(deeper),
            )?;
        }
    }
    Ok((shard, rest))
}

/// The codecs of the inner shards of `sharding`, of theirs, and so on,
/// outermost first, as long as each holds shards: rebuilt from each codec's
/// configuration (zarrs keeps a sharding codec's inner codecs private), once
/// a shard decoded whole.
fn nested_levels(sharding: &ShardingCodec) -> Result<Vec<CodecChain>, ArrayError> {
    let mut levels = Vec::new();
    let mut chain = inner_codecs(sharding)?;
    while let Some(next) = chain
        .array_to_bytes_codec()
        .as_any()
        .downcast_ref::<ShardingCodec>()
    {
        let next = inner_codecs(next)?;
        levels.push(std::mem::replace(&mut chain, next));
    }
    Ok(levels)
}

/// The inner codecs of `sharding`, rebuilt from its configuration.
fn inner_codecs(sharding: &ShardingCodec) -> Result<CodecChain, ArrayError> {
    let invalid = |err: &dyn std::fmt::Display| {
        ArrayError::Other(format!("rustytree: sharding codec configuration: {err}"))
    };
    let configuration = sharding
        .configuration_v3(&CodecMetadataOptions::default())
        .ok_or_else(|| invalid(&"none"))?;
    let ShardingCodecConfiguration::V1(v1) = configuration
        .to_typed::<ShardingCodecConfiguration>()
        .map_err(|err| invalid(&err))?
    else {
        return Err(invalid(&"unknown version"));
    };
    CodecChain::from_metadata(&v1.codecs).map_err(|err| invalid(&err))
}

/// The inner chunks along one axis of a shard that hold a selected
/// position: the shard starts at `origin` and holds `count` inner chunks of
/// `len` along the axis.
fn axis_hits(axis: &AxisSelection, origin: u64, len: u64, count: u64) -> Vec<u64> {
    let mut hits = Vec::new();
    let mut position = axis.first_from(origin);
    while let Some(p) = position {
        let j = (p - origin) / len;
        if j >= count {
            break;
        }
        hits.push(j);
        position = axis.first_from(origin + (j + 1) * len);
    }
    hits
}

/// Every combination of one value per axis of `axes`, in row-major order
/// (the last axis varies fastest). One empty combination for no axes; none
/// when an axis is empty.
pub(crate) fn row_major(axes: Vec<Vec<u64>>) -> impl Iterator<Item = Vec<u64>> {
    let count: usize = axes.iter().map(Vec::len).product();
    (0..count).map(move |flat| {
        let mut rest = flat;
        let mut combination: Vec<u64> = axes
            .iter()
            .rev()
            .map(|axis| {
                let value = axis[rest % axis.len()];
                rest /= axis.len();
                value
            })
            .collect();
        combination.reverse();
        combination
    })
}

/// Every combination of one of `cells` (values along the axes `point_axes`,
/// ascending) and one value along each other axis from `others` (one list
/// per other axis, in axis order), as indices over all the axes: cells
/// outermost, then [`row_major`] over `others`. With no point axes and one
/// empty cell this is [`row_major`] of `others`.
pub(crate) fn with_cells(
    point_axes: &[usize],
    cells: &[Vec<u64>],
    others: Vec<Vec<u64>>,
) -> Vec<Vec<u64>> {
    debug_assert!(point_axes.is_sorted(), "point axes ascending");
    if point_axes.is_empty() && cells.len() == 1 {
        return row_major(others).collect();
    }
    let dims = point_axes.len() + others.len();
    let combinations: Vec<Vec<u64>> = row_major(others).collect();
    let mut all = Vec::with_capacity(cells.len() * combinations.len());
    for cell in cells {
        for other in &combinations {
            let (mut c, mut o) = (0, 0);
            let mut indices = Vec::with_capacity(dims);
            for axis in 0..dims {
                if point_axes.get(c) == Some(&axis) {
                    indices.push(cell[c]);
                    c += 1;
                } else {
                    indices.push(other[o]);
                    o += 1;
                }
            }
            all.push(indices);
        }
    }
    all
}

/// The decoded index of one shard: per inner chunk, row-major over the
/// inner chunk grid of the shard, its byte offset and length in the shard.
pub(crate) struct ShardIndex {
    entries: Vec<u64>,
    chunks_per_shard: Vec<u64>,
}

/// zarrs's own error for an index entry outside its shard.
pub(crate) fn out_of_bounds() -> ArrayError {
    ArrayError::CodecError(CodecError::Other(
        "The shard index references out-of-bounds bytes. The chunk may be corrupted.".to_owned(),
    ))
}

impl ShardIndex {
    /// Decode the index of a shard of `chunks_per_shard` inner chunks,
    /// encoded with `codec`, from `bytes`: zarrs's `decode_index` takes it
    /// from the start or the end of `bytes`, by the index location, as
    /// zarrs's own shard decode does.
    fn decode(
        codec: &ShardingCodec,
        bytes: &[u8],
        chunks_per_shard: &[NonZeroU64],
        options: &CodecOptions,
    ) -> Result<Self, ArrayError> {
        Ok(Self {
            entries: codec.decode_index(bytes, chunks_per_shard, options)?,
            chunks_per_shard: chunks_per_shard.iter().map(|n| n.get()).collect(),
        })
    }

    /// The byte range of the inner chunk at `inner` (its indices within the
    /// shard) as `(offset, length)`, or `None` for an inner chunk that was
    /// never written (offset and length both `u64::MAX`).
    pub(crate) fn range(&self, inner: &[u64]) -> Result<Option<(u64, u64)>, ArrayError> {
        let bad = || {
            ArrayError::CodecError(CodecError::Other(format!(
                "rustytree: inner chunk {inner:?} is outside the shard index"
            )))
        };
        if inner.len() != self.chunks_per_shard.len() {
            return Err(bad());
        }
        let flat = ravel_indices(inner, &self.chunks_per_shard).ok_or_else(bad)?;
        let flat = usize::try_from(flat).map_err(|_| bad())?;
        let (Some(&offset), Some(&length)) =
            (self.entries.get(2 * flat), self.entries.get(2 * flat + 1))
        else {
            return Err(bad());
        };
        if offset == u64::MAX && length == u64::MAX {
            return Ok(None);
        }
        if offset.checked_add(length).is_none() {
            return Err(ArrayError::CodecError(CodecError::Other(format!(
                "rustytree: the shard index gives inner chunk {inner:?} an invalid byte range"
            ))));
        }
        Ok(Some((offset, length)))
    }

    /// Check that every inner chunk the index lists as written lies inside a
    /// shard of `shard_len` bytes, with zarrs's error for one that does not.
    fn check_within(&self, shard_len: usize) -> Result<(), ArrayError> {
        self.written().try_for_each(|range| {
            if range?.end <= shard_len {
                Ok(())
            } else {
                Err(out_of_bounds())
            }
        })
    }

    /// The byte range of every inner chunk the index lists as written, in
    /// the order of the index.
    fn written(&self) -> impl Iterator<Item = Result<std::ops::Range<usize>, ArrayError>> + '_ {
        let (entries, _) = self.entries.as_chunks::<2>();
        entries
            .iter()
            .filter(|&&[offset, length]| !(offset == u64::MAX && length == u64::MAX))
            .map(|&[offset, length]| {
                let start = usize::try_from(offset).map_err(|_| out_of_bounds())?;
                let length = usize::try_from(length).map_err(|_| out_of_bounds())?;
                Ok(start..start.checked_add(length).ok_or_else(out_of_bounds)?)
            })
    }

    /// Every inner chunk of the shard, by its indices within the shard, in
    /// row-major order.
    pub(crate) fn inner_chunks(&self) -> impl Iterator<Item = Vec<u64>> + use<> {
        row_major(
            self.chunks_per_shard
                .iter()
                .map(|&count| (0..count).collect())
                .collect(),
        )
    }

    /// The bytes this index holds in memory.
    fn size(&self) -> usize {
        size_of_val(self.entries.as_slice())
    }
}

/// One request of a partial shard read: the bytes `start..end` of the shard,
/// which hold the inner chunks `members` (each with its offset and length in
/// the shard), sorted by offset.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RangeGroup<T> {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) members: Vec<(T, u64, u64)>,
}

/// Group byte ranges, given as `(item, offset, length)`, into requests, as
/// zarr-python's `coalesce_ranges` does: sorted by offset, a range joins the
/// request before it when the gap between them is at most
/// [`COALESCE_MAX_GAP_BYTES`] and the request would span at most
/// [`COALESCE_MAX_BYTES`]; otherwise it starts a request of its own.
pub(crate) fn coalesce<T>(mut ranges: Vec<(T, u64, u64)>) -> Vec<RangeGroup<T>> {
    ranges.sort_by_key(|&(_, offset, _)| offset);
    let mut groups: Vec<RangeGroup<T>> = Vec::new();
    for (item, offset, length) in ranges {
        let end = offset + length;
        if let Some(group) = groups.last_mut()
            && offset.saturating_sub(group.end) <= COALESCE_MAX_GAP_BYTES
            && group.end.max(end) - group.start <= COALESCE_MAX_BYTES
        {
            group.end = group.end.max(end);
            group.members.push((item, offset, length));
            continue;
        }
        groups.push(RangeGroup {
            start: offset,
            end,
            members: vec![(item, offset, length)],
        });
    }
    groups
}

/// The store `array` reads its chunks from, through its storage
/// transformers, as zarrs's own chunk reads reach it.
pub(crate) async fn storage(
    array: &Array<dyn AsyncReadableListableStorageTraits>,
) -> Result<AsyncReadableStorage, ArrayError> {
    let handle = Arc::new(StorageHandle::new(array.storage()));
    Ok(array
        .storage_transformers()
        .create_async_readable_transformer(handle)
        .await?)
}

/// The shard indexes one array handle has read, with a byte budget.
///
/// Each shard has a slot whose cell is filled by the first read that needs
/// it; reads of the same shard at the same time wait for that one request
/// instead of making their own, also when it finds the shard missing or
/// finds an index not to keep (after a request that fails, the next waiting
/// read tries again). When the indexes held come to more than the budget,
/// the least recently used are dropped, down to the budget, but the one
/// just used always stays. A slot left without an index to keep (the shard
/// was missing, its index could not be read or may not be kept, or the read
/// was dropped before it finished) is removed, so a later read asks the
/// store again.
///
/// Lock order: the `state` lock is a `std` mutex, taken only between
/// awaits and never held across one. The fetch runs inside the slot's
/// cell (a `tokio` `OnceCell`), with no `state` lock held, and may take the
/// icechunk session's read lock there ([`Snapshot::chunk_is_fixed`]).
struct IndexCache {
    budget: usize,
    state: Mutex<CacheState>,
}

/// An index a fetch found, and whether the cache may keep it past the
/// reads waiting for it.
#[derive(Clone)]
struct Found {
    index: Arc<ShardIndex>,
    keep: bool,
}

/// A slot's cell: empty until the first read of the shard's index ends,
/// then the index, or `None` for a shard that was never written.
type IndexCell = Arc<OnceCell<Option<Found>>>;

#[derive(Default)]
struct CacheState {
    slots: HashMap<Vec<u64>, Slot>,
    /// The keys of the counted slots (those holding an index), by their last
    /// use, least recent first.
    by_use: BTreeMap<u64, Vec<u64>>,
    /// Counts uses, to order the slots by their last use; every use gets a
    /// value of its own.
    clock: u64,
    /// The bytes the counted slots hold (`Slot::size`).
    held: usize,
}

struct Slot {
    cell: IndexCell,
    last_used: u64,
    /// The bytes counted for this slot in `CacheState::held`: its index and
    /// [`SLOT_OVERHEAD_BYTES`]; 0 until it holds an index.
    size: usize,
}

impl IndexCache {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            state: Mutex::new(CacheState::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, CacheState> {
        // Nothing under the lock can panic between two updates that belong
        // together (only an allocation could, and that aborts), so the state
        // a panicking holder leaves is consistent.
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    async fn get_or_fetch<F, Fut>(
        &self,
        key: &[u64],
        fetch: F,
    ) -> Result<Option<Arc<ShardIndex>>, ArrayError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Option<Found>, ArrayError>>,
    {
        let cell = {
            let mut state = self.lock();
            let CacheState {
                slots,
                by_use,
                clock,
                ..
            } = &mut *state;
            *clock += 1;
            let slot = slots.entry(key.to_vec()).or_insert_with(|| Slot {
                cell: Arc::new(OnceCell::new()),
                last_used: *clock,
                size: 0,
            });
            if slot.size > 0
                && let Some(key) = by_use.remove(&slot.last_used)
            {
                by_use.insert(*clock, key);
            }
            slot.last_used = *clock;
            Arc::clone(&slot.cell)
        };
        // Removes the slot on every way out but a found index to keep, a
        // dropped read included.
        let _unkept = UnkeptSlot {
            cache: self,
            key,
            cell: &cell,
        };
        let found = cell.get_or_try_init(fetch).await?.clone();
        if let Some(Found { index, keep: true }) = &found {
            self.lock().hold(key, &cell, index.size(), self.budget);
        }
        Ok(found.map(|found| found.index))
    }
}

/// On drop, removes the slot of `key` if it still holds `cell` and `cell`
/// holds no index to keep.
struct UnkeptSlot<'a> {
    cache: &'a IndexCache,
    key: &'a [u64],
    cell: &'a IndexCell,
}

impl Drop for UnkeptSlot<'_> {
    fn drop(&mut self) {
        if matches!(self.cell.get(), Some(Some(Found { keep: true, .. }))) {
            return;
        }
        let mut state = self.cache.lock();
        if state
            .slots
            .get(self.key)
            .is_some_and(|slot| Arc::ptr_eq(&slot.cell, self.cell))
        {
            state.remove(self.key);
        }
    }
}

impl CacheState {
    /// Count the index of `key`'s slot, `size` bytes, if the slot still
    /// holds `cell` and is not counted yet; then drop the least recently used
    /// counted slots, other than `key`'s, while more than `budget` bytes are
    /// held. Each slot dropped costs a lookup in the order of use, not a scan.
    fn hold(&mut self, key: &[u64], cell: &IndexCell, size: usize, budget: usize) {
        if let Some(slot) = self.slots.get_mut(key)
            && Arc::ptr_eq(&slot.cell, cell)
            && slot.size == 0
        {
            slot.size = size + SLOT_OVERHEAD_BYTES;
            self.held += slot.size;
            self.by_use.insert(slot.last_used, key.to_vec());
        }
        while self.held > budget {
            // `key` is used last, so the first other key is found at once,
            // unless reads of other shards have used theirs since.
            let Some(oldest) = self
                .by_use
                .values()
                .find(|other| other.as_slice() != key)
                .cloned()
            else {
                break;
            };
            self.remove(&oldest);
        }
    }

    fn remove(&mut self, key: &[u64]) {
        if let Some(slot) = self.slots.remove(key) {
            self.held -= slot.size;
            if slot.size > 0 {
                self.by_use.remove(&slot.last_used);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use zarrs::array::ArrayError;

    use super::{
        AxisSelection, COALESCE_MAX_BYTES, COALESCE_MAX_GAP_BYTES, Found, INDEX_CACHE_BYTES,
        IndexCache, RangeGroup, SLOT_OVERHEAD_BYTES, ShardIndex, Slot, axis_hits, coalesce,
        row_major, with_cells,
    };

    /// `ShardIndex::check_within` (#208): every written inner chunk inside
    /// the shard passes, an unwritten one is skipped, and one past the end
    /// or whose end wraps `u64` fails.
    #[test]
    fn a_shard_index_is_checked_against_the_shard() {
        let index = |entries: Vec<u64>| ShardIndex {
            chunks_per_shard: vec![(entries.len() / 2) as u64],
            entries,
        };
        assert!(
            index(vec![0, 16, u64::MAX, u64::MAX, 16, 16])
                .check_within(32)
                .is_ok()
        );
        assert!(index(vec![0, 16, 20, 16]).check_within(32).is_err());
        assert!(index(vec![u64::MAX - 1, 16]).check_within(32).is_err());
    }

    fn axis(start: u64, end: u64, by: u64) -> AxisSelection {
        AxisSelection::Stepped {
            start,
            stop: end,
            step: by,
        }
    }

    fn positions(positions: &[u64]) -> AxisSelection {
        AxisSelection::listed(positions)
    }

    #[test]
    fn first_from_finds_the_next_listed_position() {
        let a = positions(&[0, 3, 4, 17, 63]);
        assert_eq!(a.first_from(0), Some(0));
        assert_eq!(a.first_from(1), Some(3));
        assert_eq!(a.first_from(3), Some(3));
        assert_eq!(a.first_from(4), Some(4));
        assert_eq!(a.first_from(5), Some(17));
        assert_eq!(a.first_from(18), Some(63));
        assert_eq!(a.first_from(63), Some(63));
        assert_eq!(a.first_from(64), None);
        assert_eq!(a.first_from(u64::MAX), None);
        // One position; none.
        assert_eq!(positions(&[9]).first_from(0), Some(9));
        assert_eq!(positions(&[9]).first_from(10), None);
        assert_eq!(positions(&[]).first_from(0), None);
    }

    #[test]
    fn axis_hits_of_positions_are_the_inner_chunks_holding_one() {
        // A shard at 64 holding 8 inner chunks of 8 (64..128).
        // Positions at the first and the last element of the shard, and at
        // both ends of one inner chunk (80 and 87 are inner chunk 2).
        assert_eq!(
            axis_hits(&positions(&[64, 80, 87, 127]), 64, 8, 8),
            vec![0, 2, 7]
        );
        // On inner chunk boundaries: 71 ends inner chunk 0, 72 starts 1.
        assert_eq!(axis_hits(&positions(&[71, 72]), 64, 8, 8), vec![0, 1]);
        // Positions before and after the shard are not its own.
        assert_eq!(
            axis_hits(&positions(&[0, 63, 100, 128, 500]), 64, 8, 8),
            vec![4]
        );
        // None in the shard.
        assert_eq!(
            axis_hits(&positions(&[0, 63, 128]), 64, 8, 8),
            Vec::<u64>::new()
        );
        // One in every inner chunk: the shard is read whole.
        assert_eq!(
            axis_hits(&positions(&[64, 75, 80, 95, 96, 104, 119, 120]), 64, 8, 8),
            (0..8).collect::<Vec<_>>()
        );
    }

    #[test]
    fn first_from_finds_the_next_selected_position() {
        let a = axis(3, 20, 4); // 3, 7, 11, 15, 19
        assert_eq!(a.first_from(0), Some(3));
        assert_eq!(a.first_from(3), Some(3));
        assert_eq!(a.first_from(4), Some(7));
        assert_eq!(a.first_from(19), Some(19));
        assert_eq!(a.first_from(20), None);
        assert_eq!(axis(0, 10, 1).first_from(9), Some(9));
        assert_eq!(axis(0, 10, 1).first_from(10), None);
        // The next position would pass `u64::MAX`: none, not a wrap.
        assert_eq!(
            axis(1, u64::MAX, u64::MAX - 2).first_from(2),
            Some(u64::MAX - 1)
        );
        assert_eq!(axis(2, u64::MAX, u64::MAX - 1).first_from(3), None);
    }

    #[test]
    fn axis_hits_are_the_inner_chunks_holding_a_selected_position() {
        // A shard at 64 holding 8 inner chunks of 8 (64..128).
        assert_eq!(
            axis_hits(&axis(0, 200, 1), 64, 8, 8),
            (0..8).collect::<Vec<_>>()
        );
        assert_eq!(axis_hits(&axis(74, 75, 1), 64, 8, 8), vec![1]);
        assert_eq!(axis_hits(&axis(70, 90, 1), 64, 8, 8), vec![0, 1, 2, 3]);
        // Steps longer than an inner chunk skip the ones between.
        assert_eq!(axis_hits(&axis(0, 200, 16), 64, 8, 8), vec![0, 2, 4, 6]);
        assert_eq!(axis_hits(&axis(65, 200, 20), 64, 8, 8), vec![0, 2, 5, 7]);
        // Steps shorter than an inner chunk hit every one in the range.
        assert_eq!(
            axis_hits(&axis(64, 128, 3), 64, 8, 8),
            (0..8).collect::<Vec<_>>()
        );
        // Nothing selected in the shard.
        assert_eq!(axis_hits(&axis(0, 64, 1), 64, 8, 8), Vec::<u64>::new());
        assert_eq!(axis_hits(&axis(130, 140, 1), 64, 8, 8), Vec::<u64>::new());
        // A selection that ends at the array edge inside a ragged last shard
        // (the array is 100 long): inner chunks 5..8 lie past it.
        assert_eq!(axis_hits(&axis(64, 100, 1), 64, 8, 8), vec![0, 1, 2, 3, 4]);
    }

    fn group(start: u64, end: u64, members: &[(u32, u64, u64)]) -> RangeGroup<u32> {
        RangeGroup {
            start,
            end,
            members: members.to_vec(),
        }
    }

    #[test]
    fn coalesces_like_zarr_python() {
        // Adjacent ranges, given out of order, make one request.
        assert_eq!(
            coalesce(vec![(1, 100, 50), (0, 0, 100), (2, 150, 10)]),
            vec![group(0, 160, &[(0, 0, 100), (1, 100, 50), (2, 150, 10)])]
        );
        // A gap of exactly the limit is bridged; one byte more is not.
        let gap = COALESCE_MAX_GAP_BYTES;
        assert_eq!(
            coalesce(vec![(0, 0, 10), (1, 10 + gap, 10)]),
            vec![group(0, 20 + gap, &[(0, 0, 10), (1, 10 + gap, 10)])]
        );
        assert_eq!(
            coalesce(vec![(0, 0, 10), (1, 11 + gap, 10)]),
            vec![
                group(0, 10, &[(0, 0, 10)]),
                group(11 + gap, 21 + gap, &[(1, 11 + gap, 10)])
            ]
        );
        // A request never grows past the limit; a range longer than it gets
        // a request of its own.
        let max = COALESCE_MAX_BYTES;
        assert_eq!(
            coalesce(vec![(0, 0, max - 10), (1, max - 10, 10), (2, max, 1)]),
            vec![
                group(0, max, &[(0, 0, max - 10), (1, max - 10, 10)]),
                group(max, max + 1, &[(2, max, 1)])
            ]
        );
        assert_eq!(
            coalesce(vec![(0, 0, 2 * max)]),
            vec![group(0, 2 * max, &[(0, 0, 2 * max)])]
        );
        assert_eq!(coalesce(Vec::<(u32, u64, u64)>::new()), vec![]);
    }

    /// An index of `count` inner chunks along one axis, all at offset 0 with
    /// length 1: `16 * count` bytes.
    fn index_of(count: u64) -> ShardIndex {
        ShardIndex {
            entries: [0, 1].repeat(usize::try_from(count).expect("small")),
            chunks_per_shard: vec![count],
        }
    }

    #[test]
    fn row_major_combinations() {
        let all: Vec<Vec<u64>> = row_major(vec![vec![1, 2], vec![5], vec![7, 8]]).collect();
        assert_eq!(
            all,
            [[1, 5, 7], [1, 5, 8], [2, 5, 7], [2, 5, 8]].map(Vec::from)
        );
        assert_eq!(row_major(vec![]).collect::<Vec<_>>(), [Vec::<u64>::new()]);
        assert_eq!(row_major(vec![vec![1], vec![]]).count(), 0);
    }

    /// `with_cells` puts each cell's values at the point axes and the other
    /// axes' values between and after them, cells outermost, the other axes
    /// row-major; with no point axes it is `row_major`.
    #[test]
    fn with_cells_interleaves_the_point_axes() {
        let all = with_cells(
            &[0, 2],
            &[vec![1, 7], vec![4, 0]],
            vec![vec![5, 6], vec![8, 9]],
        );
        assert_eq!(
            all,
            [
                [1, 5, 7, 8],
                [1, 5, 7, 9],
                [1, 6, 7, 8],
                [1, 6, 7, 9],
                [4, 5, 0, 8],
                [4, 5, 0, 9],
                [4, 6, 0, 8],
                [4, 6, 0, 9],
            ]
            .map(Vec::from)
        );
        assert_eq!(
            with_cells(&[1], &[vec![3]], vec![vec![0], vec![2, 4]]),
            [[0, 3, 2], [0, 3, 4]].map(Vec::from)
        );
        assert_eq!(
            with_cells(&[], &[vec![]], vec![vec![1, 2], vec![5]]),
            [[1, 5], [2, 5]].map(Vec::from)
        );
        assert_eq!(with_cells(&[0], &[], vec![vec![1]]), Vec::<Vec<u64>>::new());
    }

    #[test]
    fn shard_index_ranges() {
        let index = ShardIndex {
            entries: vec![0, 10, u64::MAX, u64::MAX, 10, 5, u64::MAX - 1, 2],
            chunks_per_shard: vec![2, 2],
        };
        assert_eq!(index.range(&[0, 0]).expect("in the shard"), Some((0, 10)));
        assert_eq!(index.range(&[0, 1]).expect("in the shard"), None);
        assert_eq!(index.range(&[1, 0]).expect("in the shard"), Some((10, 5)));
        // An offset and length past `u64::MAX`, and indices outside the shard.
        assert!(index.range(&[1, 1]).is_err());
        assert!(index.range(&[2, 0]).is_err());
        assert!(index.range(&[0]).is_err());
        assert_eq!(index.size(), 64);
    }

    /// Run `get_or_fetch` for `key`, counting the fetch in `fetches`; the
    /// fetch yields once before answering `answer`, an index the cache may
    /// keep.
    async fn get(
        cache: &IndexCache,
        key: u64,
        fetches: &AtomicUsize,
        answer: Result<Option<u64>, ()>,
    ) -> Result<Option<Arc<ShardIndex>>, ArrayError> {
        get_keeping(cache, key, fetches, answer, true).await
    }

    /// [`get`], with an index the cache may keep only if `keep`.
    async fn get_keeping(
        cache: &IndexCache,
        key: u64,
        fetches: &AtomicUsize,
        answer: Result<Option<u64>, ()>,
        keep: bool,
    ) -> Result<Option<Arc<ShardIndex>>, ArrayError> {
        cache
            .get_or_fetch(&[key], || async move {
                fetches.fetch_add(1, Ordering::SeqCst);
                tokio::task::yield_now().await;
                answer
                    .map(|found| {
                        found.map(|count| Found {
                            index: Arc::new(index_of(count)),
                            keep,
                        })
                    })
                    .map_err(|()| ArrayError::Other("unreadable".to_owned()))
            })
            .await
    }

    /// The keys of `cache`'s slots, once its state is checked: the order of
    /// use names each counted slot (one holding an index) at its last use and
    /// nothing else, and `held` is the sum of the counted sizes.
    fn keys(cache: &IndexCache) -> Vec<u64> {
        let state = cache.lock();
        let counted: Vec<(&Vec<u64>, &Slot)> = state
            .slots
            .iter()
            .filter(|(_, slot)| slot.size > 0)
            .collect();
        assert_eq!(state.by_use.len(), counted.len());
        for (key, slot) in &counted {
            assert_eq!(state.by_use.get(&slot.last_used), Some(*key));
        }
        let sizes: usize = counted.iter().map(|(_, slot)| slot.size).sum();
        assert_eq!(state.held, sizes);
        let mut keys: Vec<u64> = state.slots.keys().map(|key| key[0]).collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn concurrent_reads_of_one_index_make_one_fetch() {
        crate::runtime::handle().block_on(async {
            for answer in [Ok(Some(4)), Ok(None), Err(())] {
                let cache = IndexCache::new(1 << 20);
                let fetches = AtomicUsize::new(0);
                let (a, b) = futures::join!(
                    get(&cache, 7, &fetches, answer),
                    get(&cache, 7, &fetches, answer)
                );
                // A failed fetch leaves the cell empty, and tokio's `OnceCell`
                // lets the next waiter try again: a read error may not last.
                let first = if answer.is_err() { 2 } else { 1 };
                assert_eq!(fetches.load(Ordering::SeqCst), first, "{answer:?}");
                match answer {
                    Ok(Some(_)) => {
                        let (a, b) = (a.expect("read"), b.expect("read"));
                        assert!(Arc::ptr_eq(&a.expect("found"), &b.expect("found")));
                        assert_eq!(keys(&cache), [7]);
                    }
                    Ok(None) => {
                        assert!(a.expect("read").is_none() && b.expect("read").is_none());
                        assert_eq!(keys(&cache), [0_u64; 0]);
                    }
                    Err(()) => {
                        assert!(a.is_err() && b.is_err());
                        assert_eq!(keys(&cache), [0_u64; 0]);
                    }
                }
                // Nothing but a found index is kept: a later read asks again.
                get(&cache, 7, &fetches, answer).await.ok();
                let again = usize::from(answer != Ok(Some(4)));
                assert_eq!(fetches.load(Ordering::SeqCst), first + again, "{answer:?}");
            }
        });
    }

    /// An index that may not be kept (its shard can change) is shared by
    /// the reads waiting for it, as any other, and then dropped: it is never
    /// counted, never pushes a kept index out, and the next read fetches it
    /// again.
    #[test]
    fn an_index_not_to_keep_serves_only_the_reads_waiting_for_it() {
        crate::runtime::handle().block_on(async {
            let slot = 64 + SLOT_OVERHEAD_BYTES;
            let cache = IndexCache::new(slot);
            let fetches = AtomicUsize::new(0);
            get(&cache, 1, &fetches, Ok(Some(4))).await.expect("read");
            let (a, b) = futures::join!(
                get_keeping(&cache, 2, &fetches, Ok(Some(4)), false),
                get_keeping(&cache, 2, &fetches, Ok(Some(4)), false)
            );
            assert_eq!(fetches.load(Ordering::SeqCst), 2);
            let (a, b) = (a.expect("read"), b.expect("read"));
            assert!(Arc::ptr_eq(&a.expect("found"), &b.expect("found")));
            assert_eq!(keys(&cache), [1]);
            assert_eq!(cache.lock().held, slot);
            for _ in 0..2 {
                get_keeping(&cache, 2, &fetches, Ok(Some(4)), false)
                    .await
                    .expect("read")
                    .expect("found");
            }
            assert_eq!(fetches.load(Ordering::SeqCst), 4);
            get(&cache, 1, &fetches, Ok(Some(4))).await.expect("read");
            assert_eq!(fetches.load(Ordering::SeqCst), 4, "the kept index stays");
            assert_eq!(keys(&cache), [1]);
        });
    }

    #[test]
    fn the_least_recently_used_indexes_go_first() {
        crate::runtime::handle().block_on(async {
            // Room for three indexes of 4 inner chunks (64 bytes each).
            let slot = 64 + SLOT_OVERHEAD_BYTES;
            let cache = IndexCache::new(3 * slot);
            let fetches = AtomicUsize::new(0);
            for key in [1, 2, 3] {
                get(&cache, key, &fetches, Ok(Some(4))).await.expect("read");
            }
            get(&cache, 1, &fetches, Ok(Some(4))).await.expect("read");
            get(&cache, 4, &fetches, Ok(Some(4))).await.expect("read");
            assert_eq!(keys(&cache), [1, 3, 4]);
            assert_eq!(cache.lock().held, 3 * slot);
            assert_eq!(fetches.load(Ordering::SeqCst), 4);
            // An index larger than the budget stays while it is the last
            // used, alone, and goes when the next one comes.
            get(&cache, 5, &fetches, Ok(Some(100))).await.expect("read");
            assert_eq!(keys(&cache), [5]);
            get(&cache, 6, &fetches, Ok(Some(4))).await.expect("read");
            assert_eq!(keys(&cache), [6]);
            assert_eq!(cache.lock().held, slot);
        });
    }

    /// Tiny indexes (one inner chunk, 16 bytes) of many shards: each costs
    /// its slot's overhead too, so the budget holds a bounded number, and the
    /// order of use stays in step with the slots.
    #[test]
    fn tiny_indexes_are_bounded_by_their_overhead() {
        crate::runtime::handle().block_on(async {
            let slot = 16 + SLOT_OVERHEAD_BYTES;
            let cache = IndexCache::new(10 * slot);
            let fetches = AtomicUsize::new(0);
            for key in 0..2000 {
                get(&cache, key, &fetches, Ok(Some(1))).await.expect("read");
            }
            assert_eq!(keys(&cache), (1990..2000).collect::<Vec<_>>());
            assert_eq!(cache.lock().held, 10 * slot);
            // The oldest, used again, stays; the next oldest goes instead.
            get(&cache, 1990, &fetches, Ok(Some(1)))
                .await
                .expect("read");
            get(&cache, 2000, &fetches, Ok(Some(1)))
                .await
                .expect("read");
            assert_eq!(
                keys(&cache),
                [1990].into_iter().chain(1992..=2000).collect::<Vec<_>>()
            );
            assert_eq!(fetches.load(Ordering::SeqCst), 2001);
            // The full 1 MiB budget holds at most this many slots.
            assert!(INDEX_CACHE_BYTES / slot < 4000);
        });
    }

    #[test]
    fn a_dropped_read_leaves_no_slot() {
        crate::runtime::handle().block_on(async {
            let cache = IndexCache::new(1 << 20);
            let mut read = Box::pin(cache.get_or_fetch(&[3], std::future::pending));
            assert!(futures::poll!(read.as_mut()).is_pending());
            assert_eq!(keys(&cache), [3]);
            drop(read);
            assert_eq!(keys(&cache), [0_u64; 0]);
        });
    }
}

/// Reads of sharded arrays through `read_selection` (#160): the requests
/// each makes, by key and byte range, and the values, against zarrs's own
/// read of the whole array.
#[cfg(test)]
mod reads {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use futures::StreamExt;

    use icechunk::config::Credentials;
    use icechunk::format::manifest::{
        Checksum, ChunkPayload, SecondsSinceEpoch, VirtualChunkLocation, VirtualChunkRef,
    };
    use icechunk::format::{ChunkIndices, Path as IcechunkPath};
    use icechunk::storage::{ETag, new_local_filesystem_storage};
    use icechunk::virtual_chunks::VirtualChunkContainer;
    use icechunk::{ObjectStoreConfig, Repository, RepositoryConfig};
    use zarrs::array::{
        Array, ArrayError, ArrayMetadata, AsyncArrayShardedReadableExt,
        AsyncArrayShardedReadableExtCache, BytesRepresentation, CodecOptions, FromArrayBytes,
    };
    use zarrs_icechunk::AsyncIcechunkStore;
    use zarrs_object_store::object_store::ObjectStoreExt;
    use zarrs_object_store::object_store::local::LocalFileSystem;
    use zarrs_object_store::object_store::path::Path as ObjPath;
    use zarrs_storage::byte_range::{ByteRange, ByteRangeIterator};
    use zarrs_storage::store::AsyncMemoryStore;
    use zarrs_storage::{
        AsyncListableStorageTraits, AsyncMaybeBytesIterator, AsyncReadableListableStorageTraits,
        AsyncReadableStorageTraits, AsyncReadableWritableListableStorageTraits,
        AsyncWritableStorageTraits, MaybeBytes, StorageError, StoreKey, StoreKeys,
        StoreKeysPrefixes, StorePrefix,
    };

    use super::{AxisSelection, MIN_INNER_CHUNK_BYTES, Shards};
    use crate::array::{
        Points, ZarrsArrayHandle, read_axes, read_points_output, read_selection,
        read_stepped_selection_with, stepped_axes,
    };
    use crate::icechunk_store::IcechunkBundle;
    use crate::store::{LAST_MODIFIED_MARGIN, StoreContents, WalkSource};
    use crate::test_support::unique_temp_dir;

    /// One request a read made: the key, and its byte ranges (`None` for a
    /// whole-value `get`).
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Request {
        key: String,
        ranges: Option<Vec<ByteRange>>,
    }

    /// A memory store that records every chunk request. With `short` set,
    /// each byte range it returns is one byte short.
    struct Recording {
        inner: Arc<dyn AsyncReadableWritableListableStorageTraits>,
        requests: Mutex<Vec<Request>>,
        short: AtomicBool,
    }

    impl Recording {
        fn record(&self, key: &StoreKey, ranges: Option<Vec<ByteRange>>) {
            if key.as_str().contains("/c/") {
                self.requests.lock().expect("not poisoned").push(Request {
                    key: key.as_str().to_owned(),
                    ranges,
                });
            }
        }

        fn take(&self) -> Vec<Request> {
            std::mem::take(&mut *self.requests.lock().expect("not poisoned"))
        }
    }

    #[async_trait::async_trait]
    impl AsyncReadableStorageTraits for Recording {
        async fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
            self.record(key, None);
            self.inner.get(key).await
        }

        async fn get_partial_many<'a>(
            &'a self,
            key: &StoreKey,
            byte_ranges: ByteRangeIterator<'a>,
        ) -> Result<AsyncMaybeBytesIterator<'a>, StorageError> {
            let ranges: Vec<ByteRange> = byte_ranges.collect();
            self.record(key, Some(ranges.clone()));
            let parts = self
                .inner
                .get_partial_many(key, Box::new(ranges.into_iter()))
                .await?;
            if !self.short.load(Ordering::SeqCst) {
                return Ok(parts);
            }
            Ok(parts.map(|parts| {
                parts
                    .map(|bytes| bytes.map(|bytes| bytes.slice(..bytes.len().saturating_sub(1))))
                    .boxed()
            }))
        }

        async fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
            self.inner.size_key(key).await
        }

        fn supports_get_partial(&self) -> bool {
            true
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

        async fn list_dir(&self, prefix: &StorePrefix) -> Result<StoreKeysPrefixes, StorageError> {
            self.inner.list_dir(prefix).await
        }

        async fn size_prefix(&self, prefix: &StorePrefix) -> Result<u64, StorageError> {
            self.inner.size_prefix(prefix).await
        }
    }

    type Shared = Arc<Array<dyn AsyncReadableListableStorageTraits>>;

    /// The array: 28 x 4 `int32`, shards of 8 x 4 (four along the rows, the
    /// last ragged: rows 24..28 of 24..32), inner chunks of 2 x 2 (eight per
    /// shard). Element `(r, c)` holds `4 r + c`. Shard 2 (rows 16..24) is
    /// never written, and neither is inner chunk `(1, 0)` of shard 0 (rows
    /// 2..4, columns 0..2), which holds the fill value -1.
    const FILL: i32 = -1;

    fn metadata(index_location: &str, inner_codecs: &str) -> ArrayMetadata {
        serde_json::from_str(&format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": [28, 4],
                "data_type": "int32",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [8, 4]}}}},
                "chunk_key_encoding": {{"name": "default"}},
                "fill_value": {FILL},
                "codecs": [{{"name": "sharding_indexed", "configuration": {{
                    "chunk_shape": [2, 2],
                    "codecs": {inner_codecs},
                    "index_codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}},
                                     {{"name": "crc32c"}}],
                    "index_location": "{index_location}"}}}}]}}"#
        ))
        .expect("valid array metadata")
    }

    const RAW: &str = r#"[{"name": "bytes", "configuration": {"endian": "little"}}]"#;
    const ZSTD: &str = r#"[{"name": "bytes", "configuration": {"endian": "little"}},
                          {"name": "zstd", "configuration": {"level": 1, "checksum": false}}]"#;
    const TRANSPOSED: &str = r#"[{"name": "transpose", "configuration": {"order": [1, 0]}},
                                {"name": "bytes", "configuration": {"endian": "big"}}]"#;

    /// The value of element `(r, c)`, or the fill value where nothing was
    /// written.
    fn value(r: u64, c: u64) -> i32 {
        let unwritten_shard = (16..24).contains(&r);
        let unwritten_inner = (2..4).contains(&r) && c < 2;
        if unwritten_shard || unwritten_inner {
            FILL
        } else {
            i32::try_from(4 * r + c).expect("small")
        }
    }

    async fn write(
        store: Arc<dyn AsyncReadableWritableListableStorageTraits>,
        metadata: ArrayMetadata,
    ) {
        let array = Array::new_with_metadata(store, "/a", metadata).expect("create array");
        array
            .async_store_metadata()
            .await
            .expect("store array metadata");
        for shard in [0, 1, 3] {
            let values: Vec<i32> = (8 * shard..8 * shard + 8)
                .flat_map(|r| (0..4).map(move |c| value(r, c)))
                .collect();
            array
                .async_store_chunk(&[shard, 0], values)
                .await
                .expect("store shard");
        }
    }

    /// The array in a recording memory store, opened for reading.
    fn recorded(index_location: &str, inner_codecs: &str) -> (Arc<Recording>, Shared) {
        recorded_with(metadata(index_location, inner_codecs))
    }

    /// The array, with `metadata`, in a recording memory store, opened for
    /// reading.
    fn recorded_with(metadata: ArrayMetadata) -> (Arc<Recording>, Shared) {
        crate::runtime::handle().block_on(async {
            let memory = Arc::new(AsyncMemoryStore::new());
            write(memory.clone(), metadata).await;
            let store = Arc::new(Recording {
                inner: memory,
                requests: Mutex::new(Vec::new()),
                short: AtomicBool::new(false),
            });
            let readable: Arc<dyn AsyncReadableListableStorageTraits> = store.clone();
            let array = Array::async_open(readable, "/a").await.expect("open");
            (store, Arc::new(array))
        })
    }

    fn expected(ranges: &[(u64, u64)], steps: &[u64]) -> Vec<i32> {
        expected_axes(&stepped_axes(ranges, steps))
    }

    /// The values `axes` selects of the array of `recorded`.
    fn expected_axes(axes: &[AxisSelection]) -> Vec<i32> {
        let selected = axes.iter().map(|axis| axis.positions().collect()).collect();
        super::row_major(selected)
            .map(|p| value(p[0], p[1]))
            .collect()
    }

    /// The byte range zarrs's own sharded reader finds for the inner chunk
    /// at `inner` (indices in the inner chunk grid of the array).
    fn inner_range(array: &Shared, inner: [u64; 2]) -> ByteRange {
        crate::runtime::handle().block_on(async {
            let cache = AsyncArrayShardedReadableExtCache::new(array);
            let range = array
                .async_subchunk_byte_range(&cache, &inner)
                .await
                .expect("index")
                .expect("written inner chunk");
            match range {
                ByteRange::FromStart(offset, Some(length)) => {
                    ByteRange::FromStart(offset, Some(length))
                }
                other => panic!("an inner chunk range is from the start: {other:?}"),
            }
        })
    }

    /// The request for the index of shard `shard`: 8 inner chunks of 16
    /// bytes, and a crc32c checksum.
    fn index(shard: u64, location: &str) -> Request {
        let size = 8 * 16 + 4;
        Request {
            key: format!("a/c/{shard}/0"),
            ranges: Some(vec![if location == "start" {
                ByteRange::FromStart(0, Some(size))
            } else {
                ByteRange::Suffix(size)
            }]),
        }
    }

    fn range(shard: u64, start: u64, end: u64) -> Request {
        Request {
            key: format!("a/c/{shard}/0"),
            ranges: Some(vec![ByteRange::FromStart(start, Some(end - start))]),
        }
    }

    /// The bytes from the first to the last of the inner chunks `inner` in
    /// their shard: what one coalesced request for them spans. zarrs writes
    /// the inner chunks of a shard in no set order.
    fn span(array: &Shared, inner: &[[u64; 2]]) -> (u64, u64) {
        inner
            .iter()
            .map(|&indices| match inner_range(array, indices) {
                ByteRange::FromStart(offset, Some(length)) => (offset, offset + length),
                other => panic!("an inner chunk range is from the start: {other:?}"),
            })
            .fold((u64::MAX, 0), |(start, end), (s, e)| {
                (start.min(s), end.max(e))
            })
    }

    /// Read `ranges` by `steps` with `shards` (`None`: a new one, as a read
    /// without a handle does), check the values, and return the requests in
    /// a stable order (concurrent requests finish in any order).
    fn read(
        store: &Recording,
        array: &Shared,
        shards: Option<&Arc<Shards>>,
        ranges: &[(u64, u64)],
        steps: &[u64],
    ) -> Vec<Request> {
        read_axes_checked(store, array, shards, &stepped_axes(ranges, steps))
    }

    /// [`read`] of any selection.
    fn read_axes_checked(
        store: &Recording,
        array: &Shared,
        shards: Option<&Arc<Shards>>,
        axes: &[AxisSelection],
    ) -> Vec<Request> {
        store.take();
        let actual = crate::runtime::handle().block_on(async {
            match shards {
                Some(shards) => read_stepped_selection_with::<i32>(array, Some(shards), axes).await,
                None => read_axes::<i32>(array, axes).await,
            }
        });
        assert_eq!(actual.expect("read"), expected_axes(axes), "{axes:?}");
        sorted(store.take())
    }

    /// A new [`Shards`] of `array` with [`Shards::min_inner_chunk_bytes`]
    /// `min_inner_chunk_bytes`.
    fn shards_with(array: &Shared, min_inner_chunk_bytes: usize) -> Arc<Shards> {
        Arc::new(
            Shards::new(array.as_ref())
                .expect("sharded")
                .with_min_inner_chunk_bytes(min_inner_chunk_bytes),
        )
    }

    /// Both decodes of a shard read whole, for the small inner chunks here:
    /// whole by zarrs (the threshold every read uses) and by inner chunk.
    const BOTH_DECODES: [usize; 2] = [MIN_INNER_CHUNK_BYTES, 0];

    // The arrays here (`int32` inner chunks of 2 x 2 at most) stay under the
    // threshold, so that its first entry really is zarrs's whole decode.
    const _: () = assert!(2 * 2 * size_of::<i32>() < MIN_INNER_CHUNK_BYTES);

    fn sorted(mut requests: Vec<Request>) -> Vec<Request> {
        requests.sort_by(|a, b| {
            (&a.key, format!("{:?}", a.ranges)).cmp(&(&b.key, format!("{:?}", b.ranges)))
        });
        requests
    }

    #[test]
    fn a_partial_shard_read_fetches_the_index_and_the_inner_chunks_it_touches() {
        for location in ["end", "start"] {
            let (store, array) = recorded(location, RAW);
            let whole = |shard: u64| Request {
                key: format!("a/c/{shard}/0"),
                ranges: None,
            };
            // One inner chunk: the index, then its bytes.
            let (s, e) = span(&array, &[[2, 1]]);
            assert_eq!(
                read(&store, &array, None, &[(4, 6), (2, 4)], &[1, 1]),
                sorted(vec![index(0, location), range(0, s, e)]),
                "{location}"
            );
            // Part of one inner chunk reads all of it.
            assert_eq!(
                read(&store, &array, None, &[(5, 6), (3, 4)], &[1, 1]),
                sorted(vec![index(0, location), range(0, s, e)]),
                "{location}"
            );
            // Several inner chunks of one shard: one request for the run of
            // them (the gaps between are far under the 1 MiB limit). Inner
            // chunk (1, 0) was never written.
            let (s, e) = span(&array, &[[0, 0], [2, 0], [3, 0]]);
            assert_eq!(
                read(&store, &array, None, &[(0, 8), (0, 2)], &[1, 1]),
                sorted(vec![index(0, location), range(0, s, e)]),
                "{location}"
            );
            // Every inner chunk touched, even in part: the shard whole, in one
            // request, with no index.
            assert_eq!(
                read(&store, &array, None, &[(8, 16), (0, 4)], &[1, 1]),
                vec![whole(1)],
                "{location}"
            );
            assert_eq!(
                read(&store, &array, None, &[(9, 15), (1, 3)], &[1, 1]),
                vec![whole(1)],
                "{location}"
            );
            // Across two shards: each one's index and its inner chunks.
            let (s0, e0) = span(&array, &[[3, 0]]);
            let (s1, e1) = span(&array, &[[4, 0]]);
            assert_eq!(
                read(&store, &array, None, &[(6, 10), (0, 2)], &[1, 1]),
                sorted(vec![
                    index(0, location),
                    range(0, s0, e0),
                    index(1, location),
                    range(1, s1, e1)
                ]),
                "{location}"
            );
            // An unwritten inner chunk: the index alone.
            assert_eq!(
                read(&store, &array, None, &[(2, 4), (0, 2)], &[1, 1]),
                vec![index(0, location)],
                "{location}"
            );
            // An unwritten shard: the index request, which finds nothing.
            assert_eq!(
                read(&store, &array, None, &[(17, 19), (0, 2)], &[1, 1]),
                vec![index(2, location)],
                "{location}"
            );
            // The ragged last shard read to the array edge: inner chunk rows
            // 2 and 3 of it lie past the edge, so it is not read whole.
            let (s, e) = span(&array, &[[12, 0], [12, 1], [13, 0], [13, 1]]);
            assert_eq!(
                read(&store, &array, None, &[(24, 28), (0, 4)], &[1, 1]),
                sorted(vec![index(3, location), range(3, s, e)]),
                "{location}"
            );
            // Stepped: rows 0, 4, 8, 12 are inner chunk rows 0 and 2 of
            // shards 0 and 1; one request each covers both.
            let (s0, e0) = span(&array, &[[0, 0], [0, 1], [2, 0], [2, 1]]);
            let (s1, e1) = span(&array, &[[4, 0], [4, 1], [6, 0], [6, 1]]);
            assert_eq!(
                read(&store, &array, None, &[(0, 16), (0, 4)], &[4, 1]),
                sorted(vec![
                    index(0, location),
                    range(0, s0, e0),
                    index(1, location),
                    range(1, s1, e1)
                ]),
                "{location}"
            );
            // Stepped through every inner chunk of shard 1: read whole.
            assert_eq!(
                read(&store, &array, None, &[(8, 16), (0, 4)], &[2, 3]),
                vec![whole(1)],
                "{location}"
            );
        }
    }

    /// Read the rows `rows` and the columns `columns`, each a list of
    /// positions, with `shards` (`None`: a new one), check the values, and
    /// return the requests, sorted.
    fn read_listed(
        store: &Recording,
        array: &Shared,
        shards: Option<&Arc<Shards>>,
        rows: &[u64],
        columns: &[u64],
    ) -> Vec<Request> {
        let axes = [AxisSelection::listed(rows), AxisSelection::listed(columns)];
        read_axes_checked(store, array, shards, &axes)
    }

    /// A list of positions (#162) reads, of each shard that holds one, the
    /// index and the inner chunks that hold one, as zarr-python reads it; a
    /// shard with one in every inner chunk is read whole.
    #[test]
    fn listed_positions_read_only_the_inner_chunks_holding_one() {
        for location in ["end", "start"] {
            let (store, array) = recorded(location, RAW);
            // Rows 0 and 5 of shard 0 (inner chunk rows 0 and 2), 13 of
            // shard 1 (row 6) and 26 of the ragged shard 3 (row 13).
            let (s0, e0) = span(&array, &[[0, 0], [0, 1], [2, 0], [2, 1]]);
            let (s1, e1) = span(&array, &[[6, 0], [6, 1]]);
            let (s3, e3) = span(&array, &[[13, 0], [13, 1]]);
            assert_eq!(
                read_listed(&store, &array, None, &[0, 5, 13, 26], &[0, 1, 2, 3]),
                sorted(vec![
                    index(0, location),
                    range(0, s0, e0),
                    index(1, location),
                    range(1, s1, e1),
                    index(3, location),
                    range(3, s3, e3),
                ]),
                "{location}"
            );
            // Column 3 alone: inner chunk column 1.
            let (s0, e0) = span(&array, &[[2, 1]]);
            let (s1, e1) = span(&array, &[[6, 1]]);
            assert_eq!(
                read_listed(&store, &array, None, &[5, 13], &[3]),
                sorted(vec![
                    index(0, location),
                    range(0, s0, e0),
                    index(1, location),
                    range(1, s1, e1),
                ]),
                "{location}"
            );
            // A row in every inner chunk row of shard 1, and a column in
            // each inner chunk column: the shard whole, with no index.
            assert_eq!(
                read_listed(&store, &array, None, &[8, 11, 12, 15], &[1, 2]),
                vec![Request {
                    key: "a/c/1/0".to_owned(),
                    ranges: None,
                }],
                "{location}"
            );
            // The unwritten inner chunk (1, 0) and the unwritten shard 2:
            // the indexes alone, and the fill value.
            assert_eq!(
                read_listed(&store, &array, None, &[3, 17], &[0]),
                sorted(vec![index(0, location), index(2, location)]),
                "{location}"
            );
        }
    }

    /// A read of several shards that touches every inner chunk of some of
    /// them (#193): each such shard is still fetched whole, with one request
    /// and no index request, as zarr-python fetches it and as before #193,
    /// whatever the selection (a range, a list of positions, points), and its
    /// values come out right however its index is stored and its inner chunks
    /// encoded, its unwritten inner chunk (1, 0) included, whether zarrs
    /// decodes it whole (the threshold every read uses: these inner chunks
    /// hold 16 bytes) or it is decoded inner chunk by inner chunk (#208). The
    /// shards it touches only in part are read by range, and the unwritten
    /// shard 2 as the fill value.
    #[test]
    fn a_read_through_whole_shards_fetches_them_whole() {
        let whole = |shard: u64| Request {
            key: format!("a/c/{shard}/0"),
            ranges: None,
        };
        for min_bytes in BOTH_DECODES {
            for codecs in [RAW, ZSTD, TRANSPOSED] {
                for location in ["end", "start"] {
                    let what = format!("{min_bytes} {location} {codecs}");
                    let (store, array) = recorded(location, codecs);
                    let shards = || shards_with(&array, min_bytes);
                    // Shard 0 whole and the first inner chunk row of shard 1.
                    let (s1, e1) = span(&array, &[[4, 0], [4, 1]]);
                    assert_eq!(
                        read(&store, &array, Some(&shards()), &[(0, 10), (0, 4)], &[1, 1]),
                        sorted(vec![whole(0), index(1, location), range(1, s1, e1)]),
                        "{what}"
                    );
                    // Every inner chunk of shards 0 and 1 touched, none
                    // covered.
                    assert_eq!(
                        read(&store, &array, Some(&shards()), &[(1, 15), (1, 3)], &[1, 1]),
                        sorted(vec![whole(0), whole(1)]),
                        "{what}"
                    );
                    // Shard 1 whole, the unwritten shard 2 (found missing)
                    // and the first inner chunk row of the ragged shard 3.
                    let (s3, e3) = span(&array, &[[12, 0], [12, 1]]);
                    assert_eq!(
                        read(&store, &array, Some(&shards()), &[(8, 26), (0, 4)], &[1, 1]),
                        sorted(vec![
                            whole(1),
                            whole(2),
                            index(3, location),
                            range(3, s3, e3)
                        ]),
                        "{what}"
                    );
                    // A row in every inner chunk row of shard 0, one in
                    // shard 1.
                    let (s1, e1) = span(&array, &[[5, 0], [5, 1]]);
                    assert_eq!(
                        read_listed(
                            &store,
                            &array,
                            Some(&shards()),
                            &[0, 3, 4, 7, 10],
                            &[0, 1, 2, 3]
                        ),
                        sorted(vec![whole(0), index(1, location), range(1, s1, e1)]),
                        "{what}"
                    );
                    // A point in every inner chunk of shard 1, one in shard 0.
                    let (s0, e0) = span(&array, &[[0, 1]]);
                    assert_eq!(
                        read_points(
                            &store,
                            &array,
                            Some(&shards()),
                            &[8, 9, 10, 11, 12, 13, 14, 15, 1],
                            &[0, 3, 1, 2, 0, 3, 1, 2, 3]
                        ),
                        sorted(vec![whole(1), index(0, location), range(0, s0, e0)]),
                        "{what}"
                    );
                }
            }
        }
    }

    /// Bytes of an index entry (two little-endian `u64`).
    const ENTRY: usize = 16;

    /// The nested layouts of [`with_first_offset`]: placeholder, and the
    /// entries of the index of a shard, of its inner shards, and so on.
    const NESTED_LAYOUTS: [(&str, &[usize]); 3] = [
        ("NESTED_DEEP", &[2, 4, 4]),
        ("NESTED_TRANSPOSED", &[4, 2]),
        ("NESTED", &[8, 4]),
    ];

    /// The array of [`metadata`] with `codecs` as its codec chain, in which
    /// `SHARDING` stands for a sharding codec of inner chunks of 2 x 2 whose
    /// index has no checksum, so that it can be edited (`SHARDING_WIDE`: of
    /// inner chunks of 2 x 8, which only a transposed shard of 4 x 8
    /// holds). Nested sharding, each index at the end ([`NESTED_LAYOUTS`]):
    /// `NESTED` has inner chunks of 2 x 2 that are each a shard of inner
    /// chunks of 1 x 1; `NESTED_DEEP` inner shards of 4 x 4 of inner shards
    /// of 2 x 2 of inner chunks of 1 x 1; `NESTED_TRANSPOSED` inner shards of
    /// 2 x 4, transposed to 4 x 2 before their sharding codec, of inner chunks
    /// of 4 x 1, which do not divide them untransposed. With `offset`, shard
    /// `c/0/0`'s first index entry, inner chunk (0, 0), is given the offset
    /// `offset` makes of the shard's length; with nested sharding, the first
    /// entry of the deepest inner shard (0, 0), of that inner shard's length.
    /// A bytes-to-bytes codec after the sharding codec is decoded, and the
    /// shard encoded again, around the edit.
    fn with_first_offset(
        codecs: &str,
        offset: Option<fn(usize) -> u64>,
    ) -> (Arc<Recording>, Shared) {
        let sharding = |inner: &str, codecs: &str| {
            format!(
                r#"{{"name": "sharding_indexed", "configuration": {{
                    "chunk_shape": {inner},
                    "codecs": {codecs},
                    "index_codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                    "index_location": "end"}}}}"#
            )
        };
        let levels = NESTED_LAYOUTS
            .iter()
            .find(|(name, _)| codecs.contains(name))
            .map_or(&[8][..], |(_, levels)| levels);
        let inner = sharding("[1, 1]", RAW);
        let transpose = r#"{"name": "transpose", "configuration": {"order": [1, 0]}}"#;
        let codecs = codecs
            .replace(
                "NESTED_DEEP",
                &sharding(
                    "[4, 4]",
                    &format!("[{}]", sharding("[2, 2]", &format!("[{inner}]"))),
                ),
            )
            .replace(
                "NESTED_TRANSPOSED",
                &sharding(
                    "[2, 4]",
                    &format!("[{transpose}, {}]", sharding("[4, 1]", RAW)),
                ),
            )
            .replace("NESTED", &sharding("[2, 2]", &format!("[{inner}]")))
            .replace("SHARDING_WIDE", &sharding("[2, 8]", RAW))
            .replace("SHARDING", &sharding("[2, 2]", RAW));
        let metadata: ArrayMetadata = serde_json::from_str(&format!(
            r#"{{"zarr_format": 3, "node_type": "array", "shape": [28, 4],
                "data_type": "int32",
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [8, 4]}}}},
                "chunk_key_encoding": {{"name": "default"}},
                "fill_value": {FILL},
                "codecs": {codecs}}}"#
        ))
        .expect("valid array metadata");
        let (store, array) = recorded_with(metadata);
        let Some(offset) = offset else {
            return (store, array);
        };
        let key = StoreKey::new("a/c/0/0").expect("valid key");
        let codecs = array.codecs();
        let outer = codecs.bytes_to_bytes_codecs();
        let options = CodecOptions::default();
        crate::runtime::handle().block_on(async {
            let stored = store.inner.get(&key).await.expect("get").expect("written");
            let mut shard: Vec<u8> = stored.to_vec();
            for codec in outer.iter().rev() {
                let decoded = codec
                    .decode(shard.into(), &BytesRepresentation::UnboundedSize, &options)
                    .expect("decode");
                shard = decoded.into_owned();
            }
            // The deepest inner shard (0, 0), by the first entry of each
            // index above it, each at the end of its shard, its offset from
            // the start of that shard.
            let (entries, inners) = levels.split_last().expect("a level at least");
            let (mut start, mut len) = (0, shard.len());
            for entries in inners {
                let at = start + len - entries * ENTRY;
                let [offset, length] = [at, at + 8].map(|at| {
                    let bytes: [u8; 8] = shard[at..at + 8].try_into().expect("8 bytes");
                    usize::try_from(u64::from_le_bytes(bytes)).expect("small")
                });
                (start, len) = (start + offset, length);
            }
            let at = start + len - entries * ENTRY;
            let offset = offset(len);
            shard[at..at + 8].copy_from_slice(&offset.to_le_bytes());
            for codec in outer {
                shard = codec
                    .encode(shard.into(), &options)
                    .expect("encode")
                    .into_owned();
            }
            store.inner.set(&key, shard.into()).await.expect("set");
        });
        (store, array)
    }

    /// The first index entry gets as its offset the shard's end.
    const PAST_THE_END: fn(usize) -> u64 = |len| u64::try_from(len).expect("small");
    /// The first index entry gets an offset whose sum with its length wraps
    /// `u64`, on which zarrs's whole decode of a shard panics (#210).
    const WRAPPING: fn(usize) -> u64 = |_| u64::MAX - 1;
    const OUT_OF_BOUNDS: &str = "references out-of-bounds bytes";
    /// A read of shard (0, 0) and part of shard (1, 0).
    const SHARD_AND_MORE: &[(u64, u64)] = &[(0, 10), (0, 4)];
    /// The reads that decode shard (0, 0) whole: it alone, exactly or with
    /// every inner chunk touched (#210); exactly it and shard (1, 0) (#210);
    /// it and part of the next (#208).
    const WHOLE_SHARD_READS: [&[(u64, u64)]; 4] = [
        &[(0, 8), (0, 4)],
        &[(0, 7), (0, 4)],
        &[(0, 16), (0, 4)],
        SHARD_AND_MORE,
    ];

    /// A shard read whole whose index puts an inner chunk past the shard's
    /// end, or gives it an offset whose sum with its length wraps `u64`,
    /// fails the read and does not panic, however the shard is read whole:
    /// the one shard of a read, exactly or not (#210), each of exactly whole
    /// shards (#210), or one of several shards (#208). Decoded whole by
    /// zarrs (the index is checked first: zarrs panics on the wrapping
    /// offset), it fails with zarrs's own message ("references out-of-bounds
    /// bytes"); decoded inner chunk by inner chunk (#208), an entry past the
    /// end fails with the same message, and a wrapping one with rustytree's
    /// ("gives inner chunk [0, 0] an invalid byte range").
    #[test]
    fn an_index_past_the_shard_fails_the_read() {
        let errors = WHOLE_SHARD_READS
            .into_iter()
            .flat_map(|ranges| [PAST_THE_END, WRAPPING].map(|offset| (ranges, offset)))
            .map(|(ranges, offset)| (ranges, MIN_INNER_CHUNK_BYTES, offset, OUT_OF_BOUNDS))
            .chain([
                // A read of several shards decoded by inner chunk (#208).
                (SHARD_AND_MORE, 0, PAST_THE_END, OUT_OF_BOUNDS),
                (SHARD_AND_MORE, 0, WRAPPING, "invalid byte range"),
            ]);
        for (ranges, min_bytes, offset, error) in errors {
            let (_, array) = with_first_offset("[SHARDING]", Some(offset));
            let err = read_with_shards(&array, min_bytes, ranges)
                .expect_err("an inner chunk outside the shard");
            assert!(
                err.to_string().contains(error),
                "{ranges:?} {min_bytes}: {err}"
            );
        }
    }

    /// The same for an array with a codec around `sharding_indexed`, every
    /// chunk of which zarrs decodes whole (#210): a compressor after it, a
    /// transpose before it, or both. The index is reached by decoding the
    /// compressor first, which is not decoded again, and is that of the
    /// transposed shard; a healthy array reads its values.
    #[test]
    fn an_index_past_the_shard_fails_a_read_through_codecs_around_it() {
        let zstd = r#"{"name": "zstd", "configuration": {"level": 1, "checksum": false}}"#;
        let transpose = r#"{"name": "transpose", "configuration": {"order": [1, 0]}}"#;
        for codecs in [
            format!("[SHARDING, {zstd}]"),
            format!("[{transpose}, SHARDING]"),
            format!("[{transpose}, SHARDING, {zstd}]"),
        ] {
            let (store, healthy) = with_first_offset(&codecs, None);
            assert!(Shards::new(healthy.as_ref()).is_none(), "{codecs}");
            assert_healthy_reads(&store, &healthy, &codecs, false);
            for offset in [PAST_THE_END, WRAPPING] {
                let (_, array) = with_first_offset(&codecs, Some(offset));
                for ranges in WHOLE_SHARD_READS {
                    let read =
                        crate::runtime::handle().block_on(read_selection::<i32>(&array, ranges));
                    let err = read.expect_err("an inner chunk outside the shard");
                    assert!(
                        err.to_string().contains(OUT_OF_BOUNDS),
                        "{codecs} {ranges:?}: {err}"
                    );
                }
            }
        }
        // The index is that of the shard the sharding codec sees, after the
        // transpose: inner chunks of 2 x 8 divide the transposed 4 x 8, not
        // the shard of 8 x 4.
        let codecs = format!("[{transpose}, SHARDING_WIDE]");
        let (store, wide) = with_first_offset(&codecs, None);
        assert_healthy_reads(&store, &wide, &codecs, false);
    }

    /// A shard of shards (nested sharding, each of [`NESTED_LAYOUTS`]): a
    /// corrupt index of the deepest inner shard (0, 0) fails every read that
    /// decodes the shard whole, as zarrs decodes each inner shard whole
    /// within it (#210), and a read that decodes the shard inner chunk by
    /// inner chunk (#208); a healthy array reads its values with one `get` a
    /// shard decoded whole.
    #[test]
    fn an_index_of_an_inner_shard_fails_the_read() {
        for (layout, _) in NESTED_LAYOUTS {
            let codecs = format!("[{layout}]");
            let (store, healthy) = with_first_offset(&codecs, None);
            assert!(Shards::new(healthy.as_ref()).is_some(), "{layout}");
            assert_healthy_reads(&store, &healthy, &codecs, true);
            for offset in [PAST_THE_END, WRAPPING] {
                let (_, array) = with_first_offset(&codecs, Some(offset));
                for ranges in WHOLE_SHARD_READS {
                    let read =
                        crate::runtime::handle().block_on(read_selection::<i32>(&array, ranges));
                    let err = read.expect_err("an inner chunk outside its inner shard");
                    assert!(
                        err.to_string().contains(OUT_OF_BOUNDS),
                        "{layout} {ranges:?}: {err}"
                    );
                }
                let err = read_with_shards(&array, 0, SHARD_AND_MORE).expect_err("by inner chunk");
                assert!(err.to_string().contains(OUT_OF_BOUNDS), "{layout}: {err}");
            }
        }
    }

    /// A healthy array of shards of 8 x 4, a sharding codec its only codec,
    /// reads its values whole as before: checking a shard's index adds no
    /// request (#210).
    #[test]
    fn a_whole_shard_read_checks_the_index_it_fetched() {
        let (store, healthy) = with_first_offset("[SHARDING]", None);
        assert!(Shards::new(healthy.as_ref()).is_some());
        assert_healthy_reads(&store, &healthy, "[SHARDING]", true);
    }

    /// Each read of [`WHOLE_SHARD_READS`] of the array of
    /// [`with_first_offset`] without an edit gives its values, and fetches
    /// each shard it decodes whole with one `get` and no other request;
    /// with `partial_next`, the last shard of a read of only part of it is
    /// read by inner chunk (its index and ranges) and left out, else it is
    /// decoded whole too.
    fn assert_healthy_reads(store: &Recording, array: &Shared, codecs: &str, partial_next: bool) {
        for ranges in WHOLE_SHARD_READS {
            store.take();
            let read = crate::runtime::handle().block_on(read_selection::<i32>(array, ranges));
            let steps = vec![1; ranges.len()];
            assert_eq!(
                read.expect("healthy"),
                expected(ranges, &steps),
                "{codecs} {ranges:?}"
            );
            let mut requests = store.take();
            let mut rows = ranges[0].1.div_ceil(8);
            if partial_next && rows > 1 && ranges[0].1 % 8 != 0 {
                rows -= 1;
                let partial = format!("a/c/{rows}/0");
                requests.retain(|request| request.key != partial);
            }
            requests.sort_by(|a, b| a.key.cmp(&b.key));
            let whole: Vec<Request> = (0..rows)
                .map(|row| Request {
                    key: format!("a/c/{row}/0"),
                    ranges: None,
                })
                .collect();
            assert_eq!(requests, whole, "{codecs} {ranges:?}");
        }
    }

    /// The array of `metadata` written with the value `width * r + c` at
    /// row `r`, column `c`, each shard by `shard_shape`.
    fn numbered(
        metadata: &str,
        shape: [u64; 2],
        shard_shape: [u64; 2],
    ) -> (Arc<Recording>, Shared) {
        let metadata: ArrayMetadata = serde_json::from_str(metadata).expect("valid array metadata");
        let value = |r: u64, c: u64| {
            if r < shape[0] && c < shape[1] {
                i32::try_from(shape[1] * r + c).expect("small")
            } else {
                FILL
            }
        };
        crate::runtime::handle().block_on(async {
            let memory = Arc::new(AsyncMemoryStore::new());
            let writer =
                Array::new_with_metadata(memory.clone(), "/a", metadata).expect("create array");
            writer
                .async_store_metadata()
                .await
                .expect("store array metadata");
            for i in 0..shape[0].div_ceil(shard_shape[0]) {
                for j in 0..shape[1].div_ceil(shard_shape[1]) {
                    let rows = i * shard_shape[0]..(i + 1) * shard_shape[0];
                    let values: Vec<i32> = rows
                        .flat_map(|r| {
                            (j * shard_shape[1]..(j + 1) * shard_shape[1]).map(move |c| value(r, c))
                        })
                        .collect();
                    writer
                        .async_store_chunk(&[i, j], values)
                        .await
                        .expect("store shard");
                }
            }
            let store = Arc::new(Recording {
                inner: memory,
                requests: Mutex::new(Vec::new()),
                short: AtomicBool::new(false),
            });
            let readable: Arc<dyn AsyncReadableListableStorageTraits> = store.clone();
            let array = Array::async_open(readable, "/a").await.expect("open");
            (store, Arc::new(array))
        })
    }

    /// A shard read whole whose inner chunks cross the array's edge (#208):
    /// in (7, 5), shards of 4 x 4 and inner chunks of 2 x 2, rows 4:7 touch
    /// every inner chunk of shard (1, 0), whose inner chunks of rows 6:8
    /// reach past row 7; their parts are the rows inside the array, whether
    /// zarrs decodes the shard whole or it is decoded by inner chunk.
    #[test]
    fn a_whole_shard_with_inner_chunks_across_the_edge_reads_right() {
        let (_, array) = numbered(
            &format!(
                r#"{{"zarr_format": 3, "node_type": "array", "shape": [7, 5],
                    "data_type": "int32",
                    "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [4, 4]}}}},
                    "chunk_key_encoding": {{"name": "default"}},
                    "fill_value": {FILL},
                    "codecs": [{{"name": "sharding_indexed", "configuration": {{
                        "chunk_shape": [2, 2], "codecs": {RAW},
                        "index_codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                        "index_location": "end"}}}}]}}"#
            ),
            [7, 5],
            [4, 4],
        );
        let expected: Vec<i32> = (4..7)
            .flat_map(|r| (0..5).map(move |c| 5 * r + c))
            .collect();
        for min_bytes in BOTH_DECODES {
            let values = read_with_shards(&array, min_bytes, &[(4, 7), (0, 5)]).expect("read");
            assert_eq!(values, expected, "{min_bytes}");
        }
    }

    /// A shard of 200 inner chunks read whole is decoded in batches of four
    /// inner chunks (#208), and every value comes out right, as when zarrs
    /// decodes it whole.
    #[test]
    fn a_whole_shard_of_many_inner_chunks_is_decoded_in_batches() {
        let (_, array) = numbered(
            &format!(
                r#"{{"zarr_format": 3, "node_type": "array", "shape": [2, 400],
                    "data_type": "int32",
                    "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [1, 400]}}}},
                    "chunk_key_encoding": {{"name": "default"}},
                    "fill_value": {FILL},
                    "codecs": [{{"name": "sharding_indexed", "configuration": {{
                        "chunk_shape": [1, 2], "codecs": {ZSTD},
                        "index_codecs": [{{"name": "bytes", "configuration": {{"endian": "little"}}}}],
                        "index_location": "end"}}}}]}}"#
            ),
            [2, 400],
            [1, 400],
        );
        let expected: Vec<i32> = (0..2)
            .flat_map(|r| (0..399).map(move |c| 400 * r + c))
            .collect();
        for min_bytes in BOTH_DECODES {
            let values = read_with_shards(&array, min_bytes, &[(0, 2), (0, 399)]).expect("read");
            assert_eq!(values, expected, "{min_bytes}");
        }
    }

    /// Read `ranges` of `array` with [`shards_with`] `min_bytes`.
    fn read_with_shards(
        array: &Shared,
        min_bytes: usize,
        ranges: &[(u64, u64)],
    ) -> Result<Vec<i32>, ArrayError> {
        let shards = shards_with(array, min_bytes);
        let steps = vec![1; ranges.len()];
        crate::runtime::handle().block_on(read_stepped_selection_with::<i32>(
            array,
            Some(&shards),
            &stepped_axes(ranges, &steps),
        ))
    }

    /// Read the points at `rows[j], columns[j]` (#176) with `shards` (`None`:
    /// a new one), check each value, and return the requests in a stable
    /// order.
    fn read_points(
        store: &Recording,
        array: &Shared,
        shards: Option<&Arc<Shards>>,
        rows: &[u64],
        columns: &[u64],
    ) -> Vec<Request> {
        store.take();
        let points = Points {
            axes: vec![0, 1],
            coords: vec![rows.into(), columns.into()],
        };
        let axes = [AxisSelection::range(0, 28), AxisSelection::range(0, 4)];
        let actual = crate::runtime::handle().block_on(async {
            let shards = shards
                .cloned()
                .or_else(|| Shards::new(array.as_ref()).map(Arc::new));
            read_points_output::<i32>(array, shards.as_ref(), &axes, &points)
                .await
                .and_then(|output| output.into_elements(array.data_type()))
        });
        let expected: Vec<i32> = rows
            .iter()
            .zip(columns)
            .map(|(&r, &c)| value(r, c))
            .collect();
        assert_eq!(actual.expect("read"), expected, "{rows:?} {columns:?}");
        sorted(store.take())
    }

    /// Points (#176) read, of each shard that holds one, the index and only
    /// the inner chunks that hold a point, as zarr-python's `vindex` reads
    /// them, where the outer selection of their rows and columns would read
    /// every combination; a shard with a point in every inner chunk is read
    /// whole.
    #[test]
    fn points_read_only_the_inner_chunks_holding_one() {
        for location in ["end", "start"] {
            let (store, array) = recorded(location, RAW);
            // In shard 0, inner chunks (0, 0) (twice) and (2, 1), not (0, 1)
            // or (2, 0); in the ragged shard 3, (13, 0). Out of order, with a
            // repeat.
            let (s0, e0) = span(&array, &[[0, 0], [2, 1]]);
            let (s3, e3) = span(&array, &[[13, 0]]);
            assert_eq!(
                read_points(&store, &array, None, &[5, 26, 0, 0, 5], &[3, 1, 0, 1, 3]),
                sorted(vec![
                    index(0, location),
                    range(0, s0, e0),
                    index(3, location),
                    range(3, s3, e3),
                ]),
                "{location}"
            );
            // A point in every inner chunk of shard 1: the shard whole, with
            // no index.
            assert_eq!(
                read_points(
                    &store,
                    &array,
                    None,
                    &[8, 9, 10, 11, 12, 13, 14, 15],
                    &[0, 3, 1, 2, 0, 3, 1, 2]
                ),
                vec![Request {
                    key: "a/c/1/0".to_owned(),
                    ranges: None,
                }],
                "{location}"
            );
            // The unwritten inner chunk (1, 0) and the unwritten shard 2:
            // the indexes alone, and the fill value.
            assert_eq!(
                read_points(&store, &array, None, &[3, 17], &[0, 2]),
                sorted(vec![index(0, location), index(2, location)]),
                "{location}"
            );
            // No point: no request.
            assert_eq!(read_points(&store, &array, None, &[], &[]), vec![]);
        }
    }

    /// Points along the rows of shards one inner chunk tall (2 x 4 shards of
    /// 2 x 2 inner chunks): a shard and an inner chunk then have the same
    /// extent along the point axis, and a shard's points are still told
    /// apart from an inner chunk's by the columns read. The left columns of
    /// a shard: its index and one inner chunk; all its columns: the shard
    /// whole.
    #[test]
    fn points_in_shards_one_inner_chunk_tall() {
        let metadata: ArrayMetadata = serde_json::from_str(
            r#"{"zarr_format": 3, "node_type": "array", "shape": [8, 4],
                "data_type": "int32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
                "chunk_key_encoding": {"name": "default"},
                "fill_value": -1,
                "codecs": [{"name": "sharding_indexed", "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_location": "end"}}]}"#,
        )
        .expect("valid array metadata");
        let memory = Arc::new(AsyncMemoryStore::new());
        let store = Arc::new(Recording {
            inner: memory.clone(),
            requests: Mutex::new(Vec::new()),
            short: AtomicBool::new(false),
        });
        let array = crate::runtime::handle().block_on(async {
            let writable: Arc<dyn AsyncReadableWritableListableStorageTraits> = memory;
            let array = Array::new_with_metadata(writable, "/a", metadata).expect("create array");
            array.async_store_metadata().await.expect("store metadata");
            array
                .async_store_array_subset(&array.subset_all(), (0..32).collect::<Vec<i32>>())
                .await
                .expect("store values");
            let readable: Arc<dyn AsyncReadableListableStorageTraits> = store.clone();
            Arc::new(Array::async_open(readable, "/a").await.expect("open"))
        });
        let points = Points {
            axes: vec![0],
            coords: vec![[5, 4, 5].into()],
        };
        for (columns, requests) in [((0, 2), 2), ((0, 4), 1), ((2, 3), 2)] {
            store.take();
            let axes = [
                AxisSelection::range(0, 8),
                AxisSelection::range(columns.0, columns.1),
            ];
            let actual = crate::runtime::handle().block_on(async {
                let shards = Shards::new(array.as_ref()).map(Arc::new);
                read_points_output::<i32>(&array, shards.as_ref(), &axes, &points)
                    .await
                    .and_then(|output| output.into_elements(array.data_type()))
            });
            let expected: Vec<i32> = [5_u64, 4, 5]
                .iter()
                .flat_map(|&r| (columns.0..columns.1).map(move |c| 4 * r + c))
                .map(|v| i32::try_from(v).expect("small"))
                .collect();
            assert_eq!(actual.expect("read"), expected, "{columns:?}");
            let taken = store.take();
            assert_eq!(taken.len(), requests, "{columns:?}: {taken:?}");
            assert!(
                taken.iter().all(|request| request.key == "a/c/2/0"),
                "{taken:?}"
            );
            assert_eq!(
                taken.iter().all(|request| request.ranges.is_none()),
                requests == 1
            );
        }
    }

    /// A handle's [`Shards`] keep the indexes they read: a second read from
    /// the same shard fetches only its inner chunks, and so do reads of
    /// another shard after it.
    #[test]
    fn a_handle_reads_each_shard_index_once() {
        let (store, array) = recorded("end", RAW);
        let shards = Arc::new(Shards::new(&array).expect("sharded"));
        let one = |inner: [u64; 2]| {
            let (s, e) = span(&array, &[inner]);
            range(inner[0] / 4, s, e)
        };
        assert_eq!(
            read(&store, &array, Some(&shards), &[(0, 2), (0, 2)], &[1, 1]),
            sorted(vec![index(0, "end"), one([0, 0])])
        );
        for (rows, inner) in [((4, 6), [2, 0]), ((6, 8), [3, 0]), ((0, 2), [0, 0])] {
            assert_eq!(
                read(&store, &array, Some(&shards), &[rows, (0, 2)], &[1, 1]),
                vec![one(inner)],
                "{rows:?}"
            );
        }
        assert_eq!(
            read(&store, &array, Some(&shards), &[(10, 12), (2, 4)], &[1, 1]),
            sorted(vec![index(1, "end"), one([5, 1])])
        );
        assert_eq!(
            read(&store, &array, Some(&shards), &[(0, 2), (2, 4)], &[1, 1]),
            vec![one([0, 1])]
        );
        // An unwritten shard is asked again: it may be written since.
        for _ in 0..2 {
            assert_eq!(
                read(&store, &array, Some(&shards), &[(16, 18), (0, 2)], &[1, 1]),
                vec![index(2, "end")]
            );
        }
    }

    /// A shard deleted after a handle read its index reads as the fill
    /// value, as zarr-python reads a shard that is gone; a byte range that
    /// comes back short fails the read.
    #[test]
    fn a_shard_that_changes_under_a_kept_index() {
        let (store, array) = recorded("end", RAW);
        let shards = Arc::new(Shards::new(&array).expect("sharded"));
        read(&store, &array, Some(&shards), &[(8, 10), (0, 2)], &[1, 1]);
        store.short.store(true, Ordering::SeqCst);
        let short = crate::runtime::handle().block_on(read_stepped_selection_with::<i32>(
            &array,
            Some(&shards),
            &stepped_axes(&[(10, 12), (0, 2)], &[1, 1]),
        ));
        let message = short.expect_err("a short read fails").to_string();
        assert!(message.contains("asked a/c/1/0 for 16 bytes"), "{message}");
        store.short.store(false, Ordering::SeqCst);

        read(&store, &array, Some(&shards), &[(0, 2), (0, 2)], &[1, 1]);
        let (s, e) = span(&array, &[[2, 0], [2, 1]]);
        crate::runtime::handle()
            .block_on(store.inner.erase(&StoreKey::new("a/c/0/0").expect("key")))
            .expect("erase");
        store.take();
        let gone = crate::runtime::handle()
            .block_on(read_stepped_selection_with::<i32>(
                &array,
                Some(&shards),
                &stepped_axes(&[(4, 6), (0, 4)], &[1, 1]),
            ))
            .expect("read");
        assert_eq!(gone, vec![FILL; 8]);
        assert_eq!(store.take(), vec![range(0, s, e)]);
    }

    /// A codec around the sharding codec (here a transpose before it)
    /// changes which bytes of a shard hold which elements: such an array is
    /// read shard by shard, whole, as before #160 and as zarr-python reads
    /// it.
    #[test]
    fn a_codec_around_the_sharding_codec_reads_shards_whole() {
        let mut metadata = serde_json::to_value(metadata("end", RAW)).expect("metadata");
        metadata["codecs"].as_array_mut().expect("codecs").insert(
            0,
            serde_json::json!({"name": "transpose", "configuration": {"order": [1, 0]}}),
        );
        let (store, array) =
            recorded_with(serde_json::from_value(metadata).expect("valid array metadata"));
        assert!(Shards::new(&array).is_none());
        let whole = |shard: u64| Request {
            key: format!("a/c/{shard}/0"),
            ranges: None,
        };
        assert_eq!(
            read(&store, &array, None, &[(0, 2), (0, 2)], &[1, 1]),
            vec![whole(0)]
        );
        assert_eq!(
            read(&store, &array, None, &[(6, 10), (1, 3)], &[1, 1]),
            vec![whole(0), whole(1)]
        );
    }

    /// Inner chunks compressed, or transposed by an inner codec, decode the
    /// same; vlen strings too. Every selection is checked against the
    /// values written.
    #[test]
    fn inner_codecs_decode_inner_chunks_read_by_range() {
        for (codecs, what) in [(ZSTD, "zstd"), (TRANSPOSED, "transposed")] {
            let (store, array) = recorded("end", codecs);
            for (ranges, steps) in [
                ([(4, 6), (2, 4)], [1, 1]),
                ([(1, 27), (1, 3)], [1, 1]),
                ([(0, 28), (0, 4)], [3, 2]),
                ([(24, 28), (0, 4)], [1, 1]),
            ] {
                read(&store, &array, None, &ranges, &steps);
            }
            let (s, e) = span(&array, &[[2, 1]]);
            assert_eq!(
                read(&store, &array, None, &[(4, 6), (2, 4)], &[1, 1]),
                sorted(vec![index(0, "end"), range(0, s, e)]),
                "{what}"
            );
        }
    }

    #[test]
    fn strings_are_read_by_inner_chunk() {
        crate::runtime::handle().block_on(async {
            let memory = Arc::new(AsyncMemoryStore::new());
            let metadata: ArrayMetadata = serde_json::from_str(
                r#"{"zarr_format": 3, "node_type": "array", "shape": [12],
                    "data_type": "string",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [6]}},
                    "chunk_key_encoding": {"name": "default"},
                    "fill_value": "",
                    "codecs": [{"name": "sharding_indexed", "configuration": {
                        "chunk_shape": [2],
                        "codecs": [{"name": "vlen-utf8"}],
                        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "index_location": "end"}}]}"#,
            )
            .expect("valid array metadata");
            let writable: Arc<dyn AsyncReadableWritableListableStorageTraits> = memory.clone();
            let array = Array::new_with_metadata(writable, "/s", metadata).expect("create array");
            array.async_store_metadata().await.expect("store metadata");
            let values: Vec<String> = (0..12).map(|i| format!("s{i}")).collect();
            array
                .async_store_array_subset(&array.subset_all(), values.clone())
                .await
                .expect("store strings");
            let store = Arc::new(Recording {
                inner: memory,
                requests: Mutex::new(Vec::new()),
                short: AtomicBool::new(false),
            });
            let readable: Arc<dyn AsyncReadableListableStorageTraits> = store.clone();
            let array: Shared = Arc::new(Array::async_open(readable, "/s").await.expect("open"));
            for (start, stop) in [(3_usize, 4_usize), (1, 3), (5, 8)] {
                store.take();
                let actual = read_selection::<String>(&array, &[(start as u64, stop as u64)])
                    .await
                    .expect("read");
                assert_eq!(actual, values[start..stop]);
                let requests = store.take();
                assert!(
                    requests.iter().all(|request| request.ranges.is_some()),
                    "{start}..{stop}: {requests:?}"
                );
            }
        });
    }

    /// A handle on `array`, as an open makes it on a store of `contents`.
    fn handle(array: &Shared, contents: StoreContents) -> ZarrsArrayHandle {
        handle_at(array, &array.path().to_string(), contents)
    }

    /// [`handle`] for the array at `path` in its store, which an array
    /// opened through `locate` (at its own root) does not know.
    fn handle_at(array: &Shared, path: &str, contents: StoreContents) -> ZarrsArrayHandle {
        ZarrsArrayHandle::new(
            Arc::clone(array),
            path.to_owned(),
            crate::runtime::handle().handle().clone(),
            None,
            contents,
        )
    }

    /// Read `ranges` through `handle`, as its `read_subset` does, and return
    /// the values and the requests, sorted.
    fn read_through(
        store: &Recording,
        array: &Shared,
        handle: &ZarrsArrayHandle,
        ranges: &[(u64, u64)],
    ) -> (Vec<i32>, Vec<Request>) {
        read_with(store, array, handle.shards_for_read().as_ref(), ranges)
    }

    /// Read `ranges` with `shards`, and return the values and the requests,
    /// sorted.
    fn read_with(
        store: &Recording,
        array: &Shared,
        shards: Option<&Arc<Shards>>,
        ranges: &[(u64, u64)],
    ) -> (Vec<i32>, Vec<Request>) {
        let (values, requests) = try_read_with(store, array, shards, ranges);
        (values.expect("read"), requests)
    }

    /// [`read_with`] for any element type, and a read that may fail.
    fn try_read_with<E>(
        store: &Recording,
        array: &Shared,
        shards: Option<&Arc<Shards>>,
        ranges: &[(u64, u64)],
    ) -> (Result<Vec<E>, ArrayError>, Vec<Request>)
    where
        E: Clone + Send + Sync + 'static,
        Vec<E>: FromArrayBytes,
    {
        store.take();
        let steps = vec![1; ranges.len()];
        let values = crate::runtime::handle().block_on(read_stepped_selection_with::<E>(
            array,
            shards,
            &stepped_axes(ranges, &steps),
        ));
        (values, sorted(store.take()))
    }

    /// Shard 0 rewritten: rows 0..2 hold only the fill value (so zarrs leaves
    /// their inner chunks out), the other rows `1000 + 4 r + c`, the inner
    /// chunk of rows 2..4 and columns 0..2, never written before, included.
    fn rewritten(r: u64, c: u64) -> i32 {
        if r < 2 {
            FILL
        } else {
            1000 + i32::try_from(4 * r + c).expect("small")
        }
    }

    async fn rewrite_shard_0(store: Arc<dyn AsyncReadableWritableListableStorageTraits>) {
        let array = Array::async_open(store, "/a").await.expect("open");
        let values: Vec<i32> = (0..8)
            .flat_map(|r| (0..4).map(move |c| rewritten(r, c)))
            .collect();
        array
            .async_store_chunk(&[0, 0], values)
            .await
            .expect("rewrite shard 0");
    }

    /// On a plain store a handle reads each shard index again on every read,
    /// as zarr-python does, so a shard rewritten while the handle is open
    /// reads as it is now. Kept across reads, as on icechunk, the old index
    /// reads it wrong: here it still says an inner chunk written since was
    /// never written. (The review of #161 reproduced the other way a kept
    /// index goes wrong, an inner chunk read at its old offset; where zarrs
    /// puts each inner chunk of a shard is not set, so a test can't pin it.)
    #[test]
    fn a_plain_store_handle_reads_the_index_on_every_read() {
        let (store, array) = recorded("end", RAW);
        let mutable = handle(&array, StoreContents::Mutable);
        let kept = Arc::new(Shards::new(&array).expect("sharded"));
        assert!(mutable.shards_for_read().is_some());
        let rows = [(4, 6), (0, 2)];
        let (s, e) = span(&array, &[[2, 0]]);
        // Across two shards, a read whose shards run as tasks of their own.
        let across = [(6, 10), (0, 2)];
        let (s0, e0) = span(&array, &[[3, 0]]);
        let (s1, e1) = span(&array, &[[4, 0]]);
        for _ in 0..2 {
            let (values, requests) = read_through(&store, &array, &mutable, &rows);
            assert_eq!(values, expected(&rows, &[1, 1]));
            assert_eq!(requests, sorted(vec![index(0, "end"), range(0, s, e)]));
            let (values, requests) = read_through(&store, &array, &mutable, &across);
            assert_eq!(values, expected(&across, &[1, 1]));
            assert_eq!(
                requests,
                sorted(vec![
                    index(0, "end"),
                    range(0, s0, e0),
                    index(1, "end"),
                    range(1, s1, e1)
                ])
            );
        }
        read_with(&store, &array, Some(&kept), &rows);

        crate::runtime::handle().block_on(rewrite_shard_0(store.inner.clone()));
        let now = |ranges: &[(u64, u64)]| -> Vec<i32> {
            (ranges[0].0..ranges[0].1)
                .flat_map(|r| (ranges[1].0..ranges[1].1).map(move |c| rewritten(r, c)))
                .collect()
        };
        // Rows 2..4, columns 0..2: the inner chunk first written by the rewrite.
        let new_inner = [(2, 4), (0, 2)];
        for ranges in [rows, new_inner] {
            let (values, requests) = read_through(&store, &array, &mutable, &ranges);
            assert_eq!(values, now(&ranges), "{ranges:?}");
            assert!(requests.contains(&index(0, "end")), "{requests:?}");
        }
        let (stale, requests) = read_with(&store, &array, Some(&kept), &new_inner);
        assert!(requests.is_empty(), "the kept index: {requests:?}");
        assert_eq!(stale, vec![FILL; 4], "a kept index reads the rewrite wrong");
    }

    /// A read-only session at the tip of `repo`'s main branch, as a
    /// repository path opens it.
    async fn tip_session(repo: &Repository) -> icechunk::session::Session {
        repo.readonly_session(&icechunk::repository::VersionInfo::BranchTipRef(
            "main".to_owned(),
        ))
        .await
        .expect("read-only session")
    }

    /// A group's metadata.
    const GROUP: &str = r#"{"zarr_format": 3, "node_type": "group", "attributes": {}}"#;

    /// Store the root group's metadata in `store`.
    async fn root_group(store: &AsyncIcechunkStore) {
        store
            .set(
                &StoreKey::new("zarr.json").expect("valid key"),
                GROUP.into(),
            )
            .await
            .expect("store root group");
    }

    /// Store the root group's metadata in `store`, and a group's at each node
    /// above `path`.
    async fn groups_above(store: &AsyncIcechunkStore, path: &str) {
        root_group(store).await;
        let names: Vec<&str> = path.trim_start_matches('/').split('/').collect();
        for depth in 1..names.len() {
            store
                .set(
                    &StoreKey::new(format!("{}/zarr.json", names[..depth].join("/")))
                        .expect("valid key"),
                    GROUP.into(),
                )
                .await
                .expect("store group");
        }
    }

    /// Commit to `repo`'s main branch the array of [`write`] at `path`, a
    /// path zarrs refuses to write at: the keys zarrs writes at `/a`, moved
    /// below `path`, and a group at each node above it.
    async fn icechunk_commit_at(repo: &Repository, path: &str) {
        let memory = Arc::new(AsyncMemoryStore::new());
        write(memory.clone(), metadata("end", RAW)).await;
        let store = AsyncIcechunkStore::new(
            repo.writable_session("main")
                .await
                .expect("writable session"),
        );
        groups_above(&store, path).await;
        // The array's metadata before its chunks, which icechunk files under it.
        let mut keys = memory.list().await.expect("list");
        keys.sort_by_key(|key| !key.as_str().ends_with("zarr.json"));
        for key in keys {
            let bytes = memory.get(&key).await.expect("read").expect("a listed key");
            let below = key.as_str().strip_prefix("a/").expect("a key of `/a`");
            let moved = format!("{}/{below}", path.trim_start_matches('/'));
            store
                .set(&StoreKey::new(moved).expect("valid key"), bytes)
                .await
                .expect("store");
        }
        store
            .session()
            .write()
            .await
            .commit("write")
            .execute()
            .await
            .expect("commit");
    }

    /// Commit to `repo`'s main branch: the root group and the array (`first`),
    /// or shard 0 rewritten.
    async fn icechunk_commit(repo: &Repository, first: bool) {
        let session = repo
            .writable_session("main")
            .await
            .expect("writable session");
        let store = Arc::new(AsyncIcechunkStore::new(session));
        if first {
            root_group(&store).await;
            write(store.clone(), metadata("end", RAW)).await;
        } else {
            rewrite_shard_0(store.clone()).await;
        }
        store
            .session()
            .write()
            .await
            .commit("write")
            .execute()
            .await
            .expect("commit");
    }

    /// The array at `path` at the tip of `repo`'s main branch, through a
    /// read-only session, as a repository path opens it (through `locate`,
    /// so at its own root when its path is one zarrs refuses), in a recording
    /// store, and the kind of that store, from the session it reads through.
    async fn icechunk_open_at(
        repo: &Repository,
        path: &str,
    ) -> (Arc<Recording>, Shared, StoreContents) {
        let inner = Arc::new(AsyncIcechunkStore::new(tip_session(repo).await));
        let contents = WalkSource::Icechunk(IcechunkBundle {
            session: inner.session(),
            store: inner.clone(),
        })
        .contents();
        let store = Arc::new(Recording {
            inner,
            requests: Mutex::new(Vec::new()),
            short: AtomicBool::new(false),
        });
        let readable: Arc<dyn AsyncReadableListableStorageTraits> = store.clone();
        let (readable, at) = crate::node_location::locate(&readable, path);
        let array = Array::async_open(readable, at).await.expect("open");
        (store, Arc::new(array), contents)
    }

    /// [`icechunk_open_at`] the array of [`write`].
    async fn icechunk_open(repo: &Repository) -> (Arc<Recording>, Shared, StoreContents) {
        icechunk_open_at(repo, "/a").await
    }

    /// A handle revived from a pickle on a worker reopens the icechunk
    /// session from its bytes, and keeps shard indexes as the handle it was
    /// pickled from did.
    #[test]
    fn a_handle_revived_from_session_bytes_keeps_indexes() {
        let tmp = unique_temp_dir("partial-shards-revived");
        let bytes = crate::runtime::handle().block_on(async {
            let storage = new_local_filesystem_storage(&tmp)
                .await
                .expect("create local storage");
            let repo = Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            icechunk_commit(&repo, true).await;
            tip_session(&repo).await.as_bytes().expect("session bytes")
        });
        let spec = crate::store::ReopenSpec::IcechunkSession { bytes };
        let revived = crate::array::reopen_handle(spec, "/a").expect("reopen");
        assert!(revived.keeps_shard_indexes());
    }

    /// On icechunk a handle reads one snapshot and keeps each shard index it
    /// reads: the index is read once for the handle's life, and a commit that
    /// rewrites the shard since leaves what the handle reads as it was. For
    /// shards icechunk stores inline in the manifest (these are under its
    /// default 512-byte threshold) and as objects of their own.
    #[test]
    fn an_icechunk_handle_keeps_its_snapshot_and_its_indexes() {
        for inline in [true, false] {
            an_icechunk_handle_keeps_its_snapshot_and_its_indexes_with(inline);
        }
    }

    fn an_icechunk_handle_keeps_its_snapshot_and_its_indexes_with(inline: bool) {
        let tmp = unique_temp_dir("partial-shards-snapshot");
        let runtime = crate::runtime::handle();
        let repo = runtime.block_on(async {
            let storage = new_local_filesystem_storage(&tmp)
                .await
                .expect("create local storage");
            let config = RepositoryConfig {
                inline_chunk_threshold_bytes: (!inline).then_some(0),
                ..RepositoryConfig::default()
            };
            let repo = Repository::create(storage)
                .config(config)
                .execute()
                .await
                .expect("create repository");
            icechunk_commit(&repo, true).await;
            let payload = tip_session(&repo)
                .await
                .get_chunk_ref(
                    &IcechunkPath::new("/a").expect("path"),
                    &ChunkIndices(vec![0, 0]),
                )
                .await
                .expect("lookup");
            assert!(
                matches!(
                    (inline, &payload),
                    (true, Some(ChunkPayload::Inline(_))) | (false, Some(ChunkPayload::Ref(_)))
                ),
                "inline: {inline}, {payload:?}"
            );
            repo
        });
        let (store, array, contents) = runtime.block_on(icechunk_open(&repo));
        let kept = handle(&array, contents);
        let rows = [(4, 6), (0, 2)];
        let is_index = |request: &Request| request.ranges == index(0, "end").ranges;

        let (values, requests) = read_through(&store, &array, &kept, &rows);
        assert_eq!(values, expected(&rows, &[1, 1]));
        assert_eq!(
            requests.iter().filter(|r| is_index(r)).count(),
            1,
            "{requests:?}"
        );
        assert_eq!(requests.len(), 2, "{requests:?}");
        for ranges in [[(2, 4), (2, 4)], rows] {
            let (values, requests) = read_through(&store, &array, &kept, &ranges);
            assert_eq!(values, expected(&ranges, &[1, 1]));
            assert_eq!(requests.len(), 1, "the index is kept: {requests:?}");
            assert!(!is_index(&requests[0]), "{requests:?}");
        }

        runtime.block_on(icechunk_commit(&repo, false));
        let (values, requests) = read_through(&store, &array, &kept, &rows);
        assert_eq!(
            values,
            expected(&rows, &[1, 1]),
            "the handle reads its snapshot"
        );
        assert_eq!(requests.len(), 1, "{requests:?}");

        // A handle opened since reads the new snapshot.
        let (store, array, contents) = runtime.block_on(icechunk_open(&repo));
        let fresh = handle(&array, contents);
        let (values, _) = read_through(&store, &array, &fresh, &rows);
        let now: Vec<i32> = (4..6)
            .flat_map(|r| (0..2).map(move |c| rewritten(r, c)))
            .collect();
        assert_eq!(values, now);
    }

    /// An array whose name starts with `__` opens at the root of a store
    /// rooted at its node (zarrs refuses the name), and its handle looks its
    /// shards up in the snapshot below that node: it keeps each shard index
    /// as any icechunk handle does. Looked up at the store's root, the shard
    /// would not be found, and the index read again on every read.
    #[test]
    fn a_reserved_name_handle_keeps_its_indexes() {
        let tmp = unique_temp_dir("partial-shards-reserved");
        let runtime = crate::runtime::handle();
        let repo = runtime.block_on(async {
            let storage = new_local_filesystem_storage(&tmp)
                .await
                .expect("create local storage");
            let repo = Repository::create(storage)
                .execute()
                .await
                .expect("create repository");
            icechunk_commit_at(&repo, "/c/__s").await;
            repo
        });
        let (store, array, contents) = runtime.block_on(icechunk_open_at(&repo, "/c/__s"));
        assert!(array.path().is_root(), "opened through `locate`");
        let kept = handle_at(&array, "/c/__s", contents);
        assert!(kept.keeps_shard_indexes());
        let rows = [(4, 6), (0, 2)];
        let is_index = |request: &Request| request.ranges == index(0, "end").ranges;

        let (values, requests) = read_through(&store, &array, &kept, &rows);
        assert_eq!(values, expected(&rows, &[1, 1]));
        assert_eq!(requests.len(), 2, "{requests:?}");
        assert_eq!(
            requests.iter().filter(|r| is_index(r)).count(),
            1,
            "{requests:?}"
        );
        assert!(
            requests.iter().all(|r| r.key == "c/__s/c/0/0"),
            "{requests:?}"
        );
        let (values, requests) = read_through(&store, &array, &kept, &rows);
        assert_eq!(values, expected(&rows, &[1, 1]));
        assert_eq!(requests.len(), 1, "the index is kept: {requests:?}");
        assert!(!is_index(&requests[0]), "{requests:?}");
    }

    /// On icechunk, a ranged read of an unwritten shard or inner chunk reads
    /// as the fill value (the case that raised `ChunkNotFound` in #66).
    #[test]
    fn icechunk_partial_shard_reads_unwritten_parts_as_fill_value() {
        let tmp = unique_temp_dir("partial-shards-icechunk");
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
            root_group(&store).await;
            write(store.clone(), metadata("end", ZSTD)).await;
            let readable: Arc<dyn AsyncReadableListableStorageTraits> = store;
            let array: Shared = Arc::new(Array::async_open(readable, "/a").await.expect("open"));
            let shards = Arc::new(Shards::new(&array).expect("sharded"));
            for (ranges, steps) in [
                ([(2, 4), (0, 2)], [1, 1]),
                ([(17, 19), (0, 2)], [1, 1]),
                ([(1, 27), (1, 3)], [1, 1]),
                ([(0, 28), (0, 4)], [5, 3]),
                ([(24, 28), (0, 4)], [1, 1]),
            ] {
                let actual = read_stepped_selection_with::<i32>(
                    &array,
                    Some(&shards),
                    &stepped_axes(&ranges, &steps),
                )
                .await
                .unwrap_or_else(|err| panic!("{ranges:?} by {steps:?}: {err}"));
                assert_eq!(actual, expected(&ranges, &steps), "{ranges:?} by {steps:?}");
            }
        });
    }

    // ---- Virtual shards (#166) -------------------------------------------

    /// The array of the virtual-shard tests, the review of #161's case: 8 x 4
    /// `uint16`, one shard of 8 inner chunks of one row each, uncompressed,
    /// the index at the end (with its crc32c checksum).
    fn virtual_metadata() -> ArrayMetadata {
        serde_json::from_str(
            r#"{"zarr_format": 3, "node_type": "array", "shape": [8, 4],
                "data_type": "uint16",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [8, 4]}},
                "chunk_key_encoding": {"name": "default"},
                "fill_value": 0,
                "codecs": [{"name": "sharding_indexed", "configuration": {
                    "chunk_shape": [1, 4],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}},
                                     {"name": "crc32c"}],
                    "index_location": "end"}}]}"#,
        )
        .expect("valid array metadata")
    }

    /// The rows written before the rewrite, each filled with one value; the
    /// others hold the fill value 0.
    const BEFORE: [(u64, u16); 2] = [(2, 22), (5, 55)];
    /// The rows after: another writer fills row 0 and rewrites row 5, and
    /// row 2 goes back to the fill value, so the shard keeps its length (the
    /// reference pins its offset and length) while its inner chunks move.
    const AFTER: [(u64, u16); 2] = [(0, 11), (5, 77)];

    /// The values of the array holding `rows`, row-major.
    fn rows_of(rows: &[(u64, u16)]) -> Vec<u16> {
        (0..8)
            .flat_map(|r| {
                let value = rows
                    .iter()
                    .find(|(row, _)| *row == r)
                    .map_or(0, |&(_, v)| v);
                [value; 4]
            })
            .collect()
    }

    /// The shard of the virtual-shard array holding `rows`, as zarrs writes
    /// it.
    async fn shard_bytes(rows: &[(u64, u16)]) -> Vec<u8> {
        let memory = Arc::new(AsyncMemoryStore::new());
        let array = Array::new_with_metadata(memory.clone(), "/v", virtual_metadata())
            .expect("create array");
        array
            .async_store_chunk(&[0, 0], rows_of(rows))
            .await
            .expect("store shard");
        memory
            .get(&StoreKey::new("v/c/0/0").expect("key"))
            .await
            .expect("read shard")
            .expect("shard written")
            .to_vec()
    }

    /// What a virtual reference pins of the object it points into.
    #[derive(Clone, Copy, Debug)]
    enum Pin {
        Nothing,
        ETag,
        /// The modification time of an object last modified more than
        /// [`LAST_MODIFIED_MARGIN`] ago.
        LastModified,
        /// The second after the modification time of an object modified
        /// now: a pin in the future, which a rewrite dated as the object
        /// was still passes.
        RecentLastModified,
    }

    /// The time `file` was last modified, rounded up to a whole second, as
    /// a pin: a reference records seconds, and a read of an object modified
    /// after the pinned second fails.
    fn modified_second(file: &std::path::Path) -> u32 {
        let modified = std::fs::metadata(file)
            .and_then(|meta| meta.modified())
            .expect("modification time")
            .duration_since(std::time::UNIX_EPOCH)
            .expect("after the epoch");
        u32::try_from(modified.as_secs() + 1).expect("before 2106")
    }

    /// The checksum `pin` records for `file` as it is now.
    async fn checksum(file: &std::path::Path, pin: Pin) -> Option<Checksum> {
        match pin {
            Pin::Nothing => None,
            Pin::LastModified => {
                let long_ago = std::time::SystemTime::now()
                    - LAST_MODIFIED_MARGIN
                    - std::time::Duration::from_mins(10);
                set_modified(file, long_ago);
                Some(Checksum::LastModified(SecondsSinceEpoch(modified_second(
                    file,
                ))))
            }
            Pin::RecentLastModified => Some(Checksum::LastModified(SecondsSinceEpoch(
                modified_second(file),
            ))),
            Pin::ETag => {
                let local = LocalFileSystem::new();
                let meta = local
                    .head(&ObjPath::from_filesystem_path(file).expect("object path"))
                    .await
                    .expect("head");
                // `LocalFileSystem`'s ETags are quoted, and icechunk strips
                // one pair of quotes off the pinned ETag before its
                // conditional read, so a pin of the ETag as it is never
                // matches a local file: quote it once more.
                let e_tag = meta.e_tag.expect("an ETag");
                Some(Checksum::ETag(ETag(format!("\"{e_tag}\""))))
            }
        }
    }

    /// A repository at `dir/repo` whose array `/v` is one virtual shard: a
    /// reference, pinned by `pin`, to the whole of `dir/ext/shard`, which
    /// holds [`BEFORE`], in a `file://` virtual chunk container the
    /// repository authorizes. Returns the repository and the shard's file.
    async fn virtual_repo(dir: &std::path::Path, pin: Pin) -> (Repository, PathBuf) {
        virtual_repo_at(dir, pin, "/v").await
    }

    /// [`virtual_repo`] with the array at `path`, which may be a path zarrs
    /// refuses to write at: its metadata is stored as is, with a group at
    /// each node above it.
    async fn virtual_repo_at(dir: &std::path::Path, pin: Pin, path: &str) -> (Repository, PathBuf) {
        let ext = dir.join("ext");
        std::fs::create_dir_all(&ext).expect("create the container directory");
        let ext = ext.canonicalize().expect("canonical path");
        let file = ext.join("shard");
        let bytes = shard_bytes(&BEFORE).await;
        std::fs::write(&file, &bytes).expect("write the shard");

        let prefix = format!("file://{}/", ext.display());
        let mut config = RepositoryConfig::default();
        config
            .set_virtual_chunk_container(
                VirtualChunkContainer::new(
                    prefix.clone(),
                    ObjectStoreConfig::LocalFileSystem(ext.clone()),
                )
                .expect("container"),
            )
            .expect("set container");
        let storage = new_local_filesystem_storage(&dir.join("repo"))
            .await
            .expect("create local storage");
        let repo = Repository::create(storage)
            .config(config)
            .authorize_virtual_chunk_access(HashMap::from([(
                prefix,
                Some(Credentials::LocalFileSystemAccess),
            )]))
            .execute()
            .await
            .expect("create repository");

        let store = Arc::new(AsyncIcechunkStore::new(
            repo.writable_session("main")
                .await
                .expect("writable session"),
        ));
        groups_above(&store, path).await;
        store
            .set(
                &StoreKey::new(format!("{}/zarr.json", path.trim_start_matches('/')))
                    .expect("valid key"),
                serde_json::to_vec(&virtual_metadata())
                    .expect("serialize")
                    .into(),
            )
            .await
            .expect("store array metadata");
        let reference = VirtualChunkRef {
            location: VirtualChunkLocation::from_url(&format!("file://{}", file.display()))
                .expect("location"),
            offset: 0,
            length: bytes.len() as u64,
            checksum: checksum(&file, pin).await,
        };
        let session = store.session();
        let mut session = session.write().await;
        session
            .set_chunk_ref(
                IcechunkPath::new(path).expect("path"),
                ChunkIndices(vec![0, 0]),
                Some(ChunkPayload::Virtual(reference)),
            )
            .await
            .expect("set the virtual reference");
        session
            .commit("virtual shard")
            .execute()
            .await
            .expect("commit");
        (repo, file)
    }

    /// Date `file` as last modified at `when`.
    fn set_modified(file: &std::path::Path, when: std::time::SystemTime) {
        std::fs::File::options()
            .write(true)
            .open(file)
            .and_then(|f| f.set_modified(when))
            .expect("set the modification time");
    }

    /// Rewrite the shard in `file` to hold [`AFTER`], as another writer
    /// would, and date it at `when`.
    fn rewrite_shard_dated(file: &std::path::Path, when: std::time::SystemTime) {
        let bytes = crate::runtime::handle().block_on(shard_bytes(&AFTER));
        assert_eq!(
            std::fs::metadata(file).expect("metadata").len(),
            bytes.len() as u64,
            "the rewrite keeps the referenced length"
        );
        std::fs::write(file, &bytes).expect("rewrite the shard");
        set_modified(file, when);
    }

    /// Rewrite the shard in `file` to hold [`AFTER`], dated a minute after
    /// the second a pin may record.
    fn rewrite_shard(file: &std::path::Path) {
        let pinned = modified_second(file);
        rewrite_shard_dated(
            file,
            std::time::UNIX_EPOCH + std::time::Duration::from_secs(u64::from(pinned) + 60),
        );
    }

    /// The index request of the virtual-shard array: 8 inner chunks of 16
    /// bytes and a crc32c checksum, from the end.
    fn virtual_index() -> Request {
        Request {
            key: "v/c/0/0".to_owned(),
            ranges: Some(vec![ByteRange::Suffix(8 * 16 + 4)]),
        }
    }

    /// Read row `row` of the virtual-shard array through `handle`: the
    /// values and the requests.
    fn read_row(
        store: &Recording,
        array: &Shared,
        handle: &ZarrsArrayHandle,
        row: u64,
    ) -> (Result<Vec<u16>, ArrayError>, Vec<Request>) {
        try_read_with::<u16>(
            store,
            array,
            handle.shards_for_read().as_ref(),
            &[(row, row + 1), (0, 4)],
        )
    }

    /// The rows the array at `path` reads now through a handle opened now,
    /// read whole by zarrs: what a fresh open returns.
    fn fresh_rows(repo: &Repository, path: &str) -> Vec<u16> {
        crate::runtime::handle().block_on(async {
            let (_, array, _) = icechunk_open_at(repo, path).await;
            array
                .async_retrieve_array_subset::<Vec<u16>>(&array.subset_all())
                .await
                .expect("read whole")
        })
    }

    /// A virtual shard whose reference pins nothing, or pins a modification
    /// time too recent to rule out a rewrite icechunk still accepts, can be
    /// rewritten under an open handle with no error: the handle reads its
    /// index on every read, as on a plain store, so after a rewrite that
    /// moves the inner chunks (dated as the object was, which a recent pin
    /// accepts) it reads what a handle opened since reads. The index is
    /// read once within a read and kept by none.
    #[test]
    fn a_virtual_shard_that_can_change_reads_its_index_on_every_read() {
        for pin in [Pin::Nothing, Pin::RecentLastModified] {
            let tmp = unique_temp_dir("partial-shards-virtual-changing");
            let runtime = crate::runtime::handle();
            let (repo, file) = runtime.block_on(virtual_repo(&tmp, pin));
            let (store, array, contents) = runtime.block_on(icechunk_open_at(&repo, "/v"));
            let opened = handle(&array, contents);
            assert!(opened.keeps_shard_indexes());
            // Values first, requests after: a kept index shows as wrong
            // values once the shard is rewritten.
            let mut before = Vec::new();
            for (row, value) in BEFORE {
                let (values, requests) = read_row(&store, &array, &opened, row);
                assert_eq!(values.expect("read"), vec![value; 4], "{pin:?}");
                before.push(requests);
            }

            let modified = std::fs::metadata(&file)
                .and_then(|meta| meta.modified())
                .expect("modification time");
            rewrite_shard_dated(&file, modified);
            let now = fresh_rows(&repo, "/v");
            assert_eq!(now, rows_of(&AFTER), "{pin:?}");
            let mut after = Vec::new();
            for row in [5, 0, 2, 5, 7] {
                let (values, requests) = read_row(&store, &array, &opened, row);
                let start = usize::try_from(4 * row).expect("small");
                assert_eq!(
                    values.expect("read"),
                    now[start..start + 4],
                    "{pin:?}: row {row}"
                );
                after.push(requests);
            }
            for requests in before {
                assert_eq!(requests.len(), 2, "{pin:?}: {requests:?}");
                assert!(requests.contains(&virtual_index()), "{pin:?}: {requests:?}");
            }
            for requests in after {
                assert!(requests.contains(&virtual_index()), "{pin:?}: {requests:?}");
            }
            // Rows of several inner chunks in one read: one index request.
            let (values, requests) = try_read_with::<u16>(
                &store,
                &array,
                opened.shards_for_read().as_ref(),
                &[(0, 6), (0, 4)],
            );
            assert_eq!(values.expect("read"), now[..24], "{pin:?}");
            assert_eq!(
                requests.iter().filter(|r| **r == virtual_index()).count(),
                1,
                "{pin:?}: {requests:?}"
            );
        }
    }

    /// An unpinned virtual shard of an array whose name starts with `__`,
    /// opened through `locate` at the root of a store rooted at its node,
    /// reads its rows' values before and after a rewrite, with requests
    /// named under the node's path and its index read on every read. This
    /// does not pin where the shard is looked up: a lookup at the store's
    /// root finds nothing and also reads the index every time. The pinned
    /// case below does.
    #[test]
    fn a_reserved_name_virtual_shard_that_can_change_reads_its_index_on_every_read() {
        let tmp = unique_temp_dir("partial-shards-virtual-reserved");
        let runtime = crate::runtime::handle();
        let (repo, file) = runtime.block_on(virtual_repo_at(&tmp, Pin::Nothing, "/c/__v"));
        let (store, array, contents) = runtime.block_on(icechunk_open_at(&repo, "/c/__v"));
        assert!(array.path().is_root(), "opened through `locate`");
        let opened = handle_at(&array, "/c/__v", contents);
        let index = Request {
            key: "c/__v/c/0/0".to_owned(),
            ..virtual_index()
        };
        for (row, value) in BEFORE {
            let (values, requests) = read_row(&store, &array, &opened, row);
            assert_eq!(values.expect("read"), vec![value; 4]);
            assert_eq!(requests.len(), 2, "{requests:?}");
            assert!(requests.contains(&index), "{requests:?}");
        }

        rewrite_shard(&file);
        let now = fresh_rows(&repo, "/c/__v");
        assert_eq!(now, rows_of(&AFTER));
        for row in [5, 0, 2] {
            let (values, requests) = read_row(&store, &array, &opened, row);
            let start = usize::try_from(4 * row).expect("small");
            assert_eq!(values.expect("read"), now[start..start + 4], "row {row}");
            assert!(requests.contains(&index), "row {row}: {requests:?}");
        }
    }

    /// A virtual shard pinned by its `ETag` of an array whose name starts
    /// with `__` is found pinned only by a lookup in the snapshot below the
    /// node (at the store's root the lookup finds nothing, and the index is
    /// read on every read): its index is read once and kept, and once the
    /// object is rewritten a read fails with icechunk's error.
    #[test]
    fn a_reserved_name_pinned_virtual_shard_keeps_its_index() {
        let tmp = unique_temp_dir("partial-shards-virtual-reserved-pinned");
        let runtime = crate::runtime::handle();
        let (repo, file) = runtime.block_on(virtual_repo_at(&tmp, Pin::ETag, "/c/__v"));
        let (store, array, contents) = runtime.block_on(icechunk_open_at(&repo, "/c/__v"));
        assert!(array.path().is_root(), "opened through `locate`");
        let kept = handle_at(&array, "/c/__v", contents);
        let index = Request {
            key: "c/__v/c/0/0".to_owned(),
            ..virtual_index()
        };
        let (values, requests) = read_row(&store, &array, &kept, 5);
        assert_eq!(values.expect("read"), vec![55; 4]);
        assert_eq!(requests.len(), 2, "{requests:?}");
        assert!(requests.contains(&index), "{requests:?}");
        for (row, value) in BEFORE {
            let (values, requests) = read_row(&store, &array, &kept, row);
            assert_eq!(values.expect("read"), vec![value; 4]);
            assert_eq!(requests.len(), 1, "the index is kept: {requests:?}");
            assert!(!requests.contains(&index), "{requests:?}");
        }

        rewrite_shard(&file);
        let (values, _) = read_row(&store, &array, &kept, 5);
        let message = values.expect_err("a read of a changed object").to_string();
        assert!(
            message.contains("the checksum of the object owning the virtual chunk has changed"),
            "{message}"
        );
    }

    /// A virtual shard pinned by `ETag`, or by a modification time past the
    /// margin, cannot change under the handle without icechunk refusing the
    /// read: its index is kept, as a native shard's,
    /// and once the object is rewritten a read that fetches any of its
    /// bytes fails with icechunk's error. A read the kept index answers
    /// alone (an inner chunk it lists as never written) reads the fill
    /// value, as the referenced version of the object holds it.
    #[test]
    fn a_pinned_virtual_shard_keeps_its_index_and_fails_once_rewritten() {
        for pin in [Pin::ETag, Pin::LastModified] {
            let tmp = unique_temp_dir("partial-shards-virtual-pinned");
            let runtime = crate::runtime::handle();
            let (repo, file) = runtime.block_on(virtual_repo(&tmp, pin));
            let (store, array, contents) = runtime.block_on(icechunk_open_at(&repo, "/v"));
            let kept = handle(&array, contents);
            let (values, requests) = read_row(&store, &array, &kept, 5);
            assert_eq!(values.expect("read"), vec![55; 4], "{pin:?}");
            assert_eq!(requests.len(), 2, "{pin:?}: {requests:?}");
            assert!(requests.contains(&virtual_index()), "{pin:?}: {requests:?}");
            for (row, value) in BEFORE {
                let (values, requests) = read_row(&store, &array, &kept, row);
                assert_eq!(values.expect("read"), vec![value; 4], "{pin:?}");
                assert_eq!(
                    requests.len(),
                    1,
                    "{pin:?}: the index is kept: {requests:?}"
                );
                assert!(!requests.contains(&virtual_index()), "{pin:?}");
            }

            rewrite_shard(&file);
            for row in [2, 5] {
                let (values, _) = read_row(&store, &array, &kept, row);
                let message = values.expect_err("a read of a changed object").to_string();
                assert!(
                    message.contains(
                        "the checksum of the object owning the virtual chunk has changed"
                    ),
                    "{pin:?}: {message}"
                );
            }
            let (values, requests) = read_row(&store, &array, &kept, 0);
            assert_eq!(values.expect("read"), vec![0; 4], "{pin:?}");
            assert!(requests.is_empty(), "{pin:?}: {requests:?}");
            // A handle opened since reads the index, and fails.
            let (store, array, contents) = runtime.block_on(icechunk_open_at(&repo, "/v"));
            let fresh = handle(&array, contents);
            let (values, _) = read_row(&store, &array, &fresh, 0);
            assert!(values.is_err(), "{pin:?}");
        }
    }

    /// A handle revived from session bytes (a pickle sent to a worker) looks
    /// its shards up in the session it reopens, so it decides as the handle
    /// it was pickled from: an unpinned virtual shard rewritten under it
    /// reads as it is now.
    #[test]
    fn a_revived_handle_reads_an_unpinned_virtual_shard_as_it_is_now() {
        let tmp = unique_temp_dir("partial-shards-virtual-revived");
        let runtime = crate::runtime::handle();
        let (repo, file) = runtime.block_on(virtual_repo(&tmp, Pin::Nothing));
        let bytes =
            runtime.block_on(async { tip_session(&repo).await.as_bytes().expect("session bytes") });
        let revived =
            crate::array::reopen_handle(crate::store::ReopenSpec::IcechunkSession { bytes }, "/v")
                .expect("reopen");
        let read = |row: u64| -> Vec<u16> {
            crate::runtime::handle()
                .block_on(read_stepped_selection_with::<u16>(
                    revived.array(),
                    revived.shards_for_read().as_ref(),
                    &stepped_axes(&[(row, row + 1), (0, 4)], &[1, 1]),
                ))
                .expect("read")
        };
        assert_eq!(read(5), vec![55; 4]);
        rewrite_shard(&file);
        let now = fresh_rows(&repo, "/v");
        for row in 0..8 {
            let start = usize::try_from(4 * row).expect("small");
            assert_eq!(read(row), now[start..start + 4], "row {row}");
        }
    }

    /// When the lookup cannot say whether a shard can change (here it asks a
    /// session that has no such array, so the lookup fails), the handle
    /// keeps nothing and reads the index again on every read.
    #[test]
    fn a_shard_whose_kind_is_uncertain_is_read_like_a_plain_one() {
        let (store, array) = recorded("end", RAW);
        let (_repo, bytes) = crate::test_support::session_bytes_for_new_repo("uncertain");
        let other =
            crate::store::build_store_from_spec(&crate::store::ReopenSpec::IcechunkSession {
                bytes,
            })
            .expect("session bytes")
            .contents();
        let opened = handle(&array, other);
        let (s, e) = span(&array, &[[2, 0]]);
        for _ in 0..2 {
            let (values, requests) = read_through(&store, &array, &opened, &[(4, 6), (0, 2)]);
            assert_eq!(values, expected(&[(4, 6), (0, 2)], &[1, 1]));
            assert_eq!(requests, sorted(vec![index(0, "end"), range(0, s, e)]));
        }
    }
}
