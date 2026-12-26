//! The `transpose` codec, decoded with a copy of whole elements in tiles
//! (#288).
//!
//! zarrs 0.23.15 copies a transposed chunk through ndarray's iterator over a
//! dynamic number of dimensions, at 24 to 36 ns an element whatever its size,
//! which made a transposed chunk read several times slower. [`register`] puts
//! [`Transpose`] in front of zarrs's codec: it decodes chunks of a fixed-size
//! dtype itself, and leaves everything else to zarrs.
//!
//! Remove it once zarrs decodes as fast (zarrs/zarrs#529).

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::{Arc, Once};

use zarrs::array::codec::api::{
    ArrayBytes, ArrayBytesRaw, ArrayCodecTraits, ArrayPartialDecoderTraits,
    ArrayPartialEncoderTraits, ArrayToArrayCodecTraits, AsyncArrayPartialDecoderTraits,
    AsyncArrayPartialEncoderTraits, Codec, CodecError, CodecMetadataOptions, CodecOptions,
    CodecRuntimePluginV3, CodecTraits, PartialDecoderCapability, PartialEncoderCapability,
    RecommendedConcurrency, register_codec_v3,
};
use zarrs::array::codec::{TransposeCodec, TransposeCodecConfiguration};
use zarrs::array::{ChunkShape, DataType, FillValue};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{ExtensionAliasesV3, ExtensionName, PluginCreateError, ZarrVersion};

/// Make zarrs create [`Transpose`] for `transpose`: a codec registered at run
/// time goes before the ones compiled into zarrs. Once per process.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        register_codec_v3(CodecRuntimePluginV3::new(
            TransposeCodec::matches_name_v3,
            create,
        ));
    });
}

fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
    let configuration: TransposeCodecConfiguration = metadata.to_typed_configuration()?;
    let zarrs = Arc::new(TransposeCodec::new_with_configuration(&configuration)?);
    Ok(Codec::ArrayToArray(match configuration {
        TransposeCodecConfiguration::V1(configuration) => Arc::new(Transpose {
            zarrs,
            order: configuration.order.0,
        }),
        _ => zarrs,
    }))
}

/// zarrs's codec, but for the decode of a chunk of a fixed-size dtype.
#[derive(Debug)]
struct Transpose {
    zarrs: Arc<TransposeCodec>,
    /// Axis `i` of an encoded chunk is axis `order[i]` of the decoded one. A
    /// permutation, as zarrs checks when it reads the configuration.
    order: Vec<usize>,
}

impl ExtensionName for Transpose {
    fn name(&self, version: ZarrVersion) -> Option<Cow<'static, str>> {
        self.zarrs.name(version)
    }
}

impl CodecTraits for Transpose {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(
        &self,
        version: ZarrVersion,
        options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        self.zarrs.configuration(version, options)
    }

    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        self.zarrs.partial_decoder_capability()
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        self.zarrs.partial_encoder_capability()
    }
}

impl ArrayCodecTraits for Transpose {
    fn recommended_concurrency(
        &self,
        shape: &[NonZeroU64],
        data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        self.zarrs.recommended_concurrency(shape, data_type)
    }
}

#[async_trait::async_trait]
impl ArrayToArrayCodecTraits for Transpose {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self
    }

    fn decoded_partial_decode_granularity(
        &self,
        decoded_shape: &[NonZeroU64],
        encoded_granularity: &[NonZeroU64],
    ) -> Result<ChunkShape, CodecError> {
        self.zarrs
            .decoded_partial_decode_granularity(decoded_shape, encoded_granularity)
    }

    fn encoded_data_type(&self, decoded_data_type: &DataType) -> Result<DataType, CodecError> {
        self.zarrs.encoded_data_type(decoded_data_type)
    }

    fn encoded_fill_value(
        &self,
        data_type: &DataType,
        fill_value: &FillValue,
    ) -> Result<FillValue, CodecError> {
        self.zarrs.encoded_fill_value(data_type, fill_value)
    }

    fn encoded_shape(&self, decoded_shape: &[NonZeroU64]) -> Result<ChunkShape, CodecError> {
        self.zarrs.encoded_shape(decoded_shape)
    }

    fn decoded_shape(
        &self,
        encoded_shape: &[NonZeroU64],
    ) -> Result<Option<ChunkShape>, CodecError> {
        self.zarrs.decoded_shape(encoded_shape)
    }

    fn encode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        self.zarrs
            .encode(bytes, shape, data_type, fill_value, options)
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        // Bytes that do not fit the shape go to zarrs too, for its error.
        match (bytes, data_type.fixed_size()) {
            (ArrayBytes::Fixed(bytes), Some(size))
                if shape.len() == self.order.len()
                    && num_bytes(shape, size) == Some(bytes.len()) =>
            {
                Ok(decode(bytes, shape, &self.order, size).into())
            }
            (bytes, _) => self
                .zarrs
                .decode(bytes, shape, data_type, fill_value, options),
        }
    }

    fn partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn ArrayPartialDecoderTraits>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        options: &CodecOptions,
    ) -> Result<Arc<dyn ArrayPartialDecoderTraits>, CodecError> {
        Arc::clone(&self.zarrs).partial_decoder(input_handle, shape, data_type, fill_value, options)
    }

    fn partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn ArrayPartialEncoderTraits>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        options: &CodecOptions,
    ) -> Result<Arc<dyn ArrayPartialEncoderTraits>, CodecError> {
        Arc::clone(&self.zarrs).partial_encoder(
            input_output_handle,
            shape,
            data_type,
            fill_value,
            options,
        )
    }

    async fn async_partial_decoder(
        self: Arc<Self>,
        input_handle: Arc<dyn AsyncArrayPartialDecoderTraits>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        options: &CodecOptions,
    ) -> Result<Arc<dyn AsyncArrayPartialDecoderTraits>, CodecError> {
        Arc::clone(&self.zarrs)
            .async_partial_decoder(input_handle, shape, data_type, fill_value, options)
            .await
    }

    async fn async_partial_encoder(
        self: Arc<Self>,
        input_output_handle: Arc<dyn AsyncArrayPartialEncoderTraits>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        fill_value: &FillValue,
        options: &CodecOptions,
    ) -> Result<Arc<dyn AsyncArrayPartialEncoderTraits>, CodecError> {
        Arc::clone(&self.zarrs)
            .async_partial_encoder(input_output_handle, shape, data_type, fill_value, options)
            .await
    }
}

/// The size of a chunk of `shape` of elements of `size` bytes, if it fits.
fn num_bytes(shape: &[NonZeroU64], size: usize) -> Option<usize> {
    shape.iter().try_fold(size, |bytes, len| {
        bytes.checked_mul(usize::try_from(len.get()).ok()?)
    })
}

/// An axis of a decoded chunk.
#[derive(Clone, Copy, Debug)]
struct Axis {
    len: usize,
    /// How far apart its neighbours are in the decoded chunk, in elements.
    to: usize,
    /// The same in the encoded chunk.
    from: usize,
}

/// The axes an order moves, and how many elements move together: the axes of
/// the decoded chunk of `shape`, in order, without those of length 1, with
/// neighbours that stay neighbours in the encoded chunk as one, and without
/// the last ones if they are the last of both chunks. Those make the runs of
/// elements, and strides are counted in runs. No axis is left if none moves.
///
/// `order` is as in [`Transpose`]; the chunk's size has to fit a `usize`.
fn moved_axes(shape: &[NonZeroU64], order: &[usize]) -> (Vec<Axis>, usize) {
    let len = |axis: usize| usize::try_from(shape[axis].get()).expect("the chunk fits");
    let mut from = vec![1; shape.len()];
    let mut stride = 1;
    for &axis in order.iter().rev() {
        from[axis] = stride;
        stride *= len(axis);
    }
    // From the last axis to the first, whose strides are then known.
    let mut axes: Vec<Axis> = Vec::with_capacity(shape.len());
    let (mut run, mut to) = (1, 1);
    for (axis, from) in from.into_iter().enumerate().rev() {
        // The run is innermost in both chunks, so it divides these.
        let (len, from) = (len(axis), from / run);
        match axes.last_mut() {
            _ if len == 1 => {}
            None if from == 1 => run *= len,
            Some(inner) if from == inner.from * inner.len => inner.len *= len,
            _ => axes.push(Axis {
                len,
                to: to / run,
                from,
            }),
        }
        to *= len;
    }
    axes.reverse();
    (axes, run)
}

/// `bytes`, an encoded chunk of `shape` of elements of `size` bytes, decoded:
/// `bytes` themselves if `order` moves none.
fn decode<'a>(
    bytes: ArrayBytesRaw<'a>,
    shape: &[NonZeroU64],
    order: &[usize],
    size: usize,
) -> ArrayBytesRaw<'a> {
    let (axes, run) = moved_axes(shape, order);
    if axes.is_empty() {
        bytes
    } else {
        copy(&bytes, &axes, size * run).into()
    }
}

/// The elements of `size` bytes of `from` in the order of `axes`.
fn copy(from: &[u8], axes: &[Axis], size: usize) -> Vec<u8> {
    let mut to = vec![0; from.len()];
    match size {
        1 => copy_tiles::<1>(from, &mut to, axes),
        2 => copy_tiles::<2>(from, &mut to, axes),
        4 => copy_tiles::<4>(from, &mut to, axes),
        8 => copy_tiles::<8>(from, &mut to, axes),
        12 => copy_tiles::<12>(from, &mut to, axes),
        16 => copy_tiles::<16>(from, &mut to, axes),
        _ => for_each_offset(axes, 0, 0, &mut |i, j| {
            to[i * size..][..size].copy_from_slice(&from[j * size..][..size]);
        }),
    }
    to
}

/// A tile is as long as the elements of `N` bytes in a cache line, so that
/// both its rows and its columns use whole lines.
const CACHE_LINE: usize = 64;

/// [`copy`] of elements of `N` bytes, in tiles of the last axis, contiguous in
/// `to`, and of the axis contiguous in `from`, which has to be another one.
fn copy_tiles<const N: usize>(from: &[u8], to: &mut [u8], axes: &[Axis]) {
    let tile = CACHE_LINE / N;
    let (from, to) = (from.as_chunks::<N>().0, to.as_chunks_mut::<N>().0);
    let (columns, axes) = axes.split_last().expect("at least two axes");
    let rows = axes.iter().position(|axis| axis.from == 1);
    let rows = rows.expect("an axis is contiguous in `from`");
    let (outer, rows, inner) = (&axes[..rows], axes[rows], &axes[rows + 1..]);
    for_each_offset(outer, 0, 0, &mut |i, j| {
        for row in (0..rows.len).step_by(tile) {
            let height = tile.min(rows.len - row);
            for_each_offset(inner, i + row * rows.to, j + row, &mut |i, j| {
                for column in (0..columns.len).step_by(tile) {
                    let width = tile.min(columns.len - column);
                    let (i, j) = (i + column, j + column * columns.from);
                    for row in 0..height {
                        let to = &mut to[i + row * rows.to..][..width];
                        let from = from[j + row..].iter().step_by(columns.from);
                        for (to, from) in to.iter_mut().zip(from) {
                            *to = *from;
                        }
                    }
                }
            });
        }
    });
}

/// Call `f` with the offsets in the decoded and in the encoded chunk of each
/// index of `axes`, in order, counted from `to` and `from`.
fn for_each_offset(axes: &[Axis], to: usize, from: usize, f: &mut impl FnMut(usize, usize)) {
    let Some((first, rest)) = axes.split_first() else {
        return f(to, from);
    };
    for i in 0..first.len {
        for_each_offset(rest, to + i * first.to, from + i * first.from, f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zarrs::array::codec::TransposeOrder;
    use zarrs::array::{Element, data_type};

    /// The codec zarrs creates for `order`.
    fn codec(order: &[usize]) -> Arc<dyn ArrayToArrayCodecTraits> {
        register();
        let metadata =
            serde_json::json!({"name": "transpose", "configuration": {"order": order}}).to_string();
        let metadata: MetadataV3 = serde_json::from_str(&metadata).expect("valid metadata");
        match Codec::from_metadata(&metadata).expect("a supported codec") {
            Codec::ArrayToArray(codec) => codec,
            other => panic!("not an array to array codec: {other:?}"),
        }
    }

    /// zarrs's own codec for `order`.
    fn zarrs_codec(order: &[usize]) -> TransposeCodec {
        TransposeCodec::new(TransposeOrder::new(order).expect("a permutation"))
    }

    fn shape(shape: &[u64]) -> ChunkShape {
        let len = |&len| NonZeroU64::new(len).expect("not empty");
        shape.iter().map(len).collect()
    }

    fn raw_bits(size: usize) -> DataType {
        let metadata = MetadataV3::new(format!("r{}", size * 8));
        DataType::from_metadata(&metadata).expect("a supported dtype")
    }

    /// Numbers that look random, the same in each run (xorshift).
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.next() % n as u64).expect("below a usize")
        }
    }

    /// Random chunks of random shapes and orders, encoded by zarrs, decode to
    /// the bytes encoded, which are also those zarrs decodes.
    #[test]
    fn decodes_as_zarrs_does() {
        // Around the length of a tile, for each element size.
        const LENGTHS: [u64; 12] = [1, 1, 2, 3, 4, 5, 7, 8, 9, 16, 33, 65];
        let options = CodecOptions::default();
        let mut random = Random(288);
        for size in [1, 2, 3, 4, 8, 12, 16, 20] {
            let data_type = raw_bits(size);
            let fill_value = FillValue::new(vec![0; size]);
            for _ in 0..150 {
                let mut lengths: Vec<u64> = Vec::new();
                for _ in 0..=random.below(5) {
                    let len = LENGTHS[random.below(LENGTHS.len())];
                    if lengths.iter().product::<u64>() * len <= 4_000 {
                        lengths.push(len);
                    }
                }
                let mut order: Vec<usize> = (0..lengths.len()).collect();
                for i in (1..order.len()).rev() {
                    order.swap(i, random.below(i + 1));
                }
                let shape = shape(&lengths);
                let len = num_bytes(&shape, size).expect("small");
                let written: Vec<u8> = (0..len).map(|_| random.next().to_le_bytes()[0]).collect();

                let zarrs = zarrs_codec(&order);
                let bytes = ArrayBytes::from(written.as_slice());
                let encoded = zarrs
                    .encode(bytes, &shape, &data_type, &fill_value, &options)
                    .expect("valid bytes");
                let theirs = zarrs
                    .decode(encoded.clone(), &shape, &data_type, &fill_value, &options)
                    .expect("valid bytes");
                let ours = codec(&order)
                    .decode(encoded, &shape, &data_type, &fill_value, &options)
                    .expect("valid bytes");
                let ours = ours.into_fixed().expect("fixed-size elements");
                let what = format!("{size} bytes, shape {lengths:?}, order {order:?}");
                assert!(*ours == *written, "not as written: {what}");
                assert!(
                    ours == theirs.into_fixed().expect("fixed-size elements"),
                    "not as zarrs: {what}"
                );
            }
        }
    }

    /// Axes that do not move past a longer one cost no copy.
    #[test]
    fn a_chunk_is_not_copied_when_nothing_moves() {
        for (lengths, order, same) in [
            (vec![7], vec![0], true),
            (vec![1, 1], vec![1, 0], true),
            (vec![3, 4, 5], vec![0, 1, 2], true),
            (vec![1, 4, 5], vec![1, 0, 2], true),
            (vec![4, 1, 5, 1], vec![3, 0, 2, 1], true),
            (vec![1, 4, 5], vec![0, 2, 1], false),
        ] {
            let shape = shape(&lengths);
            let owned = vec![0u8; num_bytes(&shape, 1).expect("small")];
            let buffer = owned.as_ptr();
            let decoded = codec(&order)
                .decode(
                    owned.into(),
                    &shape,
                    &data_type::uint8(),
                    &FillValue::from(0u8),
                    &CodecOptions::default(),
                )
                .expect("valid bytes")
                .into_fixed()
                .expect("fixed-size elements");
            assert_eq!(decoded.as_ptr() == buffer, same, "{lengths:?} {order:?}");
        }
    }

    #[test]
    fn neighbours_that_stay_neighbours_are_one_axis() {
        // Encoded (5, 6, 2, 3): the first two axes and the last two move as one.
        let (axes, run) = moved_axes(&shape(&[2, 3, 1, 5, 6]), &[3, 4, 2, 0, 1]);
        assert_eq!(run, 1);
        let [rows, columns] = axes[..] else {
            panic!("not two axes");
        };
        assert_eq!((rows.len, rows.to, rows.from), (6, 30, 1));
        assert_eq!((columns.len, columns.to, columns.from), (30, 1, 6));

        // Encoded (4, 3, 5, 6): the last two stay the last, a run of 30.
        let (axes, run) = moved_axes(&shape(&[3, 4, 5, 6]), &[1, 0, 2, 3]);
        assert_eq!((axes.len(), run), (2, 30));
    }

    /// Elements of a variable size, optional ones, and bytes that do not fit
    /// the shape are zarrs's to decode or refuse.
    #[test]
    fn other_chunks_are_left_to_zarrs() {
        let options = CodecOptions::default();
        let (shape, order) = (shape(&[2, 3]), [1, 0]);
        let string = data_type::string();
        let strings = String::into_array_bytes(
            &string,
            ["a", "", "ccc", "dd", "e", "ffff"].map(String::from).into(),
        )
        .expect("valid strings");
        let optional = ArrayBytes::from((0u8..6).collect::<Vec<_>>())
            .with_optional_mask(vec![1, 0, 1, 1, 1, 0]);
        for (written, data_type, fill_value) in [
            (strings, string, FillValue::from("")),
            (
                optional,
                data_type::uint8().to_optional(),
                FillValue::new_optional_null(),
            ),
        ] {
            let codec = codec(&order);
            let encoded = codec
                .encode(written.clone(), &shape, &data_type, &fill_value, &options)
                .expect("valid bytes");
            assert_ne!(encoded, written);
            let decoded = codec
                .decode(encoded, &shape, &data_type, &fill_value, &options)
                .expect("valid bytes");
            assert_eq!(decoded, written);
        }

        let refused = |order: &[usize], len: usize| {
            let (data_type, fill_value) = (data_type::uint8(), FillValue::from(0u8));
            let bytes = || ArrayBytes::from(vec![0u8; len]);
            let ours = codec(order).decode(bytes(), &shape, &data_type, &fill_value, &options);
            let theirs =
                zarrs_codec(order).decode(bytes(), &shape, &data_type, &fill_value, &options);
            let (ours, theirs) = (ours.expect_err("refused"), theirs.expect_err("refused"));
            assert_eq!(ours.to_string(), theirs.to_string());
        };
        refused(&order, 5);
        refused(&order, 7);
        refused(&[1, 0, 2], 6);
    }
}
