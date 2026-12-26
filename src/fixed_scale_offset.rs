//! The `numcodecs.fixedscaleoffset` filter, decoded as numcodecs decodes it
//! (#281, #284, #285, #302).
//!
//! An element is stored as `round((x - offset) * scale)` and decoded as
//! `stored / scale + offset`, converted to the array's dtype. [`register`]
//! puts [`NativeFixedScaleOffset`] in front of zarrs's codec, which it differs
//! from in three ways:
//!
//! - An integer dtype is truncated, as numcodecs, and so zarr-python, does.
//!   zarrs 0.23.15 rounds to the nearest integer, which can read one off.
//! - The fill value is not transformed, as in zarr-python
//!   ([`NativeFixedScaleOffset::encoded_fill_value`]).
//! - Elements are written by index. zarrs 0.23.15 appends them to a `Vec` one
//!   at a time, which the compiler does not vectorize: about twice the time.
//!
//! It also takes the dtypes that zarr-python writes by name ([`type_string`]).
//!
//! Encoding is zarrs's. Re-check on every zarrs bump whether these still hold.

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::{Arc, Once};

use zarrs::array::codec::api::{
    ArrayBytes, ArrayCodecTraits, ArrayToArrayCodecTraits, Codec, CodecError, CodecMetadataOptions,
    CodecOptions, CodecRuntimePluginV3, CodecTraits, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency, register_codec_v3,
};
use zarrs::array::codec::{
    FixedScaleOffsetCodec, FixedScaleOffsetCodecConfigurationNumcodecsF64,
    FixedScaleOffsetDataTypeExt, FixedScaleOffsetElementType as ElementType,
};
use zarrs::array::{ChunkShape, DataType, FillValue};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{ExtensionAliasesV3, ExtensionName, PluginCreateError, ZarrVersion};

/// The name zarr-python writes.
const NAME: &str = "numcodecs.fixedscaleoffset";

/// Make zarrs create this module's codec for [`NAME`]: a codec registered at
/// run time goes before the ones compiled into zarrs. Once per process.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        register_codec_v3(CodecRuntimePluginV3::new(
            FixedScaleOffsetCodec::matches_name_v3,
            create,
        ));
    });
}

/// [`NativeFixedScaleOffset`], or zarrs's codec for a dtype that
/// [`numpy_type`] does not know, which zarrs refuses.
fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
    let written: FixedScaleOffsetCodecConfigurationNumcodecsF64 =
        metadata.to_typed_configuration()?;
    let configuration = FixedScaleOffsetCodecConfigurationNumcodecsF64 {
        dtype: type_string(&written.dtype).to_owned(),
        astype: written
            .astype
            .as_deref()
            .map(type_string)
            .map(str::to_owned),
        ..written
    };
    let (offset, scale) = (configuration.offset, configuration.scale);
    let decoded = numpy_type(&configuration.dtype);
    let zarrs = FixedScaleOffsetCodec::new_with_configuration(&configuration.into())?;
    Ok(Codec::ArrayToArray(match decoded {
        Some(decoded) => Arc::new(NativeFixedScaleOffset {
            zarrs,
            offset,
            scale,
            decoded,
        }),
        None => Arc::new(zarrs),
    }))
}

/// The type string of a dtype as `numpy.dtype` accepts it, which zarrs asks for
/// (#302). zarr-python writes `dtype` and `astype` as they were given, and for
/// a `dtype` left out the name: `float32`.
///
/// A name, or `=`, means the native byte order: the result then has none. `<`
/// and `>` are kept, but for a one-byte type, which has no order. Any other
/// string is returned as it is, for zarrs to refuse if it does not know it.
/// Among those are spellings `NumPy` accepts: `long`, `ulong` and their
/// letters, whose size depends on the platform, and a letter with a byte order
/// (`>h`). `int` and `uint` have 64 bits, as in `NumPy` 2.
fn type_string(dtype: &str) -> &str {
    match dtype {
        "int8" | "byte" | "b" | "<i1" | ">i1" => "i1",
        "int16" | "short" | "h" => "i2",
        "int32" | "intc" | "i" => "i4",
        "int64" | "int" | "int_" | "intp" | "longlong" | "q" | "p" | "n" => "i8",
        "uint8" | "ubyte" | "B" | "<u1" | ">u1" => "u1",
        "uint16" | "ushort" | "H" => "u2",
        "uint32" | "uintc" | "I" => "u4",
        "uint64" | "uint" | "uintp" | "ulonglong" | "Q" | "P" | "N" => "u8",
        "float32" | "single" | "f" => "f4",
        "float64" | "double" | "float" | "d" => "f8",
        // zarrs does not have this filter for these. By type string, as here,
        // only a read of the array fails, not the open of its group.
        "bool" => "b1",
        "float16" => "f2",
        "complex64" => "c8",
        "complex128" => "c16",
        _ => dtype.strip_prefix(['=', '|']).unwrap_or(dtype),
    }
}

/// The element type a `NumPy` type string names, with or without its byte
/// order, which does not matter here: zarrs hands elements over native-endian.
fn numpy_type(dtype: &str) -> Option<ElementType> {
    Some(match dtype.trim_start_matches(['<', '>', '|']) {
        "i1" => ElementType::I8,
        "i2" => ElementType::I16,
        "i4" => ElementType::I32,
        "i8" => ElementType::I64,
        "u1" => ElementType::U8,
        "u2" => ElementType::U16,
        "u4" => ElementType::U32,
        "u8" => ElementType::U64,
        "f4" => ElementType::F32,
        "f8" => ElementType::F64,
        _ => return None,
    })
}

/// zarrs's codec, but for the decoded values and the encoded fill value.
#[derive(Debug)]
struct NativeFixedScaleOffset {
    zarrs: FixedScaleOffsetCodec,
    offset: f64,
    scale: f64,
    /// The type of a decoded element, from the configuration's `dtype`.
    decoded: ElementType,
}

impl NativeFixedScaleOffset {
    /// The type of an encoded element of an array of `data_type`, which must
    /// be the configuration's `dtype`, as zarrs asks.
    fn encoded_type(&self, data_type: &DataType) -> Result<ElementType, CodecError> {
        if element_type(data_type)? != self.decoded {
            return Err(CodecError::UnsupportedDataType(
                data_type.clone(),
                NAME.to_owned(),
            ));
        }
        element_type(&self.zarrs.encoded_data_type(data_type)?)
    }
}

fn element_type(data_type: &DataType) -> Result<ElementType, CodecError> {
    Ok(data_type
        .codec_fixedscaleoffset()?
        .fixedscaleoffset_element_type())
}

impl ExtensionName for NativeFixedScaleOffset {
    fn name(&self, version: ZarrVersion) -> Option<Cow<'static, str>> {
        self.zarrs.name(version)
    }
}

impl CodecTraits for NativeFixedScaleOffset {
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

impl ArrayCodecTraits for NativeFixedScaleOffset {
    fn recommended_concurrency(
        &self,
        shape: &[NonZeroU64],
        data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        self.zarrs.recommended_concurrency(shape, data_type)
    }
}

impl ArrayToArrayCodecTraits for NativeFixedScaleOffset {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self
    }

    fn encoded_data_type(&self, decoded_data_type: &DataType) -> Result<DataType, CodecError> {
        self.zarrs.encoded_data_type(decoded_data_type)
    }

    fn decoded_partial_decode_granularity(
        &self,
        decoded_shape: &[NonZeroU64],
        encoded_granularity: &[NonZeroU64],
    ) -> Result<ChunkShape, CodecError> {
        self.zarrs
            .decoded_partial_decode_granularity(decoded_shape, encoded_granularity)
    }

    /// The fill value itself, converted to the encoded type. zarr-python does
    /// not apply the filter to it, which shows where this filter comes before
    /// a sharding codec: an inner chunk whose encoded elements all equal the
    /// fill value is not stored, and is decoded from it.
    fn encoded_fill_value(
        &self,
        data_type: &DataType,
        fill_value: &FillValue,
    ) -> Result<FillValue, CodecError> {
        let encoded = self.encoded_type(data_type)?;
        fill_value_as(encoded, self.decoded, fill_value.as_ne_bytes()).ok_or_else(|| {
            CodecError::Other(format!(
                "{NAME}: the fill value is not of type {data_type:?}"
            ))
        })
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
        _shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let encoded = self.encoded_type(data_type)?;
        let bytes = bytes.into_fixed()?;
        Ok(decode(bytes, encoded, self.decoded, self.offset, self.scale).into())
    }
}

/// `bytes`, elements of `encoded`, as elements of `decoded`:
/// `x / scale + offset`, converted by [`cast`]. As in `NumPy`, `f32` elements
/// are computed in `f32` and all others in `f64`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "NumPy converts the elements and the parameters so"
)]
fn decode(
    bytes: Cow<'_, [u8]>,
    encoded: ElementType,
    decoded: ElementType,
    offset: f64,
    scale: f64,
) -> Vec<u8> {
    let unscale = move |x: f64| x / scale + offset;
    let (offset32, scale32) = (offset as f32, scale as f32);
    match encoded {
        ElementType::I8 => cast(bytes, decoded, |x| unscale(i8::from_ne_bytes(x).into())),
        ElementType::I16 => cast(bytes, decoded, |x| unscale(i16::from_ne_bytes(x).into())),
        ElementType::I32 => cast(bytes, decoded, |x| unscale(i32::from_ne_bytes(x).into())),
        ElementType::I64 => cast(bytes, decoded, |x| unscale(i64::from_ne_bytes(x) as f64)),
        ElementType::U8 => cast(bytes, decoded, |x| unscale(u8::from_ne_bytes(x).into())),
        ElementType::U16 => cast(bytes, decoded, |x| unscale(u16::from_ne_bytes(x).into())),
        ElementType::U32 => cast(bytes, decoded, |x| unscale(u32::from_ne_bytes(x).into())),
        ElementType::U64 => cast(bytes, decoded, |x| unscale(u64::from_ne_bytes(x) as f64)),
        ElementType::F32 => cast(bytes, decoded, |x| {
            f64::from(f32::from_ne_bytes(x) / scale32 + offset32)
        }),
        ElementType::F64 => cast(bytes, decoded, |x| unscale(f64::from_ne_bytes(x))),
    }
}

/// `value` of each element of `bytes`, converted to `to`: truncated if `to` is
/// an integer type, else rounded to it.
///
/// A value an integer type cannot hold is converted as `NumPy` converts it on
/// `x86_64` (C leaves it undefined): it wraps around in the types narrower than
/// the register it goes through, so that a `uint16` below `offset`, stored in
/// an unsigned type, reads as it was written. The exception is a `uint32`:
/// this takes the low 32 bits, as `NumPy` does for a lone element and the
/// last few of an array, where its vector loop gives 0 for a value past the
/// range.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the low bits are the value that wrapped around"
)]
fn cast<const N: usize>(
    bytes: Cow<'_, [u8]>,
    to: ElementType,
    value: impl Fn([u8; N]) -> f64,
) -> Vec<u8> {
    match to {
        ElementType::I8 | ElementType::U8 => {
            convert(bytes, |x| (to_i32(value(x)) as u8).to_ne_bytes())
        }
        ElementType::I16 | ElementType::U16 => {
            convert(bytes, |x| (to_i32(value(x)) as u16).to_ne_bytes())
        }
        ElementType::I32 => convert(bytes, |x| to_i32(value(x)).to_ne_bytes()),
        ElementType::U32 => convert(bytes, |x| (to_i64(value(x)) as u32).to_ne_bytes()),
        ElementType::I64 => convert(bytes, |x| to_i64(value(x)).to_ne_bytes()),
        ElementType::U64 => convert(bytes, |x| to_u64(value(x)).to_ne_bytes()),
        ElementType::F32 => convert(bytes, |x| (value(x) as f32).to_ne_bytes()),
        ElementType::F64 => convert(bytes, |x| value(x).to_ne_bytes()),
    }
}

/// `element` of each `N` bytes of `bytes`: in place if it is as large, so that
/// a chunk is held once (the default of the filter is to keep the dtype).
fn convert<const N: usize, const M: usize>(
    bytes: Cow<'_, [u8]>,
    element: impl Fn([u8; N]) -> [u8; M],
) -> Vec<u8> {
    match bytes {
        Cow::Owned(mut bytes) if N == M => {
            for x in bytes.as_chunks_mut::<N>().0 {
                let decoded = element(*x);
                x.copy_from_slice(&decoded);
            }
            bytes
        }
        bytes => {
            let (elements, _) = bytes.as_chunks::<N>();
            let out: Vec<[u8; M]> = elements.iter().map(|x| element(*x)).collect();
            out.into_flattened()
        }
    }
}

/// 2^63.
const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;

/// `value` truncated, or the lowest `i32` for a value outside its range.
#[expect(clippy::cast_possible_truncation, reason = "checked")]
fn to_i32(value: f64) -> i32 {
    if value > -2_147_483_649.0 && value < 2_147_483_648.0 {
        value as i32
    } else {
        i32::MIN
    }
}

/// `value` truncated, or the lowest `i64` for a value outside its range, which
/// `as` gives by itself for one below it.
#[expect(clippy::cast_possible_truncation, reason = "checked")]
fn to_i64(value: f64) -> i64 {
    if value < TWO_POW_63 {
        value as i64
    } else {
        i64::MIN
    }
}

/// `value` truncated: a negative one wraps around, and one past the range of
/// a `u64` is 0.
#[expect(clippy::cast_sign_loss, reason = "a negative value wraps around")]
fn to_u64(value: f64) -> u64 {
    if value >= TWO_POW_63 {
        to_i64(value - TWO_POW_63) as u64 ^ (1 << 63)
    } else {
        to_i64(value) as u64
    }
}

/// The fill value of type `from` in `bytes` as one of type `to`, converted as
/// `NumPy` does, or `None` if `bytes` are not a `from`.
///
/// A float fill value that `to` cannot hold is converted as an element is,
/// which gives what zarr-python reads for an unsigned type (300 is 44 as
/// `uint8`) and a float one (1e300 is infinity as `float32`). For a signed
/// type (NaN, or 300 for `int8`) zarr-python fails to read an inner chunk that
/// was left out. This does not fail: zarrs asks for the fill value even if no
/// inner chunk is left out.
///
/// With a chain of these filters zarrs converts the fill value once for each,
/// where zarr-python converts it once, to the last stored type (#301).
fn fill_value_as(to: ElementType, from: ElementType, bytes: &[u8]) -> Option<FillValue> {
    let value: f64 = match from {
        ElementType::F32 => f32::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::F64 => f64::from_ne_bytes(bytes.try_into().ok()?),
        _ => return Some(integer_as(to, read_integer(from, bytes)?)),
    };
    let value = value.to_ne_bytes();
    Some(FillValue::new(cast(
        Cow::Borrowed(&value),
        to,
        f64::from_ne_bytes,
    )))
}

/// The integer of type `from` in `bytes`, or `None` if they are not one.
fn read_integer(from: ElementType, bytes: &[u8]) -> Option<i128> {
    Some(match from {
        ElementType::I8 => i8::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::I16 => i16::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::I32 => i32::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::I64 => i64::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::U8 => u8::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::U16 => u16::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::U32 => u32::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::U64 => u64::from_ne_bytes(bytes.try_into().ok()?).into(),
        ElementType::F32 | ElementType::F64 => return None,
    })
}

/// `value` as a fill value of type `to`, wrapped around as `NumPy` does.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "NumPy converts between types so"
)]
fn integer_as(to: ElementType, value: i128) -> FillValue {
    match to {
        ElementType::I8 | ElementType::U8 => (value as u8).into(),
        ElementType::I16 | ElementType::U16 => (value as u16).into(),
        ElementType::I32 | ElementType::U32 => (value as u32).into(),
        ElementType::I64 | ElementType::U64 => (value as u64).into(),
        ElementType::F32 => (value as f32).into(),
        ElementType::F64 => (value as f64).into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The codec zarrs creates for a filter from `dtype` to `<i2`.
    fn codec(dtype: &str) -> Arc<dyn ArrayToArrayCodecTraits> {
        codec_of(dtype, "<i2").expect("a supported codec")
    }

    fn codec_of(
        dtype: &str,
        astype: &str,
    ) -> Result<Arc<dyn ArrayToArrayCodecTraits>, PluginCreateError> {
        let metadata = format!(
            r#"{{"name": "{NAME}", "configuration":
                {{"offset": 0, "scale": 0.4, "dtype": "{dtype}", "astype": "{astype}"}}}}"#
        );
        let metadata: MetadataV3 = serde_json::from_str(&metadata).expect("valid metadata");
        match Codec::from_metadata(&metadata)? {
            Codec::ArrayToArray(codec) => Ok(codec),
            other => panic!("not an array to array codec: {other:?}"),
        }
    }

    /// Every dtype zarrs has this filter for.
    #[test]
    fn every_dtype_leaves_zarrs_codec() {
        register();
        for dtype in [
            "|i1", "<i2", ">i4", "i8", "|u1", "<u2", "<u4", "<u8", "i1", "u1", "<f4", ">f8", "f8",
        ] {
            let codec = codec(dtype);
            assert!(codec.as_any().is::<NativeFixedScaleOffset>(), "{dtype}");
        }
    }

    #[test]
    fn a_dtype_becomes_its_type_string() {
        for (expected, spellings) in [
            ("i1", "int8 byte b i1 =i1 |i1 <i1 >i1"),
            ("i2", "int16 short h i2 =i2 |i2"),
            ("i4", "int32 intc i i4 =i4 |i4"),
            ("i8", "int64 int int_ intp longlong q p n i8 =i8 |i8"),
            ("u1", "uint8 ubyte B u1 =u1 |u1 <u1 >u1"),
            ("u2", "uint16 ushort H u2 =u2 |u2"),
            ("u4", "uint32 uintc I u4 =u4 |u4"),
            ("u8", "uint64 uint uintp ulonglong Q P N u8 =u8 |u8"),
            ("f4", "float32 single f f4 =f4 |f4"),
            ("f8", "float64 double float d f8 =f8 |f8"),
        ] {
            for spelling in spellings.split(' ') {
                assert_eq!(type_string(spelling), expected, "{spelling}");
            }
            assert!(numpy_type(expected).is_some(), "{expected}");
        }
        // With a byte order that says something, or unknown: as it is.
        for kept in [
            "<i2", ">i2", "<u8", ">u8", "<f4", ">f4", ">f8", "long", "L", ">h", "<int16", "Int16",
            "",
        ] {
            assert_eq!(type_string(kept), kept);
        }
    }

    /// Both types of the filter, as zarr-python writes them.
    #[test]
    fn names_are_read_as_type_strings() {
        register();
        let codec = codec_of("float32", "int16").expect("a supported codec");
        let float32 = zarrs::array::data_type::float32();
        let encoded = codec.encoded_data_type(&float32).expect("supported");
        assert_eq!(encoded, zarrs::array::data_type::int16());
        assert!(codec_of("float32", "long").is_err());
        assert!(codec_of("Float32", "int16").is_err());
    }

    /// `stored` decoded with `offset` 0 and `scale` 1, which keep its value.
    fn cast_only(stored: Vec<u8>, encoded: ElementType, decoded: ElementType) -> Vec<u8> {
        decode(stored.into(), encoded, decoded, 0.0, 1.0)
    }

    fn f32_bits(bytes: &[u8]) -> Vec<u32> {
        let (elements, []) = bytes.as_chunks() else {
            panic!("{} bytes are not whole elements", bytes.len());
        };
        elements.iter().map(|x| u32::from_ne_bytes(*x)).collect()
    }

    #[test]
    fn floats_keep_infinities_and_nans_and_lose_the_sign_of_zero() {
        let stored = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -0.0, 1e300, 0.1];
        let bytes = stored.iter().flat_map(|x| x.to_ne_bytes()).collect();
        let expected = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.0, // -0.0 + 0.0
            f32::INFINITY,
            0.1,
        ]
        .map(f32::to_bits);
        let out = cast_only(bytes, ElementType::F64, ElementType::F32);
        assert_eq!(f32_bits(&out), expected);
    }

    /// An integer goes to `f32` through `f64`, as in `NumPy`: 2^60 + 2^36 + 1
    /// is rounded to 2^60, where a direct conversion gives 2^60 + 2^37.
    #[test]
    fn large_integers_are_computed_in_f64_first() {
        let stored = [i64::MAX, i64::MIN, (1 << 60) + (1 << 36) + 1];
        let bytes = stored.iter().flat_map(|x| x.to_ne_bytes()).collect();
        let out = cast_only(bytes, ElementType::I64, ElementType::F32);
        let expected = [63, 63, 60].map(|n| 2f32.powi(n));
        let expected = [expected[0], -expected[1], expected[2]].map(f32::to_bits);
        assert_eq!(f32_bits(&out), expected);
    }

    /// 0.1 and 0.3 differ in the two types, and so does the sum.
    #[test]
    fn only_f32_elements_are_computed_in_f32() {
        let decode_one = |x: Vec<u8>, encoded| {
            let out = decode(x.into(), encoded, ElementType::F64, 0.1, 0.3);
            f64::from_ne_bytes(out.try_into().expect("one element")).to_bits()
        };
        assert_eq!(
            decode_one(7f32.to_ne_bytes().to_vec(), ElementType::F32),
            f64::from(7f32 / 0.3f32 + 0.1f32).to_bits()
        );
        assert_eq!(
            decode_one(7i16.to_ne_bytes().to_vec(), ElementType::I16),
            (7f64 / 0.3 + 0.1).to_bits()
        );
    }

    /// The fill value of a float array: not transformed, only converted.
    #[test]
    fn a_float_fill_value_is_converted_to_the_stored_type() {
        use ElementType::{F32, F64, I8, I16, I64, U8, U32};
        let from_f64 = |to, x: f64| fill_value_as(to, F64, &x.to_ne_bytes());
        assert_eq!(from_f64(I16, 2.9), Some(FillValue::from(2i16)));
        assert_eq!(from_f64(I16, -2.9), Some(FillValue::from(-2i16)));
        assert_eq!(from_f64(F64, -0.0), Some(FillValue::from(-0.0f64)));
        assert_eq!(from_f64(F32, 0.1), Some(FillValue::from(0.1f32)));
        assert_eq!(from_f64(F32, f64::NAN), Some(FillValue::from(f32::NAN)));
        assert_eq!(
            fill_value_as(F64, F32, &0.1f32.to_ne_bytes()),
            Some(FillValue::from(f64::from(0.1f32)))
        );
        // Out of range, as an element is converted. zarr-python gives the same
        // for the unsigned types, and fails for the signed ones.
        assert_eq!(from_f64(I8, 300.0), Some(FillValue::from(44i8)));
        assert_eq!(from_f64(U8, -1.0), Some(FillValue::from(255u8)));
        assert_eq!(from_f64(U32, -1.0), Some(FillValue::from(u32::MAX)));
        assert_eq!(from_f64(I64, f64::NAN), Some(FillValue::from(i64::MIN)));
        // Bytes of another size than the dtype's.
        assert_eq!(fill_value_as(F64, F64, &[0; 4]), None);
        assert_eq!(fill_value_as(F64, F32, &[0; 8]), None);
    }

    /// An owned buffer is reused where the element sizes allow it, with the
    /// values of a decode into a new one.
    #[test]
    fn elements_of_the_same_size_are_decoded_in_place() {
        use ElementType::{F32, F64, I16, I32, I64, U16, U32};
        let stored: Vec<u8> = (1u8..=24).collect();
        for (encoded, decoded, in_place) in [
            (I32, I32, true),
            (F32, U32, true),
            (U16, I16, true),
            (F32, F32, true),
            (I64, F64, true),
            (I16, I32, false),
            (I16, F32, false),
            (I32, I16, false),
        ] {
            let owned = stored.clone();
            let buffer = owned.as_ptr();
            let new = decode(Cow::Borrowed(&stored), encoded, decoded, 0.5, 0.3);
            let out = decode(Cow::Owned(owned), encoded, decoded, 0.5, 0.3);
            assert_eq!(out, new, "{encoded:?} to {decoded:?}");
            assert_eq!(
                out.as_ptr() == buffer,
                in_place,
                "{encoded:?} to {decoded:?}"
            );
        }
    }

    /// The array's dtype has to be the filter's, whatever their sizes.
    #[test]
    fn another_dtype_than_the_configurations_is_refused() {
        register();
        let codec = codec("<i4");
        let int32 = zarrs::array::data_type::int32();
        let uint32 = zarrs::array::data_type::uint32();
        let zero = FillValue::from(0u32);
        assert!(codec.encoded_fill_value(&int32, &zero).is_ok());
        assert!(codec.encoded_fill_value(&uint32, &zero).is_err());
        let shape = [NonZeroU64::MIN];
        let decode = |data_type| {
            let bytes = ArrayBytes::from(1i16.to_ne_bytes().to_vec());
            codec.decode(bytes, &shape, data_type, &zero, &CodecOptions::default())
        };
        assert!(decode(&int32).is_ok());
        assert!(decode(&uint32).is_err());
    }
}
