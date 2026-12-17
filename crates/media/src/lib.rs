//! Decoding of media files into normalized luma planes for `trures-core`.
//!
//! Luma rules (important for detection accuracy):
//! - JPEG: decode the Y channel directly (zune-jpeg, output colorspace Luma). Going through
//!   RGB would mix upsampled (half-resolution) chroma back into luma when weights differ
//!   from the encoder's, creating false peaks at W/2, H/2.
//! - Other color images: BT.601 luma `0.299 R + 0.587 G + 0.114 B` on the decoded
//!   (non-linear) values, matching how JPEG/WebP/most video store Y'. For color images never
//!   use the `image` crate's own `to_luma*`: it applies Rec.709 weights, which differ from the
//!   BT.601 weights encoders used to produce Y', so it would leak chroma differently.
//! - Grayscale images: the gray channel as-is (no weighting is involved, so `to_luma32f` is fine).
//! - Values are normalized to [0, 1] by the format's maximum code value; bit depth is kept
//!   (16-bit PNG stays 16-bit precision in f32). Alpha is ignored.
//! - Format is detected from file content, not extension.

pub mod ffmpeg;
pub use trures_core::jpeg_tables;
mod jxl;
pub mod letterbox;
mod rgb;

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use image::{
    ColorType, DynamicImage, ExtendedColorType, ImageDecoder, ImageError, ImageFormat, ImageReader,
};
use serde::Serialize;
use trures_core::{Plane, PlaneError};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LumaSource {
    /// Y channel decoded directly from a JPEG.
    JpegY,
    /// Computed from RGB with BT.601 weights.
    Bt601FromRgb,
    /// Source was grayscale.
    Gray,
    /// Y' plane of a video frame (or an ffmpeg-decoded still), at its native depth.
    /// Sources without a Y' plane (RGB, palette) are converted to luma by ffmpeg.
    VideoY,
}

/// Stable snake_case name, identical to the serialized form.
impl fmt::Display for LumaSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::JpegY => f.write_str("jpeg_y"),
            Self::Bt601FromRgb => f.write_str("bt601_from_rgb"),
            Self::Gray => f.write_str("gray"),
            Self::VideoY => f.write_str("video_y"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FrameMeta {
    pub width: usize,
    pub height: usize,
    /// Detected container/codec, lowercase, e.g. "jpeg", "png".
    pub format: String,
    /// Bits per sample of the source luma (8, 16, 32 for float formats).
    pub bit_depth: u8,
    pub luma_source: LumaSource,
    /// True when the input was compressed with an 8x8 block transform codec (JPEG, MJPEG),
    /// whose block grid leaves false peaks in the analysis.
    pub block_codec: bool,
    /// Human-readable remarks for the UI (e.g. "alpha channel ignored").
    pub notes: Vec<String>,
}

pub use rgb::{RgbFrame, decode_rgb_frame};

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub luma: Plane,
    pub meta: FrameMeta,
}

#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unsupported format: {0}")]
    Unsupported(String),
    #[error("decode error: {0}")]
    Decode(String),
    #[error(transparent)]
    Plane(#[from] PlaneError),
    #[error(transparent)]
    Ffmpeg(#[from] ffmpeg::FfmpegError),
}

const JPEG_MAGIC: [u8; 3] = [0xFF, 0xD8, 0xFF];
const BT601_RED: f32 = 0.299;
const BT601_GREEN: f32 = 0.587;
const BT601_BLUE: f32 = 0.114;
const U8_MAX: f32 = 255.0;
const RGB_CHANNELS: usize = 3;
const NOTE_ALPHA_IGNORED: &str = "alpha channel ignored";
const UNRECOGNIZED_FORMAT: &str = "unrecognized image format";
const NOTE_FLOAT_UNCLIPPED: &str = "float input; values not clipped";

/// Loads a still image from disk.
pub fn load_image(path: impl AsRef<Path>) -> Result<Frame, MediaError> {
    let path = path.as_ref();
    require_builtin_decoder(path)?;
    let bytes = std::fs::read(path)?;
    load_image_bytes(&bytes)
}

/// Sniffs the file header so a format without a built-in decoder (a multi-gigabyte video, say)
/// is rejected as unsupported without being read into memory. Content decides, not the extension.
fn require_builtin_decoder(path: &Path) -> Result<(), MediaError> {
    if has_jxl_signature(path)? {
        return Ok(());
    }
    let reader = ImageReader::new(BufReader::new(File::open(path)?)).with_guessed_format()?;
    match reader.format() {
        Some(format) if format.reading_enabled() => Ok(()),
        Some(format) => Err(MediaError::Unsupported(format!(
            "no built-in decoder for {}",
            format_name(format)
        ))),
        None => Err(MediaError::Unsupported(UNRECOGNIZED_FORMAT.to_owned())),
    }
}

fn has_jxl_signature(path: &Path) -> Result<bool, MediaError> {
    let mut signature = Vec::with_capacity(jxl::SIGNATURE_LEN);
    File::open(path)?
        .take(jxl::SIGNATURE_LEN as u64)
        .read_to_end(&mut signature)?;
    Ok(jxl::is_jxl(&signature))
}

/// Reads `(width, height)` from the image header without decoding pixels.
pub fn probe_dimensions(path: impl AsRef<Path>) -> Result<(u32, u32), MediaError> {
    let path = path.as_ref();
    if has_jxl_signature(path)? {
        return jxl::probe_jxl_dimensions(File::open(path)?);
    }
    ImageReader::open(path)?
        .with_guessed_format()?
        .into_dimensions()
        .map_err(|e| MediaError::Decode(e.to_string()))
}

/// Decodes a still image from memory.
pub fn load_image_bytes(bytes: &[u8]) -> Result<Frame, MediaError> {
    if jxl::is_jxl(bytes) {
        return jxl::load_jxl_bytes(bytes);
    }
    if !bytes.starts_with(&JPEG_MAGIC) {
        return load_generic(bytes, Vec::new());
    }
    match load_jpeg_luma(bytes) {
        Ok(frame) => Ok(frame),
        Err(reason) => load_generic(
            bytes,
            vec![format!(
                "direct JPEG luma decode failed ({reason}); used generic decoder"
            )],
        ),
    }
}

fn load_jpeg_luma(bytes: &[u8]) -> Result<Frame, String> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::Luma);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let pixels = decoder.decode().map_err(|e| e.to_string())?;
    let info = decoder.info().ok_or("missing JPEG header info")?;
    let (width, height) = (usize::from(info.width), usize::from(info.height));
    let data = pixels.iter().map(|&v| f32::from(v) / U8_MAX).collect();
    let luma = Plane::new(width, height, data).map_err(|e| e.to_string())?;
    Ok(Frame {
        luma,
        meta: FrameMeta {
            width,
            height,
            format: "jpeg".to_owned(),
            bit_depth: 8,
            luma_source: LumaSource::JpegY,
            block_codec: true,
            notes: Vec::new(),
        },
    })
}

fn load_generic(bytes: &[u8], mut notes: Vec<String>) -> Result<Frame, MediaError> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(MediaError::Io)?;
    let format = reader
        .format()
        .ok_or_else(|| MediaError::Unsupported(UNRECOGNIZED_FORMAT.to_owned()))?;
    let decoder = reader.into_decoder().map_err(decode_error)?;
    // The decoded buffer may gain an alpha channel the file never had (e.g. EXR), so ask the file.
    let file_has_alpha = has_alpha(decoder.original_color_type());
    let image = DynamicImage::from_decoder(decoder).map_err(decode_error)?;
    let color = image.color();

    if file_has_alpha {
        notes.push(NOTE_ALPHA_IGNORED.to_owned());
    }
    if is_float(color) {
        notes.push(NOTE_FLOAT_UNCLIPPED.to_owned());
    }
    let (data, luma_source) = if color.has_color() {
        (
            bt601_luma(image.to_rgb32f().as_raw()),
            LumaSource::Bt601FromRgb,
        )
    } else {
        (image.to_luma32f().into_raw(), LumaSource::Gray)
    };
    let (width, height) = (image.width() as usize, image.height() as usize);
    Ok(Frame {
        luma: Plane::new(width, height, data)?,
        meta: FrameMeta {
            width,
            height,
            format: format_name(format),
            bit_depth: bits_per_channel(color),
            luma_source,
            block_codec: format == ImageFormat::Jpeg,
            notes,
        },
    })
}

/// A format the enabled codecs cannot read is "unsupported" (another backend may handle it),
/// as opposed to a file that is corrupt.
fn decode_error(error: ImageError) -> MediaError {
    match error {
        ImageError::Unsupported(reason) => MediaError::Unsupported(reason.to_string()),
        other => MediaError::Decode(other.to_string()),
    }
}

/// Same weights for every colour decoder, on the encoded (non-linear) values.
fn bt601_luma(interleaved_rgb: &[f32]) -> Vec<f32> {
    interleaved_rgb
        .as_chunks::<RGB_CHANNELS>()
        .0
        .iter()
        .map(|[r, g, b]| BT601_RED * r + BT601_GREEN * g + BT601_BLUE * b)
        .collect()
}

fn has_alpha(color: ExtendedColorType) -> bool {
    use ExtendedColorType::*;
    matches!(
        color,
        A8 | La1
            | Rgba1
            | La2
            | Rgba2
            | La4
            | Rgba4
            | La8
            | Rgba8
            | La16
            | Rgba16
            | Bgra8
            | Rgba32F
    )
}

fn is_float(color: ColorType) -> bool {
    matches!(color, ColorType::Rgb32F | ColorType::Rgba32F)
}

fn bits_per_channel(color: ColorType) -> u8 {
    (color.bits_per_pixel() / u16::from(color.channel_count())) as u8
}

fn format_name(format: ImageFormat) -> String {
    match format {
        ImageFormat::OpenExr => "exr".to_owned(),
        other => format!("{other:?}").to_lowercase(),
    }
}

#[cfg(test)]
mod tests {
    use image::codecs::jpeg::JpegEncoder;
    use image::{ExtendedColorType, GrayImage, ImageBuffer, Luma, Rgb, RgbImage, Rgba, RgbaImage};

    use super::*;

    const JPEG_QUALITY: u8 = 95;
    const LUMA_TOLERANCE: f32 = 0.03;

    fn encode(image: &DynamicImage, format: ImageFormat) -> Vec<u8> {
        let mut out = Cursor::new(Vec::new());
        image.write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    fn encode_jpeg(raw: &[u8], width: u32, height: u32, color: ExtendedColorType) -> Vec<u8> {
        let mut out = Vec::new();
        JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY)
            .encode(raw, width, height, color)
            .unwrap();
        out
    }

    fn bt601(rgb: [u8; 3]) -> f32 {
        let [r, g, b] = rgb.map(|v| f32::from(v) / U8_MAX);
        BT601_RED * r + BT601_GREEN * g + BT601_BLUE * b
    }

    #[test]
    fn probe_dimensions_reads_header_size() {
        let image = DynamicImage::ImageLuma8(GrayImage::new(7, 5));
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("probe.png");
        std::fs::write(&path, encode(&image, ImageFormat::Png)).unwrap();
        assert_eq!(probe_dimensions(&path).unwrap(), (7, 5));
    }

    #[test]
    fn probe_dimensions_reports_missing_file() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing.png");
        assert!(matches!(probe_dimensions(&missing), Err(MediaError::Io(_))));
    }

    #[test]
    fn gray_16_bit_png_keeps_precision() {
        let value = 40_000u16;
        let image: ImageBuffer<Luma<u16>, Vec<u16>> = ImageBuffer::from_pixel(4, 3, Luma([value]));
        let frame =
            load_image_bytes(&encode(&DynamicImage::ImageLuma16(image), ImageFormat::Png)).unwrap();
        assert_eq!(frame.meta.luma_source, LumaSource::Gray);
        assert_eq!(frame.meta.bit_depth, 16);
        assert_eq!(frame.meta.format, "png");
        let expected = f32::from(value) / f32::from(u16::MAX);
        assert!(
            frame
                .luma
                .data()
                .iter()
                .all(|&v| (v - expected).abs() < 1e-6)
        );
        assert!((expected - f32::from(value / 256) / U8_MAX).abs() > 1e-4);
    }

    #[test]
    fn rgb_png_uses_bt601_weights() {
        let color = [200, 100, 50];
        let image = RgbImage::from_pixel(5, 2, Rgb(color));
        let frame =
            load_image_bytes(&encode(&DynamicImage::ImageRgb8(image), ImageFormat::Png)).unwrap();
        assert_eq!(frame.meta.luma_source, LumaSource::Bt601FromRgb);
        assert_eq!((frame.meta.width, frame.meta.height), (5, 2));
        assert!(frame.meta.notes.is_empty());
        let expected = bt601(color);
        assert!(
            frame
                .luma
                .data()
                .iter()
                .all(|&v| (v - expected).abs() < 1e-5)
        );
    }

    #[test]
    fn rgba_png_notes_ignored_alpha() {
        let image = RgbaImage::from_pixel(2, 2, Rgba([10, 20, 30, 40]));
        let frame =
            load_image_bytes(&encode(&DynamicImage::ImageRgba8(image), ImageFormat::Png)).unwrap();
        assert_eq!(frame.meta.notes, [NOTE_ALPHA_IGNORED]);
        assert!((frame.luma.get(0, 0) - bt601([10, 20, 30])).abs() < 1e-5);
    }

    #[test]
    fn color_jpeg_decodes_luma_directly() {
        let (width, height) = (32u32, 24u32);
        let image = RgbImage::from_fn(width, height, |x, y| {
            Rgb([(x * 8) as u8, (y * 10) as u8, ((x + y) * 4) as u8])
        });
        let jpeg = encode_jpeg(image.as_raw(), width, height, ExtendedColorType::Rgb8);
        let frame = load_image_bytes(&jpeg).unwrap();
        assert_eq!(frame.meta.luma_source, LumaSource::JpegY);
        assert_eq!(frame.meta.format, "jpeg");
        assert_eq!((frame.luma.width(), frame.luma.height()), (32, 24));
        for (x, y, pixel) in image.enumerate_pixels() {
            let expected = bt601(pixel.0);
            let actual = frame.luma.get(x as usize, y as usize);
            assert!((actual - expected).abs() < LUMA_TOLERANCE, "({x},{y})");
        }
    }

    #[test]
    fn only_jpeg_input_is_flagged_as_block_codec() {
        let image = DynamicImage::ImageLuma8(GrayImage::new(8, 8));
        let png = load_image_bytes(&encode(&image, ImageFormat::Png)).unwrap();
        assert!(!png.meta.block_codec);
        let jpeg = load_image_bytes(&encode(&image, ImageFormat::Jpeg)).unwrap();
        assert!(jpeg.meta.block_codec);
        assert!(load_image_bytes(CMYK_JPEG).unwrap().meta.block_codec);
    }

    #[test]
    fn gray_jpeg_decodes() {
        let image = GrayImage::from_fn(16, 16, |x, _| Luma([(x * 16) as u8]));
        let jpeg = encode_jpeg(image.as_raw(), 16, 16, ExtendedColorType::L8);
        let frame = load_image_bytes(&jpeg).unwrap();
        assert_eq!(frame.meta.luma_source, LumaSource::JpegY);
        assert!(frame.meta.block_codec);
        assert!(frame.meta.notes.is_empty());
        assert!((frame.luma.get(8, 4) - 128.0 / U8_MAX).abs() < LUMA_TOLERANCE);
    }

    /// 16x16 Adobe CMYK JPEG that zune's direct luma path rejects. Generated with
    /// `python3 -I` and Pillow: an `Image.new("CMYK", (16, 16))` filled with
    /// `(x * 16, y * 16, 128, 0)`, saved as JPEG at quality 90 (the `image` crate can't encode
    /// CMYK).
    const CMYK_JPEG: &[u8] = include_bytes!("../tests/fixtures/cmyk.jpg");

    #[test]
    fn cmyk_jpeg_falls_back_to_generic_decoder_with_note() {
        let frame = load_image_bytes(CMYK_JPEG).unwrap();
        assert_eq!(frame.meta.luma_source, LumaSource::Bt601FromRgb);
        assert_eq!((frame.meta.width, frame.meta.height), (16, 16));
        assert_eq!(frame.meta.notes.len(), 1);
        assert!(frame.meta.notes[0].contains("generic decoder"));
    }

    #[test]
    fn float_image_keeps_out_of_range_values() {
        let pixels = vec![
            -2.0f32, 0.0, 0.0, 3.0, 3.0, 3.0, 0.1, 0.2, 0.3, 0.5, 0.5, 0.5,
        ];
        let image = image::Rgb32FImage::from_raw(2, 2, pixels).unwrap();
        let frame = load_image_bytes(&encode(
            &DynamicImage::ImageRgb32F(image),
            ImageFormat::OpenExr,
        ))
        .unwrap();
        assert_eq!(frame.meta.format, "exr");
        assert_eq!(frame.meta.bit_depth, 32);
        assert_eq!(frame.meta.notes, [NOTE_FLOAT_UNCLIPPED]);
        let data = frame.luma.data();
        assert!(data.iter().any(|&v| v < 0.0), "{data:?}");
        assert!(data.iter().any(|&v| v > 1.0), "{data:?}");
    }

    #[test]
    fn luma_source_labels_match_serialized_names() {
        for source in [
            LumaSource::JpegY,
            LumaSource::Bt601FromRgb,
            LumaSource::Gray,
        ] {
            let serialized = serde_json::to_string(&source).unwrap();
            assert_eq!(serialized, format!("\"{}\"", source));
        }
    }

    #[test]
    fn garbage_bytes_are_unsupported() {
        let result = load_image_bytes(b"definitely not an image");
        assert!(matches!(result, Err(MediaError::Unsupported(_))));
    }

    fn write_temp(name: &str, bytes: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        (directory, path)
    }

    #[test]
    fn file_without_a_known_image_header_is_unsupported_whatever_its_extension() {
        let (_directory, path) = write_temp(
            "not_an_image.png",
            b"\x00\x00\x00\x18ftypmp42 pretend video",
        );
        let result = load_image(&path);
        assert!(matches!(result, Err(MediaError::Unsupported(_))));
    }

    #[test]
    fn corrupt_but_recognized_image_reports_a_decode_error() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(16, 16, Rgb([9, 99, 199])));
        let png = encode(&image, ImageFormat::Png);
        let (_directory, path) = write_temp("truncated.png", &png[..png.len() / 2]);
        let result = load_image(&path);
        assert!(matches!(result, Err(MediaError::Decode(_))), "{result:?}");
    }

    #[test]
    fn missing_file_is_io_error() {
        let result = load_image("/nonexistent/trures-test.png");
        assert!(matches!(result, Err(MediaError::Io(_))));
    }
}
