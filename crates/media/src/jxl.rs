//! JPEG XL decoding with synthetic photon noise disabled.
//!
//! Photon noise is added by the decoder after upsampling, at full resolution, so it hides the
//! resampling signature of an upscaled image. The vendored decoder can skip it; everything else
//! (XYB to the file's own color encoding) is the normal decode, so HDR files keep their encoded
//! PQ/HLG values instead of being tone-mapped.

use std::io::Read;

use jxl_oxide::color::{ColourEncoding, TransferFunction};
use jxl_oxide::{AllocTracker, HdrType, InitializeResult, JxlImage, JxlThreadPool, PixelFormat};
use trures_core::Plane;

use crate::ffmpeg::extract::MAX_FRAME_PIXELS;
use crate::{
    Frame, FrameMeta, LumaSource, MediaError, NOTE_ALPHA_IGNORED, RGB_CHANNELS, RgbFrame, U8_MAX,
    bt601_luma,
};

const CODESTREAM_SIGNATURE: [u8; 2] = [0xFF, 0x0A];
const CONTAINER_SIGNATURE: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];
/// Bytes needed to tell both signatures apart.
pub(crate) const SIGNATURE_LEN: usize = CONTAINER_SIGNATURE.len();
/// Orientation tag value of an image that needs no rotation or flip.
const IDENTITY_ORIENTATION: u32 = 1;
const HEADER_READ_CHUNK: usize = 4096;
const FORMAT_NAME: &str = "jxl";
const NOTE_NOISE_DISABLED: &str = "photon noise present and disabled";
const NOTE_PQ: &str = "HDR transfer PQ: analyzed the encoded values, not tone-mapped";
const NOTE_HLG: &str = "HDR transfer HLG: analyzed the encoded values, not tone-mapped";
const NOTE_ANIMATION: &str = "animation: first frame analyzed";
const NOTE_LINEAR: &str = "linear-light transfer: values are not gamma-encoded";
/// Ceiling for decoder working memory, which holds several full-size float buffers at once.
#[cfg(target_pointer_width = "64")]
const DECODER_BYTE_LIMIT: usize = 8 << 30;
#[cfg(not(target_pointer_width = "64"))]
const DECODER_BYTE_LIMIT: usize = 1 << 30;
const NOTE_ORIENTED: &str = "orientation tag applied";

/// True when `bytes` starts with a JPEG XL codestream or ISO-BMFF container signature.
pub(crate) fn is_jxl(bytes: &[u8]) -> bool {
    bytes.starts_with(&CODESTREAM_SIGNATURE) || bytes.starts_with(&CONTAINER_SIGNATURE)
}

/// What a decode may consume. A header can claim any size, so both are checked before the
/// pixels are allocated.
#[derive(Debug, Clone, Copy)]
struct Limits {
    max_pixels: usize,
    max_decoder_bytes: usize,
}

const DEFAULT_LIMITS: Limits = Limits {
    max_pixels: MAX_FRAME_PIXELS,
    max_decoder_bytes: DECODER_BYTE_LIMIT,
};

/// Decodes a JPEG XL image to a luma plane without adding photon noise.
pub(crate) fn load_jxl_bytes(bytes: &[u8]) -> Result<Frame, MediaError> {
    decode(bytes, DEFAULT_LIMITS)
}

/// Everything a decode yields before the samples are turned into luma or colour.
struct Decoded {
    image: JxlImage,
    pixel_format: PixelFormat,
    orientation: u32,
    width: usize,
    height: usize,
    channels: usize,
    /// Interleaved, alpha dropped, on the 0..1 scale of the file's own encoding.
    samples: Vec<f32>,
}

fn decode_samples(bytes: &[u8], limits: Limits) -> Result<Decoded, MediaError> {
    let (header_width, header_height) = probe_jxl_dimensions(bytes)?;
    let within_cap = (header_width as usize)
        .checked_mul(header_height as usize)
        .is_some_and(|pixels| pixels <= limits.max_pixels);
    if !within_cap {
        return Err(MediaError::Unsupported(format!(
            "JPEG XL image of {header_width}x{header_height} exceeds the supported maximum of {} pixels",
            limits.max_pixels
        )));
    }
    let image = JxlImage::builder()
        .render_noise(false)
        .alloc_tracker(AllocTracker::with_limit(limits.max_decoder_bytes))
        .read(bytes)
        .map_err(decode_error)?;
    let pixel_format = image.pixel_format();
    if matches!(pixel_format, PixelFormat::Cmyk | PixelFormat::Cmyka) {
        return Err(MediaError::Unsupported("CMYK JPEG XL".to_owned()));
    }
    let render = image.render_frame(0).map_err(decode_error)?;
    let orientation = render.orientation();
    let mut stream = render.stream_no_alpha();
    let (width, height) = (stream.width() as usize, stream.height() as usize);
    let channels = stream.channels() as usize;
    let sample_count = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .filter(|&count| count / channels <= limits.max_pixels)
        .ok_or_else(|| MediaError::Unsupported("JPEG XL sample buffer is too large".to_owned()))?;
    let mut samples = vec![0.0f32; sample_count];
    stream.write_to_buffer(&mut samples);
    Ok(Decoded {
        image,
        pixel_format,
        orientation,
        width,
        height,
        channels,
        samples,
    })
}

fn decode(bytes: &[u8], limits: Limits) -> Result<Frame, MediaError> {
    let decoded = decode_samples(bytes, limits)?;
    let (data, luma_source) = if decoded.pixel_format.is_grayscale() {
        (decoded.samples, LumaSource::Gray)
    } else {
        (bt601_luma(&decoded.samples), LumaSource::Bt601FromRgb)
    };
    let notes = notes(&decoded.image, decoded.pixel_format, decoded.orientation);
    Ok(Frame {
        luma: Plane::new(decoded.width, decoded.height, data)?,
        meta: FrameMeta {
            width: decoded.width,
            height: decoded.height,
            format: FORMAT_NAME.to_owned(),
            bit_depth: decoded
                .image
                .image_header()
                .metadata
                .bit_depth
                .bits_per_sample() as u8,
            luma_source,
            block_codec: false,
            notes,
        },
    })
}

/// Decodes a JPEG XL image to 8-bit RGB in the file's own encoding, for showing.
pub(crate) fn load_jxl_rgb(bytes: &[u8]) -> Result<RgbFrame, MediaError> {
    let decoded = decode_samples(bytes, DEFAULT_LIMITS)?;
    let to_byte = |sample: f32| (sample * U8_MAX).round().clamp(0.0, U8_MAX) as u8;
    let rgb = if decoded.channels == 1 {
        decoded
            .samples
            .iter()
            .flat_map(|&gray| [to_byte(gray); RGB_CHANNELS])
            .collect()
    } else {
        decoded
            .samples
            .iter()
            .map(|&sample| to_byte(sample))
            .collect()
    };
    Ok(RgbFrame {
        width: decoded.width,
        height: decoded.height,
        rgb,
    })
}

/// Reads `(width, height)` from the codestream header. Orientation is applied, matching what
/// [`load_jxl_bytes`] returns.
pub(crate) fn probe_jxl_dimensions(mut reader: impl Read) -> Result<(u32, u32), MediaError> {
    let mut uninitialized = JxlImage::builder()
        .pool(JxlThreadPool::none())
        .build_uninit();
    let mut chunk = [0u8; HEADER_READ_CHUNK];
    loop {
        let read = reader.read(&mut chunk)?;
        if read == 0 {
            return Err(MediaError::Decode("JPEG XL header is truncated".to_owned()));
        }
        uninitialized
            .feed_bytes(&chunk[..read])
            .map_err(decode_error)?;
        match uninitialized.try_init().map_err(decode_error)? {
            InitializeResult::Initialized(image) => return Ok((image.width(), image.height())),
            InitializeResult::NeedMoreData(pending) => uninitialized = pending,
        }
    }
}

fn notes(image: &JxlImage, pixel_format: PixelFormat, orientation: u32) -> Vec<String> {
    let metadata = &image.image_header().metadata;
    // Noise parameters belong to a frame; the first frame is the one that is analyzed.
    let has_noise = image
        .frame(0)
        .is_some_and(|frame| frame.header().flags.noise());
    let is_linear = matches!(
        &metadata.colour_encoding,
        ColourEncoding::Enum(encoding) if encoding.tf == TransferFunction::Linear
    );
    [
        (has_noise, NOTE_NOISE_DISABLED),
        (pixel_format.has_alpha(), NOTE_ALPHA_IGNORED),
        (metadata.animation.is_some(), NOTE_ANIMATION),
        (image.hdr_type() == Some(HdrType::Pq), NOTE_PQ),
        (image.hdr_type() == Some(HdrType::Hlg), NOTE_HLG),
        (is_linear, NOTE_LINEAR),
        (orientation != IDENTITY_ORIENTATION, NOTE_ORIENTED),
    ]
    .into_iter()
    .filter(|(applies, _)| *applies)
    .map(|(_, note)| note.to_owned())
    .collect()
}

fn decode_error(error: impl std::fmt::Display) -> MediaError {
    MediaError::Decode(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TINY: &[u8] = include_bytes!("../tests/fixtures/tiny.jxl");
    const TINY_PIXELS: usize = 48 * 32;

    fn limits(max_pixels: usize, max_decoder_bytes: usize) -> Limits {
        Limits {
            max_pixels,
            max_decoder_bytes,
        }
    }

    #[test]
    fn image_at_the_pixel_cap_decodes_and_one_pixel_over_is_rejected() {
        let frame = decode(TINY, limits(TINY_PIXELS, DECODER_BYTE_LIMIT)).unwrap();
        assert_eq!((frame.meta.width, frame.meta.height), (48, 32));
        let result = decode(TINY, limits(TINY_PIXELS - 1, DECODER_BYTE_LIMIT));
        assert!(
            matches!(&result, Err(MediaError::Unsupported(reason)) if reason.contains("48x32")),
            "{result:?}"
        );
    }

    #[test]
    fn decoder_memory_limit_stops_the_decode() {
        let result = decode(TINY, limits(TINY_PIXELS, 1));
        assert!(matches!(result, Err(MediaError::Decode(_))), "{result:?}");
    }

    #[test]
    fn signatures_are_recognized() {
        assert!(is_jxl(&[0xFF, 0x0A, 0x00]));
        assert!(is_jxl(&CONTAINER_SIGNATURE));
        assert!(!is_jxl(b"\x89PNG"));
        assert!(!is_jxl(&[0xFF]));
    }
}
