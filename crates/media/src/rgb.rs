//! Decoding a picture into 8-bit RGB for showing, as opposed to the luma planes used for
//! measuring. Values stay in the file's own (gamma) encoding.

use std::io::Cursor;
use std::path::Path;

use image::ImageReader;

use crate::ffmpeg::extract::extract_rgb;
use crate::ffmpeg::locate::Tools;
use crate::ffmpeg::probe::probe_video;
use crate::{MediaError, decode_error, has_jxl_signature, jxl, require_builtin_decoder};

const FFMPEG_REQUIRED: &str = "this format needs ffmpeg, which was not found";

/// Interleaved 8-bit RGB, row by row, without padding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Decodes the picture at `path`. Formats the built-in decoders cannot read, and every video,
/// go through `ffmpeg`, which then must be given; `time_seconds` picks the video frame and is
/// ignored for stills. `should_stop` interrupts a running ffmpeg.
pub fn decode_rgb_frame(
    path: &Path,
    time_seconds: Option<f64>,
    ffmpeg: Option<&Tools>,
    should_stop: &(dyn Fn() -> bool + Sync),
) -> Result<RgbFrame, MediaError> {
    match decode_still(path) {
        Err(MediaError::Unsupported(_)) => {
            let tools =
                ffmpeg.ok_or_else(|| MediaError::Unsupported(FFMPEG_REQUIRED.to_owned()))?;
            let info = probe_video(tools, path)?;
            Ok(extract_rgb(tools, &info, path, time_seconds, should_stop)?)
        }
        decoded => decoded,
    }
}

fn decode_still(path: &Path) -> Result<RgbFrame, MediaError> {
    require_builtin_decoder(path)?;
    let bytes = std::fs::read(path)?;
    if has_jxl_signature(path)? {
        return jxl::load_jxl_rgb(&bytes);
    }
    let image = ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()?
        .decode()
        .map_err(decode_error)?
        .into_rgb8();
    Ok(RgbFrame {
        width: image.width() as usize,
        height: image.height() as usize,
        rgb: image.into_raw(),
    })
}

#[cfg(test)]
mod tests {
    use image::{ImageBuffer, Rgb};

    use super::*;

    const TINY_JXL: &[u8] = include_bytes!("../tests/fixtures/tiny.jxl");

    #[test]
    fn a_png_keeps_its_colour_channels() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("colour.png");
        ImageBuffer::from_fn(3, 2, |x, y| Rgb([x as u8 * 50, y as u8 * 90, 7]))
            .save(&path)
            .unwrap();
        let frame = decode_rgb_frame(&path, None, None, &|| false).unwrap();
        assert_eq!((frame.width, frame.height), (3, 2));
        assert_eq!(&frame.rgb[..6], [0, 0, 7, 50, 0, 7]);
        assert_eq!(frame.rgb.len(), 3 * 2 * 3);
    }

    #[test]
    fn a_jpeg_xl_image_decodes_to_rgb_of_its_size() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tiny.jxl");
        std::fs::write(&path, TINY_JXL).unwrap();
        let frame = decode_rgb_frame(&path, Some(3.0), None, &|| false).unwrap();
        assert_eq!((frame.width, frame.height), (48, 32));
        assert_eq!(frame.rgb.len(), 48 * 32 * 3);
    }

    #[test]
    fn a_format_without_a_built_in_decoder_needs_ffmpeg() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("clip.mp4");
        std::fs::write(&path, b"\0\0\0\x18ftypmp42").unwrap();
        let result = decode_rgb_frame(&path, Some(1.0), None, &|| false);
        assert!(
            matches!(result, Err(MediaError::Unsupported(_))),
            "{result:?}"
        );
    }
}
