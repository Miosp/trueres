//! Decoding one frame's luma through `ffmpeg` and normalizing it to f32 in [0, 1].

use std::ffi::OsString;
use std::path::Path;
use std::time::Duration;

use trures_core::Plane;

use crate::RgbFrame;
use crate::ffmpeg::FfmpegError;
use crate::ffmpeg::locate::Tools;
use crate::ffmpeg::probe::{ColorRange, TilePlacement, VideoInfo, planar_luma_depth};
use crate::ffmpeg::process::{self, Control};

const FRAME_TIMEOUT: Duration = Duration::from_secs(60);
const LIMITED_RANGE_BLACK_8BIT: f32 = 16.0;
const LIMITED_RANGE_LUMA_SPAN_8BIT: f32 = 219.0;
const SEEK_DECIMALS: usize = 3;
/// A hostile or corrupt probe can claim any size; this bounds what is ever allocated.
pub(crate) const MAX_FRAME_PIXELS: usize = 16_384 * 16_384;
const FULL_DEPTH_GRAY: u8 = 16;
const RGB_FILTER: &str = "format=rgb24";
const RGB_CHANNELS: usize = 3;
const COMPOSED_LUMA_LABEL: &str = "luma";
const NOTE_LUMA_CONVERTED: &str =
    "no directly readable luma plane in source; luma converted by ffmpeg";

/// How luma is pulled out of the decoded frame and how its code values are read.
#[derive(Debug, Clone, PartialEq)]
pub struct LumaFormat {
    pub filter: String,
    pub bits: u8,
    pub range: ColorRange,
    pub note: Option<&'static str>,
}

impl LumaFormat {
    pub(crate) fn bytes_per_sample(&self) -> usize {
        if self.bits <= 8 { 1 } else { 2 }
    }

    /// Expected size of one extracted frame in bytes; rejects frames too large to handle.
    pub(crate) fn frame_bytes(&self, width: usize, height: usize) -> Result<usize, FfmpegError> {
        let too_large = || FfmpegError::FrameTooLarge { width, height };
        let pixels = width.checked_mul(height).ok_or_else(too_large)?;
        if pixels > MAX_FRAME_PIXELS {
            return Err(too_large());
        }
        pixels
            .checked_mul(self.bytes_per_sample())
            .ok_or_else(too_large)
    }
}

/// Planar-luma sources keep their native depth and range; anything else (RGB, palette,
/// semi-planar or float formats) is converted by ffmpeg to full-range gray, since there is no
/// Y' plane whose code values can be copied unchanged.
pub fn luma_format(info: &VideoInfo) -> LumaFormat {
    let field_split = if info.is_interlaced() {
        ",separatefields"
    } else {
        ""
    };
    match planar_luma_depth(&info.pix_fmt) {
        Some(bits) => LumaFormat {
            filter: format!("extractplanes=y{field_split}"),
            bits,
            range: info.color_range,
            note: None,
        },
        None => {
            // An unknown depth gets the wider format so nothing is truncated.
            let (gray_format, bits) = match info.bit_depth {
                Some(depth) if depth <= 8 => ("gray", 8),
                _ => ("gray16le", FULL_DEPTH_GRAY),
            };
            LumaFormat {
                filter: format!("format={gray_format}{field_split}"),
                bits,
                range: ColorRange::Full,
                note: Some(NOTE_LUMA_CONVERTED),
            }
        }
    }
}

/// Arguments that decode one frame at `timestamp_seconds` (or the only frame of a still) to raw
/// luma on stdout. With `keyframes_only` that is the first keyframe at or after the timestamp,
/// which is cheap and tends to be the best-quality frame; ffmpeg returns nothing when no
/// keyframe follows the timestamp. Film grain is exported as side data instead of being applied, so
/// the
/// analyzed pixels are the encoder's signal; rotation is left unapplied so geometry stays native.
pub(crate) fn extract_arguments(
    info: &VideoInfo,
    format: &LumaFormat,
    path: &Path,
    timestamp_seconds: Option<f64>,
    keyframes_only: bool,
) -> Vec<OsString> {
    let mut arguments: Vec<OsString> = [
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-export_side_data",
        "film_grain",
        "-noautorotate",
    ]
    .map(Into::into)
    .into();
    if keyframes_only && !info.is_still_image {
        arguments.extend(["-skip_frame", "nokey"].map(OsString::from));
    }
    if let Some(seconds) = timestamp_seconds.filter(|_| !info.is_still_image) {
        arguments.extend([
            OsString::from("-ss"),
            OsString::from(format!("{seconds:.SEEK_DECIMALS$}")),
        ]);
    }
    arguments.extend([OsString::from("-i"), process::input_argument(path)]);
    arguments.extend(
        stream_and_filter(info, format)
            .into_iter()
            .map(OsString::from),
    );
    arguments.extend(["-f", "rawvideo", "pipe:1"].map(OsString::from));
    arguments
}

/// Which stream feeds the luma filter. A tiled image is composed from its tile streams here:
/// FFmpeg 9 composes a stream group given as a filter input, but FFmpeg 7 and 8 hand over only
/// its first tile. The mosaic is padded to whole tiles, so it is cropped to the visible picture.
fn stream_and_filter(info: &VideoInfo, format: &LumaFormat) -> Vec<String> {
    match &info.tile_grid {
        Some(grid) => vec![
            "-filter_complex".to_owned(),
            format!(
                "{}crop={}:{}:{}:{},{}[{COMPOSED_LUMA_LABEL}]",
                mosaic_filter(&grid.tiles),
                info.width,
                info.height,
                grid.crop_x,
                grid.crop_y,
                format.filter
            ),
            "-map".to_owned(),
            format!("[{COMPOSED_LUMA_LABEL}]"),
            "-frames:v".to_owned(),
            "1".to_owned(),
        ],
        None => ["-map", "0:v:0", "-frames:v", "1", "-vf", &format.filter]
            .map(str::to_owned)
            .to_vec(),
    }
}

/// Filter inputs and the `xstack` that places every tile, ending in a comma so the next filter
/// can follow. A single tile needs no stacking (`xstack` wants at least two inputs).
fn mosaic_filter(tiles: &[TilePlacement]) -> String {
    let inputs: String = tiles
        .iter()
        .map(|tile| format!("[0:{}]", tile.stream_index))
        .collect();
    if tiles.len() < 2 {
        return inputs;
    }
    let layout = tiles
        .iter()
        .map(|tile| format!("{}_{}", tile.x, tile.y))
        .collect::<Vec<_>>()
        .join("|");
    format!("{inputs}xstack=inputs={}:layout={layout},", tiles.len())
}

/// Maps raw code values to [0, 1]. Limited range is not clamped: overshoot (super-black and
/// super-white) is real signal and clipping it would distort the spectrum.
pub(crate) fn normalize_luma(bytes: &[u8], format: &LumaFormat) -> Vec<f32> {
    let (offset, span) = match format.range {
        ColorRange::Limited => {
            let scale = (1u32 << (format.bits - 8)) as f32;
            (
                LIMITED_RANGE_BLACK_8BIT * scale,
                LIMITED_RANGE_LUMA_SPAN_8BIT * scale,
            )
        }
        ColorRange::Full => (0.0, ((1u64 << format.bits) - 1) as f32),
    };
    let inverse_span = span.recip();
    let to_unit = |code: f32| (code - offset) * inverse_span;
    if format.bytes_per_sample() == 1 {
        bytes.iter().map(|&v| to_unit(f32::from(v))).collect()
    } else {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| to_unit(f32::from(u16::from_le_bytes(pair))))
            .collect()
    }
}

/// Decodes the keyframe at or after `timestamp_seconds` and returns its luma plane.
pub fn extract_luma(
    tools: &Tools,
    info: &VideoInfo,
    path: &Path,
    timestamp_seconds: Option<f64>,
    should_stop: &(dyn Fn() -> bool + Sync),
) -> Result<Plane, FfmpegError> {
    let format = luma_format(info);
    let (width, height) = info.analysis_size();
    let expected = format.frame_bytes(width, height)?;

    let decode = |keyframes_only: bool| {
        let mut command = process::command(&tools.ffmpeg);
        command.args(extract_arguments(
            info,
            &format,
            path,
            timestamp_seconds,
            keyframes_only,
        ));
        let stdout = process::run_captured(
            command,
            "ffmpeg",
            expected,
            Control {
                should_stop,
                timeout: FRAME_TIMEOUT,
            },
        )?;
        plane_from_output(&stdout, &format, width, height)
    };
    match decode(true) {
        // Past the last keyframe: take whatever frame is at that position instead.
        Err(FfmpegError::EmptyFrame) if timestamp_seconds.is_some() => decode(false),
        result => result,
    }
}

/// The frame at `timestamp_seconds` (or the only frame of a still) as 8-bit RGB in the stream's
/// own colour encoding, for showing rather than measuring. Seeks exactly, not to a keyframe.
pub(crate) fn extract_rgb(
    tools: &Tools,
    info: &VideoInfo,
    path: &Path,
    timestamp_seconds: Option<f64>,
    should_stop: &(dyn Fn() -> bool + Sync),
) -> Result<RgbFrame, FfmpegError> {
    let format = LumaFormat {
        filter: RGB_FILTER.to_owned(),
        bits: 8,
        range: ColorRange::Full,
        note: None,
    };
    let (width, height) = (info.width, info.height);
    let expected = format
        .frame_bytes(width, height)?
        .checked_mul(RGB_CHANNELS)
        .ok_or(FfmpegError::FrameTooLarge { width, height })?;
    let mut command = process::command(&tools.ffmpeg);
    command.args(extract_arguments(
        info,
        &format,
        path,
        timestamp_seconds,
        false,
    ));
    let rgb = process::run_captured(
        command,
        "ffmpeg",
        expected,
        Control {
            should_stop,
            timeout: FRAME_TIMEOUT,
        },
    )?;
    if rgb.is_empty() {
        return Err(FfmpegError::EmptyFrame);
    }
    if rgb.len() != expected {
        return Err(FfmpegError::UnexpectedFrameSize {
            expected,
            actual: rgb.len(),
        });
    }
    Ok(RgbFrame { width, height, rgb })
}

fn plane_from_output(
    bytes: &[u8],
    format: &LumaFormat,
    width: usize,
    height: usize,
) -> Result<Plane, FfmpegError> {
    if bytes.is_empty() {
        return Err(FfmpegError::EmptyFrame);
    }
    let expected = format.frame_bytes(width, height)?;
    if bytes.len() != expected {
        return Err(FfmpegError::UnexpectedFrameSize {
            expected,
            actual: bytes.len(),
        });
    }
    Ok(Plane::new(width, height, normalize_luma(bytes, format))?)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::ffmpeg::locate::FfmpegVersion;
    use crate::ffmpeg::probe::parse_probe;

    const H264_8BIT: &str = include_str!("../../tests/fixtures/ffprobe_h264_8bit.json");
    const H264_INTERLACED: &str = include_str!("../../tests/fixtures/ffprobe_h264_interlaced.json");
    const AVIF_STILL: &str = include_str!("../../tests/fixtures/ffprobe_avif_still.json");
    const TOLERANCE: f32 = 1e-6;

    fn format(bits: u8, range: ColorRange) -> LumaFormat {
        LumaFormat {
            filter: String::new(),
            bits,
            range,
            note: None,
        }
    }

    fn as_strings(arguments: &[OsString]) -> Vec<String> {
        arguments
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn limited_range_8bit_maps_16_to_0_and_235_to_1_without_clamping() {
        let values = normalize_luma(&[16, 235, 0, 255], &format(8, ColorRange::Limited));
        assert!((values[0] - 0.0).abs() < TOLERANCE);
        assert!((values[1] - 1.0).abs() < TOLERANCE);
        assert!(values[2] < 0.0 && values[3] > 1.0);
    }

    #[test]
    fn limited_range_10bit_scales_both_anchors_by_four() {
        let codes: Vec<u8> = [64u16, 940, 1023]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let values = normalize_luma(&codes, &format(10, ColorRange::Limited));
        assert!((values[0] - 0.0).abs() < TOLERANCE);
        assert!((values[1] - 1.0).abs() < TOLERANCE);
        assert!(values[2] > 1.0);
    }

    #[test]
    fn full_range_divides_by_the_maximum_code() {
        let codes: Vec<u8> = [0u16, 4095].iter().flat_map(|v| v.to_le_bytes()).collect();
        let values = normalize_luma(&codes, &format(12, ColorRange::Full));
        assert_eq!(values, [0.0, 1.0]);
        assert_eq!(
            normalize_luma(&[0, 255], &format(8, ColorRange::Full)),
            [0.0, 1.0]
        );
    }

    #[test]
    fn sixteen_bit_full_range_reads_little_endian() {
        let values = normalize_luma(&[0xFF, 0xFF, 0x00, 0x80], &format(16, ColorRange::Full));
        assert!((values[0] - 1.0).abs() < TOLERANCE);
        assert!((values[1] - 32768.0 / 65535.0).abs() < TOLERANCE);
    }

    #[test]
    fn video_arguments_seek_by_keyframe_and_keep_grain_and_rotation_untouched() {
        let info = parse_probe(H264_8BIT).unwrap();
        let luma = luma_format(&info);
        let arguments = as_strings(&extract_arguments(
            &info,
            &luma,
            Path::new("in.mp4"),
            Some(12.5),
            true,
        ));
        assert_eq!(
            arguments.join(" "),
            "-hide_banner -nostdin -loglevel error -export_side_data film_grain -noautorotate \
             -skip_frame nokey -ss 12.500 -i file:in.mp4 -map 0:v:0 -frames:v 1 \
             -vf extractplanes=y -f rawvideo pipe:1"
        );
    }

    #[test]
    fn tiled_image_is_composed_from_its_tiles_and_cropped_to_the_picture() {
        let info = crate::ffmpeg::probe::tiled_fixture_info();
        let luma = luma_format(&info);
        let arguments = as_strings(&extract_arguments(
            &info,
            &luma,
            Path::new("grid.heic"),
            None,
            true,
        ));
        assert_eq!(
            arguments.join(" "),
            "-hide_banner -nostdin -loglevel error -export_side_data film_grain -noautorotate \
             -i file:grid.heic -filter_complex [0:0][0:1][0:2][0:3][0:4][0:5]xstack=inputs=6:\
             layout=0_0|512_0|1024_0|0_512|512_512|1024_512,crop=1280:720:0:0,extractplanes=y[luma] \
             -map [luma] -frames:v 1 -f rawvideo pipe:1"
        );
    }

    #[test]
    fn fallback_decode_keeps_the_seek_but_not_the_keyframe_filter() {
        let info = parse_probe(H264_8BIT).unwrap();
        let luma = luma_format(&info);
        let arguments = as_strings(&extract_arguments(
            &info,
            &luma,
            Path::new("in.mp4"),
            Some(4.3),
            false,
        ));
        assert!(arguments.contains(&"4.300".to_owned()));
        assert!(!arguments.contains(&"-skip_frame".to_owned()));
    }

    #[test]
    fn interlaced_video_splits_fields_after_extracting_luma() {
        let info = parse_probe(H264_INTERLACED).unwrap();
        assert_eq!(luma_format(&info).filter, "extractplanes=y,separatefields");
    }

    #[test]
    fn stills_omit_seek_and_keyframe_skipping() {
        let info = parse_probe(AVIF_STILL).unwrap();
        let luma = luma_format(&info);
        let arguments = as_strings(&extract_arguments(
            &info,
            &luma,
            Path::new("a.avif"),
            Some(3.0),
            true,
        ));
        assert!(!arguments.contains(&"-ss".to_owned()));
        assert!(!arguments.contains(&"-skip_frame".to_owned()));
    }

    #[test]
    fn non_planar_sources_are_converted_to_full_range_gray_with_a_note() {
        let mut info = parse_probe(H264_8BIT).unwrap();
        info.pix_fmt = "gbrp10le".to_owned();
        info.bit_depth = Some(10);
        let luma = luma_format(&info);
        assert_eq!(luma.filter, "format=gray16le");
        assert_eq!((luma.bits, luma.range), (16, ColorRange::Full));
        assert!(luma.note.is_some());
    }

    #[test]
    fn semi_planar_and_float_sources_are_converted_not_copied() {
        for (pix_fmt, depth, filter) in [
            ("p010le", Some(10), "format=gray16le"),
            ("p210le", Some(10), "format=gray16le"),
            ("nv12", Some(8), "format=gray"),
            ("grayf32le", None, "format=gray16le"),
        ] {
            let mut info = parse_probe(H264_8BIT).unwrap();
            info.pix_fmt = pix_fmt.to_owned();
            info.bit_depth = depth;
            let luma = luma_format(&info);
            assert_eq!(luma.filter, filter, "{pix_fmt}");
            assert_eq!(luma.range, ColorRange::Full, "{pix_fmt}");
        }
    }

    #[test]
    fn planar_sources_use_the_depth_of_their_pixel_format() {
        let mut info = parse_probe(H264_8BIT).unwrap();
        info.pix_fmt = "yuv420p12le".to_owned();
        info.bit_depth = Some(12);
        let luma = luma_format(&info);
        assert_eq!((luma.filter.as_str(), luma.bits), ("extractplanes=y", 12));
    }

    #[test]
    fn oversized_or_overflowing_frames_are_rejected_before_any_allocation() {
        let luma = format(16, ColorRange::Full);
        let side = MAX_FRAME_PIXELS.isqrt();
        assert!(luma.frame_bytes(side, side).is_ok());
        for (width, height) in [(side + 1, side + 1), (usize::MAX, 2), (1 << 40, 1 << 40)] {
            assert!(
                matches!(
                    luma.frame_bytes(width, height),
                    Err(FfmpegError::FrameTooLarge { .. })
                ),
                "{width}x{height}"
            );
        }
    }

    #[test]
    fn extraction_refuses_a_huge_claimed_size_without_starting_ffmpeg() {
        let mut info = parse_probe(H264_8BIT).unwrap();
        (info.width, info.height) = (1 << 30, 1 << 30);
        let tools = Tools {
            ffmpeg: PathBuf::from("/nonexistent/ffmpeg"),
            ffprobe: PathBuf::from("/nonexistent/ffprobe"),
            version: FfmpegVersion::Development,
        };
        let result = extract_luma(&tools, &info, Path::new("in.mp4"), Some(1.0), &|| false);
        assert!(matches!(result, Err(FfmpegError::FrameTooLarge { .. })));
    }

    #[test]
    fn output_size_is_validated() {
        let luma = format(8, ColorRange::Full);
        assert!(matches!(
            plane_from_output(&[], &luma, 2, 2),
            Err(FfmpegError::EmptyFrame)
        ));
        assert!(matches!(
            plane_from_output(&[0; 5], &luma, 2, 2),
            Err(FfmpegError::UnexpectedFrameSize {
                expected: 4,
                actual: 5
            })
        ));
        let plane = plane_from_output(&[0, 255, 0, 255], &luma, 2, 2).unwrap();
        assert_eq!((plane.width(), plane.height()), (2, 2));
    }
}
