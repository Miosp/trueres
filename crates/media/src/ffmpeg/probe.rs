//! `ffprobe` metadata for the first video stream, as typed data.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::ffmpeg::FfmpegError;
use crate::ffmpeg::locate::{FfmpegVersion, Tools};
use crate::ffmpeg::process::{self, Control};

const PROBE_TIMEOUT: Duration = Duration::from_secs(60);
const PROBE_OUTPUT_CAPACITY: usize = 16 * 1024;
const EIGHT_BIT_DEPTH: u8 = 8;
/// Names whose trailing number is a bit count or channel layout, not a per-channel depth.
const EIGHT_BIT_NAMES_WITH_DIGITS: [&str; 4] = ["pal8", "ya8", "rgb24", "bgr24"];
/// Semi-planar names (`p010`, `p216`, `p410`): the last two digits are the depth.
const SEMI_PLANAR_DEPTHS: [u8; 3] = [10, 12, 16];
/// 4:2:2 10-bit semi-planar format whose name carries no depth.
const NV20: &str = "nv20";
/// 8-bit planar YUV and gray formats whose Y plane `extractplanes=y` copies verbatim.
const PLANAR_Y_8_BIT: [&str; 14] = [
    "yuv410p", "yuv411p", "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuvj420p", "yuvj422p",
    "yuvj440p", "yuvj444p", "yuva420p", "yuva422p", "yuva444p", "gray",
];
/// Planar formats that also exist at higher depth, spelled as `<base><depth>le`.
const PLANAR_Y_DEEP_BASES: [&str; 8] = [
    "yuv420p", "yuv422p", "yuv440p", "yuv444p", "yuva420p", "yuva422p", "yuva444p", "gray",
];
const PLANAR_Y_DEEP_SUFFIXES: [(&str, u8); 3] = [("10le", 10), ("12le", 12), ("16le", 16)];
/// Bit depths ffmpeg pixel-format names spell out as a trailing number (`yuv420p10le`, `gray12`).
const NAMED_BIT_DEPTHS: [u8; 5] = [9, 10, 12, 14, 16];
/// Packed RGB formats name their total bits (`rgb48`, `rgba64`), not the per-channel depth.
const PACKED_16_BIT_SUFFIXES: [&str; 2] = ["48", "64"];
const PACKED_16_BIT_DEPTH: u8 = 16;
/// ffprobe `side_data_type` strings.
const DISPLAY_MATRIX: &str = "Display Matrix";
const DOVI_CONFIGURATION: &str = "DOVI configuration record";
/// ffprobe's `type` of a stream group made of tiles that compose one image (AVIF/HEIC grids).
const PRIMARY_STREAM_INDEX: usize = 0;
const TILE_GRID_GROUP: &str = "Tile Grid";
const HEIF_BRANDS: [&str; 7] = ["avif", "avis", "heic", "heix", "heif", "mif1", "msf1"];
/// Stream groups need FFmpeg 7.0; older releases reject the ffprobe option.
const STREAM_GROUPS_MINIMUM_VERSION: (u32, u32) = (7, 0);
const FILM_GRAIN_PARAMETERS: &str = "Film grain parameters";
/// Demuxer names that mean "one picture", not a time-based stream.
const STILL_FORMAT_MARKERS: [&str; 2] = ["image2", "_pipe"];
const INTERLACED_FIELD_ORDERS: [&str; 4] = ["tt", "bb", "tb", "bt"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorRange {
    /// Studio swing: luma code 16..=235 at 8 bits.
    Limited,
    Full,
}

impl fmt::Display for ColorRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Limited => f.write_str("tv"),
            Self::Full => f.write_str("pc"),
        }
    }
}

/// Where one tile's stream sits in the mosaic, in pixels from its top-left corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TilePlacement {
    pub stream_index: usize,
    pub x: usize,
    pub y: usize,
}

/// An image stored as a grid of separately coded tiles (AVIF/HEIC grids). The composed picture
/// is `VideoInfo::width x height`; its tiles are smaller and each repeats the codec's edge
/// artifacts, which leaves false peaks at multiples of the tile size.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TileGrid {
    /// Every tile's stream and position, so the mosaic can be composed explicitly.
    #[serde(skip)]
    pub tiles: Vec<TilePlacement>,
    pub tile_width: usize,
    pub tile_height: usize,
    pub tile_count: usize,
    /// Top-left corner of the visible picture inside the tile mosaic (usually 0, 0: the mosaic
    /// is cropped on its right and bottom).
    pub crop_x: usize,
    pub crop_y: usize,
}

/// Remark for reports.
impl fmt::Display for TileGrid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "tiled image ({}x{} tiles)",
            self.tile_width, self.tile_height
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VideoInfo {
    pub codec: String,
    pub width: usize,
    pub height: usize,
    pub pix_fmt: String,
    /// Bits per luma sample; `None` when the pixel format does not state it (floats, exotic
    /// layouts).
    pub bit_depth: Option<u8>,
    /// Effective range: the declared one, else the convention for the pixel format.
    pub color_range: ColorRange,
    pub color_transfer: Option<String>,
    pub color_primaries: Option<String>,
    pub field_order: Option<String>,
    pub sample_aspect_ratio: Option<String>,
    pub duration_seconds: Option<f64>,
    pub frame_count: Option<u64>,
    /// Display-matrix rotation in degrees; frames are analyzed in their stored orientation.
    pub rotation_degrees: Option<i32>,
    pub dolby_vision: bool,
    pub is_still_image: bool,
    /// Set for tiled images; `width` and `height` are then those of the composed picture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tile_grid: Option<TileGrid>,
}

const MJPEG_CODEC: &str = "mjpeg";

impl VideoInfo {
    pub fn is_interlaced(&self) -> bool {
        self.field_order
            .as_deref()
            .is_some_and(|order| INTERLACED_FIELD_ORDERS.contains(&order))
    }

    /// True for codecs built on 8x8 DCT blocks (Motion JPEG), whose block grid leaves false
    /// peaks in the analysis.
    pub fn is_block_codec(&self) -> bool {
        self.codec == MJPEG_CODEC
    }

    /// Size of the luma plane that is analyzed: a single field when interlaced.
    pub fn analysis_size(&self) -> (usize, usize) {
        let height = if self.is_interlaced() {
            self.height / 2
        } else {
            self.height
        };
        (self.width, height)
    }

    /// Short description such as `hevc 10-bit tv smpte2084`.
    pub fn summary(&self) -> String {
        let transfer = self.color_transfer.as_deref().unwrap_or("unspecified");
        let depth = self
            .bit_depth
            .map_or_else(|| "unknown depth".to_owned(), |bits| format!("{bits}-bit"));
        format!("{} {depth} {} {transfer}", self.codec, self.color_range)
    }
}

#[derive(Deserialize)]
struct ProbeOutput {
    #[serde(default)]
    streams: Vec<RawStream>,
    format: Option<RawFormat>,
}

/// Output of the separate stream-group query.
#[derive(Deserialize)]
struct GroupProbeOutput {
    #[serde(default)]
    stream_groups: Vec<RawStreamGroup>,
}

#[derive(Deserialize)]
struct RawStreamGroup {
    #[serde(rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    components: Vec<RawGroupComponent>,
    disposition: Option<RawDisposition>,
}

#[derive(Deserialize)]
struct RawDisposition {
    #[serde(default)]
    default: u8,
}

#[derive(Deserialize)]
struct RawGroupComponent {
    nb_tiles: Option<usize>,
    coded_width: Option<usize>,
    coded_height: Option<usize>,
    #[serde(default)]
    horizontal_offset: usize,
    #[serde(default)]
    vertical_offset: usize,
    width: Option<usize>,
    height: Option<usize>,
    #[serde(default)]
    subcomponents: Vec<RawTilePlacement>,
}

#[derive(Deserialize)]
struct RawTilePlacement {
    stream_index: Option<usize>,
    #[serde(default)]
    tile_horizontal_offset: usize,
    #[serde(default)]
    tile_vertical_offset: usize,
}

#[derive(Deserialize)]
struct RawFormat {
    format_name: Option<String>,
    duration: Option<String>,
    #[serde(default)]
    tags: HashMap<String, String>,
}

impl RawFormat {
    /// HEIF-family containers (AVIF, HEIC) can hold tile grids; they all list one of these brands.
    fn is_heif_family(&self) -> bool {
        ["major_brand", "compatible_brands"]
            .iter()
            .filter_map(|tag| self.tags.get(*tag))
            .any(|brands| HEIF_BRANDS.iter().any(|brand| brands.contains(brand)))
    }
}

#[derive(Deserialize)]
struct RawStream {
    codec_name: Option<String>,
    width: Option<usize>,
    height: Option<usize>,
    pix_fmt: Option<String>,
    color_range: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    field_order: Option<String>,
    sample_aspect_ratio: Option<String>,
    duration: Option<String>,
    nb_frames: Option<String>,
    #[serde(default)]
    side_data_list: Vec<RawSideData>,
}

#[derive(Deserialize)]
struct RawSideData {
    side_data_type: Option<String>,
    rotation: Option<f64>,
}

#[derive(Deserialize)]
struct FrameProbeOutput {
    #[serde(default)]
    frames: Vec<FrameSideData>,
}

#[derive(Deserialize)]
struct FrameSideData {
    #[serde(default)]
    side_data_list: Vec<RawSideData>,
}

/// Bits per luma sample implied by an ffmpeg pixel-format name, or `None` when the name does not
/// state a per-channel depth (`grayf32le` is a float, `rgb565` mixes widths).
pub(crate) fn bit_depth_from_pix_fmt(pix_fmt: &str) -> Option<u8> {
    let name = pix_fmt.trim_end_matches("le").trim_end_matches("be");
    if PACKED_16_BIT_SUFFIXES
        .iter()
        .any(|suffix| name.ends_with(suffix))
    {
        return Some(PACKED_16_BIT_DEPTH);
    }
    if name == NV20 {
        return Some(10);
    }
    // `nv12`/`nv16` end in a number that is a chroma layout, not a depth.
    if name.starts_with("nv") {
        return Some(EIGHT_BIT_DEPTH);
    }
    if EIGHT_BIT_NAMES_WITH_DIGITS.contains(&name) {
        return Some(EIGHT_BIT_DEPTH);
    }
    if let Some(digits) = name
        .strip_prefix('p')
        .filter(|rest| is_semi_planar_code(rest))
    {
        return digits[1..]
            .parse()
            .ok()
            .filter(|depth| SEMI_PLANAR_DEPTHS.contains(depth));
    }
    let digits_start = name
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |index| index + 1);
    let (prefix, digits) = name.split_at(digits_start);
    if digits.is_empty() {
        return Some(EIGHT_BIT_DEPTH);
    }
    // `f32`, `f16`: floating-point samples have no integer bit depth.
    if prefix.ends_with('f') {
        return None;
    }
    digits
        .parse::<u8>()
        .ok()
        .filter(|depth| NAMED_BIT_DEPTHS.contains(depth))
}

/// `010`, `210`, `416`: a chroma-layout digit followed by a two-digit depth.
fn is_semi_planar_code(code: &str) -> bool {
    code.len() == 3
        && code.bytes().all(|byte| byte.is_ascii_digit())
        && matches!(code.as_bytes()[0], b'0' | b'2' | b'4')
}

/// Depth of the Y plane when the pixel format is explicitly known to be planar Y at 8, 10, 12 or
/// 16 bits little-endian, so `extractplanes=y` yields the code values unchanged. Anything else
/// (semi-planar `p010` keeps its bits in the high end of each word, big-endian, floats, RGB) must
/// be converted by ffmpeg instead.
pub(crate) fn planar_luma_depth(pix_fmt: &str) -> Option<u8> {
    if PLANAR_Y_8_BIT.contains(&pix_fmt) {
        return Some(EIGHT_BIT_DEPTH);
    }
    PLANAR_Y_DEEP_BASES.iter().find_map(|base| {
        let suffix = pix_fmt.strip_prefix(base)?;
        PLANAR_Y_DEEP_SUFFIXES
            .iter()
            .find_map(|&(spelling, depth)| (spelling == suffix).then_some(depth))
    })
}

fn resolve_range(declared: Option<&str>, pix_fmt: &str) -> ColorRange {
    match declared {
        Some("pc" | "jpeg") => ColorRange::Full,
        Some("tv" | "mpeg") => ColorRange::Limited,
        // yuvj formats are full range by definition; gray and RGB-derived planes use all codes.
        _ if pix_fmt.starts_with("yuvj") || !pix_fmt.starts_with("yuv") => ColorRange::Full,
        _ => ColorRange::Limited,
    }
}

/// The composed picture of the default tile-grid group (the one holding the primary image) and
/// its tiling. Tiles are equal in size, so the first non-zero tile offset is the tile size along
/// an axis, and a single row or column of tiles spans the whole coded size.
fn parse_tile_grid(groups: &[RawStreamGroup]) -> Option<(TileGrid, usize, usize)> {
    let is_default = |group: &RawStreamGroup| {
        group
            .disposition
            .as_ref()
            .is_some_and(|disposition| disposition.default == 1)
    };
    let holds_first_stream = |group: &RawStreamGroup| {
        group
            .components
            .iter()
            .flat_map(|component| &component.subcomponents)
            .any(|tile| tile.stream_index == Some(PRIMARY_STREAM_INDEX))
    };
    let group = groups.iter().find(|group| {
        group.kind.as_deref() == Some(TILE_GRID_GROUP)
            && is_default(group)
            && holds_first_stream(group)
    })?;
    let component = group.components.first()?;
    let (width, height) = (component.width?, component.height?);
    let smallest_offset = |offsets: &mut dyn Iterator<Item = usize>, coded: Option<usize>| {
        offsets.filter(|&offset| offset > 0).min().or(coded)
    };
    let tile_width = smallest_offset(
        &mut component
            .subcomponents
            .iter()
            .map(|tile| tile.tile_horizontal_offset),
        component.coded_width,
    )?;
    let tile_height = smallest_offset(
        &mut component
            .subcomponents
            .iter()
            .map(|tile| tile.tile_vertical_offset),
        component.coded_height,
    )?;
    let tiles = component
        .subcomponents
        .iter()
        .map(|tile| {
            Some(TilePlacement {
                stream_index: tile.stream_index?,
                x: tile.tile_horizontal_offset,
                y: tile.tile_vertical_offset,
            })
        })
        // A tile without a stream cannot be placed, and a partial mosaic would be wrong.
        .collect::<Option<Vec<_>>>()
        .filter(|tiles| !tiles.is_empty())?;
    let grid = TileGrid {
        tiles,
        tile_width,
        tile_height,
        tile_count: component.nb_tiles.unwrap_or(component.subcomponents.len()),
        crop_x: component.horizontal_offset,
        crop_y: component.vertical_offset,
    };
    Some((grid, width, height))
}

fn known(value: Option<String>) -> Option<String> {
    value.filter(|v| v != "unknown" && v != "unspecified" && !v.is_empty())
}

fn parse_seconds(text: Option<&str>) -> Option<f64> {
    text.and_then(|t| t.parse::<f64>().ok())
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
}

/// Parses `ffprobe -print_format json -show_format -show_streams -select_streams v:0` output.
#[cfg(test)]
pub(crate) fn parse_probe(json: &str) -> Result<VideoInfo, FfmpegError> {
    parse_probe_output(json).map(|(info, _)| info)
}

/// Parses `ffprobe -print_format json -show_format -show_streams -select_streams v:0` output:
/// the stream info plus whether the container could hold a tile grid.
fn parse_probe_output(json: &str) -> Result<(VideoInfo, bool), FfmpegError> {
    let output: ProbeOutput =
        serde_json::from_str(json).map_err(|e| FfmpegError::ProbeOutput(e.to_string()))?;
    let stream = output
        .streams
        .into_iter()
        .next()
        .ok_or(FfmpegError::NoVideoStream)?;
    let (Some(width), Some(height)) = (stream.width, stream.height) else {
        return Err(FfmpegError::ProbeOutput(
            "video stream without dimensions".to_owned(),
        ));
    };
    let pix_fmt = stream.pix_fmt.unwrap_or_default();
    let format = output.format;
    let may_be_tiled = format.as_ref().is_some_and(RawFormat::is_heif_family);
    let format_name = format
        .as_ref()
        .and_then(|f| f.format_name.as_deref())
        .unwrap_or_default();
    let frame_count = stream.nb_frames.as_deref().and_then(|n| n.parse().ok());
    let duration_seconds = parse_seconds(stream.duration.as_deref())
        .or_else(|| parse_seconds(format.as_ref().and_then(|f| f.duration.as_deref())));
    let has_side_data = |kind: &str| {
        stream
            .side_data_list
            .iter()
            .any(|side| side.side_data_type.as_deref() == Some(kind))
    };
    let rotation_degrees = stream
        .side_data_list
        .iter()
        .filter(|side| side.side_data_type.as_deref() == Some(DISPLAY_MATRIX))
        .find_map(|side| side.rotation)
        .map(|degrees| degrees.round() as i32)
        .filter(|degrees| *degrees != 0);

    let info = VideoInfo {
        codec: stream.codec_name.unwrap_or_else(|| "unknown".to_owned()),
        width,
        height,
        bit_depth: bit_depth_from_pix_fmt(&pix_fmt),
        color_range: resolve_range(stream.color_range.as_deref(), &pix_fmt),
        color_transfer: known(stream.color_transfer),
        color_primaries: known(stream.color_primaries),
        field_order: known(stream.field_order),
        sample_aspect_ratio: known(stream.sample_aspect_ratio),
        duration_seconds,
        dolby_vision: has_side_data(DOVI_CONFIGURATION),
        is_still_image: frame_count == Some(1)
            || STILL_FORMAT_MARKERS
                .iter()
                .any(|marker| format_name.contains(marker)),
        frame_count,
        rotation_degrees,
        pix_fmt,
        tile_grid: None,
    };
    Ok((info, may_be_tiled))
}

/// Whether this ffmpeg release can list stream groups.
pub fn supports_stream_groups(version: &FfmpegVersion) -> bool {
    match version {
        FfmpegVersion::Release { major, minor } => {
            (*major, *minor) >= STREAM_GROUPS_MINIMUM_VERSION
        }
        FfmpegVersion::Development => true,
    }
}

/// The HEIC grid fixture as the probe reports it on ffmpeg 7+: main probe plus stream groups.
#[cfg(test)]
pub(crate) fn tiled_fixture_info() -> VideoInfo {
    let json = include_str!("../../tests/fixtures/ffprobe_heic_grid.json");
    let grid = parse_stream_groups(json).expect("fixture has a grid");
    parse_probe(json)
        .expect("fixture probes")
        .composed_from(grid)
}

impl VideoInfo {
    /// This info for the composed picture of a tiled image: the first stream is only one tile.
    fn composed_from(self, grid: (TileGrid, usize, usize)) -> Self {
        let (tile_grid, width, height) = grid;
        Self {
            width,
            height,
            tile_grid: Some(tile_grid),
            ..self
        }
    }
}

/// Parses `ffprobe -show_stream_groups` output into the tile grid, if the image has one.
fn parse_stream_groups(json: &str) -> Option<(TileGrid, usize, usize)> {
    let output: GroupProbeOutput = serde_json::from_str(json).ok()?;
    parse_tile_grid(&output.stream_groups)
}

fn stream_group_arguments(path: &Path) -> Vec<std::ffi::OsString> {
    let mut arguments: Vec<std::ffi::OsString> = [
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_stream_groups",
    ]
    .map(Into::into)
    .into();
    arguments.push(process::input_argument(path));
    arguments
}

pub(crate) fn probe_arguments(path: &Path) -> Vec<std::ffi::OsString> {
    let mut arguments: Vec<std::ffi::OsString> = [
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "v:0",
    ]
    .map(Into::into)
    .into();
    arguments.push(process::input_argument(path));
    arguments
}

pub fn probe_video(tools: &Tools, path: &Path) -> Result<VideoInfo, FfmpegError> {
    let mut command = process::command(&tools.ffprobe);
    command.args(probe_arguments(path));
    let stdout = process::run_captured(
        command,
        "ffprobe",
        PROBE_OUTPUT_CAPACITY,
        Control::with_timeout(PROBE_TIMEOUT),
    )?;
    let (info, may_be_tiled) = parse_probe_output(&String::from_utf8_lossy(&stdout))?;
    if !(may_be_tiled && info.is_still_image && supports_stream_groups(&tools.version)) {
        return Ok(info);
    }
    // A failed group query only means "not a grid": the plain probe is still valid.
    Ok(match probe_tile_grid(tools, path) {
        Some(grid) => info.composed_from(grid),
        None => info,
    })
}

fn probe_tile_grid(tools: &Tools, path: &Path) -> Option<(TileGrid, usize, usize)> {
    let mut command = process::command(&tools.ffprobe);
    command.args(stream_group_arguments(path));
    let stdout = process::run_captured(
        command,
        "ffprobe",
        PROBE_OUTPUT_CAPACITY,
        Control::with_timeout(PROBE_TIMEOUT),
    )
    .ok()?;
    parse_stream_groups(&String::from_utf8_lossy(&stdout))
}

fn film_grain_arguments(path: &Path) -> Vec<std::ffi::OsString> {
    let mut arguments: Vec<std::ffi::OsString> = [
        "-v",
        "error",
        "-read_intervals",
        "%+#1",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=side_data_list",
        "-export_side_data",
        "film_grain",
        "-print_format",
        "json",
    ]
    .map(Into::into)
    .into();
    arguments.push(process::input_argument(path));
    arguments
}

fn has_film_grain(json: &str) -> Result<bool, FfmpegError> {
    let output: FrameProbeOutput =
        serde_json::from_str(json).map_err(|e| FfmpegError::ProbeOutput(e.to_string()))?;
    Ok(output.frames.iter().any(|frame| {
        frame
            .side_data_list
            .iter()
            .any(|side| side.side_data_type.as_deref() == Some(FILM_GRAIN_PARAMETERS))
    }))
}

/// Whether the first decoded frame carries film-grain parameters (which extraction leaves
/// unapplied).
pub fn probe_film_grain(
    tools: &Tools,
    path: &Path,
    should_stop: &(dyn Fn() -> bool + Sync),
) -> Result<bool, FfmpegError> {
    let mut command = process::command(&tools.ffprobe);
    command.args(film_grain_arguments(path));
    let stdout = process::run_captured(
        command,
        "ffprobe",
        PROBE_OUTPUT_CAPACITY,
        Control {
            should_stop,
            timeout: PROBE_TIMEOUT,
        },
    )?;
    has_film_grain(&String::from_utf8_lossy(&stdout))
}

#[cfg(test)]
mod tests {
    use super::*;

    const H264_8BIT: &str = include_str!("../../tests/fixtures/ffprobe_h264_8bit.json");
    const HEVC_10BIT_PQ: &str = include_str!("../../tests/fixtures/ffprobe_hevc_10bit_pq.json");
    const AV1_FILM_GRAIN: &str = include_str!("../../tests/fixtures/ffprobe_av1_film_grain.json");
    const H264_INTERLACED: &str = include_str!("../../tests/fixtures/ffprobe_h264_interlaced.json");
    const H264_ROTATED: &str = include_str!("../../tests/fixtures/ffprobe_h264_rotated.json");
    const AVIF_STILL: &str = include_str!("../../tests/fixtures/ffprobe_avif_still.json");
    const HEIC_GRID: &str = include_str!("../../tests/fixtures/ffprobe_heic_grid.json");

    #[test]
    fn parses_h264_8bit() {
        let info = parse_probe(H264_8BIT).unwrap();
        assert_eq!(
            (info.codec.as_str(), info.width, info.height),
            ("h264", 1920, 1080)
        );
        assert_eq!(
            (info.pix_fmt.as_str(), info.bit_depth),
            ("yuv420p", Some(8))
        );
        assert_eq!(info.color_range, ColorRange::Limited);
        assert_eq!(info.color_transfer, None);
        assert_eq!(info.duration_seconds, Some(5.0));
        assert_eq!(info.frame_count, Some(120));
        assert!(!info.is_interlaced() && !info.is_still_image && !info.dolby_vision);
        assert_eq!(info.rotation_degrees, None);
        assert_eq!(info.sample_aspect_ratio.as_deref(), Some("1:1"));
    }

    #[test]
    fn only_motion_jpeg_is_a_block_codec() {
        let mut info = parse_probe(H264_8BIT).unwrap();
        assert!(!info.is_block_codec());
        info.codec = "mjpeg".to_owned();
        assert!(info.is_block_codec());
    }

    #[test]
    fn parses_hevc_10bit_pq() {
        let info = parse_probe(HEVC_10BIT_PQ).unwrap();
        assert_eq!(info.bit_depth, Some(10));
        assert_eq!(info.color_range, ColorRange::Limited);
        assert_eq!(info.color_transfer.as_deref(), Some("smpte2084"));
        assert_eq!(info.color_primaries.as_deref(), Some("bt2020"));
        assert_eq!(info.summary(), "hevc 10-bit tv smpte2084");
    }

    #[test]
    fn stream_without_duration_uses_container_duration() {
        let info = parse_probe(AV1_FILM_GRAIN).unwrap();
        assert_eq!(info.codec, "av1");
        assert_eq!(info.bit_depth, Some(10));
        assert_eq!(info.duration_seconds, Some(3.0));
        assert_eq!(info.frame_count, None);
        assert!(!info.is_still_image);
    }

    #[test]
    fn interlaced_stream_is_analyzed_per_field() {
        let info = parse_probe(H264_INTERLACED).unwrap();
        assert!(info.is_interlaced());
        assert_eq!(info.analysis_size(), (640, 180));
    }

    #[test]
    fn display_matrix_rotation_is_reported() {
        let info = parse_probe(H264_ROTATED).unwrap();
        assert_eq!(info.rotation_degrees, Some(90));
        assert_eq!((info.width, info.height), (1920, 1080));
    }

    #[test]
    fn single_frame_avif_is_a_still_image() {
        let info = parse_probe(AVIF_STILL).unwrap();
        assert!(info.is_still_image);
        assert_eq!(info.duration_seconds, None);
    }

    #[test]
    fn image2_demuxer_is_a_still_image_even_without_frame_count() {
        let json = r#"{"streams":[{"codec_name":"png","width":8,"height":8,"pix_fmt":"rgb24"}],
                       "format":{"format_name":"png_pipe"}}"#;
        assert!(parse_probe(json).unwrap().is_still_image);
    }

    #[test]
    fn dolby_vision_configuration_is_detected() {
        let json = r#"{"streams":[{"codec_name":"hevc","width":8,"height":8,"pix_fmt":"yuv420p10le",
            "side_data_list":[{"side_data_type":"DOVI configuration record","dv_profile":8}]}]}"#;
        assert!(parse_probe(json).unwrap().dolby_vision);
    }

    #[test]
    fn missing_stream_and_garbage_are_typed_errors() {
        assert!(matches!(
            parse_probe(r#"{"streams":[]}"#),
            Err(FfmpegError::NoVideoStream)
        ));
        assert!(matches!(
            parse_probe("not json"),
            Err(FfmpegError::ProbeOutput(_))
        ));
    }

    #[test]
    fn bit_depth_is_derived_from_pixel_format_names() {
        for (pix_fmt, depth) in [
            ("yuv420p", 8),
            ("yuvj420p", 8),
            ("yuv420p10le", 10),
            ("yuv444p12be", 12),
            ("yuv420p9le", 9),
            ("yuv444p16le", 16),
            ("gray", 8),
            ("gray10le", 10),
            ("gray16le", 16),
            ("nv12", 8),
            ("nv16", 8),
            ("nv20le", 10),
            ("p010le", 10),
            ("p016le", 16),
            ("p210le", 10),
            ("p212le", 12),
            ("p216le", 16),
            ("p410le", 10),
            ("p416le", 16),
            ("rgb24", 8),
            ("rgb48le", 16),
            ("rgba64be", 16),
            ("gbrp10le", 10),
            ("pal8", 8),
        ] {
            assert_eq!(bit_depth_from_pix_fmt(pix_fmt), Some(depth), "{pix_fmt}");
        }
    }

    #[test]
    fn float_and_irregular_pixel_formats_have_no_stated_depth() {
        for pix_fmt in ["grayf32le", "gbrpf32le", "gbrapf16be", "rgb565le", "p013le"] {
            assert_eq!(bit_depth_from_pix_fmt(pix_fmt), None, "{pix_fmt}");
        }
    }

    #[test]
    fn range_defaults_follow_pixel_format_conventions() {
        assert_eq!(resolve_range(None, "yuv420p"), ColorRange::Limited);
        assert_eq!(resolve_range(None, "yuvj420p"), ColorRange::Full);
        assert_eq!(resolve_range(None, "gray10le"), ColorRange::Full);
        assert_eq!(resolve_range(Some("pc"), "yuv420p"), ColorRange::Full);
        assert_eq!(resolve_range(Some("tv"), "gray"), ColorRange::Limited);
    }

    #[test]
    fn only_known_planar_y_formats_are_copied_verbatim() {
        for (pix_fmt, depth) in [
            ("yuv420p", 8),
            ("yuvj422p", 8),
            ("gray", 8),
            ("yuv420p10le", 10),
            ("yuv444p12le", 12),
            ("gray16le", 16),
            ("yuva420p10le", 10),
        ] {
            assert_eq!(planar_luma_depth(pix_fmt), Some(depth), "{pix_fmt}");
        }
        for converted in [
            "rgb24",
            "gbrp10le",
            "bgra",
            "pal8",
            "nv12",
            "p010le",
            "p210le",
            "nv20le",
            "grayf32le",
            "ya8",
            "yuv420p10be",
            "yuv420p9le",
            "yuv420p14le",
        ] {
            assert_eq!(planar_luma_depth(converted), None, "{converted}");
        }
    }

    #[test]
    fn film_grain_side_data_is_recognized() {
        let with_grain =
            r#"{"frames":[{"side_data_list":[{"side_data_type":"Film grain parameters"}]}]}"#;
        let without = r#"{"frames":[{"side_data_list":[{"side_data_type":"H.26[45] User Data Unregistered SEI message"}]}]}"#;
        assert!(has_film_grain(with_grain).unwrap());
        assert!(!has_film_grain(without).unwrap());
        assert!(!has_film_grain(r#"{"frames":[{}]}"#).unwrap());
    }

    fn tiled_info() -> VideoInfo {
        tiled_fixture_info()
    }

    #[test]
    fn tiled_image_reports_the_composed_size_and_its_tiling() {
        let info = tiled_info();
        assert_eq!((info.width, info.height), (1280, 720));
        let grid = info.tile_grid.expect("grid detected");
        assert_eq!((grid.tile_width, grid.tile_height), (512, 512));
        assert_eq!((grid.tiles.len(), grid.tile_count), (6, 6));
        assert_eq!(
            grid.tiles[5],
            TilePlacement {
                stream_index: 5,
                x: 1024,
                y: 512
            }
        );
        assert_eq!((grid.crop_x, grid.crop_y), (0, 0));
        assert_eq!(grid.to_string(), "tiled image (512x512 tiles)");
        assert!(info.is_still_image);
    }

    #[test]
    fn main_probe_alone_reports_one_tile_and_flags_heif_containers() {
        let (info, may_be_tiled) = parse_probe_output(HEIC_GRID).unwrap();
        assert_eq!((info.width, info.height, info.tile_grid), (512, 512, None));
        assert!(may_be_tiled);
        assert!(!parse_probe_output(H264_8BIT).unwrap().1);
    }

    #[test]
    fn plain_still_has_no_tile_grid() {
        assert_eq!(parse_probe(AVIF_STILL).unwrap().tile_grid, None);
        assert_eq!(parse_stream_groups(r#"{"stream_groups":[]}"#), None);
        assert_eq!(parse_stream_groups("not json"), None);
    }

    #[test]
    fn single_row_grid_takes_the_tile_width_from_the_offsets_and_height_from_the_coded_size() {
        let json = r#"{"stream_groups":[{"index":2,"type":"Tile Grid","disposition":{"default":1},
            "components":[{"nb_tiles":3,
            "coded_width":960,"coded_height":240,"width":900,"height":240,
            "subcomponents":[{"stream_index":0,"tile_horizontal_offset":0,"tile_vertical_offset":0},
            {"stream_index":1,"tile_horizontal_offset":320,"tile_vertical_offset":0},
            {"stream_index":2,"tile_horizontal_offset":640,"tile_vertical_offset":0}]}]}]}"#;
        let (grid, width, height) = parse_stream_groups(json).unwrap();
        assert_eq!((grid.tile_width, grid.tile_height), (320, 240));
        assert_eq!((width, height), (900, 240));
        let offsets: Vec<_> = grid.tiles.iter().map(|tile| (tile.x, tile.y)).collect();
        assert_eq!(offsets, [(0, 0), (320, 0), (640, 0)]);
    }

    #[test]
    fn only_the_default_group_holding_the_first_stream_counts() {
        let group = |default: u8, first_stream: usize| {
            format!(
                r#"{{"stream_groups":[{{"index":0,"type":"Tile Grid","disposition":{{"default":{default}}},
                "components":[{{"nb_tiles":1,"coded_width":64,"coded_height":64,"width":64,"height":64,
                "subcomponents":[{{"stream_index":{first_stream}}}]}}]}}]}}"#
            )
        };
        assert!(parse_stream_groups(&group(1, 0)).is_some());
        assert_eq!(parse_stream_groups(&group(0, 0)), None);
        assert_eq!(parse_stream_groups(&group(1, 3)), None);
    }

    #[test]
    fn stream_groups_are_queried_separately_and_only_from_ffmpeg_7() {
        let path = Path::new("a.avif");
        let main: Vec<_> = probe_arguments(path)
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(!main.contains(&"-show_stream_groups".to_owned()));
        let groups: Vec<_> = stream_group_arguments(path)
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(groups.contains(&"-show_stream_groups".to_owned()));

        let release = |major, minor| FfmpegVersion::Release { major, minor };
        assert!(!supports_stream_groups(&release(6, 1)));
        assert!(supports_stream_groups(&release(7, 0)));
        assert!(supports_stream_groups(&release(9, 1)));
        assert!(supports_stream_groups(&FfmpegVersion::Development));
    }
}
