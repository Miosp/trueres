//! Tiled images (AVIF/HEIC grids) and black-bar stills end to end. Each test skips (with a
//! printed reason) when ffmpeg or the encoder it needs is not installed.

mod common;

use std::ffi::OsStr;
use std::path::Path;

use common::{
    SOURCE_SIZE, Scratch, TARGET_SIZE, best_sizes, color_fields, padded_fields, run_tool,
    skip_unavailable, tool_available, upscaled_fields, write_png,
};
use trures_core::Plane;
use trures_media::ffmpeg::analyze::{VideoAnalysis, VideoAnalysisConfig, analyze_video};
use trures_media::ffmpeg::locate::{Tools, locate_tools};
use trures_media::ffmpeg::probe::{probe_video, supports_stream_groups};
use trures_media::letterbox::autocrop_frame;
use trures_media::{Frame, load_image_bytes};

const GRID_TILES: &str = "2x2";
const GRID_TILE_SIZE: (usize, usize) = (TARGET_SIZE.0 / 2, TARGET_SIZE.1 / 2);
const HEIF_TILE_SIZE: &str = "512";
const BAR: usize = 80;

/// ffmpeg tools able to read tile grids, or `None` (with a printed reason) when this ffmpeg
/// predates stream groups.
fn grid_capable_tools() -> Option<Tools> {
    let tools = match locate_tools(None) {
        Ok(tools) => tools,
        Err(error) => {
            skip_unavailable("ffmpeg", &error.to_string());
            return None;
        }
    };
    if !supports_stream_groups(&tools.version) {
        eprintln!("skipping: ffmpeg {} cannot read tile grids", tools.version);
        return None;
    }
    Some(tools)
}

fn analyze_still(tools: &Tools, path: &Path) -> VideoAnalysis {
    let info = probe_video(tools, path).expect("probe");
    analyze_video(
        tools,
        &info,
        path,
        &VideoAnalysisConfig::default(),
        &|| false,
        |_, _| {},
    )
    .expect("analysis succeeds")
}

fn analysis_best(result: &VideoAnalysis) -> (Option<usize>, Option<usize>) {
    let size = |axis: &trures_core::AxisResult| axis.best.as_ref().map(|c| c.size);
    (size(&result.analysis.width), size(&result.analysis.height))
}

fn encode_avif_grid(dir: &Scratch, name: &str, fields: &[Plane; 3]) -> std::path::PathBuf {
    let png = dir.join(&format!("{name}.png"));
    let avif = dir.join(&format!("{name}.avif"));
    write_png(fields, &png);
    let arguments: [&OsStr; 10] = [
        "--grid".as_ref(),
        GRID_TILES.as_ref(),
        "-q".as_ref(),
        "100".as_ref(),
        "-y".as_ref(),
        "420".as_ref(),
        "--jobs".as_ref(),
        "all".as_ref(),
        png.as_os_str(),
        avif.as_os_str(),
    ];
    run_tool("avifenc", &arguments);
    avif
}

#[test]
fn upscaled_avif_grid_is_detected_and_tiled_note_is_reported() {
    if !tool_available("avifenc") {
        return;
    }
    let dir = Scratch::new("avif-grid-upscaled");
    let avif = encode_avif_grid(&dir, "upscaled", &upscaled_fields());
    let Some(tools) = grid_capable_tools() else {
        return;
    };
    let result = analyze_still(&tools, &avif);
    assert_eq!(
        analysis_best(&result),
        (Some(SOURCE_SIZE.0), Some(SOURCE_SIZE.1))
    );
    let grid = result.info.tile_grid.as_ref().expect("grid probed");
    assert_eq!((grid.tile_width, grid.tile_height), GRID_TILE_SIZE);
    assert_eq!((result.info.width, result.info.height), TARGET_SIZE);
    assert!(
        result
            .notes
            .iter()
            .any(|note| note == "tiled image (640x360 tiles)"),
        "{:?}",
        result.notes
    );
}

#[test]
fn native_avif_grid_has_no_best_candidate() {
    if !tool_available("avifenc") {
        return;
    }
    let dir = Scratch::new("avif-grid-native");
    let avif = encode_avif_grid(&dir, "native", &color_fields(TARGET_SIZE));
    let Some(tools) = grid_capable_tools() else {
        return;
    };
    let result = analyze_still(&tools, &avif);
    assert_eq!(analysis_best(&result), (None, None));
}

#[test]
fn heic_grid_with_cropped_edge_tiles_is_composed_at_the_picture_size() {
    if !tool_available("heif-enc") {
        return;
    }
    let dir = Scratch::new("heic-grid");
    let png = dir.join("upscaled.png");
    let heic = dir.join("upscaled.heic");
    write_png(&upscaled_fields(), &png);
    run_tool(
        "heif-enc",
        &[
            "-L".as_ref(),
            "--cut-tiles".as_ref(),
            HEIF_TILE_SIZE.as_ref(),
            png.as_os_str(),
            "-o".as_ref(),
            heic.as_os_str(),
        ],
    );
    let Some(tools) = grid_capable_tools() else {
        return;
    };
    let result = analyze_still(&tools, &heic);
    let grid = result.info.tile_grid.as_ref().expect("grid probed");
    assert_eq!((grid.tile_width, grid.tile_height), (512, 512));
    assert_eq!((result.info.width, result.info.height), TARGET_SIZE);
    assert_eq!(
        (result.analysis.width.length, result.analysis.height.length),
        TARGET_SIZE
    );
    assert_eq!(
        analysis_best(&result),
        (Some(SOURCE_SIZE.0), Some(SOURCE_SIZE.1))
    );
}

fn png_frame(fields: &[Plane; 3], dir: &Scratch) -> Frame {
    let path = dir.join("frame.png");
    write_png(fields, &path);
    load_image_bytes(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn letterboxed_still_matches_the_unpadded_source_size() {
    let dir = Scratch::new("letterbox-still");
    let upscaled = upscaled_fields();
    let canvas = (TARGET_SIZE.0, TARGET_SIZE.1 + 2 * BAR);
    let boxed = png_frame(&padded_fields(&upscaled, (0, BAR), canvas), &dir);
    let plain = png_frame(&upscaled, &dir);

    let (cropped, letterbox) = autocrop_frame(boxed);
    let letterbox = letterbox.expect("bars found");
    assert_eq!(cropped.luma, plain.luma, "content is recovered exactly");
    assert_eq!(best_sizes(&cropped.luma), best_sizes(&plain.luma));
    assert_eq!(
        best_sizes(&cropped.luma),
        (Some(SOURCE_SIZE.0), Some(SOURCE_SIZE.1))
    );
    assert_eq!(
        letterbox.full_frame_size(SOURCE_SIZE),
        (SOURCE_SIZE.0, SOURCE_SIZE.1 * canvas.1 / TARGET_SIZE.1)
    );
    assert!(
        cropped
            .meta
            .notes
            .iter()
            .any(|note| note.starts_with("letterbox cropped: 1280x720 content at (0, 80)"))
    );
}

#[test]
fn uncropped_bars_would_hide_the_upscale() {
    let dir = Scratch::new("letterbox-baseline");
    let canvas = (TARGET_SIZE.0 + 2 * BAR, TARGET_SIZE.1);
    let boxed = png_frame(&padded_fields(&upscaled_fields(), (BAR, 0), canvas), &dir);
    assert_ne!(
        best_sizes(&boxed.luma),
        (Some(SOURCE_SIZE.0), Some(SOURCE_SIZE.1)),
        "without autocrop the bars disturb the detection"
    );
    let (cropped, letterbox) = autocrop_frame(boxed);
    assert!(letterbox.is_some());
    assert_eq!(
        best_sizes(&cropped.luma),
        (Some(SOURCE_SIZE.0), Some(SOURCE_SIZE.1))
    );
}

#[test]
fn dark_picture_is_left_whole() {
    let dir = Scratch::new("dark-still");
    let dark = color_fields(TARGET_SIZE).map(|field| {
        let data = field.data().iter().map(|v| v * 0.04).collect();
        Plane::new(field.width(), field.height(), data).unwrap()
    });
    let frame = png_frame(&dark, &dir);
    let (cropped, letterbox) = autocrop_frame(frame.clone());
    assert!(letterbox.is_none());
    assert_eq!(cropped, frame);
}
