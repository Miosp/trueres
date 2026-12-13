//! End-to-end tests against a real ffmpeg. Each test skips (with a printed reason) when ffmpeg
//! or a required encoder is unavailable. Inputs are generated on the fly with lavfi.

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use tempfile::TempDir;
use trures_core::{DetectorParams, MirrorStatistic};
use trures_media::ffmpeg::FfmpegError;
use trures_media::ffmpeg::analyze::{
    FilmGrain, StopReason, VideoAnalysis, VideoAnalysisConfig, analyze_video,
};
use trures_media::ffmpeg::extract::extract_luma;
use trures_media::ffmpeg::locate::{Tools, locate_tools};
use trures_media::ffmpeg::probe::{probe_film_grain, probe_video};

const UPSCALED_SOURCE_SIZE: (usize, usize) = (1280, 720);
const SMALL_SOURCE_SIZE: (usize, usize) = (640, 360);
const NEVER_STOP: &(dyn Fn() -> bool + Sync) = &|| false;
const WHITE_LIMITED_TOLERANCE: f32 = 0.01;

fn tools() -> Option<&'static Tools> {
    static TOOLS: OnceLock<Option<Tools>> = OnceLock::new();
    TOOLS
        .get_or_init(|| match locate_tools(None) {
            Ok(tools) => Some(tools),
            Err(error) => {
                common::skip_unavailable("ffmpeg", &format!("ffmpeg integration tests: {error}"));
                None
            }
        })
        .as_ref()
}

fn has_encoder(tools: &Tools, name: &str) -> bool {
    let output = Command::new(&tools.ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .expect("run ffmpeg -encoders");
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .any(|line| line.split_whitespace().nth(1) == Some(name))
}

/// Fresh scratch directory per test, removed when dropped (also on a failing assertion).
/// The name includes spaces and non-ASCII on purpose.
struct Scratch(TempDir);

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Path {
        self.0.path()
    }
}

fn scratch(test: &str) -> Scratch {
    let dir = tempfile::Builder::new()
        .prefix(&format!("trures ffmpeg tests é日本 {test}-"))
        .tempdir()
        .expect("create scratch dir");
    Scratch(dir)
}

fn generate(tools: &Tools, output: &Path, source: &str, encode_args: &[&str]) {
    let status = Command::new(&tools.ffmpeg)
        .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-y"])
        .args(["-f", "lavfi", "-i", source])
        .args(encode_args)
        .arg(output)
        .stdin(Stdio::null())
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed generating {output:?}");
}

fn upscaled_mandelbrot(size: (usize, usize), target: (usize, usize), pix_fmt: &str) -> String {
    format!(
        "mandelbrot=size={}x{}:rate=24,scale={}:{}:flags=bicubic,format={pix_fmt}",
        size.0, size.1, target.0, target.1
    )
}

fn analyze(tools: &Tools, path: &Path, config: &VideoAnalysisConfig) -> VideoAnalysis {
    let info = probe_video(tools, path).expect("probe");
    analyze_video(tools, &info, path, config, &|| false, |_, _| {}).expect("analysis succeeds")
}

fn best_sizes(result: &VideoAnalysis) -> (Option<usize>, Option<usize>) {
    let size = |axis: &trures_core::AxisResult| axis.best.as_ref().map(|c| c.size);
    (size(&result.analysis.width), size(&result.analysis.height))
}

fn assert_detected(result: &VideoAnalysis, source: (usize, usize)) {
    assert_eq!(
        best_sizes(result),
        (Some(source.0), Some(source.1)),
        "stop {:?}, frames {}",
        result.stop_reason,
        result.frames_analyzed
    );
}

#[test]
fn detects_upscaled_h264_8bit() {
    let Some(tools) = tools() else { return };
    let dir = scratch("h264");
    let video = dir.join("upscaled.mp4");
    generate(
        tools,
        &video,
        &upscaled_mandelbrot(UPSCALED_SOURCE_SIZE, (1920, 1080), "yuv420p"),
        &["-t", "5", "-c:v", "libx264", "-crf", "18", "-g", "24"],
    );

    let info = probe_video(tools, &video).unwrap();
    assert_eq!(
        (info.width, info.height, info.bit_depth),
        (1920, 1080, Some(8))
    );

    let mut progress = Vec::new();
    let result = analyze_video(
        tools,
        &info,
        &video,
        &VideoAnalysisConfig::default(),
        &|| false,
        |frames, analysis| progress.push((frames, analysis.frames)),
    )
    .unwrap();
    assert_detected(&result, UPSCALED_SOURCE_SIZE);
    assert_eq!(
        progress,
        (1..=result.frames_analyzed)
            .map(|n| (n, n))
            .collect::<Vec<_>>(),
        "one update per analyzed frame"
    );
    assert!(result.frames_planned <= 5, "short clip gets few samples");
}

#[test]
fn detects_upscaled_hevc_10bit_and_reports_depth() {
    let Some(tools) = tools() else { return };
    let dir = scratch("hevc10");
    let video = dir.join("upscaled10.mp4");
    generate(
        tools,
        &video,
        &upscaled_mandelbrot(UPSCALED_SOURCE_SIZE, (1920, 1080), "yuv420p10le"),
        &[
            "-t",
            "5",
            "-c:v",
            "libx265",
            "-crf",
            "20",
            "-g",
            "24",
            "-pix_fmt",
            "yuv420p10le",
            "-x265-params",
            "log-level=error",
        ],
    );
    let result = analyze(tools, &video, &VideoAnalysisConfig::default());
    assert_eq!(result.info.bit_depth, Some(10));
    assert_eq!(result.info.codec, "hevc");
    assert_detected(&result, UPSCALED_SOURCE_SIZE);
}

#[test]
fn av1_film_grain_is_flagged_and_does_not_hide_the_upscale() {
    let Some(tools) = tools() else { return };
    if !has_encoder(tools, "libsvtav1") {
        eprintln!("skipping: libsvtav1 encoder not available");
        return;
    }
    let dir = scratch("av1grain");
    let video = dir.join("grain.mkv");
    generate(
        tools,
        &video,
        &upscaled_mandelbrot(UPSCALED_SOURCE_SIZE, (1920, 1080), "yuv420p"),
        &[
            "-t",
            "3",
            "-c:v",
            "libsvtav1",
            "-g",
            "24",
            "-svtav1-params",
            "film-grain=20",
            "-pix_fmt",
            "yuv420p10le",
        ],
    );
    assert!(probe_film_grain(tools, &video, NEVER_STOP).unwrap());
    let result = analyze(tools, &video, &VideoAnalysisConfig::default());
    assert_eq!(result.film_grain, FilmGrain::Present);
    assert!(result.notes.iter().any(|note| note.contains("film grain")));
    assert_detected(&result, UPSCALED_SOURCE_SIZE);
}

#[test]
fn native_resolution_video_has_no_best_candidate() {
    let Some(tools) = tools() else { return };
    let dir = scratch("native");
    let video = dir.join("native.mp4");
    generate(
        tools,
        &video,
        "mandelbrot=size=1920x1080:rate=24,format=yuv420p",
        &["-t", "5", "-c:v", "libx264", "-crf", "18", "-g", "24"],
    );
    let result = analyze(tools, &video, &VideoAnalysisConfig::default());
    assert_eq!(best_sizes(&result), (None, None));
    assert!(!result.analysis.is_upscaled());
}

const LETTERBOX_BAR: usize = 100;
const FULL_HD: (usize, usize) = (1920, 1080);

fn padded(source: &str, canvas: (usize, usize), offset: (usize, usize)) -> String {
    format!(
        "{source},pad={}:{}:{}:{}:black",
        canvas.0, canvas.1, offset.0, offset.1
    )
}

fn encode_h264(tools: &Tools, video: &Path, source: &str) {
    generate(
        tools,
        video,
        source,
        &["-t", "5", "-c:v", "libx264", "-crf", "18", "-g", "24"],
    );
}

#[test]
fn letterboxed_upscale_is_detected_on_the_content_and_scaled_back() {
    let Some(tools) = tools() else { return };
    let dir = scratch("letterbox");
    let video = dir.join("boxed.mp4");
    let source = upscaled_mandelbrot(UPSCALED_SOURCE_SIZE, FULL_HD, "yuv420p");
    let canvas = (FULL_HD.0, FULL_HD.1 + 2 * LETTERBOX_BAR);
    encode_h264(tools, &video, &padded(&source, canvas, (0, LETTERBOX_BAR)));

    let result = analyze(tools, &video, &VideoAnalysisConfig::default());
    assert_detected(&result, UPSCALED_SOURCE_SIZE);
    let letterbox = result.letterbox.expect("bars are cropped");
    assert_eq!(
        (letterbox.content.x, letterbox.content.y),
        (0, LETTERBOX_BAR)
    );
    assert_eq!((letterbox.content.width, letterbox.content.height), FULL_HD);
    assert_eq!(
        letterbox.full_frame_size(UPSCALED_SOURCE_SIZE),
        (
            UPSCALED_SOURCE_SIZE.0,
            UPSCALED_SOURCE_SIZE.1 * canvas.1 / FULL_HD.1
        )
    );
    assert!(
        result
            .notes
            .iter()
            .any(|note| note == "letterbox cropped: 1920x1080 content at (0, 100)"),
        "{:?}",
        result.notes
    );
}

/// Pooling frames of a letterboxed clip works the same with the weighted statistic.
#[test]
fn weighted_statistic_detects_a_letterboxed_upscale() {
    let Some(tools) = tools() else { return };
    let dir = scratch("letterbox-weighted");
    let video = dir.join("boxed.mp4");
    let source = upscaled_mandelbrot(UPSCALED_SOURCE_SIZE, FULL_HD, "yuv420p");
    let canvas = (FULL_HD.0, FULL_HD.1 + 2 * LETTERBOX_BAR);
    encode_h264(tools, &video, &padded(&source, canvas, (0, LETTERBOX_BAR)));

    let config = VideoAnalysisConfig {
        detector: DetectorParams::for_statistic(MirrorStatistic::Weighted),
        ..VideoAnalysisConfig::default()
    };
    let result = analyze(tools, &video, &config);
    assert_detected(&result, UPSCALED_SOURCE_SIZE);
    assert!(result.frames_analyzed > 1, "frames are pooled");
    assert_eq!(result.analysis.frames, result.frames_analyzed);
}

#[test]
fn pillarboxed_upscale_is_detected_on_the_content() {
    let Some(tools) = tools() else { return };
    let dir = scratch("pillarbox");
    let video = dir.join("pillar.mp4");
    let source = upscaled_mandelbrot(UPSCALED_SOURCE_SIZE, FULL_HD, "yuv420p");
    let canvas = (FULL_HD.0 + 2 * LETTERBOX_BAR, FULL_HD.1);
    encode_h264(tools, &video, &padded(&source, canvas, (LETTERBOX_BAR, 0)));
    let result = analyze(tools, &video, &VideoAnalysisConfig::default());
    assert_detected(&result, UPSCALED_SOURCE_SIZE);
    assert_eq!(
        result.letterbox.map(|bars| bars.content.x),
        Some(LETTERBOX_BAR)
    );
}

#[test]
fn dark_but_not_black_video_is_not_cropped() {
    let Some(tools) = tools() else { return };
    let dir = scratch("dark");
    let video = dir.join("dark.mp4");
    encode_h264(
        tools,
        &video,
        "testsrc2=size=1280x720:rate=24,lutyuv=y=val/6+16,format=yuv420p",
    );
    let result = analyze(tools, &video, &VideoAnalysisConfig::default());
    assert_eq!(result.letterbox, None);
    assert_eq!(
        (result.analysis.width.length, result.analysis.height.length),
        (1280, 720)
    );
}

#[test]
fn avif_still_is_decoded_through_ffmpeg() {
    let Some(tools) = tools() else { return };
    let encoder = ["libaom-av1", "libsvtav1"]
        .into_iter()
        .find(|name| has_encoder(tools, name));
    let Some(encoder) = encoder else {
        eprintln!("skipping: no AV1 encoder to make an AVIF still");
        return;
    };
    let dir = scratch("avif");
    let still = dir.join("still.avif");
    generate(
        tools,
        &still,
        &upscaled_mandelbrot(UPSCALED_SOURCE_SIZE, (1920, 1080), "yuv420p"),
        &["-frames:v", "1", "-c:v", encoder],
    );
    let info = probe_video(tools, &still).unwrap();
    assert!(info.is_still_image);
    let result = analyze(tools, &still, &VideoAnalysisConfig::default());
    assert_eq!(result.frames_analyzed, 1);
    assert_eq!(
        (result.analysis.width.length, result.analysis.height.length),
        (1920, 1080)
    );
    assert_detected(&result, UPSCALED_SOURCE_SIZE);
}

#[test]
fn stable_estimate_stops_a_long_video_early() {
    let Some(tools) = tools() else { return };
    let dir = scratch("early");
    let video = dir.join("long.mp4");
    generate(
        tools,
        &video,
        &upscaled_mandelbrot(SMALL_SOURCE_SIZE, (960, 540), "yuv420p"),
        &[
            "-t",
            "60",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-g",
            "12",
        ],
    );
    // A loaded test runner must not hit the time budget before the estimate settles.
    let config = VideoAnalysisConfig {
        time_budget: Duration::from_secs(120),
        ..VideoAnalysisConfig::default()
    };
    let result = analyze(tools, &video, &config);
    assert_detected(&result, SMALL_SOURCE_SIZE);
    assert_eq!(result.stop_reason, StopReason::Stable);
    assert!(result.frames_analyzed < result.frames_planned);
}

#[test]
fn interlaced_video_is_analyzed_per_field() {
    let Some(tools) = tools() else { return };
    let dir = scratch("interlaced");
    let video = dir.join("interlaced.mp4");
    generate(
        tools,
        &video,
        "mandelbrot=size=640x360:rate=25,interlace=scan=tff,format=yuv420p",
        &[
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-flags",
            "+ilme+ildct",
            "-x264-params",
            "tff=1",
        ],
    );
    let info = probe_video(tools, &video).unwrap();
    assert!(info.is_interlaced());
    let plane = extract_luma(tools, &info, &video, Some(0.5), NEVER_STOP).unwrap();
    assert_eq!((plane.width(), plane.height()), (640, 180));
}

#[test]
fn limited_range_white_and_black_map_to_unit_interval_ends() {
    let Some(tools) = tools() else { return };
    let dir = scratch("range");
    for (color, expected) in [("white", 1.0f32), ("black", 0.0)] {
        let video = dir.join(format!("{color}.mp4"));
        generate(
            tools,
            &video,
            &format!("color=c={color}:size=64x64:rate=2,format=yuv420p"),
            &["-t", "2", "-c:v", "libx264", "-g", "1"],
        );
        let info = probe_video(tools, &video).unwrap();
        let plane = extract_luma(tools, &info, &video, Some(0.5), NEVER_STOP).unwrap();
        let mean = plane.stats().mean as f32;
        assert!(
            (mean - expected).abs() < WHITE_LIMITED_TOLERANCE,
            "{color}: {mean}"
        );
    }
}

#[test]
fn a_video_frame_decodes_to_colour_at_the_requested_time() {
    let Some(tools) = tools() else { return };
    let dir = scratch("rgb-frame");
    let video = dir.join("clip.mp4");
    generate(
        tools,
        &video,
        "color=c=red:size=64x48:rate=2,format=yuv420p",
        &["-t", "2", "-c:v", "libx264", "-g", "1"],
    );
    let frame = trures_media::decode_rgb_frame(&video, Some(1.0), Some(tools), NEVER_STOP).unwrap();
    assert_eq!((frame.width, frame.height), (64, 48));
    let pixel = &frame.rgb[..3];
    assert!(
        pixel[0] > 200 && pixel[1] < 60 && pixel[2] < 60,
        "{pixel:?}"
    );
}

#[test]
fn unusual_file_names_work() {
    let Some(tools) = tools() else { return };
    let scratch_dir = scratch("names");
    let dir = scratch_dir.join("a b é日本 [x]");
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["-dash first.mp4", "colon: here.mp4", "ünï côdé 日本語.mp4"] {
        let video = dir.join(name);
        generate(
            tools,
            &video,
            "mandelbrot=size=320x180:rate=24,format=yuv420p",
            &["-t", "2", "-c:v", "libx264", "-g", "12"],
        );
        let info = probe_video(tools, &video).unwrap_or_else(|e| panic!("{name}: {e}"));
        extract_luma(tools, &info, &video, Some(0.5), NEVER_STOP)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn cancellation_stops_promptly() {
    let Some(tools) = tools() else { return };
    let dir = scratch("cancel");
    let video = dir.join("clip.mp4");
    generate(
        tools,
        &video,
        "mandelbrot=size=640x360:rate=24,format=yuv420p",
        &["-t", "10", "-c:v", "libx264", "-g", "12"],
    );
    let info = probe_video(tools, &video).unwrap();
    let started = Instant::now();
    let result = analyze_video(
        tools,
        &info,
        &video,
        &VideoAnalysisConfig::default(),
        &|| true,
        |_, _| {},
    );
    assert!(matches!(result, Err(FfmpegError::NoUsableFrames(_))));
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn non_video_file_reports_an_ffprobe_error() {
    let Some(tools) = tools() else { return };
    let dir = scratch("garbage");
    let file = dir.join("notes.txt");
    std::fs::write(&file, "this is not media").unwrap();
    assert!(probe_video(tools, &file).is_err());
}

/// Cost of the full 32-sample pass over a long 4K HEVC 10-bit file.
/// Run with: `TRURES_PERF_VIDEO=/path/to/4k.mp4 cargo test --release -p trures-media -- --ignored
/// --nocapture`.
#[test]
#[ignore = "needs a large 4K HEVC file; set TRURES_PERF_VIDEO"]
fn performance_of_the_full_sample_pass() {
    let Some(tools) = tools() else { return };
    let Some(video) = std::env::var_os("TRURES_PERF_VIDEO").map(PathBuf::from) else {
        eprintln!("skipping: TRURES_PERF_VIDEO not set");
        return;
    };
    let info = probe_video(tools, &video).unwrap();

    let single_started = Instant::now();
    let plane = extract_luma(tools, &info, &video, Some(30.0), NEVER_STOP).unwrap();
    eprintln!(
        "single extraction {}x{}: {:?}",
        plane.width(),
        plane.height(),
        single_started.elapsed()
    );

    let config = VideoAnalysisConfig {
        stop_when_stable: false,
        time_budget: Duration::from_secs(120),
        ..VideoAnalysisConfig::default()
    };
    let started = Instant::now();
    let result = analyze_video(tools, &info, &video, &config, &|| false, |_, _| {}).unwrap();
    eprintln!(
        "{} frames analyzed ({} sampled), parallelism {}: {:?}, best {:?}",
        result.frames_analyzed,
        result.frames_sampled,
        config.parallelism,
        started.elapsed(),
        best_sizes(&result)
    );
}
