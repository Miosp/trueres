//! Helpers shared by the integration tests that encode their own inputs with external tools.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use image::{ImageBuffer, Rgb};
use tempfile::TempDir;
use trures_core::detect::analyze_plane;
use trures_core::resample::{Kernel, resize};
use trures_core::synth::natural_field;
use trures_core::{DetectorParams, Plane};

pub const SOURCE_SIZE: (usize, usize) = (640, 360);
pub const TARGET_SIZE: (usize, usize) = (1280, 720);
const NATURAL_BETA: f32 = 2.0;
const CHANNEL_SEEDS: [u64; 3] = [11, 12, 13];
const U8_MAX: f32 = 255.0;

/// Fresh directory under the system temp dir, removed when dropped.
pub struct Scratch(TempDir);

impl Scratch {
    pub fn new(test: &str) -> Self {
        let dir = tempfile::Builder::new()
            .prefix(&format!("trures-{test}-"))
            .tempdir()
            .expect("create scratch dir");
        Self(dir)
    }

    pub fn join(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }
}

/// Comma-separated tools whose absence must fail the tests instead of skipping them (set in CI).
const REQUIRED_TOOLS_VAR: &str = "TRURES_REQUIRE_TEST_TOOLS";

/// Skips the calling test with a printed reason, or fails it when `tool` is listed as required.
pub fn skip_unavailable(tool: &str, reason: &str) {
    let required = std::env::var(REQUIRED_TOOLS_VAR)
        .is_ok_and(|list| list.split(',').any(|name| name.trim() == tool));
    assert!(
        !required,
        "{tool} is required by {REQUIRED_TOOLS_VAR} but unusable: {reason}"
    );
    eprintln!("skipping: {reason}");
}

/// True when `program` runs; otherwise the calling test is skipped (or failed, if required).
pub fn tool_available(program: &str) -> bool {
    let found = Command::new(program)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if !found {
        skip_unavailable(program, &format!("{program} is not installed"));
    }
    found
}

/// Runs `program`, panicking with its name when it fails.
pub fn run_tool(program: &str, arguments: &[&std::ffi::OsStr]) {
    let status = Command::new(program)
        .args(arguments)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap_or_else(|error| panic!("run {program}: {error}"));
    assert!(status.success(), "{program} failed");
}

/// Three independent natural channels, so the picture is a real color image.
pub fn color_fields(size: (usize, usize)) -> [Plane; 3] {
    CHANNEL_SEEDS.map(|seed| natural_field(size.0, size.1, NATURAL_BETA, seed))
}

/// `SOURCE_SIZE` fields upscaled to `TARGET_SIZE`.
pub fn upscaled_fields() -> [Plane; 3] {
    color_fields(SOURCE_SIZE).map(|field| {
        resize(
            &field,
            TARGET_SIZE.0,
            TARGET_SIZE.1,
            Kernel::Lanczos { taps: 3 },
        )
    })
}

/// Surrounds each field with black bars.
pub fn padded_fields(
    fields: &[Plane; 3],
    left_top: (usize, usize),
    canvas: (usize, usize),
) -> [Plane; 3] {
    fields.each_ref().map(|field| {
        let data = (0..canvas.1)
            .flat_map(|y| {
                (0..canvas.0).map(move |x| {
                    let inside = x >= left_top.0
                        && x < left_top.0 + field.width()
                        && y >= left_top.1
                        && y < left_top.1 + field.height();
                    if inside {
                        field.get(x - left_top.0, y - left_top.1)
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        Plane::new(canvas.0, canvas.1, data).expect("valid canvas")
    })
}

pub fn write_png(fields: &[Plane; 3], path: &Path) {
    let (width, height) = (fields[0].width(), fields[0].height());
    let code = |plane: &Plane, x: u32, y: u32| {
        (plane.get(x as usize, y as usize).clamp(0.0, 1.0) * U8_MAX).round() as u8
    };
    ImageBuffer::<Rgb<u8>, _>::from_fn(width as u32, height as u32, |x, y| {
        Rgb([
            code(&fields[0], x, y),
            code(&fields[1], x, y),
            code(&fields[2], x, y),
        ])
    })
    .save(path)
    .expect("write png");
}

/// Best source size per axis, `None` where the detector is not convinced.
pub fn best_sizes(luma: &Plane) -> (Option<usize>, Option<usize>) {
    let analysis = analyze_plane(luma, DetectorParams::default());
    let size = |axis: &trures_core::AxisResult| axis.best.as_ref().map(|c| c.size);
    (size(&analysis.width), size(&analysis.height))
}
