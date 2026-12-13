//! Video and ffmpeg-only image decoding through the `ffmpeg` / `ffprobe` executables.
//!
//! FFmpeg is never linked: it runs as a subprocess, so any installed release works, no ABI
//! churn applies, and a GPL build does not affect this crate's license.

pub mod analyze;
pub mod archive;
pub mod download;
pub mod extract;
pub mod locate;
pub mod manifest;
pub mod probe;
mod process;
pub mod resolve;
mod sample;
pub mod store;
#[cfg(test)]
mod test_support;

use std::path::PathBuf;

use crate::ffmpeg::extract::MAX_FRAME_PIXELS;
use crate::ffmpeg::locate::MINIMUM_VERSION_LABEL;

#[derive(Debug, thiserror::Error)]
pub enum FfmpegError {
    #[error("{}", not_found_message(.searched))]
    NotFound { searched: Vec<PathBuf> },
    #[error("ffprobe not found next to {ffmpeg} or in the search locations")]
    ProbeToolMissing { ffmpeg: PathBuf },
    #[error("ffmpeg {found} is too old; version {MINIMUM_VERSION_LABEL} or newer is required")]
    TooOld { found: String },
    #[error("could not read an ffmpeg version from: {0}")]
    UnrecognizedVersion(String),
    #[error("failed to start {program}: {source}")]
    Spawn {
        program: PathBuf,
        source: std::io::Error,
    },
    #[error("{program} failed ({status}): {stderr}")]
    Failed {
        program: &'static str,
        status: String,
        stderr: String,
    },
    #[error("{program} did not finish within {seconds} s")]
    TimedOut { program: &'static str, seconds: u64 },
    #[error("cancelled")]
    Cancelled,
    #[error("unreadable ffprobe output: {0}")]
    ProbeOutput(String),
    #[error("no video stream found")]
    NoVideoStream,
    #[error("failed to read {program} output: {source}")]
    OutputRead {
        program: &'static str,
        source: std::io::Error,
    },
    #[error(
        "a {width}x{height} frame is larger than the supported maximum of {MAX_FRAME_PIXELS} pixels"
    )]
    FrameTooLarge { width: usize, height: usize },
    #[error("decoded frame has {actual} bytes, expected {expected}")]
    UnexpectedFrameSize { expected: usize, actual: usize },
    #[error("ffmpeg produced no frame at this position")]
    EmptyFrame,
    #[error("no usable frame could be decoded: {0}")]
    NoUsableFrames(String),
    #[error(transparent)]
    Plane(#[from] trures_core::PlaneError),
    #[error(transparent)]
    Detect(#[from] trures_core::detect::DetectError),
}

fn not_found_message(searched: &[PathBuf]) -> String {
    let locations = searched
        .iter()
        .map(|dir| dir.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "ffmpeg executable not found (searched: {locations}); \
         set {} to the path of an ffmpeg executable or its directory",
        locate::ENV_OVERRIDE
    )
}
