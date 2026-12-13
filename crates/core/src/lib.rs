//! Analysis core for true-resolution detection.
//!
//! Pipeline: luma [`Plane`] -> 2D DCT-II ([`dct`]) -> per-axis mirror-antisymmetry
//! statistics accumulated over frames ([`detect`]) -> ranked source-size candidates.
//!
//! This crate performs no I/O.

mod block_grid;
pub mod crop;
pub mod dct;
mod detail;
pub mod detect;
pub mod plane;
pub mod proportional;
pub mod resample;
mod stats;
#[cfg(feature = "synth")]
pub mod synth;
mod weighted;

pub use crop::{
    BarTolerance, Letterbox, Rect, content_rect, content_rect_with, stable_content_rect,
};
pub use detect::{
    Analysis, Axis, AxisResult, Candidate, Decision, Detector, DetectorParams, InputCodec,
    MirrorStatistic, PairedDetector,
};
pub use plane::{Plane, PlaneError, PlaneStats};
pub use proportional::{
    Basis, ProportionalCandidate, ProportionalParams, ProportionalScan, ProportionalSource,
    Resolution,
};
