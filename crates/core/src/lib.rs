//! Analysis core for true-resolution detection.
//!
//! Pipeline: luma [`Plane`] -> 2D DCT-II ([`dct`]) -> per-axis mirror-antisymmetry
//! statistics accumulated over frames ([`detect`]) -> ranked source-size candidates.
//!
//! This crate performs no I/O.

mod block_grid;
pub mod crop;
pub mod dct;
pub mod descale;
mod detail;
pub mod detect;
pub mod jpeg_tables;
pub mod plane;
pub mod proportional;
pub mod quant_consistency;
pub mod resample;
mod stats;
#[cfg(feature = "synth")]
pub mod synth;
mod weighted;

pub use crop::{
    BarTolerance, Letterbox, Rect, content_rect, content_rect_with, stable_content_rect,
};
pub use descale::{
    AxisFitter, AxisVerification, CandidateFit, DEFAULT_CONFIRM_DIP_RATIO, DEFAULT_KERNELS,
    DEFAULT_MAX_CONFIRM_RELATIVE_ERROR, KernelCurve, SearchParams, Verification, descale,
    error_curve, round_trip, round_trip_unless, verify,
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
