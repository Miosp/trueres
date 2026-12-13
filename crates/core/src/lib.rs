//! Analysis core for true-resolution detection.
//!
//! Pipeline: luma [`Plane`] -> 2D DCT-II ([`dct`]) -> per-axis mirror-antisymmetry
//! statistics accumulated over frames ([`detect`]) -> ranked source-size candidates.
//!
//! This crate performs no I/O.

pub mod crop;
pub mod dct;
pub mod plane;
pub mod resample;
#[cfg(feature = "synth")]
pub mod synth;

pub use crop::{
    BarTolerance, Letterbox, Rect, content_rect, content_rect_with, stable_content_rect,
};
pub use plane::{Plane, PlaneError, PlaneStats};
