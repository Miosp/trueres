//! Still-image analysis on a decoded luma plane: the detector, the JPEG quantization refinement,
//! descale confirmation and the proportional reading, combined into a [`Verdict`].
//!
//! This crate performs no I/O; `trures-engine` adds decoding and video on top.

pub mod cancel;
pub mod checks;
pub mod evidence;
pub mod joint_checks;
pub mod proportional;
mod still;
pub mod verdict;

pub use cancel::CancelToken;
pub use evidence::{AxisEvidence, EvidenceBasis, SourceEvidence};
pub use still::{CrossCheck, StillChecks, StillOutcome, StillReading, analyze, analyze_still};
pub use verdict::Verdict;
