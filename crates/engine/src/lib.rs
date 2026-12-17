//! File-level analysis shared by the command line and the desktop app: image versus ffmpeg
//! dispatch, video options, the verdict and the serializable per-file report.
//!
//! The crate performs no printing and owns no UI state; front ends format the results.

mod engine;
pub mod ffmpeg_setup;
mod present;
mod report;
mod settings;

pub use engine::{
    Engine, EngineConfig, ImageAnalysis, LocateFailure, Progress, VideoOptions, analyze_image,
    analyze_image_with,
};
pub use present::{AlignmentMarks, format_candidate, is_detail_insufficient};
pub use report::{FailureKind, FileReport, LetterboxReport, VideoReport};
pub use settings::{Settings, SettingsError};
pub use trures_still::StillChecks;
pub use trures_still::cancel::CancelToken;
pub use trures_still::checks::{AxisChecks, CandidateChecks, Checks, DescaleCurve, DescaleFit};
pub use trures_still::evidence::{AxisEvidence, EvidenceBasis, SourceEvidence};
pub use trures_still::joint_checks::{JointCandidateChecks, JointDescaleCurve, JointDescaleFit};
pub use trures_still::proportional::ProportionalReport;
pub use trures_still::verdict::Verdict;
