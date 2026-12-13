//! File-level analysis shared by the command line and the desktop app: image versus ffmpeg
//! dispatch, video options, the verdict and the serializable per-file report.
//!
//! The crate performs no printing and owns no UI state; front ends format the results.

mod cancel;
mod checks;
mod engine;
mod evidence;
pub mod ffmpeg_setup;
mod joint_checks;
mod present;
mod proportional;
mod report;
mod settings;
mod verdict;

pub use cancel::CancelToken;
pub use checks::{AxisChecks, CandidateChecks, Checks, DescaleCurve, DescaleFit};
pub use engine::{
    Engine, EngineConfig, ImageAnalysis, LocateFailure, Progress, StillChecks, VideoOptions,
    analyze_image, analyze_image_with,
};
pub use evidence::{AxisEvidence, EvidenceBasis, SourceEvidence};
pub use joint_checks::{JointCandidateChecks, JointDescaleCurve, JointDescaleFit};
pub use present::{AlignmentMarks, format_candidate, is_detail_insufficient};
pub use proportional::ProportionalReport;
pub use report::{FailureKind, FileReport, LetterboxReport, VideoReport};
pub use settings::{Settings, SettingsError};
pub use verdict::Verdict;
