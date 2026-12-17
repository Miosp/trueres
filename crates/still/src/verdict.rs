//! The verdict: the one-line conclusion drawn from an analysis.

use std::fmt;

use trures_core::{Analysis, AxisResult, Basis};

use crate::evidence::SourceEvidence;
use crate::proportional::ProportionalReport;

const NO_UPSCALING: &str = "no upscaling detected";
const TOO_SMALL: &str = "undetermined (image too small or flat)";
const LOW_DETAIL: &str = "undetermined: not enough fine detail";
const BLOCK_GRID: &str = "undetermined: codec block grid; possible upscale from";

/// The one-line conclusion drawn from an [`Analysis`].
///
/// Variants are listed in precedence order: a found source size beats a block-grid hint, which
/// beats "too soft to judge", which beats "too small to judge".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Upscaled {
        width: usize,
        height: usize,
    },
    /// The detector found a source size that neither the descale error nor the JPEG quantization
    /// cells corroborate. Only produced by [`Verdict::with_evidence`].
    LikelyUpscaled {
        width: usize,
        height: usize,
    },
    /// A block-aligned peak inside a codec comb: possibly a real upscale, but the grid explains
    /// it equally well.
    BlockGridUndetermined {
        width: usize,
        height: usize,
    },
    /// An axis was measured but carries too little fine detail for the mirror statistic.
    LowDetail {
        effective_width: usize,
        effective_height: usize,
    },
    TooSmall,
    NoUpscaling,
}

impl Verdict {
    /// The verdict on a still: the proportional source when the reading rests on one scale
    /// factor, otherwise the per-axis analysis, downgraded when the evidence does not confirm it.
    pub fn of_still(
        analysis: &Analysis,
        proportional: Option<&ProportionalReport>,
        basis: Option<Basis>,
        evidence: Option<&SourceEvidence>,
    ) -> Self {
        let proportional_source = proportional
            .and_then(|report| report.source)
            .filter(|_| basis == Some(Basis::Proportional));
        let verdict = match proportional_source {
            Some(source) => Self::Upscaled {
                width: source.width,
                height: source.height,
            },
            None => Self::of(analysis),
        };
        verdict.with_evidence(evidence)
    }

    /// Downgrades a found source size to [`Verdict::LikelyUpscaled`] when the evidence gathered
    /// for it does not confirm every upscaled axis. Without evidence the verdict stands.
    pub fn with_evidence(self, evidence: Option<&SourceEvidence>) -> Self {
        match (self, evidence) {
            (Self::Upscaled { width, height }, Some(evidence)) if !evidence.is_confirmed() => {
                Self::LikelyUpscaled { width, height }
            }
            _ => self,
        }
    }

    pub fn of(analysis: &Analysis) -> Self {
        let [width, height] = [&analysis.width, &analysis.height];
        let source_size = |axis: &AxisResult| axis.best.as_ref().map_or(axis.length, |c| c.size);
        if analysis.is_upscaled() {
            return Self::Upscaled {
                width: source_size(width),
                height: source_size(height),
            };
        }
        let comb_size = |axis: &AxisResult| axis.comb_candidate().unwrap_or(axis.length);
        if width.comb_candidate().or(height.comb_candidate()).is_some() {
            return Self::BlockGridUndetermined {
                width: comb_size(width),
                height: comb_size(height),
            };
        }
        if [width, height]
            .iter()
            .any(|axis| axis.evaluable && !axis.detail_sufficient)
        {
            return Self::LowDetail {
                effective_width: width.effective_detail,
                effective_height: height.effective_detail,
            };
        }
        if !width.evaluable || !height.evaluable {
            return Self::TooSmall;
        }
        Self::NoUpscaling
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Upscaled { width, height } => write!(f, "upscaled from {width}x{height}"),
            Self::LikelyUpscaled { width, height } => {
                write!(f, "likely upscaled from {width}x{height}")
            }
            Self::BlockGridUndetermined { width, height } => {
                write!(f, "{BLOCK_GRID} {width}x{height}")
            }
            Self::LowDetail {
                effective_width,
                effective_height,
            } => write!(
                f,
                "{LOW_DETAIL} (effective detail about {effective_width}x{effective_height})"
            ),
            Self::TooSmall => f.write_str(TOO_SMALL),
            Self::NoUpscaling => f.write_str(NO_UPSCALING),
        }
    }
}

#[cfg(test)]
mod tests {
    use trures_core::{Axis, Candidate, Decision};

    use super::*;

    fn candidate(size: usize, score: f32, block_aligned: bool) -> Candidate {
        Candidate {
            size,
            score,
            block_aligned,
        }
    }

    fn axis(
        axis: Axis,
        length: usize,
        candidates: Vec<Candidate>,
        best: Option<usize>,
    ) -> AxisResult {
        let best = best.map(|size| candidates.iter().find(|c| c.size == size).unwrap().clone());
        AxisResult {
            axis,
            length,
            candidates,
            decision: best.as_ref().map(|_| Decision::Mirror),
            best,
            block_comb: false,
            evaluable: true,
            effective_detail: length,
            edge_sharpness: 0.0,
            flat_share: 0.0,
            detail_sufficient: true,
            first_index: 0,
            scores: Vec::new(),
            power_profile_log10: Vec::new(),
        }
    }

    fn comb_axis(axis_kind: Axis, length: usize, top: Candidate) -> AxisResult {
        AxisResult {
            block_comb: true,
            ..axis(axis_kind, length, vec![top], None)
        }
    }

    fn soft_axis(axis_kind: Axis, length: usize, effective_detail: usize) -> AxisResult {
        AxisResult {
            effective_detail,
            detail_sufficient: false,
            ..axis(axis_kind, length, Vec::new(), None)
        }
    }

    fn verdict_text(width: AxisResult, height: AxisResult) -> String {
        Verdict::of(&Analysis {
            width,
            height,
            frames: 1,
        })
        .to_string()
    }

    #[test]
    fn uses_full_length_for_axis_without_best() {
        let width = axis(
            Axis::Horizontal,
            1920,
            vec![candidate(960, 30.0, false)],
            Some(960),
        );
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        assert_eq!(verdict_text(width, height), "upscaled from 960x1080");
    }

    #[test]
    fn reports_native_content() {
        let width = axis(Axis::Horizontal, 1920, Vec::new(), None);
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        assert_eq!(verdict_text(width, height), NO_UPSCALING);
    }

    #[test]
    fn flags_unevaluable_axis_as_undetermined() {
        let width = AxisResult {
            evaluable: false,
            ..axis(Axis::Horizontal, 8, Vec::new(), None)
        };
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        assert_eq!(
            verdict_text(width, height),
            "undetermined (image too small or flat)"
        );
    }

    #[test]
    fn names_block_grid_candidates() {
        let width = comb_axis(Axis::Horizontal, 1920, candidate(1680, 40.0, true));
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        assert_eq!(
            verdict_text(width, height),
            "undetermined: codec block grid; possible upscale from 1680x1080"
        );
    }

    #[test]
    fn block_grid_verdict_uses_each_axis_candidate() {
        let width = comb_axis(Axis::Horizontal, 1920, candidate(1680, 40.0, true));
        let height = comb_axis(Axis::Vertical, 1080, candidate(945, 30.0, true));
        assert!(verdict_text(width, height).ends_with("from 1680x945"));
    }

    #[test]
    fn upscale_verdict_beats_block_grid_hint() {
        let width = axis(
            Axis::Horizontal,
            1920,
            vec![candidate(960, 30.0, false)],
            Some(960),
        );
        let height = comb_axis(Axis::Vertical, 1080, candidate(945, 30.0, true));
        assert_eq!(verdict_text(width, height), "upscaled from 960x1080");
    }

    #[test]
    fn aligned_candidate_without_comb_is_not_a_block_grid_hint() {
        let width = axis(
            Axis::Horizontal,
            1920,
            vec![candidate(1680, 40.0, true)],
            None,
        );
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        assert_eq!(verdict_text(width, height), NO_UPSCALING);
    }

    #[test]
    fn names_effective_detail_when_too_soft_to_judge() {
        let width = soft_axis(Axis::Horizontal, 1920, 700);
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        assert_eq!(
            verdict_text(width, height),
            "undetermined: not enough fine detail (effective detail about 700x1080)"
        );
    }

    #[test]
    fn upscale_and_block_grid_verdicts_beat_low_detail() {
        let soft = soft_axis(Axis::Horizontal, 1920, 700);
        let upscaled = axis(
            Axis::Vertical,
            1080,
            vec![candidate(720, 58.0, false)],
            Some(720),
        );
        assert_eq!(
            verdict_text(soft.clone(), upscaled),
            "upscaled from 1920x720"
        );
        let comb = comb_axis(Axis::Vertical, 1080, candidate(945, 30.0, true));
        assert!(verdict_text(soft, comb).starts_with("undetermined: codec block grid"));
    }

    #[test]
    fn low_detail_verdict_beats_too_small() {
        let unevaluable = AxisResult {
            evaluable: false,
            ..axis(Axis::Horizontal, 8, Vec::new(), None)
        };
        let soft = soft_axis(Axis::Vertical, 1080, 300);
        assert!(verdict_text(unevaluable, soft).contains("not enough fine detail"));
    }

    fn evidence(basis: crate::evidence::EvidenceBasis) -> SourceEvidence {
        SourceEvidence {
            width: Some(crate::evidence::AxisEvidence {
                size: 640,
                basis,
                kernel: None,
                refined_size: None,
            }),
            height: None,
        }
    }

    #[test]
    fn unconfirmed_evidence_downgrades_an_upscale_to_likely() {
        use crate::evidence::EvidenceBasis::{Descale, Unconfirmed};
        let upscaled = Verdict::Upscaled {
            width: 640,
            height: 360,
        };
        assert_eq!(upscaled.with_evidence(None), upscaled);
        assert_eq!(upscaled.with_evidence(Some(&evidence(Descale))), upscaled);
        let likely = upscaled.with_evidence(Some(&evidence(Unconfirmed)));
        assert_eq!(likely.to_string(), "likely upscaled from 640x360");
        assert_eq!(
            Verdict::NoUpscaling.with_evidence(Some(&evidence(Unconfirmed))),
            Verdict::NoUpscaling
        );
    }
}
