//! Wording shared by every front end, so the same result reads the same everywhere.

use trures_core::{AxisResult, Candidate};

const ALIGNED_MARKER: &str = "*";

/// Whether block-aligned sizes carry a `*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignmentMarks {
    Show,
    Hide,
}

/// `1280 (61.2)`; in a candidate list, block-aligned sizes carry a `*`.
pub fn format_candidate(candidate: &Candidate, marks: AlignmentMarks) -> String {
    let marker = if marks == AlignmentMarks::Show && candidate.block_aligned {
        ALIGNED_MARKER
    } else {
        ""
    };
    format!("{}{marker} ({:.1})", candidate.size, candidate.score)
}

/// Only an axis that was measured, found no source size and lacks fine detail is "insufficient":
/// a found source size or a too-small axis needs no such warning.
pub fn is_detail_insufficient(axis: &AxisResult) -> bool {
    axis.evaluable && axis.best.is_none() && !axis.detail_sufficient
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_candidates_carry_a_marker_in_the_list_only() {
        let aligned = Candidate {
            size: 1440,
            score: 12.0,
            block_aligned: true,
        };
        assert_eq!(
            format_candidate(&aligned, AlignmentMarks::Show),
            "1440* (12.0)"
        );
        assert_eq!(
            format_candidate(&aligned, AlignmentMarks::Hide),
            "1440 (12.0)"
        );
    }
}
