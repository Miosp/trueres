//! Per-file scoring: what the detector found on each axis and how that compares to the truth.

use std::fmt::Display;
use std::path::Path;

use serde::Serialize;
use trures_core::detect::is_block_aligned;
use trures_core::{AxisResult, Basis, Candidate, Decision, DetectorParams};
use trures_dataset::ManifestEntry;
use trures_engine::{ImageAnalysis, StillChecks, analyze_image_with};

/// A found size this close to the truth counts as "within one" (crops round the true size).
const NEAR_TOLERANCE_PIXELS: usize = 1;

#[derive(Debug, Clone, Serialize)]
pub(super) struct AxisFinding {
    pub(super) length: usize,
    pub(super) best: Option<Candidate>,
    pub(super) decision: Option<Decision>,
    block_comb: bool,
    evaluable: bool,
    effective_detail: usize,
    detail_sufficient: bool,
    pub(super) candidates: Vec<Candidate>,
}

impl AxisFinding {
    /// The axis as the verdict reports it: `size` is the reported source size along it.
    fn reported(axis: &AxisResult, size: usize, block_sizes: &[usize]) -> Self {
        let own = axis.best.as_ref().filter(|best| best.size == size);
        let best = (size < axis.length).then(|| {
            own.cloned().unwrap_or_else(|| Candidate {
                size,
                score: axis.score_near(size).unwrap_or(0.0),
                block_aligned: is_block_aligned(size, axis.length, block_sizes),
            })
        });
        Self {
            decision: own.and(axis.decision),
            best,
            ..Self::from_axis(axis)
        }
    }

    fn from_axis(axis: &AxisResult) -> Self {
        Self {
            length: axis.length,
            best: axis.best.clone(),
            decision: axis.decision,
            block_comb: axis.block_comb,
            evaluable: axis.evaluable,
            effective_detail: axis.effective_detail,
            detail_sufficient: axis.detail_sufficient,
            candidates: axis.candidates.clone(),
        }
    }

    /// No `best` here says nothing: the axis is too soft for the statistic to work.
    fn too_soft_to_judge(&self) -> bool {
        self.best.is_none() && self.evaluable && !self.detail_sufficient
    }

    pub(super) fn best_size(&self) -> Option<usize> {
        self.best.as_ref().map(|candidate| candidate.size)
    }

    /// Found `truth` to within `tolerance`. An axis that was not upscaled (`truth` is its whole
    /// length) is found by reporting nothing.
    fn agrees_within(&self, truth: usize, tolerance: usize) -> bool {
        self.best_size().map_or(truth >= self.length, |size| {
            size.abs_diff(truth) <= tolerance
        })
    }

    fn agrees(&self, truth: usize) -> bool {
        self.agrees_within(truth, 0)
    }

    fn top_aligned_size(&self) -> Option<usize> {
        self.candidates
            .first()
            .filter(|candidate| candidate.block_aligned)
            .map(|candidate| candidate.size)
    }
}

/// What the detector concluded for one sample, relative to the ground truth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Outcome {
    /// Upscaled: both axes' `best` equal the truth. Native: no axis has a `best`.
    Correct,
    /// Upscaled, no exact match, but every axis either matches or declined to pick a `best`
    /// while its top candidate is the block-aligned true size (the codec-grid policy at work).
    Ambiguous,
    /// No axis reported a wrong size, and every axis without the true size was too soft for
    /// the statistic to work: the tool's own verdict is "undetermined" rather than a guess.
    /// Native samples land here when no axis has a `best` and some axis is too soft.
    InsufficientDetail,
    Wrong,
    /// The file could not be loaded or decoded.
    Error,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct FileResult {
    pub(super) entry: ManifestEntry,
    pub(super) width: Option<AxisFinding>,
    pub(super) height: Option<AxisFinding>,
    /// Which reading the verdict used; `None` when nothing was found upscaled.
    pub(super) basis: Option<Basis>,
    pub(super) outcome: Outcome,
    pub(super) error: Option<String>,
}

impl FileResult {
    fn scored(
        entry: ManifestEntry,
        width: AxisFinding,
        height: AxisFinding,
        basis: Option<Basis>,
    ) -> Self {
        Self {
            outcome: classify(&entry, &width, &height),
            width: Some(width),
            height: Some(height),
            basis,
            entry,
            error: None,
        }
    }

    fn failed(entry: ManifestEntry, error: &impl Display) -> Self {
        Self {
            entry,
            width: None,
            height: None,
            basis: None,
            outcome: Outcome::Error,
            error: Some(error.to_string()),
        }
    }

    /// Each axis' finding next to its true length; `None` for a native sample.
    fn axes_with_truth(&self) -> Option<[(Option<&AxisFinding>, usize); 2]> {
        let (true_width, true_height) = self.entry.true_size()?;
        Some([
            (self.width.as_ref(), true_width),
            (self.height.as_ref(), true_height),
        ])
    }

    /// An upscaled sample with some axis `best` that differs from the truth.
    pub(super) fn is_confidently_wrong(&self) -> bool {
        self.axes_with_truth().is_some_and(|axes| {
            axes.into_iter().any(|(finding, truth)| {
                finding.is_some_and(|finding| finding.best.is_some() && !finding.agrees(truth))
            })
        })
    }

    /// An upscaled sample whose every axis is right to within `NEAR_TOLERANCE_PIXELS`.
    pub(super) fn is_within_one(&self) -> bool {
        self.axes_with_truth().is_some_and(|axes| {
            axes.into_iter().all(|(finding, truth)| {
                finding.is_some_and(|finding| finding.agrees_within(truth, NEAR_TOLERANCE_PIXELS))
            })
        })
    }
}

pub(super) fn analyze_entry(
    dir: &Path,
    entry: ManifestEntry,
    params: &DetectorParams,
    checks: StillChecks,
) -> FileResult {
    let ImageAnalysis {
        analysis,
        resolution,
        ..
    } = match analyze_image_with(&dir.join(&entry.file), params, checks) {
        Ok(image) => image,
        Err(error) => return FileResult::failed(entry, &error),
    };
    let (source_width, source_height) = resolution.map_or(
        (analysis.width.length, analysis.height.length),
        |resolution| resolution.size(),
    );
    FileResult::scored(
        entry,
        AxisFinding::reported(&analysis.width, source_width, &params.block_sizes),
        AxisFinding::reported(&analysis.height, source_height, &params.block_sizes),
        resolution.map(|resolution| resolution.basis()),
    )
}

/// Upscaled samples need both axes to match the truth (or be honestly ambiguous); native
/// samples need no detection at all.
fn classify(entry: &ManifestEntry, width: &AxisFinding, height: &AxisFinding) -> Outcome {
    let Some((true_width, true_height)) = entry.true_size() else {
        return if width.best.is_some() || height.best.is_some() {
            Outcome::Wrong
        } else if width.too_soft_to_judge() || height.too_soft_to_judge() {
            Outcome::InsufficientDetail
        } else {
            Outcome::Correct
        };
    };
    let axes = [(width, true_width), (height, true_height)];
    if axes.iter().all(|&(axis, truth)| axis.agrees(truth)) {
        return Outcome::Correct;
    }
    let matches_or_ambiguous = |&(axis, truth): &(&AxisFinding, usize)| {
        axis.agrees(truth) || (axis.best.is_none() && axis.top_aligned_size() == Some(truth))
    };
    let matches_or_too_soft =
        |&(axis, truth): &(&AxisFinding, usize)| axis.agrees(truth) || axis.too_soft_to_judge();
    if axes.iter().all(matches_or_ambiguous) {
        Outcome::Ambiguous
    } else if axes.iter().all(matches_or_too_soft) {
        Outcome::InsufficientDetail
    } else {
        Outcome::Wrong
    }
}

#[cfg(test)]
pub(super) mod fixtures {
    use super::*;

    pub(in crate::bench) fn entry(
        degradation: &str,
        kernel: Option<&str>,
        scale: Option<f32>,
    ) -> ManifestEntry {
        let true_size = scale.map(|_| (640, 360));
        ManifestEntry {
            file: format!(
                "{degradation}_{}_{}.png",
                kernel.unwrap_or("n"),
                scale.unwrap_or(0.0)
            ),
            width: 1280,
            height: 720,
            true_width: true_size.map(|s| s.0),
            true_height: true_size.map(|s| s.1),
            kernel: kernel.map(str::to_owned),
            scale,
            degradation: degradation.to_owned(),
            source: "synth00".to_owned(),
            cell: None,
        }
    }

    pub(in crate::bench) fn candidate(size: usize, block_aligned: bool) -> Candidate {
        Candidate {
            size,
            score: 20.0,
            block_aligned,
        }
    }

    pub(in crate::bench) fn finding(length: usize, best: Option<usize>) -> AxisFinding {
        let best = best.map(|size| candidate(size, false));
        AxisFinding {
            length,
            candidates: best.iter().cloned().collect(),
            decision: best.as_ref().map(|_| Decision::Mirror),
            best,
            block_comb: false,
            evaluable: true,
            effective_detail: length,
            detail_sufficient: true,
        }
    }

    /// An axis with no `best` whose top candidate is block-aligned at `size`.
    pub(in crate::bench) fn ambiguous_finding(length: usize, size: usize) -> AxisFinding {
        AxisFinding {
            length,
            best: None,
            decision: None,
            candidates: vec![candidate(size, true)],
            block_comb: true,
            evaluable: true,
            effective_detail: length,
            detail_sufficient: true,
        }
    }

    /// An axis with no `best` that is too soft for the statistic to work.
    pub(in crate::bench) fn soft_finding(length: usize) -> AxisFinding {
        AxisFinding {
            detail_sufficient: false,
            effective_detail: length / 10,
            ..finding(length, None)
        }
    }

    pub(in crate::bench) fn result(
        entry: ManifestEntry,
        width: Option<usize>,
        height: Option<usize>,
    ) -> FileResult {
        let (width, height) = (finding(entry.width, width), finding(entry.height, height));
        FileResult::scored(entry, width, height, None)
    }

    pub(in crate::bench) fn result_of(
        entry: ManifestEntry,
        width: AxisFinding,
        height: AxisFinding,
    ) -> FileResult {
        FileResult::scored(entry, width, height, None)
    }

    pub(in crate::bench) fn failed(entry: ManifestEntry) -> FileResult {
        FileResult::failed(entry, &"decode error")
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::*;
    use super::*;

    fn outcome_of(entry: &ManifestEntry, width: AxisFinding, height: AxisFinding) -> Outcome {
        result_of(entry.clone(), width, height).outcome
    }

    #[test]
    fn an_axis_that_was_not_upscaled_is_found_by_staying_silent() {
        let mut anisotropic = entry("clean", Some("bilinear"), None);
        anisotropic.true_width = Some(640);
        anisotropic.true_height = Some(720);
        assert_eq!(
            result(anisotropic.clone(), Some(640), None).outcome,
            Outcome::Correct
        );
        let wrong = result(anisotropic, Some(640), Some(500));
        assert_eq!(wrong.outcome, Outcome::Wrong);
        assert!(wrong.is_confidently_wrong());
    }

    #[test]
    fn within_one_accepts_off_by_one_but_not_further() {
        let upscaled = entry("clean", Some("bilinear"), Some(2.0));
        let near = result(upscaled.clone(), Some(641), Some(360));
        assert!(near.is_within_one());
        assert_eq!(near.outcome, Outcome::Wrong);
        assert!(!result(upscaled.clone(), Some(642), Some(360)).is_within_one());
        assert!(!result(upscaled, None, Some(360)).is_within_one());
    }

    #[test]
    fn confidently_wrong_means_a_reported_size_that_differs_from_the_truth() {
        let upscaled = || entry("jpeg75", Some("bilinear"), Some(2.0));
        assert!(result(upscaled(), Some(639), Some(360)).is_confidently_wrong());
        assert!(result(upscaled(), Some(640), Some(300)).is_confidently_wrong());
        assert!(!result(upscaled(), Some(640), Some(360)).is_confidently_wrong());
        assert!(
            !result(upscaled(), None, Some(360)).is_confidently_wrong(),
            "silence is wrong but not confidently so"
        );
        let native = entry("jpeg75", None, None);
        assert!(!result(native, Some(500), None).is_confidently_wrong());
    }

    #[test]
    fn correctness_requires_both_axes_for_upscaled_and_none_for_native() {
        let upscaled = entry("clean", Some("bilinear"), Some(2.0));
        let outcome = |w, h| outcome_of(&upscaled, finding(1280, w), finding(720, h));
        assert_eq!(outcome(Some(640), Some(360)), Outcome::Correct);
        assert_eq!(outcome(Some(640), None), Outcome::Wrong);
        assert_eq!(outcome(Some(640), Some(361)), Outcome::Wrong);
        let native = entry("clean", None, None);
        let native_outcome = |w, h| outcome_of(&native, finding(1280, w), finding(720, h));
        assert_eq!(native_outcome(None, None), Outcome::Correct);
        assert_eq!(native_outcome(Some(640), None), Outcome::Wrong);
    }

    #[test]
    fn ambiguous_means_no_best_and_aligned_top_candidate_is_the_truth() {
        let upscaled = entry("jpeg75", Some("bilinear"), Some(2.0));
        let outcome = |width, height| outcome_of(&upscaled, width, height);
        assert_eq!(
            outcome(ambiguous_finding(1280, 640), ambiguous_finding(720, 360)),
            Outcome::Ambiguous
        );
        assert_eq!(
            outcome(ambiguous_finding(1280, 640), finding(720, Some(360))),
            Outcome::Ambiguous,
            "one axis exact, the other ambiguous"
        );
        assert_eq!(
            outcome(ambiguous_finding(1280, 640), finding(720, None)),
            Outcome::Wrong,
            "the other axis found nothing at all"
        );
        assert_eq!(
            outcome(ambiguous_finding(1280, 560), ambiguous_finding(720, 360)),
            Outcome::Wrong,
            "aligned candidate is not the truth"
        );
    }

    #[test]
    fn soft_axes_without_a_wrong_size_are_insufficient_detail() {
        let upscaled = entry("clean", Some("bilinear"), Some(2.0));
        let outcome = |width, height| outcome_of(&upscaled, width, height);
        assert_eq!(
            outcome(soft_finding(1280), soft_finding(720)),
            Outcome::InsufficientDetail
        );
        assert_eq!(
            outcome(finding(1280, Some(640)), soft_finding(720)),
            Outcome::InsufficientDetail,
            "one axis exact, the other too soft"
        );
        assert_eq!(
            outcome(soft_finding(1280), finding(720, None)),
            Outcome::Wrong,
            "an axis with enough detail found nothing"
        );
        assert_eq!(
            outcome(soft_finding(1280), finding(720, Some(300))),
            Outcome::Wrong,
            "a wrong size is never explained away"
        );
    }

    #[test]
    fn native_samples_split_into_correct_false_positive_and_insufficient() {
        let native = entry("clean", None, None);
        let outcome = |width, height| outcome_of(&native, width, height);
        assert_eq!(
            outcome(finding(1280, None), finding(720, None)),
            Outcome::Correct
        );
        assert_eq!(
            outcome(soft_finding(1280), finding(720, None)),
            Outcome::InsufficientDetail
        );
        assert_eq!(
            outcome(soft_finding(1280), finding(720, Some(360))),
            Outcome::Wrong
        );
    }
}
