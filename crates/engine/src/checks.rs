//! Every check, side by side, for a human who makes the final call: the candidate sizes both
//! mirror statistics point at, and for each of them how the descale fit and (on JPEG) the
//! quantization test judge it.

use serde::Serialize;

use crate::cancel::CancelToken;

use crate::evidence::QuantTesters;
use trures_core::descale::{AxisFitter, DEFAULT_KERNELS, SearchParams, error_curve};
use trures_core::detect::is_block_aligned;
use trures_core::quant_consistency::{Consistency, QuantConsistency, reaches_subthreshold_floor};
use trures_core::resample::Kernel;
use trures_core::{Analysis, Axis, AxisResult, DetectorParams, MirrorStatistic, Plane};

/// Strongest peaks taken from each statistic.
const PEAKS_PER_STATISTIC: usize = 5;
/// Peaks this close (in samples) are one candidate.
const MERGE_DISTANCE: usize = 1;
pub(crate) const CURVE_LINES: usize = 64;
const CURVE_MIN_SIZE: usize = 64;
const CURVE_SHORTEST_SPAN_DIVISOR: usize = 4;
/// Evenly spaced sizes of the curve, before the sizes around candidates are added.
const CURVE_COARSE_SIZES: usize = 80;
/// Sizes added on each side of a candidate so its sharp dip is never stepped over.
const CURVE_CANDIDATE_MARGIN: usize = 2;
pub(crate) const FALLBACK_CURVE_KERNEL: Kernel = Kernel::MITCHELL;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Checks {
    pub width: AxisChecks,
    pub height: AxisChecks,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AxisChecks {
    /// Current size of the analyzed content along this axis.
    pub length: usize,
    pub candidates: Vec<CandidateChecks>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub descale_curve: Option<DescaleCurve>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CandidateChecks {
    pub size: usize,
    /// Strongest classic mirror score within one sample of `size`.
    pub classic_score: Option<f32>,
    pub weighted_score: Option<f32>,
    pub block_aligned: bool,
    /// Absent for the current size, which has nothing to descale.
    pub descale: Option<DescaleFit>,
    /// Only JPEG input is tested; `None` for other input and for sizes the test cannot judge.
    pub jpeg_consistent: Option<bool>,
    /// RMS distance, in quantizer steps, from the descaled-and-upscaled image to the stored cells.
    pub jpeg_violation: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DescaleFit {
    pub kernel: String,
    /// Reconstruction error as a share of the image's detail; near 0 is an exact fit.
    pub relative_error: f32,
    /// How many times smaller the error is than at the neighbouring sizes.
    pub dip_ratio: f32,
}

/// Relative descale error against source size, for one kernel.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DescaleCurve {
    pub kernel: String,
    pub sizes: Vec<usize>,
    pub relative_errors: Vec<f32>,
}

/// What the checks need from the analysis of one frame (or of all frames of a video).
pub(crate) struct CheckInputs<'a> {
    pub luma: &'a Plane,
    /// The analysis that decided the suggestion, with the detector parameters that produced it.
    pub primary: &'a Analysis,
    pub primary_params: &'a DetectorParams,
    pub companion: &'a Analysis,
    /// The JPEG quantization testers, when the input is a JPEG.
    pub testers: Option<&'a QuantTesters<'a>>,
    pub cancel: &'a CancelToken,
}

impl Checks {
    /// `None` when `inputs.cancel` fired; it is checked between axes and between candidates.
    pub(crate) fn compute(inputs: &CheckInputs) -> Option<Self> {
        let jpeg = |axis| inputs.testers?.axis(axis);
        Some(Self {
            width: AxisChecks::compute(inputs, Axis::Horizontal, jpeg(Axis::Horizontal))?,
            height: AxisChecks::compute(inputs, Axis::Vertical, jpeg(Axis::Vertical))?,
        })
    }
}

impl AxisChecks {
    fn compute(inputs: &CheckInputs, axis: Axis, jpeg: Option<&QuantConsistency>) -> Option<Self> {
        if inputs.cancel.is_cancelled() {
            return None;
        }
        let (primary, companion) = match axis {
            Axis::Horizontal => (&inputs.primary.width, &inputs.companion.width),
            Axis::Vertical => (&inputs.primary.height, &inputs.companion.height),
        };
        let (classic, weighted) = match inputs.primary_params.statistic {
            MirrorStatistic::Classic => (primary, companion),
            MirrorStatistic::Weighted => (companion, primary),
        };
        let params = inputs.primary_params;
        let peaks = |result: &AxisResult| {
            result
                .top_peaks(PEAKS_PER_STATISTIC)
                .into_iter()
                .map(|(size, _)| size)
                .collect::<Vec<_>>()
        };
        let suggested: Vec<usize> = primary.best.iter().map(|best| best.size).collect();
        let sizes = merge_sizes(&[
            suggested,
            peaks(classic),
            peaks(weighted),
            vec![primary.length],
        ]);

        // The default search settings are the ones the dip-ratio threshold was calibrated with.
        let search = SearchParams {
            refine_fractional: false,
            ..SearchParams::default()
        };
        let fitter = AxisFitter::new(inputs.luma, axis, search);
        let mut fits: Vec<Option<DescaleFit>> = Vec::with_capacity(sizes.len());
        for &size in &sizes {
            if inputs.cancel.is_cancelled() {
                return None;
            }
            fits.push(fitter.fit(size, &DEFAULT_KERNELS).map(|fit| DescaleFit {
                kernel: fit.kernel.to_string(),
                relative_error: fit.relative_error as f32,
                dip_ratio: fit.dip_ratio as f32,
            }));
        }
        if inputs.cancel.is_cancelled() {
            return None;
        }
        let verdicts = jpeg.map(|tester| {
            assess_worthwhile(tester, &sizes, primary, params, suggested_size(primary))
        });

        let candidates: Vec<CandidateChecks> = sizes
            .iter()
            .zip(fits)
            .enumerate()
            .map(|(index, (&size, descale))| {
                let verdict = verdicts.as_ref().and_then(|all| all[index]);
                CandidateChecks {
                    size,
                    classic_score: classic.score_near(size),
                    weighted_score: weighted.score_near(size),
                    block_aligned: is_block_aligned(size, primary.length, &params.block_sizes),
                    descale,
                    jpeg_consistent: verdict.map(|verdict| verdict.consistent),
                    jpeg_violation: verdict.map(|verdict| verdict.violation as f32),
                }
            })
            .collect();

        let curve_kernel = curve_kernel(&candidates, primary.best.as_ref().map(|best| best.size));
        let descale_curve = descale_curve(inputs.luma, axis, &sizes, curve_kernel);
        Some(Self {
            length: primary.length,
            candidates,
            descale_curve,
        })
    }
}

fn suggested_size(axis: &AxisResult) -> Option<usize> {
    axis.best.as_ref().map(|best| best.size)
}

/// Quantization verdicts for the sizes whose mirror score reaches the sub-threshold floor, the
/// same bar the refinement applies, and for the suggestion; other sizes get `None`. Sizes the
/// refinement already assessed cost nothing, because the tester remembers them.
fn assess_worthwhile(
    tester: &QuantConsistency,
    sizes: &[usize],
    axis: &AxisResult,
    params: &DetectorParams,
    suggested: Option<usize>,
) -> Vec<Option<Consistency>> {
    let worthwhile: Vec<usize> = sizes
        .iter()
        .copied()
        .filter(|&size| Some(size) == suggested || reaches_subthreshold_floor(axis, size, params))
        .collect();
    let mut verdicts = tester.assess_all(&worthwhile).into_iter();
    sizes
        .iter()
        .map(|size| {
            worthwhile
                .contains(size)
                .then(|| verdicts.next().flatten())
                .flatten()
        })
        .collect()
}

/// The kernel of the suggested candidate's fit, else of the first candidate that has one.
fn curve_kernel(candidates: &[CandidateChecks], suggested: Option<usize>) -> Kernel {
    let by_suggestion = candidates
        .iter()
        .filter(|candidate| Some(candidate.size) == suggested);
    by_suggestion
        .chain(candidates)
        .find_map(|candidate| candidate.descale.as_ref())
        .and_then(|fit| fit.kernel.parse().ok())
        .unwrap_or(FALLBACK_CURVE_KERNEL)
}

fn descale_curve(
    luma: &Plane,
    axis: Axis,
    candidates: &[usize],
    kernel: Kernel,
) -> Option<DescaleCurve> {
    let length = match axis {
        Axis::Horizontal => luma.width(),
        Axis::Vertical => luma.height(),
    };
    let sizes = curve_sizes(length, candidates);
    if sizes.is_empty() {
        return None;
    }
    let errors = error_curve(luma, axis, &sizes, kernel, CURVE_LINES);
    Some(DescaleCurve {
        kernel: kernel.to_string(),
        relative_errors: errors.into_iter().map(|error| error as f32).collect(),
        sizes,
    })
}

/// Merges ranked lists of sizes into one: lists are read round-robin by rank, so the first of
/// each leads, and a size within [`MERGE_DISTANCE`] of one already kept is dropped.
fn merge_sizes(ranked: &[Vec<usize>]) -> Vec<usize> {
    let depth = ranked.iter().map(Vec::len).max().unwrap_or(0);
    let mut kept: Vec<usize> = Vec::new();
    for rank in 0..depth {
        for size in ranked.iter().filter_map(|list| list.get(rank)) {
            if kept
                .iter()
                .all(|&other| other.abs_diff(*size) > MERGE_DISTANCE)
            {
                kept.push(*size);
            }
        }
    }
    kept
}

/// Sizes at which to measure the descale error of an axis of `length` samples: an even spread
/// over `max(length / 4, 64) .. length`, plus the neighbourhood of every candidate. The last
/// size is `length - 1`: a fit with as many unknowns as samples proves nothing.
pub(crate) fn curve_sizes(length: usize, candidates: &[usize]) -> Vec<usize> {
    let first = (length / CURVE_SHORTEST_SPAN_DIVISOR).max(CURVE_MIN_SIZE);
    let last = length.saturating_sub(1);
    if first >= last {
        return Vec::new();
    }
    let step = (last - first).div_ceil(CURVE_COARSE_SIZES).max(1);
    let near_candidates = candidates.iter().flat_map(|&candidate| {
        candidate.saturating_sub(CURVE_CANDIDATE_MARGIN)..=candidate + CURVE_CANDIDATE_MARGIN
    });
    let mut sizes: Vec<usize> = (first..=last)
        .step_by(step)
        .chain(std::iter::once(last))
        .chain(near_candidates)
        .filter(|size| (first..=last).contains(size))
        .collect();
    sizes.sort_unstable();
    sizes.dedup();
    sizes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merging_interleaves_lists_by_rank_and_drops_neighbours() {
        let merged = merge_sizes(&[
            vec![1280],
            vec![1281, 960, 640],
            vec![960, 1279, 500],
            vec![1920],
        ]);
        assert_eq!(merged, [1280, 960, 1920, 640, 500]);
    }

    #[test]
    fn merging_nothing_gives_nothing() {
        assert!(merge_sizes(&[vec![], vec![]]).is_empty());
    }

    #[test]
    fn merging_keeps_sizes_two_apart() {
        assert_eq!(merge_sizes(&[vec![100, 102, 101]]), [100, 102]);
    }

    #[test]
    fn the_curve_covers_the_range_within_budget_and_never_skips_a_candidate() {
        let sizes = curve_sizes(1080, &[720, 541]);
        assert_eq!(sizes.first(), Some(&270));
        assert_eq!(sizes.last(), Some(&1079));
        assert!(sizes.len() <= 120, "{}", sizes.len());
        assert!(sizes.windows(2).all(|pair| pair[0] < pair[1]));
        for around in (720 - 2..=720 + 2).chain(541 - 2..=541 + 2) {
            assert!(sizes.contains(&around), "{around}");
        }
    }

    #[test]
    fn the_curve_starts_at_sixty_four_samples_on_short_axes() {
        let sizes = curve_sizes(200, &[]);
        assert_eq!(sizes.first(), Some(&CURVE_MIN_SIZE));
        assert_eq!(sizes.last(), Some(&199));
    }

    #[test]
    fn an_axis_too_short_for_a_curve_has_none() {
        assert!(curve_sizes(64, &[]).is_empty());
        assert!(curve_sizes(0, &[]).is_empty());
    }

    #[test]
    fn candidates_outside_the_curve_range_are_ignored() {
        let sizes = curve_sizes(1000, &[10, 5000]);
        assert!(sizes.iter().all(|size| (250..1000).contains(size)));
    }

    fn candidate(size: usize, kernel: Option<&str>) -> CandidateChecks {
        CandidateChecks {
            size,
            classic_score: None,
            weighted_score: None,
            block_aligned: false,
            descale: kernel.map(|kernel| DescaleFit {
                kernel: kernel.to_owned(),
                relative_error: 0.1,
                dip_ratio: 5.0,
            }),
            jpeg_consistent: None,
            jpeg_violation: None,
        }
    }

    #[test]
    fn the_curve_uses_the_suggestions_kernel_then_any_then_mitchell() {
        let candidates = [
            candidate(600, Some("bilinear")),
            candidate(700, Some("lanczos3")),
        ];
        assert_eq!(curve_kernel(&candidates, Some(700)), Kernel::LANCZOS3);
        assert_eq!(curve_kernel(&candidates, None), Kernel::Bilinear);
        assert_eq!(curve_kernel(&[candidate(1, None)], None), Kernel::MITCHELL);
    }

    use trures_core::quant_consistency::{ConsistencyParams, QuantTable, to_code_domain};
    use trures_core::{Candidate, Decision};

    fn axis_with_scores(length: usize, scores: &[(usize, f32)]) -> AxisResult {
        let first_index = scores.iter().map(|&(size, _)| size).min().unwrap();
        let last = scores.iter().map(|&(size, _)| size).max().unwrap();
        let mut dense = vec![0.0; last - first_index + 1];
        for &(size, score) in scores {
            dense[size - first_index] = score;
        }
        AxisResult {
            axis: Axis::Vertical,
            length,
            candidates: Vec::new(),
            best: None::<Candidate>,
            decision: None::<Decision>,
            block_comb: false,
            evaluable: true,
            effective_detail: length,
            edge_sharpness: 0.0,
            flat_share: 0.0,
            detail_sufficient: true,
            first_index,
            scores: dense,
            power_profile_log10: Vec::new(),
        }
    }

    #[test]
    fn jpeg_verdicts_are_mapped_back_to_their_sizes_and_skip_weak_ones() {
        const LENGTH: usize = 480;
        const FLAT_TABLE: QuantTable = [4; 64];
        let params = DetectorParams::default();
        const STRONG: f32 = 1000.0;
        // 300 and 120 clear the floor, 210 does not, 301 is the suggestion.
        let axis = axis_with_scores(
            LENGTH,
            &[(120, STRONG), (210, 0.0), (300, STRONG), (301, 0.0)],
        );
        let codes = to_code_domain(&Plane::new(64, LENGTH, vec![0.5; 64 * LENGTH]).unwrap());
        let tester = QuantConsistency::new(
            &codes,
            &FLAT_TABLE,
            Axis::Vertical,
            ConsistencyParams::default(),
        )
        .unwrap();
        let sizes = [300, 210, 120, 301];
        let verdicts = assess_worthwhile(&tester, &sizes, &axis, &params, Some(301));
        let direct = tester.assess_all(&sizes);
        assert_eq!(verdicts.len(), sizes.len());
        assert_eq!(verdicts[0], direct[0]);
        assert_eq!(verdicts[1], None);
        assert!(direct[1].is_some(), "the skipped size was testable");
        assert_eq!(verdicts[2], direct[2]);
        assert_eq!(verdicts[3], direct[3]);
    }

    #[test]
    fn block_alignment_follows_the_tile_sizes_the_detection_used() {
        const TILE: usize = 48;
        const TILED_SIZE: usize = 10;
        let (width, height) = (160, 120);
        let data = (0..width * height)
            .map(|i| ((i * 7919) % 251) as f32 / 251.0)
            .collect();
        let luma = Plane::new(width, height, data).unwrap();
        let cancel = CancelToken::new();
        let aligned_with = |block_sizes: Vec<usize>| {
            let params = DetectorParams {
                block_sizes,
                ..DetectorParams::default()
            };
            let mut pair = trures_core::PairedDetector::new(width, height, params.clone());
            pair.add_frame(&luma).unwrap();
            let mut primary = pair.primary().analysis().unwrap();
            primary.width.best = Some(Candidate {
                size: TILED_SIZE,
                score: 1.0,
                block_aligned: false,
            });
            let companion = pair.companion().unwrap().analysis().unwrap();
            let checks = Checks::compute(&CheckInputs {
                luma: &luma,
                primary: &primary,
                primary_params: &params,
                companion: &companion,
                testers: None,
                cancel: &cancel,
            })
            .unwrap();
            checks
                .width
                .candidates
                .iter()
                .find(|candidate| candidate.size == TILED_SIZE)
                .map(|candidate| candidate.block_aligned)
        };
        assert_eq!(aligned_with(vec![8, TILE]), Some(true));
        assert_eq!(aligned_with(vec![8]), Some(false));
    }

    #[test]
    fn a_cancelled_token_stops_the_checks() {
        let luma = Plane::new(64, 64, vec![0.5; 64 * 64]).unwrap();
        let params = DetectorParams::default();
        let mut pair = trures_core::PairedDetector::new(64, 64, params.clone());
        pair.add_frame(&luma).unwrap();
        let (primary, companion) = (
            pair.primary().analysis().unwrap(),
            pair.companion().unwrap().analysis().unwrap(),
        );
        let cancel = CancelToken::new();
        cancel.cancel();
        let inputs = CheckInputs {
            luma: &luma,
            primary: &primary,
            primary_params: &params,
            companion: &companion,
            testers: None,
            cancel: &cancel,
        };
        assert!(Checks::compute(&inputs).is_none());
    }
}
