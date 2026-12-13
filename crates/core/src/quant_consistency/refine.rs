//! Applies the consistency test to a detected axis: keeps, replaces or leaves its source size.

use super::{Consistency, QuantConsistency, harmonic_candidates};
use crate::block_grid::{is_harmonic_position, subthreshold_floor};
use crate::detect::{AxisResult, Candidate, Decision, DetectorParams};

/// Sizes this close are the two integers around one fractional harmonic position.
const SAME_HARMONIC_SPAN: usize = 1;

/// True when `size` is within one block of a comb harmonic `j * length / 8`, where the codec's
/// grid mimics an upscale and the descale error dip cannot tell the two apart.
pub fn is_comb_harmonic(size: usize, length: usize) -> bool {
    is_harmonic_position(size, length)
}

/// Sizes worth testing on an axis: the comb harmonics whose mirror score reaches the
/// sub-threshold floor. Empty means the test has nothing to say about this axis.
pub fn harmonic_sizes_to_test(axis: &AxisResult, detector: &DetectorParams) -> Vec<usize> {
    harmonic_candidates(axis.length)
        .into_iter()
        .filter(|&size| reaches_subthreshold_floor(axis, size, detector))
        .collect()
}

/// True when the mirror score at `size` reaches the sub-threshold floor, the bar a size must
/// clear to be worth the quantization test.
pub fn reaches_subthreshold_floor(
    axis: &AxisResult,
    size: usize,
    detector: &DetectorParams,
) -> bool {
    mirror_score(axis, size).is_some_and(|score| score >= subthreshold_floor(detector.threshold))
}

/// The axis's current source size, if it found one.
pub fn current_size(axis: &AxisResult) -> Option<usize> {
    axis.best
        .as_ref()
        .map(|best| best.size)
        .filter(|&size| size < axis.length)
}

/// Revises an axis with the quantization test by these rules:
///
/// - the current best is consistent: keep it (and its decision) and stop;
/// - it is not (or there is none) and a tested harmonic is: take the smallest consistent size,
///   the two integers around a fractional harmonic counting as one with the higher mirror score
///   winning, and mark the decision [`Decision::QuantConsistent`]. Every size above the truth
///   also fits the cells, so the smallest is the one that is evidence of the source;
/// - nothing is consistent: leave the axis as it is. Inconsistency alone never lowers confidence,
///   because smooth or noisy content makes the test uninformative.
///
/// Returns the consistency verdict of the final best size when it was found consistent.
pub fn refine_axis(
    axis: &mut AxisResult,
    tester: &QuantConsistency,
    detector: &DetectorParams,
) -> Option<Consistency> {
    let current = current_size(axis);
    if let Some(verdict) = current
        .and_then(|size| tester.assess(size))
        .filter(|verdict| verdict.consistent)
    {
        return Some(verdict);
    }
    let sizes = harmonic_sizes_to_test(axis, detector);
    let consistent: Vec<(usize, Consistency)> = sizes
        .iter()
        .copied()
        .zip(tester.assess_all(&sizes))
        .filter_map(|(size, verdict)| verdict.filter(|v| v.consistent).map(|v| (size, v)))
        .collect();
    let &(smallest, _) = consistent.iter().min_by_key(|&&(size, _)| size)?;
    let &(size, verdict) = consistent
        .iter()
        .filter(|&&(size, _)| size - smallest <= SAME_HARMONIC_SPAN)
        .max_by(|a, b| mirror_or_lowest(axis, a.0).total_cmp(&mirror_or_lowest(axis, b.0)))
        .expect("the smallest size is in its own group");
    axis.best = Some(Candidate {
        size,
        score: mirror_or_lowest(axis, size),
        block_aligned: is_harmonic_position(size, axis.length),
    });
    axis.decision = Some(Decision::QuantConsistent);
    Some(verdict)
}

fn mirror_score(axis: &AxisResult, size: usize) -> Option<f32> {
    let offset = size.checked_sub(axis.first_index)?;
    axis.scores.get(offset).copied()
}

fn mirror_or_lowest(axis: &AxisResult, size: usize) -> f32 {
    mirror_score(axis, size).unwrap_or(f32::NEG_INFINITY)
}
