//! Aspect-ratio-locked detection.
//!
//! Almost every upscale keeps the picture's aspect ratio, so the source of a `W x H` frame is
//! one unknown, the scale factor `s`, rather than two unrelated sides. [`scan`] walks `s` over a
//! fine grid and pools the two axes' mirror scores at `(W / s, H / s)` into one joint score
//! (Stouffer's `(z_w + z_h) / √2`): two axes that each fall short of the per-axis threshold can
//! clear the joint one together. [`resolve`] then turns the per-axis results and the scan into
//! one source size, preferring the proportional reading and keeping the per-axis one only when
//! the evidence clearly says the axes were scaled differently.
//!
//! Each side is rounded on its own by real encoders (to nearest, down, up or to even), so every
//! axis is read as the strongest score within that rounding of `L / s`. Rounding to a multiple
//! of 8 moves a side up to 7 samples; only two sizes found on their own axes are matched that
//! loosely, because a window that wide lets noise peaks pass for mirrors.

use serde::Serialize;
use std::fmt;

use crate::detect::{Analysis, Axis, AxisResult};

/// Scan step, in samples of the longer source side.
const GRID_STEP: f64 = 0.5;
/// How far a stored source side may sit from the exact `L / s`: up to one sample of rounding,
/// plus up to a quarter sample between the scan grid and the exact factor.
const ROUNDING_TOLERANCE: f64 = 1.25;
/// Encoders that keep sides on a macroblock multiple round them to it.
const BLOCK_ROUNDING: usize = 8;
/// A codec block grid puts a peak, a few samples wide, at every `j · L / 8`.
const BLOCK_HARMONICS: usize = 8;
/// On a block-comb axis, a hypothesis this close to a grid harmonic is not scored: the grid
/// peak and its shoulders would pass for a mirror on both axes at once. The weighted statistic's
/// grid peaks reach about 6 samples to each side.
const HARMONIC_GUARD: f64 = 8.0;
/// The scan stops at this factor: an upscale larger than about 6x leaves too little spectrum to
/// mirror (the detector's detail gate assumes the same bound), and the lowest frequencies hold
/// content structure that would pass for weak mirrors on both axes.
const MAX_SCAN_SCALE: f64 = 6.0;
/// A joint maximum must beat its neighbours this many grid steps to each side (one sample).
const PEAK_NEIGHBOURHOOD_STEPS: usize = 2;
/// Joint maxima reported, strongest first.
const MAX_CANDIDATES: usize = 5;

/// Thresholds of the proportional reading, in the robust units of the mirror statistic.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ProportionalParams {
    /// Joint score from which a proportional source is reported when no axis found one alone.
    pub threshold: f32,
    /// Both axes must reach this score for a joint maximum to count: pooling is meant for two
    /// weak axes, not for one strong artefact next to noise.
    pub axis_floor: f32,
    /// Score at which an axis is taken to show the mirror the other axis predicts.
    pub support: f32,
    /// Below this score, an axis with enough detail shows no mirror where the proportional
    /// source would put it, which is the sign of an axis left at its native size.
    pub native_ceiling: f32,
}

/// One scale factor and the source size it implies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ProportionalCandidate {
    /// Vertical upscale factor; the horizontal one is the same unless the frame stores
    /// non-square pixels (see [`ProportionalScan::stretch`]).
    pub scale: f64,
    pub width: usize,
    pub height: usize,
    /// `(width_score + height_score) / √2`.
    pub joint_score: f32,
    /// Strongest score within rounding of the exact width.
    pub width_score: f32,
    pub height_score: f32,
}

/// The joint score along the scale factor for one aspect hypothesis.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProportionalScan {
    /// Horizontal upscale factor divided by the vertical one: 1 when the source and the frame
    /// share their pixel aspect, `1 / SAR` for a square-pixel source stored anamorphically.
    pub stretch: f64,
    /// Strongest joint maxima, strongest first, whether or not they reach the threshold.
    pub candidates: Vec<ProportionalCandidate>,
    /// Every scored grid point, by rising source size, for plotting the joint score.
    #[serde(skip)]
    pub profile: Vec<ProportionalCandidate>,
}

/// Which reading decided the reported source size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// One scale factor for both axes.
    Proportional,
    /// The axes were found to be scaled differently and are reported as the per-axis results.
    PerAxis,
}

impl fmt::Display for Basis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Proportional => "proportional",
            Self::PerAxis => "per-axis",
        })
    }
}

/// A source size that one scale factor explains.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ProportionalSource {
    /// Vertical upscale factor, frame height over source height.
    pub scale: f64,
    pub width: usize,
    pub height: usize,
    /// The joint score at this size; `None` when a side lies outside the evaluated sizes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub joint_score: Option<f32>,
    /// The axis whose size follows from the aspect ratio rather than from its own peak.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inferred: Option<Axis>,
}

/// The reported source size and the reading it came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Resolution {
    Proportional(ProportionalSource),
    /// The axes were scaled differently; an axis that was not upscaled keeps its length.
    PerAxis {
        width: usize,
        height: usize,
    },
}

impl Resolution {
    pub fn basis(&self) -> Basis {
        match self {
            Self::Proportional(_) => Basis::Proportional,
            Self::PerAxis { .. } => Basis::PerAxis,
        }
    }

    /// Source `(width, height)`.
    pub fn size(&self) -> (usize, usize) {
        match *self {
            Self::Proportional(source) => (source.width, source.height),
            Self::PerAxis { width, height } => (width, height),
        }
    }
}

/// `(width, height)` from a size on `axis` and the size on the other axis.
fn sized(axis: Axis, size: usize, other: usize) -> (usize, usize) {
    match axis {
        Axis::Horizontal => (size, other),
        Axis::Vertical => (other, size),
    }
}

/// Stouffer's pooling of two standardized scores.
fn joint(width_score: f32, height_score: f32) -> f32 {
    (width_score + height_score) / std::f32::consts::SQRT_2
}

/// Which encoder roundings of a side to allow for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rounding {
    /// To nearest, down, up or to even.
    Fine,
    /// Also to a multiple of [`BLOCK_ROUNDING`].
    Block,
}

/// Integer sizes a side of exact length `target` can have been stored at.
fn rounding_positions(target: f64, rounding: Rounding) -> impl Iterator<Item = usize> {
    let fine = (target - ROUNDING_TOLERANCE).ceil().max(0.0) as usize
        ..=(target + ROUNDING_TOLERANCE).floor().max(0.0) as usize;
    let block_below = (target.max(0.0) as usize) / BLOCK_ROUNDING * BLOCK_ROUNDING;
    let outside_fine = fine.clone();
    let block_rounded = [block_below, block_below + BLOCK_ROUNDING]
        .into_iter()
        .filter(move |size| rounding == Rounding::Block && !outside_fine.contains(size));
    fine.chain(block_rounded)
}

fn near_block_harmonic(axis: &AxisResult, target: f64) -> bool {
    let period = axis.length as f64 / BLOCK_HARMONICS as f64;
    let harmonic = (target / period).round();
    (1.0..BLOCK_HARMONICS as f64).contains(&harmonic)
        && (target - harmonic * period).abs() <= HARMONIC_GUARD
}

/// Strongest score at the sizes a side of exact length `target` can have been stored at, and
/// that size. `None` when one of them lies outside the evaluated sizes or, on a block-comb axis,
/// when `target` sits on a grid harmonic.
fn window_peak(axis: &AxisResult, target: f64, rounding: Rounding) -> Option<(f32, usize)> {
    if axis.block_comb && near_block_harmonic(axis, target) {
        return None;
    }
    let last = axis.first_index + axis.scores.len().checked_sub(1)?;
    let mut peak: Option<(f32, usize)> = None;
    for size in rounding_positions(target, rounding) {
        if !(axis.first_index..=last).contains(&size) {
            return None;
        }
        let score = axis.scores[size - axis.first_index];
        if peak.is_none_or(|(best, _)| score > best) {
            peak = Some((score, size));
        }
    }
    peak
}

/// Exact source sides `(width, height)` at vertical factor `scale`.
fn exact_source(width_len: usize, height_len: usize, scale: f64, stretch: f64) -> (f64, f64) {
    (
        width_len as f64 / (scale * stretch),
        height_len as f64 / scale,
    )
}

/// The joint score along the scale factor, for frames whose source had the pixel aspect implied
/// by `stretch` (1 for an ordinary proportional upscale). Empty when an axis was not evaluable.
pub fn scan(width: &AxisResult, height: &AxisResult, stretch: f64) -> ProportionalScan {
    let points = scan_points(width, height, stretch);
    let joint_scores: Vec<f32> = points.iter().map(|point| point.joint_score).collect();
    let mut candidates: Vec<ProportionalCandidate> = joint_maxima(&joint_scores)
        .into_iter()
        .map(|index| points[index])
        .collect();
    candidates.sort_by(|a, b| b.joint_score.total_cmp(&a.joint_score));
    candidates.dedup_by_key(|candidate| (candidate.width, candidate.height));
    candidates.truncate(MAX_CANDIDATES);
    ProportionalScan {
        stretch,
        candidates,
        profile: points,
    }
}

/// Every scored grid point, by falling scale (rising source size).
fn scan_points(
    width: &AxisResult,
    height: &AxisResult,
    stretch: f64,
) -> Vec<ProportionalCandidate> {
    let scored = |axis: &AxisResult| axis.evaluable && !axis.scores.is_empty();
    if !scored(width) || !scored(height) || !stretch.is_finite() || stretch <= 0.0 {
        return Vec::new();
    }
    // Step along whichever side is longer in the source, so neither side skips a size.
    let width_is_longer = width.length as f64 / stretch >= height.length as f64;
    let (longer, longer_len) = if width_is_longer {
        (width, width.length as f64 / stretch)
    } else {
        (height, height.length as f64)
    };
    let Some(last) = (longer.first_index + longer.scores.len()).checked_sub(1) else {
        return Vec::new();
    };
    let steps = ((last - longer.first_index) as f64 / GRID_STEP) as usize;
    (0..=steps)
        .filter_map(|step| {
            let longer_side = longer.first_index as f64 + step as f64 * GRID_STEP;
            let scale = longer_len / longer_side;
            if scale > MAX_SCAN_SCALE {
                return None;
            }
            let (exact_width, exact_height) =
                exact_source(width.length, height.length, scale, stretch);
            let (width_score, width_size) = window_peak(width, exact_width, Rounding::Fine)?;
            let (height_score, height_size) = window_peak(height, exact_height, Rounding::Fine)?;
            Some(ProportionalCandidate {
                scale,
                width: width_size,
                height: height_size,
                joint_score: joint(width_score, height_score),
                width_score,
                height_score,
            })
        })
        .collect()
}

/// Indices of local joint maxima. Grid points skipped near harmonics leave gaps, so neighbours
/// are compared by position in the scored list only.
fn joint_maxima(scores: &[f32]) -> Vec<usize> {
    (0..scores.len())
        .filter(|&index| {
            let score = scores[index];
            let before = &scores[index.saturating_sub(PEAK_NEIGHBOURHOOD_STEPS)..index];
            let after =
                &scores[index + 1..(index + 1 + PEAK_NEIGHBOURHOOD_STEPS).min(scores.len())];
            before.iter().all(|&other| other < score) && after.iter().all(|&other| other <= score)
        })
        .collect()
}

/// The joint score of a specific source size: each axis's strongest score within one sample.
fn joint_score_at(analysis: &Analysis, width: usize, height: usize) -> Option<f32> {
    let score = |axis: &AxisResult, size: usize| {
        if size >= axis.length {
            None
        } else {
            axis.score_near(size)
        }
    };
    Some(joint(
        score(&analysis.width, width)?,
        score(&analysis.height, height)?,
    ))
}

/// Upscaled size found for `axis`, if any.
fn upscaled_size(axis: &AxisResult) -> Option<usize> {
    axis.best
        .as_ref()
        .map(|best| best.size)
        .filter(|&size| size < axis.length)
}

/// Whether two sides, each `(size, length)` with the stretch folded into the length, can both be
/// fine roundings of one scale factor.
fn finely_consistent(first: (usize, f64), second: (usize, f64)) -> bool {
    let scales = |(size, length): (usize, f64)| {
        let size = size as f64;
        (
            length / (size + ROUNDING_TOLERANCE),
            length / (size - ROUNDING_TOLERANCE).max(f64::MIN_POSITIVE),
        )
    };
    let (first_low, first_high) = scales(first);
    let (second_low, second_high) = scales(second);
    first_low.max(second_low) <= first_high.min(second_high)
}

/// What the per-axis results and the scan say about the source size; `None` when nothing was
/// found to be upscaled. `descale_confirms(axis, size)` is asked only when an axis that shows no
/// mirror might still have been upscaled to the proportional size; a front end without the
/// pixels can answer `false`.
pub fn resolve(
    analysis: &Analysis,
    scan: &ProportionalScan,
    params: &ProportionalParams,
    mut descale_confirms: impl FnMut(Axis, usize) -> bool,
) -> Option<Resolution> {
    let context = Context {
        analysis,
        stretch: scan.stretch,
        params,
    };
    match (
        upscaled_size(&analysis.width),
        upscaled_size(&analysis.height),
    ) {
        (Some(width), Some(height)) => Some(context.both_found(width, height)),
        (Some(width), None) => {
            Some(context.one_found(Axis::Horizontal, width, &mut descale_confirms))
        }
        (None, Some(height)) => {
            Some(context.one_found(Axis::Vertical, height, &mut descale_confirms))
        }
        (None, None) => context.joint_only(scan),
    }
}

struct Context<'a> {
    analysis: &'a Analysis,
    stretch: f64,
    params: &'a ProportionalParams,
}

impl Context<'_> {
    fn axis(&self, axis: Axis) -> &AxisResult {
        match axis {
            Axis::Horizontal => &self.analysis.width,
            Axis::Vertical => &self.analysis.height,
        }
    }

    /// Length of `axis` in units where both axes share one scale factor.
    fn scaled_length(&self, axis: Axis) -> f64 {
        match axis {
            Axis::Horizontal => self.analysis.width.length as f64 / self.stretch,
            Axis::Vertical => self.analysis.height.length as f64,
        }
    }

    /// Exact size of `other` when `axis` was upscaled from `size`.
    fn predicted(&self, axis: Axis, size: usize) -> f64 {
        let other = other_axis(axis);
        let scale = self.scaled_length(axis) / size as f64;
        match other {
            Axis::Horizontal => self.analysis.width.length as f64 / (scale * self.stretch),
            Axis::Vertical => self.analysis.height.length as f64 / scale,
        }
    }

    fn proportional(&self, width: usize, height: usize, inferred: Option<Axis>) -> Resolution {
        Resolution::Proportional(ProportionalSource {
            scale: self.analysis.height.length as f64 / height as f64,
            width,
            height,
            joint_score: joint_score_at(self.analysis, width, height),
            inferred,
        })
    }

    fn per_axis(&self, width: Option<usize>, height: Option<usize>) -> Resolution {
        Resolution::PerAxis {
            width: width.unwrap_or(self.analysis.width.length),
            height: height.unwrap_or(self.analysis.height.length),
        }
    }

    /// One scale explains both sizes, each side rounded on its own; a side rounded to a block
    /// multiple is checked against the size the other side predicts.
    fn consistent(&self, width: usize, height: usize) -> bool {
        let block_rounding_of = |axis: Axis, size: usize, other_size: usize| {
            let predicted = self.predicted(axis, size);
            rounding_positions(predicted, Rounding::Block).any(|candidate| candidate == other_size)
        };
        finely_consistent(
            (width, self.scaled_length(Axis::Horizontal)),
            (height, self.scaled_length(Axis::Vertical)),
        ) || block_rounding_of(Axis::Horizontal, width, height)
            || block_rounding_of(Axis::Vertical, height, width)
    }

    /// Both axes found a size: proportional if one scale explains both, or if either size
    /// predicts a mirror the other axis shows too; otherwise the axes were scaled differently.
    fn both_found(&self, width: usize, height: usize) -> Resolution {
        if self.consistent(width, height) {
            return self.proportional(width, height, None);
        }
        let supported = |axis: Axis, size: usize| {
            let other = other_axis(axis);
            window_peak(self.axis(other), self.predicted(axis, size), Rounding::Fine)
                .filter(|&(score, _)| score >= self.params.support)
                .map(|(score, other_size)| (score, sized(axis, size, other_size), other))
        };
        let best_support = [
            supported(Axis::Horizontal, width),
            supported(Axis::Vertical, height),
        ]
        .into_iter()
        .flatten()
        .max_by(|a, b| a.0.total_cmp(&b.0));
        match best_support {
            Some((_, (width, height), replaced)) => {
                self.proportional(width, height, Some(replaced))
            }
            None => self.per_axis(Some(width), Some(height)),
        }
    }

    /// One axis found a size. The other follows it proportionally unless it has the detail to
    /// show a mirror, shows none where the proportional source would put one, and the descale
    /// fit does not support that size either.
    fn one_found(
        &self,
        axis: Axis,
        size: usize,
        descale_confirms: &mut impl FnMut(Axis, usize) -> bool,
    ) -> Resolution {
        let other = other_axis(axis);
        let other_result = self.axis(other);
        let target = self.predicted(axis, size);
        let rounded = target.round() as usize;
        let shows_mirror = window_peak(other_result, target, Rounding::Fine)
            .is_some_and(|(score, _)| score >= self.params.native_ceiling);
        let other_size = window_peak(other_result, target, Rounding::Fine)
            .filter(|&(score, _)| score >= self.params.support)
            .map_or(rounded, |(_, peak_size)| peak_size);
        let possibly_native = other_result.detail_sufficient && !shows_mirror;
        let plausible = (other_result.first_index..other_result.length).contains(&other_size);
        if !plausible || (possibly_native && !descale_confirms(other, other_size)) {
            let (width, height) = sized(axis, size, other_result.length);
            let keep = |length: usize, found: usize| (found < length).then_some(found);
            return self.per_axis(
                keep(self.analysis.width.length, width),
                keep(self.analysis.height.length, height),
            );
        }
        let (width, height) = sized(axis, size, other_size);
        self.proportional(width, height, Some(other))
    }

    /// Neither axis found a size alone: the strongest joint maximum, when both axes lean toward
    /// it and it clears the joint threshold. A codec-grid peak that the per-axis rules left
    /// undecided is not overruled.
    fn joint_only(&self, scan: &ProportionalScan) -> Option<Resolution> {
        if self.analysis.width.comb_candidate().is_some()
            || self.analysis.height.comb_candidate().is_some()
        {
            return None;
        }
        let candidate = scan.candidates.iter().find(|candidate| {
            candidate.joint_score >= self.params.threshold
                && candidate.width_score.min(candidate.height_score) >= self.params.axis_floor
        })?;
        Some(Resolution::Proportional(ProportionalSource {
            scale: candidate.scale,
            width: candidate.width,
            height: candidate.height,
            joint_score: Some(candidate.joint_score),
            inferred: None,
        }))
    }
}

fn other_axis(axis: Axis) -> Axis {
    match axis {
        Axis::Horizontal => Axis::Vertical,
        Axis::Vertical => Axis::Horizontal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::{Candidate, Decision, DetectorParams, analyze_plane};
    use crate::resample::{Kernel, resize};
    use crate::synth::natural_field;

    const FRAME: (usize, usize) = (1280, 720);
    const FIRST_INDEX: usize = 13;
    const NATURAL_BETA: f32 = 2.0;
    const SEED: u64 = 7;

    fn params() -> ProportionalParams {
        DetectorParams::default().proportional
    }

    /// An axis whose scores are zero except at `peaks`, with `best` as its own finding.
    fn axis(kind: Axis, length: usize, peaks: &[(usize, f32)], best: Option<usize>) -> AxisResult {
        let mut scores = vec![0.0; length - 2 * FIRST_INDEX];
        for &(size, score) in peaks {
            scores[size - FIRST_INDEX] = score;
        }
        AxisResult {
            axis: kind,
            length,
            candidates: Vec::new(),
            best: best.map(|size| Candidate {
                size,
                score: scores[size - FIRST_INDEX],
                block_aligned: false,
            }),
            decision: best.map(|_| Decision::Mirror),
            block_comb: false,
            evaluable: true,
            effective_detail: length / 2,
            edge_sharpness: 0.0,
            flat_share: 0.0,
            detail_sufficient: true,
            first_index: FIRST_INDEX,
            scores,
            power_profile_log10: Vec::new(),
        }
    }

    fn analysis(width: AxisResult, height: AxisResult) -> Analysis {
        Analysis {
            width,
            height,
            frames: 1,
        }
    }

    fn resolved(analysis: &Analysis, descale: bool) -> Option<Resolution> {
        let scan = scan(&analysis.width, &analysis.height, 1.0);
        resolve(analysis, &scan, &params(), |_, _| descale)
    }

    fn proportional_size(resolution: Option<Resolution>) -> Option<(usize, usize)> {
        match resolution? {
            Resolution::Proportional(source) => Some((source.width, source.height)),
            Resolution::PerAxis { .. } => None,
        }
    }

    #[test]
    fn rounding_allows_one_sample_and_block_multiples_on_request() {
        let fine: Vec<usize> = rounding_positions(853.33, Rounding::Fine).collect();
        assert_eq!(fine, [853, 854]);
        let mut block: Vec<usize> = rounding_positions(853.33, Rounding::Block).collect();
        block.sort_unstable();
        assert_eq!(block, [848, 853, 854, 856]);
    }

    #[test]
    fn two_weak_axes_together_clear_the_joint_threshold() {
        let weak = params().threshold / 1.2;
        let found = analysis(
            axis(Axis::Horizontal, FRAME.0, &[(853, weak)], None),
            axis(Axis::Vertical, FRAME.1, &[(480, weak)], None),
        );
        assert_eq!(proportional_size(resolved(&found, false)), Some((853, 480)));
    }

    #[test]
    fn one_strong_axis_next_to_noise_is_not_a_joint_peak() {
        let found = analysis(
            axis(
                Axis::Horizontal,
                FRAME.0,
                &[(853, 2.0 * params().threshold)],
                None,
            ),
            axis(Axis::Vertical, FRAME.1, &[], None),
        );
        assert_eq!(resolved(&found, false), None);
    }

    #[test]
    fn a_grid_harmonic_on_a_block_comb_axis_is_not_scored() {
        let comb = |kind, length: usize| AxisResult {
            block_comb: true,
            ..axis(kind, length, &[(length * 3 / 4, 50.0)], None)
        };
        let found = analysis(
            comb(Axis::Horizontal, FRAME.0),
            comb(Axis::Vertical, FRAME.1),
        );
        let scan = scan(&found.width, &found.height, 1.0);
        assert!(scan.candidates.iter().all(|c| c.joint_score < 1.0));
    }

    #[test]
    fn sides_rounded_on_their_own_are_one_proportional_source() {
        let found = analysis(
            axis(Axis::Horizontal, FRAME.0, &[(848, 20.0)], Some(848)),
            axis(Axis::Vertical, FRAME.1, &[(480, 20.0)], Some(480)),
        );
        let resolution = resolved(&found, false).unwrap();
        assert_eq!(resolution.basis(), Basis::Proportional);
        assert_eq!(resolution.size(), (848, 480));
    }

    #[test]
    fn sizes_no_single_scale_explains_are_reported_per_axis() {
        let found = analysis(
            axis(Axis::Horizontal, FRAME.0, &[(640, 20.0)], Some(640)),
            axis(Axis::Vertical, FRAME.1, &[(576, 20.0)], Some(576)),
        );
        assert_eq!(
            resolved(&found, false),
            Some(Resolution::PerAxis {
                width: 640,
                height: 576
            })
        );
    }

    #[test]
    fn a_stray_peak_gives_way_when_the_other_axis_supports_the_proportional_size() {
        let found = analysis(
            axis(Axis::Horizontal, FRAME.0, &[(640, 30.0)], Some(640)),
            axis(
                Axis::Vertical,
                FRAME.1,
                &[(360, 8.0), (500, 12.0)],
                Some(500),
            ),
        );
        let Some(Resolution::Proportional(source)) = resolved(&found, false) else {
            panic!("expected a proportional source");
        };
        assert_eq!((source.width, source.height), (640, 360));
        assert_eq!(source.inferred, Some(Axis::Vertical));
    }

    #[test]
    fn an_axis_too_soft_to_judge_follows_the_other_proportionally() {
        let soft = AxisResult {
            detail_sufficient: false,
            ..axis(Axis::Vertical, FRAME.1, &[], None)
        };
        let width = axis(Axis::Horizontal, FRAME.0, &[(1024, 20.0)], Some(1024));
        let found = analysis(width, soft);
        assert_eq!(
            proportional_size(resolved(&found, false)),
            Some((1024, 576))
        );
    }

    #[test]
    fn the_inferred_side_takes_a_nearby_supporting_peak() {
        let found = analysis(
            axis(Axis::Horizontal, FRAME.0, &[(1024, 20.0)], Some(1024)),
            axis(Axis::Vertical, FRAME.1, &[(577, 6.0)], None),
        );
        assert_eq!(
            proportional_size(resolved(&found, false)),
            Some((1024, 577))
        );
    }

    #[test]
    fn a_detailed_axis_without_a_mirror_stays_native_unless_the_descale_fit_disagrees() {
        let found = analysis(
            axis(Axis::Horizontal, FRAME.0, &[(1024, 20.0)], Some(1024)),
            axis(Axis::Vertical, FRAME.1, &[], None),
        );
        assert_eq!(
            resolved(&found, false),
            Some(Resolution::PerAxis {
                width: 1024,
                height: FRAME.1
            })
        );
        assert_eq!(proportional_size(resolved(&found, true)), Some((1024, 576)));
    }

    #[test]
    fn an_anamorphic_frame_is_scanned_in_display_proportions() {
        // A square-pixel 1280x720 source stored as 1440x1080 with 4:3 pixels.
        const STORED: (usize, usize) = (1440, 1080);
        const SAR: f64 = 4.0 / 3.0;
        let weak = params().threshold / 1.2;
        let found = analysis(
            axis(Axis::Horizontal, STORED.0, &[(1280, weak)], None),
            axis(Axis::Vertical, STORED.1, &[(720, weak)], None),
        );
        let square = scan(&found.width, &found.height, 1.0);
        assert!(resolve(&found, &square, &params(), |_, _| false).is_none());
        let display = scan(&found.width, &found.height, 1.0 / SAR);
        let resolution = resolve(&found, &display, &params(), |_, _| false);
        assert_eq!(proportional_size(resolution), Some((1280, 720)));
    }

    #[test]
    fn a_clean_proportional_upscale_resolves_to_its_source() {
        let source = natural_field(640, 360, NATURAL_BETA, SEED);
        let frame = resize(&source, 960, 540, Kernel::CATMULL_ROM);
        let found = analyze_plane(&frame, DetectorParams::default());
        let resolution = resolved(&found, false).unwrap();
        assert_eq!(resolution.basis(), Basis::Proportional);
        assert_eq!(resolution.size(), (640, 360));
        let top = scan(&found.width, &found.height, 1.0).candidates[0];
        assert_eq!((top.width, top.height), (640, 360));
    }

    #[test]
    fn a_width_only_upscale_of_detailed_content_stays_per_axis() {
        let source = natural_field(640, 540, NATURAL_BETA, SEED);
        let frame = resize(&source, 960, 540, Kernel::CATMULL_ROM);
        let found = analyze_plane(&frame, DetectorParams::default());
        assert_eq!(
            resolved(&found, false),
            Some(Resolution::PerAxis {
                width: 640,
                height: 540
            })
        );
    }
}
