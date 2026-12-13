//! Candidate selection for axes that carry a JPEG-style 8x8 block grid.
//!
//! Block boundaries put a comb of false peaks at the harmonics `j * L / 8` of an axis of
//! length `L`. When `L` is not a multiple of 8 the odd harmonics sit at half-integers, so each
//! harmonic is judged on both neighbouring integer indices. Harmonic positions are fixed by
//! the length alone, which is what lets the true resolution (which sits off the harmonics for
//! most scale factors) be told apart from the grid.
//!
//! A 2x upscale lands exactly on the `j = 4` harmonic. Quantization zeroes the content the
//! upscale could not have produced, so the comb fills in there too: for a true 2x the `j = 4`
//! harmonic is about as strong as the strongest other harmonic, while for natives and mild
//! upscales it is much weaker. That ratio is the evidence for the half rule.

use crate::detect::{
    Candidate, DOMINANCE_COMPETITOR_FLOOR, Decision, DetectorParams, local_maxima,
};

/// Pixels per codec block edge.
pub(crate) const BLOCK_SIZE: usize = 8;
/// Harmonics `j = 1..BLOCK_SIZE` fall inside the axis; `j = BLOCK_SIZE` is the axis end.
const HARMONIC_COUNT: usize = BLOCK_SIZE - 1;
/// The harmonic where an exact 2x upscale puts its peak.
const HALF_HARMONIC: usize = BLOCK_SIZE / 2;
/// The harmonic where an exact 4x upscale puts its peak.
const QUARTER_HARMONIC: usize = BLOCK_SIZE / 4;
/// Minimum score at `L / 2` for the half rule, as a share of the report threshold; below it the
/// peak is indistinguishable from the comb of a native JPEG (native `j = 4` scores stay under
/// about 0.82 of the default threshold).
const HALF_MIN_SCORE_FRACTION: f32 = 0.8;
/// Share of the strongest other harmonic the `j = 4` harmonic must reach for the half rule.
/// True 2x measure 0.72 to 0.78; natives and mild upscales fall well below.
const HALF_COMB_RATIO: f32 = 0.7;
/// A 4x upscale mirrors at `L / 4`, `L / 2` and `3L / 4`, so it also fills the `j = 4` harmonic.
/// When the `j = 2` harmonic reaches this share of `j = 4` the axis is a 4x candidate, not a 2x
/// one (true 2x stay far below it).
const QUARTER_SIGNATURE_RATIO: f32 = 0.3;
/// Share of the strongest odd harmonic (which a 4x leaves untouched) that `j = 2` must reach for
/// the axis to be called `L / 4`; otherwise the evidence is too thin and nothing is reported.
const QUARTER_DOMINANCE: f32 = 0.6;
/// A 3x upscale puts its peak at `L / 3`; a peak within this share of it contradicts the half
/// rule. On JPEG a true 3x often leaves the `j = 4` harmonic as strong as a 2x would.
const TRIPLE_SCALE: f32 = 3.0;
const NEAR_TRIPLE_TOLERANCE: f32 = 0.03;
/// Off-harmonic peaks below this share of the report threshold are noise, not candidates, even
/// for the sub-threshold rule.
const SUBTHRESHOLD_FLOOR_FRACTION: f32 = 0.5;
/// A sub-threshold peak must still reach this share of the report threshold to be believed
/// (true peaks under JPEG often land between this and the threshold).
const SUBTHRESHOLD_MIN_FRACTION: f32 = 0.75;
/// A sub-threshold peak must beat its runner-up by this factor, so that a lone peak is
/// accepted but a crowd of similar ones is not.
const SUBTHRESHOLD_DOMINANCE: f32 = 1.5;

/// Robust scores of one axis with the context needed to relate indices to harmonics.
#[derive(Clone, Copy)]
pub(crate) struct ScoreLine<'a> {
    pub scores: &'a [f32],
    pub first_index: usize,
    pub length: usize,
}

impl ScoreLine<'_> {
    fn score_at(&self, index: usize) -> Option<f32> {
        let offset = index.checked_sub(self.first_index)?;
        self.scores.get(offset).copied()
    }
}

/// Score of harmonics `j = 1..BLOCK_SIZE` (at array position `j - 1`); `None` where the
/// harmonic lies outside the evaluated range.
pub(crate) type HarmonicScores = [Option<f32>; HARMONIC_COUNT];

/// The rule that chose a source size, with the size itself.
pub(crate) struct Selection {
    pub candidate: Candidate,
    pub decision: Decision,
}

/// True when `index` is within one block of a harmonic. The integer test flags both bins
/// around a half-integer harmonic, and the comb's leakage reaches one bin beyond an integer
/// one, so sizes at `j * L / 8 ± 1` are grid artifacts rather than candidates.
pub(crate) fn is_harmonic_position(index: usize, length: usize) -> bool {
    (1..BLOCK_SIZE).any(|j| (index * BLOCK_SIZE).abs_diff(j * length) <= BLOCK_SIZE)
}

/// Strongest score on the two integers around each harmonic position.
pub(crate) fn harmonic_scores(line: &ScoreLine) -> HarmonicScores {
    std::array::from_fn(|position| {
        let numerator = (position + 1) * line.length;
        [numerator / BLOCK_SIZE, numerator.div_ceil(BLOCK_SIZE)]
            .into_iter()
            .filter_map(|index| line.score_at(index))
            .max_by(f32::total_cmp)
    })
}

fn other_harmonics(harmonics: &HarmonicScores) -> impl Iterator<Item = f32> + '_ {
    harmonics
        .iter()
        .enumerate()
        .filter(|&(position, _)| position + 1 != HALF_HARMONIC)
        .filter_map(|(_, &score)| score)
}

/// Picks the source size on a block-grid axis, trying the strongest evidence first.
pub(crate) fn select(
    line: &ScoreLine,
    params: &DetectorParams,
    is_aligned: impl Fn(usize) -> bool,
) -> Option<Selection> {
    let harmonics = harmonic_scores(line);
    let peaks = off_harmonic_peaks(line, params.threshold, &is_aligned);
    let chosen = |decision, candidate: Candidate| Selection {
        candidate,
        decision,
    };
    off_grid(&peaks, params.threshold)
        .map(|c| chosen(Decision::OffGrid, c))
        .or_else(|| half_rule(line, &harmonics, &peaks, params.threshold, &is_aligned))
        .or_else(|| {
            sub_threshold(&peaks, params.threshold).map(|c| chosen(Decision::SubThreshold, c))
        })
}

pub(crate) fn subthreshold_floor(threshold: f32) -> f32 {
    SUBTHRESHOLD_FLOOR_FRACTION * threshold
}

/// Local maxima away from every harmonic, strongest first. Equal scores prefer the larger
/// size so the choice is deterministic.
fn off_harmonic_peaks(
    line: &ScoreLine,
    threshold: f32,
    is_aligned: &impl Fn(usize) -> bool,
) -> Vec<Candidate> {
    let floor = subthreshold_floor(threshold);
    let mut peaks: Vec<Candidate> = local_maxima(line.scores, floor)
        .into_iter()
        .map(|offset| (line.first_index + offset, line.scores[offset]))
        .filter(|&(size, _)| !is_harmonic_position(size, line.length))
        .map(|(size, score)| Candidate {
            size,
            score,
            block_aligned: is_aligned(size),
        })
        .collect();
    peaks.sort_by(|a, b| b.score.total_cmp(&a.score).then(b.size.cmp(&a.size)));
    peaks
}

/// The grid cannot explain a clear peak between harmonics, so the strongest one is the truth.
fn off_grid(peaks: &[Candidate], threshold: f32) -> Option<Candidate> {
    peaks.first().filter(|top| top.score >= threshold).cloned()
}

/// A 2x upscale hides on the `j = 4` harmonic; accept it when that harmonic keeps pace with
/// the rest of the comb and no peak points at a 3x source instead. A 4x upscale also satisfies
/// that, so a strong `j = 2` harmonic turns the answer into `L / 4` or silence.
fn half_rule(
    line: &ScoreLine,
    harmonics: &HarmonicScores,
    peaks: &[Candidate],
    threshold: f32,
    is_aligned: &impl Fn(usize) -> bool,
) -> Option<Selection> {
    if !line.length.is_multiple_of(2) {
        return None;
    }
    let harmonic = |j: usize| harmonics[j - 1];
    let half_score = harmonic(HALF_HARMONIC)?;
    let strongest_other = other_harmonics(harmonics).fold(DOMINANCE_COMPETITOR_FLOOR, f32::max);
    let near_triple = |peak: &Candidate| {
        (TRIPLE_SCALE * peak.size as f32 / line.length as f32 - 1.0).abs() <= NEAR_TRIPLE_TOLERANCE
    };
    let is_half = half_score >= HALF_MIN_SCORE_FRACTION * threshold
        && half_score >= HALF_COMB_RATIO * strongest_other
        && !peaks.iter().any(near_triple);
    if !is_half {
        return None;
    }
    let quarter_score = harmonic(QUARTER_HARMONIC).unwrap_or(f32::NEG_INFINITY);
    let source = |decision, size, score| Selection {
        candidate: Candidate {
            size,
            score,
            block_aligned: is_aligned(size),
        },
        decision,
    };
    if quarter_score < QUARTER_SIGNATURE_RATIO * half_score {
        return Some(source(Decision::HalfRule, line.length / 2, half_score));
    }
    let strongest_odd = (1..=HARMONIC_COUNT)
        .filter(|j| j % 2 == 1)
        .filter_map(harmonic)
        .fold(DOMINANCE_COMPETITOR_FLOOR, f32::max);
    (line.length.is_multiple_of(4) && quarter_score >= QUARTER_DOMINANCE * strongest_odd)
        .then(|| source(Decision::QuarterRule, line.length / 4, quarter_score))
}

/// A weak peak below the report threshold is still believable when nothing else comes close.
fn sub_threshold(peaks: &[Candidate], threshold: f32) -> Option<Candidate> {
    let floor = subthreshold_floor(threshold);
    let top = peaks.first()?;
    let runner_up = peaks.get(1).map_or(floor, |peak| peak.score.max(floor));
    (top.score >= SUBTHRESHOLD_MIN_FRACTION * threshold
        && top.score >= SUBTHRESHOLD_DOMINANCE * runner_up)
        .then(|| top.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    const LENGTH: usize = 960;
    const FIRST_INDEX: usize = 97;
    const NOISE_SCORE: f32 = 0.5;
    const STRONG_PEAK: f32 = 30.0;

    fn params() -> DetectorParams {
        DetectorParams::default()
    }

    fn flat_scores(length: usize) -> Vec<f32> {
        vec![NOISE_SCORE; length - 2 * FIRST_INDEX + 2]
    }

    fn set(scores: &mut [f32], index: usize, value: f32) {
        scores[index - FIRST_INDEX] = value;
    }

    fn line(scores: &[f32], length: usize) -> ScoreLine<'_> {
        ScoreLine {
            scores,
            first_index: FIRST_INDEX,
            length,
        }
    }

    fn selection_with(
        scores: &[f32],
        length: usize,
        params: &DetectorParams,
    ) -> Option<(usize, Decision)> {
        select(&line(scores, length), params, |_| false).map(|s| (s.candidate.size, s.decision))
    }

    fn selection(scores: &[f32], length: usize) -> Option<(usize, Decision)> {
        selection_with(scores, length, &params())
    }

    fn set_harmonics(scores: &mut [f32], length: usize, values: [f32; HARMONIC_COUNT]) {
        for (position, value) in values.into_iter().enumerate() {
            let numerator = (position + 1) * length;
            for index in [numerator / BLOCK_SIZE, numerator.div_ceil(BLOCK_SIZE)] {
                set(scores, index, value);
            }
        }
    }

    #[test]
    fn harmonic_positions_cover_both_bins_of_half_integer_harmonics() {
        // 540 / 8 = 67.5: both 67 and 68 are the first harmonic.
        assert!(is_harmonic_position(67, 540));
        assert!(is_harmonic_position(68, 540));
        assert!(!is_harmonic_position(66, 540));
        assert!(!is_harmonic_position(69, 540));
        // Integer harmonics also claim their direct neighbours.
        assert!(is_harmonic_position(120, 960));
        assert!(is_harmonic_position(121, 960));
        assert!(!is_harmonic_position(122, 960));
    }

    #[test]
    fn harmonic_score_takes_the_stronger_side_of_a_half_integer_harmonic() {
        let mut scores = flat_scores(540);
        set(&mut scores, 337, 3.0);
        set(&mut scores, 338, 9.0);
        let harmonics = harmonic_scores(&line(&scores, 540));
        assert_eq!(harmonics[4], Some(9.0));
        assert_eq!(harmonics[3], Some(NOISE_SCORE));
    }

    #[test]
    fn harmonics_outside_the_evaluated_range_have_no_score() {
        let scores = flat_scores(960);
        let narrow = ScoreLine {
            scores: &scores[..20],
            first_index: FIRST_INDEX,
            length: LENGTH,
        };
        let harmonics = harmonic_scores(&narrow);
        assert_eq!(harmonics.iter().flatten().count(), 0);
    }

    #[test]
    fn a_lone_harmonic_peak_on_an_odd_length_axis_selects_nothing() {
        const ODD_LENGTH: usize = 540;
        let mut scores = flat_scores(ODD_LENGTH);
        // Only the j = 6 harmonic stands out, as on a native photo of height 540.
        set(&mut scores, 405, STRONG_PEAK);
        assert_eq!(selection(&scores, ODD_LENGTH), None);
    }

    #[test]
    fn exact_two_x_is_chosen_by_the_half_rule() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(
            &mut scores,
            LENGTH,
            [14.0, 2.0, 15.0, 14.5, 12.0, 2.0, 13.0],
        );
        assert_eq!(
            selection(&scores, LENGTH),
            Some((LENGTH / 2, Decision::HalfRule))
        );
    }

    #[test]
    fn exact_four_x_is_called_a_quarter_not_a_half() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(&mut scores, LENGTH, [2.0, 14.0, 2.0, 15.0, 2.0, 13.0, 2.0]);
        assert_eq!(
            selection(&scores, LENGTH),
            Some((LENGTH / 4, Decision::QuarterRule))
        );
    }

    #[test]
    fn four_x_signature_without_a_dominant_quarter_harmonic_is_silent() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(
            &mut scores,
            LENGTH,
            [12.0, 6.0, 12.0, 15.0, 12.0, 6.0, 12.0],
        );
        assert_eq!(selection(&scores, LENGTH), None);
    }

    #[test]
    fn a_peak_near_one_third_vetoes_the_half_rule() {
        const NEAR_THIRD: usize = 321;
        const FAR_FROM_THIRD: usize = 340;
        let mut scores = flat_scores(LENGTH);
        set_harmonics(
            &mut scores,
            LENGTH,
            [14.0, 2.0, 15.0, 14.5, 12.0, 2.0, 13.0],
        );
        set(&mut scores, FAR_FROM_THIRD, 6.0);
        assert_eq!(
            selection(&scores, LENGTH),
            Some((LENGTH / 2, Decision::HalfRule))
        );
        set(&mut scores, NEAR_THIRD, 6.0);
        assert_ne!(
            selection(&scores, LENGTH),
            Some((LENGTH / 2, Decision::HalfRule))
        );
    }

    #[test]
    fn rule_limits_scale_with_the_threshold() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(&mut scores, LENGTH, [14.0, 6.0, 15.0, 2.0, 6.0, 1.0, 1.0]);
        const WEAK_TRUTH: usize = 700;
        set(&mut scores, WEAK_TRUTH, 17.0);
        let doubled = DetectorParams {
            threshold: 2.0 * params().threshold,
            ..params()
        };
        assert_eq!(
            selection_with(&scores, LENGTH, &doubled),
            Some((WEAK_TRUTH, Decision::SubThreshold))
        );
        set(&mut scores, WEAK_TRUTH, 14.0);
        assert_eq!(selection_with(&scores, LENGTH, &doubled), None);
    }

    #[test]
    fn half_harmonic_that_trails_the_comb_is_not_a_two_x() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(
            &mut scores,
            LENGTH,
            [14.0, 13.0, 40.0, 14.5, 12.0, 15.0, 13.0],
        );
        assert_eq!(selection(&scores, LENGTH), None);
    }

    #[test]
    fn a_clear_peak_between_harmonics_beats_the_half_rule() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(
            &mut scores,
            LENGTH,
            [14.0, 2.0, 15.0, 14.5, 12.0, 2.0, 13.0],
        );
        const TRUTH: usize = 320;
        set(&mut scores, TRUTH, STRONG_PEAK);
        assert_eq!(selection(&scores, LENGTH), Some((TRUTH, Decision::OffGrid)));
    }

    #[test]
    fn dominant_peak_below_the_threshold_is_accepted() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(&mut scores, LENGTH, [14.0, 6.0, 15.0, 2.0, 6.0, 1.0, 1.0]);
        const WEAK_TRUTH: usize = 700;
        set(&mut scores, WEAK_TRUTH, 8.5);
        assert_eq!(
            selection(&scores, LENGTH),
            Some((WEAK_TRUTH, Decision::SubThreshold))
        );
    }

    #[test]
    fn sub_threshold_peak_with_a_close_runner_up_is_rejected() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(&mut scores, LENGTH, [14.0, 6.0, 15.0, 2.0, 6.0, 1.0, 1.0]);
        set(&mut scores, 700, 8.5);
        set(&mut scores, 400, 7.0);
        assert_eq!(selection(&scores, LENGTH), None);
    }

    #[test]
    fn sub_threshold_peak_too_weak_is_rejected() {
        let mut scores = flat_scores(LENGTH);
        set_harmonics(&mut scores, LENGTH, [14.0, 6.0, 15.0, 2.0, 6.0, 1.0, 1.0]);
        set(&mut scores, 700, 7.0);
        assert_eq!(selection(&scores, LENGTH), None);
    }
}
