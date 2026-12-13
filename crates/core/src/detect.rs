//! Mirror-antisymmetry detector.
//!
//! The method follows resdet (<https://github.com/0x09/resdet>), which detects the odd
//! spectral extension that resampling leaves behind.
//!
//! Background: upscaling a signal of length N to length M leaves, in the length-M DCT-II,
//! an odd (sign-inverted) mirror of the spectrum around coefficient index N. For each
//! candidate index k along an axis we measure how strongly coefficients at k-i and k+i
//! (i = 1..=range) are anti-correlated, pooled over every line of the other axis and over
//! every frame added:
//!
//! ```text
//! cross(k) = Σ F[k-i]·F[k+i]      e_lo(k) = Σ F[k-i]²      e_hi(k) = Σ F[k+i]²
//! n        = number of (line, i, frame) terms summed per index (the same for every k)
//! raw_z(k) = -cross / sqrt(e_lo · e_hi) · sqrt(n)
//! ```
//!
//! `raw_z` is then robustly normalized across all evaluated k:
//! `score(k) = (raw_z(k) - median) / (1.4826 · MAD)`. Natural, non-upscaled content stays
//! around score ≈ 5 at most; clean upscales reach 100+.
//!
//! A second statistic, [`MirrorStatistic::Weighted`], measures the same mirror with SNR-weighted
//! coefficients over far more pair offsets and at both integer and half-integer centres (see
//! `weighted`). It scores in the same robust units, so the candidate and block-grid logic below is
//! shared.
//!
//! Codec block grids (JPEG 8x8) add a *comb* of peaks at the harmonics `j·L/8`. On an axis
//! with such a comb (or one the caller says comes from a block codec) the source size is
//! chosen by [`crate::block_grid`], which tells the true peak from the grid by position and
//! relative strength. Without a comb, block-aligned candidates are only trusted when they
//! dominate the other aligned positions.
//!
//! Axis naming: [`Axis::Horizontal`] analyzes frequencies along x and yields *width*
//! candidates; [`Axis::Vertical`] analyzes along y and yields *height* candidates.

use crate::block_grid::{self, ScoreLine, Selection};
use crate::dct::dct2_2d;
use crate::detail;
use crate::plane::Plane;
use crate::proportional::ProportionalParams;
use crate::stats::median;
use crate::weighted::{self, AxisColumns, AxisSums};
use rayon::prelude::*;
use serde::Serialize;
use std::fmt;
use std::ops::RangeInclusive;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    Horizontal,
    Vertical,
}

/// How mirror evidence is measured and scored.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MirrorStatistic {
    /// Raw coefficient correlation over a fixed window of `range` pairs.
    #[default]
    Classic,
    /// SNR-weighted correlation over far pairs, evaluated at integer and half-integer centres
    /// (so a crop after the upscale does not hide it). `range` is not used.
    Weighted,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DetectorParams {
    pub statistic: MirrorStatistic,
    /// Number of mirror pairs (i = 1..=range) per candidate. resdet's default is 12.
    pub range: usize,
    /// Candidates below `min_fraction * axis_length` are not evaluated
    /// (low frequencies are dominated by content structure, not resampling).
    pub min_fraction: f32,
    /// Minimum robust score for a candidate to be reported.
    pub threshold: f32,
    /// Replaces `threshold` for inputs from a block codec, whose comb of grid peaks calls for a
    /// different operating point. `None` keeps `threshold` for every input.
    pub block_codec_threshold: Option<f32>,
    /// Score (in absolute value) at which a block harmonic counts toward a block comb. Lower
    /// than `threshold` because weaker comb harmonics hover around it, so judging the comb
    /// with `threshold` makes it flip between images of the same kind.
    pub comb_peak_score: f32,
    /// Treat every axis as carrying a block grid, e.g. because the container is JPEG.
    pub assume_block_grid: bool,
    /// Codec block sizes whose grid produces false peaks at k where `k * block % length == 0`
    /// (JPEG: 8). Such candidates are flagged `block_aligned`, and they drive comb inference and
    /// the dominance test when the grid is not assumed. Zero is ignored. With
    /// `assume_block_grid` the harmonic positions are fixed at 8, so this only sets the flag.
    pub block_sizes: Vec<usize>,
    /// Outside block-grid mode, a block-aligned candidate may still be chosen as best (e.g. an
    /// exact 2x upscale lands on k = M/2, which is block-aligned) only if its score is at
    /// least this many times the highest score among the *other* block-aligned positions.
    pub aligned_dominance: f32,
    /// Maximum number of candidates reported per axis.
    pub max_candidates: usize,
    /// Thresholds of the aspect-ratio-locked reading (see [`crate::proportional`]).
    pub proportional: ProportionalParams,
}

/// How the input was compressed, as far as the detector's operating point depends on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputCodec {
    /// An 8x8 block transform codec (JPEG, MJPEG), whose block grid leaves false peaks.
    BlockTransform,
    Other,
}

impl From<bool> for InputCodec {
    fn from(is_block_transform: bool) -> Self {
        if is_block_transform {
            Self::BlockTransform
        } else {
            Self::Other
        }
    }
}

impl DetectorParams {
    /// These parameters, with the block grid assumed when the input came from a block codec.
    pub fn for_input(&self, codec: InputCodec) -> Self {
        let is_block_codec = codec == InputCodec::BlockTransform;
        let threshold = match self.block_codec_threshold {
            Some(threshold) if is_block_codec => threshold,
            _ => self.threshold,
        };
        Self {
            assume_block_grid: self.assume_block_grid || is_block_codec,
            threshold,
            ..self.clone()
        }
    }

    /// Replaces the number of mirror pairs when `range` is given.
    pub fn with_range(mut self, range: Option<usize>) -> Self {
        self.range = range.unwrap_or(self.range);
        self
    }

    /// Replaces the threshold for every input kind when `threshold` is given, dropping any
    /// block-codec threshold; apply [`Self::with_block_codec_threshold`] afterwards to set one.
    pub fn with_threshold(mut self, threshold: Option<f32>) -> Self {
        if let Some(threshold) = threshold {
            self.threshold = threshold;
            self.block_codec_threshold = None;
        }
        self
    }

    /// Replaces the threshold for block-codec inputs when `threshold` is given.
    pub fn with_block_codec_threshold(mut self, threshold: Option<f32>) -> Self {
        self.block_codec_threshold = threshold.or(self.block_codec_threshold);
        self
    }

    pub fn with_comb_peak_score(mut self, score: Option<f32>) -> Self {
        self.comb_peak_score = score.unwrap_or(self.comb_peak_score);
        self
    }

    pub fn with_min_fraction(mut self, fraction: Option<f32>) -> Self {
        self.min_fraction = fraction.unwrap_or(self.min_fraction);
        self
    }

    /// Replaces the joint score threshold of the proportional reading when given.
    pub fn with_proportional_threshold(mut self, threshold: Option<f32>) -> Self {
        self.proportional.threshold = threshold.unwrap_or(self.proportional.threshold);
        self
    }

    /// Parameters for the statistic this one is not, sharing its block-grid setup. Running both
    /// on the same frames lets a front end show the second as a cross-check.
    pub fn companion(&self) -> Self {
        let other = match self.statistic {
            MirrorStatistic::Classic => MirrorStatistic::Weighted,
            MirrorStatistic::Weighted => MirrorStatistic::Classic,
        };
        Self {
            block_sizes: self.block_sizes.clone(),
            ..Self::for_statistic(other).for_input(self.assume_block_grid.into())
        }
    }

    /// The calibrated defaults of `statistic`.
    pub fn for_statistic(statistic: MirrorStatistic) -> Self {
        match statistic {
            MirrorStatistic::Classic => Self::default(),
            MirrorStatistic::Weighted => Self {
                statistic,
                threshold: WEIGHTED_THRESHOLD,
                block_codec_threshold: Some(WEIGHTED_BLOCK_CODEC_THRESHOLD),
                comb_peak_score: WEIGHTED_COMB_PEAK_SCORE,
                proportional: WEIGHTED_PROPORTIONAL,
                ..Self::default()
            },
        }
    }
}

impl Default for DetectorParams {
    fn default() -> Self {
        Self {
            statistic: MirrorStatistic::Classic,
            block_codec_threshold: None,
            range: 12,
            min_fraction: 0.1,
            threshold: 10.0,
            comb_peak_score: 5.0,
            assume_block_grid: false,
            block_sizes: vec![8],
            aligned_dominance: 2.0,
            max_candidates: 8,
            proportional: CLASSIC_PROPORTIONAL,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Candidate {
    /// Candidate source size along this axis (equals the DCT index k).
    pub size: usize,
    /// Robust score (see module docs).
    pub score: f32,
    /// True if `size` lies on a codec block-grid multiple.
    pub block_aligned: bool,
}

/// Which rule produced an axis's `best`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// No block grid: the highest candidate, with block-aligned ones held to a dominance test.
    Mirror,
    /// Block grid: a clear peak between the grid harmonics.
    OffGrid,
    /// Block grid: the `L / 2` harmonic keeps pace with the rest of the comb (an exact 2x).
    HalfRule,
    /// Block grid: the `L / 4` and `L / 2` harmonics both stand out and `j = 2` dominates the
    /// odd harmonics (an exact 4x).
    QuarterRule,
    /// Block grid: a weak but dominant peak between the grid harmonics.
    SubThreshold,
    /// JPEG: the size's quantization cells are reachable from an upscale of that size. Set by the
    /// quantization-consistency refinement, which keeps or replaces the rules' choice.
    QuantConsistent,
}

/// Name used in reports; matches the serialized form.
impl fmt::Display for Decision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mirror => f.write_str("mirror"),
            Self::OffGrid => f.write_str("off_grid"),
            Self::HalfRule => f.write_str("half_rule"),
            Self::QuarterRule => f.write_str("quarter_rule"),
            Self::SubThreshold => f.write_str("sub_threshold"),
            Self::QuantConsistent => f.write_str("quant_consistent"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AxisResult {
    pub axis: Axis,
    /// Current size of the analyzed content along this axis.
    pub length: usize,
    /// Reported candidates (score >= threshold), sorted by score descending,
    /// at most `max_candidates`. On a block-grid axis `best` can be absent from this list: the
    /// `L / 2` and sub-threshold rules accept peaks that score below the threshold.
    pub candidates: Vec<Candidate>,
    /// Best source-size estimate, or `None` if the evidence is not convincing
    /// (treated as native / undetectable along this axis). Without a `block_comb`: the
    /// highest-scoring non-block-aligned candidate, or the overall top candidate when it is
    /// block-aligned and passes the `aligned_dominance` test. With one: see [`Decision`].
    pub best: Option<Candidate>,
    /// The rule that produced `best`; `None` exactly when `best` is `None`.
    pub decision: Option<Decision>,
    /// True when the axis carries a codec block grid: the caller said so, at least two block
    /// harmonics stand out at `comb_peak_score`, or one other than `L / 2` reaches `threshold`.
    pub block_comb: bool,
    /// False when the axis has no evaluated indices or its scores have zero spread (too small
    /// or flat), so `best == None` means "unknown" rather than "native".
    pub evaluable: bool,
    /// Highest index at which the smoothed log power profile is still meaningfully above the
    /// high-frequency floor: how far real detail reaches along this axis (0 when the axis is
    /// not evaluable).
    pub effective_detail: usize,
    /// Spectral centre of gravity of the edge energy along this axis (see
    /// `detail::edge_sharpness`): 2 or more means pixel-sharp edges that no smooth upscale of
    /// 1.5x or more leaves behind. 0 when the axis is not evaluable.
    pub edge_sharpness: f32,
    /// Share of neighbouring samples along this axis that are exactly equal: near 1 for flat UI
    /// fills, below about 0.5 for photographs and anything noisy.
    pub flat_share: f32,
    /// False when the mirror statistic can't work on this axis (content too soft, or too
    /// structured for a perfect mirror to reach the threshold), so `best == None` says
    /// nothing about whether the content was upscaled. False for non-evaluable axes.
    pub detail_sufficient: bool,
    /// First evaluated index; `scores[j]` belongs to index `first_index + j`.
    pub first_index: usize,
    /// Robust score for every evaluated index (for plotting).
    pub scores: Vec<f32>,
    /// Smoothed log10 power per index (`length` entries; empty when the axis is not
    /// evaluable): the curve `effective_detail` is read from. Left out of serialized reports.
    #[serde(skip)]
    pub power_profile_log10: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Analysis {
    pub width: AxisResult,
    pub height: AxisResult,
    pub frames: usize,
}

impl AxisResult {
    /// True when the axis has pixel-sharp edges (see [`PIXEL_SHARP_EDGE_RATIO`]).
    pub fn is_pixel_sharp(&self) -> bool {
        is_pixel_sharp(self.edge_sharpness, self.flat_share)
    }

    /// Forgets the detected source size, as if the mirror had found no peak.
    pub fn discard_best(&mut self) {
        self.best = None;
        self.decision = None;
    }

    /// Strongest score within one index of `size`, so a peak that sits half an index away still
    /// counts for the neighbouring whole size. `None` outside the evaluated indices.
    pub fn score_near(&self, size: usize) -> Option<f32> {
        let lowest = size.saturating_sub(1).max(self.first_index);
        let highest = (size + 1).min(self.first_index + self.scores.len().checked_sub(1)?);
        (lowest..=highest)
            .map(|index| self.scores[index - self.first_index])
            .max_by(f32::total_cmp)
    }

    /// Size of the top candidate when it is block-aligned inside a codec comb and the rules chose
    /// nothing: possibly a real upscale, but the grid explains it equally well.
    pub fn comb_candidate(&self) -> Option<usize> {
        let top = self.candidates.first()?;
        (self.best.is_none() && self.block_comb && top.block_aligned).then_some(top.size)
    }

    /// The `count` strongest local score maxima with a positive score as `(size, score)`,
    /// strongest first, whether or not they reach the detection threshold.
    pub fn top_peaks(&self, count: usize) -> Vec<(usize, f32)> {
        let mut peaks: Vec<(usize, f32)> = local_maxima(&self.scores, 0.0)
            .into_iter()
            .map(|j| (self.first_index + j, self.scores[j]))
            .collect();
        peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
        peaks.truncate(count);
        peaks
    }
}

impl Analysis {
    /// True if either axis has a best candidate smaller than its length.
    pub fn is_upscaled(&self) -> bool {
        [&self.width, &self.height]
            .iter()
            .any(|axis| axis.best.as_ref().is_some_and(|c| c.size < axis.length))
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum DetectError {
    #[error("frame is {actual_width}x{actual_height}, detector expects {width}x{height}")]
    DimensionMismatch {
        width: usize,
        height: usize,
        actual_width: usize,
        actual_height: usize,
    },
    #[error("no frames added")]
    NoFrames,
}

/// Half-width of the neighbourhood in which a candidate must be a local score maximum.
const PEAK_NEIGHBOURHOOD: usize = 2;
/// Weighted-statistic operating points, set for at most about 1% false positives on native
/// content. Block codecs get a higher threshold because their grid peaks reach further above the
/// noise floor of the scores; the comb level sits above the echoes that a strong mirror leaves at
/// block-aligned positions (a 4x upscale puts one at `L / 2`), but below a real codec comb.
const WEIGHTED_THRESHOLD: f32 = 9.0;
const WEIGHTED_BLOCK_CODEC_THRESHOLD: f32 = 15.0;
const WEIGHTED_COMB_PEAK_SCORE: f32 = 40.0;
/// Operating points of the proportional reading. The joint threshold lets under 1% of native
/// images report a source from the joint score alone (0.6% for the classic statistic, 0.7% for
/// the weighted one, on generated photo sets). The native ceiling separates an axis that was
/// upscaled but missed its own threshold (3% to 7% score below it) from one left at its native
/// size (about 95% score below it). Weighted scores are magnitudes, so their noise sits higher.
const CLASSIC_PROPORTIONAL: ProportionalParams = ProportionalParams {
    threshold: 7.5,
    axis_floor: 2.0,
    support: 5.0,
    native_ceiling: 2.5,
};
const WEIGHTED_PROPORTIONAL: ProportionalParams = ProportionalParams {
    threshold: 9.0,
    axis_floor: 2.0,
    support: 5.0,
    native_ceiling: 3.5,
};
/// Keeps the weighted z finite where no pair contributes (its variance is a sum of products of
/// signal shares, each at most 1).
const WEIGHTED_VARIANCE_FLOOR: f64 = 1e-12;
/// Scales the median absolute deviation to a standard deviation for Gaussian data.
const MAD_TO_SIGMA: f64 = 1.4826;
/// Block-aligned indices at or above `comb_peak_score` needed to call the axis a block comb.
const COMB_MIN_PEAKS: usize = 2;
/// An axis is only judged when a perfect mirror would score this many times the threshold.
/// Calibrated on photos: failed clean upscales attain at most about 1.1x the threshold,
/// successful ones almost always more than 1.4x, and native photos rarely fall below.
const DETECTABILITY_MARGIN: f32 = 1.25;
/// Real detail must reach this share of the axis, or there is too little spectrum to mirror
/// for any plausible upscale factor (up to about 6x). Sharp native photos reach it almost
/// always (7.8% fall short), because natural spectra roll off smoothly.
const MIN_DETAIL_FRACTION: f32 = 0.15;
/// Edge sharpness (see [`detail::edge_sharpness`]) from which an axis counts as pixel-sharp:
/// edges that a smooth upscale of 1.5x or more cannot leave, so the axis is judgeable and
/// natively sharp unless the descale fit says otherwise.
const PIXEL_SHARP_EDGE_RATIO: f32 = 2.0;
/// Share of exactly equal neighbouring samples from which content counts as rendered graphics.
/// Noise and photographs fill their high frequencies without ever being pixel-sharp in this
/// sense (photos stay below 0.45, screenshots sit around 0.9), so they are excluded.
const MIN_FLAT_SHARE: f32 = 0.5;

fn is_pixel_sharp(edge_sharpness: f32, flat_share: f32) -> bool {
    edge_sharpness >= PIXEL_SHARP_EDGE_RATIO && flat_share >= MIN_FLAT_SHARE
}
/// Lower bound (in robust-sigma units) for the competitor score in the dominance test.
pub(crate) const DOMINANCE_COMPETITOR_FLOOR: f32 = 1.0;

/// Accumulates statistics for one axis across frames.
#[derive(Debug, Clone)]
struct AxisAccumulator {
    axis: Axis,
    statistic: MirrorStatistic,
    length: usize,
    range: usize,
    /// Evaluated indices `k`; `None` if the axis is too short for any.
    indices: Option<RangeInclusive<usize>>,
    /// Weighted-statistic sums per mirror centre; untouched by the classic statistic.
    weighted: AxisSums,
    /// Per-index sums, indexed by k; only indices in the evaluated range are meaningful.
    cross: Vec<f64>,
    energy_lo: Vec<f64>,
    energy_hi: Vec<f64>,
    /// Power profile `Σ_lines F[k]²` per index, over every frame.
    power: Vec<f64>,
    /// Neighbouring samples along this axis that are exactly equal, and all neighbouring pairs,
    /// over every frame.
    flat_pairs: u64,
    pairs: u64,
    /// Number of (line, i, frame) terms behind every evaluated index. `sqrt(n)` is constant
    /// per axis, so it cancels in the median/MAD normalization; it is kept to match the
    /// documented formula. For the weighted statistic: lines times the effective pair count.
    terms: u64,
}

/// Multi-frame detector for a fixed frame size.
#[derive(Debug, Clone)]
pub struct Detector {
    params: DetectorParams,
    width: usize,
    height: usize,
    horizontal: AxisAccumulator,
    vertical: AxisAccumulator,
    frames: usize,
}

impl AxisAccumulator {
    fn new(axis: Axis, length: usize, params: &DetectorParams) -> Self {
        Self {
            axis,
            statistic: params.statistic,
            length,
            range: params.range,
            indices: evaluated_indices(length, params),
            weighted: AxisSums::zeros(length),
            cross: vec![0.0; length],
            energy_lo: vec![0.0; length],
            energy_hi: vec![0.0; length],
            power: vec![0.0; length],
            flat_pairs: 0,
            pairs: 0,
            terms: 0,
        }
    }

    /// Accumulates every line (`length` consecutive coefficients) of `spectrum`.
    fn add_lines(&mut self, spectrum: &[f32]) {
        let Some(indices) = self.indices.clone() else {
            return;
        };
        let merged = spectrum
            .par_chunks(self.length)
            .fold(
                || self.empty_like(),
                |mut sums, line| {
                    sums.add_line(line, &indices);
                    sums
                },
            )
            .reduce(
                || self.empty_like(),
                |mut a, b| {
                    a.merge(&b);
                    a
                },
            );
        self.merge(&merged);
    }

    /// Accumulates the statistics of a row-major `spectrum` whose lines are its columns.
    ///
    /// For index `k` the mirror terms pair whole rows `k - i` and `k + i`, so the work is
    /// contiguous dot products; each `k` is independent and handled in parallel.
    fn add_columns(&mut self, spectrum: &[f32], row_len: usize) {
        let Some(indices) = self.indices.clone() else {
            return;
        };
        let row = |r: usize| &spectrum[r * row_len..(r + 1) * row_len];
        let row_energy: Vec<f64> = spectrum.par_chunks(row_len).map(squared_norm).collect();
        let range = self.range;
        let sums: Vec<f64> = indices
            .clone()
            .into_par_iter()
            .map(|k| (1..=range).map(|i| dot(row(k - i), row(k + i))).sum())
            .collect();
        for (total, &energy) in self.power.iter_mut().zip(&row_energy) {
            *total += energy;
        }
        for (k, cross) in indices.zip(sums) {
            self.cross[k] += cross;
            self.energy_lo[k] += (k - range..k).map(|r| row_energy[r]).sum::<f64>();
            self.energy_hi[k] += (k + 1..=k + range).map(|r| row_energy[r]).sum::<f64>();
        }
        self.terms += (row_len * range) as u64;
    }

    fn empty_like(&self) -> Self {
        Self {
            indices: self.indices.clone(),
            weighted: AxisSums::zeros(0),
            cross: vec![0.0; self.length],
            energy_lo: vec![0.0; self.length],
            energy_hi: vec![0.0; self.length],
            power: vec![0.0; self.length],
            flat_pairs: 0,
            pairs: 0,
            terms: 0,
            axis: self.axis,
            statistic: self.statistic,
            length: self.length,
            range: self.range,
        }
    }

    /// Accumulates the whitened spectrum of this axis and its power profile.
    fn add_weighted(&mut self, columns: &AxisColumns, power: &[f64]) {
        if self.indices.is_none() {
            return;
        }
        self.weighted.add_columns(columns);
        for (total, &line_power) in self.power.iter_mut().zip(power) {
            *total += line_power;
        }
        let lines = columns.gain.len() / self.length;
        self.terms += (lines as f64 * weighted::effective_pairs(self.length)).round() as u64;
    }

    fn add_line(&mut self, line: &[f32], indices: &RangeInclusive<usize>) {
        for (total, &coefficient) in self.power.iter_mut().zip(line) {
            *total += f64::from(coefficient) * f64::from(coefficient);
        }
        for k in indices.clone() {
            let below = line[k - self.range..k].iter().rev();
            let above = line[k + 1..=k + self.range].iter();
            let (mut cross, mut lo, mut hi) = (0.0f64, 0.0f64, 0.0f64);
            for (&l, &h) in below.zip(above) {
                let (l, h) = (f64::from(l), f64::from(h));
                cross += l * h;
                lo += l * l;
                hi += h * h;
            }
            self.cross[k] += cross;
            self.energy_lo[k] += lo;
            self.energy_hi[k] += hi;
        }
        self.terms += self.range as u64;
    }

    fn merge(&mut self, other: &Self) {
        for k in 0..self.length {
            self.cross[k] += other.cross[k];
            self.energy_lo[k] += other.energy_lo[k];
            self.energy_hi[k] += other.energy_hi[k];
            self.power[k] += other.power[k];
        }
        self.terms += other.terms;
    }

    fn result(&self, params: &DetectorParams) -> AxisResult {
        let Some(indices) = self.indices.clone() else {
            return AxisResult {
                axis: self.axis,
                length: self.length,
                candidates: Vec::new(),
                best: None,
                decision: None,
                block_comb: false,
                evaluable: false,
                effective_detail: 0,
                edge_sharpness: 0.0,
                flat_share: 0.0,
                detail_sufficient: false,
                first_index: 0,
                scores: Vec::new(),
                power_profile_log10: Vec::new(),
            };
        };
        let first_index = *indices.start();
        let normalized = self.normalized_scores(&indices);
        let evaluable = normalized.is_some();
        let (scores, null_spread) =
            normalized.unwrap_or_else(|| (vec![0.0; indices.clone().count()], 0.0));
        let detail_profile = if evaluable {
            detail::detail_profile(&self.power)
        } else {
            detail::DetailProfile::empty()
        };
        let effective_detail = detail_profile.effective_detail;
        let edge_sharpness = if evaluable {
            detail::edge_sharpness(&self.power) as f32
        } else {
            0.0
        };
        let flat_share = self.flat_pairs as f32 / self.pairs.max(1) as f32;
        let pixel_sharp = is_pixel_sharp(edge_sharpness, flat_share);
        let detail_sufficient = evaluable
            && (pixel_sharp
                || (self.attainable_score(null_spread) >= DETECTABILITY_MARGIN * params.threshold
                    && effective_detail as f32 >= MIN_DETAIL_FRACTION * self.length as f32));

        let is_aligned = |k: usize| is_block_aligned(k, self.length, &params.block_sizes);
        let line = ScoreLine {
            scores: &scores,
            first_index,
            length: self.length,
        };
        let block_comb = params.assume_block_grid
            || has_block_comb(&scores, first_index, params.comb_peak_score, is_aligned);
        let mut candidates = local_maxima(&scores, params.threshold)
            .into_iter()
            .map(|j| Candidate {
                size: first_index + j,
                score: scores[j],
                block_aligned: is_aligned(first_index + j),
            })
            .collect::<Vec<_>>();
        candidates.sort_by(|a, b| b.score.total_cmp(&a.score));

        let selection = if params.assume_block_grid {
            block_grid::select(&line, params, is_aligned)
        } else {
            select_best(&candidates, block_comb, params.aligned_dominance, |size| {
                indices
                    .clone()
                    .filter(|&k| k != size && is_aligned(k))
                    .map(|k| scores[k - first_index])
                    .max_by(f32::total_cmp)
            })
            .map(|candidate| Selection {
                candidate,
                decision: Decision::Mirror,
            })
        };
        let (best, decision) =
            selection.map_or((None, None), |s| (Some(s.candidate), Some(s.decision)));
        candidates.truncate(params.max_candidates);

        AxisResult {
            axis: self.axis,
            length: self.length,
            candidates,
            best,
            decision,
            block_comb,
            evaluable,
            effective_detail,
            edge_sharpness,
            flat_share,
            detail_sufficient,
            first_index,
            scores,
            power_profile_log10: detail_profile.log10_power,
        }
    }

    /// Score a perfect mirror (correlation -1) would reach given the spread of scores at
    /// indices with no mirror. Structured content widens that spread, so some images can't
    /// reach the threshold even when upscaled cleanly.
    fn attainable_score(&self, null_spread: f64) -> f32 {
        ((self.terms as f64).sqrt() / null_spread) as f32
    }

    /// Robust scores over `indices` and the spread they were divided by (see [`robust_normalize`]).
    fn normalized_scores(&self, indices: &RangeInclusive<usize>) -> Option<(Vec<f32>, f64)> {
        match self.statistic {
            MirrorStatistic::Classic => {
                let raw: Vec<f64> = indices.clone().map(|k| self.raw_z(k)).collect();
                robust_normalize(&raw)
            }
            MirrorStatistic::Weighted => self.weighted_scores(indices),
        }
    }

    /// Each centre kind is standardized on its own, then the stronger magnitude wins: the sign
    /// is discarded because the phase of the mirror decides which kind carries it.
    fn weighted_scores(&self, indices: &RangeInclusive<usize>) -> Option<(Vec<f32>, f64)> {
        let standardized = |sums: &weighted::CentreSums| {
            let raw: Vec<f64> = indices
                .clone()
                .map(|k| sums.correlation[k] / sums.variance[k].max(WEIGHTED_VARIANCE_FLOOR).sqrt())
                .collect();
            robust_normalize(&raw)
        };
        let (integer, integer_spread) = standardized(&self.weighted.integer)?;
        let (half, half_spread) = standardized(&self.weighted.half)?;
        let scores = integer
            .iter()
            .zip(&half)
            .map(|(&a, &b)| a.abs().max(b.abs()))
            .collect();
        Some((scores, integer_spread.midpoint(half_spread)))
    }

    fn raw_z(&self, k: usize) -> f64 {
        let denominator = (self.energy_lo[k] * self.energy_hi[k]).sqrt();
        if denominator == 0.0 {
            0.0
        } else {
            -self.cross[k] / denominator * (self.terms as f64).sqrt()
        }
    }
}

/// Independent partial sums let the f64 reductions below vectorize.
const DOT_LANES: usize = 8;

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut lanes = [0.0f64; DOT_LANES];
    let (a_chunks, a_tail) = a.as_chunks::<DOT_LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<DOT_LANES>();
    let tail: f64 = a_tail
        .iter()
        .zip(b_tail)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum();
    for (ca, cb) in a_chunks.iter().zip(b_chunks) {
        for lane in 0..DOT_LANES {
            lanes[lane] += f64::from(ca[lane]) * f64::from(cb[lane]);
        }
    }
    lanes.iter().sum::<f64>() + tail
}

fn squared_norm(a: &[f32]) -> f64 {
    dot(a, a)
}

/// `Σ_lines F[k]²` along x (per column) and along y (per row).
fn axis_power(spectrum: &Plane) -> (Vec<f64>, Vec<f64>) {
    let width = spectrum.width();
    let row_power: Vec<f64> = spectrum
        .data()
        .par_chunks(width)
        .map(squared_norm)
        .collect();
    let column_power = spectrum
        .data()
        .par_chunks(width)
        .fold(
            || vec![0.0; width],
            |mut totals, row| {
                for (total, &value) in totals.iter_mut().zip(row) {
                    *total += f64::from(value) * f64::from(value);
                }
                totals
            },
        )
        .reduce(
            || vec![0.0; width],
            |mut a, b| {
                for (a, b) in a.iter_mut().zip(b) {
                    *a += b;
                }
                a
            },
        );
    (column_power, row_power)
}

/// Indices `k` with a full mirror window on both sides and above the `min_fraction` floor.
/// Saturating arithmetic keeps absurd parameters from overflowing; they just yield `None`.
fn evaluated_indices(length: usize, params: &DetectorParams) -> Option<RangeInclusive<usize>> {
    let first_with_window = params.range.checked_add(1)?;
    let k_max = length.checked_sub(first_with_window)?;
    let fractional_min = (params.min_fraction.clamp(0.0, 1.0) * length as f32).ceil() as usize;
    let k_min = first_with_window.max(fractional_min);
    (k_min <= k_max).then_some(k_min..=k_max)
}

/// True when `k * block` is a multiple of `length` for one of `block_sizes` (zero is ignored).
pub fn is_block_aligned(k: usize, length: usize, block_sizes: &[usize]) -> bool {
    block_sizes
        .iter()
        .filter(|&&block| block > 0)
        .any(|&block| {
            k.checked_mul(block)
                .is_some_and(|p| p.is_multiple_of(length))
        })
}

fn has_block_comb(
    scores: &[f32],
    first_index: usize,
    min_peak_score: f32,
    is_aligned: impl Fn(usize) -> bool,
) -> bool {
    scores
        .iter()
        .enumerate()
        .filter(|&(j, &score)| score >= min_peak_score && is_aligned(first_index + j))
        .nth(COMB_MIN_PEAKS - 1)
        .is_some()
}

/// Scores and the robust spread they were divided by; `None` when the spread is zero (flat
/// input), where scores are undefined.
fn robust_normalize(raw: &[f64]) -> Option<(Vec<f32>, f64)> {
    let center = median(raw);
    let deviations: Vec<f64> = raw.iter().map(|v| (v - center).abs()).collect();
    let spread = MAD_TO_SIGMA * median(&deviations);
    (spread != 0.0).then(|| {
        let scores = raw.iter().map(|v| ((v - center) / spread) as f32).collect();
        (scores, spread)
    })
}

/// Positions whose score reaches `threshold` and is not beaten within the neighbourhood.
/// On plateaus only the first position is reported. Positions closer than the neighbourhood
/// to either end are skipped: their peak status can't be verified.
pub(crate) fn local_maxima(scores: &[f32], threshold: f32) -> Vec<usize> {
    let interior = PEAK_NEIGHBOURHOOD..scores.len().saturating_sub(PEAK_NEIGHBOURHOOD);
    interior
        .filter(|&j| {
            let score = scores[j];
            let before = &scores[j - PEAK_NEIGHBOURHOOD..j];
            let after = &scores[j + 1..=j + PEAK_NEIGHBOURHOOD];
            score >= threshold
                && before.iter().all(|&s| s < score)
                && after.iter().all(|&s| s <= score)
        })
        .collect()
}

/// `candidates` must be sorted by descending score.
fn select_best(
    candidates: &[Candidate],
    block_comb: bool,
    aligned_dominance: f32,
    strongest_other_aligned: impl Fn(usize) -> Option<f32>,
) -> Option<Candidate> {
    let top = candidates.first()?;
    if top.block_aligned && !block_comb {
        // Floor the competitor at the noise level so a negative competitor can't make
        // the ratio test pass trivially.
        let dominates = strongest_other_aligned(top.size).is_none_or(|other| {
            top.score >= aligned_dominance * other.max(DOMINANCE_COMPETITOR_FLOOR)
        });
        if dominates {
            return Some(top.clone());
        }
    }
    candidates.iter().find(|c| !c.block_aligned).cloned()
}

impl Detector {
    pub fn new(width: usize, height: usize, params: DetectorParams) -> Self {
        Self {
            horizontal: AxisAccumulator::new(Axis::Horizontal, width, &params),
            vertical: AxisAccumulator::new(Axis::Vertical, height, &params),
            params,
            width,
            height,
            frames: 0,
        }
    }

    pub fn params(&self) -> &DetectorParams {
        &self.params
    }

    /// Transforms `luma` (must match the detector's dimensions) and accumulates both axes.
    pub fn add_frame(&mut self, luma: &Plane) -> Result<(), DetectError> {
        self.check_size(luma)?;
        self.add_flatness(luma);
        self.add_spectrum(&dct2_2d(luma));
        Ok(())
    }

    fn add_flatness(&mut self, luma: &Plane) {
        let (width, height) = (luma.width(), luma.height());
        let rows: Vec<&[f32]> = (0..height).map(|y| luma.row(y)).collect();
        let horizontal: u64 = rows
            .iter()
            .map(|row| row.windows(2).filter(|pair| pair[0] == pair[1]).count() as u64)
            .sum();
        let vertical: u64 = rows
            .windows(2)
            .map(|pair| pair[0].iter().zip(pair[1]).filter(|(a, b)| a == b).count() as u64)
            .sum();
        self.horizontal.flat_pairs += horizontal;
        self.horizontal.pairs += (height * (width - 1)) as u64;
        self.vertical.flat_pairs += vertical;
        self.vertical.pairs += ((height - 1) * width) as u64;
    }

    fn check_size(&self, luma: &Plane) -> Result<(), DetectError> {
        if luma.width() == self.width && luma.height() == self.height {
            return Ok(());
        }
        Err(DetectError::DimensionMismatch {
            width: self.width,
            height: self.height,
            actual_width: luma.width(),
            actual_height: luma.height(),
        })
    }

    fn add_spectrum(&mut self, spectrum: &Plane) {
        match self.params.statistic {
            MirrorStatistic::Classic => {
                self.horizontal.add_lines(spectrum.data());
                self.vertical.add_columns(spectrum.data(), self.width);
            }
            MirrorStatistic::Weighted => self.add_weighted_frame(spectrum),
        }
        self.frames += 1;
    }

    fn add_weighted_frame(&mut self, spectrum: &Plane) {
        let whitened = weighted::snr_spectrum(spectrum);
        let (column_power, row_power) = axis_power(spectrum);
        let across = whitened.transposed();
        self.horizontal
            .add_weighted(&AxisColumns::new(&across.gain, &across.snr), &column_power);
        self.vertical
            .add_weighted(&AxisColumns::new(&whitened.gain, &whitened.snr), &row_power);
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Computes scores and candidates from everything accumulated so far.
    /// Cheap enough to call after every frame for progressive UI updates.
    pub fn analysis(&self) -> Result<Analysis, DetectError> {
        if self.frames == 0 {
            return Err(DetectError::NoFrames);
        }
        Ok(Analysis {
            width: self.horizontal.result(&self.params),
            height: self.vertical.result(&self.params),
            frames: self.frames,
        })
    }
}

/// Two detectors of different statistics fed from one transform per frame: the first drives the
/// decision, the second is a cross-check.
#[derive(Debug, Clone)]
pub struct PairedDetector {
    primary: Detector,
    companion: Option<Detector>,
}

impl PairedDetector {
    /// `params` drives the primary detector; the companion uses [`DetectorParams::companion`].
    pub fn new(width: usize, height: usize, params: DetectorParams) -> Self {
        Self {
            companion: Some(Detector::new(width, height, params.companion())),
            primary: Detector::new(width, height, params),
        }
    }

    /// Only the primary detector runs; the companion's cost is not paid.
    pub fn primary_only(width: usize, height: usize, params: DetectorParams) -> Self {
        Self {
            companion: None,
            primary: Detector::new(width, height, params),
        }
    }

    pub fn add_frame(&mut self, luma: &Plane) -> Result<(), DetectError> {
        self.primary.check_size(luma)?;
        let spectrum = dct2_2d(luma);
        self.primary.add_flatness(luma);
        self.primary.add_spectrum(&spectrum);
        if let Some(companion) = &mut self.companion {
            companion.add_flatness(luma);
            companion.add_spectrum(&spectrum);
        }
        Ok(())
    }

    pub fn primary(&self) -> &Detector {
        &self.primary
    }

    pub fn companion(&self) -> Option<&Detector> {
        self.companion.as_ref()
    }
}

/// Convenience: single-frame analysis with the given parameters.
pub fn analyze_plane(luma: &Plane, params: DetectorParams) -> Analysis {
    let mut detector = Detector::new(luma.width(), luma.height(), params);
    detector
        .add_frame(luma)
        .expect("dimensions match by construction");
    detector
        .analysis()
        .expect("one frame was added by construction")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resample::{Kernel, resize};
    use crate::synth::{add_gaussian_noise, flat_runs, natural_field, quantize};

    const SOURCE: (usize, usize) = (640, 360);
    const TARGET: (usize, usize) = (960, 540);
    const NATURAL_BETA: f32 = 2.0;
    const EIGHT_BIT_LEVELS: u32 = 256;
    const MAX_RUN: usize = 12;
    const NOISE_SIGMA: f32 = 0.1;

    fn upscaled(
        source: (usize, usize),
        target: (usize, usize),
        kernel: Kernel,
        seed: u64,
    ) -> Plane {
        let field = natural_field(source.0, source.1, NATURAL_BETA, seed);
        resize(&field, target.0, target.1, kernel)
    }

    fn quantized(mut plane: Plane) -> Plane {
        quantize(&mut plane, EIGHT_BIT_LEVELS);
        plane
    }

    fn best_size(axis: &AxisResult) -> Option<usize> {
        axis.best.as_ref().map(|c| c.size)
    }

    fn describe(axis: &AxisResult) -> String {
        format!(
            "{:?}: best {:?}, top {:?}",
            axis.axis,
            axis.best,
            axis.candidates.first()
        )
    }

    fn score_at(axis: &AxisResult, size: usize) -> f32 {
        axis.scores[size - axis.first_index]
    }

    fn max_score(axis: &AxisResult) -> f32 {
        axis.scores.iter().copied().fold(f32::MIN, f32::max)
    }

    fn assert_detects(analysis: &Analysis, expected: (usize, usize)) {
        assert_eq!(
            best_size(&analysis.width),
            Some(expected.0),
            "{}",
            describe(&analysis.width)
        );
        assert_eq!(
            best_size(&analysis.height),
            Some(expected.1),
            "{}",
            describe(&analysis.height)
        );
    }

    #[test]
    fn detects_one_and_a_half_x_upscale_for_each_kernel() {
        let kernels = [
            Kernel::Bilinear,
            Kernel::CATMULL_ROM,
            Kernel::MITCHELL,
            Kernel::LANCZOS3,
        ];
        for kernel in kernels {
            let image = quantized(upscaled(SOURCE, TARGET, kernel, 1));
            let analysis = analyze_plane(&image, DetectorParams::default());
            println!(
                "{}: width {:?} height {:?}",
                kernel, analysis.width.best, analysis.height.best
            );
            assert_detects(&analysis, SOURCE);
            assert!(analysis.is_upscaled());
        }
    }

    #[test]
    fn native_content_is_not_flagged() {
        let image = quantized(natural_field(TARGET.0, TARGET.1, NATURAL_BETA, 2));
        let analysis = analyze_plane(&image, DetectorParams::default());
        println!(
            "native max scores: width {} height {}",
            max_score(&analysis.width),
            max_score(&analysis.height)
        );
        assert_eq!(analysis.width.best, None);
        assert_eq!(analysis.height.best, None);
        assert!(!analysis.is_upscaled());
    }

    fn rendered_graphics() -> Plane {
        quantized(flat_runs(TARGET.0, TARGET.1, MAX_RUN, 6))
    }

    #[test]
    fn rendered_graphics_are_flat_and_pixel_sharp_along_their_rows() {
        let analysis = analyze_plane(&rendered_graphics(), DetectorParams::default());
        let axis = &analysis.width;
        assert!(axis.flat_share >= MIN_FLAT_SHARE, "{}", axis.flat_share);
        assert!(axis.is_pixel_sharp(), "{}", axis.edge_sharpness);
        assert!(axis.detail_sufficient);
    }

    #[test]
    fn a_smooth_upscale_of_graphics_is_not_pixel_sharp() {
        let source = quantized(flat_runs(SOURCE.0, SOURCE.1, MAX_RUN, 6));
        let image = quantized(resize(&source, TARGET.0, TARGET.1, Kernel::CATMULL_ROM));
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert!(
            !analysis.width.is_pixel_sharp(),
            "{}",
            analysis.width.edge_sharpness
        );
    }

    #[test]
    fn noise_and_photographs_are_not_flat() {
        let mut noise = Plane::new(TARGET.0, TARGET.1, vec![0.5; TARGET.0 * TARGET.1]).unwrap();
        add_gaussian_noise(&mut noise, NOISE_SIGMA, 7);
        let photograph = quantized(natural_field(TARGET.0, TARGET.1, NATURAL_BETA, 8));
        for image in [quantized(noise), photograph] {
            let analysis = analyze_plane(&image, DetectorParams::default());
            for axis in [&analysis.width, &analysis.height] {
                assert!(axis.flat_share < MIN_FLAT_SHARE, "{}", axis.flat_share);
                assert!(!axis.is_pixel_sharp());
            }
        }
    }

    #[test]
    fn exact_two_x_upscale_wins_by_dominance() {
        let image = quantized(upscaled((480, 270), TARGET, Kernel::CATMULL_ROM, 3));
        let analysis = analyze_plane(&image, DetectorParams::default());
        for axis in [&analysis.width, &analysis.height] {
            let best = axis.best.as_ref().expect("2x must be detected");
            assert!(best.block_aligned);
            assert_eq!(axis.decision, Some(Decision::Mirror));
            let other_aligned_max = axis
                .scores
                .iter()
                .enumerate()
                .map(|(j, &s)| (axis.first_index + j, s))
                .filter(|&(k, _)| k != best.size && (k * 8) % axis.length == 0)
                .map(|(_, s)| s)
                .fold(f32::MIN, f32::max);
            println!(
                "2x {:?}: score {} vs other aligned max {} (ratio {})",
                axis.axis,
                best.score,
                other_aligned_max,
                best.score / other_aligned_max
            );
        }
        assert_detects(&analysis, (480, 270));
    }

    #[test]
    fn survives_mild_noise() {
        let mut image = upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 4);
        add_gaussian_noise(&mut image, 2.0 / 255.0, 40);
        let analysis = analyze_plane(&quantized(image), DetectorParams::default());
        println!(
            "noisy: {:?} {:?}",
            analysis.width.best, analysis.height.best
        );
        assert_detects(&analysis, SOURCE);
    }

    /// Pooled score should grow roughly with sqrt(frames), i.e. about 2x for 4 frames. Averaging
    /// over several seed groups and requiring only `POOLING_MIN_GAIN` keeps the test far from
    /// the noise of any single draw.
    #[test]
    fn pooling_frames_beats_single_frames_under_heavy_noise() {
        const FRAMES_PER_GROUP: u64 = 4;
        const GROUPS: u64 = 3;
        const POOLING_MIN_GAIN: f32 = 1.3;
        let (mut single_scores, mut pooled_scores) = (Vec::new(), Vec::new());
        for group in 0..GROUPS {
            let mut detector = Detector::new(TARGET.0, TARGET.1, DetectorParams::default());
            for frame in 0..FRAMES_PER_GROUP {
                let seed = group * FRAMES_PER_GROUP + frame;
                let mut image = upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 10 + seed);
                add_gaussian_noise(&mut image, 8.0 / 255.0, 100 + seed);
                let image = quantized(image);
                let single = analyze_plane(&image, DetectorParams::default());
                single_scores.push(score_at(&single.width, SOURCE.0));
                detector.add_frame(&image).unwrap();
            }
            let pooled = detector.analysis().unwrap();
            assert_eq!(pooled.frames, FRAMES_PER_GROUP as usize);
            assert_detects(&pooled, SOURCE);
            pooled_scores.push(score_at(&pooled.width, SOURCE.0));
        }
        let mean = |scores: &[f32]| scores.iter().sum::<f32>() / scores.len() as f32;
        let (mean_single, mean_pooled) = (mean(&single_scores), mean(&pooled_scores));
        println!("pooled {mean_pooled} vs mean single {mean_single}");
        assert!(mean_pooled > POOLING_MIN_GAIN * mean_single);
    }

    fn weighted() -> DetectorParams {
        DetectorParams::for_statistic(MirrorStatistic::Weighted)
    }

    /// Both axes within `tolerance` pixels of `expected`.
    fn assert_detects_within(analysis: &Analysis, expected: (usize, usize), tolerance: usize) {
        for (axis, expected) in [
            (&analysis.width, expected.0),
            (&analysis.height, expected.1),
        ] {
            let found =
                best_size(axis).unwrap_or_else(|| panic!("nothing found: {}", describe(axis)));
            assert!(
                found.abs_diff(expected) <= tolerance,
                "expected {expected}, found {found}"
            );
        }
    }

    #[test]
    fn weighted_detects_one_and_a_half_x_upscale_for_each_kernel() {
        let kernels = [
            Kernel::Bilinear,
            Kernel::CATMULL_ROM,
            Kernel::MITCHELL,
            Kernel::LANCZOS3,
        ];
        for kernel in kernels {
            let image = quantized(upscaled(SOURCE, TARGET, kernel, 1));
            let analysis = analyze_plane(&image, weighted());
            assert_detects(&analysis, SOURCE);
        }
    }

    #[test]
    fn weighted_does_not_flag_native_content() {
        let image = quantized(natural_field(TARGET.0, TARGET.1, NATURAL_BETA, 2));
        let analysis = analyze_plane(&image, weighted());
        assert!(!analysis.is_upscaled(), "{}", describe(&analysis.width));
    }

    #[test]
    fn weighted_exact_two_x_upscale_is_found_despite_block_alignment() {
        let image = quantized(upscaled((480, 270), TARGET, Kernel::CATMULL_ROM, 3));
        assert_detects(&analyze_plane(&image, weighted()), (480, 270));
    }

    /// A crop of the upscaled image moves the mirror by a fraction of a coefficient, which the
    /// classic whole-coefficient window cannot follow but the half-integer centres can.
    #[test]
    fn weighted_finds_the_source_size_after_a_crop() {
        const CROPS: [usize; 3] = [1, 3, 5];
        let full = quantized(upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 6));
        for crop in CROPS {
            let cropped = full.cropped(crate::crop::Rect {
                x: crop,
                y: crop,
                width: TARGET.0 - crop,
                height: TARGET.1 - crop,
            });
            let expected = (
                (cropped.width() * SOURCE.0).div_ceil(TARGET.0),
                (cropped.height() * SOURCE.1).div_ceil(TARGET.1),
            );
            let analysis = analyze_plane(&cropped, weighted());
            assert_detects_within(&analysis, expected, 1);
        }
    }

    /// Whitening by local power and signal share lets weak mirrored detail count, so noise that
    /// buries the classic window's few strong coefficients does not hide the upscale.
    #[test]
    fn weighted_sees_a_noisy_upscale_the_classic_window_misses() {
        const NOISE_SIGMA_LEVELS: f32 = 12.0;
        let mut image = upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 4);
        add_gaussian_noise(&mut image, NOISE_SIGMA_LEVELS / 255.0, 40);
        let image = quantized(image);
        let classic = analyze_plane(&image, DetectorParams::default());
        let weighted = analyze_plane(&image, weighted());
        assert!(
            best_size(&classic.width).is_none(),
            "classic unexpectedly succeeded: {}",
            describe(&classic.width)
        );
        assert_detects(&weighted, SOURCE);
    }

    #[test]
    fn weighted_pooling_adds_frames_up() {
        const FRAMES: u64 = 3;
        let mut detector = Detector::new(TARGET.0, TARGET.1, weighted());
        let mut single_scores = Vec::new();
        for seed in 0..FRAMES {
            let mut image = upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 20 + seed);
            add_gaussian_noise(&mut image, 16.0 / 255.0, 200 + seed);
            let image = quantized(image);
            single_scores.push(score_at(&analyze_plane(&image, weighted()).width, SOURCE.0));
            detector.add_frame(&image).unwrap();
        }
        let pooled = detector.analysis().unwrap();
        assert_eq!(pooled.frames, FRAMES as usize);
        let mean_single = single_scores.iter().sum::<f32>() / single_scores.len() as f32;
        assert!(
            score_at(&pooled.width, SOURCE.0) > mean_single,
            "pooled {} vs mean single {mean_single}",
            score_at(&pooled.width, SOURCE.0)
        );
    }

    #[test]
    fn weighted_transposed_image_swaps_axis_results() {
        let image = quantized(upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 5));
        let direct = analyze_plane(&image, weighted());
        let transposed = analyze_plane(&image.transposed(), weighted());
        assert_eq!(best_size(&direct.width), best_size(&transposed.height));
        assert_eq!(best_size(&direct.height), best_size(&transposed.width));
    }

    #[test]
    fn rejects_bad_usage() {
        let detector = Detector::new(64, 48, DetectorParams::default());
        assert_eq!(detector.analysis().unwrap_err(), DetectError::NoFrames);

        let mut detector = detector;
        let wrong = Plane::zeros(48, 64).unwrap();
        assert_eq!(
            detector.add_frame(&wrong).unwrap_err(),
            DetectError::DimensionMismatch {
                width: 64,
                height: 48,
                actual_width: 48,
                actual_height: 64
            }
        );
    }

    #[test]
    fn axis_shorter_than_range_has_no_scores() {
        let image = Plane::new(16, 16, vec![0.5; 256]).unwrap();
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert!(analysis.width.scores.is_empty());
        assert_eq!(analysis.width.best, None);
    }

    #[test]
    fn range_larger_than_axis_is_harmless() {
        let image = Plane::new(64, 48, vec![0.5; 64 * 48]).unwrap();
        for range in [64, 1000, usize::MAX] {
            let params = DetectorParams {
                range,
                ..DetectorParams::default()
            };
            let analysis = analyze_plane(&image, params);
            for axis in [&analysis.width, &analysis.height] {
                assert!(axis.scores.is_empty() && axis.best.is_none() && !axis.evaluable);
            }
        }
    }

    #[test]
    fn nonsensical_min_fraction_does_not_panic() {
        let image = Plane::new(64, 48, vec![0.5; 64 * 48]).unwrap();
        for min_fraction in [-1.0, 2.0, f32::NAN, f32::INFINITY] {
            let params = DetectorParams {
                min_fraction,
                ..DetectorParams::default()
            };
            analyze_plane(&image, params);
        }
    }

    #[test]
    fn flat_image_is_not_evaluable() {
        let image = Plane::new(64, 64, vec![0.5; 64 * 64]).unwrap();
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert!(!analysis.width.evaluable);
        assert!(!analysis.height.evaluable);
        assert_eq!(analysis.width.best, None);
    }

    #[test]
    fn textured_image_is_evaluable() {
        let image = quantized(natural_field(TARGET.0, TARGET.1, NATURAL_BETA, 2));
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert!(analysis.width.evaluable && analysis.height.evaluable);
    }

    #[test]
    fn sharp_content_is_sufficient_for_judging() {
        const TEXTURE_SIGMA: f32 = 20.0 / 255.0;
        let textured = |width, height, seed| {
            let mut field = natural_field(width, height, NATURAL_BETA, seed);
            add_gaussian_noise(&mut field, TEXTURE_SIGMA, seed);
            field
        };
        for image in [
            quantized(textured(TARGET.0, TARGET.1, 2)),
            quantized(resize(
                &textured(SOURCE.0, SOURCE.1, 3),
                TARGET.0,
                TARGET.1,
                Kernel::CATMULL_ROM,
            )),
        ] {
            let analysis = analyze_plane(&image, DetectorParams::default());
            for axis in [&analysis.width, &analysis.height] {
                assert!(
                    axis.detail_sufficient,
                    "{} detail {}/{}",
                    describe(axis),
                    axis.effective_detail,
                    axis.length
                );
            }
        }
    }

    #[test]
    fn heavily_blurred_native_content_is_insufficient() {
        const BLUR_FACTOR: usize = 16;
        let field = natural_field(
            TARGET.0 / BLUR_FACTOR,
            TARGET.1 / BLUR_FACTOR,
            NATURAL_BETA,
            5,
        );
        let image = quantized(resize(&field, TARGET.0, TARGET.1, Kernel::LANCZOS3));
        let analysis = analyze_plane(&image, DetectorParams::default());
        for axis in [&analysis.width, &analysis.height] {
            println!(
                "blurred {:?}: detail {}/{} sufficient {}",
                axis.axis, axis.effective_detail, axis.length, axis.detail_sufficient
            );
            assert!(!axis.detail_sufficient);
            assert!(axis.effective_detail < axis.length / 2);
        }
    }

    #[test]
    fn flat_image_has_no_detail() {
        let image = Plane::new(64, 64, vec![0.5; 64 * 64]).unwrap();
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert_eq!(analysis.width.effective_detail, 0);
        assert!(!analysis.width.detail_sufficient);
    }

    #[test]
    fn horizontal_only_upscale_leaves_height_native() {
        let image = quantized(upscaled((640, 540), TARGET, Kernel::CATMULL_ROM, 6));
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert_eq!(best_size(&analysis.width), Some(640));
        assert_eq!(
            best_size(&analysis.height),
            None,
            "{}",
            describe(&analysis.height)
        );
    }

    #[test]
    fn vertical_only_upscale_leaves_width_native() {
        let image = quantized(upscaled((960, 360), TARGET, Kernel::CATMULL_ROM, 7));
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert_eq!(
            best_size(&analysis.width),
            None,
            "{}",
            describe(&analysis.width)
        );
        assert_eq!(best_size(&analysis.height), Some(360));
    }

    #[test]
    fn transposed_image_swaps_axis_results() {
        let image = quantized(upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 8));
        let direct = analyze_plane(&image, DetectorParams::default());
        let transposed = analyze_plane(&image.transposed(), DetectorParams::default());
        assert_eq!(best_size(&direct.width), best_size(&transposed.height));
        assert_eq!(best_size(&direct.height), best_size(&transposed.width));
        let peak = max_score(&direct.width);
        let score_gap =
            (score_at(&direct.width, SOURCE.0) - score_at(&transposed.height, SOURCE.0)).abs();
        assert!(score_gap < 0.01 * peak, "gap {score_gap} vs peak {peak}");
    }

    #[test]
    fn odd_and_prime_sizes_are_detected() {
        let image = quantized(upscaled((307, 181), (461, 271), Kernel::CATMULL_ROM, 9));
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert_detects(&analysis, (307, 181));
    }

    #[test]
    fn max_candidates_truncates_without_changing_best() {
        const LOW_THRESHOLD: f32 = 2.0;
        let image = quantized(upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 1));
        let params = |max_candidates| DetectorParams {
            threshold: LOW_THRESHOLD,
            max_candidates,
            ..DetectorParams::default()
        };
        let full = analyze_plane(&image, params(usize::MAX));
        let truncated = analyze_plane(&image, params(2));
        assert!(full.width.candidates.len() > 2);
        assert_eq!(truncated.width.candidates, full.width.candidates[..2]);
        assert_eq!(truncated.width.best, full.width.best);
    }

    #[test]
    fn zero_block_size_is_ignored() {
        assert!(!is_block_aligned(5, 960, &[0]));
        assert!(is_block_aligned(480, 960, &[0, 8]));
    }

    #[test]
    fn block_comb_needs_two_aligned_peaks_at_or_above_threshold() {
        let aligned = |k: usize| k.is_multiple_of(4);
        let threshold = 10.0;
        let comb = |scores: &[f32]| has_block_comb(scores, 0, threshold, aligned);
        // Peaks at aligned indices 0 and 4 are enough, even when they are not local maxima.
        assert!(comb(&[10.0, 11.0, 12.0, 13.0, 10.0]));
        assert!(
            !comb(&[10.0, 11.0, 12.0, 13.0, 9.9]),
            "second peak below threshold"
        );
        assert!(
            !comb(&[0.0, 50.0, 50.0, 50.0, 0.0]),
            "peaks not block-aligned"
        );
        assert!(
            !comb(&[50.0, 0.0, 0.0, 0.0, 0.0]),
            "a single aligned peak is no comb"
        );
    }

    #[test]
    fn comb_blocks_aligned_candidate_from_being_best() {
        let aligned_top = Candidate {
            size: 480,
            score: 100.0,
            block_aligned: true,
        };
        let candidates = [aligned_top.clone()];
        assert_eq!(
            select_best(&candidates, false, 2.0, |_| None),
            Some(aligned_top)
        );
        assert_eq!(select_best(&candidates, true, 2.0, |_| None), None);
    }

    #[test]
    fn jpeg_blocking_on_native_content_yields_no_best() {
        let image = quantized(natural_field(TARGET.0, TARGET.1, NATURAL_BETA, 12));
        let jpeg = jpeg_roundtrip(&image, JPEG_QUALITY_75);
        let analysis = analyze_plane(&jpeg, DetectorParams::default());
        assert!(analysis.width.block_comb || analysis.height.block_comb);
        for axis in [&analysis.width, &analysis.height] {
            println!("{} comb {}", describe(axis), axis.block_comb);
            assert_eq!(axis.best, None, "{}", describe(axis));
        }
    }

    #[test]
    fn clean_two_x_upscale_has_no_comb_and_is_detected() {
        let image = quantized(upscaled((480, 270), TARGET, Kernel::CATMULL_ROM, 3));
        let analysis = analyze_plane(&image, DetectorParams::default());
        assert!(!analysis.width.block_comb && !analysis.height.block_comb);
        assert_detects(&analysis, (480, 270));
    }

    /// A height of 540 puts the odd block harmonics at half-integers; a lone harmonic peak
    /// (index 405) on such an axis must not be reported as a source size.
    #[test]
    fn jpeg_native_with_height_not_a_multiple_of_eight_yields_no_best() {
        const JPEG_QUALITY_60: u8 = 60;
        const SEEDS: std::ops::Range<u64> = 100..104;
        for seed in SEEDS {
            let image = quantized(natural_field(TARGET.0, TARGET.1, NATURAL_BETA, seed));
            let jpeg = jpeg_roundtrip(&image, JPEG_QUALITY_60);
            let analysis = analyze_plane(&jpeg, block_grid_params());
            for axis in [&analysis.width, &analysis.height] {
                assert_eq!(axis.best, None, "seed {seed}: {}", describe(axis));
            }
        }
    }

    /// A 480x270 source upscaled by 4/3 and 1.6 lands on the `j = 6, 5` block harmonics of
    /// the target axes; without a JPEG container that is still a plain clean upscale.
    #[test]
    fn clean_upscale_whose_source_lies_on_a_block_harmonic_is_still_detected() {
        const HARMONIC_SOURCE: (usize, usize) = (480, 270);
        const CASES: [(usize, usize); 2] = [(640, 360), (768, 432)];
        for target in CASES {
            let image = quantized(upscaled(HARMONIC_SOURCE, target, Kernel::CATMULL_ROM, 5));
            let analysis = analyze_plane(&image, DetectorParams::default());
            assert_detects(&analysis, HARMONIC_SOURCE);
            assert_eq!(analysis.width.decision, Some(Decision::Mirror));
        }
    }

    const JPEG_QUALITY_75: u8 = 75;

    fn block_grid_params() -> DetectorParams {
        DetectorParams {
            assume_block_grid: true,
            ..DetectorParams::default()
        }
    }

    #[test]
    fn jpeg_two_x_upscale_is_found_by_the_half_rule() {
        const SEEDS: std::ops::Range<u64> = 20..24;
        const MIN_HITS: usize = 3;
        let hits = SEEDS
            .filter(|&seed| {
                let image = quantized(upscaled((480, 270), TARGET, Kernel::CATMULL_ROM, seed));
                let analysis = analyze_plane(&jpeg_roundtrip(&image, 90), block_grid_params());
                best_size(&analysis.width) == Some(480)
                    && best_size(&analysis.height) == Some(270)
                    && analysis.width.decision == Some(Decision::HalfRule)
            })
            .count();
        assert!(hits >= MIN_HITS, "only {hits} of the 2x JPEGs were found");
    }

    #[test]
    fn jpeg_three_x_upscale_keeps_its_true_size() {
        let image = quantized(upscaled((320, 180), TARGET, Kernel::CATMULL_ROM, 31));
        let analysis = analyze_plane(&jpeg_roundtrip(&image, 90), block_grid_params());
        assert_detects(&analysis, (320, 180));
        assert_ne!(analysis.width.decision, Some(Decision::Mirror));
    }

    #[test]
    fn assuming_a_block_grid_switches_to_block_grid_selection() {
        let image = quantized(upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 1));
        let params = DetectorParams {
            assume_block_grid: true,
            ..DetectorParams::default()
        };
        let analysis = analyze_plane(&image, params);
        assert!(analysis.width.block_comb);
        assert_detects(&analysis, SOURCE);
        assert_eq!(analysis.width.decision, Some(Decision::OffGrid));
    }

    #[test]
    fn decision_labels_match_their_serialized_names() {
        for decision in [
            Decision::Mirror,
            Decision::OffGrid,
            Decision::HalfRule,
            Decision::QuarterRule,
            Decision::SubThreshold,
            Decision::QuantConsistent,
        ] {
            let serialized = serde_json::to_string(&decision).unwrap();
            assert_eq!(serialized, format!("\"{}\"", decision));
        }
    }

    #[test]
    fn a_block_codec_input_assumes_the_block_grid() {
        let params = DetectorParams::default();
        assert!(!params.for_input(InputCodec::Other).assume_block_grid);
        assert!(
            params
                .for_input(InputCodec::BlockTransform)
                .assume_block_grid
        );
        let assumed = DetectorParams {
            assume_block_grid: true,
            ..params
        };
        assert!(assumed.for_input(InputCodec::Other).assume_block_grid);
    }

    #[test]
    fn decision_is_present_exactly_when_best_is() {
        let image = quantized(natural_field(TARGET.0, TARGET.1, NATURAL_BETA, 2));
        let native = analyze_plane(&image, DetectorParams::default());
        let upscaled = analyze_plane(
            &quantized(upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 1)),
            DetectorParams::default(),
        );
        for axis in [&native.width, &upscaled.width] {
            assert_eq!(axis.decision.is_some(), axis.best.is_some());
        }
        assert_eq!(upscaled.width.decision, Some(Decision::Mirror));
    }

    fn jpeg_roundtrip(plane: &Plane, quality: u8) -> Plane {
        let bytes: Vec<u8> = plane
            .data()
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let mut encoded = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut encoded, quality)
            .encode(
                &bytes,
                plane.width() as u32,
                plane.height() as u32,
                image::ExtendedColorType::L8,
            )
            .unwrap();
        let decoded = image::load_from_memory(&encoded).unwrap().to_luma8();
        let data = decoded
            .pixels()
            .map(|p| f32::from(p.0[0]) / 255.0)
            .collect();
        Plane::new(plane.width(), plane.height(), data).unwrap()
    }

    #[test]
    fn paired_detector_matches_two_separate_detectors() {
        let image = quantized(upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 5));
        let mut paired = PairedDetector::new(TARGET.0, TARGET.1, DetectorParams::default());
        paired.add_frame(&image).unwrap();
        let alone = analyze_plane(&image, DetectorParams::default());
        let alone_weighted = analyze_plane(&image, weighted());
        assert_eq!(paired.primary().analysis().unwrap(), alone);
        assert_eq!(
            paired.companion().unwrap().analysis().unwrap(),
            alone_weighted
        );
        let single = PairedDetector::primary_only(TARGET.0, TARGET.1, DetectorParams::default());
        assert!(single.companion().is_none());
    }

    #[test]
    fn the_companion_is_the_other_statistic_with_the_same_block_grid() {
        let params = DetectorParams::default().for_input(InputCodec::BlockTransform);
        let companion = params.companion();
        assert_eq!(companion.statistic, MirrorStatistic::Weighted);
        assert!(companion.assume_block_grid);
        assert_eq!(
            companion.threshold,
            DetectorParams::for_statistic(MirrorStatistic::Weighted)
                .block_codec_threshold
                .unwrap()
        );
        assert_eq!(companion.companion().statistic, MirrorStatistic::Classic);
    }

    #[test]
    fn top_peaks_include_the_true_size_and_score_near_reads_a_neighbour() {
        const PEAKS: usize = 5;
        let image = quantized(upscaled(SOURCE, TARGET, Kernel::CATMULL_ROM, 1));
        let analysis = analyze_plane(&image, DetectorParams::default());
        let peaks = analysis.width.top_peaks(PEAKS);
        assert!(peaks.len() <= PEAKS);
        assert_eq!(peaks[0].0, SOURCE.0);
        assert!(peaks.windows(2).all(|pair| pair[0].1 >= pair[1].1));
        let at_peak = score_at(&analysis.width, SOURCE.0);
        assert_eq!(analysis.width.score_near(SOURCE.0 + 1), Some(at_peak));
        assert_eq!(analysis.width.score_near(1), None);
    }
}
