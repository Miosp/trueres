//! Quantization-consistency test: can a candidate source size explain a JPEG's coefficients?
//!
//! A genuine "upscale, then JPEG" image contains a member of the upscale subspace
//! `{A_N z}` whose 8x8 block-DCT coefficients all lie inside the quantization cells the file
//! stored. A native JPEG has no such member, even at the candidate sizes where the codec's block
//! grid fakes an upscale signature (the harmonics `j * L / 8`). That makes the test the
//! attribution step the mirror statistic and the descale error dip cannot provide on a block
//! harmonic.
//!
//! # Method
//!
//! Per axis, the cells are `[(q - 0.5) Q - slack, (q + 0.5) Q + slack]` around the integer
//! coefficients `q = round(DCT(y - 128) / Q)` of the decoded luma `y`. Alternating projections
//! run between the subspace (least squares: descale to `N` samples, upscale again with the test
//! kernel) and the box of cells (forward block DCT, clip to the cells, inverse block DCT). The
//! violation `c(N)` is the root-mean-square distance, in units of the quantizer step `Q`, from
//! the coefficients of the final subspace projection to their cells. The slack is excluded from
//! the distance, so a projection inside the slack counts as feasible.
//!
//! Projecting between a signal model and the quantization cells is the classic POCS
//! formulation of JPEG reconstruction: A. Zakhor, "Iterative procedures for reduction of
//! blocking effects in transform image coding", IEEE Trans. CSVT 2(1), 1992; Y. Yang,
//! N. P. Galatsanos, A. K. Katsaggelos, "Projection-based spatially adaptive reconstruction of
//! block-transform compressed images", IEEE Trans. Image Processing 4(7), 1995.
//!
//! # Cost control
//!
//! Lines along the tested axis are independent in the projection, and the block DCT couples
//! only 8 adjacent lines, so the test runs on a bounded number of evenly spaced groups of 8
//! adjacent lines, each spanning the whole axis. The projection acts on the full line; the
//! cells constrain its first `floor(L / 8) * 8` samples.
//!
//! The decoded luma must be in the 8-bit code domain (0..255), as the codec produced it; see
//! [`to_code_domain`].

mod block_dct;
mod refine;

use crate::descale::AxisOperator;
use crate::detect::Axis;
use crate::plane::Plane;
use crate::resample::Kernel;
use crate::stats::median;
use block_dct::{BLOCK, Block};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

pub use refine::{
    current_size, harmonic_sizes_to_test, is_comb_harmonic, reaches_subthreshold_floor, refine_axis,
};

/// Quantization table in natural order: entry `vertical_frequency * 8 + horizontal_frequency`.
pub type QuantTable = [u16; BLOCK * BLOCK];

/// The fit settles quickly: 6, 10, 15 and 25 iterations change the true-size hit rate by under
/// one point on the generated test sets.
const DEFAULT_ITERATIONS: usize = 12;
/// Tolerance, in code values, on each cell edge for decoder rounding and IDCT variants.
const DEFAULT_SLACK: f64 = 1.0;
/// Largest violation (in quantizer steps) at which a candidate counts as consistent.
const C_MAX: f64 = 0.3;
/// Smallest ratio of the neighbours' median violation to the candidate's violation.
const RATIO_MIN: f64 = 4.0;
/// 16 groups are 128 lines; 32 groups change no verdict on the test sets and cost twice as much.
const DEFAULT_MAX_LINE_GROUPS: usize = 16;
const DEFAULT_TEST_KERNEL: Kernel = Kernel::MITCHELL;

/// Added to the candidate's violation in the ratio so an exact fit yields a large finite value.
const VIOLATION_FLOOR: f64 = 3e-4;
/// Sizes compared against the candidate to show that it is a sharp minimum.
const NEIGHBOUR_OFFSETS: [isize; 4] = [-2, -1, 1, 2];
const MIN_SOURCE_LEN: usize = 2;
/// A candidate may not exceed this share of the line (as numerator over denominator). Near the
/// full length the subspace is almost everything, so any decoded image fits it and the test
/// says nothing.
const MAX_SOURCE_SHARE: (usize, usize) = (BLOCK - 1, BLOCK);
/// Mid-grey the codec subtracts before the transform.
const CODE_CENTER: f64 = 128.0;
const CODE_MAX: f32 = 255.0;

#[derive(Debug, Clone, PartialEq)]
pub struct ConsistencyParams {
    /// At least one projection always runs.
    pub iterations: usize,
    pub slack: f64,
    pub max_violation: f64,
    pub min_ratio: f64,
    /// Upper bound on the groups of 8 adjacent lines the test runs on.
    pub max_line_groups: usize,
    pub test_kernel: Kernel,
}

impl Default for ConsistencyParams {
    fn default() -> Self {
        Self {
            iterations: DEFAULT_ITERATIONS,
            slack: DEFAULT_SLACK,
            max_violation: C_MAX,
            min_ratio: RATIO_MIN,
            max_line_groups: DEFAULT_MAX_LINE_GROUPS,
            test_kernel: DEFAULT_TEST_KERNEL,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Consistency {
    /// RMS distance to the quantization cells in units of the quantizer step.
    pub violation: f64,
    /// Median violation at sizes `N - 2, N - 1, N + 1, N + 2` (those that exist).
    pub neighbour_violation: f64,
    /// `neighbour_violation / (violation + floor)`; 0 when no neighbour exists.
    pub ratio: f64,
    /// `violation < max_violation` and `ratio >= min_ratio`.
    pub consistent: bool,
}

/// Converts a luma plane scaled to 0..1 (as the media crate delivers JPEG luma) back to the
/// integer 8-bit codes the decoder produced.
pub fn to_code_domain(unit_luma: &Plane) -> Plane {
    let data = unit_luma
        .data()
        .iter()
        .map(|&value| (value * CODE_MAX).round())
        .collect();
    Plane::new(unit_luma.width(), unit_luma.height(), data)
        .expect("rescaled finite input is finite")
}

/// Sizes at the comb harmonics `j * length / 8` (`j = 1..8`): the integers on both sides when
/// the position is fractional, ascending.
pub fn harmonic_candidates(length: usize) -> Vec<usize> {
    let mut sizes: Vec<usize> = (1..BLOCK)
        .flat_map(|j| {
            let numerator = j * length;
            [numerator / BLOCK, numerator.div_ceil(BLOCK)]
        })
        .collect();
    sizes.dedup();
    sizes
}

/// Quantization cells of one 8x8 block, in (along-line, across-lines) frequency order.
struct Cell {
    lower: Block,
    upper: Block,
}

/// One sample position of 8 adjacent lines (rows for the horizontal axis, columns for the
/// vertical one). Consecutive positions of a group form its blocks without any gathering, and
/// the projection runs on the 8 lines side by side.
type Position = [f64; BLOCK];

struct LineGroup {
    lines: Vec<Position>,
    cells: Vec<Cell>,
}

/// The decoded plane prepared for one axis: line groups and their cells.
pub struct QuantConsistency {
    line_len: usize,
    groups: Vec<LineGroup>,
    /// `1 / Q` per coefficient in (along-line, across-lines) order.
    inverse_step: Block,
    params: ConsistencyParams,
    /// Violation already computed per size, so asking again for a size costs nothing.
    known: Mutex<HashMap<usize, f64>>,
}

impl QuantConsistency {
    /// `None` when the axis is shorter than two blocks or the cross axis holds no whole block.
    pub fn new(
        luma_codes: &Plane,
        table: &QuantTable,
        axis: Axis,
        params: ConsistencyParams,
    ) -> Option<Self> {
        let (line_len, cross_len) = match axis {
            Axis::Horizontal => (luma_codes.width(), luma_codes.height()),
            Axis::Vertical => (luma_codes.height(), luma_codes.width()),
        };
        let block_count = line_len / BLOCK;
        let group_count = cross_len / BLOCK;
        if block_count < 2 || group_count == 0 {
            return None;
        }
        let step = step_in_line_order(table, axis);
        let groups = evenly_spaced(group_count, params.max_line_groups)
            .into_par_iter()
            .map(|group| {
                let lines = gather_lines(luma_codes, axis, group * BLOCK);
                let cells = (0..block_count)
                    .map(|block| cell_around(&load_block(&lines, block), &step, params.slack))
                    .collect();
                LineGroup { lines, cells }
            })
            .collect();
        Some(Self {
            line_len,
            groups,
            inverse_step: step.map(|row| row.map(|q| 1.0 / q)),
            params,
            known: Mutex::default(),
        })
    }

    /// Verdict for a single candidate size; `None` when it is below 2 or above 7/8 of the line.
    pub fn assess(&self, candidate: usize) -> Option<Consistency> {
        self.assess_all(&[candidate]).pop().flatten()
    }

    /// Verdicts for several candidates, sharing the evaluation of sizes their neighbourhoods
    /// have in common. One entry per candidate; `None` below 2 or above 7/8 of the line.
    pub fn assess_all(&self, candidates: &[usize]) -> Vec<Option<Consistency>> {
        let mut sizes: Vec<usize> = candidates
            .iter()
            .filter(|&&candidate| self.is_testable_candidate(candidate))
            .flat_map(|&candidate| std::iter::once(candidate).chain(self.neighbours(candidate)))
            .collect();
        sizes.sort_unstable();
        sizes.dedup();
        let violations = self.violations(&sizes);
        let violation_at = |size: usize| {
            let index = sizes.binary_search(&size).expect("size was collected");
            violations[index]
        };
        candidates
            .iter()
            .map(|&candidate| {
                self.is_testable_candidate(candidate).then(|| {
                    self.verdict(
                        violation_at(candidate),
                        self.neighbours(candidate).map(violation_at).collect(),
                    )
                })
            })
            .collect()
    }

    fn is_valid_size(&self, size: usize) -> bool {
        (MIN_SOURCE_LEN..self.line_len).contains(&size)
    }

    fn is_testable_candidate(&self, size: usize) -> bool {
        let (numerator, denominator) = MAX_SOURCE_SHARE;
        size >= MIN_SOURCE_LEN && size * denominator <= self.line_len * numerator
    }

    fn neighbours(&self, candidate: usize) -> impl Iterator<Item = usize> + '_ {
        NEIGHBOUR_OFFSETS
            .iter()
            .filter_map(move |&offset| candidate.checked_add_signed(offset))
            .filter(|&size| self.is_valid_size(size))
    }

    fn verdict(&self, violation: f64, neighbour_violations: Vec<f64>) -> Consistency {
        let has_neighbours = !neighbour_violations.is_empty();
        let neighbour_violation = median(&neighbour_violations);
        let ratio = if has_neighbours {
            neighbour_violation / (violation + VIOLATION_FLOOR)
        } else {
            0.0
        };
        Consistency {
            violation,
            neighbour_violation,
            ratio,
            consistent: violation < self.params.max_violation && ratio >= self.params.min_ratio,
        }
    }

    /// Violation `c(size)` for every size; sizes seen before are not computed again.
    fn violations(&self, sizes: &[usize]) -> Vec<f64> {
        let lock = || self.known.lock().unwrap_or_else(PoisonError::into_inner);
        let mut missing: Vec<usize> = {
            let known = lock();
            sizes
                .iter()
                .copied()
                .filter(|size| !known.contains_key(size))
                .collect()
        };
        missing.sort_unstable();
        missing.dedup();
        let computed = self.compute_violations(&missing);
        let mut known = lock();
        known.extend(missing.into_iter().zip(computed));
        sizes.iter().map(|size| known[size]).collect()
    }

    /// Violation `c(size)` for every size, parallel over (size, line group) pairs.
    fn compute_violations(&self, sizes: &[usize]) -> Vec<f64> {
        let operators: Vec<AxisOperator> = sizes
            .par_iter()
            .map(|&size| AxisOperator::new(size as f64, self.line_len, self.params.test_kernel))
            .collect();
        let jobs: Vec<(&AxisOperator, &LineGroup)> = operators
            .iter()
            .flat_map(|operator| self.groups.iter().map(move |group| (operator, group)))
            .collect();
        let squared_distances: Vec<f64> = jobs
            .par_iter()
            .map_init(Scratch::default, |scratch, &(operator, group)| {
                self.squared_distance(operator, group, scratch)
            })
            .collect();
        let coefficient_count = (self.groups.len() * self.line_len / BLOCK * BLOCK * BLOCK) as f64;
        squared_distances
            .chunks_exact(self.groups.len())
            .map(|per_group| (per_group.iter().sum::<f64>() / coefficient_count).sqrt())
            .collect()
    }

    /// Alternating projections on one group; returns the summed squared normalized distance of
    /// the last subspace projection to the cells.
    fn squared_distance(
        &self,
        operator: &AxisOperator,
        group: &LineGroup,
        scratch: &mut Scratch,
    ) -> f64 {
        scratch.prepare(&group.lines, operator.grid_len());
        let mut squared_distance = 0.0;
        let iterations = self.params.iterations.max(1);
        for iteration in 0..iterations {
            scratch.project(operator);
            let is_last = iteration + 1 == iterations;
            squared_distance = 0.0;
            if !is_last {
                scratch.current.copy_from_slice(&scratch.projection);
            }
            for (block, cell) in group.cells.iter().enumerate() {
                let mut coefficients = block_dct::forward(&load_block(&scratch.projection, block));
                squared_distance += clip_to_cell(&mut coefficients, cell, &self.inverse_step);
                if !is_last {
                    store_block(
                        &mut scratch.current,
                        block,
                        &block_dct::inverse(&coefficients),
                    );
                }
            }
        }
        squared_distance
    }
}

/// Per-thread buffers of the alternating projections.
#[derive(Default)]
struct Scratch {
    current: Vec<Position>,
    projection: Vec<Position>,
    grid: Vec<Position>,
}

impl Scratch {
    fn prepare(&mut self, lines: &[Position], grid_len: usize) {
        self.current.clear();
        self.current.extend_from_slice(lines);
        self.projection.resize(lines.len(), [0.0; BLOCK]);
        self.grid.resize(grid_len, [0.0; BLOCK]);
    }

    /// `projection = A (AᵀA)⁻¹ Aᵀ current` on all 8 lines at once.
    fn project(&mut self, operator: &AxisOperator) {
        operator.descale_lanes(&self.current, &mut self.grid);
        operator.upsample_lanes(&self.grid, &mut self.projection);
    }
}

/// Clamps `coefficients` into `cell` and returns the squared distance moved, in units of Q.
fn clip_to_cell(coefficients: &mut Block, cell: &Cell, inverse_step: &Block) -> f64 {
    let mut squared_distance = 0.0;
    for a in 0..BLOCK {
        for c in 0..BLOCK {
            let clipped = coefficients[a][c].clamp(cell.lower[a][c], cell.upper[a][c]);
            let moved = (coefficients[a][c] - clipped) * inverse_step[a][c];
            squared_distance += moved * moved;
            coefficients[a][c] = clipped;
        }
    }
    squared_distance
}

/// Step sizes with the along-line frequency first: for lines that run along y that is the
/// table's vertical frequency, for lines along x its horizontal one.
fn step_in_line_order(table: &QuantTable, axis: Axis) -> Block {
    std::array::from_fn(|along| {
        std::array::from_fn(|across| {
            let (vertical, horizontal) = match axis {
                Axis::Vertical => (along, across),
                Axis::Horizontal => (across, along),
            };
            f64::from(table[vertical * BLOCK + horizontal].max(1))
        })
    })
}

fn cell_around(centered_samples: &Block, step: &Block, slack: f64) -> Cell {
    let coefficients = block_dct::forward(centered_samples);
    let edge = |a: usize, c: usize, offset: f64| {
        let q = (coefficients[a][c] / step[a][c]).round();
        (q + offset) * step[a][c] + offset.signum() * slack
    };
    Cell {
        lower: std::array::from_fn(|a| std::array::from_fn(|c| edge(a, c, -0.5))),
        upper: std::array::from_fn(|a| std::array::from_fn(|c| edge(a, c, 0.5))),
    }
}

/// `count` group indices spread evenly over `0..total` (all of them when `total <= count`).
fn evenly_spaced(total: usize, count: usize) -> Vec<usize> {
    let count = count.clamp(1, total);
    (0..count).map(|i| i * total / count).collect()
}

/// The 8 lines starting at cross position `first` as one contiguous line-major buffer.
fn gather_lines(plane: &Plane, axis: Axis, first: usize) -> Vec<Position> {
    match axis {
        Axis::Horizontal => (0..plane.width())
            .map(|x| std::array::from_fn(|line| f64::from(plane.get(x, first + line))))
            .collect(),
        Axis::Vertical => (0..plane.height())
            .map(|y| std::array::from_fn(|line| f64::from(plane.row(y)[first + line])))
            .collect(),
    }
}

/// Block `block` of the group, centered as the codec does: `[i][j]` is sample `8 * block + i`
/// of line `j`.
fn load_block(positions: &[Position], block: usize) -> Block {
    let first = block * BLOCK;
    std::array::from_fn(|i| positions[first + i].map(|value| value - CODE_CENTER))
}

/// Writes `block` back with the code-domain offset restored.
fn store_block(positions: &mut [Position], block: usize, samples: &Block) {
    let first = block * BLOCK;
    for (position, row) in positions[first..first + BLOCK].iter_mut().zip(samples) {
        *position = row.map(|value| value + CODE_CENTER);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::{AxisResult, Candidate, Decision, DetectorParams};
    use crate::resample::resize;
    use crate::synth::natural_field;

    const SEED: u64 = 23;
    const NATURAL_BETA: f32 = 1.0;
    const STRIP_WIDTH: usize = 128;
    const UPSCALED_HEIGHT: usize = 480;
    /// `5 * 480 / 8`: a 1.6x upscale whose source size sits on a comb harmonic.
    const HARMONIC_SOURCE_HEIGHT: usize = 300;
    const JPEG_QUALITY: usize = 90;

    /// Annex K luminance table, natural order.
    #[rustfmt::skip]
    const BASE_LUMA_TABLE: QuantTable = [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ];

    fn scaled_table(quality: usize) -> QuantTable {
        let scale = if quality < 50 {
            5000 / quality
        } else {
            200 - 2 * quality
        };
        BASE_LUMA_TABLE.map(|base| ((usize::from(base) * scale + 50) / 100).clamp(1, 255) as u16)
    }

    /// Quantizes every 8x8 block of `codes` the way a JPEG round trip does, ending with the
    /// decoder's rounding to 8-bit codes.
    fn jpeg_round_trip(codes: &Plane, table: &QuantTable) -> Plane {
        let (width, height) = (codes.width(), codes.height());
        let mut out = vec![0.0f32; width * height];
        for block_y in (0..height).step_by(BLOCK) {
            for block_x in (0..width).step_by(BLOCK) {
                let samples: Block = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        f64::from(codes.get(block_x + j, block_y + i)) - CODE_CENTER
                    })
                });
                let mut coefficients = block_dct::forward(&samples);
                for (a, row) in coefficients.iter_mut().enumerate() {
                    for (c, value) in row.iter_mut().enumerate() {
                        let step = f64::from(table[a * BLOCK + c]);
                        *value = (*value / step).round() * step;
                    }
                }
                let decoded = block_dct::inverse(&coefficients);
                for (i, row) in decoded.iter().enumerate() {
                    for (j, &value) in row.iter().enumerate() {
                        let code = (value + CODE_CENTER)
                            .round()
                            .clamp(0.0, f64::from(CODE_MAX));
                        out[(block_y + i) * width + block_x + j] = code as f32;
                    }
                }
            }
        }
        Plane::new(width, height, out).unwrap()
    }

    fn scaled_to_codes(unit: &Plane) -> Plane {
        let data = unit.data().iter().map(|v| v * CODE_MAX).collect();
        Plane::new(unit.width(), unit.height(), data).unwrap()
    }

    fn upscaled_jpeg(source_height: usize, table: &QuantTable) -> Plane {
        let source = natural_field(STRIP_WIDTH, source_height, NATURAL_BETA, SEED);
        let upscaled = resize(&source, STRIP_WIDTH, UPSCALED_HEIGHT, Kernel::MITCHELL);
        jpeg_round_trip(&scaled_to_codes(&upscaled), table)
    }

    fn vertical_tester(codes: &Plane, table: &QuantTable) -> QuantConsistency {
        QuantConsistency::new(codes, table, Axis::Vertical, ConsistencyParams::default())
            .expect("plane holds whole blocks")
    }

    #[test]
    fn upscale_then_jpeg_is_consistent_at_the_true_size_only() {
        let table = scaled_table(JPEG_QUALITY);
        let tester = vertical_tester(&upscaled_jpeg(HARMONIC_SOURCE_HEIGHT, &table), &table);
        let at_truth = tester.assess(HARMONIC_SOURCE_HEIGHT).unwrap();
        assert!(at_truth.consistent, "{at_truth:?}");
        for offset in [-2isize, 2] {
            let wrong = tester
                .assess(HARMONIC_SOURCE_HEIGHT.checked_add_signed(offset).unwrap())
                .unwrap();
            assert!(!wrong.consistent, "offset {offset}: {wrong:?}");
            assert!(wrong.violation > at_truth.violation);
        }
    }

    #[test]
    fn a_second_assessment_equals_one_from_a_fresh_tester() {
        let table = scaled_table(JPEG_QUALITY);
        let codes = upscaled_jpeg(HARMONIC_SOURCE_HEIGHT, &table);
        let reused = vertical_tester(&codes, &table);
        let sizes = [HARMONIC_SOURCE_HEIGHT, HARMONIC_SOURCE_HEIGHT - 2, 180];
        let first = reused.assess_all(&sizes);
        let again = reused.assess_all(&sizes[1..]);
        assert_eq!(first[1..], again[..]);
        let fresh = vertical_tester(&codes, &table);
        assert_eq!(fresh.assess_all(&sizes[1..]), again);
        assert_eq!(fresh.assess(sizes[0]), first[0]);
    }

    #[test]
    fn horizontal_axis_agrees_with_the_transposed_vertical_axis() {
        let table = scaled_table(JPEG_QUALITY);
        let codes = upscaled_jpeg(HARMONIC_SOURCE_HEIGHT, &table);
        let mut transposed_table = table;
        for v in 0..BLOCK {
            for u in 0..BLOCK {
                transposed_table[u * BLOCK + v] = table[v * BLOCK + u];
            }
        }
        let vertical = vertical_tester(&codes, &table);
        let horizontal = QuantConsistency::new(
            &codes.transposed(),
            &transposed_table,
            Axis::Horizontal,
            ConsistencyParams::default(),
        )
        .unwrap();
        let candidate = HARMONIC_SOURCE_HEIGHT;
        let (expected, actual) = (
            vertical.assess(candidate).unwrap(),
            horizontal.assess(candidate).unwrap(),
        );
        assert!((expected.violation - actual.violation).abs() < 1e-9);
    }

    #[test]
    fn native_quantized_field_is_inconsistent_at_every_harmonic() {
        let table = scaled_table(JPEG_QUALITY);
        let native = natural_field(STRIP_WIDTH, UPSCALED_HEIGHT, NATURAL_BETA, SEED);
        let codes = jpeg_round_trip(&scaled_to_codes(&native), &table);
        let tester = vertical_tester(&codes, &table);
        let candidates = harmonic_candidates(UPSCALED_HEIGHT);
        for (size, verdict) in candidates.iter().zip(tester.assess_all(&candidates)) {
            let verdict = verdict.unwrap();
            assert!(!verdict.consistent, "size {size}: {verdict:?}");
        }
    }

    #[test]
    fn harmonic_candidates_cover_both_integers_around_fractional_positions() {
        assert_eq!(harmonic_candidates(480), [60, 120, 180, 240, 300, 360, 420]);
        assert_eq!(
            harmonic_candidates(540),
            [67, 68, 135, 202, 203, 270, 337, 338, 405, 472, 473]
        );
    }

    #[test]
    fn sizes_outside_the_axis_have_no_verdict() {
        let table = scaled_table(JPEG_QUALITY);
        let tester = vertical_tester(&upscaled_jpeg(HARMONIC_SOURCE_HEIGHT, &table), &table);
        assert!(tester.assess(1).is_none());
        assert!(tester.assess(UPSCALED_HEIGHT).is_none());
        let cap = UPSCALED_HEIGHT * 7 / 8;
        assert!(tester.assess(cap).is_some());
        assert!(tester.assess(cap + 1).is_none());
    }

    #[test]
    fn code_domain_conversion_restores_integer_codes() {
        let unit = Plane::new(2, 1, vec![100.0 / 255.0, 255.0 / 255.0]).unwrap();
        assert_eq!(to_code_domain(&unit).data(), [100.0, 255.0]);
    }

    fn axis_result(best: Option<usize>, strong_sizes: &[usize]) -> AxisResult {
        const WEAK_SCORE: f32 = -1.0;
        const STRONG_SCORE: f32 = 8.0;
        let mut scores = vec![WEAK_SCORE; UPSCALED_HEIGHT];
        for &size in strong_sizes {
            scores[size] = STRONG_SCORE;
        }
        let best = best.map(|size| Candidate {
            size,
            score: STRONG_SCORE,
            block_aligned: false,
        });
        AxisResult {
            axis: Axis::Vertical,
            length: UPSCALED_HEIGHT,
            candidates: Vec::new(),
            decision: best.as_ref().map(|_| Decision::OffGrid),
            best,
            block_comb: true,
            evaluable: true,
            effective_detail: UPSCALED_HEIGHT,
            edge_sharpness: 0.0,
            flat_share: 0.0,
            detail_sufficient: true,
            first_index: 0,
            scores,
            power_profile_log10: Vec::new(),
        }
    }

    fn refined(
        best: Option<usize>,
        strong_sizes: &[usize],
        codes: &Plane,
        table: &QuantTable,
    ) -> AxisResult {
        let mut axis = axis_result(best, strong_sizes);
        refine_axis(
            &mut axis,
            &vertical_tester(codes, table),
            &DetectorParams::default(),
        );
        axis
    }

    #[test]
    fn a_consistent_current_size_is_kept_with_its_decision() {
        let table = scaled_table(JPEG_QUALITY);
        let codes = upscaled_jpeg(HARMONIC_SOURCE_HEIGHT, &table);
        let axis = refined(
            Some(HARMONIC_SOURCE_HEIGHT),
            &[HARMONIC_SOURCE_HEIGHT],
            &codes,
            &table,
        );
        assert_eq!(axis.best.map(|c| c.size), Some(HARMONIC_SOURCE_HEIGHT));
        assert_eq!(axis.decision, Some(Decision::OffGrid));
    }

    #[test]
    fn an_inconsistent_current_size_yields_to_the_consistent_harmonic() {
        const WRONG_SIZE: usize = 250;
        let table = scaled_table(JPEG_QUALITY);
        let codes = upscaled_jpeg(HARMONIC_SOURCE_HEIGHT, &table);
        let axis = refined(Some(WRONG_SIZE), &[HARMONIC_SOURCE_HEIGHT], &codes, &table);
        assert_eq!(axis.best.map(|c| c.size), Some(HARMONIC_SOURCE_HEIGHT));
        assert_eq!(axis.decision, Some(Decision::QuantConsistent));
        let none = refined(None, &[HARMONIC_SOURCE_HEIGHT], &codes, &table);
        assert_eq!(none.best.map(|c| c.size), Some(HARMONIC_SOURCE_HEIGHT));
    }

    #[test]
    fn the_smallest_consistent_size_wins_over_larger_ones() {
        const LARGER_HARMONIC: usize = 360;
        let table = scaled_table(JPEG_QUALITY);
        let codes = upscaled_jpeg(HARMONIC_SOURCE_HEIGHT, &table);
        let sizes = [HARMONIC_SOURCE_HEIGHT, LARGER_HARMONIC];
        let verdicts = vertical_tester(&codes, &table).assess_all(&sizes);
        assert!(
            verdicts[1].unwrap().violation < 0.3,
            "premise: the larger size fits the cells"
        );
        let axis = refined(Some(LARGER_HARMONIC), &sizes, &codes, &table);
        assert_eq!(axis.best.unwrap().size, HARMONIC_SOURCE_HEIGHT);
    }

    #[test]
    fn nothing_consistent_leaves_the_axis_untouched() {
        let table = scaled_table(JPEG_QUALITY);
        let native = natural_field(STRIP_WIDTH, UPSCALED_HEIGHT, NATURAL_BETA, SEED);
        let codes = jpeg_round_trip(&scaled_to_codes(&native), &table);
        let candidates = harmonic_candidates(UPSCALED_HEIGHT);
        let axis = refined(Some(240), &candidates, &codes, &table);
        assert_eq!(axis.best.map(|c| c.size), Some(240));
        assert_eq!(axis.decision, Some(Decision::OffGrid));
        assert!(refined(None, &candidates, &codes, &table).best.is_none());
    }
}
