//! SNR-weighted, phase-robust mirror sums for one axis.
//!
//! The classic statistic correlates raw DCT coefficients, so a few strong low-frequency
//! coefficients dominate and noise-only regions add pure variance. Here every coefficient is
//! first whitened by its local power `P` (a 9x9 window) and scaled by its signal share
//! `gamma^2 = max(P - noise, 0) / P`:
//!
//! ```text
//! G = C · gamma / sqrt(P)
//! ```
//!
//! For a mirror centre `k` the evidence is `Σ_d w[d] · G[k-d]·G[k+d]` over pair offsets `d`, with
//! the matching null variance `Σ_d w[d]² · gamma²[k-d]·gamma²[k+d]`. Pair offsets reach far
//! (hundreds of coefficients) so that the whole reflected band contributes; `w` tapers the far
//! offsets because the mirror image fades with distance.
//!
//! A crop after upscaling moves the mirror centre by half a coefficient, so every centre is
//! evaluated both on a coefficient (`integer`) and between two (`half`); the caller keeps the
//! stronger of the two.
//!
//! All sums are additive over frames, so video pooling just keeps adding.

use crate::plane::Plane;
use crate::stats::median;
use rayon::prelude::*;

/// The local power is a `(2h + 1)` square window around each coefficient.
const POWER_WINDOW_HALF_WIDTH: usize = 4;
/// Noise level is read from the highest-frequency corner, where upscaled or not, real signal
/// has faded away: the last `1 - NOISE_BAND_START` of both axes.
const NOISE_BAND_START: f64 = 0.9;
/// Keeps `1/P` finite on exactly flat input; far below any real coefficient power.
const POWER_FLOOR: f32 = 1e-15;
/// Rows per parallel band of the vertical window sum (each band restarts its running sum).
const BAND_ROWS: usize = 16;
/// Largest half-distance between the two coefficients of a pair.
pub(crate) const MAX_PAIR_OFFSET: usize = 256;
/// Pair offsets up to here count fully; beyond it the weight tapers.
const FULL_WEIGHT_OFFSET: usize = 32;
/// Weight of the farthest pair offset.
const TAPER_FLOOR_WEIGHT: f64 = 0.3;
/// Pairs stay this far from the end of the axis: the reflected band re-enters there.
const END_MARGIN: usize = 8;

/// Whitened coefficients and the signal share of each.
pub(crate) struct SnrSpectrum {
    pub gain: Plane,
    pub snr: Plane,
}

impl SnrSpectrum {
    /// Both planes with rows and columns swapped, to analyze the other axis along contiguous lines.
    pub fn transposed(&self) -> Self {
        Self {
            gain: self.gain.transposed(),
            snr: self.snr.transposed(),
        }
    }
}

/// Mirror sums over pair centres of one kind (integer or half), indexed like the axis.
#[derive(Debug, Clone)]
pub(crate) struct CentreSums {
    /// `-Σ w·G[a]·G[b]`: positive for an odd (sign-inverted) mirror.
    pub correlation: Vec<f64>,
    /// `Σ w²·gamma²[a]·gamma²[b]`, the null variance of `correlation`.
    pub variance: Vec<f64>,
}

impl CentreSums {
    fn zeros(length: usize) -> Self {
        Self {
            correlation: vec![0.0; length],
            variance: vec![0.0; length],
        }
    }

    fn merge(&mut self, other: &Self) {
        add_assign(&mut self.correlation, &other.correlation);
        add_assign(&mut self.variance, &other.variance);
    }
}

fn add_assign(total: &mut [f64], part: &[f64]) {
    for (total, part) in total.iter_mut().zip(part) {
        *total += part;
    }
}

/// Sums for one axis, accumulated over frames.
#[derive(Debug, Clone)]
pub(crate) struct AxisSums {
    pub integer: CentreSums,
    pub half: CentreSums,
}

impl AxisSums {
    pub fn zeros(length: usize) -> Self {
        Self {
            integer: CentreSums::zeros(length),
            half: CentreSums::zeros(length),
        }
    }

    fn merge(&mut self, other: &Self) {
        self.integer.merge(&other.integer);
        self.half.merge(&other.half);
    }

    /// Adds the pair sums of the whitened lines described by `columns`.
    pub fn add_columns(&mut self, columns: &AxisColumns) {
        let length = columns.positions;
        let weights = pair_weights(max_pair_offset(length));
        let last_pair_end = length.saturating_sub(END_MARGIN + 1);
        let merged = (0..last_pair_end)
            .step_by(NEAR_BLOCK)
            .collect::<Vec<_>>()
            .into_par_iter()
            .fold(
                || Self::zeros(length),
                |mut sums, first| {
                    sums.add_block(columns, first, &weights);
                    sums
                },
            )
            .reduce(
                || Self::zeros(length),
                |mut a, b| {
                    a.merge(&b);
                    a
                },
            );
        self.merge(&merged);
    }
}

/// Whitened coefficients arranged so that one position along the axis is contiguous across all
/// lines: the pair sums are then dot products of two such vectors.
pub(crate) struct AxisColumns<'a> {
    pub gain: &'a [f32],
    pub snr: &'a [f32],
    /// Number of positions along the axis (the axis length).
    pub positions: usize,
}

impl<'a> AxisColumns<'a> {
    pub fn new(gain: &'a Plane, snr: &'a Plane) -> Self {
        Self {
            gain: gain.data(),
            snr: snr.data(),
            positions: gain.height(),
        }
    }

    fn depth(&self) -> usize {
        self.gain.len() / self.positions
    }

    fn gain_vector(&self, position: usize) -> &[f32] {
        let depth = self.depth();
        &self.gain[position * depth..(position + 1) * depth]
    }

    fn snr_vector(&self, position: usize) -> &[f32] {
        let depth = self.depth();
        &self.snr[position * depth..(position + 1) * depth]
    }
}

/// Largest pair half-distance usable on an axis of `length` coefficients.
fn max_pair_offset(length: usize) -> usize {
    MAX_PAIR_OFFSET.min(length.saturating_sub(1) / 2)
}

/// Weight of pair offset `d` (index 0 is unused): full up to `FULL_WEIGHT_OFFSET`, then a
/// linear taper down to `TAPER_FLOOR_WEIGHT` at `MAX_PAIR_OFFSET`.
fn pair_weights(max_offset: usize) -> Vec<f64> {
    let taper_span = (MAX_PAIR_OFFSET - FULL_WEIGHT_OFFSET) as f64;
    (0..=max_offset)
        .map(|d| {
            let beyond = d.saturating_sub(FULL_WEIGHT_OFFSET) as f64;
            1.0 - (1.0 - TAPER_FLOOR_WEIGHT) * beyond / taper_span
        })
        .collect()
}

/// Number of independent unit-variance terms a perfect mirror would stack per line: the
/// effective count of the weighted pair offsets, `(Σw)² / Σw²`.
pub(crate) fn effective_pairs(length: usize) -> f64 {
    let weights = pair_weights(max_pair_offset(length));
    let used = &weights[1..];
    let total: f64 = used.iter().sum();
    let total_squares: f64 = used.iter().map(|w| w * w).sum();
    if total_squares == 0.0 {
        0.0
    } else {
        total * total / total_squares
    }
}

/// Positions per register tile on the near side of a pair, and on the far side.
const TILE_ROWS: usize = 2;
const TILE_COLUMNS: usize = 4;
/// Near positions handled together, so each far vector is fetched from memory once per block
/// and then served from cache to every near tile.
const NEAR_BLOCK: usize = 16;
/// Lines summed per vector operation in a dot product.
const LANES: usize = 8;

type Dots = [[f32; TILE_COLUMNS]; TILE_ROWS];

impl AxisSums {
    /// Adds every pair whose near position lies in `first..first + NEAR_BLOCK`.
    ///
    /// Tiles of `TILE_ROWS x TILE_COLUMNS` dot products keep both sides in registers, which is
    /// what makes the hundreds of offsets affordable; each pair `(a, b)` lands on the centre
    /// `a + (b - a) / 2` of its parity kind, with half-distance `ceil((b - a) / 2)`.
    fn add_block(&mut self, columns: &AxisColumns, first: usize, weights: &[f64]) {
        let length = columns.positions;
        let last_far = length - END_MARGIN - 1;
        let max_shift = 2 * (weights.len() - 1);
        let near_end = (first + NEAR_BLOCK).min(length);
        let far_end = (near_end + max_shift).min(last_far + 1);
        for far in (first..far_end).step_by(TILE_COLUMNS) {
            for near in (first..near_end).step_by(TILE_ROWS) {
                let has_pair = far + TILE_COLUMNS > near + 1 && far < near + TILE_ROWS + max_shift;
                if has_pair {
                    self.add_tile(columns, near, far, last_far, max_shift, weights);
                }
            }
        }
    }

    fn add_tile(
        &mut self,
        columns: &AxisColumns,
        near: usize,
        far: usize,
        last_far: usize,
        max_shift: usize,
        weights: &[f64],
    ) {
        let (gain, snr) = tile_dots(columns, near, far);
        for row in 0..TILE_ROWS {
            for column in 0..TILE_COLUMNS {
                let (near, far) = (near + row, far + column);
                if near < far && far <= last_far && far - near <= max_shift {
                    self.add_pair(
                        far - near,
                        near,
                        weights,
                        gain[row][column],
                        snr[row][column],
                    );
                }
            }
        }
    }

    fn add_pair(&mut self, shift: usize, near: usize, weights: &[f64], gain: f32, snr: f32) {
        let weight = weights[shift.div_ceil(2)];
        let centres = if shift.is_multiple_of(2) {
            &mut self.integer
        } else {
            &mut self.half
        };
        let centre = near + shift / 2;
        centres.correlation[centre] -= weight * f64::from(gain);
        centres.variance[centre] += weight * weight * f64::from(snr);
    }
}

/// Dot products of the whitened gain and of the signal share between the tile's near and far
/// positions. Far positions past the last one are clamped (their pairs are discarded).
#[multiversion::multiversion(targets("x86_64+avx2"))]
fn tile_dots(columns: &AxisColumns, near: usize, far: usize) -> (Dots, Dots) {
    let last = columns.positions - 1;
    let gain = |position: usize| columns.gain_vector(position.min(last));
    let snr = |position: usize| columns.snr_vector(position.min(last));
    (
        dot_tile(tile_vectors(near, gain), tile_vectors(far, gain)),
        dot_tile(tile_vectors(near, snr), tile_vectors(far, snr)),
    )
}

#[inline(always)]
fn tile_vectors<'a, const N: usize>(
    first: usize,
    vector: impl Fn(usize) -> &'a [f32],
) -> [&'a [f32]; N] {
    std::array::from_fn(|i| vector(first + i))
}

#[inline(always)]
fn lane_chunks(line: &[f32], count: usize) -> &[[f32; LANES]] {
    &line.as_chunks::<LANES>().0[..count]
}

/// `acc += a * b` lane by lane.
#[inline(always)]
fn multiply_add(acc: &mut [f32; LANES], a: &[f32; LANES], b: &[f32; LANES]) {
    for lane in 0..LANES {
        acc[lane] += a[lane] * b[lane];
    }
}

/// All `TILE_ROWS x TILE_COLUMNS` dot products at once. The accumulators are named variables
/// rather than an array so that they stay in vector registers.
#[inline(always)]
fn dot_tile(near: [&[f32]; TILE_ROWS], far: [&[f32]; TILE_COLUMNS]) -> Dots {
    const { assert!(TILE_ROWS == 2 && TILE_COLUMNS == 4) };
    let vector_count = near[0].len() / LANES;
    let vector_end = vector_count * LANES;
    let [n0, n1] = near.map(|line| lane_chunks(line, vector_count));
    let [f0, f1, f2, f3] = far.map(|line| lane_chunks(line, vector_count));
    let zero = [0.0f32; LANES];
    let (mut c00, mut c01, mut c02, mut c03) = (zero, zero, zero, zero);
    let (mut c10, mut c11, mut c12, mut c13) = (zero, zero, zero, zero);
    for vector in 0..vector_count {
        let (a0, a1) = (&n0[vector], &n1[vector]);
        let (b0, b1, b2, b3) = (&f0[vector], &f1[vector], &f2[vector], &f3[vector]);
        multiply_add(&mut c00, a0, b0);
        multiply_add(&mut c01, a0, b1);
        multiply_add(&mut c02, a0, b2);
        multiply_add(&mut c03, a0, b3);
        multiply_add(&mut c10, a1, b0);
        multiply_add(&mut c11, a1, b1);
        multiply_add(&mut c12, a1, b2);
        multiply_add(&mut c13, a1, b3);
    }
    let lanes = [[c00, c01, c02, c03], [c10, c11, c12, c13]];
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let tail: f32 = near[i][vector_end..]
                .iter()
                .zip(&far[j][vector_end..])
                .map(|(&a, &b)| a * b)
                .sum();
            lanes[i][j].iter().sum::<f32>() + tail
        })
    })
}

/// Whitens `spectrum` by its local power and signal share.
pub(crate) fn snr_spectrum(spectrum: &Plane) -> SnrSpectrum {
    let (width, height) = (spectrum.width(), spectrum.height());
    let power = local_power(spectrum);
    let noise = noise_power(&power, width, height);
    let mut gain = vec![0.0f32; power.len()];
    let mut snr = vec![0.0f32; power.len()];
    gain.par_chunks_mut(width)
        .zip(snr.par_chunks_mut(width))
        .zip(
            power
                .par_chunks(width)
                .zip(spectrum.data().par_chunks(width)),
        )
        .for_each(|((gain_row, snr_row), (power_row, coefficient_row))| {
            for (((gain, snr), &power), &coefficient) in gain_row
                .iter_mut()
                .zip(snr_row.iter_mut())
                .zip(power_row)
                .zip(coefficient_row)
            {
                let power = power.max(POWER_FLOOR);
                let signal_share = (1.0 - noise / power).clamp(0.0, 1.0);
                *gain = coefficient * (signal_share / power).sqrt();
                *snr = signal_share;
            }
        });
    SnrSpectrum {
        gain: Plane::from_validated_parts(width, height, gain),
        snr: Plane::from_validated_parts(width, height, snr),
    }
}

/// Mean squared coefficient over the local window, edges mirrored with the edge sample repeated.
fn local_power(spectrum: &Plane) -> Vec<f32> {
    let (width, height) = (spectrum.width(), spectrum.height());
    let padded_width = width + 2 * POWER_WINDOW_HALF_WIDTH;
    let mut across = vec![0.0f32; spectrum.data().len()];
    across
        .par_chunks_mut(width)
        .zip(spectrum.data().par_chunks(width))
        .for_each_init(
            || vec![0.0f32; padded_width],
            |padded, (out_row, row)| {
                let (left, rest) = padded.split_at_mut(POWER_WINDOW_HALF_WIDTH);
                let (centre, right) = rest.split_at_mut(width);
                for (square, &value) in centre.iter_mut().zip(row) {
                    *square = value * value;
                }
                for (offset, edge) in left.iter_mut().enumerate() {
                    let source =
                        mirrored(offset as isize - POWER_WINDOW_HALF_WIDTH as isize, width);
                    *edge = centre[source];
                }
                for (offset, edge) in right.iter_mut().enumerate() {
                    *edge = centre[mirrored((width + offset) as isize, width)];
                }
                out_row.fill(0.0);
                for shift in 0..=2 * POWER_WINDOW_HALF_WIDTH {
                    for (out, &value) in out_row.iter_mut().zip(&padded[shift..]) {
                        *out += value;
                    }
                }
            },
        );
    let window_area = ((2 * POWER_WINDOW_HALF_WIDTH + 1) as f32).powi(2);
    let mut down = vec![0.0f32; across.len()];
    down.par_chunks_mut(BAND_ROWS * width)
        .enumerate()
        .for_each(|(band, out_band)| {
            let first_row = band * BAND_ROWS;
            let row_at = |y: isize| {
                let source = mirrored(y, height);
                &across[source * width..(source + 1) * width]
            };
            let half = POWER_WINDOW_HALF_WIDTH as isize;
            let mut running = vec![0.0f32; width];
            for offset in -half..=half {
                for (sum, &value) in running.iter_mut().zip(row_at(first_row as isize + offset)) {
                    *sum += value;
                }
            }
            for (index, out_row) in out_band.chunks_mut(width).enumerate() {
                let y = (first_row + index) as isize;
                if index > 0 {
                    let (entering, leaving) = (row_at(y + half), row_at(y - half - 1));
                    for ((sum, &entering), &leaving) in
                        running.iter_mut().zip(entering).zip(leaving)
                    {
                        *sum += entering - leaving;
                    }
                }
                for (out, &sum) in out_row.iter_mut().zip(&running) {
                    *out = sum / window_area;
                }
            }
        });
    down
}

/// Index reflected into `0..length` with the edge sample repeated (`d c b a | a b c d | d c b a`).
fn mirrored(index: isize, length: usize) -> usize {
    let period = 2 * length as isize;
    let wrapped = index.rem_euclid(period);
    if wrapped < length as isize {
        wrapped as usize
    } else {
        (period - 1 - wrapped) as usize
    }
}

/// Median local power in the highest-frequency corner of both axes.
fn noise_power(power: &[f32], width: usize, height: usize) -> f32 {
    let first_row = (NOISE_BAND_START * height as f64) as usize;
    let first_column = (NOISE_BAND_START * width as f64) as usize;
    let corner: Vec<f64> = power
        .chunks(width)
        .skip(first_row)
        .flat_map(|row| row[first_column..].iter().map(|&p| f64::from(p)))
        .collect();
    if corner.is_empty() {
        0.0
    } else {
        median(&corner) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_index_repeats_the_edge_sample() {
        let indices: Vec<usize> = (-3..8).map(|i| mirrored(i, 5)).collect();
        assert_eq!(indices, [2, 1, 0, 0, 1, 2, 3, 4, 4, 3, 2]);
    }

    #[test]
    fn weights_are_flat_then_taper_to_the_floor() {
        let weights = pair_weights(MAX_PAIR_OFFSET);
        assert_eq!(weights[1], 1.0);
        assert_eq!(weights[FULL_WEIGHT_OFFSET], 1.0);
        assert!(weights[FULL_WEIGHT_OFFSET + 1] < 1.0);
        assert!((weights[MAX_PAIR_OFFSET] - TAPER_FLOOR_WEIGHT).abs() < 1e-12);
        assert!(weights.windows(2).skip(1).all(|pair| pair[1] <= pair[0]));
    }

    #[test]
    fn short_axes_use_fewer_pair_offsets() {
        assert_eq!(max_pair_offset(40), 19);
        assert_eq!(max_pair_offset(10_000), MAX_PAIR_OFFSET);
        assert_eq!(max_pair_offset(0), 0);
    }

    #[test]
    fn local_power_of_a_constant_is_its_square() {
        let plane = Plane::new(7, 6, vec![2.0; 42]).unwrap();
        assert!(local_power(&plane).iter().all(|&p| (p - 4.0).abs() < 1e-4));
    }

    #[test]
    fn local_power_matches_a_direct_window_mean() {
        let (width, height) = (13, 11);
        let data: Vec<f32> = (0..width * height)
            .map(|i| ((i * 37 % 19) as f32 - 9.0) / 4.0)
            .collect();
        let plane = Plane::new(width, height, data.clone()).unwrap();
        let power = local_power(&plane);
        let half = POWER_WINDOW_HALF_WIDTH as isize;
        let window_area = ((2 * POWER_WINDOW_HALF_WIDTH + 1) as f32).powi(2);
        for y in 0..height {
            for x in 0..width {
                let mut direct = 0.0f32;
                for dy in -half..=half {
                    for dx in -half..=half {
                        let value = data[mirrored(y as isize + dy, height) * width
                            + mirrored(x as isize + dx, width)];
                        direct += value * value;
                    }
                }
                assert!((power[y * width + x] - direct / window_area).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn median_of_even_and_odd_corners() {
        let mut power = vec![0.0f32; 10 * 10];
        // The noise corner of a 10x10 plane is its last row's last value.
        power[99] = 3.0;
        assert_eq!(noise_power(&power, 10, 10), 3.0);
        let wide = vec![1.0, 2.0, 3.0, 4.0];
        // 2x2 plane: corner is the single last value.
        assert_eq!(noise_power(&wide, 2, 2), 4.0);
    }

    /// Deterministic pseudo-random values in `[-1, 1)`.
    fn pseudo_random(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
            })
            .collect()
    }

    /// The pair sums written the slow, obvious way.
    fn naive_sums(gain: &[f32], snr: &[f32], length: usize, depth: usize) -> AxisSums {
        let weights = pair_weights(max_pair_offset(length));
        let mut sums = AxisSums::zeros(length);
        let dot = |values: &[f32], a: usize, b: usize| -> f64 {
            (0..depth)
                .map(|line| {
                    f64::from(values[a * depth + line]) * f64::from(values[b * depth + line])
                })
                .sum()
        };
        for centre in 0..length {
            for (d, &weight) in weights.iter().enumerate().skip(1) {
                let usable = |a: Option<usize>, b: usize| {
                    a.filter(|_| b + END_MARGIN < length).map(|a| (a, b))
                };
                let integer = usable(centre.checked_sub(d), centre + d);
                let half = usable((centre + 1).checked_sub(d), centre + d);
                for (pair, target) in [(integer, &mut sums.integer), (half, &mut sums.half)] {
                    if let Some((a, b)) = pair.filter(|&(a, b)| a < b) {
                        target.correlation[centre] -= weight * dot(gain, a, b);
                        target.variance[centre] += weight * weight * dot(snr, a, b);
                    }
                }
            }
        }
        sums
    }

    #[test]
    fn tiled_pair_sums_match_the_direct_formula() {
        const LENGTH: usize = 70;
        const DEPTH: usize = 11;
        let gain = pseudo_random(LENGTH * DEPTH, 1);
        let snr: Vec<f32> = pseudo_random(LENGTH * DEPTH, 2)
            .iter()
            .map(|v| v.abs())
            .collect();
        let columns = AxisColumns {
            gain: &gain,
            snr: &snr,
            positions: LENGTH,
        };
        let mut tiled = AxisSums::zeros(LENGTH);
        tiled.add_columns(&columns);
        let direct = naive_sums(&gain, &snr, LENGTH, DEPTH);
        for (tiled, direct) in [
            (&tiled.integer, &direct.integer),
            (&tiled.half, &direct.half),
        ] {
            for (a, b) in tiled
                .correlation
                .iter()
                .chain(&tiled.variance)
                .zip(direct.correlation.iter().chain(&direct.variance))
            {
                assert!((a - b).abs() < 1e-3, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn energy_inside_the_end_margin_contributes_nothing() {
        const LENGTH: usize = 64;
        const DEPTH: usize = 8;
        let mut gain = vec![0.0f32; LENGTH * DEPTH];
        let mut snr = vec![0.0f32; LENGTH * DEPTH];
        for position in LENGTH - END_MARGIN..LENGTH {
            gain[position * DEPTH..(position + 1) * DEPTH].fill(1.0);
            snr[position * DEPTH..(position + 1) * DEPTH].fill(1.0);
        }
        let mut sums = AxisSums::zeros(LENGTH);
        sums.add_columns(&AxisColumns {
            gain: &gain,
            snr: &snr,
            positions: LENGTH,
        });
        assert!([&sums.integer, &sums.half].iter().all(|centres| {
            centres
                .correlation
                .iter()
                .chain(&centres.variance)
                .all(|&v| v == 0.0)
        }));
    }

    /// A line mirrored with a sign flip around a centre puts all the correlation on the centre
    /// kind (integer or half) that matches, and none on the other kind at that centre.
    fn mirrored_line(length: usize, centre_twice: usize) -> Vec<f32> {
        let noise = pseudo_random(length, 3);
        (0..length)
            .map(|i| {
                let mirror = centre_twice as isize - i as isize;
                if (mirror as usize) < length && (mirror as usize) < i {
                    -noise[mirror as usize]
                } else {
                    noise[i]
                }
            })
            .collect()
    }

    fn mirror_sums(centre_twice: usize) -> AxisSums {
        const LENGTH: usize = 80;
        let line = mirrored_line(LENGTH, centre_twice);
        let ones = vec![1.0f32; LENGTH];
        let mut sums = AxisSums::zeros(LENGTH);
        sums.add_columns(&AxisColumns {
            gain: &line,
            snr: &ones,
            positions: LENGTH,
        });
        sums
    }

    fn standardized_at(centres: &CentreSums, centre: usize) -> f64 {
        centres.correlation[centre] / centres.variance[centre].sqrt()
    }

    #[test]
    fn a_mirror_on_a_coefficient_shows_in_the_integer_sums() {
        let sums = mirror_sums(2 * 40);
        assert!(standardized_at(&sums.integer, 40) > 3.0 * standardized_at(&sums.half, 40).abs());
    }

    #[test]
    fn a_mirror_between_coefficients_shows_in_the_half_sums() {
        let sums = mirror_sums(2 * 40 + 1);
        assert!(standardized_at(&sums.half, 40) > 3.0 * standardized_at(&sums.integer, 40).abs());
    }

    #[test]
    fn pure_noise_has_no_signal_share() {
        let (width, height) = (40, 30);
        let data: Vec<f32> = (0..width * height)
            .map(|i| if (i * 7919) % 5 < 2 { 1.0 } else { -1.0 })
            .collect();
        let spectrum = snr_spectrum(&Plane::new(width, height, data).unwrap());
        let mean_share = spectrum.snr.data().iter().sum::<f32>() / spectrum.snr.data().len() as f32;
        assert!(mean_share < 0.2, "mean signal share {mean_share}");
    }
}
