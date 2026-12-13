//! Descale verification: a second, independent check of a candidate source size.
//!
//! An upscale along one axis is the linear map `y = A x`, where `A` (M x N) holds the
//! resampling weights of a known kernel. For the true source length and kernel, solving the
//! least-squares problem `min |A x - y|` and re-upscaling reproduces `y` almost exactly; for
//! any other length the reconstruction error is visibly larger. The error curve over
//! neighbouring sizes therefore has a sharp dip at the truth, and its depth is a confidence
//! signal that does not share the antisymmetry detector's failure modes.
//!
//! The least-squares inverse follows Descale (<https://github.com/Irrational-Encoding-Wizardry/descale>);
//! scoring a sweep of sizes by reconstruction error follows getnative
//! (<https://github.com/Infiziert90/getnative>).
//!
//! # Matrix definition
//!
//! `A` is exactly the matrix applied by [`crate::resample::resize`]: output sample `j` reads
//! the source at `(j + 0.5) * N / M - 0.5`, the kernel is widened by `N / M` only when
//! downscaling, indices are clamped at the borders and every row is normalized to sum to 1.
//!
//! A fractional source size `N_eff` (a 873.33-line source, say) is stored on a grid of
//! `ceil(N_eff)` samples; the scale is `N_eff / M` and indices past the grid are clamped.
//!
//! # Solver
//!
//! `AᵀA` is banded and symmetric positive definite. It is factored once per
//! (kernel, size, output length) with a banded Cholesky decomposition and the factor is reused
//! for every line. A tiny ridge term keeps the factorization defined when a kernel is nearly
//! degenerate at some scale.
//!
//! # Separability
//!
//! Width and height are verified independently on a decimated, central set of lines, so the
//! work per candidate stays far below a full 2D solve.

use crate::detect::Axis;
use crate::plane::Plane;
use crate::resample::{Kernel, fractional_axis_taps, resize};
use crate::stats::median;
use rayon::prelude::*;
use std::ops::Range;

/// Ridge added to the normal-equation diagonal. Row-normalized resampling matrices have
/// diagonal entries around 1, so this is far below any real signal yet keeps the Cholesky
/// pivots positive for ill-conditioned (strongly blurring) kernels.
const RIDGE: f64 = 1e-6;
/// Smallest error used as a divisor, so an exact reconstruction yields a large finite ratio.
const ERROR_FLOOR: f64 = 1e-9;
const DEFAULT_RADIUS: usize = 4;
const DEFAULT_MAX_LINES: usize = 64;
/// Share of each end of a line (and of the cross axis) excluded from the error: clamped edges
/// and padding make the border reconstruct poorly even at the true size.
const DEFAULT_BORDER_FRACTION: f64 = 0.1;
/// Dip ratio from which a candidate counts as confirmed. Calibrated on four generated sets
/// (synthetic 1/f fields and DIV2K photos, integer and fractional-ratio scales 1.25 to 4, four
/// kernels, clean / noise / JPEG variants): at 1.1 the detector's true sizes confirm in 99% of
/// clean, 90% of noisy (sigma 2/255) and 84% to 98% of JPEG cases, while about 0.1% of random
/// or block-aligned sizes on non-JPEG natives and 0.7% on JPEG natives confirm. Noisy upscales
/// dip only 1.1 to 1.4 because the noise floor is the same at every size, so a threshold near 2
/// would reject most of them. On JPEG, block-aligned candidates confirm for natives too (about
/// 95% of the detector's comb peaks), so the ratio cannot be trusted there.
pub const DEFAULT_CONFIRM_DIP_RATIO: f64 = 1.1;
/// Largest reconstruction error, as a share of the signal's mean absolute deviation, at which a
/// size still counts as confirmed. Clean and noisy upscales of photographs reconstruct within 0.1
/// (99% of them) and within 0.15 almost always; the false peaks of periodic UI content fit at
/// 0.17 or worse.
pub const DEFAULT_MAX_CONFIRM_RELATIVE_ERROR: f64 = 0.15;
/// Fractional refinement sweeps this far around the best integer size.
const REFINE_SPAN: f64 = 1.0;
const REFINE_COARSE_STEP: f64 = 0.1;
const REFINE_FINE_STEP: f64 = 0.01;
/// Size the smallest refinable source can have: an operator needs at least a few samples.
const MIN_SOURCE_LEN: usize = 2;

/// Kernels tried when the caller has no preference: the ones common in consumer tools.
pub const DEFAULT_KERNELS: [Kernel; 7] = [
    Kernel::Bilinear,
    Kernel::CATMULL_ROM,
    Kernel::MITCHELL,
    Kernel::LANCZOS3,
    Kernel::Lanczos { taps: 4 },
    Kernel::Spline36,
    Kernel::Area,
];

#[derive(Debug, Clone, PartialEq)]
pub struct SearchParams {
    /// Sizes `candidate - radius ..= candidate + radius` are evaluated, limited to
    /// `2..axis length`. A candidate below 2 is accepted but can never be confirmed.
    pub radius: usize,
    /// Upper bound on the lines (rows for width, columns for height) used per axis.
    pub max_lines: usize,
    /// Fraction of each end of the line and of the cross axis left out of the error. Valid
    /// range is `0.0..0.5`; values outside it are clamped so one sample always remains.
    pub border_fraction: f64,
    /// Search fractional sizes around the best integer size. The result is reported in
    /// `refined_size` only; it does not take part in `confirmed`.
    pub refine_fractional: bool,
    /// Minimum ratio of the median neighbouring error to the error at the best size.
    pub confirm_dip_ratio: f64,
    /// Largest reconstruction error (relative to the signal's mean absolute deviation) at the
    /// best size for it to count as confirmed.
    pub max_confirm_relative_error: f64,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            radius: DEFAULT_RADIUS,
            max_lines: DEFAULT_MAX_LINES,
            border_fraction: DEFAULT_BORDER_FRACTION,
            refine_fractional: true,
            confirm_dip_ratio: DEFAULT_CONFIRM_DIP_RATIO,
            max_confirm_relative_error: DEFAULT_MAX_CONFIRM_RELATIVE_ERROR,
        }
    }
}

/// Reconstruction error of one kernel over the swept sizes.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelCurve {
    pub kernel: Kernel,
    /// Mean absolute reconstruction error, one entry per swept size.
    pub errors: Vec<f64>,
    pub best_size: usize,
    /// Median of the other swept sizes' errors divided by the error at `best_size`.
    pub dip_ratio: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AxisVerification {
    pub candidate: usize,
    /// The swept sizes, shared by every curve.
    pub sizes: Vec<usize>,
    pub curves: Vec<KernelCurve>,
    pub best_kernel: Kernel,
    /// Size at which the best kernel reconstructs best.
    pub best_size: usize,
    /// The best kernel's `dip_ratio`: the median error of that kernel's other swept sizes
    /// divided by its error at `best_size`.
    pub dip_ratio: f64,
    /// The best kernel's error at `best_size` relative to the signal's mean absolute deviation.
    pub relative_error: f64,
    /// Fractional size with the lowest error, when refinement ran.
    pub refined_size: Option<f64>,
    /// The best size equals the candidate, the dip is at least the configured ratio and the fit
    /// error is within the configured limit. The best size must lie strictly inside the swept
    /// range. Judged on the integer sweep only.
    pub confirmed: bool,
}

/// Per-axis outcome; an axis is `None` when its candidate is not smaller than the plane side.
#[derive(Debug, Clone, PartialEq)]
pub struct Verification {
    pub width: Option<AxisVerification>,
    pub height: Option<AxisVerification>,
}

/// Verifies a detected source size `(width, height)` of `plane` against `kernels`.
pub fn verify(
    plane: &Plane,
    candidate: (usize, usize),
    kernels: &[Kernel],
    search: &SearchParams,
) -> Verification {
    let (width, height) = rayon::join(
        || verify_width(plane, candidate.0, kernels, search),
        || verify_height(plane, candidate.1, kernels, search),
    );
    Verification { width, height }
}

/// Verifies only the width axis (rows are read contiguously).
pub fn verify_width(
    plane: &Plane,
    candidate: usize,
    kernels: &[Kernel],
    search: &SearchParams,
) -> Option<AxisVerification> {
    let lines = LineSet::rows(plane, search);
    verify_axis(&lines, candidate, kernels, search)
}

/// Verifies only the height axis (columns are gathered once into contiguous lines).
pub fn verify_height(
    plane: &Plane,
    candidate: usize,
    kernels: &[Kernel],
    search: &SearchParams,
) -> Option<AxisVerification> {
    let lines = LineSet::columns(plane, search);
    verify_axis(&lines, candidate, kernels, search)
}

/// Least-squares descale of `plane` to a source of `width` x `height` samples (fractional
/// extents allowed; the output grid is their ceilings). Rows are solved first, then columns.
///
/// # Panics
/// If an extent is below two samples or not smaller than the plane side.
pub fn descale(plane: &Plane, width: f64, height: f64, kernel: Kernel) -> Plane {
    descale_unless(plane, width, height, kernel, &|| false)
        .expect("a descale that is never cancelled finishes")
}

/// [`descale`] that asks `cancelled` between its two axis passes and gives up (`None`) when it
/// answers true.
fn descale_unless(
    plane: &Plane,
    width: f64,
    height: f64,
    kernel: Kernel,
    cancelled: &dyn Fn() -> bool,
) -> Option<Plane> {
    let horizontal = AxisOperator::new(width, plane.width(), kernel);
    let vertical = AxisOperator::new(height, plane.height(), kernel);
    let narrow = transform_rows(plane, horizontal.grid_len, |y, x| {
        horizontal.descale_into(y, x)
    });
    if cancelled() {
        return None;
    }
    let narrow_transposed = narrow.transposed();
    Some(
        transform_rows(&narrow_transposed, vertical.grid_len, |y, x| {
            vertical.descale_into(y, x)
        })
        .transposed(),
    )
}

/// Descales `plane` to `width` x `height` with `kernel` and upscales the result back to the
/// plane's size. At the true source size and kernel the result matches the input up to noise; at
/// a wrong guess the detail the fit cannot represent is lost. Sizes are clamped to
/// `2..=side` of the plane.
pub fn round_trip(plane: &Plane, width: usize, height: usize, kernel: Kernel) -> Plane {
    round_trip_unless(plane, width, height, kernel, &|| false)
        .expect("a round trip that is never cancelled finishes")
}

/// [`round_trip`] that asks `cancelled` between its passes (each axis of the descale, then the
/// upscale) and gives up (`None`) when it answers true.
pub fn round_trip_unless(
    plane: &Plane,
    width: usize,
    height: usize,
    kernel: Kernel,
    cancelled: &dyn Fn() -> bool,
) -> Option<Plane> {
    let usable = |extent: usize, side: usize| extent.clamp(MIN_SOURCE_LEN.min(side), side);
    let (width, height) = (usable(width, plane.width()), usable(height, plane.height()));
    let too_small = plane.width() < MIN_SOURCE_LEN || plane.height() < MIN_SOURCE_LEN;
    if too_small || (width, height) == (plane.width(), plane.height()) {
        return Some(plane.clone());
    }
    let source = descale_unless(plane, width as f64, height as f64, kernel, cancelled)?;
    if cancelled() {
        return None;
    }
    Some(resize(&source, plane.width(), plane.height(), kernel))
}

/// How well one kernel explains an axis as an upscale from a given size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateFit {
    pub kernel: Kernel,
    /// Mean reconstruction error as a share of the lines' mean absolute deviation: near 0 for an
    /// exact fit, around the noise level otherwise.
    pub relative_error: f64,
    /// Median error of the neighbouring sizes divided by the error at this size.
    pub dip_ratio: f64,
}

/// The lines of one axis, taken once, to fit any number of candidate sizes against.
pub struct AxisFitter {
    lines: LineSet,
    crop: Range<usize>,
    scale: f64,
    search: SearchParams,
}

impl AxisFitter {
    pub fn new(plane: &Plane, axis: Axis, search: SearchParams) -> Self {
        let lines = LineSet::along(plane, axis, &search);
        let crop = central_range(lines.line_len, search.border_fraction);
        let scale = signal_scale(&lines, &crop);
        Self {
            lines,
            crop,
            scale,
            search,
        }
    }

    /// The kernel among `kernels` that reconstructs the axis best when it is taken as an upscale
    /// of `size` samples. `None` when `size` is below 2 or not smaller than the axis.
    pub fn fit(&self, size: usize, kernels: &[Kernel]) -> Option<CandidateFit> {
        let output_len = self.lines.line_len;
        if size < MIN_SOURCE_LEN || size >= output_len || kernels.is_empty() {
            return None;
        }
        let sizes = sweep_sizes(size, output_len, self.search.radius);
        let errors = sweep_errors(&self.lines, kernels, &sizes, &self.crop);
        let at = sizes.iter().position(|&swept| swept == size)?;
        best_fit(kernels, &errors, sizes.len(), at, self.scale)
    }
}

fn best_fit(
    kernels: &[Kernel],
    errors: &[f64],
    sweep_len: usize,
    at: usize,
    scale: f64,
) -> Option<CandidateFit> {
    kernels
        .iter()
        .zip(errors.chunks_exact(sweep_len))
        .map(|(&kernel, errors)| CandidateFit {
            kernel,
            relative_error: errors[at] / scale,
            dip_ratio: dip_ratio(errors, at),
        })
        .min_by(|a, b| a.relative_error.total_cmp(&b.relative_error))
}

/// Relative reconstruction error (see [`CandidateFit::relative_error`]) at each of `sizes`, on at
/// most `max_lines` evenly spaced lines.
///
/// # Panics
/// If a size is below 2 or not smaller than the axis length.
pub fn error_curve(
    plane: &Plane,
    axis: Axis,
    sizes: &[usize],
    kernel: Kernel,
    max_lines: usize,
) -> Vec<f64> {
    let search = SearchParams {
        max_lines,
        ..SearchParams::default()
    };
    let lines = LineSet::along(plane, axis, &search);
    let crop = central_range(lines.line_len, search.border_fraction);
    let scale = signal_scale(&lines, &crop);
    sizes
        .par_iter()
        .map(|&size| {
            let operator = AxisOperator::new(size as f64, lines.line_len, kernel);
            line_set_error(&operator, &lines, &crop) / scale
        })
        .collect()
}

/// Lines extracted from one axis, contiguous so every solve reads memory linearly.
struct LineSet {
    line_len: usize,
    data: Vec<f32>,
}

impl LineSet {
    fn along(plane: &Plane, axis: Axis, search: &SearchParams) -> Self {
        match axis {
            Axis::Horizontal => Self::rows(plane, search),
            Axis::Vertical => Self::columns(plane, search),
        }
    }

    fn rows(plane: &Plane, search: &SearchParams) -> Self {
        let lines = select_cross_positions(plane.height(), search);
        let data = lines.iter().flat_map(|&y| plane.row(y)).copied().collect();
        Self {
            line_len: plane.width(),
            data,
        }
    }

    fn columns(plane: &Plane, search: &SearchParams) -> Self {
        let lines = select_cross_positions(plane.width(), search);
        let data = lines
            .iter()
            .flat_map(|&x| (0..plane.height()).map(move |y| plane.get(x, y)))
            .collect();
        Self {
            line_len: plane.height(),
            data,
        }
    }

    fn lines(&self) -> impl Iterator<Item = &[f32]> {
        self.data.chunks_exact(self.line_len)
    }

    fn count(&self) -> usize {
        self.data.len() / self.line_len
    }
}

/// Evenly spaced positions in the central part of an axis of `length` samples.
fn select_cross_positions(length: usize, search: &SearchParams) -> Vec<usize> {
    let central = central_range(length, search.border_fraction);
    let stride = central.len().div_ceil(search.max_lines.max(1)).max(1);
    central.step_by(stride).collect()
}

/// Central part of a line; the border is clamped so at least one sample always remains.
fn central_range(length: usize, border_fraction: f64) -> Range<usize> {
    let border = ((length as f64 * border_fraction) as usize).min((length - 1) / 2);
    border..length - border
}

fn verify_axis(
    lines: &LineSet,
    candidate: usize,
    kernels: &[Kernel],
    search: &SearchParams,
) -> Option<AxisVerification> {
    let output_len = lines.line_len;
    if candidate >= output_len || kernels.is_empty() {
        return None;
    }
    let sizes = sweep_sizes(candidate, output_len, search.radius);
    if sizes.is_empty() {
        return None;
    }
    let crop = central_range(output_len, search.border_fraction);
    let errors = sweep_errors(lines, kernels, &sizes, &crop);

    let curves: Vec<KernelCurve> = kernels
        .iter()
        .zip(errors.chunks_exact(sizes.len()))
        .map(|(&kernel, errors)| kernel_curve(kernel, &sizes, errors))
        .collect();
    let best = curves
        .iter()
        .min_by(|a, b| min_error(a).total_cmp(&min_error(b)))
        .expect("kernels is non-empty");
    let refined_size = search
        .refine_fractional
        .then(|| refine_fractional(lines, best.kernel, best.best_size, &crop));
    let relative_error = min_error(best) / signal_scale(lines, &crop);
    Some(AxisVerification {
        candidate,
        confirmed: best.best_size == candidate
            && is_interior(&sizes, best.best_size)
            && best.dip_ratio >= search.confirm_dip_ratio
            && relative_error <= search.max_confirm_relative_error,
        relative_error,
        sizes,
        best_kernel: best.kernel,
        best_size: best.best_size,
        dip_ratio: best.dip_ratio,
        refined_size,
        curves,
    })
}

/// Sizes `candidate - radius ..= candidate + radius`, limited to `2..output_len`.
fn sweep_sizes(candidate: usize, output_len: usize, radius: usize) -> Vec<usize> {
    let first_size = candidate.saturating_sub(radius).max(MIN_SOURCE_LEN);
    let last_size = candidate.saturating_add(radius).min(output_len - 1);
    (first_size..=last_size).collect()
}

/// Reconstruction error for every (kernel, size) pair, kernel-major.
fn sweep_errors(
    lines: &LineSet,
    kernels: &[Kernel],
    sizes: &[usize],
    crop: &Range<usize>,
) -> Vec<f64> {
    let jobs: Vec<(Kernel, usize)> = kernels
        .iter()
        .flat_map(|&kernel| sizes.iter().map(move |&size| (kernel, size)))
        .collect();
    jobs.par_iter()
        .map(|&(kernel, size)| {
            line_set_error(
                &AxisOperator::new(size as f64, lines.line_len, kernel),
                lines,
                crop,
            )
        })
        .collect()
}

/// Mean absolute deviation of the lines from their own mean over `crop`: the scale a
/// reconstruction error is judged against.
fn signal_scale(lines: &LineSet, crop: &Range<usize>) -> f64 {
    let total: f64 = lines
        .lines()
        .map(|line| {
            let part = &line[crop.clone()];
            let mean = part.iter().map(|&v| f64::from(v)).sum::<f64>() / part.len() as f64;
            part.iter()
                .map(|&v| (f64::from(v) - mean).abs())
                .sum::<f64>()
        })
        .sum();
    (total / (lines.count() * crop.len()) as f64).max(ERROR_FLOOR)
}

/// A minimum at either end of the sweep is a slope, not a dip: error keeps falling toward the
/// plane side because the fit approaches the identity there.
fn is_interior(sizes: &[usize], size: usize) -> bool {
    sizes.first().is_some_and(|&first| size > first)
        && sizes.last().is_some_and(|&last| size < last)
}

fn min_error(curve: &KernelCurve) -> f64 {
    curve.errors.iter().copied().fold(f64::INFINITY, f64::min)
}

/// Median error of the sizes other than `at`, divided by the error at `at`.
fn dip_ratio(errors: &[f64], at: usize) -> f64 {
    let others: Vec<f64> = errors
        .iter()
        .enumerate()
        .filter(|&(index, _)| index != at)
        .map(|(_, &error)| error)
        .collect();
    median(&others) / errors[at].max(ERROR_FLOOR)
}

fn kernel_curve(kernel: Kernel, sizes: &[usize], errors: &[f64]) -> KernelCurve {
    let (best_index, _) = errors
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .expect("at least one size is swept");
    KernelCurve {
        kernel,
        errors: errors.to_vec(),
        best_size: sizes[best_index],
        dip_ratio: dip_ratio(errors, best_index),
    }
}

/// Coarse then fine grid search for the fractional size with the lowest error. The error is
/// not smooth across integers (the grid length steps there), so a grid beats a bracketing
/// method.
fn refine_fractional(lines: &LineSet, kernel: Kernel, near: usize, crop: &Range<usize>) -> f64 {
    let best_around = |center: f64, span: f64, step: f64| -> f64 {
        let steps = (span / step).round() as i64;
        (-steps..=steps)
            .map(|i| center + i as f64 * step)
            .filter(|&extent| {
                extent >= MIN_SOURCE_LEN as f64 && (extent.ceil() as usize) < lines.line_len
            })
            .collect::<Vec<_>>()
            .par_iter()
            .map(|&extent| {
                let operator = AxisOperator::new(extent, lines.line_len, kernel);
                (extent, line_set_error(&operator, lines, crop))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(center, |(extent, _)| extent)
    };
    let coarse = best_around(near as f64, REFINE_SPAN, REFINE_COARSE_STEP);
    best_around(coarse, REFINE_COARSE_STEP, REFINE_FINE_STEP)
}

/// Mean absolute difference between each line and its re-upscaled least-squares descale,
/// over the `crop` positions of the line, divided by `sqrt((M - N) / M)`.
///
/// A least-squares fit absorbs `N` of the `M` degrees of freedom, so the expected residual of
/// pure noise shrinks as `sqrt((M - N) / M)`. Without this division the curve is biased toward
/// larger sizes, which makes a candidate close to the line length look like a dip.
fn line_set_error(operator: &AxisOperator, lines: &LineSet, crop: &Range<usize>) -> f64 {
    let degrees_of_freedom_share =
        (operator.output_len as f64 - operator.source_extent) / operator.output_len as f64;
    let mut line = vec![0.0; operator.output_len];
    let mut source = vec![0.0; operator.grid_len];
    let mut reconstruction = vec![0.0; operator.output_len];
    let total: f64 = lines
        .lines()
        .map(|raw| {
            widen(raw, &mut line);
            operator.descale_into(&line, &mut source);
            operator.upsample_into(&source, &mut reconstruction);
            line[crop.clone()]
                .iter()
                .zip(&reconstruction[crop.clone()])
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
        })
        .sum();
    total / (lines.count() * crop.len()) as f64 / degrees_of_freedom_share.sqrt()
}

fn widen(raw: &[f32], out: &mut [f64]) {
    out.iter_mut()
        .zip(raw)
        .for_each(|(out, &value)| *out = f64::from(value));
}

/// Applies `per_line` to every row of `plane`, producing rows of `output_len` samples.
fn transform_rows(
    plane: &Plane,
    output_len: usize,
    per_line: impl Fn(&[f64], &mut [f64]) + Sync,
) -> Plane {
    let mut out = vec![0.0f32; output_len * plane.height()];
    out.par_chunks_mut(output_len).enumerate().for_each_init(
        || (vec![0.0; plane.width()], vec![0.0; output_len]),
        |(input, output), (y, out_row)| {
            widen(plane.row(y), input);
            per_line(input, output);
            out_row
                .iter_mut()
                .zip(output.iter())
                .for_each(|(out, &value)| *out = value as f32);
        },
    );
    Plane::new(output_len, plane.height(), out).expect("finite input yields finite output")
}

/// One axis of the forward model: the sparse upscale matrix `A` and the factored normal
/// equations `AᵀA + ridge`.
pub(crate) struct AxisOperator {
    source_extent: f64,
    grid_len: usize,
    output_len: usize,
    /// Row `j` of `A` is `weights[row_starts[j]..row_starts[j + 1]]` starting at column
    /// `first_columns[j]`; the taps of a row are contiguous after clamping.
    first_columns: Vec<usize>,
    row_starts: Vec<usize>,
    weights: Vec<f64>,
    normal_factor: BandedCholesky,
}

impl AxisOperator {
    pub(crate) fn new(source_extent: f64, output_len: usize, kernel: Kernel) -> Self {
        let grid_len = source_extent.ceil() as usize;
        assert!(
            source_extent >= MIN_SOURCE_LEN as f64 && grid_len <= output_len,
            "source extent {source_extent} must be in [{MIN_SOURCE_LEN}, {output_len}]"
        );
        let rows: Vec<(usize, Vec<f64>)> =
            fractional_axis_taps(grid_len, source_extent, output_len, kernel)
                .iter()
                .map(|taps| merge_clamped_taps(taps))
                .collect();
        let mut first_columns = Vec::with_capacity(output_len);
        let mut row_starts = vec![0];
        let mut weights = Vec::new();
        for (first, row) in &rows {
            first_columns.push(*first);
            weights.extend_from_slice(row);
            row_starts.push(weights.len());
        }
        let normal_factor = BandedCholesky::factor(normal_matrix(grid_len, &rows));
        Self {
            source_extent,
            grid_len,
            output_len,
            first_columns,
            row_starts,
            weights,
            normal_factor,
        }
    }

    fn row(&self, j: usize) -> (usize, &[f64]) {
        (
            self.first_columns[j],
            &self.weights[self.row_starts[j]..self.row_starts[j + 1]],
        )
    }

    pub(crate) fn grid_len(&self) -> usize {
        self.grid_len
    }

    /// `out = A grid`
    fn upsample_into(&self, grid: &[f64], out: &mut [f64]) {
        for (j, out) in out.iter_mut().enumerate() {
            let (first, row) = self.row(j);
            *out = row.iter().zip(&grid[first..]).map(|(w, g)| w * g).sum();
        }
    }

    /// Solves `(AᵀA + ridge) x = Aᵀ y` into `out`.
    fn descale_into(&self, y: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (j, &value) in y.iter().enumerate() {
            let (first, row) = self.row(j);
            out[first..]
                .iter_mut()
                .zip(row)
                .for_each(|(slot, w)| *slot += w * value);
        }
        self.normal_factor.solve_in_place(out);
    }

    /// [`Self::upsample_into`] for `L` lines stored interleaved (`grid[i][lane]`), so the
    /// per-sample work vectorizes across lines.
    pub(crate) fn upsample_lanes<const L: usize>(&self, grid: &[[f64; L]], out: &mut [[f64; L]]) {
        for (j, out) in out.iter_mut().enumerate() {
            let (first, row) = self.row(j);
            *out = [0.0; L];
            for (w, g) in row.iter().zip(&grid[first..]) {
                out.iter_mut().zip(g).for_each(|(sum, g)| *sum += w * g);
            }
        }
    }

    /// [`Self::descale_into`] for `L` interleaved lines.
    pub(crate) fn descale_lanes<const L: usize>(&self, y: &[[f64; L]], out: &mut [[f64; L]]) {
        out.fill([0.0; L]);
        for (j, value) in y.iter().enumerate() {
            let (first, row) = self.row(j);
            for (slot, w) in out[first..].iter_mut().zip(row) {
                slot.iter_mut()
                    .zip(value)
                    .for_each(|(slot, v)| *slot += w * v);
            }
        }
        self.normal_factor.solve_lanes_in_place(out);
    }
}

/// Collapses a row's clamped taps (repeated border indices) into one contiguous weight window.
fn merge_clamped_taps(taps: &[(usize, f32)]) -> (usize, Vec<f64>) {
    let first = taps.first().expect("every output has a tap").0;
    let last = taps.last().expect("every output has a tap").0;
    let mut window = vec![0.0; last - first + 1];
    for &(index, weight) in taps {
        window[index - first] += f64::from(weight);
    }
    (first, window)
}

/// Lower band of `AᵀA + ridge * I`, `band[i][d] = G[i][i - d]`.
fn normal_matrix(size: usize, rows: &[(usize, Vec<f64>)]) -> BandedMatrix {
    let half_bandwidth = rows.iter().map(|(_, row)| row.len() - 1).max().unwrap_or(0);
    let mut matrix = BandedMatrix::zeros(size, half_bandwidth);
    for (first, row) in rows {
        for (a, wa) in row.iter().enumerate() {
            for (b, wb) in row[..=a].iter().enumerate() {
                *matrix.at_mut(first + a, a - b) += wa * wb;
            }
        }
    }
    (0..size).for_each(|i| *matrix.at_mut(i, 0) += RIDGE);
    matrix
}

/// Symmetric banded storage: only the lower triangle within `half_bandwidth` of the diagonal.
struct BandedMatrix {
    size: usize,
    half_bandwidth: usize,
    band: Vec<f64>,
}

impl BandedMatrix {
    fn zeros(size: usize, half_bandwidth: usize) -> Self {
        Self {
            size,
            half_bandwidth,
            band: vec![0.0; size * (half_bandwidth + 1)],
        }
    }

    fn index(&self, row: usize, distance: usize) -> usize {
        row * (self.half_bandwidth + 1) + distance
    }

    fn at(&self, row: usize, distance: usize) -> f64 {
        self.band[self.index(row, distance)]
    }

    fn at_mut(&mut self, row: usize, distance: usize) -> &mut f64 {
        let index = self.index(row, distance);
        &mut self.band[index]
    }
}

/// Cholesky factor `L` (with `G = L Lᵀ`) of a banded SPD matrix, kept in the same layout.
struct BandedCholesky(BandedMatrix);

impl BandedCholesky {
    fn factor(mut matrix: BandedMatrix) -> Self {
        let half_bandwidth = matrix.half_bandwidth;
        for i in 0..matrix.size {
            let window_start = i.saturating_sub(half_bandwidth);
            for k in window_start..=i {
                let overlap: f64 = (window_start..k)
                    .map(|j| matrix.at(i, i - j) * matrix.at(k, k - j))
                    .sum();
                let reduced = matrix.at(i, i - k) - overlap;
                *matrix.at_mut(i, i - k) = if k == i {
                    reduced.sqrt()
                } else {
                    reduced / matrix.at(k, 0)
                };
            }
        }
        Self(matrix)
    }

    /// Replaces the right-hand side `rhs` by the solution of `L Lᵀ x = rhs`.
    fn solve_in_place(&self, rhs: &mut [f64]) {
        let factor = &self.0;
        for i in 0..factor.size {
            let window_start = i.saturating_sub(factor.half_bandwidth);
            let carried: f64 = (window_start..i)
                .map(|j| factor.at(i, i - j) * rhs[j])
                .sum();
            rhs[i] = (rhs[i] - carried) / factor.at(i, 0);
        }
        for i in (0..factor.size).rev() {
            let window_end = (i + factor.half_bandwidth).min(factor.size - 1);
            let carried: f64 = (i + 1..=window_end)
                .map(|j| factor.at(j, j - i) * rhs[j])
                .sum();
            rhs[i] = (rhs[i] - carried) / factor.at(i, 0);
        }
    }

    /// [`Self::solve_in_place`] for `L` interleaved right-hand sides.
    fn solve_lanes_in_place<const L: usize>(&self, rhs: &mut [[f64; L]]) {
        let factor = &self.0;
        for i in 0..factor.size {
            let window_start = i.saturating_sub(factor.half_bandwidth);
            let mut carried = [0.0; L];
            for (j, solved) in (window_start..i).zip(&rhs[window_start..i]) {
                let weight = factor.at(i, i - j);
                carried
                    .iter_mut()
                    .zip(solved)
                    .for_each(|(c, r)| *c += weight * r);
            }
            let pivot = factor.at(i, 0);
            rhs[i]
                .iter_mut()
                .zip(carried)
                .for_each(|(r, c)| *r = (*r - c) / pivot);
        }
        for i in (0..factor.size).rev() {
            let window_end = (i + factor.half_bandwidth).min(factor.size - 1);
            let mut carried = [0.0; L];
            for (j, solved) in (i + 1..=window_end).zip(&rhs[i + 1..=window_end]) {
                let weight = factor.at(j, j - i);
                carried
                    .iter_mut()
                    .zip(solved)
                    .for_each(|(c, r)| *c += weight * r);
            }
            let pivot = factor.at(i, 0);
            rhs[i]
                .iter_mut()
                .zip(carried)
                .for_each(|(r, c)| *r = (*r - c) / pivot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resample::resize;
    use crate::synth::natural_field;

    const SEED: u64 = 11;
    const NATURAL_BETA: f32 = 2.0;
    const ROUND_TRIP_TOLERANCE: f32 = 1e-3;
    const FRACTIONAL_TOLERANCE: f64 = 0.05;
    const KERNELS: [Kernel; 3] = [Kernel::Bilinear, Kernel::CATMULL_ROM, Kernel::LANCZOS3];

    fn source_plane(width: usize, height: usize) -> Plane {
        natural_field(width, height, NATURAL_BETA, SEED)
    }

    fn no_refinement() -> SearchParams {
        SearchParams {
            refine_fractional: false,
            ..SearchParams::default()
        }
    }

    #[test]
    fn descale_recovers_the_source_of_a_noise_free_upscale() {
        let source = source_plane(60, 44);
        for kernel in KERNELS {
            let upscaled = resize(&source, 120, 77, kernel);
            let recovered = descale(&upscaled, 60.0, 44.0, kernel);
            assert_eq!((recovered.width(), recovered.height()), (60, 44));
            let worst = recovered
                .data()
                .iter()
                .zip(source.data())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(worst < ROUND_TRIP_TOLERANCE, "{}: {worst}", kernel);
        }
    }

    #[test]
    fn error_dips_at_the_true_size_for_the_true_kernel() {
        let source = source_plane(300, 200);
        let upscaled = resize(&source, 500, 360, Kernel::CATMULL_ROM);
        let verification = verify(&upscaled, (300, 200), &KERNELS, &no_refinement());
        for axis in [verification.width, verification.height] {
            let axis = axis.expect("candidate is smaller than the plane");
            assert_eq!(axis.best_kernel, Kernel::CATMULL_ROM);
            assert_eq!(axis.best_size, axis.candidate);
            assert!(axis.dip_ratio > 100.0, "{}", axis.dip_ratio);
            assert!(axis.confirmed);
        }
    }

    #[test]
    fn a_dip_with_a_poor_fit_is_not_confirmed() {
        let source = source_plane(300, 200);
        let upscaled = resize(&source, 500, 360, Kernel::CATMULL_ROM);
        let search = SearchParams {
            max_confirm_relative_error: 0.0,
            ..no_refinement()
        };
        let verification = verify(&upscaled, (300, 200), &KERNELS, &search);
        for axis in [verification.width, verification.height] {
            let axis = axis.expect("candidate is smaller than the plane");
            assert_eq!(axis.best_size, axis.candidate);
            assert!(axis.dip_ratio >= search.confirm_dip_ratio);
            assert!(axis.relative_error > 0.0);
            assert!(!axis.confirmed);
        }
    }

    #[test]
    fn a_wrong_candidate_is_not_confirmed() {
        let source = source_plane(300, 200);
        let upscaled = resize(&source, 500, 360, Kernel::CATMULL_ROM);
        let verification = verify(&upscaled, (310, 190), &KERNELS, &no_refinement());
        for axis in [verification.width, verification.height] {
            let axis = axis.expect("candidate is smaller than the plane");
            assert!(!axis.confirmed);
            assert_ne!(axis.best_size, axis.candidate);
        }
    }

    #[test]
    fn candidate_not_below_the_plane_side_is_skipped() {
        let plane = source_plane(40, 30);
        let verification = verify(&plane, (40, 20), &KERNELS, &no_refinement());
        assert!(verification.width.is_none());
        assert!(verification.height.is_some());
    }

    #[test]
    fn planes_too_small_to_sweep_yield_no_verification() {
        let tiny = source_plane(2, 2);
        let verification = verify(&tiny, (1, 1), &KERNELS, &no_refinement());
        assert!(verification.width.is_none() && verification.height.is_none());
        let sliver = source_plane(1, 20);
        assert!(verify_width(&sliver, 0, &KERNELS, &no_refinement()).is_none());
    }

    #[test]
    fn out_of_range_border_fraction_still_gives_finite_results() {
        let plane = source_plane(80, 60);
        for border_fraction in [0.6, 1.5, -1.0, f64::NAN] {
            let search = SearchParams {
                border_fraction,
                ..no_refinement()
            };
            let axis = verify_width(&plane, 40, &KERNELS, &search).expect("candidate fits");
            assert!(axis.dip_ratio.is_finite(), "{border_fraction}");
        }
    }

    #[test]
    fn huge_radius_is_clamped_to_the_plane() {
        let plane = source_plane(30, 20);
        let search = SearchParams {
            radius: usize::MAX,
            ..no_refinement()
        };
        let axis = verify_width(&plane, 15, &KERNELS, &search).expect("candidate fits");
        assert_eq!(axis.sizes.last(), Some(&29));
    }

    #[test]
    fn candidate_next_to_the_plane_side_is_not_confirmed() {
        let plane = source_plane(50, 40);
        let axis = verify_width(&plane, 49, &KERNELS, &no_refinement()).expect("candidate fits");
        assert!(
            !axis.confirmed,
            "best {} dip {}",
            axis.best_size, axis.dip_ratio
        );
    }

    #[test]
    fn fractional_source_size_is_recovered() {
        const TRUE_EXTENT: f64 = 300.33;
        let grid = source_plane(301, 200);
        let operator = AxisOperator::new(TRUE_EXTENT, 520, Kernel::CATMULL_ROM);
        let wide = transform_rows(&grid, 520, |x, y| operator.upsample_into(x, y));
        let upscaled = resize(&wide, 520, 360, Kernel::CATMULL_ROM);
        let axis = verify_width(&upscaled, 300, &KERNELS, &SearchParams::default())
            .expect("candidate is smaller than the plane");
        let refined = axis.refined_size.expect("refinement is on by default");
        assert!(
            (refined - TRUE_EXTENT).abs() < FRACTIONAL_TOLERANCE,
            "{refined}"
        );
    }

    #[test]
    fn banded_solve_matches_dense_solve() {
        let (source_extent, output_len) = (9.0, 17);
        let operator = AxisOperator::new(source_extent, output_len, Kernel::LANCZOS3);
        let n = operator.grid_len;
        let mut dense_a = vec![vec![0.0; n]; output_len];
        for (j, dense_row) in dense_a.iter_mut().enumerate() {
            let (first, row) = operator.row(j);
            dense_row[first..first + row.len()].copy_from_slice(row);
        }
        let mut system: Vec<Vec<f64>> = (0..n)
            .map(|r| {
                (0..n)
                    .map(|c| {
                        let gram: f64 = dense_a.iter().map(|row| row[r] * row[c]).sum();
                        gram + if r == c { RIDGE } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let y: Vec<f64> = (0..output_len).map(|j| (j as f64 * 0.7).sin()).collect();
        let mut rhs: Vec<f64> = (0..n)
            .map(|c| dense_a.iter().zip(&y).map(|(row, v)| row[c] * v).sum())
            .collect();

        let mut banded = vec![0.0; n];
        operator.descale_into(&y, &mut banded);

        let dense = gaussian_elimination(&mut system, &mut rhs);
        for (a, b) in banded.iter().zip(&dense) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    fn gaussian_elimination(matrix: &mut [Vec<f64>], rhs: &mut [f64]) -> Vec<f64> {
        let n = rhs.len();
        for pivot in 0..n {
            for row in pivot + 1..n {
                let factor = matrix[row][pivot] / matrix[pivot][pivot];
                for col in pivot..n {
                    matrix[row][col] -= factor * matrix[pivot][col];
                }
                rhs[row] -= factor * rhs[pivot];
            }
        }
        let mut solution = vec![0.0; n];
        for row in (0..n).rev() {
            let known: f64 = (row + 1..n).map(|c| matrix[row][c] * solution[c]).sum();
            solution[row] = (rhs[row] - known) / matrix[row][row];
        }
        solution
    }

    const LANES: usize = 8;

    fn interleaved_values(len: usize) -> Vec<[f64; LANES]> {
        (0..len)
            .map(|i| std::array::from_fn(|lane| ((i * 7 + lane * 13 + i * lane) % 17) as f64 - 8.0))
            .collect()
    }

    fn lane(values: &[[f64; LANES]], lane: usize) -> Vec<f64> {
        values.iter().map(|position| position[lane]).collect()
    }

    #[test]
    fn interleaved_lines_match_the_single_line_solver() {
        const LINE_LEN: usize = 90;
        let operator = AxisOperator::new(57.0, LINE_LEN, Kernel::LANCZOS3);
        let lines = interleaved_values(LINE_LEN);
        let mut grid = vec![[0.0; LANES]; operator.grid_len()];
        let mut upsampled = vec![[0.0; LANES]; LINE_LEN];
        operator.descale_lanes(&lines, &mut grid);
        operator.upsample_lanes(&grid, &mut upsampled);
        for index in 0..LANES {
            let mut expected_grid = vec![0.0; operator.grid_len()];
            let mut expected_upsampled = vec![0.0; LINE_LEN];
            operator.descale_into(&lane(&lines, index), &mut expected_grid);
            operator.upsample_into(&expected_grid, &mut expected_upsampled);
            let worst = |a: Vec<f64>, b: &[f64]| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0, f64::max)
            };
            assert!(worst(lane(&grid, index), &expected_grid) < 1e-12);
            assert!(worst(lane(&upsampled, index), &expected_upsampled) < 1e-12);
        }
    }

    const TRUE_SOURCE: (usize, usize) = (300, 200);
    const UPSCALED: (usize, usize) = (500, 360);
    const WRONG_GUESS_OFFSET: usize = 12;
    /// A wrong size must lose at least this many times the true size's residual.
    const ROUND_TRIP_MIN_CONTRAST: f32 = 20.0;

    fn rms_difference(a: &Plane, b: &Plane) -> f32 {
        let total: f32 = a
            .data()
            .iter()
            .zip(b.data())
            .map(|(x, y)| (x - y) * (x - y))
            .sum();
        (total / a.data().len() as f32).sqrt()
    }

    #[test]
    fn round_trip_reproduces_the_input_only_at_the_true_size_and_kernel() {
        let source = source_plane(TRUE_SOURCE.0, TRUE_SOURCE.1);
        let upscaled = resize(&source, UPSCALED.0, UPSCALED.1, Kernel::CATMULL_ROM);
        let residual = |width: usize, height: usize, kernel: Kernel| {
            rms_difference(&round_trip(&upscaled, width, height, kernel), &upscaled)
        };
        let at_truth = residual(TRUE_SOURCE.0, TRUE_SOURCE.1, Kernel::CATMULL_ROM);
        for offset in [WRONG_GUESS_OFFSET as isize, -(WRONG_GUESS_OFFSET as isize)] {
            let width = TRUE_SOURCE.0.checked_add_signed(offset).unwrap();
            let height = TRUE_SOURCE.1.checked_add_signed(offset).unwrap();
            let wrong = residual(width, height, Kernel::CATMULL_ROM);
            assert!(
                wrong > ROUND_TRIP_MIN_CONTRAST * at_truth,
                "offset {offset}: {wrong} vs {at_truth}"
            );
        }
        let wrong_kernel = residual(TRUE_SOURCE.0, TRUE_SOURCE.1, Kernel::Bilinear);
        assert!(wrong_kernel > ROUND_TRIP_MIN_CONTRAST * at_truth);
    }

    #[test]
    fn round_trip_at_the_plane_size_is_the_identity() {
        let plane = source_plane(40, 30);
        assert_eq!(round_trip(&plane, 40, 30, Kernel::MITCHELL), plane);
        assert_eq!(round_trip(&plane, 400, 300, Kernel::MITCHELL), plane);
    }

    #[test]
    fn a_cancelled_round_trip_stops_without_a_result() {
        let plane = source_plane(40, 30);
        assert!(round_trip_unless(&plane, 20, 15, Kernel::MITCHELL, &|| true).is_none());
        assert_eq!(
            round_trip_unless(&plane, 20, 15, Kernel::MITCHELL, &|| false),
            Some(round_trip(&plane, 20, 15, Kernel::MITCHELL))
        );
    }

    #[test]
    fn candidate_fit_picks_the_true_kernel_with_a_deep_dip() {
        let source = source_plane(TRUE_SOURCE.0, TRUE_SOURCE.1);
        let upscaled = resize(&source, UPSCALED.0, UPSCALED.1, Kernel::CATMULL_ROM);
        let search = no_refinement();
        let horizontal = AxisFitter::new(&upscaled, Axis::Horizontal, search.clone());
        let fit = horizontal.fit(TRUE_SOURCE.0, &KERNELS).unwrap();
        assert_eq!(fit.kernel, Kernel::CATMULL_ROM);
        assert!(fit.dip_ratio > 100.0, "{}", fit.dip_ratio);
        let wrong = horizontal.fit(TRUE_SOURCE.0 - 3, &KERNELS).unwrap();
        assert!(wrong.relative_error > 20.0 * fit.relative_error);
        let vertical = AxisFitter::new(&upscaled, Axis::Vertical, search);
        assert!(vertical.fit(UPSCALED.1, &KERNELS).is_none());
    }

    #[test]
    fn error_curve_has_its_minimum_at_the_true_size() {
        const MAX_LINES: usize = 32;
        let source = source_plane(TRUE_SOURCE.0, TRUE_SOURCE.1);
        let upscaled = resize(&source, UPSCALED.0, UPSCALED.1, Kernel::CATMULL_ROM);
        let sizes: Vec<usize> = (TRUE_SOURCE.1 - 5..=TRUE_SOURCE.1 + 5).collect();
        let curve = error_curve(
            &upscaled,
            Axis::Vertical,
            &sizes,
            Kernel::CATMULL_ROM,
            MAX_LINES,
        );
        let lowest = curve
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| sizes[index]);
        assert_eq!(lowest, Some(TRUE_SOURCE.1));
    }

    #[test]
    fn kernels_are_found_by_their_reported_name() {
        for kernel in DEFAULT_KERNELS {
            assert_eq!(kernel.to_string().parse(), Ok(kernel));
        }
        assert!("nonsense".parse::<Kernel>().is_err());
    }
}
