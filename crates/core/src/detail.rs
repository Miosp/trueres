//! How much real fine detail an axis carries, from its power profile `P(k) = Σ_lines F[k]²`.
//!
//! A mirror can only be measured where the spectrum has content to mirror. Soft photos
//! have none near their source Nyquist, so "no mirror found" there means "can't tell", not
//! "native". The profile also reveals where content ends: an upscale leaves a floor above
//! the source size.

use crate::stats::median;

/// Share of the spectrum at each end whose level defines the high-frequency floor (top band)
/// and the low-frequency reference (bottom band).
const FLOOR_BAND_FRACTION: f64 = 0.1;
/// Smoothing window is `length / SMOOTHING_DIVISOR` indices wide, so ripple from individual
/// coefficients doesn't move the cutoff while real roll-offs survive.
const SMOOTHING_DIVISOR: usize = 64;
const MIN_SMOOTHING_WINDOW: usize = 3;
/// The profile counts as detail while it stays this many decades (log10 of power) above the
/// floor. Resampling kernels roll off gradually and leave attenuated spectrum copies above the
/// source size, so a small margin overshoots the source size on upscaled content; a larger one
/// undershoots on natural spectra, which fall off smoothly. One decade matches the source
/// size best on photo upscales (median cutoff about 1.1x the true size).
const DETAIL_MARGIN_LOG10: f64 = 1.0;

/// Power profile smoothed with a centred box window (clamped at the ends), in log10.
/// Averaging before the log keeps empty coefficients from dragging the profile to -inf.
fn smoothed_log_profile(power: &[f64]) -> Vec<f64> {
    let window = (power.len() / SMOOTHING_DIVISOR).max(MIN_SMOOTHING_WINDOW);
    let half = window / 2;
    let prefix: Vec<f64> = std::iter::once(0.0)
        .chain(power.iter().scan(0.0, |sum, &p| {
            *sum += p;
            Some(*sum)
        }))
        .collect();
    (0..power.len())
        .map(|k| {
            let (start, end) = (k.saturating_sub(half), (k + half + 1).min(power.len()));
            ((prefix[end] - prefix[start]) / (end - start) as f64).log10()
        })
        .collect()
}

/// Smoothed log power profile together with the index where real detail ends.
pub(crate) struct DetailProfile {
    /// `log10` of the smoothed power per index; `-inf` where a whole window is empty. Empty when
    /// the spectrum has no power at all.
    pub log10_power: Vec<f32>,
    pub effective_detail: usize,
}

impl DetailProfile {
    pub(crate) fn empty() -> Self {
        Self {
            log10_power: Vec::new(),
            effective_detail: 0,
        }
    }
}

/// Profile of `power`, and the highest index at which it is still meaningfully above the
/// high-frequency floor.
///
/// The floor is the median of the top band. When the bottom band never rises meaningfully
/// above it (white noise) there is no floor to measure against and detail runs to the end.
/// The cutoff is 0 for an empty or all-zero profile.
pub(crate) fn detail_profile(power: &[f64]) -> DetailProfile {
    if power.iter().all(|&p| p <= 0.0) {
        return DetailProfile::empty();
    }
    let profile = smoothed_log_profile(power);
    let band_len = ((profile.len() as f64 * FLOOR_BAND_FRACTION) as usize).max(1);
    let floor = median(&profile[profile.len() - band_len..]);
    let low_band_level = median(&profile[..band_len]);
    let effective_detail = if low_band_level - floor < DETAIL_MARGIN_LOG10 {
        profile.len()
    } else {
        profile
            .iter()
            .rposition(|&level| level > floor + DETAIL_MARGIN_LOG10)
            .map_or(0, |k| k + 1)
    };
    DetailProfile {
        log10_power: profile.iter().map(|&level| level as f32).collect(),
        effective_detail,
    }
}

/// Ratio of second-difference energy to first-difference energy along an axis, from its power
/// profile: `Σ P(k) g(k)² / Σ P(k) g(k)` with `g(k) = 4 sin²(ω_k / 2)` the first difference's
/// power response at DCT frequency `ω_k = π (k + ½) / L`.
///
/// It is the spectral centre of gravity of the edge energy, from 0 (smooth) to 4 (all at
/// Nyquist). A lone one-pixel step scores 2. A smooth resampling kernel spreads every edge over
/// several samples, so an image upscaled by 1.5x or more stays below about 1.9, while
/// rendered text and UI edges score 2.1 and up.
pub(crate) fn edge_sharpness(power: &[f64]) -> f64 {
    let length = power.len() as f64;
    let (first, second) = power
        .iter()
        .enumerate()
        .fold((0.0, 0.0), |(first, second), (k, &p)| {
            let half_angle = std::f64::consts::PI * (k as f64 + 0.5) / (2.0 * length);
            let response = 4.0 * half_angle.sin().powi(2);
            (first + p * response, second + p * response * response)
        });
    if first > 0.0 { second / first } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Plane;
    use crate::dct::dct2_2d;
    use crate::resample::{Kernel, resize};
    use crate::synth::{add_gaussian_noise, flat_runs, quantize};

    fn effective_detail(power: &[f64]) -> usize {
        detail_profile(power).effective_detail
    }

    const SIZE: (usize, usize) = (960, 540);
    const MID_GREY: f32 = 0.5;
    const NOISE_SIGMA: f32 = 0.1;
    const EIGHT_BIT_LEVELS: u32 = 256;
    const MAX_RUN: usize = 12;

    fn noise_plane(width: usize, height: usize, seed: u64) -> Plane {
        let mut plane = Plane::new(width, height, vec![MID_GREY; width * height]).unwrap();
        add_gaussian_noise(&mut plane, NOISE_SIGMA, seed);
        plane
    }

    fn upscaled_noise(source_width: usize, kernel: Kernel) -> Plane {
        let source_height = source_width * SIZE.1 / SIZE.0;
        let mut plane = resize(
            &noise_plane(source_width, source_height, 2),
            SIZE.0,
            SIZE.1,
            kernel,
        );
        quantize(&mut plane, EIGHT_BIT_LEVELS);
        plane
    }

    fn horizontal_detail(plane: &Plane) -> usize {
        let spectrum = dct2_2d(plane);
        let mut power = vec![0.0f64; plane.width()];
        for line in spectrum.data().chunks(plane.width()) {
            for (sum, &coefficient) in power.iter_mut().zip(line) {
                *sum += f64::from(coefficient).powi(2);
            }
        }
        effective_detail(&power)
    }

    fn horizontal_power(plane: &Plane) -> Vec<f64> {
        let spectrum = dct2_2d(plane);
        let mut power = vec![0.0f64; plane.width()];
        for line in spectrum.data().chunks(plane.width()) {
            for (sum, &coefficient) in power.iter_mut().zip(line) {
                *sum += f64::from(coefficient).powi(2);
            }
        }
        power
    }

    #[test]
    fn one_pixel_steps_have_an_edge_sharpness_of_about_two() {
        const MIN_SHARP: f64 = 1.95;
        let sharpness = edge_sharpness(&horizontal_power(&flat_runs(SIZE.0, SIZE.1, MAX_RUN, 4)));
        assert!(sharpness >= MIN_SHARP, "{sharpness}");
    }

    #[test]
    fn a_smooth_upscale_softens_edges_below_the_sharp_ratio() {
        const MAX_SOFT: f64 = 1.9;
        const FACTOR: f64 = 1.5;
        let source = flat_runs(
            (SIZE.0 as f64 / FACTOR) as usize,
            (SIZE.1 as f64 / FACTOR) as usize,
            MAX_RUN,
            5,
        );
        let upscaled = resize(&source, SIZE.0, SIZE.1, Kernel::CATMULL_ROM);
        let sharpness = edge_sharpness(&horizontal_power(&upscaled));
        assert!(sharpness < MAX_SOFT, "{sharpness}");
    }

    #[test]
    fn an_empty_spectrum_has_no_edge_sharpness() {
        assert_eq!(edge_sharpness(&[0.0; 16]), 0.0);
    }

    #[test]
    fn white_noise_has_detail_up_to_the_end() {
        let detail = horizontal_detail(&noise_plane(SIZE.0, SIZE.1, 1));
        assert!(detail as f64 >= 0.95 * SIZE.0 as f64, "{detail}");
    }

    /// Kernel roll-off and the attenuated spectrum copies above the source size keep the
    /// cutoff somewhat above it, but it stays on the source's side of the full length and
    /// moves with the source size.
    #[test]
    fn upscaled_noise_reports_a_cutoff_that_follows_the_source_size() {
        const SOURCE_WIDTHS: [usize; 3] = [480, 320, 240];
        const MAX_OVERSHOOT: f64 = 1.8;
        let cutoffs: Vec<usize> = SOURCE_WIDTHS
            .iter()
            .map(|&width| horizontal_detail(&upscaled_noise(width, Kernel::CATMULL_ROM)))
            .collect();
        for (&source, &cutoff) in SOURCE_WIDTHS.iter().zip(&cutoffs) {
            assert!(
                (source..=(MAX_OVERSHOOT * source as f64) as usize).contains(&cutoff),
                "source {source}: cutoff {cutoff}"
            );
        }
        assert!(
            cutoffs.windows(2).all(|pair| pair[0] > pair[1]),
            "{cutoffs:?}"
        );
    }

    #[test]
    fn heavily_blurred_noise_has_far_less_detail_than_sharp_noise() {
        const BLUR_FACTOR: usize = 16;
        let blurred = horizontal_detail(&upscaled_noise(SIZE.0 / BLUR_FACTOR, Kernel::LANCZOS3));
        let sharp = horizontal_detail(&noise_plane(SIZE.0, SIZE.1, 3));
        assert!(blurred * 2 < sharp, "{blurred} vs {sharp}");
    }

    #[test]
    fn profile_covers_every_index_and_matches_the_cutoff() {
        let plane = noise_plane(SIZE.0, SIZE.1, 4);
        let spectrum = dct2_2d(&plane);
        let mut power = vec![0.0f64; plane.width()];
        for line in spectrum.data().chunks(plane.width()) {
            for (sum, &coefficient) in power.iter_mut().zip(line) {
                *sum += f64::from(coefficient).powi(2);
            }
        }
        let profile = detail_profile(&power);
        assert_eq!(profile.log10_power.len(), SIZE.0);
        assert!(profile.log10_power.iter().all(|level| level.is_finite()));
        assert_eq!(profile.effective_detail, effective_detail(&power));
    }

    #[test]
    fn silent_or_empty_profile_has_no_detail() {
        assert_eq!(effective_detail(&[]), 0);
        assert_eq!(effective_detail(&[0.0; 64]), 0);
    }
}
