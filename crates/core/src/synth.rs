//! Synthetic test signals (feature `synth`).

use crate::dct::dct3_2d;
use crate::plane::Plane;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Normal};

const FIELD_MIN: f32 = 0.1;
const FIELD_MAX: f32 = 0.9;

/// Generates a "natural image"-like field with a 1/f^(beta/2) amplitude spectrum
/// (power ~ 1/f^beta; beta = 2 approximates natural photos), random phase, deterministic
/// for a given `seed`, rescaled to the range [0.1, 0.9].
pub fn natural_field(width: usize, height: usize, beta: f32, seed: u64) -> Plane {
    let mut rng = StdRng::seed_from_u64(seed);
    let unit_normal = Normal::new(0.0f32, 1.0).expect("valid standard deviation");
    let amplitude_exponent = beta / 2.0;

    let mut coefficients = Vec::with_capacity(width * height);
    for v in 0..height {
        for u in 0..width {
            let radius = ((u * u + v * v) as f32).sqrt().max(1.0);
            let is_dc = u == 0 && v == 0;
            let amplitude = if is_dc {
                0.0
            } else {
                radius.powf(-amplitude_exponent)
            };
            coefficients.push(unit_normal.sample(&mut rng) * amplitude);
        }
    }

    let spectrum = Plane::new(width, height, coefficients).expect("finite coefficients");
    let mut field = dct3_2d(&spectrum);
    rescale(&mut field, FIELD_MIN, FIELD_MAX);
    field
}

fn rescale(plane: &mut Plane, low: f32, high: f32) {
    let stats = plane.stats();
    let span = stats.max - stats.min;
    for v in plane.data_mut() {
        *v = if span > 0.0 {
            low + (*v - stats.min) / span * (high - low)
        } else {
            (low + high) / 2.0
        };
    }
}

/// Adds zero-mean Gaussian noise with standard deviation `sigma` (in plane units).
pub fn add_gaussian_noise(plane: &mut Plane, sigma: f32, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let noise = Normal::new(0.0f32, sigma).expect("sigma must be finite and non-negative");
    for v in plane.data_mut() {
        *v += noise.sample(&mut rng);
    }
}

/// Rounds to `levels - 1` steps in [0, 1] (e.g. 256 for 8-bit), clamping first.
///
/// # Panics
/// If `levels < 2`, which would leave no steps to round to.
pub fn quantize(plane: &mut Plane, levels: u32) {
    assert!(
        levels >= 2,
        "quantize needs at least 2 levels, got {levels}"
    );
    let steps = (levels - 1) as f32;
    for v in plane.data_mut() {
        *v = (v.clamp(0.0, 1.0) * steps).round() / steps;
    }
}

/// Rows of flat runs, each of 1 to `max_run` samples at a random level in [0, 1]: a stand-in for
/// rendered graphics, whose every edge is a one-sample step.
///
/// # Panics
/// If `max_run` is 0.
pub fn flat_runs(width: usize, height: usize, max_run: usize, seed: u64) -> Plane {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut data = Vec::with_capacity(width * height);
    for _ in 0..height {
        let row_start = data.len();
        while data.len() - row_start < width {
            let level: f32 = rng.random();
            let run = rng
                .random_range(1..=max_run)
                .min(width - (data.len() - row_start));
            data.extend(std::iter::repeat_n(level, run));
        }
    }
    Plane::new(width, height, data).expect("rows are filled to the full width")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_is_deterministic_and_in_range() {
        let a = natural_field(32, 24, 2.0, 7);
        let b = natural_field(32, 24, 2.0, 7);
        let c = natural_field(32, 24, 2.0, 8);
        assert_eq!(a, b);
        assert_ne!(a, c);
        let stats = a.stats();
        assert!((stats.min - FIELD_MIN).abs() < 1e-6);
        assert!((stats.max - FIELD_MAX).abs() < 1e-6);
    }

    #[test]
    fn noise_has_requested_deviation() {
        let mut plane = Plane::new(100, 100, vec![0.5; 10_000]).unwrap();
        add_gaussian_noise(&mut plane, 0.05, 1);
        let stats = plane.stats();
        assert!((stats.std_dev - 0.05).abs() < 0.005);
        assert!((stats.mean - 0.5).abs() < 0.005);
    }

    #[test]
    #[should_panic(expected = "at least 2 levels")]
    fn quantize_rejects_single_level() {
        quantize(&mut Plane::new(1, 1, vec![0.5]).unwrap(), 1);
    }

    #[test]
    fn quantize_snaps_to_levels_and_clamps() {
        let mut plane = Plane::new(4, 1, vec![-0.2, 0.5, 0.501, 1.4]).unwrap();
        quantize(&mut plane, 256);
        let expected = [0.0, 128.0 / 255.0, 128.0 / 255.0, 1.0];
        for (a, b) in plane.data().iter().zip(expected) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
