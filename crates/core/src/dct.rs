//! Separable 2D DCT-II.
//!
//! Output layout: coefficient for horizontal frequency `u` and vertical frequency `v`
//! is stored at `(x = u, y = v)` of the returned plane (same dimensions as input).
//! Scaling: unnormalized rustdct DCT-II per pass. Absolute scale does not matter for
//! the detector, which only uses correlation ratios.

use crate::plane::Plane;
use rayon::prelude::*;
use rustdct::DctPlanner;

/// Computes the 2D DCT-II of `plane` (row pass, then column pass), parallelized with rayon.
pub fn dct2_2d(plane: &Plane) -> Plane {
    transform_2d(plane, |planner, len| {
        let plan = planner.plan_dct2(len);
        let scratch_len = plan.get_scratch_len();
        (scratch_len, move |line: &mut [f32], scratch: &mut [f32]| {
            plan.process_dct2_with_scratch(line, scratch)
        })
    })
}

/// Computes the unnormalized 2D DCT-III (the inverse of [`dct2_2d`] up to a scale factor).
#[cfg(any(test, feature = "synth"))]
pub(crate) fn dct3_2d(plane: &Plane) -> Plane {
    transform_2d(plane, |planner, len| {
        let plan = planner.plan_dct3(len);
        let scratch_len = plan.get_scratch_len();
        (scratch_len, move |line: &mut [f32], scratch: &mut [f32]| {
            plan.process_dct3_with_scratch(line, scratch)
        })
    })
}

fn transform_2d<F>(
    plane: &Plane,
    make_pass: impl Fn(&mut DctPlanner<f32>, usize) -> (usize, F),
) -> Plane
where
    F: Fn(&mut [f32], &mut [f32]) + Sync,
{
    let mut planner = DctPlanner::<f32>::new();
    let mut rows = plane.data().to_vec();
    let (scratch_len, pass) = make_pass(&mut planner, plane.width());
    transform_lines(&mut rows, plane.width(), scratch_len, &pass);
    let row_transformed = Plane::from_validated_parts(plane.width(), plane.height(), rows);

    let mut columns = row_transformed.transposed().into_data();
    let (scratch_len, pass) = make_pass(&mut planner, plane.height());
    transform_lines(&mut columns, plane.height(), scratch_len, &pass);
    Plane::from_validated_parts(plane.height(), plane.width(), columns).transposed()
}

fn transform_lines(
    data: &mut [f32],
    line_len: usize,
    scratch_len: usize,
    pass: &(impl Fn(&mut [f32], &mut [f32]) + Sync),
) {
    data.par_chunks_mut(line_len).for_each_init(
        || vec![0.0f32; scratch_len],
        |scratch, line| pass(line, scratch),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const RELATIVE_TOLERANCE: f64 = 1e-4;

    fn pseudo_random_plane(width: usize, height: usize) -> Plane {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let data = (0..width * height)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 24) as f32
            })
            .collect();
        Plane::new(width, height, data).unwrap()
    }

    fn naive_dct2_2d(plane: &Plane) -> Vec<f64> {
        let (w, h) = (plane.width(), plane.height());
        let mut out = vec![0.0; w * h];
        for v in 0..h {
            for u in 0..w {
                let mut sum = 0.0;
                for y in 0..h {
                    for x in 0..w {
                        sum += plane.get(x, y) as f64
                            * (PI * u as f64 * (x as f64 + 0.5) / w as f64).cos()
                            * (PI * v as f64 * (y as f64 + 0.5) / h as f64).cos();
                    }
                }
                out[v * w + u] = sum;
            }
        }
        out
    }

    #[test]
    fn matches_naive_dct2() {
        let plane = pseudo_random_plane(7, 5);
        let fast = dct2_2d(&plane);
        let naive = naive_dct2_2d(&plane);
        let scale = naive.iter().map(|v| v.abs()).fold(0.0, f64::max);
        for (a, b) in fast.data().iter().zip(&naive) {
            assert!(
                (*a as f64 - b).abs() / scale < RELATIVE_TOLERANCE,
                "{a} vs {b}"
            );
        }
    }

    #[test]
    fn horizontal_cosine_peaks_at_its_frequency() {
        let (width, height, freq) = (64, 8, 9);
        let data = (0..width * height)
            .map(|i| {
                let x = (i % width) as f64;
                (PI * freq as f64 * (x + 0.5) / width as f64).cos() as f32
            })
            .collect();
        let spectrum = dct2_2d(&Plane::new(width, height, data).unwrap());
        let peak = (0..width)
            .max_by(|&a, &b| {
                spectrum
                    .get(a, 0)
                    .abs()
                    .total_cmp(&spectrum.get(b, 0).abs())
            })
            .unwrap();
        assert_eq!(peak, freq);
    }

    #[test]
    fn dct3_inverts_dct2_up_to_scale() {
        let plane = pseudo_random_plane(9, 6);
        let restored = dct3_2d(&dct2_2d(&plane));
        let scale = restored.data()[0] / plane.data()[0];
        for (a, b) in restored.data().iter().zip(plane.data()) {
            assert!((a / scale - b).abs() < 1e-4);
        }
    }
}
