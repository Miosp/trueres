//! Descale must invert the upscale of every selectable kernel on a noiseless source.

use trures_core::Plane;
use trures_core::descale::descale;
use trures_core::resample::{Kernel, resize};

const SOURCE: (usize, usize) = (24, 18);
const UPSCALED: (usize, usize) = (48, 36);
/// Gauss and the smoothest splines make the normal equations ill-conditioned, so the ridge
/// term leaves a little residual; a wrong kernel misses by far more than this.
const MAX_MEAN_ERROR: f32 = 0.02;

fn textured_source() -> Plane {
    let data = (0..SOURCE.0 * SOURCE.1)
        .map(|i| {
            let (x, y) = ((i % SOURCE.0) as f32, (i / SOURCE.0) as f32);
            0.5 + 0.3 * (x * 0.9).sin() * (y * 0.7).cos() + 0.1 * ((x + 2.0 * y) % 5.0) / 5.0
        })
        .collect();
    Plane::new(SOURCE.0, SOURCE.1, data).unwrap()
}

fn mean_abs_error(a: &Plane, b: &Plane) -> f32 {
    let total: f32 = a
        .data()
        .iter()
        .zip(b.data())
        .map(|(x, y)| (x - y).abs())
        .sum();
    total / a.data().len() as f32
}

#[test]
fn descale_recovers_the_source_for_every_catalogue_kernel() {
    let source = textured_source();
    for kernel in Kernel::catalogue() {
        let upscaled = resize(&source, UPSCALED.0, UPSCALED.1, kernel);
        let recovered = descale(&upscaled, SOURCE.0 as f64, SOURCE.1 as f64, kernel);
        let error = mean_abs_error(&source, &recovered);
        assert!(error < MAX_MEAN_ERROR, "{}: {error}", kernel);
    }
}
