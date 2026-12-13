//! Quantization consistency on real encoder output whose sides are not multiples of 8.

use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageEncoder};
use trures_core::detect::Axis;
use trures_core::quant_consistency::{ConsistencyParams, QuantConsistency, to_code_domain};
use trures_core::resample::{Kernel, resize};
use trures_core::synth::natural_field;
use trures_media::jpeg_tables::luma_quantization_table;

const WIDTH: usize = 131;
const HEIGHT: usize = 483;
const SOURCE_HEIGHT: usize = 300;
const NATURAL_BETA: f32 = 1.0;
const SEED: u64 = 23;
const QUALITY: u8 = 90;
const CODE_MAX: f32 = 255.0;

fn encoded_upscale() -> Vec<u8> {
    let source = natural_field(WIDTH, SOURCE_HEIGHT, NATURAL_BETA, SEED);
    let upscaled = resize(&source, WIDTH, HEIGHT, Kernel::MITCHELL);
    let codes: Vec<u8> = upscaled
        .data()
        .iter()
        .map(|&v| (v * CODE_MAX).round() as u8)
        .collect();
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, QUALITY)
        .write_image(&codes, WIDTH as u32, HEIGHT as u32, ExtendedColorType::L8)
        .unwrap();
    jpeg
}

#[test]
fn true_size_is_consistent_on_a_plane_with_partial_blocks() {
    let jpeg = encoded_upscale();
    let frame = trures_media::load_image_bytes(&jpeg).unwrap();
    let table = luma_quantization_table(&jpeg).unwrap();
    let tester = QuantConsistency::new(
        &to_code_domain(&frame.luma),
        &table,
        Axis::Vertical,
        ConsistencyParams::default(),
    )
    .unwrap();
    let at_truth = tester.assess(SOURCE_HEIGHT).unwrap();
    assert!(at_truth.consistent, "{at_truth:?}");
    let wrong = tester.assess(SOURCE_HEIGHT + 2).unwrap();
    assert!(!wrong.consistent, "{wrong:?}");
}
