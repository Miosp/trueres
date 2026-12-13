//! Criterion benchmarks for still-image decoding into luma planes. Files are encoded in
//! memory during setup, so only `load_image_bytes` is timed.

use std::hint::black_box;
use std::io::Cursor;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use image::{ImageBuffer, ImageFormat, Luma, Pixel, Rgb};
use trures_core::synth::natural_field;
use trures_media::load_image_bytes;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const NATURAL_BETA: f32 = 2.0;
const FIELD_SEED: u64 = 5;
/// Offsets give the RGB channels distinct values so BT.601 weighting does real work.
const GREEN_OFFSET: f32 = 0.05;
const BLUE_OFFSET: f32 = -0.05;
const U8_MAX: f32 = 255.0;
const U16_MAX: f32 = 65535.0;

const SAMPLE_SIZE: usize = 50;
const MEASUREMENT_TIME: Duration = Duration::from_secs(5);

fn to_code(value: f32, max_code: f32) -> f32 {
    (value.clamp(0.0, 1.0) * max_code).round()
}

fn encode<P>(image: &ImageBuffer<P, Vec<P::Subpixel>>, format: ImageFormat) -> Vec<u8>
where
    P: Pixel + image::PixelWithColorType,
    [P::Subpixel]: image::EncodableLayout,
{
    let mut bytes = Vec::new();
    image
        .write_to(&mut Cursor::new(&mut bytes), format)
        .expect("in-memory encode");
    bytes
}

struct Fixture {
    name: &'static str,
    bytes: Vec<u8>,
}

fn fixtures() -> Vec<Fixture> {
    let field = natural_field(WIDTH as usize, HEIGHT as usize, NATURAL_BETA, FIELD_SEED);
    let gray8 = ImageBuffer::<Luma<u8>, _>::from_fn(WIDTH, HEIGHT, |x, y| {
        Luma([to_code(field.get(x as usize, y as usize), U8_MAX) as u8])
    });
    let rgb8 = ImageBuffer::<Rgb<u8>, _>::from_fn(WIDTH, HEIGHT, |x, y| {
        let v = field.get(x as usize, y as usize);
        Rgb([
            to_code(v, U8_MAX) as u8,
            to_code(v + GREEN_OFFSET, U8_MAX) as u8,
            to_code(v + BLUE_OFFSET, U8_MAX) as u8,
        ])
    });
    let gray16 = ImageBuffer::<Luma<u16>, _>::from_fn(WIDTH, HEIGHT, |x, y| {
        Luma([to_code(field.get(x as usize, y as usize), U16_MAX) as u16])
    });
    vec![
        Fixture {
            name: "jpeg_gray8",
            bytes: encode(&gray8, ImageFormat::Jpeg),
        },
        Fixture {
            name: "jpeg_rgb8",
            bytes: encode(&rgb8, ImageFormat::Jpeg),
        },
        Fixture {
            name: "png_rgb8_bt601",
            bytes: encode(&rgb8, ImageFormat::Png),
        },
        Fixture {
            name: "png_gray16",
            bytes: encode(&gray16, ImageFormat::Png),
        },
    ]
}

fn decode_bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("decode_1920x1080");
    group
        .sample_size(SAMPLE_SIZE)
        .measurement_time(MEASUREMENT_TIME)
        .throughput(Throughput::Elements(u64::from(WIDTH) * u64::from(HEIGHT)));
    for fixture in fixtures() {
        group.bench_function(BenchmarkId::from_parameter(fixture.name), |b| {
            b.iter(|| load_image_bytes(black_box(&fixture.bytes)).expect("valid fixture"))
        });
    }
    group.finish();
}

criterion_group!(benches, decode_bench);
criterion_main!(benches);
