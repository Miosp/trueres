//! Criterion benchmarks for the analysis core. Inputs are built outside the timed closures.
//!
//! Run everything: `cargo bench -p trures-core`; one group: `cargo bench -p trures-core -- dct2_2d`.
//!
//! Baselines: `cargo bench -p trures-core -- --save-baseline before`, change the code, then
//! `cargo bench -p trures-core -- --baseline before` to see the difference. Reports are written
//! under `$CARGO_TARGET_DIR/criterion`. For repeatable numbers, close heavy applications, use
//! the performance CPU governor and avoid concurrent builds.

use std::hint::black_box;
use std::time::Duration;

use criterion::measurement::WallTime;
use criterion::{
    BatchSize, BenchmarkGroup, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main,
};
use trures_core::dct::dct2_2d;
use trures_core::descale::{DEFAULT_KERNELS, SearchParams, verify};
use trures_core::detect::{Axis, Detector};
use trures_core::quant_consistency::{
    ConsistencyParams, QuantConsistency, QuantTable, harmonic_candidates, to_code_domain,
};
use trures_core::resample::{Kernel, resize};
use trures_core::synth::natural_field;
use trures_core::{DetectorParams, MirrorStatistic, Plane};

type Size = (usize, usize);

const SIZE_540P: Size = (960, 540);
const SIZE_1080P: Size = (1920, 1080);
const SIZE_4K: Size = (3840, 2160);
const SIZE_720P: Size = (1280, 720);
const ALL_SIZES: [Size; 3] = [SIZE_540P, SIZE_1080P, SIZE_4K];
const ANALYSIS_SIZES: [Size; 2] = [SIZE_1080P, SIZE_4K];

const STATISTICS: [(&str, MirrorStatistic); 2] = [
    ("classic", MirrorStatistic::Classic),
    ("weighted", MirrorStatistic::Weighted),
];

const NATURAL_BETA: f32 = 2.0;
const FIELD_SEED: u64 = 5;

const DEFAULT_SAMPLE_SIZE: usize = 50;
const DEFAULT_MEASUREMENT_TIME: Duration = Duration::from_secs(5);
const HEAVY_SAMPLE_SIZE: usize = 10;
const HEAVY_MEASUREMENT_TIME: Duration = Duration::from_secs(8);
const HEAVY_PIXEL_COUNT: usize = SIZE_4K.0 * SIZE_4K.1;

fn field((width, height): Size) -> Plane {
    natural_field(width, height, NATURAL_BETA, FIELD_SEED)
}

fn pixel_count((width, height): Size) -> u64 {
    (width * height) as u64
}

fn size_label((width, height): Size) -> String {
    format!("{width}x{height}")
}

/// Heavy sizes get fewer samples and a longer window so they still finish in reasonable time.
fn configure_for_size(group: &mut BenchmarkGroup<'_, WallTime>, size: Size, pixels: u64) {
    let heavy = size.0 * size.1 >= HEAVY_PIXEL_COUNT;
    group
        .sample_size(if heavy {
            HEAVY_SAMPLE_SIZE
        } else {
            DEFAULT_SAMPLE_SIZE
        })
        .measurement_time(if heavy {
            HEAVY_MEASUREMENT_TIME
        } else {
            DEFAULT_MEASUREMENT_TIME
        })
        .throughput(Throughput::Elements(pixels));
}

fn bench_per_size(
    c: &mut Criterion,
    group_name: &str,
    sizes: &[Size],
    mut bench: impl FnMut(&mut BenchmarkGroup<'_, WallTime>, Size, &Plane),
) {
    let mut group = c.benchmark_group(group_name);
    for &size in sizes {
        let input = field(size);
        configure_for_size(&mut group, size, pixel_count(size));
        bench(&mut group, size, &input);
    }
    group.finish();
}

fn dct2_2d_bench(c: &mut Criterion) {
    bench_per_size(c, "dct2_2d", &ALL_SIZES, |group, size, input| {
        group.bench_function(BenchmarkId::from_parameter(size_label(size)), |b| {
            b.iter(|| dct2_2d(black_box(input)))
        });
    });
}

fn plane_transpose_bench(c: &mut Criterion) {
    bench_per_size(c, "plane_transpose", &ALL_SIZES, |group, size, input| {
        group.bench_function(BenchmarkId::from_parameter(size_label(size)), |b| {
            b.iter(|| black_box(input).transposed())
        });
    });
}

/// The detector is allocated in the untimed setup so only `add_frame` itself is measured.
fn detector_add_frame_bench(c: &mut Criterion) {
    bench_per_size(c, "detector_add_frame", &ALL_SIZES, |group, size, input| {
        for (label, statistic) in STATISTICS {
            let params = DetectorParams::for_statistic(statistic);
            group.bench_function(BenchmarkId::new(label, size_label(size)), |b| {
                b.iter_batched(
                    || Detector::new(size.0, size.1, params.clone()),
                    |mut detector| {
                        detector
                            .add_frame(black_box(input))
                            .expect("dimensions match by construction");
                        detector
                    },
                    BatchSize::LargeInput,
                )
            });
        }
    });
}

fn detector_analysis_bench(c: &mut Criterion) {
    bench_per_size(
        c,
        "detector_analysis",
        &ANALYSIS_SIZES,
        |group, size, input| {
            for (label, statistic) in STATISTICS {
                let mut detector =
                    Detector::new(size.0, size.1, DetectorParams::for_statistic(statistic));
                detector
                    .add_frame(input)
                    .expect("dimensions match by construction");
                group.bench_function(BenchmarkId::new(label, size_label(size)), |b| {
                    b.iter(|| black_box(&detector).analysis())
                });
            }
        },
    );
}

fn resize_bench(c: &mut Criterion) {
    let source = field(SIZE_720P);
    let mut group = c.benchmark_group("resize");
    configure_for_size(&mut group, SIZE_1080P, pixel_count(SIZE_1080P));
    for kernel in [Kernel::CATMULL_ROM, Kernel::LANCZOS3] {
        group.bench_function(BenchmarkId::from_parameter(kernel.to_string()), |b| {
            b.iter(|| resize(black_box(&source), SIZE_1080P.0, SIZE_1080P.1, kernel))
        });
    }
    group.finish();
}

/// Verifies the true source size of a 720p to 1080p Catmull-Rom upscale with the default
/// kernel set, with and without the fractional refinement.
fn descale_verify_bench(c: &mut Criterion) {
    let upscaled = resize(
        &field(SIZE_720P),
        SIZE_1080P.0,
        SIZE_1080P.1,
        Kernel::CATMULL_ROM,
    );
    let mut group = c.benchmark_group("descale_verify");
    configure_for_size(&mut group, SIZE_1080P, pixel_count(SIZE_1080P));
    for (label, refine_fractional) in [("integer_sizes", false), ("with_refinement", true)] {
        let search = SearchParams {
            refine_fractional,
            ..SearchParams::default()
        };
        group.bench_function(BenchmarkId::from_parameter(label), |b| {
            b.iter(|| verify(black_box(&upscaled), SIZE_720P, &DEFAULT_KERNELS, &search))
        });
    }
    group.finish();
}

/// Every comb harmonic of both axes of a 1080p plane, including building the line groups.
fn quant_consistency_bench(c: &mut Criterion) {
    const FLAT_STEP: u16 = 16;
    let codes = to_code_domain(&field(SIZE_1080P));
    let table: QuantTable = [FLAT_STEP; 64];
    let mut group = c.benchmark_group("quant_consistency");
    configure_for_size(&mut group, SIZE_1080P, pixel_count(SIZE_1080P));
    group.bench_function(
        BenchmarkId::from_parameter("all_harmonics_both_axes"),
        |b| {
            b.iter(|| {
                [Axis::Horizontal, Axis::Vertical].map(|axis| {
                    let tester = QuantConsistency::new(
                        black_box(&codes),
                        &table,
                        axis,
                        ConsistencyParams::default(),
                    )
                    .expect("plane holds whole blocks");
                    let length = match axis {
                        Axis::Horizontal => SIZE_1080P.0,
                        Axis::Vertical => SIZE_1080P.1,
                    };
                    tester.assess_all(&harmonic_candidates(length))
                })
            })
        },
    );
    group.finish();
}

fn plane_stats_bench(c: &mut Criterion) {
    bench_per_size(c, "plane_stats", &ALL_SIZES, |group, size, input| {
        group.bench_function(BenchmarkId::from_parameter(size_label(size)), |b| {
            b.iter(|| black_box(input).stats())
        });
    });
}

criterion_group!(
    benches,
    dct2_2d_bench,
    plane_transpose_bench,
    detector_add_frame_bench,
    detector_analysis_bench,
    resize_bench,
    descale_verify_bench,
    quant_consistency_bench,
    plane_stats_bench
);
criterion_main!(benches);
