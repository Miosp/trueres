//! Separable resampling with classic kernels.
//!
//! Convention (matches zimg / VapourSynth `resize` / PIL with pixel-center alignment):
//! output sample `j` maps to source position `(j + 0.5) * src_len / dst_len - 0.5`.
//! When downscaling, the kernel is widened by `src_len / dst_len` (anti-aliasing).
//! Edges are handled by clamping source indices. Weights for each output sample are
//! normalized to sum to 1.
//!
//! Used to synthesize test data and as the forward model for descaling (inverse resampling).

use crate::plane::Plane;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Gaussian sharpness `p` of AviSynth's `GaussResize` (its default of 30, scaled by 0.1 inside
/// the kernel): the weight is `2^(-p/10 * x^2)`.
const GAUSS_SHARPNESS: f32 = 30.0;
/// The Gaussian is truncated here, where its weight (about `2^-27`) is far below `f32` noise.
const GAUSS_RADIUS: f32 = 3.0;
const BLACKMAN_TAPS: u32 = 3;
const SINC_TAPS: u32 = 3;

/// Resampling kernels in the selection offered by common video tools. Piecewise polynomial
/// definitions follow zimg (`resize/filter.cpp`); `Blackman`, `Sinc` and `Gauss` follow
/// AviSynth's resize filters (`resample_functions.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kernel {
    /// Box filter (nearest at upscale, area average at downscale).
    Area,
    /// Nearest neighbour (zimg and AviSynth `PointResize`): one tap per output sample at every
    /// scale, never averaging; a centre exactly between two samples takes the later one.
    Point,
    Bilinear,
    /// Mitchell-Netravali cubic with parameters (b, c).
    Bicubic {
        b: f32,
        c: f32,
    },
    /// Interpolating cubic splines of support 2, 3 and 4 (Panorama tools via AviSynth).
    Spline16,
    Spline36,
    Spline64,
    Lanczos {
        taps: u32,
    },
    /// Sinc windowed by a three-term Blackman window (AviSynth `BlackmanResize`, 3 taps).
    Blackman,
    /// Plain truncated sinc (AviSynth `SincResize`, 3 taps).
    Sinc,
    /// Gaussian of AviSynth's default sharpness.
    Gauss,
}

/// Every kernel offered to callers that let the user pick one, in display order.
const CATALOGUE: [Kernel; 18] = [
    Kernel::Point,
    Kernel::Area,
    Kernel::Bilinear,
    Kernel::MITCHELL,
    Kernel::CATMULL_ROM,
    Kernel::B_SPLINE,
    Kernel::HERMITE,
    Kernel::SHARP,
    Kernel::ROBIDOUX,
    Kernel::Spline16,
    Kernel::Spline36,
    Kernel::Spline64,
    Kernel::Lanczos { taps: 2 },
    Kernel::LANCZOS3,
    Kernel::Lanczos { taps: 4 },
    Kernel::Blackman,
    Kernel::Sinc,
    Kernel::Gauss,
];

impl Kernel {
    pub const CATMULL_ROM: Self = Self::Bicubic { b: 0.0, c: 0.5 };
    pub const MITCHELL: Self = Self::Bicubic {
        b: 1.0 / 3.0,
        c: 1.0 / 3.0,
    };
    pub const B_SPLINE: Self = Self::Bicubic { b: 1.0, c: 0.0 };
    pub const HERMITE: Self = Self::Bicubic { b: 0.0, c: 0.0 };
    pub const SHARP: Self = Self::Bicubic { b: 0.0, c: 1.0 };
    /// Nicolas Robidoux's `b = 12 / (19 + 9 sqrt 2)`, `c = 113 / (58 + 216 sqrt 2)`.
    pub const ROBIDOUX: Self = Self::Bicubic {
        b: 0.378_215_75,
        c: 0.310_892_1,
    };
    pub const LANCZOS3: Self = Self::Lanczos { taps: 3 };

    /// Every selectable kernel, in display order.
    pub fn catalogue() -> impl Iterator<Item = Self> {
        CATALOGUE.into_iter()
    }

    /// Whether the filter stretches by the scale factor when downscaling. Point sampling does
    /// not: it keeps one tap and aliases by design.
    fn widens_on_downscale(&self) -> bool {
        *self != Self::Point
    }

    /// Support radius in source samples at scale 1.
    pub(crate) fn radius(&self) -> f32 {
        match self {
            Self::Area | Self::Point => 0.5,
            Self::Bilinear => 1.0,
            Self::Bicubic { .. } | Self::Spline16 => 2.0,
            Self::Spline36 => 3.0,
            Self::Spline64 => 4.0,
            Self::Lanczos { taps } => *taps as f32,
            Self::Blackman => BLACKMAN_TAPS as f32,
            Self::Sinc => SINC_TAPS as f32,
            Self::Gauss => GAUSS_RADIUS,
        }
    }

    /// Kernel weight at distance `x` (in source samples at scale 1).
    pub fn weight(&self, x: f32) -> f32 {
        let x = x.abs();
        match *self {
            Self::Area | Self::Point => {
                if x < 0.5 {
                    1.0
                } else if x == 0.5 {
                    0.5
                } else {
                    0.0
                }
            }
            Self::Bilinear => (1.0 - x).max(0.0),
            Self::Bicubic { b, c } => mitchell_netravali(x, b, c),
            Self::Spline16 => spline16(x),
            Self::Spline36 => spline36(x),
            Self::Spline64 => spline64(x),
            Self::Lanczos { taps } => {
                let a = taps as f32;
                if x < a { sinc(x) * sinc(x / a) } else { 0.0 }
            }
            Self::Blackman => {
                let a = BLACKMAN_TAPS as f32;
                if x < a {
                    let phase = std::f32::consts::PI * x / a;
                    sinc(x) * (0.42 + 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos())
                } else {
                    0.0
                }
            }
            Self::Sinc => {
                if x < SINC_TAPS as f32 {
                    sinc(x)
                } else {
                    0.0
                }
            }
            Self::Gauss => {
                if x < GAUSS_RADIUS {
                    (-GAUSS_SHARPNESS * 0.1 * x * x).exp2()
                } else {
                    0.0
                }
            }
        }
    }
}

/// Short stable name used in dataset manifests and reports, e.g. "bicubic_b0_c0.5".
impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Area => f.write_str("area"),
            Self::Point => f.write_str("point"),
            Self::Bilinear => f.write_str("bilinear"),
            Self::Bicubic { b, c } => {
                write!(f, "bicubic_b{}_c{}", format_param(*b), format_param(*c))
            }
            Self::Spline16 => f.write_str("spline16"),
            Self::Spline36 => f.write_str("spline36"),
            Self::Spline64 => f.write_str("spline64"),
            Self::Lanczos { taps } => write!(f, "lanczos{taps}"),
            Self::Blackman => f.write_str("blackman3"),
            Self::Sinc => f.write_str("sinc3"),
            Self::Gauss => f.write_str("gauss"),
        }
    }
}

/// The name matches no catalogue kernel.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown kernel `{0}`")]
pub struct UnknownKernel(String);

impl FromStr for Kernel {
    type Err = UnknownKernel;

    /// Resolves a catalogue kernel from its [`Display`](fmt::Display) name.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::catalogue()
            .find(|kernel| kernel.to_string() == name)
            .ok_or_else(|| UnknownKernel(name.to_owned()))
    }
}

/// Resizes `plane` to `dst_width` x `dst_height` with `kernel` (horizontal pass, then vertical).
///
/// # Panics
/// If a destination dimension is zero or the kernel is `Lanczos { taps: 0 }`; both are
/// programmer errors, so they are asserted here rather than surfacing as NaN weights later.
pub fn resize(plane: &Plane, dst_width: usize, dst_height: usize, kernel: Kernel) -> Plane {
    assert_resizable(dst_width, dst_height, kernel);
    resize_with_taps(
        plane,
        axis_taps(plane.width(), dst_width, kernel),
        axis_taps(plane.height(), dst_height, kernel),
    )
}

/// [`resize`] with the "align corners" sampling of many tensor libraries: the first and last
/// output samples sit exactly on the first and last source samples, so output `j` maps to
/// `j * (src_len - 1) / (dst_len - 1)`. The sample grid then drifts against the source grid
/// instead of being symmetric, which moves the spectral mirror off a whole coefficient.
///
/// # Panics
/// As [`resize`], and if a destination dimension is 1 (the mapping is undefined).
pub fn resize_align_corners(
    plane: &Plane,
    dst_width: usize,
    dst_height: usize,
    kernel: Kernel,
) -> Plane {
    assert_resizable(dst_width, dst_height, kernel);
    assert!(
        dst_width > 1 && dst_height > 1,
        "align-corners needs at least two output samples per axis, got {dst_width}x{dst_height}"
    );
    resize_with_taps(
        plane,
        aligned_axis_taps(plane.width(), dst_width, kernel),
        aligned_axis_taps(plane.height(), dst_height, kernel),
    )
}

fn assert_resizable(dst_width: usize, dst_height: usize, kernel: Kernel) {
    assert!(
        dst_width > 0 && dst_height > 0,
        "destination size must be non-zero, got {dst_width}x{dst_height}"
    );
    assert!(
        kernel != Kernel::Lanczos { taps: 0 },
        "Lanczos kernel needs at least one tap"
    );
}

type AxisTaps = Vec<Vec<(usize, f32)>>;

/// Horizontal pass, then vertical, with precomputed taps for every output sample.
fn resize_with_taps(plane: &Plane, horizontal: AxisTaps, vertical: AxisTaps) -> Plane {
    let (dst_width, dst_height) = (horizontal.len(), vertical.len());
    let mut wide = vec![0.0f32; dst_width * plane.height()];
    wide.par_chunks_mut(dst_width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let src_row = plane.row(y);
            for (out, taps) in out_row.iter_mut().zip(&horizontal) {
                *out = taps.iter().map(|&(i, w)| src_row[i] * w).sum();
            }
        });

    let mut out = vec![0.0f32; dst_width * dst_height];
    out.par_chunks_mut(dst_width)
        .zip(&vertical)
        .for_each(|(out_row, taps)| {
            for &(i, w) in taps {
                let src_row = &wide[i * dst_width..(i + 1) * dst_width];
                for (out, src) in out_row.iter_mut().zip(src_row) {
                    *out += src * w;
                }
            }
        });

    Plane::new(dst_width, dst_height, out).expect("finite input yields finite output")
}

/// Normalized `(source index, weight)` taps for every output sample along one axis.
fn axis_taps(src_len: usize, dst_len: usize, kernel: Kernel) -> AxisTaps {
    fractional_axis_taps(src_len, src_len as f64, dst_len, kernel)
}

/// Like [`axis_taps`] for a source whose true extent `source_extent` may be fractional and is
/// stored on a grid of `grid_len` samples (`ceil(source_extent)` for a fractional source).
/// The scale is `source_extent / dst_len`; indices past the grid are clamped. Sharing this with
/// `resize` keeps the descale forward model identical to the resampler that makes test data.
pub(crate) fn fractional_axis_taps(
    grid_len: usize,
    source_extent: f64,
    dst_len: usize,
    kernel: Kernel,
) -> AxisTaps {
    let ratio = source_extent / dst_len as f64;
    (0..dst_len)
        .map(|j| {
            let center = (j as f64 + 0.5) * ratio - 0.5;
            normalized_taps(center, ratio, grid_len, kernel)
        })
        .collect()
}

/// Taps whose centres follow the align-corners mapping, with the filter widened on downscale.
fn aligned_axis_taps(src_len: usize, dst_len: usize, kernel: Kernel) -> AxisTaps {
    let step = (src_len as f64 - 1.0) / (dst_len as f64 - 1.0);
    (0..dst_len)
        .map(|j| normalized_taps(j as f64 * step, step, src_len, kernel))
        .collect()
}

/// Kernel weights around `center`, indices clamped into the `grid_len` samples, summing to 1.
/// `scale` is source samples per output sample; the filter widens by it when it exceeds 1.
fn normalized_taps(center: f64, scale: f64, grid_len: usize, kernel: Kernel) -> Vec<(usize, f32)> {
    if kernel == Kernel::Point {
        let nearest = ((center + 0.5).floor() as i64).clamp(0, grid_len as i64 - 1);
        return vec![(nearest as usize, 1.0)];
    }
    let filter_scale = if kernel.widens_on_downscale() {
        scale.max(1.0)
    } else {
        1.0
    };
    let support = kernel.radius() as f64 * filter_scale;
    let last = grid_len as i64 - 1;
    let first = (center - support).ceil() as i64;
    let end = (center + support).floor() as i64;
    let mut taps: Vec<(usize, f32)> = (first..=end)
        .map(|i| {
            let weight = kernel.weight(((i as f64 - center) / filter_scale) as f32);
            (i.clamp(0, last) as usize, weight)
        })
        .collect();
    let total: f32 = taps.iter().map(|&(_, w)| w).sum();
    for (_, w) in &mut taps {
        *w /= total;
    }
    taps
}

fn sinc(x: f32) -> f32 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f32::consts::PI * x;
        px.sin() / px
    }
}

/// Mitchell-Netravali piecewise cubic evaluated at `x >= 0`.
fn mitchell_netravali(x: f32, b: f32, c: f32) -> f32 {
    let (x2, x3) = (x * x, x * x * x);
    if x < 1.0 {
        ((12.0 - 9.0 * b - 6.0 * c) * x3 + (-18.0 + 12.0 * b + 6.0 * c) * x2 + (6.0 - 2.0 * b))
            / 6.0
    } else if x < 2.0 {
        ((-b - 6.0 * c) * x3
            + (6.0 * b + 30.0 * c) * x2
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c))
            / 6.0
    } else {
        0.0
    }
}

/// `c0 + c1 x + c2 x^2 + c3 x^3`.
fn poly3(x: f32, c0: f32, c1: f32, c2: f32, c3: f32) -> f32 {
    ((c3 * x + c2) * x + c1) * x + c0
}

fn spline16(x: f32) -> f32 {
    if x < 1.0 {
        poly3(x, 1.0, -1.0 / 5.0, -9.0 / 5.0, 1.0)
    } else if x < 2.0 {
        poly3(x - 1.0, 0.0, -7.0 / 15.0, 4.0 / 5.0, -1.0 / 3.0)
    } else {
        0.0
    }
}

fn spline36(x: f32) -> f32 {
    if x < 1.0 {
        poly3(x, 1.0, -3.0 / 209.0, -453.0 / 209.0, 13.0 / 11.0)
    } else if x < 2.0 {
        poly3(x - 1.0, 0.0, -156.0 / 209.0, 270.0 / 209.0, -6.0 / 11.0)
    } else if x < 3.0 {
        poly3(x - 2.0, 0.0, 26.0 / 209.0, -45.0 / 209.0, 1.0 / 11.0)
    } else {
        0.0
    }
}

fn spline64(x: f32) -> f32 {
    if x < 1.0 {
        poly3(x, 1.0, -3.0 / 2911.0, -6387.0 / 2911.0, 49.0 / 41.0)
    } else if x < 2.0 {
        poly3(
            x - 1.0,
            0.0,
            -2328.0 / 2911.0,
            4032.0 / 2911.0,
            -24.0 / 41.0,
        )
    } else if x < 3.0 {
        poly3(x - 2.0, 0.0, 582.0 / 2911.0, -1008.0 / 2911.0, 6.0 / 41.0)
    } else if x < 4.0 {
        poly3(x - 3.0, 0.0, -97.0 / 2911.0, 168.0 / 2911.0, -1.0 / 41.0)
    } else {
        0.0
    }
}

fn format_param(value: f32) -> String {
    let fixed = format!("{value:.3}");
    let trimmed = fixed.trim_end_matches('0').trim_end_matches('.');
    // Small negatives round to "-0.000"; a signed zero would make names unstable.
    if trimmed == "-0" { "0" } else { trimmed }.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_KERNELS: [Kernel; 5] = [
        Kernel::Area,
        Kernel::Bilinear,
        Kernel::CATMULL_ROM,
        Kernel::MITCHELL,
        Kernel::LANCZOS3,
    ];
    const IDENTITY_KERNELS: [Kernel; 4] = [
        Kernel::Area,
        Kernel::Bilinear,
        Kernel::CATMULL_ROM,
        Kernel::LANCZOS3,
    ];

    fn gradient_plane(width: usize, height: usize) -> Plane {
        let data = (0..width * height)
            .map(|i| ((i % width) * 7 + (i / width) * 13 % 11) as f32 / 100.0)
            .collect();
        Plane::new(width, height, data).unwrap()
    }

    #[test]
    fn constant_stays_constant() {
        let constant = Plane::new(12, 9, vec![0.37; 12 * 9]).unwrap();
        for kernel in ALL_KERNELS {
            for (w, h) in [(30, 20), (5, 4), (12, 9)] {
                let out = resize(&constant, w, h, kernel);
                assert_eq!((out.width(), out.height()), (w, h));
                for v in out.data() {
                    assert!((v - 0.37).abs() < 1e-5, "{}: {v}", kernel);
                }
            }
        }
    }

    #[test]
    fn align_corners_pins_the_corner_samples() {
        let plane = gradient_plane(8, 6);
        let out = resize_align_corners(&plane, 21, 14, Kernel::Bilinear);
        let corners = |p: &Plane| {
            [
                p.get(0, 0),
                p.get(p.width() - 1, 0),
                p.get(0, p.height() - 1),
            ]
        };
        let (source, resized) = (corners(&plane), corners(&out));
        for (a, b) in source.iter().zip(&resized) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!((out.get(20, 13) - plane.get(7, 5)).abs() < 1e-5);
    }

    #[test]
    fn align_corners_same_size_is_identity() {
        let plane = gradient_plane(16, 11);
        let out = resize_align_corners(&plane, 16, 11, Kernel::CATMULL_ROM);
        for (a, b) in out.data().iter().zip(plane.data()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn same_size_is_identity() {
        let plane = gradient_plane(16, 11);
        for kernel in IDENTITY_KERNELS {
            let out = resize(&plane, 16, 11, kernel);
            for (a, b) in out.data().iter().zip(plane.data()) {
                assert!((a - b).abs() < 1e-5, "{}", kernel.to_string());
            }
        }
    }

    #[test]
    fn area_downscale_averages_pairs() {
        let plane = Plane::new(4, 1, vec![1.0, 3.0, 5.0, 11.0]).unwrap();
        let out = resize(&plane, 2, 1, Kernel::Area);
        assert_eq!(out.data(), &[2.0, 8.0]);
    }

    #[test]
    fn upscale_has_requested_dimensions() {
        let out = resize(&gradient_plane(8, 6), 12, 9, Kernel::Bilinear);
        assert_eq!((out.width(), out.height()), (12, 9));
    }

    #[test]
    fn kernel_names() {
        assert_eq!(Kernel::Area.to_string(), "area");
        assert_eq!(Kernel::Bilinear.to_string(), "bilinear");
        assert_eq!(Kernel::LANCZOS3.to_string(), "lanczos3");
        assert_eq!(Kernel::CATMULL_ROM.to_string(), "bicubic_b0_c0.5");
        assert_eq!(Kernel::MITCHELL.to_string(), "bicubic_b0.333_c0.333");
    }

    #[test]
    fn negative_zero_is_not_printed() {
        assert_eq!(format_param(-0.0), "0");
        assert_eq!(format_param(-0.0004), "0");
        assert_eq!(format_param(-0.5), "-0.5");
    }

    #[test]
    #[should_panic(expected = "at least one tap")]
    fn zero_tap_lanczos_is_rejected() {
        resize(&gradient_plane(4, 4), 8, 8, Kernel::Lanczos { taps: 0 });
    }

    #[test]
    #[should_panic(expected = "non-zero")]
    fn zero_destination_is_rejected() {
        resize(&gradient_plane(4, 4), 0, 8, Kernel::Bilinear);
    }

    /// Partition of unity: the kernel's integer-shifted copies sum to 1 at any phase.
    const PARTITION_KERNELS: [Kernel; 17] = [
        Kernel::Point,
        Kernel::Area,
        Kernel::Bilinear,
        Kernel::MITCHELL,
        Kernel::CATMULL_ROM,
        Kernel::B_SPLINE,
        Kernel::HERMITE,
        Kernel::SHARP,
        Kernel::ROBIDOUX,
        Kernel::Spline16,
        Kernel::Spline36,
        Kernel::Spline64,
        Kernel::Lanczos { taps: 2 },
        Kernel::LANCZOS3,
        Kernel::Lanczos { taps: 4 },
        Kernel::Blackman,
        Kernel::Sinc,
    ];
    /// Kernels that are exactly 1 at 0 and 0 at every other integer.
    const INTERPOLATING_KERNELS: [Kernel; 12] = [
        Kernel::Point,
        Kernel::Area,
        Kernel::Bilinear,
        Kernel::CATMULL_ROM,
        Kernel::HERMITE,
        Kernel::SHARP,
        Kernel::Spline16,
        Kernel::Spline36,
        Kernel::Spline64,
        Kernel::LANCZOS3,
        Kernel::Blackman,
        Kernel::Sinc,
    ];

    #[test]
    fn shifted_copies_sum_to_one() {
        for kernel in PARTITION_KERNELS {
            for phase in [0.0f32, 0.13, 0.37, 0.5, 0.81] {
                let reach = kernel.radius().ceil() as i32 + 1;
                let sum: f32 = (-reach..=reach)
                    .map(|i| kernel.weight(i as f32 - phase))
                    .sum();
                // Truncated sincs are only approximately a partition of unity; `resize` then
                // normalises the taps, which `every_catalogue_kernel_keeps_constants_constant`
                // covers.
                let tolerance = match kernel {
                    Kernel::Sinc | Kernel::Blackman | Kernel::Lanczos { .. } => 0.15,
                    _ => 1e-4,
                };
                assert!(
                    (sum - 1.0).abs() < tolerance,
                    "{} phase {phase}: {sum}",
                    kernel
                );
            }
        }
    }

    #[test]
    fn interpolating_kernels_hit_integers() {
        for kernel in INTERPOLATING_KERNELS {
            let at_zero = if kernel == Kernel::Point || kernel == Kernel::Area {
                1.0
            } else {
                kernel.weight(0.0)
            };
            assert!((at_zero - 1.0).abs() < 1e-6, "{}", kernel.to_string());
            for i in 1..=4 {
                assert!(kernel.weight(i as f32).abs() < 1e-5, "{} at {i}", kernel);
            }
        }
    }

    #[test]
    fn gauss_is_normalised_by_taps_not_by_definition() {
        let kernel = Kernel::Gauss;
        assert!((kernel.weight(0.0) - 1.0).abs() < 1e-6);
        assert!((kernel.weight(1.0) - 0.125).abs() < 1e-6);
        assert_eq!(kernel.weight(GAUSS_RADIUS), 0.0);
        let sum: f32 = (-4..=4).map(|i| kernel.weight(i as f32 + 0.3)).sum();
        assert!(sum > 0.8 && sum < 1.5, "{sum}");
    }

    #[test]
    fn bicubic_presets_match_their_parameters() {
        assert_eq!(Kernel::B_SPLINE, Kernel::Bicubic { b: 1.0, c: 0.0 });
        assert_eq!(Kernel::SHARP, Kernel::Bicubic { b: 0.0, c: 1.0 });
        let Kernel::Bicubic { b, c } = Kernel::ROBIDOUX else {
            unreachable!()
        };
        let root2 = 2f64.sqrt();
        assert!((b as f64 - 12.0 / (19.0 + 9.0 * root2)).abs() < 1e-7);
        assert!((c as f64 - 113.0 / (58.0 + 216.0 * root2)).abs() < 1e-7);
        // Spot values from the Keys / Mitchell-Netravali form: B-spline is 2/3 at 0, 1/6 at 1.
        assert!((Kernel::B_SPLINE.weight(0.0) - 2.0 / 3.0).abs() < 1e-6);
        assert!((Kernel::B_SPLINE.weight(1.0) - 1.0 / 6.0).abs() < 1e-6);
    }

    #[test]
    fn point_does_not_average_when_downscaling() {
        let plane = Plane::new(4, 1, vec![1.0, 3.0, 5.0, 11.0]).unwrap();
        let out = resize(&plane, 2, 1, Kernel::Point);
        // Centres sit between samples (0.5 and 2.5): ties take the later sample.
        assert_eq!(out.data(), &[3.0, 11.0]);
        let wide = Plane::new(6, 1, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let out = resize(&wide, 2, 1, Kernel::Point);
        // Centres at 1.0 and 4.0 hit samples exactly and ignore their neighbours.
        assert_eq!(out.data(), &[1.0, 4.0]);
    }

    #[test]
    fn point_upscale_repeats_samples() {
        let plane = Plane::new(2, 1, vec![1.0, 5.0]).unwrap();
        let out = resize(&plane, 4, 1, Kernel::Point);
        assert_eq!(out.data(), &[1.0, 1.0, 5.0, 5.0]);
    }

    #[test]
    fn catalogue_names_are_unique_and_resolvable() {
        let names: Vec<String> = Kernel::catalogue().map(|k| k.to_string()).collect();
        let mut unique = names.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), names.len());
        for kernel in Kernel::catalogue() {
            assert_eq!(kernel.to_string().parse(), Ok(kernel));
        }
    }

    #[test]
    fn every_catalogue_kernel_keeps_constants_constant() {
        let constant = Plane::new(12, 9, vec![0.37; 12 * 9]).unwrap();
        for kernel in Kernel::catalogue() {
            for (w, h) in [(30, 20), (5, 4)] {
                for v in resize(&constant, w, h, kernel).data() {
                    assert!((v - 0.37).abs() < 1e-5, "{}: {v}", kernel);
                }
            }
        }
    }

    #[test]
    fn kernel_weights_at_key_points() {
        assert_eq!(Kernel::Area.weight(0.5), 0.5);
        assert_eq!(Kernel::Bilinear.weight(1.5), 0.0);
        assert!((Kernel::CATMULL_ROM.weight(0.0) - 1.0).abs() < 1e-6);
        assert!(Kernel::CATMULL_ROM.weight(1.0).abs() < 1e-6);
        assert!((Kernel::LANCZOS3.weight(0.0) - 1.0).abs() < 1e-6);
        assert!(Kernel::LANCZOS3.weight(1.0).abs() < 1e-6);
    }
}
