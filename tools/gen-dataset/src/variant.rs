//! The kinds of sample made from a source and the job list that covers them.

use trures_core::resample::Kernel;

use crate::degradation::Degradation;
use crate::source::Source;

/// Upscale factors. 4/3, 1.6 and 4 put the source size on the block-grid harmonics `j * L / 8`
/// (j = 6, 5, 2) of the target axes, where a codec block comb can mask the true peak.
pub(crate) const SCALES: [f32; 7] = [1.25, 4.0 / 3.0, 1.5, 1.6, 2.0, 3.0, 4.0];
const KERNELS: [Kernel; 4] = [
    Kernel::Bilinear,
    Kernel::CATMULL_ROM,
    Kernel::MITCHELL,
    Kernel::LANCZOS3,
];
/// Upscale factors of the crop-after-upscale and align-corners cells.
const PHASE_SCALES: [f32; 2] = [1.5, 2.0];
/// Pixels removed from the top and left after the upscale. Odd values put the mirror between two
/// coefficients; each also checks that the true size follows the crop.
const CROP_OFFSETS: [usize; 4] = [1, 3, 5, 7];
const PHASE_KERNELS: [Kernel; 3] = [Kernel::Bilinear, Kernel::CATMULL_ROM, Kernel::LANCZOS3];
/// `(width scale, height scale)`: one axis only, the other axis only, and mixed factors.
const ANISOTROPIC_SCALES: [(f32, f32); 9] = [
    (4.0 / 3.0, 1.0),
    (1.0, 4.0 / 3.0),
    (1.5, 1.0),
    (1.0, 1.5),
    (2.0, 1.0),
    (1.0, 2.0),
    (1.25, 2.0),
    (3.0, 1.5),
    (1.6, 1.25),
];
const EXTRA_CELL_DEGRADATIONS: [Degradation; 3] =
    [Degradation::Clean, Degradation::Noise2, Degradation::Jpeg75];
const NATIVE_LABEL: &str = "native";

/// How a sample is made from its source field.
#[derive(Clone, Copy)]
pub(crate) enum Variant {
    Native,
    /// A native crop other than the centre one, by index into `Source::other_native_crops`.
    OtherNativeCrop {
        index: usize,
    },
    Upscaled {
        scale: f32,
        kernel: Kernel,
    },
    /// Upscaled, then `crop` pixels removed from the top and left.
    CroppedAfterUpscale {
        scale: f32,
        kernel: Kernel,
        crop: usize,
    },
    AlignCorners {
        scale: f32,
        kernel: Kernel,
    },
    Anisotropic {
        width_scale: f32,
        height_scale: f32,
        kernel: Kernel,
    },
}

impl Variant {
    pub(crate) fn kernel(self) -> Option<Kernel> {
        match self {
            Self::Native | Self::OtherNativeCrop { .. } => None,
            Self::Upscaled { kernel, .. }
            | Self::CroppedAfterUpscale { kernel, .. }
            | Self::AlignCorners { kernel, .. }
            | Self::Anisotropic { kernel, .. } => Some(kernel),
        }
    }

    /// The single upscale factor; anisotropic samples have none.
    pub(crate) fn scale(self) -> Option<f32> {
        match self {
            Self::Native | Self::OtherNativeCrop { .. } | Self::Anisotropic { .. } => None,
            Self::Upscaled { scale, .. }
            | Self::CroppedAfterUpscale { scale, .. }
            | Self::AlignCorners { scale, .. } => Some(scale),
        }
    }

    /// Manifest label of the special constructions.
    pub(crate) fn cell(self) -> Option<String> {
        match self {
            Self::Native | Self::Upscaled { .. } => None,
            Self::OtherNativeCrop { index } => Some(format!("native_crop{index}")),
            Self::CroppedAfterUpscale { crop, .. } => Some(format!("crop{crop}")),
            Self::AlignCorners { .. } => Some("align_corners".to_owned()),
            Self::Anisotropic {
                width_scale,
                height_scale,
                ..
            } => Some(format!("aniso_{width_scale:.2}x{height_scale:.2}")),
        }
    }

    pub(crate) fn degradations(self) -> &'static [Degradation] {
        match self {
            Self::Native | Self::Upscaled { .. } | Self::OtherNativeCrop { .. } => {
                &Degradation::ALL
            }
            Self::CroppedAfterUpscale { .. }
            | Self::AlignCorners { .. }
            | Self::Anisotropic { .. } => &EXTRA_CELL_DEGRADATIONS,
        }
    }

    /// The part of a file name that tells this sample from its siblings of the same source.
    pub(crate) fn label(self) -> String {
        let kernel = self
            .kernel()
            .map(|kernel| kernel.to_string())
            .unwrap_or_default();
        match self {
            Self::Native => NATIVE_LABEL.to_owned(),
            Self::OtherNativeCrop { index } => format!("{NATIVE_LABEL}-crop{index}"),
            Self::Upscaled { scale, .. } => format!("x{scale}_{kernel}"),
            Self::CroppedAfterUpscale { scale, crop, .. } => {
                format!("x{scale}_{kernel}_crop{crop}")
            }
            Self::AlignCorners { scale, .. } => format!("x{scale}_{kernel}_aligncorners"),
            Self::Anisotropic {
                width_scale,
                height_scale,
                ..
            } => format!("aniso{width_scale:.3}x{height_scale:.3}_{kernel}"),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Job {
    pub(crate) source: usize,
    pub(crate) variant: Variant,
}

pub(crate) fn build_jobs(sources: &[Source], scales: &[f32], extra_cells: bool) -> Vec<Job> {
    sources
        .iter()
        .enumerate()
        .flat_map(|(source, entry)| {
            let job = move |variant| Job { source, variant };
            let isotropic = scales.iter().flat_map(move |&scale| {
                KERNELS
                    .iter()
                    .map(move |&kernel| job(Variant::Upscaled { scale, kernel }))
            });
            let other_natives = extra_cells
                .then_some(0..entry.other_native_crops.len())
                .into_iter()
                .flatten()
                .map(move |index| job(Variant::OtherNativeCrop { index }));
            let extras = extra_cells
                .then(|| extra_cell_variants(source))
                .into_iter()
                .flatten()
                .map(job);
            std::iter::once(job(Variant::Native))
                .chain(other_natives)
                .chain(isotropic)
                .chain(extras)
        })
        .collect()
}

/// The cells that need `--extra-cells`. Anisotropic samples rotate through the kernels with the
/// source, so every kernel meets every factor pair across the set.
fn extra_cell_variants(source: usize) -> Vec<Variant> {
    let phase = PHASE_SCALES.iter().flat_map(|&scale| {
        PHASE_KERNELS.iter().flat_map(move |&kernel| {
            let cropped = CROP_OFFSETS
                .iter()
                .map(move |&crop| Variant::CroppedAfterUpscale {
                    scale,
                    kernel,
                    crop,
                });
            cropped.chain([Variant::AlignCorners { scale, kernel }])
        })
    });
    let anisotropic =
        ANISOTROPIC_SCALES
            .iter()
            .enumerate()
            .map(
                |(pair, &(width_scale, height_scale))| Variant::Anisotropic {
                    width_scale,
                    height_scale,
                    kernel: KERNELS[(source + pair) % KERNELS.len()],
                },
            );
    phase.chain(anisotropic).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_source() -> Source {
        Source::synthetic(0, 1, (96, 64))
    }

    #[test]
    fn job_list_honours_the_requested_scales() {
        let jobs = build_jobs(&[test_source()], &[4.0], false);
        assert_eq!(jobs.len(), 1 + KERNELS.len());
    }

    #[test]
    fn job_list_has_native_plus_every_scale_kernel_pair() {
        let jobs = build_jobs(&[test_source(), test_source()], &SCALES, false);
        let per_source = 1 + SCALES.len() * KERNELS.len();
        assert_eq!(jobs.len(), 2 * per_source);
        assert!(matches!(jobs[0].variant, Variant::Native));
        assert_eq!(jobs[per_source].source, 1);
    }

    #[test]
    fn real_pictures_also_give_native_crops_on_request() {
        let mut source = test_source();
        source.other_native_crops = vec![source.field.clone(), source.field.clone()];
        let plain = build_jobs(std::slice::from_ref(&source), &[], false).len();
        let extended = build_jobs(std::slice::from_ref(&source), &[], true).len();
        assert_eq!(extended - plain, 2 + extra_cell_variants(0).len());
    }

    #[test]
    fn extra_cells_are_added_only_on_request() {
        let plain = build_jobs(&[test_source()], &[2.0], false).len();
        let extended = build_jobs(&[test_source()], &[2.0], true).len();
        let phase_cells = PHASE_SCALES.len() * PHASE_KERNELS.len() * (CROP_OFFSETS.len() + 1);
        assert_eq!(extended - plain, phase_cells + ANISOTROPIC_SCALES.len());
    }

    #[test]
    fn labels_name_the_construction() {
        let kernel = Kernel::Bilinear;
        assert_eq!(Variant::Native.label(), "native");
        assert_eq!(
            Variant::Upscaled { scale: 1.5, kernel }.label(),
            "x1.5_bilinear"
        );
        assert_eq!(
            Variant::CroppedAfterUpscale {
                scale: 2.0,
                kernel,
                crop: 3
            }
            .label(),
            "x2_bilinear_crop3"
        );
    }
}
