//! Rendering a job into image files and manifest entries.

use std::borrow::Cow;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use trures_core::Plane;
use trures_core::resample::{resize, resize_align_corners};
use trures_core::synth::add_gaussian_noise;
use trures_dataset::ManifestEntry;

use crate::degradation::{encode_gray, to_bytes};
use crate::source::{Source, crop};
use crate::variant::{Job, Variant};

const NOISE_SIGMA: f32 = 2.0 / 255.0;
const SEED_STRIDE: u64 = 1_000_003;
const SAMPLE_STRIDE: u64 = 101;

/// A rendered image together with the source size it was upscaled from (`None` if native).
struct BaseImage<'a> {
    plane: Cow<'a, Plane>,
    true_size: Option<(usize, usize)>,
}

pub(crate) fn render_job(
    out: &Path,
    source: &Source,
    job: &Job,
    target: (usize, usize),
    job_index: usize,
) -> Result<Vec<ManifestEntry>> {
    let BaseImage { plane, true_size } = render_base(source, job.variant, target);
    let size = (plane.width(), plane.height());
    let label = job.variant.label();
    let clean_bytes = to_bytes(&plane);
    let noisy_bytes = to_bytes(&with_noise(plane, noise_seed(source, job_index)));

    job.variant
        .degradations()
        .iter()
        .map(|&degradation| {
            let bytes = if degradation.has_noise() {
                &noisy_bytes
            } else {
                &clean_bytes
            };
            let file = format!(
                "{}__{label}__{degradation}.{}",
                source.name,
                degradation.extension()
            );
            let encoded = encode_gray(bytes, size, degradation)?;
            fs::write(out.join(&file), encoded)
                .with_context(|| format!("failed to write {file}"))?;
            Ok(ManifestEntry {
                file,
                width: size.0,
                height: size.1,
                true_width: true_size.map(|size| size.0),
                true_height: true_size.map(|size| size.1),
                kernel: job.variant.kernel().map(|kernel| kernel.to_string()),
                scale: job.variant.scale(),
                degradation: degradation.to_string(),
                source: source.name.clone(),
                cell: job.variant.cell(),
            })
        })
        .collect()
}

fn render_base(source: &Source, variant: Variant, target: (usize, usize)) -> BaseImage<'_> {
    let upscaled = |size: (usize, usize), kernel| BaseImage {
        plane: Cow::Owned(resize(
            &source_crop(source, size),
            target.0,
            target.1,
            kernel,
        )),
        true_size: Some(size),
    };
    match variant {
        Variant::Native => BaseImage {
            plane: Cow::Borrowed(&source.field),
            true_size: None,
        },
        Variant::OtherNativeCrop { index } => BaseImage {
            plane: Cow::Borrowed(&source.other_native_crops[index]),
            true_size: None,
        },
        Variant::Upscaled { scale, kernel } => upscaled(source_size(target, scale), kernel),
        Variant::Anisotropic {
            width_scale,
            height_scale,
            kernel,
        } => upscaled(scaled_size(target, width_scale, height_scale), kernel),
        Variant::AlignCorners { scale, kernel } => {
            let size = source_size(target, scale);
            BaseImage {
                plane: Cow::Owned(resize_align_corners(
                    &source_crop(source, size),
                    target.0,
                    target.1,
                    kernel,
                )),
                true_size: Some(size),
            }
        }
        Variant::CroppedAfterUpscale {
            scale,
            kernel,
            crop: offset,
        } => {
            let size = source_size(target, scale);
            let full = upscaled(size, kernel).plane;
            let cropped = (target.0 - offset, target.1 - offset);
            BaseImage {
                plane: Cow::Owned(crop(&full, offset, offset, cropped.0, cropped.1)),
                true_size: Some(cropped_source_size(size, target, cropped)),
            }
        }
    }
}

fn source_size(target: (usize, usize), scale: f32) -> (usize, usize) {
    scaled_size(target, scale, scale)
}

fn scaled_size(target: (usize, usize), width_scale: f32, height_scale: f32) -> (usize, usize) {
    let scaled = |length: usize, scale: f32| ((length as f32 / scale).round() as usize).max(1);
    (
        scaled(target.0, width_scale),
        scaled(target.1, height_scale),
    )
}

/// Source size of a crop of the upscaled image: the sizes shrink with the same factor.
fn cropped_source_size(
    source: (usize, usize),
    target: (usize, usize),
    cropped: (usize, usize),
) -> (usize, usize) {
    let scaled = |source: usize, target: usize, cropped: usize| {
        (cropped as f32 * source as f32 / target as f32).round() as usize
    };
    (
        scaled(source.0, target.0, cropped.0),
        scaled(source.1, target.1, cropped.1),
    )
}

fn source_crop(source: &Source, size: (usize, usize)) -> Plane {
    crop(&source.field, 0, 0, size.0, size.1)
}

fn noise_seed(source: &Source, job_index: usize) -> u64 {
    source
        .seed
        .wrapping_mul(SEED_STRIDE)
        .wrapping_add(job_index as u64 * SAMPLE_STRIDE)
}

/// Copies `plane` because noise is applied in place and the base may be a shared source field.
fn with_noise(plane: Cow<'_, Plane>, seed: u64) -> Plane {
    let mut noisy = plane.into_owned();
    add_gaussian_noise(&mut noisy, NOISE_SIGMA, seed);
    noisy
}

#[cfg(test)]
mod tests {
    use trures_core::resample::Kernel;

    use super::*;
    use crate::degradation::Degradation;
    use crate::variant::{SCALES, build_jobs};

    #[test]
    fn source_size_rounds_per_axis() {
        assert_eq!(source_size((1280, 720), 1.5), (853, 480));
        assert_eq!(source_size((1280, 720), 2.0), (640, 360));
        assert_eq!(source_size((1280, 720), 3.0), (427, 240));
    }

    #[test]
    fn harmonic_scales_have_integral_sources_on_the_standard_targets() {
        for (target, expected) in [
            ((1280, 720), [(960, 540), (800, 450), (320, 180)]),
            ((960, 540), [(720, 405), (600, 338), (240, 135)]),
        ] {
            let sizes = [4.0 / 3.0, 1.6, 4.0].map(|scale| source_size(target, scale));
            assert_eq!(sizes, expected);
        }
    }

    fn variant_entries(variant: Variant) -> Vec<ManifestEntry> {
        let dir = tempfile::tempdir().unwrap();
        let source = Source::synthetic(0, 1, (96, 64));
        let job = Job { source: 0, variant };
        render_job(dir.path(), &source, &job, (96, 64), 0).unwrap()
    }

    #[test]
    fn crop_after_upscale_shrinks_the_image_and_its_true_size() {
        let entries = variant_entries(Variant::CroppedAfterUpscale {
            scale: 2.0,
            kernel: Kernel::Bilinear,
            crop: 8,
        });
        assert_eq!(entries.len(), 3);
        let entry = &entries[0];
        assert_eq!((entry.width, entry.height), (88, 56));
        assert_eq!((entry.true_width, entry.true_height), (Some(44), Some(28)));
        assert_eq!(entry.cell.as_deref(), Some("crop8"));
        assert_eq!(entry.scale, Some(2.0));
    }

    #[test]
    fn anisotropic_sample_scales_one_axis_only() {
        let entries = variant_entries(Variant::Anisotropic {
            width_scale: 2.0,
            height_scale: 1.0,
            kernel: Kernel::Bilinear,
        });
        let entry = &entries[0];
        assert_eq!((entry.true_width, entry.true_height), (Some(48), Some(64)));
        assert_eq!(entry.scale, None);
        assert_eq!(entry.cell.as_deref(), Some("aniso_2.00x1.00"));
    }

    #[test]
    fn align_corners_sample_keeps_the_target_size() {
        let entries = variant_entries(Variant::AlignCorners {
            scale: 2.0,
            kernel: Kernel::CATMULL_ROM,
        });
        let entry = &entries[0];
        assert_eq!((entry.width, entry.height), (96, 64));
        assert_eq!((entry.true_width, entry.true_height), (Some(48), Some(32)));
        assert_eq!(entry.cell.as_deref(), Some("align_corners"));
    }

    #[test]
    fn generates_full_labeled_set() {
        let out = tempfile::tempdir().unwrap();
        let source = Source::synthetic(0, 1, (96, 64));
        let jobs = build_jobs(std::slice::from_ref(&source), &SCALES, false);
        let entries: Vec<ManifestEntry> = jobs
            .iter()
            .enumerate()
            .flat_map(|(index, job)| render_job(out.path(), &source, job, (96, 64), index).unwrap())
            .collect();

        assert_eq!(entries.len(), jobs.len() * Degradation::ALL.len());
        assert!(
            entries
                .iter()
                .all(|entry| out.path().join(&entry.file).exists())
        );
        let native = entries.iter().filter(|entry| entry.scale.is_none());
        assert!(native.clone().all(|entry| entry.true_width.is_none()));
        assert_eq!(native.count(), Degradation::ALL.len());
        let half = entries
            .iter()
            .find(|entry| entry.scale == Some(2.0) && entry.kernel.as_deref() == Some("bilinear"))
            .unwrap();
        assert_eq!((half.true_width, half.true_height), (Some(48), Some(32)));
    }
}
