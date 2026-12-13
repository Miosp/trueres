//! Source pictures: synthetic natural fields and real images cleaned for use as ground truth.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use rayon::prelude::*;
use trures_core::Plane;
use trures_core::resample::{Kernel, resize};
use trures_core::synth::natural_field;
use trures_media::load_image;

const FIELD_BETA: f32 = 2.0;
const IMAGE_PRESHRINK_FACTOR: usize = 2;
const IMAGE_EXTENSIONS: [&str; 8] = ["png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp", "qoi"];

pub(crate) struct Source {
    pub(crate) name: String,
    pub(crate) seed: u64,
    pub(crate) field: Plane,
    /// Further native crops of the same picture (real images only), for `--extra-cells`.
    pub(crate) other_native_crops: Vec<Plane>,
}

impl Source {
    pub(crate) fn synthetic(index: usize, seed: u64, (width, height): (usize, usize)) -> Self {
        Self {
            name: format!("synth{index:02}"),
            seed,
            field: natural_field(width, height, FIELD_BETA, seed),
            other_native_crops: Vec::new(),
        }
    }
}

/// A real image cleaned of prior resampling and cut to the target size in several places.
struct Crops {
    centre: Plane,
    /// Top-left and bottom-right crops (empty when the picture is exactly the target size).
    others: Vec<Plane>,
}

pub(crate) fn synthetic_sources(count: usize, base_seed: u64, size: (usize, usize)) -> Vec<Source> {
    (0..count)
        .into_par_iter()
        .map(|index| Source::synthetic(index, base_seed.wrapping_add(index as u64), size))
        .collect()
}

/// Real images from `dir`, sorted by path; unreadable or too small ones are skipped with a note.
pub(crate) fn image_sources(
    dir: &Path,
    size: (usize, usize),
    base_seed: u64,
    first_index: usize,
) -> Result<Vec<Source>> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("failed to read {}", dir.display()))?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| has_image_extension(path))
        .collect();
    paths.sort();

    let loaded: Vec<Option<Crops>> = paths
        .par_iter()
        .map(|path| load_crops(path, size))
        .collect();

    Ok(paths
        .iter()
        .zip(loaded)
        .filter_map(|(path, crops)| Some((path, crops?)))
        .enumerate()
        .map(|(offset, (path, crops))| Source {
            name: format!(
                "img_{}",
                path.file_stem().unwrap_or_default().to_string_lossy()
            ),
            seed: base_seed.wrapping_add((first_index + offset) as u64),
            field: crops.centre,
            other_native_crops: crops.others,
        })
        .collect())
}

fn load_crops(path: &Path, size: (usize, usize)) -> Option<Crops> {
    let frame = load_image(path)
        .inspect_err(|error| eprintln!("skipping {}: {error:#}", path.display()))
        .ok()?;
    let crops = shrink_to_fit(&frame.luma, size).map(|shrunk| Crops {
        centre: centre_crop(&shrunk, size),
        others: corner_crops(&shrunk, size),
    });
    if crops.is_none() {
        eprintln!("skipping {}: too small", path.display());
    }
    crops
}

fn has_image_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            IMAGE_EXTENSIONS
                .iter()
                .any(|known| known.eq_ignore_ascii_case(extension))
        })
}

/// Area-downscales to remove prior resampling traces. Returns `None` when the cleaned image
/// would be smaller than `size`.
fn shrink_to_fit(luma: &Plane, (width, height): (usize, usize)) -> Option<Plane> {
    let shrunk_width = luma.width() / IMAGE_PRESHRINK_FACTOR;
    let shrunk_height = luma.height() / IMAGE_PRESHRINK_FACTOR;
    if shrunk_width < width || shrunk_height < height {
        return None;
    }
    Some(resize(luma, shrunk_width, shrunk_height, Kernel::Area))
}

fn centre_crop(shrunk: &Plane, (width, height): (usize, usize)) -> Plane {
    let left = (shrunk.width() - width) / 2;
    let top = (shrunk.height() - height) / 2;
    crop(shrunk, left, top, width, height)
}

fn corner_crops(shrunk: &Plane, (width, height): (usize, usize)) -> Vec<Plane> {
    let (left, top) = (shrunk.width() - width, shrunk.height() - height);
    if left == 0 && top == 0 {
        return Vec::new();
    }
    vec![
        crop(shrunk, 0, 0, width, height),
        crop(shrunk, left, top, width, height),
    ]
}

pub(crate) fn crop(plane: &Plane, left: usize, top: usize, width: usize, height: usize) -> Plane {
    let mut data = Vec::with_capacity(width * height);
    for y in top..top + height {
        data.extend_from_slice(&plane.row(y)[left..left + width]);
    }
    Plane::new(width, height, data).expect("crop of a finite plane is finite")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_extracts_window() {
        let data: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let plane = Plane::new(4, 3, data).unwrap();
        let cropped = crop(&plane, 1, 1, 2, 2);
        assert_eq!(cropped.data(), &[5.0, 6.0, 9.0, 10.0]);
    }

    #[test]
    fn corner_crops_cover_both_ends_of_a_larger_picture() {
        let data: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let shrunk = Plane::new(6, 4, data).unwrap();
        let crops = corner_crops(&shrunk, (4, 2));
        assert_eq!(crops[0].data(), &[0.0, 1.0, 2.0, 3.0, 6.0, 7.0, 8.0, 9.0]);
        assert_eq!(
            crops[1].data(),
            &[14.0, 15.0, 16.0, 17.0, 20.0, 21.0, 22.0, 23.0]
        );
        assert!(corner_crops(&shrunk, (6, 4)).is_empty());
    }

    #[test]
    fn images_too_small_to_preshrink_are_skipped() {
        let tiny = Plane::new(3, 3, vec![0.5; 9]).unwrap();
        assert!(shrink_to_fit(&tiny, (4, 4)).is_none());
        assert!(shrink_to_fit(&Plane::new(1, 1, vec![0.5]).unwrap(), (1, 1)).is_none());
        let large = Plane::new(16, 12, vec![0.5; 16 * 12]).unwrap();
        let shrunk = shrink_to_fit(&large, (8, 6)).unwrap();
        let fitted = centre_crop(&shrunk, (8, 6));
        assert_eq!((fitted.width(), fitted.height()), (8, 6));
    }

    #[test]
    fn image_extensions_match_case_insensitively() {
        assert!(has_image_extension(Path::new("a/photo.PNG")));
        assert!(!has_image_extension(Path::new("a/notes.txt")));
        assert!(!has_image_extension(Path::new("a/noextension")));
    }
}
