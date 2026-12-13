//! The degradations applied to every rendered sample and their on-disk encoding.

use std::fmt::{self, Display};

use anyhow::{Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder};
use trures_core::Plane;

const JPEG_QUALITY_90: u8 = 90;
const JPEG_QUALITY_75: u8 = 75;
const JPEG_QUALITY_60: u8 = 60;
const MAX_SAMPLE_VALUE: f32 = 255.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Degradation {
    Clean,
    Noise2,
    Jpeg90,
    Jpeg75,
    Jpeg60Noise2,
}

impl Degradation {
    pub(crate) const ALL: [Self; 5] = [
        Self::Clean,
        Self::Noise2,
        Self::Jpeg90,
        Self::Jpeg75,
        Self::Jpeg60Noise2,
    ];

    pub(crate) fn has_noise(self) -> bool {
        matches!(self, Self::Noise2 | Self::Jpeg60Noise2)
    }

    fn jpeg_quality(self) -> Option<u8> {
        match self {
            Self::Jpeg90 => Some(JPEG_QUALITY_90),
            Self::Jpeg75 => Some(JPEG_QUALITY_75),
            Self::Jpeg60Noise2 => Some(JPEG_QUALITY_60),
            Self::Clean | Self::Noise2 => None,
        }
    }

    pub(crate) fn extension(self) -> &'static str {
        if self.jpeg_quality().is_some() {
            "jpg"
        } else {
            "png"
        }
    }
}

impl Display for Degradation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Clean => "clean",
            Self::Noise2 => "noise2",
            Self::Jpeg90 => "jpeg90",
            Self::Jpeg75 => "jpeg75",
            Self::Jpeg60Noise2 => "jpeg60_noise2",
        })
    }
}

/// 8-bit luma samples of `plane`, clamped to the displayable range.
pub(crate) fn to_bytes(plane: &Plane) -> Vec<u8> {
    plane
        .data()
        .iter()
        .map(|&value| (value.clamp(0.0, 1.0) * MAX_SAMPLE_VALUE).round() as u8)
        .collect()
}

pub(crate) fn encode_gray(
    bytes: &[u8],
    (width, height): (usize, usize),
    degradation: Degradation,
) -> Result<Vec<u8>> {
    let (width, height) = (u32::try_from(width)?, u32::try_from(height)?);
    let mut encoded = Vec::new();
    match degradation.jpeg_quality() {
        Some(quality) => JpegEncoder::new_with_quality(&mut encoded, quality).write_image(
            bytes,
            width,
            height,
            ExtendedColorType::L8,
        ),
        None => {
            PngEncoder::new(&mut encoded).write_image(bytes, width, height, ExtendedColorType::L8)
        }
    }
    .with_context(|| format!("failed to encode {degradation}"))?;
    Ok(encoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_clamp_and_round() {
        let plane = Plane::new(4, 1, vec![-0.5, 0.5, 0.0019, 2.0]).unwrap();
        assert_eq!(to_bytes(&plane), vec![0, 128, 0, 255]);
    }

    #[test]
    fn names_and_extensions_follow_the_codec() {
        assert_eq!(Degradation::Jpeg60Noise2.to_string(), "jpeg60_noise2");
        assert_eq!(Degradation::Jpeg75.extension(), "jpg");
        assert_eq!(Degradation::Noise2.extension(), "png");
    }
}
