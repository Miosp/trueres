//! Single-channel f32 image plane, row-major.

use rayon::prelude::*;
use serde::Serialize;

use crate::crop::Rect;

/// Edge length of the square tiles used by [`Plane::transposed`].
const TRANSPOSE_TILE: usize = 64;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PlaneError {
    #[error("plane dimensions must be non-zero, got {width}x{height}")]
    EmptyDimensions { width: usize, height: usize },
    #[error("data length {actual} does not match {width}x{height}")]
    LengthMismatch {
        width: usize,
        height: usize,
        actual: usize,
    },
    #[error("plane contains non-finite values")]
    NonFinite,
}

/// Row-major single-channel image. Sample `(x, y)` lives at `data[y * width + x]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Plane {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PlaneStats {
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub std_dev: f64,
}

impl Plane {
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Result<Self, PlaneError> {
        if width == 0 || height == 0 {
            return Err(PlaneError::EmptyDimensions { width, height });
        }
        if data.len() != width * height {
            return Err(PlaneError::LengthMismatch {
                width,
                height,
                actual: data.len(),
            });
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(PlaneError::NonFinite);
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Wraps data produced by a transform of a validated plane, skipping the finiteness scan.
    pub(crate) fn from_validated_parts(width: usize, height: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), width * height);
        Self {
            width,
            height,
            data,
        }
    }

    pub fn zeros(width: usize, height: usize) -> Result<Self, PlaneError> {
        Self::new(width, height, vec![0.0; width * height])
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    #[cfg(any(test, feature = "synth"))]
    pub(crate) fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    pub fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.width..(y + 1) * self.width]
    }

    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }

    /// Returns a new plane with rows and columns swapped.
    ///
    /// Tiled for cache locality and parallelized over bands of output rows.
    pub fn transposed(&self) -> Self {
        let (width, height) = (self.width, self.height);
        let mut out = vec![0.0; self.data.len()];
        out.par_chunks_mut(TRANSPOSE_TILE * height)
            .enumerate()
            .for_each(|(band, out_band)| {
                let x_start = band * TRANSPOSE_TILE;
                let band_rows = out_band.len() / height;
                for y_start in (0..height).step_by(TRANSPOSE_TILE) {
                    let y_end = (y_start + TRANSPOSE_TILE).min(height);
                    for y in y_start..y_end {
                        let source = &self.data[y * width + x_start..][..band_rows];
                        for (dx, &value) in source.iter().enumerate() {
                            out_band[dx * height + y] = value;
                        }
                    }
                }
            });
        Self {
            width: height,
            height: width,
            data: out,
        }
    }

    /// Copy of the part of the plane inside `rect`.
    ///
    /// # Panics
    /// If `rect` is empty or reaches outside the plane.
    pub fn cropped(&self, rect: Rect) -> Self {
        assert!(
            rect.width > 0
                && rect.height > 0
                && rect.right() <= self.width
                && rect.bottom() <= self.height,
            "{rect:?} does not fit a {}x{} plane",
            self.width,
            self.height
        );
        let mut data = Vec::with_capacity(rect.width * rect.height);
        for y in rect.y..rect.bottom() {
            data.extend_from_slice(&self.row(y)[rect.x..rect.right()]);
        }
        Self::from_validated_parts(rect.width, rect.height, data)
    }

    /// Single-pass parallel reduction; partial results are combined with Chan et al.'s
    /// pairwise update, which stays accurate where a naive sum of squares would not.
    pub fn stats(&self) -> PlaneStats {
        self.data
            .par_chunks(STATS_CHUNK)
            .map(RunningMoments::of_chunk)
            .reduce(RunningMoments::default, RunningMoments::merge)
            .finish()
    }
}

/// Elements per parallel work item in [`Plane::stats`]; sized to stay in L2 cache.
const STATS_CHUNK: usize = 1 << 15;

/// Count, mean and sum of squared deviations (`m2`) of a set of samples, plus its range.
#[derive(Debug, Clone, Copy)]
struct RunningMoments {
    count: f64,
    mean: f64,
    m2: f64,
    min: f32,
    max: f32,
}

impl Default for RunningMoments {
    fn default() -> Self {
        Self {
            count: 0.0,
            mean: 0.0,
            m2: 0.0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        }
    }
}

impl RunningMoments {
    fn of_chunk(chunk: &[f32]) -> Self {
        let count = chunk.len() as f64;
        let mean = chunk.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
        Self {
            count,
            mean,
            m2: chunk.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum(),
            min: chunk.iter().copied().fold(f32::INFINITY, f32::min),
            max: chunk.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        }
    }

    fn merge(self, other: Self) -> Self {
        let count = self.count + other.count;
        if count == 0.0 {
            return self;
        }
        let delta = other.mean - self.mean;
        Self {
            count,
            mean: self.mean + delta * other.count / count,
            m2: self.m2 + other.m2 + delta * delta * self.count * other.count / count,
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn finish(self) -> PlaneStats {
        PlaneStats {
            min: self.min,
            max: self.max,
            mean: self.mean,
            std_dev: (self.m2 / self.count).sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_dimensions() {
        assert_eq!(
            Plane::new(0, 2, vec![]),
            Err(PlaneError::EmptyDimensions {
                width: 0,
                height: 2
            })
        );
        assert!(matches!(
            Plane::new(2, 2, vec![0.0; 3]),
            Err(PlaneError::LengthMismatch { .. })
        ));
        assert_eq!(Plane::new(1, 1, vec![f32::NAN]), Err(PlaneError::NonFinite));
    }

    #[test]
    fn transpose_swaps_axes() {
        let p = Plane::new(3, 2, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let t = p.transposed();
        assert_eq!((t.width(), t.height()), (2, 3));
        assert_eq!(t.get(1, 2), p.get(2, 1));
    }

    #[test]
    fn stats_match_naive_computation_across_chunks() {
        let data: Vec<f32> = (0..3 * STATS_CHUNK + 17)
            .map(|i| ((i * 7919) % 1000) as f32 / 999.0)
            .collect();
        let count = data.len() as f64;
        let mean = data.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
        let variance = data
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / count;
        let plane = Plane::new(data.len(), 1, data).unwrap();
        let s = plane.stats();
        assert_eq!((s.min, s.max), (0.0, 1.0));
        assert!((s.mean - mean).abs() < 1e-9);
        assert!((s.std_dev - variance.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn stats_of_constant_plane() {
        let p = Plane::new(4, 4, vec![0.5; 16]).unwrap();
        let s = p.stats();
        assert_eq!((s.min, s.max), (0.5, 0.5));
        assert!((s.mean - 0.5).abs() < 1e-12);
        assert!(s.std_dev.abs() < 1e-12);
    }
}
