//! The checks of the proportional reading: each candidate source size fitted at both sides at
//! once, and the descale error along the scale factor.

use serde::Serialize;
use trures_core::descale::{AxisFitter, CandidateFit, DEFAULT_KERNELS, SearchParams, error_curve};
use trures_core::resample::Kernel;
use trures_core::{Axis, Plane};

use crate::cancel::CancelToken;
use crate::checks::{CURVE_LINES, FALLBACK_CURVE_KERNEL, curve_sizes};
use crate::evidence::QuantTesters;
use crate::proportional::ProportionalReport;

/// A side shorter than this has too few samples to descale.
const MIN_CURVE_SIDE: usize = 2;

/// How one proportional candidate fares under the descale fit and the JPEG test.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JointCandidateChecks {
    pub scale: f64,
    pub width: usize,
    pub height: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub joint_score: Option<f32>,
    /// One kernel fitted to both sides; absent when a side cannot be fitted.
    pub descale: Option<JointDescaleFit>,
    /// Both sides' quantization cells reachable from this size; only JPEG input is tested, and
    /// `None` when a side cannot be judged.
    pub jpeg_consistent: Option<bool>,
}

/// The kernel that reconstructs both sides best, on average.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JointDescaleFit {
    pub kernel: String,
    /// Mean of the two sides' reconstruction errors, each a share of that side's detail.
    pub relative_error: f32,
    /// How many times smaller each side's error is than at its neighbouring sizes.
    pub width_dip_ratio: f32,
    pub height_dip_ratio: f32,
}

/// Mean relative descale error of both sides against the scale factor, for one kernel.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct JointDescaleCurve {
    pub kernel: String,
    pub scales: Vec<f64>,
    pub widths: Vec<usize>,
    pub heights: Vec<usize>,
    pub relative_errors: Vec<f32>,
}

/// Fills the checks of `report` for the analyzed `luma`. Returns `false` when `cancel` fired;
/// it is asked between candidates.
pub(crate) fn add_joint_checks(
    report: &mut ProportionalReport,
    luma: &Plane,
    testers: Option<&QuantTesters>,
    cancel: &CancelToken,
) -> bool {
    let sizes = candidate_sizes(report);
    let search = SearchParams {
        refine_fractional: false,
        ..SearchParams::default()
    };
    let fitters = (
        AxisFitter::new(luma, Axis::Horizontal, search.clone()),
        AxisFitter::new(luma, Axis::Vertical, search),
    );
    let mut checks = Vec::with_capacity(sizes.len());
    for (scale, width, height, joint_score) in sizes {
        if cancel.is_cancelled() {
            return false;
        }
        checks.push(JointCandidateChecks {
            scale,
            width,
            height,
            joint_score,
            descale: joint_fit(&fitters, width, height),
            jpeg_consistent: testers.and_then(|testers| jpeg_consistent(testers, width, height)),
        });
    }
    if cancel.is_cancelled() {
        return false;
    }
    let kernel = checks
        .iter()
        .find_map(|candidate| candidate.descale.as_ref())
        .and_then(|fit| fit.kernel.parse().ok())
        .unwrap_or(FALLBACK_CURVE_KERNEL);
    let anchors: Vec<(usize, usize)> = checks.iter().map(|c| (c.width, c.height)).collect();
    report.descale_curve = joint_curve(luma, report.stretch, &anchors, kernel);
    report.checks = checks;
    true
}

/// The proportional source first, then the scan's maxima, each size once.
fn candidate_sizes(report: &ProportionalReport) -> Vec<(f64, usize, usize, Option<f32>)> {
    let source = report.source.map(|source| {
        (
            source.scale,
            source.width,
            source.height,
            source.joint_score,
        )
    });
    let maxima = report
        .candidates
        .iter()
        .map(|c| (c.scale, c.width, c.height, Some(c.joint_score)));
    let mut sizes: Vec<(f64, usize, usize, Option<f32>)> = Vec::new();
    for candidate in source.into_iter().chain(maxima) {
        if !sizes
            .iter()
            .any(|kept| (kept.1, kept.2) == (candidate.1, candidate.2))
        {
            sizes.push(candidate);
        }
    }
    sizes
}

/// Fits every default kernel to both sides and keeps the one with the lowest mean error.
fn joint_fit(
    fitters: &(AxisFitter, AxisFitter),
    width: usize,
    height: usize,
) -> Option<JointDescaleFit> {
    DEFAULT_KERNELS
        .iter()
        .filter_map(|&kernel| {
            let width_fit = fitters.0.fit(width, &[kernel])?;
            let height_fit = fitters.1.fit(height, &[kernel])?;
            Some((kernel, width_fit, height_fit))
        })
        .min_by(|a, b| mean_error(&a.1, &a.2).total_cmp(&mean_error(&b.1, &b.2)))
        .map(|(kernel, width_fit, height_fit)| JointDescaleFit {
            kernel: kernel.to_string(),
            relative_error: mean_error(&width_fit, &height_fit) as f32,
            width_dip_ratio: width_fit.dip_ratio as f32,
            height_dip_ratio: height_fit.dip_ratio as f32,
        })
}

fn mean_error(width: &CandidateFit, height: &CandidateFit) -> f64 {
    (width.relative_error + height.relative_error) / 2.0
}

fn jpeg_consistent(testers: &QuantTesters, width: usize, height: usize) -> Option<bool> {
    let consistent = |axis: Axis, size: usize| {
        testers
            .axis(axis)?
            .assess(size)
            .map(|verdict| verdict.consistent)
    };
    Some(consistent(Axis::Horizontal, width)? && consistent(Axis::Vertical, height)?)
}

/// The error at evenly spread scale factors, plus around every candidate, stepping along the
/// longer source side. Each side is fitted on its own lines, as the per-axis curves are.
fn joint_curve(
    luma: &Plane,
    stretch: f64,
    anchors: &[(usize, usize)],
    kernel: Kernel,
) -> Option<JointDescaleCurve> {
    let (width_len, height_len) = (luma.width(), luma.height());
    let width_is_longer = width_len as f64 / stretch >= height_len as f64;
    let longer_len = if width_is_longer {
        width_len
    } else {
        height_len
    };
    let longer_anchors: Vec<usize> = anchors
        .iter()
        .map(|&(width, height)| if width_is_longer { width } else { height })
        .collect();
    let mut scales = Vec::new();
    let (mut widths, mut heights) = (Vec::new(), Vec::new());
    for longer in curve_sizes(longer_len, &longer_anchors) {
        let scale = if width_is_longer {
            width_len as f64 / (longer as f64 * stretch)
        } else {
            height_len as f64 / longer as f64
        };
        let width = (width_len as f64 / (scale * stretch)).round() as usize;
        let height = (height_len as f64 / scale).round() as usize;
        let fits = |size: usize, length: usize| (MIN_CURVE_SIDE..length).contains(&size);
        if fits(width, width_len) && fits(height, height_len) {
            scales.push(scale);
            widths.push(width);
            heights.push(height);
        }
    }
    if scales.is_empty() {
        return None;
    }
    let width_errors = error_curve(luma, Axis::Horizontal, &widths, kernel, CURVE_LINES);
    let height_errors = error_curve(luma, Axis::Vertical, &heights, kernel, CURVE_LINES);
    let relative_errors = width_errors
        .iter()
        .zip(&height_errors)
        .map(|(width, height)| ((width + height) / 2.0) as f32)
        .collect();
    Some(JointDescaleCurve {
        kernel: kernel.to_string(),
        scales,
        widths,
        heights,
        relative_errors,
    })
}
