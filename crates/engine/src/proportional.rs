//! The aspect-ratio-locked reading of an analysis: which source size one scale factor explains,
//! the joint score along that factor, and (with checks) the descale fit at both sides at once.

use serde::Serialize;
use trures_core::proportional::{resolve, scan};

use crate::joint_checks::{JointCandidateChecks, JointDescaleCurve};
use trures_core::{
    Analysis, Axis, AxisResult, ProportionalCandidate, ProportionalParams, ProportionalScan,
    ProportionalSource, Resolution,
};

/// The proportional reading, as reported. `analysis` keeps the per-axis reading.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProportionalReport {
    /// The source one scale factor explains; absent when the proportional reading found none.
    #[serde(flatten)]
    pub source: Option<ProportionalSource>,
    /// Horizontal upscale factor over the vertical one that was assumed: 1 for square pixels,
    /// `1 / SAR` for a square-pixel source stored anamorphically. Absent when 1.
    #[serde(skip_serializing_if = "is_square")]
    pub stretch: f64,
    /// Strongest maxima of the joint score along the scale factor, strongest first.
    pub candidates: Vec<ProportionalCandidate>,
    /// The joint score at every scanned size, by rising source size. For charts; not serialized.
    #[serde(skip)]
    pub profile: Vec<ProportionalCandidate>,
    /// The source and every candidate checked at both sides; only with checks.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<JointCandidateChecks>,
    /// Mean descale error of both sides along the scale factor; only with checks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub descale_curve: Option<JointDescaleCurve>,
}

fn is_square(stretch: &f64) -> bool {
    *stretch == 1.0
}

/// The proportional report and the source size the verdict uses.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Reading {
    pub report: ProportionalReport,
    pub resolution: Option<Resolution>,
}

/// Reads `analysis` under each aspect hypothesis in `stretches` (see
/// [`ProportionalReport::stretch`]) and keeps the one that explains it best: a proportional
/// source over a per-axis one, then the stronger joint score.
pub(crate) fn read(
    analysis: &Analysis,
    stretches: &[f64],
    params: &ProportionalParams,
    mut descale_confirms: impl FnMut(Axis, usize) -> bool,
) -> Reading {
    let mut best: Option<Reading> = None;
    for &stretch in stretches {
        let scan = scan(&analysis.width, &analysis.height, stretch);
        let resolution = resolve(analysis, &scan, params, &mut descale_confirms);
        let candidate = reading(scan, resolution);
        // Ties keep the earlier hypothesis, so square pixels win unless the display aspect
        // explains the frame better.
        if best.as_ref().is_none_or(|kept| outranks(&candidate, kept)) {
            best = Some(candidate);
        }
    }
    best.unwrap_or_else(|| reading(scan(&analysis.width, &analysis.height, 1.0), None))
}

fn reading(scan: ProportionalScan, resolution: Option<Resolution>) -> Reading {
    let source = match resolution {
        Some(Resolution::Proportional(source)) => Some(source),
        _ => None,
    };
    Reading {
        report: ProportionalReport {
            source,
            stretch: scan.stretch,
            candidates: scan.candidates,
            profile: scan.profile,
            checks: Vec::new(),
            descale_curve: None,
        },
        resolution,
    }
}

/// Proportional sources beat per-axis ones, which beat none; among proportional sources the
/// stronger joint score wins.
fn outranks(challenger: &Reading, kept: &Reading) -> bool {
    let tier = |reading: &Reading| match reading.resolution {
        Some(Resolution::Proportional(_)) => 2,
        Some(Resolution::PerAxis { .. }) => 1,
        None => 0,
    };
    let joint = |reading: &Reading| match reading.resolution {
        Some(Resolution::Proportional(source)) => source.joint_score.unwrap_or(f32::MIN),
        _ => f32::MIN,
    };
    (tier(challenger), joint(challenger)) > (tier(kept), joint(kept))
}

/// Aspect hypotheses for a frame with sample aspect ratio `sar` (`"num:den"`, as ffprobe
/// states it): the stored pixel aspect always, and the display aspect too when the pixels are
/// not square.
pub(crate) fn stretches_for(sar: Option<&str>) -> Vec<f64> {
    const SQUARE: f64 = 1.0;
    let ratio = sar.and_then(|text| {
        let (numerator, denominator) = text.split_once(':')?;
        let numerator: f64 = numerator.trim().parse().ok()?;
        let denominator: f64 = denominator.trim().parse().ok()?;
        let ratio = numerator / denominator;
        (ratio.is_finite() && ratio > 0.0 && ratio != SQUARE).then_some(ratio)
    });
    match ratio {
        Some(ratio) => vec![SQUARE, SQUARE / ratio],
        None => vec![SQUARE],
    }
}

/// The source size along `axis` that `resolution` reports as upscaled, if any.
pub(crate) fn upscaled_size(
    resolution: Option<&Resolution>,
    axis: &AxisResult,
    which: Axis,
) -> Option<usize> {
    let (width, height) = resolution?.size();
    let size = match which {
        Axis::Horizontal => width,
        Axis::Vertical => height,
    };
    (size < axis.length).then_some(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_or_unknown_pixels_give_one_hypothesis() {
        assert_eq!(stretches_for(None), [1.0]);
        assert_eq!(stretches_for(Some("1:1")), [1.0]);
        assert_eq!(stretches_for(Some("0:1")), [1.0]);
        assert_eq!(stretches_for(Some("garbage")), [1.0]);
    }

    #[test]
    fn anamorphic_pixels_add_the_display_hypothesis() {
        let stretches = stretches_for(Some("4:3"));
        assert_eq!(stretches.len(), 2);
        assert_eq!(stretches[0], 1.0);
        assert!((stretches[1] - 0.75).abs() < 1e-12);
    }
}
