//! The still-image pipeline: detection, JPEG refinement, confirmation and the proportional
//! reading of one decoded luma plane.

use trures_core::PairedDetector;
use trures_core::detect::analyze_plane;
use trures_core::quant_consistency::{QuantTable, is_comb_harmonic};
use trures_core::{
    Analysis, Axis, AxisResult, BarTolerance, DetectorParams, Letterbox, Plane, Resolution,
    content_rect_with,
};

use crate::evidence::{
    AxisEvidence, AxisFlags, QuantTesters, SourceEvidence, Verifications, confirm_sizes,
    confirm_sources, refine_with_quantization,
};
use crate::proportional::{self, Reading, upscaled_size};
use crate::verdict::Verdict;

/// A still's verdict with what it rests on.
#[derive(Debug, Clone)]
pub struct StillReading {
    /// Analysis of the picture inside any black bars.
    pub analysis: Analysis,
    pub verdict: Verdict,
    pub evidence: Option<SourceEvidence>,
    /// Bars cropped before analysis. Sizes in `verdict` and `evidence` describe the content
    /// inside them; `analysis` holds its lengths.
    pub letterbox: Option<Letterbox>,
}

/// Analyzes one still the way the engine does: crops black bars, then runs the detector, the
/// JPEG quantization refinement and the confirmation steps.
///
/// `block_codec` marks luma decoded from a block codec (JPEG). `jpeg_table` is that file's luma
/// quantization table and `luma` must then be the decoder's Y plane; it is ignored when bars are
/// cropped, since cropping moves the 8x8 grid.
pub fn analyze(
    luma: &Plane,
    block_codec: bool,
    jpeg_table: Option<&QuantTable>,
    params: &DetectorParams,
) -> StillReading {
    let content = content_rect_with(luma, BarTolerance::IMAGE);
    let letterbox = Letterbox::of(luma.width(), luma.height(), content);
    let cropped = letterbox.is_some().then(|| luma.cropped(content));
    let luma = cropped.as_ref().unwrap_or(luma);
    let testers = jpeg_table
        .filter(|_| letterbox.is_none())
        .map(|table| QuantTesters::new(luma, table));
    let still = analyze_still(
        luma,
        block_codec,
        testers.as_ref(),
        params,
        StillChecks::default(),
        CrossCheck::Skip,
    );
    let verdict = Verdict::of_still(
        &still.analysis,
        Some(&still.reading.report),
        still
            .reading
            .resolution
            .map(|resolution| resolution.basis()),
        still.evidence.as_ref(),
    );
    StillReading {
        analysis: still.analysis,
        verdict,
        evidence: still.evidence,
        letterbox,
    }
}

/// Optional steps run after detection on a still image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StillChecks {
    /// On a JPEG, test whether harmonic source sizes explain the quantized coefficients and let
    /// that override the detector's choice.
    pub quant_consistency: bool,
    /// Descale (and, on JPEG, quantization) evidence for the final size.
    pub confirm_sources: bool,
}

impl Default for StillChecks {
    fn default() -> Self {
        Self {
            quant_consistency: true,
            confirm_sources: true,
        }
    }
}

/// Whether the other mirror statistic scores the image too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossCheck {
    Skip,
    Run,
}

pub struct StillOutcome {
    pub analysis: Analysis,
    pub reading: Reading,
    /// The other statistic's analysis; only with [`CrossCheck::Run`].
    pub companion: Option<Analysis>,
    pub evidence: Option<SourceEvidence>,
    pub detector: DetectorParams,
}

/// Detection plus the JPEG refinement, the proportional reading and the confirmation of the
/// reported size.
pub fn analyze_still(
    luma: &Plane,
    block_codec: bool,
    testers: Option<&QuantTesters>,
    params: &DetectorParams,
    checks: StillChecks,
    cross_check: CrossCheck,
) -> StillOutcome {
    // A block codec's grid is known from the container, so the detector need not infer it.
    let detector = params.for_input(block_codec.into());
    let (mut analysis, companion) = match cross_check {
        CrossCheck::Skip => (analyze_plane(luma, detector.clone()), None),
        CrossCheck::Run => {
            let mut paired = PairedDetector::new(luma.width(), luma.height(), detector.clone());
            paired
                .add_frame(luma)
                .expect("dimensions match by construction");
            let analysis_of = |detector: &trures_core::Detector| {
                detector
                    .analysis()
                    .expect("one frame was added by construction")
            };
            let companion = paired.companion().expect("a full pair has a companion");
            (analysis_of(paired.primary()), Some(analysis_of(companion)))
        }
    };
    let quant_consistent = testers.map_or_else(AxisFlags::default, |testers| {
        refine_with_quantization(testers, &mut analysis, &detector)
    });
    let verifications = Verifications::new(luma);
    let mut evidence = checks
        .confirm_sources
        .then(|| confirm_sources(&verifications, &analysis, quant_consistent, block_codec))
        .flatten();
    // Codec files keep their unconfirmed peaks: block-grid harmonics there are judged by the
    // quantization check, and the descale fit says little about them.
    if !block_codec && let Some(found) = evidence.as_mut() {
        reject_unconfirmed_on_sharp_axes(&mut analysis, found);
    }
    let mut reading = proportional::read(
        &analysis,
        &[SQUARE_PIXELS],
        &detector.proportional,
        |axis, size| {
            // On a codec file the descale fit backs grid harmonics for natives too.
            let length = match axis {
                Axis::Horizontal => luma.width(),
                Axis::Vertical => luma.height(),
            };
            checks.confirm_sources
                && !(block_codec && is_comb_harmonic(size, length))
                && verifications.confirms(axis, size)
        },
    );
    if checks.confirm_sources {
        // The refinement already judged each axis's own size; other sizes are tested here.
        let quant_consistent_at = |axis: Axis, size: usize| {
            let (result, refined_consistent) = match axis {
                Axis::Horizontal => (&analysis.width, quant_consistent.width),
                Axis::Vertical => (&analysis.height, quant_consistent.height),
            };
            if result.best.as_ref().is_some_and(|best| best.size == size) {
                return refined_consistent;
            }
            testers
                .and_then(|testers| testers.axis(axis))
                .and_then(|tester| tester.assess(size))
                .is_some_and(|verdict| verdict.consistent)
        };
        evidence = confirm_resolution(
            &verifications,
            &analysis,
            reading.resolution.as_ref(),
            evidence.as_ref(),
            quant_consistent_at,
            block_codec,
        );
        if !block_codec {
            reject_unconfirmed_sharp_inference(&analysis, &mut reading, &mut evidence);
        }
    }
    StillOutcome {
        analysis,
        reading,
        companion,
        evidence,
        detector,
    }
}

/// Stills store square pixels.
const SQUARE_PIXELS: f64 = 1.0;

/// Evidence for the reported size, reusing what was gathered for the per-axis sizes.
fn confirm_resolution(
    verifications: &Verifications,
    analysis: &Analysis,
    resolution: Option<&Resolution>,
    per_axis: Option<&SourceEvidence>,
    quant_consistent: impl Fn(Axis, usize) -> bool,
    block_codec: bool,
) -> Option<SourceEvidence> {
    let sizes = (
        upscaled_size(resolution, &analysis.width, Axis::Horizontal),
        upscaled_size(resolution, &analysis.height, Axis::Vertical),
    );
    let known = |axis: Axis, size: Option<usize>| -> Option<AxisEvidence> {
        let found = per_axis?;
        let slot = match axis {
            Axis::Horizontal => &found.width,
            Axis::Vertical => &found.height,
        };
        slot.clone().filter(|evidence| Some(evidence.size) == size)
    };
    let (known_width, known_height) = (
        known(Axis::Horizontal, sizes.0),
        known(Axis::Vertical, sizes.1),
    );
    let still_needed =
        |size: Option<usize>, known: &Option<AxisEvidence>| size.filter(|_| known.is_none());
    let gathered = confirm_sizes(
        verifications,
        analysis,
        (
            still_needed(sizes.0, &known_width),
            still_needed(sizes.1, &known_height),
        ),
        quant_consistent,
        block_codec,
    );
    let width = known_width.or_else(|| gathered.as_ref()?.width.clone());
    let height = known_height.or_else(|| gathered.as_ref()?.height.clone());
    (width.is_some() || height.is_some()).then_some(SourceEvidence { width, height })
}

/// An axis whose size only follows from the aspect ratio, or from the joint score, cannot be
/// pixel-sharp without the descale fit backing it (see [`reject_unconfirmed_on_sharp_axes`]).
/// An inferred axis falls back to its native size, keeping the other axis's own finding; a
/// joint-only source is dropped.
fn reject_unconfirmed_sharp_inference(
    analysis: &Analysis,
    reading: &mut Reading,
    evidence: &mut Option<SourceEvidence>,
) {
    let (Some(Resolution::Proportional(source)), Some(found)) =
        (reading.resolution, evidence.as_mut())
    else {
        return;
    };
    // A size the axis found itself was already judged by `reject_unconfirmed_on_sharp_axes`.
    let rejected = |axis: &AxisResult, size: usize, slot: &Option<AxisEvidence>| {
        axis.best.as_ref().is_none_or(|best| best.size != size)
            && axis.is_pixel_sharp()
            && slot.as_ref().is_some_and(|found| !found.is_confirmed())
    };
    let width_rejected = rejected(&analysis.width, source.width, &found.width);
    let height_rejected = rejected(&analysis.height, source.height, &found.height);
    if !width_rejected && !height_rejected {
        return;
    }
    let own_size = |axis: &AxisResult| {
        axis.best
            .as_ref()
            .map(|best| best.size)
            .filter(|&size| size < axis.length)
    };
    let (own_width, own_height) = (own_size(&analysis.width), own_size(&analysis.height));
    reading.report.source = None;
    let keeps_own_size = |rejected: bool, own: Option<usize>| !rejected && own.is_some();
    if source.inferred.is_some()
        && (keeps_own_size(width_rejected, own_width)
            || keeps_own_size(height_rejected, own_height))
    {
        found.width = found.width.take().filter(|_| !width_rejected);
        found.height = found.height.take().filter(|_| !height_rejected);
        let kept = |rejected: bool, own: Option<usize>, length: usize| {
            own.filter(|_| !rejected).unwrap_or(length)
        };
        reading.resolution = Some(Resolution::PerAxis {
            width: kept(width_rejected, own_width, analysis.width.length),
            height: kept(height_rejected, own_height, analysis.height.length),
        });
    } else {
        *evidence = None;
        reading.resolution = None;
    }
}

/// A mirror peak on a pixel-sharp axis that the descale fit does not back is a false alarm: a
/// smooth upscale cannot leave edges that sharp, and periodic UI content (character pitch, line
/// pitch) produces mirror peaks that no resampling explains.
fn reject_unconfirmed_on_sharp_axes(analysis: &mut Analysis, evidence: &mut SourceEvidence) {
    for (axis, slot) in [
        (&mut analysis.width, &mut evidence.width),
        (&mut analysis.height, &mut evidence.height),
    ] {
        if axis.is_pixel_sharp() && slot.as_ref().is_some_and(|found| !found.is_confirmed()) {
            axis.discard_best();
            *slot = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use trures_core::detect::{Candidate, Decision};
    use trures_core::resample::{Kernel, resize};
    use trures_core::synth::natural_field;

    use super::*;
    use crate::evidence::EvidenceBasis;

    const TEST_IMAGE_SIDE: usize = 192;
    const SOURCE_SIZE: (usize, usize) = (320, 240);
    const UPSCALED_SIZE: (usize, usize) = (480, 360);
    const FIELD_SLOPE: f32 = 2.0;

    #[test]
    fn a_clean_upscale_is_confirmed_by_the_descale_fit() {
        let source = natural_field(SOURCE_SIZE.0, SOURCE_SIZE.1, FIELD_SLOPE, 11);
        let upscaled = resize(
            &source,
            UPSCALED_SIZE.0,
            UPSCALED_SIZE.1,
            Kernel::CATMULL_ROM,
        );

        let still = analyze(&upscaled, false, None, &DetectorParams::default());

        assert_eq!(
            still.verdict,
            Verdict::Upscaled {
                width: SOURCE_SIZE.0,
                height: SOURCE_SIZE.1
            }
        );
        let evidence = still.evidence.expect("a confirmed size carries evidence");
        let width = evidence.width.expect("width evidence");
        assert_eq!(width.basis, EvidenceBasis::Descale);
        assert!(width.kernel.is_some());
        assert!(still.letterbox.is_none());
    }

    #[test]
    fn a_native_field_is_not_upscaled() {
        let native = natural_field(UPSCALED_SIZE.0, UPSCALED_SIZE.1, FIELD_SLOPE, 12);

        let still = analyze(&native, false, None, &DetectorParams::default());

        assert!(
            !matches!(still.verdict, Verdict::Upscaled { .. }),
            "{:?}",
            still.verdict
        );
    }

    const FLAGGED_SIZE: usize = 128;
    const SHARP_EDGES: f32 = 2.5;
    const SOFT_EDGES: f32 = 1.5;
    const FLAT_GRAPHICS: f32 = 0.9;

    fn flagged_analysis(edge_sharpness: f32) -> Analysis {
        let field = trures_core::synth::natural_field(TEST_IMAGE_SIDE, TEST_IMAGE_SIDE, 2.0, 3);
        let mut analysis = analyze_plane(&field, DetectorParams::default());
        for axis in [&mut analysis.width, &mut analysis.height] {
            axis.best = Some(Candidate {
                size: FLAGGED_SIZE,
                score: 10.0,
                block_aligned: false,
            });
            axis.decision = Some(Decision::Mirror);
            axis.edge_sharpness = edge_sharpness;
            axis.flat_share = FLAT_GRAPHICS;
        }
        analysis
    }

    fn evidence_with(basis: EvidenceBasis) -> Option<AxisEvidence> {
        Some(AxisEvidence {
            size: FLAGGED_SIZE,
            basis,
            kernel: None,
            refined_size: None,
        })
    }

    #[test]
    fn an_unconfirmed_peak_on_pixel_sharp_axes_is_discarded() {
        let mut analysis = flagged_analysis(SHARP_EDGES);
        let mut evidence = SourceEvidence {
            width: evidence_with(EvidenceBasis::Unconfirmed),
            height: evidence_with(EvidenceBasis::Descale),
        };
        reject_unconfirmed_on_sharp_axes(&mut analysis, &mut evidence);
        assert_eq!(analysis.width.best, None);
        assert_eq!(analysis.width.decision, None);
        assert_eq!(evidence.width, None);
        assert!(analysis.height.best.is_some(), "a confirmed peak survives");
        assert!(evidence.height.is_some());
    }

    #[test]
    fn an_unconfirmed_peak_on_soft_axes_is_kept() {
        let mut analysis = flagged_analysis(SOFT_EDGES);
        let mut evidence = SourceEvidence {
            width: evidence_with(EvidenceBasis::Unconfirmed),
            height: evidence_with(EvidenceBasis::Unconfirmed),
        };
        reject_unconfirmed_on_sharp_axes(&mut analysis, &mut evidence);
        assert!(analysis.width.best.is_some() && analysis.height.best.is_some());
        assert!(evidence.width.is_some() && evidence.height.is_some());
    }
}
