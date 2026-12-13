//! Independent confirmation of a detected source size: a least-squares descale that reconstructs
//! the image, or, on JPEG, quantization cells an upscale of that size can reach.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::fmt;

use serde::Serialize;
use trures_core::descale::{
    AxisVerification, DEFAULT_KERNELS, SearchParams, verify_height, verify_width,
};
use trures_core::quant_consistency::{
    ConsistencyParams, QuantConsistency, QuantTable, current_size, harmonic_sizes_to_test,
    is_comb_harmonic, refine_axis, to_code_domain,
};
use trures_core::{Analysis, Axis, AxisResult, DetectorParams, Plane};

/// Smallest difference between the refined and the integer size worth reporting.
const REFINED_SIZE_MIN_DELTA: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceBasis {
    /// An upscale of this size reaches the JPEG's quantization cells.
    QuantConsistency,
    /// Descaling to this size and upscaling again reproduces the image.
    Descale,
    /// Neither check supports the size (or, on a codec comb harmonic, neither can be trusted).
    Unconfirmed,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AxisEvidence {
    pub size: usize,
    pub basis: EvidenceBasis,
    /// Kernel of the descale fit; only reported for confirmed, non-JPEG input.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernel: Option<String>,
    /// Fractional size with the lowest descale error, when it differs from `size` noticeably.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refined_size: Option<f64>,
}

impl fmt::Display for EvidenceBasis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QuantConsistency => f.write_str("quantization cells reachable"),
            Self::Descale => f.write_str("descale confirmed"),
            Self::Unconfirmed => f.write_str("unconfirmed"),
        }
    }
}

impl AxisEvidence {
    /// e.g. `1280: descale confirmed (bicubic_b0_c0.5, refined 1279.62)`.
    pub fn describe(&self) -> String {
        let details: Vec<String> = self
            .kernel
            .iter()
            .cloned()
            .chain(self.refined_size.map(|size| format!("refined {size:.2}")))
            .collect();
        let details = if details.is_empty() {
            String::new()
        } else {
            format!(" ({})", details.join(", "))
        };
        format!("{}: {}{details}", self.size, self.basis)
    }

    pub(crate) fn is_confirmed(&self) -> bool {
        self.basis != EvidenceBasis::Unconfirmed
    }
}

/// Evidence for the upscaled axes of one still image; an axis that is not upscaled is `None`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SourceEvidence {
    pub width: Option<AxisEvidence>,
    pub height: Option<AxisEvidence>,
}

impl SourceEvidence {
    pub(crate) fn is_confirmed(&self) -> bool {
        [&self.width, &self.height]
            .into_iter()
            .flatten()
            .all(AxisEvidence::is_confirmed)
    }

    /// One line for text reports, e.g. `width 1280: descale confirmed; height 720: unconfirmed`.
    pub fn summary(&self) -> String {
        [("width", &self.width), ("height", &self.height)]
            .into_iter()
            .filter_map(|(name, axis)| {
                axis.as_ref()
                    .map(|axis| format!("{name} {}", axis.describe()))
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    pub fn axes(&self) -> impl Iterator<Item = &AxisEvidence> {
        [&self.width, &self.height].into_iter().flatten()
    }
}

/// Which axes the quantization test found consistent at their final size.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AxisFlags {
    pub width: bool,
    pub height: bool,
}

/// The quantization testers of one JPEG, built on first use. Setup is the costly part, so an
/// axis nothing asks about never gets one, and what a tester has computed is kept for whoever
/// asks next (the refinement, then the per-candidate checks).
pub(crate) struct QuantTesters<'a> {
    luma: &'a Plane,
    table: &'a QuantTable,
    codes: OnceCell<Plane>,
    width: OnceCell<Option<QuantConsistency>>,
    height: OnceCell<Option<QuantConsistency>>,
}

impl<'a> QuantTesters<'a> {
    pub(crate) fn new(luma: &'a Plane, table: &'a QuantTable) -> Self {
        Self {
            luma,
            table,
            codes: OnceCell::new(),
            width: OnceCell::new(),
            height: OnceCell::new(),
        }
    }

    /// `None` when the axis is too short or the cross axis holds no whole block.
    pub(crate) fn axis(&self, axis: Axis) -> Option<&QuantConsistency> {
        let slot = match axis {
            Axis::Horizontal => &self.width,
            Axis::Vertical => &self.height,
        };
        slot.get_or_init(|| {
            QuantConsistency::new(
                self.codes.get_or_init(|| to_code_domain(self.luma)),
                self.table,
                axis,
                ConsistencyParams::default(),
            )
        })
        .as_ref()
    }
}

/// Runs the JPEG quantization refinement on both axes, rewriting `analysis` where it decides.
pub(crate) fn refine_with_quantization(
    testers: &QuantTesters,
    analysis: &mut Analysis,
    detector: &DetectorParams,
) -> AxisFlags {
    let refine = |axis: Axis, result: &mut AxisResult| {
        let has_candidates =
            current_size(result).is_some() || !harmonic_sizes_to_test(result, detector).is_empty();
        has_candidates
            && testers
                .axis(axis)
                .and_then(|tester| refine_axis(result, tester, detector))
                .is_some()
    };
    AxisFlags {
        width: refine(Axis::Horizontal, &mut analysis.width),
        height: refine(Axis::Vertical, &mut analysis.height),
    }
}

/// Descale verifications of one plane, kept by axis and size: a size the detector asks about to
/// decide the reading is asked about again to report it, and the fit is the costly part.
pub(crate) struct Verifications<'a> {
    luma: &'a Plane,
    search: SearchParams,
    cache: RefCell<HashMap<(Axis, usize), Option<AxisVerification>>>,
}

impl<'a> Verifications<'a> {
    pub(crate) fn new(luma: &'a Plane) -> Self {
        Self {
            luma,
            search: SearchParams::default(),
            cache: RefCell::default(),
        }
    }

    pub(crate) fn of(&self, axis: Axis, size: usize) -> Option<AxisVerification> {
        self.cache
            .borrow_mut()
            .entry((axis, size))
            .or_insert_with(|| match axis {
                Axis::Horizontal => verify_width(self.luma, size, &DEFAULT_KERNELS, &self.search),
                Axis::Vertical => verify_height(self.luma, size, &DEFAULT_KERNELS, &self.search),
            })
            .clone()
    }

    pub(crate) fn confirms(&self, axis: Axis, size: usize) -> bool {
        self.of(axis, size)
            .is_some_and(|verification| verification.confirmed)
    }
}

/// Gathers evidence for the axes the detector found upscaled; `None` when nothing is upscaled.
pub(crate) fn confirm_sources(
    verifications: &Verifications,
    analysis: &Analysis,
    quant_consistent: AxisFlags,
    block_codec: bool,
) -> Option<SourceEvidence> {
    let found = |axis: &AxisResult| axis.best.as_ref().map(|best| best.size);
    confirm_sizes(
        verifications,
        analysis,
        (found(&analysis.width), found(&analysis.height)),
        |axis, _| match axis {
            Axis::Horizontal => quant_consistent.width,
            Axis::Vertical => quant_consistent.height,
        },
        block_codec,
    )
}

/// Gathers evidence for source `sizes` (an axis's `None` or full length means not upscaled);
/// `None` when nothing is upscaled. `quant_consistent(axis, size)` tells whether a JPEG's
/// quantization cells are reachable from that size.
pub(crate) fn confirm_sizes(
    verifications: &Verifications,
    analysis: &Analysis,
    sizes: (Option<usize>, Option<usize>),
    quant_consistent: impl Fn(Axis, usize) -> bool,
    block_codec: bool,
) -> Option<SourceEvidence> {
    let upscaled = |size: Option<usize>, axis: &AxisResult| size.filter(|&size| size < axis.length);
    let (width, height) = (
        upscaled(sizes.0, &analysis.width),
        upscaled(sizes.1, &analysis.height),
    );
    if width.is_none() && height.is_none() {
        return None;
    }
    let evidence = |axis: Axis, size: Option<usize>, length: usize| {
        let size = size?;
        Some(axis_evidence(
            size,
            length,
            quant_consistent(axis, size),
            block_codec,
            |size| verifications.of(axis, size),
        ))
    };
    Some(SourceEvidence {
        width: evidence(Axis::Horizontal, width, analysis.width.length),
        height: evidence(Axis::Vertical, height, analysis.height.length),
    })
}

fn axis_evidence(
    size: usize,
    length: usize,
    quant_consistent: bool,
    block_codec: bool,
    verify: impl FnOnce(usize) -> Option<AxisVerification>,
) -> AxisEvidence {
    let evidence = |basis, verification: Option<&AxisVerification>| AxisEvidence {
        size,
        basis,
        kernel: (basis == EvidenceBasis::Descale && !block_codec)
            .then(|| verification.map(|v| v.best_kernel.to_string()))
            .flatten(),
        refined_size: verification
            .and_then(|v| v.refined_size)
            .filter(|refined| (refined - size as f64).abs() > REFINED_SIZE_MIN_DELTA),
    };
    if quant_consistent {
        return evidence(EvidenceBasis::QuantConsistency, None);
    }
    if block_codec && is_comb_harmonic(size, length) {
        return evidence(EvidenceBasis::Unconfirmed, None);
    }
    let verification = verify(size);
    let basis = if verification.as_ref().is_some_and(|v| v.confirmed) {
        EvidenceBasis::Descale
    } else {
        EvidenceBasis::Unconfirmed
    };
    evidence(basis, verification.as_ref())
}
