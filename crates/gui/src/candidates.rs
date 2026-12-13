//! The source sizes offered as one-click choices for the downscale test.

use trures_core::resample::Kernel;
use trures_core::{Analysis, AxisResult, Basis};
use trures_engine::{Checks, FileReport, ProportionalReport};

/// Sizes taken from each axis, after the suggestion.
const SIZES_PER_AXIS: usize = 3;
/// How far, relative to the frame's aspect ratio, a size on the other axis may stray from the
/// aspect-preserving one and still be paired with it.
const ASPECT_TOLERANCE: f32 = 0.02;
const MAX_CHIPS: usize = 6;
/// Sizes this close on both sides, relative to the first, are one candidate and its rounding
/// skirts, not another source size.
const NEAR_DUPLICATE_FRACTION: f32 = 0.02;

pub(crate) type Size = (usize, usize);

/// Candidate sizes of one axis: the suggestion first, then the rest by mirror score. The current
/// size is not a candidate.
fn axis_sizes(axis: &AxisResult, checks: Option<&[usize]>) -> Vec<usize> {
    let suggested = axis.best.as_ref().map(|best| best.size);
    let mut scored: Vec<(usize, f32)> = match checks {
        Some(sizes) => sizes
            .iter()
            .map(|&size| (size, axis.score_near(size).unwrap_or(f32::MIN)))
            .collect(),
        None => axis
            .candidates
            .iter()
            .map(|candidate| (candidate.size, candidate.score))
            .collect(),
    };
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut sizes: Vec<usize> = suggested.into_iter().collect();
    for (size, _) in scored {
        if size != axis.length && !sizes.contains(&size) {
            sizes.push(size);
        }
    }
    sizes.truncate(SIZES_PER_AXIS + usize::from(suggested.is_some()));
    sizes
}

/// The source size the verdict reports under the proportional reading, if that is the one that
/// decided.
pub(crate) fn proportional_source(report: &FileReport) -> Option<Size> {
    let source = report.proportional.as_ref()?.source?;
    (report.verdict_basis == Some(Basis::Proportional)).then_some((source.width, source.height))
}

/// The source sizes of the proportional reading's maxima, the reported one first.
pub(crate) fn proportional_sizes(report: &FileReport) -> Vec<Size> {
    let Some(proportional) = report.proportional.as_ref() else {
        return Vec::new();
    };
    distinct_sizes(
        proportional_source(report)
            .into_iter()
            .chain(candidate_sizes(proportional)),
    )
}

/// Both sides of `a` are within [`NEAR_DUPLICATE_FRACTION`] of `b`'s.
fn nearly_same(a: Size, b: Size) -> bool {
    let close = |x: usize, y: usize| x.abs_diff(y) as f32 <= NEAR_DUPLICATE_FRACTION * y as f32;
    close(a.0, b.0) && close(a.1, b.1)
}

/// `sizes` in order, without any nearly the same as one kept.
fn distinct_sizes(sizes: impl Iterator<Item = Size>) -> Vec<Size> {
    let mut kept: Vec<Size> = Vec::new();
    for size in sizes {
        if !kept.iter().any(|&other| nearly_same(size, other)) {
            kept.push(size);
        }
    }
    kept
}

fn candidate_sizes(proportional: &ProportionalReport) -> impl Iterator<Item = Size> {
    proportional
        .candidates
        .iter()
        .map(|candidate| (candidate.width, candidate.height))
}

/// The source size the detector found: the proportional one when that reading decided, else
/// what each axis found on its own.
pub(crate) fn suggestion(analysis: &Analysis, proportional: Option<Size>) -> Option<Size> {
    let (width, height) = (&analysis.width, &analysis.height);
    proportional.or_else(|| {
        (width.best.is_some() || height.best.is_some()).then(|| {
            (
                width.best.as_ref().map_or(width.length, |best| best.size),
                height.best.as_ref().map_or(height.length, |best| best.size),
            )
        })
    })
}

/// Width and height pairs to try: the suggestion first, then the proportional candidates, then
/// each axis's other candidates matched with the other axis's candidate of about the same aspect
/// ratio, or with the size that keeps the aspect ratio.
pub(crate) fn candidate_chips(
    analysis: &Analysis,
    suggested: Option<Size>,
    proportional: &[Size],
    checks: Option<&Checks>,
) -> Vec<Size> {
    let (width, height) = (&analysis.width, &analysis.height);
    let widths = axis_sizes(
        width,
        checks.map(|c| sizes_of(&c.width.candidates)).as_deref(),
    );
    let heights = axis_sizes(
        height,
        checks.map(|c| sizes_of(&c.height.candidates)).as_deref(),
    );
    let aspect = height.length as f32 / width.length.max(1) as f32;
    let paired_height = |width_size: usize| {
        let wanted = width_size as f32 * aspect;
        heights
            .iter()
            .copied()
            .find(|&size| (size as f32 / wanted - 1.0).abs() <= ASPECT_TOLERANCE)
            .unwrap_or_else(|| wanted.round() as usize)
    };
    let paired_width = |height_size: usize| {
        let wanted = height_size as f32 / aspect;
        widths
            .iter()
            .copied()
            .find(|&size| (size as f32 / wanted - 1.0).abs() <= ASPECT_TOLERANCE)
            .unwrap_or_else(|| wanted.round() as usize)
    };

    let mut chips: Vec<Size> = Vec::new();
    let ordered = suggested
        .into_iter()
        .chain(proportional.iter().copied())
        .chain(widths.iter().map(|&size| (size, paired_height(size))))
        .chain(heights.iter().map(|&size| (paired_width(size), size)));
    for chip in ordered {
        if chip != (width.length, height.length)
            && !chips.iter().any(|&kept| nearly_same(chip, kept))
        {
            chips.push(chip);
        }
    }
    chips.truncate(MAX_CHIPS);
    chips
}

fn sizes_of(candidates: &[trures_engine::CandidateChecks]) -> Vec<usize> {
    candidates.iter().map(|candidate| candidate.size).collect()
}

/// A labelled kernel in [`KERNEL_GROUPS`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct KernelChoice {
    pub(crate) label: &'static str,
    pub(crate) kernel: Kernel,
}

/// Kernels that belong together in a picker.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KernelGroup {
    pub(crate) label: &'static str,
    pub(crate) kernels: &'static [KernelChoice],
}

const fn choice(label: &'static str, kernel: Kernel) -> KernelChoice {
    KernelChoice { label, kernel }
}

/// Every selectable kernel, grouped for display.
pub(crate) const KERNEL_GROUPS: [KernelGroup; 4] = [
    KernelGroup {
        label: "Basic",
        kernels: &[
            choice("Point", Kernel::Point),
            choice("Area", Kernel::Area),
            choice("Bilinear", Kernel::Bilinear),
        ],
    },
    KernelGroup {
        label: "Bicubic",
        kernels: &[
            choice("Mitchell", Kernel::MITCHELL),
            choice("Catmull-Rom", Kernel::CATMULL_ROM),
            choice("B-spline (soft)", Kernel::B_SPLINE),
            choice("Hermite", Kernel::HERMITE),
            choice("Sharp", Kernel::SHARP),
            choice("Robidoux", Kernel::ROBIDOUX),
        ],
    },
    KernelGroup {
        label: "Spline",
        kernels: &[
            choice("Spline16", Kernel::Spline16),
            choice("Spline36", Kernel::Spline36),
            choice("Spline64", Kernel::Spline64),
        ],
    },
    KernelGroup {
        label: "Sinc",
        kernels: &[
            choice("Lanczos2", Kernel::Lanczos { taps: 2 }),
            choice("Lanczos3", Kernel::LANCZOS3),
            choice("Lanczos4", Kernel::Lanczos { taps: 4 }),
            choice("Blackman", Kernel::Blackman),
            choice("Sinc", Kernel::Sinc),
            choice("Gauss", Kernel::Gauss),
        ],
    },
];

/// The picker's name for `kernel`, or its stable name when it is not one of the offered ones.
pub(crate) fn kernel_label(kernel: Kernel) -> String {
    KERNEL_GROUPS
        .iter()
        .flat_map(|group| group.kernels)
        .find(|choice| choice.kernel == kernel)
        .map_or_else(|| kernel.to_string(), |choice| choice.label.to_owned())
}

#[cfg(test)]
mod tests {
    use trures_core::{Axis, Candidate, Decision};

    use super::*;

    fn axis(length: usize, best: Option<usize>, candidates: &[(usize, f32)]) -> AxisResult {
        let candidates: Vec<Candidate> = candidates
            .iter()
            .map(|&(size, score)| Candidate {
                size,
                score,
                block_aligned: false,
            })
            .collect();
        AxisResult {
            axis: Axis::Horizontal,
            length,
            best: best.and_then(|size| candidates.iter().find(|c| c.size == size).cloned()),
            decision: best.map(|_| Decision::Mirror),
            candidates,
            block_comb: false,
            evaluable: true,
            effective_detail: length,
            edge_sharpness: 0.0,
            flat_share: 0.0,
            detail_sufficient: true,
            first_index: 0,
            scores: Vec::new(),
            power_profile_log10: Vec::new(),
        }
    }

    fn analysis(width: AxisResult, height: AxisResult) -> Analysis {
        Analysis {
            width,
            height,
            frames: 1,
        }
    }

    fn chips(result: &Analysis, proportional: &[Size]) -> Vec<Size> {
        let suggested = suggestion(result, proportional.first().copied());
        candidate_chips(result, suggested, proportional, None)
    }

    #[test]
    fn the_suggestion_comes_first_and_the_current_size_never_appears() {
        let result = analysis(
            axis(1920, Some(1280), &[(960, 40.0), (1280, 30.0), (1920, 90.0)]),
            axis(1080, Some(720), &[(720, 30.0), (540, 20.0)]),
        );
        let chips = chips(&result, &[]);
        assert_eq!(chips[0], (1280, 720));
        assert!(chips.contains(&(960, 540)));
        assert!(chips.iter().all(|&chip| chip != (1920, 1080)));
        assert_eq!(chips.iter().filter(|&&chip| chip == (1280, 720)).count(), 1);
    }

    #[test]
    fn a_size_without_a_partner_on_the_other_axis_keeps_the_aspect_ratio() {
        let result = analysis(axis(1920, None, &[(960, 40.0)]), axis(1080, None, &[]));
        assert_eq!(chips(&result, &[]), [(960, 540)]);
    }

    #[test]
    fn a_native_picture_offers_nothing() {
        let result = analysis(axis(640, None, &[]), axis(480, None, &[]));
        assert!(chips(&result, &[]).is_empty());
    }

    #[test]
    fn the_list_is_bounded() {
        let many: Vec<(usize, f32)> = (1..20).map(|i| (100 + i * 50, 100.0 - i as f32)).collect();
        let result = analysis(axis(4000, None, &many), axis(3000, None, &[]));
        assert_eq!(chips(&result, &[]).len(), SIZES_PER_AXIS);
    }

    #[test]
    fn proportional_sizes_come_before_the_per_axis_ones() {
        let result = analysis(
            axis(1920, Some(1280), &[(960, 40.0), (1280, 30.0)]),
            axis(1080, Some(720), &[(720, 30.0), (600, 20.0)]),
        );
        let chips = chips(&result, &[(1280, 720), (1600, 900), (1920, 1080)]);
        assert_eq!(chips[..2], [(1280, 720), (1600, 900)]);
        assert_eq!(chips.iter().filter(|&&chip| chip == (1280, 720)).count(), 1);
        assert!(chips.iter().all(|&chip| chip != (1920, 1080)));
        assert!(chips[2..].contains(&(960, 540)));
    }

    #[test]
    fn a_per_axis_suggestion_stays_first_ahead_of_proportional_candidates() {
        let result = analysis(axis(1280, None, &[]), axis(1080, Some(720), &[(720, 30.0)]));
        let suggested = suggestion(&result, None);
        assert_eq!(suggested, Some((1280, 720)));
        let chips = candidate_chips(&result, suggested, &[(960, 810)], None);
        assert_eq!(chips[..2], [(1280, 720), (960, 810)]);
    }

    #[test]
    fn a_maximum_beside_a_stronger_one_is_not_another_size() {
        let sizes = [(1280, 720), (1287, 723), (1273, 717), (960, 540)];
        assert_eq!(distinct_sizes(sizes.into_iter()), [(1280, 720), (960, 540)]);
    }

    #[test]
    fn the_picker_offers_every_catalogue_kernel_once() {
        let offered: Vec<Kernel> = KERNEL_GROUPS
            .iter()
            .flat_map(|group| group.kernels)
            .map(|choice| choice.kernel)
            .collect();
        assert_eq!(offered, Kernel::catalogue().collect::<Vec<_>>());
    }

    #[test]
    fn kernels_have_short_names() {
        assert_eq!(kernel_label(Kernel::CATMULL_ROM), "Catmull-Rom");
        assert_eq!(kernel_label(Kernel::Spline36), "Spline36");
        assert_eq!(
            kernel_label(Kernel::Bicubic { b: 0.1, c: 0.2 }),
            Kernel::Bicubic { b: 0.1, c: 0.2 }.to_string()
        );
    }
}
