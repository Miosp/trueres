//! What the two stacked charts of an axis show and where things sit in them, without any
//! drawing: the data series, the candidate dots and pips, the shared x domain, and which dot or
//! size a pointer position means. Pure, so every choice is unit-tested.

use trures_core::{AxisResult, DEFAULT_CONFIRM_DIP_RATIO, DEFAULT_MAX_CONFIRM_RELATIVE_ERROR};
use trures_engine::{AxisChecks, DescaleFit, JointCandidateChecks, ProportionalReport};

use super::scale::{AxisScale, log_floor};
use crate::candidates::{Size, kernel_label};
use crate::report_text::scale_label;

const MIN_DOMAIN_START: usize = 64;
const DOMAIN_SPAN_DIVISOR: usize = 4;
const DOMAIN_PADDING_FRACTION: f32 = 0.06;
/// Extra room above the score chart for its axis title and the threshold label.
const TITLE_HEADROOM_FRACTION: f32 = 0.18;
/// Used when every plotted value is equal, so the y range never collapses to nothing.
const FLAT_DOMAIN_SPAN: f32 = 1.0;
/// How far, in samples, a target's width may stray from the aspect ratio and still be marked
/// on the aspect-ratio chart: sides are rounded one by one.
const SELECTION_SLOP: usize = 1;
const PROPORTIONAL_X_TITLE: &str = "source height (px); width follows the aspect ratio";

pub(super) type Domain = (f32, f32);

/// A source size on the aspect-ratio line: the chart's x is its height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Source {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Vertical upscale factor.
    pub(crate) scale: f64,
}

impl Source {
    /// `1280x720`.
    pub(crate) fn label(&self) -> String {
        format!("{}x{}", self.width, self.height)
    }

    /// `1280x720  x1.5`.
    pub(super) fn description(&self) -> String {
        format!("{}  {}", self.label(), scale_label(self.scale))
    }

    pub(crate) fn size(&self) -> Size {
        (self.width, self.height)
    }
}

/// The frame a proportional chart was measured on, which turns a source height into a size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Frame {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Horizontal upscale factor over the vertical one; 1 for square pixels.
    pub(super) stretch: f64,
}

impl Frame {
    /// The source whose height is `height` and whose width follows the aspect ratio.
    pub(crate) fn source_at(&self, height: usize) -> Source {
        let scale = self.height as f64 / height.max(1) as f64;
        Source {
            width: (self.width as f64 / (scale * self.stretch)).round() as usize,
            height,
            scale,
        }
    }

    /// The height `target` is at on the chart, when it keeps the aspect ratio of the sources.
    pub(crate) fn selects(&self, target: Size) -> Option<usize> {
        (self.source_at(target.1).width.abs_diff(target.0) <= SELECTION_SLOP).then_some(target.1)
    }

    /// Where a vertical upscale factor sits on the height axis.
    fn x_at(&self, scale: f64) -> f32 {
        (self.height as f64 / scale) as f32
    }
}

/// A candidate source size with everything the checks know about it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dot {
    /// The source size of an axis, or the source height on the aspect-ratio line.
    pub(crate) size: usize,
    /// Where the dot sits along the x axis. On the aspect-ratio line this is the unrounded
    /// height its scale gives, the same place the curve plots that scale.
    pub(crate) x: f32,
    /// Both sides, for a dot of the aspect-ratio line.
    pub(crate) source: Option<Source>,
    /// The mirror score of the statistic that decided the suggestion.
    pub(super) score: f32,
    pub(crate) suggested: bool,
    pub(super) block_aligned: bool,
    pub(super) descale: Option<DescaleFit>,
    pub(super) jpeg_consistent: Option<bool>,
}

impl Dot {
    /// The descale fit dips here by at least the confirmation ratio.
    pub(super) fn is_descale_confirmed(&self) -> bool {
        self.descale.as_ref().is_some_and(|fit| {
            f64::from(fit.dip_ratio) >= DEFAULT_CONFIRM_DIP_RATIO
                && f64::from(fit.relative_error) <= DEFAULT_MAX_CONFIRM_RELATIVE_ERROR
        })
    }

    /// The dot's size lies inside the x range `domain`.
    pub(super) fn is_within(&self, domain: Domain) -> bool {
        (domain.0..=domain.1).contains(&self.x)
    }

    pub(super) fn is_jpeg_consistent(&self) -> bool {
        self.jpeg_consistent == Some(true)
    }

    /// The letters shown in the pip strip: `D` for a confirmed descale dip, `J` for JPEG
    /// quantization consistent with the size. Codec block-grid multiples are often false peaks,
    /// so they carry none unless they are the suggestion.
    pub(super) fn pips(&self) -> String {
        let mut pips = String::new();
        if self.block_aligned && !self.suggested {
            return pips;
        }
        if self.is_descale_confirmed() {
            pips.push('D');
        }
        if self.is_jpeg_consistent() {
            pips.push('J');
        }
        pips
    }

    /// Lines for the hover tooltip.
    pub(crate) fn tooltip_lines(&self) -> Vec<String> {
        let title = self.source.map_or_else(
            || format!("{} px", self.size),
            |source| source.description(),
        );
        let mut lines = vec![format!(
            "{title}  score {:.1}{}",
            self.score,
            if self.suggested { "  suggested" } else { "" }
        )];
        if let Some(fit) = &self.descale {
            let kernel = fit
                .kernel
                .parse()
                .ok()
                .map_or_else(|| fit.kernel.clone(), kernel_label);
            lines.push(format!(
                "descale {:.3}  dip {:.1}x  {kernel}",
                fit.relative_error, fit.dip_ratio
            ));
        }
        match self.jpeg_consistent {
            Some(true) => lines.push("JPEG quantization consistent".to_owned()),
            Some(false) => lines.push("JPEG quantization inconsistent".to_owned()),
            None => {}
        }
        lines
    }
}

/// A label in the pip strip, standing for one or several nearby candidates.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Pip {
    /// Pixels from the box's left edge.
    pub(crate) x: f32,
    pub(crate) text: String,
    pub(crate) suggested: bool,
}

/// One plot of an axis chart: a curve over the shared x axis with its y axis title.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Plot {
    pub(super) y_title: &'static str,
    /// `(x, value)` in ascending x, as measured; the y scale is applied when drawing.
    pub(super) points: Vec<(f32, f32)>,
    pub(super) threshold: Option<f32>,
    /// How the y axis is laid out.
    pub(crate) scale: AxisScale,
    /// Where a log axis starts, so values at or below zero still have a place.
    pub(super) log_floor: f32,
    /// The y range, in axis units.
    pub(super) range: Domain,
}

impl Plot {
    /// A plot of `points`, padded to also cover `extra` values (candidate dots, a threshold).
    fn new(
        y_title: &'static str,
        points: Vec<(f32, f32)>,
        extra: &[f32],
        threshold: Option<f32>,
        scale: AxisScale,
        headroom_fraction: f32,
    ) -> Self {
        let values = || {
            points
                .iter()
                .map(|&(_, y)| y)
                .chain(extra.iter().copied())
                .chain(threshold)
        };
        let floor = log_floor(values());
        let (low, high) = padded_range(values().map(|value| scale.to_axis(value, floor)));
        let range = (low, high + (high - low) * headroom_fraction);
        Self {
            y_title,
            points,
            threshold,
            scale,
            log_floor: floor,
            range,
        }
    }

    /// Where `value` sits on the y axis.
    pub(super) fn axis_value(&self, value: f32) -> f32 {
        self.scale.to_axis(value, self.log_floor)
    }

    /// `value` lies inside the y range `range`, in axis units.
    pub(super) fn shows(&self, value: f32, range: Domain) -> bool {
        (range.0..=range.1).contains(&self.axis_value(value))
    }

    /// The curve's value at `x`, interpolated between its samples; `None` outside them.
    pub(super) fn value_at(&self, x: f32) -> Option<f32> {
        let after = self.points.partition_point(|&(sample, _)| sample < x);
        let (right_x, right_y) = *self.points.get(after)?;
        if right_x == x || after == 0 {
            return (right_x == x).then_some(right_y);
        }
        let (left_x, left_y) = self.points[after - 1];
        Some(left_y + (right_y - left_y) * (x - left_x) / (right_x - left_x))
    }

    /// The samples inside `domain` plus the neighbour on each side, so a curve drawn from them
    /// still reaches the plot's edges.
    pub(super) fn visible_points(&self, domain: Domain) -> &[(f32, f32)] {
        let first = self
            .points
            .partition_point(|&(x, _)| x < domain.0)
            .saturating_sub(1);
        let end = (self.points.partition_point(|&(x, _)| x <= domain.1) + 1).min(self.points.len());
        &self.points[first.min(end)..end]
    }
}

/// Which of the two stacked plots of a chart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlotKind {
    Score,
    Descale,
}

/// What a chart says about one size: shown next to a pinned selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Readout {
    pub(crate) size: usize,
    /// Both sides, on the aspect-ratio line.
    pub(crate) source: Option<Source>,
    pub(super) score: Option<f32>,
    pub(super) descale_error: Option<f32>,
}

impl Readout {
    pub(crate) fn text(&self) -> String {
        let title = self.source.map_or_else(
            || format!("{} px", self.size),
            |source| source.description(),
        );
        let measurements = [
            self.score.map(|score| format!("score {score:.1}")),
            self.descale_error.map(|error| format!("error {error:.3}")),
        ];
        std::iter::once(title)
            .chain(measurements.into_iter().flatten())
            .collect::<Vec<_>>()
            .join("  ")
    }
}

/// One axis's pair of charts: the mirror score above the descale error, over one x axis.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AxisChart {
    pub(crate) name: &'static str,
    pub(super) x_title: String,
    pub(crate) length: usize,
    /// Set for the chart of the aspect-ratio line, which plots source height.
    pub(crate) frame: Option<Frame>,
    /// The full x range of the data.
    pub(crate) domain: Domain,
    pub(super) score: Plot,
    pub(super) descale: Plot,
    /// Candidates inside the domain, in ascending size.
    pub(crate) dots: Vec<Dot>,
}

impl AxisChart {
    /// `threshold` is the one the axis's mirror statistic is judged against.
    pub(crate) fn build(
        name: &'static str,
        axis: &AxisResult,
        threshold: f32,
        checks: Option<&AxisChecks>,
    ) -> Self {
        let curve = checks.and_then(|checks| checks.descale_curve.as_ref());
        let domain = curve
            .and_then(|curve| Some((*curve.sizes.first()? as f32, *curve.sizes.last()? as f32)))
            .filter(|(low, high)| high > low)
            .unwrap_or_else(|| default_domain(axis.length));
        let inside = |x: f32| x >= domain.0 && x <= domain.1;

        let score: Vec<(f32, f32)> = axis
            .scores
            .iter()
            .enumerate()
            .map(|(offset, &value)| ((axis.first_index + offset) as f32, value))
            .filter(|&(x, y)| inside(x) && y.is_finite())
            .collect();
        let descale: Vec<(f32, f32)> = curve
            .map(|curve| {
                curve
                    .sizes
                    .iter()
                    .zip(&curve.relative_errors)
                    .map(|(&size, &error)| (size as f32, error))
                    .filter(|&(x, y)| inside(x) && y.is_finite())
                    .collect()
            })
            .unwrap_or_default();

        let suggested = axis.best.as_ref().map(|best| best.size);
        let mut dots: Vec<Dot> = match checks {
            Some(checks) => checks
                .candidates
                .iter()
                .map(|candidate| Dot {
                    size: candidate.size,
                    x: candidate.size as f32,
                    score: axis.score_near(candidate.size).unwrap_or_default(),
                    source: None,
                    suggested: Some(candidate.size) == suggested,
                    block_aligned: candidate.block_aligned,
                    descale: candidate.descale.clone(),
                    jpeg_consistent: candidate.jpeg_consistent,
                })
                .collect(),
            None => axis
                .candidates
                .iter()
                .map(|candidate| Dot {
                    size: candidate.size,
                    x: candidate.size as f32,
                    score: candidate.score,
                    source: None,
                    suggested: Some(candidate.size) == suggested,
                    block_aligned: candidate.block_aligned,
                    descale: None,
                    jpeg_consistent: None,
                })
                .collect(),
        };
        dots.retain(|dot| dot.size != axis.length && inside(dot.x));
        dots.sort_by_key(|dot| dot.size);
        dots.dedup_by_key(|dot| dot.size);

        let dot_scores: Vec<f32> = dots.iter().map(|dot| dot.score).collect();
        Self {
            name,
            x_title: format!("source {} (px)", name.to_lowercase()),
            length: axis.length,
            frame: None,
            domain,
            score: Plot::new(
                "mirror score",
                score,
                &dot_scores,
                Some(threshold),
                AxisScale::Linear,
                TITLE_HEADROOM_FRACTION,
            ),
            descale: Plot::new("descale error", descale, &[], None, AxisScale::Log, 0.0),
            dots,
        }
    }

    /// The chart of the aspect-ratio line: the joint score and the descale error of both sides
    /// against the source height, with the source sizes the engine found as dots. `lengths`
    /// is the analyzed frame.
    pub(crate) fn build_proportional(
        lengths: Size,
        report: &ProportionalReport,
        threshold: f32,
    ) -> Self {
        let frame = Frame {
            width: lengths.0,
            height: lengths.1,
            stretch: report.stretch,
        };
        let score = sorted_points(
            report
                .profile
                .iter()
                .map(|point| (frame.x_at(point.scale), point.joint_score)),
        );
        let descale = sorted_points(report.descale_curve.iter().flat_map(|curve| {
            curve
                .scales
                .iter()
                .zip(&curve.relative_errors)
                .map(|(&scale, &error)| (frame.x_at(scale), error))
        }));
        let domain = [&score, &descale]
            .into_iter()
            .filter_map(|points| Some((points.first()?.0, points.last()?.0)))
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
            .filter(|(low, high)| high > low)
            .unwrap_or_else(|| default_domain(lengths.1));
        let inside = |x: f32| x >= domain.0 && x <= domain.1;
        let score: Vec<(f32, f32)> = score.into_iter().filter(|&(x, _)| inside(x)).collect();
        let descale: Vec<(f32, f32)> = descale.into_iter().filter(|&(x, _)| inside(x)).collect();

        let chosen = report.source;
        let found = chosen.map(|source| Source {
            width: source.width,
            height: source.height,
            scale: source.scale,
        });
        let candidates = report.candidates.iter().map(|candidate| {
            (
                Source {
                    width: candidate.width,
                    height: candidate.height,
                    scale: candidate.scale,
                },
                Some(candidate.joint_score),
            )
        });
        let mut dots: Vec<Dot> = found
            .map(|source| {
                let own = chosen.and_then(|chosen| chosen.joint_score);
                let found_among_candidates = report
                    .candidates
                    .iter()
                    .find(|candidate| (candidate.width, candidate.height) == source.size())
                    .map(|candidate| candidate.joint_score);
                (source, own.or(found_among_candidates))
            })
            .into_iter()
            .chain(candidates)
            .map(|(source, joint_score)| {
                let checked = report
                    .checks
                    .iter()
                    .find(|checks| (checks.width, checks.height) == source.size());
                Dot {
                    size: source.height,
                    x: frame.x_at(source.scale),
                    source: Some(source),
                    score: joint_score.unwrap_or_default(),
                    suggested: found.is_some_and(|found| found.size() == source.size()),
                    block_aligned: false,
                    descale: checked.and_then(joint_descale_fit),
                    jpeg_consistent: checked.and_then(|checks| checks.jpeg_consistent),
                }
            })
            .collect();
        dots.retain(|dot| dot.size != lengths.1 && inside(dot.x));
        dots.sort_by_key(|dot| dot.source.map(|source| source.size()));
        dots.dedup_by_key(|dot| dot.source.map(|source| source.size()));
        dots.sort_by(|a, b| a.x.total_cmp(&b.x));

        let dot_scores: Vec<f32> = dots.iter().map(|dot| dot.score).collect();
        Self {
            name: "Proportional",
            x_title: PROPORTIONAL_X_TITLE.to_owned(),
            length: lengths.1,
            frame: Some(frame),
            domain,
            score: Plot::new(
                "joint score",
                score,
                &dot_scores,
                Some(threshold),
                AxisScale::Linear,
                TITLE_HEADROOM_FRACTION,
            ),
            descale: Plot::new("descale error", descale, &[], None, AxisScale::Log, 0.0),
            dots,
        }
    }

    pub(crate) fn has_data(&self) -> bool {
        !self.score.points.is_empty() || !self.descale.points.is_empty()
    }

    /// The title above the chart.
    pub(crate) fn heading(&self) -> String {
        match self.frame {
            Some(frame) => format!("{} {}x{}", self.name, frame.width, frame.height),
            None => format!("{} {}", self.name, self.length),
        }
    }

    /// The score and descale error at `size`, as far as the curves cover it.
    pub(crate) fn readout(&self, size: usize) -> Readout {
        Readout {
            size,
            source: self.frame.map(|frame| frame.source_at(size)),
            score: self.score.value_at(size as f32),
            descale_error: self.descale.value_at(size as f32),
        }
    }
}

/// `points` in ascending x, without the ones that are not numbers.
fn sorted_points(points: impl Iterator<Item = (f32, f32)>) -> Vec<(f32, f32)> {
    let mut points: Vec<(f32, f32)> = points
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    points
}

/// The fit of one kernel to both sides as a single fit: it is confirmed only when both sides
/// dip enough, so it carries the weaker side's dip.
fn joint_descale_fit(checks: &JointCandidateChecks) -> Option<DescaleFit> {
    let fit = checks.descale.as_ref()?;
    Some(DescaleFit {
        kernel: fit.kernel.clone(),
        relative_error: fit.relative_error,
        dip_ratio: fit.width_dip_ratio.min(fit.height_dip_ratio),
    })
}

/// The range of sizes the descale curve covers.
fn default_domain(length: usize) -> Domain {
    let start = (length / DOMAIN_SPAN_DIVISOR).max(MIN_DOMAIN_START);
    (start.min(length.saturating_sub(1)) as f32, length as f32)
}

/// Covers every value with a little headroom.
fn padded_range(values: impl Iterator<Item = f32>) -> Domain {
    let (low, high) = values
        .filter(|value| value.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), y| {
            (low.min(y), high.max(y))
        });
    if !low.is_finite() {
        return (0.0, FLAT_DOMAIN_SPAN);
    }
    let span = if high > low {
        high - low
    } else {
        FLAT_DOMAIN_SPAN
    };
    let pad = span * DOMAIN_PADDING_FRACTION;
    (low - pad, high + pad)
}

#[cfg(test)]
mod tests {
    use trures_core::{ProportionalCandidate, ProportionalSource};
    use trures_engine::{JointDescaleCurve, JointDescaleFit};

    use super::*;
    use crate::chart::fixtures::{axis, checks, dot_with_pips};

    #[test]
    fn the_domain_is_the_descale_curve_range_else_a_quarter_to_the_full_length() {
        let with_curve = AxisChart::build(
            "Width",
            &axis(1000, None, vec![], 0),
            30.0,
            Some(&checks(&[500], None, 5.0)),
        );
        assert_eq!(with_curve.domain, (250.0, 1000.0));
        assert_eq!(with_curve.x_title, "source width (px)");
        let without = AxisChart::build("Width", &axis(1920, None, vec![], 0), 30.0, None);
        assert_eq!(without.domain, (480.0, 1920.0));
        let small = AxisChart::build("Width", &axis(120, None, vec![], 0), 30.0, None);
        assert_eq!(small.domain, (64.0, 120.0));
    }

    #[test]
    fn scores_are_placed_by_index_and_clipped_to_the_domain() {
        let scores: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        let chart = AxisChart::build("Width", &axis(1000, None, scores, 0), 30.0, None);
        assert_eq!(chart.score.points.first(), Some(&(250.0, 250.0)));
        assert_eq!(chart.score.points.last(), Some(&(999.0, 999.0)));
    }

    #[test]
    fn dots_are_sorted_unique_inside_the_domain_and_never_the_current_size() {
        let checks = checks(&[750, 500, 500, 1000, 100], None, 5.0);
        let chart = AxisChart::build(
            "Width",
            &axis(1000, Some(500), vec![], 0),
            30.0,
            Some(&checks),
        );
        let sizes: Vec<usize> = chart.dots.iter().map(|dot| dot.size).collect();
        assert_eq!(sizes, [500, 750]);
        assert!(chart.dots[0].suggested && !chart.dots[1].suggested);
    }

    #[test]
    fn pips_mark_a_confirmed_descale_dip_and_consistent_jpeg_cells() {
        let chart = |dip, jpeg| {
            AxisChart::build(
                "Width",
                &axis(1000, None, vec![], 0),
                30.0,
                Some(&checks(&[500], jpeg, dip)),
            )
            .dots[0]
                .pips()
        };
        assert_eq!(chart(5.0, Some(true)), "DJ");
        assert_eq!(chart(5.0, Some(false)), "D");
        assert_eq!(chart(1.0, Some(true)), "J");
        assert_eq!(chart(1.0, None), "");
        assert_eq!(chart(DEFAULT_CONFIRM_DIP_RATIO as f32, None), "D");
    }

    #[test]
    fn a_poor_fit_earns_no_descale_pip() {
        let mut dot = dot_with_pips(500, true, false, false);
        dot.descale.as_mut().unwrap().relative_error =
            DEFAULT_MAX_CONFIRM_RELATIVE_ERROR as f32 * 2.0;
        assert_eq!(dot.pips(), "");
    }

    #[test]
    fn block_grid_candidates_carry_no_pips_unless_suggested() {
        let mut dot = dot_with_pips(500, true, true, true);
        assert_eq!(dot.pips(), "");
        dot.suggested = true;
        assert_eq!(dot.pips(), "DJ");
    }

    #[test]
    fn the_tooltip_lists_size_score_descale_and_jpeg() {
        let dot = Dot {
            size: 1280,
            x: 1280.0,
            source: None,
            score: 41.83,
            suggested: true,
            block_aligned: false,
            descale: Some(DescaleFit {
                kernel: "bicubic_b0_c0.5".to_owned(),
                relative_error: 0.0123,
                dip_ratio: 38.04,
            }),
            jpeg_consistent: Some(false),
        };
        assert_eq!(
            dot.tooltip_lines(),
            [
                "1280 px  score 41.8  suggested",
                "descale 0.012  dip 38.0x  Catmull-Rom",
                "JPEG quantization inconsistent"
            ]
        );
    }

    #[test]
    fn a_plot_shows_the_values_inside_a_y_range_on_its_own_scale() {
        let chart = AxisChart::build("Width", &axis(1000, None, vec![], 0), 30.0, None);
        let log = Plot {
            scale: AxisScale::Log,
            log_floor: 0.01,
            range: (-2.0, 0.0),
            ..chart.descale.clone()
        };
        assert!(log.shows(0.1, (-1.5, -0.5)));
        assert!(!log.shows(0.5, (-1.5, -0.5)));
        assert!(log.shows(0.0, (-2.0, -1.5)), "zero sits at the floor");
    }

    #[test]
    fn the_y_range_covers_the_threshold_and_pads() {
        let chart = AxisChart::build("Width", &axis(1000, None, vec![0.0; 1000], 0), 30.0, None);
        let range = chart.score.range;
        assert!(range.0 < 0.0 && range.1 > 30.0);
        assert_eq!(padded_range(std::iter::empty()), (0.0, FLAT_DOMAIN_SPAN));
    }

    #[test]
    fn a_log_range_floors_zero_scores_instead_of_failing() {
        let points = vec![(1.0, 0.0), (2.0, 5.0), (3.0, -2.0)];
        let plot = Plot::new("t", points, &[], None, AxisScale::Log, 0.0);
        let (low, high) = plot.range;
        assert!(low.is_finite() && high.is_finite() && high > low);
        assert_eq!(plot.axis_value(0.0), plot.log_floor.log10());
    }

    #[test]
    fn the_scales_default_to_linear_score_and_log_error() {
        let chart = AxisChart::build("Width", &axis(1000, None, vec![], 0), 30.0, None);
        assert_eq!(chart.score.scale, AxisScale::Linear);
        assert_eq!(chart.descale.scale, AxisScale::Log);
        assert_eq!(chart.score.y_title, "mirror score");
        assert_eq!(chart.descale.y_title, "descale error");
    }

    #[test]
    fn curve_values_are_interpolated_and_missing_outside_the_samples() {
        let plot = Plot::new(
            "t",
            vec![(10.0, 1.0), (20.0, 3.0), (30.0, 3.0)],
            &[],
            None,
            AxisScale::Linear,
            0.0,
        );
        assert_eq!(plot.value_at(10.0), Some(1.0));
        assert_eq!(plot.value_at(15.0), Some(2.0));
        assert_eq!(plot.value_at(30.0), Some(3.0));
        assert_eq!(plot.value_at(9.0), None);
        assert_eq!(plot.value_at(31.0), None);
    }

    #[test]
    fn the_visible_points_keep_a_neighbour_each_side() {
        let points: Vec<(f32, f32)> = (0..10).map(|i| (i as f32 * 10.0, 0.0)).collect();
        let plot = Plot::new("t", points, &[], None, AxisScale::Linear, 0.0);
        let xs = |domain| -> Vec<f32> { plot.visible_points(domain).iter().map(|p| p.0).collect() };
        assert_eq!(xs((25.0, 45.0)), [20.0, 30.0, 40.0, 50.0]);
        assert_eq!(xs((0.0, 90.0)).len(), 10);
        assert_eq!(xs((200.0, 300.0)), [90.0]);
    }

    #[test]
    fn the_readout_reports_score_and_error_at_a_size() {
        let scores: Vec<f32> = (0..1000).map(|i| i as f32 / 10.0).collect();
        let chart = AxisChart::build(
            "Width",
            &axis(1000, None, scores, 0),
            30.0,
            Some(&checks(&[500], None, 5.0)),
        );
        let readout = chart.readout(500);
        assert_eq!(readout.score, Some(50.0));
        assert_eq!(readout.descale_error, Some(0.05));
        assert_eq!(readout.text(), "500 px  score 50.0  error 0.050");
        assert_eq!(chart.readout(100).score, None);
    }

    const FRAME: (usize, usize) = (1920, 1080);

    fn candidate(width: usize, height: usize, joint_score: f32) -> ProportionalCandidate {
        ProportionalCandidate {
            scale: FRAME.1 as f64 / height as f64,
            width,
            height,
            joint_score,
            width_score: joint_score,
            height_score: joint_score,
        }
    }

    fn joint_checks(
        (width, height): Size,
        dips: (f32, f32),
        jpeg: Option<bool>,
    ) -> JointCandidateChecks {
        JointCandidateChecks {
            scale: FRAME.1 as f64 / height as f64,
            width,
            height,
            joint_score: Some(30.0),
            descale: Some(JointDescaleFit {
                kernel: "bilinear".to_owned(),
                relative_error: 0.01,
                width_dip_ratio: dips.0,
                height_dip_ratio: dips.1,
            }),
            jpeg_consistent: jpeg,
        }
    }

    fn proportional_report() -> ProportionalReport {
        let heights = [360.0_f64, 540.0, 720.0, 900.0, 1080.0];
        ProportionalReport {
            source: Some(ProportionalSource {
                scale: 1.5,
                width: 1280,
                height: 720,
                joint_score: Some(34.0),
                inferred: None,
            }),
            stretch: 1.0,
            candidates: vec![candidate(1280, 720, 34.0), candidate(960, 540, 9.0)],
            profile: heights
                .iter()
                .map(|&height| candidate((height * 16.0 / 9.0) as usize, height as usize, 1.0))
                .collect(),
            checks: vec![
                joint_checks((1280, 720), (6.0, 7.0), Some(true)),
                joint_checks((960, 540), (6.0, 1.0), None),
            ],
            descale_curve: Some(JointDescaleCurve {
                kernel: "bilinear".to_owned(),
                scales: heights
                    .iter()
                    .map(|&height| FRAME.1 as f64 / height)
                    .collect(),
                widths: vec![640, 960, 1280, 1600, 1920],
                heights: vec![360, 540, 720, 900, 1080],
                relative_errors: vec![0.3, 0.2, 0.01, 0.1, 0.0],
            }),
        }
    }

    fn proportional_chart() -> AxisChart {
        AxisChart::build_proportional(FRAME, &proportional_report(), 7.5)
    }

    #[test]
    fn the_joint_chart_plots_source_height_with_the_chosen_source_highlighted() {
        let chart = proportional_chart();
        assert_eq!(chart.domain, (360.0, 1080.0));
        assert_eq!(chart.heading(), "Proportional 1920x1080");
        assert_eq!(chart.score.points.len(), 5);
        assert_eq!(chart.score.points[2].0, 720.0);
        assert_eq!(chart.descale.points[2], (720.0, 0.01));
        assert_eq!(chart.score.threshold, Some(7.5));
        let labels: Vec<(String, bool)> = chart
            .dots
            .iter()
            .map(|dot| (dot.source.unwrap().label(), dot.suggested))
            .collect();
        assert_eq!(
            labels,
            [("960x540".to_owned(), false), ("1280x720".to_owned(), true)]
        );
    }

    #[test]
    fn a_joint_dot_sits_where_its_scale_puts_it_on_the_curve() {
        let mut report = proportional_report();
        // Rounded to whole pixels both sizes have height 720, but their scales differ.
        let scale = 1.4995;
        report.candidates[0].scale = scale;
        report.source.as_mut().unwrap().scale = scale;
        report.candidates.push(ProportionalCandidate {
            width: 1282,
            ..candidate(1282, 720, 20.0)
        });
        let chart = AxisChart::build_proportional(FRAME, &report, 7.5);
        let dot = |label: &str| {
            chart
                .dots
                .iter()
                .find(|dot| dot.source.unwrap().label() == label)
                .unwrap()
                .x
        };
        assert_eq!(dot("1280x720"), (FRAME.1 as f64 / scale) as f32);
        assert_eq!(dot("1282x720"), 720.0);
    }

    #[test]
    fn a_joint_dot_is_confirmed_only_when_both_sides_dip() {
        let chart = proportional_chart();
        let pips: Vec<String> = chart.dots.iter().map(Dot::pips).collect();
        assert_eq!(pips, ["", "DJ"]);
    }

    #[test]
    fn the_joint_tooltip_names_the_size_and_its_factor() {
        let chart = proportional_chart();
        let lines = chart.dots[1].tooltip_lines();
        assert_eq!(lines[0], "1280x720  x1.5  score 34.0  suggested");
        assert_eq!(
            chart.readout(720).text(),
            "1280x720  x1.5  score 1.0  error 0.010"
        );
    }

    #[test]
    fn a_source_height_gives_the_width_that_keeps_the_aspect_ratio() {
        let frame = proportional_chart().frame.unwrap();
        assert_eq!(frame.source_at(720).size(), (1280, 720));
        assert_eq!(frame.source_at(721).size(), (1282, 721));
        let anamorphic = Frame {
            stretch: 0.75,
            ..frame
        };
        assert_eq!(anamorphic.source_at(720).width, 1707);
    }

    #[test]
    fn a_target_is_marked_on_the_joint_chart_only_when_it_keeps_the_aspect_ratio() {
        let frame = proportional_chart().frame.unwrap();
        assert_eq!(frame.selects((1280, 720)), Some(720));
        assert_eq!(frame.selects((1281, 720)), Some(720));
        assert_eq!(frame.selects((1280, 1080)), None);
    }
}
