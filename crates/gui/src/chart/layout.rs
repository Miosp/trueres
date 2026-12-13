//! Where the parts of an axis chart sit inside its box and which dot or size a pointer position
//! means. Pure geometry, so every choice is unit-tested.

use gpui::{Bounds, Pixels};

use super::model::{AxisChart, Domain, Dot, Pip, PlotKind};
use super::scale::XAxis;

/// How near, in pixels, a pointer must be to a dot to mean it rather than the size under it.
const DOT_HIT_RADIUS: f32 = 9.0;
/// Pips whose markers are closer than this, in pixels, share one label instead of overlapping.
const PIP_MERGE_DISTANCE: f32 = 12.0;

/// Where the parts of an axis chart sit inside its box; all in pixels from the box's top-left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Layout {
    pub(crate) left: f32,
    pub(crate) right: f32,
    pub(crate) score_top: f32,
    pub(super) score_bottom: f32,
    pub(super) descale_top: f32,
    pub(super) descale_bottom: f32,
    /// Row of the x tick labels.
    pub(super) ticks_top: f32,
    /// Row of the pips strip.
    pub(super) pips_top: f32,
    /// Row of the x axis title.
    pub(super) x_title_top: f32,
    pub(crate) height: f32,
}

pub(crate) const LEFT_GUTTER: f32 = 44.0;
pub(crate) const RIGHT_PADDING: f32 = 12.0;
pub(super) const TOP_PADDING: f32 = 4.0;
pub(super) const PLOT_GAP: f32 = 6.0;
pub(super) const TICK_ROW: f32 = 17.0;
pub(super) const PIPS_ROW: f32 = 15.0;
pub(super) const X_TITLE_ROW: f32 = 16.0;
/// Share of the plot height the score chart takes.
const SCORE_SHARE: f32 = 0.56;

impl Layout {
    /// The layout of a chart drawn into `bounds`.
    pub(crate) fn of(bounds: Bounds<Pixels>) -> Self {
        Self::new(bounds.size.width.as_f32(), bounds.size.height.as_f32())
    }

    pub(crate) fn new(width: f32, height: f32) -> Self {
        let plots = (height - TOP_PADDING - PLOT_GAP - TICK_ROW - PIPS_ROW - X_TITLE_ROW).max(0.0);
        let score_height = plots * SCORE_SHARE;
        let score_top = TOP_PADDING;
        let score_bottom = score_top + score_height;
        let descale_top = score_bottom + PLOT_GAP;
        let descale_bottom = descale_top + plots - score_height;
        Self {
            left: LEFT_GUTTER,
            right: (width - RIGHT_PADDING).max(LEFT_GUTTER),
            score_top,
            score_bottom,
            descale_top,
            descale_bottom,
            ticks_top: descale_bottom,
            pips_top: descale_bottom + TICK_ROW,
            x_title_top: descale_bottom + TICK_ROW + PIPS_ROW,
            height,
        }
    }

    pub(crate) fn x_px(&self, x: f32, axis: XAxis) -> f32 {
        self.left + axis.fraction(x) * (self.right - self.left)
    }

    /// The pip labels of `chart`, where candidates closer than [`PIP_MERGE_DISTANCE`] share one
    /// label that lists each letter once (`DJ`) and sits at their mean position.
    pub(super) fn pips(&self, chart: &AxisChart, axis: XAxis) -> Vec<Pip> {
        let mut groups: Vec<Vec<(f32, &Dot)>> = Vec::new();
        let shown = chart.dots.iter().filter(|dot| dot.is_within(axis.domain));
        for dot in shown.filter(|dot| !dot.pips().is_empty()) {
            let x = self.x_px(dot.x, axis);
            match groups.last_mut() {
                Some(group) if x - group[group.len() - 1].0 < PIP_MERGE_DISTANCE => {
                    group.push((x, dot));
                }
                _ => groups.push(vec![(x, dot)]),
            }
        }
        groups
            .into_iter()
            .map(|group| Pip {
                x: group.iter().map(|&(x, _)| x).sum::<f32>() / group.len() as f32,
                text: ['D', 'J']
                    .into_iter()
                    .filter(|letter| group.iter().any(|(_, dot)| dot.pips().contains(*letter)))
                    .collect(),
                suggested: group.iter().any(|(_, dot)| dot.suggested),
            })
            .collect()
    }

    pub(super) fn x_at(&self, px: f32, axis: XAxis) -> f32 {
        axis.value_at((px - self.left) / (self.right - self.left).max(1.0))
    }

    pub(super) fn y_px(top: f32, bottom: f32, y: f32, range: Domain) -> f32 {
        bottom - (y - range.0) / (range.1 - range.0) * (bottom - top)
    }

    /// The pixel rows `(top, bottom)` of a plot.
    pub(crate) fn rows(&self, plot: PlotKind) -> (f32, f32) {
        match plot {
            PlotKind::Score => (self.score_top, self.score_bottom),
            PlotKind::Descale => (self.descale_top, self.descale_bottom),
        }
    }

    /// The plot a pointer at pixel row `y` is over; the gap between them belongs to the nearer,
    /// and the rows below the lower plot (x labels, pips) to neither.
    pub(crate) fn plot_at(&self, y: f32) -> Option<PlotKind> {
        let gap_middle = self.score_bottom.midpoint(self.descale_top);
        if y <= gap_middle {
            Some(PlotKind::Score)
        } else if y <= self.descale_bottom {
            Some(PlotKind::Descale)
        } else {
            None
        }
    }

    /// How far up `plot` pixel row `y` is, `0..=1` (clamped) from its bottom edge.
    pub(crate) fn y_fraction(&self, plot: PlotKind, y: f32) -> f32 {
        let (top, bottom) = self.rows(plot);
        ((bottom - y) / (bottom - top).max(1.0)).clamp(0.0, 1.0)
    }

    /// What a pointer at `(x, y)` means when `axis` is on show and the score plot shows
    /// `score_y`: the nearby candidate, else the size under it.
    pub(crate) fn hit(
        &self,
        chart: &AxisChart,
        axis: XAxis,
        score_y: Domain,
        (x, y): (f32, f32),
    ) -> Option<Hit> {
        let inside = x >= self.left && x <= self.right && y >= self.score_top && y <= self.height;
        if !inside {
            return None;
        }
        let nearest = chart
            .dots
            .iter()
            .enumerate()
            .filter(|(_, dot)| dot.is_within(axis.domain) && chart.score.shows(dot.score, score_y))
            .map(|(index, dot)| (index, (self.x_px(dot.x, axis) - x).abs()))
            .filter(|&(_, distance)| distance <= DOT_HIT_RADIUS)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        Some(match nearest {
            Some((index, _)) => Hit::Dot(index),
            None => Hit::Size(self.x_at(x, axis).round().max(1.0) as usize),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Hit {
    Dot(usize),
    Size(usize),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chart::fixtures::{axis, chart_of, checks, dot_with_pips, linear};

    #[test]
    fn nearby_pips_merge_into_one_label_and_distant_ones_stay_apart() {
        let layout = Layout::new(500.0, 300.0);
        let chart = chart_of(vec![
            dot_with_pips(500, true, false, false),
            dot_with_pips(501, false, true, false),
            dot_with_pips(502, true, false, false),
            dot_with_pips(900, true, false, false),
        ]);
        let pips = layout.pips(&chart, linear(chart.domain));
        assert_eq!(pips.len(), 2);
        assert_eq!(pips[0].text, "DJ");
        assert_eq!(pips[1].text, "D");
        let first = layout.x_px(500.0, linear(chart.domain));
        let last = layout.x_px(502.0, linear(chart.domain));
        assert!(pips[0].x > first && pips[0].x < last);
        assert!(pips[1].x - pips[0].x > PIP_MERGE_DISTANCE);
    }

    #[test]
    fn a_merged_pip_is_suggested_when_any_member_is() {
        let layout = Layout::new(500.0, 300.0);
        let mut chart = chart_of(vec![
            dot_with_pips(500, true, false, false),
            dot_with_pips(501, true, false, false),
        ]);
        chart.dots[1].suggested = true;
        let pips = layout.pips(&chart, linear(chart.domain));
        assert_eq!(pips.len(), 1);
        assert!(pips[0].suggested);
    }

    #[test]
    fn x_positions_round_trip_through_pixels() {
        let layout = Layout::new(500.0, 300.0);
        let domain = (250.0, 1000.0);
        assert_eq!(layout.x_px(250.0, linear(domain)), layout.left);
        assert_eq!(layout.x_px(1000.0, linear(domain)), layout.right);
        let px = layout.x_px(640.0, linear(domain));
        assert!((layout.x_at(px, linear(domain)) - 640.0).abs() < 1e-3);
    }

    #[test]
    fn the_layout_stacks_score_descale_ticks_and_pips_inside_the_box() {
        let layout = Layout::new(500.0, 300.0);
        assert!(layout.score_top < layout.score_bottom);
        assert!(layout.score_bottom < layout.descale_top);
        assert!(layout.descale_top < layout.descale_bottom);
        assert!(layout.pips_top + PIPS_ROW <= layout.x_title_top + 1e-3);
        assert!(layout.x_title_top + X_TITLE_ROW <= 300.0 + 1e-3);
        assert!(Layout::new(10.0, 10.0).descale_bottom >= Layout::new(10.0, 10.0).descale_top);
    }

    #[test]
    fn a_pointer_near_a_dot_means_the_dot_otherwise_the_size_under_it() {
        let checks = checks(&[500, 750], None, 5.0);
        let chart = AxisChart::build("Width", &axis(1000, None, vec![], 0), 30.0, Some(&checks));
        let layout = Layout::new(500.0, 300.0);
        let y = layout.score_top + 5.0;
        let at_dot = layout.x_px(750.0, linear(chart.domain));
        assert_eq!(
            layout.hit(
                &chart,
                linear(chart.domain),
                chart.score.range,
                (at_dot + 3.0, y)
            ),
            Some(Hit::Dot(1))
        );
        let away = layout.x_px(620.0, linear(chart.domain));
        assert_eq!(
            layout.hit(&chart, linear(chart.domain), chart.score.range, (away, y)),
            Some(Hit::Size(620))
        );
        assert_eq!(
            layout.hit(
                &chart,
                linear(chart.domain),
                chart.score.range,
                (layout.left - 5.0, y)
            ),
            None
        );
        assert_eq!(
            layout.hit(
                &chart,
                linear(chart.domain),
                chart.score.range,
                (away, layout.score_top - 3.0)
            ),
            None
        );
    }

    #[test]
    fn a_dot_scrolled_out_of_the_score_view_is_not_hit() {
        let checks = checks(&[500, 750], None, 5.0);
        let chart = AxisChart::build("Width", &axis(1000, None, vec![], 0), 30.0, Some(&checks));
        let layout = Layout::new(500.0, 300.0);
        let at_dot = layout.x_px(750.0, linear(chart.domain));
        let y = layout.score_top + 5.0;
        let score = chart.dots[1].score;
        let elsewhere = (score + 100.0, score + 200.0);
        assert_eq!(
            layout.hit(&chart, linear(chart.domain), chart.score.range, (at_dot, y)),
            Some(Hit::Dot(1))
        );
        assert_eq!(
            layout.hit(&chart, linear(chart.domain), elsewhere, (at_dot, y)),
            Some(Hit::Size(750))
        );
    }

    #[test]
    fn the_pointer_row_picks_a_plot_and_its_height_fraction() {
        let layout = Layout::new(500.0, 300.0);
        assert_eq!(layout.plot_at(layout.score_top), Some(PlotKind::Score));
        assert_eq!(
            layout.plot_at(layout.score_bottom + 1.0),
            Some(PlotKind::Score)
        );
        assert_eq!(
            layout.plot_at(layout.descale_top - 1.0),
            Some(PlotKind::Descale)
        );
        assert_eq!(
            layout.plot_at(layout.descale_bottom),
            Some(PlotKind::Descale)
        );
        assert_eq!(layout.plot_at(layout.descale_bottom + 1.0), None);
        assert_eq!(layout.y_fraction(PlotKind::Score, layout.score_bottom), 0.0);
        assert_eq!(layout.y_fraction(PlotKind::Score, layout.score_top), 1.0);
        assert_eq!(layout.y_fraction(PlotKind::Descale, 0.0), 1.0);
        let (top, bottom) = layout.rows(PlotKind::Descale);
        assert!((layout.y_fraction(PlotKind::Descale, top.midpoint(bottom)) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn dots_outside_the_shown_range_are_neither_hit_nor_labelled() {
        let layout = Layout::new(500.0, 300.0);
        let chart = chart_of(vec![
            dot_with_pips(100, true, false, false),
            dot_with_pips(900, true, false, false),
        ]);
        let shown = (800.0, 1000.0);
        assert_eq!(layout.pips(&chart, linear(shown)).len(), 1);
        let y = layout.score_top + 5.0;
        let at_hidden = layout.x_px(100.0, linear(shown));
        assert!(matches!(
            layout.hit(
                &chart,
                linear(shown),
                chart.score.range,
                (at_hidden.max(layout.left), y)
            ),
            Some(Hit::Size(_))
        ));
    }
}
