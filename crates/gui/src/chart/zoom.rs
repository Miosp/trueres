//! What the user can change about a chart: the visible x and y ranges, within the range of the
//! data. Pure, so every rule is unit-tested.

use super::model::{AxisChart, Domain, Plot, PlotKind};
use super::scale::{AxisScale, X_FLOOR, XAxis, axis_domain};

/// The narrowest x range a zoom may reach, in x units, so ticks stay on whole numbers.
const MIN_VISIBLE_SPAN: f32 = 8.0;
/// A zoomed range this near a data edge, as a fraction of the data span, is taken to be on it,
/// which undoes the rounding of a trip through a log axis.
const EDGE_SNAP_FRACTION: f32 = 1e-5;
/// The narrowest linear y range a zoom may reach, as a fraction of the plot's whole range.
const MIN_LINEAR_Y_SPAN_FRACTION: f32 = 1e-3;
/// The narrowest log y range a zoom may reach, in decades.
const MIN_LOG_Y_SPAN_DECADES: f32 = 0.02;

/// A part of one axis shown within its full range, in axis units: the shared zoom, pan and
/// clamping rules of the x axis and of both y axes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AxisView {
    full: Domain,
    visible: Domain,
    min_span: f32,
}

impl AxisView {
    /// Shows all of `full`; no zoom goes narrower than `min_span` (or the whole range if less).
    pub(crate) fn new(full: Domain, min_span: f32) -> Self {
        Self {
            full,
            visible: full,
            min_span: min_span.min(full.1 - full.0),
        }
    }

    /// The y axis of `plot`, from its whole range down to a sliver of it.
    pub(super) fn of_plot(plot: &Plot) -> Self {
        let span = plot.range.1 - plot.range.0;
        let min_span = match plot.scale {
            AxisScale::Linear => span * MIN_LINEAR_Y_SPAN_FRACTION,
            AxisScale::Log => MIN_LOG_Y_SPAN_DECADES,
        };
        Self::new(plot.range, min_span)
    }

    pub(crate) fn visible(self) -> Domain {
        self.visible
    }

    pub(crate) fn reset(self) -> Self {
        Self {
            visible: self.full,
            ..self
        }
    }

    /// The range `visible` narrowed or shifted to lie inside the full range and span at least
    /// the minimum. A range this near an edge is taken to be on it, which undoes float drift.
    pub(super) fn clamped(self, visible: Domain) -> Self {
        let (full_low, full_high) = self.full;
        let full_span = full_high - full_low;
        let span = (visible.1 - visible.0).clamp(self.min_span, full_span);
        let low = visible.0.min(full_high - span).max(full_low);
        let tolerance = full_span * EDGE_SNAP_FRACTION;
        let snapped = |position: f32, edge: f32| {
            if (position - edge).abs() <= tolerance {
                edge
            } else {
                position
            }
        };
        Self {
            visible: (snapped(low, full_low), snapped(low + span, full_high)),
            ..self
        }
    }

    /// Shifts `start`, a range remembered at the start of a drag, by `fraction` of its span.
    pub(crate) fn dragged(self, start: Domain, fraction: f32) -> Self {
        let shift = fraction * (start.1 - start.0);
        self.clamped((start.0 + shift, start.1 + shift))
    }

    /// Moves the visible range by `fraction` of its span.
    pub(crate) fn panned(self, fraction: f32) -> Self {
        self.dragged(self.visible, fraction)
    }

    /// Scales the visible span by `1 / factor` (a factor above 1 zooms in) keeping the position
    /// at `anchor`, a fraction `0..=1` along the range, where it is.
    pub(crate) fn zoomed_at(self, anchor: f32, factor: f32) -> Self {
        let anchor = anchor.clamp(0.0, 1.0);
        let (low, high) = self.visible;
        let span = high - low;
        let anchored = low + span * anchor;
        let new_span =
            (span / factor.max(f32::MIN_POSITIVE)).clamp(self.min_span, self.full.1 - self.full.0);
        let new_low = anchored - new_span * anchor;
        self.clamped((new_low, new_low + new_span))
    }
}

/// The part of the x axis a chart shows, within the range of its data. Ranges are in x units;
/// zooming and panning work in axis units so that a log axis moves evenly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct XView {
    full: Domain,
    visible: Domain,
    scale: AxisScale,
}

impl XView {
    pub(crate) fn new(full: Domain) -> Self {
        Self {
            full,
            visible: full,
            scale: AxisScale::Linear,
        }
    }

    pub(crate) fn visible(self) -> Domain {
        self.visible
    }

    pub(crate) fn axis(self) -> XAxis {
        XAxis {
            domain: self.visible,
            scale: self.scale,
        }
    }

    pub(crate) fn reset(self) -> Self {
        Self {
            visible: self.full,
            ..self
        }
    }

    /// The same range of x laid out with `scale`.
    pub(crate) fn with_scale(self, scale: AxisScale) -> Self {
        Self { scale, ..self }
    }

    fn full_axis(self) -> Domain {
        axis_domain(self.full, self.scale)
    }

    fn min_span(self) -> f32 {
        let (low, _) = self.full_axis();
        self.scale.to_axis(self.full.0 + MIN_VISIBLE_SPAN, X_FLOOR) - low
    }

    fn axis_view(self) -> AxisView {
        AxisView::new(self.full_axis(), self.min_span())
            .clamped(axis_domain(self.visible, self.scale))
    }

    /// Shows `view`, whose edges at the full range are exactly the data's, not a log round trip.
    fn shown(self, view: AxisView) -> Self {
        let (full_low, full_high) = self.full_axis();
        let to_x = |position: f32, edge_position: f32, edge: f32| {
            if position == edge_position {
                edge
            } else {
                self.scale.value_of_axis(position)
            }
        };
        let (low, high) = view.visible();
        Self {
            visible: (
                to_x(low, full_low, self.full.0),
                to_x(high, full_high, self.full.1),
            ),
            ..self
        }
    }

    /// Shifts `start`, a range remembered at the start of a drag, by `fraction` of its width
    /// and shows it as far as the data range and the minimum span allow.
    pub(crate) fn dragged(self, start: Domain, fraction: f32) -> Self {
        self.shown(
            self.axis_view()
                .dragged(axis_domain(start, self.scale), fraction),
        )
    }

    /// Scales the visible span by `1 / factor` (a factor above 1 zooms in) keeping the x under
    /// `anchor`, a fraction `0..=1` of the plot width, where it is.
    pub(crate) fn zoomed_at(self, anchor: f32, factor: f32) -> Self {
        self.shown(self.axis_view().zoomed_at(anchor, factor))
    }

    /// Moves the visible range by `fraction` of its width.
    pub(crate) fn panned(self, fraction: f32) -> Self {
        self.shown(self.axis_view().panned(fraction))
    }
}

/// What the user changed about one axis chart: the x range on show and how it is laid out, and
/// the y range of each of its two plots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ChartView {
    pub(crate) x: XView,
    pub(crate) score_y: AxisView,
    pub(crate) descale_y: AxisView,
}

impl ChartView {
    pub(crate) fn new(chart: &AxisChart) -> Self {
        Self {
            x: XView::new(chart.domain),
            score_y: AxisView::of_plot(&chart.score),
            descale_y: AxisView::of_plot(&chart.descale),
        }
    }

    pub(crate) fn y(self, plot: PlotKind) -> AxisView {
        match plot {
            PlotKind::Score => self.score_y,
            PlotKind::Descale => self.descale_y,
        }
    }

    pub(crate) fn with_y(self, plot: PlotKind, view: AxisView) -> Self {
        match plot {
            PlotKind::Score => Self {
                score_y: view,
                ..self
            },
            PlotKind::Descale => Self {
                descale_y: view,
                ..self
            },
        }
    }

    /// Everything on show again; the x scale stays as chosen.
    pub(crate) fn reset(self) -> Self {
        Self {
            x: self.x.reset(),
            score_y: self.score_y.reset(),
            descale_y: self.descale_y.reset(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: Domain = (250.0, 1000.0);

    #[test]
    fn zooming_keeps_the_x_under_the_cursor_where_it_is() {
        let view = XView::new(FULL).zoomed_at(0.5, 2.0);
        assert_eq!(view.visible(), (437.5, 812.5));
        let off_centre = XView::new(FULL).zoomed_at(0.25, 2.0);
        let (low, high) = off_centre.visible();
        let anchored = low + (high - low) * 0.25;
        assert!((anchored - (250.0 + 750.0 * 0.25)).abs() < 1e-3);
    }

    #[test]
    fn zoom_never_leaves_the_data_range_or_gets_narrower_than_the_minimum() {
        let out = XView::new(FULL).zoomed_at(0.5, 0.1);
        assert_eq!(out.visible(), FULL);
        let mut view = XView::new(FULL);
        for _ in 0..40 {
            view = view.zoomed_at(0.0, 3.0);
        }
        assert_eq!(view.visible(), (250.0, 250.0 + MIN_VISIBLE_SPAN));
        let edge = XView::new(FULL).zoomed_at(1.0, 4.0);
        assert_eq!(edge.visible().1, 1000.0);
    }

    #[test]
    fn a_tiny_data_range_is_its_own_minimum_span() {
        let view = XView::new((10.0, 14.0)).zoomed_at(0.5, 10.0);
        assert_eq!(view.visible(), (10.0, 14.0));
    }

    #[test]
    fn panning_stops_at_the_data_range() {
        let zoomed = XView::new(FULL).zoomed_at(0.5, 2.0);
        assert_eq!(zoomed.panned(0.2).visible(), (512.5, 887.5));
        assert_eq!(zoomed.panned(100.0).visible(), (625.0, 1000.0));
        assert_eq!(zoomed.panned(-100.0).visible(), (250.0, 625.0));
    }

    #[test]
    fn resetting_shows_everything() {
        let zoomed = XView::new(FULL).zoomed_at(0.3, 5.0);
        assert_ne!(zoomed.visible(), FULL);
        assert_eq!(zoomed.reset().visible(), FULL);
    }

    #[test]
    fn a_remembered_range_is_clamped_when_restored() {
        let view = XView::new(FULL).dragged((100.0, 300.0), 0.0);
        assert_eq!(view.visible(), (250.0, 450.0));
        let shifted = XView::new(FULL).dragged((400.0, 600.0), 0.5);
        assert_eq!(shifted.visible(), (500.0, 700.0));
    }

    fn log_view() -> XView {
        XView::new(FULL).with_scale(AxisScale::Log)
    }

    #[test]
    fn a_log_zoom_keeps_the_x_under_the_cursor_where_it_is() {
        let before = log_view().zoomed_at(0.3, 1.0);
        let anchored = before.axis().value_at(0.3);
        let zoomed = log_view().zoomed_at(0.3, 2.0);
        assert!((zoomed.axis().value_at(0.3) - anchored).abs() < 1e-2);
        let (low, high) = zoomed.axis().axis_range();
        let (full_low, full_high) = log_view().axis().axis_range();
        assert!(((high - low) * 2.0 - (full_high - full_low)).abs() < 1e-5);
    }

    #[test]
    fn a_log_view_zooms_out_to_exactly_the_data_range_and_stops_at_the_minimum() {
        let zoomed = log_view().zoomed_at(0.7, 5.0);
        assert_eq!(zoomed.zoomed_at(0.2, 1e-3).visible(), FULL);
        let deepest = (0..60).fold(log_view(), |view, _| view.zoomed_at(0.0, 3.0));
        let (low, high) = deepest.visible();
        assert_eq!(low, FULL.0);
        assert!((high - low - MIN_VISIBLE_SPAN).abs() < 1e-2);
    }

    #[test]
    fn a_log_pan_moves_the_view_by_equal_ratios() {
        let zoomed = log_view().zoomed_at(0.5, 4.0);
        let (low, high) = zoomed.visible();
        let (moved_low, moved_high) = zoomed.panned(0.25).visible();
        assert!((moved_high / high - moved_low / low).abs() < 1e-3);
        assert!(moved_low > low);
        assert_eq!(zoomed.panned(100.0).visible().1, FULL.1);
    }

    #[test]
    fn switching_the_scale_keeps_the_range_on_show() {
        let zoomed = XView::new(FULL).zoomed_at(0.5, 3.0);
        let logged = zoomed.with_scale(AxisScale::Log);
        assert_eq!(logged.visible(), zoomed.visible());
        assert_eq!(logged.reset().visible(), FULL);
        assert_eq!(logged.reset().axis().scale, AxisScale::Log);
    }

    const Y_FULL: Domain = (0.0, 100.0);

    fn y_view() -> AxisView {
        AxisView::new(Y_FULL, Y_FULL.1 * MIN_LINEAR_Y_SPAN_FRACTION)
    }

    #[test]
    fn a_linear_y_zoom_keeps_the_value_under_the_pointer_where_it_is() {
        for anchor in [0.0, 0.25, 0.8, 1.0] {
            let (low, high) = y_view().zoomed_at(anchor, 4.0).visible();
            assert!(((high - low) * 4.0 - 100.0).abs() < 1e-3);
            assert!((low + (high - low) * anchor - 100.0 * anchor).abs() < 1e-3);
        }
    }

    #[test]
    fn a_log_y_zoom_keeps_the_decade_under_the_pointer_where_it_is() {
        let full = (-3.0, 0.0);
        let view = AxisView::new(full, MIN_LOG_Y_SPAN_DECADES).zoomed_at(0.4, 3.0);
        let (low, high) = view.visible();
        assert!((low + (high - low) * 0.4 - (-3.0 + 3.0 * 0.4)).abs() < 1e-5);
        assert!((high - low - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_y_zoom_never_leaves_the_plot_range() {
        assert_eq!(y_view().zoomed_at(0.5, 0.01).visible(), Y_FULL);
        let zoomed = y_view().zoomed_at(1.0, 5.0);
        assert_eq!(zoomed.visible().1, 100.0);
        assert_eq!(zoomed.zoomed_at(0.0, 0.01).visible(), Y_FULL);
    }

    #[test]
    fn a_y_zoom_stops_at_the_minimum_span() {
        let deepest = (0..60).fold(y_view(), |view, _| view.zoomed_at(0.3, 3.0));
        let (low, high) = deepest.visible();
        assert!((high - low - 0.1).abs() < 1e-4, "{low} {high}");
        let log = AxisView::new((-3.0, 0.0), MIN_LOG_Y_SPAN_DECADES);
        let (low, high) = (0..60)
            .fold(log, |view, _| view.zoomed_at(0.5, 3.0))
            .visible();
        assert!((high - low - MIN_LOG_Y_SPAN_DECADES).abs() < 1e-5);
    }

    #[test]
    fn a_y_pan_stops_at_the_plot_range() {
        let zoomed = y_view().zoomed_at(0.5, 4.0);
        assert_eq!(zoomed.visible(), (37.5, 62.5));
        assert_eq!(zoomed.panned(0.4).visible(), (47.5, 72.5));
        assert_eq!(zoomed.panned(100.0).visible(), (75.0, 100.0));
        assert_eq!(zoomed.panned(-100.0).visible(), (0.0, 25.0));
        assert_eq!(y_view().panned(0.5).visible(), Y_FULL);
    }

    #[test]
    fn a_y_drag_is_measured_from_where_it_started() {
        let zoomed = y_view().zoomed_at(0.5, 4.0);
        let start = zoomed.visible();
        let dragged = zoomed.panned(0.4).dragged(start, 0.2);
        assert_eq!(dragged.visible(), (42.5, 67.5));
    }

    #[test]
    fn resetting_a_y_view_shows_the_whole_plot() {
        let zoomed = y_view().zoomed_at(0.2, 8.0);
        assert_ne!(zoomed.visible(), Y_FULL);
        assert_eq!(zoomed.reset().visible(), Y_FULL);
    }

    #[test]
    fn a_flat_plot_range_is_its_own_minimum() {
        let view = AxisView::new((2.0, 2.0), 1.0).zoomed_at(0.5, 10.0);
        assert_eq!(view.visible(), (2.0, 2.0));
    }

    #[test]
    fn a_chart_reset_clears_every_zoom_but_keeps_the_x_scale() {
        let chart = AxisChart::build(
            "Width",
            &trures_core::AxisResult {
                axis: trures_core::Axis::Horizontal,
                length: 1000,
                best: None,
                decision: None,
                candidates: Vec::new(),
                block_comb: false,
                evaluable: true,
                effective_detail: 1000,
                edge_sharpness: 0.0,
                flat_share: 0.0,
                detail_sufficient: true,
                first_index: 0,
                scores: vec![1.0, 5.0, 3.0],
                power_profile_log10: Vec::new(),
            },
            2.0,
            None,
        );
        let view = ChartView::new(&chart);
        let zoomed = ChartView {
            x: view.x.with_scale(AxisScale::Log).zoomed_at(0.5, 2.0),
            score_y: view.score_y.zoomed_at(0.5, 2.0),
            descale_y: view.descale_y,
        }
        .with_y(PlotKind::Descale, view.descale_y.zoomed_at(0.5, 2.0));
        assert_ne!(zoomed, view);
        let reset = zoomed.reset();
        assert_eq!(reset.score_y, view.score_y);
        assert_eq!(reset.descale_y, view.descale_y);
        assert_eq!(reset.x.visible(), view.x.visible());
        assert_eq!(reset.x.axis().scale, AxisScale::Log);
    }

    #[test]
    fn a_plot_gets_a_minimum_span_by_its_scale() {
        let plot = |scale, range| Plot {
            y_title: "",
            points: Vec::new(),
            threshold: None,
            scale,
            log_floor: 0.01,
            range,
        };
        let linear = AxisView::of_plot(&plot(AxisScale::Linear, (0.0, 50.0)));
        let (low, high) = (0..60)
            .fold(linear, |view, _| view.zoomed_at(0.5, 3.0))
            .visible();
        assert!((high - low - 50.0 * MIN_LINEAR_Y_SPAN_FRACTION).abs() < 1e-4);
        let log = AxisView::of_plot(&plot(AxisScale::Log, (-2.0, 0.0)));
        let (low, high) = (0..60)
            .fold(log, |view, _| view.zoomed_at(0.5, 3.0))
            .visible();
        assert!((high - low - MIN_LOG_Y_SPAN_DECADES).abs() < 1e-5);
    }
}
