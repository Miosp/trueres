//! The pointer on a chart: hovering a candidate, pressing, panning and clicking to select a
//! size, and the wheel's zoom and pan.

use gpui::{
    Context, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, Pixels, Point,
    ScrollEvent, Window, px,
};

use crate::app::{ChartDrag, ChartHover, TruresApp};
use crate::chart::{AxisScale, ChartView, Hit, Layout};
use crate::viewport::wheel_factor;

const WHEEL_LINE_PIXELS: f32 = 24.0;
/// A press that moves less than this is a click, not the start of a pan.
const CLICK_SLOP: f32 = 4.0;

/// What the wheel does to a chart, by the modifier held: none zooms x, shift pans x, ctrl zooms
/// the y of the plot under the pointer, ctrl+shift pans it, alt zooms both axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WheelAction {
    ZoomX,
    PanX,
    ZoomY,
    PanY,
    ZoomBoth,
}

impl WheelAction {
    fn of(modifiers: Modifiers) -> Self {
        match (modifiers.alt, modifiers.control, modifiers.shift) {
            (true, _, _) => Self::ZoomBoth,
            (false, true, true) => Self::PanY,
            (false, true, false) => Self::ZoomY,
            (false, false, true) => Self::PanX,
            (false, false, false) => Self::ZoomX,
        }
    }
}

impl TruresApp {
    /// The view of the chart of `axis`, and the sizes of its plot area.
    fn chart_geometry(&self, axis: usize) -> Option<(Layout, ChartView)> {
        let area = self.chart_bounds[axis].get();
        let layout = Layout::of(area);
        let view = self.file.as_ref()?.insight.as_ref()?.views[axis];
        (layout.right > layout.left).then_some((layout, view))
    }

    fn chart_hit(&self, axis: usize, position: Point<Pixels>) -> Option<Hit> {
        let insight = self.file.as_ref()?.insight.as_ref()?;
        let area = self.chart_bounds[axis].get();
        let (layout, view) = self.chart_geometry(axis)?;
        layout.hit(
            &insight.charts[axis],
            view.x.axis(),
            view.score_y.visible(),
            (
                (position.x - area.origin.x).as_f32(),
                (position.y - area.origin.y).as_f32(),
            ),
        )
    }

    pub(super) fn chart_hovered(
        &mut self,
        axis: usize,
        position: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        let hover = match self.chart_hit(axis, position) {
            Some(Hit::Dot(dot)) if self.chart_drag.is_none() => Some(ChartHover {
                axis,
                dot,
                at: position,
            }),
            _ => None,
        };
        let changed =
            hover.map(|h| (h.axis, h.dot, h.at)) != self.hover.map(|h| (h.axis, h.dot, h.at));
        if changed {
            self.hover = hover;
            cx.notify();
        }
    }

    /// A press in a chart: a double click shows everything again (both axes of both plots),
    /// anything else may turn into a pan or, released in place, a selection.
    pub(super) fn chart_pressed(
        &mut self,
        axis: usize,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus, cx);
        let area = self.chart_bounds[axis].get();
        let plot = self
            .chart_geometry(axis)
            .and_then(|(layout, _)| layout.plot_at((event.position.y - area.origin.y).as_f32()));
        let Some(view) = self.chart_view_mut(axis) else {
            return;
        };
        if event.click_count >= 2 {
            *view = view.reset();
            self.chart_drag = None;
            cx.notify();
            return;
        }
        let start = view.x.visible();
        self.chart_drag = Some(ChartDrag {
            axis,
            origin: event.position,
            start,
            plot_start: plot.map(|plot| (plot, view.y(plot).visible())),
            moved: false,
        });
        self.hover = None;
    }

    /// The pointer moved with a chart press under way. True when the view changed.
    pub(crate) fn chart_drag_moved(&mut self, event: &MouseMoveEvent) -> bool {
        let Some(mut drag) = self.chart_drag else {
            return false;
        };
        if event.pressed_button != Some(MouseButton::Left) {
            self.chart_drag = None;
            return true;
        }
        let travelled = (event.position.x - drag.origin.x).as_f32();
        let vertical = (event.position.y - drag.origin.y).as_f32();
        drag.moved |= travelled.abs() > CLICK_SLOP || vertical.abs() > CLICK_SLOP;
        self.chart_drag = Some(drag);
        if !drag.moved {
            return false;
        }
        let Some((layout, _)) = self.chart_geometry(drag.axis) else {
            return false;
        };
        let shift = -travelled / (layout.right - layout.left);
        if let Some(view) = self.chart_view_mut(drag.axis) {
            view.x = view.x.dragged(drag.start, shift);
            if let Some((plot, start)) = drag.plot_start {
                let (top, bottom) = layout.rows(plot);
                let lift = vertical / (bottom - top).max(1.0);
                *view = view.with_y(plot, view.y(plot).dragged(start, lift));
            }
        }
        true
    }

    /// The button came up: a press that never moved is a click that selects the size under it.
    pub(crate) fn chart_released(
        &mut self,
        event: &MouseUpEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(drag) = self.chart_drag.take() else {
            return;
        };
        if drag.moved {
            cx.notify();
        } else if event.button == MouseButton::Left {
            self.chart_clicked(drag.axis, drag.origin, window, cx);
        }
    }

    fn chart_clicked(
        &mut self,
        axis: usize,
        position: Point<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(insight) = self.file.as_ref().and_then(|file| file.insight.as_ref()) else {
            return;
        };
        let chart = &insight.charts[axis];
        let Some(hit) = self.chart_hit(axis, position) else {
            return;
        };
        if let Some(frame) = chart.frame {
            let source = match hit {
                Hit::Dot(dot) => chart.dots[dot]
                    .source
                    .unwrap_or_else(|| frame.source_at(chart.dots[dot].size)),
                Hit::Size(height) => frame.source_at(height.min(frame.height)),
            };
            self.downscale.set_target(source.size(), window, cx);
        } else {
            let size = match hit {
                Hit::Dot(dot) => chart.dots[dot].size,
                Hit::Size(size) => size,
            };
            self.downscale.set_axis(axis, size, window, cx);
        }
        cx.notify();
    }

    /// The wheel acts on the chart as [`WheelAction`] says, around the pointer.
    pub(super) fn chart_scrolled(
        &mut self,
        axis: usize,
        event: &ScrollEvent,
        cx: &mut Context<Self>,
    ) {
        let Some((layout, _)) = self.chart_geometry(axis) else {
            return;
        };
        let area = self.chart_bounds[axis].get();
        let width = layout.right - layout.left;
        let delta = event.delta.pixel_delta(px(WHEEL_LINE_PIXELS));
        let zoom = wheel_factor(delta.y.as_f32());
        // Some platforms turn shift+wheel into a horizontal delta, others leave it vertical.
        let (across, down) = (delta.x.as_f32(), delta.y.as_f32());
        let pan = if across.abs() > down.abs() {
            across
        } else {
            down
        };
        let local_y = (event.position.y - area.origin.y).as_f32();
        let anchor_x = ((event.position.x - area.origin.x).as_f32() - layout.left) / width;
        let plot = layout.plot_at(local_y);
        let Some(view) = self.chart_view_mut(axis) else {
            return;
        };
        let action = WheelAction::of(event.modifiers);
        if matches!(action, WheelAction::ZoomX | WheelAction::ZoomBoth) {
            view.x = view.x.zoomed_at(anchor_x, zoom);
        }
        if action == WheelAction::PanX {
            view.x = view.x.panned(-pan / width);
        }
        if let Some(plot) = plot {
            let (top, bottom) = layout.rows(plot);
            let y = view.y(plot);
            let moved = match action {
                WheelAction::ZoomY | WheelAction::ZoomBoth => {
                    Some(y.zoomed_at(layout.y_fraction(plot, local_y), zoom))
                }
                WheelAction::PanY => Some(y.panned(pan / (bottom - top).max(1.0))),
                WheelAction::ZoomX | WheelAction::PanX => None,
            };
            if let Some(moved) = moved {
                *view = view.with_y(plot, moved);
            }
        }
        self.hover = None;
        cx.notify();
    }

    pub(super) fn set_chart_scale(
        &mut self,
        axis: usize,
        scale: AxisScale,
        cx: &mut Context<Self>,
    ) {
        if let Some(view) = self.chart_view_mut(axis) {
            view.x = view.x.with_scale(scale);
            cx.notify();
        }
    }

    fn chart_view_mut(&mut self, axis: usize) -> Option<&mut ChartView> {
        Some(&mut self.file.as_mut()?.insight.as_mut()?.views[axis])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(alt: bool, control: bool, shift: bool) -> WheelAction {
        WheelAction::of(Modifiers {
            alt,
            control,
            shift,
            ..Modifiers::default()
        })
    }

    #[test]
    fn modifiers_pick_the_axis_and_whether_the_wheel_zooms_or_pans() {
        assert_eq!(held(false, false, false), WheelAction::ZoomX);
        assert_eq!(held(false, false, true), WheelAction::PanX);
        assert_eq!(held(false, true, false), WheelAction::ZoomY);
        assert_eq!(held(false, true, true), WheelAction::PanY);
        assert_eq!(held(true, false, false), WheelAction::ZoomBoth);
        assert_eq!(held(true, true, true), WheelAction::ZoomBoth);
    }
}
