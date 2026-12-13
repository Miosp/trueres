//! The Analysis view: per axis, the mirror score above the descale error, one x axis.

mod header;
mod interaction;
mod overlay;

use std::time::{Duration, Instant};

use gpui::{
    Animation, AnimationExt as _, AnyElement, ClickEvent, Context, CursorStyle, FontWeight,
    InteractiveElement as _, IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent,
    ParentElement, ScrollEvent, StatefulInteractiveElement as _, Styled, Window, canvas, div, px,
};
use gpui_component::{ActiveTheme as _, Icon, IconName, h_flex, v_flex};

use crate::app::TruresApp;
use crate::aspect;
use crate::chart::{self, AxisChart, ChartState};
use crate::insight::{AXIS_CHARTS, Insight, PROPORTIONAL_CHART};

const CHART_GAP: f32 = 4.0;
/// Share of the window's height the unfolded per-axis charts take.
const PER_AXIS_HEIGHT_FRACTION: f32 = 0.5;
const SECTION_ANIMATION: Duration = Duration::from_millis(220);
const HEADER_HEIGHT: f32 = 24.0;
const LEGEND_FONT_SIZE: f32 = 12.0;
const HOVER_FILL_OPACITY: f32 = 0.18;

impl TruresApp {
    pub(crate) fn render_analysis(&self, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let Some(insight) = self.file.as_ref().and_then(|file| file.insight.as_ref()) else {
            return div().into_any_element();
        };
        let open_height = window.viewport_size().height.as_f32() * PER_AXIS_HEIGHT_FRACTION;
        v_flex()
            .flex_1()
            .min_h_0()
            .p_2()
            .gap(px(CHART_GAP))
            .children(
                insight.charts[PROPORTIONAL_CHART]
                    .has_data()
                    .then(|| self.render_chart(PROPORTIONAL_CHART, cx)),
            )
            .child(self.render_per_axis(insight, open_height, cx))
            .into_any_element()
    }

    /// The collapsible section of the two per-axis charts: a header that is always there, and the
    /// charts unfolding below it.
    fn render_per_axis(
        &self,
        insight: &Insight,
        open_height: f32,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let theme = cx.theme();
        let (muted, hover_fill) = (
            theme.muted_foreground,
            theme.muted_foreground.opacity(HOVER_FILL_OPACITY),
        );
        let open = insight.per_axis_open;
        let animating = insight
            .per_axis_toggled_at
            .is_some_and(|at| at.elapsed() < SECTION_ANIMATION);
        let header = h_flex()
            .id("per-axis-header")
            .h(px(HEADER_HEIGHT))
            .flex_none()
            .px_1()
            .gap_1()
            .items_center()
            .rounded_sm()
            .cursor_pointer()
            .text_size(px(LEGEND_FONT_SIZE))
            .text_color(muted)
            .hover(move |style| style.bg(hover_fill))
            .on_click(cx.listener(|app, _: &ClickEvent, _, cx| app.toggle_per_axis(cx)))
            .child(
                Icon::new(if open {
                    IconName::ChevronDown
                } else {
                    IconName::ChevronRight
                })
                .size_3(),
            )
            .child(
                div()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(theme.foreground)
                    .child("Per axis"),
            )
            .child(insight.per_axis_summary.clone());
        let mut section = v_flex().flex_none().child(header);
        if open || animating {
            let charts = v_flex()
                .h(px(open_height))
                .flex_none()
                .children((0..AXIS_CHARTS).map(|axis| self.render_chart(axis, cx)));
            let clip = div().flex_none().overflow_hidden().child(charts);
            section = section.child(match insight.per_axis_toggled_at {
                Some(_) => clip
                    .with_animation(
                        ("per-axis-section", insight.per_axis_toggles),
                        Animation::new(SECTION_ANIMATION).with_easing(gpui::ease_out_quint()),
                        move |clip, progress| {
                            let unfolded = if open { progress } else { 1.0 - progress };
                            clip.h(px(open_height * unfolded))
                        },
                    )
                    .into_any_element(),
                None => clip.h(px(open_height)).into_any_element(),
            });
        }
        section.into_any_element()
    }

    fn toggle_per_axis(&mut self, cx: &mut Context<Self>) {
        if let Some(insight) = self.file.as_mut().and_then(|file| file.insight.as_mut()) {
            insight.per_axis_open = !insight.per_axis_open;
            insight.per_axis_toggles += 1;
            insight.per_axis_toggled_at = Some(Instant::now());
            self.hover = None;
            cx.notify();
        }
    }

    /// The header and plots of the chart at `index`.
    fn render_chart(&self, index: usize, cx: &mut Context<Self>) -> AnyElement {
        let Some(insight) = self.file.as_ref().and_then(|file| file.insight.as_ref()) else {
            return div().into_any_element();
        };
        let axis = index;
        let model = insight.charts[axis].clone();
        let view = insight.views[axis];
        let selected = self.selected_size(axis, &model);
        let x = view.x.axis();
        let label_size =
            selected.filter(|&size| (x.domain.0..=x.domain.1).contains(&(size as f32)));
        let state = ChartState {
            hovered: self
                .hover
                .filter(|hover| hover.axis == axis)
                .map(|hover| hover.dot),
            selected,
            x,
            score_y: view.score_y.visible(),
            descale_y: view.descale_y.visible(),
        };
        let bounds = self.chart_bounds[axis].clone();
        let over_dot = self.hover.is_some_and(|hover| hover.axis == axis);
        let panning = self
            .chart_drag
            .is_some_and(|drag| drag.axis == axis && drag.moved);
        let painted = model.clone();
        let plot = div()
            .id(("chart", axis))
            .flex_1()
            .min_h_0()
            .relative()
            .cursor(match (panning, over_dot) {
                (true, _) => CursorStyle::ClosedHand,
                (false, true) => CursorStyle::PointingHand,
                (false, false) => CursorStyle::Crosshair,
            })
            .on_mouse_move(cx.listener(move |app, event: &MouseMoveEvent, _, cx| {
                app.chart_hovered(axis, event.position, cx);
            }))
            .on_hover(cx.listener(move |app, hovered: &bool, _, cx| {
                if !hovered && app.hover.take().is_some() {
                    cx.notify();
                }
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |app, event: &MouseDownEvent, window, cx| {
                    app.chart_pressed(axis, event, window, cx);
                }),
            )
            .on_scroll(cx.listener(move |app, event: &ScrollEvent, _, cx| {
                app.chart_scrolled(axis, event, cx);
            }))
            .child(
                canvas(
                    move |area, _, _| bounds.set(area),
                    move |area, (), window, cx| chart::paint(&painted, state, area, window, cx),
                )
                .absolute()
                .size_full(),
            )
            .children(
                label_size.map(|size| self.render_selection_label(axis, &model, size, state, cx)),
            );
        v_flex()
            .flex_1()
            .min_h_0()
            .child(Self::render_chart_header(axis, &model, x.scale, cx))
            .child(plot)
            .into_any_element()
    }

    /// The x position the downscale target takes in the chart at `axis`, if it is pinned and
    /// belongs there: the axis's own side, or the height of a target that keeps the aspect ratio.
    fn selected_size(&self, axis: usize, model: &AxisChart) -> Option<usize> {
        let target = self.downscale.target;
        if !self.downscale.is_pinned() {
            return None;
        }
        let size = match model.frame {
            Some(frame) => frame.selects(target)?,
            None => aspect::side(target, axis),
        };
        (size > 0 && size != model.length).then_some(size)
    }
}
