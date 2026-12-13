//! Title, legend and x scale switch above each axis chart.

use gpui::{
    AnyElement, ClickEvent, Context, FontWeight, InteractiveElement as _, IntoElement,
    ParentElement, SharedString, StatefulInteractiveElement as _, Styled, div, px,
};
use gpui_component::{ActiveTheme as _, Icon, IconName, h_flex};

use crate::app::TruresApp;
use crate::chart::{AxisChart, AxisScale, LEFT_GUTTER, RIGHT_PADDING};
use crate::motion::fade_in;

use super::{HEADER_HEIGHT, HOVER_FILL_OPACITY, LEGEND_FONT_SIZE};
use crate::ui;

const LEGEND_MARKER: f32 = 10.0;
const LEGEND_BLOCK_MARKER: f32 = 8.0;
const LEGEND_CANDIDATE_MARKER: f32 = 8.0;
const X_SCALE_LABEL: &str = "x axis";
const ACTIVE_FILL_OPACITY: f32 = 0.3;
const BLOCK_GRID_OPACITY: f32 = 0.45;
const CHART_CONTROLS_HINT: &str = "Wheel: zoom x    Shift+wheel: pan x\nCtrl+wheel: zoom y of the plot under the pointer    Ctrl+Shift+wheel: pan y\nAlt+wheel: zoom both    Drag: pan    Double-click: reset";

impl TruresApp {
    /// Title, legend and the x scale toggle of one axis chart.
    pub(super) fn render_chart_header(
        axis: usize,
        model: &AxisChart,
        scale: AxisScale,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.theme();
        let (muted, foreground, success) =
            (theme.muted_foreground, theme.foreground, theme.success);
        let marker = |size: f32| div().flex_none().size(px(size)).rounded_full();
        let legend = |marker: AnyElement, text: &'static str| {
            h_flex()
                .gap_1()
                .items_center()
                .child(marker)
                .child(div().child(text))
        };
        let letter = |letter: &'static str| {
            div()
                .font_weight(FontWeight::BOLD)
                .text_color(foreground)
                .child(letter)
                .into_any_element()
        };
        h_flex()
            .h(px(HEADER_HEIGHT))
            .flex_none()
            .pl(px(LEFT_GUTTER))
            .pr(px(RIGHT_PADDING))
            .gap_3()
            .items_center()
            .text_size(px(LEGEND_FONT_SIZE))
            .text_color(muted)
            .child(
                div()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(foreground)
                    .child(model.heading()),
            )
            .child(legend(
                marker(LEGEND_MARKER).bg(success).into_any_element(),
                "suggested",
            ))
            .child(legend(
                marker(LEGEND_CANDIDATE_MARKER).bg(muted).into_any_element(),
                "candidate",
            ))
            .children(model.frame.is_none().then(|| {
                legend(
                    marker(LEGEND_BLOCK_MARKER)
                        .border_1()
                        .border_color(muted.opacity(BLOCK_GRID_OPACITY))
                        .into_any_element(),
                    "block grid",
                )
            }))
            .child(legend(letter("D"), "descale fit"))
            .child(legend(letter("J"), "JPEG fit"))
            .child(div().flex_1())
            .child(
                div()
                    .id(("chart-controls", axis))
                    .tooltip(ui::tooltip(CHART_CONTROLS_HINT))
                    .child(Icon::new(IconName::Info).size_3()),
            )
            .child(Self::scale_toggle(axis, scale, cx))
    }

    /// A `lin | log` switch for the x scale shared by both plots of a chart.
    fn scale_toggle(axis: usize, current: AxisScale, cx: &Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (muted, foreground, border, accent) = (
            theme.muted_foreground,
            theme.foreground,
            theme.border,
            theme.primary,
        );
        let segment = |scale: AxisScale| {
            let active = scale == current;
            let id: SharedString = format!("x-scale-{axis}-{}", scale.label()).into();
            let base = div()
                .id(id.clone())
                .px_1()
                .rounded_sm()
                .cursor_pointer()
                .text_color(if active { foreground } else { muted })
                .child(scale.label())
                .hover(move |style| style.bg(muted.opacity(HOVER_FILL_OPACITY)))
                .on_click(cx.listener(move |app, _: &ClickEvent, _, cx| {
                    app.set_chart_scale(axis, scale, cx);
                }));
            if active {
                fade_in(base.bg(accent.opacity(ACTIVE_FILL_OPACITY)), id).into_any_element()
            } else {
                base.into_any_element()
            }
        };
        h_flex()
            .gap_1()
            .items_center()
            .child(div().child(X_SCALE_LABEL))
            .child(
                h_flex()
                    .rounded_sm()
                    .border_1()
                    .border_color(border)
                    .children(AxisScale::ALL.map(segment)),
            )
    }
}
