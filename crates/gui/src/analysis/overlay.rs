//! What floats over the charts: the pinned selection's label and the hovered candidate's tooltip.

use gpui::{
    AnyElement, ClickEvent, Context, FontWeight, InteractiveElement as _, IntoElement, MouseButton,
    ParentElement, StatefulInteractiveElement as _, Styled, div, point, px,
};
use gpui_component::{ActiveTheme as _, h_flex, v_flex};

use crate::app::{Mode, TruresApp};
use crate::chart::{AxisChart, ChartState, Layout};
use crate::floating::beside;
use crate::motion::fade_in;

use super::HOVER_FILL_OPACITY;
use crate::ui;

const TOOLTIP_OFFSET: f32 = 14.0;
const SELECTION_LABEL_GAP: f32 = 6.0;
/// Spaces the animation ids of one chart's overlays apart from the next chart's.
const FADE_ID_STRIDE: usize = 100_000;
const TEST_ACTION_LABEL: &str = "Test \u{2192}";

impl TruresApp {
    /// The pinned selection's label beside its line, with the jump to the downscale test.
    pub(super) fn render_selection_label(
        &self,
        axis: usize,
        model: &AxisChart,
        size: usize,
        state: ChartState,
        cx: &Context<Self>,
    ) -> AnyElement {
        let area = self.chart_bounds[axis].get();
        let layout = Layout::of(area);
        let theme = cx.theme();
        let accent = theme.primary;
        let at = point(
            area.origin.x + px(layout.x_px(size as f32, state.x)),
            area.origin.y + px(layout.score_top),
        );
        let label = ui::popover_card(
            h_flex()
                .id(("selection", axis))
                .gap_2()
                .px_2()
                .py_0p5()
                .items_center(),
            theme,
        )
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .child(model.readout(size).text())
        .child(
            div()
                .id(("test-selection", axis))
                .px_1()
                .rounded_sm()
                .cursor_pointer()
                .text_color(accent)
                .font_weight(FontWeight::MEDIUM)
                .hover(move |style| style.bg(accent.opacity(HOVER_FILL_OPACITY)))
                .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                    app.set_mode(Mode::Downscale, cx);
                }))
                .child(TEST_ACTION_LABEL),
        );
        beside(
            at,
            SELECTION_LABEL_GAP,
            fade_in(label, ("selection-fade", axis * FADE_ID_STRIDE + size)),
        )
    }

    /// The tooltip of the candidate under the pointer, drawn above everything else and moved to
    /// the pointer's other side where it would leave the window.
    pub(crate) fn render_hover_tooltip(&self, cx: &Context<Self>) -> AnyElement {
        let dot = self.hover.and_then(|hover| {
            let chart = &self.file.as_ref()?.insight.as_ref()?.charts[hover.axis];
            Some((hover, chart.dots.get(hover.dot)?))
        });
        let Some((hover, dot)) = dot else {
            return div().into_any_element();
        };
        let tooltip = ui::popover_card(v_flex().px_2().py_1(), cx.theme()).children(
            dot.tooltip_lines()
                .into_iter()
                .map(|line| div().child(line)),
        );
        beside(
            hover.at,
            TOOLTIP_OFFSET,
            fade_in(
                tooltip,
                ("tooltip", hover.axis * FADE_ID_STRIDE + hover.dot),
            ),
        )
    }
}
