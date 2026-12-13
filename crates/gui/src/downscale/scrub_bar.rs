//! The video scrubber under the viewer.

use gpui::{
    AnyElement, Context, CursorStyle, InteractiveElement as _, IntoElement, MouseButton,
    MouseDownEvent, ParentElement, Styled, canvas, div, px,
};
use gpui_component::ActiveTheme as _;

use super::Load;
use crate::app::TruresApp;
use crate::scrubber;
use crate::ui;

const SCRUBBER_HEIGHT: f32 = 30.0;
const TRACK_HEIGHT: f32 = 3.0;
const THUMB_WIDTH: f32 = 8.0;
const THUMB_HEIGHT: f32 = 14.0;
const THUMB_HOVER_GROWTH: f32 = 2.0;
const CLOCK_WIDTH: f32 = 48.0;
const HOVER_FILL_OPACITY: f32 = 0.25;
const GROUP: &str = "scrubber";

impl TruresApp {
    pub(super) fn render_scrubber(&self, cx: &Context<Self>) -> Option<AnyElement> {
        let scrub = self.downscale.scrub.as_ref()?;
        let theme = cx.theme();
        let (muted, border, primary) = (theme.muted_foreground, theme.border, theme.primary);
        let bar = scrub.bar.clone();
        let width = bar.get().size.width.as_f32();
        let thumb_left = scrub.fraction * width - THUMB_WIDTH / 2.0;
        let loading = matches!(self.downscale.load, Load::Loading);
        let track = || {
            div()
                .absolute()
                .left_0()
                .right_0()
                .top(px((THUMB_HEIGHT - TRACK_HEIGHT) / 2.0))
                .h(px(TRACK_HEIGHT))
                .rounded_full()
        };
        let clock = |text: String| div().w(px(CLOCK_WIDTH)).child(text);
        Some(
            ui::bar(SCRUBBER_HEIGHT)
                .gap_2()
                .border_t_1()
                .border_color(border)
                .text_sm()
                .text_color(muted)
                .child(clock(scrubber::clock(scrubber::time_at(
                    scrub.fraction,
                    scrub.duration,
                ))))
                .child(
                    div()
                        .id(GROUP)
                        .flex_1()
                        .h(px(THUMB_HEIGHT))
                        .relative()
                        .group(GROUP)
                        .cursor(CursorStyle::PointingHand)
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|app, event: &MouseDownEvent, _, cx| {
                                let effect = app.downscale.scrub_pressed(event.position);
                                app.apply_effect(effect, cx);
                            }),
                        )
                        .child(
                            canvas(move |area, _, _| bar.set(area), |_, (), _, _| {})
                                .absolute()
                                .size_full(),
                        )
                        .child(track().bg(border))
                        .child(
                            div()
                                .absolute()
                                .left(px(thumb_left))
                                .w(px(THUMB_WIDTH))
                                .h(px(THUMB_HEIGHT))
                                .rounded_sm()
                                .bg(primary)
                                .group_hover(GROUP, move |style| {
                                    style
                                        .left(px(thumb_left - THUMB_HOVER_GROWTH / 2.0))
                                        .w(px(THUMB_WIDTH + THUMB_HOVER_GROWTH))
                                        .bg(primary)
                                }),
                        )
                        .child(
                            track()
                                .bg(primary.opacity(0.0))
                                .group_hover(GROUP, move |style| {
                                    style.bg(primary.opacity(HOVER_FILL_OPACITY))
                                }),
                        ),
                )
                .child(clock(if loading {
                    "\u{2026}".to_owned()
                } else {
                    scrubber::clock(scrub.duration)
                }))
                .into_any_element(),
        )
    }
}
