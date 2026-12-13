//! The viewer: the original and the round trip either side of the wipe divider, or the
//! difference heat map.

use gpui::{
    Context, CursorStyle, InteractiveElement as _, IntoElement, MouseButton, MouseDownEvent,
    ObjectFit, ParentElement, ScrollEvent, Styled, canvas, div, img, prelude::*, px,
};
use gpui_component::ActiveTheme as _;

use super::Load;
use crate::app::TruresApp;
use crate::motion::fade_in;
use crate::raster::PaneRect;
use crate::viewport::WIPE_GRAB_RADIUS;

const WHEEL_LINE_PIXELS: f32 = 24.0;
const DIVIDER_WIDTH: f32 = 2.0;
const HANDLE_WIDTH: f32 = 12.0;
const HANDLE_HEIGHT: f32 = 30.0;
const TAG_OPACITY: f32 = 0.6;
const DIVIDER_OPACITY: f32 = 0.85;
const HANDLE_HOVER_OPACITY: f32 = 0.75;
const DIVIDER_HOVER_WIDTH: f32 = 3.0;

impl TruresApp {
    pub(super) fn render_viewer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (muted, border, backdrop) = (theme.muted_foreground, theme.border, theme.secondary);
        let state = &self.downscale;
        let pane = state.pane.clone();
        let scale = state.scale;

        let viewer = div()
            .id("viewer")
            .flex_1()
            .min_h_0()
            .relative()
            .overflow_hidden()
            .bg(backdrop)
            .cursor(if state.is_panning() {
                CursorStyle::ClosedHand
            } else {
                CursorStyle::OpenHand
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|app, event: &MouseDownEvent, window, cx| {
                    window.focus(&app.focus, cx);
                    let effect = app
                        .downscale
                        .viewer_pressed(event.position, event.click_count);
                    app.apply_effect(effect, cx);
                }),
            )
            .on_scroll(cx.listener(|app, event: &ScrollEvent, _, cx| {
                let delta = event.delta.pixel_delta(px(WHEEL_LINE_PIXELS)).y;
                let effect = app.downscale.viewer_scrolled(event.position, delta);
                app.apply_effect(effect, cx);
            }))
            .child(
                canvas(move |area, _, _| pane.set(area), |_, (), _, _| {})
                    .absolute()
                    .size_full(),
            );

        let (Some(_), Some(images)) = (&state.frame, &state.images) else {
            let text = match &state.load {
                Load::Failed(message) => message.clone(),
                _ => "Loading\u{2026}".to_owned(),
            };
            return viewer.child(
                div()
                    .size_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_color(muted)
                    .child(text),
            );
        };
        let (width, height) = (images.pane.0 as f32 / scale, images.pane.1 as f32 / scale);
        let layer = |image: &std::sync::Arc<gpui::RenderImage>, shift: f32| {
            let rect = images.rect.unwrap_or(PaneRect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            });
            img(image.clone())
                .object_fit(ObjectFit::Fill)
                .absolute()
                .top(px(rect.y as f32 / scale))
                .left(px(rect.x as f32 / scale + shift))
                .w(px(rect.width as f32 / scale))
                .h(px(rect.height as f32 / scale))
        };
        let tag = |text: &str| {
            div()
                .absolute()
                .px_1()
                .rounded_sm()
                .text_sm()
                .bg(backdrop.opacity(TAG_OPACITY))
                .text_color(muted)
                .child(text.to_owned())
        };
        let mut content = div().absolute().size_full();
        if let Some(difference) = images
            .difference
            .as_ref()
            .filter(|_| state.shows_difference())
        {
            content = content
                .child(layer(difference, 0.0))
                .child(tag(&state.difference_label()).top_1().left_1());
        } else if let Some(original) = &images.original {
            content = content.child(layer(original, 0.0));
            if let Some(round_trip) = &images.round_trip {
                let (divider_x, _) = state.wipe.round_trip_span(width);
                content = content
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left(px(divider_x))
                            .right_0()
                            .overflow_hidden()
                            .child(layer(round_trip, -divider_x)),
                    )
                    .child(Self::render_divider(divider_x, height, border, cx))
                    .child(tag("original").top_1().left_1())
                    .child(tag("round trip").top_1().right_1());
            }
        }
        // A new id per layer set, so switching the difference view fades like the first load.
        let content_id = (
            "viewer-content",
            self.file_generation as usize * 2 + usize::from(state.shows_difference()),
        );
        viewer.child(fade_in(content, content_id)).child(
            tag(&format!("{}%", state.viewport.percent()))
                .bottom_1()
                .right_1(),
        )
    }

    /// The wipe divider: a wide grab zone around a thin line and a handle that light up on hover.
    pub(super) fn render_divider(
        divider_x: f32,
        height: f32,
        border: gpui::Hsla,
        cx: &Context<Self>,
    ) -> impl IntoElement {
        let primary = cx.theme().primary;
        let zone = WIPE_GRAB_RADIUS * 2.0;
        div()
            .id("divider")
            .group("divider")
            .absolute()
            .top_0()
            .bottom_0()
            .left(px(divider_x - zone / 2.0))
            .w(px(zone))
            .cursor_ew_resize()
            .child(
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(px((zone - DIVIDER_WIDTH) / 2.0))
                    .w(px(DIVIDER_WIDTH))
                    .bg(gpui::white().opacity(DIVIDER_OPACITY))
                    .group_hover("divider", move |style| {
                        style
                            .left(px((zone - DIVIDER_HOVER_WIDTH) / 2.0))
                            .w(px(DIVIDER_HOVER_WIDTH))
                            .bg(primary)
                    }),
            )
            .child(
                div()
                    .absolute()
                    .top(px((height - HANDLE_HEIGHT) / 2.0))
                    .left(px((zone - HANDLE_WIDTH) / 2.0))
                    .w(px(HANDLE_WIDTH))
                    .h(px(HANDLE_HEIGHT))
                    .rounded_md()
                    .border_1()
                    .border_color(border)
                    .bg(gpui::white())
                    .group_hover("divider", move |style| {
                        style.bg(primary.opacity(HANDLE_HOVER_OPACITY))
                    }),
            )
    }
}
