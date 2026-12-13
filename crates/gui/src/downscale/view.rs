//! The Downscale view: a slim bar, the viewer with its wipe, and the video scrubber.

use gpui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window};
use gpui_component::v_flex;

use super::Effect;
use crate::app::TruresApp;

impl TruresApp {
    pub(crate) fn render_downscale(
        &mut self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.downscale.scale = window.scale_factor();
        if self.downscale.needs_refresh() && !self.downscale.refresh_scheduled {
            self.downscale.refresh_scheduled = true;
            cx.spawn(async move |this, cx| {
                let _ = this.update(cx, |app, cx| {
                    app.downscale.refresh_images();
                    cx.notify();
                });
            })
            .detach();
        }
        let scrubber = self.render_scrubber(cx);
        v_flex()
            .flex_1()
            .min_h_0()
            .child(self.render_size_bar(cx))
            .child(self.render_viewer(cx))
            .children(scrubber)
            .into_any_element()
    }

    pub(crate) fn apply_effect(&mut self, effect: Effect, cx: &mut Context<Self>) {
        match effect {
            Effect::None => {}
            Effect::Redraw => cx.notify(),
            Effect::Rerender => {
                self.downscale.invalidate();
                cx.notify();
            }
        }
    }
}
