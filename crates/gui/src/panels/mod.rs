//! The modal panels: the settings and ffmpeg dialogs, and what they do to the engine.

mod ffmpeg;
mod settings;

use gpui::{
    AnyElement, Context, IntoElement, ParentElement, Styled, div, prelude::*, px, relative,
};
use gpui_component::ActiveTheme as _;

use crate::app::TruresApp;
use crate::ffmpeg_flow::FfmpegStep;

const PANEL_WIDTH: f32 = 440.0;
const PANEL_MAX_WIDTH_FRACTION: f32 = 0.95;
const BACKDROP_OPACITY: f32 = 0.45;

/// Whether the engine in use can find ffmpeg, learned on a worker thread.
pub(crate) enum FfmpegStatus {
    Checking,
    Found(String),
    Missing,
}

pub(crate) enum Panel {
    None,
    Settings(SettingsPanel),
    Ffmpeg(FfmpegStep),
}

use settings::SettingsPanel;
pub(crate) use settings::load_settings;

impl TruresApp {
    pub(crate) fn render_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let card = match &self.panel {
            Panel::None => return div().into_any_element(),
            Panel::Settings(panel) => self.render_settings(panel, cx),
            Panel::Ffmpeg(step) => Self::render_ffmpeg(step, cx),
        };
        let theme = cx.theme();
        div()
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .bg(gpui::black().opacity(BACKDROP_OPACITY))
            .occlude()
            .child(
                card.w(px(PANEL_WIDTH))
                    .max_w(relative(PANEL_MAX_WIDTH_FRACTION))
                    .p_4()
                    .gap_2()
                    .rounded_lg()
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.background),
            )
            .into_any_element()
    }
}
