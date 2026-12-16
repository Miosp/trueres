//! The settings dialog and the settings file.

use std::path::PathBuf;

use gpui::{
    ClickEvent, Context, Entity, FontWeight, ParentElement, Styled, Window, div, prelude::*, px,
};
use gpui_component::button::{Button, ButtonVariants as _};
use gpui_component::input::{Input, InputState};
use gpui_component::{ActiveTheme as _, Disableable as _, Sizable as _, h_flex, v_flex};
use trures_engine::{Settings, SettingsError};

use crate::app::TruresApp;
use crate::crash_log;
use crate::ui;

use super::{FfmpegStatus, Panel};

const SETTINGS_INPUT_WIDTH: f32 = 90.0;

pub(crate) struct SettingsPanel {
    frames: Entity<InputState>,
    seconds: Entity<InputState>,
    error: Option<String>,
}

/// Loads the saved settings. A file that cannot be parsed is moved aside, never overwritten;
/// when the file cannot even be read, nothing is written back at all.
pub(crate) fn load_settings(path: Option<PathBuf>) -> (Settings, Option<PathBuf>, Option<String>) {
    let Some(file) = path.clone() else {
        return (Settings::default(), None, None);
    };
    match Settings::load_from(&file) {
        Ok(settings) => (settings, path, None),
        Err(SettingsError::Parse(error)) => {
            let notice = match Settings::set_aside(&file) {
                Ok(aside) => format!(
                    "Settings were unreadable ({error}); the file was kept as {}",
                    aside.display()
                ),
                Err(_) => format!("Settings were unreadable ({error}); using defaults"),
            };
            (Settings::default(), path, Some(notice))
        }
        Err(error) => (Settings::default(), None, Some(error.to_string())),
    }
}

impl TruresApp {
    pub(super) fn persist_settings(&mut self) {
        let Some(path) = &self.settings_path else {
            return;
        };
        self.notice = self
            .settings
            .save_to(path)
            .err()
            .map(|error| format!("Settings were not saved: {error}"));
    }

    pub(crate) fn open_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !matches!(self.panel, Panel::None | Panel::Settings(_)) {
            return;
        }
        let mut number_input = |value: String| {
            cx.new(|cx| {
                InputState::new(window, cx)
                    .default_value(value)
                    .validate(ui::digits_only)
            })
        };
        self.panel = Panel::Settings(SettingsPanel {
            frames: number_input(self.settings.max_frames.to_string()),
            seconds: number_input(self.settings.time_budget_secs.to_string()),
            error: None,
        });
        cx.notify();
    }

    fn save_settings(&mut self, cx: &mut Context<Self>) {
        let Panel::Settings(panel) = &mut self.panel else {
            return;
        };
        let parse = |input: &Entity<InputState>| input.read(cx).value().trim().parse::<u64>().ok();
        let (Some(frames), Some(seconds)) = (parse(&panel.frames), parse(&panel.seconds)) else {
            panel.error = Some("Enter whole numbers".to_owned());
            cx.notify();
            return;
        };
        self.settings = Settings {
            max_frames: frames as usize,
            time_budget_secs: seconds,
            ..self.settings.clone()
        }
        .sanitized();
        self.persist_settings();
        self.reload_engine();
        self.panel = Panel::None;
        cx.notify();
    }

    pub(super) fn render_settings(
        &self,
        panel: &SettingsPanel,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let muted = cx.theme().muted_foreground;
        let mono = cx.theme().mono_font_family.clone();
        let danger = cx.theme().danger;
        let ffmpeg_status = match &self.ffmpeg_status {
            FfmpegStatus::Checking => "checking\u{2026}".to_owned(),
            FfmpegStatus::Found(description) => description.clone(),
            FfmpegStatus::Missing => "not found".to_owned(),
        };
        let about = match crash_log::log_path() {
            Some(path) => format!(
                "Version {} \u{b7} crash log: {}",
                env!("CARGO_PKG_VERSION"),
                path.display()
            ),
            None => format!("Version {}", env!("CARGO_PKG_VERSION")),
        };
        let field = |label: &'static str, input: &Entity<InputState>| {
            h_flex()
                .items_center()
                .justify_between()
                .child(div().child(label))
                .child(
                    div()
                        .w(px(SETTINGS_INPUT_WIDTH))
                        .child(Input::new(input).small()),
                )
        };
        v_flex()
            .gap_2()
            .child(div().font_weight(FontWeight::SEMIBOLD).child("Settings"))
            .child(
                v_flex()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_family(mono)
                            .text_color(muted)
                            .child(format!("ffmpeg: {ffmpeg_status}")),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .child(Self::pick_ffmpeg_button("pick-ffmpeg", cx))
                            .child(
                                Button::new("auto-ffmpeg")
                                    .small()
                                    .label("Auto")
                                    .disabled(self.settings.ffmpeg_path.is_none())
                                    .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                                        app.use_ffmpeg_at(None, cx);
                                    })),
                            )
                            .child(
                                Button::new("download-ffmpeg")
                                    .small()
                                    .label("Download\u{2026}")
                                    .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                                        app.open_ffmpeg_panel();
                                        cx.notify();
                                    })),
                            ),
                    ),
            )
            .child(field("Frames per video", &panel.frames))
            .child(field("Seconds per video", &panel.seconds))
            .children(
                panel
                    .error
                    .clone()
                    .map(|error| div().text_color(danger).child(error)),
            )
            .child(div().text_xs().text_color(muted).child(about))
            .child(
                h_flex()
                    .gap_2()
                    .justify_end()
                    .child(
                        Button::new("settings-cancel")
                            .small()
                            .label("Cancel")
                            .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                                app.panel = Panel::None;
                                cx.notify();
                            })),
                    )
                    .child(
                        Button::new("settings-save")
                            .small()
                            .primary()
                            .label("Save")
                            .on_click(
                                cx.listener(|app, _: &ClickEvent, _, cx| app.save_settings(cx)),
                            ),
                    ),
            )
    }
}
