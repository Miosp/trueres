//! The ffmpeg dialog: finding, picking or downloading the executable, and the engine reload
//! that follows.

use std::path::PathBuf;
use std::sync::Arc;

use gpui::{ClickEvent, Context, FontWeight, ParentElement, Styled, Window, div, px};
use gpui_component::button::{Button, ButtonVariants as _};
use gpui_component::progress::Progress;
use gpui_component::{ActiveTheme as _, Sizable as _, h_flex, v_flex};
use trures_engine::ffmpeg_setup::{DownloadOffer, InstallPlan, SetupError};
use trures_engine::{CancelToken, Engine};
use trures_media::ffmpeg::download;

use crate::app::{TruresApp, engine_config};
use crate::ffmpeg_flow::{self, FfmpegStep, FlowOutcome};
use crate::status::Status;
use crate::worker;

use super::{FfmpegStatus, Panel};

const OFFER_LABEL_WIDTH: f32 = 64.0;
const PICK_FFMPEG_PROMPT: &str = "Select the ffmpeg executable";
const FFMPEG_UNAVAILABLE_MESSAGE: &str = "ffmpeg is needed for this file and was not found";

impl TruresApp {
    fn waiting_for_ffmpeg(&self) -> bool {
        matches!(
            self.file.as_ref().map(|file| &file.status),
            Some(Status::WaitingForFfmpeg)
        )
    }

    /// Starts a fresh engine and looks for its ffmpeg off the UI thread.
    pub(crate) fn reload_engine(&mut self) {
        self.engine = Arc::new(Engine::new(engine_config(&self.settings)));
        self.downscale.use_engine(self.engine.clone());
        self.engine_generation += 1;
        self.ffmpeg_status = FfmpegStatus::Checking;
        worker::spawn_locate(
            &self.workers,
            self.engine.clone(),
            self.engine_generation,
            &self.events,
        );
    }

    pub(crate) fn on_ffmpeg_located(
        &mut self,
        result: Result<String, String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.ffmpeg_status = match &result {
            Ok(description) => FfmpegStatus::Found(description.clone()),
            Err(_) => FfmpegStatus::Missing,
        };
        if !std::mem::take(&mut self.awaiting_located) {
            return;
        }
        let on_ffmpeg_panel = matches!(self.panel, Panel::Ffmpeg(_));
        match result {
            Ok(_) => {
                if on_ffmpeg_panel {
                    self.panel = Panel::None;
                }
                if self.waiting_for_ffmpeg() {
                    self.retry_file(window, cx);
                }
            }
            Err(reason) if on_ffmpeg_panel => {
                self.panel = Panel::Ffmpeg(FfmpegStep::Failed(reason));
            }
            Err(_) => {}
        }
    }

    pub(crate) fn on_ffmpeg_planned(&mut self, plan: Result<InstallPlan, String>) {
        if matches!(self.panel, Panel::Ffmpeg(FfmpegStep::Checking)) {
            self.apply_flow(ffmpeg_flow::on_planned(plan));
        }
    }

    pub(crate) fn on_ffmpeg_progress(&mut self, progress: download::Progress) {
        if let Panel::Ffmpeg(FfmpegStep::Downloading {
            progress: shown, ..
        }) = &mut self.panel
        {
            *shown = progress;
        }
    }

    pub(crate) fn on_ffmpeg_installed(&mut self, result: Result<(), SetupError>) {
        if matches!(self.panel, Panel::Ffmpeg(FfmpegStep::Downloading { .. })) {
            self.apply_flow(ffmpeg_flow::on_installed(result));
        }
    }

    fn apply_flow(&mut self, outcome: FlowOutcome) {
        match outcome {
            FlowOutcome::Show(step) => self.panel = Panel::Ffmpeg(step),
            FlowOutcome::Installed => {
                self.panel = Panel::Ffmpeg(FfmpegStep::Verifying);
                self.reload_engine();
                self.awaiting_located = true;
            }
            FlowOutcome::Dismissed => self.dismiss_ffmpeg_panel(),
        }
    }

    pub(crate) fn open_ffmpeg_panel(&mut self) {
        if matches!(self.panel, Panel::Ffmpeg(_)) {
            return;
        }
        self.panel = Panel::Ffmpeg(FfmpegStep::Checking);
        worker::spawn_install_planning(&self.workers, &self.events);
    }

    fn close_ffmpeg_panel(&mut self) {
        if let Panel::Ffmpeg(FfmpegStep::Downloading { cancel, .. }) = &self.panel {
            cancel.cancel();
            return;
        }
        self.dismiss_ffmpeg_panel();
    }

    /// Declining ffmpeg: a file that was waiting for it is given up on.
    fn dismiss_ffmpeg_panel(&mut self) {
        self.panel = Panel::None;
        self.awaiting_located = false;
        if self.waiting_for_ffmpeg()
            && let Some(file) = &mut self.file
        {
            file.status = Status::Failed(FFMPEG_UNAVAILABLE_MESSAGE.to_owned());
        }
    }

    pub(crate) fn cancel_download(&self) {
        if let Panel::Ffmpeg(FfmpegStep::Downloading { cancel, .. }) = &self.panel {
            cancel.cancel();
        }
    }

    fn start_download(&mut self) {
        let Panel::Ffmpeg(FfmpegStep::Offer(offer)) = &self.panel else {
            return;
        };
        let offer: DownloadOffer = offer.clone();
        let cancel = CancelToken::new();
        let progress = download::Progress {
            bytes_done: 0,
            bytes_total: offer.resolved.entry.total_size(),
        };
        worker::spawn_install(&self.workers, offer, cancel.clone(), &self.events);
        self.panel = Panel::Ffmpeg(FfmpegStep::Downloading { progress, cancel });
    }

    /// The button that asks for the ffmpeg executable.
    pub(super) fn pick_ffmpeg_button(id: &'static str, cx: &Context<Self>) -> Button {
        Button::new(id)
            .small()
            .label("Pick\u{2026}")
            .on_click(cx.listener(|_, _: &ClickEvent, window, cx| {
                Self::pick_file(Some(PICK_FFMPEG_PROMPT), window, cx, |app, path, _, cx| {
                    app.use_ffmpeg_at(Some(path), cx);
                });
            }))
    }

    /// Remembers the chosen ffmpeg (or none, for automatic search) and retries what waited.
    pub(super) fn use_ffmpeg_at(&mut self, path: Option<PathBuf>, cx: &mut Context<Self>) {
        self.settings.ffmpeg_path = path;
        self.persist_settings();
        self.reload_engine();
        self.awaiting_located = self.waiting_for_ffmpeg() || matches!(self.panel, Panel::Ffmpeg(_));
        cx.notify();
    }

    pub(super) fn render_ffmpeg(step: &FfmpegStep, cx: &mut Context<Self>) -> gpui::Div {
        let theme = cx.theme();
        let (muted, danger) = (theme.muted_foreground, theme.danger);
        let title = div().font_weight(FontWeight::SEMIBOLD).child("ffmpeg");
        let pick = Self::pick_ffmpeg_button("ffmpeg-pick", cx);
        let cancel = |label: &'static str| {
            Button::new("ffmpeg-cancel")
                .small()
                .label(label)
                .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                    app.close_ffmpeg_panel();
                    cx.notify();
                }))
        };
        match step {
            FfmpegStep::Checking => v_flex()
                .gap_2()
                .child(title)
                .child(Progress::new("ffmpeg-checking").loading(true))
                .child(h_flex().justify_end().child(cancel("Cancel"))),
            FfmpegStep::Offer(offer) => v_flex()
                .gap_2()
                .child(title)
                .children(
                    ffmpeg_flow::offer_rows(offer)
                        .into_iter()
                        .map(|(label, value)| {
                            h_flex()
                                .gap_2()
                                .items_start()
                                .child(
                                    div()
                                        .w(px(OFFER_LABEL_WIDTH))
                                        .flex_none()
                                        .text_xs()
                                        .text_color(muted)
                                        .child(label),
                                )
                                .child(div().flex_1().min_w_0().text_xs().child(value))
                        }),
                )
                .child(
                    h_flex()
                        .justify_end()
                        .gap_2()
                        .child(cancel("Cancel"))
                        .child(pick)
                        .child(
                            Button::new("ffmpeg-download")
                                .small()
                                .primary()
                                .label("Download")
                                .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                                    app.start_download();
                                    cx.notify();
                                })),
                        ),
                ),
            FfmpegStep::Downloading { progress, .. } => v_flex()
                .gap_2()
                .child(title)
                .child(div().child(format!(
                    "{} of {}",
                    ffmpeg_flow::format_mebibytes(progress.bytes_done),
                    ffmpeg_flow::format_mebibytes(progress.bytes_total),
                )))
                .child(Progress::new("ffmpeg-progress").value(ffmpeg_flow::percent_done(*progress)))
                .child(h_flex().justify_end().child(cancel("Cancel"))),
            FfmpegStep::Verifying => v_flex()
                .gap_2()
                .child(title)
                .child(Progress::new("ffmpeg-verifying").loading(true))
                .child(h_flex().justify_end().child(cancel("Cancel"))),
            FfmpegStep::Failed(reason) => v_flex()
                .gap_2()
                .child(title)
                .child(div().text_color(danger).child(reason.clone()))
                .child(
                    h_flex()
                        .justify_end()
                        .gap_2()
                        .child(cancel("Close"))
                        .child(pick),
                ),
        }
    }
}
