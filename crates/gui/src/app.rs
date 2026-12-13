//! The main window: one open file, the top bar, and the analysis or downscale view of it.

use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use gpui::{
    Bounds, Context, DispatchPhase, ExternalPaths, FocusHandle, IntoElement, MouseMoveEvent,
    MouseUpEvent, ParentElement, PathPromptOptions, Pixels, Point, Render, SharedString, Styled,
    Subscription, Window, actions, canvas, div, prelude::*, px,
};
use gpui_component::button::Button;
use gpui_component::{ActiveTheme as _, Theme, v_flex};
use trures_engine::{CancelToken, Engine, EngineConfig, FailureKind, FileReport, Settings};

use crate::chart::PlotKind;
use crate::downscale::Downscale;
use crate::insight::{self, CHART_COUNT, Insight};
use crate::motion::fade_in;
use crate::panels::{FfmpegStatus, Panel};
use crate::status::{Stage, Status};
use crate::worker::{self, AppEvent, Generation, Workers};

actions!(trures, [ToggleDiff, ClearSelection]);

const KEY_CONTEXT: &str = "Trures";
const FFMPEG_MISSING_HINT: &str = "open Settings to install or pick one";
const DROP_HINT: &str = "Drop an image or video here";
const MUTED_FILL_OPACITY: f32 = 0.35;
/// How long closing the window waits for a running analysis to stop its ffmpeg children.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum Mode {
    Analysis,
    Downscale,
}

impl Mode {
    pub(crate) const ALL: [(Self, &'static str); 2] = [
        (Self::Analysis, "Analysis"),
        (Self::Downscale, "Downscale test"),
    ];
}

pub(crate) struct OpenFile {
    pub(crate) path: PathBuf,
    pub(crate) bytes: Option<u64>,
    pub(crate) status: Status,
    pub(crate) report: Option<Arc<FileReport>>,
    pub(crate) insight: Option<Insight>,
    cancel: CancelToken,
}

impl OpenFile {
    pub(crate) fn name(&self) -> String {
        self.path.file_name().map_or_else(
            || self.path.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        )
    }
}

/// The candidate under the pointer in one of the axis charts.
#[derive(Clone, Copy)]
pub(crate) struct ChartHover {
    pub(crate) axis: usize,
    pub(crate) dot: usize,
    pub(crate) at: Point<Pixels>,
}

/// A press in a chart that may become a pan (it moved) or a click (it did not).
#[derive(Clone, Copy)]
pub(crate) struct ChartDrag {
    pub(crate) axis: usize,
    pub(crate) origin: Point<Pixels>,
    /// The x range on show when the press landed.
    pub(crate) start: (f32, f32),
    /// The plot the press landed in and the y range it showed, which the drag pans.
    pub(crate) plot_start: Option<(PlotKind, (f32, f32))>,
    pub(crate) moved: bool,
}

pub(crate) struct TruresApp {
    pub(crate) file: Option<OpenFile>,
    pub(crate) file_generation: Generation,
    pub(crate) mode: Mode,
    pub(crate) hover: Option<ChartHover>,
    pub(crate) chart_drag: Option<ChartDrag>,
    pub(crate) chart_bounds: [Rc<Cell<Bounds<Pixels>>>; CHART_COUNT],
    pub(crate) downscale: Downscale,
    pub(crate) engine: Arc<Engine>,
    pub(crate) settings: Settings,
    pub(crate) settings_path: Option<PathBuf>,
    /// One line about something that went wrong outside the open file.
    pub(crate) notice: Option<String>,
    pub(crate) events: async_channel::Sender<AppEvent>,
    pub(crate) workers: Workers,
    pub(crate) engine_generation: Generation,
    pub(crate) ffmpeg_status: FfmpegStatus,
    /// Set while a located result should resume a waiting file or update the ffmpeg panel.
    pub(crate) awaiting_located: bool,
    pub(crate) panel: Panel,
    pub(crate) focus: FocusHandle,
    _appearance: Subscription,
    _shutdown: Subscription,
    _inputs: Vec<Subscription>,
}

pub(crate) fn engine_config(settings: &Settings) -> EngineConfig {
    EngineConfig {
        checks: true,
        ffmpeg_missing_hint: Some(FFMPEG_MISSING_HINT.to_owned()),
        ..settings.engine_config()
    }
}

impl TruresApp {
    pub(crate) fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        Theme::sync_system_appearance(Some(window), cx);
        let appearance = window.observe_window_appearance(|window, cx| {
            Theme::sync_system_appearance(Some(window), cx);
        });
        let (events, inbox) = async_channel::unbounded();
        cx.spawn_in(window, async move |this, cx| {
            while let Ok(event) = inbox.recv().await {
                let handled =
                    this.update_in(cx, |app, window, cx| app.handle_event(event, window, cx));
                if handled.is_err() {
                    break;
                }
            }
        })
        .detach();

        let (settings, settings_path, notice) =
            crate::panels::load_settings(Settings::default_path());
        let engine = Arc::new(Engine::new(engine_config(&settings)));
        let workers = Workers::default();
        let shutdown = cx.on_app_quit(|app, _| {
            app.stop_all_work();
            async {}
        });
        let (downscale, input_subscriptions) =
            Downscale::new(window, cx, engine.clone(), workers.clone(), events.clone());
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let mut app = Self {
            file: None,
            file_generation: 0,
            mode: Mode::Analysis,
            hover: None,
            chart_drag: None,
            chart_bounds: std::array::from_fn(|_| Rc::default()),
            downscale,
            engine,
            settings,
            settings_path,
            notice,
            events,
            workers,
            engine_generation: 0,
            ffmpeg_status: FfmpegStatus::Checking,
            awaiting_located: false,
            panel: Panel::None,
            focus,
            _appearance: appearance,
            _shutdown: shutdown,
            _inputs: input_subscriptions,
        };
        app.reload_engine();
        app
    }

    /// Cancels the analysis and the downloads, then gives running tasks a moment to end so their
    /// ffmpeg children are stopped rather than orphaned.
    fn stop_all_work(&self) {
        if let Some(file) = &self.file {
            file.cancel.cancel();
        }
        self.downscale.cancel_loads();
        self.cancel_download();
        self.workers.wait_idle(SHUTDOWN_GRACE);
    }

    /// Applies the command-line choices before the first frame.
    pub(crate) fn apply_launch(
        &mut self,
        path: Option<PathBuf>,
        mode: Option<Mode>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(mode) = mode {
            self.mode = mode;
        }
        if let Some(path) = path {
            self.open_path(path, window, cx);
        }
    }

    /// Replaces the open file: its analysis and loads are cancelled and a new one starts.
    fn open_path(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(previous) = &self.file {
            previous.cancel.cancel();
        }
        self.downscale.cancel_loads();
        self.file_generation += 1;
        self.hover = None;
        self.chart_drag = None;
        self.notice = None;
        self.downscale.reset(window, cx);
        let cancel = CancelToken::new();
        self.file = Some(OpenFile {
            bytes: std::fs::metadata(&path).ok().map(|meta| meta.len()),
            path: path.clone(),
            status: Status::Analyzing(Stage::Decoding),
            report: None,
            insight: None,
            cancel: cancel.clone(),
        });
        worker::spawn_analysis(
            &self.workers,
            self.engine.clone(),
            self.file_generation,
            path,
            cancel,
            &self.events,
        );
        cx.notify();
    }

    /// Runs the analysis of the open file again, e.g. once ffmpeg is available.
    pub(crate) fn retry_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(path) = self.file.as_ref().map(|file| file.path.clone()) {
            self.open_path(path, window, cx);
        }
    }

    pub(crate) fn cancel_analysis(&self, cx: &mut Context<Self>) {
        if let Some(file) = &self.file {
            file.cancel.cancel();
            cx.notify();
        }
    }

    fn open_dropped(&mut self, paths: &[PathBuf], window: &mut Window, cx: &mut Context<Self>) {
        if let Some(path) = paths.iter().find(|path| path.is_file()) {
            self.open_path(path.clone(), window, cx);
        }
    }

    pub(crate) fn prompt_for_file(window: &mut Window, cx: &mut Context<Self>) {
        Self::pick_file(None, window, cx, Self::open_path);
    }

    /// Asks for one file and hands it to `then` once chosen.
    pub(crate) fn pick_file(
        prompt: Option<&'static str>,
        window: &Window,
        cx: &Context<Self>,
        then: impl FnOnce(&mut Self, PathBuf, &mut Window, &mut Context<Self>) + 'static,
    ) {
        let picked = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: prompt.map(Into::into),
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(Ok(Some(mut paths))) = picked.await
                && let Some(path) = paths.pop()
            {
                let _ = this.update_in(cx, |app, window, cx| then(app, path, window, cx));
            }
        })
        .detach();
    }

    pub(crate) fn set_mode(&mut self, mode: Mode, cx: &mut Context<Self>) {
        self.mode = mode;
        self.hover = None;
        self.start_frame_load_if_needed();
        cx.notify();
    }

    fn handle_event(&mut self, event: AppEvent, window: &mut Window, cx: &mut Context<Self>) {
        match event {
            AppEvent::Progress { file, stage } => {
                if file == self.file_generation
                    && let Some(open) = &mut self.file
                {
                    open.status = Status::Analyzing(stage);
                }
            }
            AppEvent::Finished { file, report } if file == self.file_generation => {
                self.finish_analysis(*report, window, cx);
            }
            AppEvent::Finished { .. } => {}
            AppEvent::FrameLoaded { request, frame } => self.downscale.frame_loaded(request, frame),
            AppEvent::RoundTripReady { request, outcome } => {
                self.downscale.round_trip_ready(request, outcome);
            }
            AppEvent::FfmpegPlanned(plan) => self.on_ffmpeg_planned(plan),
            AppEvent::FfmpegProgress(progress) => self.on_ffmpeg_progress(progress),
            AppEvent::FfmpegInstalled(result) => self.on_ffmpeg_installed(result),
            AppEvent::FfmpegLocated { generation, result } => {
                if generation == self.engine_generation {
                    self.on_ffmpeg_located(result, window, cx);
                }
            }
        }
        cx.notify();
    }

    fn finish_analysis(&mut self, report: FileReport, window: &mut Window, cx: &mut Context<Self>) {
        let Some(file) = &mut self.file else { return };
        let report = Arc::new(report);
        file.status = match (&report.error, report.failure) {
            (None, _) => Status::Done,
            (Some(_), Some(FailureKind::FfmpegMissing)) => Status::WaitingForFfmpeg,
            (Some(_), Some(FailureKind::Cancelled)) => Status::Cancelled,
            (Some(message), _) => Status::Failed(message.clone()),
        };
        file.insight = report.analysis.is_some().then(|| insight::build(&report));
        file.report = Some(report.clone());
        let waits_for_ffmpeg = matches!(file.status, Status::WaitingForFfmpeg);
        if let Some(insight) = &file.insight {
            self.downscale
                .analysis_ready(&file.path, &report, insight.suggested, window, cx);
        }
        let analyzed = file.insight.is_some();
        if waits_for_ffmpeg && matches!(self.panel, Panel::None) {
            self.open_ffmpeg_panel();
        }
        if analyzed {
            self.start_frame_load_if_needed();
        }
    }

    fn start_frame_load_if_needed(&mut self) {
        if self.mode == Mode::Downscale {
            self.downscale.load_frame_if_needed();
        }
    }

    /// The pointer moved anywhere in the window with a drag possibly under way.
    fn on_mouse_moved(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        if self.chart_drag_moved(event) {
            cx.notify();
        }
        let effect = self.downscale.drag_moved(event);
        self.apply_effect(effect, cx);
    }

    fn on_mouse_released(
        &mut self,
        event: &MouseUpEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.chart_released(event, window, cx);
        let effect = self.downscale.drag_released();
        self.apply_effect(effect, cx);
    }
}

impl Render for TruresApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let scale = window.scale_factor();
        self.downscale.scale = scale;
        // Before the release below, so the buffers this replaces are freed in this frame.
        self.downscale.refresh_if_stale();
        for image in self.downscale.take_retired() {
            cx.drop_image(image, Some(window));
        }
        let theme = cx.theme();
        let (background, foreground, muted, primary, border) = (
            theme.background,
            theme.foreground,
            theme.muted_foreground,
            theme.primary,
            theme.border,
        );
        let drop_target = theme.drop_target.opacity(MUTED_FILL_OPACITY);
        let entity = cx.entity();
        let (move_target, release_target) = (entity.clone(), entity);

        let body = match self.file.as_ref() {
            None => centered(div().text_color(muted).child(DROP_HINT)).into_any_element(),
            Some(file) => match (&file.status, file.insight.as_ref()) {
                (Status::Analyzing(_), _) => div().flex_1().into_any_element(),
                (Status::Failed(message), _) => {
                    centered(div().text_color(cx.theme().danger).child(message.clone()))
                        .into_any_element()
                }
                (Status::WaitingForFfmpeg, _) => centered(
                    Button::new("setup-ffmpeg")
                        .label("ffmpeg needed: set up")
                        .on_click(cx.listener(|app, _, _, cx| {
                            app.open_ffmpeg_panel();
                            cx.notify();
                        })),
                )
                .into_any_element(),
                (Status::Cancelled, _) => {
                    centered(div().text_color(muted).child("Cancelled")).into_any_element()
                }
                (Status::Done, Some(_)) => match self.mode {
                    Mode::Analysis => self.render_analysis(window, cx),
                    Mode::Downscale => self.render_downscale(window, cx),
                },
                (Status::Done, None) => {
                    centered(div().text_color(muted).child("No result")).into_any_element()
                }
            },
        };

        let done = matches!(
            self.file.as_ref().map(|file| &file.status),
            Some(Status::Done)
        );
        let view_id = SharedString::from(format!(
            "view-{}-{:?}-{done}",
            self.file_generation, self.mode
        ));
        let body = fade_in(v_flex().flex_1().min_h_0().child(body), view_id);
        v_flex()
            .size_full()
            .relative()
            .key_context(KEY_CONTEXT)
            .track_focus(&self.focus)
            .on_action(cx.listener(|app, _: &ClearSelection, _, cx| {
                if app.downscale.unpin() {
                    cx.notify();
                }
            }))
            .on_action(cx.listener(|app, _: &ToggleDiff, _, cx| {
                if app.mode == Mode::Downscale {
                    app.downscale.toggle_diff();
                    cx.notify();
                }
            }))
            .bg(background)
            .text_color(foreground)
            .text_sm()
            .can_drop(|dragged, _, _| dragged.is::<ExternalPaths>())
            .drag_over::<ExternalPaths>(move |style, _, _, _| {
                style.bg(drop_target).border_2().border_color(primary)
            })
            .on_drop(cx.listener(|app, paths: &ExternalPaths, window, cx| {
                app.open_dropped(paths.paths(), window, cx);
            }))
            .child(self.render_topbar(window, cx))
            .children(self.notice.as_ref().map(|notice| {
                div()
                    .px_2()
                    .py_0p5()
                    .text_xs()
                    .text_color(cx.theme().warning)
                    .border_b_1()
                    .border_color(border)
                    .child(notice.clone())
            }))
            .child(body)
            .child(self.render_hover_tooltip(cx))
            .child(self.render_panel(cx))
            .child(
                canvas(
                    |_, _, _| (),
                    move |_, (), window, _| {
                        let target = move_target.clone();
                        window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, cx| {
                            if phase == DispatchPhase::Bubble {
                                target.update(cx, |app, cx| app.on_mouse_moved(event, cx));
                            }
                        });
                        let target = release_target;
                        window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| {
                            if phase == DispatchPhase::Bubble {
                                target
                                    .update(cx, |app, cx| app.on_mouse_released(event, window, cx));
                            }
                        });
                    },
                )
                .absolute()
                .size(px(0.0)),
            )
    }
}

fn centered(content: impl IntoElement) -> gpui::Div {
    div()
        .flex_1()
        .flex()
        .items_center()
        .justify_center()
        .child(content)
}

impl gpui::Focusable for TruresApp {
    fn focus_handle(&self, _: &gpui::App) -> FocusHandle {
        self.focus.clone()
    }
}
