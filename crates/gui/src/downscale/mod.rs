//! The downscale test: the colour frame, the chosen size and kernel, and the round trip on a
//! worker. Its viewer pans, zooms and wipes, and its views draw the bar, the pictures and the
//! video scrubber.

mod images;
mod interaction;
mod pane;
mod scrub_bar;
mod size_bar;
mod view;

use self::images::Images;
use self::interaction::Drag;
pub(crate) use self::interaction::Effect;

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use gpui::{
    App, AppContext as _, Bounds, Context, Entity, Pixels, RenderImage, Subscription, Window,
};
use gpui_component::input::{InputEvent, InputState};
use trures_core::resample::Kernel;
use trures_core::{Basis, Rect};
use trures_engine::{CancelToken, Checks, Engine, FileReport};
use trures_media::RgbFrame;

use crate::app::TruresApp;
use crate::aspect::{self, HEIGHT, WIDTH};
use crate::candidates::Size;
use crate::raster::Quality;
use crate::round_trip::{self, RoundTrip};
use crate::scrubber;
use crate::ui;
use crate::viewport::{Viewport, Wipe};
use crate::worker::{self, AppEvent, FrameRequest, Generation, Workers};

const DEFAULT_KERNEL: Kernel = Kernel::MITCHELL;

enum Load {
    Idle,
    Loading,
    Failed(String),
}

/// Whether editing one side of the target moves the other to keep the content's aspect ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AspectLock {
    Linked,
    Independent,
}

impl AspectLock {
    fn toggled(self) -> Self {
        match self {
            Self::Linked => Self::Independent,
            Self::Independent => Self::Linked,
        }
    }
}

/// Whether the chart selection marker is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Selection {
    /// The target was only suggested.
    Suggested,
    /// The user chose the target, and Esc has not cleared it since.
    Pinned,
}

/// Whether the kernel follows the chosen size or was picked from the menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KernelPick {
    Fitted,
    Chosen,
}

/// What the viewer shows of the round trip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Comparison {
    /// The original and the round trip either side of the wipe divider.
    Wipe,
    /// The difference heat map.
    Difference,
}

impl Comparison {
    fn toggled(self) -> Self {
        match self {
            Self::Wipe => Self::Difference,
            Self::Difference => Self::Wipe,
        }
    }
}

/// How the viewport is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    /// The picture is fitted to the pane again whenever the pane changes.
    FitPane,
    /// The user zoomed or panned.
    Free,
}

struct Scrub {
    duration: f64,
    pub(crate) fraction: f32,
    bar: Rc<Cell<Bounds<Pixels>>>,
}

pub(crate) struct Downscale {
    width_input: Entity<InputState>,
    height_input: Entity<InputState>,
    pub(crate) target: Size,
    aspect_lock: AspectLock,
    selection: Selection,
    pub(crate) kernel: Kernel,
    kernel_pick: KernelPick,
    /// The best-fitting kernel of each candidate size, per axis.
    best_kernels: [Vec<(usize, Kernel)>; 2],
    comparison: Comparison,
    wipe: Wipe,
    path: Option<PathBuf>,
    content_size: Size,
    content_rect: Option<Rect>,
    pub(crate) frame: Option<Arc<RgbFrame>>,
    load: Load,
    frame_request: Generation,
    frame_cancel: CancelToken,
    pub(crate) round_trip: Option<RoundTrip>,
    round_trip_pending: bool,
    round_trip_request: Generation,
    round_trip_cancel: CancelToken,
    viewport: Viewport,
    framing: Framing,
    pub(crate) pane: Rc<Cell<Bounds<Pixels>>>,
    pub(crate) scale: f32,
    images: Option<Images>,
    /// Replaced buffers whose GPU copies the window still has to release.
    retired: Vec<Arc<RenderImage>>,
    /// The quality of the buffers on screen; a preview waits for a full draw.
    drawn_quality: Quality,
    refresh_scheduled: bool,
    /// The viewport moved since the buffers were drawn. Pointer events arrive far faster than
    /// frames, so they only set this and the next frame draws once.
    stale: bool,
    drag: Option<Drag>,
    scrub: Option<Scrub>,
    engine: Arc<Engine>,
    workers: Workers,
    events: async_channel::Sender<AppEvent>,
}

impl Downscale {
    pub(crate) fn new(
        window: &mut Window,
        cx: &mut Context<TruresApp>,
        engine: Arc<Engine>,
        workers: Workers,
        events: async_channel::Sender<AppEvent>,
    ) -> (Self, Vec<Subscription>) {
        let input =
            |placeholder: &'static str, window: &mut Window, cx: &mut Context<TruresApp>| {
                cx.new(|cx| {
                    InputState::new(window, cx)
                        .placeholder(placeholder)
                        .validate(ui::digits_only)
                })
            };
        let width_input = input("W", window, cx);
        let height_input = input("H", window, cx);
        let subscriptions = [(WIDTH, &width_input), (HEIGHT, &height_input)]
            .into_iter()
            .map(|(axis, state)| {
                cx.subscribe_in(
                    state,
                    window,
                    move |app, _, event: &InputEvent, window, cx| {
                        if matches!(event, InputEvent::Change) {
                            app.downscale.size_typed(axis, window, cx);
                        }
                    },
                )
            })
            .collect();
        (
            Self {
                width_input,
                height_input,
                target: (0, 0),
                aspect_lock: AspectLock::Linked,
                selection: Selection::Suggested,
                kernel: DEFAULT_KERNEL,
                kernel_pick: KernelPick::Fitted,
                best_kernels: [Vec::new(), Vec::new()],
                comparison: Comparison::Wipe,
                wipe: Wipe::default(),
                path: None,
                content_size: (0, 0),
                content_rect: None,
                frame: None,
                load: Load::Idle,
                frame_request: 0,
                frame_cancel: CancelToken::new(),
                round_trip: None,
                round_trip_pending: false,
                round_trip_request: 0,
                round_trip_cancel: CancelToken::new(),
                viewport: Viewport {
                    zoom: 1.0,
                    offset: (0.0, 0.0),
                },
                framing: Framing::FitPane,
                pane: Rc::default(),
                scale: 1.0,
                images: None,
                retired: Vec::new(),
                drawn_quality: Quality::Full,
                refresh_scheduled: false,
                stale: false,
                drag: None,
                scrub: None,
                engine,
                workers,
                events,
            },
            subscriptions,
        )
    }

    pub(crate) fn use_engine(&mut self, engine: Arc<Engine>) {
        self.engine = engine;
    }

    pub(crate) fn cancel_loads(&self) {
        self.frame_cancel.cancel();
        self.round_trip_cancel.cancel();
    }

    /// Forgets everything about the previous file.
    pub(crate) fn reset(&mut self, window: &mut Window, cx: &mut App) {
        self.cancel_loads();
        self.frame_request += 1;
        self.round_trip_request += 1;
        self.path = None;
        self.frame = None;
        self.load = Load::Idle;
        self.round_trip = None;
        self.round_trip_pending = false;
        self.retire_images();
        self.scrub = None;
        self.drag = None;
        self.framing = Framing::FitPane;
        self.wipe = Wipe::default();
        self.kernel_pick = KernelPick::Fitted;
        self.best_kernels = [Vec::new(), Vec::new()];
        self.target = (0, 0);
        self.selection = Selection::Suggested;
        self.write_inputs(window, cx);
    }

    /// The analysis is done: pick the starting size and kernel, and note the clip's length.
    pub(crate) fn analysis_ready(
        &mut self,
        path: &Path,
        report: &FileReport,
        suggested: Option<Size>,
        window: &mut Window,
        cx: &mut App,
    ) {
        let Some(analysis) = &report.analysis else {
            return;
        };
        self.path = Some(path.to_path_buf());
        self.content_size = (analysis.width.length, analysis.height.length);
        self.content_rect = report.letterbox.as_ref().map(|bars| bars.letterbox.content);
        self.best_kernels = report.checks.as_ref().map(best_kernels).unwrap_or_default();
        self.target = suggested.unwrap_or(self.content_size);
        // Axes scaled differently are edited one at a time.
        self.aspect_lock = if report.verdict_basis == Some(Basis::PerAxis) {
            AspectLock::Independent
        } else {
            AspectLock::Linked
        };
        self.selection = Selection::Suggested;
        self.kernel = self.fit_kernel().unwrap_or(DEFAULT_KERNEL);
        self.scrub = report
            .video
            .as_ref()
            .and_then(|video| video.info.duration_seconds)
            .filter(|&duration| duration > 0.0)
            .map(|duration| Scrub {
                duration,
                fraction: scrubber::INITIAL_FRACTION,
                bar: Rc::default(),
            });
        self.write_inputs(window, cx);
    }

    fn fit_kernel(&self) -> Option<Kernel> {
        kernel_for(&self.best_kernels, self.target)
    }

    fn write_inputs(&self, window: &mut Window, cx: &mut App) {
        let (width, height) = if self.target == (0, 0) {
            (String::new(), String::new())
        } else {
            (self.target.0.to_string(), self.target.1.to_string())
        };
        self.width_input
            .update(cx, |state, cx| state.set_value(width, window, cx));
        self.height_input
            .update(cx, |state, cx| state.set_value(height, window, cx));
    }

    fn scrub_seconds(&self) -> Option<f64> {
        self.scrub
            .as_ref()
            .map(|scrub| scrubber::time_at(scrub.fraction, scrub.duration))
    }

    /// Starts decoding the colour frame the first time the test is looked at.
    pub(crate) fn load_frame_if_needed(&mut self) {
        if self.path.is_some() && self.frame.is_none() && !matches!(self.load, Load::Loading) {
            self.spawn_frame_load();
        }
    }

    fn spawn_frame_load(&mut self) {
        let Some(path) = self.path.clone() else {
            return;
        };
        self.frame_cancel.cancel();
        self.frame_cancel = CancelToken::new();
        self.frame_request += 1;
        self.load = Load::Loading;
        worker::spawn_frame_load(
            &self.workers,
            self.engine.clone(),
            self.frame_request,
            FrameRequest {
                path,
                seconds: self.scrub_seconds(),
                content: self.content_rect,
            },
            self.frame_cancel.clone(),
            &self.events,
        );
    }

    pub(crate) fn frame_loaded(
        &mut self,
        request: Generation,
        frame: Result<Arc<RgbFrame>, String>,
    ) {
        if request != self.frame_request {
            return;
        }
        match frame {
            Ok(frame) => {
                self.frame = Some(frame);
                self.load = Load::Idle;
                self.round_trip = None;
                self.request_round_trip();
                self.refresh_images();
            }
            Err(message) => self.load = Load::Failed(message),
        }
    }

    /// Computes the round trip of the current frame for the target size and kernel, replacing
    /// whatever is running. The identity needs no worker.
    fn request_round_trip(&mut self) {
        let Some(frame) = self.frame.clone() else {
            return;
        };
        self.round_trip_cancel.cancel();
        self.round_trip_cancel = CancelToken::new();
        self.round_trip_request += 1;
        if round_trip::is_identity((frame.width, frame.height), self.target) {
            self.round_trip = Some(round_trip::identity(&frame));
            self.round_trip_pending = false;
            self.refresh_images();
            return;
        }
        self.round_trip_pending = true;
        worker::spawn_round_trip(
            &self.workers,
            frame,
            self.target,
            self.kernel,
            self.round_trip_request,
            self.round_trip_cancel.clone(),
            &self.events,
        );
    }

    pub(crate) fn round_trip_ready(&mut self, request: Generation, outcome: Option<RoundTrip>) {
        if request != self.round_trip_request {
            return;
        }
        self.round_trip_pending = false;
        if outcome.is_some() {
            self.round_trip = outcome;
            self.refresh_images();
        }
    }

    /// Sets the chosen size (both axes), keeps the inputs in step and recomputes.
    pub(crate) fn set_target(&mut self, target: Size, window: &mut Window, cx: &mut App) {
        self.choose_target(target);
        self.write_inputs(window, cx);
        self.request_round_trip();
    }

    /// Makes `target` the pinned size, with the kernel that fits it unless one was picked.
    fn choose_target(&mut self, target: Size) {
        self.target = target;
        self.selection = Selection::Pinned;
        if self.kernel_pick == KernelPick::Fitted
            && let Some(kernel) = self.fit_kernel()
        {
            self.kernel = kernel;
        }
    }

    /// Sets one axis (0 width, 1 height) to `size`, e.g. from a click on a chart. With the
    /// aspect ratio linked the other axis follows it.
    pub(crate) fn set_axis(&mut self, axis: usize, size: usize, window: &mut Window, cx: &mut App) {
        let size = size.clamp(1, aspect::side(self.content_size, axis).max(1));
        let target = self.linked_size(axis, size).unwrap_or_else(|| {
            let base = if self.target == (0, 0) {
                self.content_size
            } else {
                self.target
            };
            aspect::paired(axis, size, aspect::side(base, 1 - axis))
        });
        self.set_target(target, window, cx);
    }

    /// The size the linked aspect ratio gives when `axis` is `size`; `None` when not linked.
    fn linked_size(&self, axis: usize, size: usize) -> Option<Size> {
        match self.aspect_lock {
            AspectLock::Linked => aspect::locked_size(self.content_size, axis, size),
            AspectLock::Independent => None,
        }
    }

    fn input(&self, axis: usize) -> &Entity<InputState> {
        if axis == WIDTH {
            &self.width_input
        } else {
            &self.height_input
        }
    }

    fn toggle_aspect_lock(&mut self) {
        self.aspect_lock = self.aspect_lock.toggled();
    }

    /// An input was edited. Linked, the other side follows the edited one, which wins; unlinked,
    /// the size follows once both inputs hold one.
    fn size_typed(&mut self, axis: usize, window: &mut Window, cx: &mut Context<TruresApp>) {
        let read = |input: &Entity<InputState>| {
            input
                .read(cx)
                .value()
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|&size| size > 0)
        };
        let Some(typed) = read(self.input(axis)) else {
            return;
        };
        // The input the link wrote to answers with a change of its own, which is not an edit.
        let linked = self.linked_size(axis, typed);
        let target = match linked {
            Some(_) if typed == aspect::side(self.target, axis) => return,
            Some(target) => target,
            None => {
                let Some(other_side) = read(self.input(1 - axis)) else {
                    return;
                };
                aspect::paired(axis, typed, other_side)
            }
        };
        if target == self.target {
            return;
        }
        self.choose_target(target);
        if linked.is_some() {
            self.write_input(1 - axis, window, cx);
        }
        self.request_round_trip();
        cx.notify();
    }

    fn write_input(&self, axis: usize, window: &mut Window, cx: &mut App) {
        let value = aspect::side(self.target, axis).to_string();
        self.input(axis)
            .update(cx, |state, cx| state.set_value(value, window, cx));
    }

    fn set_kernel(&mut self, kernel: Kernel) {
        self.kernel = kernel;
        self.kernel_pick = KernelPick::Chosen;
        self.request_round_trip();
    }

    pub(crate) fn is_pinned(&self) -> bool {
        self.selection == Selection::Pinned
    }

    /// Hides the selection marker; true when it was shown.
    pub(crate) fn unpin(&mut self) -> bool {
        std::mem::replace(&mut self.selection, Selection::Suggested) == Selection::Pinned
    }

    fn shows_difference(&self) -> bool {
        self.comparison == Comparison::Difference
    }

    pub(crate) fn toggle_diff(&mut self) {
        self.comparison = self.comparison.toggled();
        self.refresh_images();
    }
}

/// The kernel of the candidate at `target`'s size on either axis.
fn kernel_for(kernels: &[Vec<(usize, Kernel)>; 2], target: Size) -> Option<Kernel> {
    <[usize; 2]>::from(target)
        .into_iter()
        .zip(kernels)
        .find_map(|(size, axis)| {
            axis.iter()
                .find(|(known, _)| *known == size)
                .map(|&(_, kernel)| kernel)
        })
}

fn best_kernels(checks: &Checks) -> [Vec<(usize, Kernel)>; 2] {
    let of = |axis: &trures_engine::AxisChecks| {
        axis.candidates
            .iter()
            .filter_map(|candidate| {
                let fit = candidate.descale.as_ref()?;
                Some((candidate.size, fit.kernel.parse().ok()?))
            })
            .collect()
    };
    [of(&checks.width), of(&checks.height)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_follows_the_candidate_on_either_axis() {
        let kernels = [
            vec![(1280, Kernel::CATMULL_ROM)],
            vec![(720, Kernel::Bilinear)],
        ];
        assert_eq!(kernel_for(&kernels, (1280, 999)), Some(Kernel::CATMULL_ROM));
        assert_eq!(kernel_for(&kernels, (999, 720)), Some(Kernel::Bilinear));
        assert_eq!(kernel_for(&kernels, (999, 998)), None);
    }
}
