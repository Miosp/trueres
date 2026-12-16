//! Background execution: one thread per task, reporting over a channel the UI task drains.
//!
//! Every task ends with exactly one closing event, even when it panics, so the UI never waits
//! on a task that is gone.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use async_channel::Sender;
use trures_core::Rect;
use trures_engine::ffmpeg_setup::{self, DownloadOffer, InstallPlan, SetupError};
use trures_engine::{CancelToken, Engine, FailureKind, FileReport};
use trures_media::ffmpeg::download;
use trures_media::{MediaError, RgbFrame, decode_rgb_frame};

use crate::crash_log;
use crate::raster;
use crate::round_trip::{self, RoundTrip};
use crate::status::Stage;

const PANIC_MESSAGE: &str = "the analysis stopped unexpectedly";
const FRAME_PANIC_MESSAGE: &str = "loading the picture stopped unexpectedly";
const LOCATE_PANIC_MESSAGE: &str = "looking for ffmpeg stopped unexpectedly";
const PLAN_PANIC_MESSAGE: &str = "checking the download source stopped unexpectedly";
const FRAME_LOAD_CANCELLED: &str = "cancelled";

/// Identifies which opened file or which request an event answers; stale ones are ignored.
pub(crate) type Generation = u64;

pub(crate) enum AppEvent {
    Progress {
        file: Generation,
        stage: Stage,
    },
    Finished {
        file: Generation,
        report: Box<FileReport>,
    },
    /// The colour frame of the open file, cropped to the analyzed content.
    FrameLoaded {
        request: Generation,
        frame: Result<Arc<RgbFrame>, String>,
    },
    /// `None` when the round trip was superseded and stopped.
    RoundTripReady {
        request: Generation,
        outcome: Option<RoundTrip>,
    },
    FfmpegPlanned(Result<InstallPlan, String>),
    FfmpegProgress(download::Progress),
    FfmpegInstalled(Result<(), SetupError>),
    /// The outcome of locating ffmpeg for one engine; stale generations are ignored.
    FfmpegLocated {
        generation: Generation,
        result: Result<String, String>,
    },
}

/// Counts running tasks so shutdown can wait for them, within a limit.
#[derive(Clone, Default)]
pub(crate) struct Workers(Arc<(Mutex<usize>, Condvar)>);

struct ActiveTask(Workers);

impl Workers {
    fn enter(&self) -> ActiveTask {
        let (count, _) = &*self.0;
        *count.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        ActiveTask(self.clone())
    }

    /// Blocks until no task is running or `limit` passes; returns whether all tasks ended.
    pub(crate) fn wait_idle(&self, limit: Duration) -> bool {
        let (count, idle) = &*self.0;
        let guard = count.lock().unwrap_or_else(PoisonError::into_inner);
        let (_guard, outcome) = idle
            .wait_timeout_while(guard, limit, |running| *running > 0)
            .unwrap_or_else(PoisonError::into_inner);
        !outcome.timed_out()
    }
}

impl Drop for ActiveTask {
    fn drop(&mut self) {
        let (count, idle) = &*self.0.0;
        *count.lock().unwrap_or_else(PoisonError::into_inner) -= 1;
        idle.notify_all();
    }
}

/// Runs `work` on its own thread and sends its closing event; a panic sends `on_panic` instead.
fn spawn_guarded(
    workers: &Workers,
    events: &Sender<AppEvent>,
    on_panic: AppEvent,
    work: impl FnOnce(&Sender<AppEvent>) -> AppEvent + Send + 'static,
) {
    let active = workers.enter();
    let events = events.clone();
    thread::spawn(move || {
        let closing = catch_unwind(AssertUnwindSafe(|| work(&events))).unwrap_or(on_panic);
        let _ = events.send_blocking(closing);
        drop(active);
    });
}

/// Analyzes `path` on its own thread. The UI side learns the outcome only from `events`.
pub(crate) fn spawn_analysis(
    workers: &Workers,
    engine: Arc<Engine>,
    file: Generation,
    path: PathBuf,
    cancel: CancelToken,
    events: &Sender<AppEvent>,
) {
    let crashed = FileReport::failed(
        path.display().to_string(),
        FailureKind::Other,
        crash_log::with_log_hint(PANIC_MESSAGE),
    );
    spawn_guarded(
        workers,
        events,
        AppEvent::Finished {
            file,
            report: Box::new(crashed),
        },
        move |events| {
            let report = engine.analyze_path(&path, &cancel, |progress| {
                let _ = events.send_blocking(AppEvent::Progress {
                    file,
                    stage: Stage::of(&progress),
                });
            });
            AppEvent::Finished {
                file,
                report: Box::new(report),
            }
        },
    );
}

/// What to load for the downscale test.
pub(crate) struct FrameRequest {
    pub(crate) path: PathBuf,
    /// Position in a video; ignored for images.
    pub(crate) seconds: Option<f64>,
    /// The picture inside letterbox bars, when there are any.
    pub(crate) content: Option<Rect>,
}

/// Decodes the colour frame the downscale test works on. Images never need ffmpeg; the first
/// format that does makes this look for it.
pub(crate) fn spawn_frame_load(
    workers: &Workers,
    engine: Arc<Engine>,
    request: Generation,
    wanted: FrameRequest,
    cancel: CancelToken,
    events: &Sender<AppEvent>,
) {
    spawn_guarded(
        workers,
        events,
        AppEvent::FrameLoaded {
            request,
            frame: Err(crash_log::with_log_hint(FRAME_PANIC_MESSAGE)),
        },
        move |_| {
            let stop = || cancel.is_cancelled();
            let decoded = match decode_rgb_frame(&wanted.path, wanted.seconds, None, &stop) {
                Err(MediaError::Unsupported(_)) => {
                    let tools = engine.ffmpeg().ok();
                    decode_rgb_frame(&wanted.path, wanted.seconds, tools, &stop)
                }
                other => other,
            };
            let frame = match decoded {
                _ if cancel.is_cancelled() => Err(FRAME_LOAD_CANCELLED.to_owned()),
                Ok(frame) => Ok(Arc::new(raster::cropped_to(frame, wanted.content))),
                Err(error) => Err(error.to_string()),
            };
            AppEvent::FrameLoaded { request, frame }
        },
    );
}

/// Computes the round trip of `original` off the UI thread; `cancel` stops it once a newer
/// request makes it pointless.
pub(crate) fn spawn_round_trip(
    workers: &Workers,
    original: Arc<RgbFrame>,
    target: (usize, usize),
    kernel: trures_core::resample::Kernel,
    request: Generation,
    cancel: CancelToken,
    events: &Sender<AppEvent>,
) {
    spawn_guarded(
        workers,
        events,
        AppEvent::RoundTripReady {
            request,
            outcome: None,
        },
        move |_| AppEvent::RoundTripReady {
            request,
            outcome: round_trip::compute(&original, target, kernel, &|| cancel.is_cancelled()),
        },
    );
}

/// Finds ffmpeg for `engine`, which may start a process, so never on the UI thread.
pub(crate) fn spawn_locate(
    workers: &Workers,
    engine: Arc<Engine>,
    generation: Generation,
    events: &Sender<AppEvent>,
) {
    spawn_guarded(
        workers,
        events,
        AppEvent::FfmpegLocated {
            generation,
            result: Err(crash_log::with_log_hint(LOCATE_PANIC_MESSAGE)),
        },
        move |_| AppEvent::FfmpegLocated {
            generation,
            result: engine
                .ffmpeg()
                .map(|tools| format!("{}  (version {})", tools.ffmpeg.display(), tools.version))
                .map_err(ToString::to_string),
        },
    );
}

/// Works out what installing ffmpeg involves; contacts the network but downloads nothing.
pub(crate) fn spawn_install_planning(workers: &Workers, events: &Sender<AppEvent>) {
    spawn_guarded(
        workers,
        events,
        AppEvent::FfmpegPlanned(Err(crash_log::with_log_hint(PLAN_PANIC_MESSAGE))),
        |_| {
            AppEvent::FfmpegPlanned(ffmpeg_setup::plan_install().map_err(|error| error.to_string()))
        },
    );
}

/// Downloads the offered build. Callers start this only after an explicit click.
pub(crate) fn spawn_install(
    workers: &Workers,
    offer: DownloadOffer,
    cancel: CancelToken,
    events: &Sender<AppEvent>,
) {
    spawn_guarded(
        workers,
        events,
        AppEvent::FfmpegInstalled(Err(SetupError::Interrupted)),
        move |events| {
            let result = ffmpeg_setup::install(&offer, &cancel, |progress| {
                let _ = events.send_blocking(AppEvent::FfmpegProgress(progress));
            });
            AppEvent::FfmpegInstalled(result.map(|_| ()))
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHORT_WAIT: Duration = Duration::from_millis(20);
    const LONG_WAIT: Duration = Duration::from_secs(5);

    #[test]
    fn waiting_returns_at_once_when_nothing_runs() {
        assert!(Workers::default().wait_idle(SHORT_WAIT));
    }

    #[test]
    fn waiting_times_out_while_a_task_is_active_and_ends_when_it_drops() {
        let workers = Workers::default();
        let active = workers.enter();
        assert!(!workers.wait_idle(SHORT_WAIT));
        let finisher = thread::spawn(move || drop(active));
        assert!(workers.wait_idle(LONG_WAIT));
        finisher.join().unwrap();
    }

    #[test]
    fn a_panicking_task_still_sends_its_closing_event() {
        let workers = Workers::default();
        let (events, inbox) = async_channel::unbounded();
        spawn_guarded(
            &workers,
            &events,
            AppEvent::RoundTripReady {
                request: 7,
                outcome: None,
            },
            |_| panic!("boom"),
        );
        assert!(workers.wait_idle(LONG_WAIT));
        assert!(matches!(
            inbox.try_recv(),
            Ok(AppEvent::RoundTripReady {
                request: 7,
                outcome: None
            })
        ));
    }
}
