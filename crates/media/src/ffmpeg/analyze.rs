//! Multi-frame resolution analysis of a video (or ffmpeg-decoded still).
//!
//! This lives in the media crate, not the CLI, so the GUI can reuse it: it reports progress
//! through a callback and takes a cancellation flag, and nothing in it prints.
//!
//! Frames are extracted by a few concurrent ffmpeg processes (each is multithreaded itself)
//! and fed to one detector on the calling thread as they complete.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;
use trures_core::{
    Analysis, AxisResult, BarTolerance, DetectorParams, Letterbox, PairedDetector, Plane,
    PlaneStats, Rect, content_rect_with, stable_content_rect,
};

use crate::ffmpeg::FfmpegError;
use crate::ffmpeg::extract::{extract_luma, luma_format};
use crate::ffmpeg::locate::Tools;
use crate::ffmpeg::probe::{VideoInfo, probe_film_grain};
use crate::ffmpeg::sample::{SeenFrames, fingerprint, is_flat, plan_timestamps};

pub const DEFAULT_MAX_FRAMES: usize = 32;
pub const DEFAULT_TIME_BUDGET: Duration = Duration::from_secs(20);
/// Early stop needs at least this many analyzed frames...
pub(crate) const MIN_FRAMES_FOR_EARLY_STOP: usize = 8;
/// ...and this many consecutive updates agreeing on the same source size.
pub(crate) const STABLE_UPDATES: usize = 4;
/// The detector needs one constant frame size, so the black-bar rectangle is agreed on from
/// the first frames that arrive (median per edge, so one dark scene cannot move it) and then
/// applied to every frame. Fewer frames are used when the run ends sooner. Until that many
/// frames are in, no progress is reported, so the first callback arrives after this many.
/// Content whose aspect ratio changes between scenes has no majority bars and is analyzed whole.
pub(crate) const LETTERBOX_PROBE_FRAMES: usize = 3;
const CORES_PER_EXTRACTION: usize = 4;
const MAX_PARALLEL_EXTRACTIONS: usize = 4;
/// How often a waiting coordinator re-checks the cancellation flag.
const CANCEL_POLL: Duration = Duration::from_millis(50);

const NOTE_FILM_GRAIN: &str = "film grain present and disabled";
const NOTE_FILM_GRAIN_UNKNOWN: &str = "could not check for film grain";
const NOTE_INTERLACED: &str = "interlaced: analyzed the first field of each frame";
const NOTE_DOLBY_VISION: &str = "Dolby Vision: analyzed the base layer";

#[derive(Debug, Clone)]
pub struct VideoAnalysisConfig {
    /// Upper bound on sample positions (and therefore decoded frames).
    pub max_frames: usize,
    pub time_budget: Duration,
    /// End the run as soon as the estimate has settled; disable to always use the full budget.
    pub stop_when_stable: bool,
    /// Concurrent ffmpeg processes.
    pub parallelism: usize,
    pub detector: DetectorParams,
    /// Also score the frames with the other mirror statistic and keep a reference frame, for a
    /// front end that shows every check. Costs about as much again as the detection itself.
    pub cross_check: bool,
}

impl Default for VideoAnalysisConfig {
    fn default() -> Self {
        Self {
            max_frames: DEFAULT_MAX_FRAMES,
            time_budget: DEFAULT_TIME_BUDGET,
            stop_when_stable: true,
            parallelism: default_parallelism(),
            detector: DetectorParams::default(),
            cross_check: false,
        }
    }
}

/// Each ffmpeg decodes with several threads, so a quarter of the cores (at most 4) in parallel
/// keeps the machine busy without oversubscribing it.
pub(crate) fn default_parallelism() -> usize {
    let cores = thread::available_parallelism().map_or(1, usize::from);
    parallelism_for_cores(cores)
}

pub(crate) fn parallelism_for_cores(cores: usize) -> usize {
    (cores / CORES_PER_EXTRACTION).clamp(1, MAX_PARALLEL_EXTRACTIONS)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    /// The best source size stopped changing.
    Stable,
    /// Every planned sample was processed.
    AllSamples,
    TimeBudget,
    Cancelled,
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stable => f.write_str("stable"),
            Self::AllSamples => f.write_str("all samples"),
            Self::TimeBudget => f.write_str("time budget"),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

/// Whether the stream carries film-grain parameters, which extraction leaves unapplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FilmGrain {
    Present,
    Absent,
    /// The probe failed or was cancelled, so nothing is known either way.
    Unknown,
}

impl From<Result<bool, FfmpegError>> for FilmGrain {
    fn from(probe: Result<bool, FfmpegError>) -> Self {
        match probe {
            Ok(true) => Self::Present,
            Ok(false) => Self::Absent,
            Err(_) => Self::Unknown,
        }
    }
}

#[derive(Debug, Clone)]
pub struct VideoAnalysis {
    pub info: VideoInfo,
    pub analysis: Analysis,
    /// The detector parameters `analysis` was computed with: the configured ones plus the tile
    /// sizes of a tiled input.
    pub detector: DetectorParams,
    /// The same frames scored by the other mirror statistic (see [`DetectorParams::companion`]).
    /// Present when [`VideoAnalysisConfig::cross_check`] was on.
    pub companion: Option<Analysis>,
    /// The first analyzed frame (after cropping bars) and where it was sampled, for a front end
    /// to show the operator; only with `cross_check`.
    pub reference: Option<ReferenceFrame>,
    /// Per-frame luma statistics combined over the analyzed frames.
    pub luma_stats: PlaneStats,
    pub frames_analyzed: usize,
    /// Frames ffmpeg was asked for that came back (usable or not).
    pub frames_sampled: usize,
    pub frames_planned: usize,
    pub stop_reason: StopReason,
    pub film_grain: FilmGrain,
    /// Black bars that were cropped off before analysis. `analysis` and `luma_stats` then
    /// describe the content only; `Letterbox::full_frame_size` maps its source size to the frame.
    pub letterbox: Option<Letterbox>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ReferenceFrame {
    pub luma: Plane,
    /// Position in the video, when the frame was sampled at a known time.
    pub at_seconds: Option<f64>,
}

/// Decides when the answer has settled enough to stop decoding.
#[derive(Debug, Clone, Default)]
pub(crate) struct StabilityTracker {
    last: Option<(usize, usize)>,
    streak: usize,
}

impl StabilityTracker {
    /// Records the current best source size; true once it is safe to stop.
    pub(crate) fn record(&mut self, frames_analyzed: usize, best: Option<(usize, usize)>) -> bool {
        self.streak = match (best, self.last) {
            (Some(current), Some(previous)) if current == previous => self.streak + 1,
            (Some(_), _) => 1,
            (None, _) => 0,
        };
        self.last = best;
        frames_analyzed >= MIN_FRAMES_FOR_EARLY_STOP && self.streak >= STABLE_UPDATES
    }
}

/// `(width, height)` of the current estimate: an axis without a confident best keeps its length.
/// `None` when neither axis found anything, since "native" is not evidence worth stopping on.
pub(crate) fn best_source_size(analysis: &Analysis, threshold: f32) -> Option<(usize, usize)> {
    let confident_size = |axis: &AxisResult| {
        axis.best
            .as_ref()
            .filter(|candidate| candidate.score >= threshold)
            .map(|candidate| candidate.size)
    };
    let (width, height) = (
        confident_size(&analysis.width),
        confident_size(&analysis.height),
    );
    (width.is_some() || height.is_some()).then(|| {
        (
            width.unwrap_or(analysis.width.length),
            height.unwrap_or(analysis.height.length),
        )
    })
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct FrameTally {
    pub analyzed: usize,
    pub duplicate: usize,
    pub flat: usize,
    pub wrong_size: usize,
    pub failed: usize,
}

impl FrameTally {
    fn sampled(&self) -> usize {
        self.analyzed + self.duplicate + self.flat + self.wrong_size + self.failed
    }

    fn skip_notes(&self) -> Vec<String> {
        [
            (self.duplicate, "duplicate frame(s) skipped"),
            (self.flat, "flat or black frame(s) skipped"),
            (
                self.wrong_size,
                "frame(s) of a different size skipped (resolution changes mid-stream)",
            ),
            (self.failed, "frame(s) could not be decoded"),
        ]
        .into_iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, text)| format!("{count} {text}"))
        .collect()
    }
}

struct SampledFrame {
    plane: Plane,
    at_seconds: Option<f64>,
    fingerprint: u64,
    stats: PlaneStats,
    /// Picture area of this frame alone, without black bars.
    content: Rect,
}

enum FrameFate {
    Analyzed(Box<Analysis>),
    Duplicate,
    Flat,
}

/// Where the session is in settling on the analyzed rectangle.
enum Stage {
    /// New frames wait here until enough have arrived to agree on the black bars.
    ChoosingCrop(Vec<SampledFrame>),
    Analyzing {
        /// `None` when the frames are analyzed whole.
        crop: Option<Rect>,
        detector: Box<PairedDetector>,
    },
}

/// Everything that changes as frames arrive. Kept apart from the threading so it can be
/// reasoned about (and tested) in isolation.
struct Session {
    params: DetectorParams,
    cross_check: bool,
    frame_size: (usize, usize),
    stage: Stage,
    seen: SeenFrames,
    stability: StabilityTracker,
    threshold: f32,
    tally: FrameTally,
    analyzed_stats: Vec<PlaneStats>,
    reference: Option<ReferenceFrame>,
    first_failure: Option<String>,
}

impl Session {
    fn new(info: &VideoInfo, params: DetectorParams, cross_check: bool) -> Self {
        Self {
            cross_check,
            threshold: params.threshold,
            params: params_with_tile_sizes(params, info),
            frame_size: info.analysis_size(),
            stage: Stage::ChoosingCrop(Vec::new()),
            seen: SeenFrames::default(),
            stability: StabilityTracker::default(),
            tally: FrameTally::default(),
            analyzed_stats: Vec::new(),
            reference: None,
            first_failure: None,
        }
    }

    /// Feeds one decoded frame; returns what happened to every frame this released (several
    /// at once when the black-bar rectangle gets decided).
    fn ingest(&mut self, frame: SampledFrame) -> Result<Vec<FrameFate>, FfmpegError> {
        if !self.seen.insert_new(frame.fingerprint) {
            self.tally.duplicate += 1;
            return Ok(vec![FrameFate::Duplicate]);
        }
        if let Stage::ChoosingCrop(waiting) = &mut self.stage {
            waiting.push(frame);
            let enough_to_decide = waiting.len() >= LETTERBOX_PROBE_FRAMES;
            return if enough_to_decide {
                self.settle_crop()
            } else {
                Ok(Vec::new())
            };
        }
        Ok(vec![self.analyze(frame)?])
    }

    /// Decides the rectangle from the frames waiting so far and analyzes them. Does nothing
    /// when the run produced no frames to decide from.
    fn settle_crop(&mut self) -> Result<Vec<FrameFate>, FfmpegError> {
        let Stage::ChoosingCrop(waiting) = &mut self.stage else {
            return Ok(Vec::new());
        };
        let waiting = std::mem::take(waiting);
        if waiting.is_empty() {
            return Ok(Vec::new());
        }
        let (width, height) = self.frame_size;
        // Flat and black frames (fades, dark scenes) say nothing about the bars.
        let voters: Vec<Rect> = waiting
            .iter()
            .filter(|frame| !is_flat(&frame.stats))
            .map(|frame| frame.content)
            .collect();
        let content = stable_content_rect(&voters, width, height);
        let crop = (Letterbox::of(width, height, content).is_some()).then_some(content);
        let (analyzed_width, analyzed_height) =
            crop.map_or((width, height), |c| (c.width, c.height));
        let (width, height, params) = (analyzed_width, analyzed_height, self.params.clone());
        let detector = if self.cross_check {
            PairedDetector::new(width, height, params)
        } else {
            PairedDetector::primary_only(width, height, params)
        };
        self.stage = Stage::Analyzing {
            crop,
            detector: Box::new(detector),
        };
        waiting
            .into_iter()
            .map(|frame| self.analyze(frame))
            .collect()
    }

    fn analyze(&mut self, frame: SampledFrame) -> Result<FrameFate, FfmpegError> {
        let at_seconds = frame.at_seconds;
        let Stage::Analyzing { crop, detector } = &mut self.stage else {
            unreachable!("frames are analyzed only once the crop is settled");
        };
        let (plane, stats) = match crop {
            Some(rect) => {
                let cropped = frame.plane.cropped(*rect);
                let stats = cropped.stats();
                (cropped, stats)
            }
            None => (frame.plane, frame.stats),
        };
        if is_flat(&stats) {
            self.tally.flat += 1;
            return Ok(FrameFate::Flat);
        }
        detector.add_frame(&plane)?;
        self.tally.analyzed += 1;
        self.analyzed_stats.push(stats);
        let analysis = detector.primary().analysis()?;
        if self.cross_check && self.reference.is_none() {
            self.reference = Some(ReferenceFrame {
                luma: plane,
                at_seconds,
            });
        }
        Ok(FrameFate::Analyzed(Box::new(analysis)))
    }

    /// Analyzes frames still waiting for the rectangle; call when no more will arrive.
    fn finish_pending(&mut self) -> Result<Vec<FrameFate>, FfmpegError> {
        self.settle_crop()
    }

    /// The primary and companion analyses of everything accumulated.
    fn final_analyses(&self) -> Result<(Analysis, Option<Analysis>), FfmpegError> {
        match &self.stage {
            Stage::Analyzing { detector, .. } => Ok((
                detector.primary().analysis()?,
                detector
                    .companion()
                    .map(|companion| companion.analysis())
                    .transpose()?,
            )),
            Stage::ChoosingCrop(_) => Err(FfmpegError::NoUsableFrames(
                "no frame could be analyzed".to_owned(),
            )),
        }
    }

    fn letterbox(&self) -> Option<Letterbox> {
        let Stage::Analyzing {
            crop: Some(rect), ..
        } = &self.stage
        else {
            return None;
        };
        Letterbox::of(self.frame_size.0, self.frame_size.1, *rect)
    }

    fn record_failure(&mut self, error: &FfmpegError) {
        match error {
            FfmpegError::UnexpectedFrameSize { .. } => self.tally.wrong_size += 1,
            // Killed on purpose (stop or cancel): not a decode problem.
            FfmpegError::Cancelled => {}
            other => {
                self.tally.failed += 1;
                self.first_failure.get_or_insert_with(|| other.to_string());
            }
        }
    }

    /// True when the updated estimate has settled.
    fn is_settled(&mut self, analysis: &Analysis) -> bool {
        self.stability
            .record(analysis.frames, best_source_size(analysis, self.threshold))
    }
}

/// Tile seams repeat at multiples of the tile size and leave false peaks there, exactly like a
/// codec block grid; naming the tile sizes lets the detector flag those candidates.
fn params_with_tile_sizes(mut params: DetectorParams, info: &VideoInfo) -> DetectorParams {
    if let Some(grid) = &info.tile_grid {
        for size in [grid.tile_width, grid.tile_height] {
            if !params.block_sizes.contains(&size) {
                params.block_sizes.push(size);
            }
        }
    }
    params
}

/// Min of mins, max of maxes, and the average of per-frame means and deviations.
fn combine_stats(stats: &[PlaneStats]) -> PlaneStats {
    let count = stats.len().max(1) as f64;
    PlaneStats {
        min: stats.iter().map(|s| s.min).fold(f32::INFINITY, f32::min),
        max: stats
            .iter()
            .map(|s| s.max)
            .fold(f32::NEG_INFINITY, f32::max),
        mean: stats.iter().map(|s| s.mean).sum::<f64>() / count,
        std_dev: stats.iter().map(|s| s.std_dev).sum::<f64>() / count,
    }
}

/// How many frames `analyze_video` will request for `info` under a budget of `max_frames`.
pub fn planned_frame_count(info: &VideoInfo, max_frames: usize) -> usize {
    sample_targets(info, max_frames).len()
}

fn sample_targets(info: &VideoInfo, max_frames: usize) -> Vec<Option<f64>> {
    match info.duration_seconds {
        Some(duration) if !info.is_still_image => plan_timestamps(duration, max_frames)
            .into_iter()
            .map(Some)
            .collect(),
        // Stills and streams of unknown length have one position: the first keyframe.
        _ if max_frames > 0 => vec![None],
        _ => Vec::new(),
    }
}

fn build_notes(
    info: &VideoInfo,
    film_grain: FilmGrain,
    tally: &FrameTally,
    conversion_note: Option<&str>,
) -> Vec<String> {
    let flagged = [
        (
            film_grain == FilmGrain::Present,
            Some(NOTE_FILM_GRAIN.to_owned()),
        ),
        (
            film_grain == FilmGrain::Unknown,
            Some(NOTE_FILM_GRAIN_UNKNOWN.to_owned()),
        ),
        (info.is_interlaced(), Some(NOTE_INTERLACED.to_owned())),
        (info.dolby_vision, Some(NOTE_DOLBY_VISION.to_owned())),
        (
            info.tile_grid.is_some(),
            info.tile_grid.as_ref().map(ToString::to_string),
        ),
        (
            info.rotation_degrees.is_some(),
            info.rotation_degrees.map(|degrees| {
                format!(
                    "rotated {degrees} degrees by display matrix; analyzed in stored orientation"
                )
            }),
        ),
        (
            conversion_note.is_some(),
            conversion_note.map(str::to_owned),
        ),
    ];
    flagged
        .into_iter()
        .filter_map(|(present, note)| present.then_some(note).flatten())
        .chain(tally.skip_notes())
        .collect()
}

/// Samples frames across `path`, accumulates them in one detector and reports after each frame.
///
/// `on_progress` receives `(frames_analyzed, analysis_so_far)` on the calling thread. Setting
/// `is_cancelled` returning true kills any running ffmpeg and ends the analysis with the frames
/// gathered so far.
pub fn analyze_video(
    tools: &Tools,
    info: &VideoInfo,
    path: &Path,
    config: &VideoAnalysisConfig,
    is_cancelled: &(dyn Fn() -> bool + Sync),
    mut on_progress: impl FnMut(usize, &Analysis),
) -> Result<VideoAnalysis, FfmpegError> {
    let (width, height) = info.analysis_size();
    luma_format(info).frame_bytes(width, height)?;
    let targets = sample_targets(info, config.max_frames);
    if targets.is_empty() {
        return Err(FfmpegError::NoUsableFrames(
            "no sample positions (zero duration or zero frame budget)".to_owned(),
        ));
    }
    let started = Instant::now();
    let finished = AtomicBool::new(false);
    let should_stop = || {
        is_cancelled()
            || finished.load(Ordering::Relaxed)
            || started.elapsed() >= config.time_budget
    };
    let next_target = AtomicUsize::new(0);
    // Stills are usually exactly black in their bars; video bars wobble with compression.
    let bar_tolerance = if info.is_still_image {
        BarTolerance::IMAGE
    } else {
        BarTolerance::VIDEO
    };
    let worker_count = config.parallelism.clamp(1, targets.len());
    let mut session = Session::new(info, config.detector.clone(), config.cross_check);

    let outcome = thread::scope(|scope| {
        // The probe must not share `should_stop`: early stop and the time budget would kill it
        // and make "unknown" look like "no grain". Only a user cancel interrupts it.
        let grain_probe =
            scope.spawn(|| FilmGrain::from(probe_film_grain(tools, path, is_cancelled)));
        let (sender, receiver) = mpsc::sync_channel(worker_count);
        for _ in 0..worker_count {
            let sender = sender.clone();
            let (targets, next_target, should_stop) = (&targets, &next_target, &should_stop);
            scope.spawn(move || {
                while !should_stop() {
                    let Some(&target) = targets.get(next_target.fetch_add(1, Ordering::Relaxed))
                    else {
                        break;
                    };
                    let frame = extract_luma(tools, info, path, target, should_stop).map(|plane| {
                        SampledFrame {
                            at_seconds: target,
                            fingerprint: fingerprint(plane.data()),
                            stats: plane.stats(),
                            content: content_rect_with(&plane, bar_tolerance),
                            plane,
                        }
                    });
                    if sender.send(frame).is_err() {
                        break;
                    }
                }
            });
        }
        drop(sender);

        let outcome = loop {
            let remaining = config.time_budget.saturating_sub(started.elapsed());
            match receiver.recv_timeout(remaining.min(CANCEL_POLL)) {
                Ok(Ok(frame)) => match session.ingest(frame) {
                    Ok(fates) => {
                        let settled = report_progress(&mut session, fates, &mut on_progress);
                        if settled && config.stop_when_stable {
                            break Ok(StopReason::Stable);
                        }
                    }
                    Err(error) => break Err(error),
                },
                Ok(Err(error)) => session.record_failure(&error),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if is_cancelled() {
                        break Ok(StopReason::Cancelled);
                    }
                    if started.elapsed() >= config.time_budget {
                        break Ok(StopReason::TimeBudget);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    break Ok(drained_reason(
                        is_cancelled(),
                        started.elapsed() >= config.time_budget,
                    ));
                }
            }
        };
        // Frames still waiting for the black-bar decision are analyzed with what is known.
        let outcome = outcome.and_then(|reason| {
            let fates = session.finish_pending()?;
            report_progress(&mut session, fates, &mut on_progress);
            Ok(reason)
        });
        // Release workers blocked on a full channel and kill children still decoding.
        finished.store(true, Ordering::Relaxed);
        drop(receiver);
        let grain = grain_probe.join().expect("film grain probe panicked");
        outcome.map(|reason| (reason, grain))
    });
    let (stop_reason, film_grain) = outcome?;

    if session.tally.analyzed == 0 {
        return Err(FfmpegError::NoUsableFrames(describe_empty_outcome(
            &session,
        )));
    }
    let conversion_note = luma_format(info).note;
    let letterbox = session.letterbox();
    let mut notes = build_notes(info, film_grain, &session.tally, conversion_note);
    notes.extend(letterbox.map(|bars| bars.to_string()));
    let (analysis, companion) = session.final_analyses()?;
    Ok(VideoAnalysis {
        analysis,
        detector: session.params.clone(),
        companion,
        reference: session.reference.take(),
        luma_stats: combine_stats(&session.analyzed_stats),
        frames_analyzed: session.tally.analyzed,
        frames_sampled: session.tally.sampled(),
        frames_planned: targets.len(),
        notes,
        info: info.clone(),
        stop_reason,
        film_grain,
        letterbox,
    })
}

/// Why the run ended once every worker has quit. Workers also quit on a cancel or when the
/// time budget runs out, so a drained queue alone does not mean every sample was taken.
fn drained_reason(cancelled: bool, out_of_time: bool) -> StopReason {
    if cancelled {
        StopReason::Cancelled
    } else if out_of_time {
        StopReason::TimeBudget
    } else {
        StopReason::AllSamples
    }
}

/// Reports every analyzed frame among `fates`; true once the estimate has settled.
fn report_progress(
    session: &mut Session,
    fates: Vec<FrameFate>,
    on_progress: &mut impl FnMut(usize, &Analysis),
) -> bool {
    fates.into_iter().fold(false, |settled, fate| match fate {
        FrameFate::Analyzed(analysis) => {
            on_progress(analysis.frames, &analysis);
            session.is_settled(&analysis) || settled
        }
        FrameFate::Duplicate | FrameFate::Flat => settled,
    })
}

fn describe_empty_outcome(session: &Session) -> String {
    let skipped = session.tally.skip_notes().join("; ");
    match (&session.first_failure, skipped.is_empty()) {
        (Some(failure), _) => format!("{failure} ({skipped})"),
        (None, false) => skipped,
        (None, true) => {
            "time budget or cancellation ended the run before any frame decoded".to_owned()
        }
    }
}

#[cfg(test)]
mod tests {
    use trures_core::{Candidate, Detector};

    use super::*;

    const THRESHOLD: f32 = 10.0;

    const WIDTH: usize = 64;
    const HEIGHT: usize = 48;

    /// A real (if meaningless) analysis whose per-axis `best` is then overridden, so the test
    /// does not depend on every field of the result type.
    fn analysis(width_best: Option<(usize, f32)>, height_best: Option<(usize, f32)>) -> Analysis {
        let data = (0..WIDTH * HEIGHT)
            .map(|i| (i * 31 % 17) as f32 / 17.0)
            .collect();
        let plane = Plane::new(WIDTH, HEIGHT, data).unwrap();
        let mut detector = Detector::new(WIDTH, HEIGHT, DetectorParams::default());
        detector.add_frame(&plane).unwrap();
        let mut analysis = detector.analysis().unwrap();
        let candidate = |(size, score): (usize, f32)| Candidate {
            size,
            score,
            block_aligned: false,
        };
        analysis.width.best = width_best.map(candidate);
        analysis.height.best = height_best.map(candidate);
        analysis
    }

    #[test]
    fn failed_probe_is_unknown_not_absent() {
        assert_eq!(FilmGrain::from(Ok(true)), FilmGrain::Present);
        assert_eq!(FilmGrain::from(Ok(false)), FilmGrain::Absent);
        assert_eq!(
            FilmGrain::from(Err(FfmpegError::Cancelled)),
            FilmGrain::Unknown
        );
    }

    #[test]
    fn notes_tell_unknown_grain_from_absent_grain() {
        let info = crate::ffmpeg::probe::parse_probe(
            r#"{"streams":[{"codec_name":"h264","width":8,"height":8,"pix_fmt":"yuv420p"}]}"#,
        )
        .unwrap();
        let notes = |grain| build_notes(&info, grain, &FrameTally::default(), None);
        assert!(notes(FilmGrain::Absent).is_empty());
        assert_eq!(notes(FilmGrain::Present), [NOTE_FILM_GRAIN]);
        assert_eq!(notes(FilmGrain::Unknown), [NOTE_FILM_GRAIN_UNKNOWN]);
    }

    #[test]
    fn tiled_image_notes_its_tile_size_and_flags_tile_multiples() {
        let info = crate::ffmpeg::probe::tiled_fixture_info();
        let notes = build_notes(&info, FilmGrain::Absent, &FrameTally::default(), None);
        assert_eq!(notes, ["tiled image (512x512 tiles)"]);
        let params = params_with_tile_sizes(DetectorParams::default(), &info);
        assert_eq!(params.block_sizes, [8, 512]);
    }

    fn sampled(plane: Plane, content: Rect) -> SampledFrame {
        SampledFrame {
            at_seconds: None,
            fingerprint: fingerprint(plane.data()),
            stats: plane.stats(),
            content,
            plane,
        }
    }

    #[test]
    fn flat_frames_do_not_vote_on_the_black_bars() {
        let info = crate::ffmpeg::probe::parse_probe(
            r#"{"streams":[{"codec_name":"h264","width":40,"height":30,"pix_fmt":"yuv420p"}]}"#,
        )
        .unwrap();
        let mut session = Session::new(&info, DetectorParams::default(), false);
        let bars = Rect {
            x: 0,
            y: 5,
            width: 40,
            height: 20,
        };
        let whole = Rect {
            x: 0,
            y: 0,
            width: 40,
            height: 30,
        };
        let textured = |seed: usize| {
            let data = (0..40 * 30)
                .map(|i| {
                    let (x, y) = (i % 40, i / 40);
                    if (5..25).contains(&y) {
                        0.3 + 0.4 * ((x * 7 + y * 3 + seed) % 11) as f32 / 10.0
                    } else {
                        0.0
                    }
                })
                .collect();
            Plane::new(40, 30, data).unwrap()
        };
        let black = || Plane::new(40, 30, vec![0.0; 40 * 30]).unwrap();
        // Different content per black frame is irrelevant; they only need distinct fingerprints.
        let mut dim_black = black().into_data();
        dim_black[0] = 0.001;
        let dim_black = Plane::new(40, 30, dim_black).unwrap();
        for frame in [
            sampled(black(), whole),
            sampled(dim_black, whole),
            sampled(textured(1), bars),
        ] {
            session.ingest(frame).unwrap();
        }
        assert_eq!(
            session.letterbox().map(|letterbox| letterbox.content),
            Some(bars)
        );
    }

    #[test]
    fn parallelism_is_a_quarter_of_the_cores_between_one_and_four() {
        assert_eq!(parallelism_for_cores(1), 1);
        assert_eq!(parallelism_for_cores(4), 1);
        assert_eq!(parallelism_for_cores(8), 2);
        assert_eq!(parallelism_for_cores(16), 4);
        assert_eq!(parallelism_for_cores(64), 4);
    }

    #[test]
    fn best_size_keeps_the_length_of_an_axis_without_a_candidate() {
        let found = analysis(Some((40, 15.0)), None);
        assert_eq!(best_source_size(&found, THRESHOLD), Some((40, HEIGHT)));
        let native = analysis(None, None);
        assert_eq!(best_source_size(&native, THRESHOLD), None);
    }

    #[test]
    fn best_size_ignores_scores_below_the_threshold() {
        let weak = analysis(Some((40, 9.0)), Some((30, 9.5)));
        assert_eq!(best_source_size(&weak, THRESHOLD), None);
    }

    #[test]
    fn workers_quitting_on_the_time_budget_report_the_budget() {
        assert_eq!(drained_reason(false, true), StopReason::TimeBudget);
        assert_eq!(drained_reason(true, true), StopReason::Cancelled);
        assert_eq!(drained_reason(false, false), StopReason::AllSamples);
    }

    #[test]
    fn stops_after_enough_frames_with_a_stable_estimate() {
        let mut tracker = StabilityTracker::default();
        let best = Some((1280, 720));
        let stops: Vec<bool> = (1..=12)
            .map(|frames| tracker.record(frames, best))
            .collect();
        let first_stop = stops.iter().position(|&stop| stop).unwrap() + 1;
        assert_eq!(first_stop, MIN_FRAMES_FOR_EARLY_STOP);
        assert!(stops[first_stop..].iter().all(|&stop| stop));
    }

    #[test]
    fn a_changing_estimate_resets_the_streak() {
        let mut tracker = StabilityTracker::default();
        for frames in 1..=9 {
            assert!(!tracker.record(frames, Some((frames * 10, 720))));
        }
        let steady = Some((1280, 720));
        let results: Vec<bool> = (10..=14)
            .map(|frames| tracker.record(frames, steady))
            .collect();
        assert_eq!(results, [false, false, false, true, true]);
    }

    #[test]
    fn losing_the_estimate_resets_the_streak() {
        let mut tracker = StabilityTracker::default();
        let best = Some((1280, 720));
        for frames in 1..=7 {
            tracker.record(frames, best);
        }
        assert!(!tracker.record(8, None));
        for frames in 9..=11 {
            assert!(!tracker.record(frames, best));
        }
        assert!(tracker.record(12, best));
    }

    #[test]
    fn native_results_never_trigger_an_early_stop() {
        let mut tracker = StabilityTracker::default();
        assert!((1..=40).all(|frames| !tracker.record(frames, None)));
    }

    #[test]
    fn combined_stats_span_all_frames() {
        let stats = [
            PlaneStats {
                min: 0.1,
                max: 0.8,
                mean: 0.4,
                std_dev: 0.2,
            },
            PlaneStats {
                min: 0.0,
                max: 0.9,
                mean: 0.6,
                std_dev: 0.3,
            },
        ];
        let combined = combine_stats(&stats);
        assert_eq!((combined.min, combined.max), (0.0, 0.9));
        assert!((combined.mean - 0.5).abs() < 1e-12);
        assert!((combined.std_dev - 0.25).abs() < 1e-12);
    }

    #[test]
    fn tally_notes_mention_only_nonzero_counts() {
        let tally = FrameTally {
            duplicate: 2,
            wrong_size: 1,
            ..FrameTally::default()
        };
        let notes = tally.skip_notes();
        assert_eq!(notes.len(), 2);
        assert!(notes[0].starts_with("2 duplicate"));
        assert!(notes[1].contains("different size"));
    }

    #[test]
    fn cross_checking_keeps_the_first_analyzed_frame_and_its_time() {
        let info = crate::ffmpeg::probe::parse_probe(
            r#"{"streams":[{"codec_name":"h264","width":40,"height":30,"pix_fmt":"yuv420p"}]}"#,
        )
        .unwrap();
        let whole = Rect {
            x: 0,
            y: 0,
            width: 40,
            height: 30,
        };
        let textured = |seed: usize| {
            let data = (0..40 * 30)
                .map(|i| 0.2 + 0.6 * ((i % 40 * 7 + i / 40 * 3 + seed) % 11) as f32 / 10.0)
                .collect();
            Plane::new(40, 30, data).unwrap()
        };
        for cross_check in [false, true] {
            let mut session = Session::new(&info, DetectorParams::default(), cross_check);
            for seed in 1..=LETTERBOX_PROBE_FRAMES {
                let mut frame = sampled(textured(seed), whole);
                frame.at_seconds = Some(seed as f64 * 1.5);
                session.ingest(frame).unwrap();
            }
            let (_, companion) = session.final_analyses().unwrap();
            assert_eq!(companion.is_some(), cross_check);
            let reference = session.reference.as_ref();
            assert_eq!(reference.is_some(), cross_check);
            if let Some(reference) = reference {
                assert_eq!(reference.at_seconds, Some(1.5));
            }
        }
    }
}
