//! The analysis entry points: still images in-process, other files through ffmpeg.

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use trures_core::PairedDetector;
use trures_core::detect::analyze_plane;
use trures_core::quant_consistency::{QuantTable, is_comb_harmonic};
use trures_core::{Analysis, Axis, AxisResult, DetectorParams, Plane, PlaneStats, Resolution};
use trures_media::ffmpeg::FfmpegError;
use trures_media::ffmpeg::analyze::{
    DEFAULT_MAX_FRAMES, VideoAnalysis, VideoAnalysisConfig, analyze_video, planned_frame_count,
};
use trures_media::ffmpeg::extract::luma_format;
use trures_media::ffmpeg::locate::{Tools, locate_tools};
use trures_media::ffmpeg::probe::probe_video;
use trures_media::jpeg_tables::luma_quantization_table;
use trures_media::letterbox::autocrop_frame;
use trures_media::{Frame, FrameMeta, LumaSource, MediaError, load_image, load_image_bytes};

use crate::cancel::CancelToken;
use crate::checks::{CheckInputs, Checks};
use crate::evidence::{
    AxisEvidence, AxisFlags, QuantTesters, SourceEvidence, Verifications, confirm_sizes,
    confirm_sources, refine_with_quantization,
};
use crate::joint_checks::add_joint_checks;
use crate::proportional::{self, ProportionalReport, Reading, stretches_for, upscaled_size};
use crate::report::{CANCELLED_MESSAGE, FailureKind, FileReport, LetterboxReport, VideoReport};

const IMAGE_LOAD_CONTEXT: &str = "failed to load image";
const FFMPEG_FALLBACK_CONTEXT: &str = "not a supported image; ffmpeg fallback failed";

#[derive(Debug, Clone)]
pub struct VideoOptions {
    /// ffmpeg executable or directory to use instead of searching.
    pub ffmpeg: Option<PathBuf>,
    /// Upper bound on frames sampled from a video; also the budget for ffmpeg-decoded stills.
    pub max_frames: usize,
    /// `None` keeps the sampler's default budget.
    pub time_budget: Option<Duration>,
}

#[derive(Debug, Clone, Default)]
pub struct EngineConfig {
    pub detector: DetectorParams,
    /// Also run the second mirror statistic, a descale fit and (on JPEG) the quantization test on
    /// every candidate size, so a front end can show them all.
    /// Costs several times the detection itself.
    pub checks: bool,
    pub video: VideoOptions,
    /// Advice appended to a "not found" message, because the right remedy depends on the
    /// front end (a flag, a menu entry).
    pub ffmpeg_missing_hint: Option<String>,
}

impl Default for VideoOptions {
    fn default() -> Self {
        Self {
            ffmpeg: None,
            max_frames: DEFAULT_MAX_FRAMES,
            time_budget: None,
        }
    }
}

/// How far an analysis has got. Reported on the thread that called `analyze_path`.
#[derive(Debug, Clone)]
pub enum Progress {
    /// Reading and decoding a still image.
    Decoding,
    /// Running the detector on a decoded still image.
    Detecting,
    /// Asking ffmpeg about a video's streams.
    Probing,
    /// A video frame has been added; `analysis` is the best estimate so far.
    Frame {
        analyzed: usize,
        planned: usize,
        analysis: Box<Analysis>,
    },
}

/// Detector output for one decoded still image.
#[derive(Debug)]
pub struct ImageAnalysis {
    pub meta: FrameMeta,
    pub stats: PlaneStats,
    /// The per-axis reading.
    pub analysis: Analysis,
    /// The aspect-ratio-locked reading.
    pub proportional: ProportionalReport,
    /// The reported source size; `None` when nothing was found upscaled.
    pub resolution: Option<Resolution>,
    /// Confirmation of the reported size; only gathered when [`StillChecks::confirm_sources`].
    pub evidence: Option<SourceEvidence>,
}

/// Optional steps run after detection on a still image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StillChecks {
    /// On a JPEG, test whether harmonic source sizes explain the quantized coefficients and let
    /// that override the detector's choice.
    pub quant_consistency: bool,
    /// Descale (and, on JPEG, quantization) evidence for the final size.
    pub confirm_sources: bool,
}

impl Default for StillChecks {
    fn default() -> Self {
        Self {
            quant_consistency: true,
            confirm_sources: true,
        }
    }
}

/// Decodes the image at `path` with the built-in decoders and runs the detector on its luma.
/// The whole frame is analyzed, bars included, so scores against a dataset's known source sizes
/// stay comparable; [`Engine::analyze_path`] crops black bars first.
pub fn analyze_image(path: &Path, params: &DetectorParams) -> Result<ImageAnalysis, MediaError> {
    analyze_image_with(path, params, StillChecks::default())
}

/// [`analyze_image`] with the optional post-detection steps chosen by the caller.
pub fn analyze_image_with(
    path: &Path,
    params: &DetectorParams,
    checks: StillChecks,
) -> Result<ImageAnalysis, MediaError> {
    let bytes = std::fs::read(path)?;
    let frame = load_image_bytes(&bytes)?;
    let table = checks
        .quant_consistency
        .then(|| jpeg_table_of(&bytes, &frame.meta))
        .flatten();
    let testers = table
        .as_ref()
        .map(|table| QuantTesters::new(&frame.luma, table));
    let still = analyze_still(
        &frame.luma,
        &frame.meta,
        testers.as_ref(),
        params,
        checks,
        CrossCheck::Skip,
    );
    Ok(ImageAnalysis {
        stats: frame.luma.stats(),
        analysis: still.analysis,
        proportional: still.reading.report,
        resolution: still.reading.resolution,
        evidence: still.evidence,
        meta: frame.meta,
    })
}

/// The luma quantization table, when `path` is a JPEG whose luma the decoder took as its Y plane.
fn jpeg_table_of(bytes: &[u8], meta: &FrameMeta) -> Option<QuantTable> {
    if meta.luma_source != LumaSource::JpegY {
        return None;
    }
    luma_quantization_table(bytes)
}

/// Whether the other mirror statistic scores the image too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CrossCheck {
    Skip,
    Run,
}

struct StillOutcome {
    analysis: Analysis,
    reading: Reading,
    /// The other statistic's analysis; only with [`CrossCheck::Run`].
    companion: Option<Analysis>,
    evidence: Option<SourceEvidence>,
    detector: DetectorParams,
}

/// Detection plus the JPEG refinement, the proportional reading and the confirmation of the
/// reported size.
fn analyze_still(
    luma: &Plane,
    meta: &FrameMeta,
    testers: Option<&QuantTesters>,
    params: &DetectorParams,
    checks: StillChecks,
    cross_check: CrossCheck,
) -> StillOutcome {
    // A block codec's grid is known from the container, so the detector need not infer it.
    let detector = params.for_input(meta.block_codec.into());
    let (mut analysis, companion) = match cross_check {
        CrossCheck::Skip => (analyze_plane(luma, detector.clone()), None),
        CrossCheck::Run => {
            let mut paired = PairedDetector::new(luma.width(), luma.height(), detector.clone());
            paired
                .add_frame(luma)
                .expect("dimensions match by construction");
            let analysis_of = |detector: &trures_core::Detector| {
                detector
                    .analysis()
                    .expect("one frame was added by construction")
            };
            let companion = paired.companion().expect("a full pair has a companion");
            (analysis_of(paired.primary()), Some(analysis_of(companion)))
        }
    };
    let quant_consistent = testers.map_or_else(AxisFlags::default, |testers| {
        refine_with_quantization(testers, &mut analysis, &detector)
    });
    let verifications = Verifications::new(luma);
    let mut evidence = checks
        .confirm_sources
        .then(|| {
            confirm_sources(
                &verifications,
                &analysis,
                quant_consistent,
                meta.block_codec,
            )
        })
        .flatten();
    // Codec files keep their unconfirmed peaks: block-grid harmonics there are judged by the
    // quantization check, and the descale fit says little about them.
    if !meta.block_codec
        && let Some(found) = evidence.as_mut()
    {
        reject_unconfirmed_on_sharp_axes(&mut analysis, found);
    }
    let mut reading = proportional::read(
        &analysis,
        &[SQUARE_PIXELS],
        &detector.proportional,
        |axis, size| {
            // On a codec file the descale fit backs grid harmonics for natives too.
            let length = match axis {
                Axis::Horizontal => luma.width(),
                Axis::Vertical => luma.height(),
            };
            checks.confirm_sources
                && !(meta.block_codec && is_comb_harmonic(size, length))
                && verifications.confirms(axis, size)
        },
    );
    if checks.confirm_sources {
        // The refinement already judged each axis's own size; other sizes are tested here.
        let quant_consistent_at = |axis: Axis, size: usize| {
            let (result, refined_consistent) = match axis {
                Axis::Horizontal => (&analysis.width, quant_consistent.width),
                Axis::Vertical => (&analysis.height, quant_consistent.height),
            };
            if result.best.as_ref().is_some_and(|best| best.size == size) {
                return refined_consistent;
            }
            testers
                .and_then(|testers| testers.axis(axis))
                .and_then(|tester| tester.assess(size))
                .is_some_and(|verdict| verdict.consistent)
        };
        evidence = confirm_resolution(
            &verifications,
            &analysis,
            reading.resolution.as_ref(),
            evidence.as_ref(),
            quant_consistent_at,
            meta.block_codec,
        );
        if !meta.block_codec {
            reject_unconfirmed_sharp_inference(&analysis, &mut reading, &mut evidence);
        }
    }
    StillOutcome {
        analysis,
        reading,
        companion,
        evidence,
        detector,
    }
}

/// Stills store square pixels.
const SQUARE_PIXELS: f64 = 1.0;

/// Evidence for the reported size, reusing what was gathered for the per-axis sizes.
fn confirm_resolution(
    verifications: &Verifications,
    analysis: &Analysis,
    resolution: Option<&Resolution>,
    per_axis: Option<&SourceEvidence>,
    quant_consistent: impl Fn(Axis, usize) -> bool,
    block_codec: bool,
) -> Option<SourceEvidence> {
    let sizes = (
        upscaled_size(resolution, &analysis.width, Axis::Horizontal),
        upscaled_size(resolution, &analysis.height, Axis::Vertical),
    );
    let known = |axis: Axis, size: Option<usize>| -> Option<AxisEvidence> {
        let found = per_axis?;
        let slot = match axis {
            Axis::Horizontal => &found.width,
            Axis::Vertical => &found.height,
        };
        slot.clone().filter(|evidence| Some(evidence.size) == size)
    };
    let (known_width, known_height) = (
        known(Axis::Horizontal, sizes.0),
        known(Axis::Vertical, sizes.1),
    );
    let still_needed =
        |size: Option<usize>, known: &Option<AxisEvidence>| size.filter(|_| known.is_none());
    let gathered = confirm_sizes(
        verifications,
        analysis,
        (
            still_needed(sizes.0, &known_width),
            still_needed(sizes.1, &known_height),
        ),
        quant_consistent,
        block_codec,
    );
    let width = known_width.or_else(|| gathered.as_ref()?.width.clone());
    let height = known_height.or_else(|| gathered.as_ref()?.height.clone());
    (width.is_some() || height.is_some()).then_some(SourceEvidence { width, height })
}

/// An axis whose size only follows from the aspect ratio, or from the joint score, cannot be
/// pixel-sharp without the descale fit backing it (see [`reject_unconfirmed_on_sharp_axes`]).
/// An inferred axis falls back to its native size, keeping the other axis's own finding; a
/// joint-only source is dropped.
fn reject_unconfirmed_sharp_inference(
    analysis: &Analysis,
    reading: &mut Reading,
    evidence: &mut Option<SourceEvidence>,
) {
    let (Some(Resolution::Proportional(source)), Some(found)) =
        (reading.resolution, evidence.as_mut())
    else {
        return;
    };
    // A size the axis found itself was already judged by `reject_unconfirmed_on_sharp_axes`.
    let rejected = |axis: &AxisResult, size: usize, slot: &Option<AxisEvidence>| {
        axis.best.as_ref().is_none_or(|best| best.size != size)
            && axis.is_pixel_sharp()
            && slot.as_ref().is_some_and(|found| !found.is_confirmed())
    };
    let width_rejected = rejected(&analysis.width, source.width, &found.width);
    let height_rejected = rejected(&analysis.height, source.height, &found.height);
    if !width_rejected && !height_rejected {
        return;
    }
    let own_size = |axis: &AxisResult| {
        axis.best
            .as_ref()
            .map(|best| best.size)
            .filter(|&size| size < axis.length)
    };
    let (own_width, own_height) = (own_size(&analysis.width), own_size(&analysis.height));
    reading.report.source = None;
    let keeps_own_size = |rejected: bool, own: Option<usize>| !rejected && own.is_some();
    if source.inferred.is_some()
        && (keeps_own_size(width_rejected, own_width)
            || keeps_own_size(height_rejected, own_height))
    {
        found.width = found.width.take().filter(|_| !width_rejected);
        found.height = found.height.take().filter(|_| !height_rejected);
        let kept = |rejected: bool, own: Option<usize>, length: usize| {
            own.filter(|_| !rejected).unwrap_or(length)
        };
        reading.resolution = Some(Resolution::PerAxis {
            width: kept(width_rejected, own_width, analysis.width.length),
            height: kept(height_rejected, own_height, analysis.height.length),
        });
    } else {
        *evidence = None;
        reading.resolution = None;
    }
}

/// A mirror peak on a pixel-sharp axis that the descale fit does not back is a false alarm: a
/// smooth upscale cannot leave edges that sharp, and periodic UI content (character pitch, line
/// pitch) produces mirror peaks that no resampling explains.
fn reject_unconfirmed_on_sharp_axes(analysis: &mut Analysis, evidence: &mut SourceEvidence) {
    for (axis, slot) in [
        (&mut analysis.width, &mut evidence.width),
        (&mut analysis.height, &mut evidence.height),
    ] {
        if axis.is_pixel_sharp() && slot.as_ref().is_some_and(|found| !found.is_confirmed()) {
            axis.discard_best();
            *slot = None;
        }
    }
}

/// Why ffmpeg could not be located; the text is ready to show.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct LocateFailure {
    message: String,
    not_found: bool,
}

impl LocateFailure {
    fn new(error: &FfmpegError, hint: Option<&str>) -> Self {
        let not_found = matches!(error, FfmpegError::NotFound { .. });
        let message = match (not_found, hint) {
            (true, Some(hint)) => format!("{error}; {hint}"),
            _ => error.to_string(),
        };
        Self { message, not_found }
    }

    /// True when no ffmpeg exists at the searched places (as opposed to an unusable one).
    pub(crate) fn is_not_found(&self) -> bool {
        self.not_found
    }
}

/// Runs analyses with one configuration. ffmpeg is located at most once, and only when a file
/// actually needs it; to pick up a newly installed or changed ffmpeg, build a new engine.
pub struct Engine {
    config: EngineConfig,
    tools: OnceLock<Result<Tools, LocateFailure>>,
    /// Each analysis already runs several multithreaded ffmpeg processes sized to the machine,
    /// so analyses of different files run one at a time instead of oversubscribing the cores.
    one_video_at_a_time: Mutex<()>,
}

impl Engine {
    pub fn new(config: EngineConfig) -> Self {
        Self {
            config,
            tools: OnceLock::new(),
            one_video_at_a_time: Mutex::new(()),
        }
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// The ffmpeg this engine uses, locating it on first call.
    pub fn ffmpeg(&self) -> Result<&Tools, &LocateFailure> {
        self.tools
            .get_or_init(|| {
                locate_tools(self.config.video.ffmpeg.clone())
                    .map_err(|error| LocateFailure::new(&error, self.hint()))
            })
            .as_ref()
    }

    fn hint(&self) -> Option<&str> {
        self.config.ffmpeg_missing_hint.as_deref()
    }

    /// Analyzes one file: still images in-process, anything else through ffmpeg.
    ///
    /// Never fails as a call; problems are carried in the report. `on_progress` runs on the
    /// calling thread. Cancelling interrupts a video promptly and keeps what it has gathered;
    /// a still image cannot be interrupted once decoding has started.
    pub fn analyze_path(
        &self,
        path: &Path,
        cancel: &CancelToken,
        mut on_progress: impl FnMut(Progress),
    ) -> FileReport {
        let path_label = path.display().to_string();
        if cancel.is_cancelled() {
            return FileReport::cancelled(path_label);
        }
        on_progress(Progress::Decoding);
        match load_image(path) {
            Err(MediaError::Unsupported(_)) => {
                self.analyze_with_ffmpeg(path, path_label, cancel, on_progress)
            }
            Err(error) => FileReport::failed(
                path_label,
                FailureKind::Other,
                format!("{IMAGE_LOAD_CONTEXT}: {}", describe_chain(&error)),
            ),
            Ok(frame) => {
                on_progress(Progress::Detecting);
                self.analyze_still_frame(path, path_label, frame, cancel)
            }
        }
    }

    /// Detection on a decoded still image, plus the optional cross-checks.
    fn analyze_still_frame(
        &self,
        path: &Path,
        path_label: String,
        frame: Frame,
        cancel: &CancelToken,
    ) -> FileReport {
        // Black bars carry no picture and their hard edge smears energy over the spectrum.
        let (frame, letterbox) = autocrop_frame(frame);
        // Cropping moves the 8x8 grid unless the offset is a block multiple, so a cropped
        // JPEG gives the quantization test nothing to work with.
        let table = letterbox
            .is_none()
            .then(|| std::fs::read(path).ok())
            .flatten()
            .and_then(|bytes| jpeg_table_of(&bytes, &frame.meta));
        let testers = table
            .as_ref()
            .map(|table| QuantTesters::new(&frame.luma, table));
        let cross_check = if self.config.checks {
            CrossCheck::Run
        } else {
            CrossCheck::Skip
        };
        let mut still = analyze_still(
            &frame.luma,
            &frame.meta,
            testers.as_ref(),
            &self.config.detector,
            StillChecks::default(),
            cross_check,
        );
        let checks = still.companion.as_ref().and_then(|companion| {
            let checks = Checks::compute(&CheckInputs {
                luma: &frame.luma,
                primary: &still.analysis,
                primary_params: &still.detector,
                companion,
                testers: testers.as_ref(),
                cancel,
            })?;
            add_joint_checks(
                &mut still.reading.report,
                &frame.luma,
                testers.as_ref(),
                cancel,
            )
            .then_some(checks)
        });
        drop(testers);
        if still.companion.is_some() && checks.is_none() {
            return FileReport::cancelled(path_label);
        }
        let source = still.reading.resolution.map(|resolution| resolution.size());
        FileReport {
            evidence: still.evidence,
            path: path_label,
            letterbox: letterbox.map(|bars| LetterboxReport::new(bars, source)),
            stats: Some(frame.luma.stats()),
            analysis: Some(still.analysis),
            proportional: Some(still.reading.report),
            verdict_basis: still
                .reading
                .resolution
                .map(|resolution| resolution.basis()),
            checks,
            detector: Some(still.detector),
            companion: still.companion,
            meta: Some(frame.meta),
            video: None,
            error: None,
            failure: None,
        }
    }

    /// Formats the in-process decoders cannot read go through the ffmpeg executables.
    fn analyze_with_ffmpeg(
        &self,
        path: &Path,
        path_label: String,
        cancel: &CancelToken,
        on_progress: impl FnMut(Progress),
    ) -> FileReport {
        match self.analyze_video_file(path, cancel, on_progress) {
            Ok(outcome) => FileReport {
                path: path_label,
                meta: Some(outcome.meta),
                stats: Some(outcome.stats),
                analysis: Some(outcome.analysis),
                verdict_basis: outcome
                    .reading
                    .resolution
                    .map(|resolution| resolution.basis()),
                proportional: Some(outcome.reading.report),
                video: Some(outcome.video),
                letterbox: outcome.letterbox,
                evidence: None,
                checks: outcome.checks,
                detector: Some(outcome.detector),
                companion: outcome.companion,
                error: None,
                failure: None,
            },
            Err(failure) => {
                let kind = if cancel.is_cancelled() {
                    FailureKind::Cancelled
                } else {
                    failure.kind
                };
                FileReport::failed(
                    path_label,
                    kind,
                    format!("{FFMPEG_FALLBACK_CONTEXT}: {}", failure.reason),
                )
            }
        }
    }

    fn analyze_video_file(
        &self,
        path: &Path,
        cancel: &CancelToken,
        mut on_progress: impl FnMut(Progress),
    ) -> Result<VideoOutcome, VideoFailure> {
        let tools = self.ffmpeg().map_err(|failure| VideoFailure {
            kind: if failure.is_not_found() {
                FailureKind::FfmpegMissing
            } else {
                FailureKind::Other
            },
            reason: failure.to_string(),
        })?;
        let _turn = self
            .one_video_at_a_time
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        on_progress(Progress::Probing);
        let info = probe_video(tools, path).map_err(VideoFailure::other)?;
        let defaults = VideoAnalysisConfig::default();
        let options = &self.config.video;
        let config = VideoAnalysisConfig {
            max_frames: options.max_frames,
            time_budget: options.time_budget.unwrap_or(defaults.time_budget),
            detector: self.config.detector.for_input(info.is_block_codec().into()),
            cross_check: self.config.checks,
            ..defaults
        };
        let planned = planned_frame_count(&info, config.max_frames);
        let result = analyze_video(
            tools,
            &info,
            path,
            &config,
            &|| cancel.is_cancelled(),
            |analyzed, analysis| {
                on_progress(Progress::Frame {
                    analyzed,
                    planned,
                    analysis: Box::new(analysis.clone()),
                });
            },
        )
        .map_err(VideoFailure::other)?;
        outcome_from(result, tools, cancel)
    }
}

struct VideoFailure {
    kind: FailureKind,
    reason: String,
}

impl VideoFailure {
    fn other(error: impl fmt::Display) -> Self {
        Self {
            kind: FailureKind::Other,
            reason: error.to_string(),
        }
    }
}

/// Everything a file report needs from a video.
struct VideoOutcome {
    meta: FrameMeta,
    stats: PlaneStats,
    analysis: Analysis,
    reading: Reading,
    video: VideoReport,
    letterbox: Option<LetterboxReport>,
    checks: Option<Checks>,
    detector: DetectorParams,
    companion: Option<Analysis>,
}

fn outcome_from(
    result: VideoAnalysis,
    tools: &Tools,
    cancel: &CancelToken,
) -> Result<VideoOutcome, VideoFailure> {
    let VideoAnalysis {
        info,
        analysis,
        detector,
        companion,
        reference,
        luma_stats,
        frames_analyzed,
        frames_sampled,
        frames_planned,
        stop_reason,
        film_grain,
        notes,
        letterbox,
    } = result;
    // With bars cropped, the analyzed picture is the content, not the stored frame.
    let (width, height) = letterbox.map_or_else(
        || info.analysis_size(),
        |bars| (bars.content.width, bars.content.height),
    );
    // Without a stated source depth, report the depth of the luma that was actually read.
    let bit_depth = info.bit_depth.unwrap_or_else(|| luma_format(&info).bits);
    // Videos carry no descale evidence, so an axis without a mirror is not given a second look.
    let mut reading = proportional::read(
        &analysis,
        &stretches_for(info.sample_aspect_ratio.as_deref()),
        &detector.proportional,
        |_, _| false,
    );
    let source = reading.resolution.map(|resolution| resolution.size());
    let letterbox = letterbox.map(|bars| LetterboxReport::new(bars, source));
    let checks = companion
        .as_ref()
        .zip(reference.as_ref())
        .map(|(companion, reference)| {
            let checks = Checks::compute(&CheckInputs {
                luma: &reference.luma,
                primary: &analysis,
                primary_params: &detector,
                companion,
                testers: None,
                cancel,
            })?;
            add_joint_checks(&mut reading.report, &reference.luma, None, cancel).then_some(checks)
        });
    if checks == Some(None) {
        return Err(VideoFailure {
            kind: FailureKind::Cancelled,
            reason: CANCELLED_MESSAGE.to_owned(),
        });
    }
    Ok(VideoOutcome {
        checks: checks.flatten(),
        detector,
        companion,
        letterbox,
        meta: FrameMeta {
            width,
            height,
            format: info.codec.clone(),
            bit_depth,
            luma_source: LumaSource::VideoY,
            block_codec: info.is_block_codec(),
            notes,
        },
        stats: luma_stats,
        analysis,
        reading,
        video: VideoReport {
            info,
            frames_analyzed,
            frames_sampled,
            frames_planned,
            stop_reason,
            film_grain,
            ffmpeg_version: tools.version.to_string(),
        },
    })
}

/// The error and each of its sources, joined by `: `.
fn describe_chain(error: &dyn Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence::{AxisEvidence, EvidenceBasis};
    use trures_core::detect::{Candidate, Decision};

    const TEST_HINT: &str = "install one";

    #[test]
    fn a_missing_ffmpeg_comes_with_the_front_ends_remedy() {
        let failure =
            LocateFailure::new(&FfmpegError::NotFound { searched: vec![] }, Some(TEST_HINT));
        assert!(failure.is_not_found());
        assert!(failure.to_string().ends_with("; install one"), "{failure}");
        let without_hint = LocateFailure::new(&FfmpegError::NotFound { searched: vec![] }, None);
        assert!(!without_hint.to_string().contains("install one"));
    }

    #[test]
    fn other_locate_errors_are_not_reported_as_missing() {
        let failure = LocateFailure::new(&FfmpegError::NoVideoStream, Some(TEST_HINT));
        assert!(!failure.is_not_found());
        assert_eq!(failure.to_string(), "no video stream found");
    }

    #[test]
    fn chain_description_includes_every_source() {
        let error = MediaError::from(std::io::Error::from(std::io::ErrorKind::NotFound));
        let text = describe_chain(&error);
        assert!(text.starts_with("i/o error: "), "{text}");
    }

    #[test]
    fn a_cancelled_token_stops_before_any_work() {
        let engine = Engine::new(EngineConfig::default());
        let token = CancelToken::new();
        token.cancel();
        let report = engine.analyze_path(Path::new("/nonexistent/file.png"), &token, |_| {});
        assert_eq!(report.failure, Some(FailureKind::Cancelled));
    }

    #[test]
    fn a_missing_file_is_a_plain_failure() {
        let engine = Engine::new(EngineConfig::default());
        let report = engine.analyze_path(
            Path::new("/nonexistent/file.png"),
            &CancelToken::new(),
            |_| {},
        );
        assert_eq!(report.failure, Some(FailureKind::Other));
        assert!(
            report
                .error
                .as_deref()
                .is_some_and(|error| error.starts_with("failed to load image: i/o error"))
        );
    }

    const TEST_IMAGE_SIDE: usize = 192;

    fn write_test_png() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let field = trures_core::synth::natural_field(TEST_IMAGE_SIDE, TEST_IMAGE_SIDE, 2.0, 7);
        let pixels = field
            .data()
            .iter()
            .map(|&value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let path = directory.path().join("field.png");
        image::GrayImage::from_raw(TEST_IMAGE_SIDE as u32, TEST_IMAGE_SIDE as u32, pixels)
            .unwrap()
            .save(&path)
            .unwrap();
        (directory, path)
    }

    #[test]
    fn a_letterboxed_image_is_cropped_reported_and_serialized_only_then() {
        let (_directory, plain) = write_test_png();
        let bar = 24usize;
        let field = image::open(&plain).unwrap().to_luma8();
        let boxed = image::GrayImage::from_fn(
            TEST_IMAGE_SIDE as u32,
            (TEST_IMAGE_SIDE + 2 * bar) as u32,
            |x, y| {
                let row = y as usize;
                if (bar..bar + TEST_IMAGE_SIDE).contains(&row) {
                    *field.get_pixel(x, (row - bar) as u32)
                } else {
                    image::Luma([0])
                }
            },
        );
        let boxed_path = plain.with_file_name("boxed.png");
        boxed.save(&boxed_path).unwrap();

        let engine = Engine::new(EngineConfig::default());
        let report = engine.analyze_path(&boxed_path, &CancelToken::new(), |_| {});
        let bars = report.letterbox.as_ref().expect("bars are reported");
        assert_eq!(bars.letterbox.content.y, bar);
        let meta = report.meta.as_ref().unwrap();
        assert_eq!(
            (meta.width, meta.height),
            (TEST_IMAGE_SIDE, TEST_IMAGE_SIDE)
        );
        assert!(
            meta.notes
                .iter()
                .any(|note| note.starts_with("letterbox cropped"))
        );
        assert!(
            serde_json::to_string(&report)
                .unwrap()
                .contains("\"letterbox\"")
        );

        let unaffected = engine.analyze_path(&plain, &CancelToken::new(), |_| {});
        assert!(unaffected.letterbox.is_none());
        assert!(
            !serde_json::to_string(&unaffected)
                .unwrap()
                .contains("letterbox")
        );
    }

    const SOURCE_SIZE: (usize, usize) = (400, 300);
    const UPSCALED_SIZE: (usize, usize) = (600, 450);

    fn write_upscaled_png() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let field = trures_core::synth::natural_field(SOURCE_SIZE.0, SOURCE_SIZE.1, 2.0, 9);
        let upscaled = trures_core::resample::resize(
            &field,
            UPSCALED_SIZE.0,
            UPSCALED_SIZE.1,
            trures_core::resample::Kernel::CATMULL_ROM,
        );
        let pixels = upscaled
            .data()
            .iter()
            .map(|&value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let path = directory.path().join("upscaled.png");
        image::GrayImage::from_raw(UPSCALED_SIZE.0 as u32, UPSCALED_SIZE.1 as u32, pixels)
            .unwrap()
            .save(&path)
            .unwrap();
        (directory, path)
    }

    #[test]
    fn checks_are_left_out_unless_asked_for() {
        let (_directory, path) = write_upscaled_png();
        let report =
            Engine::new(EngineConfig::default()).analyze_path(&path, &CancelToken::new(), |_| {});
        assert!(report.checks.is_none());
        assert!(report.companion.is_none());
        assert!(
            !serde_json::to_string(&report)
                .unwrap()
                .contains("\"checks\"")
        );
    }

    #[test]
    fn a_still_report_carries_every_check() {
        let (_directory, path) = write_upscaled_png();
        let engine = Engine::new(EngineConfig {
            checks: true,
            ..EngineConfig::default()
        });
        let report = engine.analyze_path(&path, &CancelToken::new(), |_| {});

        let checks = report.checks.as_ref().expect("a decoded image has checks");
        let suggested = report
            .analysis
            .as_ref()
            .unwrap()
            .width
            .best
            .as_ref()
            .unwrap();
        assert_eq!(suggested.size, SOURCE_SIZE.0);
        let candidate = checks
            .width
            .candidates
            .iter()
            .find(|candidate| candidate.size == SOURCE_SIZE.0)
            .expect("the suggestion is a candidate");
        assert!(candidate.classic_score.is_some() && candidate.weighted_score.is_some());
        let fit = candidate
            .descale
            .as_ref()
            .expect("a smaller size is descaled");
        assert_eq!(fit.kernel, "bicubic_b0_c0.5");
        assert!(candidate.jpeg_consistent.is_none());
        assert!(
            checks
                .width
                .candidates
                .iter()
                .any(|candidate| candidate.size == UPSCALED_SIZE.0 && candidate.descale.is_none())
        );
        let curve = checks
            .height
            .descale_curve
            .as_ref()
            .expect("the axis is long enough");
        assert_eq!(curve.sizes.len(), curve.relative_errors.len());
        let lowest = curve
            .relative_errors
            .iter()
            .position(|&error| {
                error
                    == curve
                        .relative_errors
                        .iter()
                        .copied()
                        .fold(f32::MAX, f32::min)
            })
            .unwrap();
        assert_eq!(curve.sizes[lowest], SOURCE_SIZE.1);

        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("\"checks\"") && json.contains("\"classic_score\""));
    }

    #[test]
    fn an_image_report_matches_the_direct_analysis_and_reports_progress() {
        let (_directory, path) = write_test_png();
        let engine = Engine::new(EngineConfig::default());
        let mut stages = Vec::new();
        let report = engine.analyze_path(&path, &CancelToken::new(), |progress| {
            stages.push(matches!(progress, Progress::Decoding | Progress::Detecting));
        });
        let direct = analyze_image(&path, &DetectorParams::default()).unwrap();

        assert_eq!(report.error, None);
        assert_eq!(report.analysis.as_ref(), Some(&direct.analysis));
        assert_eq!(report.stats, Some(direct.stats));
        assert_eq!(stages, [true, true]);
        assert!(report.verdict().is_some());
    }

    #[test]
    fn a_file_needing_ffmpeg_reports_it_missing_with_the_hint() {
        let scratch = tempfile::tempdir().unwrap();
        let directory = scratch.path();
        let not_an_image = directory.join("clip.mp4");
        std::fs::write(&not_an_image, b"not an image").unwrap();
        let engine = Engine::new(EngineConfig {
            video: VideoOptions {
                ffmpeg: Some(directory.join("no-such-ffmpeg")),
                ..VideoOptions::default()
            },
            ffmpeg_missing_hint: Some(TEST_HINT.to_owned()),
            ..EngineConfig::default()
        });

        let report = engine.analyze_path(&not_an_image, &CancelToken::new(), |_| {});

        assert_eq!(report.failure, Some(FailureKind::FfmpegMissing));
        let message = report.error.unwrap();
        assert!(message.starts_with(FFMPEG_FALLBACK_CONTEXT), "{message}");
        assert!(message.ends_with(TEST_HINT), "{message}");
    }

    const FLAGGED_SIZE: usize = 128;
    const SHARP_EDGES: f32 = 2.5;
    const SOFT_EDGES: f32 = 1.5;
    const FLAT_GRAPHICS: f32 = 0.9;

    fn flagged_analysis(edge_sharpness: f32) -> Analysis {
        let field = trures_core::synth::natural_field(TEST_IMAGE_SIDE, TEST_IMAGE_SIDE, 2.0, 3);
        let mut analysis = analyze_plane(&field, DetectorParams::default());
        for axis in [&mut analysis.width, &mut analysis.height] {
            axis.best = Some(Candidate {
                size: FLAGGED_SIZE,
                score: 10.0,
                block_aligned: false,
            });
            axis.decision = Some(Decision::Mirror);
            axis.edge_sharpness = edge_sharpness;
            axis.flat_share = FLAT_GRAPHICS;
        }
        analysis
    }

    fn evidence_with(basis: EvidenceBasis) -> Option<AxisEvidence> {
        Some(AxisEvidence {
            size: FLAGGED_SIZE,
            basis,
            kernel: None,
            refined_size: None,
        })
    }

    #[test]
    fn an_unconfirmed_peak_on_pixel_sharp_axes_is_discarded() {
        let mut analysis = flagged_analysis(SHARP_EDGES);
        let mut evidence = SourceEvidence {
            width: evidence_with(EvidenceBasis::Unconfirmed),
            height: evidence_with(EvidenceBasis::Descale),
        };
        reject_unconfirmed_on_sharp_axes(&mut analysis, &mut evidence);
        assert_eq!(analysis.width.best, None);
        assert_eq!(analysis.width.decision, None);
        assert_eq!(evidence.width, None);
        assert!(analysis.height.best.is_some(), "a confirmed peak survives");
        assert!(evidence.height.is_some());
    }

    #[test]
    fn an_unconfirmed_peak_on_soft_axes_is_kept() {
        let mut analysis = flagged_analysis(SOFT_EDGES);
        let mut evidence = SourceEvidence {
            width: evidence_with(EvidenceBasis::Unconfirmed),
            height: evidence_with(EvidenceBasis::Unconfirmed),
        };
        reject_unconfirmed_on_sharp_axes(&mut analysis, &mut evidence);
        assert!(analysis.width.best.is_some() && analysis.height.best.is_some());
        assert!(evidence.width.is_some() && evidence.height.is_some());
    }
}
