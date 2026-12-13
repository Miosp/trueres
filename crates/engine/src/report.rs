//! The serializable per-file report and its text-facing summaries.

use serde::Serialize;
use trures_core::{Analysis, Basis, DetectorParams, Letterbox, PlaneStats};
use trures_media::FrameMeta;
use trures_media::ffmpeg::analyze::{FilmGrain, StopReason};
use trures_media::ffmpeg::probe::VideoInfo;

use crate::checks::Checks;
use crate::evidence::SourceEvidence;
use crate::proportional::ProportionalReport;
use crate::verdict::Verdict;

pub(crate) const CANCELLED_MESSAGE: &str = "cancelled";

/// Why a file produced no analysis, for callers that react differently to each cause.
/// Not part of the serialized report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    /// The file needs ffmpeg and none could be located.
    FfmpegMissing,
    Cancelled,
    Other,
}

#[derive(Debug, Default, Serialize)]
pub struct FileReport {
    pub path: String,
    pub meta: Option<FrameMeta>,
    pub stats: Option<PlaneStats>,
    /// The per-axis reading: each axis's own source size.
    pub analysis: Option<Analysis>,
    /// The aspect-ratio-locked reading: one scale factor for both axes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proportional: Option<ProportionalReport>,
    /// Which reading the verdict reports; absent when nothing was found upscaled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verdict_basis: Option<Basis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoReport>,
    /// Black bars cropped off before analysis; absent when the whole frame was analyzed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub letterbox: Option<LetterboxReport>,
    /// How well the detected source size is supported; absent for native images and videos.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<SourceEvidence>,
    /// Every check on every candidate size, for a human to weigh against the suggestion.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checks: Option<Checks>,
    /// The detector parameters `analysis` was computed with, so a front end can tell which
    /// statistic and threshold produced it. Not serialized.
    #[serde(skip)]
    pub detector: Option<DetectorParams>,
    /// The same evidence scored by the other mirror statistic, for its score chart. Not
    /// serialized: the candidates it found are in `checks`.
    #[serde(skip)]
    pub companion: Option<Analysis>,
    pub error: Option<String>,
    #[serde(skip)]
    pub failure: Option<FailureKind>,
}

impl FileReport {
    pub fn failed(path: String, kind: FailureKind, message: String) -> Self {
        Self {
            path,
            error: Some(message),
            failure: Some(kind),
            ..Self::default()
        }
    }

    pub fn cancelled(path: String) -> Self {
        Self::failed(path, FailureKind::Cancelled, CANCELLED_MESSAGE.into())
    }

    /// The conclusion: the proportional source when that reading decided, else the per-axis
    /// one.
    pub fn verdict(&self) -> Option<Verdict> {
        let analysis = self.analysis.as_ref()?;
        let proportional_source = self
            .proportional
            .as_ref()
            .and_then(|report| report.source)
            .filter(|_| self.verdict_basis == Some(Basis::Proportional));
        let verdict = match proportional_source {
            Some(source) => Verdict::Upscaled {
                width: source.width,
                height: source.height,
            },
            None => Verdict::of(analysis),
        };
        Some(verdict.with_evidence(self.evidence.as_ref()))
    }
}

/// Black bars that were cropped away. `meta` and `analysis` then describe the picture inside
/// the bars; this carries what the bars were and the source size scaled back to the full frame.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LetterboxReport {
    #[serde(flatten)]
    pub letterbox: Letterbox,
    /// Source size of the whole frame, when the picture was found to be upscaled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_frame_source: Option<(usize, usize)>,
}

impl LetterboxReport {
    /// `source` is the reported source size of the picture inside the bars, if it was upscaled.
    pub fn new(letterbox: Letterbox, source: Option<(usize, usize)>) -> Self {
        Self {
            full_frame_source: source.map(|source| letterbox.full_frame_size(source)),
            letterbox,
        }
    }

    /// The `crop` line of the text report, e.g. `letterbox 1920x800 at (0,140); full-frame source
    /// 1280x853`.
    pub fn summary(&self) -> String {
        let content = &self.letterbox.content;
        let bars = format!(
            "letterbox {}x{} at ({},{})",
            content.width, content.height, content.x, content.y
        );
        match self.full_frame_source {
            Some((width, height)) => format!("{bars}; full-frame source {width}x{height}"),
            None => bars,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct VideoReport {
    pub info: VideoInfo,
    pub frames_analyzed: usize,
    pub frames_sampled: usize,
    pub frames_planned: usize,
    pub stop_reason: StopReason,
    pub film_grain: FilmGrain,
    pub ffmpeg_version: String,
}

impl VideoReport {
    /// The `video` line of the text report.
    pub fn header_line(&self) -> String {
        format!(
            "  video   {}  {} frames analyzed ({} sampled of {} planned), stopped: {}\n",
            self.info.summary(),
            self.frames_analyzed,
            self.frames_sampled,
            self.frames_planned,
            self.stop_reason,
        )
    }
}

#[cfg(test)]
mod tests {
    use trures_media::ffmpeg::probe::ColorRange;

    use super::*;

    fn report() -> VideoReport {
        VideoReport {
            info: VideoInfo {
                tile_grid: None,
                codec: "hevc".to_owned(),
                width: 3840,
                height: 2160,
                pix_fmt: "yuv420p10le".to_owned(),
                bit_depth: Some(10),
                color_range: ColorRange::Limited,
                color_transfer: Some("smpte2084".to_owned()),
                color_primaries: None,
                field_order: None,
                sample_aspect_ratio: None,
                duration_seconds: Some(60.0),
                frame_count: None,
                rotation_degrees: None,
                dolby_vision: false,
                is_still_image: false,
            },
            frames_analyzed: 12,
            frames_sampled: 14,
            frames_planned: 32,
            stop_reason: StopReason::Stable,
            film_grain: FilmGrain::Absent,
            ffmpeg_version: "9.1".to_owned(),
        }
    }

    #[test]
    fn header_line_summarizes_stream_and_sampling() {
        assert_eq!(
            report().header_line(),
            "  video   hevc 10-bit tv smpte2084  12 frames analyzed (14 sampled of 32 planned), stopped: stable\n"
        );
    }

    #[test]
    fn json_report_names_the_stop_reason_in_snake_case() {
        let json = serde_json::to_value(report()).unwrap();
        assert_eq!(json["stop_reason"], "stable");
        assert_eq!(json["info"]["bit_depth"], 10);
        assert_eq!(json["film_grain"], "absent");
        assert_eq!(json["info"]["color_range"], "limited");
    }

    #[test]
    fn failure_kind_stays_out_of_the_serialized_report() {
        let failed = FileReport::failed("a.png".to_owned(), FailureKind::Other, "boom".to_owned());
        let json = serde_json::to_value(&failed).unwrap();
        let mut keys: Vec<_> = json.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(keys, ["analysis", "error", "meta", "path", "stats"]);
        assert!(failed.verdict().is_none());
    }

    #[test]
    fn crop_summary_names_the_bars_and_the_full_frame_source_when_known() {
        use trures_core::Rect;
        let letterbox = Letterbox::of(
            1920,
            1080,
            Rect {
                x: 0,
                y: 140,
                width: 1920,
                height: 800,
            },
        )
        .unwrap();
        let mut report = LetterboxReport {
            letterbox,
            full_frame_source: Some((1280, 853)),
        };
        assert_eq!(
            report.summary(),
            "letterbox 1920x800 at (0,140); full-frame source 1280x853"
        );
        report.full_frame_source = None;
        assert_eq!(report.summary(), "letterbox 1920x800 at (0,140)");
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["content"]["y"], 140);
        assert!(json.get("full_frame_source").is_none());
    }
}
