//! The short texts the top bar shows about a finished report. Pure, so they are unit-tested.

use trures_core::{Analysis, Axis, AxisResult, Basis};
use trures_engine::{FileReport, Verdict};
use trures_media::ffmpeg::analyze::FilmGrain;

const BYTES_PER_KIB: f64 = 1024.0;
const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
const PQ_TRANSFER: &str = "smpte2084";
const HLG_TRANSFER: &str = "arib-std-b67";
const SQUARE_PIXELS: [&str; 2] = ["1:1", "0:1"];
/// Marks a source size one axis of which was taken from the aspect ratio, not measured.
const INFERRED_BADGE: &str = "*";
const PER_AXIS_BADGE: &str = "per axis";
const SUMMARY_SEPARATOR: &str = " \u{b7} ";
const SCALE_DECIMALS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tone {
    Native,
    Upscaled,
    Uncertain,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Chip {
    pub(crate) label: String,
    /// Why, in the engine's own words.
    pub(crate) tooltip: String,
    pub(crate) tone: Tone,
    /// A small remark beside the label: an inferred axis, or per-axis scaling.
    pub(crate) badge: Option<&'static str>,
}

impl Chip {
    fn add_note(&mut self, note: &str) {
        self.tooltip.push('\n');
        self.tooltip.push_str(note);
    }
}

/// An upscale factor as short text: `x1.5`, `x2`, `x1.33`.
pub(crate) fn scale_label(scale: f64) -> String {
    let text = format!("{scale:.SCALE_DECIMALS$}");
    format!("x{}", text.trim_end_matches('0').trim_end_matches('.'))
}

/// What each axis found on its own, e.g. `width 960 \u{b7} height native`.
pub(crate) fn per_axis_summary(analysis: &Analysis) -> String {
    let found = |name: &str, axis: &AxisResult| {
        let size = axis
            .best
            .as_ref()
            .map_or_else(|| "native".to_owned(), |best| best.size.to_string());
        format!("{name} {size}")
    };
    [
        found("width", &analysis.width),
        found("height", &analysis.height),
    ]
    .join(SUMMARY_SEPARATOR)
}

/// `native`, `~1280x720 x1.5` or `?`, with the reason as the tooltip. A size found per axis
/// carries a badge and both factors in the tooltip; one axis taken from the aspect ratio, a
/// marker.
pub(crate) fn result_chip(report: &FileReport) -> Chip {
    let Some(verdict) = report.verdict() else {
        return Chip {
            label: "?".to_owned(),
            tooltip: report.error.clone().unwrap_or_default(),
            tone: Tone::Unknown,
            badge: None,
        };
    };
    let size = match verdict {
        Verdict::Upscaled { width, height } | Verdict::LikelyUpscaled { width, height } => {
            Some((width, height))
        }
        _ => None,
    };
    let tone = match verdict {
        Verdict::Upscaled { .. } => Tone::Upscaled,
        Verdict::LikelyUpscaled { .. } => Tone::Uncertain,
        Verdict::NoUpscaling => Tone::Native,
        _ => Tone::Unknown,
    };
    let mut chip = Chip {
        label: match size {
            Some((width, height)) => format!("~{width}x{height}"),
            None if tone == Tone::Native => "native".to_owned(),
            None => "?".to_owned(),
        },
        tooltip: verdict.to_string(),
        tone,
        badge: None,
    };
    if let Some(size) = size {
        describe_basis(&mut chip, report, size);
    }
    chip
}

/// Adds what the aspect-ratio-first reading says about how `size` was found.
fn describe_basis(chip: &mut Chip, report: &FileReport, size: (usize, usize)) {
    let proportional = report.proportional.as_ref();
    match (report.verdict_basis, proportional.and_then(|p| p.source)) {
        (Some(Basis::Proportional), Some(source)) => {
            chip.label = format!("{} {}", chip.label, scale_label(source.scale));
            if let Some(axis) = source.inferred {
                let (follows, measured) = match axis {
                    Axis::Horizontal => ("width", "height"),
                    Axis::Vertical => ("height", "width"),
                };
                chip.badge = Some(INFERRED_BADGE);
                chip.add_note(&format!(
                    "The {follows} follows the aspect ratio; the {measured} was measured."
                ));
            }
        }
        (Some(Basis::PerAxis), _) => {
            chip.badge = Some(PER_AXIS_BADGE);
            if let Some(analysis) = &report.analysis {
                chip.add_note(&format!(
                    "Scaled differently per axis: horizontal {}, vertical {}.",
                    scale_label(analysis.width.length as f64 / size.0 as f64),
                    scale_label(analysis.height.length as f64 / size.1 as f64),
                ));
            }
        }
        _ => {}
    }
    if let Some(stretch) = proportional
        .filter(|_| report.verdict_basis == Some(Basis::Proportional))
        .map(|p| p.stretch)
        .filter(|&stretch| stretch != 1.0)
    {
        chip.add_note(&format!(
            "Stored with non-square pixels: the horizontal upscale is {} the vertical one.",
            scale_label(stretch)
        ));
    }
}

/// `content 1920x800` when black bars were cropped before analysis.
pub(crate) fn letterbox_label(report: &FileReport) -> Option<String> {
    let content = &report.letterbox.as_ref()?.letterbox.content;
    Some(format!("content {}x{}", content.width, content.height))
}

/// Pixel size of the file's picture, bars included.
pub(crate) fn dimensions(report: &FileReport) -> Option<(usize, usize)> {
    if let Some(video) = &report.video {
        return Some((video.info.width, video.info.height));
    }
    match &report.letterbox {
        Some(bars) => Some((bars.letterbox.frame_width, bars.letterbox.frame_height)),
        None => report.meta.as_ref().map(|meta| (meta.width, meta.height)),
    }
}

/// Container format of an image or codec of a video, uppercased for stills.
pub(crate) fn format_label(report: &FileReport) -> Option<String> {
    match (&report.video, &report.meta) {
        (Some(video), _) => Some(video.info.codec.clone()),
        (None, Some(meta)) => Some(meta.format.to_uppercase()),
        _ => None,
    }
}

pub(crate) fn byte_size_label(bytes: u64) -> String {
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= BYTES_PER_KIB && unit < UNITS.len() - 1 {
        value /= BYTES_PER_KIB;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// Remarks about how the media was read: decoder notes, HDR, rotation, sampling.
pub(crate) fn media_notes(report: &FileReport) -> Vec<String> {
    let mut notes: Vec<String> = report
        .meta
        .iter()
        .flat_map(|meta| meta.notes.iter().cloned())
        .collect();
    let Some(video) = &report.video else {
        return notes;
    };
    let info = &video.info;
    match info.color_transfer.as_deref() {
        Some(PQ_TRANSFER) => notes.push("HDR (PQ)".to_owned()),
        Some(HLG_TRANSFER) => notes.push("HDR (HLG)".to_owned()),
        _ => {}
    }
    if info.dolby_vision {
        notes.push("Dolby Vision".to_owned());
    }
    if let Some(degrees) = info.rotation_degrees.filter(|&degrees| degrees != 0) {
        notes.push(format!("rotated {degrees} degrees, analyzed as stored"));
    }
    if info.is_interlaced() {
        notes.push("interlaced, one field analyzed".to_owned());
    }
    if let Some(ratio) = info
        .sample_aspect_ratio
        .as_deref()
        .filter(|ratio| !SQUARE_PIXELS.contains(ratio))
    {
        notes.push(format!("pixel aspect {ratio}"));
    }
    if video.film_grain == FilmGrain::Present {
        notes.push("film grain not applied".to_owned());
    }
    notes.push(format!(
        "{} of {} planned frames analyzed ({})",
        video.frames_analyzed, video.frames_planned, video.stop_reason
    ));
    notes
}

#[cfg(test)]
mod tests {
    use trures_core::{AxisResult, Candidate, Decision, ProportionalSource};
    use trures_engine::{FailureKind, ProportionalReport};
    use trures_media::{FrameMeta, LumaSource};

    use super::*;

    fn axis(length: usize, best: Option<usize>) -> AxisResult {
        AxisResult {
            axis: Axis::Horizontal,
            length,
            best: best.map(|size| Candidate {
                size,
                score: 50.0,
                block_aligned: false,
            }),
            decision: best.map(|_| Decision::Mirror),
            candidates: Vec::new(),
            block_comb: false,
            evaluable: true,
            effective_detail: length,
            edge_sharpness: 0.0,
            flat_share: 0.0,
            detail_sufficient: true,
            first_index: 0,
            scores: Vec::new(),
            power_profile_log10: Vec::new(),
        }
    }

    fn report(width_best: Option<usize>, height_best: Option<usize>) -> FileReport {
        let mut report = FileReport::failed("a.png".to_owned(), FailureKind::Other, String::new());
        report.error = None;
        report.analysis = Some(trures_core::Analysis {
            width: axis(1920, width_best),
            height: axis(1080, height_best),
            frames: 1,
        });
        report.meta = Some(FrameMeta {
            width: 1920,
            height: 1080,
            format: "png".to_owned(),
            bit_depth: 8,
            luma_source: LumaSource::Bt601FromRgb,
            block_codec: false,
            notes: vec!["alpha channel ignored".to_owned()],
        });
        report
    }

    #[test]
    fn the_chip_names_the_source_size_native_or_unknown() {
        let upscaled = result_chip(&report(Some(1280), Some(720)));
        assert_eq!(
            (upscaled.label.as_str(), upscaled.tone),
            ("~1280x720", Tone::Upscaled)
        );
        assert!(upscaled.tooltip.contains("upscaled"));
        let native = result_chip(&report(None, None));
        assert_eq!(
            (native.label.as_str(), native.tone),
            ("native", Tone::Native)
        );
        let failed = FileReport::failed("a".to_owned(), FailureKind::Other, "boom".to_owned());
        let unknown = result_chip(&failed);
        assert_eq!(
            (unknown.label.as_str(), unknown.tooltip.as_str()),
            ("?", "boom")
        );
    }

    #[test]
    fn size_and_format_come_from_the_picture() {
        let report = report(None, None);
        assert_eq!(dimensions(&report), Some((1920, 1080)));
        assert_eq!(format_label(&report).as_deref(), Some("PNG"));
        assert_eq!(letterbox_label(&report), None);
        assert_eq!(media_notes(&report), ["alpha channel ignored"]);
    }

    #[test]
    fn file_sizes_use_binary_units_with_one_decimal() {
        assert_eq!(byte_size_label(512), "512 B");
        assert_eq!(byte_size_label(1536), "1.5 KB");
        assert_eq!(byte_size_label(5 * 1024 * 1024), "5.0 MB");
    }

    fn proportional_report(
        source: Option<ProportionalSource>,
        basis: Basis,
        stretch: f64,
    ) -> FileReport {
        let mut file = report(None, None);
        file.verdict_basis = Some(basis);
        file.proportional = Some(ProportionalReport {
            source,
            stretch,
            candidates: Vec::new(),
            profile: Vec::new(),
            checks: Vec::new(),
            descale_curve: None,
        });
        file
    }

    fn source(inferred: Option<Axis>) -> ProportionalSource {
        ProportionalSource {
            scale: 1.5,
            width: 1280,
            height: 720,
            joint_score: None,
            inferred,
        }
    }

    #[test]
    fn a_proportional_chip_adds_the_scale_factor() {
        let chip = result_chip(&proportional_report(
            Some(source(None)),
            Basis::Proportional,
            1.0,
        ));
        assert_eq!(chip.label, "~1280x720 x1.5");
        assert_eq!(chip.badge, None);
        assert_eq!(
            chip.tooltip,
            Verdict::Upscaled {
                width: 1280,
                height: 720
            }
            .to_string()
        );
    }

    #[test]
    fn an_inferred_axis_is_marked_and_explained() {
        let chip = result_chip(&proportional_report(
            Some(source(Some(Axis::Vertical))),
            Basis::Proportional,
            1.0,
        ));
        assert_eq!(chip.badge, Some(INFERRED_BADGE));
        assert!(chip.tooltip.contains("The height follows the aspect ratio"));
        let horizontal = result_chip(&proportional_report(
            Some(source(Some(Axis::Horizontal))),
            Basis::Proportional,
            1.0,
        ));
        assert!(
            horizontal
                .tooltip
                .contains("The width follows the aspect ratio")
        );
    }

    #[test]
    fn a_per_axis_chip_has_a_badge_and_both_factors() {
        let mut file = proportional_report(None, Basis::PerAxis, 1.0);
        file.analysis = report(Some(960), Some(1080)).analysis;
        let chip = result_chip(&file);
        assert_eq!(chip.label, "~960x1080");
        assert_eq!(chip.badge, Some(PER_AXIS_BADGE));
        assert!(chip.tooltip.contains("horizontal x2, vertical x1"));
    }

    #[test]
    fn anamorphic_stretch_is_in_the_tooltip() {
        let chip = result_chip(&proportional_report(
            Some(source(None)),
            Basis::Proportional,
            0.75,
        ));
        assert!(chip.tooltip.contains("non-square pixels"));
        assert!(chip.tooltip.contains("x0.75"));
    }

    #[test]
    fn scale_labels_drop_trailing_zeros() {
        assert_eq!(scale_label(1.5), "x1.5");
        assert_eq!(scale_label(2.0), "x2");
        assert_eq!(scale_label(4.0 / 3.0), "x1.33");
    }

    #[test]
    fn the_per_axis_summary_names_what_each_axis_found() {
        let analysis = report(Some(960), None).analysis.unwrap();
        assert_eq!(
            per_axis_summary(&analysis),
            "width 960 \u{b7} height native"
        );
    }
}
