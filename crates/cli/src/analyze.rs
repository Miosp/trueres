//! `trures analyze`: per-file resolution detection with human or JSON output.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Context as _;
use clap::Args;
use trures_core::{Axis, AxisResult, Basis};
use trures_engine::{
    AlignmentMarks, CancelToken, Engine, EngineConfig, FileReport, ProportionalReport,
    format_candidate, is_detail_insufficient,
};

use crate::budget::{PIXEL_BUDGET, map_budgeted, pixel_cost};
use crate::detector::DetectorArgs;
use crate::video::VideoArgs;

const INSUFFICIENT_DETAIL_MARKER: &str = " (insufficient)";
/// Joint-scan maxima listed on the `aspect` line.
const SHOWN_PROPORTIONAL_CANDIDATES: usize = 3;
const BEST_COLUMN_WIDTH: usize = 19;

#[derive(Args)]
pub struct AnalyzeArgs {
    /// Image files to analyze.
    #[arg(required = true)]
    paths: Vec<PathBuf>,
    /// Print machine-readable JSON instead of text.
    #[arg(long)]
    json: bool,
    /// Run every check on every candidate size (second mirror statistic, descale fit, JPEG
    /// quantization) and include them as `checks` in the JSON (needs `--json`). Several times
    /// slower.
    #[arg(long, requires = "json")]
    checks: bool,
    #[command(flatten)]
    detector: DetectorArgs,
    #[command(flatten)]
    video: VideoArgs,
}

pub fn run(args: &AnalyzeArgs) -> anyhow::Result<ExitCode> {
    let engine = Engine::new(EngineConfig {
        checks: args.checks,
        ..args.video.engine_config(args.detector.detector_params())
    });
    // The command line has no interactive cancel, so the token never fires.
    let never_cancelled = CancelToken::new();
    let reports = map_budgeted(
        &args.paths,
        PIXEL_BUDGET,
        |path| pixel_cost(path),
        |path| engine.analyze_path(path, &never_cancelled, |_| {}),
    );

    if args.json {
        let json = serde_json::to_string_pretty(&reports).context("failed to serialize report")?;
        println!("{json}");
    } else {
        for report in &reports {
            print!("{}", format_report(report));
        }
    }

    Ok(if reports.iter().any(|report| report.error.is_some()) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

fn format_report(report: &FileReport) -> String {
    let (Some(meta), Some(stats), Some(analysis)) = (&report.meta, &report.stats, &report.analysis)
    else {
        let reason = report.error.as_deref().unwrap_or("unknown error");
        return format!("{}  error: {reason}\n", report.path);
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}  {}x{}  {}  {}-bit  ({})",
        report.path, meta.width, meta.height, meta.format, meta.bit_depth, meta.luma_source,
    );
    if let Some(video) = &report.video {
        out.push_str(&video.header_line());
    }
    for note in &meta.notes {
        let _ = writeln!(out, "  note    {note}");
    }
    if let Some(bars) = &report.letterbox {
        let _ = writeln!(out, "  crop    {}", bars.summary());
    }
    if let Some(verdict) = report.verdict() {
        let _ = writeln!(out, "  verdict {verdict}{}", verdict_basis(report));
    }
    if let Some(proportional) = &report.proportional {
        let _ = writeln!(out, "  aspect  {}", format_proportional(proportional));
    }
    let _ = writeln!(
        out,
        "  luma    min {:.3}  max {:.3}  mean {:.3}  std {:.3}",
        stats.min, stats.max, stats.mean, stats.std_dev
    );
    let _ = writeln!(out, "  width   {}", format_axis(&analysis.width));
    let _ = writeln!(out, "  height  {}", format_axis(&analysis.height));
    if let Some(evidence) = &report.evidence {
        let _ = writeln!(out, "  evidence {}", evidence.summary());
    }
    out
}

/// How the verdict's size was read, e.g. ` (x1.50)` or
/// ` (per axis: width x1.50, height x1.00)`; empty when nothing was found upscaled.
fn verdict_basis(report: &FileReport) -> String {
    let (Some(basis), Some(analysis)) = (report.verdict_basis, &report.analysis) else {
        return String::new();
    };
    let source = report.proportional.as_ref().and_then(|p| p.source);
    match (basis, source) {
        (Basis::Proportional, Some(source)) => {
            let inferred = match source.inferred {
                Some(Axis::Horizontal) => ", width from the aspect ratio",
                Some(Axis::Vertical) => ", height from the aspect ratio",
                None => "",
            };
            format!(" (x{:.2}{inferred})", source.scale)
        }
        _ => {
            let factor = |axis: &AxisResult| {
                let size = axis.best.as_ref().map_or(axis.length, |best| best.size);
                axis.length as f64 / size as f64
            };
            format!(
                " (per axis: width x{:.2}, height x{:.2})",
                factor(&analysis.width),
                factor(&analysis.height)
            )
        }
    }
}

/// The joint scan's strongest maxima, e.g. `x1.50 853x480 (98.5), x5.20 247x139 (3.7)`.
fn format_proportional(report: &ProportionalReport) -> String {
    let candidates: Vec<String> = report
        .candidates
        .iter()
        .take(SHOWN_PROPORTIONAL_CANDIDATES)
        .map(|c| {
            format!(
                "x{:.2} {}x{} ({:.1})",
                c.scale, c.width, c.height, c.joint_score
            )
        })
        .collect();
    let candidates = if candidates.is_empty() {
        "none".to_owned()
    } else {
        candidates.join(", ")
    };
    let stretch = if report.stretch == 1.0 {
        String::new()
    } else {
        format!(
            "  (display aspect: horizontal factor x{:.3} of the vertical)",
            report.stretch
        )
    };
    format!("joint candidates {candidates}{stretch}")
}

fn format_axis(axis: &AxisResult) -> String {
    let best = axis.best.as_ref().map_or_else(
        || "best none".to_owned(),
        |c| format!("best {}", format_candidate(c, AlignmentMarks::Hide)),
    );
    let candidates = if axis.candidates.is_empty() {
        "none".to_owned()
    } else {
        axis.candidates
            .iter()
            .map(|c| format_candidate(c, AlignmentMarks::Show))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let decision = axis
        .decision
        .map_or_else(String::new, |d| format!("  via {d}"));
    format!(
        "{best:<BEST_COLUMN_WIDTH$}candidates {candidates}  detail {}/{}{}{decision}",
        axis.effective_detail,
        axis.length,
        if is_detail_insufficient(axis) {
            INSUFFICIENT_DETAIL_MARKER
        } else {
            ""
        }
    )
}

#[cfg(test)]
mod tests {
    use trures_core::{Analysis, Axis, Candidate, Decision, PlaneStats};
    use trures_engine::FailureKind;
    use trures_media::{FrameMeta, LumaSource};

    use super::*;

    fn candidate(size: usize, score: f32, block_aligned: bool) -> Candidate {
        Candidate {
            size,
            score,
            block_aligned,
        }
    }

    fn axis(
        axis: Axis,
        length: usize,
        candidates: Vec<Candidate>,
        best: Option<usize>,
    ) -> AxisResult {
        let best = best.map(|size| candidates.iter().find(|c| c.size == size).unwrap().clone());
        AxisResult {
            axis,
            length,
            candidates,
            decision: best.as_ref().map(|_| Decision::Mirror),
            best,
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

    fn report(width: AxisResult, height: AxisResult) -> FileReport {
        FileReport {
            path: "photo.jpg".to_owned(),
            meta: Some(FrameMeta {
                width: width.length,
                height: height.length,
                format: "jpeg".to_owned(),
                bit_depth: 8,
                luma_source: LumaSource::JpegY,
                block_codec: true,
                notes: Vec::new(),
            }),
            stats: Some(PlaneStats {
                min: 0.0,
                max: 1.0,
                mean: 0.452,
                std_dev: 0.211,
            }),
            analysis: Some(Analysis {
                width,
                height,
                frames: 1,
            }),
            proportional: None,
            verdict_basis: None,
            video: None,
            letterbox: None,
            evidence: None,
            checks: None,
            detector: None,
            companion: None,
            error: None,
            failure: None,
        }
    }

    #[test]
    fn formats_upscaled_report() {
        let width = axis(
            Axis::Horizontal,
            1920,
            vec![candidate(1280, 61.2, false), candidate(1440, 12.0, true)],
            Some(1280),
        );
        let height = axis(
            Axis::Vertical,
            1080,
            vec![candidate(720, 58.0, false)],
            Some(720),
        );
        let expected = "\
photo.jpg  1920x1080  jpeg  8-bit  (jpeg_y)
  verdict upscaled from 1280x720
  luma    min 0.000  max 1.000  mean 0.452  std 0.211
  width   best 1280 (61.2)   candidates 1280 (61.2), 1440* (12.0)  detail 1920/1920  via mirror
  height  best 720 (58.0)    candidates 720 (58.0)  detail 1080/1080  via mirror
";
        assert_eq!(format_report(&report(width, height)), expected);
    }

    #[test]
    fn axis_without_best_prints_none_and_the_verdict_uses_its_full_length() {
        let width = axis(
            Axis::Horizontal,
            1920,
            vec![candidate(960, 30.0, false)],
            Some(960),
        );
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        let text = format_report(&report(width, height));
        assert!(text.contains("verdict upscaled from 960x1080"));
        assert!(text.contains("height  best none"));
        assert!(text.contains("candidates none"));
    }

    #[test]
    fn formats_native_content_verdict() {
        let width = axis(Axis::Horizontal, 1920, Vec::new(), None);
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        let text = format_report(&report(width, height));
        assert!(text.contains("  verdict no upscaling detected\n"));
    }

    #[test]
    fn crop_line_appears_only_for_letterboxed_files() {
        use trures_core::{Letterbox, Rect};
        use trures_engine::LetterboxReport;

        let width = axis(Axis::Horizontal, 1920, Vec::new(), None);
        let height = axis(Axis::Vertical, 800, Vec::new(), None);
        let mut boxed = report(width, height);
        assert!(!format_report(&boxed).contains("crop"));
        let content = Rect {
            x: 0,
            y: 140,
            width: 1920,
            height: 800,
        };
        boxed.letterbox = Some(LetterboxReport {
            letterbox: Letterbox::of(1920, 1080, content).unwrap(),
            full_frame_source: Some((1280, 853)),
        });
        assert!(
            format_report(&boxed)
                .contains("  crop    letterbox 1920x800 at (0,140); full-frame source 1280x853\n")
        );
    }

    #[test]
    fn formats_load_error() {
        let failed = FileReport::failed(
            "bad.png".to_owned(),
            FailureKind::Other,
            "unsupported format: x".to_owned(),
        );
        assert_eq!(
            format_report(&failed),
            "bad.png  error: unsupported format: x\n"
        );
    }

    #[test]
    fn json_report_has_expected_keys() {
        let width = axis(Axis::Horizontal, 8, Vec::new(), None);
        let height = axis(Axis::Vertical, 8, Vec::new(), None);
        let value = serde_json::to_value(vec![report(width, height)]).unwrap();
        let entry = &value[0];
        for key in ["path", "meta", "stats", "analysis", "error"] {
            assert!(entry.get(key).is_some(), "missing {key}");
        }
        assert_eq!(entry["meta"]["luma_source"], "jpeg_y");
        assert!(entry["error"].is_null());
        assert!(
            entry["analysis"]["width"]
                .get("power_profile_log10")
                .is_none()
        );
    }

    #[test]
    fn insufficient_marker_only_on_measured_axes_without_a_best() {
        let weak = |evaluable, best| {
            let candidates = vec![candidate(960, 30.0, false)];
            AxisResult {
                evaluable,
                detail_sufficient: false,
                ..axis(Axis::Horizontal, 1920, candidates, best)
            }
        };
        assert!(format_axis(&weak(true, None)).ends_with("detail 1920/1920 (insufficient)"));
        assert!(format_axis(&weak(false, None)).ends_with("detail 1920/1920"));
        assert!(format_axis(&weak(true, Some(960))).ends_with("detail 1920/1920  via mirror"));
    }

    #[test]
    fn insufficient_detail_is_flagged_in_the_axis_line() {
        let soft = AxisResult {
            effective_detail: 700,
            edge_sharpness: 0.0,
            flat_share: 0.0,
            detail_sufficient: false,
            ..axis(Axis::Horizontal, 1920, Vec::new(), None)
        };
        let height = axis(Axis::Vertical, 1080, Vec::new(), None);
        let text = format_report(&report(soft, height));
        assert!(text.contains("detail 700/1920 (insufficient)\n"), "{text}");
    }
}
