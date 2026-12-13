//! `trures bench`: scores the detector against a dataset produced by `trures-gen`.

mod render;
mod scoring;
mod summary;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, ValueEnum};
use serde::Serialize;
use trures_dataset::{ManifestEntry, read_manifest};
use trures_engine::StillChecks;

use crate::budget::{PIXEL_BUDGET, map_budgeted, pixel_cost};
use crate::detector::DetectorArgs;
use scoring::{FileResult, analyze_entry};
use summary::{Summary, summarize};

/// Which sources to score, by the parity of the number ending their name. Detector settings can
/// be tuned on one half and checked on the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SourceParity {
    All,
    Even,
    Odd,
}

impl SourceParity {
    fn includes(self, source: &str) -> bool {
        match (self, trailing_number(source)) {
            (Self::All, _) => true,
            (Self::Even, Some(number)) => number % 2 == 0,
            (Self::Odd, Some(number)) => number % 2 == 1,
            (_, None) => false,
        }
    }
}

/// The number a source name ends with (`img_0801` gives 801).
fn trailing_number(name: &str) -> Option<u64> {
    let digits = name.len() - name.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    name[name.len() - digits..].parse().ok()
}

#[derive(Args)]
pub struct BenchArgs {
    /// Dataset directory containing `manifest.json`.
    dir: PathBuf,
    /// Score only sources whose number is even or odd.
    #[arg(long, value_enum, default_value_t = SourceParity::All)]
    source_parity: SourceParity,
    /// Print per-file results and the summary as JSON.
    #[arg(long)]
    json: bool,
    /// Skip the JPEG quantization-consistency refinement of the detector's choice.
    #[arg(long)]
    no_quant_consistency: bool,
    /// Score the detector's decision alone, without the descale confirmation that can still
    /// reject a peak on pixel-sharp content.
    #[arg(long)]
    detector_only: bool,
    #[command(flatten)]
    detector: DetectorArgs,
}

#[derive(Serialize)]
struct BenchReport<'a> {
    results: &'a [FileResult],
    summary: &'a Summary,
}

/// Succeeds only when every sample loaded.
pub fn run(args: &BenchArgs) -> anyhow::Result<ExitCode> {
    let entries: Vec<ManifestEntry> = read_manifest(&args.dir)?
        .into_iter()
        .filter(|entry| args.source_parity.includes(&entry.source))
        .collect();
    let params = args.detector.detector_params();
    let checks = StillChecks {
        quant_consistency: !args.no_quant_consistency,
        confirm_sources: !args.detector_only,
    };

    let started = Instant::now();
    let results = map_budgeted(
        &entries,
        PIXEL_BUDGET,
        |entry| pixel_cost(&args.dir.join(&entry.file)),
        |entry| analyze_entry(&args.dir, entry.clone(), &params, checks),
    );
    eprintln!(
        "analyzed {} files in {:.2?}",
        results.len(),
        started.elapsed()
    );

    let summary = summarize(&results);
    if args.json {
        let report = BenchReport {
            results: &results,
            summary: &summary,
        };
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", render::render_summary(&results, &summary));
    }
    Ok(if summary.errors == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailing_number_reads_the_end_of_a_source_name() {
        assert_eq!(trailing_number("img_0801"), Some(801));
        assert_eq!(trailing_number("synth12"), Some(12));
        assert_eq!(trailing_number("plain"), None);
    }

    #[test]
    fn parity_filter_splits_sources_into_halves() {
        assert!(SourceParity::All.includes("plain"));
        assert!(SourceParity::Even.includes("img_0802"));
        assert!(!SourceParity::Even.includes("img_0801"));
        assert!(SourceParity::Odd.includes("synth03"));
        assert!(!SourceParity::Odd.includes("plain"));
    }
}
