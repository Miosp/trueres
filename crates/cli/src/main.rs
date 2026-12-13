//! `trures` command-line interface.

mod analyze;
mod bench;
mod budget;
mod detector;
mod ffmpeg_cmd;
mod video;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Detect the original resolution of one or more images.
    Analyze(analyze::AnalyzeArgs),
    /// Score the detector against a dataset made by `trures-gen`.
    Bench(bench::BenchArgs),
    /// Inspect or download the external ffmpeg used for video.
    Ffmpeg(ffmpeg_cmd::FfmpegArgs),
}

fn main() -> ExitCode {
    let outcome = match Cli::parse().command {
        Command::Analyze(args) => analyze::run(&args),
        Command::Bench(args) => bench::run(&args),
        Command::Ffmpeg(args) => ffmpeg_cmd::run(&args),
    };
    outcome.unwrap_or_else(|error| {
        eprintln!("error: {error:#}");
        ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_are_only_accepted_together_with_json() {
        assert!(Cli::try_parse_from(["trures", "analyze", "a.png", "--checks"]).is_err());
        assert!(Cli::try_parse_from(["trures", "analyze", "a.png", "--json", "--checks"]).is_ok());
    }
}
