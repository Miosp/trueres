//! `trures ffmpeg`: show which ffmpeg is in use and download a verified build on request.

use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, bail};
use clap::{Args, Subcommand};
use trures_media::ffmpeg::FfmpegError;
use trures_media::ffmpeg::download::{self, Controls, InstallOutcome, Progress};
use trures_media::ffmpeg::locate::{self, SearchPlan, Tools};
use trures_media::ffmpeg::manifest::{Entry, Manifest, Platform};
use trures_media::ffmpeg::resolve::{self, Provenance, Resolved};
use trures_media::ffmpeg::store;

const BYTES_PER_MEBIBYTE: f64 = 1024.0 * 1024.0;
const AFFIRMATIVE_ANSWERS: [&str; 2] = ["y", "yes"];
const MAX_PERCENT: u64 = 100;
/// Without a terminal each progress line stays in the log, so they are kept sparse.
const PLAIN_PROGRESS_STEP_PERCENT: u64 = 10;

#[derive(Args)]
pub struct FfmpegArgs {
    #[command(subcommand)]
    command: FfmpegCommand,
}

#[derive(Subcommand)]
enum FfmpegCommand {
    /// Show the ffmpeg that would be used, its version and where it was found.
    Status(StatusArgs),
    /// Download a verified static ffmpeg build into the per-user data directory.
    Download(DownloadArgs),
}

#[derive(Args)]
struct StatusArgs {
    /// ffmpeg executable or directory to check instead of searching
    #[arg(long, value_name = "PATH")]
    ffmpeg: Option<PathBuf>,
}

#[derive(Args)]
struct DownloadArgs {
    /// Consent to the download without being asked (required when not run from a terminal)
    #[arg(short, long)]
    yes: bool,
}

pub fn run(args: &FfmpegArgs) -> anyhow::Result<ExitCode> {
    match &args.command {
        FfmpegCommand::Status(status) => Ok(status_report(status)),
        FfmpegCommand::Download(download) => {
            download_and_report(download).map(|()| ExitCode::SUCCESS)
        }
    }
}

/// Prints the status; the exit code says whether a usable ffmpeg was found.
fn status_report(args: &StatusArgs) -> ExitCode {
    let plan = locate::system_plan(args.ffmpeg.clone());
    let result = locate::locate_on_system(&plan);
    print!("{}", format_status(&plan, &result));
    if result.is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn format_status(plan: &SearchPlan, result: &Result<Tools, FfmpegError>) -> String {
    match result {
        Ok(tools) => format!(
            "ffmpeg:  {}\nffprobe: {}\nversion: {}\nsource:  {}\n",
            tools.ffmpeg.display(),
            tools.ffprobe.display(),
            tools.version,
            plan.source_of(&tools.ffmpeg),
        ),
        Err(error) => {
            let searched = plan
                .searched_locations()
                .iter()
                .map(|location| format!("  {}\n", location.display()))
                .collect::<String>();
            let reason = match error {
                FfmpegError::NotFound { .. } => "ffmpeg not found".to_owned(),
                other => format!("no usable ffmpeg: {other}"),
            };
            format!("{reason}\nsearched:\n{searched}{}\n", remedy(plan))
        }
    }
}

fn remedy(plan: &SearchPlan) -> &'static str {
    if plan.explicit.is_some() {
        "the explicitly given ffmpeg path is unusable; correct it, or remove it to search the usual locations"
    } else {
        "run `trures ffmpeg download` to install one"
    }
}

fn download_and_report(args: &DownloadArgs) -> anyhow::Result<()> {
    let platform = Platform::current().context("this platform has no pinned ffmpeg build")?;
    let entry = Manifest::built_in()
        .entry_for(platform)
        .context("no ffmpeg build is listed for this platform")?;
    let root = store::default_root().context("no per-user data directory is available")?;
    if report_if_installed(entry, &root) {
        return Ok(());
    }
    ensure_consent_is_obtainable(args.yes)?;
    let resolved = resolve::resolve(entry)?;
    if report_if_installed(&resolved.entry, &root) {
        return Ok(());
    }
    eprint!("{}", format_offer(&resolved, &root));
    confirm_download(args.yes)?;

    let interactive = std::io::stderr().is_terminal();
    let mut last_percent = None;
    let mut on_progress = |progress: Progress| {
        let percent = percent_done(progress);
        if progress_line_due(interactive, last_percent, percent) {
            last_percent = Some(percent);
            let line = format_progress(progress);
            if interactive {
                eprint!("\r{line}");
            } else {
                eprintln!("{line}");
            }
        }
    };
    let result = download::install(
        &resolved.entry,
        &root,
        &mut Controls {
            should_cancel: &|| false,
            on_progress: &mut on_progress,
        },
    );
    if interactive {
        eprintln!();
    }
    let installation = result?;
    let tools = installation.tools;
    let location = tools.ffmpeg.display();
    match installation.outcome {
        InstallOutcome::Downloaded => println!("installed ffmpeg {} at {location}", tools.version),
        InstallOutcome::AlreadyInstalled => {
            println!(
                "ffmpeg {} is already installed at {location}",
                tools.version
            );
        }
    }
    Ok(())
}

/// Prints where a working install of `entry` lives; returns whether there is one.
fn report_if_installed(entry: &Entry, root: &Path) -> bool {
    let Some(tools) = download::installed(entry, root) else {
        return false;
    };
    println!(
        "ffmpeg {} is already installed at {}",
        tools.version,
        tools.ffmpeg.display()
    );
    true
}

fn format_offer(resolved: &Resolved, root: &Path) -> String {
    let entry = &resolved.entry;
    let sources = entry
        .archives
        .iter()
        .map(|archive| format!("  {}\n", archive.url))
        .collect::<String>();
    format!(
        "source:\n{sources}verified: {}\nversion: {}\nlicense: {}\nsize:    {}\ninstall: {}\n",
        describe_provenance(&resolved.provenance),
        entry.version,
        entry.license,
        format_mebibytes(entry.total_size()),
        root.join(&entry.version).display(),
    )
}

fn describe_provenance(provenance: &Provenance) -> String {
    match provenance {
        Provenance::Pinned => "against the SHA-256 pinned in this trures release".to_owned(),
        Provenance::PublisherChecksum { checksums_url } => format!(
            "the pinned build is no longer available; using the publisher's latest build, \
             checked against the SHA-256 listed at {checksums_url}"
        ),
    }
}

/// Fails before any network request when there is no way to ask the user.
fn ensure_consent_is_obtainable(already_consented: bool) -> anyhow::Result<()> {
    if consent_is_impossible(already_consented, std::io::stdin().is_terminal()) {
        bail!("refusing to download without consent; pass --yes to agree");
    }
    Ok(())
}

fn consent_is_impossible(already_consented: bool, stdin_is_terminal: bool) -> bool {
    !already_consented && !stdin_is_terminal
}

fn confirm_download(already_consented: bool) -> anyhow::Result<()> {
    if already_consented {
        return Ok(());
    }
    eprint!("download and install? [y/N] ");
    std::io::stderr().flush()?;
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    if is_affirmative(&answer) {
        Ok(())
    } else {
        bail!("download declined")
    }
}

fn is_affirmative(answer: &str) -> bool {
    let answer = answer.trim().to_ascii_lowercase();
    AFFIRMATIVE_ANSWERS.contains(&answer.as_str())
}

fn percent_done(progress: Progress) -> u64 {
    (progress.bytes_done * 100 / progress.bytes_total.max(1)).min(MAX_PERCENT)
}

fn progress_line_due(interactive: bool, last_percent: Option<u64>, percent: u64) -> bool {
    let step = if interactive {
        1
    } else {
        PLAIN_PROGRESS_STEP_PERCENT
    };
    last_percent.is_none_or(|last| percent / step != last / step)
}

fn format_progress(progress: Progress) -> String {
    format!(
        "downloading: {:>3}%  {} / {}",
        percent_done(progress),
        format_mebibytes(progress.bytes_done),
        format_mebibytes(progress.bytes_total),
    )
}

fn format_mebibytes(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / BYTES_PER_MEBIBYTE)
}

#[cfg(test)]
mod tests {
    use trures_media::ffmpeg::locate::{Environment, FfmpegVersion, HostOs};

    use super::*;

    fn plan_with_download() -> SearchPlan {
        let environment = Environment {
            path: Some("/usr/bin".into()),
            downloaded_directories: vec![PathBuf::from("/data/ffmpeg/n9.1")],
            ..Environment::default()
        };
        SearchPlan::new(HostOs::Linux, &environment, None)
    }

    #[test]
    fn status_names_the_source_of_a_downloaded_copy() {
        let tools = Tools {
            ffmpeg: "/data/ffmpeg/n9.1/ffmpeg".into(),
            ffprobe: "/data/ffmpeg/n9.1/ffprobe".into(),
            version: FfmpegVersion::Release { major: 9, minor: 1 },
        };
        let text = format_status(&plan_with_download(), &Ok(tools));
        assert!(text.contains("version: 9.1"), "{text}");
        assert!(text.contains("source:  downloaded"), "{text}");
    }

    #[test]
    fn missing_ffmpeg_lists_every_searched_location_and_the_remedy() {
        let error = FfmpegError::NotFound { searched: vec![] };
        let text = format_status(&plan_with_download(), &Err(error));
        assert!(text.contains("  /usr/bin\n"), "{text}");
        assert!(text.contains("  /data/ffmpeg/n9.1\n"), "{text}");
        assert!(text.contains("trures ffmpeg download"), "{text}");
    }

    #[test]
    fn an_unusable_explicit_path_is_not_answered_with_a_download_hint() {
        let environment = Environment::default();
        let plan = SearchPlan::new(HostOs::Linux, &environment, Some("/wrong/ffmpeg".into()));
        let error = FfmpegError::NotFound { searched: vec![] };
        let text = format_status(&plan, &Err(error));
        assert!(text.contains("  /wrong/ffmpeg\n"), "{text}");
        assert!(
            text.contains("explicitly given ffmpeg path is unusable"),
            "{text}"
        );
        assert!(!text.contains("trures ffmpeg download"), "{text}");
    }

    fn resolved(provenance: Provenance) -> Resolved {
        let manifest = Manifest::built_in();
        let entry = manifest.entries[0].clone();
        Resolved { entry, provenance }
    }

    #[test]
    fn offer_states_that_the_pinned_checksum_vouches_for_the_download() {
        let text = format_offer(&resolved(Provenance::Pinned), Path::new("/data/ffmpeg"));
        assert!(
            text.contains("verified: against the SHA-256 pinned"),
            "{text}"
        );
    }

    #[test]
    fn offer_names_the_publisher_checksum_list_when_the_pinned_build_is_gone() {
        let provenance = Provenance::PublisherChecksum {
            checksums_url: "https://example.test/checksums.sha256".to_owned(),
        };
        let text = format_offer(&resolved(provenance), Path::new("/data/ffmpeg"));
        assert!(text.contains("no longer available"), "{text}");
        assert!(
            text.contains("https://example.test/checksums.sha256"),
            "{text}"
        );
    }

    #[test]
    fn plain_output_reports_progress_every_ten_percent_and_terminals_every_percent() {
        assert!(progress_line_due(true, None, 0));
        assert!(progress_line_due(true, Some(4), 5));
        assert!(!progress_line_due(true, Some(5), 5));
        assert!(progress_line_due(false, None, 0));
        assert!(!progress_line_due(false, Some(0), 9));
        assert!(progress_line_due(false, Some(9), 10));
    }

    #[test]
    fn consent_is_only_impossible_without_yes_and_without_a_terminal() {
        assert!(consent_is_impossible(false, false));
        assert!(!consent_is_impossible(true, false));
        assert!(!consent_is_impossible(false, true));
    }

    #[test]
    fn only_yes_answers_count_as_consent() {
        for yes in ["y", "Y\n", " yes ", "YES"] {
            assert!(is_affirmative(yes), "{yes:?}");
        }
        for no in ["", "n", "\n", "yep", "no"] {
            assert!(!is_affirmative(no), "{no:?}");
        }
    }

    #[test]
    fn progress_line_shows_percentage_and_sizes() {
        let progress = Progress {
            bytes_done: 1024 * 1024,
            bytes_total: 4 * 1024 * 1024,
        };
        assert_eq!(
            format_progress(progress),
            "downloading:  25%  1.0 MiB / 4.0 MiB"
        );
        assert_eq!(
            percent_done(Progress {
                bytes_done: 0,
                bytes_total: 0
            }),
            0
        );
        assert_eq!(
            percent_done(Progress {
                bytes_done: 5,
                bytes_total: 4
            }),
            100
        );
    }
}
