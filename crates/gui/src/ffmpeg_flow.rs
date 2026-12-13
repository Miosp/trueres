//! The steps of getting ffmpeg, as data with pure transitions. Nothing downloads without a click.

use trures_engine::CancelToken;
use trures_engine::ffmpeg_setup::{DownloadOffer, InstallPlan, SetupError};
use trures_media::ffmpeg::download::Progress;
use trures_media::ffmpeg::resolve::Provenance;

const BYTES_PER_MEBIBYTE: f64 = 1024.0 * 1024.0;
const PERCENT: u64 = 100;

/// What the ffmpeg dialog shows.
pub(crate) enum FfmpegStep {
    /// Checking the network for the pinned build; nothing is downloaded yet.
    Checking,
    /// Waiting for the user to consent.
    Offer(DownloadOffer),
    Downloading {
        progress: Progress,
        cancel: CancelToken,
    },
    /// ffmpeg is on disk; confirming that it runs before waiting files resume.
    Verifying,
    Failed(String),
}

/// What the app should do after a step changed.
#[allow(
    clippy::large_enum_variant,
    reason = "a short-lived return value; only Windows paths push it past the lint's limit"
)]
pub(crate) enum FlowOutcome {
    Show(FfmpegStep),
    /// ffmpeg is available: reload the tools and resume waiting files.
    Installed,
    /// The user stopped the download; there is nothing to report.
    Dismissed,
}

pub(crate) fn on_planned(result: Result<InstallPlan, String>) -> FlowOutcome {
    match result {
        Ok(InstallPlan::AlreadyInstalled(_)) => FlowOutcome::Installed,
        Ok(InstallPlan::Download(offer)) => FlowOutcome::Show(FfmpegStep::Offer(offer)),
        Err(message) => FlowOutcome::Show(FfmpegStep::Failed(message)),
    }
}

pub(crate) fn on_installed(result: Result<(), SetupError>) -> FlowOutcome {
    match result {
        Ok(()) => FlowOutcome::Installed,
        Err(error) if error.is_cancelled() => FlowOutcome::Dismissed,
        Err(error) => FlowOutcome::Show(FfmpegStep::Failed(error.to_string())),
    }
}

/// Download progress as a percentage for the progress bar.
pub(crate) fn percent_done(progress: Progress) -> f32 {
    (progress.bytes_done * PERCENT / progress.bytes_total.max(1)).min(PERCENT) as f32
}

pub(crate) fn format_mebibytes(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / BYTES_PER_MEBIBYTE)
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

/// Label and value rows of the consent screen.
pub(crate) fn offer_rows(offer: &DownloadOffer) -> Vec<(&'static str, String)> {
    let entry = &offer.resolved.entry;
    vec![
        (
            "Source",
            entry
                .archives
                .iter()
                .map(|archive| archive.url.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        ("Version", entry.version.clone()),
        ("License", entry.license.clone()),
        ("Size", format_mebibytes(entry.total_size())),
        ("Verified", describe_provenance(&offer.resolved.provenance)),
        (
            "Install to",
            offer
                .install_root
                .join(&entry.version)
                .display()
                .to_string(),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use trures_media::ffmpeg::download::DownloadError;

    use super::*;

    #[test]
    fn percent_is_bounded_and_survives_unknown_totals() {
        let progress = |done, total| Progress {
            bytes_done: done,
            bytes_total: total,
        };
        assert_eq!(percent_done(progress(50, 200)), 25.0);
        assert_eq!(percent_done(progress(300, 200)), 100.0);
        assert_eq!(percent_done(progress(5, 0)), 100.0);
    }

    #[test]
    fn mebibytes_are_shown_with_one_decimal() {
        assert_eq!(format_mebibytes(1_572_864), "1.5 MiB");
    }

    #[test]
    fn a_failed_plan_shows_the_reason() {
        assert!(matches!(
            on_planned(Err("offline".to_owned())),
            FlowOutcome::Show(FfmpegStep::Failed(message)) if message == "offline"
        ));
    }

    #[test]
    fn a_finished_install_resumes_waiting_files_and_a_failed_one_explains() {
        assert!(matches!(on_installed(Ok(())), FlowOutcome::Installed));
        assert!(matches!(
            on_installed(Err(SetupError::NoDataDirectory)),
            FlowOutcome::Show(FfmpegStep::Failed(_))
        ));
    }

    #[test]
    fn a_cancelled_download_is_dismissed_without_an_error() {
        let cancelled = SetupError::Download(DownloadError::Cancelled);
        assert!(matches!(
            on_installed(Err(cancelled)),
            FlowOutcome::Dismissed
        ));
    }

    #[test]
    fn provenance_names_the_checksum_source_when_not_pinned() {
        let text = describe_provenance(&Provenance::PublisherChecksum {
            checksums_url: "https://example.org/sums".to_owned(),
        });
        assert!(text.contains("https://example.org/sums"));
        assert!(describe_provenance(&Provenance::Pinned).contains("pinned"));
    }
}
