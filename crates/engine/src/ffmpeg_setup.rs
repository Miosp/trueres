//! Offering and installing a verified ffmpeg build, for front ends that ask the user first.

use std::path::PathBuf;

use trures_media::ffmpeg::download::{self, Controls, DownloadError, Installation, Progress};
use trures_media::ffmpeg::locate::Tools;
use trures_media::ffmpeg::manifest::{Manifest, Platform};
use trures_media::ffmpeg::resolve::{self, Resolved};
use trures_media::ffmpeg::store;

use trures_still::cancel::CancelToken;

#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    #[error("this platform has no pinned ffmpeg build")]
    UnsupportedPlatform,
    #[error("no ffmpeg build is listed for this platform")]
    NoListedBuild,
    #[error("no per-user data directory is available")]
    NoDataDirectory,
    #[error("the installer stopped unexpectedly")]
    Interrupted,
    #[error(transparent)]
    Download(#[from] DownloadError),
}

impl SetupError {
    /// True when the user stopped the download, which is not a failure worth reporting.
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Download(DownloadError::Cancelled))
    }
}

/// A download source that is ready to install, with everything the user should see first.
#[derive(Debug, Clone)]
pub struct DownloadOffer {
    pub resolved: Resolved,
    pub install_root: PathBuf,
}

#[derive(Debug)]
pub enum InstallPlan {
    AlreadyInstalled(Tools),
    Download(DownloadOffer),
}

/// Works out what installing ffmpeg would involve. Contacts the network to check that the
/// pinned build is still available, so run it off the UI thread. Nothing is downloaded.
pub fn plan_install() -> Result<InstallPlan, SetupError> {
    let platform = Platform::current().ok_or(SetupError::UnsupportedPlatform)?;
    let entry = Manifest::built_in()
        .entry_for(platform)
        .ok_or(SetupError::NoListedBuild)?;
    let install_root = store::default_root().ok_or(SetupError::NoDataDirectory)?;
    if let Some(tools) = download::installed(entry, &install_root) {
        return Ok(InstallPlan::AlreadyInstalled(tools));
    }
    let resolved = resolve::resolve(entry)?;
    Ok(match download::installed(&resolved.entry, &install_root) {
        Some(tools) => InstallPlan::AlreadyInstalled(tools),
        None => InstallPlan::Download(DownloadOffer {
            resolved,
            install_root,
        }),
    })
}

/// Downloads, verifies and unpacks the offered build. Call only after the user consented.
pub fn install(
    offer: &DownloadOffer,
    cancel: &CancelToken,
    mut on_progress: impl FnMut(Progress),
) -> Result<Installation, SetupError> {
    let should_cancel = || cancel.is_cancelled();
    Ok(download::install(
        &offer.resolved.entry,
        &offer.install_root,
        &mut Controls {
            should_cancel: &should_cancel,
            on_progress: &mut on_progress,
        },
    )?)
}
