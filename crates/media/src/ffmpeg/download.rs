//! Downloading a pinned ffmpeg build, verifying it and installing it atomically.
//!
//! The archive is streamed to disk while being hashed; nothing is unpacked unless the SHA-256
//! matches the manifest. The unpacked tools are validated inside a staging directory and
//! only then renamed into place, so an interrupted or corrupt download never leaves a
//! half-installed version that the search order could pick up. An existing install is only
//! replaced once the new one is complete, and is put back if the swap fails.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::ffmpeg::FfmpegError;
use crate::ffmpeg::archive::{self, ArchiveError};
use crate::ffmpeg::locate::{self, Tools};
use crate::ffmpeg::manifest::{Archive, Entry};
use crate::ffmpeg::store::{self, STAGING_PREFIX};

const USER_AGENT: &str = "trures";
/// Slack for a manifest size that is rounded or a mirror that adds trailing bytes; far below
/// the size of anything a hostile redirect would serve.
const SIZE_MARGIN_BYTES: u64 = 1 << 20;
const READ_CHUNK_BYTES: usize = 64 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum silence while the body streams; a stalled connection should fail, not hang.
const READ_TIMEOUT: Duration = Duration::from_secs(60);
const DOWNLOADED_ARCHIVE_NAME: &str = "download.tmp";
/// Virus scanners and indexers briefly hold handles on freshly written files, which makes
/// Windows refuse to rename their directory; a short wait usually clears it.
const RENAME_ATTEMPTS: u32 = 5;
const RENAME_RETRY_DELAY: Duration = Duration::from_millis(200);
const DISPLACED_LABEL: &str = "replaced";
const DISPLACED_MARKER_NAME: &str = ".displaced";
const PARENT_DIRECTORY_NAME: &str = "..";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub bytes_done: u64,
    pub bytes_total: u64,
}

/// Caller-supplied side channels: cancellation polling and progress reporting.
///
/// Cancellation is polled before each read of the response body, so it takes effect
/// promptly while downloading but not during extraction or validation of an archive.
pub struct Controls<'a> {
    pub should_cancel: &'a dyn Fn() -> bool,
    pub on_progress: &'a mut dyn FnMut(Progress),
}

#[derive(Debug, thiserror::Error)]
pub enum DownloadError {
    #[error("request to {url} failed: {source}")]
    Request {
        url: String,
        source: Box<ureq::Error>,
    },
    #[error("{url} is larger than the expected {limit} bytes")]
    TooLarge { url: String, limit: u64 },
    #[error("checksum mismatch for {url}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        url: String,
        expected: String,
        actual: String,
    },
    #[error("download cancelled")]
    Cancelled,
    #[error("file system error: {0}")]
    Io(#[from] io::Error),
    #[error(transparent)]
    Archive(#[from] ArchiveError),
    #[error("the downloaded ffmpeg failed validation: {0}")]
    Validation(#[from] FfmpegError),
    #[error("cannot find a replacement build via {url}: {reason}")]
    Resolution { url: String, reason: String },
    #[error("{0:?} cannot be used as an install directory name")]
    InvalidVersion(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallOutcome {
    Downloaded,
    /// A working copy was already in place, so nothing was fetched.
    AlreadyInstalled,
}

#[derive(Debug)]
pub struct Installation {
    pub tools: Tools,
    pub outcome: InstallOutcome,
}

/// The tools of a working install of `entry`, if there is one.
pub fn installed(entry: &Entry, store_root: &Path) -> Option<Tools> {
    installed_with(entry, store_root, locate::locate_in_directory)
}

fn installed_with(
    entry: &Entry,
    store_root: &Path,
    validate: impl Fn(&Path) -> Result<Tools, FfmpegError>,
) -> Option<Tools> {
    validate(&store_root.join(&entry.version)).ok()
}

/// Downloads, verifies, unpacks and validates `entry` into `{store_root}/{version}`, unless a
/// working copy is already there.
pub fn install(
    entry: &Entry,
    store_root: &Path,
    controls: &mut Controls,
) -> Result<Installation, DownloadError> {
    install_with(entry, store_root, controls, locate::locate_in_directory)
}

/// Like [`install`], with the validation of tool directories injectable.
pub fn install_with(
    entry: &Entry,
    store_root: &Path,
    controls: &mut Controls,
    validate: impl Fn(&Path) -> Result<Tools, FfmpegError>,
) -> Result<Installation, DownloadError> {
    require_plain_directory_name(&entry.version)?;
    fs::create_dir_all(store_root)?;
    store::remove_stale_staging(store_root);
    if let Some(tools) = installed_with(entry, store_root, &validate) {
        return Ok(Installation {
            tools,
            outcome: InstallOutcome::AlreadyInstalled,
        });
    }
    let staging = StagingDirectory::create_in(store_root, "install")?;
    let agent = http_agent();
    let total = entry.total_size();
    let mut completed: u64 = 0;
    for archive in &entry.archives {
        let archive_file = staging.path().join(DOWNLOADED_ARCHIVE_NAME);
        let base = completed;
        download_verified(&agent, archive, &archive_file, controls, |bytes_done| {
            Progress {
                bytes_done: base.saturating_add(bytes_done),
                bytes_total: total,
            }
        })?;
        archive::extract_members(
            &archive_file,
            archive.kind,
            &archive.members,
            staging.path(),
        )?;
        fs::remove_file(&archive_file)?;
        completed = completed.saturating_add(archive.size);
    }
    let staged = validate(staging.path())?;
    let destination = store_root.join(&entry.version);
    replace_directory(staging.path(), &destination)?;
    Ok(Installation {
        tools: rebased(staged, staging.path(), &destination),
        outcome: InstallOutcome::Downloaded,
    })
}

/// The version names a directory directly inside the store, so it must not climb out of it
/// or look like an in-progress install.
fn require_plain_directory_name(version: &str) -> Result<(), DownloadError> {
    let is_plain = !version.is_empty()
        && !version.contains(['/', '\\'])
        && !version.contains(PARENT_DIRECTORY_NAME)
        && !store::is_staging_name(version);
    if is_plain {
        Ok(())
    } else {
        Err(DownloadError::InvalidVersion(version.to_owned()))
    }
}

/// Uses the `ring` provider rather than `aws-lc-rs`: it builds on every target without extra
/// toolchain requirements. Its lack of post-quantum key exchange is irrelevant for fetching
/// public files whose content is checked against a pinned hash.
#[allow(deprecated)]
pub(crate) fn http_agent() -> ureq::Agent {
    use std::sync::Arc;
    let tls = ureq::tls::TlsConfig::builder()
        .unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .build();
    ureq::Agent::config_builder()
        .user_agent(USER_AGENT)
        .tls_config(tls)
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_recv_response(Some(RESPONSE_TIMEOUT))
        .timeout_per_read(Some(READ_TIMEOUT))
        .build()
        .into()
}

/// Streams `archive.url` into `destination`, failing unless the SHA-256 matches. The partial
/// file is left for the staging directory's cleanup.
fn download_verified(
    agent: &ureq::Agent,
    archive: &Archive,
    destination: &Path,
    controls: &mut Controls,
    progress_at: impl Fn(u64) -> Progress,
) -> Result<(), DownloadError> {
    let limit = archive.size.saturating_add(SIZE_MARGIN_BYTES);
    let too_large = || DownloadError::TooLarge {
        url: archive.url.clone(),
        limit,
    };
    let response = agent
        .get(&archive.url)
        .call()
        .map_err(|source| DownloadError::Request {
            url: archive.url.clone(),
            source: Box::new(source),
        })?;
    let body = response.into_body();
    if body.content_length().is_some_and(|length| length > limit) {
        return Err(too_large());
    }
    let mut reader = body.into_reader();
    let mut output = File::create(destination)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; READ_CHUNK_BYTES];
    let mut received: u64 = 0;
    loop {
        if (controls.should_cancel)() {
            return Err(DownloadError::Cancelled);
        }
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        received += read as u64;
        if received > limit {
            return Err(too_large());
        }
        hasher.update(&buffer[..read]);
        output.write_all(&buffer[..read])?;
        (controls.on_progress)(progress_at(received));
    }
    output.flush()?;
    let actual = hex(&hasher.finalize());
    if actual.eq_ignore_ascii_case(&archive.sha256) {
        Ok(())
    } else {
        Err(DownloadError::ChecksumMismatch {
            url: archive.url.clone(),
            expected: archive.sha256.clone(),
            actual,
        })
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Puts `staged` at `destination`. Windows cannot rename over an existing directory, so a
/// previous install is moved aside first and only deleted once the new one is in place; if the
/// swap fails the previous install is restored.
fn replace_directory(staged: &Path, destination: &Path) -> io::Result<()> {
    replace_directory_with(staged, destination, rename_with_retries)
}

fn replace_directory_with(
    staged: &Path,
    destination: &Path,
    rename: impl Fn(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    let displaced = unique_staging_path(
        destination.parent().unwrap_or(Path::new("")),
        DISPLACED_LABEL,
    );
    let previous = match rename(destination, &displaced) {
        Ok(()) => {
            mark_as_recently_displaced(&displaced);
            Some(displaced)
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error),
    };
    match rename(staged, destination) {
        Ok(()) => {
            if let Some(previous) = previous {
                let _ = fs::remove_dir_all(previous);
            }
            Ok(())
        }
        Err(error) => match previous {
            None => Err(error),
            Some(previous) => {
                let _ = fs::remove_file(previous.join(DISPLACED_MARKER_NAME));
                rename(&previous, destination).map_err(|restore_error| {
                    io::Error::other(format!(
                        "{error}; restoring the previous install from {} also failed: {restore_error}",
                        previous.display()
                    ))
                })?;
                Err(error)
            }
        },
    }
}

/// A renamed directory keeps its old modification time, which would make a concurrent
/// install's stale-staging sweep delete it mid-swap. Adding an entry refreshes that time.
fn mark_as_recently_displaced(directory: &Path) {
    let _ = fs::write(directory.join(DISPLACED_MARKER_NAME), []);
}

/// A missing source will not appear by waiting and a clash or malformed path will not heal,
/// so only other failures are retried; access errors do clear when a scanner lets go.
fn rename_with_retries(from: &Path, to: &Path) -> io::Result<()> {
    let mut attempt = 1;
    loop {
        match fs::rename(from, to) {
            Err(error) if !is_permanent(error.kind()) && attempt < RENAME_ATTEMPTS => {
                attempt += 1;
                thread::sleep(RENAME_RETRY_DELAY);
            }
            result => return result,
        }
    }
}

fn is_permanent(kind: io::ErrorKind) -> bool {
    matches!(
        kind,
        io::ErrorKind::NotFound | io::ErrorKind::AlreadyExists | io::ErrorKind::InvalidInput
    )
}

fn rebased(tools: Tools, from: &Path, to: &Path) -> Tools {
    let rebase = |path: &Path| to.join(path.strip_prefix(from).unwrap_or(path));
    Tools {
        ffmpeg: rebase(&tools.ffmpeg),
        ffprobe: rebase(&tools.ffprobe),
        version: tools.version,
    }
}

fn unique_staging_path(store_root: &Path, label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    store_root.join(format!(
        "{STAGING_PREFIX}{label}-{}-{nanos}",
        std::process::id()
    ))
}

/// A uniquely named directory inside the store that deletes itself unless it was renamed away.
struct StagingDirectory(PathBuf);

impl StagingDirectory {
    fn create_in(store_root: &Path, label: &str) -> io::Result<Self> {
        let path = unique_staging_path(store_root, label);
        fs::create_dir(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for StagingDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg::test_support::scratch_dir;

    fn directory_with_file(path: &Path, contents: &[u8]) {
        fs::create_dir_all(path).unwrap();
        fs::write(path.join("ffmpeg"), contents).unwrap();
    }

    #[test]
    fn replacing_swaps_in_the_new_directory_and_leaves_no_leftovers() {
        let root = scratch_dir("replace-ok");
        let (staged, destination) = (root.join("staged"), root.join("n9.1"));
        directory_with_file(&staged, b"new");
        directory_with_file(&destination, b"old");

        replace_directory(&staged, &destination).unwrap();

        assert_eq!(fs::read(destination.join("ffmpeg")).unwrap(), b"new");
        assert_eq!(fs::read_dir(&*root).unwrap().count(), 1);
    }

    #[test]
    fn a_failed_swap_restores_the_previous_install() {
        let root = scratch_dir("replace-restore");
        let destination = root.join("n9.1");
        directory_with_file(&destination, b"old");

        let result = replace_directory(&root.join("never-created"), &destination);

        assert!(result.is_err());
        assert_eq!(fs::read(destination.join("ffmpeg")).unwrap(), b"old");
        assert_eq!(fs::read_dir(&*root).unwrap().count(), 1);
    }

    #[test]
    fn restore_failure_after_a_failed_swap_names_the_displaced_install() {
        let root = scratch_dir("replace-restore-fails");
        let destination = root.join("n9.1");
        directory_with_file(&destination, b"old");
        let renames = std::cell::Cell::new(0);
        let rename = |from: &Path, to: &Path| {
            renames.set(renames.get() + 1);
            if renames.get() == 1 {
                fs::rename(from, to)
            } else {
                Err(io::Error::from(io::ErrorKind::PermissionDenied))
            }
        };

        let error = replace_directory_with(&root.join("staged"), &destination, rename).unwrap_err();

        let displaced = fs::read_dir(&*root)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(STAGING_PREFIX)
            })
            .unwrap();
        assert!(
            error.to_string().contains(&displaced.display().to_string()),
            "{error}"
        );
        assert_eq!(fs::read(displaced.join("ffmpeg")).unwrap(), b"old");
    }

    #[cfg(unix)]
    #[test]
    fn a_displaced_install_is_not_mistaken_for_an_abandoned_one() {
        const TWO_DAYS: Duration = Duration::from_secs(2 * 24 * 60 * 60);
        const ONE_HOUR: Duration = Duration::from_secs(60 * 60);
        let root = scratch_dir("replace-fresh-mark");
        let destination = root.join("n9.1");
        directory_with_file(&destination, b"old");
        File::open(&destination)
            .unwrap()
            .set_modified(SystemTime::now() - TWO_DAYS)
            .unwrap();
        let renames = std::cell::Cell::new(0);
        let rename = |from: &Path, to: &Path| {
            renames.set(renames.get() + 1);
            if renames.get() == 2 {
                // Another installer's sweep runs while the old install is set aside.
                store::remove_staging_modified_before(&root, SystemTime::now() - ONE_HOUR);
                assert_eq!(
                    fs::read_dir(&*root).unwrap().count(),
                    1,
                    "displaced install survives"
                );
                return Err(io::Error::from(io::ErrorKind::PermissionDenied));
            }
            fs::rename(from, to)
        };

        let result = replace_directory_with(&root.join("staged"), &destination, rename);

        assert!(result.is_err());
        assert_eq!(fs::read(destination.join("ffmpeg")).unwrap(), b"old");
    }

    #[test]
    fn permanent_rename_failures_are_not_retried() {
        assert!(is_permanent(io::ErrorKind::AlreadyExists));
        assert!(is_permanent(io::ErrorKind::InvalidInput));
        assert!(!is_permanent(io::ErrorKind::PermissionDenied));
    }

    #[test]
    fn versions_that_could_escape_or_collide_with_staging_are_refused() {
        for bad in ["", "a/b", "a\\b", "..", "x..y", ".staging-1"] {
            assert!(
                matches!(
                    require_plain_directory_name(bad),
                    Err(DownloadError::InvalidVersion(_))
                ),
                "{bad:?}"
            );
        }
        assert!(require_plain_directory_name("n9.1-34-g0cad0744d7").is_ok());
    }
}
