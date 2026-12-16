//! Panic reporting for the desktop app: every panic is also appended to a log file in the
//! per-user data directory, because a release build has no console a user could read.

use std::backtrace::Backtrace;
use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::panic::{self, PanicHookInfo};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::thread;

use directories::ProjectDirs;
use jiff::Timestamp;

const APPLICATION_NAME: &str = "trures";
const LOG_FILE_NAME: &str = "crash.log";
const ROTATED_FILE_NAME: &str = "crash.log.old";
/// The log is rotated before an entry is added once it has grown past this size.
const MAX_LOG_BYTES: u64 = 1024 * 1024;
const UNKNOWN_THREAD: &str = "<unnamed>";
const UNKNOWN_LOCATION: &str = "<unknown location>";
const UNKNOWN_MESSAGE: &str = "<non-text panic payload>";

/// Where the crash log lives, or `None` when the platform has no per-user data directory.
pub(crate) fn log_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        ProjectDirs::from("", "", APPLICATION_NAME)
            .map(|dirs| dirs.data_local_dir().join(LOG_FILE_NAME))
    })
    .as_deref()
}

/// Extends a failure message with the log location so a user knows where to look.
pub(crate) fn with_log_hint(message: &str) -> String {
    match log_path() {
        Some(path) => format!("{message}; details are in {}", path.display()),
        None => message.to_owned(),
    }
}

/// Keeps the previous panic hook (so stderr output stays) and adds the file entry.
pub(crate) fn install() {
    let previous = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        previous(info);
        if let Some(path) = log_path() {
            let entry = format_entry(&PanicDetails::capture(info));
            // A failing log must never turn one panic into two.
            let _ = append_with_rotation(path, &entry, MAX_LOG_BYTES);
        }
    }));
}

struct PanicDetails {
    timestamp: Timestamp,
    thread: String,
    location: String,
    message: String,
    backtrace: String,
}

impl PanicDetails {
    fn capture(info: &PanicHookInfo<'_>) -> Self {
        Self {
            timestamp: Timestamp::now(),
            thread: thread::current()
                .name()
                .unwrap_or(UNKNOWN_THREAD)
                .to_owned(),
            location: info
                .location()
                .map_or_else(|| UNKNOWN_LOCATION.to_owned(), ToString::to_string),
            message: payload_message(info.payload()),
            backtrace: Backtrace::force_capture().to_string(),
        }
    }
}

fn payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| UNKNOWN_MESSAGE.to_owned())
}

fn format_entry(details: &PanicDetails) -> String {
    format!(
        "[{timestamp}] trures-gui {version} on {os}/{arch}\n\
         thread: {thread}\n\
         location: {location}\n\
         message: {message}\n\
         backtrace:\n{backtrace}\n\n",
        timestamp = details.timestamp,
        version = env!("CARGO_PKG_VERSION"),
        os = std::env::consts::OS,
        arch = std::env::consts::ARCH,
        thread = details.thread,
        location = details.location,
        message = details.message,
        backtrace = details.backtrace.trim_end(),
    )
}

/// Appends `entry`, first moving an oversized log to the rotated name (replacing the old one).
fn append_with_rotation(path: &Path, entry: &str, max_bytes: u64) -> io::Result<()> {
    if let Some(directory) = path.parent() {
        fs::create_dir_all(directory)?;
    }
    if fs::metadata(path).is_ok_and(|meta| meta.len() > max_bytes) {
        fs::rename(path, path.with_file_name(ROTATED_FILE_NAME))?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(entry.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_details() -> PanicDetails {
        PanicDetails {
            timestamp: "2026-03-04T05:06:07Z".parse().unwrap(),
            thread: "worker-7".to_owned(),
            location: "src/example.rs:12:5".to_owned(),
            message: "index out of range".to_owned(),
            backtrace: "   0: frame_zero\n   1: frame_one\n".to_owned(),
        }
    }

    #[test]
    fn entry_names_everything_needed_to_diagnose() {
        let entry = format_entry(&sample_details());
        for expected in [
            "2026-03-04T05:06:07Z",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            "worker-7",
            "src/example.rs:12:5",
            "index out of range",
            "frame_zero",
            "frame_one",
        ] {
            assert!(entry.contains(expected), "missing {expected:?} in {entry}");
        }
        assert!(entry.ends_with("\n\n"));
    }

    #[test]
    fn payload_text_is_recovered_from_str_and_string() {
        assert_eq!(payload_message(&"static text"), "static text");
        assert_eq!(payload_message(&String::from("owned text")), "owned text");
        assert_eq!(payload_message(&42_u32), UNKNOWN_MESSAGE);
    }

    #[test]
    fn append_creates_missing_directories_and_keeps_old_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join(LOG_FILE_NAME);
        append_with_rotation(&path, "first\n", MAX_LOG_BYTES).unwrap();
        append_with_rotation(&path, "second\n", MAX_LOG_BYTES).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "first\nsecond\n");
    }

    #[test]
    fn oversized_log_is_rotated_and_replaces_the_previous_rotation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LOG_FILE_NAME);
        let rotated = dir.path().join(ROTATED_FILE_NAME);
        fs::write(&rotated, "ancient").unwrap();
        fs::write(&path, "0123456789").unwrap();

        append_with_rotation(&path, "fresh\n", 5).unwrap();

        assert_eq!(fs::read_to_string(&rotated).unwrap(), "0123456789");
        assert_eq!(fs::read_to_string(&path).unwrap(), "fresh\n");
    }

    #[test]
    fn log_at_the_cap_is_not_rotated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LOG_FILE_NAME);
        fs::write(&path, "01234").unwrap();
        append_with_rotation(&path, "more", 5).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "01234more");
        assert!(!dir.path().join(ROTATED_FILE_NAME).exists());
    }
}
