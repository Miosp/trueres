//! Where downloaded ffmpeg builds live on disk: `{data_dir}/ffmpeg/{version}/`.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use directories::ProjectDirs;

const APPLICATION_NAME: &str = "trures";
const STORE_DIRECTORY_NAME: &str = "ffmpeg";
/// Prefix of in-progress installs; never mistaken for an installed version.
pub(crate) const STAGING_PREFIX: &str = ".staging-";
/// A staging entry older than this was abandoned by a crashed install; younger ones may
/// belong to an install running right now.
const STALE_STAGING_AGE: Duration = Duration::from_secs(24 * 60 * 60);
const VERSION_SEPARATORS: [char; 2] = ['.', '-'];
const RELEASE_TAG_PREFIXES: [char; 2] = ['n', 'N'];

/// The per-user directory holding one subdirectory per downloaded version.
pub fn default_root() -> Option<PathBuf> {
    ProjectDirs::from("", "", APPLICATION_NAME)
        .map(|dirs| dirs.data_dir().join(STORE_DIRECTORY_NAME))
}

/// Installed version directories under the default root, newest name first.
pub(crate) fn installed_directories() -> Vec<PathBuf> {
    default_root().map_or_else(Vec::new, |root| installed_directories_in(&root))
}

/// Newest version first, comparing the numeric parts of the names (`n9.10` is newer than
/// `n9.9`); parts that are not numbers, such as commit hashes, are ignored.
pub(crate) fn installed_directories_in(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut directories: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter(|entry| !is_staging_name(&entry.file_name().to_string_lossy()))
        .map(|entry| entry.path())
        .collect();
    directories.sort_unstable_by_key(|path| std::cmp::Reverse(version_sort_key(path)));
    directories
}

pub(crate) fn is_staging_name(name: &str) -> bool {
    name.starts_with(STAGING_PREFIX)
}

fn version_sort_key(directory: &Path) -> (Vec<u64>, String) {
    let name = directory
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    (version_numbers(&name), name)
}

/// The numeric parts of a version-like name, in order; other parts are ignored.
pub(crate) fn version_numbers(name: &str) -> Vec<u64> {
    name.split(VERSION_SEPARATORS)
        .filter_map(|part| {
            part.strip_prefix(RELEASE_TAG_PREFIXES)
                .unwrap_or(part)
                .parse()
                .ok()
        })
        .collect()
}

/// Removes staging entries left behind by crashed installs.
pub(crate) fn remove_stale_staging(root: &Path) {
    if let Some(cutoff) = SystemTime::now().checked_sub(STALE_STAGING_AGE) {
        remove_staging_modified_before(root, cutoff);
    }
}

pub(crate) fn remove_staging_modified_before(root: &Path, cutoff: SystemTime) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let is_stale_staging = is_staging_name(&entry.file_name().to_string_lossy())
            && entry
                .metadata()
                .and_then(|metadata| metadata.modified())
                .is_ok_and(|modified| modified < cutoff);
        if is_stale_staging {
            let _ = if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                std::fs::remove_dir_all(entry.path())
            } else {
                std::fs::remove_file(entry.path())
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg::test_support::scratch_dir;

    #[test]
    fn lists_version_directories_newest_first_and_skips_staging_and_files() {
        let root = scratch_dir("store");
        for name in ["n9.0", "n9.1", ".staging-1-2"] {
            std::fs::create_dir(root.join(name)).unwrap();
        }
        std::fs::write(root.join("stray-file"), b"x").unwrap();
        assert_eq!(
            installed_directories_in(&root),
            [root.join("n9.1"), root.join("n9.0")]
        );
    }

    #[test]
    fn versions_compare_numerically_not_alphabetically() {
        let root = scratch_dir("store-order");
        for name in [
            "n9.9-3-gabc",
            "n9.10-2-gdef",
            "n9.10-10-g012",
            "8.1-1795207104",
        ] {
            std::fs::create_dir(root.join(name)).unwrap();
        }
        assert_eq!(
            installed_directories_in(&root),
            [
                root.join("n9.10-10-g012"),
                root.join("n9.10-2-gdef"),
                root.join("n9.9-3-gabc"),
                root.join("8.1-1795207104"),
            ]
        );
    }

    #[test]
    fn missing_root_has_no_installed_versions() {
        assert!(installed_directories_in(Path::new("/nonexistent/trures-store")).is_empty());
    }

    #[test]
    fn staging_entries_older_than_the_cutoff_are_removed_and_the_rest_kept() {
        let root = scratch_dir("store-sweep");
        std::fs::create_dir_all(root.join(".staging-1-2/inner")).unwrap();
        std::fs::write(root.join(".staging-stray"), b"x").unwrap();
        std::fs::create_dir(root.join("n9.1")).unwrap();
        let an_hour = Duration::from_secs(3600);

        remove_staging_modified_before(&root, SystemTime::now() - an_hour);
        assert!(root.join(".staging-1-2").exists(), "fresh staging is kept");
        assert!(root.join(".staging-stray").exists());

        remove_staging_modified_before(&root, SystemTime::now() + an_hour);
        assert!(!root.join(".staging-1-2").exists());
        assert!(!root.join(".staging-stray").exists());
        assert!(
            root.join("n9.1").exists(),
            "installed versions are never swept"
        );
    }
}
