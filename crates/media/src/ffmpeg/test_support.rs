//! Shared helpers for unit tests that need scratch directories.

use std::ops::Deref;
use std::path::Path;

use tempfile::TempDir;

/// A fresh empty directory under the system temp dir that is removed when dropped.
pub(crate) struct ScratchDir(TempDir);

impl Deref for ScratchDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        self.0.path()
    }
}

pub(crate) fn scratch_dir(label: &str) -> ScratchDir {
    let directory = tempfile::Builder::new()
        .prefix(&format!("trures-test-{label}-"))
        .tempdir()
        .expect("create scratch dir");
    ScratchDir(directory)
}
