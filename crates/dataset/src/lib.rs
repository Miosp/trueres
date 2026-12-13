//! Dataset manifest: one entry per generated image, with ground truth.
//!
//! Shared by `trures-gen` (writer) and `trures bench` (reader) so the schema has one definition.

use std::fmt::{self, Display};
use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

const MANIFEST_FILE: &str = "manifest.json";

/// How an image file is compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Container {
    Jpeg,
    Lossless,
}

impl Display for Container {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Jpeg => "jpeg",
            Self::Lossless => "lossless",
        })
    }
}

/// `true_*`, `kernel` and `scale` are `None` for native (not upscaled) samples. Anisotropic
/// samples carry no single `scale`; their `cell` says how they were made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestEntry {
    pub file: String,
    pub width: usize,
    pub height: usize,
    pub true_width: Option<usize>,
    pub true_height: Option<usize>,
    pub kernel: Option<String>,
    pub scale: Option<f32>,
    pub degradation: String,
    pub source: String,
    /// Special construction of the sample (a crop after the upscale, align-corners sampling,
    /// per-axis scales), as a short label such as `crop3`. `None` for plain native or isotropic
    /// upscaled samples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell: Option<String>,
}

impl ManifestEntry {
    /// Ground-truth source size, or `None` for a native sample.
    pub fn true_size(&self) -> Option<(usize, usize)> {
        Some((self.true_width?, self.true_height?))
    }

    pub fn is_native(&self) -> bool {
        self.true_size().is_none()
    }

    /// The container, judged by the file extension.
    pub fn container(&self) -> Container {
        let is_jpeg = Path::new(&self.file)
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                extension.eq_ignore_ascii_case("jpg") || extension.eq_ignore_ascii_case("jpeg")
            });
        if is_jpeg {
            Container::Jpeg
        } else {
            Container::Lossless
        }
    }
}

/// Writes `entries` as pretty JSON to `dir/manifest.json`.
pub fn write_manifest(dir: &Path, entries: &[ManifestEntry]) -> io::Result<()> {
    let path = dir.join(MANIFEST_FILE);
    let json = serde_json::to_string_pretty(entries).map_err(|e| annotate(&path, e))?;
    fs::write(&path, json).map_err(|e| annotate(&path, e))
}

/// Reads `dir/manifest.json`.
pub fn read_manifest(dir: &Path) -> io::Result<Vec<ManifestEntry>> {
    let path = dir.join(MANIFEST_FILE);
    let text = fs::read_to_string(&path).map_err(|e| annotate(&path, e))?;
    serde_json::from_str(&text).map_err(|e| annotate(&path, e))
}

fn annotate(path: &Path, error: impl Display) -> io::Error {
    io::Error::other(format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(true_size: Option<(usize, usize)>) -> ManifestEntry {
        ManifestEntry {
            file: "a.png".to_owned(),
            width: 1280,
            height: 720,
            true_width: true_size.map(|size| size.0),
            true_height: true_size.map(|size| size.1),
            kernel: true_size.map(|_| "bilinear".to_owned()),
            scale: true_size.map(|_| 1.5),
            degradation: "clean".to_owned(),
            source: "synth00".to_owned(),
            cell: None,
        }
    }

    #[test]
    fn round_trips_through_json_with_nulls_for_native() {
        let entries = vec![entry(Some((853, 480))), entry(None)];
        let json = serde_json::to_string_pretty(&entries).unwrap();
        assert!(json.contains("\"true_width\": null"));
        let parsed: Vec<ManifestEntry> = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, entries);
    }

    #[test]
    fn manifests_without_a_cell_still_load() {
        let json = r#"[{"file":"a.png","width":8,"height":6,"true_width":null,"true_height":null,
            "kernel":null,"scale":null,"degradation":"clean","source":"synth00"}]"#;
        let parsed: Vec<ManifestEntry> = serde_json::from_str(json).unwrap();
        assert_eq!(parsed[0].cell, None);
    }

    #[test]
    fn native_entries_have_no_true_size() {
        assert!(entry(None).is_native());
        assert_eq!(entry(Some((853, 480))).true_size(), Some((853, 480)));
    }

    #[test]
    fn container_follows_the_file_extension() {
        let mut jpeg = entry(None);
        jpeg.file = "a.JPG".to_owned();
        assert_eq!(jpeg.container(), Container::Jpeg);
        assert_eq!(entry(None).container(), Container::Lossless);
        assert_eq!(Container::Jpeg.to_string(), "jpeg");
        assert_eq!(Container::Lossless.to_string(), "lossless");
    }

    #[test]
    fn write_then_read_returns_the_same_entries() {
        let dir = tempfile::tempdir().unwrap();
        let entries = vec![entry(Some((853, 480))), entry(None)];
        write_manifest(dir.path(), &entries).unwrap();
        assert_eq!(read_manifest(dir.path()).unwrap(), entries);
    }

    #[test]
    fn missing_manifest_error_names_the_path() {
        let error = read_manifest(Path::new("/nonexistent/trures-dataset")).unwrap_err();
        assert!(error.to_string().contains("manifest.json"));
    }
}
