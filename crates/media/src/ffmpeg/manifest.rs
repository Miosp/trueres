//! The pinned list of downloadable ffmpeg builds, compiled into the binary.
//!
//! Each entry pins release asset URLs together with the SHA-256 published by their
//! distributor, so a download is verified without trusting the transport or any redirect.
//! Distributors may prune old releases, so an entry can also describe where to find the
//! publisher's current build when the pinned one is gone.

use std::sync::OnceLock;

use serde::Deserialize;

use crate::ffmpeg::locate::HostOs;

const BUILT_IN_MANIFEST_JSON: &str = include_str!("manifest.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Architecture {
    X86_64,
    Aarch64,
}

impl Architecture {
    pub const fn current() -> Option<Self> {
        if cfg!(target_arch = "x86_64") {
            Some(Self::X86_64)
        } else if cfg!(target_arch = "aarch64") {
            Some(Self::Aarch64)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct Platform {
    pub os: HostOs,
    pub arch: Architecture,
}

impl Platform {
    pub fn current() -> Option<Self> {
        Some(Self {
            os: HostOs::current(),
            arch: Architecture::current()?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchiveKind {
    Zip,
    TarXz,
}

impl ArchiveKind {
    pub(crate) const fn file_extension(self) -> &'static str {
        match self {
            Self::Zip => ".zip",
            Self::TarXz => ".tar.xz",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Archive {
    pub url: String,
    pub sha256: String,
    pub size: u64,
    pub kind: ArchiveKind,
    /// Paths inside the archive of the executables to extract; nothing else is unpacked.
    pub members: Vec<String>,
}

/// Where to find the publisher's current build of a single-archive entry once the pinned asset
/// has been removed.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct LatestRelease {
    /// JSON listing of the newest release: its publication time and downloadable assets.
    pub release_url: String,
    /// Part of the asset file name that identifies the platform and build flavour; the
    /// release may hold many other builds.
    pub asset_infix: String,
    /// Name of the release asset listing `sha256  file name` lines.
    pub checksums_asset: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Entry {
    pub platform: Platform,
    /// Names the install directory, so it must be a valid single path component.
    pub version: String,
    pub license: String,
    pub archives: Vec<Archive>,
    #[serde(default)]
    pub latest: Option<LatestRelease>,
}

impl Entry {
    pub fn total_size(&self) -> u64 {
        self.archives
            .iter()
            .fold(0, |total, archive| u64::saturating_add(total, archive.size))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Manifest {
    pub entries: Vec<Entry>,
}

impl Manifest {
    pub fn parse(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    pub fn built_in() -> &'static Self {
        static BUILT_IN: OnceLock<Manifest> = OnceLock::new();
        BUILT_IN.get_or_init(|| {
            Self::parse(BUILT_IN_MANIFEST_JSON).expect("built-in manifest is valid JSON")
        })
    }

    pub fn entry_for(&self, platform: Platform) -> Option<&Entry> {
        self.entries.iter().find(|entry| entry.platform == platform)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA256_HEX_LENGTH: usize = 64;

    #[test]
    fn built_in_manifest_covers_every_supported_platform() {
        let manifest = Manifest::built_in();
        for os in [HostOs::Windows, HostOs::Linux, HostOs::MacOs] {
            for arch in [Architecture::X86_64, Architecture::Aarch64] {
                assert!(
                    manifest.entry_for(Platform { os, arch }).is_some(),
                    "{os:?} {arch:?}"
                );
            }
        }
    }

    #[test]
    fn built_in_entries_are_well_formed() {
        for entry in &Manifest::built_in().entries {
            assert!(!entry.version.contains(['/', '\\']));
            assert!(!entry.archives.is_empty());
            for archive in &entry.archives {
                assert!(archive.url.starts_with("https://"), "{}", archive.url);
                assert_eq!(archive.sha256.len(), SHA256_HEX_LENGTH);
                assert!(archive.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
                assert!(archive.size > 0);
                assert!(!archive.members.is_empty());
            }
        }
    }

    #[test]
    fn built_in_members_name_both_tools_with_the_platform_suffix() {
        for entry in &Manifest::built_in().entries {
            let suffix = if entry.platform.os == HostOs::Windows {
                ".exe"
            } else {
                ""
            };
            let member_names: Vec<&str> = entry
                .archives
                .iter()
                .flat_map(|archive| &archive.members)
                .map(|member| member.rsplit('/').next().unwrap())
                .collect();
            assert_eq!(
                member_names,
                [format!("ffmpeg{suffix}"), format!("ffprobe{suffix}")],
                "{:?}",
                entry.platform
            );
        }
    }

    #[test]
    fn parses_an_entry_and_selects_by_platform() {
        let manifest = Manifest::parse(
            r#"{"entries":[
              {"platform":{"os":"linux","arch":"aarch64"},"version":"1","license":"L",
               "archives":[{"url":"https://h/a","sha256":"00","size":3,"kind":"tar_xz","members":["a/ffmpeg"]}]},
              {"platform":{"os":"windows","arch":"x86_64"},"version":"2","license":"L","archives":[]}
            ]}"#,
        )
        .unwrap();
        let linux_arm = Platform {
            os: HostOs::Linux,
            arch: Architecture::Aarch64,
        };
        let entry = manifest.entry_for(linux_arm).unwrap();
        assert_eq!(entry.version, "1");
        assert_eq!(entry.archives[0].kind, ArchiveKind::TarXz);
        assert_eq!(entry.total_size(), 3);
        assert!(
            manifest
                .entry_for(Platform {
                    os: HostOs::MacOs,
                    arch: Architecture::Aarch64
                })
                .is_none()
        );
    }

    #[test]
    fn rejects_unknown_archive_kinds() {
        assert!(
            Manifest::parse(
                r#"{"entries":[{"platform":{"os":"linux","arch":"x86_64"},"version":"1","license":"L",
                "archives":[{"url":"u","sha256":"0","size":1,"kind":"rar","members":[]}]}]}"#
            )
            .is_err()
        );
    }
}
