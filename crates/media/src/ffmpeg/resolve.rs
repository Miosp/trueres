//! Choosing where a download comes from.
//!
//! The pinned asset is preferred because its hash ships with this program. Distributors prune
//! old releases though, so when the pinned asset is gone the publisher's current release is
//! used instead, verified against the checksum list published beside it. The result says which
//! of the two applies so the user can consent to the real source.

use serde::Deserialize;

use crate::ffmpeg::download::{DownloadError, http_agent};
use crate::ffmpeg::manifest::{Archive, Entry, LatestRelease};
use crate::ffmpeg::store;

/// HTTP statuses meaning an asset was deliberately removed rather than temporarily unreachable.
const REMOVED_ASSET_STATUSES: [u16; 2] = [404, 410];
/// Release listings and checksum lists are small text files; this stops a hostile response
/// from filling memory.
const RATE_LIMIT_STATUSES: [u16; 2] = [403, 429];
const MAX_METADATA_BYTES: u64 = 4 << 20;
const SHA256_HEX_LENGTH: usize = 64;
const SHORT_HASH_LENGTH: usize = 8;
const DATE_DIGITS: usize = 8;
const ARCHIVE_PATH_SEPARATOR: char = '/';
const BINARY_MODE_MARKER: char = '*';

/// What vouches for the bytes that will be downloaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provenance {
    /// The URL and SHA-256 are pinned in this program.
    Pinned,
    /// The pinned asset is gone; the hash comes from the publisher's checksum list.
    PublisherChecksum { checksums_url: String },
}

/// A download source ready to install, together with how it is verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub entry: Entry,
    pub provenance: Provenance,
}

#[derive(Deserialize)]
struct ReleaseListing {
    published_at: String,
    assets: Vec<ReleaseAsset>,
}

#[derive(Deserialize)]
struct ReleaseAsset {
    name: String,
    size: u64,
    browser_download_url: String,
}

/// Probes the pinned assets and falls back to the publisher's latest release when they are gone.
pub fn resolve(entry: &Entry) -> Result<Resolved, DownloadError> {
    let agent = http_agent();
    let pinned = || Resolved {
        entry: entry.clone(),
        provenance: Provenance::Pinned,
    };
    match (&entry.latest, entry.archives.as_slice()) {
        (Some(latest), [archive]) if !pinned_asset_exists(&agent, archive)? => {
            latest_build(&agent, entry, archive, latest)
        }
        _ => Ok(pinned()),
    }
}

fn pinned_asset_exists(agent: &ureq::Agent, archive: &Archive) -> Result<bool, DownloadError> {
    match agent.get(&archive.url).call() {
        Ok(_) => Ok(true),
        Err(ureq::Error::StatusCode(status)) if REMOVED_ASSET_STATUSES.contains(&status) => {
            Ok(false)
        }
        Err(source) => Err(request_error(&archive.url, source)),
    }
}

fn latest_build(
    agent: &ureq::Agent,
    entry: &Entry,
    pinned: &Archive,
    latest: &LatestRelease,
) -> Result<Resolved, DownloadError> {
    let listing = fetch_text(agent, &latest.release_url)?;
    build_from_listing(entry, pinned, latest, &listing, |checksums_url| {
        fetch_text(agent, checksums_url)
    })
}

/// Picks the newest matching build in a release listing and verifies it against the checksum
/// list fetched through `fetch_checksums`.
fn build_from_listing(
    entry: &Entry,
    pinned: &Archive,
    latest: &LatestRelease,
    listing_json: &str,
    fetch_checksums: impl FnOnce(&str) -> Result<String, DownloadError>,
) -> Result<Resolved, DownloadError> {
    let unresolvable = |reason: String| DownloadError::Resolution {
        url: latest.release_url.clone(),
        reason,
    };
    let listing: ReleaseListing = serde_json::from_str(listing_json)
        .map_err(|error| unresolvable(format!("unreadable release listing: {error}")))?;
    let extension = pinned.kind.file_extension();
    let asset = newest_matching_asset(&listing.assets, &latest.asset_infix, extension)
        .map_err(unresolvable)?;
    let checksums_asset = listing
        .assets
        .iter()
        .find(|candidate| candidate.name == latest.checksums_asset)
        .ok_or_else(|| unresolvable(format!("no {} asset", latest.checksums_asset)))?;
    let checksums = fetch_checksums(&checksums_asset.browser_download_url)?;
    let sha256 = checksum_for(&checksums, &asset.name).ok_or_else(|| {
        unresolvable(format!(
            "{} does not list {}",
            checksums_asset.name, asset.name
        ))
    })?;

    let build_name = asset.name.strip_suffix(extension).unwrap_or(&asset.name);
    let archive = Archive {
        url: asset.browser_download_url.clone(),
        sha256: sha256.to_owned(),
        size: asset.size,
        kind: pinned.kind,
        members: pinned
            .members
            .iter()
            .map(|member| rebase_member(member, build_name))
            .collect(),
    };
    Ok(Resolved {
        entry: Entry {
            version: build_label(
                build_name,
                &latest.asset_infix,
                &listing.published_at,
                &archive.sha256,
            ),
            archives: vec![archive],
            latest: None,
            ..entry.clone()
        },
        provenance: Provenance::PublisherChecksum {
            checksums_url: checksums_asset.browser_download_url.clone(),
        },
    })
}

/// A release can carry several release lines side by side, so the highest version wins; two
/// candidates that cannot be told apart are an error rather than a guess.
fn newest_matching_asset<'a>(
    assets: &'a [ReleaseAsset],
    infix: &str,
    extension: &str,
) -> Result<&'a ReleaseAsset, String> {
    let mut candidates: Vec<(Vec<u64>, &ReleaseAsset)> = assets
        .iter()
        .filter(|asset| asset.name.contains(infix) && asset.name.ends_with(extension))
        .map(|asset| (store::version_numbers(&asset.name), asset))
        .collect();
    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    let [(newest, asset), rest @ ..] = candidates.as_slice() else {
        return Err(format!("no asset matches {infix}*{extension}"));
    };
    match rest.first() {
        Some((next, runner_up)) if next == newest => Err(format!(
            "cannot tell {} and {} apart by version",
            asset.name, runner_up.name
        )),
        _ => Ok(asset),
    }
}

fn fetch_text(agent: &ureq::Agent, url: &str) -> Result<String, DownloadError> {
    agent
        .get(url)
        .call()
        .and_then(|response| {
            response
                .into_body()
                .with_config()
                .limit(MAX_METADATA_BYTES)
                .read_to_string()
        })
        .map_err(|source| metadata_error(url, source))
}

/// Unauthenticated API calls are rate limited per address, which the API reports as 403.
fn metadata_error(url: &str, source: ureq::Error) -> DownloadError {
    match source {
        ureq::Error::StatusCode(status) if RATE_LIMIT_STATUSES.contains(&status) => {
            DownloadError::Resolution {
                url: url.to_owned(),
                reason: format!(
                    "refused with HTTP {status}, most likely rate limiting; try again later"
                ),
            }
        }
        other => request_error(url, other),
    }
}

fn request_error(url: &str, source: ureq::Error) -> DownloadError {
    DownloadError::Request {
        url: url.to_owned(),
        source: Box::new(source),
    }
}

/// Finds `file_name` in `sha256sum`-style output (`hash  name` lines).
fn checksum_for<'a>(checksums: &'a str, file_name: &str) -> Option<&'a str> {
    checksums.lines().find_map(|line| {
        let (hash, name) = line.split_once(char::is_whitespace)?;
        let name = name.trim().trim_start_matches(BINARY_MODE_MARKER);
        (name == file_name
            && hash.len() == SHA256_HEX_LENGTH
            && hash.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .then_some(hash)
    })
}

/// The publisher's "latest" assets keep one file name while their content changes, so the
/// install directory name adds the publication date and a hash prefix to stay unique.
fn build_label(build_name: &str, asset_infix: &str, published_at: &str, sha256: &str) -> String {
    let build = build_name.split(asset_infix).next().unwrap_or(build_name);
    let date: String = published_at
        .chars()
        .filter(char::is_ascii_digit)
        .take(DATE_DIGITS)
        .collect();
    format!("{build}-{date}-g{}", &sha256[..SHORT_HASH_LENGTH])
}

/// Archive members live under a top-level directory named after the build; the replacement
/// build names its directory differently.
fn rebase_member(member: &str, build_directory: &str) -> String {
    member.split_once(ARCHIVE_PATH_SEPARATOR).map_or_else(
        || member.to_owned(),
        |(_, rest)| format!("{build_directory}{ARCHIVE_PATH_SEPARATOR}{rest}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg::locate::HostOs;
    use crate::ffmpeg::manifest::{Architecture, ArchiveKind, Platform};

    const HASH: &str = "8776cb1c1c638e360f14c39a705a6e70c05db42b54d799174d8c0c93f168c195";

    #[test]
    fn checksum_lookup_matches_the_exact_file_name() {
        let list = format!("{HASH}  ffmpeg-n9.1-latest-win64-lgpl-9.1.zip\n{HASH} *other.zip\n");
        assert_eq!(
            checksum_for(&list, "ffmpeg-n9.1-latest-win64-lgpl-9.1.zip"),
            Some(HASH)
        );
        assert_eq!(checksum_for(&list, "other.zip"), Some(HASH));
        assert_eq!(checksum_for(&list, "ffmpeg-n9.1-latest-win64"), None);
        assert_eq!(checksum_for("abc  file.zip\n", "file.zip"), None);
    }

    #[test]
    fn checksum_lists_may_use_windows_line_endings_and_a_marker_on_the_first_line() {
        let list = format!("{HASH} *first.zip\r\n{HASH}  second.zip\r\n");
        assert_eq!(checksum_for(&list, "first.zip"), Some(HASH));
        assert_eq!(checksum_for(&list, "second.zip"), Some(HASH));
    }

    #[test]
    fn rate_limited_metadata_requests_say_so() {
        for status in [403, 429] {
            let error = metadata_error("https://api.test/r", ureq::Error::StatusCode(status));
            assert!(error.to_string().contains("rate limiting"), "{error}");
        }
        assert!(matches!(
            metadata_error("https://api.test/r", ureq::Error::StatusCode(500)),
            DownloadError::Request { .. }
        ));
    }

    fn windows_entry() -> (Entry, LatestRelease) {
        let latest = LatestRelease {
            release_url: "https://api.test/latest".to_owned(),
            asset_infix: "-win64-lgpl-9.".to_owned(),
            checksums_asset: "checksums.sha256".to_owned(),
        };
        let pinned = Archive {
            url: "https://dl.test/pinned.zip".to_owned(),
            sha256: "00".to_owned(),
            size: 1,
            kind: ArchiveKind::Zip,
            members: vec!["old/bin/ffmpeg.exe".to_owned()],
        };
        let entry = Entry {
            platform: Platform {
                os: HostOs::Windows,
                arch: Architecture::X86_64,
            },
            version: "old".to_owned(),
            license: "L".to_owned(),
            archives: vec![pinned],
            latest: Some(latest.clone()),
        };
        (entry, latest)
    }

    fn listing_json(asset_names_and_sizes: &[(&str, u64)]) -> String {
        let assets: Vec<_> = asset_names_and_sizes
            .iter()
            .map(|(name, size)| {
                serde_json::json!({
                    "name": name, "size": size,
                    "browser_download_url": format!("https://dl.test/{name}")
                })
            })
            .collect();
        serde_json::json!({"published_at": "2026-12-11T14:03:28Z", "assets": assets}).to_string()
    }

    const RELEASE_ASSETS: [(&str, u64); 6] = [
        ("checksums.sha256", 1),
        ("ffmpeg-master-latest-win64-lgpl.zip", 50),
        ("ffmpeg-n9.1-latest-win64-lgpl-9.1.zip", 100),
        ("ffmpeg-n9.2-latest-win64-lgpl-shared-9.2.zip", 150),
        ("ffmpeg-n9.2-latest-win64-lgpl-9.2.zip", 200),
        ("ffmpeg-n9.2-latest-winarm64-lgpl-9.2.zip", 250),
    ];

    fn build_from(assets: &[(&str, u64)]) -> Result<Resolved, DownloadError> {
        let (entry, latest) = windows_entry();
        build_from_listing(
            &entry,
            &entry.archives[0],
            &latest,
            &listing_json(assets),
            |_| {
                Ok(format!(
                    "{HASH}  ffmpeg-n9.1-latest-win64-lgpl-9.1.zip\n\
                     {HASH}  ffmpeg-n9.2-latest-win64-lgpl-9.2.zip\n"
                ))
            },
        )
    }

    #[test]
    fn the_highest_release_line_wins_whatever_the_listing_order() {
        let mut assets = RELEASE_ASSETS;
        for _ in 0..2 {
            let resolved = build_from(&assets).unwrap();
            let archive = &resolved.entry.archives[0];
            assert_eq!(archive.size, 200);
            assert_eq!(
                archive.url,
                "https://dl.test/ffmpeg-n9.2-latest-win64-lgpl-9.2.zip"
            );
            assert_eq!(
                archive.members,
                ["ffmpeg-n9.2-latest-win64-lgpl-9.2/bin/ffmpeg.exe"]
            );
            assert_eq!(
                resolved.entry.version,
                "ffmpeg-n9.2-latest-20261211-g8776cb1c"
            );
            assets.reverse();
        }
    }

    #[test]
    fn builds_that_cannot_be_ordered_are_not_guessed() {
        let result = build_from(&[
            ("checksums.sha256", 1),
            ("ffmpeg-a-win64-lgpl-9.1.zip", 1),
            ("ffmpeg-b-win64-lgpl-9.1.zip", 1),
        ]);
        assert!(matches!(result, Err(DownloadError::Resolution { .. })));
    }

    #[test]
    fn a_listing_without_a_matching_build_or_checksum_asset_is_not_resolved() {
        for assets in [
            &[("checksums.sha256", 1)][..],
            &[("ffmpeg-n9.2-latest-win64-lgpl-9.2.zip", 1)][..],
        ] {
            assert!(matches!(
                build_from(assets),
                Err(DownloadError::Resolution { .. })
            ));
        }
    }

    #[test]
    fn label_combines_build_date_and_hash_prefix() {
        assert_eq!(
            build_label(
                "ffmpeg-n9.1-latest-win64-lgpl-9.1",
                "-win64-lgpl-9.",
                "2026-12-11T14:03:28Z",
                HASH
            ),
            "ffmpeg-n9.1-latest-20261211-g8776cb1c"
        );
    }

    #[test]
    fn members_move_under_the_new_build_directory() {
        assert_eq!(
            rebase_member("old-1/bin/ffmpeg", "new-2"),
            "new-2/bin/ffmpeg"
        );
        assert_eq!(rebase_member("ffmpeg", "new-2"), "ffmpeg");
    }
}
