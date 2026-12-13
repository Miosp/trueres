//! Download, verification and install flow against a local HTTP server on 127.0.0.1, plus
//! ignored tests that fetch the real Linux build.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::net::{TcpListener, TcpStream};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

use sha2::{Digest, Sha256};
use trures_media::ffmpeg::FfmpegError;
use trures_media::ffmpeg::download::{
    Controls, DownloadError, InstallOutcome, Installation, Progress, install_with, installed,
};
use trures_media::ffmpeg::locate::{FfmpegVersion, HostOs, Tools};
use trures_media::ffmpeg::manifest::{
    Architecture, Archive, ArchiveKind, Entry, LatestRelease, Manifest, Platform,
};
use trures_media::ffmpeg::resolve::{Provenance, resolve};

const FFMPEG_BYTES: &[u8] = b"fake ffmpeg executable";
const FFPROBE_BYTES: &[u8] = b"fake ffprobe executable";
const OVERSIZED_BODY_BYTES: usize = 2 << 20;
const VERSION_DIRECTORY: &str = "n9.1-test";

enum Route {
    Body(Vec<u8>),
    Redirect(&'static str),
    /// A body streamed until the connection closes, with no `Content-Length`.
    UnsizedBody(Vec<u8>),
}

struct TestServer {
    base_url: String,
    user_agents: Arc<Mutex<Vec<String>>>,
}

fn serve(routes: HashMap<&'static str, Route>) -> TestServer {
    serve_with_base_url(|_| routes)
}

/// For routes whose bodies mention the server's own address.
fn serve_with_base_url(routes: impl FnOnce(&str) -> HashMap<&'static str, Route>) -> TestServer {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let routes = routes(&base_url);
    let user_agents = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&user_agents);
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            handle_connection(stream, &routes, &recorded);
        }
    });
    TestServer {
        base_url,
        user_agents,
    }
}

fn handle_connection(
    mut stream: TcpStream,
    routes: &HashMap<&'static str, Route>,
    user_agents: &Mutex<Vec<String>>,
) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut request_line = String::new();
    reader.read_line(&mut request_line).unwrap();
    let path = request_line.split_whitespace().nth(1).unwrap_or("/");
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).unwrap();
        if header.trim().is_empty() {
            break;
        }
        if let Some(agent) = header.strip_prefix("User-Agent: ") {
            user_agents.lock().unwrap().push(agent.trim().to_owned());
        }
    }
    let _ = match routes.get(path) {
        Some(Route::Body(body)) => write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .and_then(|()| stream.write_all(body)),
        Some(Route::UnsizedBody(body)) => {
            write!(stream, "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
                .and_then(|()| stream.write_all(body))
        }
        Some(Route::Redirect(target)) => write!(
            stream,
            "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        ),
        None => write!(
            stream,
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        ),
    };
}

fn zip_of(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, contents) in files {
        writer.start_file(*name, options).unwrap();
        writer.write_all(contents).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn tar_xz_of(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut builder = tar::Builder::new(Vec::new());
    for (name, contents) in files {
        let mut header = tar::Header::new_gnu();
        header.set_path(name).unwrap();
        header.set_size(contents.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        builder.append(&header, *contents).unwrap();
    }
    let mut writer =
        lzma_rust2::XzWriter::new(Vec::new(), lzma_rust2::XzOptions::default()).unwrap();
    writer.write_all(&builder.into_inner().unwrap()).unwrap();
    writer.finish().unwrap()
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn archive(url: String, kind: ArchiveKind, bytes: &[u8], members: &[&str]) -> Archive {
    Archive {
        url,
        sha256: sha256_hex(bytes),
        size: bytes.len() as u64,
        kind,
        members: members.iter().map(|member| (*member).to_owned()).collect(),
    }
}

fn entry(archives: Vec<Archive>) -> Entry {
    Entry {
        platform: Platform {
            os: HostOs::Linux,
            arch: Architecture::X86_64,
        },
        version: VERSION_DIRECTORY.to_owned(),
        license: "test".to_owned(),
        archives,
        latest: None,
    }
}

/// A store directory that does not exist yet and is removed, with anything in it, on drop.
struct ScratchRoot {
    root: PathBuf,
    _parent: tempfile::TempDir,
}

impl Deref for ScratchRoot {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.root
    }
}

impl AsRef<Path> for ScratchRoot {
    fn as_ref(&self) -> &Path {
        &self.root
    }
}

fn scratch_root(label: &str) -> ScratchRoot {
    let parent = tempfile::Builder::new()
        .prefix(&format!("trures-download-{label}-"))
        .tempdir()
        .expect("create scratch dir");
    ScratchRoot {
        root: parent.path().join("store"),
        _parent: parent,
    }
}

fn accept_present_tools(directory: &Path) -> Result<Tools, FfmpegError> {
    let tools = Tools {
        ffmpeg: directory.join("ffmpeg"),
        ffprobe: directory.join("ffprobe"),
        version: FfmpegVersion::Release { major: 9, minor: 1 },
    };
    if tools.ffmpeg.is_file() && tools.ffprobe.is_file() {
        Ok(tools)
    } else {
        Err(FfmpegError::NotFound {
            searched: vec![directory.to_path_buf()],
        })
    }
}

fn run_install(
    entry: &Entry,
    root: &Path,
    should_cancel: &dyn Fn() -> bool,
    validate: impl Fn(&Path) -> Result<Tools, FfmpegError>,
) -> (Result<Installation, DownloadError>, Vec<Progress>) {
    let mut reports = Vec::new();
    let mut on_progress = |progress| reports.push(progress);
    let result = install_with(
        entry,
        root,
        &mut Controls {
            should_cancel,
            on_progress: &mut on_progress,
        },
        validate,
    );
    (result, reports)
}

fn directory_is_empty_or_missing(root: &Path) -> bool {
    std::fs::read_dir(root).map_or(true, |mut entries| entries.next().is_none())
}

fn never_cancel() -> bool {
    false
}

#[test]
fn installs_tools_from_two_archives_through_a_redirect() {
    let tar_xz = tar_xz_of(&[
        ("pkg/bin/ffmpeg", FFMPEG_BYTES),
        ("pkg/bin/ffplay", b"skipped"),
    ]);
    let zip = zip_of(&[("ffprobe", FFPROBE_BYTES), ("README", b"skipped")]);
    let server = serve(HashMap::from([
        ("/old-location", Route::Redirect("/ffmpeg.tar.xz")),
        ("/ffmpeg.tar.xz", Route::Body(tar_xz.clone())),
        ("/ffprobe.zip", Route::Body(zip.clone())),
    ]));
    let entry = entry(vec![
        archive(
            format!("{}/old-location", server.base_url),
            ArchiveKind::TarXz,
            &tar_xz,
            &["pkg/bin/ffmpeg"],
        ),
        archive(
            format!("{}/ffprobe.zip", server.base_url),
            ArchiveKind::Zip,
            &zip,
            &["ffprobe"],
        ),
    ]);
    let root = scratch_root("ok");

    let (result, reports) = run_install(&entry, &root, &never_cancel, accept_present_tools);

    let installed = root.join(VERSION_DIRECTORY);
    let installation = result.unwrap();
    assert_eq!(installation.outcome, InstallOutcome::Downloaded);
    let tools = installation.tools;
    assert_eq!(tools.ffmpeg, installed.join("ffmpeg"));
    assert_eq!(std::fs::read(&tools.ffmpeg).unwrap(), FFMPEG_BYTES);
    assert_eq!(std::fs::read(&tools.ffprobe).unwrap(), FFPROBE_BYTES);
    let mut names: Vec<_> = std::fs::read_dir(&installed)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(names, ["ffmpeg", "ffprobe"]);
    assert_eq!(
        std::fs::read_dir(&root).unwrap().count(),
        1,
        "no staging left"
    );

    let last = reports.last().unwrap();
    assert_eq!(last.bytes_done, last.bytes_total);
    assert_eq!(last.bytes_total, entry.total_size());
    assert!(
        reports
            .windows(2)
            .all(|pair| pair[0].bytes_done <= pair[1].bytes_done)
    );
    assert!(
        server
            .user_agents
            .lock()
            .unwrap()
            .iter()
            .all(|agent| agent == "trures")
    );
}

#[test]
fn tampered_body_is_rejected_and_nothing_is_installed() {
    let genuine = zip_of(&[("ffmpeg", FFMPEG_BYTES), ("ffprobe", FFPROBE_BYTES)]);
    let mut tampered = genuine.clone();
    let last = tampered.len() / 2;
    tampered[last] ^= 0xff;
    let server = serve(HashMap::from([("/a.zip", Route::Body(tampered))]));
    let entry = entry(vec![archive(
        format!("{}/a.zip", server.base_url),
        ArchiveKind::Zip,
        &genuine,
        &["ffmpeg", "ffprobe"],
    )]);
    let root = scratch_root("tampered");

    let (result, _) = run_install(&entry, &root, &never_cancel, accept_present_tools);

    assert!(matches!(
        result,
        Err(DownloadError::ChecksumMismatch { .. })
    ));
    assert!(directory_is_empty_or_missing(&root));
}

#[test]
fn bodies_larger_than_the_manifest_size_are_refused() {
    let declared = zip_of(&[("ffmpeg", b"x"), ("ffprobe", b"y")]);
    let huge = vec![0u8; OVERSIZED_BODY_BYTES];
    for (label, route) in [
        ("sized", Route::Body(huge.clone())),
        ("unsized", Route::UnsizedBody(huge.clone())),
    ] {
        let server = serve(HashMap::from([("/a.zip", route)]));
        let entry = entry(vec![archive(
            format!("{}/a.zip", server.base_url),
            ArchiveKind::Zip,
            &declared,
            &["ffmpeg", "ffprobe"],
        )]);
        let root = scratch_root(label);

        let (result, _) = run_install(&entry, &root, &never_cancel, accept_present_tools);

        assert!(
            matches!(result, Err(DownloadError::TooLarge { .. })),
            "{label}"
        );
        assert!(directory_is_empty_or_missing(&root), "{label}");
    }
}

#[test]
fn cancellation_stops_the_download_and_cleans_up() {
    let bytes = zip_of(&[("ffmpeg", FFMPEG_BYTES), ("ffprobe", FFPROBE_BYTES)]);
    let server = serve(HashMap::from([("/a.zip", Route::Body(bytes.clone()))]));
    let entry = entry(vec![archive(
        format!("{}/a.zip", server.base_url),
        ArchiveKind::Zip,
        &bytes,
        &["ffmpeg", "ffprobe"],
    )]);
    let root = scratch_root("cancel");

    let (result, _) = run_install(&entry, &root, &|| true, accept_present_tools);

    assert!(matches!(result, Err(DownloadError::Cancelled)));
    assert!(directory_is_empty_or_missing(&root));
}

#[test]
fn failed_validation_installs_nothing_and_keeps_a_previous_install() {
    let bytes = zip_of(&[("ffmpeg", FFMPEG_BYTES), ("ffprobe", FFPROBE_BYTES)]);
    let server = serve(HashMap::from([("/a.zip", Route::Body(bytes.clone()))]));
    let entry = entry(vec![archive(
        format!("{}/a.zip", server.base_url),
        ArchiveKind::Zip,
        &bytes,
        &["ffmpeg", "ffprobe"],
    )]);
    let root = scratch_root("validation");
    let previous = root.join(VERSION_DIRECTORY);
    std::fs::create_dir_all(&previous).unwrap();
    std::fs::write(previous.join("ffmpeg"), b"previous").unwrap();

    let (result, _) = run_install(&entry, &root, &never_cancel, |_| {
        Err(FfmpegError::TooOld {
            found: "1.0".to_owned(),
        })
    });

    assert!(matches!(result, Err(DownloadError::Validation(_))));
    assert_eq!(std::fs::read(previous.join("ffmpeg")).unwrap(), b"previous");
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
}

#[test]
fn http_error_status_is_a_request_error() {
    let server = serve(HashMap::new());
    let bytes = zip_of(&[("ffmpeg", b"x")]);
    let entry = entry(vec![archive(
        format!("{}/missing.zip", server.base_url),
        ArchiveKind::Zip,
        &bytes,
        &["ffmpeg"],
    )]);
    let root = scratch_root("status");

    let (result, _) = run_install(&entry, &root, &never_cancel, accept_present_tools);

    assert!(matches!(result, Err(DownloadError::Request { .. })));
}

fn zip_with_both_tools(directory_prefix: &str) -> Vec<u8> {
    zip_of(&[
        (&format!("{directory_prefix}ffmpeg"), FFMPEG_BYTES),
        (&format!("{directory_prefix}ffprobe"), FFPROBE_BYTES),
    ])
}

fn write_tool_files(directory: &Path, contents: &[u8]) {
    std::fs::create_dir_all(directory).unwrap();
    for tool in ["ffmpeg", "ffprobe"] {
        std::fs::write(directory.join(tool), contents).unwrap();
    }
}

#[test]
fn a_working_install_short_circuits_the_download() {
    let server = serve(HashMap::new());
    let bytes = zip_of(&[("ffmpeg", b"x")]);
    let entry = entry(vec![archive(
        format!("{}/never-requested.zip", server.base_url),
        ArchiveKind::Zip,
        &bytes,
        &["ffmpeg"],
    )]);
    let root = scratch_root("already");
    write_tool_files(&root.join(VERSION_DIRECTORY), b"existing");

    let (result, reports) = run_install(&entry, &root, &never_cancel, accept_present_tools);

    let installation = result.unwrap();
    assert_eq!(installation.outcome, InstallOutcome::AlreadyInstalled);
    assert_eq!(
        installation.tools.ffmpeg,
        root.join(VERSION_DIRECTORY).join("ffmpeg")
    );
    assert!(reports.is_empty());
    assert!(
        server.user_agents.lock().unwrap().is_empty(),
        "no request made"
    );
    assert!(
        installed(&entry, &root).is_none(),
        "the real validation cannot run the fake tools"
    );
}

#[test]
fn a_broken_previous_install_is_replaced_by_the_download() {
    let bytes = zip_with_both_tools("");
    let server = serve(HashMap::from([("/a.zip", Route::Body(bytes.clone()))]));
    let entry = entry(vec![archive(
        format!("{}/a.zip", server.base_url),
        ArchiveKind::Zip,
        &bytes,
        &["ffmpeg", "ffprobe"],
    )]);
    let root = scratch_root("replace");
    let previous = root.join(VERSION_DIRECTORY);
    std::fs::create_dir_all(&previous).unwrap();
    std::fs::write(previous.join("ffmpeg"), b"previous").unwrap();
    std::fs::write(previous.join("leftover"), b"previous").unwrap();

    let (result, _) = run_install(&entry, &root, &never_cancel, accept_present_tools);

    assert_eq!(result.unwrap().outcome, InstallOutcome::Downloaded);
    assert_eq!(
        std::fs::read(previous.join("ffmpeg")).unwrap(),
        FFMPEG_BYTES
    );
    assert!(!previous.join("leftover").exists());
    assert_eq!(
        std::fs::read_dir(&root).unwrap().count(),
        1,
        "no displaced copy left"
    );
}

#[test]
fn fresh_staging_directories_survive_an_install() {
    let bytes = zip_with_both_tools("");
    let server = serve(HashMap::from([("/a.zip", Route::Body(bytes.clone()))]));
    let entry = entry(vec![archive(
        format!("{}/a.zip", server.base_url),
        ArchiveKind::Zip,
        &bytes,
        &["ffmpeg", "ffprobe"],
    )]);
    let root = scratch_root("fresh-staging");
    let concurrent = root.join(".staging-concurrent");
    std::fs::create_dir_all(&concurrent).unwrap();

    let (result, _) = run_install(&entry, &root, &never_cancel, accept_present_tools);

    result.unwrap();
    assert!(concurrent.is_dir());
}

#[cfg(unix)]
#[test]
fn abandoned_staging_directories_are_swept_before_an_install() {
    const TWO_DAYS_SECONDS: u64 = 2 * 24 * 60 * 60;
    let bytes = zip_with_both_tools("");
    let server = serve(HashMap::from([("/a.zip", Route::Body(bytes.clone()))]));
    let entry = entry(vec![archive(
        format!("{}/a.zip", server.base_url),
        ArchiveKind::Zip,
        &bytes,
        &["ffmpeg", "ffprobe"],
    )]);
    let root = scratch_root("stale-staging");
    let abandoned = root.join(".staging-abandoned");
    std::fs::create_dir_all(&abandoned).unwrap();
    std::fs::File::open(&abandoned)
        .unwrap()
        .set_modified(
            std::time::SystemTime::now() - std::time::Duration::from_secs(TWO_DAYS_SECONDS),
        )
        .unwrap();

    let (result, _) = run_install(&entry, &root, &never_cancel, accept_present_tools);

    result.unwrap();
    assert!(!abandoned.exists());
}

#[test]
fn version_names_that_could_escape_the_store_are_refused_before_any_work() {
    let bytes = zip_of(&[("ffmpeg", b"x")]);
    let mut entry = entry(vec![archive(
        "http://127.0.0.1:1/unused.zip".to_owned(),
        ArchiveKind::Zip,
        &bytes,
        &["ffmpeg"],
    )]);
    let root = scratch_root("bad-version");
    for version in ["../escape", "a/b", ".staging-x"] {
        version.clone_into(&mut entry.version);
        let (result, _) = run_install(&entry, &root, &never_cancel, accept_present_tools);
        assert!(
            matches!(result, Err(DownloadError::InvalidVersion(_))),
            "{version}"
        );
    }
    assert!(directory_is_empty_or_missing(&root));
}

const LATEST_BUILD_DIRECTORY: &str = "ffmpeg-n9.1-latest-test-lgpl-9.1";
const LATEST_ASSET_PATH: &str = "/ffmpeg-n9.1-latest-test-lgpl-9.1.zip";
const PUBLISHED_AT: &str = "2026-12-11T14:03:28Z";

/// A publisher whose pinned asset is gone but whose latest release is served locally.
struct PublisherFixture {
    server: TestServer,
    entry: Entry,
    latest_archive: Vec<u8>,
}

fn publisher_without_pinned_asset(
    checksums: impl FnOnce(&str, &[u8]) -> String,
) -> PublisherFixture {
    let latest_archive = zip_with_both_tools(&format!("{LATEST_BUILD_DIRECTORY}/bin/"));
    let served_archive = latest_archive.clone();
    let server = serve_with_base_url(|base_url| {
        let asset_name = LATEST_ASSET_PATH.trim_start_matches('/');
        let listing = serde_json::json!({
            "published_at": PUBLISHED_AT,
            "assets": [
                {"name": "checksums.sha256", "size": 1,
                 "browser_download_url": format!("{base_url}/checksums.sha256")},
                {"name": "ffmpeg-n9.1-latest-test-lgpl-shared-9.1.zip", "size": 1,
                 "browser_download_url": format!("{base_url}/decoy.zip")},
                {"name": asset_name, "size": served_archive.len(),
                 "browser_download_url": format!("{base_url}{LATEST_ASSET_PATH}")},
            ]
        });
        HashMap::from([
            ("/release", Route::Body(listing.to_string().into_bytes())),
            (
                "/checksums.sha256",
                Route::Body(checksums(asset_name, &served_archive).into_bytes()),
            ),
            (LATEST_ASSET_PATH, Route::Body(served_archive.clone())),
        ])
    });
    let gone = zip_of(&[("old/bin/ffmpeg", b"x"), ("old/bin/ffprobe", b"y")]);
    let mut entry = entry(vec![archive(
        format!("{}/pruned.zip", server.base_url),
        ArchiveKind::Zip,
        &gone,
        &["old/bin/ffmpeg", "old/bin/ffprobe"],
    )]);
    entry.latest = Some(LatestRelease {
        release_url: format!("{}/release", server.base_url),
        asset_infix: "-test-lgpl-9.".to_owned(),
        checksums_asset: "checksums.sha256".to_owned(),
    });
    PublisherFixture {
        server,
        entry,
        latest_archive,
    }
}

fn checksum_list(asset_name: &str, archive: &[u8]) -> String {
    format!("{}  {asset_name}\n", sha256_hex(archive))
}

#[test]
fn a_removed_pinned_asset_falls_back_to_the_publisher_latest_release() {
    let fixture = publisher_without_pinned_asset(checksum_list);

    let resolved = resolve(&fixture.entry).unwrap();

    assert_eq!(
        resolved.provenance,
        Provenance::PublisherChecksum {
            checksums_url: format!("{}/checksums.sha256", fixture.server.base_url)
        }
    );
    let archive = &resolved.entry.archives[0];
    assert_eq!(
        archive.url,
        format!("{}{LATEST_ASSET_PATH}", fixture.server.base_url)
    );
    assert_eq!(archive.sha256, sha256_hex(&fixture.latest_archive));
    assert_eq!(archive.size, fixture.latest_archive.len() as u64);
    assert_eq!(
        archive.members,
        [
            format!("{LATEST_BUILD_DIRECTORY}/bin/ffmpeg"),
            format!("{LATEST_BUILD_DIRECTORY}/bin/ffprobe")
        ]
    );
    assert_eq!(
        resolved.entry.version,
        format!("ffmpeg-n9.1-latest-20261211-g{}", &archive.sha256[..8])
    );

    let root = scratch_root("fallback");
    let (result, _) = run_install(&resolved.entry, &root, &never_cancel, accept_present_tools);
    let tools = result.unwrap().tools;
    assert_eq!(
        tools.ffmpeg,
        root.join(&resolved.entry.version).join("ffmpeg")
    );
    assert_eq!(std::fs::read(&tools.ffprobe).unwrap(), FFPROBE_BYTES);
}

#[test]
fn a_fallback_whose_checksum_does_not_match_is_refused_at_download() {
    let fixture = publisher_without_pinned_asset(|asset_name, _| {
        checksum_list(asset_name, b"different bytes")
    });
    let resolved = resolve(&fixture.entry).unwrap();
    let root = scratch_root("fallback-mismatch");

    let (result, _) = run_install(&resolved.entry, &root, &never_cancel, accept_present_tools);

    assert!(matches!(
        result,
        Err(DownloadError::ChecksumMismatch { .. })
    ));
    assert!(directory_is_empty_or_missing(&root));
}

#[test]
fn a_fallback_missing_from_the_checksum_list_is_not_resolved() {
    let fixture = publisher_without_pinned_asset(|_, _| checksum_list("other.zip", b"x"));

    assert!(matches!(
        resolve(&fixture.entry),
        Err(DownloadError::Resolution { .. })
    ));
}

#[test]
fn an_available_pinned_asset_is_used_without_consulting_the_publisher() {
    let mut fixture = publisher_without_pinned_asset(checksum_list);
    let pinned_bytes = zip_of(&[("ffmpeg", b"x")]);
    let present = serve(HashMap::from([(
        "/pinned.zip",
        Route::Body(pinned_bytes.clone()),
    )]));
    fixture.entry.archives[0].url = format!("{}/pinned.zip", present.base_url);
    fixture.entry.latest.as_mut().unwrap().release_url =
        format!("{}/unreachable", present.base_url);

    let resolved = resolve(&fixture.entry).unwrap();

    assert_eq!(resolved.provenance, Provenance::Pinned);
    assert_eq!(resolved.entry, fixture.entry);
}

/// Downloads the real pinned Linux x64 build (about 58 MB) and runs `ffmpeg -version`.
#[test]
#[ignore = "downloads a large archive from the internet"]
fn real_linux_x64_build_downloads_and_runs() {
    let entry = Manifest::built_in()
        .entry_for(Platform {
            os: HostOs::Linux,
            arch: Architecture::X86_64,
        })
        .unwrap();
    let root = scratch_root("real");

    let mut on_progress = |_: Progress| {};
    let tools = trures_media::ffmpeg::download::install(
        entry,
        &root,
        &mut Controls {
            should_cancel: &never_cancel,
            on_progress: &mut on_progress,
        },
    )
    .unwrap()
    .tools;

    assert_eq!(tools.ffmpeg, root.join(&entry.version).join("ffmpeg"));
    assert!(matches!(
        tools.version,
        FfmpegVersion::Release { major: 9, .. }
    ));
    let output = std::process::Command::new(&tools.ffprobe)
        .arg("-version")
        .output()
        .unwrap();
    assert!(output.status.success());
}

/// Pretends the pinned Linux x64 asset was pruned, so the build comes from the publisher's
/// latest release (about 58 MB), and runs `ffprobe -version` from it.
#[test]
#[ignore = "downloads a large archive from the internet"]
fn real_linux_x64_fallback_resolves_downloads_and_runs() {
    let mut entry = Manifest::built_in()
        .entry_for(Platform {
            os: HostOs::Linux,
            arch: Architecture::X86_64,
        })
        .unwrap()
        .clone();
    entry.archives[0].url = entry.archives[0]
        .url
        .replace("autobuild-2026-12-10-15-30", "autobuild-1999-01-01-00-00");
    let root = scratch_root("real-fallback");

    let resolved = resolve(&entry).unwrap();
    assert!(matches!(
        resolved.provenance,
        Provenance::PublisherChecksum { .. }
    ));
    let mut on_progress = |_: Progress| {};
    let tools = trures_media::ffmpeg::download::install(
        &resolved.entry,
        &root,
        &mut Controls {
            should_cancel: &never_cancel,
            on_progress: &mut on_progress,
        },
    )
    .unwrap()
    .tools;

    assert!(matches!(
        tools.version,
        FfmpegVersion::Release { major: 9, .. }
    ));
    let output = std::process::Command::new(&tools.ffprobe)
        .arg("-version")
        .output()
        .unwrap();
    assert!(output.status.success());
}
