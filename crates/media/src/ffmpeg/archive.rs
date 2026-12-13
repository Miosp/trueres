//! Unpacking the few executables we need from a downloaded archive.
//!
//! Only the requested members are written, always flat into the destination directory under
//! their file name, so a hostile archive can neither plant extra files nor escape the directory.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Component, Path};

use lzma_rust2::XzReader;
use zip::ZipArchive;
use zip::result::ZipError;

use crate::ffmpeg::manifest::ArchiveKind;

/// A real ffmpeg binary is ~150 MB; this stops a decompression bomb long before disk fills.
const MAX_MEMBER_BYTES: u64 = 1 << 30;
/// Largest LZMA2 dictionary the decoder may allocate. The pinned Linux builds use a 256 MiB
/// dictionary (more than any xz preset), so the limit leaves headroom for the next one.
const XZ_MEMORY_LIMIT_KIB: u32 = 1024 * 1024;
const ARCHIVE_PATH_SEPARATOR: char = '/';
#[cfg(unix)]
const EXECUTABLE_MODE: u32 = 0o755;

#[derive(Debug, thiserror::Error)]
pub enum ArchiveError {
    #[error("archive I/O failed: {0}")]
    Io(#[from] io::Error),
    #[error("invalid zip archive: {0}")]
    Zip(#[from] ZipError),
    #[error("archive entry has an unsafe path: {0}")]
    UnsafeEntryPath(String),
    #[error("archive does not contain {0}")]
    MemberMissing(String),
    #[error("archive member {0} is implausibly large")]
    MemberTooLarge(String),
    #[error("archive member {0} is a symbolic link, not a file")]
    MemberIsSymlink(String),
}

/// Extracts `members` (archive-internal paths) into `destination`, which must exist.
pub(crate) fn extract_members(
    archive: &Path,
    kind: ArchiveKind,
    members: &[String],
    destination: &Path,
) -> Result<(), ArchiveError> {
    let file = BufReader::new(File::open(archive)?);
    match kind {
        ArchiveKind::Zip => extract_zip(file, members, destination),
        ArchiveKind::TarXz => extract_tar(
            XzReader::new_mem_limit(file, false, XZ_MEMORY_LIMIT_KIB),
            members,
            destination,
        ),
    }
}

fn extract_zip(
    source: impl Read + io::Seek,
    members: &[String],
    destination: &Path,
) -> Result<(), ArchiveError> {
    let mut zip = ZipArchive::new(source)?;
    let mut remaining = MemberSet::new(members);
    for index in 0..zip.len() {
        if remaining.is_empty() {
            break;
        }
        let mut entry = zip.by_index(index)?;
        let name = safe_entry_name(&entry.name()?)?;
        if !entry.is_dir()
            && let Some(member) = remaining.take(&name)
        {
            if entry.is_symlink() {
                return Err(ArchiveError::MemberIsSymlink(member));
            }
            write_member(&mut entry, &member, destination)?;
        }
    }
    remaining.require_empty()
}

fn extract_tar(
    source: impl Read,
    members: &[String],
    destination: &Path,
) -> Result<(), ArchiveError> {
    let mut remaining = MemberSet::new(members);
    for entry in tar::Archive::new(source).entries()? {
        if remaining.is_empty() {
            break;
        }
        let mut entry = entry?;
        let name = safe_entry_name(&entry.path()?.to_string_lossy())?;
        if entry.header().entry_type().is_file()
            && let Some(member) = remaining.take(&name)
        {
            write_member(&mut entry, &member, destination)?;
        }
    }
    remaining.require_empty()
}

/// Returns the entry name normalized to forward slashes, rejecting anything that could
/// point outside the extraction directory.
fn safe_entry_name(raw_name: &str) -> Result<String, ArchiveError> {
    let unsafe_path = || ArchiveError::UnsafeEntryPath(raw_name.to_owned());
    if raw_name.contains('\\') {
        return Err(unsafe_path());
    }
    let parts = Path::new(raw_name)
        .components()
        .filter(|component| !matches!(component, Component::CurDir))
        .map(|component| match component {
            Component::Normal(part) => part.to_str().ok_or_else(unsafe_path),
            _ => Err(unsafe_path()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(parts.join(&ARCHIVE_PATH_SEPARATOR.to_string()))
}

/// The members still to be found, matched by exact normalized path.
struct MemberSet(BTreeSet<String>);

impl MemberSet {
    fn new(members: &[String]) -> Self {
        Self(members.iter().cloned().collect())
    }

    fn take(&mut self, name: &str) -> Option<String> {
        self.0.take(name)
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn require_empty(self) -> Result<(), ArchiveError> {
        self.0
            .into_iter()
            .next()
            .map_or(Ok(()), |missing| Err(ArchiveError::MemberMissing(missing)))
    }
}

fn write_member(
    source: &mut impl Read,
    member: &str,
    destination: &Path,
) -> Result<(), ArchiveError> {
    let file_name = member
        .rsplit(ARCHIVE_PATH_SEPARATOR)
        .next()
        .unwrap_or(member);
    let target = destination.join(file_name);
    let mut output = File::create(&target)?;
    let copied = io::copy(&mut source.take(MAX_MEMBER_BYTES + 1), &mut output)?;
    if copied > MAX_MEMBER_BYTES {
        return Err(ArchiveError::MemberTooLarge(member.to_owned()));
    }
    mark_executable(&target)?;
    Ok(())
}

#[cfg(unix)]
fn mark_executable(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(EXECUTABLE_MODE))
}

#[cfg(not(unix))]
fn mark_executable(_path: &Path) -> io::Result<()> {
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Write;

    use super::*;
    use crate::ffmpeg::test_support::{ScratchDir, scratch_dir};

    const OUTPUT_DIRECTORY: &str = "out";
    const FFMPEG_MEMBER: &str = "build-1/bin/ffmpeg";
    const FFPROBE_MEMBER: &str = "build-1/bin/ffprobe";

    fn wanted_members() -> Vec<String> {
        vec![FFMPEG_MEMBER.to_owned(), FFPROBE_MEMBER.to_owned()]
    }

    pub(crate) fn zip_bytes(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (name, contents) in files {
            writer.start_file(*name, options).unwrap();
            writer.write_all(contents).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    fn tar_bytes(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut builder = tar::Builder::new(Vec::new());
        for (name, contents) in files {
            let mut header = tar::Header::new_gnu();
            header.as_old_mut().name[..name.len()].copy_from_slice(name.as_bytes());
            header.set_size(contents.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder.append(&header, *contents).unwrap();
        }
        builder.into_inner().unwrap()
    }

    pub(crate) fn tar_xz_bytes(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = lzma_rust2::XzWriter::new(Vec::new(), lzma_rust2::XzOptions::default())
            .expect("xz writer");
        writer.write_all(&tar_bytes(files)).unwrap();
        writer.finish().unwrap()
    }

    fn extract(
        kind: ArchiveKind,
        bytes: &[u8],
        members: &[String],
    ) -> (ScratchDir, Result<(), ArchiveError>) {
        let directory = scratch_dir("archive");
        let archive = directory.join("input");
        std::fs::write(&archive, bytes).unwrap();
        let output = directory.join(OUTPUT_DIRECTORY);
        std::fs::create_dir(&output).unwrap();
        let result = extract_members(&archive, kind, members, &output);
        (directory, result)
    }

    fn file_names(directory: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    const ARCHIVE_FILES: [(&str, &[u8]); 4] = [
        ("build-1/LICENSE.txt", b"license"),
        (FFMPEG_MEMBER, b"ffmpeg-bytes"),
        ("build-1/bin/ffplay", b"ffplay-bytes"),
        (FFPROBE_MEMBER, b"ffprobe-bytes"),
    ];

    fn assert_only_the_two_tools_extracted(output: &Path) {
        assert_eq!(file_names(output), ["ffmpeg", "ffprobe"]);
        assert_eq!(
            std::fs::read(output.join("ffmpeg")).unwrap(),
            b"ffmpeg-bytes"
        );
        assert_eq!(
            std::fs::read(output.join("ffprobe")).unwrap(),
            b"ffprobe-bytes"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(output.join("ffmpeg"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, EXECUTABLE_MODE);
        }
    }

    #[test]
    fn zip_extracts_only_the_requested_members() {
        let (directory, result) = extract(
            ArchiveKind::Zip,
            &zip_bytes(&ARCHIVE_FILES),
            &wanted_members(),
        );
        result.unwrap();
        assert_only_the_two_tools_extracted(&directory.join(OUTPUT_DIRECTORY));
    }

    #[test]
    fn tar_xz_extracts_only_the_requested_members() {
        let (directory, result) = extract(
            ArchiveKind::TarXz,
            &tar_xz_bytes(&ARCHIVE_FILES),
            &wanted_members(),
        );
        result.unwrap();
        assert_only_the_two_tools_extracted(&directory.join(OUTPUT_DIRECTORY));
    }

    #[test]
    fn missing_member_is_reported() {
        let only_ffmpeg = [(FFMPEG_MEMBER, b"x".as_slice())];
        for (kind, bytes) in [
            (ArchiveKind::Zip, zip_bytes(&only_ffmpeg)),
            (ArchiveKind::TarXz, tar_xz_bytes(&only_ffmpeg)),
        ] {
            let (_, result) = extract(kind, &bytes, &wanted_members());
            assert!(
                matches!(result, Err(ArchiveError::MemberMissing(ref m)) if m == FFPROBE_MEMBER),
                "{kind:?}: {result:?}"
            );
        }
    }

    #[test]
    fn entries_escaping_the_directory_are_rejected() {
        for evil in ["../evil", "build-1/../../evil", "/etc/evil", "a\\b"] {
            let files = [(FFMPEG_MEMBER, b"x".as_slice()), (evil, b"y".as_slice())];
            for (kind, bytes) in [
                (ArchiveKind::Zip, zip_bytes(&files)),
                (ArchiveKind::TarXz, tar_xz_bytes(&files)),
            ] {
                let (directory, result) = extract(kind, &bytes, &wanted_members());
                assert!(
                    matches!(result, Err(ArchiveError::UnsafeEntryPath(_))),
                    "{evil} {kind:?}: {result:?}"
                );
                assert!(!directory.join("evil").exists());
            }
        }
    }

    #[test]
    fn zip_symlink_named_like_a_member_is_rejected() {
        let mut writer = zip::ZipWriter::new(io::Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default();
        writer
            .add_symlink(FFMPEG_MEMBER, "/etc/passwd", options)
            .unwrap();
        writer.start_file(FFPROBE_MEMBER, options).unwrap();
        writer.write_all(b"ffprobe-bytes").unwrap();
        let bytes = writer.finish().unwrap().into_inner();

        let (directory, result) = extract(ArchiveKind::Zip, &bytes, &wanted_members());

        assert!(
            matches!(result, Err(ArchiveError::MemberIsSymlink(ref m)) if m == FFMPEG_MEMBER),
            "{result:?}"
        );
        assert!(!directory.join(OUTPUT_DIRECTORY).join("ffmpeg").exists());
    }

    #[test]
    fn entry_names_are_normalized_before_matching() {
        assert_eq!(safe_entry_name("./a/./b").unwrap(), "a/b");
        assert!(safe_entry_name("a/../b").is_err());
    }
}
