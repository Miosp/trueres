//! Finding and validating the `ffmpeg` / `ffprobe` executables.
//!
//! Resolution order: an explicit path (flag or environment variable) wins outright, then
//! `PATH`, then per-OS directories a GUI-launched process does not inherit in its `PATH`,
//! then copies this program downloaded earlier (newest first).
//! The search is a pure function of an environment snapshot and a filesystem probe, so tests
//! never touch the real system.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use crate::ffmpeg::process::{self, Control};
use crate::ffmpeg::{FfmpegError, store};

pub(crate) const ENV_OVERRIDE: &str = "TRURES_FFMPEG";
pub(crate) const MINIMUM_VERSION_LABEL: &str = "6.1";
const MINIMUM_VERSION: (u32, u32) = (6, 1);
const VERSION_CHECK_TIMEOUT: Duration = Duration::from_secs(10);

const FFMPEG_NAME: &str = "ffmpeg";
const FFPROBE_NAME: &str = "ffprobe";
const WINDOWS_EXE_SUFFIX: &str = ".exe";
const VERSION_LINE_PREFIX: &str = "ffmpeg version ";
/// Markers of builds made from a development checkout, whose version number says nothing.
const DEVELOPMENT_MARKERS: [&str; 2] = ["git", "N-"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HostOs {
    Windows,
    MacOs,
    Linux,
}

impl HostOs {
    pub const fn current() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else if cfg!(target_os = "macos") {
            Self::MacOs
        } else {
            Self::Linux
        }
    }

    fn executable_name(self, tool: &str) -> String {
        match self {
            Self::Windows => format!("{tool}{WINDOWS_EXE_SUFFIX}"),
            _ => tool.to_owned(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FfmpegVersion {
    Release {
        major: u32,
        minor: u32,
    },
    /// A build from a development checkout; treated as newer than any release.
    Development,
}

impl FfmpegVersion {
    fn is_supported(&self) -> bool {
        match self {
            Self::Release { major, minor } => (*major, *minor) >= MINIMUM_VERSION,
            Self::Development => true,
        }
    }
}

impl std::fmt::Display for FfmpegVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Release { major, minor } => write!(f, "{major}.{minor}"),
            Self::Development => f.write_str("git"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tools {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    pub version: FfmpegVersion,
}

/// Everything the search reads from the process environment.
#[derive(Debug, Clone, Default)]
pub struct Environment {
    pub path: Option<OsString>,
    pub explicit_override: Option<PathBuf>,
    pub home: Option<PathBuf>,
    pub local_app_data: Option<PathBuf>,
    pub user_profile: Option<PathBuf>,
    pub executable_dir: Option<PathBuf>,
    /// One directory per previously downloaded ffmpeg version, newest first.
    pub downloaded_directories: Vec<PathBuf>,
}

impl Environment {
    pub(crate) fn capture() -> Self {
        let var = std::env::var_os;
        Self {
            path: var("PATH"),
            explicit_override: var(ENV_OVERRIDE).filter(|v| !v.is_empty()).map(Into::into),
            home: var("HOME").map(Into::into),
            local_app_data: var("LOCALAPPDATA").map(Into::into),
            user_profile: var("USERPROFILE").map(Into::into),
            executable_dir: std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(Path::to_path_buf)),
            downloaded_directories: store::installed_directories(),
        }
    }
}

/// Directories to look in, in priority order, plus the explicit path if one was given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchPlan {
    pub os: HostOs,
    pub explicit: Option<PathBuf>,
    /// `PATH` followed by the per-OS extras; does not include downloaded copies.
    pub directories: Vec<PathBuf>,
    pub downloaded_directories: Vec<PathBuf>,
    explicit_is_flag: bool,
}

/// Where a located ffmpeg came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSource {
    CommandLineFlag,
    EnvironmentVariable,
    System,
    Downloaded,
}

impl std::fmt::Display for ToolSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::CommandLineFlag => "explicit (command-line flag)",
            Self::EnvironmentVariable => "explicit (environment variable)",
            Self::System => "system",
            Self::Downloaded => "downloaded",
        })
    }
}

impl SearchPlan {
    /// `explicit_flag` (a command-line option) takes precedence over the environment variable.
    pub fn new(os: HostOs, environment: &Environment, explicit_flag: Option<PathBuf>) -> Self {
        let path_directories = environment
            .path
            .iter()
            .flat_map(|path| std::env::split_paths(path))
            .filter(|dir| !dir.as_os_str().is_empty());
        let mut directories = Vec::new();
        for directory in path_directories.chain(extra_directories(os, environment)) {
            if !directories.contains(&directory) {
                directories.push(directory);
            }
        }
        Self {
            os,
            explicit_is_flag: explicit_flag.is_some(),
            explicit: explicit_flag.or_else(|| environment.explicit_override.clone()),
            directories,
            downloaded_directories: environment.downloaded_directories.clone(),
        }
    }

    fn search_directories(&self) -> impl Iterator<Item = &PathBuf> {
        self.directories.iter().chain(&self.downloaded_directories)
    }

    pub fn source_of(&self, ffmpeg: &Path) -> ToolSource {
        let is_downloaded = ffmpeg
            .parent()
            .is_some_and(|dir| self.downloaded_directories.iter().any(|d| d == dir));
        match (&self.explicit, self.explicit_is_flag) {
            (Some(_), true) => ToolSource::CommandLineFlag,
            (Some(_), false) => ToolSource::EnvironmentVariable,
            (None, _) if is_downloaded => ToolSource::Downloaded,
            (None, _) => ToolSource::System,
        }
    }

    /// Every directory that was or would be searched, in priority order.
    pub fn searched_locations(&self) -> Vec<PathBuf> {
        self.explicit.clone().map_or_else(
            || self.search_directories().cloned().collect(),
            |explicit| vec![explicit],
        )
    }

    fn candidates(&self, tool: &str) -> Vec<PathBuf> {
        let name = self.os.executable_name(tool);
        match &self.explicit {
            Some(explicit) if tool == FFMPEG_NAME => self.explicit_candidates(explicit, &name),
            _ => self
                .search_directories()
                .map(|dir| dir.join(&name))
                .collect(),
        }
    }

    /// What an explicit path may mean: the executable itself, the same without the `.exe` a
    /// Windows user tends to omit, or a directory that contains it.
    fn explicit_candidates(&self, explicit: &Path, executable_name: &str) -> Vec<PathBuf> {
        let with_exe_suffix = (self.os == HostOs::Windows).then(|| {
            let mut suffixed = explicit.as_os_str().to_owned();
            suffixed.push(WINDOWS_EXE_SUFFIX);
            PathBuf::from(suffixed)
        });
        std::iter::once(explicit.to_path_buf())
            .chain(with_exe_suffix)
            .chain(std::iter::once(explicit.join(executable_name)))
            .collect()
    }
}

/// Places a GUI-launched process does not get in its `PATH`.
pub(crate) fn extra_directories(os: HostOs, environment: &Environment) -> Vec<PathBuf> {
    let under = |base: &Option<PathBuf>, tail: &[&str]| {
        base.as_ref()
            .map(|base| tail.iter().fold(base.clone(), |dir, part| dir.join(part)))
    };
    match os {
        HostOs::Windows => [
            under(
                &environment.local_app_data,
                &["Microsoft", "WinGet", "Links"],
            ),
            under(&environment.user_profile, &["scoop", "shims"]),
            Some(PathBuf::from(r"C:\ProgramData\chocolatey\bin")),
            environment.executable_dir.clone(),
        ]
        .into_iter()
        .flatten()
        .collect(),
        HostOs::MacOs => ["/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin"]
            .map(PathBuf::from)
            .into(),
        HostOs::Linux => [
            Some(PathBuf::from("/usr/local/bin")),
            under(&environment.home, &[".local", "bin"]),
        ]
        .into_iter()
        .flatten()
        .collect(),
    }
}

/// Parses the version out of the first line of `ffmpeg -version`.
pub(crate) fn parse_version(version_output: &str) -> Result<FfmpegVersion, FfmpegError> {
    let unrecognized = || FfmpegError::UnrecognizedVersion(first_line(version_output));
    let token = version_output
        .lines()
        .next()
        .and_then(|line| line.strip_prefix(VERSION_LINE_PREFIX))
        .and_then(|rest| rest.split_whitespace().next())
        .ok_or_else(unrecognized)?;
    if DEVELOPMENT_MARKERS
        .iter()
        .any(|marker| token.contains(marker))
    {
        return Ok(FfmpegVersion::Development);
    }
    let (major_digits, after_major) = split_leading_digits(token.trim_start_matches(['n', 'N']));
    let major = major_digits.parse().map_err(|_| unrecognized())?;
    // A bare "8" (no minor) is a valid release label on some distributions.
    let minor = after_major
        .strip_prefix('.')
        .and_then(|rest| split_leading_digits(rest).0.parse().ok())
        .unwrap_or(0);
    Ok(FfmpegVersion::Release { major, minor })
}

fn split_leading_digits(text: &str) -> (&str, &str) {
    text.split_at(
        text.find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len()),
    )
}

fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or_default().to_owned()
}

/// Finds a validated `ffmpeg` + `ffprobe` pair.
///
/// `is_file` and `read_version` stand in for the filesystem and for running `ffmpeg -version`.
pub(crate) fn locate_with(
    plan: &SearchPlan,
    is_file: impl Fn(&Path) -> bool,
    read_version: impl Fn(&Path) -> Result<FfmpegVersion, FfmpegError>,
) -> Result<Tools, FfmpegError> {
    let mut first_rejection = None;
    for ffmpeg in plan
        .candidates(FFMPEG_NAME)
        .into_iter()
        .filter(|c| is_file(c))
    {
        match validate(&ffmpeg, &read_version) {
            Ok(version) => {
                let ffprobe = find_ffprobe(plan, &ffmpeg, &is_file).ok_or_else(|| {
                    FfmpegError::ProbeToolMissing {
                        ffmpeg: ffmpeg.clone(),
                    }
                })?;
                return Ok(Tools {
                    ffmpeg,
                    ffprobe,
                    version,
                });
            }
            Err(error) => {
                first_rejection.get_or_insert(error);
            }
        }
    }
    Err(first_rejection.unwrap_or_else(|| FfmpegError::NotFound {
        searched: plan.searched_locations(),
    }))
}

fn validate(
    ffmpeg: &Path,
    read_version: &impl Fn(&Path) -> Result<FfmpegVersion, FfmpegError>,
) -> Result<FfmpegVersion, FfmpegError> {
    let version = read_version(ffmpeg)?;
    if version.is_supported() {
        Ok(version)
    } else {
        Err(FfmpegError::TooOld {
            found: version.to_string(),
        })
    }
}

/// `ffprobe` shipped with the chosen `ffmpeg` is the one guaranteed to match it.
fn find_ffprobe(
    plan: &SearchPlan,
    ffmpeg: &Path,
    is_file: &impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    let sibling = ffmpeg
        .parent()
        .map(|dir| dir.join(plan.os.executable_name(FFPROBE_NAME)));
    sibling
        .into_iter()
        .chain(plan.candidates(FFPROBE_NAME))
        .find(|candidate| is_file(candidate))
}

fn run_version_check(ffmpeg: &Path) -> Result<FfmpegVersion, FfmpegError> {
    let mut command = process::command(ffmpeg);
    command.arg("-version");
    let stdout = process::run_captured(
        command,
        FFMPEG_NAME,
        0,
        Control::with_timeout(VERSION_CHECK_TIMEOUT),
    )?;
    parse_version(&String::from_utf8_lossy(&stdout))
}

/// The search plan for the real system.
pub fn system_plan(explicit: Option<PathBuf>) -> SearchPlan {
    SearchPlan::new(HostOs::current(), &Environment::capture(), explicit)
}

/// Runs `plan` against the real filesystem and real executables.
pub fn locate_on_system(plan: &SearchPlan) -> Result<Tools, FfmpegError> {
    locate_with(plan, Path::is_file, run_version_check)
}

/// Locates the tools on the real system.
pub fn locate_tools(explicit: Option<PathBuf>) -> Result<Tools, FfmpegError> {
    locate_on_system(&system_plan(explicit))
}

/// Validates the `ffmpeg` + `ffprobe` pair inside one directory, ignoring everything else.
pub(crate) fn locate_in_directory(directory: &Path) -> Result<Tools, FfmpegError> {
    let plan = SearchPlan::new(
        HostOs::current(),
        &Environment::default(),
        Some(directory.to_path_buf()),
    );
    locate_on_system(&plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(major: u32, minor: u32) -> FfmpegVersion {
        FfmpegVersion::Release { major, minor }
    }

    fn version_line(token: &str) -> String {
        format!(
            "ffmpeg version {token} Copyright (c) 2000-2026 the FFmpeg developers\nbuilt with gcc"
        )
    }

    #[test]
    fn parses_release_and_git_version_labels() {
        for (token, expected) in [
            ("n9.1", release(9, 1)),
            ("7.1.2", release(7, 1)),
            ("6.1", release(6, 1)),
            ("5.1.4-0+deb12u1", release(5, 1)),
            ("7.1.1-essentials_build-www.gyan.dev", release(7, 1)),
            ("8", release(8, 0)),
            ("N-12345-gabcdef", FfmpegVersion::Development),
            (
                "2025-01-02-git-abcdef-full_build-www.gyan.dev",
                FfmpegVersion::Development,
            ),
            ("git-2024-06-01-abc", FfmpegVersion::Development),
        ] {
            assert_eq!(
                parse_version(&version_line(token)).unwrap(),
                expected,
                "{token}"
            );
        }
    }

    #[test]
    fn rejects_unrecognized_version_output() {
        assert!(matches!(
            parse_version("not ffmpeg at all"),
            Err(FfmpegError::UnrecognizedVersion(_))
        ));
        assert!(matches!(
            parse_version(&version_line("unknown")),
            Err(FfmpegError::UnrecognizedVersion(_))
        ));
    }

    #[test]
    fn minimum_version_is_six_point_one() {
        assert!(!release(6, 0).is_supported());
        assert!(release(6, 1).is_supported());
        assert!(release(7, 0).is_supported());
        assert!(FfmpegVersion::Development.is_supported());
    }

    fn linux_environment() -> Environment {
        Environment {
            path: Some(std::env::join_paths(["/usr/bin", "/opt/custom", "/usr/bin"]).unwrap()),
            home: Some(PathBuf::from("/home/user")),
            ..Environment::default()
        }
    }

    /// Compares by path components, so the fake filesystem works with either separator.
    fn present(files: &[&str]) -> impl Fn(&Path) -> bool {
        let files: Vec<PathBuf> = files.iter().map(PathBuf::from).collect();
        move |path| files.iter().any(|file| file == path)
    }

    #[test]
    fn search_order_is_path_then_extras_without_duplicates() {
        let plan = SearchPlan::new(HostOs::Linux, &linux_environment(), None);
        assert_eq!(
            plan.directories,
            [
                "/usr/bin",
                "/opt/custom",
                "/usr/local/bin",
                "/home/user/.local/bin"
            ]
            .map(PathBuf::from)
        );
    }

    #[test]
    fn windows_extras_cover_package_manager_shims_and_exe_dir() {
        let environment = Environment {
            local_app_data: Some(PathBuf::from("/lad")),
            user_profile: Some(PathBuf::from("/profile")),
            executable_dir: Some(PathBuf::from("/app")),
            ..Environment::default()
        };
        assert_eq!(
            extra_directories(HostOs::Windows, &environment),
            vec![
                PathBuf::from("/lad")
                    .join("Microsoft")
                    .join("WinGet")
                    .join("Links"),
                PathBuf::from("/profile").join("scoop").join("shims"),
                PathBuf::from(r"C:\ProgramData\chocolatey\bin"),
                PathBuf::from("/app"),
            ]
        );
        assert_eq!(HostOs::Windows.executable_name("ffmpeg"), "ffmpeg.exe");
    }

    #[test]
    fn macos_extras_are_the_homebrew_and_ports_prefixes() {
        assert_eq!(
            extra_directories(HostOs::MacOs, &Environment::default()),
            ["/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin"].map(PathBuf::from)
        );
    }

    #[test]
    fn earlier_directory_wins_and_ffprobe_is_taken_from_the_same_directory() {
        let plan = SearchPlan::new(HostOs::Linux, &linux_environment(), None);
        let tools = locate_with(
            &plan,
            present(&[
                "/opt/custom/ffmpeg",
                "/opt/custom/ffprobe",
                "/usr/local/bin/ffmpeg",
                "/usr/bin/ffprobe",
            ]),
            |_| Ok(release(7, 0)),
        )
        .unwrap();
        assert_eq!(tools.ffmpeg, PathBuf::from("/opt/custom/ffmpeg"));
        assert_eq!(tools.ffprobe, PathBuf::from("/opt/custom/ffprobe"));
    }

    #[test]
    fn ffprobe_falls_back_to_the_search_path() {
        let plan = SearchPlan::new(HostOs::Linux, &linux_environment(), None);
        let tools = locate_with(
            &plan,
            present(&["/opt/custom/ffmpeg", "/usr/local/bin/ffprobe"]),
            |_| Ok(release(7, 0)),
        )
        .unwrap();
        assert_eq!(tools.ffprobe, PathBuf::from("/usr/local/bin/ffprobe"));
    }

    #[test]
    fn missing_ffprobe_is_a_typed_error() {
        let plan = SearchPlan::new(HostOs::Linux, &linux_environment(), None);
        let result = locate_with(&plan, present(&["/usr/bin/ffmpeg"]), |_| Ok(release(7, 0)));
        assert!(matches!(result, Err(FfmpegError::ProbeToolMissing { .. })));
    }

    #[test]
    fn explicit_flag_beats_environment_override_and_path() {
        let environment = Environment {
            explicit_override: Some(PathBuf::from("/env/ffmpeg")),
            ..linux_environment()
        };
        let plan = SearchPlan::new(
            HostOs::Linux,
            &environment,
            Some(PathBuf::from("/flag/ffmpeg")),
        );
        let tools = locate_with(
            &plan,
            present(&[
                "/flag/ffmpeg",
                "/flag/ffprobe",
                "/env/ffmpeg",
                "/usr/bin/ffmpeg",
            ]),
            |_| Ok(release(7, 0)),
        )
        .unwrap();
        assert_eq!(tools.ffmpeg, PathBuf::from("/flag/ffmpeg"));

        let env_plan = SearchPlan::new(HostOs::Linux, &environment, None);
        assert_eq!(env_plan.explicit, Some(PathBuf::from("/env/ffmpeg")));
    }

    fn windows_plan(explicit: &str) -> SearchPlan {
        SearchPlan::new(
            HostOs::Windows,
            &Environment::default(),
            Some(PathBuf::from(explicit)),
        )
    }

    #[test]
    fn windows_explicit_path_may_omit_the_exe_suffix() {
        let tools = locate_with(
            &windows_plan("/tools/ffmpeg"),
            present(&["/tools/ffmpeg.exe", "/tools/ffprobe.exe"]),
            |_| Ok(release(7, 0)),
        )
        .unwrap();
        assert_eq!(tools.ffmpeg, PathBuf::from("/tools/ffmpeg.exe"));
        assert_eq!(tools.ffprobe, PathBuf::from("/tools/ffprobe.exe"));
    }

    #[test]
    fn explicit_directory_is_searched_for_the_executables() {
        let windows = locate_with(
            &windows_plan("/tools"),
            present(&["/tools/ffmpeg.exe", "/tools/ffprobe.exe"]),
            |_| Ok(release(7, 0)),
        )
        .unwrap();
        assert_eq!(windows.ffmpeg, PathBuf::from("/tools/ffmpeg.exe"));

        let plan = SearchPlan::new(
            HostOs::Linux,
            &Environment::default(),
            Some(PathBuf::from("/tools")),
        );
        let linux = locate_with(&plan, present(&["/tools/ffmpeg", "/tools/ffprobe"]), |_| {
            Ok(release(7, 0))
        })
        .unwrap();
        assert_eq!(linux.ffmpeg, PathBuf::from("/tools/ffmpeg"));
    }

    #[test]
    fn invalid_explicit_path_does_not_fall_back_to_path() {
        let plan = SearchPlan::new(
            HostOs::Linux,
            &linux_environment(),
            Some(PathBuf::from("/nope/ffmpeg")),
        );
        let result = locate_with(
            &plan,
            present(&["/usr/bin/ffmpeg", "/usr/bin/ffprobe"]),
            |_| Ok(release(7, 0)),
        );
        match result {
            Err(FfmpegError::NotFound { searched }) => {
                assert_eq!(searched, [PathBuf::from("/nope/ffmpeg")]);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn old_version_is_reported_as_too_old_not_as_missing() {
        let plan = SearchPlan::new(HostOs::Linux, &linux_environment(), None);
        let result = locate_with(
            &plan,
            present(&["/usr/bin/ffmpeg", "/usr/bin/ffprobe"]),
            |_| Ok(release(5, 1)),
        );
        assert!(matches!(result, Err(FfmpegError::TooOld { .. })));
    }

    #[test]
    fn newer_candidate_is_used_when_an_earlier_one_is_too_old() {
        let plan = SearchPlan::new(HostOs::Linux, &linux_environment(), None);
        let tools = locate_with(
            &plan,
            present(&[
                "/usr/bin/ffmpeg",
                "/usr/bin/ffprobe",
                "/opt/custom/ffmpeg",
                "/opt/custom/ffprobe",
            ]),
            |path| {
                if path.starts_with("/usr/bin") {
                    Ok(release(5, 1))
                } else {
                    Ok(release(7, 1))
                }
            },
        )
        .unwrap();
        assert_eq!(tools.ffmpeg, PathBuf::from("/opt/custom/ffmpeg"));
    }

    #[test]
    fn not_found_lists_searched_directories_and_the_override_hint() {
        let plan = SearchPlan::new(HostOs::Linux, &linux_environment(), None);
        let error = locate_with(&plan, present(&[]), |_| Ok(release(7, 0))).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("/opt/custom"), "{message}");
        assert!(!message.contains("--ffmpeg"), "{message}");
        assert!(message.contains(ENV_OVERRIDE), "{message}");
    }

    fn environment_with_download() -> Environment {
        Environment {
            downloaded_directories: vec![PathBuf::from("/data/ffmpeg/n9.1")],
            ..linux_environment()
        }
    }

    #[test]
    fn downloaded_copy_is_searched_after_path_and_extras() {
        let plan = SearchPlan::new(HostOs::Linux, &environment_with_download(), None);
        assert_eq!(
            plan.search_directories().last(),
            Some(&PathBuf::from("/data/ffmpeg/n9.1"))
        );
        let system_wins = locate_with(
            &plan,
            present(&[
                "/data/ffmpeg/n9.1/ffmpeg",
                "/data/ffmpeg/n9.1/ffprobe",
                "/opt/custom/ffmpeg",
                "/opt/custom/ffprobe",
            ]),
            |_| Ok(release(7, 0)),
        )
        .unwrap();
        assert_eq!(system_wins.ffmpeg, PathBuf::from("/opt/custom/ffmpeg"));
        assert_eq!(plan.source_of(&system_wins.ffmpeg), ToolSource::System);
    }

    #[test]
    fn downloaded_copy_is_used_when_nothing_else_is_found() {
        let plan = SearchPlan::new(HostOs::Linux, &environment_with_download(), None);
        let tools = locate_with(
            &plan,
            present(&["/data/ffmpeg/n9.1/ffmpeg", "/data/ffmpeg/n9.1/ffprobe"]),
            |_| Ok(release(9, 1)),
        )
        .unwrap();
        assert_eq!(tools.ffmpeg, PathBuf::from("/data/ffmpeg/n9.1/ffmpeg"));
        assert_eq!(plan.source_of(&tools.ffmpeg), ToolSource::Downloaded);
    }

    #[test]
    fn explicit_path_beats_the_downloaded_copy_and_is_labelled_by_origin() {
        let environment = Environment {
            explicit_override: Some(PathBuf::from("/env/ffmpeg")),
            ..environment_with_download()
        };
        let from_env = SearchPlan::new(HostOs::Linux, &environment, None);
        let from_flag = SearchPlan::new(HostOs::Linux, &environment, Some("/flag/ffmpeg".into()));
        let any = Path::new("/data/ffmpeg/n9.1/ffmpeg");
        assert_eq!(from_env.source_of(any), ToolSource::EnvironmentVariable);
        assert_eq!(from_flag.source_of(any), ToolSource::CommandLineFlag);
        assert_eq!(
            from_env.searched_locations(),
            [PathBuf::from("/env/ffmpeg")]
        );
    }

    #[test]
    fn not_found_lists_downloaded_directories_among_searched_locations() {
        let plan = SearchPlan::new(HostOs::Linux, &environment_with_download(), None);
        let Err(FfmpegError::NotFound { searched }) =
            locate_with(&plan, present(&[]), |_| Ok(release(7, 0)))
        else {
            panic!("expected NotFound");
        };
        assert!(searched.contains(&PathBuf::from("/data/ffmpeg/n9.1")));
    }
}
