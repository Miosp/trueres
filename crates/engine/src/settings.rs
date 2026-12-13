//! User-editable options, persisted as TOML in the platform config directory.

use std::path::{Path, PathBuf};
use std::time::Duration;

use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use trures_media::ffmpeg::analyze::{DEFAULT_MAX_FRAMES, DEFAULT_TIME_BUDGET};

use crate::engine::{EngineConfig, VideoOptions};

const SETTINGS_FILE_NAME: &str = "settings.toml";
const APPLICATION_NAME: &str = "trures";
const MIN_FRAME_BUDGET: usize = 1;
const MIN_TIME_BUDGET_SECS: u64 = 1;
const MAX_FRAME_BUDGET: usize = 10_000;
const MAX_TIME_BUDGET_SECS: u64 = 24 * 60 * 60;
const UNUSABLE_FILE_SUFFIX: &str = "bad";
const WRITE_FILE_SUFFIX: &str = "tmp";

#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error("cannot read or write settings: {0}")]
    Io(#[from] std::io::Error),
    #[error("settings file is not valid: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("settings cannot be written: {0}")]
    Serialize(#[from] toml::ser::Error),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// ffmpeg executable or directory to use instead of searching.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ffmpeg_path: Option<PathBuf>,
    /// Maximum number of frames sampled from a video.
    pub max_frames: usize,
    /// Seconds after which video sampling stops.
    pub time_budget_secs: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ffmpeg_path: None,
            max_frames: DEFAULT_MAX_FRAMES,
            time_budget_secs: DEFAULT_TIME_BUDGET.as_secs(),
        }
    }
}

impl Settings {
    /// Where the settings live, or `None` when the platform has no per-user config directory.
    pub fn default_path() -> Option<PathBuf> {
        ProjectDirs::from("", "", APPLICATION_NAME)
            .map(|dirs| dirs.config_dir().join(SETTINGS_FILE_NAME))
    }

    /// Reads the file at `path`; a missing file means defaults.
    pub fn load_from(path: &Path) -> Result<Self, SettingsError> {
        match std::fs::read_to_string(path) {
            Ok(text) => Ok(toml::from_str::<Self>(&text)?.sanitized()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error.into()),
        }
    }

    /// Writes through a temporary file so a crash never leaves a half-written settings file.
    pub fn save_to(&self, path: &Path) -> Result<(), SettingsError> {
        if let Some(directory) = path.parent() {
            std::fs::create_dir_all(directory)?;
        }
        let staging = path.with_extension(format!("toml.{WRITE_FILE_SUFFIX}"));
        std::fs::write(&staging, toml::to_string_pretty(self)?)?;
        std::fs::rename(&staging, path)?;
        Ok(())
    }

    /// Moves an unparsable file aside so the next save cannot destroy the user's edits.
    /// Returns where it went.
    pub fn set_aside(path: &Path) -> Result<PathBuf, SettingsError> {
        let aside = path.with_extension(format!("toml.{UNUSABLE_FILE_SUFFIX}"));
        std::fs::rename(path, &aside)?;
        Ok(aside)
    }

    /// Replaces values the engine cannot work with by the nearest usable ones, so a hand-edited
    /// file never turns into a run that ends before it starts.
    pub fn sanitized(self) -> Self {
        Self {
            max_frames: self.max_frames.clamp(MIN_FRAME_BUDGET, MAX_FRAME_BUDGET),
            time_budget_secs: self
                .time_budget_secs
                .clamp(MIN_TIME_BUDGET_SECS, MAX_TIME_BUDGET_SECS),
            ..self
        }
    }

    pub fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            video: VideoOptions {
                ffmpeg: self.ffmpeg_path.clone(),
                max_frames: self.max_frames,
                time_budget: Some(Duration::from_secs(self.time_budget_secs)),
            },
            ..EngineConfig::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temporary_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("trures-settings-{}-{name}", std::process::id()))
    }

    #[test]
    fn missing_file_means_defaults() {
        let loaded = Settings::load_from(&temporary_path("missing.toml")).unwrap();
        assert_eq!(loaded, Settings::default());
    }

    #[test]
    fn saved_settings_round_trip() {
        let path = temporary_path("round-trip").join(SETTINGS_FILE_NAME);
        let settings = Settings {
            ffmpeg_path: Some(PathBuf::from("/opt/ffmpeg/bin/ffmpeg")),
            max_frames: 12,
            time_budget_secs: 7,
        };
        settings.save_to(&path).unwrap();
        assert_eq!(Settings::load_from(&path).unwrap(), settings);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn absent_fields_fall_back_to_defaults() {
        let parsed: Settings = toml::from_str("max_frames = 5").unwrap();
        assert_eq!(parsed.max_frames, 5);
        assert_eq!(
            parsed.time_budget_secs,
            Settings::default().time_budget_secs
        );
        assert_eq!(parsed.ffmpeg_path, None);
    }

    #[test]
    fn zero_budgets_are_raised_to_the_minimum() {
        let sanitized = Settings {
            max_frames: 0,
            time_budget_secs: 0,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(sanitized.max_frames, MIN_FRAME_BUDGET);
        assert_eq!(sanitized.time_budget_secs, MIN_TIME_BUDGET_SECS);
    }

    #[test]
    fn huge_budgets_are_lowered_to_the_maximum() {
        let sanitized = Settings {
            max_frames: usize::MAX,
            time_budget_secs: u64::MAX,
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(sanitized.max_frames, MAX_FRAME_BUDGET);
        assert_eq!(sanitized.time_budget_secs, MAX_TIME_BUDGET_SECS);
    }

    #[test]
    fn an_unparsable_file_is_set_aside_not_lost() {
        let path = temporary_path("broken").join(SETTINGS_FILE_NAME);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "max_frames = [").unwrap();
        assert!(matches!(
            Settings::load_from(&path),
            Err(SettingsError::Parse(_))
        ));
        let aside = Settings::set_aside(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&aside).unwrap(), "max_frames = [");
        assert!(!path.exists());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn engine_config_carries_the_video_options() {
        let config = Settings {
            ffmpeg_path: Some(PathBuf::from("/x/ffmpeg")),
            max_frames: 9,
            time_budget_secs: 3,
        }
        .engine_config();
        assert_eq!(config.video.ffmpeg, Some(PathBuf::from("/x/ffmpeg")));
        assert_eq!(config.video.max_frames, 9);
        assert_eq!(config.video.time_budget, Some(Duration::from_secs(3)));
    }
}
