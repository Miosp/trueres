//! Video and ffmpeg-only image options for `trures analyze`.

use std::path::PathBuf;
use std::time::Duration;

use clap::Args;
use trures_core::DetectorParams;
use trures_engine::{EngineConfig, VideoOptions};
use trures_media::ffmpeg::analyze::DEFAULT_MAX_FRAMES;

#[derive(Args, Debug)]
pub struct VideoArgs {
    /// ffmpeg executable to use for videos and formats without a built-in decoder
    /// (default: `$TRURES_FFMPEG`, then `PATH` and common install locations).
    #[arg(long, value_name = "PATH")]
    ffmpeg: Option<PathBuf>,
    /// Maximum number of frames sampled from a video.
    #[arg(long, value_name = "N", default_value_t = DEFAULT_MAX_FRAMES, value_parser = parse_frame_count)]
    frames: usize,
    /// Stop sampling a video after this many seconds.
    #[arg(long, value_name = "SECS", value_parser = parse_time_budget)]
    time_budget: Option<Duration>,
}

fn parse_frame_count(text: &str) -> Result<usize, String> {
    match text.parse::<usize>() {
        Ok(count) if count >= 1 => Ok(count),
        Ok(_) => Err("must be at least 1".to_owned()),
        Err(error) => Err(error.to_string()),
    }
}

fn parse_time_budget(text: &str) -> Result<Duration, String> {
    let seconds: f64 = text.parse().map_err(|error| format!("{error}"))?;
    // Rejects NaN, infinities, negatives and values beyond Duration; a sub-nanosecond
    // budget rounds to zero, which would end every run before it starts.
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|budget| !budget.is_zero())
        .ok_or_else(|| "must be a positive number of seconds that fits a duration".to_owned())
}

const FFMPEG_MISSING_HINT: &str = "pass --ffmpeg PATH or run `trures ffmpeg download`";

impl VideoArgs {
    /// Engine configuration for these video flags and the given detector settings.
    pub fn engine_config(&self, detector: DetectorParams) -> EngineConfig {
        EngineConfig {
            detector,
            video: VideoOptions {
                ffmpeg: self.ffmpeg.clone(),
                max_frames: self.frames,
                time_budget: self.time_budget,
            },
            checks: false,
            ffmpeg_missing_hint: Some(FFMPEG_MISSING_HINT.to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_reach_the_engine_configuration() {
        let args = VideoArgs {
            ffmpeg: Some(PathBuf::from("/x/ffmpeg")),
            frames: 7,
            time_budget: Some(Duration::from_secs(3)),
        };
        let config = args.engine_config(DetectorParams::default());
        assert_eq!(config.video.ffmpeg, Some(PathBuf::from("/x/ffmpeg")));
        assert_eq!(config.video.max_frames, 7);
        assert_eq!(config.video.time_budget, Some(Duration::from_secs(3)));
        assert_eq!(
            config.ffmpeg_missing_hint.as_deref(),
            Some(FFMPEG_MISSING_HINT)
        );
    }

    #[test]
    fn frame_and_budget_flags_reject_nonsense() {
        assert!(parse_frame_count("0").is_err());
        assert_eq!(parse_frame_count("8"), Ok(8));
        assert!(parse_time_budget("0").is_err());
        assert!(parse_time_budget("nan").is_err());
        assert!(parse_time_budget("inf").is_err());
        assert!(parse_time_budget("-1").is_err());
        assert!(parse_time_budget("1e300").is_err());
        assert!(parse_time_budget("1e-300").is_err());
        assert_eq!(parse_time_budget("2.5"), Ok(Duration::from_millis(2500)));
    }
}
