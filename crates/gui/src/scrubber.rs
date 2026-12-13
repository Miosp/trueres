//! Mapping between a position on the video scrubber and a time in the clip.

/// Where in the clip the first frame is taken from.
pub(crate) const INITIAL_FRACTION: f32 = 0.5;

/// How far before the end the last selectable frame lies.
const LAST_FRAME_MARGIN_SECONDS: f64 = 0.25;

/// Fraction of the bar at pixel `x` of a bar `width` pixels wide.
pub(crate) fn fraction_at(x: f32, width: f32) -> f32 {
    (x / width.max(1.0)).clamp(0.0, 1.0)
}

/// Time of the frame to show at `fraction`; stays short of the end, where no frame can be read.
pub(crate) fn time_at(fraction: f32, duration_seconds: f64) -> f64 {
    let latest = (duration_seconds - LAST_FRAME_MARGIN_SECONDS).max(0.0);
    (f64::from(fraction.clamp(0.0, 1.0)) * duration_seconds).min(latest)
}

/// `m:ss` or `h:mm:ss`.
pub(crate) fn clock(seconds: f64) -> String {
    let total = seconds.max(0.0).round() as u64;
    let (hours, minutes, secs) = (total / 3600, total / 60 % 60, total % 60);
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes}:{secs:02}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_map_to_clamped_fractions() {
        assert_eq!(fraction_at(50.0, 200.0), 0.25);
        assert_eq!(fraction_at(-10.0, 200.0), 0.0);
        assert_eq!(fraction_at(900.0, 200.0), 1.0);
        assert_eq!(fraction_at(5.0, 0.0), 1.0);
    }

    #[test]
    fn the_end_of_the_bar_selects_the_last_readable_frame() {
        assert_eq!(time_at(1.0, 90.0), 89.75);
        assert_eq!(time_at(1.0, 0.1), 0.0);
    }

    #[test]
    fn fractions_map_to_times_within_the_clip() {
        assert_eq!(time_at(0.5, 90.0), 45.0);
        assert_eq!(time_at(2.0, 90.0), 89.75);
        assert_eq!(time_at(-1.0, 90.0), 0.0);
    }

    #[test]
    fn the_clock_adds_hours_only_when_needed() {
        assert_eq!(clock(5.4), "0:05");
        assert_eq!(clock(125.0), "2:05");
        assert_eq!(clock(3725.0), "1:02:05");
    }
}
