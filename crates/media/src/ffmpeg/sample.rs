//! Pure sampling policy: where to look in a video and which decoded frames to keep.

use std::collections::HashSet;

use trures_core::PlaneStats;

/// Opening logos and closing credits are rarely representative of the picture.
pub(crate) const EDGE_SKIP_FRACTION: f64 = 0.05;
/// Keyframes are seldom closer than this; denser samples would mostly hit the same frame.
pub(crate) const MIN_SAMPLE_SPACING_SECONDS: f64 = 1.0;
/// Luma standard deviation (of a [0, 1] plane) below which a frame is flat or black.
pub(crate) const MIN_LUMA_STD_DEV: f64 = 0.01;
/// Hashing every n-th sample is plenty to tell different frames apart yet costs a few ms at 4K.
const FINGERPRINT_STRIDE: usize = 7;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
/// Fraction of the sample count used as the step when interleaving, so any prefix of the
/// visiting order covers the whole timeline (the golden ratio conjugate spreads best).
const INTERLEAVE_STEP_FRACTION: f64 = 0.618_033_988_749_894_8;

/// Timestamps (seconds) to decode, in the order they should be processed.
///
/// Samples sit at the centers of `count` equal cells spanning the middle 90 % of the video;
/// fewer are used when the video is too short to keep them `MIN_SAMPLE_SPACING_SECONDS` apart.
/// The order is interleaved so that stopping early still leaves an even coverage.
pub(crate) fn plan_timestamps(duration_seconds: f64, requested: usize) -> Vec<f64> {
    let span = duration_seconds * (1.0 - 2.0 * EDGE_SKIP_FRACTION);
    if requested == 0 || !span.is_finite() || span <= 0.0 {
        return Vec::new();
    }
    let fitting = (span / MIN_SAMPLE_SPACING_SECONDS).floor() as usize;
    let count = requested.min(fitting.saturating_add(1)).max(1);
    let start = duration_seconds * EDGE_SKIP_FRACTION;
    let cell = span / count as f64;
    interleaved_order(count)
        .into_iter()
        .map(|index| start + cell * (index as f64 + 0.5))
        .collect()
}

/// A permutation of `0..count` whose every prefix is spread over the whole range.
fn interleaved_order(count: usize) -> Vec<usize> {
    let target_step = (count as f64 * INTERLEAVE_STEP_FRACTION).round() as usize;
    let step = (target_step.max(1)..)
        .find(|&candidate| gcd(candidate, count) == 1)
        .unwrap_or(1);
    (0..count).map(|i| i * step % count).collect()
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Cheap content hash: identical frames (two seeks resolving to one keyframe) collide,
/// different frames practically never do.
pub(crate) fn fingerprint(luma: &[f32]) -> u64 {
    luma.iter()
        .step_by(FINGERPRINT_STRIDE)
        .fold(FNV_OFFSET_BASIS, |hash, value| {
            (hash ^ u64::from(value.to_bits())).wrapping_mul(FNV_PRIME)
        })
}

pub(crate) fn is_flat(stats: &PlaneStats) -> bool {
    stats.std_dev < MIN_LUMA_STD_DEV
}

/// Remembers fingerprints so a repeated frame is only analyzed once.
#[derive(Debug, Default)]
pub(crate) struct SeenFrames(HashSet<u64>);

impl SeenFrames {
    /// Returns true the first time a fingerprint is seen.
    pub(crate) fn insert_new(&mut self, fingerprint: u64) -> bool {
        self.0.insert(fingerprint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_stay_inside_the_central_span_and_are_distinct() {
        let duration = 7200.0;
        let mut timestamps = plan_timestamps(duration, 32);
        assert_eq!(timestamps.len(), 32);
        timestamps.sort_by(f64::total_cmp);
        assert!(timestamps[0] > duration * EDGE_SKIP_FRACTION);
        assert!(*timestamps.last().unwrap() < duration * (1.0 - EDGE_SKIP_FRACTION));
        let gaps: Vec<f64> = timestamps.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(
            gaps.iter().all(|g| (g - gaps[0]).abs() < 1e-6),
            "even spacing"
        );
    }

    #[test]
    fn short_videos_get_fewer_samples() {
        assert_eq!(plan_timestamps(5.0, 32).len(), 5);
        assert_eq!(plan_timestamps(0.5, 32).len(), 1);
        assert_eq!(plan_timestamps(60.0, 8).len(), 8);
    }

    #[test]
    fn degenerate_inputs_yield_no_samples() {
        assert!(plan_timestamps(0.0, 8).is_empty());
        assert!(plan_timestamps(-3.0, 8).is_empty());
        assert!(plan_timestamps(f64::NAN, 8).is_empty());
        assert!(plan_timestamps(100.0, 0).is_empty());
    }

    #[test]
    fn absurd_durations_are_capped_by_the_request() {
        assert_eq!(plan_timestamps(1e300, 8).len(), 8);
        assert_eq!(plan_timestamps(f64::MAX, 3).len(), 3);
    }

    #[test]
    fn single_sample_sits_at_the_middle() {
        let timestamps = plan_timestamps(0.5, 1);
        assert_eq!(timestamps.len(), 1);
        assert!((timestamps[0] - 0.25).abs() < 1e-9);
    }

    #[test]
    fn early_prefixes_cover_the_timeline() {
        let timestamps = plan_timestamps(3200.0, 32);
        let first_eight = &timestamps[..8];
        let (min, max) = first_eight
            .iter()
            .fold((f64::MAX, f64::MIN), |(lo, hi), &t| (lo.min(t), hi.max(t)));
        assert!(max - min > 0.7 * 3200.0, "{first_eight:?}");
    }

    #[test]
    fn interleaving_is_a_permutation_for_every_small_count() {
        for count in 1..=64 {
            let mut order = interleaved_order(count);
            order.sort_unstable();
            assert_eq!(order, (0..count).collect::<Vec<_>>(), "count {count}");
        }
    }

    #[test]
    fn identical_frames_share_a_fingerprint_and_different_ones_do_not() {
        let a: Vec<f32> = (0..1000).map(|i| (i % 17) as f32 / 17.0).collect();
        let mut b = a.clone();
        assert_eq!(fingerprint(&a), fingerprint(&b));
        b[0] += 0.5;
        assert_ne!(fingerprint(&a), fingerprint(&b));
    }

    #[test]
    fn seen_frames_reports_repeats() {
        let mut seen = SeenFrames::default();
        assert!(seen.insert_new(7));
        assert!(!seen.insert_new(7));
        assert!(seen.insert_new(8));
    }

    #[test]
    fn flat_frames_are_rejected() {
        let stats = |std_dev| PlaneStats {
            min: 0.0,
            max: 1.0,
            mean: 0.5,
            std_dev,
        };
        assert!(is_flat(&stats(0.0)));
        assert!(is_flat(&stats(MIN_LUMA_STD_DEV / 2.0)));
        assert!(!is_flat(&stats(0.1)));
    }
}
