//! The downscale test's pixel work: descale and upscale each colour channel in gamma space,
//! measure what was lost, and turn the loss into a heat map.

use std::sync::Arc;

use trures_core::resample::Kernel;
use trures_core::{Plane, round_trip_unless};
use trures_media::RgbFrame;

const CHANNELS: usize = 3;
const LEVELS: f32 = 255.0;
const PERCENT: f32 = 100.0;
/// Share of pixels, from the weakest up, whose difference the heat map may leave unsaturated:
/// the gain makes this percentile full brightness, so a few outliers cannot dim everything else.
const GAIN_PERCENTILE: f64 = 0.995;
/// Smallest difference, in 8-bit levels, that may count as full brightness. It caps the gain so
/// a residual that is only rounding noise stays dim instead of being blown up to look like loss.
const MIN_FULL_SCALE_LEVELS: usize = 8;
/// The gain of an exact copy, whose difference is empty.
const UNIT_GAIN: f32 = 1.0;
/// Heat map colour stops from no difference to the strongest.
const HEAT_STOPS: [(f32, [u8; 3]); 5] = [
    (0.0, [0, 0, 0]),
    (0.25, [64, 16, 128]),
    (0.5, [200, 48, 80]),
    (0.8, [250, 200, 40]),
    (1.0, [255, 255, 255]),
];

/// What the picture looks like after the round trip, and how far that is from the original.
#[derive(Debug, Clone)]
pub(crate) struct RoundTrip {
    pub(crate) picture: Arc<RgbFrame>,
    pub(crate) difference: Arc<RgbFrame>,
    /// How much the difference was amplified before it was coloured.
    pub(crate) difference_gain: f32,
    /// Root-mean-square error over all channels, as a share of full scale.
    pub(crate) rms_percent: f32,
}

/// Whether descaling to `target` changes nothing because it is the picture's own size (or more).
pub(crate) fn is_identity(frame: (usize, usize), target: (usize, usize)) -> bool {
    target.0 >= frame.0 && target.1 >= frame.1
}

/// The picture unchanged: nothing to compute, so nothing runs on a worker.
pub(crate) fn identity(original: &Arc<RgbFrame>) -> RoundTrip {
    RoundTrip {
        picture: original.clone(),
        difference: Arc::new(RgbFrame {
            width: original.width,
            height: original.height,
            rgb: vec![0; original.rgb.len()],
        }),
        difference_gain: UNIT_GAIN,
        rms_percent: 0.0,
    }
}

/// `None` when `cancelled` answered true before the round trip finished.
pub(crate) fn compute(
    original: &Arc<RgbFrame>,
    target: (usize, usize),
    kernel: Kernel,
    cancelled: &dyn Fn() -> bool,
) -> Option<RoundTrip> {
    if is_identity((original.width, original.height), target) {
        return Some(identity(original));
    }
    let mut round_trip = vec![0u8; original.rgb.len()];
    let mut squared_error = 0.0f64;
    for channel in 0..CHANNELS {
        let plane = channel_plane(original, channel);
        let restored = round_trip_unless(&plane, target.0, target.1, kernel, cancelled)?;
        for (index, (&before, &after)) in plane.data().iter().zip(restored.data()).enumerate() {
            round_trip[index * CHANNELS + channel] = to_byte(after);
            squared_error += f64::from(before - after).powi(2);
        }
    }
    let round_trip = RgbFrame {
        width: original.width,
        height: original.height,
        rgb: round_trip,
    };
    let samples = original.rgb.len().max(1) as f64;
    let (difference, difference_gain) = heat_map(original, &round_trip);
    Some(RoundTrip {
        difference: Arc::new(difference),
        difference_gain,
        picture: Arc::new(round_trip),
        rms_percent: (squared_error / samples).sqrt() as f32 * PERCENT,
    })
}

fn channel_plane(frame: &RgbFrame, channel: usize) -> Plane {
    let data = frame
        .rgb
        .iter()
        .skip(channel)
        .step_by(CHANNELS)
        .map(|&value| f32::from(value) / LEVELS)
        .collect();
    Plane::new(frame.width, frame.height, data).expect("bytes scale to finite values")
}

fn to_byte(value: f32) -> u8 {
    (value * LEVELS).round().clamp(0.0, LEVELS) as u8
}

/// The strongest per-channel difference at each pixel, amplified and coloured, and the gain used.
fn heat_map(original: &RgbFrame, round_trip: &RgbFrame) -> (RgbFrame, f32) {
    let strongest: Vec<u8> = original
        .rgb
        .as_chunks::<CHANNELS>()
        .0
        .iter()
        .zip(round_trip.rgb.as_chunks::<CHANNELS>().0)
        .map(|(before, after)| {
            before
                .iter()
                .zip(after)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0)
        })
        .collect();
    let gain = automatic_gain(&strongest);
    let rgb = strongest
        .iter()
        .flat_map(|&level| heat_color(f32::from(level) / LEVELS * gain))
        .collect();
    let frame = RgbFrame {
        width: original.width,
        height: original.height,
        rgb,
    };
    (frame, gain)
}

/// The gain that makes the [`GAIN_PERCENTILE`] difference full brightness.
fn automatic_gain(differences: &[u8]) -> f32 {
    let mut histogram = [0usize; LEVELS as usize + 1];
    for &level in differences {
        histogram[usize::from(level)] += 1;
    }
    let target = (differences.len() as f64 * GAIN_PERCENTILE).ceil() as usize;
    let mut seen = 0;
    let percentile_level = histogram
        .iter()
        .position(|&count| {
            seen += count;
            seen >= target
        })
        .unwrap_or(LEVELS as usize);
    LEVELS / percentile_level.max(MIN_FULL_SCALE_LEVELS) as f32
}

/// Colour of a difference level, where 0 is none and 1 or more is the strongest.
fn heat_color(level: f32) -> [u8; 3] {
    let level = level.clamp(0.0, 1.0);
    let upper = HEAT_STOPS
        .iter()
        .position(|&(stop, _)| stop >= level)
        .unwrap_or(HEAT_STOPS.len() - 1)
        .max(1);
    let ((low, from), (high, to)) = (HEAT_STOPS[upper - 1], HEAT_STOPS[upper]);
    let blend = (level - low) / (high - low);
    std::array::from_fn(|channel| {
        (f32::from(from[channel]) + (f32::from(to[channel]) - f32::from(from[channel])) * blend)
            .round() as u8
    })
}

#[cfg(test)]
mod tests {
    use trures_core::resample::resize;

    use super::*;

    fn gradient_frame(width: usize, height: usize) -> RgbFrame {
        let rgb = (0..width * height)
            .flat_map(|index| {
                let (x, y) = (index % width, index / width);
                [
                    (x * 255 / width) as u8,
                    (y * 255 / height) as u8,
                    ((x ^ y) * 9 % 256) as u8,
                ]
            })
            .collect();
        RgbFrame { width, height, rgb }
    }

    #[test]
    fn a_target_at_or_beyond_the_frame_is_the_identity() {
        assert!(is_identity((100, 50), (100, 50)));
        assert!(is_identity((100, 50), (400, 200)));
        assert!(!is_identity((100, 50), (99, 50)));
    }

    #[test]
    fn the_identity_has_no_error_and_an_empty_difference() {
        let original = Arc::new(gradient_frame(8, 6));
        let result = compute(&original, (8, 6), Kernel::MITCHELL, &|| false).unwrap();
        assert!(Arc::ptr_eq(&result.picture, &original));
        assert_eq!(result.rms_percent, 0.0);
        assert!(result.difference.rgb.iter().all(|&byte| byte == 0));
    }

    #[test]
    fn the_true_source_size_leaves_less_error_than_a_wrong_one() {
        let source = gradient_frame(40, 30);
        let planes: Vec<Plane> = (0..CHANNELS).map(|c| channel_plane(&source, c)).collect();
        let upscaled: Vec<Plane> = planes
            .iter()
            .map(|plane| resize(plane, 120, 90, Kernel::CATMULL_ROM))
            .collect();
        let rgb = (0..120 * 90)
            .flat_map(|index| {
                upscaled
                    .iter()
                    .map(move |plane| to_byte(plane.data()[index]))
            })
            .collect();
        let original = Arc::new(RgbFrame {
            width: 120,
            height: 90,
            rgb,
        });
        let at_truth = compute(&original, (40, 30), Kernel::CATMULL_ROM, &|| false).unwrap();
        let wrong = compute(&original, (47, 35), Kernel::CATMULL_ROM, &|| false).unwrap();
        assert!(at_truth.rms_percent < wrong.rms_percent / 2.0);
    }

    #[test]
    fn a_cancelled_round_trip_gives_nothing() {
        let original = Arc::new(gradient_frame(20, 20));
        assert!(compute(&original, (10, 10), Kernel::MITCHELL, &|| true).is_none());
    }

    #[test]
    fn the_heat_map_runs_from_black_to_white_through_colour() {
        assert_eq!(heat_color(0.0), [0, 0, 0]);
        assert_eq!(heat_color(1.0), [255, 255, 255]);
        assert_eq!(heat_color(7.0), [255, 255, 255]);
        assert_eq!(heat_color(0.25), [64, 16, 128]);
        let brightness = |level: f32| heat_color(level).iter().map(|&c| u32::from(c)).sum::<u32>();
        assert!(brightness(0.1) < brightness(0.4) && brightness(0.4) < brightness(0.9));
    }

    fn single_pixel(rgb: [u8; 3]) -> RgbFrame {
        RgbFrame {
            width: 1,
            height: 1,
            rgb: rgb.to_vec(),
        }
    }

    #[test]
    fn the_difference_uses_the_strongest_channel() {
        let before = single_pixel([100, 100, 100]);
        let after = single_pixel([100, 124, 100]);
        let (map, gain) = heat_map(&before, &after);
        assert_eq!(map.rgb, heat_color(24.0 / LEVELS * gain));
    }

    #[test]
    fn the_gain_makes_the_chosen_percentile_full_brightness() {
        const STRONGEST: u8 = 40;
        let mut differences = vec![1u8; 1000];
        differences[0] = STRONGEST;
        for level in differences.iter_mut().skip(1).take(100) {
            *level = 20;
        }
        assert_eq!(automatic_gain(&differences), LEVELS / 20.0);
    }

    #[test]
    fn a_few_outliers_do_not_set_the_gain() {
        let mut differences = vec![10u8; 1000];
        differences[..3].fill(200);
        assert_eq!(automatic_gain(&differences), LEVELS / 10.0);
    }

    #[test]
    fn rounding_noise_is_not_blown_up() {
        let gain = automatic_gain(&[1u8; 100]);
        assert_eq!(gain, LEVELS / MIN_FULL_SCALE_LEVELS as f32);
        assert!(heat_color(gain / LEVELS) != [255, 255, 255]);
    }
}
