//! The tick marks that fit a visible axis range.

use super::model::Domain;
use super::scale::{AxisScale, X_FLOOR, XAxis};

/// A log y axis with fewer round ticks than this labels linear ones instead.
const MIN_LOG_Y_TICKS: usize = 2;
/// A log x axis with fewer round ticks than this labels linear ones instead.
const MIN_LOG_X_TICKS: usize = 3;
const MIN_TICK_COUNT: usize = 2;
/// Step sizes tried, per power of ten, from finest to coarsest.
const NICE_STEP_MULTIPLES: [f32; 5] = [1.0, 2.0, 2.5, 5.0, 10.0];
/// Mantissas of the ticks of a log axis that spans less than [`MIN_DECADES_FOR_DECADE_TICKS`].
const LOG_SUBTICK_MANTISSAS: [f32; 3] = [1.0, 2.0, 5.0];
const MIN_DECADES_FOR_DECADE_TICKS: f32 = 2.0;
const WHOLE_NUMBER_TOLERANCE: f32 = 1e-3;

/// A tick of an axis: where it sits on the axis, in axis units, and what it says.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Tick {
    pub(crate) at: f32,
    pub(crate) label: String,
}

/// The spacing of round ticks for `low..high` with about `target_count` of them.
fn nice_step(low: f32, high: f32, target_count: usize) -> Option<f32> {
    let intervals = target_count.max(MIN_TICK_COUNT).saturating_sub(1) as f32;
    let span = high - low;
    if !(span.is_finite() && span > 0.0) {
        return None;
    }
    let rough_step = span / intervals;
    let magnitude = 10f32.powf(rough_step.log10().floor());
    let coarsest = NICE_STEP_MULTIPLES[NICE_STEP_MULTIPLES.len() - 1] * magnitude;
    Some(
        NICE_STEP_MULTIPLES
            .iter()
            .map(|multiple| multiple * magnitude)
            .find(|step| *step >= rough_step)
            .unwrap_or(coarsest),
    )
}

/// Round tick values inside `low..=high`, about `target_count` of them.
pub(super) fn nice_ticks(low: f32, high: f32, target_count: usize) -> Vec<f32> {
    let Some(step) = nice_step(low, high, target_count) else {
        return Vec::new();
    };
    let first = (low / step).ceil() as i64;
    let last = (high / step).floor() as i64;
    (first..=last).map(|index| index as f32 * step).collect()
}

/// A tick value as short text: whole numbers plain, otherwise one decimal.
pub(super) fn tick_label(value: f32) -> String {
    if (value - value.round()).abs() < WHOLE_NUMBER_TOLERANCE {
        format!("{}", value.round() as i64)
    } else {
        format!("{value:.1}")
    }
}

/// A value on a log axis as short text, with as many decimals as its magnitude needs.
fn log_value_label(value: f32) -> String {
    let decimals = (-value.log10().floor()).max(0.0) as usize;
    format!("{value:.decimals$}")
}

/// Round ticks inside `range`, labelled with the decimals their step needs.
fn decimal_ticks(range: Domain, target_count: usize) -> Vec<Tick> {
    let decimals = nice_step(range.0, range.1, target_count)
        .map_or(0, |step| (-step.log10().floor()).max(0.0) as usize);
    nice_ticks(range.0, range.1, target_count)
        .into_iter()
        .map(|at| Tick {
            at,
            label: format!("{at:.decimals$}"),
        })
        .collect()
}

/// The ticks of a y axis spanning `range` (in axis units). A log axis too narrow for its
/// 1-2-5 marks is labelled with round linear values, placed where they fall on it.
pub(super) fn y_ticks(range: Domain, scale: AxisScale, target_count: usize) -> Vec<Tick> {
    match scale {
        AxisScale::Linear => decimal_ticks(range, target_count),
        AxisScale::Log => {
            let ticks = log_ticks(range);
            if ticks.len() >= MIN_LOG_Y_TICKS {
                return ticks;
            }
            decimal_ticks((10f32.powf(range.0), 10f32.powf(range.1)), target_count)
                .into_iter()
                .map(|tick| Tick {
                    at: tick.at.log10(),
                    ..tick
                })
                .collect()
        }
    }
}

/// The ticks of the x axis `axis`. A log axis too narrow for its decade marks is labelled with
/// round linear values, placed where they fall on it.
pub(super) fn x_ticks(axis: XAxis, target_count: usize) -> Vec<Tick> {
    let linear = || {
        nice_ticks(axis.domain.0, axis.domain.1, target_count)
            .into_iter()
            .map(|value| Tick {
                at: axis.scale.to_axis(value, X_FLOOR),
                label: tick_label(value),
            })
            .collect()
    };
    match axis.scale {
        AxisScale::Linear => linear(),
        AxisScale::Log => {
            let ticks = log_ticks(axis.axis_range());
            if ticks.len() >= MIN_LOG_X_TICKS {
                ticks
            } else {
                linear()
            }
        }
    }
}

/// Decades when the axis spans several, else 1, 2 and 5 times each power of ten so that a
/// narrow range still has marks.
fn log_ticks(range: Domain) -> Vec<Tick> {
    if !range.0.is_finite() || !range.1.is_finite() || range.1 <= range.0 {
        return Vec::new();
    }
    let mantissas: &[f32] = if range.1 - range.0 >= MIN_DECADES_FOR_DECADE_TICKS {
        &LOG_SUBTICK_MANTISSAS[..1]
    } else {
        &LOG_SUBTICK_MANTISSAS
    };
    let first_decade = range.0.floor() as i32;
    let last_decade = range.1.ceil() as i32;
    (first_decade..=last_decade)
        .flat_map(|decade| {
            mantissas
                .iter()
                .map(move |mantissa| mantissa * 10f32.powi(decade))
        })
        .map(|value| Tick {
            at: value.log10(),
            label: log_value_label(value),
        })
        .filter(|tick| tick.at >= range.0 && tick.at <= range.1)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chart::zoom::XView;

    const FULL: Domain = (250.0, 1000.0);

    #[test]
    fn x_ticks_stay_on_whole_numbers_at_the_deepest_zoom() {
        let view = XView::new(FULL).zoomed_at(0.5, 1000.0);
        let (low, high) = view.visible();
        let ticks = nice_ticks(low, high, 7);
        assert!(!ticks.is_empty());
        assert!(ticks.iter().all(|tick| tick.fract() == 0.0), "{ticks:?}");
    }

    fn labels(ticks: &[Tick]) -> Vec<&str> {
        ticks.iter().map(|tick| tick.label.as_str()).collect()
    }

    #[test]
    fn a_log_x_axis_over_a_few_decades_has_a_tick_per_decade() {
        let axis = XAxis {
            domain: (10.0, 10_000.0),
            scale: AxisScale::Log,
        };
        assert_eq!(labels(&x_ticks(axis, 7)), ["10", "100", "1000", "10000"]);
    }

    #[test]
    fn a_log_x_axis_over_one_decade_adds_two_and_five() {
        let axis = XAxis {
            domain: (100.0, 1000.0),
            scale: AxisScale::Log,
        };
        assert_eq!(labels(&x_ticks(axis, 7)), ["100", "200", "500", "1000"]);
    }

    #[test]
    fn a_log_x_axis_under_a_decade_falls_back_to_linear_labels_at_log_positions() {
        let axis = XAxis {
            domain: FULL,
            scale: AxisScale::Log,
        };
        let ticks = x_ticks(axis, 7);
        assert!(ticks.len() >= MIN_LOG_X_TICKS, "{:?}", labels(&ticks));
        let (low, high) = axis.axis_range();
        assert!(ticks.iter().all(|tick| tick.at >= low && tick.at <= high));
        let first = &ticks[0];
        let value: f32 = first.label.parse().unwrap();
        assert!((first.at - value.log10()).abs() < 1e-5);
        let narrow = XAxis {
            domain: (1000.0, 1080.0),
            scale: AxisScale::Log,
        };
        assert!(x_ticks(narrow, 7).len() >= MIN_LOG_X_TICKS);
    }

    #[test]
    fn linear_x_ticks_are_the_round_values_inside_the_range() {
        let axis = XAxis {
            domain: (0.0, 100.0),
            scale: AxisScale::Linear,
        };
        let at: Vec<f32> = x_ticks(axis, 5).iter().map(|tick| tick.at).collect();
        assert_eq!(at, [0.0, 25.0, 50.0, 75.0, 100.0]);
    }

    #[test]
    fn a_wide_log_axis_has_a_tick_per_decade() {
        let ticks = y_ticks((-3.0, 0.0), AxisScale::Log, 3);
        assert_eq!(labels(&ticks), ["0.001", "0.01", "0.1", "1"]);
        assert!(ticks.iter().all(|tick| tick.at.fract().abs() < 1e-5));
    }

    #[test]
    fn a_narrow_log_axis_adds_two_and_five_so_it_is_never_empty() {
        let ticks = y_ticks((-1.75, -0.65), AxisScale::Log, 3);
        assert_eq!(labels(&ticks), ["0.02", "0.05", "0.1", "0.2"]);
    }

    #[test]
    fn linear_ticks_are_round_and_inside_the_range() {
        let ticks = y_ticks((0.0, 100.0), AxisScale::Linear, 5);
        let at: Vec<f32> = ticks.iter().map(|tick| tick.at).collect();
        assert_eq!(at, [0.0, 25.0, 50.0, 75.0, 100.0]);
        assert!(nice_ticks(3.0, 3.0, 5).is_empty());
        assert_eq!(tick_label(42.0), "42");
        assert_eq!(tick_label(0.3), "0.3");
    }

    #[test]
    fn linear_labels_show_the_decimals_the_step_needs() {
        let labels = |range| -> Vec<String> {
            y_ticks(range, AxisScale::Linear, 3)
                .into_iter()
                .map(|tick| tick.label)
                .collect()
        };
        assert_eq!(labels((0.0, 100.0)), ["0", "50", "100"]);
        assert_eq!(labels((0.0, 0.05)), ["0.00", "0.05"]);
        assert_eq!(labels((0.0, 1.0)), ["0.0", "0.5", "1.0"]);
    }

    #[test]
    fn log_labels_have_just_the_decimals_they_need() {
        assert_eq!(log_value_label(1.0), "1");
        assert_eq!(log_value_label(10.0), "10");
        assert_eq!(log_value_label(0.01), "0.01");
        assert_eq!(log_value_label(0.05), "0.05");
        assert_eq!(log_value_label(0.0002), "0.0002");
    }

    #[test]
    fn y_ticks_follow_the_zoomed_range() {
        let at = |range, scale| -> Vec<f32> {
            y_ticks(range, scale, 3)
                .iter()
                .map(|tick| tick.at)
                .collect()
        };
        assert_eq!(at((40.0, 60.0), AxisScale::Linear), [40.0, 50.0, 60.0]);
        assert_eq!(
            labels(&y_ticks((0.0, 0.2), AxisScale::Linear, 3)),
            ["0.0", "0.1", "0.2"]
        );
        assert_eq!(
            at((-2.0, -1.0), AxisScale::Log).first().copied(),
            Some(-2.0)
        );
    }

    #[test]
    fn a_log_y_range_too_narrow_for_marks_gets_round_values_at_log_positions() {
        let range = (0.0105f32.log10(), 0.0125f32.log10());
        let ticks = y_ticks(range, AxisScale::Log, 3);
        assert!(ticks.len() >= MIN_LOG_Y_TICKS, "{:?}", labels(&ticks));
        assert!(
            ticks
                .iter()
                .all(|tick| tick.at >= range.0 && tick.at <= range.1)
        );
        let first: f32 = ticks[0].label.parse().unwrap();
        assert!((ticks[0].at - first.log10()).abs() < 1e-4);
    }
}
