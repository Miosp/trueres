//! How values are laid out along an axis, linear or log, and the x axis as drawn.

use super::model::Domain;

/// The smallest x a log axis shows, in pixels.
pub(super) const X_FLOOR: f32 = 1.0;
/// Where every x of a range with no width is drawn: mid-plot.
const COLLAPSED_FRACTION: f32 = 0.5;
/// Floor of a log scale whose data has no positive value to take one from.
const FALLBACK_LOG_FLOOR: f32 = 1e-4;

/// How values are laid out along an axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AxisScale {
    Linear,
    Log,
}

impl AxisScale {
    pub(crate) const ALL: [AxisScale; 2] = [AxisScale::Linear, AxisScale::Log];

    pub(crate) fn label(self) -> &'static str {
        match self {
            AxisScale::Linear => "lin",
            AxisScale::Log => "log",
        }
    }

    /// Where `value` sits on the axis. A log axis cannot show zero or negative values, so they
    /// are drawn at `floor`, the smallest value it shows.
    pub(super) fn to_axis(self, value: f32, floor: f32) -> f32 {
        match self {
            AxisScale::Linear => value,
            AxisScale::Log => value.max(floor).log10(),
        }
    }

    /// The value at position `axis`; the inverse of [`AxisScale::to_axis`] above the floor.
    pub(super) fn value_of_axis(self, axis: f32) -> f32 {
        match self {
            AxisScale::Linear => axis,
            AxisScale::Log => 10f32.powf(axis),
        }
    }
}

/// The smallest positive finite value, which a log axis may start at; a data set without one
/// falls back to a fixed floor.
pub(super) fn log_floor(values: impl Iterator<Item = f32>) -> f32 {
    let smallest = values
        .filter(|value| value.is_finite() && *value > 0.0)
        .fold(f32::INFINITY, f32::min);
    if smallest.is_finite() {
        smallest
    } else {
        FALLBACK_LOG_FLOOR
    }
}

/// The x axis as drawn: the range on show and how it is laid out. Sizes are whole pixels, so a
/// log axis starts at one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct XAxis {
    pub(crate) domain: Domain,
    pub(crate) scale: AxisScale,
}

impl XAxis {
    /// The shown range in axis units.
    pub(super) fn axis_range(self) -> Domain {
        axis_domain(self.domain, self.scale)
    }

    /// Where `x` sits across the plot, `0..=1` inside the shown range.
    pub(crate) fn fraction(self, x: f32) -> f32 {
        self.fraction_of_axis(self.scale.to_axis(x, X_FLOOR))
    }

    /// Like [`XAxis::fraction`] for a position already in axis units, such as a [`Tick`]'s.
    pub(super) fn fraction_of_axis(self, position: f32) -> f32 {
        let (low, high) = self.axis_range();
        // A log axis whose whole range sits below its floor collapses to one point.
        if high > low {
            (position - low) / (high - low)
        } else {
            COLLAPSED_FRACTION
        }
    }

    /// The x at `fraction` of the way across the plot.
    pub(super) fn value_at(self, fraction: f32) -> f32 {
        let (low, high) = self.axis_range();
        self.scale.value_of_axis(low + fraction * (high - low))
    }
}

pub(super) fn axis_domain(domain: Domain, scale: AxisScale) -> Domain {
    (
        scale.to_axis(domain.0, X_FLOOR),
        scale.to_axis(domain.1, X_FLOOR),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chart::layout::Layout;

    const FULL: Domain = (250.0, 1000.0);

    #[test]
    fn x_positions_round_trip_through_the_fraction_on_both_scales() {
        for scale in AxisScale::ALL {
            let axis = XAxis {
                domain: FULL,
                scale,
            };
            assert!(axis.fraction(FULL.0).abs() < 1e-6);
            assert!((axis.fraction(FULL.1) - 1.0).abs() < 1e-6);
            for x in [250.0, 400.0, 640.0, 1000.0] {
                assert!((axis.value_at(axis.fraction(x)) - x).abs() < 1e-2 * x / 100.0);
            }
        }
        let log = XAxis {
            domain: FULL,
            scale: AxisScale::Log,
        };
        assert!(
            log.fraction(500.0)
                > XAxis {
                    scale: AxisScale::Linear,
                    ..log
                }
                .fraction(500.0)
        );
    }

    #[test]
    fn a_log_x_axis_never_takes_the_log_of_a_non_positive_size() {
        let axis = XAxis {
            domain: (0.0, 100.0),
            scale: AxisScale::Log,
        };
        assert!(axis.axis_range().0.is_finite());
        assert!(axis.fraction(-5.0).is_finite());
    }

    #[test]
    fn a_log_axis_puts_non_positive_values_at_its_floor() {
        let floor = 0.01;
        assert_eq!(AxisScale::Log.to_axis(0.0, floor), floor.log10());
        assert_eq!(AxisScale::Log.to_axis(-3.0, floor), floor.log10());
        assert_eq!(AxisScale::Log.to_axis(1.0, floor), 0.0);
        assert_eq!(AxisScale::Linear.to_axis(-3.0, floor), -3.0);
    }

    #[test]
    fn the_log_floor_is_the_smallest_positive_value_or_a_fallback() {
        assert_eq!(log_floor([0.0, -1.0, 0.5, 0.2, f32::NAN].into_iter()), 0.2);
        assert_eq!(log_floor([0.0, -1.0].into_iter()), FALLBACK_LOG_FLOOR);
        assert_eq!(log_floor(std::iter::empty()), FALLBACK_LOG_FLOOR);
    }

    #[test]
    fn a_log_axis_below_its_floor_draws_mid_plot_instead_of_nan() {
        let axis = XAxis {
            domain: (0.2, 0.9),
            scale: AxisScale::Log,
        };
        assert_eq!(axis.fraction(0.5), COLLAPSED_FRACTION);
    }

    #[test]
    fn y_positions_map_through_the_visible_range() {
        let visible = (25.0, 75.0);
        let (top, bottom) = (10.0, 110.0);
        assert_eq!(Layout::y_px(top, bottom, 25.0, visible), bottom);
        assert_eq!(Layout::y_px(top, bottom, 75.0, visible), top);
        assert_eq!(Layout::y_px(top, bottom, 50.0, visible), 60.0);
        assert!(Layout::y_px(top, bottom, 100.0, visible) < top);
    }
}
