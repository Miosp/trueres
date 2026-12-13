//! The analysis charts of an axis: the data they show, where things sit in them, what the user
//! may zoom, and how they are painted.

#[cfg(test)]
mod fixtures;
mod layout;
mod model;
mod paint;
mod scale;
mod ticks;
mod zoom;

pub(crate) use layout::{Hit, LEFT_GUTTER, Layout, RIGHT_PADDING};
pub(crate) use model::{AxisChart, PlotKind};
pub(crate) use paint::{ChartState, paint};
pub(crate) use scale::AxisScale;
pub(crate) use zoom::ChartView;
