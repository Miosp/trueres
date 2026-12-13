//! What the top bar and the charts show about a finished analysis.

use std::rc::Rc;
use std::time::Instant;

use trures_core::Basis;
use trures_engine::FileReport;

use crate::candidates::{
    Size, candidate_chips, proportional_sizes, proportional_source, suggestion,
};
use crate::chart::{AxisChart, ChartView};
use crate::report_text::{self, Chip};

/// Charts of one axis each, width then height; the aspect-ratio chart follows them.
pub(crate) const AXIS_CHARTS: usize = 2;
pub(crate) const PROPORTIONAL_CHART: usize = AXIS_CHARTS;
pub(crate) const CHART_COUNT: usize = AXIS_CHARTS + 1;

pub(crate) struct Insight {
    pub(crate) charts: [Rc<AxisChart>; CHART_COUNT],
    /// How the user zoomed and scaled each chart.
    pub(crate) views: [ChartView; CHART_COUNT],
    /// The per-axis charts are unfolded: from the start when the axes were scaled differently,
    /// since the aspect-ratio chart then does not explain the frame.
    pub(crate) per_axis_open: bool,
    /// How often the user folded or unfolded the section, so each change animates on its own.
    pub(crate) per_axis_toggles: usize,
    pub(crate) per_axis_toggled_at: Option<Instant>,
    /// What each axis found alone, shown while the section is folded.
    pub(crate) per_axis_summary: String,
    pub(crate) chip: Chip,
    pub(crate) chips: Vec<Size>,
    /// The size the detector found, which the downscale test starts from.
    pub(crate) suggested: Option<Size>,
    pub(crate) notes: Vec<String>,
}

/// The report must carry an analysis.
pub(crate) fn build(report: &FileReport) -> Insight {
    let analysis = report
        .analysis
        .as_ref()
        .expect("insight is only built for analyzed reports");
    let threshold = report
        .detector
        .as_ref()
        .map(|detector| detector.threshold)
        .unwrap_or_default();
    let checks = report.checks.as_ref();
    let proportional_threshold = report
        .detector
        .as_ref()
        .map(|detector| detector.proportional.threshold)
        .unwrap_or_default();
    let proportional = report
        .proportional
        .as_ref()
        .expect("an analyzed report carries its proportional reading");
    let charts = [
        Rc::new(AxisChart::build(
            "Width",
            &analysis.width,
            threshold,
            checks.map(|checks| &checks.width),
        )),
        Rc::new(AxisChart::build(
            "Height",
            &analysis.height,
            threshold,
            checks.map(|checks| &checks.height),
        )),
        Rc::new(AxisChart::build_proportional(
            (analysis.width.length, analysis.height.length),
            proportional,
            proportional_threshold,
        )),
    ];
    let suggested = suggestion(analysis, proportional_source(report));
    Insight {
        views: charts.each_ref().map(|chart| ChartView::new(chart)),
        per_axis_open: report.verdict_basis == Some(Basis::PerAxis)
            || !charts[PROPORTIONAL_CHART].has_data(),
        per_axis_toggles: 0,
        per_axis_toggled_at: None,
        per_axis_summary: report_text::per_axis_summary(analysis),
        charts,
        chip: report_text::result_chip(report),
        chips: candidate_chips(analysis, suggested, &proportional_sizes(report), checks),
        suggested,
        notes: report_text::media_notes(report),
    }
}
