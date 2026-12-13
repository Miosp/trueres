//! Plain-text rendering of the bench summary.

use std::fmt::{self, Display, Write as _};

use trures_engine::{AlignmentMarks, format_candidate};

use super::scoring::FileResult;
use super::summary::{
    Breakdown, DecisionCounts, NativeBreakdown, Rates, Summary, Tally, worst_failures,
};

const NOT_APPLICABLE: &str = "n/a";
const NO_FINDING_LABEL: &str = "none";
const NATIVE_LABEL: &str = "native";
const WORST_FAILURE_COUNT: usize = 10;
const SHOWN_CANDIDATES: usize = 3;
const LABEL_WIDTH: usize = 40;

fn format_percent(percent: Option<f64>) -> String {
    percent.map_or_else(|| format!("{NOT_APPLICABLE:>6} "), |p| format!("{p:6.1}%"))
}

fn format_tally(tally: &Tally) -> String {
    format!(
        "{}  ({}/{})",
        format_percent(tally.percent()),
        tally.hits,
        tally.total
    )
}

fn format_rates(rates: &Rates) -> String {
    format!(
        "exact {}  within1 {}  ambiguous {}  insufficient {}  wrong {}  confidently wrong {}",
        format_tally(&rates.exact),
        format_tally(&rates.within_one),
        format_tally(&rates.ambiguous),
        format_tally(&rates.insufficient),
        format_tally(&rates.wrong),
        format_tally(&rates.confidently_wrong)
    )
}

/// A pass/fail threshold on a percentage.
#[derive(Clone, Copy)]
enum Gate {
    AtLeast { name: &'static str, percent: f64 },
    AtMost { name: &'static str, percent: f64 },
}

#[derive(Clone, Copy)]
enum Verdict {
    Pass,
    Fail,
    NotApplicable,
}

impl Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::NotApplicable => NOT_APPLICABLE,
        })
    }
}

impl Gate {
    /// Not applicable when there is nothing to judge, so an empty group can't pass vacuously.
    fn verdict(self, measured: Option<f64>) -> Verdict {
        let Some(measured) = measured else {
            return Verdict::NotApplicable;
        };
        let passes = match self {
            Self::AtLeast { percent, .. } => measured >= percent,
            Self::AtMost { percent, .. } => measured <= percent,
        };
        if passes { Verdict::Pass } else { Verdict::Fail }
    }
}

impl Display for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AtLeast { name, percent } => write!(f, "{name} >= {percent}%"),
            Self::AtMost { name, percent } => write!(f, "{name} <= {percent}%"),
        }
    }
}

const CLEAN_EXACT_GATE: Gate = Gate::AtLeast {
    name: "exact target",
    percent: 95.0,
};
const CLEAN_UNEXPLAINED_GATE: Gate = Gate::AtMost {
    name: "limit",
    percent: 2.0,
};
const NATIVE_FALSE_POSITIVE_GATE: Gate = Gate::AtMost {
    name: "limit",
    percent: 5.0,
};
const NATIVE_INSUFFICIENT_GATE: Gate = Gate::AtMost {
    name: "limit",
    percent: 20.0,
};

fn render_breakdown(out: &mut String, title: &str, breakdown: &Breakdown) {
    let _ = writeln!(out, "\n{title}");
    for (label, rates) in breakdown {
        let _ = writeln!(out, "  {label:<LABEL_WIDTH$}{}", format_rates(rates));
    }
}

fn render_native_breakdown(out: &mut String, title: &str, tallies: &NativeBreakdown) {
    let _ = writeln!(out, "\n{title}");
    for (label, tally) in tallies {
        let _ = writeln!(out, "  {label:<LABEL_WIDTH$}{}", format_tally(tally));
    }
}

fn render_decisions(out: &mut String, decisions: &DecisionCounts) {
    let _ = writeln!(out, "\naxis decisions by degradation");
    for (label, counts) in decisions {
        let counts = counts
            .iter()
            .map(|(decision, count)| format!("{decision} {count}"))
            .collect::<Vec<_>>()
            .join("  ");
        let _ = writeln!(out, "  {label:<LABEL_WIDTH$}{counts}");
    }
}

pub(super) fn render_summary(results: &[FileResult], summary: &Summary) -> String {
    let mut out = String::new();
    let native_total: Tally = summary.native_false_positives.values().copied().sum();
    let native_insufficient_total: Tally = summary.native_insufficient.values().copied().sum();
    let _ = writeln!(
        out,
        "files {}  upscaled {}  native {}  errors {}",
        results.len(),
        summary.overall.exact.total,
        native_total.total,
        summary.errors
    );
    let _ = writeln!(
        out,
        "\n{:<LABEL_WIDTH$}{}",
        "all upscaled",
        format_rates(&summary.overall)
    );
    let gated_lines = [
        (
            "clean upscaled",
            format_rates(&summary.clean),
            CLEAN_EXACT_GATE,
            summary.clean.exact.percent(),
        ),
        (
            "clean wrong or none, unexplained",
            format_tally(&summary.clean.wrong),
            CLEAN_UNEXPLAINED_GATE,
            summary.clean.wrong.percent(),
        ),
        (
            "native false positives",
            format_tally(&native_total),
            NATIVE_FALSE_POSITIVE_GATE,
            native_total.percent(),
        ),
        (
            "native insufficient detail",
            format_tally(&native_insufficient_total),
            NATIVE_INSUFFICIENT_GATE,
            native_insufficient_total.percent(),
        ),
    ];
    for (label, measured, gate, percent) in gated_lines {
        let _ = writeln!(
            out,
            "{label:<LABEL_WIDTH$}{measured}  [{gate}: {}]",
            gate.verdict(percent)
        );
    }

    let bases = summary
        .verdict_basis
        .iter()
        .map(|(label, count)| format!("{label} {count}"))
        .collect::<Vec<_>>()
        .join("  ");
    let _ = writeln!(out, "{:<LABEL_WIDTH$}{bases}", "verdict basis");

    render_native_breakdown(
        &mut out,
        "native false positives by degradation",
        &summary.native_false_positives,
    );
    render_native_breakdown(
        &mut out,
        "native insufficient detail by degradation",
        &summary.native_insufficient,
    );
    render_breakdown(&mut out, "by degradation", &summary.by_degradation);
    render_breakdown(
        &mut out,
        "by degradation / kernel",
        &summary.by_degradation_kernel,
    );
    render_breakdown(&mut out, "by container", &summary.by_container);
    render_breakdown(&mut out, "by cell / container", &summary.by_cell);
    render_breakdown(&mut out, "by scale", &summary.by_scale);
    render_breakdown(
        &mut out,
        "by degradation / scale",
        &summary.by_degradation_scale,
    );

    render_decisions(&mut out, &summary.decisions_by_degradation);

    let _ = writeln!(out, "\n{WORST_FAILURE_COUNT} worst failures");
    for result in worst_failures(results, WORST_FAILURE_COUNT) {
        out.push_str(&format_failure(result));
    }
    out
}

fn format_failure(result: &FileResult) -> String {
    let entry = &result.entry;
    let expected = entry
        .true_size()
        .map_or_else(|| NATIVE_LABEL.to_owned(), |(w, h)| format!("{w}x{h}"));
    let mut out = format!("  {}  expected {expected}\n", entry.file);
    if let Some(error) = &result.error {
        let _ = writeln!(out, "    error: {error}");
        return out;
    }
    for (name, finding) in [("width ", &result.width), ("height", &result.height)] {
        let Some(finding) = finding else { continue };
        let best = finding.best.as_ref().map_or_else(
            || NO_FINDING_LABEL.to_owned(),
            |c| format_candidate(c, AlignmentMarks::Hide),
        );
        let top = finding
            .candidates
            .iter()
            .take(SHOWN_CANDIDATES)
            .map(|c| format_candidate(c, AlignmentMarks::Show))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "    {name} best {best}  top {top}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::scoring::fixtures::*;
    use super::super::summary::summarize;
    use super::*;

    #[test]
    fn rendered_summary_reports_acceptance_verdicts() {
        let results = vec![
            result(
                entry("clean", Some("bilinear"), Some(2.0)),
                Some(640),
                Some(360),
            ),
            result(entry("clean", None, None), None, None),
        ];
        let text = render_summary(&results, &summarize(&results));
        assert!(text.contains("exact  100.0%  (1/1)"));
        assert!(text.contains("[exact target >= 95%: PASS]"));
        assert!(text.contains("[limit <= 5%: PASS]"));
    }

    #[test]
    fn empty_groups_render_not_applicable_instead_of_passing() {
        let results = vec![failed(entry("clean", Some("bilinear"), Some(2.0)))];
        let text = render_summary(&results, &summarize(&results));
        assert!(text.contains("[exact target >= 95%: n/a]"), "{text}");
        assert!(text.contains("[limit <= 5%: n/a]"), "{text}");
        assert!(!text.contains("PASS"));
    }
}
