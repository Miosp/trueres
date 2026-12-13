//! Aggregation of per-file results into the rates, breakdowns and rankings the report shows.

use std::collections::BTreeMap;
use std::iter::Sum;
use std::ops;

use serde::Serialize;
use trures_core::{Basis, Decision};
use trures_dataset::ManifestEntry;

use super::scoring::{AxisFinding, FileResult, Outcome};

const CLEAN_DEGRADATION: &str = "clean";
const NATIVE_LABEL: &str = "native";
const NO_BASIS_LABEL: &str = "none";
const PERCENT: f64 = 100.0;

fn kernel_label(entry: &ManifestEntry) -> &str {
    entry.kernel.as_deref().unwrap_or(NATIVE_LABEL)
}

fn scale_label(entry: &ManifestEntry) -> String {
    entry
        .cell
        .clone()
        .or_else(|| entry.scale.map(|scale| scale.to_string()))
        .unwrap_or_else(|| NATIVE_LABEL.to_owned())
}

fn basis_label(basis: Option<Basis>) -> String {
    basis.map_or_else(|| NO_BASIS_LABEL.to_owned(), |basis| basis.to_string())
}

/// Counts of samples in a group that were hit, out of `total`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub(super) struct Tally {
    pub(super) total: usize,
    pub(super) hits: usize,
}

impl Tally {
    fn record(&mut self, hit: bool) {
        self.total += 1;
        self.hits += usize::from(hit);
    }

    /// `None` for an empty group, so empty groups never read as 0% or 100%.
    pub(super) fn percent(&self) -> Option<f64> {
        (self.total > 0).then(|| self.hits as f64 / self.total as f64 * PERCENT)
    }
}

impl ops::Add for Tally {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            total: self.total + other.total,
            hits: self.hits + other.hits,
        }
    }
}

impl Sum for Tally {
    fn sum<I: Iterator<Item = Self>>(tallies: I) -> Self {
        tallies.fold(Self::default(), |sum, tally| sum + tally)
    }
}

/// Outcome counts over the same upscaled samples. `wrong` is what remains without any
/// explanation: a wrong size, or nothing found on an axis with enough detail.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub(super) struct Rates {
    pub(super) exact: Tally,
    /// Every axis found to within a pixel of the truth (includes `exact`).
    pub(super) within_one: Tally,
    pub(super) ambiguous: Tally,
    pub(super) insufficient: Tally,
    pub(super) wrong: Tally,
    /// Samples where some axis reported a size other than the truth. A subset of `wrong`,
    /// and the costly kind: the tool asserted something false instead of staying silent.
    pub(super) confidently_wrong: Tally,
}

impl Rates {
    fn record(&mut self, result: &FileResult) {
        let outcome = result.outcome;
        self.exact.record(outcome == Outcome::Correct);
        self.within_one.record(result.is_within_one());
        self.ambiguous.record(outcome == Outcome::Ambiguous);
        self.insufficient
            .record(outcome == Outcome::InsufficientDetail);
        self.wrong.record(outcome == Outcome::Wrong);
        self.confidently_wrong.record(result.is_confidently_wrong());
    }
}

pub(super) type Breakdown = BTreeMap<String, Rates>;

/// Native samples tallied per degradation.
pub(super) type NativeBreakdown = BTreeMap<String, Tally>;

/// How many axes each rule decided, per degradation.
pub(super) type DecisionCounts = BTreeMap<String, BTreeMap<Decision, usize>>;

#[derive(Debug, Default, Serialize)]
pub(super) struct Summary {
    /// Rates over all upscaled samples.
    pub(super) overall: Rates,
    /// Rates over upscaled samples of the clean degradation.
    pub(super) clean: Rates,
    /// Native samples where a source size was wrongly reported (`hits` = false positives).
    pub(super) native_false_positives: NativeBreakdown,
    /// Native samples with no `best` but an axis too soft to judge (`hits` = insufficient).
    pub(super) native_insufficient: NativeBreakdown,
    pub(super) by_degradation: Breakdown,
    pub(super) by_degradation_kernel: Breakdown,
    pub(super) by_scale: Breakdown,
    pub(super) by_degradation_scale: Breakdown,
    /// Lossless against JPEG files.
    pub(super) by_container: Breakdown,
    /// Special constructions (crops, align corners, per-axis scales) by container.
    pub(super) by_cell: Breakdown,
    /// Axes (of upscaled and native samples) that ended with their own `best`, by the rule that
    /// chose it; sizes inferred from the aspect ratio are not counted.
    pub(super) decisions_by_degradation: DecisionCounts,
    /// Samples by the reading their verdict used (`none` when nothing was found upscaled).
    pub(super) verdict_basis: BTreeMap<String, usize>,
    /// Samples that failed to load; excluded from every rate above.
    pub(super) errors: usize,
}

impl Summary {
    fn record(&mut self, result: &FileResult) {
        let entry = &result.entry;
        if result.outcome == Outcome::Error {
            self.errors += 1;
            return;
        }
        *self
            .verdict_basis
            .entry(basis_label(result.basis))
            .or_default() += 1;
        for decision in [&result.width, &result.height]
            .into_iter()
            .flatten()
            .filter_map(|finding| finding.decision)
        {
            *self
                .decisions_by_degradation
                .entry(entry.degradation.clone())
                .or_default()
                .entry(decision)
                .or_default() += 1;
        }
        if entry.is_native() {
            self.record_native(result);
        } else {
            self.record_upscaled(result);
        }
    }

    fn record_native(&mut self, result: &FileResult) {
        let degradation = &result.entry.degradation;
        for (tallies, hit) in [
            (
                &mut self.native_false_positives,
                result.outcome == Outcome::Wrong,
            ),
            (
                &mut self.native_insufficient,
                result.outcome == Outcome::InsufficientDetail,
            ),
        ] {
            tallies.entry(degradation.clone()).or_default().record(hit);
        }
    }

    fn record_upscaled(&mut self, result: &FileResult) {
        let entry = &result.entry;
        self.overall.record(result);
        if entry.degradation == CLEAN_DEGRADATION {
            self.clean.record(result);
        }
        let degradation = &entry.degradation;
        let scale = scale_label(entry);
        for (breakdown, key) in [
            (&mut self.by_degradation, degradation.clone()),
            (
                &mut self.by_degradation_kernel,
                format!("{degradation} / {}", kernel_label(entry)),
            ),
            (&mut self.by_scale, format!("x{scale}")),
            (
                &mut self.by_degradation_scale,
                format!("{degradation} / x{scale}"),
            ),
            (&mut self.by_container, entry.container().to_string()),
        ] {
            breakdown.entry(key).or_default().record(result);
        }
        if let Some(cell) = &entry.cell {
            self.by_cell
                .entry(format!("{cell} / {}", entry.container()))
                .or_default()
                .record(result);
        }
    }
}

pub(super) fn summarize(results: &[FileResult]) -> Summary {
    let mut summary = Summary::default();
    for result in results {
        summary.record(result);
    }
    summary
}

/// How far a wrong result is from the truth: relative size error per axis, 1.0 for a miss.
fn failure_severity(result: &FileResult) -> f64 {
    let (Some(width), Some(height)) = (&result.width, &result.height) else {
        return f64::INFINITY;
    };
    let entry = &result.entry;
    let axis_error = |finding: &AxisFinding, truth: Option<usize>| {
        let expected = truth.unwrap_or(finding.length) as f64;
        finding.best_size().map_or(
            if truth.is_some_and(|truth| truth < finding.length) {
                1.0
            } else {
                0.0
            },
            |found| (found as f64 - expected).abs() / expected,
        )
    };
    axis_error(width, entry.true_width) + axis_error(height, entry.true_height)
}

pub(super) fn worst_failures(results: &[FileResult], count: usize) -> Vec<&FileResult> {
    let mut failures: Vec<&FileResult> = results
        .iter()
        .filter(|r| matches!(r.outcome, Outcome::Wrong | Outcome::Error))
        .collect();
    failures.sort_by(|a, b| {
        failure_severity(b)
            .total_cmp(&failure_severity(a))
            .then_with(|| a.entry.file.cmp(&b.entry.file))
    });
    failures.truncate(count);
    failures
}

#[cfg(test)]
mod tests {
    use super::super::scoring::fixtures::*;
    use super::*;

    #[test]
    fn cell_label_replaces_the_scale_in_breakdowns() {
        let mut cropped = entry("clean", Some("bilinear"), Some(2.0));
        assert_eq!(scale_label(&cropped), "2");
        cropped.cell = Some("crop3".to_owned());
        assert_eq!(scale_label(&cropped), "crop3");
    }

    #[test]
    fn tally_percent_handles_empty_and_partial() {
        assert_eq!(Tally::default().percent(), None);
        let mut tally = Tally::default();
        tally.record(true);
        tally.record(false);
        tally.record(true);
        tally.record(true);
        assert_eq!(tally.percent(), Some(75.0));
    }

    #[test]
    fn insufficient_samples_are_counted_per_group() {
        let results = vec![
            result_of(
                entry("clean", Some("bilinear"), Some(2.0)),
                soft_finding(1280),
                soft_finding(720),
            ),
            result_of(
                entry("clean", None, None),
                soft_finding(1280),
                finding(720, None),
            ),
            result_of(
                entry("clean", None, None),
                finding(1280, None),
                finding(720, None),
            ),
        ];
        let summary = summarize(&results);
        let tally = |total, hits| Tally { total, hits };
        assert_eq!(summary.clean.insufficient, tally(1, 1));
        assert_eq!(summary.clean.wrong, tally(1, 0));
        assert_eq!(summary.by_degradation["clean"].insufficient, tally(1, 1));
        assert_eq!(summary.native_insufficient["clean"], tally(2, 1));
        assert_eq!(summary.native_false_positives["clean"], tally(2, 0));
    }

    #[test]
    fn summary_aggregates_every_breakdown() {
        let results = vec![
            result(
                entry("clean", Some("bilinear"), Some(2.0)),
                Some(640),
                Some(360),
            ),
            result(
                entry("clean", Some("bilinear"), Some(3.0)),
                Some(640),
                Some(300),
            ),
            result(
                entry("jpeg75", Some("bilinear"), Some(2.0)),
                Some(640),
                Some(360),
            ),
            result(entry("clean", None, None), None, None),
            result(entry("clean", None, None), Some(500), None),
        ];
        let summary = summarize(&results);
        let exact = |total, hits| Tally { total, hits };

        assert_eq!(summary.overall.exact, exact(3, 2));
        assert_eq!(summary.clean.exact, exact(2, 1));
        assert_eq!(summary.by_degradation["jpeg75"].exact, exact(1, 1));
        assert_eq!(
            summary.by_degradation_kernel["clean / bilinear"].exact,
            exact(2, 1)
        );
        assert_eq!(summary.by_scale["x2"].exact, exact(2, 2));
        assert_eq!(summary.by_scale["x3"].exact, exact(1, 0));
        assert_eq!(
            summary.by_degradation_scale["clean / x3"].exact,
            exact(1, 0)
        );
        assert_eq!(summary.native_false_positives["clean"], exact(2, 1));
    }

    #[test]
    fn ambiguous_samples_are_counted_apart_from_exact_ones() {
        let upscaled = entry("jpeg75", Some("bilinear"), Some(2.0));
        let ambiguous = result_of(
            upscaled,
            ambiguous_finding(1280, 640),
            ambiguous_finding(720, 360),
        );
        let summary = summarize(&[ambiguous]);
        assert_eq!(summary.overall.exact, Tally { total: 1, hits: 0 });
        assert_eq!(summary.overall.ambiguous, Tally { total: 1, hits: 1 });
    }

    #[test]
    fn errored_entries_have_their_own_bucket() {
        let results = vec![
            failed(entry("clean", Some("bilinear"), Some(2.0))),
            failed(entry("clean", None, None)),
        ];
        let summary = summarize(&results);
        assert_eq!(summary.errors, 2);
        assert_eq!(summary.overall, Rates::default());
        assert!(summary.native_false_positives.is_empty());
    }

    #[test]
    fn worst_failures_rank_by_distance_from_truth() {
        let results = vec![
            result(
                entry("clean", Some("bilinear"), Some(2.0)),
                Some(640),
                Some(360),
            ),
            result(
                entry("noise2", Some("bilinear"), Some(2.0)),
                Some(630),
                Some(360),
            ),
            result(entry("jpeg75", Some("bilinear"), Some(2.0)), None, None),
        ];
        let worst = worst_failures(&results, 5);
        assert_eq!(worst.len(), 2);
        assert_eq!(worst[0].entry.degradation, "jpeg75");
        assert_eq!(worst[1].entry.degradation, "noise2");
    }
}
