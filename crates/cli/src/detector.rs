//! Detector tuning flags shared by `analyze` and `bench`.

use clap::{Args, ValueEnum};
use trures_core::{DetectorParams, MirrorStatistic};

/// Command-line spelling of [`MirrorStatistic`].
#[derive(Clone, Copy, Debug, ValueEnum)]
enum StatisticArg {
    Classic,
    Weighted,
}

impl From<StatisticArg> for MirrorStatistic {
    fn from(arg: StatisticArg) -> Self {
        match arg {
            StatisticArg::Classic => Self::Classic,
            StatisticArg::Weighted => Self::Weighted,
        }
    }
}

#[derive(Args, Debug)]
pub struct DetectorArgs {
    /// How mirror evidence is measured. Each statistic has its own calibrated thresholds.
    #[arg(long, value_enum, default_value_t = StatisticArg::Classic)]
    statistic: StatisticArg,
    /// Mirror pairs examined per candidate size (at least 1). The weighted statistic uses it only
    /// as the edge margin of evaluated sizes.
    #[arg(long, value_parser = parse_range)]
    range: Option<usize>,
    /// Minimum robust score for a candidate to be reported (finite), for every input kind.
    #[arg(long, value_parser = parse_finite)]
    threshold: Option<f32>,
    /// Minimum robust score for block-codec (JPEG) inputs only; overrides the statistic's own.
    #[arg(long, value_parser = parse_finite)]
    block_codec_threshold: Option<f32>,
    /// Score at which a block harmonic counts toward a block comb (finite).
    #[arg(long, value_parser = parse_finite)]
    comb_peak_score: Option<f32>,
    /// Ignore candidates below this fraction of the axis length (0 up to, excluding, 1).
    #[arg(long, value_parser = parse_min_fraction)]
    min_fraction: Option<f32>,
    /// Joint score from which a proportional source is reported when neither axis found one
    /// alone (finite).
    #[arg(long, value_parser = parse_finite)]
    proportional_threshold: Option<f32>,
}

impl DetectorArgs {
    /// Detector defaults with any provided command-line overrides applied.
    pub fn detector_params(&self) -> DetectorParams {
        DetectorParams::for_statistic(self.statistic.into())
            .with_range(self.range)
            .with_threshold(self.threshold)
            .with_block_codec_threshold(self.block_codec_threshold)
            .with_comb_peak_score(self.comb_peak_score)
            .with_min_fraction(self.min_fraction)
            .with_proportional_threshold(self.proportional_threshold)
    }
}

fn parse_range(text: &str) -> Result<usize, String> {
    let range: usize = text.parse().map_err(|error| format!("{error}"))?;
    if range >= 1 {
        Ok(range)
    } else {
        Err("must be at least 1".to_owned())
    }
}

fn parse_finite(text: &str) -> Result<f32, String> {
    let value: f32 = text.parse().map_err(|error| format!("{error}"))?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err("must be a finite number".to_owned())
    }
}

fn parse_min_fraction(text: &str) -> Result<f32, String> {
    let fraction = parse_finite(text)?;
    if (0.0..1.0).contains(&fraction) {
        Ok(fraction)
    } else {
        Err("must be in [0, 1)".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use trures_core::InputCodec;

    #[test]
    fn range_must_be_positive() {
        assert_eq!(parse_range("12"), Ok(12));
        assert!(parse_range("0").is_err());
        assert!(parse_range("-3").is_err());
        assert!(parse_range("x").is_err());
    }

    #[test]
    fn finite_values_only() {
        assert_eq!(parse_finite("-2.5"), Ok(-2.5));
        assert!(parse_finite("NaN").is_err());
        assert!(parse_finite("inf").is_err());
    }

    #[test]
    fn min_fraction_is_half_open_unit_interval() {
        assert_eq!(parse_min_fraction("0"), Ok(0.0));
        assert_eq!(parse_min_fraction("0.99"), Ok(0.99));
        assert!(parse_min_fraction("1").is_err());
        assert!(parse_min_fraction("-0.1").is_err());
        assert!(parse_min_fraction("NaN").is_err());
    }

    #[test]
    fn overrides_replace_only_the_given_fields() {
        let args = DetectorArgs {
            statistic: StatisticArg::Classic,
            range: Some(5),
            threshold: None,
            block_codec_threshold: None,
            comb_peak_score: None,
            min_fraction: Some(0.2),
            proportional_threshold: None,
        };
        let params = args.detector_params();
        let defaults = DetectorParams::default();
        assert_eq!((params.range, params.min_fraction), (5, 0.2));
        assert_eq!(params.threshold, defaults.threshold);
    }

    fn weighted_args(threshold: Option<f32>, block_codec_threshold: Option<f32>) -> DetectorArgs {
        DetectorArgs {
            statistic: StatisticArg::Weighted,
            range: None,
            threshold,
            block_codec_threshold,
            comb_peak_score: None,
            min_fraction: None,
            proportional_threshold: None,
        }
    }

    #[test]
    fn weighted_statistic_brings_its_own_thresholds() {
        let params = weighted_args(None, None).detector_params();
        assert_eq!(
            params,
            DetectorParams::for_statistic(MirrorStatistic::Weighted)
        );
    }

    #[test]
    fn explicit_threshold_applies_to_block_codec_inputs_too() {
        let params = weighted_args(Some(7.0), None).detector_params();
        assert_eq!(params.for_input(InputCodec::BlockTransform).threshold, 7.0);
        let params = weighted_args(Some(7.0), Some(30.0)).detector_params();
        assert_eq!(params.for_input(InputCodec::BlockTransform).threshold, 30.0);
        assert_eq!(params.for_input(InputCodec::Other).threshold, 7.0);
    }
}
