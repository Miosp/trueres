//! Charts and dots shared by the unit tests of the chart modules.

use trures_core::{Axis, AxisResult, Candidate, Decision};
use trures_engine::{AxisChecks, CandidateChecks, DescaleCurve, DescaleFit};

use super::model::{AxisChart, Domain, Dot};
use super::scale::{AxisScale, XAxis};

pub(super) fn linear(domain: Domain) -> XAxis {
    XAxis {
        domain,
        scale: AxisScale::Linear,
    }
}

pub(super) fn axis(
    length: usize,
    best: Option<usize>,
    scores: Vec<f32>,
    first_index: usize,
) -> AxisResult {
    let candidate = |size, score| Candidate {
        size,
        score,
        block_aligned: false,
    };
    AxisResult {
        axis: Axis::Horizontal,
        length,
        best: best.map(|size| candidate(size, 40.0)),
        decision: best.map(|_| Decision::Mirror),
        candidates: best.map(|size| candidate(size, 40.0)).into_iter().collect(),
        block_comb: false,
        evaluable: true,
        effective_detail: length,
        edge_sharpness: 0.0,
        flat_share: 0.0,
        detail_sufficient: true,
        first_index,
        scores,
        power_profile_log10: Vec::new(),
    }
}

pub(super) fn dot_with_pips(size: usize, descale: bool, jpeg: bool, block_aligned: bool) -> Dot {
    Dot {
        size,
        x: size as f32,
        source: None,
        score: 10.0,
        suggested: false,
        block_aligned,
        descale: descale.then(|| DescaleFit {
            kernel: "bicubic_b0_c0.5".to_owned(),
            relative_error: 0.01,
            dip_ratio: 5.0,
        }),
        jpeg_consistent: Some(jpeg),
    }
}

pub(super) fn chart_of(dots: Vec<Dot>) -> AxisChart {
    let mut chart = AxisChart::build("Width", &axis(1000, None, vec![], 0), 30.0, None);
    chart.domain = (0.0, 1000.0);
    chart.dots = dots;
    chart
}

pub(super) fn fit(dip_ratio: f32) -> DescaleFit {
    DescaleFit {
        kernel: "bilinear".to_owned(),
        relative_error: 0.012,
        dip_ratio,
    }
}

pub(super) fn checks(sizes: &[usize], jpeg: Option<bool>, dip_ratio: f32) -> AxisChecks {
    AxisChecks {
        length: 1000,
        candidates: sizes
            .iter()
            .map(|&size| CandidateChecks {
                size,
                classic_score: None,
                weighted_score: None,
                block_aligned: false,
                descale: Some(fit(dip_ratio)),
                jpeg_consistent: jpeg,
                jpeg_violation: None,
            })
            .collect(),
        descale_curve: Some(DescaleCurve {
            kernel: "bilinear".to_owned(),
            sizes: vec![250, 500, 750, 1000],
            relative_errors: vec![0.9, 0.05, 0.8, 1.0],
        }),
    }
}
