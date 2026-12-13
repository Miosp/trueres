//! Quantization-cell attribution of JPEG upscales, and the verdict tiers built on the evidence.

use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageEncoder};
use trures_core::resample::{Kernel, resize};
use trures_core::synth::{add_gaussian_noise, natural_field};
use trures_core::{Decision, DetectorParams, Plane};
use trures_engine::{
    CancelToken, Engine, EngineConfig, EvidenceBasis, FileReport, StillChecks, Verdict,
    analyze_image_with,
};

const SOURCE: (usize, usize) = (300, 200);
/// 1.6x on both axes: the source sits on the `j = 5` comb harmonic of 480 and of 320.
const UPSCALED: (usize, usize) = (480, 320);
const NATURAL_BETA: f32 = 1.0;
const SEED: u64 = 41;
const QUALITY: u8 = 90;
const CODE_MAX: f32 = 255.0;
const BAR_ROWS: usize = 64;

fn upscaled_plane() -> Plane {
    let source = natural_field(SOURCE.0, SOURCE.1, NATURAL_BETA, SEED);
    resize(&source, UPSCALED.0, UPSCALED.1, Kernel::MITCHELL)
}

fn codes(plane: &Plane) -> Vec<u8> {
    plane
        .data()
        .iter()
        .map(|&v| (v * CODE_MAX).round().clamp(0.0, CODE_MAX) as u8)
        .collect()
}

fn write_jpeg(name: &str, plane: &Plane) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("trures_{}_{name}.jpg", std::process::id()));
    let mut jpeg = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg, QUALITY)
        .write_image(
            &codes(plane),
            plane.width() as u32,
            plane.height() as u32,
            ExtendedColorType::L8,
        )
        .unwrap();
    std::fs::write(&path, jpeg).unwrap();
    path
}

fn analyze(path: &std::path::Path) -> FileReport {
    let report =
        Engine::new(EngineConfig::default()).analyze_path(path, &CancelToken::new(), |_| {});
    std::fs::remove_file(path).ok();
    report
}

#[test]
fn the_checks_report_the_quantization_test_for_each_testable_candidate() {
    let path = write_jpeg("checks", &upscaled_plane());
    let engine = Engine::new(EngineConfig {
        checks: true,
        ..EngineConfig::default()
    });
    let report = engine.analyze_path(&path, &CancelToken::new(), |_| {});
    std::fs::remove_file(&path).ok();
    let checks = report.checks.as_ref().expect("a JPEG has checks");
    let candidate = |size: usize| {
        checks
            .width
            .candidates
            .iter()
            .find(|candidate| candidate.size == size)
            .unwrap_or_else(|| panic!("no candidate {size}"))
    };
    let at_source = candidate(SOURCE.0);
    assert_eq!(at_source.jpeg_consistent, Some(true));
    assert!(
        at_source
            .jpeg_violation
            .is_some_and(|violation| violation < 0.3)
    );
    assert_eq!(candidate(UPSCALED.0).jpeg_consistent, None);
}

#[test]
fn quantization_cells_attribute_a_harmonic_upscale() {
    let report = analyze(&write_jpeg("attribute", &upscaled_plane()));
    let analysis = report.analysis.as_ref().unwrap();
    assert_eq!(analysis.width.best.as_ref().map(|c| c.size), Some(SOURCE.0));
    assert_eq!(
        analysis.height.best.as_ref().map(|c| c.size),
        Some(SOURCE.1)
    );
    let evidence = report.evidence.as_ref().unwrap();
    assert!(
        evidence
            .axes()
            .all(|axis| axis.basis == EvidenceBasis::QuantConsistency)
    );
    assert!(matches!(report.verdict(), Some(Verdict::Upscaled { .. })));
}

#[test]
fn disabling_the_check_keeps_the_detector_decision() {
    let path = write_jpeg("disabled", &upscaled_plane());
    let checks = StillChecks {
        quant_consistency: false,
        confirm_sources: false,
    };
    let result = analyze_image_with(&path, &DetectorParams::default(), checks).unwrap();
    std::fs::remove_file(&path).ok();
    assert_ne!(
        result.analysis.width.decision,
        Some(Decision::QuantConsistent)
    );
    assert!(result.evidence.is_none());
}

#[test]
fn a_native_jpeg_is_left_untouched() {
    let native = natural_field(UPSCALED.0, UPSCALED.1, NATURAL_BETA, SEED);
    let path = write_jpeg("native", &native);
    let plain = StillChecks {
        quant_consistency: false,
        confirm_sources: false,
    };
    let baseline = analyze_image_with(&path, &DetectorParams::default(), plain).unwrap();
    let report =
        Engine::new(EngineConfig::default()).analyze_path(&path, &CancelToken::new(), |_| {});
    std::fs::remove_file(&path).ok();
    assert_eq!(report.analysis.as_ref(), Some(&baseline.analysis));
    assert!(report.evidence.is_none());
    assert!(!matches!(
        report.verdict(),
        Some(Verdict::Upscaled { .. } | Verdict::LikelyUpscaled { .. })
    ));
}

#[test]
fn a_letterboxed_jpeg_skips_the_quantization_check() {
    let content = upscaled_plane();
    let mut data = vec![0.0f32; UPSCALED.0 * BAR_ROWS];
    data.extend_from_slice(content.data());
    data.extend(vec![0.0f32; UPSCALED.0 * BAR_ROWS]);
    let framed = Plane::new(UPSCALED.0, UPSCALED.1 + 2 * BAR_ROWS, data).unwrap();
    let report = analyze(&write_jpeg("letterbox", &framed));
    assert!(report.letterbox.is_some(), "premise: the bars are cropped");
    let analysis = report.analysis.as_ref().unwrap();
    assert_ne!(analysis.width.decision, Some(Decision::QuantConsistent));
    assert_ne!(analysis.height.decision, Some(Decision::QuantConsistent));
    if let Some(evidence) = &report.evidence {
        assert!(
            evidence
                .axes()
                .all(|axis| axis.basis != EvidenceBasis::QuantConsistency)
        );
    }
}

#[test]
fn an_upscale_without_corroboration_is_only_likely() {
    // Heavy noise hides the descale dip while the mirror statistic still finds the size.
    const NOISE_SIGMAS: [f32; 4] = [0.03, 0.05, 0.08, 0.12];
    let outcomes: Vec<Option<Verdict>> = NOISE_SIGMAS
        .iter()
        .map(|&sigma| {
            let mut noisy = upscaled_plane();
            add_gaussian_noise(&mut noisy, sigma, SEED);
            let path = std::env::temp_dir()
                .join(format!("trures_{}_likely_{sigma}.png", std::process::id()));
            image::save_buffer(
                &path,
                &codes(&noisy),
                UPSCALED.0 as u32,
                UPSCALED.1 as u32,
                ExtendedColorType::L8,
            )
            .unwrap();
            analyze(&path).verdict()
        })
        .collect();
    assert!(
        outcomes
            .iter()
            .any(|verdict| matches!(verdict, Some(Verdict::LikelyUpscaled { .. }))),
        "{outcomes:?}"
    );
}
