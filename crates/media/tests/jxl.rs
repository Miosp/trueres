//! JPEG XL decoding end to end. Files are produced with `cjxl` and each test skips (with a
//! printed reason) when it is not installed.

mod common;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use common::{
    SOURCE_SIZE, Scratch, TARGET_SIZE, best_sizes, color_fields, run_tool, tool_available,
    upscaled_fields, write_png,
};
use jxl_oxide::JxlImage;
use trures_core::Plane;
use trures_media::{LumaSource, load_image, load_image_bytes, probe_dimensions};

/// Lossy encodes quantize away the faint mirror signature of a synthetic field, so the
/// detection tests use lossless files; noise is added by the decoder either way.
const LOSSLESS_DISTANCE: &str = "0";
const NOISE_ISO: &str = "6400";
const NOISE_ARGUMENT: &str = "--photon_noise_iso=6400";
const HDR_TOLERANCE: f64 = 0.02;
const NOISE_NOTE: &str = "photon noise present and disabled";

fn cjxl_available() -> bool {
    tool_available("cjxl")
}

/// Older cjxl releases lack some options; tests that need one skip instead of failing.
fn cjxl_supports(option_arguments: &[&str]) -> bool {
    let dir = Scratch::new("cjxl-probe");
    let png = dir.join("probe.png");
    image::RgbImage::new(8, 8).save(&png).unwrap();
    let supported = std::process::Command::new("cjxl")
        .arg(&png)
        .arg(dir.join("probe.jxl"))
        .args(option_arguments)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    if !supported {
        eprintln!("skipping: this cjxl does not accept {option_arguments:?}");
    }
    supported
}

fn encode_jxl(png: &Path, jxl: &Path, extra_args: &[&str]) {
    let mut arguments: Vec<&OsStr> = vec![
        png.as_os_str(),
        jxl.as_os_str(),
        "-d".as_ref(),
        LOSSLESS_DISTANCE.as_ref(),
        "--quiet".as_ref(),
    ];
    arguments.extend(extra_args.iter().map(OsStr::new));
    run_tool("cjxl", &arguments);
}

fn encode_fields(dir: &Scratch, name: &str, fields: &[Plane; 3], extra_args: &[&str]) -> PathBuf {
    let png = dir.join(&format!("{name}.png"));
    let jxl = dir.join(&format!("{name}.jxl"));
    write_png(fields, &png);
    encode_jxl(&png, &jxl, extra_args);
    jxl
}

#[test]
fn photon_noise_does_not_hide_the_upscale() {
    if !cjxl_available() || !cjxl_supports(&[NOISE_ARGUMENT]) {
        return;
    }
    let dir = Scratch::new("noise");
    let fields = upscaled_fields();
    let clean = load_image(encode_fields(&dir, "clean", &fields, &[])).unwrap();
    let noisy_path = encode_fields(
        &dir,
        "noisy",
        &fields,
        &[&format!("--photon_noise_iso={NOISE_ISO}")],
    );
    let noisy = load_image(&noisy_path).unwrap();

    let expected = (Some(SOURCE_SIZE.0), Some(SOURCE_SIZE.1));
    assert_eq!(best_sizes(&clean.luma), expected, "noiseless encode");
    assert_eq!(best_sizes(&noisy.luma), expected, "noisy encode");
    assert!(noisy.meta.notes.iter().any(|note| note == NOISE_NOTE));
    assert!(!clean.meta.notes.iter().any(|note| note == NOISE_NOTE));
    assert_eq!(noisy.meta.format, "jxl");
    assert_eq!(noisy.meta.luma_source, LumaSource::Bt601FromRgb);
    assert_eq!(
        probe_dimensions(&noisy_path).unwrap(),
        (TARGET_SIZE.0 as u32, TARGET_SIZE.1 as u32)
    );
}

#[test]
fn native_image_is_not_flagged() {
    if !cjxl_available() {
        return;
    }
    let dir = Scratch::new("native");
    let native = color_fields(TARGET_SIZE);
    let frame = load_image(encode_fields(&dir, "native", &native, &[])).unwrap();
    assert_eq!(best_sizes(&frame.luma), (None, None));
    assert!(frame.meta.notes.is_empty(), "{:?}", frame.meta.notes);
}

#[test]
fn render_noise_switch_changes_the_decoded_pixels() {
    if !cjxl_available() || !cjxl_supports(&[NOISE_ARGUMENT]) {
        return;
    }
    let dir = Scratch::new("switch");
    let path = encode_fields(
        &dir,
        "noisy",
        &upscaled_fields(),
        &[&format!("--photon_noise_iso={NOISE_ISO}")],
    );
    let decode = |render_noise: bool| {
        let image = JxlImage::builder()
            .render_noise(render_noise)
            .open(&path)
            .unwrap();
        assert_eq!(image.render_noise(), render_noise);
        let render = image.render_frame(0).unwrap();
        let mut samples = vec![0.0f32; TARGET_SIZE.0 * TARGET_SIZE.1 * 3];
        render.stream().write_to_buffer(&mut samples);
        samples
    };
    let (with_noise, without_noise) = (decode(true), decode(false));
    let differing = with_noise
        .iter()
        .zip(&without_noise)
        .filter(|(a, b)| (**a - **b).abs() > 1e-3)
        .count();
    assert!(
        differing > with_noise.len() / 4,
        "{differing} samples differ"
    );

    let mut image = JxlImage::builder().open(&path).unwrap();
    assert!(image.render_noise(), "noise is rendered by default");
    image.set_render_noise(false);
    assert!(!image.render_noise());
}

#[test]
fn jxl_is_recognized_by_content_not_extension() {
    if !cjxl_available() {
        return;
    }
    let dir = Scratch::new("content");
    let jxl = encode_fields(&dir, "plain", &color_fields(SOURCE_SIZE), &[]);
    let renamed = dir.join("plain.png");
    std::fs::copy(&jxl, &renamed).unwrap();
    let frame = load_image(&renamed).unwrap();
    assert_eq!(frame.meta.format, "jxl");
    assert_eq!(
        load_image_bytes(&std::fs::read(&jxl).unwrap())
            .unwrap()
            .luma,
        frame.luma
    );
}

#[test]
fn hdr_transfer_is_noted_and_encoded_values_are_kept() {
    if !cjxl_available() || !cjxl_supports(&["-x", "color_space=Rec2100PQ"]) {
        return;
    }
    let dir = Scratch::new("hdr");
    let fields = color_fields(SOURCE_SIZE);
    let sdr = load_image(encode_fields(&dir, "sdr", &fields, &[])).unwrap();
    let pq = load_image(encode_fields(
        &dir,
        "pq",
        &fields,
        &["-x", "color_space=Rec2100PQ"],
    ))
    .unwrap();
    assert!(pq.meta.notes.iter().any(|note| note.contains("PQ")));
    assert!(sdr.meta.notes.is_empty());
    let (pq_mean, sdr_mean) = (pq.luma.stats().mean, sdr.luma.stats().mean);
    assert!(
        (pq_mean - sdr_mean).abs() < HDR_TOLERANCE,
        "{pq_mean} vs {sdr_mean}: decoded values must not be tone-mapped"
    );
}

#[test]
fn alpha_channel_is_ignored_and_noted() {
    if !cjxl_available() {
        return;
    }
    let dir = Scratch::new("alpha");
    let png = dir.join("alpha.png");
    let jxl = dir.join("alpha.jxl");
    image::RgbaImage::from_fn(32, 24, |x, y| {
        image::Rgba([x as u8 * 6, y as u8 * 9, 40, 128])
    })
    .save(&png)
    .unwrap();
    encode_jxl(&png, &jxl, &[]);
    let frame = load_image(&jxl).unwrap();
    assert_eq!(frame.meta.notes, ["alpha channel ignored"]);
    assert_eq!(frame.meta.luma_source, LumaSource::Bt601FromRgb);
}
