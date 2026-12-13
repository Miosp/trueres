//! Generates a labeled synthetic upscale dataset.
//!
//! Each source is generated once at the target size; every `(scale, kernel)` upscale is computed
//! once and all degradations are derived from it. Jobs run in parallel and write straight to disk.
//!
//! With `--extra-cells` the set also holds the cases that move or stretch the spectral mirror:
//! a crop after the upscale, align-corners sampling and different factors per axis.

mod degradation;
mod render;
mod source;
mod variant;

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use rayon::prelude::*;
use trures_dataset::{ManifestEntry, write_manifest};

use source::{image_sources, synthetic_sources};
use variant::{SCALES, build_jobs};

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Output directory (created if missing).
    #[arg(long)]
    out: PathBuf,
    /// Target (upscaled) size as WIDTHxHEIGHT.
    #[arg(long, default_value = "1280x720", value_parser = parse_size)]
    size: (usize, usize),
    /// Number of synthetic natural-field sources.
    #[arg(long, default_value_t = 12)]
    sources: usize,
    /// Directory of real images to use as additional sources.
    #[arg(long)]
    images: Option<PathBuf>,
    /// Upscale factors to generate, comma separated (default: all of them).
    #[arg(long, value_delimiter = ',', default_values_t = SCALES)]
    scales: Vec<f32>,
    /// Also generate crop-after-upscale, align-corners and anisotropic cells.
    #[arg(long)]
    extra_cells: bool,
    /// Base seed for synthetic sources and noise.
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

fn parse_size(text: &str) -> Result<(usize, usize), String> {
    let (width, height) = text
        .split_once('x')
        .ok_or_else(|| "expected WIDTHxHEIGHT".to_owned())?;
    let parse = |part: &str| {
        part.parse::<usize>()
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| format!("invalid dimension '{part}'"))
    };
    Ok((parse(width)?, parse(height)?))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    fs::create_dir_all(&args.out)
        .with_context(|| format!("failed to create {}", args.out.display()))?;

    let mut sources = synthetic_sources(args.sources, args.seed, args.size);
    if let Some(dir) = &args.images {
        sources.extend(image_sources(dir, args.size, args.seed, sources.len())?);
    }
    if sources.is_empty() {
        bail!("no sources: pass --sources > 0 or --images with usable files");
    }

    let jobs = build_jobs(&sources, &args.scales, args.extra_cells);
    let entries: Vec<ManifestEntry> = jobs
        .par_iter()
        .enumerate()
        .map(|(index, job)| {
            render::render_job(&args.out, &sources[job.source], job, args.size, index)
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();

    write_manifest(&args.out, &entries)?;
    eprintln!(
        "wrote {} files from {} sources to {} in {:.2?}",
        entries.len(),
        sources.len(),
        args.out.display(),
        started.elapsed()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sizes() {
        assert_eq!(parse_size("1280x720"), Ok((1280, 720)));
        assert!(parse_size("1280").is_err());
        assert!(parse_size("0x10").is_err());
        assert!(parse_size("axb").is_err());
    }
}
