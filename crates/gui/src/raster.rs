//! Drawing the visible part of a picture into a pixel buffer at the screen's own resolution:
//! nearest neighbour from 100% up so pixels stay crisp, area averaging below so detail does not
//! alias. Only the rectangle of the pane the picture covers is drawn, in parallel rows, so a
//! zoomed-out picture costs what it shows and the backdrop is left to the GPU.

use rayon::prelude::*;
use trures_core::Rect;
use trures_media::RgbFrame;

use crate::viewport::Viewport;

const CHANNELS: usize = 3;
const BGRA_BYTES: usize = 4;
const OPAQUE: u8 = u8::MAX;
const NEAREST_FROM_ZOOM: f32 = 1.0;
/// Output pixels this far past the picture's edge are still tested, so rounding in the
/// per-pixel coverage test cannot clip a partly covered edge pixel.
const EDGE_SLACK: usize = 1;

/// How faithfully a frame is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Quality {
    /// Area averaging below 100%.
    Full,
    /// Nearest neighbour at every zoom: aliased, but costs only the output pixels. Shown while
    /// the picture is being dragged and replaced by a [`Quality::Full`] draw on release.
    Preview,
}

/// A rectangle of the pane in device pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PaneRect {
    pub(crate) x: usize,
    pub(crate) y: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

/// BGRA pixels (premultiplied, which an opaque picture makes moot) of the pane rectangle the
/// picture covers.
pub(crate) struct Raster {
    pub(crate) rect: PaneRect,
    pub(crate) bgra: Vec<u8>,
}

/// The source pixels each output pixel of a contiguous run along one axis is made of, stored
/// flat so no output pixel owns an allocation.
#[derive(Debug, Clone, PartialEq)]
struct Spans {
    /// First output pixel of the run.
    origin: usize,
    first: Vec<u32>,
    /// `weights[ends[i - 1]..ends[i]]` weigh the source pixels from `first[i]` on.
    ends: Vec<u32>,
    weights: Vec<f32>,
}

impl Spans {
    fn len(&self) -> usize {
        self.first.len()
    }

    fn of(&self, index: usize) -> (usize, &[f32]) {
        let start = if index == 0 {
            0
        } else {
            self.ends[index - 1] as usize
        };
        (
            self.first[index] as usize,
            &self.weights[start..self.ends[index] as usize],
        )
    }

    fn is_one_to_one(&self) -> bool {
        self.weights.len() == self.len()
    }
}

/// The source interval output pixel `index` covers.
fn source_interval(index: usize, offset: f32, zoom: f32) -> (f32, f32) {
    (
        (index as f32 - offset) / zoom,
        (index as f32 + 1.0 - offset) / zoom,
    )
}

/// The weights of output pixel `index`, as `(first source pixel, weights)`; `None` where it lies
/// outside the picture.
fn span_at(
    index: usize,
    offset: f32,
    zoom: f32,
    source_len: usize,
    nearest: bool,
    weights: &mut Vec<f32>,
) -> Option<usize> {
    let (start, end) = source_interval(index, offset, zoom);
    if nearest {
        let nearest = start.midpoint(end).floor();
        return (nearest >= 0.0 && (nearest as usize) < source_len).then(|| {
            weights.push(1.0);
            nearest as usize
        });
    }
    let (start, end) = (start.max(0.0), end.min(source_len as f32));
    if end <= start {
        return None;
    }
    let first = start.floor() as usize;
    let last = (end.ceil() as usize).min(source_len);
    let before = weights.len();
    weights.extend(
        (first..last).map(|pixel| (end.min(pixel as f32 + 1.0) - start.max(pixel as f32)).max(0.0)),
    );
    let total: f32 = weights[before..].iter().sum();
    weights[before..]
        .iter_mut()
        .for_each(|weight| *weight /= total);
    Some(first)
}

/// Spans of the output pixels `0..out_len` that lie inside the picture. The picture is one
/// interval, so those pixels are contiguous.
fn axis_spans(
    out_len: usize,
    offset: f32,
    zoom: f32,
    source_len: usize,
    nearest: bool,
) -> Option<Spans> {
    let loose_start = (offset.floor().max(0.0) as usize).saturating_sub(EDGE_SLACK);
    let loose_end = ((offset + source_len as f32 * zoom).ceil().max(0.0) as usize)
        .saturating_add(EDGE_SLACK)
        .min(out_len);
    let mut spans = Spans {
        origin: 0,
        first: Vec::new(),
        ends: Vec::new(),
        weights: Vec::new(),
    };
    for index in loose_start..loose_end {
        let Some(first) = span_at(index, offset, zoom, source_len, nearest, &mut spans.weights)
        else {
            continue;
        };
        if spans.first.is_empty() {
            spans.origin = index;
        }
        spans.first.push(first as u32);
        spans.ends.push(spans.weights.len() as u32);
    }
    (!spans.first.is_empty()).then_some(spans)
}

/// The part of `source` that `view` shows in a `pane` (width, height) in device pixels, or
/// `None` when none of it is inside.
pub(crate) fn render_viewport(
    source: &RgbFrame,
    view: Viewport,
    pane: (usize, usize),
    quality: Quality,
) -> Option<Raster> {
    let nearest = view.zoom >= NEAREST_FROM_ZOOM || quality == Quality::Preview;
    let columns = axis_spans(pane.0, view.offset.0, view.zoom, source.width, nearest)?;
    let rows = axis_spans(pane.1, view.offset.1, view.zoom, source.height, nearest)?;
    let rect = PaneRect {
        x: columns.origin,
        y: rows.origin,
        width: columns.len(),
        height: rows.len(),
    };
    let mut bgra = vec![0u8; rect.width * rect.height * BGRA_BYTES];
    let source_stride = source.width * CHANNELS;
    bgra.par_chunks_mut(rect.width * BGRA_BYTES)
        .enumerate()
        .for_each_init(
            || RowScratch::new(rect.width),
            |scratch, (row, out)| {
                let (first_line, line_weights) = rows.of(row);
                if columns.is_one_to_one() && rows.is_one_to_one() {
                    let line = &source.rgb[first_line * source_stride..][..source_stride];
                    copy_nearest_row(line, &columns, out);
                } else {
                    scratch.average_row(source, first_line, line_weights, &columns);
                    scratch.store(out);
                }
            },
        );
    Some(Raster { rect, bgra })
}

fn copy_nearest_row(line: &[u8], columns: &Spans, out: &mut [u8]) {
    let (pixels, _) = out.as_chunks_mut::<BGRA_BYTES>();
    for (to, &first) in pixels.iter_mut().zip(&columns.first) {
        let pixel = &line[first as usize * CHANNELS..][..CHANNELS];
        *to = [pixel[2], pixel[1], pixel[0], OPAQUE];
    }
}

/// Per-thread working rows of the averaging path, reused across the rows a thread draws.
struct RowScratch {
    accumulated: Vec<f32>,
    resampled: Vec<f32>,
}

impl RowScratch {
    fn new(width: usize) -> Self {
        Self {
            accumulated: vec![0.0; width * CHANNELS],
            resampled: vec![0.0; width * CHANNELS],
        }
    }

    /// Sums the source lines `first_line..` weighted by `line_weights`, each resampled across.
    fn average_row(
        &mut self,
        source: &RgbFrame,
        first_line: usize,
        line_weights: &[f32],
        columns: &Spans,
    ) {
        self.accumulated.fill(0.0);
        let stride = source.width * CHANNELS;
        for (step, &line_weight) in line_weights.iter().enumerate() {
            let line = &source.rgb[(first_line + step) * stride..][..stride];
            let (targets, _) = self.resampled.as_chunks_mut::<CHANNELS>();
            for (column, target) in targets.iter_mut().enumerate() {
                let (first, weights) = columns.of(column);
                let (pixels, _) = line[first * CHANNELS..].as_chunks::<CHANNELS>();
                let mut sum = [0.0f32; CHANNELS];
                for (pixel, &weight) in pixels.iter().zip(weights) {
                    for (total, &value) in sum.iter_mut().zip(pixel) {
                        *total += weight * f32::from(value);
                    }
                }
                *target = sum;
            }
            for (total, &value) in self.accumulated.iter_mut().zip(&self.resampled) {
                *total += line_weight * value;
            }
        }
    }

    fn store(&self, out: &mut [u8]) {
        let byte = |value: f32| value.round().clamp(0.0, 255.0) as u8;
        let (pixels, _) = out.as_chunks_mut::<BGRA_BYTES>();
        let (sums, _) = self.accumulated.as_chunks::<CHANNELS>();
        for (to, from) in pixels.iter_mut().zip(sums) {
            *to = [byte(from[2]), byte(from[1]), byte(from[0]), OPAQUE];
        }
    }
}

/// `frame` limited to `content`; a region that does not fit inside the frame is ignored.
pub(crate) fn cropped_to(frame: RgbFrame, content: Option<Rect>) -> RgbFrame {
    match content {
        Some(rect)
            if rect.x + rect.width <= frame.width && rect.y + rect.height <= frame.height =>
        {
            cropped(&frame, rect.x, rect.y, rect.width, rect.height)
        }
        _ => frame,
    }
}

/// The `width` x `height` region at (`x`, `y`) of `frame`.
fn cropped(frame: &RgbFrame, x: usize, y: usize, width: usize, height: usize) -> RgbFrame {
    let mut rgb = Vec::with_capacity(width * height * CHANNELS);
    for row in y..y + height {
        let start = (row * frame.width + x) * CHANNELS;
        rgb.extend_from_slice(&frame.rgb[start..start + width * CHANNELS]);
    }
    RgbFrame { width, height, rgb }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checker() -> RgbFrame {
        // 2x2: red, green / blue, white
        RgbFrame {
            width: 2,
            height: 2,
            rgb: vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255],
        }
    }

    fn view(zoom: f32, offset: (f32, f32)) -> Viewport {
        Viewport { zoom, offset }
    }

    /// The pixel at pane position (`x`, `y`), `None` outside the drawn rectangle.
    fn pixel(raster: &Raster, x: usize, y: usize) -> Option<[u8; 4]> {
        let rect = raster.rect;
        let inside =
            x >= rect.x && x < rect.x + rect.width && y >= rect.y && y < rect.y + rect.height;
        inside.then(|| {
            raster.bgra[((y - rect.y) * rect.width + (x - rect.x)) * BGRA_BYTES..][..BGRA_BYTES]
                .try_into()
                .unwrap()
        })
    }

    fn draw(zoom: f32, offset: (f32, f32), pane: (usize, usize)) -> Raster {
        render_viewport(&checker(), view(zoom, offset), pane, Quality::Full).unwrap()
    }

    #[test]
    fn above_actual_size_every_pixel_becomes_a_crisp_block() {
        let out = draw(2.0, (0.0, 0.0), (4, 4));
        assert_eq!(pixel(&out, 0, 0), Some([0, 0, 255, 255]));
        assert_eq!(pixel(&out, 1, 1), Some([0, 0, 255, 255]));
        assert_eq!(pixel(&out, 2, 0), Some([0, 255, 0, 255]));
        assert_eq!(pixel(&out, 0, 3), Some([255, 0, 0, 255]));
        assert_eq!(pixel(&out, 3, 3), Some([255, 255, 255, 255]));
    }

    #[test]
    fn at_actual_size_the_buffer_is_the_picture_with_swapped_channels() {
        let out = draw(1.0, (0.0, 0.0), (2, 2));
        assert_eq!(pixel(&out, 1, 0), Some([0, 255, 0, 255]));
        assert_eq!(pixel(&out, 0, 1), Some([255, 0, 0, 255]));
    }

    #[test]
    fn below_actual_size_pixels_are_averaged_over_their_area() {
        let out = draw(0.5, (0.0, 0.0), (1, 1));
        // mean of red, green, blue and white per channel
        assert_eq!(pixel(&out, 0, 0), Some([128, 128, 128, 255]));
    }

    #[test]
    fn only_the_rectangle_the_picture_covers_is_drawn() {
        let out = draw(1.0, (1.0, 1.0), (3, 3));
        assert_eq!(
            out.rect,
            PaneRect {
                x: 1,
                y: 1,
                width: 2,
                height: 2
            }
        );
        assert_eq!(out.bgra.len(), 2 * 2 * BGRA_BYTES);
        assert_eq!(pixel(&out, 0, 0), None);
        assert_eq!(pixel(&out, 1, 1), Some([0, 0, 255, 255]));
        assert_eq!(pixel(&out, 2, 2), Some([255, 255, 255, 255]));
    }

    #[test]
    fn a_picture_scrolled_partly_off_the_pane_draws_only_what_shows() {
        let out = draw(2.0, (-2.0, 0.0), (2, 2));
        assert_eq!(
            out.rect,
            PaneRect {
                x: 0,
                y: 0,
                width: 2,
                height: 2
            }
        );
        assert_eq!(pixel(&out, 0, 0), Some([0, 255, 0, 255]));
        assert_eq!(pixel(&out, 1, 1), Some([0, 255, 0, 255]));
    }

    #[test]
    fn a_picture_outside_the_pane_draws_nothing() {
        assert!(
            render_viewport(&checker(), view(1.0, (10.0, 0.0)), (4, 4), Quality::Full).is_none()
        );
        assert!(
            render_viewport(&checker(), view(1.0, (-10.0, 0.0)), (4, 4), Quality::Full).is_none()
        );
    }

    #[test]
    fn the_rectangle_agrees_with_testing_every_pane_pixel() {
        for (zoom, offset) in [
            (0.37f32, (5.3f32, 2.9f32)),
            (1.0, (-4.0, 3.0)),
            (2.5, (-17.5, 6.1)),
        ] {
            let (source_len, pane_len) = (40usize, 70usize);
            let covers = |nearest: bool| -> Vec<usize> {
                (0..pane_len)
                    .filter(|&index| {
                        span_at(index, offset.0, zoom, source_len, nearest, &mut Vec::new())
                            .is_some()
                    })
                    .collect()
            };
            for nearest in [true, false] {
                let spans = axis_spans(pane_len, offset.0, zoom, source_len, nearest);
                let expected = covers(nearest);
                let got: Vec<usize> = spans
                    .map(|s| (s.origin..s.origin + s.len()).collect())
                    .unwrap_or_default();
                assert_eq!(got, expected, "zoom {zoom} nearest {nearest}");
            }
        }
    }

    #[test]
    fn preview_is_nearest_neighbour_even_when_zoomed_out() {
        let out =
            render_viewport(&checker(), view(0.5, (0.0, 0.0)), (1, 1), Quality::Preview).unwrap();
        let corner = pixel(&out, 0, 0).unwrap();
        assert_ne!(corner, [128, 128, 128, 255]);
        assert_eq!(corner[3], 255);
    }

    #[test]
    fn averaging_spans_weigh_partial_pixels_and_sum_to_one() {
        let all = axis_spans(2, 0.0, 0.4, 5, false).unwrap();
        for index in 0..all.len() {
            assert!((all.of(index).1.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
        assert!(axis_spans(1, 3.0, 0.5, 4, false).is_none());
    }

    #[test]
    fn nearest_spans_use_one_weight_per_pixel() {
        let spans = axis_spans(8, 0.0, 2.0, 4, true).unwrap();
        assert!(spans.is_one_to_one());
        assert_eq!(spans.first, [0, 0, 1, 1, 2, 2, 3, 3]);
    }

    #[test]
    fn cropping_copies_the_region() {
        let frame = RgbFrame {
            width: 3,
            height: 2,
            rgb: (0..18).collect(),
        };
        let rect = Rect {
            x: 1,
            y: 1,
            width: 2,
            height: 1,
        };
        let part = cropped_to(frame.clone(), Some(rect));
        assert_eq!((part.width, part.height), (2, 1));
        assert_eq!(part.rgb, [12, 13, 14, 15, 16, 17]);
        let too_big = Rect { width: 9, ..rect };
        assert_eq!(cropped_to(frame.clone(), Some(too_big)), frame);
        assert_eq!(cropped_to(frame.clone(), None), frame);
    }

    /// `cargo test -p trures-gui --release raster_timing -- --ignored --nocapture`
    #[test]
    #[ignore = "timing probe, not a check"]
    fn raster_timing() {
        let (width, height) = (3840usize, 2160usize);
        let rgb = (0..width * height * CHANNELS)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let source = RgbFrame { width, height, rgb };
        let pane = (1280usize, 800usize);
        for (label, zoom, offset) in [
            ("fit 0.33x", 0.3333f32, (0.0f32, 0.0f32)),
            ("zoomed out 0.1x (grey background)", 0.1, (400.0, 300.0)),
            ("actual size 1x panning", 1.0, (-500.0, -300.0)),
            ("zoom 3x", 3.0, (-2000.0, -1000.0)),
        ] {
            for quality in [Quality::Full, Quality::Preview] {
                let view = Viewport { zoom, offset };
                let _ = render_viewport(&source, view, pane, quality);
                let runs = 10;
                let start = std::time::Instant::now();
                for _ in 0..runs {
                    std::hint::black_box(render_viewport(&source, view, pane, quality));
                }
                let ms = start.elapsed().as_secs_f64() * 1e3 / f64::from(runs);
                println!("{label} {quality:?}: {ms:.2} ms/frame");
            }
        }
    }
}
