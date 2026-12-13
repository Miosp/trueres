//! Black-bar detection (letterbox, pillarbox) and the geometry that goes with cropping them.
//!
//! Bars carry no picture information, and their hard edge against the content spreads energy
//! over the whole spectrum, so analysis runs on the content rectangle. The detected source size
//! then refers to the content, and [`Letterbox::full_frame_size`] scales it back to the frame.
//!
//! Thresholding edge rows and columns against black is the approach of ffmpeg's `cropdetect`
//! filter (<https://ffmpeg.org/ffmpeg-filters.html#cropdetect>).

use std::fmt;
use std::ops::Range;

use serde::Serialize;

use crate::plane::Plane;

/// Rows and columns that hold a bar must be at least this thick to count: a single dark line
/// at an edge is as likely to be picture content as padding.
const MIN_BAR_THICKNESS: usize = 2;
/// Content thinner than this share of an axis means the "bars" ate the picture; the frame is
/// more likely dark than boxed.
const MIN_CONTENT_FRACTION: f32 = 0.1;

/// Axis-aligned pixel rectangle; `(x, y)` is the top-left corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl Rect {
    pub fn full(plane: &Plane) -> Self {
        Self {
            x: 0,
            y: 0,
            width: plane.width(),
            height: plane.height(),
        }
    }

    pub fn right(&self) -> usize {
        self.x + self.width
    }

    pub fn bottom(&self) -> usize {
        self.y + self.height
    }
}

/// What still counts as black: a bar line is nearly black on average and nearly uniform.
/// Values are in normalized luma, where limited-range black is 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarTolerance {
    /// Highest mean luma of a bar line. Lossy video leaves bars a few codes above black.
    pub max_mean: f64,
    /// Highest standard deviation of a bar line: dark picture content is textured, bars are not.
    pub max_std_dev: f64,
}

impl BarTolerance {
    /// Compressed video: bars wobble by a few codes around black.
    pub const VIDEO: Self = Self {
        max_mean: 0.02,
        max_std_dev: 0.01,
    };
    /// Still images: bars are usually exactly black, so be strict and keep dark pictures whole.
    pub const IMAGE: Self = Self {
        max_mean: 0.005,
        max_std_dev: 0.003,
    };
}

/// The picture area of `plane` with black bars at its edges removed, using video tolerances.
pub fn content_rect(plane: &Plane) -> Rect {
    content_rect_with(plane, BarTolerance::VIDEO)
}

/// Like [`content_rect`] with explicit tolerances. Only lines that are contiguous with an edge
/// count as bars, so a black band inside the picture is left alone. The whole frame is returned
/// when nothing qualifies or when nothing but bars would remain.
pub fn content_rect_with(plane: &Plane, tolerance: BarTolerance) -> Rect {
    let is_black = |moments: Moments| moments.is_black(tolerance);
    // Rows are read lazily from each edge: a frame without bars costs two rows.
    let (top, bottom) = bar_extent(plane.height(), is_black, |y| {
        Moments::of(plane.row(y).iter().copied())
    });
    let (left, right) = column_extent(plane, top..bottom, is_black);

    let content = Rect {
        x: left,
        y: top,
        width: right - left,
        height: bottom - top,
    };
    if content_is_plausible(&content, plane) {
        content
    } else {
        Rect::full(plane)
    }
}

/// Columns can only be read cheaply as a whole, so the edge columns are screened first and the
/// accumulating pass over the picture rows runs only when one of them might be a bar.
fn column_extent(
    plane: &Plane,
    rows: Range<usize>,
    is_black: impl Fn(Moments) -> bool + Copy,
) -> (usize, usize) {
    let width = plane.width();
    if rows.is_empty() {
        return (0, 0);
    }
    let edge_column = |x: usize| Moments::of(rows.clone().map(|y| plane.get(x, y)));
    if !(is_black(edge_column(0)) || is_black(edge_column(width - 1))) {
        return (0, width);
    }
    let columns = column_moments(plane, rows);
    bar_extent(width, is_black, |x| columns[x])
}

/// Leading and trailing lines that are black, as `(first_content, one_past_last_content)`.
/// Runs shorter than the minimum thickness are not bars. An all-black axis yields an empty span.
fn bar_extent(
    line_count: usize,
    is_black: impl Fn(Moments) -> bool,
    moments_of: impl Fn(usize) -> Moments,
) -> (usize, usize) {
    let black = |line: &usize| is_black(moments_of(*line));
    let leading = (0..line_count).take_while(black).count();
    if leading == line_count {
        return (0, 0);
    }
    let trailing = (0..line_count).rev().take_while(black).count();
    let keep_if_thick = |run: usize| if run >= MIN_BAR_THICKNESS { run } else { 0 };
    (keep_if_thick(leading), line_count - keep_if_thick(trailing))
}

fn content_is_plausible(content: &Rect, plane: &Plane) -> bool {
    let share = |part: usize, whole: usize| part as f32 / whole as f32;
    content.width > 0
        && content.height > 0
        && share(content.width, plane.width()) >= MIN_CONTENT_FRACTION
        && share(content.height, plane.height()) >= MIN_CONTENT_FRACTION
}

/// Sum and sum of squares of a line of samples; enough for its mean and deviation.
#[derive(Debug, Clone, Copy, Default)]
struct Moments {
    count: f64,
    sum: f64,
    sum_of_squares: f64,
}

impl Moments {
    fn of(samples: impl Iterator<Item = f32>) -> Self {
        samples.fold(Self::default(), |moments, sample| {
            let value = f64::from(sample);
            Self {
                count: moments.count + 1.0,
                sum: moments.sum + value,
                sum_of_squares: moments.sum_of_squares + value * value,
            }
        })
    }

    fn mean(&self) -> f64 {
        self.sum / self.count
    }

    fn std_dev(&self) -> f64 {
        let mean = self.mean();
        (self.sum_of_squares / self.count - mean * mean)
            .max(0.0)
            .sqrt()
    }

    /// Super-black (negative) values are still black, so only the upper side is bounded.
    fn is_black(&self, tolerance: BarTolerance) -> bool {
        self.mean() <= tolerance.max_mean && self.std_dev() <= tolerance.max_std_dev
    }
}

/// Per-column moments over `rows`, accumulated row by row so memory access stays contiguous.
fn column_moments(plane: &Plane, rows: Range<usize>) -> Vec<Moments> {
    let mut columns = vec![Moments::default(); plane.width()];
    for y in rows {
        for (column, &sample) in columns.iter_mut().zip(plane.row(y)) {
            let value = f64::from(sample);
            column.count += 1.0;
            column.sum += value;
            column.sum_of_squares += value * value;
        }
    }
    columns
}

/// A frame whose picture sits inside black bars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Letterbox {
    pub frame_width: usize,
    pub frame_height: usize,
    pub content: Rect,
}

impl Letterbox {
    /// `None` when the content is the whole frame.
    pub fn of(frame_width: usize, frame_height: usize, content: Rect) -> Option<Self> {
        let is_whole_frame = content.x == 0
            && content.y == 0
            && content.width == frame_width
            && content.height == frame_height;
        (!is_whole_frame).then_some(Self {
            frame_width,
            frame_height,
            content,
        })
    }

    /// Source size of the whole frame implied by a source size found in the content: bars scale
    /// with the picture, so `source_full = detected * frame / content`, rounded.
    pub fn full_frame_size(&self, detected: (usize, usize)) -> (usize, usize) {
        let scale = |detected: usize, frame: usize, content: usize| {
            (detected as f64 * frame as f64 / content as f64).round() as usize
        };
        (
            scale(detected.0, self.frame_width, self.content.width),
            scale(detected.1, self.frame_height, self.content.height),
        )
    }
}

/// Remark for reports.
impl fmt::Display for Letterbox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "letterbox cropped: {}x{} content at ({}, {})",
            self.content.width, self.content.height, self.content.x, self.content.y
        )
    }
}

/// How far an edge may sit from the median edge and still agree with it, as a share of the
/// frame size along that axis.
const EDGE_AGREEMENT_FRACTION: f64 = 0.01;

/// Per-edge median of the content rectangles seen in several frames. An edge is trusted when a
/// strict majority of frames put it within [`EDGE_AGREEMENT_FRACTION`] of the median: a dark scene
/// makes one frame's bars look thicker, but it must not outvote the others. When any edge has
/// no such majority the bars are not stable and the whole frame is returned.
pub fn stable_content_rect(rects: &[Rect], frame_width: usize, frame_height: usize) -> Rect {
    let whole_frame = Rect {
        x: 0,
        y: 0,
        width: frame_width,
        height: frame_height,
    };
    let agreed_edge = |select: fn(&Rect) -> usize, axis_length: usize| -> Option<usize> {
        let mut values: Vec<usize> = rects.iter().map(select).collect();
        values.sort_unstable();
        let median = *values.get(values.len() / 2)?;
        let allowed = (axis_length as f64 * EDGE_AGREEMENT_FRACTION).ceil() as usize;
        let agreeing = values
            .iter()
            .filter(|&&value| value.abs_diff(median) <= allowed)
            .count();
        (agreeing * 2 > values.len()).then_some(median)
    };
    let (Some(left), Some(top), Some(right), Some(bottom)) = (
        agreed_edge(|r| r.x, frame_width),
        agreed_edge(|r| r.y, frame_height),
        agreed_edge(Rect::right, frame_width),
        agreed_edge(Rect::bottom, frame_height),
    ) else {
        return whole_frame;
    };
    if right <= left || bottom <= top {
        return whole_frame;
    }
    Rect {
        x: left,
        y: top,
        width: right - left,
        height: bottom - top,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 64;
    const HEIGHT: usize = 48;

    /// Pseudo-texture in [0.2, 0.8] so the picture is never uniform.
    fn picture_value(x: usize, y: usize) -> f32 {
        0.2 + 0.6 * ((x * 31 + y * 17) % 23) as f32 / 22.0
    }

    fn boxed(content: Rect, bar_level: f32) -> Plane {
        let data = (0..HEIGHT)
            .flat_map(|y| {
                (0..WIDTH).map(move |x| {
                    let inside = x >= content.x
                        && x < content.right()
                        && y >= content.y
                        && y < content.bottom();
                    if inside {
                        picture_value(x, y)
                    } else {
                        bar_level
                    }
                })
            })
            .collect();
        Plane::new(WIDTH, HEIGHT, data).unwrap()
    }

    fn rect(x: usize, y: usize, width: usize, height: usize) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn letterbox_bars_are_found() {
        let content = rect(0, 6, WIDTH, 36);
        assert_eq!(content_rect(&boxed(content, 0.0)), content);
    }

    #[test]
    fn pillarbox_bars_are_found() {
        let content = rect(10, 0, 44, HEIGHT);
        assert_eq!(content_rect(&boxed(content, 0.0)), content);
    }

    #[test]
    fn bars_on_all_sides_are_found() {
        let content = rect(8, 4, 40, 36);
        assert_eq!(content_rect(&boxed(content, 0.0)), content);
    }

    #[test]
    fn slightly_raised_black_still_counts_for_video_but_not_for_images() {
        let content = rect(0, 6, WIDTH, 36);
        let plane = boxed(content, 0.015);
        assert_eq!(content_rect(&plane), content);
        assert_eq!(
            content_rect_with(&plane, BarTolerance::IMAGE),
            Rect::full(&plane)
        );
    }

    #[test]
    fn super_black_bars_are_still_bars() {
        let content = rect(0, 6, WIDTH, 36);
        assert_eq!(content_rect(&boxed(content, -0.06)), content);
    }

    #[test]
    fn full_frame_picture_is_not_cropped() {
        let plane = boxed(Rect::full(&Plane::zeros(WIDTH, HEIGHT).unwrap()), 0.0);
        assert_eq!(content_rect(&plane), Rect::full(&plane));
    }

    #[test]
    fn dark_but_textured_picture_is_not_cropped() {
        let data = (0..HEIGHT)
            .flat_map(|y| (0..WIDTH).map(move |x| picture_value(x, y) * 0.12))
            .collect();
        let plane = Plane::new(WIDTH, HEIGHT, data).unwrap();
        assert_eq!(content_rect(&plane), Rect::full(&plane));
    }

    #[test]
    fn dark_flat_gray_picture_is_not_mistaken_for_bars() {
        let plane = Plane::new(WIDTH, HEIGHT, vec![0.08; WIDTH * HEIGHT]).unwrap();
        assert_eq!(content_rect(&plane), Rect::full(&plane));
    }

    #[test]
    fn black_band_inside_the_picture_is_ignored() {
        let mut data = boxed(rect(0, 0, WIDTH, HEIGHT), 0.0).into_data();
        for sample in &mut data[20 * WIDTH..26 * WIDTH] {
            *sample = 0.0;
        }
        let plane = Plane::new(WIDTH, HEIGHT, data).unwrap();
        assert_eq!(content_rect(&plane), Rect::full(&plane));
    }

    #[test]
    fn all_black_frame_is_not_cropped_to_nothing() {
        let plane = Plane::zeros(WIDTH, HEIGHT).unwrap();
        assert_eq!(content_rect(&plane), Rect::full(&plane));
    }

    #[test]
    fn single_dark_edge_line_is_not_a_bar() {
        let content = rect(0, 1, WIDTH, HEIGHT - 1);
        let plane = boxed(content, 0.0);
        assert_eq!(content_rect(&plane), Rect::full(&plane));
    }

    #[test]
    fn cropping_copies_the_requested_window() {
        let plane = boxed(rect(0, 0, WIDTH, HEIGHT), 0.0);
        let window = rect(5, 7, 10, 3);
        let cropped = plane.cropped(window);
        assert_eq!((cropped.width(), cropped.height()), (10, 3));
        assert_eq!(cropped.get(0, 0), plane.get(5, 7));
        assert_eq!(cropped.get(9, 2), plane.get(14, 9));
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn cropping_outside_the_plane_panics() {
        Plane::zeros(4, 4).unwrap().cropped(rect(2, 2, 3, 3));
    }

    #[test]
    fn full_frame_size_scales_with_the_bars() {
        let letterbox = Letterbox::of(1920, 1080, rect(0, 140, 1920, 800)).unwrap();
        assert_eq!(letterbox.full_frame_size((1280, 533)), (1280, 720));
        assert!(Letterbox::of(10, 10, rect(0, 0, 10, 10)).is_none());
    }

    #[test]
    fn note_names_the_content_size_and_position() {
        let letterbox = Letterbox::of(1920, 1080, rect(0, 140, 1920, 800)).unwrap();
        assert_eq!(
            letterbox.to_string(),
            "letterbox cropped: 1920x800 content at (0, 140)"
        );
    }

    #[test]
    fn stable_rect_takes_the_per_edge_median() {
        let typical = rect(0, 140, 1920, 800);
        let dark_scene = rect(0, 150, 1920, 780);
        let rects = [typical, dark_scene, typical];
        assert_eq!(stable_content_rect(&rects, 1920, 1080), typical);
    }

    #[test]
    fn stable_rect_falls_back_to_the_frame_when_frames_disagree() {
        let rects = [rect(0, 0, 1920, 1080), rect(0, 200, 1920, 680)];
        assert_eq!(
            stable_content_rect(&rects, 1920, 1080),
            rect(0, 0, 1920, 1080)
        );
    }

    #[test]
    fn stable_rect_of_nothing_is_the_frame() {
        assert_eq!(stable_content_rect(&[], 8, 6), rect(0, 0, 8, 6));
    }
}
