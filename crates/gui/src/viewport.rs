//! Where the picture sits in the viewer pane and where the wipe divider is. All positions are
//! device pixels relative to the pane's top-left corner; zoom is device pixels per image pixel,
//! so 1.0 shows every image pixel as exactly one screen pixel.

const MAX_ZOOM: f32 = 64.0;
/// Zoom can go this far below the zoom that fits the picture.
const MIN_ZOOM_OF_FIT: f32 = 0.5;
/// How much of the picture must stay inside the pane while panning.
const MIN_VISIBLE: f32 = 48.0;
const WHEEL_ZOOM_PER_PIXEL: f32 = 0.0015;
const DEFAULT_WIPE: f32 = 0.5;
/// How close, in logical pixels, a press must land to grab the divider.
pub(crate) const WIPE_GRAB_RADIUS: f32 = 10.0;

type Point = (f32, f32);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Viewport {
    pub(crate) zoom: f32,
    /// Pane position of the image's top-left corner.
    pub(crate) offset: Point,
}

/// Image and pane sizes a viewport is judged against.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Frame {
    pub(crate) image: (usize, usize),
    pub(crate) pane: Point,
}

impl Frame {
    fn fit_zoom(self) -> f32 {
        let (width, height) = (self.image.0.max(1) as f32, self.image.1.max(1) as f32);
        (self.pane.0 / width).min(self.pane.1 / height)
    }

    fn min_zoom(self) -> f32 {
        self.fit_zoom().min(1.0) * MIN_ZOOM_OF_FIT
    }
}

impl Viewport {
    /// The whole picture, centred.
    pub(crate) fn fit(frame: Frame) -> Self {
        let zoom = frame.fit_zoom().clamp(f32::MIN_POSITIVE, MAX_ZOOM);
        Self {
            zoom,
            offset: (
                (frame.pane.0 - frame.image.0 as f32 * zoom) / 2.0,
                (frame.pane.1 - frame.image.1 as f32 * zoom) / 2.0,
            ),
        }
    }

    #[cfg(test)]
    fn to_screen(self, image_point: Point) -> Point {
        (
            self.offset.0 + image_point.0 * self.zoom,
            self.offset.1 + image_point.1 * self.zoom,
        )
    }

    fn to_image(self, screen_point: Point) -> Point {
        (
            (screen_point.0 - self.offset.0) / self.zoom,
            (screen_point.1 - self.offset.1) / self.zoom,
        )
    }

    /// Scales by `factor` keeping the image point under `cursor` where it is.
    pub(crate) fn zoomed_at(self, cursor: Point, factor: f32, frame: Frame) -> Self {
        let zoom = (self.zoom * factor).clamp(frame.min_zoom(), MAX_ZOOM);
        let anchor = self.to_image(cursor);
        Self {
            zoom,
            offset: (cursor.0 - anchor.0 * zoom, cursor.1 - anchor.1 * zoom),
        }
        .kept_in_view(frame)
    }

    pub(crate) fn panned(self, delta: Point, frame: Frame) -> Self {
        Self {
            offset: (self.offset.0 + delta.0, self.offset.1 + delta.1),
            ..self
        }
        .kept_in_view(frame)
    }

    fn kept_in_view(self, frame: Frame) -> Self {
        let keep = |offset: f32, image: usize, pane: f32| {
            let visible = MIN_VISIBLE.min(pane).min(image as f32 * self.zoom);
            offset.clamp(visible - image as f32 * self.zoom, pane - visible)
        };
        Self {
            offset: (
                keep(self.offset.0, frame.image.0, frame.pane.0),
                keep(self.offset.1, frame.image.1, frame.pane.1),
            ),
            ..self
        }
    }

    pub(crate) fn percent(self) -> u32 {
        (self.zoom * 100.0).round() as u32
    }
}

/// The zoom factor a scroll of `delta_y` device pixels asks for; scrolling up zooms in.
pub(crate) fn wheel_factor(delta_y: f32) -> f32 {
    (delta_y * WHEEL_ZOOM_PER_PIXEL).exp()
}

/// The vertical divider between the original (left) and the round trip (right).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Wipe {
    fraction: f32,
}

impl Default for Wipe {
    fn default() -> Self {
        Self {
            fraction: DEFAULT_WIPE,
        }
    }
}

impl Wipe {
    pub(crate) fn x(self, pane_width: f32) -> f32 {
        self.fraction * pane_width
    }

    pub(crate) fn dragged_to(x: f32, pane_width: f32) -> Self {
        Self {
            fraction: (x / pane_width.max(1.0)).clamp(0.0, 1.0),
        }
    }

    pub(crate) fn grabs(self, x: f32, pane_width: f32) -> bool {
        (x - self.x(pane_width)).abs() <= WIPE_GRAB_RADIUS
    }

    /// Where the round-trip layer starts and how wide it is.
    pub(crate) fn round_trip_span(self, pane_width: f32) -> (f32, f32) {
        let start = self.x(pane_width);
        (start, pane_width - start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: Frame = Frame {
        image: (200, 100),
        pane: (400.0, 400.0),
    };

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    #[test]
    fn fit_centres_the_picture_at_the_largest_zoom_that_shows_it_all() {
        let view = Viewport::fit(FRAME);
        assert!(near(view.zoom, 2.0));
        assert_eq!(view.offset, (0.0, 100.0));
        let tall = Viewport::fit(Frame {
            image: (100, 400),
            pane: (400.0, 200.0),
        });
        assert!(near(tall.zoom, 0.5));
        assert!(near(tall.offset.0, 175.0) && near(tall.offset.1, 0.0));
    }

    #[test]
    fn screen_and_image_points_convert_back_and_forth() {
        let view = Viewport {
            zoom: 3.0,
            offset: (10.0, -20.0),
        };
        assert_eq!(view.to_screen((5.0, 10.0)), (25.0, 10.0));
        assert_eq!(view.to_image((25.0, 10.0)), (5.0, 10.0));
    }

    #[test]
    fn zooming_keeps_the_point_under_the_cursor_fixed() {
        let view = Viewport::fit(FRAME);
        let cursor = (130.0, 170.0);
        let before = view.to_image(cursor);
        let zoomed = view.zoomed_at(cursor, 1.5, FRAME);
        assert!(near(zoomed.zoom, 3.0));
        let after = zoomed.to_image(cursor);
        assert!(near(before.0, after.0) && near(before.1, after.1));
    }

    #[test]
    fn zoom_stays_between_half_the_fit_or_actual_size_and_the_maximum() {
        let view = Viewport::fit(FRAME);
        assert!(near(view.zoomed_at((0.0, 0.0), 1e-6, FRAME).zoom, 0.5));
        assert!(near(view.zoomed_at((0.0, 0.0), 1e6, FRAME).zoom, MAX_ZOOM));
    }

    #[test]
    fn panning_cannot_lose_the_picture() {
        let view = Viewport::fit(FRAME).panned((-1e6, 1e6), FRAME);
        let (right_edge, _) = view.to_screen((200.0, 0.0));
        assert!(near(right_edge, MIN_VISIBLE));
        assert!(near(view.offset.1, 400.0 - MIN_VISIBLE));
        let free = Viewport::fit(FRAME).panned((7.0, -3.0), FRAME);
        assert_eq!(free.offset, (7.0, 97.0));
    }

    #[test]
    fn wheel_up_zooms_in_and_down_zooms_out_by_the_same_amount() {
        assert!(wheel_factor(100.0) > 1.0);
        assert!(near(wheel_factor(100.0) * wheel_factor(-100.0), 1.0));
        assert!(near(wheel_factor(0.0), 1.0));
    }

    #[test]
    fn percent_is_rounded_zoom() {
        assert_eq!(
            Viewport {
                zoom: 0.254,
                offset: (0.0, 0.0)
            }
            .percent(),
            25
        );
    }

    #[test]
    fn the_wipe_stays_inside_the_pane_and_splits_the_layers() {
        let wipe = Wipe::dragged_to(300.0, 1000.0);
        assert!(near(wipe.x(1000.0), 300.0));
        assert_eq!(wipe.round_trip_span(1000.0), (300.0, 700.0));
        assert!(near(Wipe::dragged_to(-5.0, 1000.0).x(1000.0), 0.0));
        assert!(near(Wipe::dragged_to(5000.0, 1000.0).x(1000.0), 1000.0));
        assert!(near(Wipe::default().x(800.0), 400.0));
    }

    #[test]
    fn only_presses_near_the_divider_grab_it() {
        let wipe = Wipe::default();
        assert!(wipe.grabs(505.0, 1000.0));
        assert!(!wipe.grabs(530.0, 1000.0));
    }
}
