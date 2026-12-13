//! The pointer in the viewer and on the scrubber: grabbing the wipe divider, panning, zooming
//! and scrubbing, and what each asks the window to redraw.

use gpui::{MouseButton, MouseMoveEvent, Pixels, Point, point};

use super::{Downscale, Framing};
use crate::raster::Quality;
use crate::scrubber;
use crate::viewport::{Wipe, wheel_factor};

const DOUBLE_CLICK: usize = 2;

pub(super) enum Drag {
    Pan { last: Point<Pixels> },
    Wipe,
    Scrub,
}

/// What the pointer moving over a drag asks the window to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Effect {
    None,
    /// Only layout changes; the buffers stay as they are.
    Redraw,
    /// The picture moved, so the buffers must be drawn again.
    Rerender,
}

impl Downscale {
    fn pane_position(&self, position: Point<Pixels>) -> (f32, f32) {
        let origin = self.pane.get().origin;
        (
            (position.x - origin.x).as_f32() * self.scale,
            (position.y - origin.y).as_f32() * self.scale,
        )
    }

    /// A button went down in the viewer: grab the divider or start panning; a double click
    /// fits the picture again.
    pub(super) fn viewer_pressed(&mut self, position: Point<Pixels>, click_count: usize) -> Effect {
        let Some(geometry) = self.frame_geometry() else {
            return Effect::None;
        };
        if click_count >= DOUBLE_CLICK {
            self.framing = Framing::FitPane;
            return Effect::Rerender;
        }
        let (x, _) = self.pane_position(position);
        let grabs_divider = !self.shows_difference()
            && self
                .wipe
                .grabs(x / self.scale, geometry.pane.0 / self.scale);
        self.drag = Some(if grabs_divider {
            Drag::Wipe
        } else {
            Drag::Pan { last: position }
        });
        Effect::None
    }

    pub(super) fn viewer_scrolled(&mut self, position: Point<Pixels>, delta_y: Pixels) -> Effect {
        let Some(geometry) = self.frame_geometry() else {
            return Effect::None;
        };
        let cursor = self.pane_position(position);
        let factor = wheel_factor(delta_y.as_f32() * self.scale);
        self.viewport = self.viewport.zoomed_at(cursor, factor, geometry);
        self.framing = Framing::Free;
        Effect::Rerender
    }

    pub(super) fn scrub_pressed(&mut self, position: Point<Pixels>) -> Effect {
        self.drag = Some(Drag::Scrub);
        self.scrub_to(position)
    }

    fn scrub_to(&mut self, position: Point<Pixels>) -> Effect {
        let Some(scrub) = &mut self.scrub else {
            return Effect::None;
        };
        let bar = scrub.bar.get();
        scrub.fraction = scrubber::fraction_at(
            (position.x - bar.origin.x).as_f32(),
            bar.size.width.as_f32(),
        );
        Effect::Redraw
    }

    /// The pointer moved with a drag under way.
    pub(crate) fn drag_moved(&mut self, event: &MouseMoveEvent) -> Effect {
        if event.pressed_button != Some(MouseButton::Left) {
            return self.drag_released();
        }
        match self.drag.take() {
            Some(Drag::Pan { last }) => {
                let Some(geometry) = self.frame_geometry() else {
                    return Effect::None;
                };
                let delta = (
                    (event.position.x - last.x).as_f32() * self.scale,
                    (event.position.y - last.y).as_f32() * self.scale,
                );
                self.viewport = self.viewport.panned(delta, geometry);
                self.framing = Framing::Free;
                self.drag = Some(Drag::Pan {
                    last: point(event.position.x, event.position.y),
                });
                Effect::Rerender
            }
            Some(Drag::Wipe) => {
                let (x, _) = self.pane_position(event.position);
                let width = self.pane_pixels().0 as f32;
                self.wipe = Wipe::dragged_to(x, width);
                self.drag = Some(Drag::Wipe);
                Effect::Redraw
            }
            Some(Drag::Scrub) => {
                self.drag = Some(Drag::Scrub);
                self.scrub_to(event.position)
            }
            None => Effect::None,
        }
    }

    /// The button came up: a finished scrub fetches the frame at that time, and a finished pan
    /// draws the picture in full quality.
    pub(crate) fn drag_released(&mut self) -> Effect {
        let was_scrub = matches!(self.drag.take(), Some(Drag::Scrub));
        if was_scrub {
            self.spawn_frame_load();
            Effect::Redraw
        } else if self.drawn_quality == Quality::Preview {
            Effect::Rerender
        } else {
            Effect::None
        }
    }

    /// The picture is being panned by the pointer.
    pub(super) fn is_panning(&self) -> bool {
        matches!(self.drag, Some(Drag::Pan { .. }))
    }
}
