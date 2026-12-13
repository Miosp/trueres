//! The rendered pictures of the viewer: drawing the visible part of the frame, the round trip
//! and the difference for the pane, and releasing the buffers that were replaced.

use std::sync::Arc;

use gpui::RenderImage;
use image::{Frame as ImageFrame, ImageBuffer, Rgba};
use trures_media::RgbFrame;

use super::{Downscale, Framing};
use crate::raster::{PaneRect, Quality, render_viewport};
use crate::viewport::{Frame, Viewport};

const BGRA_CHANNELS: usize = 4;

/// The pixel buffers shown in the viewer: the part of the pane `rect` the picture covers, drawn
/// for the pane of `pane` device pixels. Without a `rect` the picture is out of view.
pub(super) struct Images {
    pub(crate) pane: (usize, usize),
    pub(crate) rect: Option<PaneRect>,
    pub(super) original: Option<Arc<RenderImage>>,
    pub(crate) round_trip: Option<Arc<RenderImage>>,
    pub(crate) difference: Option<Arc<RenderImage>>,
}

impl Downscale {
    /// The pane's size in device pixels, once it has been laid out.
    pub(super) fn pane_pixels(&self) -> (usize, usize) {
        let bounds = self.pane.get();
        (
            (bounds.size.width.as_f32() * self.scale).round() as usize,
            (bounds.size.height.as_f32() * self.scale).round() as usize,
        )
    }

    pub(super) fn frame_geometry(&self) -> Option<Frame> {
        let frame = self.frame.as_ref()?;
        let pane = self.pane_pixels();
        (pane.0 > 0 && pane.1 > 0).then_some(Frame {
            image: (frame.width, frame.height),
            pane: (pane.0 as f32, pane.1 as f32),
        })
    }

    /// Draws the visible part of the pictures for the current pane and viewport. While the
    /// picture is being dragged this is a cheap preview that the release replaces.
    pub(super) fn refresh_images(&mut self) {
        self.refresh_scheduled = false;
        self.stale = false;
        let (Some(frame), Some(geometry)) = (self.frame.clone(), self.frame_geometry()) else {
            return;
        };
        if self.framing == Framing::FitPane {
            self.viewport = Viewport::fit(geometry);
        }
        let pane = self.pane_pixels();
        let quality = if self.is_panning() {
            Quality::Preview
        } else {
            Quality::Full
        };
        let view = self.viewport;
        let draw = |source: &RgbFrame| render_image(source, view, pane, quality);
        let original = draw(&frame);
        let (round_trip, difference) = match &self.round_trip {
            Some(result) if self.shows_difference() => (None, draw(&result.difference)),
            Some(result) if Arc::ptr_eq(&result.picture, &frame) => (original.clone(), None),
            Some(result) => (draw(&result.picture), None),
            None => (None, None),
        };
        // Every layer covers the same rectangle, so any one of them says where it goes.
        let rect = original.as_ref().map(|(rect, _)| *rect);
        let image = |layer: Option<(PaneRect, Arc<RenderImage>)>| layer.map(|(_, image)| image);
        self.retire_images();
        self.drawn_quality = quality;
        self.images = Some(Images {
            pane,
            rect,
            original: image(original),
            round_trip: image(round_trip),
            difference: image(difference),
        });
    }

    /// Asks for a redraw of the buffers on the next frame.
    pub(super) fn invalidate(&mut self) {
        self.stale = true;
    }

    /// Draws the buffers if the viewport moved since the last frame.
    pub(crate) fn refresh_if_stale(&mut self) {
        if self.stale {
            self.refresh_images();
        }
    }

    pub(super) fn retire_images(&mut self) {
        if let Some(images) = self.images.take() {
            self.retired.extend(
                [images.original, images.round_trip, images.difference]
                    .into_iter()
                    .flatten(),
            );
        }
    }

    /// The buffers that were replaced since the last call; the window must drop their textures
    /// or every redraw would leave one more picture in GPU memory.
    pub(crate) fn take_retired(&mut self) -> Vec<Arc<RenderImage>> {
        std::mem::take(&mut self.retired)
    }

    /// Corner label of the difference view, with the gain the heat map was amplified by.
    pub(super) fn difference_label(&self) -> String {
        self.round_trip.as_ref().map_or_else(
            || "difference".to_owned(),
            |result| format!("difference x{:.0}", result.difference_gain),
        )
    }

    /// The pane changed size since the buffers were drawn.
    pub(super) fn needs_refresh(&self) -> bool {
        self.frame.is_some()
            && self.pane_pixels().0 > 0
            && self
                .images
                .as_ref()
                .is_none_or(|images| images.pane != self.pane_pixels())
    }
}

/// BGRA pixels of the part of `source` that `view` shows in a `pane`, as an image to paint at
/// the rectangle returned with it.
fn render_image(
    source: &RgbFrame,
    view: Viewport,
    pane: (usize, usize),
    quality: Quality,
) -> Option<(PaneRect, Arc<RenderImage>)> {
    let raster = render_viewport(source, view, pane, quality)?;
    debug_assert_eq!(
        raster.bgra.len(),
        raster.rect.width * raster.rect.height * BGRA_CHANNELS
    );
    let rect = raster.rect;
    let buffer =
        ImageBuffer::<Rgba<u8>, _>::from_raw(rect.width as u32, rect.height as u32, raster.bgra)
            .expect("four bytes per pixel");
    Some((rect, Arc::new(RenderImage::new([ImageFrame::new(buffer)]))))
}
