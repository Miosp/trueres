//! Black-bar removal for decoded stills. Video frames are cropped during analysis, where the
//! rectangle has to be agreed on across frames.

use trures_core::{BarTolerance, Letterbox, Rect, content_rect_with};

use crate::Frame;

/// Crops black bars off `frame`, with the strict still-image tolerance so dark pictures stay whole.
///
/// Returns the frame to analyze and, when bars were removed, the geometry needed to scale the
/// detected source size back to the full frame (`Letterbox::full_frame_size`). The frame's
/// metadata then describes the cropped plane and carries the letterbox note.
pub fn autocrop_frame(frame: Frame) -> (Frame, Option<Letterbox>) {
    let content = content_rect_with(&frame.luma, BarTolerance::IMAGE);
    crop_to(frame, content)
}

/// Crops `frame` to `content`, returning the letterbox geometry when that removes anything.
pub(crate) fn crop_to(mut frame: Frame, content: Rect) -> (Frame, Option<Letterbox>) {
    let (frame_width, frame_height) = (frame.luma.width(), frame.luma.height());
    let Some(letterbox) = Letterbox::of(frame_width, frame_height, content) else {
        return (frame, None);
    };
    frame.luma = frame.luma.cropped(content);
    frame.meta.width = content.width;
    frame.meta.height = content.height;
    frame.meta.notes.push(letterbox.to_string());
    (frame, Some(letterbox))
}

#[cfg(test)]
mod tests {
    use trures_core::Plane;

    use super::*;
    use crate::{FrameMeta, LumaSource};

    fn frame_with_bars() -> Frame {
        let (width, height, bar) = (40usize, 30usize, 5usize);
        let data = (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    if y < bar || y >= height - bar {
                        0.0
                    } else {
                        0.3 + 0.4 * ((x * 7 + y * 3) % 11) as f32 / 10.0
                    }
                })
            })
            .collect();
        Frame {
            luma: Plane::new(width, height, data).unwrap(),
            meta: FrameMeta {
                width,
                height,
                format: "png".to_owned(),
                bit_depth: 8,
                luma_source: LumaSource::Gray,
                block_codec: false,
                notes: Vec::new(),
            },
        }
    }

    #[test]
    fn bars_are_removed_and_reported() {
        let (frame, letterbox) = autocrop_frame(frame_with_bars());
        assert_eq!((frame.luma.width(), frame.luma.height()), (40, 20));
        assert_eq!((frame.meta.width, frame.meta.height), (40, 20));
        assert_eq!(
            frame.meta.notes,
            ["letterbox cropped: 40x20 content at (0, 5)"]
        );
        assert_eq!(letterbox.unwrap().full_frame_size((20, 10)), (20, 15));
    }

    #[test]
    fn frame_without_bars_is_returned_untouched() {
        let (uncropped, _) = autocrop_frame(frame_with_bars());
        let (frame, letterbox) = autocrop_frame(uncropped.clone());
        assert_eq!(frame, uncropped);
        assert!(letterbox.is_none());
    }
}
