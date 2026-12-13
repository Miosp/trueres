//! Pop-ups that sit beside a point and move to its other side where they would leave the window.

use gpui::{
    Anchor, AnyElement, Bounds, IntoElement, ParentElement as _, Pixels, Point, anchored, deferred,
    point, px, size,
};

/// Space kept free at the window edge when even the flipped side does not fit.
const WINDOW_MARGIN: f32 = 4.0;
/// Drawn above the rest of the window, as menus are.
const POPUP_PRIORITY: usize = 1;

/// `content` with its top-left corner `gap` right of and below `at`. Where that would leave the
/// window it flips to the left of and above `at`, whichever axis needs it, judged by the
/// content's measured size; it is never narrowed to fit.
pub(crate) fn beside(at: Point<Pixels>, gap: f32, content: impl IntoElement) -> AnyElement {
    deferred(
        anchored()
            .attach(Bounds::new(at, size(px(0.0), px(0.0))), Anchor::BottomRight)
            .anchor(Anchor::TopLeft)
            .offset(point(px(gap), px(gap)))
            .snap_to_window_with_margin(px(WINDOW_MARGIN))
            .child(content),
    )
    .with_priority(POPUP_PRIORITY)
    .into_any_element()
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use gpui::{
        Context, IntoElement, Render, Size, TestAppContext, VisualTestContext, Window, canvas, div,
        prelude::*,
    };

    use super::*;

    const GAP: f32 = 14.0;
    const POPUP: (f32, f32) = (200.0, 80.0);

    /// Renders one pop-up of a known size beside `at` and records where it was laid out.
    struct Host {
        at: Point<Pixels>,
        placed: Rc<Cell<Bounds<Pixels>>>,
    }

    impl Render for Host {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let placed = self.placed.clone();
            div().size_full().child(beside(
                self.at,
                GAP,
                div().w(px(POPUP.0)).h(px(POPUP.1)).child(
                    canvas(move |area, _, _| placed.set(area), |_, (), _, _| {}).size_full(),
                ),
            ))
        }
    }

    /// The pop-up's bounds and the window's size when the pointer is at `at`.
    fn place(at: (f32, f32), cx: &mut TestAppContext) -> (Bounds<Pixels>, Size<Pixels>) {
        let placed = Rc::new(Cell::new(Bounds::default()));
        let host = placed.clone();
        let (_, cx) = cx.add_window_view(move |_, _| Host {
            at: point(px(at.0), px(at.1)),
            placed: host,
        });
        let cx: &mut VisualTestContext = cx;
        cx.run_until_parked();
        let window = cx.update(|window, _| window.viewport_size());
        (placed.get(), window)
    }

    fn assert_close(actual: Pixels, expected: f32) {
        assert!(
            (actual.as_f32() - expected).abs() < 1.0,
            "{} vs {expected}",
            actual.as_f32()
        );
    }

    #[gpui::test]
    fn it_sits_below_right_of_the_pointer_when_there_is_room(cx: &mut TestAppContext) {
        let (bounds, _) = place((100.0, 100.0), cx);
        assert_close(bounds.left(), 100.0 + GAP);
        assert_close(bounds.top(), 100.0 + GAP);
    }

    #[gpui::test]
    fn it_flips_left_at_the_right_edge_without_shrinking(cx: &mut TestAppContext) {
        let (probe, window) = place((100.0, 100.0), cx);
        let right_edge = window.width.as_f32() - 10.0;
        let (bounds, _) = place((right_edge, 100.0), cx);
        assert_close(bounds.right(), right_edge - GAP);
        assert_close(bounds.top(), 100.0 + GAP);
        assert_eq!(bounds.size, probe.size);
        assert_close(bounds.size.width, POPUP.0);
    }

    #[gpui::test]
    fn it_flips_above_at_the_bottom_edge(cx: &mut TestAppContext) {
        let (probe, window) = place((100.0, 100.0), cx);
        let bottom_edge = window.height.as_f32() - 10.0;
        let (bounds, _) = place((100.0, bottom_edge), cx);
        assert_close(bounds.bottom(), bottom_edge - GAP);
        assert_close(bounds.left(), 100.0 + GAP);
        assert_eq!(bounds.size, probe.size);
    }

    #[gpui::test]
    fn it_flips_both_ways_in_the_corner(cx: &mut TestAppContext) {
        let (_, window) = place((100.0, 100.0), cx);
        let corner = (window.width.as_f32() - 10.0, window.height.as_f32() - 10.0);
        let (bounds, _) = place(corner, cx);
        assert_close(bounds.right(), corner.0 - GAP);
        assert_close(bounds.bottom(), corner.1 - GAP);
        assert_close(bounds.size.height, POPUP.1);
    }
}
