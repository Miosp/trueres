//! The app's one short fade, used wherever something appears: it never blocks input because it
//! only changes how an already laid out element is painted.

use std::time::Duration;

use gpui::{Animation, AnimationElement, AnimationExt as _, ElementId, IntoElement, Styled};

/// Long enough to read as a transition, short enough to feel instant.
const FADE_DURATION: Duration = Duration::from_millis(160);

fn fade() -> Animation {
    Animation::new(FADE_DURATION).with_easing(gpui::ease_out_quint())
}

/// `element` fading from transparent to opaque each time an element with a new `id` appears.
pub(crate) fn fade_in<E>(element: E, id: impl Into<ElementId>) -> AnimationElement<E>
where
    E: IntoElement + Styled + 'static,
{
    element.with_animation(id, fade(), Styled::opacity)
}
