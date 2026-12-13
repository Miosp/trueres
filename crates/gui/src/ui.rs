//! Small pieces of interface that several views share.

use gpui::{AnyView, App, Div, SharedString, Styled, Window, px};
use gpui_component::button::Button;
use gpui_component::tooltip::Tooltip;
use gpui_component::{Sizable as _, Theme, h_flex};

/// A tooltip showing `text`, for `StatefulInteractiveElement::tooltip`.
pub(crate) fn tooltip(text: impl Into<SharedString>) -> impl Fn(&mut Window, &mut App) -> AnyView {
    let text: SharedString = text.into();
    move |window, cx| Tooltip::new(text.clone()).build(window, cx)
}

/// A one-line strip of `height` pixels that keeps its size in a column.
pub(crate) fn bar(height: f32) -> Div {
    h_flex().h(px(height)).flex_none().px_2().items_center()
}

/// The look of a pop-up card: framed, on the popover colours, one line per row.
pub(crate) fn popover_card<E: Styled>(element: E, theme: &Theme) -> E {
    element
        .rounded_md()
        .border_1()
        .border_color(theme.border)
        .bg(theme.popover)
        .text_color(theme.popover_foreground)
        .text_xs()
        .whitespace_nowrap()
}

/// A small button that shows the pointing hand over it.
pub(crate) fn action_button(id: impl Into<gpui::ElementId>) -> Button {
    Button::new(id).small().cursor_pointer()
}

/// Input validation that accepts digits only.
pub(crate) fn digits_only(text: &str, _: &mut App) -> bool {
    text.chars().all(|c| c.is_ascii_digit())
}
