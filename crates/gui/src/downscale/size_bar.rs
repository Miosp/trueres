//! The bar above the viewer: the target size, the kernel and the difference switch.

use gpui::{
    ClickEvent, Context, Entity, InteractiveElement as _, IntoElement, ParentElement,
    StatefulInteractiveElement as _, Styled, div, px,
};
use gpui_component::button::ButtonVariants as _;
use gpui_component::input::{Input, InputState};
use gpui_component::menu::{DropdownMenu as _, PopupMenuItem};
use gpui_component::{ActiveTheme as _, Icon, Selectable as _, Sizable as _};
use gpui_kit_assets::IconName;
use trures_core::resample::Kernel;

use super::AspectLock;
use crate::app::TruresApp;
use crate::candidates::{KERNEL_GROUPS, kernel_label};
use crate::ui;

const BAR_HEIGHT: f32 = 38.0;
const INPUT_WIDTH: f32 = 66.0;
const RESIDUAL_WIDTH: f32 = 60.0;
const LINKED_TOOLTIP: &str = "Aspect ratio linked: editing one side moves the other";
const INDEPENDENT_TOOLTIP: &str = "Width and height are independent";
const RESIDUAL_TOOLTIP: &str = "RMS error of the round trip, in percent of full scale";
const SUGGESTED_TOOLTIP: &str = "Suggested source size";
const DIFF_TOOLTIP: &str = "Difference heat map (D)";
/// The kernel menu scrolls rather than growing taller than this.
const KERNEL_MENU_MAX_HEIGHT: f32 = 600.0;
const KERNEL_MENU_MIN_WIDTH: f32 = 150.0;

fn size_input(input: &Entity<InputState>) -> impl IntoElement {
    div()
        .w(px(INPUT_WIDTH))
        .cursor_text()
        .child(Input::new(input).small())
}

impl TruresApp {
    pub(super) fn render_size_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let (muted, border) = (theme.muted_foreground, theme.border);
        let mono = theme.mono_font_family.clone();
        let state = &self.downscale;
        let insight = self.file.as_ref().and_then(|file| file.insight.as_ref());
        let chips = insight.map_or_else(Vec::new, |insight| insight.chips.clone());
        let suggested = insight.and_then(|insight| insight.suggested);

        let residual = match (&state.round_trip, state.round_trip_pending) {
            (_, true) => "\u{2026}".to_owned(),
            (Some(result), false) => format!("{:.2}%", result.rms_percent),
            (None, false) => String::new(),
        };
        ui::bar(BAR_HEIGHT)
            .gap_1p5()
            .border_b_1()
            .border_color(border)
            .child(size_input(&state.width_input))
            .child(self.render_aspect_lock(cx))
            .child(size_input(&state.height_input))
            .children(chips.into_iter().enumerate().map(|(index, chip)| {
                let is_current = state.target == chip;
                let button = ui::action_button(("chip", index))
                    .selected(is_current)
                    .label(format!("{}x{}", chip.0, chip.1))
                    .on_click(cx.listener(move |app, _: &ClickEvent, window, cx| {
                        app.downscale.set_target(chip, window, cx);
                        cx.notify();
                    }));
                let button = if is_current {
                    button.outline()
                } else {
                    button.ghost()
                };
                if Some(chip) == suggested {
                    button.tooltip(SUGGESTED_TOOLTIP)
                } else {
                    button
                }
            }))
            .child(div().flex_1())
            .child(Self::render_kernel_menu(state.kernel, cx))
            .child(
                ui::action_button("diff")
                    .outline()
                    .selected(state.shows_difference())
                    .label("Diff")
                    .tooltip(DIFF_TOOLTIP)
                    .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                        app.downscale.toggle_diff();
                        cx.notify();
                    })),
            )
            .child(
                div()
                    .id("residual")
                    .w(px(RESIDUAL_WIDTH))
                    .text_right()
                    .font_family(mono)
                    .text_color(muted)
                    .tooltip(ui::tooltip(RESIDUAL_TOOLTIP))
                    .child(residual),
            )
    }

    /// The kernel dropdown: every kernel by group, the current one ticked.
    fn render_kernel_menu(current: Kernel, cx: &Context<Self>) -> impl IntoElement {
        let entity = cx.entity();
        ui::action_button("kernel")
            .outline()
            .label(kernel_label(current))
            .dropdown_caret(true)
            .dropdown_menu(move |menu, _, _| {
                let menu = menu
                    .min_w(px(KERNEL_MENU_MIN_WIDTH))
                    .max_h(px(KERNEL_MENU_MAX_HEIGHT))
                    .scrollable(true);
                KERNEL_GROUPS
                    .iter()
                    .enumerate()
                    .fold(menu, |menu, (position, group)| {
                        let menu = if position == 0 {
                            menu
                        } else {
                            menu.separator()
                        };
                        group.kernels.iter().fold(
                            menu.item(PopupMenuItem::label(group.label)),
                            |menu, choice| {
                                let (entity, kernel) = (entity.clone(), choice.kernel);
                                menu.item(
                                    PopupMenuItem::new(choice.label)
                                        .checked(kernel == current)
                                        .on_click(move |_, _, cx| {
                                            entity.update(cx, |app, cx| {
                                                app.downscale.set_kernel(kernel);
                                                cx.notify();
                                            });
                                        }),
                                )
                            },
                        )
                    })
            })
    }

    /// The link between the width and height inputs: linked, editing one side moves the other.
    fn render_aspect_lock(&self, cx: &Context<Self>) -> impl IntoElement {
        let linked = self.downscale.aspect_lock == AspectLock::Linked;
        let (icon, tooltip) = if linked {
            (IconName::Link, LINKED_TOOLTIP)
        } else {
            (IconName::Unlink, INDEPENDENT_TOOLTIP)
        };
        ui::action_button("aspect-lock")
            .ghost()
            .selected(linked)
            .icon(Icon::new(icon))
            .tooltip(tooltip)
            .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                app.downscale.toggle_aspect_lock();
                cx.notify();
            }))
    }
}
