//! The one-line bar above everything: open, what is open, what was found, the view switch.

use gpui::{
    AnyElement, ClickEvent, Context, FontWeight, Hsla, InteractiveElement as _, IntoElement,
    ParentElement, StatefulInteractiveElement as _, Styled, Window, div, px,
};
use gpui_component::button::{Button, ButtonVariants as _};
use gpui_component::progress::Progress;
use gpui_component::{
    ActiveTheme as _, Icon, IconName, Sizable as _,
    button::{Toggle, ToggleGroup},
    h_flex,
};

use crate::app::{Mode, OpenFile, TruresApp};
use crate::report_text::{self, Tone};
use crate::status::Status;
use crate::ui;

const BAR_HEIGHT: f32 = 36.0;
const NAME_MAX_WIDTH: f32 = 300.0;
const PROGRESS_WIDTH: f32 = 90.0;
const CHIP_OPACITY: f32 = 0.18;
const CHIP_HOVER_OPACITY: f32 = 0.3;
/// The remark beside a chip's label stays quieter than the label.
const BADGE_OPACITY: f32 = 0.7;
const META_SEPARATOR: &str = " \u{b7} ";
const LETTERBOX_TOOLTIP: &str = "Black bars were cropped before analysis";

fn chip(
    id: &'static str,
    label: impl Into<String>,
    badge: Option<&'static str>,
    color: Hsla,
    tooltip: Option<String>,
) -> AnyElement {
    let element = h_flex()
        .id(id)
        .px_1p5()
        .gap_1()
        .rounded_md()
        .text_xs()
        .font_weight(FontWeight::MEDIUM)
        .text_color(color)
        .bg(color.opacity(CHIP_OPACITY))
        .child(label.into())
        .children(badge.map(|badge| div().opacity(BADGE_OPACITY).child(badge)));
    match tooltip.filter(|text| !text.is_empty()) {
        Some(text) => element
            .hover(move |style| style.bg(color.opacity(CHIP_HOVER_OPACITY)))
            .tooltip(ui::tooltip(text))
            .into_any_element(),
        None => element.into_any_element(),
    }
}

impl TruresApp {
    pub(crate) fn render_topbar(&self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let border = cx.theme().border;
        let entity = cx.entity();
        let current = Mode::ALL.iter().position(|(mode, _)| *mode == self.mode);
        ui::bar(BAR_HEIGHT)
            .gap_2()
            .border_b_1()
            .border_color(border)
            .child(
                ui::action_button("open")
                    .primary()
                    .icon(IconName::FolderOpen)
                    .label("Open")
                    .on_click(cx.listener(|_, _: &ClickEvent, window, cx| {
                        Self::prompt_for_file(window, cx);
                    })),
            )
            .children(
                self.file
                    .as_ref()
                    .map_or_else(Vec::new, |file| Self::render_file_summary(file, cx)),
            )
            .child(div().flex_1())
            .child(
                ToggleGroup::new("mode")
                    .segmented()
                    .single()
                    .small()
                    .children(Mode::ALL.iter().enumerate().map(|(index, (_, label))| {
                        Toggle::new(("mode", index))
                            .cursor_pointer()
                            .label(*label)
                            .checked(current == Some(index))
                    }))
                    .on_click(move |states, _, cx| {
                        if let Some(index) = states.iter().position(|&checked| checked) {
                            entity.update(cx, |app, cx| app.set_mode(Mode::ALL[index].0, cx));
                        }
                    }),
            )
            .child(
                ui::action_button("settings")
                    .ghost()
                    .icon(IconName::Settings)
                    .tooltip("Settings")
                    .on_click(cx.listener(|app, _: &ClickEvent, window, cx| {
                        app.open_settings(window, cx);
                    })),
            )
    }

    /// What the bar says about the open file: its name and facts, the verdict and the status.
    fn render_file_summary(file: &OpenFile, cx: &Context<Self>) -> Vec<AnyElement> {
        let theme = cx.theme();
        let muted = theme.muted_foreground;
        let report = file.report.as_deref();
        let meta: Vec<String> = [
            report
                .and_then(report_text::dimensions)
                .map(|(width, height)| format!("{width}x{height}")),
            report.and_then(report_text::format_label),
            file.bytes.map(report_text::byte_size_label),
        ]
        .into_iter()
        .flatten()
        .collect();
        let mut elements = vec![
            div()
                .id("file-name")
                .max_w(px(NAME_MAX_WIDTH))
                .min_w_0()
                .truncate()
                .font_weight(FontWeight::MEDIUM)
                .tooltip(ui::tooltip(file.path.display().to_string()))
                .child(file.name())
                .into_any_element(),
            div()
                .flex_none()
                .whitespace_nowrap()
                .text_xs()
                .text_color(muted)
                .child(meta.join(META_SEPARATOR))
                .into_any_element(),
        ];
        if let Some(insight) = &file.insight {
            let tone_color = match insight.chip.tone {
                Tone::Native => theme.success,
                Tone::Upscaled => theme.primary,
                Tone::Uncertain => theme.warning,
                Tone::Unknown => theme.muted_foreground,
            };
            elements.push(chip(
                "result-chip",
                insight.chip.label.clone(),
                insight.chip.badge,
                tone_color,
                Some(insight.chip.tooltip.clone()),
            ));
            if let Some(label) = report.and_then(report_text::letterbox_label) {
                elements.push(chip(
                    "letterbox-chip",
                    label,
                    None,
                    muted,
                    Some(LETTERBOX_TOOLTIP.to_owned()),
                ));
            }
            if !insight.notes.is_empty() {
                elements.push(
                    div()
                        .id("media-notes")
                        .text_color(muted)
                        .tooltip(ui::tooltip(insight.notes.join("\n")))
                        .child(Icon::new(IconName::Info).small())
                        .into_any_element(),
                );
            }
        }
        match &file.status {
            Status::Analyzing(stage) => {
                let progress = match stage.fraction() {
                    Some(fraction) => Progress::new("analysis-progress").value(fraction * 100.0),
                    None => Progress::new("analysis-progress").loading(true),
                };
                elements.extend([
                    progress.w(px(PROGRESS_WIDTH)).into_any_element(),
                    div()
                        .text_xs()
                        .text_color(muted)
                        .child(stage.label())
                        .into_any_element(),
                    Button::new("cancel")
                        .xsmall()
                        .cursor_pointer()
                        .ghost()
                        .icon(IconName::Close)
                        .tooltip("Cancel")
                        .on_click(cx.listener(|app, _: &ClickEvent, _, cx| {
                            app.cancel_analysis(cx);
                        }))
                        .into_any_element(),
                ]);
            }
            Status::Failed(message) => elements.push(chip(
                "failed-chip",
                "failed",
                None,
                theme.danger,
                Some(message.clone()),
            )),
            Status::WaitingForFfmpeg => elements.push(chip(
                "ffmpeg-chip",
                "needs ffmpeg",
                None,
                theme.warning,
                None,
            )),
            Status::Cancelled => {
                elements.push(chip("cancelled-chip", "cancelled", None, muted, None));
            }
            Status::Done => {}
        }
        elements
    }
}
