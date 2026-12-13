//! Painting of one axis's two stacked plots with their shared x axis and the pip strip.

use gpui::{
    App, BorderStyle, Bounds, ContentMask, Hsla, Pixels, TextAlign, Window, point, px, quad, size,
    transparent_black,
};
use gpui_component::ActiveTheme as _;
use gpui_component::plot::label::{PlotLabel, Text};
use gpui_component::plot::shape::Line;
use gpui_component::plot::{AxisText, Curve, Grid, PlotAxis};

use super::layout::Layout;
use super::model::{AxisChart, Domain, Plot, PlotKind};
use super::scale::XAxis;
use super::ticks::{tick_label, x_ticks, y_ticks};

const X_TICK_COUNT: usize = 7;
const Y_TICK_COUNT: usize = 3;
const CURVE_WIDTH: f32 = 1.5;
const RULE_DASH: f32 = 4.0;
const DOT_SIZE: f32 = 6.0;
const SUGGESTED_DOT_SIZE: f32 = 10.0;
const DOT_BORDER: f32 = 1.5;
/// How much a hovered dot grows, and how far its halo reaches past it.
const HOVER_GROWTH: f32 = 2.0;
const HALO_MARGIN: f32 = 3.0;
const HALO_OPACITY: f32 = 0.35;
const SELECTION_MARKER_SIZE: f32 = 7.0;
const LABEL_FONT_SIZE: f32 = 12.0;
const PIP_FONT_SIZE: f32 = 11.0;
const AXIS_TITLE_FONT_SIZE: f32 = 12.0;
const TITLE_INSET: f32 = 8.0;
const GRID_OPACITY: f32 = 0.5;
const GUIDE_OPACITY: f32 = 0.45;
/// Codec block-grid candidates are often false peaks, so their hollow markers are dimmed.
const BLOCK_GRID_DOT_OPACITY: f32 = 0.45;
const SELECTION_OPACITY: f32 = 0.7;
const PIP_TOP_NUDGE: f32 = 1.0;
/// Gap between a dot and the size printed beside it, and the text's height above the dot's
/// centre.
const DOT_LABEL_GAP: f32 = 10.0;
const DOT_LABEL_RISE: f32 = 7.0;
/// Average glyph advance of the label font, as a share of its size, to decide on which side a
/// dot label fits.
const GLYPH_ADVANCE_RATIO: f32 = 0.55;
const DOT_LABEL_CHAR_WIDTH: f32 = LABEL_FONT_SIZE * GLYPH_ADVANCE_RATIO;
const THRESHOLD_LABEL_RISE: f32 = 14.0;
const THRESHOLD_LABEL_INSET: f32 = 4.0;

/// What changes while the pointer moves, apart from the data.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChartState {
    pub(crate) hovered: Option<usize>,
    /// The size chosen for the downscale test on this axis.
    pub(crate) selected: Option<usize>,
    /// The part of the x axis on show and how it is laid out.
    pub(crate) x: XAxis,
    /// The part of each plot's y axis on show, in axis units.
    pub(crate) score_y: Domain,
    pub(crate) descale_y: Domain,
}

impl ChartState {
    fn y_range(&self, plot: PlotKind) -> Domain {
        match plot {
            PlotKind::Score => self.score_y,
            PlotKind::Descale => self.descale_y,
        }
    }
}

struct Palette {
    curve: Hsla,
    grid: Hsla,
    text: Hsla,
    threshold: Hsla,
    dot: Hsla,
    block_grid: Hsla,
    suggested: Hsla,
    guide: Hsla,
    selection: Hsla,
    background: Hsla,
}

impl Palette {
    fn of(cx: &App) -> Self {
        let theme = cx.theme();
        Self {
            curve: theme.chart_2,
            grid: theme.border.opacity(GRID_OPACITY),
            text: theme.muted_foreground,
            threshold: theme.warning,
            dot: theme.muted_foreground,
            block_grid: theme.muted_foreground.opacity(BLOCK_GRID_DOT_OPACITY),
            suggested: theme.success,
            guide: theme.primary.opacity(GUIDE_OPACITY),
            selection: theme.foreground.opacity(SELECTION_OPACITY),
            background: theme.background,
        }
    }
}

fn sub_bounds(
    whole: Bounds<Pixels>,
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
) -> Bounds<Pixels> {
    Bounds::new(
        whole.origin + point(px(left), px(top)),
        size(px((right - left).max(0.0)), px((bottom - top).max(0.0))),
    )
}

pub(crate) fn paint(
    chart: &AxisChart,
    state: ChartState,
    bounds: Bounds<Pixels>,
    window: &mut Window,
    cx: &mut App,
) {
    let layout = Layout::of(bounds);
    let palette = Palette::of(cx);
    let width = layout.right - layout.left;
    if width < 1.0 || !chart.has_data() {
        return;
    }
    let x_axis = state.x;
    let domain = x_axis.domain;
    let score_area = sub_bounds(
        bounds,
        layout.left,
        layout.score_top,
        layout.right,
        layout.score_bottom,
    );
    let descale_area = sub_bounds(
        bounds,
        layout.left,
        layout.descale_top,
        layout.right,
        layout.descale_bottom,
    );

    paint_panel(
        &Panel {
            area: score_area,
            plot: &chart.score,
            x_axis,
            y_range: state.score_y,
            with_x_labels: false,
        },
        &palette,
        window,
        cx,
    );
    paint_panel(
        &Panel {
            area: descale_area,
            plot: &chart.descale,
            x_axis,
            y_range: state.descale_y,
            with_x_labels: true,
        },
        &palette,
        window,
        cx,
    );

    let both = sub_bounds(
        bounds,
        layout.left,
        layout.score_top,
        layout.right,
        layout.descale_bottom,
    );
    let vertical_rule = |x: f32, color: Hsla, window: &mut Window| {
        let x = layout.x_px(x, x_axis) - layout.left;
        Grid::new().x([x]).stroke(color).paint(&both, window);
    };
    let mask = |area: Bounds<Pixels>| Some(ContentMask { bounds: area });
    let areas = [
        (PlotKind::Score, &chart.score, score_area),
        (PlotKind::Descale, &chart.descale, descale_area),
    ];
    if let Some(size) = state
        .selected
        .filter(|&size| (domain.0..=domain.1).contains(&(size as f32)))
    {
        window.with_content_mask(mask(both), |window| {
            vertical_rule(size as f32, palette.selection, window);
        });
        for (kind, plot, area) in areas {
            let Some(value) = plot.value_at(size as f32) else {
                continue;
            };
            let (top, bottom) = layout.rows(kind);
            let y = Layout::y_px(top, bottom, plot.axis_value(value), state.y_range(kind));
            let x = layout.x_px(size as f32, x_axis);
            window.with_content_mask(mask(area), |window| {
                paint_dot(
                    bounds,
                    (x, y),
                    SELECTION_MARKER_SIZE,
                    palette.background,
                    palette.selection,
                    window,
                );
            });
        }
    }
    if let Some(dot) = state
        .hovered
        .and_then(|index| chart.dots.get(index))
        .filter(|dot| dot.is_within(domain))
    {
        window.with_content_mask(mask(both), |window| {
            vertical_rule(dot.x, palette.guide, window);
        });
    }

    let mut candidates_to_label = Vec::new();
    window.with_content_mask(mask(score_area), |window| {
        for (index, dot) in
            chart.dots.iter().enumerate().filter(|(_, dot)| {
                dot.is_within(domain) && chart.score.shows(dot.score, state.score_y)
            })
        {
            let x = layout.x_px(dot.x, x_axis);
            let y = Layout::y_px(
                layout.score_top,
                layout.score_bottom,
                chart.score.axis_value(dot.score),
                state.score_y,
            );
            let hovered = state.hovered == Some(index);
            let (diameter, fill, border) = if dot.suggested {
                (SUGGESTED_DOT_SIZE, palette.suggested, palette.background)
            } else if dot.block_aligned {
                (DOT_SIZE, transparent_black(), palette.block_grid)
            } else {
                (DOT_SIZE, palette.dot, palette.dot)
            };
            let diameter = if hovered && !dot.suggested {
                diameter + HOVER_GROWTH
            } else {
                diameter
            };
            if hovered {
                paint_ring(
                    bounds,
                    (x, y),
                    diameter + 2.0 * HALO_MARGIN,
                    palette.guide.opacity(HALO_OPACITY / GUIDE_OPACITY),
                    window,
                );
            }
            paint_dot(bounds, (x, y), diameter, fill, border, window);
            if dot.suggested || dot.source.is_some() {
                let text = dot
                    .source
                    .map_or_else(|| dot.size.to_string(), |source| source.label());
                let color = if dot.suggested {
                    palette.suggested
                } else {
                    palette.text
                };
                candidates_to_label.push(DotLabel {
                    text,
                    at: (x, y),
                    color,
                    priority: (dot.suggested, dot.score),
                });
            }
        }
    });

    let mut labels = place_dot_labels(candidates_to_label, &layout);
    let pips = layout
        .pips(chart, x_axis)
        .into_iter()
        .map(|pip| {
            let color = if pip.suggested {
                palette.suggested
            } else {
                palette.text
            };
            Text::new(
                pip.text,
                point(px(pip.x), px(layout.pips_top + PIP_TOP_NUDGE)),
                color,
            )
            .font_size(px(PIP_FONT_SIZE))
            .align(TextAlign::Center)
        })
        .collect();
    PlotLabel::new(pips).paint(&bounds, window, cx);

    labels.push(
        Text::new(
            chart.x_title.clone(),
            point(
                px(layout.left.midpoint(layout.right)),
                px(layout.x_title_top),
            ),
            palette.text,
        )
        .font_size(px(AXIS_TITLE_FONT_SIZE))
        .align(TextAlign::Center),
    );
    for (plot, top) in [
        (&chart.score, layout.score_top),
        (&chart.descale, layout.descale_top),
    ] {
        labels.push(
            Text::new(
                plot.y_title,
                point(px(layout.left + TITLE_INSET), px(top)),
                palette.text,
            )
            .font_size(px(AXIS_TITLE_FONT_SIZE)),
        );
    }
    PlotLabel::new(labels).paint(&bounds, window, cx);
}

/// A size to print beside a dot.
struct DotLabel {
    text: String,
    at: (f32, f32),
    color: Hsla,
    /// Suggested first, then by score: the labels that win when two would overlap.
    priority: (bool, f32),
}

/// A label's horizontal span and the side of its dot it goes on, the one that has room.
fn label_span(text_width: f32, x: f32, layout: &Layout) -> (f32, f32, TextAlign) {
    if x + DOT_LABEL_GAP + text_width <= layout.right {
        (
            x + DOT_LABEL_GAP,
            x + DOT_LABEL_GAP + text_width,
            TextAlign::Left,
        )
    } else {
        (
            x - DOT_LABEL_GAP - text_width,
            x - DOT_LABEL_GAP,
            TextAlign::Right,
        )
    }
}

/// The labels that fit without covering a stronger one's text.
fn place_dot_labels(mut wanted: Vec<DotLabel>, layout: &Layout) -> Vec<Text> {
    wanted.sort_by(|a, b| {
        b.priority
            .0
            .cmp(&a.priority.0)
            .then(b.priority.1.total_cmp(&a.priority.1))
    });
    let mut taken: Vec<(f32, f32, f32)> = Vec::new();
    let mut placed = Vec::new();
    for label in wanted {
        let (x, y) = label.at;
        let width = label.text.len() as f32 * DOT_LABEL_CHAR_WIDTH;
        let (left, right, align) = label_span(width, x, layout);
        // A zoomed y view can bring a dot to the plot's edge; its text must not cover the header.
        let top = y - DOT_LABEL_RISE;
        if top < layout.score_top || top + LABEL_FONT_SIZE > layout.score_bottom {
            continue;
        }
        let overlaps = taken.iter().any(|&(taken_left, taken_right, taken_y)| {
            left < taken_right && right > taken_left && (y - taken_y).abs() < LABEL_FONT_SIZE
        });
        if overlaps {
            continue;
        }
        taken.push((left, right, y));
        let origin = if align == TextAlign::Left {
            left
        } else {
            right
        };
        placed.push(
            Text::new(
                label.text,
                point(px(origin), px(y - DOT_LABEL_RISE)),
                label.color,
            )
            .font_size(px(LABEL_FONT_SIZE))
            .align(align),
        );
    }
    placed
}

fn dot_bounds((x, y): (f32, f32), diameter: f32, origin: Bounds<Pixels>) -> Bounds<Pixels> {
    let half = diameter / 2.0;
    Bounds::new(
        point(
            origin.origin.x + px(x - half),
            origin.origin.y + px(y - half),
        ),
        size(px(diameter), px(diameter)),
    )
}

fn paint_dot(
    origin: Bounds<Pixels>,
    centre: (f32, f32),
    diameter: f32,
    fill: Hsla,
    border: Hsla,
    window: &mut Window,
) {
    window.paint_quad(quad(
        dot_bounds(centre, diameter, origin),
        px(diameter / 2.0),
        fill,
        px(DOT_BORDER),
        border,
        BorderStyle::default(),
    ));
}

fn paint_ring(
    origin: Bounds<Pixels>,
    centre: (f32, f32),
    diameter: f32,
    color: Hsla,
    window: &mut Window,
) {
    window.paint_quad(quad(
        dot_bounds(centre, diameter, origin),
        px(diameter / 2.0),
        color,
        px(0.0),
        transparent_black(),
        BorderStyle::default(),
    ));
}

struct Panel<'a> {
    area: Bounds<Pixels>,
    plot: &'a Plot,
    x_axis: XAxis,
    /// The part of the plot's y axis on show, in axis units.
    y_range: Domain,
    with_x_labels: bool,
}

fn paint_panel(panel: &Panel, palette: &Palette, window: &mut Window, cx: &mut App) {
    let (width, height) = (
        panel.area.size.width.as_f32(),
        panel.area.size.height.as_f32(),
    );
    let range = panel.y_range;
    let y_at =
        move |axis_value: f32| Some((1.0 - (axis_value - range.0) / (range.1 - range.0)) * height);
    let x_axis = panel.x_axis;
    let x_at = move |x: f32| x_axis.fraction(x) * width;
    let y_ticks = y_ticks(range, panel.plot.scale, Y_TICK_COUNT);
    let x_ticks = x_ticks(x_axis, X_TICK_COUNT);

    Grid::new()
        .y(y_ticks.iter().filter_map(|tick| y_at(tick.at)))
        .stroke(palette.grid)
        .paint(&panel.area, window);
    let axis = PlotAxis::new()
        .stroke(palette.grid)
        .y(0.0)
        .y_axis(true)
        .y_label(y_ticks.iter().filter_map(|tick| {
            Some(
                AxisText::new(tick.label.clone(), px(y_at(tick.at)?), palette.text)
                    .font_size(px(LABEL_FONT_SIZE))
                    .align(TextAlign::Right),
            )
        }));
    let axis = if panel.with_x_labels {
        axis.x(height).x_label(x_ticks.iter().map(|tick| {
            AxisText::new(
                tick.label.clone(),
                px(x_axis.fraction_of_axis(tick.at) * width),
                palette.text,
            )
            .font_size(px(LABEL_FONT_SIZE))
            .align(TextAlign::Center)
        }))
    } else {
        axis
    };
    axis.paint(&panel.area, window, cx);

    window.with_content_mask(Some(ContentMask { bounds: panel.area }), |window| {
        if let Some(threshold) = panel
            .plot
            .threshold
            .filter(|&threshold| panel.plot.shows(threshold, range))
        {
            let y = y_at(panel.plot.axis_value(threshold)).unwrap_or_default();
            Grid::new()
                .y([y])
                .stroke(palette.threshold)
                .dash_array(&[px(RULE_DASH), px(RULE_DASH)])
                .paint(&panel.area, window);
            PlotLabel::new(vec![
                Text::new(
                    format!("threshold {}", tick_label(threshold)),
                    point(
                        px(width - THRESHOLD_LABEL_INSET),
                        px((y - THRESHOLD_LABEL_RISE).max(0.0)),
                    ),
                    palette.threshold,
                )
                .font_size(px(LABEL_FONT_SIZE))
                .align(TextAlign::Right),
            ])
            .paint(&panel.area, window, cx);
        }
        let (scale, floor) = (panel.plot.scale, panel.plot.log_floor);
        Line::new()
            .data(panel.plot.visible_points(x_axis.domain).to_vec())
            .x(move |&(x, _)| Some(x_at(x)))
            .y(move |&(_, y)| y_at(scale.to_axis(y, floor)))
            .stroke(palette.curve)
            .stroke_width(px(CURVE_WIDTH))
            .curve(Curve::Linear)
            .paint(&panel.area, window);
    });
}
