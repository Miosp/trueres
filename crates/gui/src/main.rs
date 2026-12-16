//! Desktop front end for true-resolution detection.

// Release builds on Windows must not open a console window next to the GUI.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod analysis;
mod app;
mod aspect;
mod assets;
mod candidates;
mod chart;
mod crash_log;
mod downscale;
mod ffmpeg_flow;
mod floating;
mod insight;
mod launch;
mod motion;
mod panels;
mod raster;
mod report_text;
mod round_trip;
mod scrubber;
mod status;
mod topbar;
mod ui;
mod viewport;
mod worker;

use gpui::{
    App, AppContext as _, Bounds, KeyBinding, Pixels, QuitMode, Size, TaskExt as _,
    TitlebarOptions, WindowBounds, WindowOptions, px, size,
};
use gpui_component::Root;

use crate::launch::LaunchOptions;

const WINDOW_TITLE: &str = "True Resolution";
const APP_ID: &str = "trures";
const INITIAL_WINDOW_SIZE: Size<Pixels> = size(px(1180.0), px(760.0));
const MIN_WINDOW_SIZE: Size<Pixels> = size(px(760.0), px(520.0));
const TOGGLE_DIFF_KEY: &str = "d";
const CLEAR_SELECTION_KEY: &str = "escape";
/// The shortcuts apply unless a text field has the focus.
const SHORTCUT_CONTEXT: &str = "Trures && !Input";

fn main() {
    crash_log::install();
    gpui_platform::application()
        .with_assets(assets::AppAssets)
        .with_quit_mode(QuitMode::LastWindowClosed)
        .run(|cx: &mut App| {
            gpui_component::init(cx);
            cx.bind_keys([
                KeyBinding::new(TOGGLE_DIFF_KEY, app::ToggleDiff, Some(SHORTCUT_CONTEXT)),
                KeyBinding::new(
                    CLEAR_SELECTION_KEY,
                    app::ClearSelection,
                    Some(SHORTCUT_CONTEXT),
                ),
            ]);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(Bounds::centered(
                    None,
                    INITIAL_WINDOW_SIZE,
                    cx,
                ))),
                window_min_size: Some(MIN_WINDOW_SIZE),
                titlebar: Some(TitlebarOptions {
                    title: Some(WINDOW_TITLE.into()),
                    ..TitlebarOptions::default()
                }),
                app_id: Some(APP_ID.to_owned()),
                ..WindowOptions::default()
            };
            let launch = LaunchOptions::parse();
            cx.open_window(options, move |window, cx| {
                let view = cx.new(|cx| app::TruresApp::new(window, cx));
                view.update(cx, |app, cx| {
                    app.apply_launch(launch.path, launch.view, window, cx);
                });
                cx.new(|cx| Root::new(view, window, cx))
            })
            .detach_and_log_err(cx);
            cx.activate(true);
        });
}
