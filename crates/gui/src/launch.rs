//! Command-line arguments: the file to open at startup and the view to show.

use std::path::PathBuf;

use clap::Parser;

use crate::app::Mode;

#[derive(Debug, Default, PartialEq, Parser)]
#[command(version, about)]
pub(crate) struct LaunchOptions {
    /// Image or video to open at startup
    pub(crate) path: Option<PathBuf>,
    /// View to show first
    #[arg(long, value_enum, ignore_case = true)]
    pub(crate) view: Option<Mode>,
}

impl LaunchOptions {
    pub(crate) fn parse() -> Self {
        <Self as Parser>::parse()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<LaunchOptions, clap::Error> {
        LaunchOptions::try_parse_from(std::iter::once("trures-gui").chain(args.iter().copied()))
    }

    #[test]
    fn the_argument_is_the_path_and_the_flag_selects_a_view() {
        let options = parse(&["a.png", "--view", "downscale"]).unwrap();
        assert_eq!(options.path, Some(PathBuf::from("a.png")));
        assert_eq!(options.view, Some(Mode::Downscale));
    }

    #[test]
    fn the_view_can_be_given_with_an_equals_sign_in_any_case() {
        assert_eq!(
            parse(&["--view=analysis"]).unwrap().view,
            Some(Mode::Analysis)
        );
        assert_eq!(
            parse(&["--view=DOWNSCALE"]).unwrap().view,
            Some(Mode::Downscale)
        );
    }

    #[test]
    fn an_unknown_view_or_extra_path_is_rejected() {
        assert!(parse(&["--view=charts"]).is_err());
        assert!(parse(&["a.png", "b.png"]).is_err());
        assert_eq!(parse(&[]).unwrap(), LaunchOptions::default());
    }
}
