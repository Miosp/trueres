//! Where the open file's analysis stands, in words the top bar can show.

use trures_engine::Progress;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Stage {
    Decoding,
    Detecting,
    Probing,
    Frame { analyzed: usize, planned: usize },
}

impl Stage {
    pub(crate) fn of(progress: &Progress) -> Self {
        match progress {
            Progress::Decoding => Self::Decoding,
            Progress::Detecting => Self::Detecting,
            Progress::Probing => Self::Probing,
            Progress::Frame {
                analyzed, planned, ..
            } => Self::Frame {
                analyzed: *analyzed,
                planned: *planned,
            },
        }
    }

    pub(crate) fn label(&self) -> String {
        match self {
            Self::Decoding => "decoding".to_owned(),
            Self::Detecting => "analyzing".to_owned(),
            Self::Probing => "probing".to_owned(),
            Self::Frame { analyzed, planned } => format!("{analyzed}/{planned}"),
        }
    }

    /// Fraction of the run completed, for stages that can tell.
    pub(crate) fn fraction(&self) -> Option<f32> {
        match self {
            Self::Frame { analyzed, planned } if *planned > 0 => {
                Some((*analyzed as f32 / *planned as f32).min(1.0))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Status {
    Analyzing(Stage),
    Done,
    Failed(String),
    Cancelled,
    /// Needs ffmpeg, which could not be found; resumes once one is available.
    WaitingForFfmpeg,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_report_a_bounded_fraction() {
        let stage = Stage::Frame {
            analyzed: 3,
            planned: 12,
        };
        assert_eq!(stage.fraction(), Some(0.25));
        assert_eq!(stage.label(), "3/12");
        let over = Stage::Frame {
            analyzed: 5,
            planned: 4,
        };
        assert_eq!(over.fraction(), Some(1.0));
        assert_eq!(Stage::Decoding.fraction(), None);
        assert_eq!(
            Stage::Frame {
                analyzed: 0,
                planned: 0
            }
            .fraction(),
            None
        );
    }
}
