//! Subprocess runner shared by every ffmpeg / ffprobe call.

use std::ffi::OsString;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::ffmpeg::FfmpegError;

/// Short enough that a cancelled or finished child is noticed well inside a typical
/// decode (hundreds of milliseconds), long enough not to burn a core.
const POLL_INTERVAL: Duration = Duration::from_millis(2);

/// Prefix that makes ffmpeg treat the argument as a plain file even when the name contains
/// a colon or starts with a dash (it would otherwise be parsed as a protocol or an option).
const FILE_PROTOCOL_PREFIX: &str = "file:";

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Decides when a running child must be killed and how long it may run at most.
#[derive(Clone, Copy)]
pub(crate) struct Control<'a> {
    pub should_stop: &'a (dyn Fn() -> bool + Sync),
    pub timeout: Duration,
}

fn never_stop() -> bool {
    false
}

impl Control<'_> {
    pub(crate) fn with_timeout(timeout: Duration) -> Control<'static> {
        Control {
            should_stop: &never_stop,
            timeout,
        }
    }
}

/// Builds a command that never reads the terminal and never flashes a console window.
pub fn command(program: &Path) -> Command {
    let mut command = Command::new(program);
    command.stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

/// `file:<path>` as an argument; the path stays an `OsString`, so non-UTF-8 names survive.
pub(crate) fn input_argument(path: &Path) -> OsString {
    let mut argument = OsString::from(FILE_PROTOCOL_PREFIX);
    argument.push(path);
    argument
}

/// Runs `command` to completion and returns its stdout (buffer pre-sized to `stdout_capacity`).
/// Stderr is only surfaced inside the error of a failed run.
/// The child is killed when `control` asks to stop or the timeout passes.
pub(crate) fn run_captured(
    mut command: Command,
    program: &'static str,
    stdout_capacity: usize,
    control: Control<'_>,
) -> Result<Vec<u8>, FfmpegError> {
    let program_path: PathBuf = command.get_program().into();
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|source| FfmpegError::Spawn {
            program: program_path.clone(),
            source,
        })?;
    let (mut stdout_pipe, mut stderr_pipe) = (
        child.stdout.take().expect("stdout is piped"),
        child.stderr.take().expect("stderr is piped"),
    );

    thread::scope(|scope| {
        // Both pipes drain concurrently with the wait loop, or a full pipe would stall the child.
        let stdout_reader = scope.spawn(move || {
            let mut buffer = Vec::new();
            // Pre-sizing is only an optimization; a failed reservation must not abort.
            let _ = buffer.try_reserve_exact(stdout_capacity);
            stdout_pipe.read_to_end(&mut buffer).map(|_| buffer)
        });
        let stderr_reader = scope.spawn(move || {
            let mut text = Vec::new();
            stderr_pipe.read_to_end(&mut text).map(|_| text)
        });

        let started = Instant::now();
        let outcome = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) if (control.should_stop)() => break Err(FfmpegError::Cancelled),
                Ok(None) if started.elapsed() >= control.timeout => {
                    break Err(FfmpegError::TimedOut {
                        program,
                        seconds: control.timeout.as_secs(),
                    });
                }
                Ok(None) => thread::sleep(POLL_INTERVAL),
                Err(error) => {
                    break Err(FfmpegError::Spawn {
                        program: program_path.clone(),
                        source: error,
                    });
                }
            }
        };
        if outcome.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }

        let stdout = stdout_reader.join().expect("stdout reader panicked");
        let stderr = stderr_reader.join().expect("stderr reader panicked");
        let status = outcome?;
        finish(program, status, stdout, stderr)
    })
}

fn finish(
    program: &'static str,
    status: ExitStatus,
    stdout: std::io::Result<Vec<u8>>,
    stderr: std::io::Result<Vec<u8>>,
) -> Result<Vec<u8>, FfmpegError> {
    let stderr = String::from_utf8_lossy(&stderr.unwrap_or_default())
        .trim()
        .to_owned();
    if !status.success() {
        return Err(FfmpegError::Failed {
            program,
            status: status.to_string(),
            stderr,
        });
    }
    stdout.map_err(|source| FfmpegError::OutputRead { program, source })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn shell(script: &str) -> Command {
        let mut command = command(Path::new("sh"));
        command.args(["-c", script]);
        command
    }

    #[cfg(unix)]
    #[test]
    fn captures_stdout() {
        let stdout = run_captured(
            shell("printf abc; printf warn >&2"),
            "sh",
            3,
            Control::with_timeout(Duration::from_secs(10)),
        )
        .unwrap();
        assert_eq!(stdout, b"abc");
    }

    #[cfg(unix)]
    #[test]
    fn nonzero_exit_reports_stderr() {
        let error = run_captured(
            shell("echo broken >&2; exit 3"),
            "sh",
            0,
            Control::with_timeout(Duration::from_secs(10)),
        )
        .err()
        .unwrap();
        assert!(matches!(error, FfmpegError::Failed { ref stderr, .. } if stderr == "broken"));
    }

    #[cfg(unix)]
    #[test]
    fn timeout_kills_the_child() {
        let started = Instant::now();
        let error = run_captured(
            shell("exec sleep 30"),
            "sh",
            0,
            Control::with_timeout(Duration::from_millis(100)),
        )
        .err()
        .unwrap();
        assert!(matches!(error, FfmpegError::TimedOut { .. }));
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    #[cfg(unix)]
    #[test]
    fn stop_request_kills_the_child() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let stop = AtomicBool::new(true);
        let should_stop = || stop.load(Ordering::Relaxed);
        let error = run_captured(
            shell("exec sleep 30"),
            "sh",
            0,
            Control {
                should_stop: &should_stop,
                timeout: Duration::from_secs(60),
            },
        )
        .err()
        .unwrap();
        assert!(matches!(error, FfmpegError::Cancelled));
    }

    #[test]
    fn input_argument_prefixes_file_protocol_and_keeps_odd_names() {
        let argument = input_argument(Path::new("-weird: name é.mp4"));
        assert_eq!(argument, OsString::from("file:-weird: name é.mp4"));
    }
}
