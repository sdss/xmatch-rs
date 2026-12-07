/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: progress.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Progress bars and spinners.
//!
//! All the bars are drawn through a single [`MultiProgress`] so that log messages emitted
//! while a bar is active (see [`crate::logging`]) are printed above the bars instead of
//! garbling them. Bars are hidden when [`set_hidden`] has been called (e.g., with `--quiet`)
//! or when stderr is not a terminal.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};

static MULTI: LazyLock<MultiProgress> = LazyLock::new(MultiProgress::new);
static HIDDEN: AtomicBool = AtomicBool::new(false);

/// Characters used to draw the filled, current, and empty parts of the bars.
pub(crate) const PROGRESS_CHARS: &str = "=> ";

/// Spinner frames: a rotating star in brackets. The last frame is shown when the spinner
/// finishes.
pub(crate) const TICK_STRINGS: &[&str] = &["[✢]", "[✣]", "[✤]", "[✥]", "[✱]"];
// ASCII alternative: an asterisk that rotates by 45° every frame.
// pub(crate) const TICK_STRINGS: &[&str] = &["[+]", "[*]", "[x]", "[*]", "[*]"];
// Another version:
// pub(crate) const TICK_STRINGS: &[&str] = &["[+]", "[*]", "[x]", "[*]", "[*]"];

/// Interval between spinner frames.
const TICK_INTERVAL: Duration = Duration::from_millis(200);

/// Hides (or shows) all the progress bars and spinners created after this call.
pub fn set_hidden(hidden: bool) {
    HIDDEN.store(hidden, Ordering::Relaxed);
    MULTI.set_draw_target(if hidden {
        ProgressDrawTarget::hidden()
    } else {
        ProgressDrawTarget::stderr()
    });
}

/// Returns `true` if progress bars are hidden.
pub fn is_hidden() -> bool {
    HIDDEN.load(Ordering::Relaxed)
}

/// Runs a closure with the progress bars temporarily cleared, so that it can print to the
/// terminal without interfering with them.
pub fn suspend<F: FnOnce() -> R, R>(f: F) -> R {
    MULTI.suspend(f)
}

/// Returns a progress bar with a label and a total number of steps.
pub fn progress_bar(label: &str, total: u64) -> ProgressBar {
    let bar = if is_hidden() {
        ProgressBar::hidden()
    } else {
        MULTI.add(ProgressBar::new(total))
    };

    bar.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} {msg} [{bar:40.cyan/blue}] {human_pos}/{human_len} ({elapsed_precise})",
        )
        .unwrap()
        .tick_strings(TICK_STRINGS)
        .progress_chars(PROGRESS_CHARS),
    );
    bar.set_message(label.to_string());
    bar.enable_steady_tick(TICK_INTERVAL);

    bar
}

/// Returns a spinner with a message.
pub fn spinner(message: &str) -> ProgressBar {
    let spinner = if is_hidden() {
        ProgressBar::hidden()
    } else {
        MULTI.add(ProgressBar::new_spinner())
    };

    spinner.set_style(
        ProgressStyle::with_template("{spinner:.green} {msg} ({elapsed_precise})")
            .unwrap()
            .tick_strings(TICK_STRINGS),
    );
    spinner.set_message(message.to_string());
    spinner.enable_steady_tick(TICK_INTERVAL);

    spinner
}

/// Tracks the progress of a long-running operation with a progress bar.
///
/// The cross-match phases process HEALPix pixels in parallel and call [`increment`]
/// for each pixel processed.
///
/// [`increment`]: ProgressTracker::increment
pub struct ProgressTracker {
    bar: ProgressBar,
}

impl ProgressTracker {
    /// Creates a new tracker with a label and a total number of steps.
    pub fn new(label: &str, n_total: u64) -> Self {
        Self {
            bar: progress_bar(label, n_total),
        }
    }

    /// Increments the number of completed steps by one.
    pub fn increment(&mut self) -> anyhow::Result<()> {
        self.bar.inc(1);
        Ok(())
    }

    /// Finishes and clears the progress bar.
    pub fn terminate(&mut self) -> anyhow::Result<()> {
        self.bar.finish_and_clear();
        Ok(())
    }
}

impl Drop for ProgressTracker {
    fn drop(&mut self) {
        if !self.bar.is_finished() {
            self.bar.finish_and_clear();
        }
    }
}
