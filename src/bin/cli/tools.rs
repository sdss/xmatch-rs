/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: tools.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

use std::path::Path;

use anyhow::Result;
use console::style;
use log::LevelFilter;
use polars::error::PolarsWarning;
use xmatch_rs::logging::{LogOptions, default_log_file, init_logging};

use crate::LoggingArgs;

/// Exits the program with an error message and the given error.
pub fn exit_with_error(message: &str, error: &anyhow::Error) -> ! {
    xmatch_rs::logging::flush();
    eprintln!("{}: {:#}", style(message).red().bold(), error);
    std::process::exit(1);
}

/// Configures Polars before any work is done.
pub fn configure_polars() {
    // Increase the maximum number of blocking threads for Polars. The cross-match phases
    // scan many Parquet files in parallel. This runs before any other thread is started.
    if std::env::var_os("POLARS_MAX_BLOCKING_THREAD_COUNT").is_none() {
        unsafe { std::env::set_var("POLARS_MAX_BLOCKING_THREAD_COUNT", "1024") };
    }

    polars::error::set_warning_function(handle_polars_warning);
}

/// Handles the warnings emitted by Polars with `polars_warn!`.
///
/// Polars warns once per process that `POLARS_MAX_BLOCKING_THREAD_COUNT` was reached when
/// many workers scan Parquet files in parallel, as the cross-match phases do. The blocking
/// work is queued, not lost, so the warning is dropped. Every other warning is logged.
fn handle_polars_warning(message: &str, warning: PolarsWarning) {
    if message.contains("POLARS_MAX_BLOCKING_THREAD_COUNT") {
        return;
    }

    log::warn!("{warning:?}: {message}");
}

/// Initialises logging for commands that only log to the console.
pub fn init_console_logging(quiet: bool) -> Result<()> {
    xmatch_rs::progress::set_hidden(quiet);
    init_logging(LogOptions {
        console_level: if quiet {
            LevelFilter::Error
        } else {
            LevelFilter::Info
        },
        log_file: None,
        trace: false,
    })
}

/// Initialises logging for commands that run the cross-match, with a log file.
pub fn init_xmatch_logging(args: &LoggingArgs, xmatch_path: &Path, version: &str) -> Result<()> {
    xmatch_rs::progress::set_hidden(args.quiet);

    let log_file = if args.no_log_file {
        None
    } else if let Some(log_file) = &args.log_file {
        if log_file.is_absolute() {
            Some(log_file.clone())
        } else {
            Some(xmatch_path.join(log_file))
        }
    } else {
        default_log_file(version)
    };

    init_logging(LogOptions {
        console_level: if args.quiet {
            LevelFilter::Error
        } else {
            args.log_level.to_level_filter()
        },
        log_file,
        trace: args.trace || args.log_level == crate::LogLevel::Trace,
    })
}
