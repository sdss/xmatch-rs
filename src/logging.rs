/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: logging.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Logging to the console and to a file.
//!
//! Messages are printed to the console at the selected level and written to a log file at
//! `DEBUG` (or `TRACE`) level. Both include the UTC time of the message. Console messages are
//! printed through [`crate::progress`] so that they do not interfere with active progress
//! bars. A prefix (usually the name of the catalogue being processed) can be added to all the
//! messages with [`set_prefix`].

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};

use anyhow::{Result, bail};
use chrono::Utc;
use console::style;
use log::{Level, LevelFilter, Log, Metadata, Record};

/// The crate log target. Debug and trace messages from other targets are discarded.
const TARGET: &str = "xmatch_rs";

static PREFIX: RwLock<Option<String>> = RwLock::new(None);
static LOGGER: OnceLock<XMatchLogger> = OnceLock::new();

/// Options to initialise the logger.
#[derive(Debug, Clone)]
pub struct LogOptions {
    /// Level of the messages printed to the console. `LevelFilter::Off` disables them.
    pub console_level: LevelFilter,
    /// Path to the log file. If `None`, no log file is written.
    pub log_file: Option<PathBuf>,
    /// If `true`, the log file records `TRACE` messages. Otherwise `DEBUG`.
    pub trace: bool,
}

impl Default for LogOptions {
    fn default() -> Self {
        Self {
            console_level: LevelFilter::Info,
            log_file: None,
            trace: false,
        }
    }
}

struct XMatchLogger {
    console_level: LevelFilter,
    file_level: LevelFilter,
    file: Option<Mutex<BufWriter<File>>>,
    file_path: Option<PathBuf>,
}

impl XMatchLogger {
    fn max_level(&self) -> LevelFilter {
        let file_level = if self.file.is_some() {
            self.file_level
        } else {
            LevelFilter::Off
        };
        self.console_level.max(file_level)
    }
}

impl Log for XMatchLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        if metadata.level() > self.max_level() {
            return false;
        }

        // Only our own debug/trace messages. Warnings and errors from any target.
        metadata.level() <= Level::Warn || metadata.target().starts_with(TARGET)
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }

        // The cross-match phases add their own prefix (e.g., "[CAT] - Phase 2 - ...").
        let message = record.args().to_string();
        let prefix = PREFIX.read().ok().and_then(|prefix| prefix.clone());
        let message = match prefix {
            Some(prefix) if !message.starts_with('[') => format!("[{prefix}] {message}"),
            _ => message,
        };

        let now = Utc::now();

        if record.level() <= self.console_level {
            let time = now.format("%H:%M:%S");
            let level = match record.level() {
                Level::Error => style("[ERROR]").red().bold(),
                Level::Warn => style("[WARNING]").yellow().bold(),
                Level::Info => style("[INFO]").blue().bold(),
                Level::Debug => style("[DEBUG]").magenta(),
                Level::Trace => style("[TRACE]").dim(),
            };

            crate::progress::suspend(|| {
                if record.level() <= Level::Warn {
                    eprintln!("{time} {level}: {message}");
                } else {
                    println!("{time} {level}: {message}");
                }
            });
        }

        if record.level() <= self.file_level
            && let Some(file) = &self.file
            && let Ok(mut file) = file.lock()
        {
            let timestamp = now.format("%Y-%m-%d %H:%M:%S%.3f");
            let _ = writeln!(file, "{timestamp} - {:<7} - {message}", record.level());
            // Flush warnings and errors immediately so that they are in the file
            // if the process is interrupted.
            if record.level() <= Level::Warn {
                let _ = file.flush();
            }
        }
    }

    fn flush(&self) {
        if let Some(file) = &self.file
            && let Ok(mut file) = file.lock()
        {
            let _ = file.flush();
        }
    }
}

/// Initialises the logger. Can only be called once per process.
pub fn init_logging(options: LogOptions) -> Result<()> {
    let (file, file_path) = match &options.log_file {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let file = OpenOptions::new().create(true).append(true).open(path)?;
            (
                Some(Mutex::new(BufWriter::new(file))),
                Some(path.to_path_buf()),
            )
        }
        None => (None, None),
    };

    let logger = XMatchLogger {
        console_level: options.console_level,
        file_level: if options.trace {
            LevelFilter::Trace
        } else {
            LevelFilter::Debug
        },
        file,
        file_path,
    };
    let max_level = logger.max_level();

    if LOGGER.set(logger).is_err() {
        bail!("The logger has already been initialised.");
    }

    log::set_logger(LOGGER.get().unwrap()).map_err(|err| anyhow::anyhow!("{err}"))?;
    log::set_max_level(max_level);

    if let Some(path) = log_file() {
        log::debug!("Logging to file {}.", path.display());
    }

    Ok(())
}

/// Sets a prefix for all the log messages, or removes it with `None`.
pub fn set_prefix(prefix: Option<&str>) {
    if let Ok(mut current) = PREFIX.write() {
        *current = prefix.map(|prefix| prefix.to_uppercase());
    }
}

/// Returns the path to the log file, if the logger writes one.
pub fn log_file() -> Option<&'static Path> {
    LOGGER.get().and_then(|logger| logger.file_path.as_deref())
}

/// Flushes the log file.
pub fn flush() {
    log::logger().flush();
}

/// Returns the default path of the log file for a cross-match plan.
///
/// The file is `~/.local/share/xmatch_rs/logs/xmatch_<plan>.log`.
pub fn default_log_file(plan: &str) -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".local/share/xmatch_rs/logs")
            .join(format!("xmatch_{plan}.log"))
    })
}
