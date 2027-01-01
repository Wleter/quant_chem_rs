//! Log messages on stderr.

use std::io::Write;
use std::thread;

use log::{
    Level,
    LevelFilter,
    Log,
    Metadata,
    Record,
};

/// The start of the names of threads that compute points of a scan at the same time. A number
/// follows, which is put before their messages.
pub(crate) const RUNNER_THREAD: &str = "runner";

/// Writes the messages of the `qc_*` crates to stderr, warnings and errors marked as such.
struct StderrLogger;

impl Log for StderrLogger {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.target().starts_with("qc_")
    }

    fn log(&self, record: &Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let mark = match record.level() {
            Level::Error => "error: ",
            Level::Warn => "warning: ",
            Level::Info | Level::Debug | Level::Trace => "",
        };
        let thread = thread::current();
        let runner = thread.name().and_then(|name| name.strip_prefix(RUNNER_THREAD));
        let runner = runner.map_or(String::new(), |number| format!("[{}] ", number.trim_start()));
        // A closed stderr must not end the calculation.
        let _ = writeln!(std::io::stderr(), "{runner}{mark}{}", record.args());
    }

    fn flush(&self) {}
}

/// Starts logging messages up to `level` to stderr.
///
/// # Panics
///
/// Panics if a logger has already been set.
pub(crate) fn init(level: LevelFilter) {
    log::set_logger(&StderrLogger).expect("the logger is set once, at the start of the program");
    log::set_max_level(level);
}
