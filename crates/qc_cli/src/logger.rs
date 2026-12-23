//! Log messages on stderr.

use std::io::Write;

use log::{
    Level,
    LevelFilter,
    Log,
    Metadata,
    Record,
};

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
        // A closed stderr must not end the calculation.
        let _ = writeln!(std::io::stderr(), "{mark}{}", record.args());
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
