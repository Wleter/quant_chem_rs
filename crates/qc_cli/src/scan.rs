//! The `run` command for an input with a scan.

use std::collections::{
    BTreeMap,
    BTreeSet,
};
use std::panic::resume_unwind;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{
    AtomicBool,
    AtomicUsize,
    Ordering,
};
use std::sync::{
    Condvar,
    Mutex,
};
use std::thread;

use anyhow::Context;
use log::{
    debug,
    info,
    warn,
};
use qc_calculation::{
    ProgramInfo,
    ResolvedScan,
    RunInfo,
    SavedPoint,
    ScanRunner,
    ScanStart,
    Status,
};

use crate::logger::RUNNER_THREAD;
use crate::report;
use crate::scan_directory::{
    PointRecord,
    ScanDirectory,
};
use crate::selection::PointSelection;

/// Which points are computed.
#[derive(Debug)]
pub(crate) struct ScanOptions {
    /// The points to consider; all without it.
    pub(crate) points: Option<PointSelection>,
    /// Compute points again that have failed or not converged.
    pub(crate) retry_failed: bool,
    /// Compute all points again.
    pub(crate) force: bool,
}

/// Computes the points of `scan` that have no result in the directory `path` yet and that no
/// other process is computing, several at the same time if `parallel.points` in the input says so.
/// The exit code says whether all results of the chosen points that
/// exist in the end are converged.
///
/// # Errors
///
/// Returns an error if a chosen point doesn't exist, if the directory belongs to another scan or
/// if its files can't be read or written. Failed calculations are recorded as results.
pub(crate) fn run(
    scan: &ResolvedScan,
    path: &Path,
    options: &ScanOptions,
    program: ProgramInfo,
    run: RunInfo,
) -> anyhow::Result<ExitCode> {
    let n_points = scan.n_points();
    let points = match &options.points {
        Some(selection) => selection.indices(n_points)?,
        None => (0..n_points).collect(),
    };
    let directory = ScanDirectory::open(path, scan)?;

    // Results that are to be replaced. One that is written after this moment comes from another
    // process with the same task and stays.
    let mut outdated: BTreeMap<usize, PointRecord> = BTreeMap::new();
    if options.force || options.retry_failed {
        for &index in &points {
            if let Some(record) = directory.record(index)?
                && (options.force || record.status != Status::Converged)
            {
                outdated.insert(index, record);
            }
        }
    }

    let lines = scan.lines(points.iter().copied());
    let runners = scan.runners(&lines, &program, &run)?;
    if runners.len() > 1 {
        info!("{} points at the same time, on different lines of the scan", runners.len());
    }
    let job = Job {
        scan,
        directory: &directory,
        outdated: &outdated,
        uses_densities: scan
            .input()
            .scan
            .as_ref()
            .is_some_and(|section| section.start == ScanStart::PreviousPoint),
        starts: LineStarts::new(lines.len()),
        next_line: AtomicUsize::new(0),
        is_stopped: AtomicBool::new(false),
        lines,
    };
    let Counts {
        n_computed,
        n_finished,
        n_claimed,
        n_failed,
    } = job.run(runners)?;

    info!(
        "{n_computed} of {} points computed, {n_finished} had a result, {n_claimed} are being computed by other processes; \
         results in `{}`",
        points.len(),
        path.display()
    );
    if n_failed > 0 {
        warn!("{n_failed} points failed or did not converge; `--retry-failed` computes them again");
        return Ok(ExitCode::FAILURE);
    }
    Ok(ExitCode::SUCCESS)
}

/// How many points ended in which way.
#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    n_computed: usize,
    /// Those that had a result before.
    n_finished: usize,
    /// Those that other processes are computing.
    n_claimed: usize,
    /// Those with a result that is not converged.
    n_failed: usize,
}

impl Counts {
    fn add(&mut self, other: Self) {
        self.n_computed += other.n_computed;
        self.n_finished += other.n_finished;
        self.n_claimed += other.n_claimed;
        self.n_failed += other.n_failed;
    }
}

/// The lines of a scan, which several runners take one after the other.
struct Job<'a> {
    scan: &'a ResolvedScan,
    directory: &'a ScanDirectory,
    /// Results to be replaced.
    outdated: &'a BTreeMap<usize, PointRecord>,
    /// Whether points start from others.
    uses_densities: bool,
    lines: Vec<Vec<usize>>,
    /// The index of the next line to take.
    next_line: AtomicUsize,
    starts: LineStarts,
    /// Set when a file can't be read or written, so that no more points are computed.
    is_stopped: AtomicBool,
}

impl Job<'_> {
    /// Computes the points of all lines, a line with each of the `runners` at the same time.
    ///
    /// # Errors
    ///
    /// Returns the first error of a file that can't be read or written, when the points that were
    /// being computed are finished.
    fn run(&self, mut runners: Vec<ScanRunner<'_>>) -> anyhow::Result<Counts> {
        // A single runner needs no thread, and no name in the messages.
        if let [runner] = runners.as_mut_slice() {
            return self.take_lines(runner);
        }
        thread::scope(|scope| {
            let handles = runners
                .iter_mut()
                .zip(1..)
                .map(|(runner, number)| {
                    thread::Builder::new()
                        .name(format!("{RUNNER_THREAD} {number}"))
                        .spawn_scoped(scope, || self.take_lines(runner))
                        .inspect_err(|_| self.is_stopped.store(true, Ordering::Relaxed))
                        .context("cannot start a thread")
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let mut counts = Counts::default();
            let mut first_error = None;
            for handle in handles {
                match handle.join().unwrap_or_else(|panic| resume_unwind(panic)) {
                    Ok(part) => counts.add(part),
                    Err(error) => first_error = first_error.or(Some(error)),
                }
            }
            first_error.map_or(Ok(counts), Err)
        })
    }

    /// Computes lines with `runner` until none is left.
    fn take_lines(&self, runner: &mut ScanRunner<'_>) -> anyhow::Result<Counts> {
        let mut counts = Counts::default();
        loop {
            let line = self.next_line.fetch_add(1, Ordering::Relaxed);
            if line >= self.lines.len() {
                return Ok(counts);
            }
            let result = self.run_line(runner, line, &mut counts);
            if result.is_err() {
                self.is_stopped.store(true, Ordering::Relaxed);
            }
            result?;
        }
    }

    /// Computes the points of the line with the index `line` that have no result.
    fn run_line(&self, runner: &mut ScanRunner<'_>, line: usize, counts: &mut Counts) -> anyhow::Result<()> {
        let start = match line.checked_sub(1) {
            Some(line_before) if self.uses_densities => self.starts.wait_for(line_before),
            _ => None,
        };
        // The next line waits for a start, which this line may not have itself.
        let line_start = LineStart {
            starts: &self.starts,
            line,
            otherwise: start.clone(),
        };
        runner.start_line(start)?;

        for &index in &self.lines[line] {
            if self.is_stopped.load(Ordering::Relaxed) {
                break;
            }
            let Some(_claim) = self.directory.claim(index)? else {
                debug!("point {} is being computed by another process", index + 1);
                counts.n_claimed += 1;
                continue;
            };
            // Read with the claim, as another process may have finished the point just before.
            let finished = self
                .directory
                .record(index)?
                .filter(|record| self.outdated.get(&index) != Some(record));
            let status = match finished {
                Some(PointRecord { status, .. }) => {
                    debug!("point {} has a result", index + 1);
                    counts.n_finished += 1;
                    if self.uses_densities
                        && self.directory.has_density(index)
                        && let Some(saved) = start_from(runner, self.directory, index)
                    {
                        line_start.set(&saved);
                    }
                    status
                }
                None => {
                    if self.uses_densities && !runner.has_start() {
                        self.start_from_closest(runner, index);
                    }
                    let (output, saved) = runner.run_point_with(index, |saved| line_start.set(saved));
                    report(&output);
                    self.directory.write(index, &output, saved.as_ref())?;
                    counts.n_computed += 1;
                    output.status
                }
            };
            if status != Status::Converged {
                counts.n_failed += 1;
            }
        }
        Ok(())
    }

    /// Lets the point `index` start from the closest point with a density, whichever process
    /// computed it. Those that are outdated are left out.
    fn start_from_closest(&self, runner: &mut ScanRunner<'_>, index: usize) {
        let has_density =
            |other: &usize| *other != index && !self.outdated.contains_key(other) && self.directory.has_density(*other);
        let saved: BTreeSet<usize> = (0..self.scan.n_points()).filter(has_density).collect();
        if let Some(closest) = self.scan.closest_point(index, saved) {
            start_from(runner, self.directory, closest);
        }
    }
}

/// Lets the next points start from the saved point `index`, and returns it. Without a valid file
/// they start from another point, which is reported but no reason to stop.
fn start_from(runner: &mut ScanRunner<'_>, directory: &ScanDirectory, index: usize) -> Option<SavedPoint> {
    let result = directory.read_density(index).and_then(|saved| {
        runner.start_from(saved.clone())?;
        Ok(saved)
    });
    result
        .inspect_err(|error| warn!("no point starts from point {}: {error:#}", index + 1))
        .ok()
}

/// What the first point of each line starts from: the first converged point of the line before.
///
/// Lines are taken in their order, so whoever waits for a line knows that it is being computed or
/// done.
struct LineStarts {
    /// For each line the start it gives to the next one, once this is known. It is `None` inside if
    /// there is no converged point up to this line.
    known: Mutex<Vec<Option<Option<SavedPoint>>>>,
    changed: Condvar,
}

impl LineStarts {
    fn new(n_lines: usize) -> Self {
        Self {
            known: Mutex::new(vec![None; n_lines]),
            changed: Condvar::new(),
        }
    }

    /// Waits until the start that `line` gives to the next one is known, and returns it.
    fn wait_for(&self, line: usize) -> Option<SavedPoint> {
        let known = self.known.lock().expect(NO_PANIC);
        let mut known = self.changed.wait_while(known, |known| known[line].is_none()).expect(NO_PANIC);
        // Only one line comes after `line`.
        known[line].replace(None).flatten()
    }
}

const NO_PANIC: &str = "nothing panics while the starts are locked";

/// Sets the start that a line gives to the next one, at the latest when it is dropped, so that the
/// next line never waits in vain.
struct LineStart<'a> {
    starts: &'a LineStarts,
    line: usize,
    /// The start if the line has no converged point.
    otherwise: Option<SavedPoint>,
}

impl LineStart<'_> {
    /// Sets the start to `saved`, unless the line has given one before.
    fn set(&self, saved: &SavedPoint) {
        self.set_if_unknown(|| Some(saved.clone()));
    }

    fn set_if_unknown(&self, start: impl FnOnce() -> Option<SavedPoint>) {
        let mut known = self.starts.known.lock().expect(NO_PANIC);
        if known[self.line].is_none() {
            known[self.line] = Some(start());
            self.starts.changed.notify_all();
        }
    }
}

impl Drop for LineStart<'_> {
    fn drop(&mut self) {
        let otherwise = self.otherwise.take();
        self.set_if_unknown(|| otherwise);
    }
}
