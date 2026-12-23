//! The `run` command for an input with a scan.

use std::collections::{
    BTreeMap,
    BTreeSet,
};
use std::path::Path;
use std::process::ExitCode;

use log::{
    debug,
    info,
    warn,
};
use qc_calculation::{
    ProgramInfo,
    ResolvedScan,
    RunInfo,
    ScanRunner,
    ScanStart,
    Status,
};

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
/// other process is computing. The exit code says whether all results of the chosen points that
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
    let directory = ScanDirectory::open(path, scan.input(), n_points)?;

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

    let mut runner = scan.runner(program, run);
    let uses_densities = scan
        .input()
        .scan
        .as_ref()
        .is_some_and(|section| section.start == ScanStart::PreviousPoint);
    let (mut n_computed, mut n_finished, mut n_claimed, mut n_failed) = (0, 0, 0, 0);
    for &index in &points {
        let Some(_claim) = directory.claim(index)? else {
            debug!("point {} is being computed by another process", index + 1);
            n_claimed += 1;
            continue;
        };
        // Read with the claim, as another process may have finished the point just before.
        let finished = directory.record(index)?.filter(|record| outdated.get(&index) != Some(record));
        let status = match finished {
            Some(PointRecord { status, .. }) => {
                debug!("point {} has a result", index + 1);
                n_finished += 1;
                if uses_densities && status == Status::Converged {
                    start_from(&mut runner, &directory, index);
                }
                status
            }
            None => {
                if uses_densities && !runner.has_start() {
                    start_from_closest(&mut runner, scan, &directory, index, &outdated);
                }
                let (output, saved) = runner.run_point(index);
                report(&output);
                directory.write(index, &output, saved.as_ref())?;
                n_computed += 1;
                output.status
            }
        };
        if status != Status::Converged {
            n_failed += 1;
        }
    }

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

/// Lets the next points start from the saved point `index`. Without a valid file they start from
/// another point, which is reported but no reason to stop.
fn start_from(runner: &mut ScanRunner<'_>, directory: &ScanDirectory, index: usize) {
    let result = directory.read_density(index).and_then(|saved| Ok(runner.start_from(saved)?));
    if let Err(error) = result {
        warn!("no point starts from point {}: {error:#}", index + 1);
    }
}

/// Lets the point `index` start from the closest point with a density, whichever process computed
/// it. Those that are `outdated` are left out.
fn start_from_closest(
    runner: &mut ScanRunner<'_>,
    scan: &ResolvedScan,
    directory: &ScanDirectory,
    index: usize,
    outdated: &BTreeMap<usize, PointRecord>,
) {
    let saved: BTreeSet<usize> = (0..scan.n_points())
        .filter(|other| *other != index && !outdated.contains_key(other) && directory.has_density(*other))
        .collect();
    if let Some(closest) = scan.closest_point(index, saved) {
        start_from(runner, directory, closest);
    }
}
