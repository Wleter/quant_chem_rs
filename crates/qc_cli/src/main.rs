//! The command line program for quantum-chemistry calculations.
//!
//! - `qc_cli run <input>` runs the calculation of an input file and writes its output file, also
//!   when the calculation fails. The results of a scan are written to a directory, and several
//!   processes started with the same input share its points.
//! - `qc_cli collect <directory>` writes the energies and dipole moments of a scan as tables.
//! - `qc_cli extrapolate <smaller> <larger> --cardinal-numbers X Y -o <output>` extrapolates the
//!   energies of two finished calculations or scans to the limit of a complete basis set.
//! - `qc_cli check <input>` checks an input file and prints it with every default filled in,
//!   together with a summary of the molecule in its basis.
//! - `qc_cli schema --out <dir>` writes the JSON Schemas of the input and output files.
//!
//! Results go to files or stdout as JSON, messages to stderr. The exit status is 0 on success, 1 if
//! the calculation failed or did not converge or the command could not be carried out, and 2 if the
//! command line is invalid. What the files contain is defined in [`qc_calculation`].

mod collect;
mod extrapolate;
mod input_file;
mod logger;
mod output_file;
mod scan;
mod scan_directory;
mod selection;

use std::fs::File;
use std::num::NonZeroUsize;
use std::path::{
    Path,
    PathBuf,
};
use std::process::ExitCode;

use anyhow::{
    Context,
    ensure,
};
use clap::{
    ArgAction,
    Args,
    Parser,
    Subcommand,
};
use jiff::ZonedDateTime;
use log::{
    LevelFilter,
    error,
    info,
    warn,
};
use qc_calculation::{
    CalculationInput,
    CalculationOutput,
    ExtrapolationOutput,
    ProgramInfo,
    ResolvedCalculation,
    RunInfo,
    Status,
    SystemSummary,
    error_text,
};
use schemars::schema_for;
use serde::Serialize;

use crate::collect::{
    CollectOptions,
    Surface,
    TableOptions,
};
use crate::extrapolate::ExtrapolateOptions;
use crate::input_file::InputFile;
use crate::output_file::{
    OutputFile,
    write_json,
};
use crate::scan::ScanOptions;
use crate::selection::PointSelection;

/// Quantum-chemistry electronic-structure calculations.
#[derive(Debug, Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    #[command(flatten)]
    verbosity: Verbosity,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run a calculation and write its output file, or a scan and write a directory of outputs.
    ///
    /// The points of a scan that have a result already are skipped, so that the same command
    /// continues an interrupted scan. Points on different lines of a scan run at the same time if
    /// the memory is enough (`parallel.points` in the input). Several processes can run the same
    /// scan at the same time too.
    Run {
        /// The input file (.json5, .jsonc, .json or .toml).
        input: PathBuf,
        /// The output file, or the directory of a scan [default: the input file with the extension
        /// .out.json, or .scan].
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Overwrite an existing output file; compute the points of a scan again that have a
        /// result.
        #[arg(long)]
        force: bool,
        /// Only these points of a scan, numbered from 1, for example 1-5,8.
        #[arg(short = 'i', long)]
        points: Option<PointSelection>,
        /// Compute the points of a scan again that failed or did not converge.
        #[arg(long)]
        retry_failed: bool,
        /// The number of threads, whatever the input file says [default: `parallel.threads` of the
        /// input, or else all that the computer can run at the same time]. Limits for single stages
        /// in `parallel.stages` still apply.
        #[arg(short, long, value_name = "N")]
        threads: Option<NonZeroUsize>,
    },
    /// Write the total energies, interaction energies and dipole moments of a scan as tables.
    ///
    /// On a grid with every combination of its values, surface.json has all of them as arrays
    /// with one dimension per variable, and surface.csv has the interaction energies, or
    /// the total energies of a scan without them, with one variable across the columns. Otherwise,
    /// and for a single variable, points.csv has one row per point, with all of them. Tables that
    /// exist are replaced.
    Collect {
        /// The directory of the scan.
        directory: PathBuf,
        /// The directory for the tables [default: the directory of the scan].
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[command(flatten)]
        tables: TableOptions,
    },
    /// Extrapolate the energies in two basis sets to the limit of a complete basis set.
    ///
    /// The two calculations, or scans, differ only in the basis set, both of one family such as
    /// aug-cc-pVXZ. The error is taken to fall off with the cardinal number X as exp(-1.63 X) for
    /// Hartree-Fock energies and as 1/X^3 for correlation energies. Two outputs give one output
    /// file, two scans a directory with the tables of `collect`, which replace existing ones.
    Extrapolate {
        /// The output file, or the directory of a scan, with the smaller basis set.
        smaller: PathBuf,
        /// The one with the larger basis set.
        larger: PathBuf,
        /// The cardinal numbers of the smaller and the larger basis set: 2 for D, 3 for T, 4 for Q,
        /// ...
        #[arg(short, long, required = true, num_args = 2, value_names = ["X", "Y"])]
        cardinal_numbers: Vec<u32>,
        /// The output file, or the directory for the tables of scans.
        #[arg(short, long)]
        output: PathBuf,
        /// Overwrite an existing output file.
        #[arg(long)]
        force: bool,
        #[command(flatten)]
        tables: TableOptions,
    },
    /// Check an input file; print it with all defaults and a summary of the system as JSON.
    Check {
        /// The input file (.json5, .jsonc, .json or .toml).
        input: PathBuf,
    },
    /// Write the JSON Schemas of input and output files, for editors and other programs.
    Schema {
        /// The directory for the schemas of inputs, outputs, surfaces and extrapolations, created
        /// if missing. Existing schemas are replaced.
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Debug, Args)]
struct Verbosity {
    /// Show more messages, such as every SCF iteration.
    #[arg(short, long, global = true, action = ArgAction::Count, conflicts_with = "quiet")]
    verbose: u8,
    /// Show only warnings and errors.
    #[arg(short, long, global = true)]
    quiet: bool,
}

impl Verbosity {
    fn level(&self) -> LevelFilter {
        match (self.quiet, self.verbose) {
            (true, _) => LevelFilter::Warn,
            (false, 0) => LevelFilter::Info,
            (false, 1) => LevelFilter::Debug,
            (false, _) => LevelFilter::Trace,
        }
    }
}

/// What `check` prints.
#[derive(Debug, Serialize)]
struct CheckReport<'a> {
    /// The input with every default filled in.
    input: &'a CalculationInput,
    /// The number of points of a scan.
    #[serde(skip_serializing_if = "Option::is_none")]
    n_points: Option<usize>,
    /// The molecule in its basis, in a scan at the first point that can be computed.
    system: SystemSummary,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    logger::init(cli.verbosity.level());
    let result = match cli.command {
        Command::Run {
            input,
            output,
            force,
            points,
            retry_failed,
            threads,
        } => {
            let options = ScanOptions {
                points,
                retry_failed,
                force,
            };
            run(&input, output, threads, &options)
        }
        Command::Collect {
            directory,
            output,
            tables,
        } => {
            let options = CollectOptions { output, tables };
            collect::collect(&directory, &options).map(|()| ExitCode::SUCCESS)
        }
        Command::Extrapolate {
            smaller,
            larger,
            cardinal_numbers,
            output,
            force,
            tables,
        } => {
            let cardinal_numbers = <[u32; 2]>::try_from(cardinal_numbers).expect("the command line takes two numbers");
            let options = ExtrapolateOptions {
                cardinal_numbers,
                output,
                force,
                tables,
            };
            extrapolate::extrapolate([&smaller, &larger], &options).map(|()| ExitCode::SUCCESS)
        }
        Command::Check { input } => check(&input).map(|()| ExitCode::SUCCESS),
        Command::Schema { out } => write_schemas(&out).map(|()| ExitCode::SUCCESS),
    };
    result.unwrap_or_else(|error| {
        error!("{}", error_text(error.as_ref()));
        ExitCode::FAILURE
    })
}

/// Runs the calculation or the scan of the file `input` and writes its results. `threads` replaces
/// the number in the input. The exit code says whether the calculation converged, at all points of
/// a scan.
///
/// # Errors
///
/// Returns an error if the input file can't be read, if the output can't be created or written, or
/// if the input of a scan is invalid. Every other failure is recorded in the output.
fn run(
    input: &Path,
    output: Option<PathBuf>,
    threads: Option<NonZeroUsize>,
    options: &ScanOptions,
) -> anyhow::Result<ExitCode> {
    let run = run_info();
    let input_file = InputFile::read(input)?;
    let mut parsed = input_file.parse();
    if let (Ok(calculation), Some(threads)) = (&mut parsed, threads) {
        calculation.parallel.threads = Some(threads);
    }

    if let Ok(calculation) = &parsed
        && calculation.scan.is_some()
    {
        let ResolvedCalculation::Scan(resolved) = calculation.clone().resolve(input_file.directory())? else {
            unreachable!("an input with a scan resolves to a scan");
        };
        let directory = output.unwrap_or_else(|| input.with_extension("scan"));
        return scan::run(&resolved, &directory, options, program(), run);
    }

    ensure!(
        parsed.is_err() || (options.points.is_none() && !options.retry_failed),
        "`--points` and `--retry-failed` need an input with a `scan`"
    );
    let output = output.unwrap_or_else(|| input.with_extension("out.json"));
    let output_file = OutputFile::create(&output, input, options.force)?;
    let result = calculate(parsed, input_file.directory(), run);
    report(&result);
    output_file.write(&result)?;
    info!("output written to `{}`", output.display());
    Ok(match result.status {
        Status::Converged => ExitCode::SUCCESS,
        Status::NotConverged | Status::Failed => ExitCode::FAILURE,
    })
}

/// Returns the description of a run that starts now.
fn run_info() -> RunInfo {
    RunInfo {
        started: ZonedDateTime::now().strftime("%Y-%m-%dT%H:%M:%S%:z").to_string(),
    }
}

fn program() -> ProgramInfo {
    ProgramInfo {
        name: env!("CARGO_PKG_NAME").to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        git_commit: option_env!("QC_GIT_COMMIT").map(str::to_owned),
    }
}

/// Returns the output of the calculation of one geometry with the input `parsed` from a file in
/// `directory`, whether or not it succeeds.
fn calculate(parsed: anyhow::Result<CalculationInput>, directory: &Path, run: RunInfo) -> CalculationOutput {
    let input = match parsed {
        Ok(input) => input,
        Err(error) => return CalculationOutput::failed(program(), run, None, error.as_ref()),
    };
    match input.clone().resolve(directory) {
        Ok(ResolvedCalculation::SinglePoint(resolved)) => resolved.run(program(), run),
        Ok(ResolvedCalculation::Scan(_)) => unreachable!("the input has no scan"),
        Err(error) => CalculationOutput::failed(program(), run, Some(input), &error),
    }
}

/// Logs how a calculation ended.
fn report(output: &CalculationOutput) {
    for warning in &output.warnings {
        warn!("{warning}");
    }
    let fragments = output.interaction.iter().flat_map(|interaction| &interaction.fragments);
    for (fragment, number) in fragments.zip(1..) {
        for warning in &fragment.warnings {
            warn!("fragment {number}: {warning}");
        }
    }
    if let Some(error) = &output.error {
        error!("{error}");
    }
    if let (Some(energy), Some(convergence)) = (&output.energy, &output.convergence) {
        let parts = match (energy.hartree_fock, energy.correlation) {
            (Some(hartree_fock), Some(correlation)) => {
                format!(" (Hartree–Fock {hartree_fock:.10}, correlation {correlation:.10})")
            }
            _ => String::new(),
        };
        info!(
            "converged in {} iterations, total energy {:.10} {}{parts}",
            convergence.n_iterations, energy.total, output.units.energy
        );
    }
    if let Some(energy) = output
        .interaction
        .as_ref()
        .and_then(|interaction| interaction.energy.as_ref())
    {
        info!("interaction energy {:.10} {}", energy.total, output.units.energy);
    }
}

/// Prints the resolved input of the file `input` and the summary of its system.
///
/// # Errors
///
/// Returns an error if the input is invalid.
fn check(input: &Path) -> anyhow::Result<()> {
    let input_file = InputFile::read(input)?;
    let resolved = input_file.parse()?.resolve(input_file.directory())?;
    let (n_points, system) = match &resolved {
        ResolvedCalculation::SinglePoint(resolved) => (None, resolved.summary()?),
        ResolvedCalculation::Scan(scan) => {
            let n_points = scan.n_points();
            let point = (0..n_points)
                .find_map(|index| scan.point(index).ok())
                .context("no point of the scan can be computed")?;
            (Some(n_points), point.summary()?)
        }
    };
    let report = CheckReport {
        input: resolved.input(),
        n_points,
        system,
    };
    write_json(std::io::stdout().lock(), &report).context("cannot write to stdout")
}

/// Writes the schemas of the input, output, surface and extrapolation files to the directory `out`.
///
/// # Errors
///
/// Returns an error if the directory can't be created or a file can't be written.
fn write_schemas(out: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(out).with_context(|| format!("cannot create the directory `{}`", out.display()))?;
    for (name, schema) in [
        ("input.schema.json", schema_for!(CalculationInput)),
        ("output.schema.json", schema_for!(CalculationOutput)),
        ("surface.schema.json", schema_for!(Surface)),
        ("extrapolation.schema.json", schema_for!(ExtrapolationOutput)),
    ] {
        let path = out.join(name);
        File::create(&path)
            .map_err(anyhow::Error::from)
            .and_then(|file| write_json(file, &schema))
            .with_context(|| format!("cannot write `{}`", path.display()))?;
        info!("schema written to `{}`", path.display());
    }
    Ok(())
}
