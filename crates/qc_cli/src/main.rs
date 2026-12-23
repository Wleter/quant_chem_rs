//! The command line program for quantum-chemistry calculations.
//!
//! - `qc_cli run <input>` runs the calculation of an input file and writes its output file, also
//!   when the calculation fails.
//! - `qc_cli check <input>` checks an input file and prints it with every default filled in,
//!   together with a summary of the molecule in its basis.
//! - `qc_cli schema --out <dir>` writes the JSON Schemas of the input and output files.
//!
//! Results go to files or stdout as JSON, messages to stderr. The exit status is 0 on success, 1 if
//! the calculation failed or did not converge or the command could not be carried out, and 2 if the
//! command line is invalid. What the files contain is defined in [`qc_calculation`].

mod input_file;
mod logger;
mod output_file;

use std::fs::File;
use std::path::{
    Path,
    PathBuf,
};
use std::process::ExitCode;

use anyhow::{
    Context,
    anyhow,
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
    ProgramInfo,
    ResolvedCalculation,
    RunInfo,
    Status,
    SystemSummary,
    error_text,
};
use schemars::schema_for;
use serde::Serialize;

use crate::input_file::InputFile;
use crate::output_file::{
    OutputFile,
    write_json,
};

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
    /// Run a calculation and write its output file.
    Run {
        /// The input file (.json5, .jsonc, .json or .toml).
        input: PathBuf,
        /// The output file [default: the input file with the extension .out.json].
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Overwrite an existing output file.
        #[arg(long)]
        force: bool,
    },
    /// Check an input file; print it with all defaults and a summary of the system as JSON.
    Check {
        /// The input file (.json5, .jsonc, .json or .toml).
        input: PathBuf,
    },
    /// Write the JSON Schemas of input and output files, for editors and other programs.
    Schema {
        /// The directory for input.schema.json and output.schema.json, created if missing.
        /// Existing schemas are replaced.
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
        Command::Run { input, output, force } => run(&input, output, force),
        Command::Check { input } => check(&input).map(|()| ExitCode::SUCCESS),
        Command::Schema { out } => write_schemas(&out).map(|()| ExitCode::SUCCESS),
    };
    result.unwrap_or_else(|error| {
        error!("{}", error_text(error.as_ref()));
        ExitCode::FAILURE
    })
}

/// Runs the calculation of the file `input` and writes its output file. The exit code says whether
/// it converged.
///
/// # Errors
///
/// Returns an error if the input file can't be read or the output file can't be created or written.
/// Every other failure is recorded in the output file.
fn run(input: &Path, output: Option<PathBuf>, force: bool) -> anyhow::Result<ExitCode> {
    let run = RunInfo {
        started: ZonedDateTime::now().strftime("%Y-%m-%dT%H:%M:%S%:z").to_string(),
    };
    let input_file = InputFile::read(input)?;
    let output = output.unwrap_or_else(|| input.with_extension("out.json"));
    let output_file = OutputFile::create(&output, input, force)?;

    let result = calculate(&input_file, run);
    for warning in &result.warnings {
        warn!("{warning}");
    }
    if let Some(error) = &result.error {
        error!("{error}");
    }
    if let (Some(energy), Some(convergence)) = (&result.energy, &result.convergence) {
        info!(
            "converged in {} iterations, total energy {:.10} {}",
            convergence.n_iterations, energy.total, result.units.energy
        );
    }
    output_file.write(&result)?;
    info!("output written to `{}`", output.display());
    Ok(match result.status {
        Status::Converged => ExitCode::SUCCESS,
        Status::NotConverged | Status::Failed => ExitCode::FAILURE,
    })
}

/// Returns the output of the calculation in `input_file`, whether or not it succeeds.
fn calculate(input_file: &InputFile, run: RunInfo) -> CalculationOutput {
    let program = ProgramInfo {
        name: env!("CARGO_PKG_NAME").to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        git_commit: option_env!("QC_GIT_COMMIT").map(str::to_owned),
    };
    let input = match input_file.parse() {
        Ok(input) => input,
        Err(error) => return CalculationOutput::failed(program, run, None, error.as_ref()),
    };
    match input.clone().resolve(input_file.directory()) {
        Ok(ResolvedCalculation::SinglePoint(resolved)) => resolved.run(program, run),
        Ok(ResolvedCalculation::Scan(_)) => {
            let error = anyhow!("`run` can't compute an input with a `scan` yet, only `check` it");
            CalculationOutput::failed(program, run, Some(input), error.as_ref())
        }
        Err(error) => CalculationOutput::failed(program, run, Some(input), &error),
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
            let n_points = scan.scan().grid().points().len();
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

/// Writes the schemas of the input and output files to the directory `out`.
///
/// # Errors
///
/// Returns an error if the directory can't be created or a file can't be written.
fn write_schemas(out: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(out).with_context(|| format!("cannot create the directory `{}`", out.display()))?;
    for (name, schema) in [
        ("input.schema.json", schema_for!(CalculationInput)),
        ("output.schema.json", schema_for!(CalculationOutput)),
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
