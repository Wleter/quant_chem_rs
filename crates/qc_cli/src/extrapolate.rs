//! The `extrapolate` command: energies in the limit of a complete basis set from two finished
//! calculations or scans.

use std::fs;
use std::path::{
    Path,
    PathBuf,
};

use anyhow::{
    Context,
    bail,
    ensure,
};
use log::info;
use qc_calculation::{
    CalculationInput,
    CalculationOutput,
    Energies,
    Extrapolation,
    ExtrapolationOutput,
    InteractionEnergy,
};

use crate::collect::{
    PointResult,
    PointStatus,
    TableOptions,
    write_tables,
};
use crate::output_file::OutputFile;
use crate::scan_directory::{
    ScanDirectory,
    not_an_output,
};
use crate::{
    program,
    run_info,
};

/// How energies are extrapolated, and what is written.
#[derive(Debug)]
pub(crate) struct ExtrapolateOptions {
    /// The cardinal numbers of the basis sets, the smaller one first.
    pub(crate) cardinal_numbers: [u32; 2],
    /// The output file, or the directory for the tables of scans.
    pub(crate) output: PathBuf,
    /// Overwrite an existing output file.
    pub(crate) force: bool,
    /// The form of the tables of scans.
    pub(crate) tables: TableOptions,
}

/// Extrapolates the energies of the calculations at `paths`, two output files or two directories
/// of scans, with the smaller basis set first.
///
/// # Errors
///
/// Returns an error if the results can't be read or don't belong together ([`Extrapolation::new`]),
/// if one of two output files has no energy, or if the output can't be written. Points of scans
/// without an energy in both basis sets are gaps in the tables.
pub(crate) fn extrapolate(paths: [&Path; 2], options: &ExtrapolateOptions) -> anyhow::Result<()> {
    match paths.map(Path::is_dir) {
        [true, true] => extrapolate_scans(paths, options),
        [false, false] => {
            ensure!(
                options.tables.columns.is_none() && !options.tables.flat,
                "`--columns` and `--flat` need the directories of two scans"
            );
            extrapolate_outputs(paths, options)
        }
        _ => bail!("give two output files or the directories of two scans, not one of each"),
    }
}

fn extrapolate_outputs(paths: [&Path; 2], options: &ExtrapolateOptions) -> anyhow::Result<()> {
    let [smaller, larger] = paths;
    let outputs = [read_output(smaller)?, read_output(larger)?];
    let [first, second] = &outputs;
    let extrapolation = extrapolation(options, [input(first, smaller)?, input(second, larger)?], paths)?;
    for (output, path) in outputs.iter().zip(paths) {
        ensure!(
            output.energy.is_some(),
            "`{}` has no energy: {}",
            path.display(),
            PointStatus::of(Some(output)).name()
        );
    }
    let (energy, interaction_energy) =
        limits(&extrapolation, [first, second]).context("only one of the calculations has an interaction energy")?;

    ensure!(
        !is_same_path(&options.output, smaller) && !is_same_path(&options.output, larger),
        "the output file `{}` is one of the calculations",
        options.output.display()
    );
    let file = OutputFile::create(&options.output, smaller, options.force)?;
    let unit = &second.units.energy;
    info!("extrapolated total energy {:.10} {unit}", energy.total);
    if let Some(interaction) = &interaction_energy {
        info!("extrapolated interaction energy {:.10} {unit}", interaction.total);
    }
    file.write(&ExtrapolationOutput {
        program: program(),
        run: run_info(),
        energy_unit: unit.clone(),
        extrapolated_from: extrapolation.basis_sets().clone(),
        energy,
        triples: triples(&extrapolation, [first, second]),
        interaction_energy,
    })?;
    info!("output written to `{}`", options.output.display());
    Ok(())
}

fn extrapolate_scans(paths: [&Path; 2], options: &ExtrapolateOptions) -> anyhow::Result<()> {
    let [smaller, larger] = paths;
    for path in paths {
        ensure!(
            !is_same_path(&options.output, path),
            "the tables would replace those of the scan in `{}`; choose another `--output`",
            path.display()
        );
    }
    let (first, grid) = ScanDirectory::open_existing(smaller)?;
    // The inputs have the same scan, so the grid is the same.
    let (second, _) = ScanDirectory::open_existing(larger)?;
    let inputs = [first.read_input()?, second.read_input()?];
    let extrapolation = extrapolation(options, inputs.each_ref(), paths)?;

    let extrapolate_point = |index| {
        let outputs = [first.read_output(index)?, second.read_output(index)?];
        anyhow::Ok(point_result(&extrapolation, outputs.each_ref().map(Option::as_ref)))
    };
    let results = (0..grid.points().len())
        .map(extrapolate_point)
        .collect::<anyhow::Result<Vec<_>>>()?;
    write_tables(
        &grid,
        &results,
        Some(extrapolation.basis_sets()),
        &options.output,
        &options.tables,
    )
}

/// Returns the extrapolated energies of a point with these outputs. Without both energies, it has
/// the status of the first output that lacks one.
fn point_result(extrapolation: &Extrapolation, outputs: [Option<&CalculationOutput>; 2]) -> PointResult {
    let extrapolated = match outputs {
        [Some(smaller), Some(larger)] => {
            let outputs = [smaller, larger];
            limits(extrapolation, outputs).map(|limits| (limits, triples(extrapolation, outputs)))
        }
        _ => None,
    };
    let Some(((energy, interaction), triples_energy)) = extrapolated else {
        let status = outputs
            .map(PointStatus::of)
            .into_iter()
            .find(|status| *status != PointStatus::Converged);
        return PointResult::without_values(status.unwrap_or(PointStatus::Failed));
    };
    PointResult {
        energy: Some(energy.total),
        correlation_energy: energy.correlation,
        triples_energy,
        interaction_energy: interaction.as_ref().map(|energy| energy.total),
        interaction_correlation_energy: interaction.as_ref().and_then(|energy| energy.correlation),
        interaction_triples_energy: interaction.and_then(|energy| energy.triples),
        ..PointResult::without_values(PointStatus::Converged)
    }
}

/// Returns the extrapolated total and interaction energies, or `None` if an energy is missing in
/// one of the outputs only, or the total energy in both.
fn limits(
    extrapolation: &Extrapolation,
    [smaller, larger]: [&CalculationOutput; 2],
) -> Option<(Energies, Option<InteractionEnergy>)> {
    let energies = extrapolation.energies([smaller.energy.as_ref()?, larger.energy.as_ref()?]);
    let interaction = |output: &'_ CalculationOutput| output.interaction.as_ref()?.energy.clone();
    let interaction = match (interaction(smaller), interaction(larger)) {
        (Some(smaller), Some(larger)) => Some(extrapolation.interaction_energy([&smaller, &larger])),
        (None, None) => None,
        (Some(_), None) | (None, Some(_)) => return None,
    };
    Some((energies, interaction))
}

/// Returns the extrapolated part of the correction (T) in the correlation energy of a molecule, or
/// `None` without one.
fn triples(extrapolation: &Extrapolation, outputs: [&CalculationOutput; 2]) -> Option<f64> {
    extrapolation.triples(outputs.map(|output| output.correlation.as_ref()?.triples))
}

fn extrapolation(
    options: &ExtrapolateOptions,
    inputs: [&CalculationInput; 2],
    [smaller, larger]: [&Path; 2],
) -> anyhow::Result<Extrapolation> {
    Extrapolation::new(options.cardinal_numbers, inputs)
        .with_context(|| format!("cannot extrapolate `{}` and `{}`", smaller.display(), larger.display()))
}

fn read_output(path: &Path) -> anyhow::Result<CalculationOutput> {
    let text = fs::read(path).with_context(|| format!("cannot read `{}`", path.display()))?;
    serde_json::from_slice(&text).with_context(|| not_an_output(path))
}

fn input<'a>(output: &'a CalculationOutput, path: &Path) -> anyhow::Result<&'a CalculationInput> {
    output
        .input
        .as_ref()
        .with_context(|| format!("`{}` is the output of an input that could not be read", path.display()))
}

/// Returns whether both paths name the same existing file or directory.
fn is_same_path(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}
