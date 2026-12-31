//! The `collect` command: tables of the energies, interaction energies and dipole moments of a
//! scan. Extrapolated scans have the same tables.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{
    Path,
    PathBuf,
};

use anyhow::{
    Context,
    bail,
    ensure,
};
use clap::Args;
use log::{
    info,
    warn,
};
use qc_calculation::{
    CalculationOutput,
    ExtrapolatedBasis,
    Status,
};
use qc_scan::{
    Grid,
    GridValue,
    Quantity,
};
use schemars::JsonSchema;
use serde::Serialize;
use serde_json::Value;

use crate::output_file::{
    write_json,
    write_whole,
};
use crate::scan_directory::ScanDirectory;

/// The variable that runs across the columns of `surface.csv` if none is chosen: the angle of
/// Jacobi coordinates.
const DEFAULT_COLUMNS: &str = "theta";

/// How many points without an energy are listed one by one in the messages.
const N_LISTED: usize = 10;

/// Which tables `collect` writes, and where.
#[derive(Debug)]
pub(crate) struct CollectOptions {
    /// The directory of the tables; that of the scan without it.
    pub(crate) output: Option<PathBuf>,
    pub(crate) tables: TableOptions,
}

/// The form of the tables.
#[derive(Debug, Args)]
pub(crate) struct TableOptions {
    /// The variable across the columns of surface.csv [default: theta, if the scan has it and
    /// others].
    #[arg(long)]
    pub(crate) columns: Option<String>,
    /// Write points.csv, with interaction energies, status and what else is known of each point,
    /// in place of surface.csv.
    #[arg(long, conflicts_with = "columns")]
    pub(crate) flat: bool,
}

/// The file `surface.json`: the energies and Hartree–Fock dipole moments of a scan on a grid that
/// has every combination of the values of its variables.
///
/// Lengths are in bohr and angles in degrees.
#[derive(Debug, Serialize, JsonSchema)]
pub(crate) struct Surface {
    /// The unit of all energies.
    energy_unit: String,
    /// The two basis sets, the smaller one first, whose energies were extrapolated to the limit of
    /// a complete basis set; absent if the energies are those of one basis set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "[ExtrapolatedBasis; 2]")]
    extrapolated_from: Option<[ExtrapolatedBasis; 2]>,
    /// The variables with their values, in the order of the dimensions of `energy`.
    axes: Vec<Axis>,
    /// The total energies as nested arrays with one level per axis: with the axes `R` and `theta`,
    /// `energy[i][j]` belongs to the value `i` of `R` and the value `j` of `theta`. It is null
    /// where there is no energy.
    #[schemars(with = "Vec<Value>")]
    energy: Value,
    /// The correlation energies, which `energy` includes, as an array like `energy`; absent if no
    /// point has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<Value>")]
    correlation_energy: Option<Value>,
    /// The part of the correction (T) of CCSD(T) in `correlation_energy`, as an array like
    /// `energy`; absent if no point has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<Value>")]
    triples_energy: Option<Value>,
    /// The interaction energies of the fragments, as an array like `energy`; absent if no point has
    /// one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<Value>")]
    interaction_energy: Option<Value>,
    /// The part of the correlation energies in `interaction_energy`, as an array like `energy`;
    /// absent if no point has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<Value>")]
    interaction_correlation_energy: Option<Value>,
    /// The part of the correction (T) of CCSD(T) in `interaction_correlation_energy`, as an array
    /// like `energy`; absent if no point has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<Value>")]
    interaction_triples_energy: Option<Value>,
    /// The T₁ diagnostics of CCSD, as an array like `energy`; absent if no point has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<Value>")]
    t1_diagnostic: Option<Value>,
    /// The dipole moments; absent if no point has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "DipoleSurface")]
    dipole: Option<DipoleSurface>,
    /// The points without an energy.
    missing: Vec<MissingPoint>,
}

/// The components of the dipole moment on the grid of a [`Surface`], each an array like `energy`.
///
/// They are along the axes of the atom positions of the scan, and about their origin. The moment
/// points from the negative to the positive charge.
#[derive(Debug, Serialize, JsonSchema)]
struct DipoleSurface {
    /// The unit of the components.
    unit: String,
    /// The component along x.
    #[schemars(with = "Vec<Value>")]
    x: Value,
    /// The component along y.
    #[schemars(with = "Vec<Value>")]
    y: Value,
    /// The component along z.
    #[schemars(with = "Vec<Value>")]
    z: Value,
}

/// One variable of a [`Surface`].
#[derive(Debug, Serialize, JsonSchema)]
struct Axis {
    /// The name of the variable.
    name: String,
    /// The unit of the values, `bohr` or `deg`; absent for plain numbers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    unit: Option<&'static str>,
    /// The values, ascending.
    values: Vec<f64>,
    /// The weight of each value in its quadrature rule, null for values that aren't nodes; absent
    /// if none is. The weights of `gauss_legendre_cos` integrate over the cosine of the angle,
    /// those of `gauss_legendre` over the variable in bohr or radians.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<Option<f64>>")]
    weights: Option<Vec<Option<f64>>>,
}

/// A point of a scan without an energy.
#[derive(Debug, Serialize, JsonSchema)]
struct MissingPoint {
    /// The number of the point, from 1.
    point: usize,
    /// The values of the variables, in the units of the axes.
    variables: BTreeMap<String, f64>,
    /// Why there is no energy.
    status: PointStatus,
}

/// What is known about a point of a scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PointStatus {
    /// There is an energy.
    Converged,
    /// The iterations ended before they met the convergence thresholds.
    NotConverged,
    /// The calculation could not be carried out.
    Failed,
    /// The point has not been computed yet.
    Missing,
}

/// The result of a point, as far as the tables need it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PointResult {
    pub(crate) status: PointStatus,
    /// The total energy, with the correlation energy if there is one.
    pub(crate) energy: Option<f64>,
    pub(crate) correlation_energy: Option<f64>,
    /// The part of the correction (T) in `correlation_energy`.
    pub(crate) triples_energy: Option<f64>,
    pub(crate) interaction_energy: Option<f64>,
    pub(crate) interaction_correlation_energy: Option<f64>,
    /// The part of the correction (T) in `interaction_correlation_energy`.
    pub(crate) interaction_triples_energy: Option<f64>,
    pub(crate) t1_diagnostic: Option<f64>,
    pub(crate) dipole: Option<[f64; 3]>,
    pub(crate) n_iterations: Option<usize>,
}

/// Writes the tables of the scan in the directory `path`, replacing earlier ones.
///
/// If the grid has every combination of the values of its variables, `surface.json` has the
/// energies, interaction energies and dipole moments as arrays. The table for other programs is
/// `surface.csv`, the interaction energies, or the total ones of a scan without them, with one
/// variable across the columns, or `points.csv`, with
/// one point per row and everything else as well. The first is written if a variable for the
/// columns is chosen or the grid has several with `theta` among them, unless a flat table is asked
/// for or the grid lacks combinations.
///
/// # Errors
///
/// Returns an error if `path` is not the directory of a scan, if its files can't be read or the
/// tables can't be written, or if the chosen columns are impossible.
pub(crate) fn collect(path: &Path, options: &CollectOptions) -> anyhow::Result<()> {
    let (directory, grid) = ScanDirectory::open_existing(path)?;
    let results = (0..grid.points().len())
        .map(|index| read_result(&directory, index))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let output = options.output.as_deref().unwrap_or(path);
    write_tables(&grid, &results, None, output, &options.tables)
}

/// Writes the tables of `results`, one for each point of `grid`, to the directory `output`, as
/// described for [`collect`]. If the energies are extrapolated, `extrapolated_from` has the basis
/// sets.
///
/// # Errors
///
/// Returns an error if the tables can't be written or the chosen columns are impossible.
pub(crate) fn write_tables(
    grid: &Grid,
    results: &[PointResult],
    extrapolated_from: Option<&[ExtrapolatedBasis; 2]>,
    output: &Path,
    options: &TableOptions,
) -> anyhow::Result<()> {
    report_missing(results);
    fs::create_dir_all(output).with_context(|| format!("cannot create the directory `{}`", output.display()))?;
    let write_text = |name: &str, text: &str| {
        let path = output.join(name);
        write_whole(&path, |writer| Ok(writer.write_all(text.as_bytes())?))?;
        info!("table written to `{}`", path.display());
        anyhow::Ok(())
    };

    let columns = columns(grid, options)?;
    let surface = surface(grid, results, columns).map(|surface| Surface {
        extrapolated_from: extrapolated_from.cloned(),
        ..surface
    });
    match &surface {
        Some(surface) => {
            let path = output.join("surface.json");
            write_whole(&path, |writer| write_json(writer, surface))?;
            info!("array written to `{}`", path.display());
        }
        None if options.columns.is_some() => {
            bail!("the grid doesn't have every combination of its values, so it can't be written with `--columns`")
        }
        None => info!("the grid doesn't have every combination of its values, so there is only a flat table"),
    }
    match (&surface, columns) {
        (Some(surface), Some(_)) => write_text("surface.csv", &surface.csv()),
        _ => write_text("points.csv", &flat_csv(grid, results)),
    }
}

/// Returns the position of the variable that runs across the columns of `surface.csv`, or `None` if
/// that table isn't wanted.
fn columns(grid: &Grid, options: &TableOptions) -> anyhow::Result<Option<usize>> {
    let position = |name: &str| grid.variables().iter().position(|variable| variable.name == name);
    let has_several = grid.variables().len() > 1;
    match &options.columns {
        _ if options.flat => Ok(None),
        None => Ok(position(DEFAULT_COLUMNS).filter(|_| has_several)),
        Some(name) => {
            let names: Vec<&str> = grid.variables().iter().map(|variable| variable.name.as_str()).collect();
            let position =
                position(name).with_context(|| format!("the scan has no variable `{name}`, only {}", names.join(", ")))?;
            ensure!(
                has_several,
                "`{name}` is the only variable, so no rows are left beside its columns"
            );
            Ok(Some(position))
        }
    }
}

fn read_result(directory: &ScanDirectory, index: usize) -> anyhow::Result<PointResult> {
    let Some(output) = directory.read_output(index)? else {
        return Ok(PointResult::without_values(PointStatus::Missing));
    };
    let status = PointStatus::of(Some(&output));
    let interaction = output.interaction.and_then(|interaction| interaction.energy);
    Ok(PointResult {
        status,
        energy: output.energy.as_ref().map(|energy| energy.total),
        correlation_energy: output.energy.and_then(|energy| energy.correlation),
        triples_energy: output.correlation.as_ref().and_then(|correlation| correlation.triples),
        interaction_energy: interaction.as_ref().map(|energy| energy.total),
        interaction_correlation_energy: interaction.as_ref().and_then(|energy| energy.correlation),
        interaction_triples_energy: interaction.and_then(|energy| energy.triples),
        t1_diagnostic: output.correlation.and_then(|correlation| correlation.t1_diagnostic),
        dipole: output.dipole,
        n_iterations: output.convergence.map(|convergence| convergence.n_iterations),
    })
}

fn report_missing(results: &[PointResult]) {
    let missing: Vec<_> = results
        .iter()
        .enumerate()
        .filter(|(_, result)| result.energy.is_none())
        .collect();
    for (index, result) in missing.iter().take(N_LISTED) {
        warn!("point {} has no energy: {}", index + 1, result.status.name());
    }
    if missing.len() > N_LISTED {
        warn!("{} more points have no energy", missing.len() - N_LISTED);
    }
}

impl PointResult {
    /// Returns a result with only the status.
    pub(crate) fn without_values(status: PointStatus) -> Self {
        Self {
            status,
            energy: None,
            correlation_energy: None,
            triples_energy: None,
            interaction_energy: None,
            interaction_correlation_energy: None,
            interaction_triples_energy: None,
            t1_diagnostic: None,
            dipole: None,
            n_iterations: None,
        }
    }
}

impl PointStatus {
    /// Returns the status of a point with this output, if it has one.
    pub(crate) fn of(output: Option<&CalculationOutput>) -> Self {
        match output.map(|output| output.status) {
            None => Self::Missing,
            Some(Status::Converged) => Self::Converged,
            Some(Status::NotConverged) => Self::NotConverged,
            Some(Status::Failed) => Self::Failed,
        }
    }

    /// Returns the name in the tables.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::NotConverged => "not_converged",
            Self::Failed => "failed",
            Self::Missing => "missing",
        }
    }
}

/// Returns the results as arrays whose last axis is the variable `columns`, or `None` if the grid
/// lacks combinations of its values. The other axes keep the order of the grid.
fn surface(grid: &Grid, results: &[PointResult], columns: Option<usize>) -> Option<Surface> {
    let product = grid.to_product()?;
    let mut order: Vec<usize> = (0..grid.variables().len()).collect();
    order.sort_by_key(|&variable| Some(variable) == columns);

    let lengths: Vec<usize> = order.iter().map(|&variable| product.axes[variable].len()).collect();
    let array = |quantity: &dyn Fn(&PointResult) -> Option<f64>| {
        let mut values = vec![None; results.len()];
        for (position, result) in product.positions.iter().zip(results) {
            let place = order
                .iter()
                .zip(&lengths)
                .fold(0, |place, (&variable, length)| place * length + position[variable]);
            values[place] = quantity(result);
        }
        nested(&values, &lengths)
    };
    let optional = |quantity: Property| has_any(results, quantity).then(|| array(&quantity));
    let component = |k: usize| array(&|result| result.dipole.map(|dipole| dipole[k]));

    let axes = order.iter().map(|&variable| {
        let quantity = grid.variables()[variable].quantity;
        let values = &product.axes[variable];
        Axis {
            name: grid.variables()[variable].name.clone(),
            unit: unit(quantity),
            values: values.iter().map(|x| in_table_unit(x.value, quantity)).collect(),
            weights: values
                .iter()
                .any(|x| x.weight.is_some())
                .then(|| values.iter().map(|x| x.weight).collect()),
        }
    });
    let missing = results.iter().enumerate().filter(|(_, result)| result.energy.is_none());
    Some(Surface {
        energy_unit: ENERGY_UNIT.to_owned(),
        extrapolated_from: None,
        axes: axes.collect(),
        energy: array(&|result| result.energy),
        correlation_energy: optional(|result| result.correlation_energy),
        triples_energy: optional(|result| result.triples_energy),
        interaction_energy: optional(|result| result.interaction_energy),
        interaction_correlation_energy: optional(|result| result.interaction_correlation_energy),
        interaction_triples_energy: optional(|result| result.interaction_triples_energy),
        t1_diagnostic: optional(|result| result.t1_diagnostic),
        dipole: has_dipoles(results).then(|| DipoleSurface {
            unit: DIPOLE_UNIT.to_owned(),
            x: component(0),
            y: component(1),
            z: component(2),
        }),
        missing: missing
            .map(|(index, result)| MissingPoint {
                point: index + 1,
                variables: grid
                    .variables()
                    .iter()
                    .zip(&grid.points()[index])
                    .map(|(variable, x)| (variable.name.clone(), in_table_unit(x.value, variable.quantity)))
                    .collect(),
                status: result.status,
            })
            .collect(),
    })
}

const ENERGY_UNIT: &str = "Hartree";
const DIPOLE_UNIT: &str = "e bohr";

/// A number that only some calculations have.
type Property = fn(&PointResult) -> Option<f64>;

fn has_any(results: &[PointResult], property: Property) -> bool {
    results.iter().any(|result| property(result).is_some())
}

fn has_dipoles(results: &[PointResult]) -> bool {
    results.iter().any(|result| result.dipole.is_some())
}

/// Returns `values`, whose last index varies fastest, as arrays nested by `lengths`.
fn nested(values: &[Option<f64>], lengths: &[usize]) -> Value {
    match lengths {
        [] | [_] => values.iter().copied().collect(),
        [_, inner @ ..] => values
            .chunks(inner.iter().product())
            .map(|values| nested(values, inner))
            .collect(),
    }
}

impl Surface {
    /// Returns the table of the interaction energies, or of the total energies if there are none,
    /// with the last axis across the columns. The other axes have a column each at the left. The
    /// first line has their names and the values of the last axis. Cells without an energy are
    /// empty.
    fn csv(&self) -> String {
        let Some((columns, rows)) = self.axes.split_last() else {
            return String::new();
        };
        let mut header: Vec<String> = rows.iter().map(|axis| with_unit(&axis.name, axis.unit)).collect();
        header.extend(columns.values.iter().map(f64::to_string));
        let mut text = header.join(",") + "\n";

        // The arrays of the last axis in order, by going down one level per axis.
        let mut lines = vec![(Vec::new(), self.interaction_energy.as_ref().unwrap_or(&self.energy))];
        for axis in rows {
            lines = lines
                .into_iter()
                .flat_map(|(cells, energies)| {
                    let inner = energies.as_array().into_iter().flatten();
                    axis.values
                        .iter()
                        .zip(inner)
                        .map(move |(value, energies)| ([cells.as_slice(), &[value.to_string()]].concat(), energies))
                })
                .collect();
        }
        for (mut cells, energies) in lines {
            let energies = energies.as_array().into_iter().flatten();
            cells.extend(energies.map(|energy| energy.as_f64().map_or(String::new(), |energy| energy.to_string())));
            text += &(cells.join(",") + "\n");
        }
        text
    }
}

/// Returns the table with one row per point: number, status, variables, weights, energy, iterations
/// and, if any point has them, the correlation energy, the part of the correction (T) in it, the
/// interaction energy with its parts of both, the T₁ diagnostic and the dipole
/// moment.
fn flat_csv(grid: &Grid, results: &[PointResult]) -> String {
    let variables = grid.variables();
    let weighted: Vec<usize> = (0..variables.len())
        .filter(|&variable| grid.points().iter().any(|point| point[variable].weight.is_some()))
        .collect();

    let mut text = "point,status".to_owned();
    for variable in variables {
        let _ = write!(text, ",{}", with_unit(&variable.name, unit(variable.quantity)));
    }
    for &variable in &weighted {
        let _ = write!(text, ",weight {}", variables[variable].name);
    }
    let _ = write!(text, ",{},iterations", with_unit("energy", Some(ENERGY_UNIT)));
    let mut properties: Vec<(&str, Option<&str>, Property)> = vec![
        ("correlation energy", Some(ENERGY_UNIT), |result| result.correlation_energy),
        ("triples energy", Some(ENERGY_UNIT), |result| result.triples_energy),
        ("interaction energy", Some(ENERGY_UNIT), |result| result.interaction_energy),
        ("interaction correlation energy", Some(ENERGY_UNIT), |result| {
            result.interaction_correlation_energy
        }),
        ("interaction triples energy", Some(ENERGY_UNIT), |result| {
            result.interaction_triples_energy
        }),
        ("T1 diagnostic", None, |result| result.t1_diagnostic),
    ];
    properties.retain(|&(_, _, property)| has_any(results, property));
    for &(name, unit, _) in &properties {
        let _ = write!(text, ",{}", with_unit(name, unit));
    }
    let has_dipoles = has_dipoles(results);
    if has_dipoles {
        for component in ["x", "y", "z"] {
            let _ = write!(text, ",{}", with_unit(&format!("dipole {component}"), Some(DIPOLE_UNIT)));
        }
    }
    text.push('\n');

    let cell = |value: Option<f64>| value.map_or(String::new(), |value| value.to_string());
    for (index, (point, result)) in grid.points().iter().zip(results).enumerate() {
        let _ = write!(text, "{},{}", index + 1, result.status.name());
        for (GridValue { value, .. }, variable) in point.iter().zip(variables) {
            let _ = write!(text, ",{}", in_table_unit(*value, variable.quantity));
        }
        for &variable in &weighted {
            let _ = write!(text, ",{}", cell(point[variable].weight));
        }
        let n_iterations = result.n_iterations.map_or(String::new(), |n| n.to_string());
        let _ = write!(text, ",{},{n_iterations}", cell(result.energy));
        for (_, _, property) in &properties {
            let _ = write!(text, ",{}", cell(property(result)));
        }
        if has_dipoles {
            for k in 0..3 {
                let _ = write!(text, ",{}", cell(result.dipole.map(|dipole| dipole[k])));
            }
        }
        text.push('\n');
    }
    text
}

fn with_unit(name: &str, unit: Option<&str>) -> String {
    match unit {
        Some(unit) => format!("{name} [{unit}]"),
        None => name.to_owned(),
    }
}

/// Returns the unit that the tables have `quantity` in.
fn unit(quantity: Quantity) -> Option<&'static str> {
    match quantity {
        Quantity::Length => Some("bohr"),
        Quantity::Angle => Some("deg"),
        Quantity::Number => None,
    }
}

/// Returns a value of a grid in the unit of the tables.
fn in_table_unit(value: f64, quantity: Quantity) -> f64 {
    match quantity {
        Quantity::Length | Quantity::Number => value,
        Quantity::Angle => degrees(value),
    }
}

/// Returns the number of degrees with the fewest digits that is `radians` up to rounding, so that
/// an angle given as 45 degrees is written as 45.
fn degrees(radians: f64) -> f64 {
    let exact = radians.to_degrees();
    (0..17)
        .filter_map(|n_digits| format!("{exact:.n_digits$e}").parse::<f64>().ok())
        .find(|degrees| (degrees.to_radians() - radians).abs() <= 2.0 * f64::EPSILON * radians.abs())
        .unwrap_or(exact)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn grid(value: Value) -> Grid {
        serde_json::from_value::<qc_scan::input::GridInput>(value)
            .unwrap()
            .to_grid()
            .unwrap()
    }

    /// Results with the energies −1, −2, … in the order of the points, but none at `missing`, and
    /// without anything else.
    fn results(grid: &Grid, missing: usize) -> Vec<PointResult> {
        (0..grid.points().len())
            .map(|index| PointResult {
                status: if index == missing {
                    PointStatus::Failed
                } else {
                    PointStatus::Converged
                },
                energy: (index != missing).then_some(-(index as f64) - 1.0),
                correlation_energy: None,
                triples_energy: None,
                interaction_energy: None,
                interaction_correlation_energy: None,
                interaction_triples_energy: None,
                t1_diagnostic: None,
                dipole: None,
                n_iterations: Some(7),
            })
            .collect()
    }

    /// `theta` varies slowest, `x` is a plain number and `R` varies fastest, given in descending
    /// order.
    fn three_variables() -> Grid {
        grid(json!({ "type": "cartesian", "components": [
            { "type": "points", "name": "theta", "values": [0, 45, 90], "unit": "deg" },
            { "type": "points", "name": "x", "values": [0.5] },
            { "type": "points", "name": "R", "values": [4, 3], "unit": "bohr" },
        ] }))
    }

    #[test]
    fn test_surface() {
        // Energies: θ = 0: −1, −2; 45: −3, none; 90: −5, −6, each for R = 4, 3.
        let grid = three_variables();
        let surface = surface(&grid, &results(&grid, 3), Some(0)).unwrap();
        assert_eq!(
            serde_json::to_value(&surface).unwrap(),
            json!({
                "energy_unit": "Hartree",
                "axes": [
                    { "name": "x", "values": [0.5] },
                    { "name": "R", "unit": "bohr", "values": [3.0, 4.0] },
                    { "name": "theta", "unit": "deg", "values": [0.0, 45.0, 90.0] },
                ],
                "energy": [[[-2.0, null, -6.0], [-1.0, -3.0, -5.0]]],
                "missing": [{
                    "point": 4,
                    "variables": { "theta": 45.0, "x": 0.5, "R": 3.0 },
                    "status": "failed",
                }],
            })
        );
        assert_eq!(surface.csv(), "x,R [bohr],0,45,90\n0.5,3,-2,,-6\n0.5,4,-1,-3,-5\n");
    }

    #[test]
    fn test_dipoles() {
        // The dipole moment (n, 10 n, 100 n) at point n; point 4 has no result.
        let grid = three_variables();
        let mut results = results(&grid, 3);
        for (index, result) in results.iter_mut().enumerate() {
            let n = index as f64 + 1.0;
            result.dipole = result.energy.map(|_| [n, 10.0 * n, 100.0 * n]);
        }
        let surface = serde_json::to_value(surface(&grid, &results, Some(0)).unwrap()).unwrap();
        assert_eq!(
            surface["dipole"],
            json!({
                "unit": "e bohr",
                "x": [[[2.0, null, 6.0], [1.0, 3.0, 5.0]]],
                "y": [[[20.0, null, 60.0], [10.0, 30.0, 50.0]]],
                "z": [[[200.0, null, 600.0], [100.0, 300.0, 500.0]]],
            })
        );

        let flat = flat_csv(&grid, &results);
        let lines: Vec<&str> = flat.lines().collect();
        assert_eq!(
            lines[0],
            "point,status,theta [deg],x,R [bohr],energy [Hartree],iterations,\
             dipole x [e bohr],dipole y [e bohr],dipole z [e bohr]"
        );
        assert_eq!(lines[3], "3,converged,45,0.5,4,-3,7,3,30,300");
        assert_eq!(lines[4], "4,failed,45,0.5,3,,7,,,");
    }

    #[test]
    fn test_correlation_energies() {
        // An eighth of the energy; point 4 has no result.
        let grid = three_variables();
        let mut results = results(&grid, 3);
        for result in &mut results {
            result.correlation_energy = result.energy.map(|energy| energy / 8.0);
        }
        let surface = serde_json::to_value(surface(&grid, &results, Some(0)).unwrap()).unwrap();
        assert_eq!(
            surface["correlation_energy"],
            json!([[[-0.25, null, -0.75], [-0.125, -0.375, -0.625]]])
        );

        let flat = flat_csv(&grid, &results);
        let lines: Vec<&str> = flat.lines().collect();
        assert_eq!(
            lines[0],
            "point,status,theta [deg],x,R [bohr],energy [Hartree],iterations,correlation energy [Hartree]"
        );
        assert_eq!(lines[3], "3,converged,45,0.5,4,-3,7,-0.375");
        assert_eq!(lines[4], "4,failed,45,0.5,3,,7,");
    }

    #[test]
    fn test_interaction_energies() {
        // An eighth, 1/64 and 1/512 of the energy; point 4 has no result.
        let grid = three_variables();
        let mut results = results(&grid, 3);
        for result in &mut results {
            result.interaction_energy = result.energy.map(|energy| energy / 8.0);
            result.interaction_correlation_energy = result.energy.map(|energy| energy / 64.0);
            result.interaction_triples_energy = result.energy.map(|energy| energy / 512.0);
        }
        let surface = surface(&grid, &results, Some(0)).unwrap();
        assert_eq!(
            surface.csv(),
            "x,R [bohr],0,45,90\n0.5,3,-0.25,,-0.75\n0.5,4,-0.125,-0.375,-0.625\n"
        );
        let surface = serde_json::to_value(surface).unwrap();
        assert_eq!(
            surface["interaction_energy"],
            json!([[[-0.25, null, -0.75], [-0.125, -0.375, -0.625]]])
        );
        assert_eq!(
            surface["interaction_correlation_energy"],
            json!([[[-0.03125, null, -0.09375], [-0.015625, -0.046875, -0.078125]]])
        );
        assert_eq!(
            surface["interaction_triples_energy"],
            json!([[[-0.00390625, null, -0.01171875], [-0.001953125, -0.005859375, -0.009765625]]])
        );

        let flat = flat_csv(&grid, &results);
        let lines: Vec<&str> = flat.lines().collect();
        assert_eq!(
            lines[0],
            "point,status,theta [deg],x,R [bohr],energy [Hartree],iterations,interaction energy [Hartree],\
             interaction correlation energy [Hartree],interaction triples energy [Hartree]"
        );
        assert_eq!(lines[3], "3,converged,45,0.5,4,-3,7,-0.375,-0.046875,-0.005859375");
        assert_eq!(lines[4], "4,failed,45,0.5,3,,7,,,");
    }

    #[test]
    fn test_t1_diagnostics_and_triples() {
        // T₁ is 1/64 of the point's number, (T) −1/32 of it; point 4 has no result.
        let grid = three_variables();
        let mut results = results(&grid, 3);
        for result in &mut results {
            result.t1_diagnostic = result.energy.map(|energy| -energy / 64.0);
            result.triples_energy = result.energy.map(|energy| energy / 32.0);
        }
        let surface = serde_json::to_value(surface(&grid, &results, Some(0)).unwrap()).unwrap();
        assert_eq!(
            surface["t1_diagnostic"],
            json!([[[0.03125, null, 0.09375], [0.015625, 0.046875, 0.078125]]])
        );
        assert_eq!(
            surface["triples_energy"],
            json!([[[-0.0625, null, -0.1875], [-0.03125, -0.09375, -0.15625]]])
        );

        let flat = flat_csv(&grid, &results);
        let lines: Vec<&str> = flat.lines().collect();
        assert_eq!(
            lines[0],
            "point,status,theta [deg],x,R [bohr],energy [Hartree],iterations,triples energy [Hartree],T1 diagnostic"
        );
        assert_eq!(lines[3], "3,converged,45,0.5,4,-3,7,-0.09375,0.046875");
        assert_eq!(lines[4], "4,failed,45,0.5,3,,7,,");
    }

    #[test]
    fn test_other_columns() {
        let grid = three_variables();
        let surface = surface(&grid, &results(&grid, 99), Some(2)).unwrap();
        assert_eq!(surface.csv(), "theta [deg],x,3,4\n0,0.5,-2,-1\n45,0.5,-4,-3\n90,0.5,-6,-5\n");
    }

    #[test]
    fn test_weights_integrate_over_cosine() {
        let grid =
            grid(json!({ "type": "gauss_legendre_cos", "name": "theta", "start": 0, "end": 180, "n": 3, "unit": "deg" }));
        let axis = &surface(&grid, &results(&grid, 99), None).unwrap().axes[0];
        let weights = axis.weights.as_ref().unwrap().iter().map(|weight| weight.unwrap());
        // ∫ cos²θ d(cos θ) = 2/3.
        let integral: f64 = axis
            .values
            .iter()
            .zip(weights)
            .map(|(theta, weight)| weight * theta.to_radians().cos().powi(2))
            .sum();
        assert!((integral - 2.0 / 3.0).abs() < 1e-14, "{integral}");
    }

    #[test]
    fn test_flat_table() {
        // Other angles at R = 4 than at R = 3.
        let line = |r: f64, theta: Value| {
            json!({ "type": "cartesian", "components": [
                { "type": "points", "name": "R", "values": [r], "unit": "bohr" },
                theta,
            ] })
        };
        let grid = grid(json!({ "type": "sum", "components": [
            line(3.0, json!({ "type": "gauss_legendre", "name": "theta", "start": 0, "end": 180, "n": 1, "unit": "deg" })),
            line(4.0, json!({ "type": "points", "name": "theta", "values": [0, 60], "unit": "deg" })),
        ] }));
        assert!(surface(&grid, &results(&grid, 1), Some(1)).is_none());
        let pi = std::f64::consts::PI;
        assert_eq!(
            flat_csv(&grid, &results(&grid, 1)),
            format!(
                "point,status,R [bohr],theta [deg],weight theta,energy [Hartree],iterations\n\
                 1,converged,3,90,{pi},-1,7\n2,failed,4,0,,,7\n3,converged,4,60,,-3,7\n"
            )
        );
    }

    #[test]
    fn test_degrees_are_short_and_exact() {
        for tenths in 0..=3600 {
            let degrees_given = f64::from(tenths) / 10.0;
            assert_eq!(degrees(degrees_given.to_radians()), degrees_given);
        }
        // The first node of a Gauss–Legendre rule keeps all its digits.
        let theta = 0.6f64.sqrt().acos();
        assert!((degrees(theta).to_radians() - theta).abs() < 1e-15);
    }
}
