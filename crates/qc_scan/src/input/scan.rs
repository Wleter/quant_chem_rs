//! Scans in input files.

use std::f64::consts::PI;
use std::path::{
    Path,
    PathBuf,
};

use qc_molecule::input::{
    length_unit_names,
    length_unit_to_bohr,
};
use qc_molecule::xyz::{
    XyzError,
    read_xyz_frames,
};
use qc_molecule::{
    Atom,
    Element,
};
use qc_utils::file_hash::{
    FileHashError,
    SHA256_PATTERN,
    check_file_sha256,
    file_sha256,
};
use qc_utils::input::sections_by_tag;
use schemars::{
    JsonSchema,
    Schema,
};
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;
use unit_systems::UnitError;

use super::{
    GridInput,
    GridInputError,
};
use crate::formula::{
    Formula,
    FormulaError,
    PI_NAME,
};
use crate::scan::{
    Coordinates,
    FormulaAtom,
};
use crate::{
    Grid,
    GridValue,
    Quantity,
    Scan,
    Variable,
};

/// Which geometries are computed, see the [module documentation](crate::input).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(extend("unevaluatedProperties" = false))]
pub struct ScanInput {
    /// How the atoms are placed, and the grid of the variables this depends on.
    #[serde(flatten)]
    pub coordinates: CoordinatesInput,
}

/// The `coordinates` entry of a scan, with the atoms beside it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "coordinates", rename_all = "snake_case")]
#[schemars(transform = sections_by_tag)]
pub enum CoordinatesInput {
    /// Two atoms at the distance `R` (a length), the variable of the grid.
    ///
    /// The atoms are on the z axis at −R/2 and R/2.
    Diatomic {
        /// The atoms at −R/2 and R/2.
        atoms: [Element; 2],
        /// The values of `R`.
        grid: GridInput,
    },
    /// An atom and a diatom in Jacobi coordinates, the variables `r`, `R` (lengths) and `theta` (an
    /// angle from 0 to 180 degrees) of the grid.
    ///
    /// `r` is the distance between the atoms of the diatom, and `R` the distance from the centre of
    /// mass of the diatom to the atom. `theta` is the angle between the vector from the centre of
    /// mass to the atom and the vector from the first to the second atom of the diatom: at 0 the
    /// three are collinear with the second atom of the diatom between its first one and the atom
    /// (for an `R` outside the diatom), at 180 degrees with the first one in between.
    ///
    /// The centre of mass is at the origin, the atom on the positive z axis and the diatom in the
    /// xz plane. This plane is the symmetry plane at every point, so that orbitals are a' or a'' at
    /// collinear points too.
    Jacobi {
        /// The atom at the distance `R` from the centre of mass of the diatom.
        atom: Element,
        /// The first and the second atom of the diatom.
        diatom: [Element; 2],
        /// The masses of the atoms of `diatom` in unified atomic mass units, which determine its
        /// centre of mass. Without them, those of the most abundant isotopes.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(with = "[f64; 2]", extend("items" = { "type": "number", "exclusiveMinimum": 0 }))]
        diatom_masses: Option<[f64; 2]>,
        /// The values of `r`, `R` and `theta`.
        grid: GridInput,
    },
    /// Positions as formulas of the variables of the grid, which can have any names but `pi`.
    ///
    /// A formula has numbers, variables, `pi`, the operators `+ - * / ^`, parentheses and the
    /// functions `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, for example
    /// `"-r * sin(theta / 2)"`. In formulas, lengths are in `unit` and angles in radians, whatever
    /// units the grid gives them in.
    Formula {
        /// The length unit of the positions, and of the lengths in their formulas.
        #[schemars(extend("enum" = length_unit_names()))]
        unit: String,
        /// The atoms.
        #[schemars(length(min = 1))]
        atoms: Vec<FormulaAtomInput>,
        /// The values of the variables in the formulas. Every variable must be used.
        grid: GridInput,
    },
    /// A list of geometries in a file, without a grid. All have the same atoms in the same order.
    /// The scan has the variable `geometry`, the number of the geometry in the file from 1.
    Geometries {
        /// Path of an `.xyz` file (Angstrom) with one geometry after the other, relative to the
        /// input file.
        xyz_file: PathBuf,
        /// SHA-256 of `xyz_file` (64 hexadecimal digits). When given, the file must have this hash,
        /// so that a recorded input can't silently run with a changed file.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[schemars(with = "String", extend("pattern" = SHA256_PATTERN))]
        xyz_file_sha256: Option<String>,
    },
}

/// One atom of [`CoordinatesInput::Formula`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FormulaAtomInput {
    /// Element symbol.
    pub element: Element,
    /// Cartesian position `[x, y, z]`, each a number or a formula.
    pub position: [PositionInput; 3],
    /// A ghost atom has the basis functions of its element but no nuclear charge or electrons.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ghost: bool,
}

/// One coordinate of a [`FormulaAtomInput`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
#[schemars(description = "A number, or a formula as text.", transform = number_or_text)]
pub enum PositionInput {
    /// A fixed coordinate.
    Number(f64),
    /// A formula of the variables of the grid.
    Formula(String),
}

/// Replaces the `anyOf` of a number and a string by a list of types, whose violations are reported
/// with their paths.
fn number_or_text(schema: &mut Schema) {
    schema.remove("anyOf");
    schema.insert("type".to_owned(), serde_json::json!(["number", "string"]));
}

/// Error returned by [`ScanInput::to_scan`].
#[derive(Debug, Error)]
pub enum ScanInputError {
    /// The grid is invalid.
    #[error("`grid`: {0}")]
    Grid(#[from] GridInputError),
    /// The variables of the grid are not those of the coordinates.
    #[error("the coordinates need the variables {expected:?}, but the grid has {found:?}")]
    Variables {
        /// The variables of the coordinates.
        expected: Vec<&'static str>,
        /// The variables of the grid.
        found: Vec<String>,
    },
    /// A variable is not the quantity the coordinates need, for example because its `unit` is
    /// missing.
    #[error("the variable `{name}` needs a `unit` of {}", match .expected {
        Quantity::Length => "length, e.g. \"bohr\"",
        Quantity::Angle => "angle, e.g. \"deg\"",
        Quantity::Number => "none: it is a plain number",
    })]
    WrongQuantity {
        /// The name of the variable.
        name: &'static str,
        /// The quantity it must be.
        expected: Quantity,
    },
    /// A distance is not positive.
    #[error("the distance `{name}` must be positive, but is {value} bohr at a point of the grid")]
    NotPositive {
        /// The name of the variable.
        name: &'static str,
        /// The value in bohr.
        value: f64,
    },
    /// An angle is not from 0 to 180 degrees.
    #[error("the angle `{name}` must be from 0 to 180 degrees, but is {} degrees at a point of the grid", .value.to_degrees())]
    AngleOutOfRange {
        /// The name of the variable.
        name: &'static str,
        /// The value in radians.
        value: f64,
    },
    /// An element has no most abundant isotope, and no masses are given.
    #[error("{0} has no most abundant isotope, so `diatom_masses` must be given")]
    UnknownMass(Element),
    /// The masses are not positive and finite.
    #[error("`diatom_masses` must be positive, but are {0:?}")]
    InvalidMasses([f64; 2]),
    /// The length unit of the formulas is unknown.
    #[error("invalid `unit`: {0}")]
    Unit(#[from] UnitError),
    /// A position is not a valid formula.
    #[error("at `atoms.{atom}.position.{axis}`: {error}")]
    Formula {
        /// The index of the atom, from 0.
        atom: usize,
        /// The index of the coordinate, from 0.
        axis: usize,
        /// What is wrong with the formula.
        error: FormulaError,
    },
    /// The value of a formula is undefined or infinite.
    #[error("at `atoms.{atom}.position.{axis}`: the formula has no finite value at point {point} of the grid")]
    NotFinite {
        /// The index of the atom, from 0.
        atom: usize,
        /// The index of the coordinate, from 0.
        axis: usize,
        /// The number of the point, from 1.
        point: usize,
    },
    /// A variable has the name of the constant π.
    #[error("a variable can't have the name `{PI_NAME}`, which is the constant in formulas")]
    ReservedName,
    /// A variable is in none of the formulas.
    #[error("the variable `{0}` is not used in any position")]
    UnusedVariable(String),
    /// The file can't be read, or doesn't have the hash `xyz_file_sha256`.
    #[error(transparent)]
    FileHash(#[from] FileHashError),
    /// The file couldn't be read or parsed.
    #[error(transparent)]
    Xyz(#[from] XyzError),
    /// A geometry in the file has other atoms than the first one.
    #[error("geometry {0} in `xyz_file` has other atoms, or another order of them, than the first one")]
    DifferentAtoms(usize),
}

impl ScanInput {
    /// Writes the values that are found from the files and elements into the input: the SHA-256 of
    /// `xyz_file`, and the `diatom_masses` of different atoms. Entries that are given stay as they
    /// are. The masses of two equal atoms are left out, as they don't affect the geometry.
    ///
    /// The input then describes the same scan as before, independently of the default masses.
    ///
    /// # Errors
    ///
    /// Returns a [`ScanInputError`] if the file can't be read or an element has no most abundant
    /// isotope.
    pub fn fill_defaults(&mut self, base_dir: &Path) -> Result<(), ScanInputError> {
        match &mut self.coordinates {
            CoordinatesInput::Jacobi {
                diatom,
                diatom_masses: masses @ None,
                ..
            } if diatom[0] != diatom[1] => *masses = Some(default_masses(*diatom)?),
            CoordinatesInput::Geometries {
                xyz_file,
                xyz_file_sha256: hash @ None,
            } => *hash = Some(file_sha256(&base_dir.join(xyz_file))?),
            _ => {}
        }
        Ok(())
    }

    /// Builds the scan and checks its variables at every point.
    ///
    /// A relative `xyz_file` is resolved against `base_dir`, normally the directory of the input
    /// file.
    ///
    /// # Errors
    ///
    /// Returns a [`ScanInputError`] if the grid is invalid or has other variables than the
    /// coordinates, if a distance is not positive or an angle not from 0 to 180 degrees, if the
    /// masses of the diatom are invalid, or needed but not given, if a formula is invalid or has no
    /// finite value at a point, and if the file of geometries can't be read, has another hash or
    /// holds different molecules.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    ///
    /// use qc_scan::input::ScanInput;
    /// use qc_utils::input::deserialize_validated;
    ///
    /// let input: ScanInput = deserialize_validated(serde_json::json!({
    ///     "coordinates": "diatomic",
    ///     "atoms": ["H", "H"],
    ///     "grid": { "type": "linear", "name": "R", "start": 1.0, "end": 2.0, "n": 3, "unit": "bohr" },
    /// }))
    /// .unwrap();
    /// let scan = input.to_scan(Path::new(".")).unwrap();
    ///
    /// assert_eq!(scan.grid().points().len(), 3);
    /// assert_eq!(scan.geometry(2).atoms[1].position, [0.0, 0.0, 1.0]);
    /// ```
    pub fn to_scan(&self, base_dir: &Path) -> Result<Scan, ScanInputError> {
        match &self.coordinates {
            CoordinatesInput::Diatomic { atoms, grid } => {
                let grid = grid.to_grid()?;
                let [distance] = variables(&grid, [("R", Quantity::Length)])?;
                let coordinates = Coordinates::Diatomic { atoms: *atoms, distance };
                Ok(Scan { grid, coordinates })
            }
            CoordinatesInput::Jacobi {
                atom,
                diatom,
                diatom_masses,
                grid,
            } => {
                let grid = grid.to_grid()?;
                let [r, distance, theta] = variables(
                    &grid,
                    [("r", Quantity::Length), ("R", Quantity::Length), ("theta", Quantity::Angle)],
                )?;
                let coordinates = Coordinates::Jacobi {
                    atom: *atom,
                    diatom: *diatom,
                    diatom_masses: match *diatom_masses {
                        Some(masses) => masses_checked(masses)?,
                        None => default_masses(*diatom)?,
                    },
                    r,
                    distance,
                    theta,
                };
                Ok(Scan { grid, coordinates })
            }
            CoordinatesInput::Formula { unit, atoms, grid } => formula_scan(unit, atoms, grid.to_grid()?),
            CoordinatesInput::Geometries {
                xyz_file,
                xyz_file_sha256,
            } => {
                let path = base_dir.join(xyz_file);
                if let Some(hash) = xyz_file_sha256 {
                    check_file_sha256(&path, hash)?;
                }
                geometries_scan(read_xyz_frames(&path)?)
            }
        }
    }
}

/// Builds the scan of positions given by formulas in `unit`.
fn formula_scan(unit: &str, atoms: &[FormulaAtomInput], grid: Grid) -> Result<Scan, ScanInputError> {
    let to_bohr = length_unit_to_bohr(unit)?;
    let names: Vec<&str> = grid.variables().iter().map(|variable| variable.name.as_str()).collect();
    if names.contains(&PI_NAME) {
        return Err(ScanInputError::ReservedName);
    }

    let mut formula_atoms = Vec::with_capacity(atoms.len());
    for (i, atom) in atoms.iter().enumerate() {
        let formula = |axis: usize| match &atom.position[axis] {
            PositionInput::Number(value) => Ok(Formula::constant(*value)),
            PositionInput::Formula(text) => {
                Formula::parse(text, &names).map_err(|error| ScanInputError::Formula { atom: i, axis, error })
            }
        };
        formula_atoms.push(FormulaAtom {
            element: atom.element,
            position: [formula(0)?, formula(1)?, formula(2)?],
            ghost: atom.ghost,
        });
    }

    let is_used = |variable: usize| {
        formula_atoms
            .iter()
            .any(|atom| atom.position.iter().any(|formula| formula.has_variable(variable)))
    };
    if let Some(unused) = (0..names.len()).find(|&variable| !is_used(variable)) {
        return Err(ScanInputError::UnusedVariable(names[unused].to_owned()));
    }

    let factors = grid
        .variables()
        .iter()
        .map(|variable| match variable.quantity {
            Quantity::Length => 1.0 / to_bohr,
            Quantity::Angle | Quantity::Number => 1.0,
        })
        .collect();
    let scan = Scan {
        grid,
        coordinates: Coordinates::Formula {
            atoms: formula_atoms,
            factors,
            to_bohr,
        },
    };
    for index in 0..scan.grid.points().len() {
        for (atom, placed) in scan.geometry(index).atoms.iter().enumerate() {
            if let Some(axis) = placed.position.iter().position(|x| !x.is_finite()) {
                return Err(ScanInputError::NotFinite {
                    atom,
                    axis,
                    point: index + 1,
                });
            }
        }
    }
    Ok(scan)
}

/// Builds the scan of given geometries, whose grid numbers them.
fn geometries_scan(geometries: Vec<Vec<Atom>>) -> Result<Scan, ScanInputError> {
    let elements = |atoms: &[Atom]| atoms.iter().map(|atom| atom.element).collect::<Vec<_>>();
    if let Some(index) = geometries
        .iter()
        .position(|atoms| elements(atoms) != elements(&geometries[0]))
    {
        return Err(ScanInputError::DifferentAtoms(index + 1));
    }
    let number = |index: usize| GridValue {
        value: (index + 1) as f64,
        weight: None,
    };
    Ok(Scan {
        grid: Grid {
            variables: vec![Variable {
                name: "geometry".to_owned(),
                quantity: Quantity::Number,
            }],
            points: (0..geometries.len()).map(|index| vec![number(index)]).collect(),
        },
        coordinates: Coordinates::Geometries(geometries),
    })
}

/// Returns the positions in the points of `grid` of the variables `expected`, which must be all it
/// has. Lengths must be positive and angles from 0 to π at every point.
fn variables<const N: usize>(grid: &Grid, expected: [(&'static str, Quantity); N]) -> Result<[usize; N], ScanInputError> {
    let found = grid.variables();
    let mut positions = [0; N];
    for (position, (name, quantity)) in positions.iter_mut().zip(expected) {
        *position = found
            .iter()
            .position(|variable| variable.name == name)
            .filter(|_| found.len() == N)
            .ok_or_else(|| ScanInputError::Variables {
                expected: expected.map(|(name, _)| name).to_vec(),
                found: found.iter().map(|variable| variable.name.clone()).collect(),
            })?;
        if found[*position].quantity != quantity {
            return Err(ScanInputError::WrongQuantity {
                name,
                expected: quantity,
            });
        }
        for value in grid.points().iter().map(|point| point[*position].value) {
            match quantity {
                Quantity::Length if value <= 0.0 => return Err(ScanInputError::NotPositive { name, value }),
                Quantity::Angle if !(0.0..=PI).contains(&value) => {
                    return Err(ScanInputError::AngleOutOfRange { name, value });
                }
                _ => {}
            }
        }
    }
    Ok(positions)
}

fn masses_checked(masses: [f64; 2]) -> Result<[f64; 2], ScanInputError> {
    if masses.iter().all(|&mass| mass > 0.0 && mass.is_finite()) {
        Ok(masses)
    } else {
        Err(ScanInputError::InvalidMasses(masses))
    }
}

/// Returns the masses of the most abundant isotopes. Equal elements have their centre of mass in
/// the middle whatever they weigh, so they don't need a known mass.
fn default_masses(diatom: [Element; 2]) -> Result<[f64; 2], ScanInputError> {
    let [first, second] = diatom;
    if first == second {
        return Ok([1.0, 1.0]);
    }
    let mass = |element: Element| {
        element
            .most_abundant_isotope_mass()
            .ok_or(ScanInputError::UnknownMass(element))
    };
    Ok([mass(first)?, mass(second)?])
}

#[cfg(test)]
mod tests {
    use qc_symmetry::input::PlaneInput;
    use qc_utils::assert_approx_eq;
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };

    use super::*;

    fn test_data() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("test_data")
    }

    fn parse(json5_text: &str) -> Result<ScanInput, InputError> {
        deserialize_validated(json5::from_str(json5_text).unwrap())
    }

    fn scan(json5_text: &str) -> Result<Scan, ScanInputError> {
        parse(json5_text).unwrap().to_scan(&test_data())
    }

    /// He + diatom at the single point `r`, `R` in bohr, `theta` in degrees. `more` holds further
    /// entries.
    fn jacobi(diatom: &str, [r, distance, theta]: [f64; 3], more: &str) -> Result<Scan, ScanInputError> {
        // The variables in another order than in the coordinates.
        scan(&format!(
            "{{ coordinates: 'jacobi', atom: 'He', diatom: {diatom}, {more} grid: {{ type: 'line', components: [
                {{ type: 'points', name: 'theta', values: [{theta}], unit: 'deg' }},
                {{ type: 'points', name: 'R', values: [{distance}], unit: 'bohr' }},
                {{ type: 'points', name: 'r', values: [{r}], unit: 'bohr' }},
            ] }} }}"
        ))
    }

    fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| a[i] - b[i])
    }

    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn distance(a: &Atom, b: &Atom) -> f64 {
        let ab = sub(a.position, b.position);
        dot(ab, ab).sqrt()
    }

    #[test]
    fn test_diatomic() {
        let scan = scan(
            "{ coordinates: 'diatomic', atoms: ['Li', 'H'],
               grid: { type: 'points', name: 'R', values: [3, 5], unit: 'bohr' } }",
        )
        .unwrap();
        let geometry = scan.geometry(1);
        let symbols: Vec<_> = geometry.atoms.iter().map(|atom| atom.element.symbol()).collect();
        assert_eq!(symbols, ["Li", "H"]);
        assert_eq!(geometry.atoms[0].position, [0.0, 0.0, -2.5]);
        assert_eq!(geometry.atoms[1].position, [0.0, 0.0, 2.5]);
        assert_eq!(geometry.plane, None);
    }

    #[test]
    fn test_jacobi_coordinates_are_those_of_the_geometry() {
        // H and D, so that the centre of mass is well off the middle.
        let masses = [1.007825, 2.014102];
        for theta in [0.0, 35.0, 90.0, 140.0, 180.0] {
            let scan = jacobi("['H', 'H']", [1.4, 5.0, theta], "diatom_masses: [1.007825, 2.014102],").unwrap();
            let geometry = scan.geometry(0);
            let [atom, first, second] = geometry.atoms.as_slice() else {
                panic!("expected three atoms");
            };
            assert_eq!(atom.element.symbol(), "He");

            let center: [f64; 3] = std::array::from_fn(|i| {
                (masses[0] * first.position[i] + masses[1] * second.position[i]) / (masses[0] + masses[1])
            });
            let to_atom = sub(atom.position, center);
            let along = sub(second.position, first.position);
            assert_approx_eq!(distance(first, second), 1.4, 1e-14);
            assert_approx_eq!(dot(to_atom, to_atom).sqrt(), 5.0, 1e-14);
            assert_approx_eq!(abs => dot(to_atom, along) / (5.0 * 1.4), theta.to_radians().cos(), 1e-14);

            // All atoms are exactly in the common plane, also at collinear points.
            assert_eq!(geometry.plane, Some(PlaneInput::Xz));
            assert!(geometry.atoms.iter().all(|atom| atom.position[1] == 0.0));
        }
    }

    #[test]
    fn test_second_atom_is_nearest_at_theta_0() {
        // Masses 1 : 3 put the centre of mass of r = 1 at 3/4 from the first atom.
        let masses = "diatom_masses: [1, 3],";
        let atoms = jacobi("['O', 'H']", [1.0, 5.0, 0.0], masses).unwrap().geometry(0).atoms;
        assert_eq!(atoms[2].element.symbol(), "H");
        assert_approx_eq!(distance(&atoms[0], &atoms[2]), 4.75, 1e-15);
        assert_approx_eq!(distance(&atoms[0], &atoms[1]), 5.75, 1e-15);

        let atoms = jacobi("['O', 'H']", [1.0, 5.0, 180.0], masses).unwrap().geometry(0).atoms;
        assert_approx_eq!(distance(&atoms[0], &atoms[2]), 5.25, 1e-15);
        assert_approx_eq!(distance(&atoms[0], &atoms[1]), 4.25, 1e-15);
    }

    #[test]
    fn test_default_masses() {
        // ¹⁶O and ¹H, Atomic Mass Evaluation 2020.
        let atoms = jacobi("['O', 'H']", [1.8, 5.0, 0.0], "").unwrap().geometry(0).atoms;
        let oxygen = -1.8 * 1.007825 / (15.994915 + 1.007825);
        assert_approx_eq!(atoms[1].position[2], oxygen, 1e-6);

        // Equal atoms have their centre of mass exactly in the middle, also without a known mass.
        for diatom in ["['H', 'H']", "['Fr', 'Fr']"] {
            let atoms = jacobi(diatom, [1.4, 5.0, 60.0], "").unwrap().geometry(0).atoms;
            assert_eq!(atoms[1].position.map(|x| -x + 0.0), atoms[2].position.map(|x| x + 0.0));
        }
    }

    /// The message of the error of a scan with the given entries.
    fn error(entries: &str) -> String {
        scan(&format!("{{ {entries} }}")).unwrap_err().to_string()
    }

    #[test]
    fn test_errors_of_variables_and_masses() {
        let diatomic = |grid: &str| error(&format!("coordinates: 'diatomic', atoms: ['H', 'H'], grid: {grid}"));
        assert_eq!(
            diatomic("{ type: 'sum', components: [{ type: 'linear', name: 'R', start: 1, end: 1, n: 2 }] }"),
            "`grid`: at `components.0`: `start` and `end` are equal; use `points` for a single value"
        );
        assert_eq!(
            diatomic("{ type: 'points', name: 'r', values: [1], unit: 'bohr' }"),
            r#"the coordinates need the variables ["R"], but the grid has ["r"]"#
        );
        assert_eq!(
            diatomic(
                "{ type: 'line', components: [
                    { type: 'points', name: 'R', values: [1], unit: 'bohr' }, { type: 'points', name: 'x', values: [1] },
                ] }"
            ),
            r#"the coordinates need the variables ["R"], but the grid has ["R", "x"]"#
        );
        assert_eq!(
            diatomic("{ type: 'points', name: 'R', values: [1] }"),
            "the variable `R` needs a `unit` of length, e.g. \"bohr\""
        );
        assert_eq!(
            diatomic("{ type: 'points', name: 'R', values: [1, 0], unit: 'bohr' }"),
            "the distance `R` must be positive, but is 0 bohr at a point of the grid"
        );

        let error = jacobi("['H', 'H']", [1.4, 5.0, 200.0], "").unwrap_err();
        assert!(
            matches!(error, ScanInputError::AngleOutOfRange { name: "theta", .. }),
            "{error}"
        );
        let error = jacobi("['Fr', 'H']", [5.0, 9.0, 0.0], "").unwrap_err();
        assert!(
            matches!(error, ScanInputError::UnknownMass(element) if element.symbol() == "Fr"),
            "{error}"
        );

        // The schema doesn't let these masses through.
        assert!(masses_checked([1.0, 2.0]).is_ok());
        for masses in [[1.0, 0.0], [-1.0, 1.0], [f64::INFINITY, 1.0]] {
            assert!(matches!(masses_checked(masses), Err(ScanInputError::InvalidMasses(_))));
        }
    }

    #[test]
    fn test_formula_gives_jacobi_coordinates() {
        // The centre of mass for the masses 1 : 3 is at 3/4 of r from the first atom.
        let grid = "{ type: 'cartesian', components: [
            { type: 'points', name: 'theta', values: [0, 50, 180], unit: 'deg' },
            { type: 'points', name: 'r', values: [1.4], unit: 'bohr' },
            { type: 'points', name: 'R', values: [0.2, 0.4], unit: 'nm' },
        ] }";
        let jacobi = scan(&format!(
            "{{ coordinates: 'jacobi', atom: 'He', diatom: ['O', 'H'], diatom_masses: [1, 3], grid: {grid} }}"
        ))
        .unwrap();
        // The unit of the formulas doesn't matter, as lengths are converted to it.
        for unit in ["bohr", "Angstrom"] {
            let formula = scan(&format!(
                "{{ coordinates: 'formula', unit: '{unit}', atoms: [
                    {{ element: 'He', position: [0, 0, 'R'] }},
                    {{ element: 'O', position: ['-3/4*r*sin(theta)', 0, '-3/4*r*cos(theta)'] }},
                    {{ element: 'H', position: ['r/4*sin(theta)', 0, 'r/4*cos(theta)'] }},
                ], grid: {grid} }}"
            ))
            .unwrap();
            assert_eq!(formula.grid(), jacobi.grid());
            for index in 0..6 {
                let (formula, jacobi) = (formula.geometry(index), jacobi.geometry(index));
                assert_eq!(formula.plane, None);
                for (x, y) in formula.atoms.iter().zip(&jacobi.atoms) {
                    assert_eq!(x.element, y.element);
                    assert_approx_eq!(abs iter => x.position, y.position, 1e-14, "{unit}, {index}");
                }
            }
        }
    }

    #[test]
    fn test_formula_units_and_ghosts() {
        let scan = scan(
            "{ coordinates: 'formula', unit: 'Angstrom', atoms: [
                { element: 'H', position: [0.529177210544, 'k', 0] },
                { element: 'He', position: [0, 0, '2*k'], ghost: true },
            ], grid: { type: 'points', name: 'k', values: [0.529177210544] } }",
        )
        .unwrap();
        // Numbers, in the position or the grid, are in the unit of the formulas. CODATA 2022 bohr
        // radius; the tolerance is explained in `qc_molecule`.
        let atoms = scan.geometry(0).atoms;
        assert_approx_eq!(iter => atoms[0].position, [1.0, 1.0, 0.0], 1e-12);
        assert_approx_eq!(atoms[1].position[2], 2.0, 1e-12);
        assert_eq!((atoms[0].ghost, atoms[1].ghost), (false, true));
    }

    #[test]
    fn test_errors_of_formulas() {
        let formula = |x: &str, name: &str| {
            error(&format!(
                "coordinates: 'formula', unit: 'bohr', atoms: [
                    {{ element: 'H', position: [0, 0, 0] }}, {{ element: 'H', position: [0, '{x}', 'd'] }},
                ], grid: {{ type: 'line', components: [
                    {{ type: 'points', name: 'd', values: [1, 2, 3] }}, {{ type: 'points', name: '{name}', values: [3, 2, 1] }},
                ] }}"
            ))
        };
        assert_eq!(
            formula("2*(a", "a"),
            "at `atoms.1.position.1`: invalid formula `2*(a`, character 5: expected an operator or `)`"
        );
        assert_eq!(
            formula("1/(a - 2)", "a"),
            "at `atoms.1.position.1`: the formula has no finite value at point 2 of the grid"
        );
        assert_eq!(formula("2*d", "a"), "the variable `a` is not used in any position");
        assert_eq!(
            formula("pi", "pi"),
            "a variable can't have the name `pi`, which is the constant in formulas"
        );
    }

    #[test]
    fn test_geometries() {
        let scan = scan("{ coordinates: 'geometries', xyz_file: 'h2.xyz' }").unwrap();
        assert_eq!(scan.grid().variables()[0].name, "geometry");
        let numbers: Vec<f64> = scan.grid().points().iter().map(|point| point[0].value).collect();
        assert_eq!(numbers, [1.0, 2.0, 3.0]);
        // The file has the bond lengths 1, 2 and 3 times the CODATA 2022 bohr radius.
        for (index, number) in numbers.into_iter().enumerate() {
            let geometry = scan.geometry(index);
            assert_approx_eq!(distance(&geometry.atoms[0], &geometry.atoms[1]), number, 1e-12);
        }
    }

    #[test]
    fn test_errors_of_geometries() {
        let geometries = |entries: &str| scan(&format!("{{ coordinates: 'geometries', {entries} }}")).unwrap_err();
        let error = geometries("xyz_file: 'different_atoms.xyz'");
        assert!(matches!(error, ScanInputError::DifferentAtoms(2)), "{error}");
        let error = geometries("xyz_file: 'missing.xyz'");
        assert!(matches!(error, ScanInputError::Xyz(_)), "{error}");
        let error = geometries(&format!("xyz_file: 'h2.xyz', xyz_file_sha256: '{}'", "0".repeat(64)));
        assert!(
            matches!(error, ScanInputError::FileHash(FileHashError::Mismatch { .. })),
            "{error}"
        );
    }

    #[test]
    fn test_schema() {
        let paths = |json5_text: &str| match parse(json5_text) {
            Err(InputError::Schema(violations)) => {
                violations.into_iter().map(|violation| violation.path).collect::<Vec<_>>()
            }
            other => panic!("expected schema violations, got {other:?}"),
        };
        let grid = "grid: { type: 'points', name: 'R', values: [1], unit: 'bohr' }";
        for (entries, path) in [
            ("coordinates: 'diatomic', atoms: ['H', 'Xx']", "atoms.1"),
            ("coordinates: 'diatomic', atoms: ['H']", "atoms"),
            ("coordinates: 'diatomic', atoms: ['H', 'H'], atom: 'He'", "atom"),
            ("coordinates: 'polar'", "coordinates"),
            (
                "coordinates: 'jacobi', atom: 'He', diatom: ['H', 'H'], diatom_masses: [1, 0]",
                "diatom_masses.1",
            ),
            ("coordinates: 'diatomic', atoms: ['H', 'H'], colour: 1", "(root)"),
            ("coordinates: 'geometries', xyz_file: 'h2.xyz'", "grid"),
            (
                "coordinates: 'formula', unit: 'bohr', atoms: [{ element: 'H', position: [0, 'R', true] }]",
                "atoms.0.position.2",
            ),
            (
                "coordinates: 'formula', unit: 'mile', atoms: [{ element: 'H', position: [0, 0, 'R'] }]",
                "unit",
            ),
        ] {
            assert_eq!(paths(&format!("{{ {entries}, {grid} }}")), [path], "{entries}");
        }
        assert_eq!(
            paths("{ coordinates: 'diatomic', atoms: ['H', 'H'], grid: { type: 'points', name: 'R', values: [] } }"),
            ["grid.values"]
        );

        // The schema explains the conventions of the coordinates.
        let schema = schemars::schema_for!(ScanInput).to_value().to_string();
        assert!(schema.contains("the vector from the first to the second atom of the diatom"));
    }

    #[test]
    fn test_serialisation_round_trip() {
        let grid = "grid: { type: 'points', name: 'R', values: [1], unit: 'bohr' }";
        for text in [
            format!("{{ coordinates: 'jacobi', atom: 'He', diatom: ['O', 'H'], diatom_masses: [18, 1], {grid} }}"),
            format!(
                "{{ coordinates: 'formula', unit: 'bohr', atoms: [{{ element: 'H', position: [0, 1.5, '2*R'] }}], {grid} }}"
            ),
            format!(
                "{{ coordinates: 'geometries', xyz_file: 'h2.xyz', xyz_file_sha256: '{}' }}",
                "0".repeat(64)
            ),
        ] {
            let input = parse(&text).unwrap();
            let value = serde_json::to_value(&input).unwrap();
            assert_eq!(deserialize_validated::<ScanInput>(value).unwrap(), input);
        }
    }

    #[test]
    fn test_fill_defaults() {
        let filled = |json5_text: &str| {
            let mut input = parse(json5_text).unwrap();
            input.fill_defaults(&test_data()).unwrap();
            // The filled input is valid and gives the same scan.
            let value = serde_json::to_value(&input).unwrap();
            let again: ScanInput = deserialize_validated(value).unwrap();
            assert_eq!(again.to_scan(&test_data()).unwrap(), scan(json5_text).unwrap());
            input.coordinates
        };
        let jacobi = |diatom: &str, more: &str| {
            let coordinates = filled(&format!(
                "{{ coordinates: 'jacobi', atom: 'He', diatom: {diatom}, {more} grid: {{ type: 'line', components: [
                    {{ type: 'points', name: 'r', values: [2], unit: 'bohr' }},
                    {{ type: 'points', name: 'R', values: [5], unit: 'bohr' }},
                    {{ type: 'points', name: 'theta', values: [30], unit: 'deg' }},
                ] }} }}"
            ));
            match coordinates {
                CoordinatesInput::Jacobi { diatom_masses, .. } => diatom_masses,
                other => panic!("expected Jacobi coordinates, got {other:?}"),
            }
        };
        // Masses of ⁷Li and ¹H from the atomic mass evaluation AME2020.
        let masses = jacobi("['Li', 'H']", "").unwrap();
        assert_approx_eq!(abs => masses[0], 7.016003, 1e-6);
        assert_approx_eq!(abs => masses[1], 1.007825, 1e-6);
        assert_eq!(jacobi("['Li', 'H']", "diatom_masses: [6, 1],"), Some([6.0, 1.0]));
        assert_eq!(jacobi("['H', 'H']", ""), None);

        let CoordinatesInput::Geometries { xyz_file_sha256, .. } =
            filled("{ coordinates: 'geometries', xyz_file: 'h2.xyz' }")
        else {
            panic!("expected a list of geometries");
        };
        assert_eq!(xyz_file_sha256, Some(file_sha256(&test_data().join("h2.xyz")).unwrap()));
    }
}
