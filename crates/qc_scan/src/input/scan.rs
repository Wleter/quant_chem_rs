//! Scans in input files.

use std::f64::consts::PI;

use qc_molecule::Element;
use qc_utils::input::sections_by_tag;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

use super::{
    GridInput,
    GridInputError,
};
use crate::scan::Coordinates;
use crate::{
    Grid,
    Quantity,
    Scan,
};

/// Which geometries are computed, see the [module documentation](crate::input).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(extend("unevaluatedProperties" = false))]
pub struct ScanInput {
    /// The values of the variables of the coordinates.
    pub grid: GridInput,
    /// How the variables place the atoms.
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
    },
}

/// Error returned by [`ScanInput::to_scan`].
#[derive(Clone, Debug, PartialEq, Error)]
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
}

impl ScanInput {
    /// Builds the scan and checks its variables at every point.
    ///
    /// # Errors
    ///
    /// Returns a [`ScanInputError`] if the grid is invalid or has other variables than the
    /// coordinates, if a distance is not positive or an angle not from 0 to 180 degrees, and if the
    /// masses of the diatom are invalid, or needed but not given.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_scan::input::ScanInput;
    /// use qc_utils::input::deserialize_validated;
    ///
    /// let input: ScanInput = deserialize_validated(serde_json::json!({
    ///     "coordinates": "diatomic",
    ///     "atoms": ["H", "H"],
    ///     "grid": { "type": "linear", "name": "R", "start": 1.0, "end": 2.0, "n": 3, "unit": "bohr" },
    /// }))
    /// .unwrap();
    /// let scan = input.to_scan().unwrap();
    ///
    /// assert_eq!(scan.grid().points().len(), 3);
    /// assert_eq!(scan.geometry(2).atoms[1].position, [0.0, 0.0, 1.0]);
    /// ```
    pub fn to_scan(&self) -> Result<Scan, ScanInputError> {
        let grid = self.grid.to_grid()?;
        let coordinates = match self.coordinates {
            CoordinatesInput::Diatomic { atoms } => {
                let [distance] = variables(&grid, [("R", Quantity::Length)])?;
                Coordinates::Diatomic { atoms, distance }
            }
            CoordinatesInput::Jacobi {
                atom,
                diatom,
                diatom_masses,
            } => {
                let [r, distance, theta] = variables(
                    &grid,
                    [("r", Quantity::Length), ("R", Quantity::Length), ("theta", Quantity::Angle)],
                )?;
                Coordinates::Jacobi {
                    atom,
                    diatom,
                    diatom_masses: match diatom_masses {
                        Some(masses) => masses_checked(masses)?,
                        None => default_masses(diatom)?,
                    },
                    r,
                    distance,
                    theta,
                }
            }
        };
        Ok(Scan { grid, coordinates })
    }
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
    use qc_molecule::Atom;
    use qc_utils::assert_approx_eq;
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };

    use super::*;

    fn parse(json5_text: &str) -> Result<ScanInput, InputError> {
        deserialize_validated(json5::from_str(json5_text).unwrap())
    }

    fn scan(json5_text: &str) -> Result<Scan, ScanInputError> {
        parse(json5_text).unwrap().to_scan()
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
            let plane = geometry.plane.as_ref().unwrap();
            for atom in &geometry.atoms {
                assert_eq!(dot(sub(atom.position, plane.origin()), plane.normal()), 0.0);
            }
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

    #[test]
    fn test_errors() {
        let grid =
            |grid: &str| scan(&format!("{{ coordinates: 'diatomic', atoms: ['H', 'H'], grid: {grid} }}")).unwrap_err();
        let error = grid("{ type: 'sum', components: [{ type: 'linear', name: 'R', start: 1, end: 1, n: 2 }] }");
        assert_eq!(
            error.to_string(),
            "`grid`: at `components.0`: `start` and `end` are equal; use `points` for a single value"
        );
        let found = |names: &[&str]| ScanInputError::Variables {
            expected: vec!["R"],
            found: names.iter().map(|&name| name.to_owned()).collect(),
        };
        assert_eq!(
            grid("{ type: 'points', name: 'r', values: [1], unit: 'bohr' }"),
            found(&["r"])
        );
        assert_eq!(
            grid(
                "{ type: 'line', components: [
                    { type: 'points', name: 'R', values: [1], unit: 'bohr' }, { type: 'points', name: 'x', values: [1] },
                ] }"
            ),
            found(&["R", "x"])
        );
        assert_eq!(
            grid("{ type: 'points', name: 'R', values: [1] }"),
            ScanInputError::WrongQuantity {
                name: "R",
                expected: Quantity::Length
            }
        );
        assert_eq!(
            grid("{ type: 'points', name: 'R', values: [1, 0], unit: 'bohr' }"),
            ScanInputError::NotPositive { name: "R", value: 0.0 }
        );

        let error = jacobi("['H', 'H']", [1.4, 5.0, 200.0], "").unwrap_err();
        assert!(
            matches!(error, ScanInputError::AngleOutOfRange { name: "theta", .. }),
            "{error}"
        );
        let francium = Element::from_symbol("Fr").unwrap();
        assert_eq!(
            jacobi("['Fr', 'H']", [5.0, 9.0, 0.0], ""),
            Err(ScanInputError::UnknownMass(francium))
        );

        // Not reachable through the schema.
        let mut input = parse(
            "{ coordinates: 'jacobi', atom: 'He', diatom: ['H', 'H'], diatom_masses: [1, 1], grid: { type: 'line', components: [
                { type: 'points', name: 'r', values: [1], unit: 'bohr' },
                { type: 'points', name: 'R', values: [5], unit: 'bohr' },
                { type: 'points', name: 'theta', values: [1], unit: 'rad' },
            ] } }",
        )
        .unwrap();
        if let CoordinatesInput::Jacobi { diatom_masses, .. } = &mut input.coordinates {
            *diatom_masses = Some([1.0, 0.0]);
        }
        assert_eq!(input.to_scan(), Err(ScanInputError::InvalidMasses([1.0, 0.0])));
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
        let input = parse(
            "{ coordinates: 'jacobi', atom: 'He', diatom: ['O', 'H'], diatom_masses: [18, 1],
               grid: { type: 'points', name: 'R', values: [1], unit: 'bohr' } }",
        )
        .unwrap();
        let value = serde_json::to_value(&input).unwrap();
        assert_eq!(deserialize_validated::<ScanInput>(value).unwrap(), input);
    }
}
