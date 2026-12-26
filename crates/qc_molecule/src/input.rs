//! The `molecule` section of input files and its conversion to a [`Molecule`].
//!
//! The geometry is given either as `atoms` with one explicit length `unit` for all positions, or
//! as an `xyz_file` (ångström by the format's convention):
//!
//! ```json5
//! molecule: {
//!   charge: 0,
//!   multiplicity: 1,
//!   unit: "Angstrom", // "bohr", "Angstrom", "nm" or "pm"
//!   atoms: [
//!     { element: "O", position: [0.0, 0.0, 0.1173] },
//!     { element: "H", position: [0.0, 0.7572, -0.4692] },
//!     { element: "H", position: [0.0, -0.7572, -0.4692], ghost: true },
//!   ],
//! }
//! ```
//!
//! With `xyz_file`, an optional `xyz_file_sha256` (the SHA-256 of the file in hexadecimal) makes
//! sure the file hasn't changed; resolved inputs record it.
//!
//! Deserialise it with `qc_utils::input::deserialize_validated` to get every schema violation
//! with its location (e.g. `atoms.1.element`), then call [`MoleculeInput::to_molecule`].

use std::path::{
    Path,
    PathBuf,
};

use qc_utils::file_hash::{
    FileHashError,
    SHA256_PATTERN,
    check_file_sha256,
};
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::Length;
use unit_systems::{
    UnitError,
    units_converter,
};

use crate::xyz::{
    XyzError,
    read_xyz,
};
use crate::{
    Atom,
    Element,
    Molecule,
    MoleculeError,
};

/// The `molecule` section of an input file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MoleculeInput {
    /// Total charge in units of the elementary charge.
    pub charge: i32,
    /// Spin multiplicity 2S + 1.
    #[schemars(range(min = 1))]
    pub multiplicity: u32,
    /// Length unit of all `atoms` positions. Required with `atoms`, not allowed with `xyz_file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(extend("enum" = length_unit_names()))]
    pub unit: Option<String>,
    /// Atoms with positions in `unit`. Give either `atoms` or `xyz_file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atoms: Option<Vec<AtomInput>>,
    /// Path of an `.xyz` file (ångström), relative to the input file. Give either `atoms` or
    /// `xyz_file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xyz_file: Option<PathBuf>,
    /// SHA-256 of `xyz_file` (64 hexadecimal digits). When given, the file must have this hash,
    /// so that a recorded input can't silently run with a changed file. Only with `xyz_file`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String", extend("pattern" = SHA256_PATTERN))]
    pub xyz_file_sha256: Option<String>,
}

/// One atom in [`MoleculeInput::atoms`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AtomInput {
    /// Element symbol.
    pub element: Element,
    /// Cartesian position `[x, y, z]` in the molecule's `unit`.
    pub position: [f64; 3],
    /// A ghost atom has the basis functions of its element but no nuclear charge or electrons.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ghost: bool,
}

/// Error returned by [`MoleculeInput::to_molecule`].
#[derive(Debug, Error)]
pub enum MoleculeInputError {
    /// Neither `atoms` nor `xyz_file` is given.
    #[error("the molecule has no geometry: give `atoms` (with `unit`) or `xyz_file`")]
    NoGeometry,
    /// Both `atoms` and `xyz_file` are given.
    #[error("give either `atoms` or `xyz_file`, not both")]
    AtomsAndXyzFile,
    /// `atoms` is given without `unit`.
    #[error("`atoms` needs a length `unit`, e.g. \"bohr\" or \"Angstrom\"")]
    MissingUnit,
    /// `unit` is given with `xyz_file`, whose coordinates are always in ångström.
    #[error("`unit` can't be used with `xyz_file`, whose coordinates are always in Angstrom")]
    UnitWithXyzFile,
    /// The `unit` is not a known length unit.
    #[error("invalid `unit`: {0}")]
    Unit(#[from] UnitError),
    /// `xyz_file_sha256` is given without `xyz_file`.
    #[error("`xyz_file_sha256` needs an `xyz_file`")]
    Sha256WithoutFile,
    /// The `xyz_file` can't be read, or doesn't have the hash `xyz_file_sha256`.
    #[error(transparent)]
    FileHash(#[from] FileHashError),
    /// The `xyz_file` couldn't be read or parsed.
    #[error(transparent)]
    Xyz(#[from] XyzError),
    /// The molecule is inconsistent. Atom indices refer to `atoms`, or to the atom order in the
    /// `xyz_file`.
    #[error("invalid molecule: {0}")]
    Molecule(#[from] MoleculeError),
}

impl MoleculeInput {
    /// Builds the molecule, converting positions to bohr.
    ///
    /// A relative `xyz_file` is resolved against `base_dir`, normally the directory of the input
    /// file. If `xyz_file_sha256` is given, the file must have this hash.
    ///
    /// # Errors
    ///
    /// Returns a [`MoleculeInputError`] if the geometry fields are combined incorrectly, the unit
    /// is unknown, the `xyz_file` can't be read or has another hash, or the molecule is
    /// inconsistent.
    pub fn to_molecule(&self, base_dir: &Path) -> Result<Molecule, MoleculeInputError> {
        if self.xyz_file_sha256.is_some() && self.xyz_file.is_none() {
            return Err(MoleculeInputError::Sha256WithoutFile);
        }
        let atoms = match (&self.atoms, &self.xyz_file) {
            (None, None) => return Err(MoleculeInputError::NoGeometry),
            (Some(_), Some(_)) => return Err(MoleculeInputError::AtomsAndXyzFile),
            (Some(atoms), None) => {
                let unit = self.unit.as_deref().ok_or(MoleculeInputError::MissingUnit)?;
                let to_bohr = length_unit_to_bohr(unit)?;
                atoms.iter().map(|atom| atom.to_atom(to_bohr)).collect()
            }
            (None, Some(path)) => {
                if self.unit.is_some() {
                    return Err(MoleculeInputError::UnitWithXyzFile);
                }
                let path = base_dir.join(path);
                if let Some(hash) = &self.xyz_file_sha256 {
                    check_file_sha256(&path, hash)?;
                }
                read_xyz(&path)?
            }
        };

        Ok(Molecule::new(atoms, self.charge, self.multiplicity)?)
    }
}

impl AtomInput {
    fn to_atom(&self, to_bohr: f64) -> Atom {
        Atom {
            element: self.element,
            position: self.position.map(|x| x * to_bohr),
            ghost: self.ghost,
            core_electrons: 0,
        }
    }
}

/// Returns the size of one length `unit` in bohr, using the `unit_systems` length units.
///
/// # Errors
///
/// Returns an error if `unit` is not one of [`length_unit_names`].
pub fn length_unit_to_bohr(unit: &str) -> Result<f64, UnitError> {
    units_converter().try_scalar_value(&Scalar::new(1.0, Length, unit))
}

/// Returns the names of the `unit_systems` length units, e.g. the allowed values of
/// [`MoleculeInput::unit`] in the schema.
pub fn length_unit_names() -> Vec<&'static str> {
    units_converter()
        .registry
        .get::<Length>()
        .iter()
        .map(|unit| unit.name)
        .collect()
}

/// Bohr radius in ångström, CODATA 2022 recommended value, as an independent reference for
/// unit conversion tests.
#[cfg(test)]
pub(crate) const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_544;

/// Relative tolerance of lengths converted with `unit_systems` against [`BOHR_IN_ANGSTROM`].
///
/// `unit_systems` derives the bohr as `4πε₀ħ²/(mₑe²)` from CODATA 2022 constants rounded to 11
/// digits, which gives `0.52917721054435` Å, 6.5e-13 relative above the recommended value (well
/// inside its 1.6e-10 uncertainty). See the todo list.
#[cfg(test)]
pub(crate) const CONVERSION_TOLERANCE: f64 = 1e-12;

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };

    use super::*;

    fn test_data() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("test_data")
    }

    fn parse(json5_text: &str) -> Result<MoleculeInput, InputError> {
        deserialize_validated(json5::from_str(json5_text).unwrap())
    }

    /// Paths of all schema violations of `json5_text`.
    fn violation_paths(json5_text: &str) -> Vec<String> {
        match parse(json5_text) {
            Err(InputError::Schema(violations)) => violations.into_iter().map(|v| v.path).collect(),
            other => panic!("expected schema violations, got {other:?}"),
        }
    }

    #[test]
    fn json5_input_in_angstrom() {
        let text = std::fs::read_to_string(test_data().join("h2o_ghost.json5")).unwrap();
        let molecule = parse(&text).unwrap().to_molecule(&test_data()).unwrap();

        let atoms = molecule.atoms();
        assert_eq!(atoms.len(), 4);
        assert_eq!((atoms[0].element.symbol(), atoms[2].ghost), ("O", false));
        assert_eq!((atoms[3].element.symbol(), atoms[3].ghost), ("He", true));
        assert_approx_eq!(iter => atoms[1].position, [0.0, 0.7572 / BOHR_IN_ANGSTROM, -0.4692 / BOHR_IN_ANGSTROM], CONVERSION_TOLERANCE);
        assert_eq!(molecule.n_electrons(), 10);
    }

    #[test]
    fn units_are_converted_to_bohr() {
        for (unit, scale) in [
            ("bohr", 1.0),
            ("Angstrom", 1.0 / BOHR_IN_ANGSTROM),
            ("nm", 10.0 / BOHR_IN_ANGSTROM),
            ("pm", 0.01 / BOHR_IN_ANGSTROM),
        ] {
            let text = format!(
                "{{ charge: 0, multiplicity: 2, unit: '{unit}', atoms: [{{ element: 'H', position: [1, -2, 3] }}] }}"
            );
            let molecule = parse(&text).unwrap().to_molecule(Path::new("")).unwrap();
            assert_approx_eq!(iter => molecule.atoms()[0].position, [scale, -2.0 * scale, 3.0 * scale], CONVERSION_TOLERANCE, "{unit}");
        }
    }

    #[test]
    fn xyz_file_matches_explicit_atoms() {
        let text = std::fs::read_to_string(test_data().join("h2o_ghost.json5")).unwrap();
        let mut explicit = parse(&text).unwrap();
        explicit.atoms.as_mut().unwrap().pop();
        let explicit = explicit.to_molecule(Path::new("")).unwrap();

        let from_xyz = parse("{ charge: 0, multiplicity: 1, xyz_file: 'h2o.xyz' }").unwrap();
        let from_xyz = from_xyz.to_molecule(&test_data()).unwrap();

        assert_eq!(from_xyz, explicit);

        let hash = "593a2158206f3ec1df0c254a3c5f0fdf68cb46d52df52b478f33df2b2f1323ad";
        let text = format!("{{ charge: 0, multiplicity: 1, xyz_file: 'h2o.xyz', xyz_file_sha256: '{hash}' }}");
        assert_eq!(parse(&text).unwrap().to_molecule(&test_data()).unwrap(), explicit);
    }

    #[test]
    fn schema_violations_point_at_the_entry() {
        let paths = violation_paths(
            "{ charge: 0, multiplicity: 1, unit: 'Angstrom', atoms: [{ element: 'H', position: [0, 0, 0] }, { element: 'Xx', position: [0, 0] }] }",
        );
        assert_eq!(paths, ["atoms.1.element", "atoms.1.position"]);

        let paths =
            violation_paths("{ charge: 0, multiplicity: 0, unit: 'angstroem', colour: 'red', xyz_file_sha256: 'ABC' }");
        let mut paths: Vec<_> = paths.iter().map(String::as_str).collect();
        paths.sort_unstable();
        assert_eq!(paths, ["(root)", "multiplicity", "unit", "xyz_file_sha256"]);
    }

    #[test]
    fn inconsistent_geometry_fields_are_rejected() {
        let to_molecule = |text: &str| parse(text).unwrap().to_molecule(&test_data()).unwrap_err();
        let atoms = "atoms: [{ element: 'H', position: [0, 0, 0] }]";

        assert!(matches!(
            to_molecule("{ charge: 0, multiplicity: 2 }"),
            MoleculeInputError::NoGeometry
        ));
        assert!(matches!(
            to_molecule(&format!("{{ charge: 0, multiplicity: 2, {atoms} }}")),
            MoleculeInputError::MissingUnit
        ));
        assert!(matches!(
            to_molecule(&format!(
                "{{ charge: 0, multiplicity: 2, unit: 'bohr', {atoms}, xyz_file: 'h2o.xyz' }}"
            )),
            MoleculeInputError::AtomsAndXyzFile
        ));
        assert!(matches!(
            to_molecule("{ charge: 0, multiplicity: 1, unit: 'bohr', xyz_file: 'h2o.xyz' }"),
            MoleculeInputError::UnitWithXyzFile
        ));
        assert!(matches!(
            to_molecule("{ charge: 0, multiplicity: 1, xyz_file: 'missing.xyz' }"),
            MoleculeInputError::Xyz(XyzError::Io { .. })
        ));
        let wrong_hash = "0".repeat(64);
        assert!(matches!(
            to_molecule(&format!(
                "{{ charge: 0, multiplicity: 1, xyz_file: 'h2o.xyz', xyz_file_sha256: '{wrong_hash}' }}"
            )),
            MoleculeInputError::FileHash(FileHashError::Mismatch { .. })
        ));
        assert!(matches!(
            to_molecule(&format!(
                "{{ charge: 0, multiplicity: 2, unit: 'bohr', {atoms}, xyz_file_sha256: '{wrong_hash}' }}"
            )),
            MoleculeInputError::Sha256WithoutFile
        ));

        let error = to_molecule(&format!("{{ charge: 0, multiplicity: 1, unit: 'bohr', {atoms} }}"));
        assert_eq!(
            error.to_string(),
            "invalid molecule: multiplicity 1 needs 0 unpaired electrons, impossible with 1 electrons"
        );
    }

    #[test]
    fn unknown_unit_is_an_error_without_schema_validation() {
        let input = MoleculeInput {
            charge: 0,
            multiplicity: 2,
            unit: Some("furlong".to_owned()),
            atoms: Some(vec![AtomInput {
                element: Element::from_atomic_number(1).unwrap(),
                position: [0.0; 3],
                ghost: false,
            }]),
            xyz_file: None,
            xyz_file_sha256: None,
        };
        assert!(matches!(input.to_molecule(Path::new("")), Err(MoleculeInputError::Unit(_))));
    }

    #[test]
    fn serialisation_round_trips_and_matches_schema() {
        let text = std::fs::read_to_string(test_data().join("h2o_ghost.json5")).unwrap();
        let input = parse(&text).unwrap();

        let value = serde_json::to_value(&input).unwrap();
        assert_eq!(value["atoms"][0]["element"], "O");
        assert!(value["atoms"][0].get("ghost").is_none());
        assert_eq!(deserialize_validated::<MoleculeInput>(value).unwrap(), input);
    }

    #[test]
    fn schema_lists_units_and_elements() {
        let schema = serde_json::to_value(schemars::schema_for!(MoleculeInput)).unwrap();

        assert_eq!(schema["required"], serde_json::json!(["charge", "multiplicity"]));
        let units = schema["properties"]["unit"]["enum"].as_array().unwrap();
        assert!(units.contains(&"bohr".into()) && units.contains(&"Angstrom".into()));
        assert_eq!(schema["$defs"]["Element"]["enum"].as_array().unwrap().len(), 118);
    }
}
