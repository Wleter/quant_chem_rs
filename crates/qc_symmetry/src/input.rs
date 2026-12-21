//! The `symmetry` entry of input files.

use qc_molecule::Molecule;
use qc_shell::AoBasis;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};

use crate::Symmetry;

/// The `symmetry` entry of an input file: whether the calculation uses the symmetry of the
/// molecule.
///
/// # Examples
///
/// ```
/// use qc_symmetry::input::SymmetryInput;
///
/// let input: SymmetryInput = serde_json::from_str(r#""none""#).unwrap();
/// assert_eq!(input, SymmetryInput::None);
/// assert_eq!(SymmetryInput::default(), SymmetryInput::Detect);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SymmetryInput {
    /// Use the symmetry found in the molecule and its basis: linear or planar, otherwise none.
    #[default]
    Detect,
    /// Use no symmetry.
    None,
}

impl SymmetryInput {
    /// Returns the symmetry the calculation uses, see [`Symmetry::detect`].
    pub fn to_symmetry(self, molecule: &Molecule, basis: &AoBasis) -> Symmetry {
        match self {
            Self::Detect => Symmetry::detect(molecule, basis),
            Self::None => Symmetry::None,
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_shell::ShellKind;
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };
    use serde_json::json;

    use super::*;

    #[test]
    fn test_to_symmetry() {
        let water = molecule(
            &[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 1.43, -1.1]), ("H", [0.0, -1.43, -1.1])],
            0,
            1,
        );
        let basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        assert!(matches!(
            SymmetryInput::Detect.to_symmetry(&water, &basis),
            Symmetry::Planar(_)
        ));
        assert_eq!(SymmetryInput::None.to_symmetry(&water, &basis), Symmetry::None);
    }

    #[test]
    fn test_parse() {
        assert_eq!(
            deserialize_validated::<SymmetryInput>(json!("detect")).unwrap(),
            SymmetryInput::Detect
        );
        let Err(InputError::Schema(violations)) = deserialize_validated::<SymmetryInput>(json!("linear")) else {
            panic!("expected a schema violation");
        };
        assert_eq!(
            violations[0].message,
            r#""linear" is not one of the allowed values: "detect", "none""#
        );
    }
}
