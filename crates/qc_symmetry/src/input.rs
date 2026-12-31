//! The `symmetry` entry of input files.

use qc_molecule::Molecule;
use qc_shell::AoBasis;
use qc_utils::input::choice_by_type;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

use crate::{
    PlanarSymmetry,
    Symmetry,
};

/// The `symmetry` entry of an input file: `"detect"`, `"angular_momentum"`, `"none"` or a plane
/// such as `{ plane: "xz" }`.
///
/// # Examples
///
/// ```
/// use qc_symmetry::input::{
///     PlaneInput,
///     SymmetryInput,
/// };
///
/// let input: SymmetryInput = serde_json::from_str(r#""none""#).unwrap();
/// assert_eq!(input, SymmetryInput::None);
/// assert_eq!(SymmetryInput::default(), SymmetryInput::Detect);
///
/// let input: SymmetryInput = serde_json::from_str(r#"{ "plane": "xz" }"#).unwrap();
/// assert_eq!(input, SymmetryInput::Plane(PlaneInput::Xz));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(transform = choice_by_type)]
pub enum SymmetryInput {
    /// Use the symmetry found in the molecule and its basis: linear or planar, otherwise none.
    #[default]
    Detect,
    /// Use the symmetry of a linear molecule with orbitals of definite angular momentum about its
    /// axis, such as π+ and π− instead of πx and πy. A single electron in a π orbital, as in OH or
    /// NO, then keeps the full symmetry. Its energy differs from that with a plane as the only
    /// symmetry, where the electron is in πx or πy. An error for other molecules.
    AngularMomentum,
    /// Use no symmetry.
    None,
    /// Use only the reflection in the plane through the atoms parallel to this coordinate plane,
    /// also if the molecule is linear. Orbitals then have the same labels, a' and a'', at all
    /// points of a scan, whether or not they are collinear.
    Plane(PlaneInput),
}

/// A coordinate plane, which gives the orientation of a symmetry plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum PlaneInput {
    /// The plane of the x and y axes.
    Xy,
    /// The plane of the x and z axes.
    Xz,
    /// The plane of the y and z axes.
    Yz,
}

/// Error returned by [`SymmetryInput::to_symmetry`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SymmetryInputError {
    /// Orbitals are to have an angular momentum about the axis of a molecule that has none.
    #[error("\"angular_momentum\" needs a linear molecule, but the atoms are not all on one line")]
    NotLinear,
    /// The atoms don't lie in one plane of the given orientation.
    #[error("the atoms are not all in one plane parallel to the {} plane: atoms 1 and {atom} are not", .plane.name())]
    NotInPlane {
        /// The given orientation.
        plane: PlaneInput,
        /// The number of the first atom that is not in the same plane as atom 1, from 1.
        atom: usize,
    },
}

impl SymmetryInput {
    /// Returns the symmetry the calculation uses, see [`Symmetry::detect`].
    ///
    /// # Errors
    ///
    /// Returns [`SymmetryInputError::NotInPlane`] if the molecule doesn't lie in the given plane,
    /// and [`SymmetryInputError::NotLinear`] if it is not linear but its orbitals are to have an
    /// angular momentum.
    pub fn to_symmetry(self, molecule: &Molecule, basis: &AoBasis) -> Result<Symmetry, SymmetryInputError> {
        match self {
            Self::Detect => Ok(Symmetry::detect(molecule, basis)),
            Self::AngularMomentum => match Symmetry::detect(molecule, basis) {
                Symmetry::Linear(linear) => Ok(Symmetry::Linear(linear.with_axial_orbitals())),
                Symmetry::Planar(_) | Symmetry::None => Err(SymmetryInputError::NotLinear),
            },
            Self::None => Ok(Symmetry::None),
            Self::Plane(plane) => {
                let atoms = molecule.atoms();
                let symmetry = PlanarSymmetry::new(atoms[0].position, plane.normal());
                match atoms.iter().position(|atom| !symmetry.contains(atom.position)) {
                    None => Ok(Symmetry::Planar(symmetry)),
                    Some(index) => Err(SymmetryInputError::NotInPlane { plane, atom: index + 1 }),
                }
            }
        }
    }
}

impl PlaneInput {
    fn normal(self) -> [f64; 3] {
        match self {
            Self::Xy => [0.0, 0.0, 1.0],
            Self::Xz => [0.0, 1.0, 0.0],
            Self::Yz => [1.0, 0.0, 0.0],
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Xy => "xy",
            Self::Xz => "xz",
            Self::Yz => "yz",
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
            SymmetryInput::Detect.to_symmetry(&water, &basis).unwrap(),
            Symmetry::Planar(_)
        ));
        assert_eq!(SymmetryInput::None.to_symmetry(&water, &basis), Ok(Symmetry::None));

        let error = SymmetryInput::AngularMomentum.to_symmetry(&water, &basis).unwrap_err();
        assert_eq!(error, SymmetryInputError::NotLinear);

        let plane = SymmetryInput::Plane(PlaneInput::Yz).to_symmetry(&water, &basis);
        assert_eq!(plane, Ok(Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]))));
        let error = SymmetryInput::Plane(PlaneInput::Xz).to_symmetry(&water, &basis).unwrap_err();
        assert_eq!(
            error,
            SymmetryInputError::NotInPlane {
                plane: PlaneInput::Xz,
                atom: 2
            }
        );
        assert_eq!(
            error.to_string(),
            "the atoms are not all in one plane parallel to the xz plane: atoms 1 and 2 are not"
        );
    }

    #[test]
    fn test_plane_of_linear_molecule_off_the_origin() {
        let h2 = molecule(&[("H", [1.0, 2.0, 0.0]), ("H", [1.0, 2.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        for (plane, normal) in [(PlaneInput::Xz, [0.0, 1.0, 0.0]), (PlaneInput::Yz, [1.0, 0.0, 0.0])] {
            let symmetry = SymmetryInput::Plane(plane).to_symmetry(&h2, &basis);
            assert_eq!(symmetry, Ok(Symmetry::Planar(PlanarSymmetry::new([1.0, 2.0, 0.0], normal))));
        }
        assert!(SymmetryInput::Plane(PlaneInput::Xy).to_symmetry(&h2, &basis).is_err());

        let symmetry = SymmetryInput::AngularMomentum.to_symmetry(&h2, &basis).unwrap();
        assert!(symmetry.has_axial_orbitals());
        assert_eq!(symmetry.point_group(), "D∞h");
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
            r#""linear" is not one of the allowed values: "detect", "angular_momentum", "none""#
        );

        assert_eq!(
            deserialize_validated::<SymmetryInput>(json!("angular_momentum")).unwrap(),
            SymmetryInput::AngularMomentum
        );

        let plane = SymmetryInput::Plane(PlaneInput::Xz);
        assert_eq!(
            deserialize_validated::<SymmetryInput>(json!({ "plane": "xz" })).unwrap(),
            plane
        );
        assert_eq!(serde_json::to_value(plane).unwrap(), json!({ "plane": "xz" }));
        for (value, path) in [
            (json!({ "plane": "zx" }), "plane"),
            (json!({}), "(root)"),
            (json!({ "plane": "xz", "point": 1 }), "(root)"),
            (json!(1), "(root)"),
        ] {
            let Err(InputError::Schema(violations)) = deserialize_validated::<SymmetryInput>(value.clone()) else {
                panic!("expected a schema violation for {value}");
            };
            let paths: Vec<&str> = violations.iter().map(|violation| violation.path.as_str()).collect();
            assert_eq!(paths, [path], "{value}");
        }
    }
}
