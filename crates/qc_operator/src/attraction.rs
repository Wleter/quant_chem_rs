//! The attraction of an electron to given charges.

use qc_integral::{
    GaussianCharge,
    PointCharge,
    gaussian_charge_attraction,
    nuclear_attraction,
};
use qc_matrix::Matrix;
use qc_molecule::Molecule;
use qc_shell::AoBasis;

use crate::Operator;

/// The potential energy of an electron in the field of charges, in Eₕ. Positive charges attract.
#[derive(Clone, Debug, PartialEq)]
pub enum Attraction {
    /// `−Σ_C Z_C / |r − C|` of point charges.
    Points(Vec<PointCharge>),
    /// The same for charges with Gaussian densities, see [`GaussianCharge`].
    Gaussians(Vec<GaussianCharge>),
}

impl Attraction {
    /// Returns the attraction to the nuclei of `molecule`. Ghost atoms have no charge.
    pub fn nuclei(molecule: &Molecule) -> Self {
        let nuclei = molecule.atoms().iter().filter(|atom| atom.nuclear_charge() > 0);
        Self::Points(
            nuclei
                .map(|atom| PointCharge {
                    charge: f64::from(atom.nuclear_charge()),
                    position: atom.position,
                })
                .collect(),
        )
    }
}

impl Operator for Attraction {
    /// Returns the matrix of the potential energy.
    ///
    /// # Panics
    ///
    /// Panics if a charge position is not finite, or an exponent of a Gaussian charge is not
    /// positive and finite.
    fn matrix_over(&self, basis: &AoBasis) -> Matrix {
        match self {
            Self::Points(charges) => nuclear_attraction(basis, charges),
            Self::Gaussians(charges) => gaussian_charge_attraction(basis, charges),
        }
    }
}
