//! Electrostatic potentials, written as sums over centres.

use std::iter::Sum;
use std::ops::Mul;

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

/// A sum of the potentials [`inverse_distance`] and [`smeared_inverse_distance`] with coefficients.
///
/// Adding potentials with [`sum`](Iterator::sum) gives one potential, whose centres share most of
/// the work when the matrix is computed. `+` works too, but computes a matrix for each side.
///
/// # Examples
///
/// ```
/// use qc_operator::{
///     Potential,
///     inverse_distance,
/// };
///
/// // An electron in the field of two protons.
/// let protons = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
/// let attraction: Potential = protons.iter().map(|&p| -1.0 * inverse_distance(p)).sum();
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Potential {
    /// The terms `c / |r − C|` as charges `−c`, which attract an electron with this potential.
    points: Vec<PointCharge>,
    /// The smeared terms, with the same sign.
    gaussians: Vec<GaussianCharge>,
}

/// Returns the potential `1 / |r − C|` with `C = center` in bohr.
pub fn inverse_distance(center: [f64; 3]) -> Potential {
    Potential {
        points: vec![PointCharge {
            charge: -1.0,
            position: center,
        }],
        gaussians: Vec::new(),
    }
}

/// Returns the potential `erf(√α |r − C|) / |r − C|` of a unit charge with the Gaussian density
/// `(α/π)^{3/2} exp(−α |r − C|²)`, with `C = center` in bohr and `α = exponent` in bohr⁻².
pub fn smeared_inverse_distance(center: [f64; 3], exponent: f64) -> Potential {
    Potential {
        points: Vec::new(),
        gaussians: vec![GaussianCharge {
            charge: -1.0,
            exponent,
            position: center,
        }],
    }
}

impl Potential {
    /// Returns the attraction `−Σ_C Z_C / |r − C|` of an electron to the nuclei of `molecule`, in
    /// Eₕ. Ghost atoms have no charge.
    pub fn nuclei(molecule: &Molecule) -> Self {
        let nuclei = molecule.atoms().iter().filter(|atom| atom.effective_charge() > 0);
        nuclei
            .map(|atom| -f64::from(atom.effective_charge()) * inverse_distance(atom.position))
            .sum()
    }
}

impl Mul<Potential> for f64 {
    type Output = Potential;

    fn mul(self, mut potential: Potential) -> Potential {
        let points = potential.points.iter_mut().map(|c| &mut c.charge);
        let gaussians = potential.gaussians.iter_mut().map(|c| &mut c.charge);
        for charge in points.chain(gaussians) {
            *charge *= self;
        }
        potential
    }
}

impl Sum for Potential {
    fn sum<I: Iterator<Item = Self>>(potentials: I) -> Self {
        potentials.fold(Self::default(), |mut sum, potential| {
            sum.points.extend(potential.points);
            sum.gaussians.extend(potential.gaussians);
            sum
        })
    }
}

impl Operator for Potential {
    /// Returns the matrix of the potential.
    ///
    /// # Panics
    ///
    /// Panics if a centre is not finite, or an exponent is not positive and finite.
    fn matrix_over(&self, basis: &AoBasis) -> Matrix {
        match (self.points.as_slice(), self.gaussians.as_slice()) {
            (points, []) => nuclear_attraction(basis, points),
            ([], gaussians) => gaussian_charge_attraction(basis, gaussians),
            (points, gaussians) => nuclear_attraction(basis, points) + gaussian_charge_attraction(basis, gaussians),
        }
    }
}
