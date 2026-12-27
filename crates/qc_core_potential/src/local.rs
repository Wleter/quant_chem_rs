//! Integrals of the local part of a potential.

use qc_integral::{
    DistancePower,
    GaussianPotential,
    gaussian_potential,
};
use qc_matrix::Matrix;
use qc_shell::AoBasis;
use thiserror::Error;

use crate::{
    CorePotential,
    RadialTerm,
};

/// The local part of a [`CorePotential`] has a term with a power of the distance other than −2, −1
/// and 0, for which there are no integrals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error(
    "the local part of the core potential has a term with r^{power}, only r^-2, r^-1 and r^0 (`r_exponents` 0, 1 and 2 \
     in basis-set files) are supported there"
)]
pub struct UnsupportedLocalPower {
    /// The power of the distance.
    pub power: i32,
}

impl CorePotential {
    /// Checks that [`local_matrix`](Self::local_matrix) can integrate the local part.
    ///
    /// # Errors
    ///
    /// Returns [`UnsupportedLocalPower`] for the first term with a positive power of the distance.
    pub fn check_local_powers(&self) -> Result<(), UnsupportedLocalPower> {
        self.local().iter().try_for_each(|term| distance_power(term).map(drop))
    }

    /// Returns the matrix `⟨φ_μ|U_L(r)|φ_ν⟩` of the local part, in Eₕ, over the functions of
    /// `basis`, for the potential of an atom at `center` in bohr.
    ///
    /// The integrals are analytical, see [`gaussian_potential`].
    ///
    /// # Errors
    ///
    /// Returns [`UnsupportedLocalPower`] if a term of the local part has a positive power of the
    /// distance.
    ///
    /// # Panics
    ///
    /// Panics if `center` is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_core_potential::{
    ///     CorePotential,
    ///     RadialTerm,
    /// };
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    ///
    /// let term = RadialTerm {
    ///     coefficient: 1.0,
    ///     power: 0,
    ///     exponent: 1.0,
    /// };
    /// let potential = CorePotential::new(2, vec![term], vec![]);
    ///
    /// let shell = |l| Shell::new([0.0; 3], l, ShellKind::Spherical, vec![0.5], vec![1.0]);
    /// let basis = AoBasis::new(vec![shell(0)?, shell(1)?]);
    /// let matrix = potential.local_matrix([0.0; 3], &basis)?;
    /// // All functions feel the local part, those further outside less.
    /// assert!((matrix[(0, 0)] - 0.5_f64.powf(1.5)).abs() < 1e-14);
    /// assert!((matrix[(1, 1)] - 0.5_f64.powf(2.5)).abs() < 1e-14);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn local_matrix(&self, center: [f64; 3], basis: &AoBasis) -> Result<Matrix, UnsupportedLocalPower> {
        assert!(center.iter().all(|x| x.is_finite()), "the centre must be finite: {center:?}");
        let terms = self.local().iter().map(|term| {
            Ok(GaussianPotential {
                coefficient: term.coefficient,
                power: distance_power(term)?,
                exponent: term.exponent,
                position: center,
            })
        });
        Ok(gaussian_potential(basis, &terms.collect::<Result<Vec<_>, _>>()?))
    }
}

/// Returns the power of the distance in `term`, if there are integrals for it.
fn distance_power(term: &RadialTerm) -> Result<DistancePower, UnsupportedLocalPower> {
    match term.power {
        -2 => Ok(DistancePower::MinusTwo),
        -1 => Ok(DistancePower::MinusOne),
        0 => Ok(DistancePower::Zero),
        power => Err(UnsupportedLocalPower { power }),
    }
}
