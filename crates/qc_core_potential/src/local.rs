//! Integrals of the local part of a potential.

use qc_integral::{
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

/// The local part of a [`CorePotential`] has a term with a power of the distance other than 0, for
/// which there are no integrals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error(
    "the local part of the core potential has a term with r^{power}, only r^0 (`r_exponents` = 2 in basis-set files) is \
     supported there"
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
    /// Returns [`UnsupportedLocalPower`] for the first term that contains a power of the distance.
    pub fn check_local_powers(&self) -> Result<(), UnsupportedLocalPower> {
        match self.local().iter().find(|term| term.power != 0) {
            Some(&RadialTerm { power, .. }) => Err(UnsupportedLocalPower { power }),
            None => Ok(()),
        }
    }

    /// Returns the matrix `⟨φ_μ|U_L(r)|φ_ν⟩` of the local part, in Eₕ, over the functions of
    /// `basis`, for the potential of an atom at `center` in bohr.
    ///
    /// The integrals over terms `c exp(−ζ r²)` are overlaps of three Gaussians, which are computed
    /// analytically.
    ///
    /// # Errors
    ///
    /// Returns [`UnsupportedLocalPower`] if a term of the local part contains a power of the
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
        self.check_local_powers()?;
        let terms: Vec<GaussianPotential> = self
            .local()
            .iter()
            .map(|term| GaussianPotential {
                coefficient: term.coefficient,
                exponent: term.exponent,
                position: center,
            })
            .collect();
        Ok(gaussian_potential(basis, &terms))
    }
}
