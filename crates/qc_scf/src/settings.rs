//! How an SCF calculation is carried out.

use crate::Convergence;

/// How an SCF calculation is carried out: when it stops and how it gets there.
///
/// [`ScfSettings::new`] takes the thresholds, which have no default, and chooses the rest. Other
/// choices are made by setting the fields.
///
/// # Examples
///
/// ```
/// use qc_scf::{
///     Acceleration,
///     Convergence,
///     ScfSettings,
/// };
///
/// let convergence = Convergence {
///     energy: 1e-10,
///     commutator: 1e-7,
///     max_iterations: 100,
/// };
/// let settings = ScfSettings::new(convergence);
/// assert_eq!(settings.acceleration, Acceleration::Diis { history: 8 });
///
/// let plain = ScfSettings {
///     acceleration: Acceleration::None,
///     ..settings
/// };
/// assert_eq!(plain.convergence, convergence);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScfSettings {
    /// When the iterations count as converged, and when they give up.
    pub convergence: Convergence,
    /// How the Fock matrices of earlier iterations are used to converge faster.
    pub acceleration: Acceleration,
}

impl ScfSettings {
    /// Returns settings with the given thresholds and the default [`Acceleration`].
    pub fn new(convergence: Convergence) -> Self {
        Self {
            convergence,
            acceleration: Acceleration::default(),
        }
    }
}

/// How the Fock matrices of earlier iterations are used to converge faster.
///
/// This changes the path to the solution, not the equations solved. Where they have several
/// solutions, it can change which one is found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acceleration {
    /// Plain Roothaan–Hall iterations: the orbitals come from the last Fock matrix alone. They
    /// converge slowly, and for many molecules they oscillate without end.
    None,
    /// Pulay's direct inversion in the iterative subspace (DIIS,
    /// <https://doi.org/10.1002/jcc.540030413>).
    ///
    /// The orbitals come from the combination `Σ_i c_i F_i`, `Σ_i c_i = 1`, of the last Fock
    /// matrices for which the same combination of their commutators `Xᵀ (F P^α S − S P^α F) X` is
    /// smallest.
    Diis {
        /// The largest number of Fock matrices combined. The last one always takes part, so 0 and
        /// 1 both give plain iterations.
        history: usize,
    },
}

impl Default for Acceleration {
    /// Returns DIIS with a history of 8 Fock matrices.
    fn default() -> Self {
        Self::Diis { history: 8 }
    }
}
