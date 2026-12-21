//! How an SCF calculation is carried out.

use crate::{
    Convergence,
    Density,
    Occupation,
};

/// How an SCF calculation is carried out: where it starts, which orbitals are occupied, when it
/// stops and how it gets there.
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
///     Guess,
///     Occupation,
///     ScfSettings,
/// };
///
/// let convergence = Convergence {
///     energy: 1e-10,
///     commutator: 1e-7,
///     max_iterations: 100,
/// };
/// let settings = ScfSettings::new(convergence);
/// assert_eq!(settings.guess, Guess::Sap);
/// assert_eq!(settings.occupation, Occupation::Aufbau);
/// assert_eq!(settings.acceleration, Acceleration::Diis { history: 8 });
///
/// let plain = ScfSettings {
///     acceleration: Acceleration::None,
///     ..settings
/// };
/// assert_eq!(plain.convergence, convergence);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ScfSettings {
    /// Where the iterations start.
    pub guess: Guess,
    /// Which orbitals the electrons occupy.
    pub occupation: Occupation,
    /// When the iterations count as converged, and when they give up.
    pub convergence: Convergence,
    /// How the Fock matrices of earlier iterations are used to converge faster.
    pub acceleration: Acceleration,
}

impl ScfSettings {
    /// Returns settings with the given thresholds and the default [`Guess`], [`Occupation`] and
    /// [`Acceleration`].
    pub fn new(convergence: Convergence) -> Self {
        Self {
            guess: Guess::default(),
            occupation: Occupation::default(),
            convergence,
            acceleration: Acceleration::default(),
        }
    }
}

/// Where the SCF iterations start: the matrix whose orbitals are filled first.
///
/// The guess changes the number of iterations, not the equations solved. Where they have several
/// solutions, it can change which one is found.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Guess {
    /// The core Hamiltonian, in which the electrons don't feel each other. Every electron sees the
    /// bare nuclei, so the orbitals of heavy atoms are too low and too compact.
    Core,
    /// The superposition of the potentials of the neutral atoms (SAP, Lehtola, Visscher, Engel,
    /// <https://doi.org/10.1063/5.0004046>), see
    /// [`ScfSystem::sap_hamiltonian`](crate::ScfSystem::sap_hamiltonian).
    ///
    /// The potentials are non-relativistic, available for all elements up to 118, and independent
    /// of the basis.
    #[default]
    Sap,
    /// The Fock matrix of a given density, in the same basis functions in the same order.
    ///
    /// The converged density of a neighbouring geometry is a good start, which also tends to keep
    /// a scan in the same electronic state. It needs one more build of the Fock matrix before the
    /// first iteration.
    Density(Density),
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
