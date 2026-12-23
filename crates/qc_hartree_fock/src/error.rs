//! The ways a Hartree–Fock calculation fails.

use qc_matrix::EigenError;
use qc_scf::{
    OccupationError,
    ScfIteration,
};
use thiserror::Error;

/// Why a Hartree–Fock calculation gave no result.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum HartreeFockError {
    /// Restricted Hartree–Fock was asked for a molecule with unpaired electrons.
    #[error("restricted Hartree–Fock needs a singlet, but the multiplicity is {multiplicity}")]
    NotSinglet { multiplicity: u32 },
    /// The basis has too few linearly independent functions to hold the electrons.
    #[error("{n_occupied} occupied orbitals are needed, but the basis gives only {n_orbitals}")]
    BasisTooSmall { n_occupied: usize, n_orbitals: usize },
    /// The occupation per symmetry of the settings doesn't fit the orbitals of the system.
    #[error("the occupation doesn't fit the orbitals")]
    Occupation(#[from] OccupationError),
    /// The iterations didn't meet the [`Convergence`](qc_scf::Convergence) thresholds.
    #[error(
        "SCF not converged after {iterations} iterations: last energy change {energy_change:e} Eₕ, \
         largest commutator element {commutator:e} Eₕ"
    )]
    NotConverged {
        iterations: usize,
        /// The absolute energy difference of the last two iterations, in Eₕ; infinite if there
        /// were fewer than two.
        energy_change: f64,
        /// The largest element of the commutator in the last iteration, in Eₕ; infinite if there
        /// was none.
        commutator: f64,
        /// Every iteration, in order.
        history: Vec<ScfIteration>,
    },
    /// A Fock matrix could not be extrapolated or diagonalised, e.g. because the iterations
    /// diverged.
    #[error("cannot extrapolate or diagonalise the Fock matrix")]
    Eigen(#[from] EigenError),
}
