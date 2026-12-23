//! The ways a Hartree–Fock calculation fails.

use qc_iteration::DavidsonError;
use qc_scf::ScfError;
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
    /// The iterations gave no solution.
    #[error(transparent)]
    Scf(#[from] ScfError),
    /// The search for a rotation that lowers the energy didn't converge.
    #[error("cannot tell whether the solution is a minimum of the energy")]
    Stability(#[from] DavidsonError),
}
