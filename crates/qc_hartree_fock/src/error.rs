//! The ways a Hartree–Fock calculation fails.

use qc_scf::ScfError;
use qc_symmetry::SymmetryLabel;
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
    /// Restricted Hartree–Fock ended with more pairs of electrons in orbitals with an angular
    /// momentum than in those with the opposite one, which is not supported.
    #[error(
        "more {species} than {} orbitals are doubly occupied, but restricted Hartree–Fock only supports closed shells \
         without a total angular momentum",
        species.conjugate()
    )]
    AngularMomentum {
        /// The symmetry with more occupied orbitals, such as `π+`.
        species: SymmetryLabel,
    },
    /// The iterations gave no solution.
    #[error(transparent)]
    Scf(#[from] ScfError),
}
