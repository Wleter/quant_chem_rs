//! Hartree–Fock methods: the self-consistent-field procedure of [`qc_scf`] with the Fock matrices
//! of Hartree–Fock theory.
//!
//! - [`rhf`] iterates to the restricted Hartree–Fock solution of a closed-shell molecule.
//! - [`uhf`] iterates to an unrestricted Hartree–Fock solution, with separate orbitals for the
//!   electrons of each spin, for molecules with unpaired electrons.
//! - [`rohf`] iterates to the restricted open-shell Hartree–Fock solution of a high-spin molecule,
//!   in which the paired electrons share their orbitals and the total spin is definite.
//! - [`rhf_stability`], [`uhf_stability`] and [`rohf_stability`] tell whether such a solution is a
//!   minimum of the energy or whether a lower one is near.
//! - [`uhf_follow`] and [`rohf_follow`] go from a solution that is not a minimum to a lower one.
//! - [`free_atom`] computes one atom of a molecule on its own, with a spherical density.
//!
//! The Coulomb and exchange matrices come from a [`JkBuilder`](qc_jk::JkBuilder) over the basis of
//! the [`ScfSystem`](qc_scf::ScfSystem).
//!
//! All quantities are in Hartree atomic units. Density matrices count electrons, see
//! [`Density`](qc_scf::Density).

mod common;
mod error;
mod free_atom;
mod rhf;
mod rohf;
mod stability;
#[cfg(test)]
mod test_utils;
mod uhf;

pub use error::HartreeFockError;
pub use free_atom::{
    AtomicLevel,
    FreeAtom,
    FreeAtomError,
    free_atom,
};
pub use rhf::{
    RhfResult,
    rhf,
};
pub use rohf::{
    RohfResult,
    RohfSettings,
    SemicanonicalOrbitals,
    SemicanonicalSpin,
    rohf,
};
pub use stability::{
    Followed,
    FollowedRotation,
    LowestRotation,
    RotationSpin,
    RotationSymmetry,
    Stability,
    rhf_stability,
    rohf_follow,
    rohf_stability,
    uhf_follow,
    uhf_stability,
};
pub use uhf::{
    SpinOrbitals,
    UhfResult,
    UhfSettings,
    uhf,
};
