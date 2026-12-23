//! Hartree–Fock methods: the self-consistent-field procedure of [`qc_scf`] with the Fock matrices
//! of Hartree–Fock theory.
//!
//! - [`rhf`] iterates to the restricted Hartree–Fock solution of a closed-shell molecule.
//! - [`uhf`] iterates to an unrestricted Hartree–Fock solution, with separate orbitals for the
//!   electrons of each spin, for molecules with unpaired electrons.
//! - [`rhf_stability`] and [`uhf_stability`] tell whether such a solution is a minimum of the
//!   energy or whether a lower one is near.
//! - [`uhf_follow`] goes from an unrestricted solution that is not a minimum to a lower one.
//!
//! The Coulomb and exchange matrices come from a [`JkBuilder`](qc_jk::JkBuilder) over the basis of
//! the [`ScfSystem`](qc_scf::ScfSystem).
//!
//! All quantities are in Hartree atomic units. Density matrices count electrons, see
//! [`Density`](qc_scf::Density).

mod common;
mod error;
mod rhf;
mod stability;
#[cfg(test)]
mod test_utils;
mod uhf;

pub use error::HartreeFockError;
pub use rhf::{
    RhfResult,
    rhf,
};
pub use stability::{
    FollowedRotation,
    FollowedUhf,
    LowestRotation,
    RotationSpin,
    RotationSymmetry,
    Stability,
    rhf_stability,
    uhf_follow,
    uhf_stability,
};
pub use uhf::{
    SpinOrbitals,
    UhfResult,
    UhfSettings,
    uhf,
};
