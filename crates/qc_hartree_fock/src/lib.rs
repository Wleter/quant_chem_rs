//! Hartree–Fock methods: the self-consistent-field procedure of [`qc_scf`] with the Fock matrices
//! of Hartree–Fock theory.
//!
//! - [`rhf`] iterates to the restricted Hartree–Fock solution of a closed-shell molecule. The
//!   Coulomb and exchange matrices come from a [`JkBuilder`](qc_jk::JkBuilder) over the basis of
//!   the [`ScfSystem`](qc_scf::ScfSystem).
//!
//! All quantities are in Hartree atomic units. Density matrices count electrons, see
//! [`Density`](qc_scf::Density).

mod error;
mod rhf;
#[cfg(test)]
mod test_utils;

pub use error::HartreeFockError;
pub use rhf::{
    RhfResult,
    rhf,
};
