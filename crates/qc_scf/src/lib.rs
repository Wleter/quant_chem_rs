//! Self-consistent-field calculations: restricted Hartree–Fock and its building blocks.
//!
//! - [`ScfSystem`] holds what a molecule and a basis determine alone: the one-electron matrices,
//!   the nuclear repulsion, the numbers of electrons and an [`Orthogonalization`], the orthonormal
//!   combinations of the basis functions without the linearly dependent ones.
//! - A [`JkBuilder`] computes the Coulomb and exchange matrices that make up the two-electron part
//!   of a Fock matrix, so that code using them doesn't depend on how the electron-repulsion
//!   integrals are obtained. [`InCoreJk`] builds them from an [`EriTensor`](qc_integral::EriTensor)
//!   held in memory.
//! - [`rhf`] iterates to the Hartree–Fock solution of a closed-shell molecule. [`ScfSettings`] hold
//!   the initial [`Guess`], the [`Convergence`] thresholds and the convergence [`Acceleration`].
//!
//! All quantities are in Hartree atomic units. Density matrices count electrons, see [`Density`].

mod convergence;
mod density;
mod diis;
mod in_core;
mod jk;
mod orthogonalization;
mod rhf;
mod sap;
mod settings;
mod system;
#[cfg(test)]
mod test_utils;

pub use convergence::{
    Convergence,
    ScfError,
};
pub use density::Density;
pub use in_core::InCoreJk;
pub use jk::{
    Jk,
    JkBuilder,
    JkRequest,
};
pub use orthogonalization::Orthogonalization;
pub use rhf::{
    RhfResult,
    rhf,
};
pub use settings::{
    Acceleration,
    Guess,
    ScfSettings,
};
pub use system::ScfSystem;
