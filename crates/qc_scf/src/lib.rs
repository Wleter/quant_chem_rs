//! Self-consistent-field calculations: restricted Hartree–Fock and its building blocks.
//!
//! - [`ScfSystem`] holds what a molecule and a basis determine alone: the one-electron matrices,
//!   the nuclear repulsion, the numbers of electrons and an [`Orthogonalization`], the orthonormal
//!   combinations of the basis functions without the linearly dependent ones.
//! - [`Orbitals`] are the eigenfunctions of a Fock matrix or another one-electron Hamiltonian; the
//!   occupied ones give a [`Density`].
//! - [`rhf`] iterates to the Hartree–Fock solution of a closed-shell molecule. The Coulomb and
//!   exchange matrices come from a [`JkBuilder`](qc_jk::JkBuilder) over the same basis.
//!   [`ScfSettings`] hold the initial [`Guess`], the [`Convergence`] thresholds and the convergence
//!   [`Acceleration`].
//!
//! All quantities are in Hartree atomic units. Density matrices count electrons, see [`Density`].

mod convergence;
mod density;
mod diis;
mod orbitals;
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
pub use orbitals::Orbitals;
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
