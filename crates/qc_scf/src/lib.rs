//! The self-consistent-field procedure, independent of the Hamiltonian whose Fock matrices it
//! iterates (Hartree–Fock in `qc_hartree_fock`).
//!
//! - [`ScfSystem`] holds what a molecule and a basis determine alone: the one-electron matrices,
//!   the nuclear repulsion, the numbers of electrons and an [`Orthogonalization`], the orthonormal
//!   combinations of the basis functions without the linearly dependent ones, in the blocks of a
//!   point-group symmetry (crate `qc_symmetry`).
//! - [`Orbitals`] are the eigenfunctions of a Fock matrix or another one-electron Hamiltonian,
//!   found per symmetry block and labelled ([`OrbitalLabel`]); the occupied ones give a
//!   [`Density`]. [`ScfSystem::free_atom_levels`] gives those of the atoms on their own.
//! - [`ScfSettings`] hold the initial [`Guess`], the [`Occupation`] of the orbitals, the
//!   [`Convergence`] thresholds and the convergence [`Acceleration`]. Each iteration is recorded as
//!   an [`ScfIteration`].
//! - [`iterate`] carries out the iterations of an [`ScfMethod`], which says how orbitals are filled
//!   and which Fock matrices a density has.
//!
//! All quantities are in Hartree atomic units. Density matrices count electrons, see [`Density`].

mod convergence;
mod density;
mod free_atom;
pub mod input;
mod iterate;
mod occupation;
mod orbitals;
mod orthogonalization;
mod sap;
mod settings;
mod system;

pub use convergence::{
    Convergence,
    ScfIteration,
};
pub use density::Density;
pub use free_atom::AtomicLevel;
pub use iterate::{
    FilledOrbitals,
    Occupied,
    ScfError,
    ScfMethod,
    ScfSolution,
    ScfStep,
    iterate,
};
pub use occupation::{
    Occupation,
    OccupationError,
    Spin,
    SpinOccupation,
};
pub use orbitals::{
    OrbitalLabel,
    Orbitals,
};
pub use orthogonalization::Orthogonalization;
pub use settings::{
    Acceleration,
    Active,
    Damping,
    Guess,
    LevelShift,
    ScfSettings,
};
pub use system::ScfSystem;
