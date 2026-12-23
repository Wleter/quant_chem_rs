//! Properties of a molecule computed from its one-electron density matrix.
//!
//! The functions take a [`Density`](qc_scf::Density), whichever method it comes from:
//!
//! - [`dipole_moment`]: the electric dipole moment of electrons and nuclei.
//!
//! All quantities are in Hartree atomic units.

mod dipole;

pub use dipole::dipole_moment;
