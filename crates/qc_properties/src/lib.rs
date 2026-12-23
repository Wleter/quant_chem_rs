//! Properties of a molecule computed from its one-electron density matrix.
//!
//! The functions take a [`Density`](qc_scf::Density), whichever method it comes from:
//!
//! - [`dipole_moment`]: the electric dipole moment of electrons and nuclei.
//! - [`mulliken_charges`] and [`lowdin_charges`]: charges of the atoms, from two ways to share the
//!   electrons among them.
//!
//! All quantities are in Hartree atomic units.

mod charges;
mod dipole;

pub use charges::{
    lowdin_charges,
    mulliken_charges,
};
pub use dipole::dipole_moment;

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod test_utils;
