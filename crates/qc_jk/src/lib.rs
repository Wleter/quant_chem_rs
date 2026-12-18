//! Coulomb and exchange matrices, which make up the two-electron part of a Fock matrix.
//!
//! A [`JkBuilder`] computes them from density matrices, so that code using them doesn't depend on
//! how the electron-repulsion integrals are obtained. [`InCoreJk`] builds them from an
//! [`EriTensor`](qc_integral::EriTensor) held in memory.
//!
//! All quantities are in Hartree atomic units.

mod in_core;
mod jk;
#[cfg(test)]
mod test_utils;

pub use in_core::InCoreJk;
pub use jk::{
    Jk,
    JkBuilder,
    JkRequest,
};
