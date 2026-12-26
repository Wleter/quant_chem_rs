//! Coulomb and exchange matrices, which make up the two-electron part of a Fock matrix.
//!
//! A [`JkBuilder`] computes them from density matrices, so that code using them doesn't depend on
//! how the electron-repulsion integrals are obtained:
//!
//! - [`InCoreJk`] uses the integrals themselves, an [`EriTensor`](qc_integral::EriTensor).
//! - [`FactorizedJk`] uses approximate integrals in the form of
//!   [`EriFactors`](qc_integral::EriFactors), which take less memory.
//!
//! All quantities are in Hartree atomic units.

mod factorized;
mod in_core;
mod jk;
mod symmetric;
#[cfg(test)]
mod test_utils;

pub use factorized::FactorizedJk;
pub use in_core::InCoreJk;
pub use jk::{
    Jk,
    JkBuilder,
    JkRequest,
};
