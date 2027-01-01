//! Coulomb and exchange matrices, which make up the two-electron part of a Fock matrix.
//!
//! A [`JkBuilder`] computes them from density matrices, so that code using them doesn't depend on
//! how the electron-repulsion integrals are obtained:
//!
//! - [`InCoreJk`] uses the integrals themselves, an [`EriTensor`](qc_integral::EriTensor).
//! - [`BlockJk`] uses integrals over symmetry-adapted functions,
//!   [`EriBlocks`](qc_integral::EriBlocks), which are fewer and fast for densities with the
//!   symmetry of the molecule.
//! - [`FactorizedJk`] uses approximate integrals in the form of
//!   [`EriFactors`](qc_integral::EriFactors), which take less memory.
//! - [`FactorizedBlockJk`] combines both, with [`EriFactorBlocks`](qc_integral::EriFactorBlocks).
//!
//! All quantities are in Hartree atomic units.

mod adapted;
mod axial;
mod division;
mod factorized;
mod factorized_blocks;
mod in_core;
mod in_core_blocks;
mod jk;
mod symmetric;
#[cfg(test)]
mod test_utils;

pub use factorized::FactorizedJk;
pub use factorized_blocks::FactorizedBlockJk;
pub use in_core::InCoreJk;
pub use in_core_blocks::BlockJk;
pub use jk::{
    DensityForm,
    Jk,
    JkBuilder,
    JkRequest,
};
