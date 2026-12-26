//! Gaussian basis sets: reading Basis Set Exchange files and the shells they define per element.
//!
//! Basis sets come from user-provided files in the Basis Set Exchange (BSE,
//! <https://www.basissetexchange.org>) "complete" JSON format, the format of the website's
//! "JSON" download and of `basis_set_exchange.get_basis(..., fmt="json")`. [`BasisSet`] holds
//! the [`ContractedShell`]s of each element, with fused (sp) shells and general contractions
//! split into separate contracted shells. Exponents are in bohr⁻² and contraction coefficients
//! refer to normalised primitives, as in the file.
//!
//! Shells of heavy elements are often made for an effective core potential, which replaces their
//! core electrons. [`BasisSet::core_potential`] returns it from the same file.
//!
//! The [`input`] module holds the `basis` section of input files: a BSE file, shells written
//! inline per element, or both. [`BasisSet::ao_basis`] places the shells on the atoms of
//! a molecule, giving the [`AoBasis`](qc_shell::AoBasis) of the calculation. [`BasisSet::autoaux`]
//! generates an auxiliary basis set for density fitting.

mod ao_basis;
mod autoaux;
mod basis_set;
mod bse;
mod core_potential;
pub mod input;
#[cfg(any(test, feature = "test-utils"))]
pub mod test_utils;

pub use ao_basis::AoBasisError;
pub use basis_set::{
    BasisFileError,
    BasisSet,
    BseParseError,
    ContractedShell,
    ElementLookupError,
    ShellDataError,
};
pub use bse::{
    FunctionType,
    PotentialType,
};
pub use core_potential::CorePotentialDataError;
