//! Gaussian basis sets: reading Basis Set Exchange files and the shells they define per element.
//!
//! Basis sets come from user-provided files in the Basis Set Exchange (BSE,
//! <https://www.basissetexchange.org>) "complete" JSON format, the format of the website's
//! "JSON" download and of `basis_set_exchange.get_basis(..., fmt="json")`. [`BasisSet`] holds
//! the [`ContractedShell`]s of each element, with fused (sp) shells and general contractions
//! split into separate contracted shells. Exponents are in bohr⁻² and contraction coefficients
//! refer to normalised primitives, as in the file.
//!
//! The [`input`] module holds the `basis` section of input files: a BSE file, shells written
//! inline per element, or both. [`BasisSet::molecule_shells`] places the shells on the atoms of
//! a molecule, giving the [`qc_integral::Shell`]s of the calculation in AO order.

mod basis_set;
mod bse;
pub mod input;
mod molecule_shells;

pub use basis_set::{
    BasisFileError,
    BasisSet,
    BseParseError,
    ContractedShell,
    ElementLookupError,
    ShellDataError,
};
pub use bse::FunctionType;
pub use molecule_shells::MoleculeShellsError;
