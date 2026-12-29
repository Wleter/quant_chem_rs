//! Point-group symmetry of molecules, used to label orbitals and to diagonalise Fock matrices per
//! symmetry block.
//!
//! - [`Symmetry::detect`] finds the symmetry elements of a molecule in its basis, in the frame the
//!   molecule is given in (it is not reoriented).
//! - [`SymmetryAdaptedBasis`] combines the basis functions into symmetry-adapted ones, grouped in
//!   [`Block`]s with one [`SymmetryLabel`] each. Every operator that commutes with the symmetry
//!   operations, such as the overlap, the core Hamiltonian or a Fock matrix, has no elements
//!   between different blocks.
//!
//! [`Irrep`]s say how symmetries multiply, and so which integrals over several functions vanish.
//!
//! Linear molecules (an atom counts as one) and planar ones are covered so far. Functions of linear
//! molecules are labelled by the angular momentum `Λ` about the axis and, with an inversion
//! centre, by g/u; those of planar molecules as even (a′) or odd (a″) under reflection in the
//! plane (point group Cs).
//!
//! All lengths are in bohr.

mod adapted_basis;
pub mod input;
mod irrep;
mod label;
mod polynomial;
mod shell_functions;
mod symmetry;
#[cfg(test)]
mod test_utils;

pub use adapted_basis::{
    Block,
    SymmetryAdaptedBasis,
};
pub use irrep::Irrep;
pub use label::{
    Component,
    LinearLabel,
    Parity,
    ParseSymmetryLabelError,
    Reflection,
    SymmetryLabel,
};
pub use symmetry::{
    LinearSymmetry,
    PlanarSymmetry,
    Symmetry,
};
