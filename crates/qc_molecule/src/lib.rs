//! Molecules for electronic-structure calculations: elements, atoms (including ghost atoms),
//! charge, spin multiplicity and the nuclear repulsion energy.
//!
//! Everything here is in Hartree atomic units: positions in bohr, energies in Eₕ. Input files
//! give geometries with an explicit unit, see [`input`], or as `.xyz` files, see [`xyz`].

mod element;
pub mod input;
mod molecule;
pub mod xyz;

pub use element::{
    Element,
    UnknownElementError,
};
pub use molecule::{
    Atom,
    Molecule,
    MoleculeError,
};
