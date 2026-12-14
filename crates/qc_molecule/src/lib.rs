//! Molecules for electronic-structure calculations: elements, atoms (including ghost atoms),
//! charge, spin multiplicity and the nuclear repulsion energy.
//!
//! Everything here is in Hartree atomic units: positions in bohr, energies in Eₕ.

mod element;
mod molecule;

pub use element::{
    Element,
    UnknownElementError,
};
pub use molecule::{
    Atom,
    Molecule,
    MoleculeError,
};
