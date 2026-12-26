//! Basis sets and molecules for the tests of this and other workspace crates.
//!
//! Available with the `test-utils` feature, meant for `dev-dependencies` only.

use qc_molecule::{
    Atom,
    Element,
    Molecule,
};
use qc_shell::{
    AoBasis,
    ShellKind,
};

use crate::BasisSet;

/// The cc-pVDZ basis set of H and O in Basis Set Exchange JSON.
pub const CC_PVDZ: &str = include_str!("../test_data/cc-pvdz_h_o.json");

/// The cc-pVDZ basis set of H, C, N and O in Basis Set Exchange JSON.
pub const CC_PVDZ_HCNO: &str = include_str!("../test_data/cc-pvdz_h_c_n_o.json");

/// The STO-3G basis set of H and O in Basis Set Exchange JSON.
pub const STO_3G: &str = include_str!("../test_data/sto-3g_h_o.json");

/// The def2-universal-JKFIT auxiliary basis set of H and O in Basis Set Exchange JSON, for density
/// fitting of Coulomb and exchange matrices.
pub const DEF2_UNIVERSAL_JKFIT: &str = include_str!("../test_data/def2-universal-jkfit_h_o.json");

/// Returns the molecule with the given `atoms`, symbols and positions in bohr.
///
/// # Panics
///
/// Panics if a symbol is not an element or the charge and multiplicity don't fit the atoms.
pub fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(symbol, position)| Atom::new(Element::from_symbol(symbol).unwrap(), position))
        .collect();
    Molecule::new(atoms, charge, multiplicity).unwrap()
}

/// Returns the basis of `molecule` from the basis set `basis_json`, with all functions of the given
/// kind.
///
/// # Panics
///
/// Panics if `basis_json` is not a valid basis set or lacks an element of `molecule`.
pub fn ao_basis(molecule: &Molecule, basis_json: &str, kind: ShellKind) -> AoBasis {
    let mut basis = BasisSet::from_bse_json(basis_json).unwrap();
    basis.set_kind(kind);
    basis.ao_basis(molecule).unwrap()
}
