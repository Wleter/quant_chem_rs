//! Molecules and basis sets shared by the tests.

use qc_basis::BasisSet;
use qc_integral::{
    Shell,
    ShellKind,
};
use qc_molecule::{
    Atom,
    Element,
    Molecule,
};

/// The cc-pVDZ basis set of H and O in Basis Set Exchange JSON.
pub(crate) const CC_PVDZ: &str = include_str!("../../qc_basis/test_data/cc-pvdz_h_o.json");

/// The STO-3G basis set of H and O in Basis Set Exchange JSON.
pub(crate) const STO_3G: &str = include_str!("../../qc_basis/test_data/sto-3g_h_o.json");

/// Returns the molecule with the given `atoms`, symbols and positions in bohr.
pub(crate) fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(symbol, position)| Atom::new(Element::from_symbol(symbol).unwrap(), position))
        .collect();
    Molecule::new(atoms, charge, multiplicity).unwrap()
}

/// Returns the shells of `molecule` in the basis set `basis_json`, with all functions of the given
/// kind.
pub(crate) fn molecule_shells(molecule: &Molecule, basis_json: &str, kind: ShellKind) -> Vec<Shell> {
    let mut basis = BasisSet::from_bse_json(basis_json).unwrap();
    basis.set_kind(kind);
    basis.molecule_shells(molecule).unwrap()
}
