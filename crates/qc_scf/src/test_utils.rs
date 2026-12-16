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

/// Returns the shells of a neutral singlet molecule in the basis set `basis_json`, with all
/// functions of the given kind. `atoms` are symbols and positions in bohr.
pub(crate) fn molecule_shells(atoms: &[(&str, [f64; 3])], basis_json: &str, kind: ShellKind) -> Vec<Shell> {
    let atoms = atoms
        .iter()
        .map(|&(symbol, position)| Atom::new(Element::from_symbol(symbol).unwrap(), position))
        .collect();
    let molecule = Molecule::new(atoms, 0, 1).unwrap();
    let mut basis = BasisSet::from_bse_json(basis_json).unwrap();
    basis.set_kind(kind);
    basis.molecule_shells(&molecule).unwrap()
}
