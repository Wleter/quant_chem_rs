//! Data of the superposition-of-atomic-potentials (SAP) guess.
//!
//! An electron of a free atom feels the potential energy `−Z_eff(r)/r`, where the effective charge
//! falls from `Z` at the nucleus to 0 far away, because the other electrons screen the nucleus. The
//! data fit it as `Z_eff(r) = Z + Σ_k c_k erf(√α_k r)`: besides the nucleus, every atom has
//! Gaussian-smeared charges `c_k` with the exponents `α_k`, and `Σ_k c_k = −Z`. See Lehtola,
//! Visscher, Engel, <https://doi.org/10.1063/5.0004046>.

use std::sync::LazyLock;

use qc_basis::BasisSet;
use qc_molecule::{
    Atom,
    Element,
};
use qc_operator::{
    Potential,
    smeared_inverse_distance,
};

/// The non-relativistic fits for the elements 1 to 118, one s shell each. Its exponents and
/// coefficients are the `α_k` and `c_k`, not those of basis functions.
static POTENTIALS: LazyLock<BasisSet> = LazyLock::new(|| {
    BasisSet::from_bse_json(include_str!("../data/sap/sap_helfem_large.json")).expect("the bundled SAP data is valid")
});

/// Returns the potential `−Σ_k c_k erf(√α_k r)/r` of an electron, summed over `atoms`, by which the
/// other electrons screen the nuclei. Ghost atoms have none.
pub(crate) fn screening_potential(atoms: &[Atom]) -> Potential {
    atoms
        .iter()
        .filter(|atom| !atom.ghost)
        .flat_map(|atom| {
            screening_charges(atom.element)
                .map(|(charge, exponent)| -charge * smeared_inverse_distance(atom.position, exponent))
        })
        .sum()
}

/// Returns the charges `c_k` and exponents `α_k` of an element.
fn screening_charges(element: Element) -> impl Iterator<Item = (f64, f64)> {
    let shells = POTENTIALS.shells(element).expect("the bundled SAP data covers every element");
    shells.iter().flat_map(|shell| {
        let exponents = shell.exponents().iter().copied();
        shell.coefficients().iter().copied().zip(exponents)
    })
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_every_neutral_atom_is_screened_completely() {
        for z in 1..=118 {
            let element = Element::from_atomic_number(z).unwrap();
            let total: f64 = screening_charges(element).map(|(charge, _)| charge).sum();
            assert_approx_eq!(abs => total, -f64::from(z), 1e-10, "Z = {z}");
        }
    }

    #[test]
    fn test_ghost_atoms_have_no_potential() {
        let oxygen = Element::from_symbol("O").unwrap();
        assert_eq!(screening_potential(&[Atom::ghost(oxygen, [0.0; 3])]), Potential::default());
    }
}
