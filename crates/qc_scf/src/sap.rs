//! Data of the superposition-of-atomic-potentials (SAP) guess.
//!
//! An electron of a free atom feels the potential energy `−Z_eff(r)/r`, where the effective charge
//! falls from `Z` at the nucleus to 0 far away, because the other electrons screen the nucleus. The
//! data fit it as `Z_eff(r) = Z + Σ_k c_k erf(√α_k r)`: besides the nucleus, every atom has
//! Gaussian-smeared charges `c_k` with the exponents `α_k`, and `Σ_k c_k = −Z`. See Lehtola,
//! Visscher, Engel, <https://doi.org/10.1063/5.0004046>.

use std::sync::LazyLock;

use qc_basis::BasisSet;
use qc_integral::GaussianCharge;
use qc_molecule::Atom;

/// The non-relativistic fits for the elements 1 to 118, one s shell each. Its exponents and
/// coefficients are the `α_k` and `c_k`, not those of basis functions.
static POTENTIALS: LazyLock<BasisSet> = LazyLock::new(|| {
    BasisSet::from_bse_json(include_str!("../data/sap/sap_helfem_large.json")).expect("the bundled SAP data is valid")
});

/// Returns the charges that screen the nuclei of `atoms` in the superposition of the potentials of
/// the neutral atoms. Ghost atoms have none.
pub(crate) fn screening_charges(atoms: &[Atom]) -> Vec<GaussianCharge> {
    let mut charges = Vec::new();
    for atom in atoms.iter().filter(|atom| !atom.ghost) {
        let shells = POTENTIALS
            .shells(atom.element)
            .expect("the bundled SAP data covers every element");
        for shell in shells {
            for (&exponent, &charge) in shell.exponents().iter().zip(shell.coefficients()) {
                charges.push(GaussianCharge {
                    charge,
                    exponent,
                    position: atom.position,
                });
            }
        }
    }
    charges
}

#[cfg(test)]
mod tests {
    use qc_molecule::Element;
    use qc_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_every_neutral_atom_is_screened_completely() {
        for z in 1..=118 {
            let element = Element::from_atomic_number(z).unwrap();
            let charges = screening_charges(&[Atom::new(element, [0.1, 0.2, 0.3])]);
            let total: f64 = charges.iter().map(|charge| charge.charge).sum();
            assert_approx_eq!(abs => total, -f64::from(z), 1e-10, "Z = {z}");
            assert!(charges.iter().all(|charge| charge.position == [0.1, 0.2, 0.3]));
        }
    }

    #[test]
    fn test_ghost_atoms_have_no_potential() {
        let oxygen = Element::from_symbol("O").unwrap();
        assert!(screening_charges(&[Atom::ghost(oxygen, [0.0; 3])]).is_empty());
    }
}
