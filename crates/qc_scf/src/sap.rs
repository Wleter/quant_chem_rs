//! Data of the superposition-of-atomic-potentials (SAP) guess.
//!
//! An electron of a free atom feels the potential energy `−Z_eff(r)/r`, where the effective charge
//! falls from `Z` at the nucleus to 0 far away, because the other electrons screen the nucleus. The
//! data fit it as `Z_eff(r) = Z + Σ_k c_k erf(√α_k r)`: besides the nucleus, every atom has
//! Gaussian-smeared charges `c_k` with the exponents `α_k`, and `Σ_k c_k = −Z`. See Lehtola,
//! Visscher, Engel, <https://doi.org/10.1063/5.0004046>.
//!
//! An effective core potential contains the screening by the electrons it replaces, and the nucleus
//! has the charge `Z − N_core` only. The core electrons are the innermost ones, so their part of
//! the screening is approximated by the tightest of the charges, up to a total of `−N_core`, and
//! left out. The rest sums to `−(Z − N_core)`, which leaves the atom neutral. The charges are terms
//! of a fit with both signs, not shells, so this is an estimate, good enough to start from.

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
/// other electrons screen the nuclei, without the electrons that effective core potentials replace.
/// Ghost atoms have none.
pub(crate) fn screening_potential(atoms: &[Atom]) -> Potential {
    atoms
        .iter()
        .filter(|atom| !atom.ghost)
        .flat_map(|atom| {
            screening_charges(atom.element, atom.core_electrons)
                .into_iter()
                .map(|(charge, exponent)| -charge * smeared_inverse_distance(atom.position, exponent))
        })
        .sum()
}

/// Returns the charges `c_k` and exponents `α_k` of an element, without the tightest charges that
/// sum to `−core_electrons`. The charge at which the sum is reached is left out in part.
fn screening_charges(element: Element, core_electrons: u32) -> Vec<(f64, f64)> {
    let shells = POTENTIALS.shells(element).expect("the bundled SAP data covers every element");
    let mut charges: Vec<(f64, f64)> = shells
        .iter()
        .flat_map(|shell| {
            let exponents = shell.exponents().iter().copied();
            shell.coefficients().iter().copied().zip(exponents)
        })
        .collect();
    if core_electrons == 0 {
        return charges;
    }
    charges.sort_by(|(_, a), (_, b)| b.total_cmp(a));
    // What is left of the core's charge after each of the tightest charges.
    let mut remainder = f64::from(core_electrons);
    let last = charges
        .iter()
        .position(|(charge, _)| {
            remainder += charge;
            remainder <= 0.0
        })
        .expect("the core has fewer electrons than the atom");
    charges[last].0 = remainder;
    charges.split_off(last)
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_every_neutral_atom_is_screened_completely() {
        for z in 1..=118 {
            let element = Element::from_atomic_number(z).unwrap();
            let total: f64 = screening_charges(element, 0).iter().map(|(charge, _)| charge).sum();
            assert_approx_eq!(abs => total, -f64::from(z), 1e-10, "Z = {z}");
        }
    }

    #[test]
    fn test_screening_without_core_electrons() {
        for (symbol, core_electrons) in [("Rb", 28), ("I", 28), ("I", 46), ("Au", 60), ("Xe", 28), ("Li", 2)] {
            let element = Element::from_symbol(symbol).unwrap();
            let all = screening_charges(element, 0);
            let outer = screening_charges(element, core_electrons);
            let total: f64 = outer.iter().map(|(charge, _)| charge).sum();
            let expected = f64::from(core_electrons) - f64::from(element.atomic_number());
            assert_approx_eq!(abs => total, expected, 1e-10, "{symbol}");

            // The most diffuse charges are kept as they are, the next one in part.
            let (&(partial, exponent), kept) = outer.split_first().unwrap();
            assert!(
                kept.iter().all(|charge| all.contains(charge) && charge.1 < exponent),
                "{symbol}"
            );
            assert_eq!(
                all.iter().filter(|(_, other)| *other < exponent).count(),
                kept.len(),
                "{symbol}"
            );
            let &(whole, _) = all.iter().find(|(_, other)| *other == exponent).unwrap();
            assert!(whole <= partial && partial <= 0.0, "{symbol}: {partial} of {whole}");
        }
    }

    #[test]
    fn test_ghost_atoms_have_no_potential() {
        let oxygen = Element::from_symbol("O").unwrap();
        assert_eq!(screening_potential(&[Atom::ghost(oxygen, [0.0; 3])]), Potential::default());
    }
}
