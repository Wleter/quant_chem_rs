//! The orbitals of the free atoms that a molecule consists of.

use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_molecule::{
    Atom,
    Molecule,
};
use qc_shell::AoBasis;
use qc_symmetry::Symmetry;

use crate::{
    Orbitals,
    ScfSystem,
};

/// Energies closer than this, relative to their size or in Eₕ if they are small, belong to one
/// level. The energies of a level agree to rounding errors and those of the quadrature of effective
/// core potentials, and different levels of an atom are much further apart.
const LEVEL_WIDTH: f64 = 1e-6;

/// The orbitals of a free atom that have the same energy, for example the three 2p orbitals.
#[derive(Clone, Debug)]
pub struct AtomicLevel {
    /// The energy in Eₕ.
    pub energy: f64,
    /// The coefficients of the `2l + 1` orthonormal orbitals over the functions of the whole basis,
    /// one column each. Only the functions at the atom have coefficients other than zero.
    pub orbitals: Matrix,
}

impl ScfSystem<'_> {
    /// Computes the orbitals of the atom with index `atom` as if it were alone and neutral, in
    /// ascending energy and grouped by level.
    ///
    /// They are the orbitals of the atom's own [`sap_hamiltonian`](Self::sap_hamiltonian), with its
    /// effective core potential if it has one, in the basis functions centred at the atom. A level
    /// of the angular momentum `l` has `2l + 1` orbitals.
    ///
    /// # Errors
    ///
    /// Returns an [`EigenError`] if a matrix cannot be diagonalised.
    ///
    /// # Panics
    ///
    /// Panics if there is no atom `atom` or if it is a ghost.
    pub fn free_atom_levels(&self, atom: usize) -> Result<Vec<AtomicLevel>, EigenError> {
        let atom: &Atom = &self.atoms()[atom];
        assert!(!atom.ghost, "a ghost atom has no orbitals");
        let shells = || (0..self.basis().shells().len()).filter(|&i| self.basis().shells()[i].center() == atom.position);
        let functions: Vec<usize> = shells().flat_map(|i| self.basis().functions(i)).collect();
        let basis: AoBasis = shells().map(|i| self.basis().shells()[i].clone()).collect();

        // The Hamiltonian doesn't depend on the multiplicity, which only has to be a possible one.
        let multiplicity = 1 + atom.effective_charge() % 2;
        let molecule = Molecule::new(vec![atom.clone()], 0, multiplicity).expect("the atom was valid in the molecule");
        let system = ScfSystem::new(
            &molecule,
            &basis,
            &self.core_potentials().at(atom.position),
            &Symmetry::None,
            self.overlap_threshold(),
        )?;
        let orbitals = Orbitals::of(&system, &system.sap_hamiltonian())?;

        let energies = orbitals.energies();
        let same_level = |a: &f64, b: &f64| b - a <= LEVEL_WIDTH * a.abs().max(1.0);
        let mut start = 0;
        let levels = energies.chunk_by(same_level).map(|level| {
            let mut coefficients = Matrix::zeros(self.n_functions(), level.len());
            for column in 0..level.len() {
                for (own, &function) in functions.iter().enumerate() {
                    coefficients[(function, column)] = orbitals.coefficients()[(own, start + column)];
                }
            }
            start += level.len();
            AtomicLevel {
                energy: level[0],
                orbitals: coefficients,
            }
        });
        Ok(levels.collect())
    }
}

#[cfg(test)]
mod tests {
    use qc_basis::BasisSet;
    use qc_basis::test_utils::{
        CC_PVDZ,
        ao_basis,
        molecule,
    };
    use qc_molecule::Element;
    use qc_operator::CorePotentials;
    use qc_shell::ShellKind;
    use qc_utils::assert_approx_eq;

    use super::*;

    const DEF2_SVP_HE_RB: &str = include_str!("../../qc_basis/test_data/def2-svp_he_rb.json");

    fn degeneracies(levels: &[AtomicLevel]) -> Vec<usize> {
        levels.iter().map(|level| level.orbitals.ncols()).collect()
    }

    #[test]
    fn test_levels_of_an_atom_in_a_molecule() {
        let atoms = [
            ("H", [1.638, 1.1365, 0.0]),
            ("O", [0.0, -0.1432, 0.0]),
            ("H", [-1.638, 1.1365, 0.0]),
        ];
        let water = molecule(&atoms, 0, 1);
        let oxygen = molecule(&atoms[1..2], 0, 3);
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            let basis = ao_basis(&water, CC_PVDZ, kind);
            let system = ScfSystem::new(&water, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
            let levels = system.free_atom_levels(1).unwrap();
            // 1s, 2s, 2p; 3p, 3s and 3d follow, and Cartesian d functions contain another s.
            assert_eq!(degeneracies(&levels)[..3], [1, 1, 3], "{kind:?}");
            assert!(degeneracies(&levels).contains(&5), "{kind:?}");

            // Orthonormal in the overlap of the molecule, and with functions of oxygen only.
            for level in &levels {
                let c = &level.orbitals;
                let n = c.ncols();
                let product = c.transpose() * system.overlap() * c;
                assert_approx_eq!(abs mat => product, Matrix::identity(n), 1e-12, "{kind:?}");
                assert!((0..5).all(|mu| (0..n).all(|i| c[(mu, i)] == 0.0)), "{kind:?}");
            }

            // The energies are those of a calculation of the atom alone.
            let basis = ao_basis(&oxygen, CC_PVDZ, kind);
            let alone = ScfSystem::new(&oxygen, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
            let orbitals = Orbitals::of(&alone, &alone.sap_hamiltonian()).unwrap();
            let energies = levels.iter().flat_map(|level| vec![level.energy; level.orbitals.ncols()]);
            for (computed, expected) in energies.zip(orbitals.energies()) {
                assert_approx_eq!(abs => computed, *expected, 1e-10, "{kind:?}");
            }
        }
    }

    #[test]
    fn test_levels_with_core_potential() {
        // The potential of one Rb atom must not act on the other one.
        let basis_set = BasisSet::from_bse_json(DEF2_SVP_HE_RB).unwrap();
        let atoms = [("Rb", [0.0; 3]), ("Rb", [0.0, 0.0, 5.0])];
        let levels = [&atoms[..1], &atoms[..]].map(|atoms| {
            let multiplicity = 1 + atoms.len() as u32 % 2;
            let molecule = molecule(atoms, 0, multiplicity)
                .with_core_electrons(|element| basis_set.core_electrons(element))
                .unwrap();
            let basis = basis_set.ao_basis(&molecule).unwrap();
            let potentials = CorePotentials::new(&molecule, |element| basis_set.core_potential(element)).unwrap();
            let system = ScfSystem::new(&molecule, &basis, &potentials, &Symmetry::None, 1e-8).unwrap();
            system.free_atom_levels(atoms.len() - 1).unwrap()
        });
        // 4s, 4p, 5s.
        assert_eq!(degeneracies(&levels[0])[..3], [1, 3, 1]);
        assert_eq!(degeneracies(&levels[0]), degeneracies(&levels[1]));
        for (alone, in_pair) in levels[0].iter().zip(&levels[1]) {
            assert_approx_eq!(abs => in_pair.energy, alone.energy, 1e-9);
        }
    }

    #[test]
    #[should_panic(expected = "a ghost atom has no orbitals")]
    fn test_ghost_panics() {
        let [helium, hydrogen] = ["He", "H"].map(|symbol| Element::from_symbol(symbol).unwrap());
        let atoms = vec![Atom::new(helium, [0.0; 3]), Atom::ghost(hydrogen, [0.0, 0.0, 2.0])];
        let molecule = Molecule::new(atoms, 0, 1).unwrap();
        let basis = AoBasis::new(Vec::new());
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
        let _ = system.free_atom_levels(1);
    }
}
