//! Hartree–Fock for the free atoms that a molecule consists of.

use std::ops::Range;

use qc_core_potential::replaced_shells;
use qc_integral::EriTensor;
use qc_jk::{
    InCoreJk,
    JkBuilder,
};
use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_molecule::{
    Element,
    Molecule,
};
use qc_scf::{
    Convergence,
    Density,
    FilledOrbitals,
    OccupationError,
    Occupied,
    Orbitals,
    ScfError,
    ScfMethod,
    ScfSettings,
    ScfStep,
    ScfSystem,
    iterate,
};
use qc_shell::AoBasis;
use qc_symmetry::Symmetry;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};
use thiserror::Error;

use self::configurations::CONFIGURATIONS;
use crate::rhf::restricted_step;

#[rustfmt::skip]
mod configurations;
// Generated file, kept as written so that regeneration gives no diff.
#[cfg(test)]
#[rustfmt::skip]
mod reference_values;

/// Energies closer than this, relative to their size or in Eₕ if they are small, belong to one
/// level. The energies of a level agree to rounding errors and those of the quadrature of effective
/// core potentials, and different levels of an atom are much further apart.
const LEVEL_WIDTH: f64 = 1e-7;

/// The convergence of the atoms. The errors of the orbitals are linear in the commutator and that
/// of the energy is quadratic, so the commutator decides.
const CONVERGENCE: Convergence = Convergence {
    energy: 1e-7,
    commutator: 1e-8,
    max_iterations: 200,
};

/// The Schwarz threshold of the integrals of an atom in Eₕ.
const SCHWARZ_THRESHOLD: f64 = 1e-12;

/// A free atom in spherically averaged restricted Hartree–Fock theory, see [`free_atom`].
#[derive(Clone, Debug)]
pub struct FreeAtom {
    /// The energy in Eₕ.
    pub energy: f64,
    /// All levels, occupied or not, in ascending energy.
    pub levels: Vec<AtomicLevel>,
}

/// The orbitals of a free atom that have the same energy, for example the three 2p orbitals.
#[derive(Clone, Debug)]
pub struct AtomicLevel {
    /// The energy in Eₕ.
    pub energy: f64,
    /// The coefficients of the `2l + 1` orthonormal orbitals over the functions of the whole basis,
    /// one column each. Only the functions at the atom have coefficients other than zero.
    pub orbitals: Matrix,
}

/// Why the calculation of a free atom gave no result.
#[derive(Debug, PartialEq, Error)]
pub enum FreeAtomError {
    /// It is not known which shells an effective core potential replaces, see [`replaced_shells`].
    #[error(
        "the shells of {element} that an effective core potential for {core_electrons} electrons replaces are not known"
    )]
    UnknownShells { element: Element, core_electrons: u32 },
    /// The basis functions at the atom don't suffice for its occupied shells.
    #[error("the basis set of {element} has too few functions for the occupied shells of the free atom")]
    BasisTooSmall { element: Element },
    /// The electron-repulsion integrals of the atom don't fit in the memory budget.
    #[error(transparent)]
    Memory(#[from] MemoryError),
    /// The iterations gave no solution.
    #[error("no Hartree–Fock solution for the free atom {element}")]
    Scf {
        element: Element,
        #[source]
        source: ScfError,
    },
    /// A matrix could not be diagonalised.
    #[error(transparent)]
    Eigen(#[from] EigenError),
}

/// Computes the atom with index `atom` of `system` as if it were alone and neutral.
///
/// The electrons of the ground configuration are spread evenly over the orbitals of each shell and
/// over both spins, so nitrogen has one electron in every 2p orbital, half of each spin. The atom
/// is then spherical, and its orbitals don't depend on an orientation. With the numbers of
/// electrons `n_i` in the orbitals and `P = Σ_i n_i c_i c_iᵀ`, they solve the equations of
/// restricted Hartree–Fock theory for the Fock matrix `F = h + J[P] − ½K[P]` (Lehtola,
/// <https://doi.org/10.1103/PhysRevA.101.012516>). A single electron repels nothing and has `F = h`.
///
/// Only the basis functions centred at the atom are used, and its effective core potential, if it
/// has one, whose electrons are left out of the configuration. The orbitals are given for the
/// position of the atom in the molecule. The electron-repulsion integrals of the atom are reserved
/// from `budget` during the calculation.
///
/// # Errors
///
/// Returns a [`FreeAtomError`] if the shells that a core potential replaces are not known, if the
/// basis is too small, if the integrals don't fit in the budget, or if the iterations fail.
///
/// # Panics
///
/// Panics if there is no atom `atom` or if it is a ghost.
pub fn free_atom(system: &ScfSystem<'_>, atom: usize, budget: &MemoryBudget) -> Result<FreeAtom, FreeAtomError> {
    let atom = &system.atoms()[atom];
    assert!(!atom.ghost, "a ghost atom has no orbitals");
    let element = atom.element;
    let electrons = configuration(element, atom.core_electrons).ok_or(FreeAtomError::UnknownShells {
        element,
        core_electrons: atom.core_electrons,
    })?;

    let shells = || (0..system.basis().shells().len()).filter(|&i| system.basis().shells()[i].center() == atom.position);
    let functions: Vec<usize> = shells().flat_map(|i| system.basis().functions(i)).collect();
    let basis: AoBasis = shells().map(|i| system.basis().shells()[i].clone()).collect();
    // The orbitals are filled by the configuration, so the multiplicity only has to be possible.
    let multiplicity = 1 + atom.effective_charge() % 2;
    let molecule = Molecule::new(vec![atom.clone()], 0, multiplicity).expect("the atom was valid in the molecule");
    let alone = ScfSystem::new(
        &molecule,
        &basis,
        &system.core_potentials().at(atom.position),
        &Symmetry::None,
        system.overlap_threshold(),
    )?;

    let (energy, orbitals) = if electrons.iter().sum::<u32>() == 1 {
        let orbitals = Orbitals::of(&alone, alone.core_hamiltonian())?;
        let lowest = orbitals.energies().first().copied();
        (lowest.ok_or(FreeAtomError::BasisTooSmall { element })?, orbitals)
    } else {
        let mut jk = InCoreJk::new(EriTensor::compute(&basis, SCHWARZ_THRESHOLD, budget)?);
        let mut method = SphericalAtom {
            system: &alone,
            jk: &mut jk,
            electrons,
        };
        let settings: ScfSettings = ScfSettings::new(CONVERGENCE);
        let mut solution = iterate(&alone, &mut method, &settings).map_err(|source| match source {
            ScfError::Occupation(_) => FreeAtomError::BasisTooSmall { element },
            source => FreeAtomError::Scf { element, source },
        })?;
        (solution.energy, solution.orbitals.remove(0))
    };

    let levels = level_ranges(orbitals.energies()).map(|range| {
        let mut coefficients = Matrix::zeros(system.n_functions(), range.len());
        for (column, orbital) in range.clone().enumerate() {
            for (own, &function) in functions.iter().enumerate() {
                coefficients[(function, column)] = orbitals.coefficients()[(own, orbital)];
            }
        }
        AtomicLevel {
            energy: orbitals.energies()[range.start],
            orbitals: coefficients,
        }
    });
    Ok(FreeAtom {
        energy,
        levels: levels.collect(),
    })
}

/// Returns the numbers of s, p, d and f electrons of the neutral atom without `core_electrons`
/// replaced ones, or `None` if it is not known from which shells these are.
fn configuration(element: Element, core_electrons: u32) -> Option<[u32; 4]> {
    let mut electrons = CONFIGURATIONS[usize::from(element.atomic_number()) - 1];
    for (l, (left, shells)) in electrons.iter_mut().zip(replaced_shells(core_electrons)?).enumerate() {
        *left = left.checked_sub(shell_capacity(l) * shells as u32)?;
    }
    Some(electrons)
}

/// Returns the number of electrons in a full shell of angular momentum `l`.
fn shell_capacity(l: usize) -> u32 {
    2 * (2 * l as u32 + 1)
}

/// Returns the ranges of equal `energies`, which are in ascending order.
fn level_ranges(energies: &[f64]) -> impl Iterator<Item = Range<usize>> {
    let mut start = 0;
    energies
        .chunk_by(|a, b| b - a <= LEVEL_WIDTH * a.abs().max(1.0))
        .map(move |level| {
            let range = start..start + level.len();
            start = range.end;
            range
        })
}

/// Spherically averaged restricted Hartree–Fock for an atom as an [`ScfMethod`].
struct SphericalAtom<'a> {
    system: &'a ScfSystem<'a>,
    jk: &'a mut dyn JkBuilder,
    /// The numbers of s, p, d and f electrons.
    electrons: [u32; 4],
}

impl ScfMethod for SphericalAtom<'_> {
    fn n_sets(&self) -> usize {
        1
    }

    /// Fills the lowest levels of each angular momentum `l`, which have `2l + 1` orbitals.
    fn occupy(&self, orbitals: &[Orbitals]) -> Result<Occupied, OccupationError> {
        let orbitals = &orbitals[0];
        let mut left = self.electrons;
        let mut occupied = Vec::new();
        // The square roots of the numbers of electrons of each spin in the occupied orbitals.
        let mut factors = Vec::new();
        for range in level_ranges(orbitals.energies()) {
            let Some((l, left)) = left.iter_mut().enumerate().find(|(l, _)| 2 * l + 1 == range.len()) else {
                continue;
            };
            let electrons = (*left).min(shell_capacity(l));
            if electrons > 0 {
                *left -= electrons;
                factors.resize(
                    factors.len() + range.len(),
                    (f64::from(electrons) / f64::from(shell_capacity(l))).sqrt(),
                );
                occupied.extend(range);
            }
        }
        let missing: u32 = left.iter().sum();
        if missing > 0 {
            let required = self.electrons.iter().sum::<u32>();
            return Err(OccupationError::WrongTotal {
                given: (required - missing) as usize,
                required: required as usize,
            });
        }
        let mut scaled = orbitals.coefficients_of(&occupied);
        let n_functions = scaled.nrows();
        for (column, factor) in scaled.as_mut_slice().chunks_exact_mut(n_functions).zip(&factors) {
            column.iter_mut().for_each(|c| *c *= factor);
        }
        Ok(Occupied {
            // Partly filled shells count as full here, which only matters for a level shift.
            orbitals: vec![FilledOrbitals::all_full(occupied)],
            density: Density::closed_shell(scaled.as_ref()),
        })
    }

    fn evaluate(&mut self, density: &Density) -> ScfStep {
        restricted_step(self.system, self.jk, density.alpha())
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
    use qc_molecule::Atom;
    use qc_operator::CorePotentials;
    use qc_shell::ShellKind;
    use qc_utils::assert_approx_eq;

    use super::reference_values::ATOMS;
    use super::*;

    const DEF2_SVP_HE_RB: &str = include_str!("../../qc_basis/test_data/def2-svp_he_rb.json");

    /// The energies of a free atom in Eₕ.
    pub(super) struct AtomReference {
        pub(super) symbol: &'static str,
        pub(super) basis_json: &'static str,
        pub(super) energy: f64,
        /// In ascending order, one energy per level.
        pub(super) occupied_levels: &'static [f64],
    }

    /// Calls `test` with the system of `atoms` and the effective core potentials of the basis set.
    fn with_system<T>(
        atoms: &[(&str, [f64; 3])],
        basis_json: &str,
        kind: ShellKind,
        test: impl FnOnce(&ScfSystem<'_>) -> T,
    ) -> T {
        let mut basis_set = BasisSet::from_bse_json(basis_json).unwrap();
        basis_set.set_kind(kind);
        let electrons = |(symbol, _): &(&str, [f64; 3])| u32::from(Element::from_symbol(symbol).unwrap().atomic_number());
        let multiplicity = 1 + atoms.iter().map(electrons).sum::<u32>() % 2;
        let molecule = molecule(atoms, 0, multiplicity)
            .with_core_electrons(|element| basis_set.core_electrons(element))
            .unwrap();
        let basis = basis_set.ao_basis(&molecule).unwrap();
        let potentials = CorePotentials::new(&molecule, |element| basis_set.core_potential(element)).unwrap();
        test(&ScfSystem::new(&molecule, &basis, &potentials, &Symmetry::None, 1e-8).unwrap())
    }

    fn solve(system: &ScfSystem<'_>, atom: usize) -> FreeAtom {
        free_atom(system, atom, &MemoryBudget::unlimited()).unwrap()
    }

    fn degeneracies(levels: &[AtomicLevel]) -> Vec<usize> {
        levels.iter().map(|level| level.orbitals.ncols()).collect()
    }

    #[test]
    fn test_atoms_vs_pyscf() {
        for reference in ATOMS {
            let symbol = reference.symbol;
            let atom = with_system(&[(symbol, [0.0; 3])], reference.basis_json, ShellKind::Spherical, |system| {
                solve(system, 0)
            });
            // Rounding errors grow with the energy, 1.3e4 Eₕ for Yb.
            let tolerance = 1e-9_f64.max(1e-12 * reference.energy.abs());
            assert_approx_eq!(abs => atom.energy, reference.energy, tolerance, "{symbol}");
            // Empty levels can lie between the occupied ones: Yb has 5d below 6s in this basis.
            for &expected in reference.occupied_levels {
                let distance = |level: &&AtomicLevel| (level.energy - expected).abs();
                let nearest = atom.levels.iter().min_by(|a, b| distance(a).total_cmp(&distance(b)));
                assert_approx_eq!(abs => nearest.unwrap().energy, expected, 1e-6, "{symbol}");
            }
        }
    }

    #[test]
    fn test_atom_in_a_molecule() {
        let water = [
            ("H", [1.638, 1.1365, 0.0]),
            ("O", [0.0, -0.1432, 0.0]),
            ("H", [-1.638, 1.1365, 0.0]),
        ];
        let [spherical, cartesian] = [ShellKind::Spherical, ShellKind::Cartesian].map(|kind| {
            let in_molecule = with_system(&water, CC_PVDZ, kind, |system| {
                let atom = solve(system, 1);
                // 1s, 2s, 2p and at least one 3d level; Cartesian d functions contain another s.
                assert_eq!(degeneracies(&atom.levels)[..3], [1, 1, 3], "{kind:?}");
                assert!(degeneracies(&atom.levels).contains(&5), "{kind:?}");
                // Orthonormal in the overlap of the molecule, and with functions of oxygen only.
                for AtomicLevel { orbitals: c, .. } in &atom.levels {
                    let n = c.ncols();
                    let product = c.transpose() * system.overlap() * c;
                    assert_approx_eq!(abs mat => product, Matrix::identity(n), 1e-12, "{kind:?}");
                    assert!((0..5).all(|mu| (0..n).all(|i| c[(mu, i)] == 0.0)), "{kind:?}");
                }
                atom
            });
            let alone = with_system(&water[1..2], CC_PVDZ, kind, |system| solve(system, 0));
            assert_approx_eq!(abs => in_molecule.energy, alone.energy, 1e-10, "{kind:?}");
            alone
        });
        // The Cartesian functions contain the spherical ones.
        assert!(cartesian.energy <= spherical.energy + 1e-10);
        assert_approx_eq!(abs => cartesian.energy, spherical.energy, 1e-2);
    }

    #[test]
    fn test_core_potential_of_another_atom_is_left_out() {
        let atoms = [("Rb", [0.0; 3]), ("Rb", [0.0, 0.0, 5.0])];
        let [alone, in_pair] = [&atoms[..1], &atoms[..]].map(|atoms| {
            with_system(atoms, DEF2_SVP_HE_RB, ShellKind::Spherical, |system| {
                solve(system, atoms.len() - 1)
            })
        });
        // 4s, 4p, 5s.
        assert_eq!(degeneracies(&alone.levels)[..3], [1, 3, 1]);
        assert_eq!(degeneracies(&alone.levels), degeneracies(&in_pair.levels));
        assert_approx_eq!(abs => in_pair.energy, alone.energy, 1e-9);
    }

    #[test]
    fn test_configurations() {
        let configuration = |symbol, core| configuration(Element::from_symbol(symbol).unwrap(), core);
        assert_eq!(configuration("O", 0), Some([4, 4, 0, 0]));
        assert_eq!(configuration("Rb", 28), Some([3, 6, 0, 0]));
        assert_eq!(configuration("Rb", 36), Some([1, 0, 0, 0]));
        // The potential replaces 4f, but not 5s and 5p.
        assert_eq!(configuration("Au", 60).unwrap().iter().sum::<u32>(), 19);
        assert_eq!(configuration("Au", 60).unwrap()[1], 6);
        // An unknown number, and shells that the atom doesn't have.
        assert_eq!(configuration("Fe", 16), None);
        assert_eq!(configuration("Ca", 28), None);
    }

    #[test]
    fn test_errors() {
        let oxygen = molecule(&[("O", [0.0; 3])], 0, 3);
        let error = |basis: &AoBasis, budget| {
            let system = ScfSystem::new(&oxygen, basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
            free_atom(&system, 0, &budget).unwrap_err()
        };
        let basis = ao_basis(&oxygen, CC_PVDZ, ShellKind::Spherical);
        let s_only: AoBasis = basis.shells().iter().filter(|shell| shell.l() == 0).cloned().collect();
        let element = Element::from_symbol("O").unwrap();
        assert_eq!(
            error(&s_only, MemoryBudget::unlimited()),
            FreeAtomError::BasisTooSmall { element }
        );
        assert!(matches!(
            error(&basis, MemoryBudget::new(1000)),
            FreeAtomError::Memory(MemoryError::ExceedsBudget { .. })
        ));
    }

    #[test]
    #[should_panic(expected = "a ghost atom has no orbitals")]
    fn test_ghost_panics() {
        let [helium, hydrogen] = ["He", "H"].map(|symbol| Element::from_symbol(symbol).unwrap());
        let atoms = vec![Atom::new(helium, [0.0; 3]), Atom::ghost(hydrogen, [0.0, 0.0, 2.0])];
        let molecule = Molecule::new(atoms, 0, 1).unwrap();
        let basis = AoBasis::new(Vec::new());
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
        let _ = free_atom(&system, 1, &MemoryBudget::unlimited());
    }
}
