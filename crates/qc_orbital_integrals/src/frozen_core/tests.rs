use std::collections::BTreeSet;

use qc_basis::BasisSet;
use qc_basis::test_utils::{
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    RohfSettings,
    rohf,
};
use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
    EriTensor,
};
use qc_jk::InCoreJk;
use qc_molecule::Molecule;
use qc_operator::{
    CorePotentials,
    OperatorMatrix,
    overlap,
};
use qc_parallel::Threads;
use qc_scf::Convergence;
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::{
    Parity,
    Symmetry,
    SymmetryLabel,
};
use qc_utils::assert_approx_eq;

use super::*;
use crate::BlockSource;

const CC_PVDZ_H_HE: &str = include_str!("../../../qc_basis/test_data/cc-pvdz_h_he.json");
const CC_PVDZ_HCNO: &str = include_str!("../../../qc_basis/test_data/cc-pvdz_h_c_n_o.json");
const DEF2_SVP_HE_RB: &str = include_str!("../../../qc_basis/test_data/def2-svp_he_rb.json");
/// All-electron basis sets.
const X2C_SVPALL_K_FE_YB: &str = include_str!("../../../qc_basis/test_data/x2c-svpall_k_fe_yb.json");

const CO: [(&str, [f64; 3]); 2] = [("C", [0.0; 3]), ("O", [0.0, 0.0, 2.132])];

fn element(symbol: &str) -> Element {
    Element::from_symbol(symbol).unwrap()
}

fn per_element<const N: usize>(numbers: [(&str, usize); N]) -> CoreSelection {
    CoreSelection::PerElement(numbers.map(|(symbol, n)| (element(symbol), n)).into())
}

/// Calls `test` with the system of `molecule` and the effective core potentials of its basis set,
/// without symmetry.
fn with_system<T>(molecule: Molecule, basis_json: &str, test: impl FnOnce(&ScfSystem<'_>) -> T) -> T {
    with_symmetry(molecule, basis_json, |_, _| Symmetry::None, test)
}

/// As [`with_system`], with the symmetry that `symmetry` returns.
fn with_symmetry<T>(
    molecule: Molecule,
    basis_json: &str,
    symmetry: impl FnOnce(&Molecule, &AoBasis) -> Symmetry,
    test: impl FnOnce(&ScfSystem<'_>) -> T,
) -> T {
    let basis_set = BasisSet::from_bse_json(basis_json).unwrap();
    let molecule = molecule
        .with_core_electrons(|element| basis_set.core_electrons(element))
        .unwrap();
    let basis = basis_set.ao_basis(&molecule).unwrap();
    let potentials = CorePotentials::new(&molecule, |element| basis_set.core_potential(element)).unwrap();
    test(&ScfSystem::new(&molecule, &basis, &potentials, &symmetry(&molecule, &basis), 1e-8).unwrap())
}

/// The error of the core `selection` in a molecule.
fn selection_error(molecule: Molecule, basis_json: &str, selection: &CoreSelection) -> FrozenCoreError {
    with_system(molecule, basis_json, |system| {
        FrozenCore::new(system, selection, CoreSeparation::Canonical, &MemoryBudget::unlimited()).unwrap_err()
    })
}

#[test]
fn test_names_in_input() {
    for (separation, name) in [
        (CoreSeparation::Canonical, "\"canonical\""),
        (CoreSeparation::Rotated, "\"rotated\""),
    ] {
        assert_eq!(serde_json::to_string(&separation).unwrap(), name);
        assert_eq!(serde_json::from_str::<CoreSeparation>(name).unwrap(), separation);
    }
    assert_eq!(CoreSeparation::default(), CoreSeparation::Canonical,);
}

#[test]
fn test_standard_core() {
    // Both sides of every step of the table, and common effective core potentials.
    for (symbol, core_electrons, expected) in [
        ("H", 0, 0),
        ("Be", 0, 0),
        ("Be", 2, 0),
        ("B", 0, 1),
        ("Mg", 0, 1),
        ("Al", 0, 5),
        ("Al", 10, 0),
        ("Ca", 0, 5),
        ("Sc", 0, 9),
        ("Sc", 10, 4),
        ("Kr", 0, 9),
        ("Br", 28, 0),
        ("Rb", 0, 14),
        ("Rb", 28, 0),
        ("Sr", 0, 14),
        ("Y", 0, 18),
        ("Y", 28, 4),
        ("I", 46, 0),
        ("Xe", 0, 18),
        ("Cs", 0, 23),
        ("Cs", 46, 0),
        ("Ba", 0, 23),
        ("La", 0, 27),
        // The potential replaces 4f, which is no shell of xenon, and leaves 5s and 5p.
        ("Au", 60, 4),
        ("Pb", 78, 0),
        ("Rn", 0, 27),
        ("Fr", 0, 39),
        ("Ra", 78, 0),
        ("Ac", 0, 43),
        ("Og", 0, 43),
    ] {
        let mut atom = Atom::new(element(symbol), [0.0; 3]);
        atom.core_electrons = core_electrons;
        let n = CoreSelection::Standard.n_orbitals(&[atom]);
        assert_eq!(n, Ok(expected), "{symbol} with {core_electrons} replaced electrons");
    }

    let mut atom = Atom::new(element("Fe"), [0.0; 3]);
    atom.core_electrons = 16;
    assert_eq!(
        standard_shells(&atom),
        Err(FrozenCoreError::FreeAtom(FreeAtomError::UnknownShells {
            element: element("Fe"),
            core_electrons: 16
        }))
    );
}

#[test]
fn test_standard_core_is_chosen_by_angular_momentum() {
    // The filled 4f shell of Yb lies below 5s and 5p, but the shells of xenon, its core, don't
    // contain it.
    with_system(molecule(&[("Yb", [0.0; 3])], 0, 1), X2C_SVPALL_K_FE_YB, |system| {
        let core = FrozenCore::new(
            system,
            &CoreSelection::Standard,
            CoreSeparation::Canonical,
            &MemoryBudget::unlimited(),
        )
        .unwrap();
        assert_eq!(core.n_orbitals(), 27);
        let projection = core.projection.unwrap();
        // The largest element in the rows of the functions with angular momentum l.
        let largest = |l: usize| {
            let basis: &AoBasis = system.basis();
            let shells = (0..basis.shells().len()).filter(|&i| basis.shells()[i].l() == l);
            shells
                .flat_map(|i| basis.functions(i))
                .flat_map(|mu| (0..27).map(move |i| (mu, i)))
                .fold(0.0, |max: f64, index| max.max(projection[index].abs()))
        };
        assert!(largest(2) > 0.1);
        assert!(largest(3) < 1e-8);
    });
}

#[test]
fn test_core_of_a_molecule() {
    with_system(molecule(&CO, 0, 1), CC_PVDZ_HCNO, |system| {
        for (selection, expected) in [
            (CoreSelection::None, 0),
            (CoreSelection::Standard, 2),
            (per_element([("C", 1), ("O", 0)]), 1),
            // An element that isn't listed has no frozen orbitals.
            (per_element([("O", 5)]), 5),
        ] {
            let core = FrozenCore::new(system, &selection, CoreSeparation::Canonical, &MemoryBudget::unlimited()).unwrap();
            assert_eq!(core.n_orbitals(), expected, "{selection:?}");
            assert_eq!(selection.n_orbitals(system.atoms()), Ok(expected), "{selection:?}");
        }
        assert_eq!(FrozenCore::none().n_orbitals(), 0);
    });
}

#[test]
fn test_ghosts_have_no_core() {
    let atoms = vec![
        Atom::new(element("He"), [0.0; 3]),
        Atom::ghost(element("Rb"), [0.0, 0.0, 6.0]),
    ];
    with_system(Molecule::new(atoms, 0, 1).unwrap(), DEF2_SVP_HE_RB, |system| {
        let selection = per_element([("Rb", 4)]);
        let core = FrozenCore::new(system, &selection, CoreSeparation::Canonical, &MemoryBudget::unlimited()).unwrap();
        assert_eq!(core.n_orbitals(), 0);
        assert_eq!(selection.n_orbitals(system.atoms()), Ok(0));
    });
}

#[test]
fn test_correlated_orbitals() {
    // Seven occupied orbitals of a Hamiltonian close to the Fock matrix of CO.
    with_system(molecule(&CO, 0, 1), CC_PVDZ_HCNO, |system| {
        let hamiltonian = system.sap_hamiltonian();
        let orbitals = Orbitals::of(system, &hamiltonian).unwrap();
        let occupied: Vec<usize> = (0..7).collect();
        let all = CorrelatedOrbitals::new(&orbitals, &occupied, &FrozenCore::none()).unwrap();
        assert_eq!(all.occupied.energies, orbitals.energies()[..7]);
        assert_eq!(all.empty.energies, orbitals.energies()[7..]);

        for separation in [CoreSeparation::Canonical, CoreSeparation::Rotated] {
            let core = FrozenCore::new(system, &CoreSelection::Standard, separation, &MemoryBudget::unlimited()).unwrap();
            let correlated = CorrelatedOrbitals::new(&orbitals, &occupied, &core).unwrap();
            assert_eq!(correlated.empty.coefficients, all.empty.coefficients);
            assert_eq!(correlated.empty.energies, all.empty.energies);

            // Orthonormal, with a diagonal Hamiltonian, and orthogonal to the empty orbitals.
            let c = &correlated.occupied.coefficients;
            assert_eq!(c.ncols(), 5);
            let overlap = c.transpose() * system.overlap() * c;
            assert_approx_eq!(abs mat => overlap, Matrix::identity(5), 1e-12, "{separation:?}");
            let expected = Matrix::from_fn(5, 5, |i, j| if i == j { correlated.occupied.energies[i] } else { 0.0 });
            assert_approx_eq!(abs mat => c.transpose() * &hamiltonian * c, expected, 1e-11, "{separation:?}");
            assert!((c.transpose() * system.overlap() * &all.empty.coefficients).max_abs() < 1e-12);

            let in_core = (c.transpose() * core.projection.as_ref().unwrap()).max_abs();
            match separation {
                CoreSeparation::Canonical => assert_eq!(correlated.occupied.energies, orbitals.energies()[2..7]),
                CoreSeparation::Rotated => assert!(in_core < 1e-12, "{in_core:e}"),
            }
        }
    });
}

#[test]
fn test_semicanonical_orbitals() {
    // Triplet CH2, with three closed and two open orbitals.
    let methylene = [("C", [0.0; 3]), ("H", [0.0, 1.8693, 0.8154]), ("H", [0.0, -1.8693, 0.8154])];
    with_system(molecule(&methylene, 0, 3), CC_PVDZ_HCNO, |system| {
        let budget = MemoryBudget::unlimited();
        let mut jk = InCoreJk::new(EriTensor::compute(system.basis(), 0.0, &budget).unwrap());
        let settings = RohfSettings::new(Convergence {
            energy: 1e-11,
            commutator: 1e-10,
            max_iterations: 100,
        });
        let result = rohf(system, &mut jk, &settings).unwrap();
        assert_eq!((result.closed.len(), result.open.len()), (3, 2));
        let reference = result.with_fock_matrices(system, &mut jk);
        for (selection, separation) in [
            (CoreSelection::None, CoreSeparation::Canonical),
            (CoreSelection::Standard, CoreSeparation::Canonical),
            (CoreSelection::Standard, CoreSeparation::Rotated),
        ] {
            let case = format!("{selection:?}, {separation:?}");
            let core = FrozenCore::new(system, &selection, separation, &budget).unwrap();
            let n_closed = 3 - core.n_orbitals();
            let spins = CorrelatedOrbitals::semicanonical(&reference, &core).unwrap();
            for (orbitals, fock, n_occupied) in [
                (&spins[0], &reference.fock_alpha, n_closed + 2),
                (&spins[1], &reference.fock_beta, n_closed),
            ] {
                assert_eq!(orbitals.occupied.len(), n_occupied, "{case}");
                for OrbitalSet {
                    coefficients: c,
                    energies,
                    ..
                } in [&orbitals.occupied, &orbitals.empty]
                {
                    let n = c.ncols();
                    let overlap = c.transpose() * system.overlap() * c;
                    assert_approx_eq!(abs mat => overlap, Matrix::identity(n), 1e-12, "{case}");
                    assert!(energies.is_sorted(), "{case}");
                    let expected = Matrix::from_fn(n, n, |i, j| if i == j { energies[i] } else { 0.0 });
                    assert_approx_eq!(abs mat => c.transpose() * fock * c, expected, 1e-11, "{case}");
                }
                let (occupied, empty) = (&orbitals.occupied.coefficients, &orbitals.empty.coefficients);
                let between = occupied.transpose() * system.overlap() * empty;
                assert!(between.max_abs() < 1e-12, "{case}");
                // The orbitals are not those of a solution for this spin alone.
                assert!((occupied.transpose() * fock * empty).max_abs() > 1e-3, "{case}");
            }

            // The orbitals common to both spins diagonalise the mean Fock matrix, and span the same
            // spaces as those of each spin.
            let common = RestrictedOpenOrbitals::new(&result, &core).unwrap();
            let mean = Matrix::from_fn(system.n_functions(), system.n_functions(), |i, j| {
                0.5 * (reference.fock_alpha[(i, j)] + reference.fock_beta[(i, j)])
            });
            for (set, n) in [
                (&common.closed, n_closed),
                (&common.open, 2),
                (&common.empty, system.n_functions() - 5),
            ] {
                let (c, energies) = (&set.coefficients, &set.energies);
                let expected = Matrix::from_fn(n, n, |i, j| if i == j { energies[i] } else { 0.0 });
                assert_approx_eq!(abs mat => c.transpose() * &mean * c, expected, 1e-10, "{case}");
            }
            for (common, semicanonical) in common.of_spins().iter().zip(&spins) {
                assert_eq!(common.occupied.len(), common.occupied.coefficients.ncols(), "{case}");
                assert_eq!(common.empty.len(), common.empty.coefficients.ncols(), "{case}");
                for (c, other) in [
                    (&common.occupied, &semicanonical.occupied),
                    (&common.empty, &semicanonical.empty),
                ] {
                    let (c, other) = (&c.coefficients, &other.coefficients);
                    assert_approx_eq!(abs mat => c * c.transpose(), other * other.transpose(), 1e-11, "{case}");
                }
            }

            // Spin up occupies all orbitals that spin down occupies, so the core is the same.
            let [alpha, beta] = spins.each_ref().map(|orbitals| &orbitals.occupied.coefficients);
            let shared = alpha.transpose() * system.overlap() * beta;
            assert_approx_eq!(abs mat => shared.transpose() * &shared, Matrix::identity(n_closed), 1e-12, "{case}");
            if core.n_orbitals() == 0 {
                for (orbitals, density) in spins.iter().zip([result.density.alpha(), result.density.beta()]) {
                    let c = &orbitals.occupied.coefficients;
                    assert_approx_eq!(abs mat => c * c.transpose(), density, 1e-11, "{case}");
                }
            }
        }
    });
}

/// Checks that the irreps of `sets` are those of the orbitals, and that each set spans the same
/// space, with the same energies, as that of `expected`.
fn check_irreps(sets: &[&OrbitalSet], expected: &[&OrbitalSet], orbitals: &Orbitals, overlap: &Matrix, case: &str) {
    for (set, expected) in sets.iter().zip(expected) {
        assert_eq!(set.irreps.len(), set.len(), "{case}");
        let to_all = set.coefficients.transpose() * overlap * orbitals.coefficients();
        for (i, irrep) in set.irreps.iter().enumerate() {
            for (j, label) in orbitals.labels().iter().enumerate() {
                if label.symmetry.axial_irrep() != *irrep {
                    assert!(to_all[(i, j)].abs() < 1e-12, "{case}: {i} {label}");
                }
            }
        }
        assert_approx_eq!(abs iter => &set.energies, &expected.energies, 1e-9, "{case}");
        let [computed, expected] = [set, expected].map(|set| &set.coefficients * set.coefficients.transpose());
        assert_approx_eq!(abs mat => computed, expected, 1e-8, "{case}");
    }
}

#[test]
fn test_irreps_of_correlated_orbitals() {
    // N2 tilted against the coordinate axes. Its π orbitals are degenerate, and the two 1s orbitals
    // of the core have different irreps.
    let nitrogen = || molecule(&[("N", [0.0; 3]), ("N", [1.2, 0.9, 1.4])], 0, 1);
    let occupied: Vec<usize> = (0..7).collect();
    for separation in [CoreSeparation::Canonical, CoreSeparation::Rotated] {
        let case = format!("{separation:?}");
        let correlated = |system: &ScfSystem<'_>| {
            let orbitals = Orbitals::of(system, &system.sap_hamiltonian()).unwrap();
            let core = FrozenCore::new(system, &CoreSelection::Standard, separation, &MemoryBudget::unlimited()).unwrap();
            let correlated = CorrelatedOrbitals::new(&orbitals, &occupied, &core).unwrap();
            (correlated, orbitals)
        };
        let (expected, _) = with_system(nitrogen(), CC_PVDZ_HCNO, correlated);
        with_symmetry(nitrogen(), CC_PVDZ_HCNO, Symmetry::detect, |system| {
            let (CorrelatedOrbitals { occupied, empty }, orbitals) = correlated(system);
            check_irreps(
                &[&occupied, &empty],
                &[&expected.occupied, &expected.empty],
                &orbitals,
                system.overlap(),
                &case,
            );
            let distinct = |set: &OrbitalSet| set.irreps.iter().collect::<BTreeSet<_>>().len();
            // σg, σu and both πu; g and u with m = 0, ±1 and ±2.
            assert_eq!((distinct(&occupied), distinct(&empty)), (4, 10), "{case}");
        });
    }
}

#[test]
fn test_irreps_completely_in_the_core() {
    // K⁺ with 1s2s2p3s frozen, which leaves only 3p, and with all orbitals frozen. All s orbitals
    // have the same irrep.
    let ion = || molecule(&[("K", [0.0; 3])], 1, 1);
    let budget = MemoryBudget::unlimited();
    with_symmetry(ion(), X2C_SVPALL_K_FE_YB, Symmetry::detect, |system| {
        let orbitals = Orbitals::of(system, &system.sap_hamiltonian()).unwrap();
        let occupied: Vec<usize> = (0..9).collect();
        for separation in [CoreSeparation::Canonical, CoreSeparation::Rotated] {
            for (n_core, n_irreps) in [(6, 3), (9, 0)] {
                let core = FrozenCore::new(system, &per_element([("K", n_core)]), separation, &budget).unwrap();
                let correlated = CorrelatedOrbitals::new(&orbitals, &occupied, &core).unwrap().occupied;
                let irreps: BTreeSet<Irrep> = correlated.irreps.iter().copied().collect();
                assert_eq!((correlated.len(), irreps.len()), (9 - n_core, n_irreps), "{separation:?}");
                assert_eq!(correlated.is_empty(), n_core == 9);
                assert!(!irreps.contains(&Irrep::IDENTITY), "{separation:?}");
            }
        }
    });
}

#[test]
fn test_irreps_of_semicanonical_orbitals() {
    // Triplet O2 has a closed and an open pair of degenerate orbitals.
    let oxygen = || molecule(&[("O", [0.0; 3]), ("O", [1.2, 0.9, 1.7])], 0, 3);
    let budget = MemoryBudget::unlimited();
    for (selection, separation) in [
        (CoreSelection::None, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Rotated),
    ] {
        let case = format!("{selection:?}, {separation:?}");
        let orbitals = |system: &ScfSystem<'_>| {
            let mut jk = InCoreJk::new(EriTensor::compute(system.basis(), 0.0, &budget).unwrap());
            let settings = RohfSettings::new(Convergence {
                energy: 1e-11,
                commutator: 1e-10,
                max_iterations: 100,
            });
            let result = rohf(system, &mut jk, &settings).unwrap();
            let core = FrozenCore::new(system, &selection, separation, &budget).unwrap();
            let reference = result.with_fock_matrices(system, &mut jk);
            let spins = CorrelatedOrbitals::semicanonical(&reference, &core).unwrap();
            let common = RestrictedOpenOrbitals::new(&result, &core).unwrap();
            (spins, common, result.orbitals.clone())
        };
        let ([alpha, beta], common, _) = with_system(oxygen(), CC_PVDZ_HCNO, orbitals);
        let expected = [
            &alpha.occupied,
            &alpha.empty,
            &beta.occupied,
            &beta.empty,
            &common.closed,
            &common.open,
            &common.empty,
        ];
        with_symmetry(oxygen(), CC_PVDZ_HCNO, Symmetry::detect, |system| {
            let ([alpha, beta], common, all) = orbitals(system);
            let sets = [
                &alpha.occupied,
                &alpha.empty,
                &beta.occupied,
                &beta.empty,
                &common.closed,
                &common.open,
                &common.empty,
            ];
            check_irreps(&sets, &expected, &all, system.overlap(), &case);
        });
    }
}

#[test]
fn test_integrals_vanish_by_irrep() {
    // The largest |(pq|rs)| for each combination of irreps, exactly those whose product is the
    // identity differ from zero.
    let water = || molecule(&[("O", [0.0; 3]), ("H", [0.9, 1.1, 1.2]), ("H", [-1.3, 0.8, 1.0])], 0, 1);
    let nitrogen = || molecule(&[("N", [0.0; 3]), ("N", [1.2, 0.9, 1.4])], 0, 1);
    let cyanide = || molecule(&[("H", [0.0, 0.0, -2.0]), ("C", [0.0; 3]), ("N", [0.0, 0.0, 2.2])], 0, 1);
    let budget = MemoryBudget::unlimited();
    for (molecule, n_irreps) in [(water(), 2), (cyanide(), 4), (nitrogen(), 8)] {
        with_symmetry(molecule, CC_PVDZ_HCNO, Symmetry::detect, |system| {
            let orbitals = Orbitals::of(system, &system.sap_hamiltonian()).unwrap();
            let all = OrbitalSet::of(&orbitals, &(0..orbitals.len()).collect::<Vec<_>>());
            let eri = EriTensor::compute(system.basis(), 0.0, &budget).unwrap();
            let integrals = crate::transform(&eri, [&all.coefficients; 4], &budget).unwrap();
            let mut largest: BTreeMap<[Irrep; 4], f64> = BTreeMap::new();
            let n = all.len();
            for (index, integral) in integrals.as_slice().iter().enumerate() {
                let orbitals = [index % n, index / n % n, index / n.pow(2) % n, index / n.pow(3)];
                let entry = largest.entry(orbitals.map(|p| all.irreps[p].real_irrep())).or_default();
                *entry = entry.max(integral.abs());
            }
            assert_eq!(largest.len(), usize::pow(n_irreps, 4));
            for ([p, q, r, s], largest) in largest {
                if p * q * r * s == Irrep::IDENTITY {
                    assert!(largest > 1e-3, "{p:?} {q:?} {r:?} {s:?}: {largest:e}");
                } else {
                    assert!(largest < 1e-12, "{p:?} {q:?} {r:?} {s:?}: {largest:e}");
                }
            }
        });
    }
}

#[test]
fn test_selection_errors() {
    let co = || molecule(&CO, 0, 1);
    assert_eq!(
        selection_error(co(), CC_PVDZ_HCNO, &per_element([("N", 1)])),
        FrozenCoreError::ElementNotInMolecule { element: element("N") }
    );
    let error = selection_error(co(), CC_PVDZ_HCNO, &per_element([("O", 3)]));
    assert_eq!(
        error,
        FrozenCoreError::PartlyFrozenShell {
            element: element("O"),
            requested: 3,
            below: 2,
            above: 5
        }
    );
    assert_eq!(
        error.to_string(),
        "3 frozen orbitals of O end inside a shell; 2 or 5 fill whole shells"
    );
    // 14 functions.
    assert_eq!(
        selection_error(co(), CC_PVDZ_HCNO, &per_element([("O", 15)])),
        FrozenCoreError::TooFewFunctions { element: element("O") }
    );
}

#[test]
fn test_too_few_functions_for_standard_core() {
    let levels = with_system(molecule(&CO, 0, 1), CC_PVDZ_HCNO, |system| {
        free_atom(system, 1, &MemoryBudget::unlimited()).unwrap().levels
    });
    // 1s to 4s, but oxygen in cc-pVDZ has three s shells.
    let error = LevelChoice::PerMomentum([4, 1, 0, 0])
        .select(element("O"), levels)
        .unwrap_err();
    assert_eq!(error, FrozenCoreError::TooFewFunctions { element: element("O") });
}

#[test]
fn test_separation_errors() {
    // The only occupied orbital is that of He, and H is a bare proton.
    let ion = molecule(&[("He", [0.0; 3]), ("H", [0.0, 0.0, 10.0])], 1, 1);
    with_system(ion, CC_PVDZ_H_HE, |system| {
        let orbitals = Orbitals::of(system, &system.sap_hamiltonian()).unwrap();
        let separate = |selection: CoreSelection, separation| {
            let core = FrozenCore::new(system, &selection, separation, &MemoryBudget::unlimited()).unwrap();
            CorrelatedOrbitals::new(&orbitals, &[0], &core).unwrap_err()
        };
        let error = separate(per_element([("H", 1)]), CoreSeparation::Rotated);
        assert!(
            matches!(error, FrozenCoreError::CoreNotOccupied { weight } if weight < 0.01),
            "{error:?}"
        );
        let error = separate(per_element([("H", 1)]), CoreSeparation::Canonical);
        assert!(
            matches!(error, FrozenCoreError::UnclearCore { weight, .. } if weight < 0.01),
            "{error:?}"
        );
        assert!(
            error
                .to_string()
                .contains("orbital 1a; separate the frozen core with \"rotated\""),
            "{error}"
        );
        for separation in [CoreSeparation::Canonical, CoreSeparation::Rotated] {
            assert_eq!(
                separate(per_element([("H", 1), ("He", 1)]), separation),
                FrozenCoreError::TooFewOccupied { frozen: 2, occupied: 1 }
            );
        }
    });
}

#[test]
#[should_panic(expected = "the frozen core and the orbitals must have the same basis")]
fn test_core_of_another_basis_panics() {
    let core = with_system(molecule(&CO, 0, 1), CC_PVDZ_HCNO, |system| {
        FrozenCore::new(
            system,
            &CoreSelection::Standard,
            CoreSeparation::Canonical,
            &MemoryBudget::unlimited(),
        )
        .unwrap()
    });
    with_system(molecule(&CO[1..], 0, 3), CC_PVDZ_HCNO, |system| {
        let orbitals = Orbitals::of(system, &system.sap_hamiltonian()).unwrap();
        let _ = CorrelatedOrbitals::new(&orbitals, &[0, 1, 2], &core);
    });
}

#[test]
fn test_sorted_by_irrep() {
    let [even, odd] = ["a′", "a″"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
    let set = OrbitalSet {
        coefficients: Matrix::from_fn(2, 5, |mu, i| (10 * mu + i) as f64),
        energies: vec![-5.0, -4.0, -3.0, -2.0, -1.0],
        irreps: vec![odd, even, odd, even, even],
        form: OrbitalForm::Real,
    };
    let sorted = set.sorted_by_irrep();
    assert_eq!(sorted.irreps, [even, even, even, odd, odd]);
    assert_eq!(sorted.energies, [-4.0, -2.0, -1.0, -5.0, -3.0]);
    let expected = Matrix::from_fn(2, 5, |mu, i| (10 * mu + [1, 3, 4, 0, 2][i]) as f64);
    assert_eq!(sorted.coefficients, expected);
}

/// Two orbitals of σg and δg symmetry and a pair of πu, with one of δgx equal in energy to σg.
fn linear_orbitals() -> OrbitalSet {
    let labels = ["δgy", "πux", "σg", "δgx", "πuy", "πuy", "πux"];
    OrbitalSet {
        coefficients: Matrix::from_fn(2, 7, |mu, i| (10 * mu + i) as f64),
        energies: vec![-5.0, -4.0, -5.0, -5.0, -4.0, -2.0, -2.0],
        irreps: labels
            .map(|label| label.parse::<SymmetryLabel>().unwrap().axial_irrep())
            .to_vec(),
        form: OrbitalForm::Real,
    }
}

#[test]
fn test_over_real_functions() {
    let set = linear_orbitals().over_real_functions();
    let irreps = ["σg", "δgx", "δgy", "πux", "πux", "πuy", "πuy"];
    let mut expected = irreps.map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
    expected.sort_unstable();
    assert_eq!(set.irreps, expected);
    // σg and δgx have the same irrep, and keep their order.
    assert_eq!(set.coefficients.as_slice()[..4], [2.0, 12.0, 3.0, 13.0]);
}

#[test]
fn test_with_equal_pairs() {
    let set = linear_orbitals().with_equal_pairs();
    let expected = [
        (0, Parity::Gerade),
        (1, Parity::Ungerade),
        (1, Parity::Ungerade),
        (-1, Parity::Ungerade),
        (-1, Parity::Ungerade),
        (2, Parity::Gerade),
        (-2, Parity::Gerade),
    ];
    assert_eq!(set.irreps, expected.map(|(m, parity)| Irrep::axial(m, Some(parity))));
    assert_eq!(set.energies, [-5.0, -4.0, -2.0, -4.0, -2.0, -5.0, -5.0]);
    // Both orbitals of a pair have the coefficients of that with x.
    let expected = Matrix::from_fn(2, 7, |mu, i| (10 * mu + [2, 1, 6, 1, 6, 3, 3][i]) as f64);
    assert_eq!(set.coefficients, expected);
    assert!(set.is_self_conjugate());
    assert!(!set.select(&[0, 1, 2, 3]).is_self_conjugate());
    // m = 1 and −1 with the orbitals in different orders.
    assert!(!set.select(&[1, 2, 4, 3]).is_self_conjugate());
}

#[test]
fn test_solution_with_angular_momentum() {
    // The orbitals of ±m of a Hamiltonian with axial symmetry are those of the real pairs.
    let n2 = [("N", [0.4, -0.7, 0.2]), ("N", [1.1, 0.7, 1.6])];
    for (name, atoms, kind) in [("CO", CO, ShellKind::Spherical), ("tilted N2", n2, ShellKind::Cartesian)] {
        let molecule = molecule(&atoms, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
        let Symmetry::Linear(linear) = Symmetry::detect(&molecule, &basis) else {
            panic!("{name} is linear");
        };
        let real_symmetry = Symmetry::Linear(linear.clone());
        let potentials = CorePotentials::default();
        let [real, axial] = [linear.clone(), linear.with_axial_orbitals()].map(|linear| {
            let symmetry = Symmetry::Linear(linear);
            let system = ScfSystem::new(&molecule, &basis, &potentials, &symmetry, 1e-8).unwrap();
            let orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
            let set = CorrelatedOrbitals::new(&orbitals, &[], &FrozenCore::none()).unwrap().empty;
            let arranged = set.over_axial_functions(&SymmetryAdaptedBasis::new(&symmetry, &basis));
            (set, arranged)
        });
        assert_eq!((real.0.form, axial.0.form), (OrbitalForm::Real, OrbitalForm::Axial));
        // They share their integrals, unless they really differ, by more than rounding errors.
        assert!(axial.1.is_self_conjugate(), "{name}");
        let changed = |change: &dyn Fn(&mut OrbitalSet, usize)| {
            let mut set = axial.0.clone();
            let p = set.irreps.iter().position(|&irrep| irrep > irrep.inverse()).unwrap();
            change(&mut set, p);
            set.over_axial_functions(&SymmetryAdaptedBasis::new(&real_symmetry, &basis))
                .is_self_conjugate()
        };
        let scaled = |set: &mut OrbitalSet, p: usize, factor: f64| {
            let n = basis.n_functions();
            set.coefficients.as_mut_slice()[p * n..][..n]
                .iter_mut()
                .for_each(|x| *x *= factor);
        };
        assert!(changed(&|set, p| scaled(set, p, -1.0)) && changed(&|set, p| scaled(set, p, 1.0 + 1e-12)));
        assert!(!changed(&|set, p| scaled(set, p, 1.0 + 1e-8)) && !changed(&|set, p| set.energies[p] += 1e-8));
        let (real, axial) = (real.1, axial.1);
        assert_eq!((real.form, axial.form), (OrbitalForm::Real, OrbitalForm::Real));
        assert_eq!(axial.irreps, real.irreps, "{name}");
        assert_approx_eq!(abs iter => &axial.energies, &real.energies, 1e-10, "{name}");
        for p in 0..real.len() {
            let column =
                |set: &OrbitalSet| -> Vec<f64> { (0..basis.n_functions()).map(|mu| set.coefficients[(mu, p)]).collect() };
            let (real, axial) = (column(&real), column(&axial));
            // Eigenvectors have arbitrary signs.
            let sign = real.iter().zip(&axial).map(|(x, y)| x * y).sum::<f64>().signum();
            let axial: Vec<f64> = axial.iter().map(|x| sign * x).collect();
            assert_approx_eq!(abs iter => &axial, &real, 1e-9, "{name}, orbital {p}");
        }
    }
}

#[test]
fn test_operator_elements() {
    // An operator with the orbitals `C` of a solution as eigenvectors, `A = S C λ Cᵀ S`, whose
    // eigenvalues differ between m and −m.
    let atoms = CO.map(|(symbol, [x, y, z])| (symbol, [x + 0.6 * z, y, z]));
    let budget = MemoryBudget::unlimited();
    let molecule = molecule(&atoms, 0, 1);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    let Symmetry::Linear(linear) = Symmetry::detect(&molecule, &basis) else {
        panic!("CO is linear");
    };
    let symmetry = Symmetry::Linear(linear.with_axial_orbitals());
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
    let mut set = CorrelatedOrbitals::new(&orbitals, &[], &FrozenCore::none()).unwrap().empty;
    // The eigenvalues in the place of the energies, which stay with their orbitals.
    set.energies = (0..set.len()).map(|p| (1.7 * p as f64).sin()).collect();
    let bra = basis.matrix(&overlap()) * &set.coefficients;
    let scaled = Matrix::from_fn(bra.nrows(), bra.ncols(), |mu, p| bra[(mu, p)] * set.energies[p]);
    let operator = scaled * bra.transpose();

    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let eri = EriBlocks::compute_axial(&adapted, 1e-3, &budget, &Threads::serial()).unwrap();
    let factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-1, &budget, &Threads::serial()).unwrap();
    for eri in [BlockSource::from(&eri), BlockSource::from(&factors)] {
        let arranged = eri.arranged(&set);
        assert!(!arranged.is_self_conjugate());
        let parts = [arranged.select(&[3, 1]), arranged.clone()];
        let elements = eri.operator_elements(&operator, parts.each_ref());
        let expected = Matrix::from_fn(
            2,
            arranged.len(),
            |i, q| if [3, 1][i] == q { arranged.energies[q] } else { 0.0 },
        );
        assert_approx_eq!(abs mat => elements, expected, 1e-10);
    }
}

#[test]
#[should_panic(expected = "pairs of equal energies")]
fn test_half_a_pair_panics() {
    let _ = linear_orbitals().select(&[0, 1, 2, 3]).with_equal_pairs();
}

#[test]
#[should_panic(expected = "pairs of equal energies")]
fn test_pair_with_different_energies_panics() {
    let mut set = linear_orbitals();
    set.energies[1] += 1e-4;
    let _ = set.with_equal_pairs();
}
