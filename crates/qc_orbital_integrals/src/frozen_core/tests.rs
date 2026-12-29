use qc_basis::BasisSet;
use qc_basis::test_utils::molecule;
use qc_hartree_fock::{
    RohfSettings,
    rohf,
};
use qc_integral::EriTensor;
use qc_jk::InCoreJk;
use qc_molecule::Molecule;
use qc_operator::CorePotentials;
use qc_scf::Convergence;
use qc_shell::AoBasis;
use qc_symmetry::Symmetry;
use qc_utils::assert_approx_eq;

use super::*;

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

/// Calls `test` with the system of `molecule` and the effective core potentials of its basis set.
fn with_system<T>(molecule: Molecule, basis_json: &str, test: impl FnOnce(&ScfSystem<'_>) -> T) -> T {
    let basis_set = BasisSet::from_bse_json(basis_json).unwrap();
    let molecule = molecule
        .with_core_electrons(|element| basis_set.core_electrons(element))
        .unwrap();
    let basis = basis_set.ao_basis(&molecule).unwrap();
    let potentials = CorePotentials::new(&molecule, |element| basis_set.core_potential(element)).unwrap();
    test(&ScfSystem::new(&molecule, &basis, &potentials, &Symmetry::None, 1e-8).unwrap())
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
        assert_eq!(all.occupied_energies, orbitals.energies()[..7]);
        assert_eq!(all.empty_energies, orbitals.energies()[7..]);

        for separation in [CoreSeparation::Canonical, CoreSeparation::Rotated] {
            let core = FrozenCore::new(system, &CoreSelection::Standard, separation, &MemoryBudget::unlimited()).unwrap();
            let correlated = CorrelatedOrbitals::new(&orbitals, &occupied, &core).unwrap();
            assert_eq!(correlated.empty, all.empty);
            assert_eq!(correlated.empty_energies, all.empty_energies);

            // Orthonormal, with a diagonal Hamiltonian, and orthogonal to the empty orbitals.
            let c = &correlated.occupied;
            assert_eq!(c.ncols(), 5);
            let overlap = c.transpose() * system.overlap() * c;
            assert_approx_eq!(abs mat => overlap, Matrix::identity(5), 1e-12, "{separation:?}");
            let expected = Matrix::from_fn(5, 5, |i, j| if i == j { correlated.occupied_energies[i] } else { 0.0 });
            assert_approx_eq!(abs mat => c.transpose() * &hamiltonian * c, expected, 1e-11, "{separation:?}");
            assert!((c.transpose() * system.overlap() * &all.empty).max_abs() < 1e-12);

            let in_core = (c.transpose() * core.projection.as_ref().unwrap()).max_abs();
            match separation {
                CoreSeparation::Canonical => assert_eq!(correlated.occupied_energies, orbitals.energies()[2..7]),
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
                assert_eq!(orbitals.occupied.ncols(), n_occupied, "{case}");
                for (c, energies) in [
                    (&orbitals.occupied, &orbitals.occupied_energies),
                    (&orbitals.empty, &orbitals.empty_energies),
                ] {
                    let n = c.ncols();
                    let overlap = c.transpose() * system.overlap() * c;
                    assert_approx_eq!(abs mat => overlap, Matrix::identity(n), 1e-12, "{case}");
                    assert!(energies.is_sorted(), "{case}");
                    let expected = Matrix::from_fn(n, n, |i, j| if i == j { energies[i] } else { 0.0 });
                    assert_approx_eq!(abs mat => c.transpose() * fock * c, expected, 1e-11, "{case}");
                }
                let between = orbitals.occupied.transpose() * system.overlap() * &orbitals.empty;
                assert!(between.max_abs() < 1e-12, "{case}");
                // The orbitals are not those of a solution for this spin alone.
                assert!(
                    (orbitals.occupied.transpose() * fock * &orbitals.empty).max_abs() > 1e-3,
                    "{case}"
                );
            }

            // The orbitals common to both spins diagonalise the mean Fock matrix, and span the same
            // spaces as those of each spin.
            let common = RestrictedOpenOrbitals::new(&result, &core).unwrap();
            let mean = Matrix::from_fn(system.n_functions(), system.n_functions(), |i, j| {
                0.5 * (reference.fock_alpha[(i, j)] + reference.fock_beta[(i, j)])
            });
            for (c, energies, n) in [
                (&common.closed, &common.closed_energies, n_closed),
                (&common.open, &common.open_energies, 2),
                (&common.empty, &common.empty_energies, system.n_functions() - 5),
            ] {
                let expected = Matrix::from_fn(n, n, |i, j| if i == j { energies[i] } else { 0.0 });
                assert_approx_eq!(abs mat => c.transpose() * &mean * c, expected, 1e-10, "{case}");
            }
            for (common, semicanonical) in common.of_spins().iter().zip(&spins) {
                assert_eq!(common.occupied_energies.len(), common.occupied.ncols(), "{case}");
                assert_eq!(common.empty_energies.len(), common.empty.ncols(), "{case}");
                for (c, other) in [
                    (&common.occupied, &semicanonical.occupied),
                    (&common.empty, &semicanonical.empty),
                ] {
                    assert_approx_eq!(abs mat => c * c.transpose(), other * other.transpose(), 1e-11, "{case}");
                }
            }

            // Spin up occupies all orbitals that spin down occupies, so the core is the same.
            let shared = spins[0].occupied.transpose() * system.overlap() * &spins[1].occupied;
            assert_approx_eq!(abs mat => shared.transpose() * &shared, Matrix::identity(n_closed), 1e-12, "{case}");
            if core.n_orbitals() == 0 {
                for (orbitals, density) in spins.iter().zip([result.density.alpha(), result.density.beta()]) {
                    let c = &orbitals.occupied;
                    assert_approx_eq!(abs mat => c * c.transpose(), density, 1e-11, "{case}");
                }
            }
        }
    });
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
