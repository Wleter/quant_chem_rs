//! MP2 with orbitals of definite angular momentum about the axis of a linear molecule, for Π states
//! against the formulas for complex orbitals and for other states against real orbitals.

use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    RohfSettings,
    UhfSettings,
    rhf,
    rohf,
    uhf,
};
use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
    EriTensor,
};
use qc_jk::{
    BlockJk,
    FactorizedBlockJk,
    JkBuilder,
};
use qc_molecule::Molecule;
use qc_mp2::{
    Mp2Energy,
    Mp2Error,
    rhf_mp2,
    rohf_mp2,
    uhf_mp2,
};
use qc_operator::CorePotentials;
use qc_orbital_integrals::{
    BlockSource,
    CoreSelection,
    CoreSeparation,
    FrozenCore,
};
use qc_parallel::Threads;
use qc_scf::{
    Convergence,
    Occupation,
    ScfSettings,
    ScfSystem,
    SpinOccupation,
};
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::{
    Symmetry,
    SymmetryAdaptedBasis,
};
use qc_utils::assert_approx_eq;
use qc_utils::memory::MemoryBudget;

// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

use reference_values::{
    CH,
    O2_CATION,
    OH,
};

/// The correlation energy is linear in the error of the orbitals.
const TIGHT: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-11,
    max_iterations: 100,
};

/// A ²Π state in cc-pVDZ (spherical) with one electron more in orbitals with `m = 1` than in those
/// with `m = −1`, with the MP2 energies in Eₕ. Each is the same-spin, the opposite-spin and the
/// singles part, for the cores in the order of [`cores`].
struct AxialReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    charge: i32,
    uhf: [[f64; 3]; 3],
    rohf: [[f64; 3]; 3],
}

/// No core, and the 1s orbitals of C, N and O separated in both ways.
fn cores(system: &ScfSystem<'_>) -> [FrozenCore; 3] {
    let budget = MemoryBudget::unlimited();
    [
        (CoreSelection::None, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Rotated),
    ]
    .map(|(selection, separation)| FrozenCore::new(system, &selection, separation, &budget).unwrap())
}

/// The symmetry of a linear molecule with orbitals of definite angular momentum.
fn axial(molecule: &Molecule, basis: &AoBasis) -> Symmetry {
    match Symmetry::detect(molecule, basis) {
        Symmetry::Linear(linear) => Symmetry::Linear(linear.with_axial_orbitals()),
        other => panic!("not linear: {other:?}"),
    }
}

/// The parts of an energy in the order of [`AxialReference`].
fn parts(energy: Mp2Energy) -> [f64; 3] {
    [energy.same_spin, energy.opposite_spin, energy.singles]
}

/// The energies of UHF and ROHF, and of RHF for a singlet, each for all [`cores`], with the
/// integrals `eri` within each of the `budgets`. `None` for a budget that is too small.
fn solve(
    molecule: &Molecule,
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    eri: BlockSource<'_>,
    occupation: &SpinOccupation,
    budgets: &[MemoryBudget],
) -> Vec<Option<Vec<[[f64; 3]; 3]>>> {
    let settings = UhfSettings {
        occupation: occupation.clone(),
        ..UhfSettings::new(TIGHT)
    };
    let unrestricted = uhf(system, jk, &settings).unwrap();
    let settings = RohfSettings {
        occupation: occupation.clone(),
        ..RohfSettings::new(TIGHT)
    };
    let restricted_open = rohf(system, jk, &settings).unwrap();
    let restricted_open = restricted_open.with_fock_matrices(system, jk);
    let restricted = (molecule.multiplicity() == 1).then(|| rhf(system, jk, &ScfSettings::new(TIGHT)).unwrap());
    let cores = cores(system);
    let with_budget = |budget: &MemoryBudget| -> Result<Vec<[[f64; 3]; 3]>, Mp2Error> {
        let mut energies = vec![[[0.0; 3]; 3]; if restricted.is_some() { 3 } else { 2 }];
        for (k, core) in cores.iter().enumerate() {
            energies[0][k] = parts(uhf_mp2(&unrestricted, core, eri, budget, &Threads::serial())?);
            energies[1][k] = parts(rohf_mp2(&restricted_open, core, eri, budget, &Threads::serial())?);
            if let Some(restricted) = &restricted {
                energies[2][k] = parts(rhf_mp2(restricted, core, eri, budget, &Threads::serial())?);
            }
        }
        Ok(energies)
    };
    budgets.iter().map(|budget| with_budget(budget).ok()).collect()
}

/// Does the same as [`solve`] with unlimited memory for the given symmetry, with exact integrals
/// and with Cholesky vectors.
fn solve_both(
    molecule: &Molecule,
    basis: &AoBasis,
    symmetry: &Symmetry,
    occupation: &SpinOccupation,
) -> [Vec<[[f64; 3]; 3]>; 2] {
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
    let unlimited = [MemoryBudget::unlimited()];
    let eri = EriBlocks::compute_axial(&adapted, 0.0, &unlimited[0], &Threads::serial()).unwrap();
    let factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-11, &unlimited[0], &Threads::serial()).unwrap();
    let mut jk = BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &unlimited[0], &Threads::serial()).unwrap());
    let vectors = EriFactorBlocks::cholesky_axial(&adapted, 1e-11, &unlimited[0], &Threads::serial()).unwrap();
    let mut factorized_jk = FactorizedBlockJk::new(vectors);
    if symmetry.has_axial_orbitals() {
        jk = jk.for_axial_densities();
        factorized_jk = factorized_jk.for_axial_densities();
    }
    let mut both = [
        solve(molecule, &system, &mut jk, (&eri).into(), occupation, &unlimited),
        solve(
            molecule,
            &system,
            &mut factorized_jk,
            (&factors).into(),
            occupation,
            &unlimited,
        ),
    ];
    both.each_mut().map(|energies| energies.remove(0).unwrap())
}

fn compare(name: &str, computed: &[[[f64; 3]; 3]], expected: &[[[f64; 3]; 3]], tolerance: f64) {
    assert_eq!(computed.len(), expected.len(), "{name}");
    let computed = computed.as_flattened().as_flattened();
    assert_approx_eq!(abs iter => computed, expected.as_flattened().as_flattened(), tolerance, "{name}");
}

#[test]
fn test_pi_states_vs_pyscf() {
    let default = SpinOccupation::default();
    for (name, reference) in [("OH", &OH), ("CH", &CH), ("O2⁺", &O2_CATION)] {
        let molecule = molecule(reference.atoms, reference.charge, 2);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let energies = solve_both(&molecule, &basis, &axial(&molecule, &basis), &default);
        for (integrals, energies) in ["exact", "Cholesky"].iter().zip(energies) {
            let expected = [reference.uhf, reference.rohf];
            compare(&format!("{name}, {integrals}"), &energies, &expected, 1e-9);
        }
    }
}

#[test]
fn test_mirror_images_and_other_directions() {
    let [plus, minus] = ["π+", "π−"].map(|open| {
        let count = |counts: &[(&str, usize)]| {
            Occupation::PerSymmetry(counts.iter().map(|&(name, n)| (name.parse().unwrap(), n)).collect())
        };
        SpinOccupation {
            alpha: count(&[("σ", 3), (open, 1)]),
            beta: count(&[("σ", 3)]),
        }
    });
    let length = CH.atoms[1].1[2];
    // Along z and along (1, 2, 2).
    for direction in [[0.0, 0.0, 1.0], [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0]] {
        let molecule = molecule(&[("C", [0.0; 3]), ("H", direction.map(|x| x * length))], 0, 2);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        for occupation in [&plus, &minus] {
            for energies in solve_both(&molecule, &basis, &axial(&molecule, &basis), occupation) {
                compare(&format!("{direction:?}, {occupation:?}"), &energies, &[CH.uhf, CH.rohf], 1e-9);
            }
        }
    }
}

#[test]
fn test_states_with_full_pairs() {
    // The orbitals of ±m differ from the real ones only by a unitary transformation.
    let n2 = [("N", [0.4, -0.7, 0.2]), ("N", [1.1, 0.7, 1.6])];
    let o2 = [("O", [0.0, 0.0, -1.141]), ("O", [0.0, 0.0, 1.141])];
    for (name, atoms, multiplicity, kind) in [
        ("N2, tilted, Cartesian", n2, 1, ShellKind::Cartesian),
        ("O2", o2, 3, ShellKind::Spherical),
    ] {
        let molecule = molecule(&atoms, 0, multiplicity);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
        let default = SpinOccupation::default();
        let real = solve_both(&molecule, &basis, &Symmetry::detect(&molecule, &basis), &default);
        let axial = solve_both(&molecule, &basis, &axial(&molecule, &basis), &default);
        for (axial, real) in axial.iter().zip(&real) {
            compare(name, axial, real, 1e-10);
        }
    }
}

/// Calls `test` with OH, its solution and its integrals for orbitals of definite angular momentum.
fn with_hydroxyl(test: impl FnOnce(&Molecule, &AoBasis, &ScfSystem<'_>, &mut dyn JkBuilder, &EriBlocks<'_>)) {
    let molecule = molecule(OH.atoms, 0, 2);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    let symmetry = axial(&molecule, &basis);
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let [eri, own] =
        [(); 2].map(|()| EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap());
    test(&molecule, &basis, &system, &mut BlockJk::new(own).for_axial_densities(), &eri);
}

#[test]
fn test_integrals_in_parts() {
    with_hydroxyl(|molecule, _, system, jk, eri| {
        // Smaller and smaller budgets, which separate the occupied orbitals of m and −m, until not
        // even a single orbital fits.
        let budgets: Vec<MemoryBudget> = (0..12).map(|k| MemoryBudget::new((1 << 21) >> k)).collect();
        let energies = solve(molecule, system, jk, eri.into(), &SpinOccupation::default(), &budgets);
        let energies: Vec<_> = energies.into_iter().flatten().collect();
        assert!(energies.len() > 3 && energies.len() < budgets.len(), "{} fit", energies.len());
        for in_parts in &energies {
            compare("in parts", in_parts, &energies[0], 1e-13);
        }
        assert!(budgets.iter().all(|budget| budget.used() == 0));
    });
}

#[test]
#[should_panic(expected = "need integrals over functions that have one too")]
fn test_integrals_over_basis_functions_panic() {
    with_hydroxyl(|_, basis, system, jk, _| {
        let budget = MemoryBudget::unlimited();
        let solution = uhf(system, jk, &UhfSettings::new(TIGHT)).unwrap();
        let eri = EriTensor::compute(basis, 0.0, &budget).unwrap();
        let _ = uhf_mp2(&solution, &FrozenCore::none(), &eri, &budget, &Threads::serial());
    });
}

#[test]
#[should_panic(expected = "need integrals over functions that have one too")]
fn test_integrals_over_real_functions_panic() {
    with_hydroxyl(|_, _, system, jk, eri| {
        let budget = MemoryBudget::unlimited();
        let solution = uhf(system, jk, &UhfSettings::new(TIGHT)).unwrap();
        let eri = EriBlocks::compute(eri.adapted_basis(), 0.0, &budget, &Threads::serial()).unwrap();
        let _ = uhf_mp2(&solution, &FrozenCore::none(), &eri, &budget, &Threads::serial());
    });
}
