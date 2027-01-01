//! CCSD and CCSD(T) with orbitals of definite angular momentum about the axis of a linear molecule,
//! for Π states against equations over complex spin orbitals and for other states against real
//! orbitals.

use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_coupled_cluster::{
    CcsdConvergence,
    CcsdSettings,
    CcsdTResult,
    rhf_ccsd_t,
    rohf_ccsd_t,
    rohf_rccsd_t,
    uhf_ccsd,
    uhf_ccsd_t,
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
};
use qc_jk::BlockJk;
use qc_molecule::Molecule;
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
const TIGHT_SCF: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-10,
    max_iterations: 100,
};

const TIGHT: CcsdSettings = CcsdSettings {
    convergence: CcsdConvergence {
        amplitudes: 1e-10,
        energy: 1e-11,
        max_iterations: 60,
    },
    diis_history: 8,
};

/// The CCSD correlation energy in Eₕ, the T₁ diagnostic and the correction (T) in Eₕ.
type Numbers = [f64; 3];

/// A ²Π state in cc-pVDZ (spherical) with one electron more in orbitals with `m = 1` than in those
/// with `m = −1`, with its results for the cores in the order of [`cores`].
struct AxialReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    charge: i32,
    uhf: [Numbers; 3],
    rohf: [Numbers; 3],
    /// With restricted amplitudes.
    rohf_restricted: [Numbers; 3],
}

impl AxialReference {
    /// The results in the order of [`solve`].
    fn results(&self) -> Vec<[Numbers; 3]> {
        vec![self.uhf, self.rohf, self.rohf_restricted]
    }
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

/// The results of UHF-CCSD(T), ROHF-CCSD(T) and RCCSD(T), and of RHF-CCSD(T) for a singlet, each
/// for all [`cores`], with exact integrals and with Cholesky vectors for the same orbitals.
fn solve(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry, occupation: &SpinOccupation) -> [Vec<[Numbers; 3]>; 2] {
    let budget = MemoryBudget::unlimited();
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
    let mut jk = BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap());
    if symmetry.has_axial_orbitals() {
        jk = jk.for_axial_densities();
    }
    let factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-11, &budget, &Threads::serial()).unwrap();

    let settings = UhfSettings {
        occupation: occupation.clone(),
        ..UhfSettings::new(TIGHT_SCF)
    };
    let unrestricted = uhf(&system, &mut jk, &settings).unwrap();
    let settings = RohfSettings {
        occupation: occupation.clone(),
        ..RohfSettings::new(TIGHT_SCF)
    };
    let restricted_open = rohf(&system, &mut jk, &settings).unwrap();
    let restricted_open = restricted_open.with_fock_matrices(&system, &mut jk);
    let restricted = (molecule.multiplicity() == 1).then(|| rhf(&system, &mut jk, &ScfSettings::new(TIGHT_SCF)).unwrap());

    let cores = cores(&system);
    let numbers = |CcsdTResult {
                       ccsd, triples_energy, ..
                   }| [ccsd.correlation_energy, ccsd.t1_diagnostic, triples_energy];
    [BlockSource::from(jk.eri()), BlockSource::from(&factors)].map(|eri| {
        let mut results = vec![
            cores.each_ref().map(|core| {
                numbers(
                    uhf_ccsd_t(
                        &unrestricted,
                        core,
                        eri,
                        &TIGHT,
                        &budget,
                        &Threads::serial(),
                        &Threads::serial(),
                    )
                    .unwrap(),
                )
            }),
            cores.each_ref().map(|core| {
                numbers(
                    rohf_ccsd_t(
                        &restricted_open,
                        core,
                        eri,
                        &TIGHT,
                        &budget,
                        &Threads::serial(),
                        &Threads::serial(),
                    )
                    .unwrap(),
                )
            }),
            cores.each_ref().map(|core| {
                numbers(
                    rohf_rccsd_t(
                        &restricted_open,
                        core,
                        eri,
                        &TIGHT,
                        &budget,
                        &Threads::serial(),
                        &Threads::serial(),
                    )
                    .unwrap(),
                )
            }),
        ];
        if let Some(restricted) = &restricted {
            results.push(cores.each_ref().map(|core| {
                numbers(rhf_ccsd_t(restricted, core, eri, &TIGHT, &budget, &Threads::serial(), &Threads::serial()).unwrap())
            }));
        }
        results
    })
}

fn compare(name: &str, computed: &[[Numbers; 3]], expected: &[[Numbers; 3]], tolerance: f64) {
    assert_eq!(computed.len(), expected.len(), "{name}");
    for (method, (computed, expected)) in computed.iter().zip(expected).enumerate() {
        for (&[energy, t1, triples], &[expected_energy, expected_t1, expected_triples]) in computed.iter().zip(expected) {
            assert_approx_eq!(abs => energy, expected_energy, tolerance, "{name}, method {method}");
            // Not variational, so its error is that of the amplitudes.
            assert_approx_eq!(abs => t1, expected_t1, 10.0 * tolerance, "{name}, method {method}, T₁");
            assert_approx_eq!(abs => triples, expected_triples, tolerance, "{name}, method {method}, (T)");
        }
    }
}

/// Compares all results for a Π state with those of PySCF's equations.
fn compare_with_pyscf(name: &str, reference: &AxialReference) {
    let molecule = molecule(reference.atoms, reference.charge, 2);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    let results = solve(&molecule, &basis, &axial(&molecule, &basis), &SpinOccupation::default());
    for (integrals, results) in ["exact", "Cholesky"].iter().zip(results) {
        compare(&format!("{name}, {integrals}"), &results, &reference.results(), 1e-9);
    }
}

#[test]
fn test_hydroxyl_vs_pyscf() {
    compare_with_pyscf("OH", &OH);
}

#[test]
fn test_methylidyne_vs_pyscf() {
    compare_with_pyscf("CH", &CH);
}

#[test]
fn test_oxygen_cation_vs_pyscf() {
    compare_with_pyscf("O2⁺", &O2_CATION);
}

#[test]
fn test_mirror_image_in_another_direction() {
    let count = |counts: &[(&str, usize)]| {
        Occupation::PerSymmetry(counts.iter().map(|&(name, n)| (name.parse().unwrap(), n)).collect())
    };
    let occupation = SpinOccupation {
        alpha: count(&[("σ", 3), ("π−", 1)]),
        beta: count(&[("σ", 3)]),
    };
    let length = CH.atoms[1].1[2];
    let direction = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
    let molecule = molecule(&[("C", [0.0; 3]), ("H", direction.map(|x| x * length))], 0, 2);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    for results in solve(&molecule, &basis, &axial(&molecule, &basis), &occupation) {
        compare("CH, π−", &results, &CH.results(), 1e-9);
    }
}

/// Compares the results for orbitals of definite angular momentum with those for real ones, which
/// differ only by a unitary transformation if `m` and `−m` are equally occupied.
fn compare_with_real_orbitals(name: &str, atoms: &[(&str, [f64; 3])], multiplicity: u32, kind: ShellKind) {
    let molecule = molecule(atoms, 0, multiplicity);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
    let default = SpinOccupation::default();
    let real = solve(&molecule, &basis, &Symmetry::detect(&molecule, &basis), &default);
    let axial = solve(&molecule, &basis, &axial(&molecule, &basis), &default);
    for (axial, real) in axial.iter().zip(&real) {
        compare(name, axial, real, 1e-10);
    }
}

#[test]
fn test_closed_shell() {
    let n2 = [("N", [0.4, -0.7, 0.2]), ("N", [1.1, 0.7, 1.6])];
    compare_with_real_orbitals("N2, tilted, Cartesian", &n2, 1, ShellKind::Cartesian);
}

#[test]
fn test_half_filled_pair() {
    let nh = [("N", [0.0; 3]), ("H", [0.0, 0.0, 1.96])];
    compare_with_real_orbitals("NH", &nh, 3, ShellKind::Spherical);
}

#[test]
#[should_panic(expected = "need integrals over functions that have one too")]
fn test_integrals_over_real_functions_panic() {
    let budget = MemoryBudget::unlimited();
    let molecule = molecule(OH.atoms, 0, 2);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    let symmetry = axial(&molecule, &basis);
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let mut jk =
        BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap()).for_axial_densities();
    let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
    let eri = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
    let _ = uhf_ccsd(&reference, &FrozenCore::none(), &eri, &TIGHT, &budget, &Threads::serial());
}
