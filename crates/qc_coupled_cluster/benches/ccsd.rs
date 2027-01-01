//! CCSD for one and two water molecules in cc-pVDZ, and for He–H₂ and the doublet H–H₂ in
//! aug-cc-pVTZ, which have few occupied and many empty orbitals. `ccsd_symmetry` compares integrals
//! in symmetry blocks with the same ones in one block. For closed shells with 2 and 8 irreps these
//! are exact ones and the vectors of a Cholesky decomposition, for which `plain` is without blocks,
//! and for open shells with 2 (H–H₂) and 8 irreps (O₂) exact ones. For linear molecules `axial`
//! are integrals over functions with a definite angular momentum about the axis. `ccsd_pi_state`
//! compares both kinds of orbitals for O₂⁺, which has one unpaired π electron. `ccsd_t` has the
//! correction (T) for closed shells and for O₂, the names with `uhf` with separate orbitals of both
//! spins, those with `rohf` and `rccsd` with restricted open-shell orbitals and independent or
//! restricted amplitudes, as the difference between calculations with and without it that stop
//! after one iteration.
//!
//! `setup` is everything before the first iteration, mostly the transformation of the integrals.
//! `5_iterations` is a calculation with five iterations, including the setup.
//!
//! Run with `cargo bench -p qc_coupled_cluster --bench ccsd`.

use std::hint::black_box;

use criterion::{
    BenchmarkId,
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_basis::test_utils::{
    CC_PVDZ,
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_coupled_cluster::{
    CcsdConvergence,
    CcsdSettings,
    rhf_ccsd,
    rhf_ccsd_t,
    rohf_ccsd,
    rohf_ccsd_t,
    rohf_rccsd,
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
    EriFactors,
    EriTensor,
};
use qc_jk::{
    BlockJk,
    InCoreJk,
};
use qc_operator::CorePotentials;
use qc_orbital_integrals::FrozenCore;
use qc_parallel::Threads;
use qc_scf::{
    Convergence,
    ScfSettings,
    ScfSystem,
};
use qc_shell::ShellKind;
use qc_symmetry::{
    PlanarSymmetry,
    Symmetry,
    SymmetryAdaptedBasis,
};
use qc_utils::memory::MemoryBudget;

/// The aug-cc-pVTZ basis set of H and He in Basis Set Exchange JSON.
const AUG_CC_PVTZ: &str = include_str!("../../../basis_files/aug-cc-pvtz_h_he.json");

/// The aug-cc-pVTZ basis set of N in Basis Set Exchange JSON.
const AUG_CC_PVTZ_N: &str = include_str!("../../../basis_files/aug-cc-pvtz_n.json");

const CONVERGENCE: Convergence = Convergence {
    energy: 1e-10,
    commutator: 1e-7,
    max_iterations: 100,
};

/// The parts of a calculation that are measured, with their numbers of iterations.
const PARTS: [(&str, usize); 2] = [("setup", 0), ("5_iterations", 5)];

/// Settings that do all iterations, because the thresholds are never met.
fn settings(max_iterations: usize) -> CcsdSettings {
    CcsdSettings::new(CcsdConvergence {
        amplitudes: 0.0,
        energy: 0.0,
        max_iterations,
    })
}

fn bench_water(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let threads = Threads::serial();
    let core = FrozenCore::none();
    let mut group = c.benchmark_group("ccsd_water");
    group.sample_size(10);
    // 24 functions and 5 occupied orbitals per molecule.
    for n_molecules in [1, 2] {
        let atoms: Vec<_> = (0..n_molecules)
            .flat_map(|i| {
                let z = 5.5 * i as f64;
                [
                    ("O", [0.0, -0.1432, z]),
                    ("H", [1.638, 1.1365, z]),
                    ("H", [-1.638, 1.1365, z]),
                ]
            })
            .collect();
        let water = molecule(&atoms, 0, 1);
        let basis = ao_basis(&water, CC_PVDZ, ShellKind::Spherical);
        let system = ScfSystem::new(&water, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
        let mut jk = InCoreJk::new(EriTensor::compute(&basis, 1e-12, &budget).unwrap());
        let restricted = rhf(&system, &mut jk, &ScfSettings::new(CONVERGENCE)).unwrap();
        let unrestricted = uhf(&system, &mut jk, &UhfSettings::new(CONVERGENCE)).unwrap();
        let restricted_open = rohf(&system, &mut jk, &RohfSettings::new(CONVERGENCE)).unwrap();
        let restricted_open = restricted_open.with_fock_matrices(&system, &mut jk);
        let factors = EriFactors::cholesky(&basis, EriFactors::DEFAULT_CHOLESKY_THRESHOLD, &budget).unwrap();
        let without = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        let one_block =
            EriFactorBlocks::cholesky(&without, EriFactors::DEFAULT_CHOLESKY_THRESHOLD, &budget, &Threads::serial())
                .unwrap();
        for (part, max_iterations) in PARTS {
            let settings = settings(max_iterations);
            group.bench_function(BenchmarkId::new(format!("rhf/{part}"), n_molecules), |b| {
                b.iter(|| rhf_ccsd(black_box(&restricted), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
            });
            group.bench_function(BenchmarkId::new(format!("uhf/{part}"), n_molecules), |b| {
                b.iter(|| uhf_ccsd(black_box(&unrestricted), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
            });
            group.bench_function(BenchmarkId::new(format!("rohf/{part}"), n_molecules), |b| {
                b.iter(|| rohf_ccsd(black_box(&restricted_open), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
            });
            group.bench_function(BenchmarkId::new(format!("rohf_rccsd/{part}"), n_molecules), |b| {
                b.iter(|| {
                    rohf_rccsd(black_box(&restricted_open), &core, jk.eri(), &settings, &budget, &threads).unwrap_err()
                })
            });
            if max_iterations == 0 {
                group.bench_function(BenchmarkId::new("rhf_cholesky/setup", n_molecules), |b| {
                    b.iter(|| rhf_ccsd(black_box(&restricted), &core, &factors, &settings, &budget, &threads).unwrap_err())
                });
                group.bench_function(BenchmarkId::new("rhf_cholesky_one_block/setup", n_molecules), |b| {
                    b.iter(|| rhf_ccsd(black_box(&restricted), &core, &one_block, &settings, &budget, &threads).unwrap_err())
                });
            }
        }
    }
    group.finish();
}

fn bench_he_h2(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let threads = Threads::serial();
    // 69 functions and 2 occupied orbitals.
    let he_h2 = molecule(
        &[("He", [3.0, 0.0, 5.0]), ("H", [0.0, 0.0, 0.7]), ("H", [0.0, 0.0, -0.7])],
        0,
        1,
    );
    let basis = ao_basis(&he_h2, AUG_CC_PVTZ, ShellKind::Spherical);
    let system = ScfSystem::new(&he_h2, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
    let mut jk = InCoreJk::new(EriTensor::compute(&basis, 1e-12, &budget).unwrap());
    let restricted = rhf(&system, &mut jk, &ScfSettings::new(CONVERGENCE)).unwrap();
    let unrestricted = uhf(&system, &mut jk, &UhfSettings::new(CONVERGENCE)).unwrap();
    let core = FrozenCore::none();
    let mut group = c.benchmark_group("ccsd_he_h2");
    group.sample_size(10);
    for (part, max_iterations) in PARTS {
        let settings = settings(max_iterations);
        group.bench_function(format!("rhf/{part}"), |b| {
            b.iter(|| rhf_ccsd(black_box(&restricted), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
        });
        group.bench_function(format!("uhf/{part}"), |b| {
            b.iter(|| uhf_ccsd(black_box(&unrestricted), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
        });
    }
    group.finish();
}

fn bench_h_h2(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let threads = Threads::serial();
    // 69 functions, a closed and an open orbital.
    let h_h2 = molecule(
        &[("H", [3.0, 0.0, 5.0]), ("H", [0.0, 0.0, 0.7]), ("H", [0.0, 0.0, -0.7])],
        0,
        2,
    );
    let basis = ao_basis(&h_h2, AUG_CC_PVTZ, ShellKind::Spherical);
    let system = ScfSystem::new(&h_h2, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
    let mut jk = InCoreJk::new(EriTensor::compute(&basis, 1e-12, &budget).unwrap());
    let solution = rohf(&system, &mut jk, &RohfSettings::new(CONVERGENCE)).unwrap();
    let reference = solution.with_fock_matrices(&system, &mut jk);
    let core = FrozenCore::none();
    let mut group = c.benchmark_group("ccsd_h_h2");
    group.sample_size(10);
    for (part, max_iterations) in PARTS {
        let settings = settings(max_iterations);
        group.bench_function(format!("rohf/{part}"), |b| {
            b.iter(|| rohf_ccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
        });
        group.bench_function(format!("rohf_rccsd/{part}"), |b| {
            b.iter(|| rohf_rccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
        });
    }
    group.finish();
}

fn bench_symmetry(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let threads = Threads::serial();
    let core = FrozenCore::none();
    let mut group = c.benchmark_group("ccsd_symmetry");
    group.sample_size(10);
    let he_h2 = [("He", [3.0, 0.0, 5.0]), ("H", [0.0, 0.0, 0.7]), ("H", [0.0, 0.0, -0.7])];
    let he2 = [("He", [0.0, 0.0, 2.8]), ("He", [0.0, 0.0, -2.8])];
    let n2 = [("N", [0.0, 0.0, 1.037]), ("N", [0.0, 0.0, -1.037])];
    for (name, atoms, basis_set) in [
        ("he_h2", he_h2.as_slice(), AUG_CC_PVTZ),
        ("he2", &he2, AUG_CC_PVTZ),
        ("n2", &n2, CC_PVDZ_HCNO),
        ("n2_aug", &n2, AUG_CC_PVTZ_N),
    ] {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, basis_set, ShellKind::Spherical);
        for (form, symmetry) in [("one_block", Symmetry::None), ("blocks", Symmetry::detect(&molecule, &basis))] {
            if (name, form) == ("n2_aug", "one_block") {
                // Too slow to be repeated.
                continue;
            }
            let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            let mut jk = BlockJk::new(EriBlocks::compute(&adapted, 1e-12, &budget, &Threads::serial()).unwrap());
            let reference = rhf(&system, &mut jk, &ScfSettings::new(CONVERGENCE)).unwrap();
            let threshold = EriFactors::DEFAULT_CHOLESKY_THRESHOLD;
            let factors = EriFactorBlocks::cholesky(&adapted, threshold, &budget, &Threads::serial()).unwrap();
            for (part, max_iterations) in PARTS {
                let settings = settings(max_iterations);
                group.bench_function(format!("{name}/{part}/{form}"), |b| {
                    b.iter(|| rhf_ccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
                });
                group.bench_function(format!("{name}/{part}/vectors/{form}"), |b| {
                    b.iter(|| rhf_ccsd(black_box(&reference), &core, &factors, &settings, &budget, &threads).unwrap_err())
                });
            }
            if matches!(symmetry, Symmetry::Linear(_)) {
                let axial = EriBlocks::compute_axial(&adapted, 1e-12, &budget, &Threads::serial()).unwrap();
                let factors = EriFactorBlocks::cholesky_axial(&adapted, threshold, &budget, &Threads::serial()).unwrap();
                for (part, max_iterations) in PARTS {
                    let settings = settings(max_iterations);
                    group.bench_function(format!("{name}/{part}/axial"), |b| {
                        b.iter(|| rhf_ccsd(black_box(&reference), &core, &axial, &settings, &budget, &threads).unwrap_err())
                    });
                    group.bench_function(format!("{name}/{part}/vectors/axial"), |b| {
                        b.iter(|| {
                            rhf_ccsd(black_box(&reference), &core, &factors, &settings, &budget, &threads).unwrap_err()
                        })
                    });
                }
            }
            if symmetry == Symmetry::None {
                let factors = EriFactors::cholesky(&basis, threshold, &budget).unwrap();
                group.bench_function(format!("{name}/setup/vectors/plain"), |b| {
                    b.iter(|| rhf_ccsd(black_box(&reference), &core, &factors, &settings(0), &budget, &threads).unwrap_err())
                });
            }
        }
    }

    let h_h2 = [("H", [3.0, 0.0, 5.0]), ("H", [0.0, 0.0, 0.7]), ("H", [0.0, 0.0, -0.7])];
    let o2 = [("O", [0.0, 0.0, 1.141]), ("O", [0.0, 0.0, -1.141])];
    for (name, atoms, multiplicity, basis_set) in [("h_h2", h_h2.as_slice(), 2, AUG_CC_PVTZ), ("o2", &o2, 3, CC_PVDZ_HCNO)] {
        let molecule = molecule(atoms, 0, multiplicity);
        let basis = ao_basis(&molecule, basis_set, ShellKind::Spherical);
        for (form, symmetry) in [("one_block", Symmetry::None), ("blocks", Symmetry::detect(&molecule, &basis))] {
            let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            let mut jk = BlockJk::new(EriBlocks::compute(&adapted, 1e-12, &budget, &Threads::serial()).unwrap());
            let solution = rohf(&system, &mut jk, &RohfSettings::new(CONVERGENCE)).unwrap();
            let reference = solution.with_fock_matrices(&system, &mut jk);
            for (part, max_iterations) in PARTS {
                let settings = settings(max_iterations);
                group.bench_function(format!("{name}/{part}/{form}"), |b| {
                    b.iter(|| rohf_rccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
                });
                group.bench_function(format!("{name}/{part}/spin_orbitals/{form}"), |b| {
                    b.iter(|| rohf_ccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
                });
            }
            if matches!(symmetry, Symmetry::Linear(_)) {
                let axial = EriBlocks::compute_axial(&adapted, 1e-12, &budget, &Threads::serial()).unwrap();
                for (part, max_iterations) in PARTS {
                    let settings = settings(max_iterations);
                    group.bench_function(format!("{name}/{part}/axial"), |b| {
                        b.iter(|| {
                            rohf_rccsd(black_box(&reference), &core, &axial, &settings, &budget, &threads).unwrap_err()
                        })
                    });
                    group.bench_function(format!("{name}/{part}/spin_orbitals/axial"), |b| {
                        b.iter(|| rohf_ccsd(black_box(&reference), &core, &axial, &settings, &budget, &threads).unwrap_err())
                    });
                }
            }
        }
    }
    group.finish();
}

/// O2⁺ with the unpaired electron in a real π orbital, for which only a plane is left as symmetry,
/// and in one with a definite angular momentum about the axis.
fn bench_pi_state(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let threads = Threads::serial();
    let core = FrozenCore::none();
    let mut group = c.benchmark_group("ccsd_pi_state");
    group.sample_size(10);
    let cation = molecule(&[("O", [0.0, 0.0, 1.055]), ("O", [0.0, 0.0, -1.055])], 1, 2);
    let basis = ao_basis(&cation, CC_PVDZ_HCNO, ShellKind::Spherical);
    let Symmetry::Linear(linear) = Symmetry::detect(&cation, &basis) else {
        panic!("O2⁺ is linear");
    };
    let plane = Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [0.0, 1.0, 0.0]));
    for (form, symmetry) in [
        ("plane", plane),
        ("angular_momentum", Symmetry::Linear(linear.with_axial_orbitals())),
    ] {
        let system = ScfSystem::new(&cation, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let mut jk = BlockJk::new(EriBlocks::compute_axial(&adapted, 1e-12, &budget, &Threads::serial()).unwrap());
        if symmetry.has_axial_orbitals() {
            jk = jk.for_axial_densities();
        }
        let unrestricted = uhf(&system, &mut jk, &UhfSettings::new(CONVERGENCE)).unwrap();
        let solution = rohf(&system, &mut jk, &RohfSettings::new(CONVERGENCE)).unwrap();
        let restricted_open = solution.with_fock_matrices(&system, &mut jk);
        for (part, max_iterations) in PARTS {
            let settings = settings(max_iterations);
            group.bench_function(format!("uhf/{part}/{form}"), |b| {
                b.iter(|| uhf_ccsd(black_box(&unrestricted), &core, jk.eri(), &settings, &budget, &threads).unwrap_err())
            });
            group.bench_function(format!("rohf_rccsd/{part}/{form}"), |b| {
                b.iter(|| {
                    rohf_rccsd(black_box(&restricted_open), &core, jk.eri(), &settings, &budget, &threads).unwrap_err()
                })
            });
        }
    }
    group.finish();
}

fn bench_triples(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let threads = Threads::serial();
    let core = FrozenCore::none();
    let mut group = c.benchmark_group("ccsd_t");
    group.sample_size(10);
    // Thresholds that every iteration meets.
    let settings = CcsdSettings::new(CcsdConvergence {
        amplitudes: f64::MAX,
        energy: f64::MAX,
        max_iterations: 1,
    });
    let water = |z| {
        [
            ("O", [0.0, -0.1432, z]),
            ("H", [1.638, 1.1365, z]),
            ("H", [-1.638, 1.1365, z]),
        ]
    };
    let two_waters = [water(0.0), water(5.5)].concat();
    let he_h2 = [("He", [3.0, 0.0, 5.0]), ("H", [0.0, 0.0, 0.7]), ("H", [0.0, 0.0, -0.7])];
    let he2 = [("He", [0.0, 0.0, 2.8]), ("He", [0.0, 0.0, -2.8])];
    let n2 = [("N", [0.0, 0.0, 1.037]), ("N", [0.0, 0.0, -1.037])];
    let o2 = [("O", [0.0, 0.0, 1.14]), ("O", [0.0, 0.0, -1.14])];
    for (name, atoms, basis_set, has_symmetry) in [
        ("1_water", water(0.0).as_slice(), CC_PVDZ, false),
        ("2_waters", &two_waters, CC_PVDZ, false),
        ("he_h2/one_block", &he_h2, AUG_CC_PVTZ, false),
        ("he_h2/blocks", &he_h2, AUG_CC_PVTZ, true),
        ("he2/one_block", &he2, AUG_CC_PVTZ, false),
        ("he2/axial", &he2, AUG_CC_PVTZ, true),
        ("n2/one_block", &n2, CC_PVDZ_HCNO, false),
        ("n2/axial", &n2, CC_PVDZ_HCNO, true),
        ("n2_aug/axial", &n2, AUG_CC_PVTZ_N, true),
        ("o2/one_block", &o2, CC_PVDZ_HCNO, false),
        ("o2/axial", &o2, CC_PVDZ_HCNO, true),
    ] {
        let is_closed = !name.starts_with("o2");
        let molecule = molecule(atoms, 0, if is_closed { 1 } else { 3 });
        let basis = ao_basis(&molecule, basis_set, ShellKind::Spherical);
        let symmetry = if has_symmetry {
            Symmetry::detect(&molecule, &basis)
        } else {
            Symmetry::None
        };
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        // Over real functions if the molecule is not linear.
        let mut jk = BlockJk::new(EriBlocks::compute_axial(&adapted, 1e-12, &budget, &Threads::serial()).unwrap());
        if is_closed {
            let reference = rhf(&system, &mut jk, &ScfSettings::new(CONVERGENCE)).unwrap();
            group.bench_function(format!("{name}/without"), |b| {
                b.iter(|| rhf_ccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap())
            });
            group.bench_function(format!("{name}/with"), |b| {
                b.iter(|| {
                    rhf_ccsd_t(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads, &threads).unwrap()
                })
            });
        }
        let reference = uhf(&system, &mut jk, &UhfSettings::new(CONVERGENCE)).unwrap();
        group.bench_function(format!("{name}/uhf_without"), |b| {
            b.iter(|| uhf_ccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap())
        });
        group.bench_function(format!("{name}/uhf_with"), |b| {
            b.iter(|| uhf_ccsd_t(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads, &threads).unwrap())
        });
        if !is_closed {
            let result = rohf(&system, &mut jk, &RohfSettings::new(CONVERGENCE)).unwrap();
            let reference = result.with_fock_matrices(&system, &mut jk);
            group.bench_function(format!("{name}/rohf_without"), |b| {
                b.iter(|| rohf_ccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap())
            });
            group.bench_function(format!("{name}/rohf_with"), |b| {
                b.iter(|| {
                    rohf_ccsd_t(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads, &threads).unwrap()
                })
            });
            group.bench_function(format!("{name}/rccsd_without"), |b| {
                b.iter(|| rohf_rccsd(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads).unwrap())
            });
            group.bench_function(format!("{name}/rccsd_with"), |b| {
                b.iter(|| {
                    rohf_rccsd_t(black_box(&reference), &core, jk.eri(), &settings, &budget, &threads, &threads).unwrap()
                })
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_water,
    bench_he_h2,
    bench_h_h2,
    bench_symmetry,
    bench_pi_state,
    bench_triples
);
criterion_main!(benches);
