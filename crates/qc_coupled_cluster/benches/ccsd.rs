//! CCSD for one and two water molecules in cc-pVDZ.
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
    ao_basis,
    molecule,
};
use qc_coupled_cluster::{
    CcsdConvergence,
    CcsdSettings,
    rhf_ccsd,
    rohf_ccsd,
    uhf_ccsd,
};
use qc_hartree_fock::{
    RohfSettings,
    UhfSettings,
    rhf,
    rohf,
    uhf,
};
use qc_integral::{
    EriFactors,
    EriTensor,
};
use qc_jk::InCoreJk;
use qc_operator::CorePotentials;
use qc_orbital_integrals::FrozenCore;
use qc_scf::{
    Convergence,
    ScfSettings,
    ScfSystem,
};
use qc_shell::ShellKind;
use qc_symmetry::Symmetry;
use qc_utils::memory::MemoryBudget;

const CONVERGENCE: Convergence = Convergence {
    energy: 1e-10,
    commutator: 1e-7,
    max_iterations: 100,
};

fn bench_ccsd(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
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
        let semicanonical = restricted_open.semicanonical(&system, &mut jk).unwrap();
        let factors = EriFactors::cholesky(&basis, EriFactors::DEFAULT_CHOLESKY_THRESHOLD, &budget).unwrap();
        for (part, max_iterations) in [("setup", 0), ("5_iterations", 5)] {
            // Never met, so all iterations are done.
            let settings = CcsdSettings::new(CcsdConvergence {
                amplitudes: 0.0,
                energy: 0.0,
                max_iterations,
            });
            group.bench_function(BenchmarkId::new(format!("rhf/{part}"), n_molecules), |b| {
                b.iter(|| rhf_ccsd(black_box(&restricted), &core, jk.eri(), &settings, &budget).unwrap_err())
            });
            group.bench_function(BenchmarkId::new(format!("uhf/{part}"), n_molecules), |b| {
                b.iter(|| uhf_ccsd(black_box(&unrestricted), &core, jk.eri(), &settings, &budget).unwrap_err())
            });
            group.bench_function(BenchmarkId::new(format!("rohf/{part}"), n_molecules), |b| {
                b.iter(|| rohf_ccsd(black_box(&semicanonical), &core, jk.eri(), &settings, &budget).unwrap_err())
            });
            if max_iterations == 0 {
                group.bench_function(BenchmarkId::new("rhf_cholesky/setup", n_molecules), |b| {
                    b.iter(|| rhf_ccsd(black_box(&restricted), &core, &factors, &settings, &budget).unwrap_err())
                });
            }
        }
    }
    group.finish();
}

criterion_group!(benches, bench_ccsd);
criterion_main!(benches);
