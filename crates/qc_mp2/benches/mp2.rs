//! `rhf_mp2` and `uhf_mp2` for clusters of water molecules in cc-pVDZ, with exact integrals and
//! with the vectors of a Cholesky decomposition.
//!
//! Run with `cargo bench -p qc_mp2 --bench mp2`.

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
use qc_hartree_fock::{
    UhfSettings,
    rhf,
    uhf,
};
use qc_integral::{
    EriFactors,
    EriTensor,
};
use qc_jk::InCoreJk;
use qc_mp2::{
    rhf_mp2,
    uhf_mp2,
};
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

fn bench_mp2(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let mut group = c.benchmark_group("mp2_water");
    group.sample_size(10);
    // 24 functions and 5 occupied orbitals per molecule.
    for n_molecules in [1, 3] {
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
        let threshold = EriFactors::DEFAULT_CHOLESKY_THRESHOLD;
        let factors = EriFactors::cholesky(&basis, threshold, &budget).unwrap();
        println!("{} functions, {} vectors", basis.n_functions(), factors.n_vectors());
        group.bench_function(BenchmarkId::new("rhf_cholesky", n_molecules), |b| {
            b.iter(|| rhf_mp2(black_box(&restricted), &FrozenCore::none(), &factors, &budget).unwrap())
        });
        group.bench_function(BenchmarkId::new("uhf_cholesky", n_molecules), |b| {
            b.iter(|| uhf_mp2(black_box(&unrestricted), &FrozenCore::none(), &factors, &budget).unwrap())
        });
        group.bench_function(BenchmarkId::new("rhf", n_molecules), |b| {
            b.iter(|| rhf_mp2(black_box(&restricted), &FrozenCore::none(), jk.eri(), &budget).unwrap())
        });
        group.bench_function(BenchmarkId::new("uhf", n_molecules), |b| {
            b.iter(|| uhf_mp2(black_box(&unrestricted), &FrozenCore::none(), jk.eri(), &budget).unwrap())
        });
    }
    group.finish();
}

criterion_group!(benches, bench_mp2);
criterion_main!(benches);
