//! `rhf_mp2` and `uhf_mp2` for clusters of water molecules in cc-pVDZ, with exact integrals and
//! with the vectors of a Cholesky decomposition, plain (`cholesky`) and as a single symmetry block
//! (`cholesky_one_block`). `mp2_symmetry` compares all forms of the integrals for molecules with 2
//! and 8 irreps, for linear ones also integrals over functions with a definite angular momentum
//! about the axis (`axial`), for which the orbitals can be a solution with a definite angular
//! momentum too (`axial_orbitals`).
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
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    UhfSettings,
    rhf,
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
use qc_mp2::{
    rhf_mp2,
    uhf_mp2,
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
            b.iter(|| {
                rhf_mp2(
                    black_box(&restricted),
                    &FrozenCore::none(),
                    &factors,
                    &budget,
                    &Threads::serial(),
                )
                .unwrap()
            })
        });
        group.bench_function(BenchmarkId::new("uhf_cholesky", n_molecules), |b| {
            b.iter(|| {
                uhf_mp2(
                    black_box(&unrestricted),
                    &FrozenCore::none(),
                    &factors,
                    &budget,
                    &Threads::serial(),
                )
                .unwrap()
            })
        });
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        let one_block = EriFactorBlocks::cholesky(&adapted, threshold, &budget, &Threads::serial()).unwrap();
        group.bench_function(BenchmarkId::new("rhf_cholesky_one_block", n_molecules), |b| {
            b.iter(|| {
                rhf_mp2(
                    black_box(&restricted),
                    &FrozenCore::none(),
                    &one_block,
                    &budget,
                    &Threads::serial(),
                )
                .unwrap()
            })
        });
        group.bench_function(BenchmarkId::new("uhf_cholesky_one_block", n_molecules), |b| {
            b.iter(|| {
                uhf_mp2(
                    black_box(&unrestricted),
                    &FrozenCore::none(),
                    &one_block,
                    &budget,
                    &Threads::serial(),
                )
                .unwrap()
            })
        });
        group.bench_function(BenchmarkId::new("rhf", n_molecules), |b| {
            b.iter(|| {
                rhf_mp2(
                    black_box(&restricted),
                    &FrozenCore::none(),
                    jk.eri(),
                    &budget,
                    &Threads::serial(),
                )
                .unwrap()
            })
        });
        group.bench_function(BenchmarkId::new("uhf", n_molecules), |b| {
            b.iter(|| {
                uhf_mp2(
                    black_box(&unrestricted),
                    &FrozenCore::none(),
                    jk.eri(),
                    &budget,
                    &Threads::serial(),
                )
                .unwrap()
            })
        });
    }
    group.finish();
}

fn bench_symmetry(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let core = FrozenCore::none();
    let he_h2 = [("He", [3.0, 0.0, 5.0]), ("H", [0.0, 0.0, 0.7]), ("H", [0.0, 0.0, -0.7])];
    let he2 = [("He", [0.0, 0.0, 2.8]), ("He", [0.0, 0.0, -2.8])];
    let n2 = [("N", [0.0, 0.0, 1.037]), ("N", [0.0, 0.0, -1.037])];
    let mut group = c.benchmark_group("mp2_symmetry");
    group.sample_size(20);
    for (name, atoms, basis_set) in [
        ("he_h2", he_h2.as_slice(), AUG_CC_PVTZ),
        ("he2", &he2, AUG_CC_PVTZ),
        ("n2", &n2, CC_PVDZ_HCNO),
        ("n2_aug", &n2, AUG_CC_PVTZ_N),
    ] {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, basis_set, ShellKind::Spherical);
        let symmetry = Symmetry::detect(&molecule, &basis);
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let mut jk = InCoreJk::new(EriTensor::compute(&basis, 1e-12, &budget).unwrap());
        let reference = rhf(&system, &mut jk, &ScfSettings::new(CONVERGENCE)).unwrap();
        let threshold = EriFactors::DEFAULT_CHOLESKY_THRESHOLD;
        let factors = EriFactors::cholesky(&basis, threshold, &budget).unwrap();
        group.bench_function(format!("{name}/vectors/plain"), |b| {
            b.iter(|| rhf_mp2(black_box(&reference), &core, &factors, &budget, &Threads::serial()).unwrap())
        });
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let factors = EriFactorBlocks::cholesky(&adapted, threshold, &budget, &Threads::serial()).unwrap();
        group.bench_function(format!("{name}/vectors/blocks"), |b| {
            b.iter(|| rhf_mp2(black_box(&reference), &core, &factors, &budget, &Threads::serial()).unwrap())
        });
        let blocks = EriBlocks::compute(&adapted, 1e-12, &budget, &Threads::serial()).unwrap();
        group.bench_function(format!("{name}/exact/blocks"), |b| {
            b.iter(|| rhf_mp2(black_box(&reference), &core, &blocks, &budget, &Threads::serial()).unwrap())
        });
        if let Symmetry::Linear(linear) = &symmetry {
            let axial = EriBlocks::compute_axial(&adapted, 1e-12, &budget, &Threads::serial()).unwrap();
            group.bench_function(format!("{name}/exact/axial"), |b| {
                b.iter(|| rhf_mp2(black_box(&reference), &core, &axial, &budget, &Threads::serial()).unwrap())
            });
            let factors = EriFactorBlocks::cholesky_axial(&adapted, threshold, &budget, &Threads::serial()).unwrap();
            group.bench_function(format!("{name}/vectors/axial"), |b| {
                b.iter(|| rhf_mp2(black_box(&reference), &core, &factors, &budget, &Threads::serial()).unwrap())
            });

            let symmetry = Symmetry::Linear(linear.clone().with_axial_orbitals());
            let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            let eri = EriBlocks::compute_axial(&adapted, 1e-12, &budget, &Threads::serial()).unwrap();
            let mut jk = BlockJk::new(eri).for_axial_densities();
            let reference = rhf(&system, &mut jk, &ScfSettings::new(CONVERGENCE)).unwrap();
            group.bench_function(format!("{name}/exact/axial_orbitals"), |b| {
                b.iter(|| rhf_mp2(black_box(&reference), &core, &axial, &budget, &Threads::serial()).unwrap())
            });
            group.bench_function(format!("{name}/vectors/axial_orbitals"), |b| {
                b.iter(|| rhf_mp2(black_box(&reference), &core, &factors, &budget, &Threads::serial()).unwrap())
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_mp2, bench_symmetry);
criterion_main!(benches);
