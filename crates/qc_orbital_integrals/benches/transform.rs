//! `transform` to the integrals `(ia|jb)` over occupied and empty orbitals, as MP2 needs them.
//! `BlockHalfTransformed` beside it and beside `HalfTransformed` for orbitals of molecules.
//!
//! Run with `cargo bench -p qc_orbital_integrals --bench transform`.

use std::hint::black_box;

use criterion::{
    BenchmarkId,
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_integral::{
    EriBlocks,
    EriTensor,
};
use qc_matrix::Matrix;
use qc_operator::CorePotentials;
use qc_orbital_integrals::{
    BlockHalfTransformed,
    BlockSource,
    CorrelatedOrbitals,
    FrozenCore,
    HalfTransformed,
    OrbitalSet,
    transform,
};
use qc_parallel::Threads;
use qc_scf::{
    Orbitals,
    ScfSystem,
};
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};
use qc_symmetry::{
    Symmetry,
    SymmetryAdaptedBasis,
};
use qc_utils::memory::MemoryBudget;

const AUG_CC_PVTZ: &str = include_str!("../../../basis_files/aug-cc-pvtz_h_he.json");

/// The name of a molecule, its atoms with positions in bohr, and the basis set.
type System = (&'static str, &'static [(&'static str, [f64; 3])], &'static str);

const SYSTEMS: [System; 4] = [
    (
        "HeH2_plane_aug-cc-pVTZ",
        &[("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7]), ("He", [4.0, 0.0, 3.0])],
        AUG_CC_PVTZ,
    ),
    (
        "He2_aug-cc-pVTZ",
        &[("He", [0.0, 0.0, -2.8]), ("He", [0.0, 0.0, 2.8])],
        AUG_CC_PVTZ,
    ),
    (
        "N2_cc-pVDZ",
        &[("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])],
        CC_PVDZ_HCNO,
    ),
    (
        "H2O_plane_cc-pVDZ",
        &[
            ("O", [0.0, 0.0, 0.2217]),
            ("H", [0.0, 1.4309, -0.8867]),
            ("H", [0.0, -1.4309, -0.8867]),
        ],
        CC_PVDZ_HCNO,
    ),
];

/// Returns `n` s functions at the points of a cubic grid. The time of the transformation depends
/// only on the numbers of functions and orbitals, and these are the cheapest integrals to compute.
fn s_functions(n: usize) -> AoBasis {
    (0..n)
        .map(|i| [i % 5, i / 5 % 5, i / 25].map(|x| 1.5 * x as f64))
        .map(|center| Shell::new(center, 0, ShellKind::Spherical, vec![0.5], vec![1.0]).unwrap())
        .collect()
}

fn bench_transform(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let mut group = c.benchmark_group("transform_ovov");
    group.sample_size(10);
    for n in [24, 50, 100] {
        let basis = s_functions(n);
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        // One occupied orbital per five functions, about their number in a double-zeta basis.
        let n_occupied = n / 5;
        let coefficients = |p: usize, i: usize| ((i * (p + 1)) as f64 + 0.3 * i as f64).sin();
        let occupied = Matrix::from_fn(n, n_occupied, |i, p| coefficients(p, i));
        let empty = Matrix::from_fn(n, n - n_occupied, |i, a| coefficients(n_occupied + a, i));
        group.bench_function(BenchmarkId::from_parameter(n), |b| {
            b.iter(|| transform(black_box(&eri), [&occupied, &empty, &occupied, &empty], &budget).unwrap())
        });
    }
    group.finish();
}

/// Returns the occupied, the empty and all orbitals of a Hamiltonian close to the Fock matrix.
fn orbital_sets(system: &ScfSystem<'_>, n_occupied: usize) -> [OrbitalSet; 3] {
    let orbitals = Orbitals::of(system, &system.sap_hamiltonian()).unwrap();
    let split = |n: usize| {
        let occupied: Vec<usize> = (0..n).collect();
        CorrelatedOrbitals::new(&orbitals, &occupied, &FrozenCore::none()).unwrap()
    };
    let CorrelatedOrbitals { occupied, empty } = split(n_occupied);
    [occupied, empty, split(0).empty]
}

/// Times `(ia|jb)`, and `(ab|ip)` with all orbitals `p`, which CCSD needs, for molecules: from the
/// plain tensor (`plain`), with one block (`one_block`), with the symmetry of the molecule for real
/// functions (`blocks`), and for linear molecules with functions of a definite angular momentum
/// about the axis (`axial`).
fn bench_blocks(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    for (name, atoms, basis_set) in SYSTEMS {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, basis_set, ShellKind::Spherical);
        let n_occupied = molecule.n_electrons() as usize / 2;
        let tensor = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let mut group = c.benchmark_group(format!("symmetry_transform/{name}"));
        group.sample_size(20);

        let detected = Symmetry::detect(&molecule, &basis);
        for (kind, symmetry) in [("one_block", &Symmetry::None), ("blocks", &detected), ("axial", &detected)] {
            if kind == "axial" && !matches!(symmetry, Symmetry::Linear(_)) {
                continue;
            }
            let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), symmetry, 1e-8).unwrap();
            let sets = orbital_sets(&system, n_occupied);
            if kind == "one_block" {
                let [i, a, p] = sets.each_ref().map(|set| &set.coefficients);
                group.bench_function("ovov/plain", |b| {
                    b.iter(|| transform(black_box(&tensor), [i, a, i, a], &budget).unwrap())
                });
                let mut integrals = vec![0.0; a.ncols().pow(2) * i.ncols() * p.ncols()];
                group.bench_function("vvop/plain", |b| {
                    b.iter(|| {
                        let half = HalfTransformed::new(black_box(&tensor), [i, p], &budget).unwrap();
                        let pairs = 0..i.ncols() * p.ncols();
                        half.with_bra([a, a], &budget).unwrap().compute(pairs, &mut integrals);
                    })
                });
            }
            let adapted = SymmetryAdaptedBasis::new(symmetry, &basis);
            let eri = if kind == "axial" {
                EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap()
            } else {
                EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap()
            };
            let [occupied, empty, all] = sets.map(|set| BlockSource::from(&eri).arranged(&set));
            for (integrals, bra, ket) in [
                ("ovov", [&occupied, &empty], [&occupied, &empty]),
                ("vvop", [&empty, &empty], [&occupied, &all]),
            ] {
                group.bench_function(format!("{integrals}/{kind}"), |b| {
                    b.iter(|| {
                        let half = BlockHalfTransformed::new(black_box(&eri), ket, &budget, &Threads::serial()).unwrap();
                        half.transform(bra, &budget, &Threads::serial()).unwrap()
                    })
                });
            }
        }
        group.finish();
    }
}

criterion_group!(benches, bench_transform, bench_blocks);
criterion_main!(benches);
