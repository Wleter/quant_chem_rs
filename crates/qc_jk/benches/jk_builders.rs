//! `InCoreJk` and `FactorizedJk` for one density: J only, K only and both together. `BlockJk`
//! beside `InCoreJk` and `FactorizedBlockJk` beside `FactorizedJk` for both matrices of a density
//! with the symmetry of the molecule.
//!
//! Run with `cargo bench -p qc_jk --bench jk_builders`. `reference_scripts/jk_timing.py` times
//! PySCF for the same numbers of functions, vectors and orbitals.

use std::hint::black_box;
use std::num::NonZeroUsize;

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
    EriFactorBlocks,
    EriFactors,
    EriTensor,
};
use qc_jk::{
    BlockJk,
    FactorizedBlockJk,
    FactorizedJk,
    InCoreJk,
    JkBuilder,
    JkRequest,
};
use qc_matrix::Matrix;
use qc_parallel::Threads;
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};
use qc_symmetry::{
    Symmetry,
    SymmetryAdaptedBasis,
    SymmetryLabel,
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

/// Returns s primitives with each of `exponents` at `n` points of a cubic grid. The contraction
/// time depends only on the numbers of functions, vectors and orbitals, and these are the cheapest
/// integrals to compute.
fn s_functions(n: usize, exponents: &[f64]) -> AoBasis {
    (0..n)
        .map(|i| [i % 5, i / 5 % 5, i / 25].map(|x| 1.5 * x as f64))
        .flat_map(|center| {
            exponents
                .iter()
                .map(move |&exponent| Shell::new(center, 0, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap())
        })
        .collect()
}

/// Returns the density of `n / 5` occupied orbitals, about their number in a double-zeta basis.
fn density(n: usize) -> Matrix {
    let orbitals = Matrix::from_fn(n, n / 5, |i, a| ((i * (a + 1)) as f64 + 0.3 * i as f64).sin());
    &orbitals * orbitals.transpose()
}

fn bench_builder(c: &mut Criterion, name: &str, builder: &mut dyn JkBuilder) {
    let n = builder.basis().n_functions();
    let density = density(n);
    let mut group = c.benchmark_group(name);
    group.sample_size(20);
    for request in [JkRequest::J, JkRequest::K, JkRequest::JK] {
        group.bench_function(BenchmarkId::new(format!("{request:?}"), n), |b| {
            b.iter(|| builder.build(black_box(&[density.as_ref()]), request))
        });
    }
    group.finish();
}

fn bench_jk_builders(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    for n in [24, 50, 100] {
        let basis = s_functions(n, &[0.5]);
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        bench_builder(c, "in_core_jk", &mut InCoreJk::new(eri));

        // Five auxiliary functions per basis function, a usual ratio.
        let auxiliary = s_functions(n, &[0.4, 1.2, 3.6, 10.8, 32.4]);
        let factors = EriFactors::density_fitting(&basis, &auxiliary, &budget).unwrap();
        assert_eq!(factors.n_vectors(), 5 * n, "linearly dependent auxiliary functions");
        bench_builder(c, "factorized_jk", &mut FactorizedJk::new(factors));
    }
}

/// Times both matrices of one density with the symmetry of the molecule: with the plain tensor
/// (`plain`), with one block (`one_block`) and with the blocks of `symmetry` (`blocks`), each also
/// with the vectors of a Cholesky decomposition. One block also with six threads (`6_threads`),
/// which a small molecule should not be slower with. For linear molecules also with both over
/// functions with a definite angular momentum (`axial`), and for a density with different blocks
/// for `m` and `−m` (`axial_different_m`).
fn bench_symmetry(c: &mut Criterion, name: &str, basis: &AoBasis, symmetry: &Symmetry) {
    let budget = MemoryBudget::unlimited();
    let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
    let blocks = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
    // Random orbitals, a fifth of those with each label. They are the same for both components of
    // a degenerate pair, so that the density has the full symmetry of a linear molecule.
    let n = basis.n_functions();
    let density = |factor: &dyn Fn(SymmetryLabel) -> f64| {
        let mut density = Matrix::zeros(n, n);
        for block in adapted.blocks() {
            let (functions, factor) = (block.functions(), factor(block.label()));
            let coefficients = |i: usize, a: usize| {
                let position = functions.clone().position(|function| function == i);
                position.map_or(0.0, |k| ((k * (a + 1)) as f64 + 0.3 * factor * k as f64).sin())
            };
            let orbitals = adapted.transform() * &Matrix::from_fn(n, functions.len().div_ceil(5), coefficients);
            density.add_product(1.0, orbitals.as_ref(), orbitals.transpose());
        }
        density
    };
    let symmetric = density(&|_| 1.0);

    let without = SymmetryAdaptedBasis::new(&Symmetry::None, basis);
    let one_block = EriBlocks::compute(&without, 0.0, &budget, &Threads::serial()).unwrap();
    let one_block_again = EriBlocks::compute(&without, 0.0, &budget, &Threads::serial()).unwrap();
    let threads = Threads::new(NonZeroUsize::new(6).unwrap()).unwrap();
    let tensor = EriTensor::compute(basis, 0.0, &budget).unwrap();
    let threshold = EriFactors::DEFAULT_CHOLESKY_THRESHOLD;
    let factors = EriFactors::cholesky(basis, threshold, &budget).unwrap();
    println!("{name}: {n} functions, {} vectors", factors.n_vectors());
    let factor_blocks = |adapted| {
        FactorizedBlockJk::new(EriFactorBlocks::cholesky(adapted, threshold, &budget, &Threads::serial()).unwrap())
    };
    let mut builders: Vec<(&str, Box<dyn JkBuilder + '_>)> = vec![
        ("plain", Box::new(InCoreJk::new(tensor))),
        ("one_block", Box::new(BlockJk::new(one_block))),
        ("vectors/plain", Box::new(FactorizedJk::new(factors))),
        ("vectors/one_block", Box::new(factor_blocks(&without))),
        (
            "one_block/6_threads",
            Box::new(BlockJk::new(one_block_again).with_threads(&threads)),
        ),
        (
            "vectors/one_block/6_threads",
            Box::new(factor_blocks(&without).with_threads(&threads)),
        ),
    ];
    if *symmetry != Symmetry::None {
        builders.push(("blocks", Box::new(BlockJk::new(blocks))));
        builders.push(("vectors/blocks", Box::new(factor_blocks(&adapted))));
    }
    if matches!(symmetry, Symmetry::Linear(_)) {
        let axial = EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
        builders.push(("axial", Box::new(BlockJk::new(axial))));
        let factors = EriFactorBlocks::cholesky_axial(&adapted, threshold, &budget, &Threads::serial()).unwrap();
        builders.push(("vectors/axial", Box::new(FactorizedBlockJk::new(factors))));
    }
    let mut group = c.benchmark_group(format!("symmetry_jk/{name}"));
    group.sample_size(20);
    let mut bench = |kind: &str, builder: &mut dyn JkBuilder, density: &Matrix| {
        group.bench_function(kind, |b| {
            b.iter(|| builder.build(black_box(&[density.as_ref()]), JkRequest::JK))
        });
    };
    for (kind, builder) in &mut builders {
        bench(kind, builder.as_mut(), &symmetric);
    }
    if matches!(symmetry, Symmetry::Linear(_)) {
        // Other orbitals for the functions in the places of the sines, which stand for −m.
        let different = density(&|label| {
            let irrep = label.axial_irrep();
            if irrep > irrep.inverse() { 2.0 } else { 1.0 }
        });
        let eri = EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
        let mut builder = BlockJk::new(eri).for_axial_densities();
        bench("axial_different_m", &mut builder, &different);
        let factors = EriFactorBlocks::cholesky_axial(&adapted, threshold, &budget, &Threads::serial()).unwrap();
        let mut builder = FactorizedBlockJk::new(factors).for_axial_densities();
        bench("vectors/axial_different_m", &mut builder, &different);
    }
    group.finish();
}

fn bench_block_jk(c: &mut Criterion) {
    for (name, atoms, basis_set) in SYSTEMS {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, basis_set, ShellKind::Spherical);
        bench_symmetry(c, name, &basis, &Symmetry::detect(&molecule, &basis));
    }
    for n in [6, 12, 24, 50, 100] {
        bench_symmetry(c, &format!("s_functions_{n}"), &s_functions(n, &[0.5]), &Symmetry::None);
    }
}

criterion_group!(benches, bench_jk_builders, bench_block_jk);
criterion_main!(benches);
