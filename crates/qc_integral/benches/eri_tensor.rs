//! `EriTensor::compute` for single classes of shell quartets and for water clusters, and
//! `EriFactors::cholesky` and `EriFactors::density_fitting` for the clusters.
//!
//! Run with `cargo bench -p qc_integral --bench eri_tensor`. `reference_scripts/eri_timing.py`
//! times PySCF for the same systems. All times include the setup (Boys table, shell pairs,
//! Schwarz bounds). The classes are computed without screening, water without screening and with
//! the default threshold.

use std::hint::black_box;

use criterion::{
    BenchmarkId,
    Criterion,
    Throughput,
    criterion_group,
    criterion_main,
};
use qc_integral::{
    EriFactors,
    EriTensor,
};
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};
use qc_utils::memory::MemoryBudget;

/// Number of shells per class, each on its own centre.
const N_CLASS_SHELLS: usize = 6;

/// Centres in bohr without symmetry.
const CLASS_CENTERS: [[f64; 3]; N_CLASS_SHELLS] = [
    [0.0, 0.1, 0.2],
    [1.4, -0.3, 0.5],
    [-0.6, 1.5, -0.4],
    [0.7, 0.9, 1.8],
    [-1.2, -0.8, 1.1],
    [0.4, -1.7, -0.9],
];

const CLASS_EXPONENTS: [f64; 3] = [2.5, 0.9, 0.35];
const CLASS_COEFFICIENTS: [f64; 3] = [0.2, 0.5, 0.4];

/// Returns spherical shells of angular momentum `l` with the first `n_primitives` primitives.
fn class_basis(l: usize, n_primitives: usize) -> AoBasis {
    CLASS_CENTERS
        .iter()
        .map(|&center| {
            let exponents = CLASS_EXPONENTS[..n_primitives].to_vec();
            let coefficients = CLASS_COEFFICIENTS[..n_primitives].to_vec();
            Shell::new(center, l, ShellKind::Spherical, exponents, coefficients).unwrap()
        })
        .collect()
}

/// `(l, exponents, coefficients)` of the cc-pVDZ shells of oxygen (Basis Set Exchange).
const OXYGEN: &[(usize, &[f64], &[f64])] = &[
    (
        0,
        &[11720.0, 1759.0, 400.8, 113.7, 37.03, 13.27, 5.025, 1.013, 0.3023],
        &[
            0.00071, 0.00547, 0.027837, 0.1048, 0.283062, 0.448719, 0.270952, 0.015458, -0.002585,
        ],
    ),
    (
        0,
        &[11720.0, 1759.0, 400.8, 113.7, 37.03, 13.27, 5.025, 1.013, 0.3023],
        &[
            -0.00016, -0.001263, -0.006267, -0.025716, -0.070924, -0.165411, -0.116955, 0.557368, 0.572759,
        ],
    ),
    (0, &[0.3023], &[1.0]),
    (1, &[17.7, 3.854, 1.046, 0.2753], &[0.043018, 0.228913, 0.508728, 0.460531]),
    (1, &[0.2753], &[1.0]),
    (2, &[1.185], &[1.0]),
];

/// The cc-pVDZ shells of hydrogen.
const HYDROGEN: &[(usize, &[f64], &[f64])] = &[
    (0, &[13.01, 1.962, 0.4446, 0.122], &[0.019685, 0.137977, 0.478148, 0.50124]),
    (0, &[0.122], &[1.0]),
    (1, &[0.727], &[1.0]),
];

/// The exponents of the primitive shells of oxygen in cc-pVDZ-JKFIT (Basis Set Exchange), for each
/// angular momentum from 0.
const OXYGEN_AUXILIARY: &[&[f64]] = &[
    &[
        1517.8667506,
        489.67952008,
        176.72118665,
        63.79223314,
        25.36649913,
        9.91354912,
        4.46453066,
        1.80177437,
        0.80789711,
        0.33864327,
    ],
    &[
        120.16030921,
        34.40962247,
        12.58114861,
        5.06638242,
        2.03469271,
        0.86092967,
        0.36681357,
    ],
    &[19.04306281, 5.80603811, 2.18918416, 0.87794614, 0.35623647],
    &[2.49391479, 0.82491479],
];

/// The exponents of hydrogen in cc-pVDZ-JKFIT.
const HYDROGEN_AUXILIARY: &[&[f64]] = &[
    &[9.53024933, 1.91745062, 0.68424049, 0.28413256],
    &[2.9133232, 1.26212054, 0.50199776],
    &[2.31353291, 0.71290724],
];

/// Returns the data for oxygen or hydrogen with the position in bohr for each atom of
/// `n_molecules` water molecules, 5.5 bohr apart along x.
fn water_atoms<T: Copy>(n_molecules: usize, oxygen: T, hydrogen: T) -> impl Iterator<Item = (T, [f64; 3])> {
    let molecule = [
        (oxygen, [0.0, 0.0, 0.2217]),
        (hydrogen, [0.0, 1.4309, -0.8867]),
        (hydrogen, [0.0, -1.4309, -0.8867]),
    ];
    (0..n_molecules).flat_map(move |n| molecule.map(|(element, [x, y, z])| (element, [x + 5.5 * n as f64, y, z])))
}

/// Returns the cc-pVDZ basis of the water molecules.
fn water_basis(n_molecules: usize) -> AoBasis {
    water_atoms(n_molecules, OXYGEN, HYDROGEN)
        .flat_map(|(element, center)| element.iter().map(move |shell| (center, shell)))
        .map(|(center, &(l, exponents, coefficients))| {
            Shell::new(center, l, ShellKind::Spherical, exponents.to_vec(), coefficients.to_vec()).unwrap()
        })
        .collect()
}

/// Returns the cc-pVDZ-JKFIT auxiliary basis of the water molecules.
fn water_auxiliary_basis(n_molecules: usize) -> AoBasis {
    water_atoms(n_molecules, OXYGEN_AUXILIARY, HYDROGEN_AUXILIARY)
        .flat_map(|(element, center)| element.iter().enumerate().map(move |(l, exponents)| (center, l, exponents)))
        .flat_map(|(center, l, exponents)| exponents.iter().map(move |&exponent| (center, l, exponent)))
        .map(|(center, l, exponent)| Shell::new(center, l, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap())
        .collect()
}

fn compute(basis: &AoBasis, screening_threshold: f64) -> EriTensor<'_> {
    EriTensor::compute(black_box(basis), screening_threshold, &MemoryBudget::unlimited()).unwrap()
}

fn bench_classes(c: &mut Criterion) {
    let mut group = c.benchmark_group("eri_class");
    group.sample_size(10);
    let n_pairs = N_CLASS_SHELLS * (N_CLASS_SHELLS + 1) / 2;
    group.throughput(Throughput::Elements((n_pairs * (n_pairs + 1) / 2) as u64));
    for (l, name) in ["ssss", "pppp", "dddd", "ffff"].into_iter().enumerate() {
        for n_primitives in [1, 3] {
            let basis = class_basis(l, n_primitives);
            group.bench_function(BenchmarkId::new(name, n_primitives), |b| b.iter(|| compute(&basis, 0.0)));
        }
    }
    group.finish();
}

fn bench_water(c: &mut Criterion) {
    let mut group = c.benchmark_group("eri_water_cc-pvdz");
    group.sample_size(10);
    for n_molecules in [1, 3] {
        let basis = water_basis(n_molecules);
        for (name, threshold) in [("unscreened", 0.0), ("screened", EriTensor::DEFAULT_SCREENING_THRESHOLD)] {
            group.bench_function(BenchmarkId::new(name, n_molecules), |b| b.iter(|| compute(&basis, threshold)));
        }
        for threshold in [1e-4, EriFactors::DEFAULT_CHOLESKY_THRESHOLD, 1e-8] {
            let id = BenchmarkId::new(format!("cholesky_{threshold:e}"), n_molecules);
            group.bench_function(id, |b| {
                b.iter(|| EriFactors::cholesky(black_box(&basis), threshold, &MemoryBudget::unlimited()).unwrap())
            });
        }
        let auxiliary = water_auxiliary_basis(n_molecules);
        group.bench_function(BenchmarkId::new("density_fitting", n_molecules), |b| {
            b.iter(|| EriFactors::density_fitting(black_box(&basis), &auxiliary, &MemoryBudget::unlimited()).unwrap())
        });
    }
    group.finish();
}

criterion_group!(benches, bench_classes, bench_water);
criterion_main!(benches);
