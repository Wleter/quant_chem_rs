//! `EriBlocks::compute` with the symmetry of small molecules (`blocks`) beside
//! `EriTensor::compute` (`plain`), and for linear molecules over functions with a definite angular
//! momentum (`axial`), all with the default screening. The memory is printed. The same for the
//! vectors of `EriFactorBlocks` and `EriFactors`: `cholesky` with the default threshold, `fitting`
//! with the generated auxiliary basis (AutoAux). Their numbers and memory are printed.
//!
//! Run with `cargo bench -p qc_integral --bench eri_blocks`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_basis::BasisSet;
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
use qc_parallel::Threads;
use qc_shell::ShellKind;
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
    // The same molecule in no coordinate plane.
    (
        "HeH2_tilted_aug-cc-pVTZ",
        &[("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7]), ("He", [2.4, 3.2, 3.0])],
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
];

fn bench_eri_blocks(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    for (name, atoms, basis_set) in SYSTEMS {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, basis_set, ShellKind::Spherical);
        let mut group = c.benchmark_group(name);
        group
            .sample_size(10)
            .warm_up_time(Duration::from_millis(200))
            .measurement_time(Duration::from_secs(1));
        group.bench_function("plain", |bencher| {
            bencher.iter(|| EriTensor::compute(black_box(&basis), EriTensor::DEFAULT_SCREENING_THRESHOLD, &budget).unwrap())
        });
        for (kind, symmetry) in [("one_block", Symmetry::None), ("blocks", Symmetry::detect(&molecule, &basis))] {
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            let threshold = EriTensor::DEFAULT_SCREENING_THRESHOLD;
            group.bench_function(kind, |bencher| {
                bencher.iter(|| {
                    EriBlocks::compute(black_box(&adapted), threshold, &budget, &Threads::serial())
                        .unwrap()
                        .as_slice()
                        .len()
                })
            });
        }
        let symmetry = Symmetry::detect(&molecule, &basis);
        if matches!(symmetry, Symmetry::Linear(_)) {
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            let threshold = EriTensor::DEFAULT_SCREENING_THRESHOLD;
            let axial = || EriBlocks::compute_axial(black_box(&adapted), threshold, &budget, &Threads::serial()).unwrap();
            let megabytes = |eri: EriBlocks<'_>| size_of_val(eri.as_slice()) as f64 / 1e6;
            println!(
                "{name} blocks: {:.3} MB, axial: {:.3} MB",
                megabytes(EriBlocks::compute(&adapted, threshold, &budget, &Threads::serial()).unwrap()),
                megabytes(axial())
            );
            group.bench_function("axial", |bencher| bencher.iter(|| axial().as_slice().len()));
        }
        group.finish();
    }
}

/// Water, without symmetry in this benchmark.
const WATER: System = (
    "H2O_cc-pVDZ",
    &[
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ],
    CC_PVDZ_HCNO,
);

fn bench_eri_factor_blocks(c: &mut Criterion) {
    const THRESHOLD: f64 = EriFactors::DEFAULT_CHOLESKY_THRESHOLD;
    let budget = MemoryBudget::unlimited();
    let print = |name: &str, kind: &str, n_vectors: usize| {
        println!("{name} {kind}: {n_vectors} vectors, {:.3} MB", budget.used() as f64 / 1e6);
    };
    for (name, atoms, basis_set) in SYSTEMS.into_iter().chain([WATER]) {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, basis_set, ShellKind::Spherical);
        let generated = BasisSet::from_bse_json(basis_set).unwrap().autoaux();
        let auxiliary = generated.ao_basis(&molecule).unwrap();
        let mut group = c.benchmark_group(name);
        group
            .sample_size(10)
            .warm_up_time(Duration::from_millis(200))
            .measurement_time(Duration::from_secs(1));

        let cholesky = || EriFactors::cholesky(black_box(&basis), THRESHOLD, &budget).unwrap();
        let fitting = || EriFactors::density_fitting(black_box(&basis), &auxiliary, &budget).unwrap();
        print(name, "cholesky/plain", cholesky().n_vectors());
        print(name, "fitting/plain", fitting().n_vectors());
        group.bench_function("cholesky/plain", |bencher| bencher.iter(cholesky));
        group.bench_function("fitting/plain", |bencher| bencher.iter(fitting));
        for (kind, symmetry) in [("one_block", Symmetry::None), ("blocks", Symmetry::detect(&molecule, &basis))] {
            if name == WATER.0 && kind == "blocks" {
                continue;
            }
            let [adapted, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(&symmetry, basis));
            let cholesky =
                || EriFactorBlocks::cholesky(black_box(&adapted), THRESHOLD, &budget, &Threads::serial()).unwrap();
            let fitting =
                || EriFactorBlocks::density_fitting(black_box(&adapted), &auxiliary, &budget, &Threads::serial()).unwrap();
            print(name, &format!("cholesky/{kind}"), cholesky().n_vectors());
            print(name, &format!("fitting/{kind}"), fitting().n_vectors());
            group.bench_function(format!("cholesky/{kind}"), |bencher| bencher.iter(cholesky));
            group.bench_function(format!("fitting/{kind}"), |bencher| bencher.iter(fitting));
            if matches!(symmetry, Symmetry::Linear(_)) {
                let cholesky =
                    || EriFactorBlocks::cholesky_axial(black_box(&adapted), THRESHOLD, &budget, &Threads::serial()).unwrap();
                let fitting = || {
                    EriFactorBlocks::density_fitting_axial(black_box(&adapted), &auxiliary, &budget, &Threads::serial())
                        .unwrap()
                };
                print(name, "cholesky/axial", cholesky().n_vectors());
                print(name, "fitting/axial", fitting().n_vectors());
                group.bench_function("cholesky/axial", |bencher| bencher.iter(cholesky));
                group.bench_function("fitting/axial", |bencher| bencher.iter(fitting));
            }
        }
        group.finish();
    }
}

criterion_group!(benches, bench_eri_blocks, bench_eri_factor_blocks);
criterion_main!(benches);
