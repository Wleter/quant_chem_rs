//! `EriBlocks::compute` with the symmetry of small molecules (`blocks`) beside
//! `EriTensor::compute` (`plain`), both with the default screening.
//!
//! Run with `cargo bench -p qc_integral --bench eri_blocks`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{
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
                    EriBlocks::compute(black_box(&adapted), threshold, &budget)
                        .unwrap()
                        .as_slice()
                        .len()
                })
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_eri_blocks);
criterion_main!(benches);
