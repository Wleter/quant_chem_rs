//! `transform` to the integrals `(ia|jb)` over occupied and empty orbitals, as MP2 needs them.
//!
//! Run with `cargo bench -p qc_orbital_integrals --bench transform`.

use std::hint::black_box;

use criterion::{
    BenchmarkId,
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_integral::EriTensor;
use qc_matrix::Matrix;
use qc_orbital_integrals::transform;
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};
use qc_utils::memory::MemoryBudget;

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

criterion_group!(benches, bench_transform);
criterion_main!(benches);
