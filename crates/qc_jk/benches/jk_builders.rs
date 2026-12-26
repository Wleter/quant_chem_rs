//! `InCoreJk` and `FactorizedJk` for one density: J only, K only and both together.
//!
//! Run with `cargo bench -p qc_jk --bench jk_builders`. `reference_scripts/jk_timing.py` times
//! PySCF for the same numbers of functions, vectors and orbitals.

use std::hint::black_box;

use criterion::{
    BenchmarkId,
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_integral::{
    EriFactors,
    EriTensor,
};
use qc_jk::{
    FactorizedJk,
    InCoreJk,
    JkBuilder,
    JkRequest,
};
use qc_matrix::Matrix;
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};
use qc_utils::memory::MemoryBudget;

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

criterion_group!(benches, bench_jk_builders);
criterion_main!(benches);
