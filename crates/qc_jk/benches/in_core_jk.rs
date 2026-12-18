//! `InCoreJk` for one density: J only, K only and both together.
//!
//! Run with `cargo bench -p qc_jk --bench in_core_jk`. Throughput is reported per unique
//! integral. `reference_scripts/jk_timing.py` times PySCF for the same numbers of functions.

use std::hint::black_box;

use criterion::{
    BenchmarkId,
    Criterion,
    Throughput,
    criterion_group,
    criterion_main,
};
use qc_integral::EriTensor;
use qc_jk::{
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

/// Returns `n` s primitives on a cubic grid. The contraction time depends only on the number of
/// functions, and these are the cheapest integrals to compute.
fn s_functions(n: usize) -> AoBasis {
    (0..n)
        .map(|i| {
            let center = [i % 5, i / 5 % 5, i / 25].map(|x| 1.5 * x as f64);
            Shell::new(center, 0, ShellKind::Spherical, vec![0.5], vec![1.0]).unwrap()
        })
        .collect()
}

fn bench_in_core_jk(c: &mut Criterion) {
    let mut group = c.benchmark_group("in_core_jk");
    group.sample_size(20);
    for n in [24, 50, 100] {
        let basis = s_functions(n);
        let eri = EriTensor::compute(&basis, 0.0, &MemoryBudget::unlimited()).unwrap();
        group.throughput(Throughput::Elements(eri.as_slice().len() as u64));
        let mut builder = InCoreJk::new(eri);
        let density = Matrix::from_fn(n, n, |i, j| ((i * j) as f64 + (i + j) as f64).sin());
        for request in [JkRequest::J, JkRequest::K, JkRequest::JK] {
            group.bench_function(BenchmarkId::new(format!("{request:?}"), n), |b| {
                b.iter(|| builder.build(black_box(&[density.as_ref()]), request))
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_in_core_jk);
criterion_main!(benches);
