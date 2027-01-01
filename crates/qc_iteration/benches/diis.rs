//! DIIS extrapolations from a full history, for vectors from the size of a small Fock matrix to
//! that of CCSD amplitudes, with one thread and with those of six cores.

use std::hint::black_box;
use std::num::NonZeroUsize;

use criterion::{
    BatchSize,
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_iteration::Diis;
use qc_matrix::Matrix;
use qc_parallel::Threads;

fn bench_diis(c: &mut Criterion) {
    let mut group = c.benchmark_group("diis");
    for n in [24, 91, 128, 256, 1024, 2048] {
        for n_threads in [1, 6] {
            let threads = Threads::new(NonZeroUsize::new(n_threads).unwrap()).unwrap();
            let vector = |seed: f64| Matrix::from_fn(n, n, |i, j| (seed * (i + n * j + 1) as f64).sin());
            let mut diis = Diis::new(8).with_threads(&threads);
            for k in 1..8 {
                diis.extrapolate(vector(0.1 * f64::from(k)), vector(0.13 * f64::from(k)))
                    .unwrap();
            }
            let (iterate, error) = (vector(0.9), vector(1.1));
            group.bench_function(format!("{n}x{n}/{n_threads}_threads"), |b| {
                b.iter_batched(
                    || (iterate.clone(), error.clone()),
                    |(iterate, error)| black_box(diis.extrapolate(iterate, error).unwrap()),
                    BatchSize::LargeInput,
                )
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_diis);
criterion_main!(benches);
