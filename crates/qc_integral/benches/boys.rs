//! Boys function evaluation: `boys_reference` vs. `BoysTable` for several orders.
//!
//! Run with `cargo bench -p qc_integral --bench boys`. Throughput is reported per evaluation of
//! all orders `F_0..F_n` at one `T`.

use std::hint::black_box;

use criterion::{
    BenchmarkId,
    Criterion,
    Throughput,
    criterion_group,
    criterion_main,
};
use qc_integral::boys::{
    BoysTable,
    boys_reference,
};

/// Number of `T` values per benchmark iteration.
const N_ARGUMENTS: usize = 1024;

/// `T` values spread quasi-randomly over `[0, t_max)` (golden-ratio sequence), so successive
/// calls hit different grid points as in a real integral loop.
fn arguments(t_max: f64) -> Vec<f64> {
    let golden = 0.5 * (5f64.sqrt() - 1.0);
    (0..N_ARGUMENTS).map(|k| (k as f64 * golden).fract() * t_max).collect()
}

fn bench_boys(c: &mut Criterion) {
    let table = BoysTable::new(32);

    // `[0, 40)` covers the tabulated range used by most integrals, `[200, 1000)` the asymptotic
    // branch (well separated centres, large exponents).
    for (regime, (t_min, t_max)) in [("tabulated", (0.0, 40.0)), ("asymptotic", (200.0, 1000.0))] {
        let t_values: Vec<f64> = arguments(t_max - t_min).into_iter().map(|t| t + t_min).collect();

        let mut group = c.benchmark_group(format!("boys_{regime}"));
        group.throughput(Throughput::Elements(N_ARGUMENTS as u64));

        for n in [0, 4, 16] {
            let mut values = vec![0.0; n + 1];

            group.bench_with_input(BenchmarkId::new("reference", n), &t_values, |b, t_values| {
                b.iter(|| {
                    for &t in t_values {
                        boys_reference(black_box(t), &mut values);
                        black_box(&values);
                    }
                })
            });
            group.bench_with_input(BenchmarkId::new("table", n), &t_values, |b, t_values| {
                b.iter(|| {
                    for &t in t_values {
                        table.evaluate(black_box(t), &mut values);
                        black_box(&values);
                    }
                })
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_boys);
criterion_main!(benches);
