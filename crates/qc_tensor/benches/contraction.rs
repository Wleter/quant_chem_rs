//! `add_contraction` and `add_permuted` with tensors of the sizes of coupled-cluster calculations.
//!
//! Run with `cargo bench -p qc_tensor --bench contraction`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_matrix::Matrix;
use qc_tensor::{
    Tensor4,
    add_contraction,
    add_permuted,
};
use qc_utils::memory::MemoryBudget;

/// Numbers of occupied and of empty orbitals.
const N_OCCUPIED: usize = 8;
const N_EMPTY: usize = 48;

/// Returns a tensor with irregular elements, whose dimensions follow from the labels: `a` to `f`
/// are empty orbitals, all others occupied ones.
fn tensor(labels: &str, budget: &MemoryBudget) -> Tensor4 {
    let dims: Vec<usize> = labels
        .chars()
        .map(|label| if ('a'..='f').contains(&label) { N_EMPTY } else { N_OCCUPIED })
        .collect();
    let mut tensor = Tensor4::zeros(dims.try_into().unwrap(), budget, "benchmark").unwrap();
    for (position, value) in tensor.as_mut_slice().iter_mut().enumerate() {
        *value = (position as f64).sin();
    }
    tensor
}

fn bench_contraction(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    let mut group = c.benchmark_group("contraction");
    group
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3));
    // The sums over pairs of empty orbitals need no copies. They read the large tensor column by
    // column and row by row. The other sum copies all three tensors.
    for (name, a_labels, b_labels) in [
        ("ladder", "ijef", "efab"),
        ("ladder_by_rows", "ijef", "abef"),
        ("ring", "imae", "mbej"),
    ] {
        let (a, b) = (tensor(a_labels, &budget), tensor(b_labels, &budget));
        let mut target = tensor("ijab", &budget);
        group.bench_function(name, |bencher| {
            bencher.iter(|| {
                let (a, b) = (black_box(&a).labelled(a_labels), black_box(&b).labelled(b_labels));
                add_contraction(target.labelled_mut("ijab"), 0.5, a, b, &budget).unwrap()
            })
        });
    }
    // The products alone, with the matrices of the same sizes.
    let (o, v) = (N_OCCUPIED, N_EMPTY);
    for (name, rows, summed, columns) in [
        ("ladder_product_only", o * o, v * v, v * v),
        ("ring_product_only", o * v, o * v, o * v),
    ] {
        let matrix = |n, m| Matrix::from_fn(n, m, |i, j| ((i + n * j) as f64).sin());
        let (a, b, mut target) = (matrix(rows, summed), matrix(summed, columns), matrix(rows, columns));
        group.bench_function(name, |bencher| {
            bencher.iter(|| target.add_product(0.5, black_box(&a).as_ref(), black_box(&b).as_ref()))
        });
    }
    let source = tensor("ijab", &budget);
    for labels in ["jiab", "ijba", "iajb", "baji"] {
        let mut target = tensor(labels, &budget);
        group.bench_function(format!("permutation_{labels}"), |bencher| {
            bencher.iter(|| add_permuted(target.labelled_mut(labels), -1.0, black_box(&source).labelled("ijab")))
        });
    }
    group.finish();
}

criterion_group!(benches, bench_contraction);
criterion_main!(benches);
