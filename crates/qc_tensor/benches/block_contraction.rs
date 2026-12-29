//! `add_block_contraction` and `add_block_permuted` with the numbers of orbitals of small
//! molecules, with their symmetry (`blocks`) and without (`full`).
//!
//! Run with `cargo bench -p qc_tensor --bench block_contraction`.

use std::hint::black_box;
use std::time::Duration;

use criterion::{
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_symmetry::{
    Irrep,
    SymmetryLabel,
};
use qc_tensor::{
    BlockTensor,
    IndexSpace,
    add_block_contraction,
    add_block_permuted,
};
use qc_utils::memory::MemoryBudget;

/// The name of a molecule, the labels of its irreps, and the numbers of its occupied and empty
/// orbitals with each of them.
type Molecule = (&'static str, &'static [&'static str], &'static [usize], &'static [usize]);

const DIATOMIC: &[&str] = &["σg", "δgy", "πgx", "πgy", "σu", "δuy", "πux", "πuy"];
const MOLECULES: [Molecule; 3] = [
    ("HeH2_plane_aug-cc-pVTZ", &["a′", "a″"], &[2, 0], &[46, 21]),
    (
        "He2_aug-cc-pVTZ",
        DIATOMIC,
        &[1, 0, 0, 0, 1, 0, 0, 0],
        &[10, 2, 5, 5, 10, 2, 5, 5],
    ),
    ("N2_cc-pVTZ", DIATOMIC, &[3, 0, 0, 0, 2, 0, 1, 1], &[10, 3, 7, 7, 11, 3, 6, 6]),
];

fn space(labels: &[&str], dims: &[usize]) -> IndexSpace {
    let irreps: Vec<Irrep> = labels
        .iter()
        .zip(dims)
        .flat_map(|(label, &dim)| std::iter::repeat_n(label.parse::<SymmetryLabel>().unwrap().irrep(), dim))
        .collect();
    IndexSpace::from_irreps(&irreps)
}

/// Returns a tensor with irregular elements. A bar in `labels` divides the indices into those of
/// the rows and those of the columns. `a` to `f` are empty orbitals, all others occupied ones.
fn tensor(labels: &str, [occupied, empty]: [&IndexSpace; 2], budget: &MemoryBudget) -> BlockTensor {
    let spaces = |labels: &str| -> Vec<IndexSpace> {
        let space = |label| if ('a'..='f').contains(&label) { empty } else { occupied };
        labels.chars().map(|label| space(label).clone()).collect()
    };
    let (rows, columns) = labels.split_once('|').unwrap();
    let mut tensor = BlockTensor::zeros(&spaces(rows), &spaces(columns), budget, "benchmark").unwrap();
    for (position, value) in tensor.as_mut_slice().iter_mut().enumerate() {
        *value = (position as f64).sin();
    }
    tensor
}

fn bench_block_contraction(c: &mut Criterion) {
    let budget = MemoryBudget::unlimited();
    for (name, labels, occupied, empty) in MOLECULES {
        let mut group = c.benchmark_group(name);
        group
            .sample_size(10)
            .warm_up_time(Duration::from_millis(100))
            .measurement_time(Duration::from_millis(400));
        let blocks = [occupied, empty].map(|dims| space(labels, dims));
        let full = [occupied, empty].map(|dims| space(&["a"], &[dims.iter().sum()]));
        for (kind, spaces) in [("full", &full), ("blocks", &blocks)] {
            let spaces = [&spaces[0], &spaces[1]];
            // Sums over pairs without copies and with three of them, and sums over one index: the
            // first one of a large tensor, divided into pairs and after this index, and the last
            // one of a small tensor.
            for (name, target_labels, a_labels, b_labels) in [
                ("ladder", "ij|ab", "ij|ef", "ef|ab"),
                ("ring", "ia|jb", "ia|kc", "kc|jb"),
                ("ring_reordered", "ij|ab", "im|ae", "mb|ej"),
                ("first_index", "ia|kc", "i|d", "da|kc"),
                ("first_index_divided", "ia|kc", "i|d", "d|akc"),
                ("last_index", "ia|jb", "ia|jc", "b|c"),
            ] {
                let (a, b) = (tensor(a_labels, spaces, &budget), tensor(b_labels, spaces, &budget));
                let mut target = tensor(target_labels, spaces, &budget);
                let [target_labels, a_labels, b_labels] =
                    [target_labels, a_labels, b_labels].map(|labels| labels.replace('|', ""));
                group.bench_function(format!("{name}/{kind}"), |bencher| {
                    bencher.iter(|| {
                        let (a, b) = (black_box(&a).labelled(&a_labels), black_box(&b).labelled(&b_labels));
                        add_block_contraction(target.labelled_mut(&target_labels), 0.5, a, b, &budget).unwrap()
                    })
                });
            }
            let source = tensor("ij|ab", spaces, &budget);
            let mut target = tensor("ia|jb", spaces, &budget);
            group.bench_function(format!("permutation/{kind}"), |bencher| {
                bencher.iter(|| add_block_permuted(target.labelled_mut("iajb"), -1.0, black_box(&source).labelled("ijab")))
            });
        }
        group.finish();
    }
}

criterion_group!(benches, bench_block_contraction);
criterion_main!(benches);
