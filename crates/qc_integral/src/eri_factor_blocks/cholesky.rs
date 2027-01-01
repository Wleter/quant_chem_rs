//! Pivoted Cholesky decomposition of the integrals `(pq|rs)` over symmetry-adapted functions, for
//! each product of irreps separately.

use qc_matrix::Matrix;
use qc_parallel::{
    SharedSums,
    Threads,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use super::{
    ShellPairs,
    Vectors,
};
use crate::eri_factors::cholesky::{
    BATCH_COLUMNS,
    PURPOSE,
    SCREENING_FACTOR,
    SPAN,
    append_vectors,
};
use crate::eri_kernel::EriKernel;
use crate::symmetry_pairs::{
    FunctionPairs,
    PairEntry,
    PairSet,
};

/// Returns the Cholesky vectors for each product of irreps, over the pairs with this product, that
/// leave every diagonal element with an error below `threshold`.
///
/// This is the decomposition of [`EriFactors::cholesky`](crate::EriFactors::cholesky) for each
/// diagonal block of the integrals. The columns are computed together, because the integrals of a
/// pair of shells contribute to all of them.
///
/// `shell_pairs` are without the primitives that are negligible at `threshold`. An item of the work
/// of the `threads` is a set of them, or some rows of the new vectors.
pub(super) fn decompose(
    pairs: &FunctionPairs,
    shell_pairs: &ShellPairs,
    threshold: f64,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<Vec<Vectors>, MemoryError> {
    let mut kernels = shell_pairs.screened.kernels(threads);
    let mut diagonals = diagonals(pairs, shell_pairs, &mut kernels, threads);
    // The set of each pair of adapted functions.
    let mut row_sets: Vec<Vec<usize>> = pairs.n_pairs.iter().map(|&n| vec![0; n]).collect();
    for (index, set) in shell_pairs.sets.iter().enumerate() {
        for (row_sets, targets) in row_sets.iter_mut().zip(&set.targets) {
            targets.iter().for_each(|&pq| row_sets[pq] = index);
        }
    }
    let mut vectors = diagonals
        .iter()
        .map(|_| budget.filled_vec(0, 0.0, PURPOSE))
        .collect::<Result<Vec<Vectors>, MemoryError>>()?;
    // An integral is at most the square root of the product of the diagonal elements.
    let negligible_product = (SCREENING_FACTOR * threshold).powi(2);
    loop {
        // The largest diagonal element of each set of shell pairs, for each product of irreps. It
        // belongs to the adapted functions, so it limits the residual of the whole set.
        let largest: Vec<Vec<f64>> = diagonals
            .iter()
            .enumerate()
            .map(|(product, diagonal)| {
                let sets = shell_pairs.sets.iter();
                sets.map(|set| set.targets[product].iter().map(|&pq| diagonal[pq]).fold(0.0, f64::max))
                    .collect()
            })
            .collect();
        let smallest_pivots: Vec<f64> = largest
            .iter()
            .map(|largest| threshold.max(SPAN * largest.iter().copied().fold(0.0, f64::max)))
            .collect();
        let batch = Batch::new(&shell_pairs.sets, &largest, &diagonals, &smallest_pivots);
        if batch.sets.is_empty() {
            return Ok(vectors);
        }

        let negligible = |product: usize, x: usize, y: usize| {
            let largest: &[f64] = &largest[product];
            largest[x] * largest[y] < negligible_product
        };
        let integrals = integral_columns(pairs, shell_pairs, &batch, negligible, &mut kernels, threads);
        for (product, integrals) in integrals.iter().enumerate() {
            let columns = &batch.columns[product];
            if columns.is_empty() {
                continue;
            }
            let (row_sets, column_sets) = (&row_sets[product], &batch.column_sets[product]);
            append_vectors(
                integrals,
                columns,
                |row, column| negligible(product, row_sets[row], column_sets[column]),
                &mut diagonals[product],
                smallest_pivots[product],
                &mut vectors[product],
                budget,
                threads,
            )?;
        }
    }
}

/// Returns the integrals `(pq|pq)` for each product of irreps.
fn diagonals(
    pairs: &FunctionPairs,
    shell_pairs: &ShellPairs,
    kernels: &mut [EriKernel],
    threads: &Threads,
) -> Vec<Vec<f64>> {
    let mut diagonals: Vec<Vec<f64>> = pairs.n_pairs.iter().map(|&n| vec![0.0; n]).collect();
    // No two sets have the same pairs of functions.
    let sums: Vec<SharedSums<'_>> = diagonals.iter_mut().map(|diagonal| SharedSums::new(diagonal)).collect();
    let ShellPairs { screened, maps, sets } = shell_pairs;
    threads.map_with(kernels, sets, |kernel, set| {
        for (n, &first) in set.members.iter().enumerate() {
            for &second in &set.members[..=n] {
                let ([bra, ket], block) = screened.integrals(kernel, [first, second]);
                // The integrals between two different members occur in both orders.
                let count = if bra == ket { 1.0 } else { 2.0 };
                let entries = maps[bra].entries.iter().zip(&maps[ket].entries);
                for (sums, (bra_entries, ket_entries)) in sums.iter().zip(entries) {
                    for r in bra_entries {
                        for c in ket_entries.iter().filter(|c| c.target == r.target) {
                            let value = block[r.source * maps[ket].n_functions + c.source];
                            sums.add(r.target, count * r.factor * c.factor * value);
                        }
                    }
                }
            }
        }
    });
    diagonals
}

/// The pairs of adapted functions whose integrals with all others are computed together.
#[derive(Debug)]
struct Batch {
    /// The indices of the sets of shell pairs that have them.
    sets: Vec<usize>,
    /// For each product of irreps, the pairs of adapted functions, those of one set after the
    /// other in ascending order.
    columns: Vec<Vec<usize>>,
    /// The set of each of the `columns`.
    column_sets: Vec<Vec<usize>>,
}

impl Batch {
    /// Chooses the pairs with a diagonal element of at least the smallest pivot of their product of
    /// irreps, from the sets with the `largest` elements, as many sets as give [`BATCH_COLUMNS`].
    fn new(sets: &[PairSet], largest: &[Vec<f64>], diagonals: &[Vec<f64>], smallest_pivots: &[f64]) -> Self {
        let overall: Vec<f64> = (0..sets.len())
            .map(|set| largest.iter().map(|largest| largest[set]).fold(0.0, f64::max))
            .collect();
        let has_pivot = |set: usize| largest.iter().zip(smallest_pivots).any(|(x, &smallest)| x[set] >= smallest);
        let mut order: Vec<usize> = (0..sets.len()).filter(|&set| has_pivot(set)).collect();
        order.sort_by(|&x, &y| overall[y].total_cmp(&overall[x]));

        let mut batch = Self {
            sets: Vec::new(),
            columns: vec![Vec::new(); diagonals.len()],
            column_sets: vec![Vec::new(); diagonals.len()],
        };
        for index in order {
            if batch.columns.iter().map(Vec::len).sum::<usize>() >= BATCH_COLUMNS {
                break;
            }
            batch.sets.push(index);
            for (product, targets) in sets[index].targets.iter().enumerate() {
                let columns = &mut batch.columns[product];
                let is_pivot = |pq: &usize| diagonals[product][*pq] >= smallest_pivots[product];
                columns.extend(targets.iter().copied().filter(is_pivot));
                batch.column_sets[product].resize(columns.len(), index);
            }
        }
        batch
    }

    /// Returns the `entries` of a shell pair of the set `set` that contribute to the columns for
    /// `product`, with the columns as their targets and `count` times their factors.
    fn column_entries(&self, product: usize, set: usize, count: f64, entries: &[PairEntry]) -> Vec<PairEntry> {
        let sets = &self.column_sets[product];
        let Some(start) = sets.iter().position(|&other| other == set) else {
            return Vec::new();
        };
        let n_columns = sets[start..].iter().take_while(|&&other| other == set).count();
        let columns = &self.columns[product][start..][..n_columns];
        let to_column = |entry: &PairEntry| {
            let column = columns.binary_search(&entry.target).ok()?;
            Some(PairEntry {
                target: start + column,
                source: entry.source,
                factor: count * entry.factor,
            })
        };
        entries.iter().filter_map(to_column).collect()
    }
}

/// Returns for each product of irreps the integrals of all pairs (rows) with those of `batch`
/// (columns), with zeros for the sets of shell pairs that are `negligible` together.
fn integral_columns(
    pairs: &FunctionPairs,
    shell_pairs: &ShellPairs,
    batch: &Batch,
    negligible: impl Fn(usize, usize, usize) -> bool + Sync,
    kernels: &mut [EriKernel],
    threads: &Threads,
) -> Vec<Matrix> {
    let ShellPairs { screened, maps, sets } = shell_pairs;
    let n_columns = batch.columns.iter().map(Vec::len);
    let shapes = pairs.n_pairs.iter().copied().zip(n_columns);
    let mut columns: Vec<Matrix> = shapes.map(|(n_pairs, n_columns)| Matrix::zeros(n_pairs, n_columns)).collect();
    // The shell pairs of the columns, each with its set and its entries for each product of irreps.
    let kets: Vec<(usize, usize, Vec<Vec<PairEntry>>)> = batch
        .sets
        .iter()
        .flat_map(|&set| sets[set].representatives.iter().map(move |&(ket, count)| (set, ket, count)))
        .map(|(set, ket, count)| {
            let entries = maps[ket].entries.iter().enumerate();
            let entries = entries.map(|(product, entries)| batch.column_entries(product, set, count, entries));
            (set, ket, entries.collect())
        })
        .collect();

    // No two sets have the same rows.
    let sums: Vec<SharedSums<'_>> = columns
        .iter_mut()
        .map(|columns| SharedSums::new(columns.as_mut_slice()))
        .collect();
    threads.map_with(kernels, sets.iter().enumerate(), |kernel, (bra_set, set)| {
        let mut products = Vec::new();
        for (ket_set, ket, ket_entries) in &kets {
            products.clear();
            products.extend((0..sums.len()).filter(|&product| {
                !ket_entries[product].is_empty()
                    && !set.targets[product].is_empty()
                    && !negligible(product, bra_set, *ket_set)
            }));
            if products.is_empty() {
                continue;
            }
            for &bra in &set.members {
                let ([first, _], block) = screened.integrals(kernel, [bra, *ket]);
                // The distance in the block between two functions of `bra` and two of `ket`.
                let (bra_stride, ket_stride) = if first == bra {
                    (maps[*ket].n_functions, 1)
                } else {
                    (1, maps[bra].n_functions)
                };
                for &product in &products {
                    let n_rows = pairs.n_pairs[product];
                    for c in &ket_entries[product] {
                        let column = c.target * n_rows;
                        let values = &block[c.source * ket_stride..];
                        for r in &maps[bra].entries[product] {
                            let value = c.factor * r.factor * values[r.source * bra_stride];
                            sums[product].add(column + r.target, value);
                        }
                    }
                }
            }
        }
    });
    columns
}
