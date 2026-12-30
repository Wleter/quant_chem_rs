//! Pivoted Cholesky decomposition of the integrals `(pq|rs)` over symmetry-adapted functions, for
//! each product of irreps separately.

use qc_matrix::Matrix;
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
    factorise,
    subtract_vectors,
};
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
/// `shell_pairs` are without the primitives that are negligible at `threshold`.
pub(super) fn decompose(
    pairs: &FunctionPairs,
    shell_pairs: &mut ShellPairs,
    threshold: f64,
    budget: &MemoryBudget,
) -> Result<Vec<Vectors>, MemoryError> {
    let mut diagonals = diagonals(pairs, shell_pairs);
    let mut vectors = diagonals
        .iter()
        .map(|_| budget.filled_vec(0, 0.0, PURPOSE))
        .collect::<Result<Vec<Vectors>, MemoryError>>()?;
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
            (largest[x] * largest[y]).sqrt() < SCREENING_FACTOR * threshold
        };
        let residuals = integral_columns(pairs, shell_pairs, &batch, negligible);
        for (product, mut residual) in residuals.into_iter().enumerate() {
            let columns = &batch.columns[product];
            if columns.is_empty() {
                continue;
            }
            let (vectors, reservation) = &mut vectors[product];
            subtract_vectors(&mut residual, vectors, columns);
            // A neglected integral is one whose residual is taken as zero, whatever the vectors so
            // far give for it.
            for (c, &ket) in batch.column_sets[product].iter().enumerate() {
                for (bra, set) in shell_pairs.sets.iter().enumerate() {
                    if negligible(product, bra, ket) {
                        set.targets[product].iter().for_each(|&pq| residual[(pq, c)] = 0.0);
                    }
                }
            }
            let new = factorise(residual, columns, &mut diagonals[product], smallest_pivots[product]);
            let start = vectors.len();
            budget.grow_vec(vectors, reservation, new.len(), 0.0, PURPOSE)?;
            vectors[start..].copy_from_slice(&new);
        }
    }
}

/// Returns the integrals `(pq|pq)` for each product of irreps.
fn diagonals(pairs: &FunctionPairs, shell_pairs: &mut ShellPairs) -> Vec<Vec<f64>> {
    let mut diagonals: Vec<Vec<f64>> = pairs.n_pairs.iter().map(|&n| vec![0.0; n]).collect();
    let ShellPairs { screened, maps, sets } = shell_pairs;
    for set in &*sets {
        for (n, &bra) in set.members.iter().enumerate() {
            for &ket in &set.members[..=n] {
                let block = screened.integrals(bra, ket);
                // The integrals between two different members occur in both orders.
                let count = if bra == ket { 1.0 } else { 2.0 };
                let entries = maps[bra].entries.iter().zip(&maps[ket].entries);
                for (diagonal, (bra_entries, ket_entries)) in diagonals.iter_mut().zip(entries) {
                    for r in bra_entries {
                        for c in ket_entries.iter().filter(|c| c.target == r.target) {
                            let value = block[r.source * maps[ket].n_functions + c.source];
                            diagonal[r.target] += count * r.factor * c.factor * value;
                        }
                    }
                }
            }
        }
    }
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
    shell_pairs: &mut ShellPairs,
    batch: &Batch,
    negligible: impl Fn(usize, usize, usize) -> bool,
) -> Vec<Matrix> {
    let ShellPairs { screened, maps, sets } = shell_pairs;
    let mut columns: Vec<Matrix> = pairs
        .n_pairs
        .iter()
        .zip(&batch.columns)
        .map(|(&n_pairs, columns)| Matrix::zeros(n_pairs, columns.len()))
        .collect();
    let mut products = Vec::new();
    for &ket_set in &batch.sets {
        for &(ket, count) in &sets[ket_set].representatives {
            let ket_entries: Vec<Vec<PairEntry>> = maps[ket]
                .entries
                .iter()
                .enumerate()
                .map(|(product, entries)| batch.column_entries(product, ket_set, count, entries))
                .collect();
            for (bra_set, set) in sets.iter().enumerate() {
                products.clear();
                products.extend((0..columns.len()).filter(|&product| {
                    !ket_entries[product].is_empty()
                        && !set.targets[product].is_empty()
                        && !negligible(product, bra_set, ket_set)
                }));
                if products.is_empty() {
                    continue;
                }
                for &bra in &set.members {
                    let exchanged = screened.is_exchange_cheaper(bra, ket);
                    // The distance in the block between two functions of `bra` and two of `ket`.
                    let (block, bra_stride, ket_stride) = if exchanged {
                        (screened.integrals(ket, bra), 1, maps[bra].n_functions)
                    } else {
                        (screened.integrals(bra, ket), maps[ket].n_functions, 1)
                    };
                    for &product in &products {
                        let columns = &mut columns[product];
                        let n_rows = columns.nrows();
                        for c in &ket_entries[product] {
                            let column = &mut columns.as_mut_slice()[c.target * n_rows..][..n_rows];
                            let values = &block[c.source * ket_stride..];
                            for r in &maps[bra].entries[product] {
                                column[r.target] += c.factor * r.factor * values[r.source * bra_stride];
                            }
                        }
                    }
                }
            }
        }
    }
    columns
}
