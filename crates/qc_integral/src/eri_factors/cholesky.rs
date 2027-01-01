//! Pivoted Cholesky decomposition of the matrix `(ij|kl)` over function pairs, computing only the
//! columns it needs.

use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_parallel::Threads;
use qc_shell::AoBasis;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::eri_kernel::EriKernel;
use crate::eri_tensor::{
    symmetric_index,
    triangle_len,
};
use crate::screened_pairs::{
    ScreenedPair,
    ScreenedPairs,
};

/// Ratio of the largest integral that is neglected to the threshold of the decomposition.
///
/// The error of a neglected integral grows in the later steps by up to `1/√SPAN`, so it stays
/// below the threshold.
pub(crate) const SCREENING_FACTOR: f64 = 1e-2;

/// Smallest accepted pivot, relative to the largest diagonal element at the start of a batch.
///
/// Each shell pair with a pivot costs the integrals with all other pairs. Smaller values take more
/// pivots from the same shell pairs, but these are further from the best ones, which gives more
/// vectors: 1 % more than with `1e-2` for three water molecules in cc-pVDZ.
pub(crate) const SPAN: f64 = 1e-3;

/// Number of columns after which no further shell pair is added to a batch.
pub(crate) const BATCH_COLUMNS: usize = 64;

/// What the budget is asked for.
pub(crate) const PURPOSE: &str = "Cholesky vectors of the electron-repulsion integrals";

/// Returns the Cholesky vectors over the packed function pairs of `basis`, one after another, that
/// leave every diagonal element with an error below `threshold`.
///
/// The residual `R = (ij|kl) − Σ_P L_ij,P L_kl,P` stays positive semi-definite, so
/// `|R_ij,kl| ≤ √(R_ij,ij R_kl,kl)`. Its diagonal is known at every step, which tells the next
/// pivots, the integrals that are negligible, and when to stop.
pub(super) fn decompose(
    basis: &AoBasis,
    threshold: f64,
    budget: &MemoryBudget,
) -> Result<(Vec<f64>, MemoryReservation), MemoryError> {
    let n_rows = triangle_len(basis.n_functions());
    let pairs = ScreenedPairs::new(basis, SCREENING_FACTOR * threshold);
    let elements: Vec<Vec<PairElement>> = pairs.pairs().iter().map(pair_elements).collect();
    // The shell pair of each row.
    let mut row_pairs = vec![0; n_rows];
    for (pair, elements) in elements.iter().enumerate() {
        elements.iter().for_each(|e| row_pairs[e.row] = pair);
    }
    let threads = Threads::serial();
    let [mut kernel] = pairs.kernels(&threads).try_into().expect("there is one thread");
    let mut diagonal = diagonal(&pairs, &mut kernel, &elements, n_rows);

    let mut vectors = budget.filled_vec(0, 0.0, PURPOSE)?;
    // An integral is at most the square root of the product of the diagonal elements.
    let negligible_product = (SCREENING_FACTOR * threshold).powi(2);
    loop {
        // The largest diagonal element of each shell pair.
        let largest: Vec<f64> = elements
            .iter()
            .map(|elements| elements.iter().map(|e| diagonal[e.row]).fold(0.0, f64::max))
            .collect();
        let overall = largest.iter().copied().fold(0.0, f64::max);
        if overall < threshold {
            return Ok(vectors);
        }
        let smallest_pivot = threshold.max(SPAN * overall);

        let candidates = candidates(&elements, &largest, &diagonal, smallest_pivot);
        let columns: Vec<usize> = candidates.iter().flat_map(|c| c.elements.iter().map(|e| e.row)).collect();
        let negligible = |x: usize, y: usize| largest[x] * largest[y] < negligible_product;
        let integrals = integral_columns(&pairs, &mut kernel, &elements, &candidates, n_rows, negligible);
        let column_pairs: Vec<usize> = candidates.iter().flat_map(|c| vec![c.pair; c.elements.len()]).collect();
        append_vectors(
            &integrals,
            &columns,
            |row, column| negligible(row_pairs[row], column_pairs[column]),
            &mut diagonal,
            smallest_pivot,
            &mut vectors,
            budget,
            &threads,
        )?;
    }
}

/// A unique function pair `i ≥ j` of a shell pair.
#[derive(Clone, Copy, Debug)]
struct PairElement {
    /// Its position among all `n_a n_b` function pairs of the shell pair.
    position: usize,
    /// Its row in the matrix, `i(i + 1)/2 + j`.
    row: usize,
}

/// Returns the unique function pairs of `pair`.
fn pair_elements(pair: &ScreenedPair) -> Vec<PairElement> {
    let [a, b] = pair.functions();
    a.clone()
        .flat_map(|i| b.clone().map(move |j| (i, j)))
        .enumerate()
        .filter(|&(_, (i, j))| i >= j)
        .map(|(position, (i, j))| PairElement {
            position,
            row: symmetric_index(i, j),
        })
        .collect()
}

/// Returns the integrals `(ij|ij)`.
fn diagonal(pairs: &ScreenedPairs, kernel: &mut EriKernel, elements: &[Vec<PairElement>], n_rows: usize) -> Vec<f64> {
    let mut diagonal = vec![0.0; n_rows];
    for (pair, elements) in elements.iter().enumerate() {
        let n = pairs.pairs()[pair].n_functions();
        let (_, block) = pairs.integrals(kernel, [pair, pair]);
        for element in elements {
            diagonal[element.row] = block[element.position * (n + 1)];
        }
    }
    diagonal
}

/// The function pairs of one shell pair whose columns are computed.
#[derive(Debug)]
struct Candidate {
    pair: usize,
    elements: Vec<PairElement>,
}

/// Returns the function pairs with a `diagonal` element of at least `smallest_pivot`, from the
/// shell pairs with the `largest` elements, as many shell pairs as give [`BATCH_COLUMNS`].
fn candidates(elements: &[Vec<PairElement>], largest: &[f64], diagonal: &[f64], smallest_pivot: f64) -> Vec<Candidate> {
    let mut order: Vec<usize> = (0..elements.len()).filter(|&pair| largest[pair] >= smallest_pivot).collect();
    order.sort_by(|&x, &y| largest[y].total_cmp(&largest[x]));

    let mut n_columns = 0;
    let mut candidates = Vec::new();
    for pair in order {
        if n_columns >= BATCH_COLUMNS {
            break;
        }
        let elements: Vec<PairElement> = elements[pair]
            .iter()
            .copied()
            .filter(|e| diagonal[e.row] >= smallest_pivot)
            .collect();
        n_columns += elements.len();
        candidates.push(Candidate { pair, elements });
    }
    candidates
}

/// Returns the integrals of all function pairs (rows) with those of `candidates` (columns), with
/// zeros for the shell pairs that are `negligible` together.
fn integral_columns(
    pairs: &ScreenedPairs,
    kernel: &mut EriKernel,
    elements: &[Vec<PairElement>],
    candidates: &[Candidate],
    n_rows: usize,
    negligible: impl Fn(usize, usize) -> bool,
) -> Matrix {
    let mut columns = Matrix::zeros(n_rows, candidates.iter().map(|c| c.elements.len()).sum());
    let mut start = 0;
    for candidate in candidates {
        for (pair, rows) in elements.iter().enumerate() {
            if negligible(pair, candidate.pair) {
                continue;
            }
            let ([bra, ket], block) = pairs.integrals(kernel, [pair, candidate.pair]);
            let exchanged = bra != pair;
            let n_ket = pairs.pairs()[ket].n_functions();
            for (column, c) in candidate.elements.iter().enumerate() {
                for r in rows {
                    let (row, col) = if exchanged { (c, r) } else { (r, c) };
                    columns[(r.row, start + column)] = block[row.position * n_ket + col.position];
                }
            }
        }
        start += candidate.elements.len();
    }
    columns
}

/// Appends the vectors of the pivots among some `columns` of the integrals to `vectors`, and
/// subtracts their squares from the `diagonal` of the residual.
///
/// `integrals` has a column for each of the function pairs with the rows `columns`. Subtracting
/// `Σ_P L_ij,P L_kl,P` with the `vectors` so far gives their residual, which is taken as zero for
/// each row `ij` and column `c` with `is_neglected(ij, c)`. The pivots are the columns with the
/// largest diagonal element left, as long as there is one of at least `smallest_pivot`.
///
/// The pivots only depend on the rows `columns` of the residual, so they are found first. The new
/// vectors then follow for some rows at a time, which the `threads` share.
#[expect(clippy::too_many_arguments, reason = "the state of the decomposition and its settings")]
pub(crate) fn append_vectors(
    integrals: &Matrix,
    columns: &[usize],
    is_neglected: impl Fn(usize, usize) -> bool + Sync,
    diagonal: &mut [f64],
    smallest_pivot: f64,
    (vectors, reservation): &mut (Vec<f64>, MemoryReservation),
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<(), MemoryError> {
    let n_rows = integrals.nrows();
    let n_columns = columns.len();
    let n_old = vectors.len() / n_rows;
    let old = MatrixRef::from_column_major_slice(vectors, n_rows, n_old);
    let old_at_columns = Matrix::from_fn(n_columns, n_old, |c, p| old[(columns[c], p)]);
    let mut square = Matrix::from_fn(n_columns, n_columns, |r, c| integrals[(columns[r], c)]);
    square.add_product(-1.0, old_at_columns.as_ref(), old_at_columns.transpose());
    for (r, c) in (0..n_columns).flat_map(|c| (0..n_columns).map(move |r| (r, c))) {
        if is_neglected(columns[r], c) {
            square[(r, c)] = 0.0;
        }
    }
    let steps = factorise(square, columns.iter().map(|&row| diagonal[row]).collect(), smallest_pivot);
    let n_new = steps.len();

    let start = vectors.len();
    budget.grow_vec(vectors, reservation, n_rows * n_new, 0.0, PURPOSE)?;
    let (old, new) = vectors.split_at_mut(start);
    let old = MatrixRef::from_column_major_slice(old, n_rows, n_old);
    let old_at_pivots = Matrix::from_fn(n_new, n_old, |k, p| old_at_columns[(steps[k].column, p)]);
    // The new vectors in each range of rows.
    let mut parts: Vec<Vec<&mut [f64]>> = Vec::new();
    parts.resize_with(n_rows.div_ceil(ROWS_PER_PART), || Vec::with_capacity(n_new));
    for vector in new.chunks_exact_mut(n_rows) {
        let pieces = vector.chunks_mut(ROWS_PER_PART);
        parts.iter_mut().zip(pieces).for_each(|(part, piece)| part.push(piece));
    }
    let parts = parts.into_iter().zip(diagonal.chunks_mut(ROWS_PER_PART));
    threads.map(parts.enumerate(), |(index, (mut vectors, diagonal))| {
        let first_row = index * ROWS_PER_PART;
        let rows = first_row..first_row + diagonal.len();
        let mut residual = Matrix::from_fn(rows.len(), n_new, |r, k| integrals[(first_row + r, steps[k].column)]);
        let old = old.transpose().columns(rows.clone()).transpose();
        residual.add_product(-1.0, old, old_at_pivots.transpose());
        for (k, step) in steps.iter().enumerate() {
            let (earlier, later) = vectors.split_at_mut(k);
            let vector = &mut *later[0];
            vector.copy_from_slice(&residual.as_slice()[k * rows.len()..][..rows.len()]);
            for (x, row) in vector.iter_mut().zip(rows.clone()) {
                if is_neglected(row, step.column) {
                    *x = 0.0;
                }
            }
            for (earlier, factor) in earlier.iter().zip(&step.earlier_vectors) {
                vector.iter_mut().zip(&**earlier).for_each(|(x, y)| *x -= factor * y);
            }
            for (x, d) in vector.iter_mut().zip(&mut *diagonal) {
                *x *= step.scale;
                *d -= *x * *x;
            }
        }
    });
    // Exactly zero without rounding errors; this way they are never pivots again.
    steps.iter().for_each(|step| diagonal[columns[step.column]] = 0.0);
    Ok(())
}

/// Number of rows of the vectors that are computed together.
///
/// For each range of rows the matrix product copies its other factor, which takes the longer
/// compared with the product itself the fewer rows there are. With more rows, the vectors of a
/// batch don't fit in the cache of a processor core.
const ROWS_PER_PART: usize = 512;

/// One step of the decomposition of some columns, which gives the vector
/// `L_k = scale · (R_k − Σ_j earlier_vectors[j] · L_j)` from the residual `R_k` of one of them,
/// with the sum over the vectors `L_j` of the earlier steps.
#[derive(Debug)]
struct Step {
    /// The index of the pivot among the columns.
    column: usize,
    earlier_vectors: Vec<f64>,
    scale: f64,
}

/// Decomposes the `residual` between some function pairs, as long as there is a pivot of at least
/// `smallest_pivot`.
///
/// The pivots are chosen by `diagonal`, the residuals of the pairs with themselves. These are
/// followed separately, because all pairs need them at every step.
fn factorise(mut residual: Matrix, mut diagonal: Vec<f64>, smallest_pivot: f64) -> Vec<Step> {
    let n = diagonal.len();
    let mut open: Vec<usize> = (0..n).collect();
    let mut vectors: Vec<Vec<f64>> = Vec::new();
    let mut steps = Vec::new();
    while let Some(index) = (0..open.len())
        .max_by(|&x, &y| diagonal[open[x]].total_cmp(&diagonal[open[y]]))
        .filter(|&index| diagonal[open[index]] >= smallest_pivot)
    {
        let pivot = open.swap_remove(index);
        let scale = 1.0 / diagonal[pivot].sqrt();
        let vector: Vec<f64> = residual.as_slice()[pivot * n..][..n].iter().map(|x| scale * x).collect();
        for &column in &open {
            diagonal[column] -= vector[column] * vector[column];
            let target = &mut residual.as_mut_slice()[column * n..][..n];
            target.iter_mut().zip(&vector).for_each(|(t, x)| *t -= vector[column] * x);
        }
        steps.push(Step {
            column: pivot,
            earlier_vectors: vectors.iter().map(|vector| vector[pivot]).collect(),
            scale,
        });
        vectors.push(vector);
    }
    steps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EriFactors;
    use crate::eri_factors::test_utils::{
        diatomic,
        errors,
        shell,
    };
    use crate::two_electron::mixed_shells;

    fn factors(basis: &AoBasis, threshold: f64) -> EriFactors<'_> {
        EriFactors::cholesky(basis, threshold, &MemoryBudget::unlimited()).unwrap()
    }

    fn check_errors(name: &str, basis: &AoBasis, thresholds: &[f64]) {
        let mut n_vectors = 0;
        for &threshold in thresholds {
            let factors = factors(basis, threshold);
            let errors = errors(&factors);
            assert!(
                errors.max_abs() < threshold,
                "{name}, {threshold:e}: error {:e}",
                errors.max_abs()
            );
            // The residual is positive semi-definite, up to the neglected integrals.
            for ij in 0..errors.nrows() {
                assert!(errors[(ij, ij)] > -0.1 * threshold, "{name}, {threshold:e}: pair {ij}");
            }
            assert!(
                factors.n_vectors() > n_vectors,
                "{name}, {threshold:e}: more accuracy, more vectors"
            );
            n_vectors = factors.n_vectors();
        }
        assert!(
            n_vectors <= triangle_len(basis.n_functions()),
            "{name}: at most one vector per pair"
        );
    }

    #[test]
    fn test_errors_are_below_the_threshold() {
        // Near atoms, and atoms so far apart that whole shell pairs are neglected.
        check_errors("near", &diatomic(2.5), &[1e-2, 1e-4, 1e-6, 1e-8, 1e-11]);
        check_errors("far", &diatomic(14.0), &[1e-2, 1e-4, 1e-6, 1e-8, 1e-11]);
    }

    #[test]
    fn test_mixed_kinds_and_high_l() {
        let basis = AoBasis::new(mixed_shells([0.0; 3]));
        check_errors("mixed", &basis, &[1e-3, 1e-6, 1e-9]);
    }

    #[test]
    fn test_one_function() {
        // One vector, √(00|00), with (00|00) = 2 √(α/π).
        let basis = AoBasis::new(vec![shell([0.0; 3], 0, &[0.8], &[1.0])]);
        let factors = factors(&basis, 1e-6);
        assert_eq!(factors.n_vectors(), 1);
        let expected = (2.0 * (0.8 / std::f64::consts::PI).sqrt()).sqrt();
        assert!((factors.vectors()[(0, 0)] - expected).abs() < 1e-14);
    }

    #[test]
    fn test_repeated_functions_add_no_vectors() {
        // The products of a repeated function are those of the original one.
        let single = diatomic(2.5);
        let repeated: AoBasis = single.shells().iter().chain(single.shells()).cloned().collect();
        let (single, repeated) = (factors(&single, 1e-8), factors(&repeated, 1e-8));
        assert!(errors(&repeated).max_abs() < 1e-8);
        // The order of equal pivots may differ, which changes the number a little.
        let difference = repeated.n_vectors().abs_diff(single.n_vectors());
        assert!(
            20 * difference < single.n_vectors(),
            "{} and {}",
            repeated.n_vectors(),
            single.n_vectors()
        );
    }

    #[test]
    fn test_memory_is_reserved_and_released() {
        let basis = diatomic(2.5);
        let n_pairs = triangle_len(basis.n_functions());
        let budget = MemoryBudget::unlimited();
        let factors = EriFactors::cholesky(&basis, 1e-4, &budget).unwrap();
        let bytes = n_pairs * factors.n_vectors() * size_of::<f64>();
        assert!(std::ptr::eq(factors.basis(), &basis));
        assert_eq!(budget.used(), bytes);
        drop(factors);
        assert_eq!(budget.used(), 0);

        // One byte short: the last vectors don't fit, and nothing stays reserved.
        let budget = MemoryBudget::new(bytes - 1);
        let error = EriFactors::cholesky(&basis, 1e-4, &budget).unwrap_err();
        assert!(matches!(error, MemoryError::ExceedsBudget { limit, .. } if limit == bytes - 1));
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn test_no_shells() {
        let basis = AoBasis::new(Vec::new());
        let factors = factors(&basis, 1e-6);
        assert_eq!((factors.n_functions(), factors.n_vectors()), (0, 0));
        assert_eq!((factors.vectors().nrows(), factors.vectors().ncols()), (0, 0));
    }

    #[test]
    #[should_panic(expected = "the Cholesky threshold must be finite and positive")]
    fn test_zero_threshold_panics() {
        factors(&diatomic(2.5), 0.0);
    }
}
