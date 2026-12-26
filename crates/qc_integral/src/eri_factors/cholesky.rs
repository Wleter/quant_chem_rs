//! Pivoted Cholesky decomposition of the matrix `(ij|kl)` over function pairs, computing only the
//! columns it needs.

use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_shell::AoBasis;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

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
const SCREENING_FACTOR: f64 = 1e-2;

/// Smallest accepted pivot, relative to the largest diagonal element at the start of a batch.
///
/// Each shell pair with a pivot costs the integrals with all other pairs. Smaller values take more
/// pivots from the same shell pairs, but these are further from the best ones, which gives more
/// vectors: 1 % more than with `1e-2` for three water molecules in cc-pVDZ.
const SPAN: f64 = 1e-3;

/// Number of columns after which no further shell pair is added to a batch.
const BATCH_COLUMNS: usize = 64;

/// What the budget is asked for.
const PURPOSE: &str = "Cholesky vectors of the electron-repulsion integrals";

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
    let mut pairs = ScreenedPairs::new(basis, SCREENING_FACTOR * threshold);
    let elements: Vec<Vec<PairElement>> = pairs.pairs().iter().map(pair_elements).collect();
    let mut diagonal = diagonal(&mut pairs, &elements, n_rows);

    let (mut vectors, mut reservation) = budget.filled_vec(0, 0.0, PURPOSE)?;
    loop {
        // The largest diagonal element of each shell pair.
        let largest: Vec<f64> = elements
            .iter()
            .map(|elements| elements.iter().map(|e| diagonal[e.row]).fold(0.0, f64::max))
            .collect();
        let overall = largest.iter().copied().fold(0.0, f64::max);
        if overall < threshold {
            return Ok((vectors, reservation));
        }
        let smallest_pivot = threshold.max(SPAN * overall);

        let candidates = candidates(&elements, &largest, &diagonal, smallest_pivot);
        let columns: Vec<usize> = candidates.iter().flat_map(|c| c.elements.iter().map(|e| e.row)).collect();
        let negligible = |x: usize, y: usize| (largest[x] * largest[y]).sqrt() < SCREENING_FACTOR * threshold;
        let mut residual = integral_columns(&mut pairs, &elements, &candidates, n_rows, negligible);
        subtract_vectors(&mut residual, &vectors, &columns);
        // A neglected integral is one whose residual is taken as zero, whatever the vectors so far
        // give for it.
        let mut column = 0;
        for candidate in &candidates {
            for (pair, elements) in elements.iter().enumerate() {
                if negligible(pair, candidate.pair) {
                    for c in column..column + candidate.elements.len() {
                        elements.iter().for_each(|e| residual[(e.row, c)] = 0.0);
                    }
                }
            }
            column += candidate.elements.len();
        }

        let new = factorise(residual, &columns, &mut diagonal, smallest_pivot);
        let start = vectors.len();
        budget.grow_vec(&mut vectors, &mut reservation, new.len(), 0.0, PURPOSE)?;
        vectors[start..].copy_from_slice(&new);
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
fn diagonal(pairs: &mut ScreenedPairs, elements: &[Vec<PairElement>], n_rows: usize) -> Vec<f64> {
    let mut diagonal = vec![0.0; n_rows];
    for (pair, elements) in elements.iter().enumerate() {
        let n = pairs.pairs()[pair].n_functions();
        let block = pairs.integrals(pair, pair);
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
    pairs: &mut ScreenedPairs,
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
            let exchanged = pairs.is_exchange_cheaper(pair, candidate.pair);
            let (bra, ket) = if exchanged {
                (candidate.pair, pair)
            } else {
                (pair, candidate.pair)
            };
            let n_ket = pairs.pairs()[ket].n_functions();
            let block = pairs.integrals(bra, ket);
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

/// Subtracts `Σ_P L_ij,P L_kl,P` with the `vectors` `L_P` from `residual`, whose columns belong to
/// the function pairs `kl` with the rows `columns`.
fn subtract_vectors(residual: &mut Matrix, vectors: &[f64], columns: &[usize]) {
    let n_rows = residual.nrows();
    let vectors = MatrixRef::from_column_major_slice(vectors, n_rows, vectors.len() / n_rows);
    let at_columns = Matrix::from_fn(vectors.ncols(), columns.len(), |p, c| vectors[(columns[c], p)]);
    residual.add_product(-1.0, vectors, at_columns.as_ref());
}

/// Decomposes the `residual` columns, which belong to the rows `columns`, as long as there is a
/// pivot of at least `smallest_pivot` among them. Returns the new vectors one after another and
/// subtracts their squares from `diagonal`.
fn factorise(mut residual: Matrix, columns: &[usize], diagonal: &mut [f64], smallest_pivot: f64) -> Vec<f64> {
    let n_rows = residual.nrows();
    let mut open: Vec<usize> = (0..columns.len()).collect();
    let mut vectors = Vec::new();
    while let Some(index) = (0..open.len())
        .max_by(|&x, &y| diagonal[columns[open[x]]].total_cmp(&diagonal[columns[open[y]]]))
        .filter(|&index| diagonal[columns[open[index]]] >= smallest_pivot)
    {
        let pivot = open.swap_remove(index);
        let scale = 1.0 / diagonal[columns[pivot]].sqrt();
        let start = vectors.len();
        vectors.extend(residual.as_slice()[pivot * n_rows..][..n_rows].iter().map(|x| scale * x));
        let vector = &vectors[start..];

        for (d, x) in diagonal.iter_mut().zip(vector) {
            *d -= x * x;
        }
        // Exactly zero without rounding errors; this way it is never a pivot again.
        diagonal[columns[pivot]] = 0.0;
        for &column in &open {
            let factor = vector[columns[column]];
            let target = &mut residual.as_mut_slice()[column * n_rows..][..n_rows];
            for (t, x) in target.iter_mut().zip(vector) {
                *t -= factor * x;
            }
        }
    }
    vectors
}

#[cfg(test)]
mod tests {
    use qc_shell::{
        Shell,
        ShellKind,
    };

    use super::*;
    use crate::two_electron::mixed_shells;
    use crate::{
        EriFactors,
        EriTensor,
    };

    fn shell(center: [f64; 3], l: usize, exponents: &[f64], coefficients: &[f64]) -> Shell {
        Shell::new(center, l, ShellKind::Spherical, exponents.to_vec(), coefficients.to_vec()).unwrap()
    }

    /// Two atoms with general contractions, polarisation and diffuse functions, `distance` bohr
    /// apart.
    fn diatomic(distance: f64) -> AoBasis {
        [[0.0; 3], [0.3, 0.0, distance]]
            .into_iter()
            .flat_map(|center| {
                [
                    shell(center, 0, &[230.0, 35.0, 7.8, 2.2, 0.67], &[0.003, 0.02, 0.1, 0.3, 0.6]),
                    shell(center, 0, &[230.0, 35.0, 7.8, 2.2, 0.67], &[-0.001, -0.01, -0.05, -0.2, 0.7]),
                    shell(center, 0, &[0.05], &[1.0]),
                    shell(center, 1, &[5.0, 1.2, 0.3], &[0.1, 0.4, 0.6]),
                    shell(center, 1, &[0.3], &[1.0]),
                    shell(center, 2, &[0.9], &[1.0]),
                ]
            })
            .collect()
    }

    fn factors(basis: &AoBasis, threshold: f64) -> EriFactors<'_> {
        EriFactors::cholesky(basis, threshold, &MemoryBudget::unlimited()).unwrap()
    }

    /// Returns the exact integrals minus those of `factors`, over the unique function pairs.
    fn errors(factors: &EriFactors<'_>) -> Matrix {
        let exact = EriTensor::compute(factors.basis(), 0.0, &MemoryBudget::unlimited()).unwrap();
        let n_pairs = triangle_len(factors.n_functions());
        let exact = Matrix::from_fn(n_pairs, n_pairs, |p, q| exact.as_slice()[symmetric_index(p, q)]);
        exact - factors.vectors() * factors.vectors().transpose()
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
