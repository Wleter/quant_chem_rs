//! The transformation of electron-repulsion integrals from basis functions to orbitals.

use std::ops::Range;

use qc_integral::EriTensor;
use qc_matrix::{
    Matrix,
    MatrixRef,
    unpack_symmetric,
};
use qc_tensor::Tensor4;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

/// Number of index pairs whose `N × N` matrices enter one matrix product.
///
/// Larger batches read the packed integrals in longer runs, until their `N² · BATCH_SIZE` elements
/// no longer fit in the cache.
const BATCH_SIZE: usize = 16;

/// Returns the electron-repulsion integrals `(pq|rs)` over the given sets of orbitals.
///
/// `orbitals` has the coefficients `C` of the orbitals `p`, `q`, `r` and `s`, with one column per
/// orbital and one row per function of the [basis](EriTensor::basis) of `eri`:
///
/// `(pq|rs) = Σ_ijkl C_ip C_jq C_kr C_ls (ij|kl)`
///
/// The four sets are independent of each other. They need not be orthogonal, and may have different
/// numbers of orbitals or be the same.
///
/// # Method
///
/// The indices are transformed one after the other by matrix products. For `N` basis functions and
/// `n_p`, …, `n_s` orbitals, the pair `kl` takes about `n_r N⁴ + n_r n_s N³` operations and the
/// pair `ij` after it `2 n_r n_s (n_p N² + n_p n_q N)`. Since `(pq|rs)` is unchanged under `p ↔ q`,
/// `r ↔ s` and `pq ↔ rs`, the caller can choose the order of the sets. It is cheapest with the
/// smaller set of each pair first, and with the pair of fewer products of orbitals last. Everything
/// runs on one thread.
///
/// # Memory
///
/// The result and the half-transformed integrals `(ij|rs)`, `n_r n_s N²/2` numbers, are reserved
/// from `budget`. If the latter don't fit beside the result, they are computed for fewer orbitals
/// `s` at a time. This takes longer, because every part goes through all integrals again.
///
/// # Errors
///
/// Returns a [`MemoryError`] if the result, together with the half-transformed integrals for a
/// single orbital `s`, doesn't fit in the budget, or if an allocation fails.
///
/// # Panics
///
/// Panics if a coefficient matrix doesn't have one row per basis function.
///
/// # Examples
///
/// ```
/// use qc_integral::EriTensor;
/// use qc_matrix::Matrix;
/// use qc_orbital_integrals::transform;
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// // Two s functions, and the sum and the difference of them as orbitals.
/// let s = |z| Shell::new([0.0, 0.0, z], 0, ShellKind::Spherical, vec![0.8], vec![1.0]);
/// let basis = AoBasis::new(vec![s(0.0)?, s(1.4)?]);
/// let budget = MemoryBudget::unlimited();
/// let eri = EriTensor::compute(&basis, 0.0, &budget)?;
/// let sum = Matrix::from_column_major(2, 1, vec![1.0, 1.0]);
/// let difference = Matrix::from_column_major(2, 1, vec![1.0, -1.0]);
///
/// // (sd|sd) is the repulsion of the density φ₀² − φ₁² with itself.
/// let integrals = transform(&eri, [&sum, &difference, &sum, &difference], &budget)?;
/// let expected = 2.0 * (eri.get(0, 0, 0, 0) - eri.get(0, 0, 1, 1));
/// assert!((integrals[[0, 0, 0, 0]] - expected).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn transform(eri: &EriTensor<'_>, orbitals: [&Matrix; 4], budget: &MemoryBudget) -> Result<Tensor4, MemoryError> {
    let n = eri.n_functions();
    for (name, coefficients) in ["p", "q", "r", "s"].iter().zip(orbitals) {
        assert_eq!(
            coefficients.nrows(),
            n,
            "the coefficients of the orbitals {name} must have one row for each of the {n} basis functions"
        );
    }
    let dims = orbitals.map(Matrix::ncols);
    let mut integrals = Tensor4::zeros(dims, budget, "transformed integrals")?;
    if n == 0 || integrals.as_slice().is_empty() {
        return Ok(integrals);
    }

    let [p, q, r, _] = orbitals.map(Matrix::as_ref);
    let [n_p, n_q, n_r, n_s] = dims;
    let n_pairs = n * (n + 1) / 2;
    // As many orbitals s at a time as the budget has room for.
    let bytes_per_orbital = (n_pairs * n_r).saturating_mul(size_of::<f64>());
    let part = (budget.limit().saturating_sub(budget.used()) / bytes_per_orbital).clamp(1, n_s);
    let (mut half, _reservation) = budget.filled_vec(n_pairs * n_r * part, 0.0, "half-transformed integrals")?;

    let parts = integrals.as_mut_slice().chunks_mut(n_p * n_q * n_r * part);
    for (index, integrals) in parts.enumerate() {
        let start = index * part;
        let n_part = part.min(n_s - start);
        let half = &mut half[..n_pairs * n_r * n_part];
        let s = orbitals[3].columns(start..start + n_part);
        transform_ket(eri.as_slice(), r, s, half);
        transform_bra(half, p, q, integrals);
    }
    Ok(integrals)
}

/// Writes the half-transformed integrals `(ij|rs)` to `half`, with the pair `i ≥ j` running
/// fastest, then `r`, then `s`.
///
/// `eri` has the integrals over basis functions in the packed order of [`EriTensor`].
fn transform_ket(eri: &[f64], r: MatrixRef<'_>, s: MatrixRef<'_>, half: &mut [f64]) {
    let n = r.nrows();
    let n_r = r.ncols();
    let n_pairs = n * (n + 1) / 2;
    let mut columns = vec![0.0; n_pairs * BATCH_SIZE.min(n_pairs)];
    let mut block = Vec::new();
    for start in (0..n_pairs).step_by(BATCH_SIZE) {
        let batch = start..(start + BATCH_SIZE).min(n_pairs);
        let columns = &mut columns[..n_pairs * batch.len()];
        gather_columns(eri, n_pairs, batch.clone(), columns);
        let transformed = transform_pairs(columns, r, s, &mut block);
        // From the order (r, ij, s) to (ij, r, s).
        for (rs, half) in half.chunks_exact_mut(n_pairs).enumerate() {
            let (r, s) = (rs % n_r, rs / n_r);
            let column = &transformed.as_slice()[s * transformed.nrows()..][..transformed.nrows()];
            for (value, transformed) in half[batch.clone()].iter_mut().zip(column.chunks_exact(n_r)) {
                *value = transformed[r];
            }
        }
    }
}

/// Writes the integrals `(pq|rs)` to `integrals`, with `p` running fastest, then `q`, then the
/// pairs `rs` in the order of `half`, which has `(ij|rs)` with the pair `i ≥ j` running fastest.
fn transform_bra(half: &[f64], p: MatrixRef<'_>, q: MatrixRef<'_>, integrals: &mut [f64]) {
    let n = p.nrows();
    let n_pairs = n * (n + 1) / 2;
    let (n_p, n_q) = (p.ncols(), q.ncols());
    let mut block = Vec::new();
    let batches = half.chunks(n_pairs * BATCH_SIZE);
    for (half, integrals) in batches.zip(integrals.chunks_mut(n_p * n_q * BATCH_SIZE)) {
        let transformed = transform_pairs(half, p, q, &mut block);
        // From the order (p, rs, q) to (p, q, rs).
        for (rs, integrals) in integrals.chunks_exact_mut(n_p * n_q).enumerate() {
            for (q, integrals) in integrals.chunks_exact_mut(n_p).enumerate() {
                let column = &transformed.as_slice()[q * transformed.nrows()..];
                integrals.copy_from_slice(&column[rs * n_p..][..n_p]);
            }
        }
    }
}

/// Copies the columns `batch` of the symmetric matrix `(kl|ij)` over pairs of basis functions to
/// `columns`, one after the other.
///
/// `eri` has the rows of its lower triangle one after the other.
fn gather_columns(eri: &[f64], n_pairs: usize, batch: Range<usize>, columns: &mut [f64]) {
    let row = |kl: usize| &eri[kl * (kl + 1) / 2..][..=kl];
    // Up to the diagonal, a column is the row of the same pair.
    for (column, ij) in columns.chunks_exact_mut(n_pairs).zip(batch.clone()) {
        column[..=ij].copy_from_slice(row(ij));
    }
    // Below it, each later row has one element of every column.
    for kl in batch.start + 1..n_pairs {
        for (column, &value) in row(kl)[batch.start..batch.end.min(kl)].iter().enumerate() {
            columns[column * n_pairs + kl] = value;
        }
    }
}

/// Returns `leftᵀ A_b right` for all symmetric matrices `A_b` over basis functions, whose lower
/// triangles are one after the other in `packed`.
///
/// Element `(l, r)` for `A_b` is in row `l + n_l b` and column `r` of the result, where `n_l` is
/// the number of columns of `left`. `block` is scratch space.
fn transform_pairs(packed: &[f64], left: MatrixRef<'_>, right: MatrixRef<'_>, block: &mut Vec<f64>) -> Matrix {
    let n = left.nrows();
    let packed = packed.chunks_exact(n * (n + 1) / 2);
    let n_matrices = packed.len();
    block.resize(n * n_matrices * n, 0.0);
    unpack_symmetric(packed, n, block);
    let half = left.transpose() * MatrixRef::from_column_major_slice(block, n, n_matrices * n);
    MatrixRef::from_column_major_slice(half.as_slice(), left.ncols() * n_matrices, n) * right
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ,
        ao_basis,
        molecule,
    };
    use qc_shell::{
        AoBasis,
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        H2O_ATOMS,
        H2O_DIMS,
        H2O_INTEGRALS,
    };
    use super::*;

    /// Absolute tolerance against PySCF, in Eₕ. The largest deviation is below 5e-13, for elements
    /// of up to 70.
    const PYSCF_TOLERANCE: f64 = 1e-12;

    /// Coefficients without structure, different for each `set`. The same formula is in
    /// `reference_scripts/orbital_integrals.py`.
    fn coefficients(n_functions: usize, n_orbitals: usize, set: usize) -> Matrix {
        Matrix::from_fn(n_functions, n_orbitals, |i, p| {
            (0.7 * ((i + 1) * (p + 1)) as f64 + set as f64).cos()
        })
    }

    fn orbitals(n_functions: usize, dims: [usize; 4]) -> [Matrix; 4] {
        [0, 1, 2, 3].map(|set| coefficients(n_functions, dims[set], set))
    }

    fn compute(basis: &AoBasis) -> EriTensor<'_> {
        EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap()
    }

    fn transform_unlimited(eri: &EriTensor<'_>, orbitals: [&Matrix; 4]) -> Tensor4 {
        transform(eri, orbitals, &MemoryBudget::unlimited()).unwrap()
    }

    /// `n` s functions at positions without symmetry.
    fn s_functions(n: usize) -> AoBasis {
        (0..n)
            .map(|i| {
                let x = i as f64;
                let center = [(1.3 * x).sin(), (2.1 * x).cos(), 0.4 * x];
                Shell::new(center, 0, ShellKind::Spherical, vec![0.4 + 0.1 * x], vec![1.0]).unwrap()
            })
            .collect()
    }

    fn h2o() -> AoBasis {
        ao_basis(&molecule(H2O_ATOMS, 0, 1), CC_PVDZ, ShellKind::Spherical)
    }

    #[test]
    fn test_vs_definition() {
        // Direct sums over all N⁴ orders of the indices, with a different size of every set.
        let basis = s_functions(4);
        let eri = compute(&basis);
        let c = orbitals(4, [2, 3, 1, 5]);
        let integrals = transform_unlimited(&eri, c.each_ref());
        assert_eq!(integrals.dims(), [2, 3, 1, 5]);
        for s in 0..5 {
            for q in 0..3 {
                for p in 0..2 {
                    let mut expected = 0.0;
                    for (i, j, k, l) in (0..256).map(|n| (n / 64, n / 16 % 4, n / 4 % 4, n % 4)) {
                        expected += c[0][(i, p)] * c[1][(j, q)] * c[2][(k, 0)] * c[3][(l, s)] * eri.get(i, j, k, l);
                    }
                    assert_approx_eq!(abs => integrals[[p, q, 0, s]], expected, 1e-13, "({p} {q}|0 {s})");
                }
            }
        }
    }

    #[test]
    fn test_h2o_vs_pyscf() {
        // 24 functions have 300 pairs, which is not a multiple of the batch size.
        let basis = h2o();
        let c = orbitals(basis.n_functions(), H2O_DIMS);
        let integrals = transform_unlimited(&compute(&basis), c.each_ref());
        assert_eq!(integrals.as_slice().len(), H2O_INTEGRALS.len());
        for (position, (&computed, &expected)) in integrals.as_slice().iter().zip(H2O_INTEGRALS).enumerate() {
            assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "element {position}");
        }
    }

    #[test]
    fn test_more_orbital_pairs_than_a_batch() {
        // The 81 pairs rs take several batches. All sets are the same, so exchanging the indices
        // of a pair and the pairs leaves every integral unchanged, although each index goes through
        // a different part of the transformation.
        let basis = s_functions(9);
        let c = coefficients(9, 9, 0);
        let integrals = transform_unlimited(&compute(&basis), [&c; 4]);
        for [p, q, r, s] in (0..9_usize.pow(4)).map(|n| [n / 729, n / 81 % 9, n / 9 % 9, n % 9]) {
            let value = integrals[[p, q, r, s]];
            for other in [[q, p, r, s], [p, q, s, r], [r, s, p, q]] {
                assert_approx_eq!(abs => integrals[other], value, 1e-11, "({p} {q}|{r} {s}) and {other:?}");
            }
        }
    }

    #[test]
    fn test_identity_gives_the_integrals_over_functions() {
        let basis = s_functions(5);
        let eri = compute(&basis);
        let identity = Matrix::identity(5);
        let integrals = transform_unlimited(&eri, [&identity; 4]);
        for [i, j, k, l] in (0..625).map(|n| [n / 125, n / 25 % 5, n / 5 % 5, n % 5]) {
            assert_eq!(integrals[[i, j, k, l]], eri.get(i, j, k, l), "({i} {j}|{k} {l})");
        }
    }

    #[test]
    fn test_parts_within_the_budget() {
        // 6 functions have 21 pairs, so (ij|rs) takes 21 · 3 numbers for each of the 5 orbitals s.
        let basis = s_functions(6);
        let eri = compute(&basis);
        let dims = [2, 4, 3, 5];
        let c = orbitals(6, dims);
        let expected = transform_unlimited(&eri, c.each_ref());
        let result = 8 * dims.iter().product::<usize>();
        let per_orbital = 8 * 21 * 3;
        // Room for one orbital at a time, for two with a rest of one, and for all of them.
        for n_orbitals in [1, 2, 5] {
            let budget = MemoryBudget::new(result + n_orbitals * per_orbital + 7);
            let integrals = transform(&eri, c.each_ref(), &budget).unwrap();
            assert_eq!(budget.used(), result, "{n_orbitals} orbitals at a time");
            for (&computed, &expected) in integrals.as_slice().iter().zip(expected.as_slice()) {
                assert_approx_eq!(abs => computed, expected, 1e-13, "{n_orbitals} orbitals at a time");
            }
        }

        let budget = MemoryBudget::new(result + per_orbital - 1);
        let error = transform(&eri, c.each_ref(), &budget).unwrap_err();
        assert!(
            matches!(&error, MemoryError::ExceedsBudget { purpose, .. } if purpose == "half-transformed integrals"),
            "{error:?}"
        );
        assert_eq!(budget.used(), 0);
        let error = transform(&eri, c.each_ref(), &MemoryBudget::new(result - 1)).unwrap_err();
        assert!(
            matches!(&error, MemoryError::ExceedsBudget { purpose, .. } if purpose == "transformed integrals"),
            "{error:?}"
        );
    }

    #[test]
    fn test_nothing_to_transform() {
        // No orbitals in one of the sets, and no functions.
        let basis = s_functions(3);
        let eri = compute(&basis);
        for empty in 0..4 {
            let mut dims = [2; 4];
            dims[empty] = 0;
            let integrals = transform_unlimited(&eri, orbitals(3, dims).each_ref());
            assert_eq!((integrals.dims(), integrals.as_slice().len()), (dims, 0));
        }
        let basis = AoBasis::new(Vec::new());
        let integrals = transform_unlimited(&compute(&basis), orbitals(0, [0; 4]).each_ref());
        assert!(integrals.as_slice().is_empty());
    }

    #[test]
    #[should_panic(expected = "the coefficients of the orbitals r must have one row for each of the 3 basis functions")]
    fn test_wrong_number_of_rows_panics() {
        let c = Matrix::zeros(3, 2);
        transform_unlimited(&compute(&s_functions(3)), [&c, &c, &Matrix::zeros(2, 3), &c]);
    }
}
