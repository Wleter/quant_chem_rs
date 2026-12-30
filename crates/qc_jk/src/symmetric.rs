//! Symmetric matrices as the integrals see them: checked, and packed over function pairs.
//!
//! Without another order of the pairs, that of the functions `i ≥ j` is at `i(i + 1)/2 + j`, as in
//! [`EriTensor`](qc_integral::EriTensor) and [`EriFactors`](qc_integral::EriFactors).

use qc_matrix::{
    Matrix,
    MatrixRef,
};

/// Largest accepted `|D_μν − D_νμ|` relative to the largest element of `D`. It leaves room for
/// the rounding errors of a density computed as a matrix product.
const SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Returns `(D + Dᵀ)/2`.
///
/// # Panics
///
/// Panics if `density` is not `n × n` or not symmetric within [`SYMMETRY_TOLERANCE`].
pub(crate) fn symmetrised(density: MatrixRef<'_>, n: usize) -> Matrix {
    assert_eq!(
        (density.nrows(), density.ncols()),
        (n, n),
        "the density must be a square matrix over the {n} basis functions"
    );
    let mut largest = 0.0_f64;
    let mut asymmetry = 0.0_f64;
    let symmetric = Matrix::from_fn(n, n, |i, j| {
        let (x, y) = (density[(i, j)], density[(j, i)]);
        largest = largest.max(x.abs());
        asymmetry = asymmetry.max((x - y).abs());
        0.5 * (x + y)
    });
    assert!(
        asymmetry <= SYMMETRY_TOLERANCE * largest,
        "the density must be symmetric, but elements differ from their transposes by up to {asymmetry:e}"
    );
    symmetric
}

/// Returns `D_kl + D_lk` for the pairs `k > l` and `D_kk` for `k = l`, so that a sum over the pairs
/// covers all `k, l`.
pub(crate) fn packed_density(density: &Matrix) -> Vec<f64> {
    packed_over(density, (0..density.nrows()).flat_map(|k| (0..=k).map(move |l| (k, l))))
}

/// As [`packed_density`], for the given `pairs` in their order.
pub(crate) fn packed_over(density: &Matrix, pairs: impl Iterator<Item = (usize, usize)>) -> Vec<f64> {
    let (n, elements) = (density.nrows(), density.as_slice());
    pairs
        .map(|(k, l)| {
            if k == l {
                elements[k + k * n]
            } else {
                2.0 * elements[k + l * n]
            }
        })
        .collect()
}

/// Writes the elements `packed` over the given `pairs` to the symmetric `matrix`.
pub(crate) fn unpack_over(packed: &[f64], pairs: &[(usize, usize)], matrix: &mut Matrix) {
    for (&(p, q), &value) in pairs.iter().zip(packed) {
        matrix[(p, q)] = value;
        matrix[(q, p)] = value;
    }
}

/// Returns the symmetric `n × n` matrix with the elements `packed` over the pairs.
pub(crate) fn unpacked(packed: &[f64], n: usize) -> Matrix {
    Matrix::from_fn(n, n, |i, j| {
        let (high, low) = (i.max(j), i.min(j));
        packed[high * (high + 1) / 2 + low]
    })
}
