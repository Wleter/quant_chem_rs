//! Symmetric and antisymmetric matrices as the integrals see them: checked, and packed over
//! function pairs.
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

/// How a matrix changes when its two indices are exchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndexSymmetry {
    Symmetric,
    Antisymmetric,
}

impl IndexSymmetry {
    /// Returns the factor that an element gets if its indices are exchanged.
    pub(crate) fn sign(self) -> f64 {
        match self {
            Self::Symmetric => 1.0,
            Self::Antisymmetric => -1.0,
        }
    }
}

/// Returns `(D + Dᵀ)/2` for a symmetric and `(D − Dᵀ)/2` for an antisymmetric `density`.
///
/// # Panics
///
/// Panics if `density` is not `n × n` or doesn't have the given `symmetry` within
/// [`SYMMETRY_TOLERANCE`].
pub(crate) fn symmetrised(density: MatrixRef<'_>, n: usize, symmetry: IndexSymmetry) -> Matrix {
    assert_eq!(
        (density.nrows(), density.ncols()),
        (n, n),
        "the density must be a square matrix over the {n} basis functions"
    );
    let mut largest = 0.0_f64;
    let mut asymmetry = 0.0_f64;
    let symmetric = Matrix::from_fn(n, n, |i, j| {
        let (x, y) = (density[(i, j)], symmetry.sign() * density[(j, i)]);
        largest = largest.max(x.abs());
        asymmetry = asymmetry.max((x - y).abs());
        0.5 * (x + y)
    });
    assert!(
        asymmetry <= SYMMETRY_TOLERANCE * largest,
        "the density must be {}, but the sum or difference of an element and its transpose is up to {asymmetry:e}",
        match symmetry {
            IndexSymmetry::Symmetric => "symmetric",
            IndexSymmetry::Antisymmetric => "antisymmetric",
        }
    );
    symmetric
}

/// Returns [`symmetrised`] for each of `densities`.
///
/// # Panics
///
/// Panics as `symmetrised`.
pub(crate) fn symmetrised_all(densities: &[MatrixRef<'_>], n: usize, symmetry: IndexSymmetry) -> Vec<Matrix> {
    densities.iter().map(|&density| symmetrised(density, n, symmetry)).collect()
}

/// Returns `D_kl + D_lk` for the pairs `k > l` and `D_kk` for `k = l`, so that a sum over the pairs
/// covers all `k, l`.
pub(crate) fn packed_density(density: &Matrix) -> Vec<f64> {
    let (n, elements) = (density.nrows(), density.as_slice());
    let pairs = (0..n).flat_map(|k| (0..=k).map(move |l| (k, l)));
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

/// Returns the symmetric `n × n` matrix with the elements `packed` over the pairs.
pub(crate) fn unpacked(packed: &[f64], n: usize) -> Matrix {
    Matrix::from_fn(n, n, |i, j| {
        let (high, low) = (i.max(j), i.min(j));
        packed[high * (high + 1) / 2 + low]
    })
}
