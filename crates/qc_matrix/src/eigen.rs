//! Eigendecomposition of symmetric matrices through the backend.

use thiserror::Error;

use crate::{
    Matrix,
    MatrixRef,
};

/// The eigendecomposition `A = U diag(λ) Uᵀ` of a symmetric matrix, see
/// [`MatrixRef::symmetric_eigen`].
///
/// The sign of each eigenvector is arbitrary, and so is the basis chosen within the space of
/// equal eigenvalues.
#[derive(Clone, Debug, PartialEq)]
pub struct SymmetricEigen {
    /// The eigenvalues `λ` in ascending order.
    pub values: Vec<f64>,
    /// The orthogonal matrix `U`, whose column `k` is the eigenvector of `values[k]`.
    pub vectors: Matrix,
}

/// Why an eigendecomposition failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum EigenError {
    /// The matrix has an infinite or NaN element.
    #[error("cannot diagonalise a matrix with infinite or NaN elements")]
    NotFinite,
    /// The iterations of the eigensolver did not converge.
    #[error("the symmetric eigensolver did not converge")]
    NoConvergence,
}

impl MatrixRef<'_> {
    /// Returns the eigenvalues and orthonormal eigenvectors of this symmetric matrix.
    ///
    /// Only the elements on and below the diagonal are read, so the matrix is taken to be
    /// symmetric without a check. The computation uses faer's global parallelism setting.
    ///
    /// # Errors
    ///
    /// Returns [`EigenError::NotFinite`] if an element on or below the diagonal is infinite or
    /// NaN, and [`EigenError::NoConvergence`] if the eigensolver fails.
    ///
    /// # Panics
    ///
    /// Panics if the matrix is not square.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_matrix::Matrix;
    ///
    /// let a = Matrix::from_column_major(2, 2, vec![2.0, 1.0, 1.0, 2.0]);
    /// let eigen = a.as_ref().symmetric_eigen()?;
    /// assert!((eigen.values[0] - 1.0).abs() < 1e-14);
    /// assert!((eigen.values[1] - 3.0).abs() < 1e-14);
    /// # Ok::<(), qc_matrix::EigenError>(())
    /// ```
    pub fn symmetric_eigen(self) -> Result<SymmetricEigen, EigenError> {
        let n = self.nrows();
        assert_eq!(
            n,
            self.ncols(),
            "cannot diagonalise a {n} × {} matrix, it must be square",
            self.ncols()
        );
        if n == 0 {
            // faer's eigensolver requires at least one row.
            return Ok(SymmetricEigen {
                values: Vec::new(),
                vectors: Matrix::zeros(0, 0),
            });
        }
        if (0..n).any(|j| (j..n).any(|i| !self[(i, j)].is_finite())) {
            return Err(EigenError::NotFinite);
        }

        let eigen = self
            .to_faer()
            .self_adjoint_eigen(faer::Side::Lower)
            .map_err(|_| EigenError::NoConvergence)?;
        let (values, vectors) = (eigen.S().column_vector(), eigen.U());
        Ok(SymmetricEigen {
            values: (0..n).map(|k| values[k]).collect(),
            vectors: Matrix::from_fn(n, n, |i, k| vectors[(i, k)]),
        })
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    /// The `n × n` matrix with 2 on the diagonal and −1 beside it. Its eigenvalues are
    /// `2 − 2 cos(kπ/(n + 1))` for `k = 1..=n`.
    fn second_difference(n: usize) -> Matrix {
        Matrix::from_fn(n, n, |i, j| match i.abs_diff(j) {
            0 => 2.0,
            1 => -1.0,
            _ => 0.0,
        })
    }

    /// Returns `U diag(λ) Uᵀ`.
    fn reconstruct(eigen: &SymmetricEigen) -> Matrix {
        let u = &eigen.vectors;
        Matrix::from_fn(u.nrows(), u.ncols(), |i, k| u[(i, k)] * eigen.values[k]) * u.transpose()
    }

    #[test]
    fn test_symmetric_eigen_closed_form() {
        for n in [1, 2, 7, 60] {
            let a = second_difference(n);
            let eigen = a.as_ref().symmetric_eigen().unwrap();
            let expected: Vec<f64> = (1..=n)
                .map(|k| 2.0 - 2.0 * (k as f64 * std::f64::consts::PI / (n + 1) as f64).cos())
                .collect();

            assert_approx_eq!(abs iter => eigen.values, expected, 1e-13, "n = {n}");
            assert_approx_eq!(abs mat => reconstruct(&eigen), a, 1e-13, "n = {n}, U λ Uᵀ");
            let gram = eigen.vectors.transpose() * &eigen.vectors;
            assert_approx_eq!(abs mat => gram, Matrix::identity(n), 1e-13, "n = {n}, UᵀU");
        }
    }

    #[test]
    fn test_symmetric_eigen_degenerate() {
        // 1 + v vᵀ with |v|² = 14 has the eigenvalues 1, 1 and 15.
        let a = Matrix::from_fn(3, 3, |i, j| ((i + 1) * (j + 1)) as f64) + Matrix::identity(3);
        let eigen = a.as_ref().symmetric_eigen().unwrap();
        assert_approx_eq!(abs iter => eigen.values, [1.0, 1.0, 15.0], 1e-13);
        assert_approx_eq!(abs mat => reconstruct(&eigen), a, 1e-13);
    }

    #[test]
    fn test_symmetric_eigen_reads_lower_triangle() {
        let a = second_difference(4);
        let lower = Matrix::from_fn(4, 4, |i, j| if i >= j { a[(i, j)] } else { f64::NAN });
        let row_major: Vec<f64> = (0..4).flat_map(|i| (0..4).map(move |j| (i, j))).map(|ij| lower[ij]).collect();

        let expected = a.as_ref().symmetric_eigen().unwrap().values;
        for view in [lower.as_ref(), MatrixRef::from_row_major_slice(&row_major, 4, 4)] {
            let eigen = view.symmetric_eigen().unwrap();
            assert_approx_eq!(abs iter => eigen.values, expected, 1e-14);
        }
    }

    #[test]
    fn test_symmetric_eigen_empty() {
        let eigen = Matrix::zeros(0, 0).as_ref().symmetric_eigen().unwrap();
        assert!(eigen.values.is_empty());
        assert_eq!(eigen.vectors, Matrix::zeros(0, 0));
    }

    #[test]
    fn test_symmetric_eigen_not_finite() {
        for value in [f64::NAN, f64::INFINITY] {
            let mut a = second_difference(3);
            a[(2, 1)] = value;
            assert_eq!(a.as_ref().symmetric_eigen(), Err(EigenError::NotFinite));
        }
    }

    #[test]
    #[should_panic(expected = "cannot diagonalise a 2 × 3 matrix")]
    fn test_symmetric_eigen_not_square_panics() {
        let _ = Matrix::zeros(2, 3).as_ref().symmetric_eigen();
    }
}
