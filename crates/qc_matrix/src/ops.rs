//! Arithmetic operators: matrix products through the backend and elementwise sums.

use std::ops::{
    Add,
    Mul,
    Sub,
};

use crate::{
    Matrix,
    MatrixRef,
};

/// Returns the product `a · b` as a new matrix, computed by faer's matrix multiplication with
/// faer's global parallelism setting.
///
/// # Panics
///
/// Panics if `a.ncols() != b.nrows()`.
fn product(a: MatrixRef<'_>, b: MatrixRef<'_>) -> Matrix {
    assert_eq!(
        a.ncols(),
        b.nrows(),
        "cannot multiply a {} × {} matrix by a {} × {} matrix",
        a.nrows(),
        a.ncols(),
        b.nrows(),
        b.ncols()
    );
    let mut result = Matrix::zeros(a.nrows(), b.ncols());
    faer::linalg::matmul::matmul(
        result.as_mut().into_faer(),
        faer::Accum::Replace,
        a.to_faer(),
        b.to_faer(),
        1.0,
        faer::get_global_parallelism(),
    );
    result
}

/// An operand of a matrix product: anything that can be viewed as a [`MatrixRef`].
trait Operand {
    fn view(&self) -> MatrixRef<'_>;
}

impl Operand for Matrix {
    fn view(&self) -> MatrixRef<'_> {
        self.as_ref()
    }
}

impl Operand for &Matrix {
    fn view(&self) -> MatrixRef<'_> {
        self.as_ref()
    }
}

impl Operand for MatrixRef<'_> {
    fn view(&self) -> MatrixRef<'_> {
        *self
    }
}

/// Implements `Mul` for every pair of the operand types `Matrix`, `&Matrix` and `MatrixRef`.
/// Owned operands are only borrowed for the product and dropped afterwards.
macro_rules! impl_mul {
    ($(($lhs:ty, $rhs:ty)),* $(,)?) => {$(
        impl Mul<$rhs> for $lhs {
            type Output = Matrix;

            /// Returns the matrix product.
            ///
            /// # Panics
            ///
            /// Panics if the inner dimensions differ.
            fn mul(self, rhs: $rhs) -> Matrix {
                product(self.view(), rhs.view())
            }
        }
    )*};
}

impl_mul!(
    (Matrix, Matrix),
    (Matrix, &Matrix),
    (Matrix, MatrixRef<'_>),
    (&Matrix, Matrix),
    (&Matrix, &Matrix),
    (&Matrix, MatrixRef<'_>),
    (MatrixRef<'_>, Matrix),
    (MatrixRef<'_>, &Matrix),
    (MatrixRef<'_>, MatrixRef<'_>),
);

impl Matrix {
    /// Applies `f` to each pair of elements of `self` and `other`, in place.
    fn zip_apply(mut self, other: &Matrix, operation: &str, f: impl Fn(f64, f64) -> f64) -> Matrix {
        assert_eq!(
            (self.nrows(), self.ncols()),
            (other.nrows(), other.ncols()),
            "cannot {operation} matrices of different shapes"
        );
        for (x, &y) in self.as_mut_slice().iter_mut().zip(other.as_slice()) {
            *x = f(*x, y);
        }
        self
    }
}

impl Add<&Matrix> for Matrix {
    type Output = Matrix;

    /// Returns the elementwise sum, reusing the buffer of `self`.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    fn add(self, rhs: &Matrix) -> Matrix {
        self.zip_apply(rhs, "add", |x, y| x + y)
    }
}

impl Add for Matrix {
    type Output = Matrix;

    fn add(self, rhs: Matrix) -> Matrix {
        self + &rhs
    }
}

impl Sub<&Matrix> for Matrix {
    type Output = Matrix;

    /// Returns the elementwise difference, reusing the buffer of `self`.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    fn sub(self, rhs: &Matrix) -> Matrix {
        self.zip_apply(rhs, "subtract", |x, y| x - y)
    }
}

impl Sub for Matrix {
    type Output = Matrix;

    fn sub(self, rhs: Matrix) -> Matrix {
        self - &rhs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns `a · b` by the definition, independent of the backend.
    fn naive_product(a: MatrixRef<'_>, b: MatrixRef<'_>) -> Matrix {
        Matrix::from_fn(a.nrows(), b.ncols(), |i, j| {
            (0..a.ncols()).map(|k| a[(i, k)] * b[(k, j)]).sum()
        })
    }

    #[test]
    fn test_product_of_all_view_layouts() {
        // Small integers keep every product exact, so equality is exact.
        let a = Matrix::from_fn(3, 4, |i, j| (i as f64) - 2.0 * (j as f64) + 1.0);
        let b_data: Vec<f64> = (0..8).map(|k| (k % 3) as f64 - 1.0).collect();
        let b_row_major = MatrixRef::from_row_major_slice(&b_data, 4, 2);
        let b_owned = b_row_major.to_owned();

        let expected = naive_product(a.as_ref(), b_row_major);
        assert_eq!(&a * &b_owned, expected, "column-major · column-major");
        assert_eq!(&a * b_row_major, expected, "column-major · row-major");
        assert_eq!(
            a.transpose() * a.as_ref(),
            naive_product(a.transpose(), a.as_ref()),
            "transposed"
        );
        assert_eq!(
            b_row_major.transpose() * a.transpose(),
            expected.transpose().to_owned(),
            "(AB)ᵀ = BᵀAᵀ"
        );
        assert_eq!(a.clone() * &b_owned, expected, "owned lhs");
        assert_eq!(&a * b_owned.clone(), expected, "owned rhs");
    }

    #[test]
    fn test_product_of_submatrix_view() {
        let mut big = Matrix::from_fn(5, 5, |i, j| (i * j) as f64 + 1.0);
        let left = Matrix::from_fn(2, 3, |i, j| (i + 2 * j) as f64);
        let block = big.submatrix_mut(1, 2, 3, 2);
        let expected = naive_product(left.as_ref(), block.as_ref());
        assert_eq!(&left * block.as_ref(), expected);
    }

    #[test]
    fn test_empty_products() {
        let a = Matrix::zeros(3, 0);
        let b = Matrix::zeros(0, 2);
        assert_eq!(&a * &b, Matrix::zeros(3, 2));
        assert_eq!(&b * &Matrix::zeros(2, 0), Matrix::zeros(0, 0));
    }

    #[test]
    #[should_panic(expected = "cannot multiply a 2 × 3 matrix by a 2 × 3 matrix")]
    fn test_product_shape_mismatch_panics() {
        let _ = &Matrix::zeros(2, 3) * &Matrix::zeros(2, 3);
    }

    #[test]
    fn test_add_sub() {
        let a = Matrix::from_fn(2, 3, |i, j| (i + j) as f64);
        let b = Matrix::from_fn(2, 3, |i, j| (i * j) as f64);
        assert_eq!(a.clone() + &b, Matrix::from_fn(2, 3, |i, j| (i + j + i * j) as f64));
        assert_eq!(
            a.clone() - b.clone(),
            Matrix::from_fn(2, 3, |i, j| (i + j) as f64 - (i * j) as f64)
        );
        assert_eq!(a.clone() - a, Matrix::zeros(2, 3));
    }

    #[test]
    #[should_panic(expected = "cannot add matrices of different shapes")]
    fn test_add_shape_mismatch_panics() {
        let _ = Matrix::zeros(2, 3) + Matrix::zeros(3, 2);
    }
}
