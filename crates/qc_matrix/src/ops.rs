//! Arithmetic operators: matrix products through the backend and elementwise sums.

use std::ops::{
    Add,
    Mul,
    Sub,
};

use faer::reborrow::ReborrowMut;

use crate::{
    Matrix,
    MatrixMut,
    MatrixRef,
};

/// Returns the product `a · b` as a new matrix.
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
    multiply_into(result.as_mut().into_faer(), faer::Accum::Replace, 1.0, a, b);
    result
}

/// Computes `factor · a · b` by faer's matrix multiplication on one thread, and writes it to
/// `target` or adds it, as `accum` says. The shapes must match.
pub(crate) fn multiply_into(
    target: faer::MatMut<'_, f64>,
    accum: faer::Accum,
    factor: f64,
    a: MatrixRef<'_>,
    b: MatrixRef<'_>,
) {
    faer::linalg::matmul::matmul(target, accum, a.to_faer(), b.to_faer(), factor, faer::Par::Seq);
}

/// Adds `factor · aᵀ · a` to the symmetric matrix `target` by faer's matrix multiplication on one
/// thread. The elements on and below the diagonal are computed and copied to those above it. The
/// shapes must match.
pub(crate) fn add_gram_into(mut target: faer::MatMut<'_, f64>, factor: f64, a: MatrixRef<'_>) {
    use faer::linalg::matmul::triangular::{
        BlockStructure,
        matmul,
    };

    matmul(
        target.rb_mut(),
        BlockStructure::TriangularLower,
        faer::Accum::Add,
        a.transpose().to_faer(),
        BlockStructure::Rectangular,
        a.to_faer(),
        BlockStructure::Rectangular,
        factor,
        faer::Par::Seq,
    );
    let n = a.ncols();
    for j in 0..n {
        for i in j + 1..n {
            target[(j, i)] = target[(i, j)];
        }
    }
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
    /// Adds `factor · a · b` to this matrix, without allocating the product.
    ///
    /// # Panics
    ///
    /// Panics if the inner dimensions differ or the product has another shape than this matrix.
    pub fn add_product(&mut self, factor: f64, a: MatrixRef<'_>, b: MatrixRef<'_>) {
        self.as_mut().add_product(factor, a, b);
    }

    /// Adds `factor · aᵀ · a` to this symmetric matrix, in about half the operations of
    /// [`add_product`](Self::add_product).
    ///
    /// Only the elements on and below the diagonal are computed and then copied to those above it,
    /// so the result is exactly symmetric. Elements above the diagonal are not read.
    ///
    /// # Panics
    ///
    /// Panics if this matrix is not `a.ncols() × a.ncols()`.
    pub fn add_gram(&mut self, factor: f64, a: MatrixRef<'_>) {
        self.as_mut().add_gram(factor, a);
    }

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

impl MatrixMut<'_> {
    /// Adds `factor · a · b` to the viewed elements, see [`Matrix::add_product`].
    ///
    /// # Panics
    ///
    /// Panics if the inner dimensions differ or the product has another shape than this view.
    pub fn add_product(self, factor: f64, a: MatrixRef<'_>, b: MatrixRef<'_>) {
        self.assert_shape_of_product("add", a, b);
        multiply_into(self.into_faer(), faer::Accum::Add, factor, a, b);
    }

    /// Overwrites the viewed elements with `a · b`, without allocating the product.
    ///
    /// # Panics
    ///
    /// Panics if the inner dimensions differ or the product has another shape than this view.
    pub fn copy_from_product(self, a: MatrixRef<'_>, b: MatrixRef<'_>) {
        self.copy_from_scaled_product(1.0, a, b);
    }

    /// Overwrites the viewed elements with `factor · a · b`, without allocating the product.
    ///
    /// # Panics
    ///
    /// Panics if the inner dimensions differ or the product has another shape than this view.
    pub fn copy_from_scaled_product(self, factor: f64, a: MatrixRef<'_>, b: MatrixRef<'_>) {
        self.assert_shape_of_product("copy", a, b);
        multiply_into(self.into_faer(), faer::Accum::Replace, factor, a, b);
    }

    pub(crate) fn assert_shape_of_product(&self, operation: &str, a: MatrixRef<'_>, b: MatrixRef<'_>) {
        assert_eq!(
            (a.nrows(), a.ncols(), b.ncols()),
            (self.nrows(), b.nrows(), self.ncols()),
            "cannot {operation} the product of a {} × {} and a {} × {} matrix to a {} × {} matrix",
            a.nrows(),
            a.ncols(),
            b.nrows(),
            b.ncols(),
            self.nrows(),
            self.ncols()
        );
    }

    /// Adds `factor · aᵀ · a` to the viewed symmetric matrix, see [`Matrix::add_gram`].
    ///
    /// # Panics
    ///
    /// Panics if this view is not `a.ncols() × a.ncols()`.
    pub fn add_gram(self, factor: f64, a: MatrixRef<'_>) {
        self.assert_shape_of_gram(a);
        add_gram_into(self.into_faer(), factor, a);
    }

    pub(crate) fn assert_shape_of_gram(&self, a: MatrixRef<'_>) {
        let n = a.ncols();
        assert_eq!(
            (self.nrows(), self.ncols()),
            (n, n),
            "cannot add the {n} × {n} products of columns to a {} × {} matrix",
            self.nrows(),
            self.ncols()
        );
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
    fn test_add_gram() {
        // Small integers, so equality is exact. The sizes cover the recursion of the backend; the
        // rows of `a` are stored contiguously or not.
        for (nrows, n) in [(3, 1), (1, 5), (4, 7), (20, 33), (0, 3)] {
            let a = Matrix::from_fn(nrows, n, |i, j| ((3 * i + 5 * j) % 7) as f64 - 3.0);
            let start = Matrix::from_fn(n, n, |i, j| (i + j) as f64);
            let mut expected = start.clone();
            expected.add_scaled(-2.0, &naive_product(a.transpose(), a.as_ref()));
            let transposed = a.transpose().to_owned();
            for view in [a.as_ref(), transposed.transpose()] {
                let mut computed = start.clone();
                computed.add_gram(-2.0, view);
                assert_eq!(computed, expected, "{nrows} × {n}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "cannot add the 3 × 3 products of columns to a 2 × 2 matrix")]
    fn test_add_gram_wrong_shape_panics() {
        Matrix::zeros(2, 2).add_gram(1.0, Matrix::zeros(2, 3).as_ref());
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
    fn test_add_product() {
        let a = Matrix::from_fn(3, 4, |i, j| (i as f64) - 2.0 * (j as f64) + 1.0);
        let b = Matrix::from_fn(2, 4, |i, j| (i * j) as f64 - 1.0);
        let start = Matrix::from_fn(3, 2, |i, j| (5 * i + j) as f64);
        let mut sum = start.clone();
        sum.add_product(-2.0, a.as_ref(), b.transpose());
        let product = naive_product(a.as_ref(), b.transpose());
        assert_eq!(sum, start.clone() - &product - &product);
        // A sum over no terms adds nothing.
        sum.clone_from(&start);
        sum.add_product(1.0, Matrix::zeros(3, 0).as_ref(), Matrix::zeros(0, 2).as_ref());
        assert_eq!(sum, start);
    }

    #[test]
    fn test_copy_from_product() {
        let a = Matrix::from_fn(2, 3, |i, j| (i + 2 * j) as f64);
        let b = Matrix::from_fn(3, 4, |i, j| (3 * i) as f64 - j as f64);
        // What was in the view before doesn't matter.
        let mut product = Matrix::from_fn(2, 4, |_, _| f64::NAN);
        product.as_mut().copy_from_product(a.as_ref(), b.as_ref());
        assert_eq!(product, &a * &b);
        product.as_mut_slice().fill(f64::NAN);
        product.as_mut().copy_from_scaled_product(-2.0, a.as_ref(), b.as_ref());
        let expected = &a * &b;
        assert_eq!(product, Matrix::from_fn(2, 4, |i, j| -2.0 * expected[(i, j)]));
        // An empty sum is zero.
        product
            .as_mut()
            .copy_from_product(Matrix::zeros(2, 0).as_ref(), Matrix::zeros(0, 4).as_ref());
        assert_eq!(product, Matrix::zeros(2, 4));
    }

    #[test]
    #[should_panic(expected = "cannot copy the product")]
    fn test_copy_from_product_shape_mismatch_panics() {
        let a = Matrix::zeros(2, 3);
        Matrix::zeros(3, 3)
            .as_mut()
            .copy_from_product(a.as_ref(), Matrix::zeros(3, 2).as_ref());
    }

    #[test]
    fn test_sums_into_a_block() {
        // Only the viewed block of a larger matrix changes.
        let a = Matrix::from_fn(4, 2, |i, j| (i as f64) - 2.0 * (j as f64));
        let start = Matrix::from_fn(5, 4, |i, j| (i + 2 * j) as f64);
        let mut by_gram = start.clone();
        // The block itself has to be symmetric.
        by_gram.submatrix_mut(1, 2, 2, 2).copy_from(Matrix::zeros(2, 2).as_ref());
        let mut by_product = by_gram.clone();
        let mut expected = by_gram.clone();
        let gram = naive_product(a.transpose(), a.as_ref());
        expected.submatrix_mut(1, 2, 2, 2).copy_from(gram.as_ref());
        by_gram.submatrix_mut(1, 2, 2, 2).add_gram(1.0, a.as_ref());
        by_product
            .submatrix_mut(1, 2, 2, 2)
            .add_product(1.0, a.transpose(), a.as_ref());
        assert_eq!(by_gram, expected);
        assert_eq!(by_product, expected);
    }

    #[test]
    #[should_panic(expected = "cannot add the product of a 2 × 3 and a 3 × 2 matrix to a 2 × 3 matrix")]
    fn test_add_product_shape_mismatch_panics() {
        Matrix::zeros(2, 3).add_product(1.0, Matrix::zeros(2, 3).as_ref(), Matrix::zeros(3, 2).as_ref());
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
