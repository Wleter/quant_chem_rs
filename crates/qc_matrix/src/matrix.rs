//! The owned matrix type.

use std::ops::{
    Index,
    IndexMut,
    Range,
};

use crate::view::{
    MatrixMut,
    MatrixRef,
};

/// A dense `f64` matrix that owns its elements, stored column-major in one contiguous buffer.
///
/// Element `(i, j)` is at position `i + j · nrows` of [`Matrix::as_slice`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Matrix {
    nrows: usize,
    ncols: usize,
    /// Column-major elements, `nrows · ncols` of them.
    data: Vec<f64>,
}

impl Matrix {
    /// Returns an `nrows × ncols` matrix of zeros.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows * ncols],
        }
    }

    /// Returns the `n × n` identity matrix.
    pub fn identity(n: usize) -> Self {
        Self::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.0 })
    }

    /// Returns the `nrows × ncols` matrix with elements `f(i, j)`.
    ///
    /// `f` is called once per element, in storage order (column by column).
    pub fn from_fn(nrows: usize, ncols: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let data = (0..ncols)
            .flat_map(|j| (0..nrows).map(move |i| (i, j)))
            .map(|(i, j)| f(i, j))
            .collect();
        Self { nrows, ncols, data }
    }

    /// Returns the `nrows × ncols` matrix with the column-major elements `data`.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != nrows · ncols`.
    pub fn from_column_major(nrows: usize, ncols: usize, data: Vec<f64>) -> Self {
        assert_eq!(
            data.len(),
            nrows * ncols,
            "column-major data does not match the shape {nrows} × {ncols}"
        );
        Self { nrows, ncols, data }
    }

    /// Returns the number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the elements in column-major order.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns the elements in column-major order, mutably.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns a view of the whole matrix.
    pub fn as_ref(&self) -> MatrixRef<'_> {
        MatrixRef::from_column_major_slice(&self.data, self.nrows, self.ncols)
    }

    /// Returns a mutable view of the whole matrix.
    pub fn as_mut(&mut self) -> MatrixMut<'_> {
        MatrixMut::from_column_major_slice(&mut self.data, self.nrows, self.ncols)
    }

    /// Returns a view of the transpose, without copying.
    pub fn transpose(&self) -> MatrixRef<'_> {
        self.as_ref().transpose()
    }

    /// Returns a view of the columns in `range`.
    ///
    /// # Panics
    ///
    /// Panics if the range is decreasing or ends beyond the last column.
    pub fn columns(&self, range: Range<usize>) -> MatrixRef<'_> {
        assert!(
            range.start <= range.end && range.end <= self.ncols,
            "columns {range:?} out of range for a {} × {} matrix",
            self.nrows,
            self.ncols
        );
        let data = &self.data[range.start * self.nrows..range.end * self.nrows];
        MatrixRef::from_column_major_slice(data, self.nrows, range.len())
    }

    /// Returns the sum of the products of corresponding elements, `Σ_ij A_ij B_ij = tr(Aᵀ B)`.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    pub fn elementwise_dot(&self, other: &Matrix) -> f64 {
        assert_eq!(
            (self.nrows, self.ncols),
            (other.nrows, other.ncols),
            "elementwise product of matrices of different shapes"
        );
        self.data.iter().zip(&other.data).map(|(x, y)| x * y).sum()
    }

    /// Adds `factor · other` to this matrix.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    pub fn add_scaled(&mut self, factor: f64, other: &Matrix) {
        assert_eq!(
            (self.nrows, self.ncols),
            (other.nrows, other.ncols),
            "sum of matrices of different shapes"
        );
        for (x, y) in self.data.iter_mut().zip(&other.data) {
            *x += factor * y;
        }
    }

    /// Returns the largest absolute value of an element, 0 for an empty matrix and NaN if any
    /// element is NaN.
    pub fn max_abs(&self) -> f64 {
        // `f64::max` would skip NaN.
        self.data
            .iter()
            .fold(0.0, |max, x| if x.abs() > max || x.is_nan() { x.abs() } else { max })
    }

    /// Returns a mutable view of the `nrows × ncols` block whose top-left element is
    /// `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if the block does not lie within the matrix.
    pub fn submatrix_mut(&mut self, row: usize, col: usize, nrows: usize, ncols: usize) -> MatrixMut<'_> {
        self.as_mut().into_submatrix(row, col, nrows, ncols)
    }

    fn index_of(&self, (i, j): (usize, usize)) -> usize {
        assert!(
            i < self.nrows && j < self.ncols,
            "index ({i}, {j}) out of range for a {} × {} matrix",
            self.nrows,
            self.ncols
        );
        i + j * self.nrows
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;

    fn index(&self, index: (usize, usize)) -> &f64 {
        &self.data[self.index_of(index)]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut f64 {
        let position = self.index_of(index);
        &mut self.data[position]
    }
}

impl<'a> From<&'a Matrix> for MatrixRef<'a> {
    fn from(matrix: &'a Matrix) -> Self {
        matrix.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_column_major_layout() {
        let m = Matrix::from_fn(2, 3, |i, j| (10 * i + j) as f64);
        assert_eq!(m.as_slice(), [0.0, 10.0, 1.0, 11.0, 2.0, 12.0]);
        assert_eq!((m.nrows(), m.ncols()), (2, 3));
        assert_eq!(m[(1, 2)], 12.0);
        assert_eq!(Matrix::from_column_major(2, 3, m.as_slice().to_vec()), m);
    }

    #[test]
    fn test_zeros_identity_and_index_mut() {
        let mut m = Matrix::zeros(3, 3);
        for i in 0..3 {
            m[(i, i)] = 1.0;
        }
        assert_eq!(m, Matrix::identity(3));
        assert_eq!(Matrix::zeros(0, 4).as_slice().len(), 0);
    }

    #[test]
    fn test_submatrix_mut() {
        let mut m = Matrix::zeros(4, 3);
        let block = Matrix::from_fn(2, 2, |i, j| (1 + i + 2 * j) as f64);
        m.submatrix_mut(1, 1, 2, 2).copy_from(block.as_ref());
        let expected = Matrix::from_fn(4, 3, |i, j| {
            if (1..3).contains(&i) && j >= 1 {
                block[(i - 1, j - 1)]
            } else {
                0.0
            }
        });
        assert_eq!(m, expected);
    }

    #[test]
    fn test_columns() {
        let m = Matrix::from_fn(2, 4, |i, j| (10 * i + j) as f64);
        assert_eq!(
            m.columns(1..3).to_owned(),
            Matrix::from_fn(2, 2, |i, j| (10 * i + j + 1) as f64)
        );
        assert_eq!(m.columns(0..4).to_owned(), m);
        assert_eq!(m.columns(4..4).to_owned(), Matrix::zeros(2, 0));
    }

    #[test]
    #[should_panic(expected = "columns 1..4 out of range for a 2 × 3 matrix")]
    fn test_columns_out_of_range_panics() {
        Matrix::zeros(2, 3).columns(1..4);
    }

    #[test]
    fn test_elementwise_dot() {
        let a = Matrix::from_column_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::from_column_major(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(a.elementwise_dot(&b), 70.0);
        let product = a.transpose() * &b;
        assert_eq!(product[(0, 0)] + product[(1, 1)], 70.0, "tr(Aᵀ B)");
    }

    #[test]
    #[should_panic(expected = "different shapes")]
    fn test_elementwise_dot_shape_mismatch_panics() {
        Matrix::zeros(2, 3).elementwise_dot(&Matrix::zeros(3, 2));
    }

    #[test]
    fn test_add_scaled() {
        let mut a = Matrix::from_column_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        a.add_scaled(-2.0, &Matrix::from_column_major(2, 2, vec![5.0, 6.0, 7.0, 8.0]));
        assert_eq!(a.as_slice(), [-9.0, -10.0, -11.0, -12.0]);
    }

    #[test]
    #[should_panic(expected = "sum of matrices of different shapes")]
    fn test_add_scaled_shape_mismatch_panics() {
        Matrix::zeros(2, 3).add_scaled(1.0, &Matrix::zeros(3, 2));
    }

    #[test]
    fn test_max_abs() {
        assert_eq!(Matrix::from_column_major(1, 3, vec![1.0, -3.0, 2.0]).max_abs(), 3.0);
        assert_eq!(Matrix::zeros(0, 2).max_abs(), 0.0);
        for data in [vec![f64::NAN, 1.0], vec![1.0, f64::NAN]] {
            assert!(Matrix::from_column_major(1, 2, data).max_abs().is_nan());
        }
    }

    #[test]
    #[should_panic(expected = "index (2, 0) out of range for a 2 × 3 matrix")]
    fn test_index_out_of_range_panics() {
        // Column-major position 2 + 0 · 2 exists in the buffer, so only the check catches it.
        let _ = Matrix::zeros(2, 3)[(2, 0)];
    }

    #[test]
    #[should_panic(expected = "does not match the shape")]
    fn test_from_column_major_length_mismatch_panics() {
        Matrix::from_column_major(2, 2, vec![0.0; 3]);
    }
}
