//! The owned matrix type.

use std::ops::{
    Index,
    IndexMut,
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
