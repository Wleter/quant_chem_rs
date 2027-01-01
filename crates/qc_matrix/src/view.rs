//! Borrowed views of matrices and of slices.

use std::ops::{
    Index,
    IndexMut,
    Range,
};

use crate::Matrix;

/// A borrowed, read-only view of an `f64` matrix.
///
/// Element `(i, j)` is at position `i · row_stride + j · col_stride` of the borrowed slice, and
/// one of the strides is 1: column-major for views of a [`Matrix`] (or a block of one),
/// row-major for [`MatrixRef::from_row_major_slice`] and transposed column-major views.
#[derive(Clone, Copy, Debug)]
pub struct MatrixRef<'a> {
    data: &'a [f64],
    nrows: usize,
    ncols: usize,
    row_stride: usize,
    col_stride: usize,
}

impl<'a> MatrixRef<'a> {
    /// Returns a view of `data` as an `nrows × ncols` matrix stored column-major.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != nrows · ncols`.
    pub fn from_column_major_slice(data: &'a [f64], nrows: usize, ncols: usize) -> Self {
        assert_eq!(data.len(), nrows * ncols, "slice does not match the shape {nrows} × {ncols}");
        Self {
            data,
            nrows,
            ncols,
            row_stride: 1,
            col_stride: nrows,
        }
    }

    /// Returns a view of `data` as an `nrows × ncols` matrix stored row-major, element `(i, j)`
    /// at `i · ncols + j`.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != nrows · ncols`.
    pub fn from_row_major_slice(data: &'a [f64], nrows: usize, ncols: usize) -> Self {
        MatrixRef::from_column_major_slice(data, ncols, nrows).transpose()
    }

    /// Returns the number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns the view of the transpose.
    pub fn transpose(self) -> Self {
        Self {
            data: self.data,
            nrows: self.ncols,
            ncols: self.nrows,
            row_stride: self.col_stride,
            col_stride: self.row_stride,
        }
    }

    /// Returns the view of the given columns.
    ///
    /// # Panics
    ///
    /// Panics if the matrix doesn't have all of these columns.
    pub fn columns(self, columns: Range<usize>) -> Self {
        assert!(
            columns.start <= columns.end && columns.end <= self.ncols,
            "columns {columns:?} of a matrix with {}",
            self.ncols
        );
        let data = if columns.is_empty() || self.nrows == 0 {
            &[]
        } else {
            let start = columns.start * self.col_stride;
            let last = start + (self.nrows - 1) * self.row_stride + (columns.len() - 1) * self.col_stride;
            &self.data[start..=last]
        };
        Self {
            data,
            ncols: columns.len(),
            ..self
        }
    }

    /// Returns a copy of the viewed elements as an owned column-major [`Matrix`].
    pub fn to_owned(&self) -> Matrix {
        Matrix::from_fn(self.nrows, self.ncols, |i, j| self[(i, j)])
    }

    /// Returns the same view as a faer view, for the backend operations of this crate.
    pub(crate) fn to_faer(self) -> faer::MatRef<'a, f64> {
        if self.row_stride == 1 {
            faer::MatRef::from_column_major_slice_with_stride(self.data, self.nrows, self.ncols, self.col_stride)
        } else {
            debug_assert_eq!(self.col_stride, 1, "one stride of a view is 1");
            faer::MatRef::from_row_major_slice_with_stride(self.data, self.nrows, self.ncols, self.row_stride)
        }
    }
}

impl Index<(usize, usize)> for MatrixRef<'_> {
    type Output = f64;

    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        assert_in_range(i, j, self.nrows, self.ncols);
        &self.data[i * self.row_stride + j * self.col_stride]
    }
}

/// A borrowed, mutable view of an `f64` matrix stored column-major, possibly a block of a
/// larger [`Matrix`].
///
/// Element `(i, j)` is at position `i + j · col_stride` of the borrowed slice.
#[derive(Debug)]
pub struct MatrixMut<'a> {
    data: &'a mut [f64],
    nrows: usize,
    ncols: usize,
    col_stride: usize,
}

impl<'a> MatrixMut<'a> {
    /// Returns a mutable view of `data` as an `nrows × ncols` matrix stored column-major.
    ///
    /// # Panics
    ///
    /// Panics if `data.len() != nrows · ncols`.
    pub fn from_column_major_slice(data: &'a mut [f64], nrows: usize, ncols: usize) -> Self {
        assert_eq!(data.len(), nrows * ncols, "slice does not match the shape {nrows} × {ncols}");
        Self {
            data,
            nrows,
            ncols,
            col_stride: nrows,
        }
    }

    /// Returns the number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Returns the number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Returns a read-only view of the same elements.
    pub fn as_ref(&self) -> MatrixRef<'_> {
        MatrixRef {
            data: &*self.data,
            nrows: self.nrows,
            ncols: self.ncols,
            row_stride: 1,
            col_stride: self.col_stride,
        }
    }

    /// Returns a view of the same elements that borrows this one, so that this one can be used
    /// again after it.
    pub fn reborrow(&mut self) -> MatrixMut<'_> {
        MatrixMut {
            data: &mut *self.data,
            nrows: self.nrows,
            ncols: self.ncols,
            col_stride: self.col_stride,
        }
    }

    /// Returns the view of the `nrows × ncols` block whose top-left element is `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if the block does not lie within this view.
    pub fn into_submatrix(self, row: usize, col: usize, nrows: usize, ncols: usize) -> Self {
        assert!(
            row + nrows <= self.nrows && col + ncols <= self.ncols,
            "block of {nrows} × {ncols} at ({row}, {col}) does not fit in a {} × {} matrix",
            self.nrows,
            self.ncols
        );
        let data = if nrows == 0 || ncols == 0 {
            &mut []
        } else {
            let start = row + col * self.col_stride;
            let end = start + (ncols - 1) * self.col_stride + nrows;
            &mut self.data[start..end]
        };
        Self {
            data,
            nrows,
            ncols,
            col_stride: self.col_stride,
        }
    }

    /// Overwrites the viewed elements with those of `source`.
    ///
    /// # Panics
    ///
    /// Panics if the shapes differ.
    pub fn copy_from(&mut self, source: MatrixRef<'_>) {
        assert_eq!(
            (self.nrows, self.ncols),
            (source.nrows(), source.ncols()),
            "copy between matrices of different shapes"
        );
        for j in 0..self.ncols {
            for i in 0..self.nrows {
                self[(i, j)] = source[(i, j)];
            }
        }
    }

    /// Returns the same view as a faer view, for the backend operations of this crate.
    pub(crate) fn into_faer(self) -> faer::MatMut<'a, f64> {
        faer::MatMut::from_column_major_slice_with_stride_mut(self.data, self.nrows, self.ncols, self.col_stride)
    }
}

impl Index<(usize, usize)> for MatrixMut<'_> {
    type Output = f64;

    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        assert_in_range(i, j, self.nrows, self.ncols);
        &self.data[i + j * self.col_stride]
    }
}

impl IndexMut<(usize, usize)> for MatrixMut<'_> {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        assert_in_range(i, j, self.nrows, self.ncols);
        &mut self.data[i + j * self.col_stride]
    }
}

fn assert_in_range(i: usize, j: usize, nrows: usize, ncols: usize) {
    assert!(
        i < nrows && j < ncols,
        "index ({i}, {j}) out of range for a {nrows} × {ncols} matrix"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_row_major_slice_and_transpose() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let view = MatrixRef::from_row_major_slice(&data, 2, 3);
        assert_eq!((view.nrows(), view.ncols()), (2, 3));
        assert_eq!(view.to_owned(), Matrix::from_fn(2, 3, |i, j| (3 * i + j + 1) as f64));
        let transposed = view.transpose();
        assert_eq!(transposed.to_owned(), Matrix::from_fn(3, 2, |i, j| (3 * j + i + 1) as f64));
        assert_eq!(
            MatrixRef::from_column_major_slice(&data, 3, 2).to_owned(),
            transposed.to_owned()
        );
    }

    #[test]
    fn test_columns() {
        let m = Matrix::from_fn(3, 5, |i, j| (10 * i + j) as f64);
        let transposed = m.transpose().to_owned();
        for view in [m.as_ref(), transposed.transpose()] {
            for columns in [0..5, 1..3, 4..5, 2..2, 5..5] {
                let (start, len) = (columns.start, columns.len());
                let expected = Matrix::from_fn(3, len, |i, j| (10 * i + start + j) as f64);
                let part = view.columns(columns);
                assert_eq!(part.to_owned(), expected);
                // Also for the backend.
                assert_eq!(part * Matrix::identity(len), expected);
            }
        }
    }

    #[test]
    #[should_panic(expected = "columns 2..4 of a matrix with 3")]
    fn test_columns_out_of_range_panics() {
        let _ = Matrix::zeros(2, 3).as_ref().columns(2..4);
    }

    #[test]
    fn test_nested_submatrix_and_as_ref() {
        let mut m = Matrix::from_fn(5, 4, |i, j| (10 * i + j) as f64);
        let mut block = m.submatrix_mut(1, 1, 3, 3).into_submatrix(1, 1, 2, 1);
        assert_eq!(
            block.as_ref().to_owned(),
            Matrix::from_fn(2, 1, |i, _| (10 * (i + 2) + 2) as f64)
        );
        block[(1, 0)] = -1.0;
        assert_eq!(m[(3, 2)], -1.0);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn test_submatrix_out_of_range_panics() {
        Matrix::zeros(3, 3).submatrix_mut(2, 0, 2, 1);
    }

    #[test]
    #[should_panic(expected = "different shapes")]
    fn test_copy_from_shape_mismatch_panics() {
        Matrix::zeros(2, 2).as_mut().copy_from(Matrix::zeros(2, 3).as_ref());
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn test_view_index_out_of_range_panics() {
        let data = [0.0; 6];
        // (0, 3) of a 3 × 2 row-major view would be element 3 of the slice without the check.
        let _ = MatrixRef::from_row_major_slice(&data, 3, 2)[(0, 3)];
    }
}
