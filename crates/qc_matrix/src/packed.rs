//! Many matrices, some of them packed by their lower triangles, in one block for matrix products.

/// Unpacks symmetric `n × n` matrices, which are given by their lower triangles, into one `block`
/// for matrix products.
///
/// Each item of `packed` is a matrix `A_b` with the element of row `i` and column `j ≤ i` at
/// `i(i + 1)/2 + j`. Element `(i, j)` of `A_b` is written to `block` at `i + n (b + B j)`, where
/// `B` is the number of matrices. This order lets two matrix products transform both indices of all
/// matrices at once:
///
/// - Read as an `n × B n` matrix, `block` has the row `i` and the columns `(b, j)`, so `Cᵀ · block`
///   transforms the index `i` to `p`.
/// - Its result, read with the rows `(p, b)` and the `n` columns `j`, can be multiplied by a matrix
///   from the right to transform `j`.
///
/// # Panics
///
/// Panics if a matrix doesn't have `n(n + 1)/2` elements or `block` doesn't have `n² B`.
///
/// # Examples
///
/// ```
/// use qc_matrix::unpack_symmetric;
///
/// // [1 2]      [4 5]
/// // [2 3]  and [5 6]
/// let packed = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
/// let mut block = [0.0; 8];
/// unpack_symmetric(packed.iter().map(|matrix| matrix.as_slice()), 2, &mut block);
/// // The first columns of both, then the second ones.
/// assert_eq!(block, [1.0, 2.0, 4.0, 5.0, 2.0, 3.0, 5.0, 6.0]);
/// ```
pub fn unpack_symmetric<'a>(packed: impl ExactSizeIterator<Item = &'a [f64]>, n: usize, block: &mut [f64]) {
    let stride = n * packed.len();
    assert_eq!(
        block.len(),
        stride * n,
        "the block does not match {} matrices of {n} rows",
        packed.len()
    );
    for (position, matrix) in packed.enumerate() {
        assert_eq!(
            matrix.len(),
            n * (n + 1) / 2,
            "not the lower triangle of a matrix of {n} rows"
        );
        let block = &mut block[n * position..];
        let mut remaining = matrix;
        for i in 0..n {
            let (row, rest) = remaining.split_at(i + 1);
            remaining = rest;
            block[i * stride..][..=i].copy_from_slice(row);
            for (j, &value) in row.iter().enumerate() {
                block[j * stride + i] = value;
            }
        }
    }
}

/// Copies matrices with `nrows` rows into one `block` for matrix products, in the order of
/// [`unpack_symmetric`].
///
/// Each item of `matrices` is a matrix `A_b` with its elements column by column. Element `(i, j)`
/// of `A_b` is written to `block` at `i + nrows (b + B j)`, where `B` is the number of matrices.
///
/// # Panics
///
/// Panics if the matrices have different sizes, no whole number of columns, or together another
/// number of elements than `block`.
///
/// # Examples
///
/// ```
/// use qc_matrix::interleave_columns;
///
/// // [1 3 5]      [7  9 11]
/// // [2 4 6]  and [8 10 12]
/// let matrices = [
///     [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
///     [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
/// ];
/// let mut block = [0.0; 12];
/// interleave_columns(
///     matrices.iter().map(|matrix| matrix.as_slice()),
///     2,
///     &mut block,
/// );
/// // The first columns of both, then the second and the third ones.
/// assert_eq!(
///     block,
///     [
///         1.0, 2.0, 7.0, 8.0, 3.0, 4.0, 9.0, 10.0, 5.0, 6.0, 11.0, 12.0
///     ]
/// );
/// ```
pub fn interleave_columns<'a>(matrices: impl ExactSizeIterator<Item = &'a [f64]>, nrows: usize, block: &mut [f64]) {
    let (n_matrices, n_elements) = (matrices.len(), block.len());
    if n_elements == 0 {
        assert!(matrices.into_iter().all(<[f64]>::is_empty), "the block has no elements");
        return;
    }
    let stride = nrows * n_matrices;
    assert!(
        stride > 0 && n_elements.is_multiple_of(stride),
        "a block of {n_elements} elements does not match {n_matrices} matrices of {nrows} rows"
    );
    for (position, matrix) in matrices.enumerate() {
        assert_eq!(
            matrix.len() * n_matrices,
            n_elements,
            "a matrix does not have its share of the block"
        );
        let columns = block[nrows * position..].chunks_mut(stride);
        for (column, elements) in columns.zip(matrix.chunks_exact(nrows)) {
            column[..nrows].copy_from_slice(elements);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unpack_symmetric() {
        // Every element of three matrices without structure, exact.
        let n = 5;
        let packed: Vec<Vec<f64>> = (0..3).map(|b| (0..15).map(|ij| (100 * b + ij) as f64).collect()).collect();
        let mut block = vec![f64::NAN; 3 * n * n];
        unpack_symmetric(packed.iter().map(Vec::as_slice), n, &mut block);
        for (b, packed) in packed.iter().enumerate() {
            for i in 0..n {
                for j in 0..n {
                    let (high, low) = (i.max(j), i.min(j));
                    let expected = packed[high * (high + 1) / 2 + low];
                    assert_eq!(block[i + n * (b + 3 * j)], expected, "matrix {b}, ({i}, {j})");
                }
            }
        }
    }

    #[test]
    fn test_interleave_columns() {
        // Every element of three 2 × 4 matrices, exact.
        let matrices: Vec<Vec<f64>> = (0..3).map(|b| (0..8).map(|ij| (100 * b + ij) as f64).collect()).collect();
        let mut block = vec![f64::NAN; 24];
        interleave_columns(matrices.iter().map(Vec::as_slice), 2, &mut block);
        for (b, matrix) in matrices.iter().enumerate() {
            for (i, j) in (0..4).flat_map(|j| [(0, j), (1, j)]) {
                assert_eq!(block[i + 2 * (b + 3 * j)], matrix[i + 2 * j], "matrix {b}, ({i}, {j})");
            }
        }
        // Without rows, columns or matrices.
        interleave_columns([[].as_slice(); 2].into_iter(), 0, &mut []);
        interleave_columns([[].as_slice(); 2].into_iter(), 3, &mut []);
        interleave_columns(std::iter::empty(), 3, &mut []);
    }

    #[test]
    #[should_panic(expected = "does not match 2 matrices of 2 rows")]
    fn test_interleave_to_wrong_block_panics() {
        interleave_columns([[0.0; 2].as_slice(); 2].into_iter(), 2, &mut [0.0; 6]);
    }

    #[test]
    #[should_panic(expected = "a matrix does not have its share")]
    fn test_interleave_wrong_lengths_panics() {
        interleave_columns([[0.0; 2].as_slice(); 2].into_iter(), 2, &mut [0.0; 8]);
    }

    #[test]
    fn test_nothing_to_unpack() {
        unpack_symmetric(std::iter::empty(), 3, &mut []);
        unpack_symmetric([[].as_slice()].into_iter(), 0, &mut []);
    }

    #[test]
    #[should_panic(expected = "not the lower triangle of a matrix of 2 rows")]
    fn test_wrong_length_panics() {
        unpack_symmetric([[0.0; 4].as_slice()].into_iter(), 2, &mut [0.0; 4]);
    }

    #[test]
    #[should_panic(expected = "the block does not match 1 matrices of 2 rows")]
    fn test_wrong_block_panics() {
        unpack_symmetric([[0.0; 3].as_slice()].into_iter(), 2, &mut [0.0; 5]);
    }
}
