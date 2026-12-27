//! Symmetric matrices packed by their lower triangles.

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
