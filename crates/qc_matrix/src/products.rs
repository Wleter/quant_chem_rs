//! Matrix products that are divided among threads.

use std::cmp::Reverse;
use std::ops::Range;

use faer::reborrow::ReborrowMut;
use qc_parallel::Threads;

use crate::ops::{
    add_gram_into,
    multiply_into,
};
use crate::{
    MatrixMut,
    MatrixRef,
};

/// The smallest number of multiplications in a part of a product. They take 10 to 20 µs, about as
/// long as waking a thread.
const MIN_COST: usize = 1 << 18;

/// The rows of a part are a multiple of this number, and the columns one of [`COLUMN_STEP`], so
/// that the kernels of the backend, which compute this many elements at once, are used fully.
const ROW_STEP: usize = 24;

/// See [`ROW_STEP`].
const COLUMN_STEP: usize = 8;

/// A matrix product `a · b` and the matrix to which it is added by [`add_products`].
#[derive(Debug)]
pub struct Product<'a> {
    /// The matrix that is changed.
    pub target: MatrixMut<'a>,
    /// The left factor.
    pub a: MatrixRef<'a>,
    /// The right factor.
    pub b: MatrixRef<'a>,
}

impl Product<'_> {
    /// Returns the number of multiplications.
    fn cost(&self) -> usize {
        self.a.nrows() * self.a.ncols() * self.b.ncols()
    }
}

/// Adds `factor · a · b` to the target of each of the `products`, with the work of all of them
/// together divided among `threads`.
///
/// Large products are divided into blocks of rows or columns of their target, and small ones are
/// computed whole. All are computed by the calling thread if there is too little work for several.
///
/// The blocks depend on the number of threads, because each of them costs some additional work. The
/// results for different numbers of threads may therefore differ by rounding errors.
///
/// # Panics
///
/// Panics if the inner dimensions of a product differ or if it has another shape than its target.
///
/// # Examples
///
/// ```
/// use qc_matrix::{
///     Matrix,
///     Product,
///     add_products,
/// };
/// use qc_parallel::Threads;
///
/// let a = Matrix::from_fn(2, 2, |i, j| (i + 2 * j) as f64); // [0 2; 1 3]
/// let mut square = Matrix::zeros(2, 2);
/// let product = Product {
///     target: square.as_mut(),
///     a: a.as_ref(),
///     b: a.as_ref(),
/// };
/// add_products(0.5, [product], &Threads::serial());
/// assert_eq!(square.as_slice(), [1.0, 1.5, 3.0, 5.5]);
/// ```
pub fn add_products<'a>(factor: f64, products: impl IntoIterator<Item = Product<'a>>, threads: &Threads) {
    let add = |Product { target, a, b }: Product<'_>| target.add_product(factor, a, b);
    if threads.n_threads() == 1 {
        products.into_iter().for_each(add);
        return;
    }
    let products: Vec<Product<'_>> = products.into_iter().collect();
    let total: usize = products.iter().map(Product::cost).sum();
    let n_parts = (total / MIN_COST).min(threads.n_threads());
    if n_parts <= 1 {
        products.into_iter().for_each(add);
        return;
    }
    let mut parts = Vec::new();
    for product in products {
        // The share of the product in all parts, rounded to the nearest number.
        let n_own = (product.cost() * n_parts + total / 2) / total;
        divide(product, n_own.max(1), &mut parts);
    }
    // The largest first, so that the threads finish at about the same time.
    parts.sort_by_key(|part| Reverse(part.a.nrows() * part.a.ncols() * part.b.ncols()));
    threads.map(parts, |Part { target, a, b }| {
        multiply_into(target, faer::Accum::Add, factor, a, b);
    });
}

/// A block of a product, whose target may be some rows of a matrix.
struct Part<'a> {
    target: faer::MatMut<'a, f64>,
    a: MatrixRef<'a>,
    b: MatrixRef<'a>,
}

/// Adds at most `n` blocks of about equal size to `parts`, which are `product` together.
fn divide<'a>(product: Product<'a>, n: usize, parts: &mut Vec<Part<'a>>) {
    let Product { target, a, b } = product;
    target.assert_shape_of_product("add", a, b);
    let (n_rows, n_columns) = (target.nrows(), target.ncols());
    let mut rest = target.into_faer();
    // Every thread reorders the factor that isn't divided, so this is the smaller one.
    if n_rows > n_columns {
        let step = n_rows.div_ceil(n).next_multiple_of(ROW_STEP);
        for start in (0..n_rows).step_by(step) {
            let rows = start..n_rows.min(start + step);
            let (target, others) = rest.split_at_row_mut(rows.len());
            rest = others;
            let a = a.transpose().columns(rows).transpose();
            parts.push(Part { target, a, b });
        }
    } else {
        let step = n_columns.div_ceil(n).next_multiple_of(COLUMN_STEP);
        for start in (0..n_columns).step_by(step) {
            let columns = start..n_columns.min(start + step);
            let (target, others) = rest.split_at_col_mut(columns.len());
            rest = others;
            let b = b.columns(columns);
            parts.push(Part { target, a, b });
        }
    }
}

/// Adds `factor · aᵀ · a` to the symmetric matrix `target`, with the work divided among `threads`.
///
/// This does the same as [`MatrixMut::add_gram`], in the same number of operations. All is computed
/// by the calling thread if there is too little work for several. As for [`add_products`], the
/// results for different numbers of threads may differ by rounding errors.
///
/// # Panics
///
/// Panics if `target` is not `a.ncols() × a.ncols()`.
///
/// # Examples
///
/// ```
/// use qc_matrix::{
///     Matrix,
///     add_gram,
/// };
/// use qc_parallel::Threads;
///
/// let a = Matrix::from_fn(2, 2, |i, j| (i + 2 * j) as f64); // [0 2; 1 3]
/// let mut gram = Matrix::zeros(2, 2);
/// add_gram(gram.as_mut(), 1.0, a.as_ref(), &Threads::serial());
/// assert_eq!(gram.as_slice(), [1.0, 3.0, 3.0, 13.0]);
/// ```
pub fn add_gram(target: MatrixMut<'_>, factor: f64, a: MatrixRef<'_>, threads: &Threads) {
    target.assert_shape_of_gram(a);
    let n = a.ncols();
    let n_parts = (n * n * a.nrows() / 2 / MIN_COST).min(threads.n_threads());
    let target = target.into_faer();
    if n_parts <= 1 {
        add_gram_into(target, factor, a);
        return;
    }
    // With `n` tiles in a row there are about `n² / 2` of them, which cost the same but for those
    // on the diagonal.
    let tiles = symmetric_tiles(target, n.div_ceil(n_parts).next_multiple_of(ROW_STEP));
    threads.map(
        tiles,
        |SymmetricTile {
             rows,
             columns,
             lower,
             upper,
         }| {
            let (left, right) = (a.columns(rows), a.columns(columns));
            let Some(upper) = upper else {
                add_gram_into(lower, factor, right);
                return;
            };
            let mut lower = lower;
            multiply_into(lower.rb_mut(), faer::Accum::Add, factor, left.transpose(), right);
            upper.transpose_mut().copy_from(lower);
        },
    );
}

/// A block of a symmetric matrix below the diagonal and its mirror image, or a block on the
/// diagonal.
struct SymmetricTile<'a> {
    rows: Range<usize>,
    columns: Range<usize>,
    lower: faer::MatMut<'a, f64>,
    /// `None` on the diagonal.
    upper: Option<faer::MatMut<'a, f64>>,
}

/// Divides a symmetric matrix into tiles with `step` rows and columns, except for the last ones.
/// Those on the diagonal, which take half the operations, are the last ones in the result.
fn symmetric_tiles(matrix: faer::MatMut<'_, f64>, step: usize) -> Vec<SymmetricTile<'_>> {
    let n = matrix.nrows();
    let (mut tiles, mut diagonal) = (Vec::new(), Vec::new());
    let mut rest = matrix;
    for start in (0..n).step_by(step) {
        let columns = start..n.min(start + step);
        let (corner, mut above, mut below, others) = rest.split_at_mut(columns.len(), columns.len());
        rest = others;
        for start in (columns.end..n).step_by(step) {
            let rows = start..n.min(start + step);
            let (lower, upper);
            (lower, below) = below.split_at_row_mut(rows.len());
            (upper, above) = above.split_at_col_mut(rows.len());
            tiles.push(SymmetricTile {
                rows,
                columns: columns.clone(),
                lower,
                upper: Some(upper),
            });
        }
        diagonal.push(SymmetricTile {
            rows: columns.clone(),
            columns,
            lower: corner,
            upper: None,
        });
    }
    tiles.append(&mut diagonal);
    tiles
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::Matrix;

    fn threads(n: usize) -> Threads {
        Threads::new(NonZeroUsize::new(n).unwrap()).unwrap()
    }

    /// Small integers, for which all sums are exact.
    fn matrix(n_rows: usize, n_columns: usize, seed: usize) -> Matrix {
        Matrix::from_fn(n_rows, n_columns, |i, j| ((seed + 3 * i + 5 * j + i * j) % 11) as f64 - 5.0)
    }

    /// Compares products of the given shapes (rows, summed, columns), added together, with those
    /// added one by one.
    fn check(shapes: &[[usize; 3]]) {
        let factors: Vec<[Matrix; 2]> = shapes.iter().map(|&[m, k, n]| [matrix(m, k, 1), matrix(n, k, 2)]).collect();
        // The targets are blocks of larger matrices, whose other elements must not change.
        let starts: Vec<Matrix> = shapes.iter().map(|&[m, _, n]| matrix(m + 3, n + 2, 3)).collect();
        let mut expected = starts.clone();
        for ((target, [a, b]), &[m, _, n]) in expected.iter_mut().zip(&factors).zip(shapes) {
            target.submatrix_mut(1, 2, m, n).add_product(-2.0, a.as_ref(), b.transpose());
        }
        for n_threads in [1, 2, 3, 6] {
            let mut computed = starts.clone();
            let products = computed.iter_mut().zip(&factors).zip(shapes);
            let products = products.map(|((target, [a, b]), &[m, _, n])| Product {
                target: target.submatrix_mut(1, 2, m, n),
                a: a.as_ref(),
                b: b.transpose(),
            });
            add_products(-2.0, products, &threads(n_threads));
            assert!(computed == expected, "{shapes:?}, {n_threads} threads");
        }
    }

    #[test]
    fn test_one_product() {
        // Divided by rows, by columns, into fewer blocks than threads, and not at all.
        for shape in [[301, 90, 40], [40, 90, 301], [170, 170, 170], [5, 60_000, 7], [30, 20, 10]] {
            check(&[shape]);
        }
    }

    #[test]
    fn test_several_products() {
        // Large and small ones, empty ones, and many that are large only together.
        check(&[
            [10, 11, 12],
            [200, 100, 90],
            [0, 4, 3],
            [4, 0, 3],
            [4, 3, 0],
            [90, 100, 110],
            [1, 1, 1],
        ]);
        check(&[[50, 51, 52]; 20]);
        check(&[]);
    }

    #[test]
    fn test_blocks_are_as_many_as_asked_for() {
        let n_blocks = |[m, n]: [usize; 2], n_parts| {
            let (a, b, mut target) = (Matrix::zeros(m, 2), Matrix::zeros(2, n), Matrix::zeros(m, n));
            let product = Product {
                target: target.as_mut(),
                a: a.as_ref(),
                b: b.as_ref(),
            };
            let mut parts = Vec::new();
            divide(product, n_parts, &mut parts);
            parts.len()
        };
        assert_eq!(n_blocks([1000, 10], 6), 6);
        assert_eq!(n_blocks([10, 1000], 6), 6);
        assert_eq!(n_blocks([50, 10], 6), 3);
        assert_eq!(n_blocks([10, 10], 1), 1);
    }

    #[test]
    fn test_gram_vs_one_thread() {
        // Divided into tiles of different numbers, with and without a smaller last one, and not at
        // all.
        for [n_rows, n] in [[90, 301], [300, 96], [60_000, 7], [20, 30], [3, 0], [0, 200]] {
            let a = matrix(n_rows, n, 1);
            // The viewed block has to be symmetric.
            let start = Matrix::from_fn(n + 3, n + 2, |i, j| ((i + 4 + j) % 5) as f64);
            let mut expected = start.clone();
            expected.submatrix_mut(1, 0, n, n).add_gram(-2.0, a.as_ref());
            for n_threads in [1, 2, 3, 6] {
                let mut computed = start.clone();
                add_gram(computed.submatrix_mut(1, 0, n, n), -2.0, a.as_ref(), &threads(n_threads));
                assert!(computed == expected, "{n_rows} × {n}, {n_threads} threads");
            }
        }
    }

    #[test]
    #[should_panic(expected = "cannot add the 200 × 200 products of columns to a 200 × 100 matrix")]
    fn test_gram_shape_mismatch_panics() {
        let (a, mut target) = (Matrix::zeros(200, 200), Matrix::zeros(200, 100));
        add_gram(target.as_mut(), 1.0, a.as_ref(), &threads(2));
    }

    #[test]
    #[should_panic(expected = "cannot add the product of a 200 × 200 and a 100 × 200 matrix to a 200 × 200 matrix")]
    fn test_shape_mismatch_panics() {
        let (a, b, mut target) = (Matrix::zeros(200, 200), Matrix::zeros(100, 200), Matrix::zeros(200, 200));
        let product = Product {
            target: target.as_mut(),
            a: a.as_ref(),
            b: b.as_ref(),
        };
        add_products(1.0, [product], &threads(2));
    }
}
