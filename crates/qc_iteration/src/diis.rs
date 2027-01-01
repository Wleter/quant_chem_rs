//! Extrapolation of an iteration by Pulay's DIIS.

use std::collections::VecDeque;
use std::ops::Range;

use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_parallel::Threads;

/// Eigenvalues of the scaled normal equations below this are treated as zero. The scaled matrix
/// has a unit diagonal, so its rounding errors are near `1e-16`.
const DEPENDENCE_THRESHOLD: f64 = 1e-12;

/// The vectors are divided into parts of this many elements. The same part of eight vectors takes
/// 256 KiB, which fits in the L2 cache of most processors, and its products take longer than waking
/// a thread.
const PART: usize = 4096;

/// What [`Diis`] can extrapolate: a vector whose elements are stored in one or several blocks.
///
/// All vectors of one iteration must have the same number of blocks, of the same lengths and
/// weights.
pub trait DiisVector: Sized {
    /// The error of an extrapolation. It has at least the errors of the linear algebra, and those
    /// of [`try_clone`](Self::try_clone).
    type Error: From<EigenError>;

    /// Returns a copy, for which there may not be enough memory.
    fn try_clone(&self) -> Result<Self, Self::Error>;

    /// Returns the elements, and for each block the weight of its elements in scalar products.
    ///
    /// The weights are positive. Elements that stand for several equal ones of the vector, of which
    /// only one is stored, have their number as weight.
    fn blocks(&self) -> Vec<(f64, &[f64])>;

    /// Returns the elements for modification, in the same blocks.
    fn blocks_mut(&mut self) -> Vec<&mut [f64]>;
}

impl DiisVector for Matrix {
    type Error = EigenError;

    fn try_clone(&self) -> Result<Self, EigenError> {
        Ok(self.clone())
    }

    fn blocks(&self) -> Vec<(f64, &[f64])> {
        vec![(1.0, self.as_slice())]
    }

    fn blocks_mut(&mut self) -> Vec<&mut [f64]> {
        vec![self.as_mut_slice()]
    }
}

/// Direct inversion in the iterative subspace (DIIS, Pulay,
/// <https://doi.org/10.1002/jcc.540030413>): the last iterates `x_i` of an iteration and their
/// errors `e_i`, from which it extrapolates to a vanishing error.
///
/// An iterate is whatever the iteration improves step by step, e.g. the Fock matrix of an SCF
/// calculation. Its error is a quantity that vanishes at the solution and depends about linearly on
/// the iterate near it, e.g. the commutator of the Fock and density matrices. Iterates and errors
/// may have different shapes, but all iterates must have one shape and all errors another. Both are
/// of the type `V`, a [`Matrix`] or another [`DiisVector`].
///
/// # Memory
///
/// The iterates and the errors of the last iterations are kept, twice as many vectors as the length
/// of the history.
///
/// # Examples
///
/// ```
/// use qc_iteration::Diis;
/// use qc_matrix::Matrix;
///
/// // The error e(x) = 2x − 6 is linear and vanishes at x = 3, so two iterates find it.
/// let scalar = |value| Matrix::from_column_major(1, 1, vec![value]);
/// let mut diis = Diis::new(8);
/// let first = diis.extrapolate(scalar(0.0), scalar(-6.0))?;
/// assert_eq!(first, scalar(0.0));
/// let second = diis.extrapolate(scalar(1.0), scalar(-4.0))?;
/// assert!((second[(0, 0)] - 3.0).abs() < 1e-14);
/// # Ok::<(), qc_matrix::EigenError>(())
/// ```
#[derive(Debug)]
pub struct Diis<V> {
    /// The largest number of iterations kept, at least 1.
    history: usize,
    /// The iterations kept, oldest first.
    iterations: VecDeque<Iteration<V>>,
    threads: Threads,
}

#[derive(Debug)]
struct Iteration<V> {
    iterate: V,
    error: V,
}

impl<V: DiisVector> Diis<V> {
    /// Returns an empty history of at most `history` iterations, but at least one.
    ///
    /// With a history of one, [`extrapolate`](Self::extrapolate) returns each iterate unchanged.
    pub fn new(history: usize) -> Self {
        Self {
            history: history.max(1),
            iterations: VecDeque::new(),
            threads: Threads::serial(),
        }
    }

    /// Divides the work of each extrapolation among the `threads`, without which only the calling
    /// thread works. The results are the same for any number of them.
    pub fn with_threads(self, threads: &Threads) -> Self {
        Self {
            threads: threads.clone(),
            ..self
        }
    }

    /// Adds an iterate with its error, forgets the oldest one if there are too many, and returns
    /// the combination `Σ_i c_i x_i`, `Σ_i c_i = 1`, that minimises `‖Σ_i c_i e_i‖`.
    ///
    /// The errors are compared after scaling their differences to unit length, so errors spanning
    /// many orders of magnitude are combined accurately. Combinations of earlier iterations that
    /// are linearly dependent to rounding get no weight, so a stalled iteration falls back towards
    /// the last iterate instead of failing.
    ///
    /// # Errors
    ///
    /// Returns [`EigenError::NotFinite`], as [`DiisVector::Error`], if the errors have infinite or
    /// NaN elements, and the error of [`DiisVector::try_clone`] if the iterate can't be copied.
    ///
    /// # Panics
    ///
    /// Panics if the iterate or the error has another shape than the earlier ones still kept.
    pub fn extrapolate(&mut self, iterate: V, error: V) -> Result<V, V::Error> {
        if self.iterations.len() == self.history {
            self.iterations.pop_front();
        }
        let mut extrapolated = iterate.try_clone()?;
        // With `c_last = 1 − Σ_i c_i` over the earlier iterations, the constraint is gone: the
        // error is `e_last + Σ_i c_i (e_i − e_last)`, and the `c_i` are free.
        let earlier: Vec<&V> = self.iterations.iter().map(|earlier| &earlier.error).collect();
        let coefficients = least_squares(&earlier, &error, &self.threads)?;
        let earlier = self.iterations.iter().map(|earlier| &earlier.iterate);
        let mut terms: Vec<(f64, &V)> = coefficients.iter().copied().zip(earlier).collect();
        terms.push((-coefficients.iter().sum::<f64>(), &iterate));
        add_combination(&mut extrapolated, &terms, &self.threads);

        self.iterations.push_back(Iteration { iterate, error });
        Ok(extrapolated)
    }
}

/// Returns the positions of the parts of blocks with these `lengths`: the block and a range in it.
fn parts(lengths: impl Iterator<Item = usize>) -> Vec<(usize, Range<usize>)> {
    let of_block = |(block, len): (usize, usize)| {
        let starts = (0..len).step_by(PART);
        starts.map(move |start| (block, start..len.min(start + PART)))
    };
    lengths.enumerate().flat_map(of_block).collect()
}

/// Adds `Σ_i c_i x_i` to `vector` for the pairs `(c_i, x_i)` in `terms`.
fn add_combination<V: DiisVector>(vector: &mut V, terms: &[(f64, &V)], threads: &Threads) {
    let mut blocks = vector.blocks_mut();
    let terms: Vec<_> = terms.iter().map(|(factor, other)| (*factor, other.blocks())).collect();
    for (_, others) in &terms {
        let lengths = others.iter().map(|(_, other)| other.len());
        assert!(
            lengths.eq(blocks.iter().map(|block| block.len())),
            "iterates of different shapes"
        );
    }
    let parts = parts(blocks.iter().map(|block| block.len()));
    let targets: Vec<&mut [f64]> = blocks.iter_mut().flat_map(|block| block.chunks_mut(PART)).collect();
    threads.map(parts.into_iter().zip(targets), |((block, range), target)| {
        for (factor, others) in &terms {
            for (x, y) in target.iter_mut().zip(&others[block].1[range.clone()]) {
                *x += factor * y;
            }
        }
    });
}

/// Returns the scalar products `d_i · d_j` of the differences `d_i = e_i − r`, and `d_i · r`.
///
/// The differences are taken element by element, because products of the vectors themselves would
/// lose the digits of a small difference. They are stored for one part of the vectors at a time.
fn difference_products<V: DiisVector>(e: &[&V], r: &V, threads: &Threads) -> (Matrix, Vec<f64>) {
    let r = r.blocks();
    let e: Vec<_> = e.iter().map(|e_i| e_i.blocks()).collect();
    for e_i in &e {
        assert!(
            e_i.iter()
                .map(|(_, block)| block.len())
                .eq(r.iter().map(|(_, block)| block.len())),
            "errors of different shapes"
        );
    }
    let n = e.len();
    let mut products = Matrix::zeros(n, n);
    let mut with_r = vec![0.0; n];
    if n == 0 {
        return (products, with_r);
    }

    // For each part and each `i`, `d_i · r` and then `d_i · d_j` for `j ≤ i`.
    let products_of = |differences: &mut Vec<f64>, (block, range): (usize, Range<usize>)| {
        let (weight, r) = (r[block].0, &r[block].1[range.clone()]);
        differences.clear();
        for e_i in &e {
            differences.extend(e_i[block].1[range.clone()].iter().zip(r).map(|(x, r)| x - r));
        }
        let mut sums = Vec::with_capacity(n * (n + 3) / 2);
        for (i, d_i) in differences.chunks(r.len()).enumerate() {
            sums.push(weight * dot(d_i, r));
            sums.extend(differences.chunks(r.len()).take(i + 1).map(|d_j| weight * dot(d_i, d_j)));
        }
        sums
    };
    let parts = parts(r.iter().map(|(_, block)| block.len()));
    let mut buffers = vec![Vec::new(); threads.n_threads()];
    for sums in threads.map_with(&mut buffers, parts, products_of) {
        let mut sums = sums.into_iter();
        let mut next = || sums.next().expect("a part has all products");
        for i in 0..n {
            with_r[i] += next();
            for j in 0..=i {
                products[(i, j)] += next();
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            products[(j, i)] = products[(i, j)];
        }
    }
    (products, with_r)
}

/// Returns `x · y`, added in several sums so that the compiler can use vector instructions.
fn dot(x: &[f64], y: &[f64]) -> f64 {
    const LANES: usize = 16;
    let ((x, x_rest), (y, y_rest)) = (x.as_chunks::<LANES>(), y.as_chunks::<LANES>());
    let mut sums = [0.0; LANES];
    for (x, y) in x.iter().zip(y) {
        for lane in 0..LANES {
            sums[lane] += x[lane] * y[lane];
        }
    }
    let rest: f64 = x_rest.iter().zip(y_rest).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f64>() + rest
}

/// Returns the `c` that minimises `‖r + Σ_i c_i d_i‖` with the differences `d_i = e_i − r`.
///
/// The `d_i` are scaled to unit length, because the errors of an iteration often span many orders
/// of magnitude. Combinations of them that vanish to rounding get no weight.
fn least_squares<V: DiisVector>(e: &[&V], r: &V, threads: &Threads) -> Result<Vec<f64>, EigenError> {
    let n = e.len();
    let (products, with_r) = difference_products(e, r, threads);
    // A vanishing `d_i` has no influence. Its scale 0 leaves it out.
    let scales: Vec<f64> = (0..n)
        .map(|i| products[(i, i)].sqrt())
        .map(|norm| if norm == 0.0 { 0.0 } else { 1.0 / norm })
        .collect();
    let normal = Matrix::from_fn(n, n, |i, j| scales[i] * products[(i, j)] * scales[j]);
    let rhs: Vec<f64> = (0..n).map(|i| -scales[i] * with_r[i]).collect();

    let eigen = normal.as_ref().symmetric_eigen()?;
    let mut solution = vec![0.0; n];
    for (k, &value) in eigen.values.iter().enumerate() {
        if value < DEPENDENCE_THRESHOLD {
            continue;
        }
        let projection: f64 = (0..n).map(|i| eigen.vectors[(i, k)] * rhs[i]).sum();
        for (i, x) in solution.iter_mut().enumerate() {
            *x += eigen.vectors[(i, k)] * projection / value;
        }
    }
    Ok(solution.iter().zip(&scales).map(|(x, scale)| x * scale).collect())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use qc_utils::assert_approx_eq;

    use super::*;

    fn column(elements: &[f64]) -> Matrix {
        Matrix::from_column_major(elements.len(), 1, elements.to_vec())
    }

    /// An error that is linear in the iterate `f` and vanishes at `(1, −2, 0.5)`.
    fn linear_error(f: &Matrix) -> Matrix {
        let a = Matrix::from_column_major(3, 3, vec![2.0, 0.3, -0.1, 0.5, 1.0, 0.2, 0.0, -0.4, 3.0]);
        a * (f.clone() - &column(&[1.0, -2.0, 0.5]))
    }

    #[test]
    fn test_linear_problem_is_solved_exactly() {
        // Three unknowns need four iterations. The errors span six orders of magnitude.
        let mut diis = Diis::new(8);
        let mut extrapolated = Matrix::zeros(3, 1);
        for f in [[1e3, 2e3, -1e3], [0.0, 0.0, 0.0], [1.1, -2.0, 0.5], [1.0, -2.0, 0.501]] {
            let f = column(&f);
            let error = linear_error(&f);
            extrapolated = diis.extrapolate(f, error).unwrap();
        }
        assert_approx_eq!(abs mat => extrapolated, column(&[1.0, -2.0, 0.5]), 1e-9);
    }

    #[test]
    fn test_two_orthogonal_errors() {
        // ‖c e_1 + (1 − c) e_2‖² = c² + 4 (1 − c)² is smallest at c = 4/5.
        let mut diis = Diis::new(2);
        let first = diis.extrapolate(column(&[10.0]), column(&[1.0, 0.0])).unwrap();
        assert_eq!(first, column(&[10.0]), "a single iterate is returned unchanged");
        let second = diis.extrapolate(column(&[20.0]), column(&[0.0, 2.0])).unwrap();
        assert_approx_eq!(abs mat => second, column(&[12.0]), 1e-13);
    }

    #[test]
    fn test_parallel_errors() {
        // Errors of one dimension are extrapolated to zero, as in the secant method.
        for (errors, expected) in [([2.0, 1.0], 30.0), ([1.0, -1.0], 15.0)] {
            let mut diis = Diis::new(8);
            diis.extrapolate(column(&[10.0]), column(&[errors[0]])).unwrap();
            let extrapolated = diis.extrapolate(column(&[20.0]), column(&[errors[1]])).unwrap();
            assert_approx_eq!(abs mat => extrapolated, column(&[expected]), 1e-12, "{errors:?}");
        }
    }

    #[test]
    fn test_dependent_iterations() {
        // A repeated iteration adds nothing, and neither do further ones in the same direction.
        let mut diis = Diis::new(8);
        for (f, e) in [(10.0, 4.0), (10.0, 4.0), (30.0, 2.0), (40.0, 1.0), (40.0, 1.0)] {
            let extrapolated = diis.extrapolate(column(&[f]), column(&[e, 0.0])).unwrap();
            let expected = if e == 4.0 { 10.0 } else { 50.0 };
            assert_approx_eq!(abs mat => extrapolated, column(&[expected]), 1e-11, "f = {f}");
        }
    }

    #[test]
    fn test_history_forgets_the_oldest() {
        let iterations = [(10.0, [1.0, 0.0]), (20.0, [0.0, 2.0]), (30.0, [2.0, 0.0])];
        let last = |history| {
            let mut diis = Diis::new(history);
            let results = iterations.map(|(f, e)| diis.extrapolate(column(&[f]), column(&e)).unwrap());
            results[2][(0, 0)]
        };
        assert_eq!((last(0), last(1)), (30.0, 30.0));
        // The last two errors have equal lengths and are orthogonal.
        assert_approx_eq!(abs => last(2), 25.0, 1e-12);
        // The first and the last error cancel with the coefficients 2 and −1.
        assert_approx_eq!(abs => last(3), -10.0, 1e-12);
    }

    #[test]
    #[should_panic(expected = "different shapes")]
    fn test_shape_change_panics() {
        let mut diis = Diis::new(8);
        diis.extrapolate(column(&[1.0]), column(&[1.0, 0.0])).unwrap();
        let _ = diis.extrapolate(column(&[2.0]), column(&[1.0]));
    }

    /// Two elements with weights, which can be copied if `can_copy` is set.
    #[derive(Debug, PartialEq)]
    struct Weighted {
        elements: [f64; 2],
        weights: [f64; 2],
        can_copy: bool,
    }

    #[derive(Debug, PartialEq)]
    enum WeightedError {
        Eigen(EigenError),
        NoCopy,
    }

    impl From<EigenError> for WeightedError {
        fn from(error: EigenError) -> Self {
            Self::Eigen(error)
        }
    }

    impl DiisVector for Weighted {
        type Error = WeightedError;

        fn try_clone(&self) -> Result<Self, WeightedError> {
            if self.can_copy {
                Ok(Self { ..*self })
            } else {
                Err(WeightedError::NoCopy)
            }
        }

        fn blocks(&self) -> Vec<(f64, &[f64])> {
            self.weights.iter().copied().zip(self.elements.chunks(1)).collect()
        }

        fn blocks_mut(&mut self) -> Vec<&mut [f64]> {
            self.elements.chunks_mut(1).collect()
        }
    }

    #[test]
    fn test_weights_stand_for_repeated_elements() {
        // The second element counts three times.
        let weighted = |elements| Weighted {
            elements,
            weights: [1.0, 3.0],
            can_copy: true,
        };
        let repeated = |[x, y]: [f64; 2]| column(&[x, y, y, y]);
        let (mut diis, mut expected) = (Diis::new(8), Diis::new(8));
        for (iterate, error) in [
            ([10.0, 1.0], [1.0, 0.5]),
            ([20.0, 5.0], [-0.3, 2.0]),
            ([15.0, 4.0], [0.2, 0.7]),
        ] {
            let computed = diis.extrapolate(weighted(iterate), weighted(error)).unwrap();
            let expected = expected.extrapolate(repeated(iterate), repeated(error)).unwrap();
            assert_approx_eq!(abs mat => repeated(computed.elements), expected, 1e-12);
        }
    }

    #[test]
    fn test_same_bits_with_several_threads() {
        // Blocks shorter and longer than a part, and one without elements.
        #[derive(Clone, Debug, PartialEq)]
        struct Blocks(Vec<Vec<f64>>);

        impl DiisVector for Blocks {
            type Error = EigenError;

            fn try_clone(&self) -> Result<Self, EigenError> {
                Ok(self.clone())
            }

            fn blocks(&self) -> Vec<(f64, &[f64])> {
                self.0.iter().map(|block| (0.25, block.as_slice())).collect()
            }

            fn blocks_mut(&mut self) -> Vec<&mut [f64]> {
                self.0.iter_mut().map(Vec::as_mut_slice).collect()
            }
        }

        let lengths = [3, 0, PART, 5 * PART + 17, PART - 1];
        let vector = |seed: f64| {
            Blocks(
                lengths
                    .map(|len| (0..len).map(|n| (seed * (n + 1) as f64).sin()).collect())
                    .into(),
            )
        };
        let joined = |blocks: &Blocks| column(&blocks.0.concat());
        let run = |n_threads| {
            let threads = Threads::new(NonZeroUsize::new(n_threads).unwrap()).unwrap();
            let mut diis = Diis::new(4).with_threads(&threads);
            [0.3, 0.7, 1.1, 1.3, 1.9].map(|seed| diis.extrapolate(vector(seed), vector(2.0 * seed)).unwrap())
        };
        let serial = run(1);
        assert_eq!(run(2), serial);
        assert_eq!(run(5), serial);

        // The division into blocks doesn't matter beyond rounding.
        let mut diis = Diis::new(4);
        for (seed, expected) in [0.3, 0.7, 1.1, 1.3, 1.9].into_iter().zip(&serial) {
            let (iterate, error) = (joined(&vector(seed)), joined(&vector(2.0 * seed)));
            let extrapolated = diis.extrapolate(iterate, error).unwrap();
            assert_approx_eq!(abs mat => extrapolated, joined(expected), 1e-12);
        }
    }

    #[test]
    fn test_failed_copy_is_an_error() {
        let vector = || Weighted {
            elements: [1.0, 2.0],
            weights: [1.0; 2],
            can_copy: false,
        };
        assert_eq!(Diis::new(8).extrapolate(vector(), vector()), Err(WeightedError::NoCopy));
    }

    #[test]
    fn test_not_finite() {
        let mut diis = Diis::new(8);
        diis.extrapolate(column(&[1.0]), column(&[1.0])).unwrap();
        let result = diis.extrapolate(column(&[1.0]), column(&[f64::NAN]));
        assert_eq!(result, Err(EigenError::NotFinite));
    }
}
