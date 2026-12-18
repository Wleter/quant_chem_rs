//! Extrapolation of an iteration by Pulay's DIIS.

use std::collections::VecDeque;

use qc_matrix::{
    EigenError,
    Matrix,
};

/// Eigenvalues of the scaled normal equations below this are treated as zero. The scaled matrix
/// has a unit diagonal, so its rounding errors are near `1e-16`.
const DEPENDENCE_THRESHOLD: f64 = 1e-12;

/// Direct inversion in the iterative subspace (DIIS, Pulay,
/// <https://doi.org/10.1002/jcc.540030413>): the last iterates `x_i` of an iteration and their
/// errors `e_i`, from which it extrapolates to a vanishing error.
///
/// An iterate is whatever the iteration improves step by step, e.g. the Fock matrix of an SCF
/// calculation. Its error is a quantity that vanishes at the solution and depends about linearly on
/// the iterate near it, e.g. the commutator of the Fock and density matrices. Iterates and errors
/// may have different shapes, but all iterates must have one shape and all errors another.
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
pub struct Diis {
    /// The largest number of iterations kept, at least 1.
    history: usize,
    /// The iterations kept, oldest first.
    iterations: VecDeque<Iteration>,
}

#[derive(Debug)]
struct Iteration {
    iterate: Matrix,
    error: Matrix,
}

impl Diis {
    /// Returns an empty history of at most `history` iterations, but at least one.
    ///
    /// With a history of one, [`extrapolate`](Self::extrapolate) returns each iterate unchanged.
    pub fn new(history: usize) -> Self {
        Self {
            history: history.max(1),
            iterations: VecDeque::new(),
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
    /// Returns an [`EigenError`] if the errors have infinite or NaN elements.
    ///
    /// # Panics
    ///
    /// Panics if the iterate or the error has another shape than the earlier ones still kept.
    pub fn extrapolate(&mut self, iterate: Matrix, error: Matrix) -> Result<Matrix, EigenError> {
        if self.iterations.len() == self.history {
            self.iterations.pop_front();
        }
        let mut extrapolated = iterate.clone();
        // With `c_last = 1 − Σ_i c_i` over the earlier iterations, the constraint is gone: the
        // error is `e_last + Σ_i c_i (e_i − e_last)`, and the `c_i` are free.
        let differences: Vec<Matrix> = self.iterations.iter().map(|earlier| earlier.error.clone() - &error).collect();
        let coefficients = least_squares(&differences, &error)?;
        for (earlier, coefficient) in self.iterations.iter().zip(&coefficients) {
            extrapolated.add_scaled(*coefficient, &earlier.iterate);
        }
        extrapolated.add_scaled(-coefficients.iter().sum::<f64>(), &iterate);

        self.iterations.push_back(Iteration { iterate, error });
        Ok(extrapolated)
    }
}

/// Returns the `c` that minimises `‖r + Σ_i c_i d_i‖`.
///
/// The `d_i` are scaled to unit length, because the errors of an iteration often span many orders
/// of magnitude. Combinations of them that vanish to rounding get no weight.
fn least_squares(d: &[Matrix], r: &Matrix) -> Result<Vec<f64>, EigenError> {
    let n = d.len();
    // A vanishing `d_i` has no influence. Its scale 0 leaves it out.
    let scales: Vec<f64> = d
        .iter()
        .map(|d_i| d_i.elementwise_dot(d_i).sqrt())
        .map(|norm| if norm == 0.0 { 0.0 } else { 1.0 / norm })
        .collect();
    let normal = Matrix::from_fn(n, n, |i, j| scales[i] * d[i].elementwise_dot(&d[j]) * scales[j]);
    let rhs: Vec<f64> = (0..n).map(|i| -scales[i] * d[i].elementwise_dot(r)).collect();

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

    #[test]
    fn test_not_finite() {
        let mut diis = Diis::new(8);
        diis.extrapolate(column(&[1.0]), column(&[1.0])).unwrap();
        let result = diis.extrapolate(column(&[1.0]), column(&[f64::NAN]));
        assert_eq!(result, Err(EigenError::NotFinite));
    }
}
