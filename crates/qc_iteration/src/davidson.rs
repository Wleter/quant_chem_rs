//! The lowest eigenvalues of large symmetric matrices by Davidson's method.

use qc_matrix::{
    EigenError,
    Matrix,
    MatrixRef,
};
use thiserror::Error;

/// How many vectors beyond the wanted ones the iterations start with, and keep when the subspace is
/// reduced.
const N_EXTRA: usize = 2;
/// How many times the wanted vectors can be improved before the subspace is reduced.
const N_IMPROVEMENTS: usize = 20;
/// The length of the irregular part of a start vector, relative to its regular part.
const PERTURBATION: f64 = 0.1;
/// Differences between an eigenvalue and a diagonal element count as at least this large.
const SMALLEST_DENOMINATOR: f64 = 1e-4;
/// A new vector of which less than this fraction lies outside the subspace is left out.
const DEPENDENCE_THRESHOLD: f64 = 1e-10;

/// The settings of [`lowest_eigenpairs`].
#[derive(Clone, Debug, PartialEq)]
pub struct DavidsonSettings {
    /// The number of eigenvalues, at least 1.
    pub n_eigenvalues: usize,
    /// The length `‖A x − λ x‖` that the residual of every normalised eigenvector `x` must not
    /// exceed.
    ///
    /// There is an exact eigenvalue within this distance of `λ`. The error of an eigenvalue far
    /// from the others is of the order of the square of the residual.
    pub residual: f64,
    /// The largest number of iterations, each with one product of `A` with a few vectors.
    pub max_iterations: usize,
}

/// The lowest eigenvalues of a symmetric matrix, see [`lowest_eigenpairs`].
#[derive(Clone, Debug, PartialEq)]
pub struct LowestEigenpairs {
    /// The eigenvalues in ascending order.
    pub values: Vec<f64>,
    /// The orthonormal eigenvectors, whose column `k` belongs to `values[k]`.
    pub vectors: Matrix,
    /// The number of iterations.
    pub n_iterations: usize,
}

/// Error returned by [`lowest_eigenpairs`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum DavidsonError {
    /// The residuals did not fall below the threshold.
    #[error("the lowest eigenvalues did not converge in {n_iterations} iterations, the largest residual is {residual:.1e}")]
    NotConverged {
        /// The number of iterations.
        n_iterations: usize,
        /// The largest residual of a wanted eigenvector.
        residual: f64,
    },
    /// The matrix has infinite or NaN elements, or its projection can't be diagonalised.
    #[error(transparent)]
    Eigen(#[from] EigenError),
}

/// Returns the lowest eigenvalues, with their eigenvectors, of the symmetric matrix `A` with the
/// diagonal `diagonal`.
///
/// `A` itself is not needed: `apply` returns the product of `A` with a matrix that has a vector in
/// each column. This suits matrices that are too large to store or to diagonalise, of which only
/// products are cheap.
///
/// In Davidson's method (<https://doi.org/10.1016/0021-9991(75)90065-0>) `A` is diagonalised in a
/// small subspace, to which every iteration adds an approximate correction of each wanted
/// eigenvector, here in the form of Olsen, Jørgensen and Simons
/// (<https://doi.org/10.1016/0009-2614(90)85633-N>). The corrections take `A` as nearly diagonal,
/// so the method converges the faster the smaller the other elements are.
///
/// `diagonal` serves only for the start vectors and the corrections, so an approximation of the
/// diagonal elements suffices. It affects the number of iterations, not the result.
///
/// The start vectors are the unit vectors of the smallest diagonal elements, to which small
/// irregular numbers are added. Exact unit vectors could have a symmetry of `A`, which the
/// iterations would keep, and eigenvectors of other symmetry would never be found. The numbers are
/// always the same, so that results are reproducible.
///
/// # Errors
///
/// - [`DavidsonError::NotConverged`] if a residual exceeds [`DavidsonSettings::residual`] after
///   [`DavidsonSettings::max_iterations`] iterations, or can't be reduced further because of
///   rounding errors.
/// - [`DavidsonError::Eigen`] if `A` has infinite or NaN elements.
///
/// # Panics
///
/// Panics if the number of eigenvalues is 0 or larger than the dimension of `A`, or if `apply`
/// returns a matrix of another shape than its argument.
///
/// # Examples
///
/// ```
/// use qc_iteration::{
///     DavidsonSettings,
///     lowest_eigenpairs,
/// };
/// use qc_matrix::Matrix;
///
/// let a = Matrix::from_column_major(2, 2, vec![2.0, 1.0, 1.0, 2.0]);
/// let settings = DavidsonSettings {
///     n_eigenvalues: 1,
///     residual: 1e-8,
///     max_iterations: 20,
/// };
/// let lowest = lowest_eigenpairs(&[2.0, 2.0], |x| &a * x, &settings)?;
/// assert!((lowest.values[0] - 1.0).abs() < 1e-14);
/// # Ok::<(), qc_iteration::DavidsonError>(())
/// ```
pub fn lowest_eigenpairs(
    diagonal: &[f64],
    mut apply: impl FnMut(MatrixRef<'_>) -> Matrix,
    settings: &DavidsonSettings,
) -> Result<LowestEigenpairs, DavidsonError> {
    let n = diagonal.len();
    let n_wanted = settings.n_eigenvalues;
    assert!(
        (1..=n).contains(&n_wanted),
        "cannot compute {n_wanted} eigenvalues of a matrix of dimension {n}"
    );
    let n_kept = (n_wanted + N_EXTRA).min(n);
    let max_vectors = n_kept + N_IMPROVEMENTS * n_wanted;

    let mut subspace = Subspace::new(n);
    for start in start_vectors(diagonal, n_kept) {
        subspace.add(start);
    }
    let mut residual = f64::INFINITY;
    for n_iterations in 1..=settings.max_iterations {
        subspace.apply(&mut apply);
        let ritz = subspace.eigenpairs(n_kept)?;
        let residuals: Vec<Matrix> = (0..n_wanted).map(|k| ritz.residual(k)).collect();
        residual = residuals.iter().map(norm).fold(0.0, f64::max);
        if residual <= settings.residual {
            return Ok(LowestEigenpairs {
                values: ritz.values[..n_wanted].to_vec(),
                vectors: ritz.vectors.columns(0..n_wanted).to_owned(),
                n_iterations,
            });
        }

        let corrections: Vec<Matrix> = residuals
            .iter()
            .enumerate()
            .filter(|(_, r)| norm(r) > settings.residual)
            .map(|(k, r)| correction(diagonal, ritz.values[k], &ritz.vector(k), r))
            .collect();
        if subspace.len() + corrections.len() > max_vectors {
            subspace.reduce_to(ritz);
        }
        let mut is_larger = false;
        for correction in corrections {
            is_larger |= subspace.add(correction);
        }
        if !is_larger {
            return Err(DavidsonError::NotConverged { n_iterations, residual });
        }
    }
    Err(DavidsonError::NotConverged {
        n_iterations: settings.max_iterations,
        residual,
    })
}

/// Orthonormal vectors and their products with the matrix `A`, both in column-major order.
struct Subspace {
    /// The dimension of `A`.
    n: usize,
    vectors: Vec<f64>,
    /// The products of the first vectors; those added last may not have one yet.
    products: Vec<f64>,
}

/// Approximate eigenpairs of `A`: those of its projection onto a [`Subspace`].
struct RitzPairs {
    /// The eigenvalues in ascending order.
    values: Vec<f64>,
    /// The normalised eigenvectors, one per column.
    vectors: Matrix,
    /// The products of `A` with `vectors`.
    products: Matrix,
}

impl Subspace {
    fn new(n: usize) -> Self {
        Self {
            n,
            vectors: Vec::new(),
            products: Vec::new(),
        }
    }

    /// Returns the number of vectors.
    fn len(&self) -> usize {
        self.vectors.len() / self.n
    }

    fn vectors(&self) -> MatrixRef<'_> {
        MatrixRef::from_column_major_slice(&self.vectors, self.n, self.len())
    }

    /// Adds the part of `vector` that is orthogonal to the subspace, normalised. Returns false if
    /// there is none up to rounding, and the subspace stays the same.
    fn add(&mut self, mut vector: Matrix) -> bool {
        // The first projection leaves rounding errors relative to the whole vector, which matter
        // if little of it remains. The second one removes them.
        for _ in 0..2 {
            let length = norm(&vector);
            if length < DEPENDENCE_THRESHOLD {
                return false;
            }
            vector = scaled(1.0 / length, &vector);
            let overlaps = self.vectors().transpose() * &vector;
            vector = vector - &(self.vectors() * &overlaps);
        }
        let vector = scaled(1.0 / norm(&vector), &vector);
        self.vectors.extend_from_slice(vector.as_slice());
        true
    }

    /// Computes the products of the vectors added since the last call.
    fn apply(&mut self, apply: &mut impl FnMut(MatrixRef<'_>) -> Matrix) {
        let new = &self.vectors[self.products.len()..];
        let n_new = new.len() / self.n;
        let products = apply(MatrixRef::from_column_major_slice(new, self.n, n_new));
        assert_eq!(
            (products.nrows(), products.ncols()),
            (self.n, n_new),
            "the product with a matrix has another shape than the vectors"
        );
        self.products.extend_from_slice(products.as_slice());
    }

    /// Returns the lowest `n_pairs` eigenpairs within the subspace, whose products must be
    /// computed.
    fn eigenpairs(&self, n_pairs: usize) -> Result<RitzPairs, EigenError> {
        let products = MatrixRef::from_column_major_slice(&self.products, self.n, self.len());
        let eigen = (self.vectors().transpose() * products).as_ref().symmetric_eigen()?;
        let lowest = eigen.vectors.columns(0..n_pairs);
        Ok(RitzPairs {
            values: eigen.values[..n_pairs].to_vec(),
            vectors: self.vectors() * lowest,
            products: products * lowest,
        })
    }

    /// Replaces the subspace by the one of `ritz`.
    fn reduce_to(&mut self, ritz: RitzPairs) {
        self.vectors = ritz.vectors.as_slice().to_vec();
        self.products = ritz.products.as_slice().to_vec();
    }
}

impl RitzPairs {
    fn vector(&self, k: usize) -> Matrix {
        self.vectors.columns(k..k + 1).to_owned()
    }

    /// Returns `A x − λ x` for the pair `k`.
    fn residual(&self, k: usize) -> Matrix {
        let mut residual = self.products.columns(k..k + 1).to_owned();
        residual.add_scaled(-self.values[k], &self.vector(k));
        residual
    }
}

/// Returns an approximate correction of the eigenvector `x` with the eigenvalue `value` and the
/// `residual` `r = A x − λ x`.
///
/// It is `(D − λ)⁻¹ (ε x − r)` with the diagonal `D` of `A` and the `ε` that makes it orthogonal to
/// `x`. Without `ε` it would be `−x` for a diagonal `A`, which adds nothing to the subspace.
fn correction(diagonal: &[f64], value: f64, x: &Matrix, residual: &Matrix) -> Matrix {
    let divided = |vector: &Matrix| {
        Matrix::from_fn(diagonal.len(), 1, |i, _| {
            let difference = diagonal[i] - value;
            vector[(i, 0)] / difference.abs().max(SMALLEST_DENOMINATOR).copysign(difference)
        })
    };
    let (divided_x, divided_residual) = (divided(x), divided(residual));
    let epsilon = x.elementwise_dot(&divided_residual) / x.elementwise_dot(&divided_x);
    let mut correction = scaled(-1.0, &divided_residual);
    // The denominators can have both signs, so that their sum can vanish.
    if epsilon.is_finite() {
        correction.add_scaled(epsilon, &divided_x);
    }
    correction
}

/// Returns the unit vectors of the `n_vectors` smallest elements of `diagonal`, each with an
/// irregular vector of the length [`PERTURBATION`] added.
fn start_vectors(diagonal: &[f64], n_vectors: usize) -> impl Iterator<Item = Matrix> {
    let n = diagonal.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| diagonal[i].total_cmp(&diagonal[j]));
    order.truncate(n_vectors);

    // The generator SplitMix64 (<https://doi.org/10.1145/2714064.2660195>), always from the same
    // state.
    let mut state = 0u64;
    let mut irregular = move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        // Uniform between −1 and 1.
        (z ^ (z >> 31)) as f64 / u64::MAX as f64 * 2.0 - 1.0
    };
    order.into_iter().map(move |unit| {
        let irregular = Matrix::from_fn(n, 1, |_, _| irregular());
        let mut start = scaled(PERTURBATION / norm(&irregular), &irregular);
        start[(unit, 0)] += 1.0;
        start
    })
}

fn norm(vector: &Matrix) -> f64 {
    vector.elementwise_dot(vector).sqrt()
}

fn scaled(factor: f64, vector: &Matrix) -> Matrix {
    let mut scaled = Matrix::zeros(vector.nrows(), vector.ncols());
    scaled.add_scaled(factor, vector);
    scaled
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    fn settings(n_eigenvalues: usize) -> DavidsonSettings {
        DavidsonSettings {
            n_eigenvalues,
            residual: 1e-8,
            max_iterations: 100,
        }
    }

    fn diagonal(a: &Matrix) -> Vec<f64> {
        (0..a.nrows()).map(|i| a[(i, i)]).collect()
    }

    fn solve(a: &Matrix, settings: &DavidsonSettings) -> Result<LowestEigenpairs, DavidsonError> {
        lowest_eigenpairs(&diagonal(a), |x| a * x, settings)
    }

    /// Checks the lowest eigenvalues of `a` against the complete diagonalisation, and that the
    /// vectors are orthonormal and have small residuals. Returns the number of iterations.
    fn check(a: &Matrix, n_eigenvalues: usize) -> usize {
        let lowest = solve(a, &settings(n_eigenvalues)).unwrap();
        let expected = a.as_ref().symmetric_eigen().unwrap().values;
        assert_eq!(lowest.values.len(), n_eigenvalues);
        assert_approx_eq!(abs iter => lowest.values, expected[..n_eigenvalues], 1e-12);

        let x = &lowest.vectors;
        assert_approx_eq!(abs mat => x.transpose() * x, Matrix::identity(n_eigenvalues), 1e-13);
        let x_values = Matrix::from_fn(a.nrows(), n_eigenvalues, |i, k| x[(i, k)] * lowest.values[k]);
        assert_approx_eq!(abs mat => a * x, x_values, 1e-8);
        lowest.n_iterations
    }

    /// A matrix with the diagonal `start + i / 2` and slowly decaying other elements up to
    /// `coupling`.
    fn dominant(n: usize, start: f64, coupling: f64) -> Matrix {
        Matrix::from_fn(n, n, |i, j| {
            if i == j {
                start + 0.5 * i as f64
            } else {
                coupling * ((i * j) as f64).cos() / (1.0 + i.abs_diff(j) as f64)
            }
        })
    }

    /// The matrix with the blocks `a` and `b` on its diagonal.
    fn block_diagonal(a: &Matrix, b: &Matrix) -> Matrix {
        let n = a.nrows();
        let mut blocks = Matrix::zeros(n + b.nrows(), n + b.nrows());
        blocks.submatrix_mut(0, 0, n, n).copy_from(a.as_ref());
        blocks.submatrix_mut(n, n, b.nrows(), b.nrows()).copy_from(b.as_ref());
        blocks
    }

    #[test]
    fn test_vs_complete_diagonalisation() {
        for start in [1.0, -3.0] {
            let a = dominant(200, start, 0.2);
            for n_eigenvalues in [1, 2, 5] {
                let n_iterations = check(&a, n_eigenvalues);
                assert!(n_iterations <= 15, "{n_iterations} iterations");
            }
        }
    }

    #[test]
    fn test_symmetry_hidden_from_start_vectors() {
        // The lowest eigenvalue, 5 − 0.3 · 19 = −0.7, belongs to a block whose diagonal elements
        // are all above those with the unit vectors to start from.
        let other = Matrix::from_fn(20, 20, |i, j| if i == j { 5.0 } else { -0.3 });
        let a = block_diagonal(&dominant(30, 0.0, 0.01), &other);
        check(&a, 1);
        let lowest = solve(&a, &settings(1)).unwrap();
        assert_approx_eq!(abs => lowest.values[0], -0.7, 1e-12);
        // Every function of the block has the same weight.
        assert_approx_eq!(abs => lowest.vectors[(40, 0)].abs(), 1.0 / 20f64.sqrt(), 1e-8);
    }

    #[test]
    fn test_degenerate_eigenvalues() {
        let a = dominant(40, -1.0, 0.2);
        let twice = block_diagonal(&a, &a);
        for n_eigenvalues in [1, 2, 3] {
            check(&twice, n_eigenvalues);
        }
    }

    #[test]
    fn test_diagonal_matrix() {
        // Two elements are equal, and one eigenvalue is 0.
        let elements = [3.0, 0.0, -2.0, 7.0, -2.0, 1.0, 9.0, 4.0];
        let a = Matrix::from_fn(8, 8, |i, j| if i == j { elements[i] } else { 0.0 });
        for n_eigenvalues in 1..=8 {
            check(&a, n_eigenvalues);
        }
    }

    #[test]
    fn test_subspace_is_reduced() {
        // The second-difference matrix, with the eigenvalues 2 − 2 cos(kπ/(n + 1)), has a constant
        // diagonal, which gives the corrections no direction. It takes more iterations than fit
        // into the subspace.
        let n = 40;
        let a = Matrix::from_fn(n, n, |i, j| match i.abs_diff(j) {
            0 => 2.0,
            1 => -1.0,
            _ => 0.0,
        });
        let n_iterations = check(&a, 1);
        assert!(n_iterations > N_IMPROVEMENTS + 1, "{n_iterations} iterations");
        let lowest = solve(&a, &settings(1)).unwrap().values[0];
        let exact = 2.0 - 2.0 * (std::f64::consts::PI / (n + 1) as f64).cos();
        assert_approx_eq!(abs => lowest, exact, 1e-13);
    }

    #[test]
    fn test_small_dimensions() {
        for n in 1..=4 {
            for n_eigenvalues in 1..=n {
                check(&dominant(n, 0.5, 0.4), n_eigenvalues);
            }
        }
    }

    #[test]
    fn test_products_are_computed_once() {
        let a = dominant(100, 1.0, 0.2);
        let mut n_products = 0;
        let apply = |x: MatrixRef<'_>| {
            n_products += x.ncols();
            &a * x
        };
        let lowest = lowest_eigenpairs(&diagonal(&a), apply, &settings(1)).unwrap();
        // Three vectors to start with, then one per iteration.
        assert_eq!(n_products, 3 + lowest.n_iterations - 1);
    }

    #[test]
    fn test_not_converged() {
        let a = dominant(100, 1.0, 0.2);
        let limited = DavidsonSettings {
            max_iterations: 2,
            ..settings(1)
        };
        let Err(DavidsonError::NotConverged { n_iterations, residual }) = solve(&a, &limited) else {
            panic!("two iterations are not enough");
        };
        assert_eq!(n_iterations, 2);
        assert!(residual > 1e-8 && residual < 1.0, "{residual}");

        // Rounding errors keep the residual above any threshold as small as this.
        let unreachable = DavidsonSettings {
            residual: 1e-30,
            ..settings(1)
        };
        assert!(matches!(solve(&a, &unreachable), Err(DavidsonError::NotConverged { .. })));
    }

    #[test]
    fn test_not_finite() {
        let mut a = dominant(10, 1.0, 0.2);
        a[(7, 2)] = f64::NAN;
        assert_eq!(solve(&a, &settings(1)), Err(DavidsonError::Eigen(EigenError::NotFinite)));
    }

    #[test]
    #[should_panic(expected = "cannot compute 4 eigenvalues of a matrix of dimension 3")]
    fn test_too_many_eigenvalues_panics() {
        let _ = solve(&dominant(3, 1.0, 0.2), &settings(4));
    }

    #[test]
    #[should_panic(expected = "another shape than the vectors")]
    fn test_wrong_product_panics() {
        let _ = lowest_eigenpairs(&[1.0, 2.0], |_| Matrix::zeros(3, 1), &settings(1));
    }
}
