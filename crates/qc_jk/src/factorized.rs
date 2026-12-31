//! Coulomb and exchange matrices from integrals in the form of products of vectors.

use qc_integral::EriFactors;
use qc_matrix::{
    Matrix,
    MatrixMut,
    MatrixRef,
    SymmetricEigen,
    unpack_symmetric,
};
use qc_shell::AoBasis;

use crate::symmetric::{
    IndexSymmetry,
    packed_density,
    symmetrised_all,
    unpacked,
};
use crate::{
    Jk,
    JkBuilder,
    JkRequest,
};

/// Number of vectors `L_P` that enter one matrix product of the exchange matrix.
///
/// Larger batches make the products more efficient until their `N² · BATCH_SIZE` elements no longer
/// fit in the cache.
pub(crate) const BATCH_SIZE: usize = 16;

/// Eigenvalues of a density below this fraction of the largest one (in absolute value) count as
/// zero. They are the rounding errors of a density with fewer orbitals than basis functions.
pub(crate) const NEGLIGIBLE_OCCUPATION: f64 = 1e-14;

/// A [`JkBuilder`] for integrals in the form `(ij|kl) ≈ Σ_P L_ij,P L_kl,P`, held as
/// [`EriFactors`].
///
/// With `M` vectors over the pairs of `N` functions,
///
/// - `J_μν = Σ_P L_μν,P Σ_λσ L_λσ,P D_λσ`, in about `2 M N²` operations,
/// - `K_μν = Σ_P Σ_a ± X_μa,P X_νa,P` with `X_μa,P = Σ_λ L_μλ,P c_λa`, for the density written as
///   `D = Σ_a ± c_a c_aᵀ`, in about `3 M N² R` operations for `R` terms. An antisymmetric matrix is
///   written as `Σ_a c_a d_aᵀ` with different vectors `c_a` and `d_a`.
///
/// The terms `c_a` are the eigenvectors of `D` scaled by the square roots of its eigenvalues. For
/// the density of `n` occupied orbitals `R = n`, which makes exchange cheap; in general `R ≤ N`.
/// The matrices are exact for the approximate integrals, so their errors are those of the vectors.
/// The basis is that of the vectors, which borrow it.
///
/// Each [`build`](JkBuilder::build) allocates a few matrices of `N²` times a constant number of
/// elements, which no memory budget counts.
///
/// # Panics
///
/// In addition to the cases given by [`JkBuilder`], computing exchange matrices panics if a density
/// has infinite or NaN elements.
///
/// # Examples
///
/// ```
/// use qc_integral::EriFactors;
/// use qc_jk::{
///     FactorizedJk,
///     JkBuilder,
///     JkRequest,
/// };
/// use qc_matrix::Matrix;
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// let s = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.8], vec![1.0])?;
/// let basis = AoBasis::new(vec![s]);
/// let factors = EriFactors::cholesky(&basis, 1e-10, &MemoryBudget::unlimited())?;
/// let repulsion = factors.vector(0)[0].powi(2);
///
/// // With a single basis function, J and K are both D (00|00).
/// let density = Matrix::from_column_major(1, 1, vec![2.0]);
/// let jk = FactorizedJk::new(factors).build(&[density.as_ref()], JkRequest::JK);
/// assert!((jk[0].j.as_ref().unwrap()[(0, 0)] - 2.0 * repulsion).abs() < 1e-14);
/// assert!((jk[0].k.as_ref().unwrap()[(0, 0)] - 2.0 * repulsion).abs() < 1e-14);
///
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct FactorizedJk<'a> {
    factors: EriFactors<'a>,
}

impl<'a> FactorizedJk<'a> {
    /// Creates a builder that uses the integrals given by `factors`.
    pub fn new(factors: EriFactors<'a>) -> Self {
        Self { factors }
    }

    /// Returns the vectors.
    pub fn factors(&self) -> &EriFactors<'a> {
        &self.factors
    }
}

impl JkBuilder for FactorizedJk<'_> {
    fn basis(&self) -> &AoBasis {
        self.factors.basis()
    }

    fn build(&mut self, densities: &[MatrixRef<'_>], request: JkRequest) -> Vec<Jk> {
        let densities = symmetrised_all(densities, self.factors.n_functions(), IndexSymmetry::Symmetric);
        let coulomb = request.includes_j().then(|| coulomb(&self.factors, &densities));
        let exchange = request.includes_k().then(|| exchange(&self.factors, &densities));

        by_density(densities.len(), coulomb, exchange)
    }

    fn antisymmetric_exchange(&mut self, densities: &[MatrixRef<'_>]) -> Vec<Matrix> {
        let n = self.factors.n_functions();
        let terms: Vec<[Matrix; 2]> = symmetrised_all(densities, n, IndexSymmetry::Antisymmetric)
            .iter()
            .map(antisymmetric_terms)
            .collect();
        let exchange = exchange_from_batches(&self.factors, terms.len(), |batch, exchange| {
            for ([vectors, partners], exchange) in terms.iter().zip(exchange) {
                let [x, y] = [vectors, partners].map(|vectors| batch.transform(vectors));
                exchange.add_product(1.0, x.transpose(), y.as_ref());
            }
        });
        // The products are antisymmetric only up to rounding errors.
        let exchange = exchange.iter();
        exchange
            .map(|k| Matrix::from_fn(n, n, |i, j| 0.5 * (k[(i, j)] - k[(j, i)])))
            .collect()
    }
}

/// Returns the matrices of each of `n_densities` densities, given those of one kind for all of
/// them, or `None` if they are not requested.
pub(crate) fn by_density(n_densities: usize, coulomb: Option<Vec<Matrix>>, exchange: Option<Vec<Matrix>>) -> Vec<Jk> {
    // An iterator over a matrix per density, or over nothing if the matrices are not requested.
    let mut coulomb = coulomb.into_iter().flatten();
    let mut exchange = exchange.into_iter().flatten();
    (0..n_densities)
        .map(|_| Jk {
            j: coulomb.next(),
            k: exchange.next(),
        })
        .collect()
}

/// Returns the Coulomb matrix of each density.
fn coulomb(factors: &EriFactors<'_>, densities: &[Matrix]) -> Vec<Matrix> {
    let n = factors.n_functions();
    let vectors = factors.vectors();
    let n_pairs = vectors.nrows();
    // One column per density, so that all of them are done with one pass over the vectors.
    let packed = Matrix::from_column_major(n_pairs, densities.len(), densities.iter().flat_map(packed_density).collect());
    let coulomb = vectors * (vectors.transpose() * packed);
    (0..densities.len())
        .map(|d| unpacked(&coulomb.as_slice()[d * n_pairs..][..n_pairs], n))
        .collect()
}

/// Returns the exchange matrix of each density.
fn exchange(factors: &EriFactors<'_>, densities: &[Matrix]) -> Vec<Matrix> {
    let densities: Vec<Vec<SignedTerms>> = densities
        .iter()
        .map(|density| signed_terms(std::slice::from_ref(density)).into_iter().flatten().collect())
        .collect();
    exchange_from_batches(factors, densities.len(), |batch, exchange| {
        for (terms, exchange) in densities.iter().zip(exchange) {
            for SignedTerms { sign, vectors } in terms {
                exchange.add_gram(*sign, batch.transform(vectors).as_ref());
            }
        }
    })
}

/// Vectors `L_P` as matrices.
struct UnpackedBatch<'a> {
    /// `L_μλ,P` with `λ` running fastest, then `P`, then `μ`, as a matrix with the rows `λ`.
    vectors: MatrixRef<'a>,
    /// The number of functions `μ`.
    n_functions: usize,
}

impl UnpackedBatch<'_> {
    /// Returns `X_μa,P = Σ_λ L_μλ,P c_λa` for the columns of `c`, as a matrix with the rows `aP`
    /// and the columns `μ`.
    fn transform(&self, c: &Matrix) -> Matrix {
        let n_vectors = self.vectors.ncols() / self.n_functions.max(1);
        let mut x = Matrix::zeros(c.ncols() * n_vectors, self.n_functions);
        MatrixMut::from_column_major_slice(x.as_mut_slice(), c.ncols(), self.vectors.ncols())
            .copy_from_product(c.transpose(), self.vectors);
        x
    }
}

/// Returns exchange matrices for `n_densities` densities, to which `add` adds the contributions of
/// each batch of the vectors.
fn exchange_from_batches(
    factors: &EriFactors<'_>,
    n_densities: usize,
    mut add: impl FnMut(&UnpackedBatch<'_>, &mut [Matrix]),
) -> Vec<Matrix> {
    let n = factors.n_functions();
    let mut exchange = vec![Matrix::zeros(n, n); n_densities];
    let mut block = Vec::new();
    for start in (0..factors.n_vectors()).step_by(BATCH_SIZE) {
        let batch = start..(start + BATCH_SIZE).min(factors.n_vectors());
        block.resize(n * batch.len() * n, 0.0);
        unpack_symmetric(batch.clone().map(|p| factors.vector(p)), n, &mut block);
        let batch = UnpackedBatch {
            vectors: MatrixRef::from_column_major_slice(&block, n, batch.len() * n),
            n_functions: n,
        };
        add(&batch, &mut exchange);
    }
    exchange
}

/// The terms of one sign in `D = Σ_a ± c_a c_aᵀ`.
pub(crate) struct SignedTerms {
    /// 1 or −1.
    pub(crate) sign: f64,
    /// The vectors `c_a` as columns, at least one.
    pub(crate) vectors: Matrix,
}

/// Returns the eigenvalues and eigenvectors of the symmetric matrix `block`, which comes from a
/// density.
///
/// # Panics
///
/// Panics if it can't be diagonalised, which means infinite or NaN elements.
pub(crate) fn diagonalised(block: &Matrix) -> SymmetricEigen {
    block
        .as_ref()
        .symmetric_eigen()
        .unwrap_or_else(|error| panic!("exchange needs the eigenvectors of the density: {error}"))
}

/// Returns the terms of each of the symmetric matrices `blocks`, which are the diagonal blocks of a
/// density that is zero elsewhere, from their eigenvectors. Each block has terms of at most two
/// signs.
///
/// # Panics
///
/// Panics if a block can't be diagonalised, which means infinite or NaN elements.
pub(crate) fn signed_terms(blocks: &[Matrix]) -> Vec<Vec<SignedTerms>> {
    let blocks: Vec<SymmetricEigen> = blocks.iter().map(diagonalised).collect();
    let values = blocks.iter().flat_map(|eigen| &eigen.values);
    let largest = values.fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let threshold = NEGLIGIBLE_OCCUPATION * largest;
    let terms = blocks.iter().map(|SymmetricEigen { values, vectors }| {
        // The eigenvalues are ascending.
        let negative = 0..values.partition_point(|&value| value < -threshold);
        let positive = values.partition_point(|&value| value <= threshold)..values.len();
        let terms = [(-1.0, negative), (1.0, positive)]
            .into_iter()
            .filter(|(_, range)| !range.is_empty());
        let terms = terms.map(|(sign, range)| SignedTerms {
            sign,
            vectors: Matrix::from_fn(vectors.nrows(), range.len(), |i, a| {
                let k = range.start + a;
                values[k].abs().sqrt() * vectors[(i, k)]
            }),
        });
        terms.collect()
    });
    terms.collect()
}

/// Returns the vectors `c_a` and `d_a` in `Y = Σ_a c_a d_aᵀ` for an antisymmetric matrix `Y`, not
/// more than twice as many as the rank of the density of which `Y` is the imaginary part, apart
/// from rounding errors.
///
/// The `d_a` are eigenvectors of `YᵀY`, which are orthonormal, and `c_a = Y d_a`. Those with
/// `Y d_a = 0` are left out.
///
/// # Panics
///
/// Panics if `Y` has infinite or NaN elements.
pub(crate) fn antisymmetric_terms(matrix: &Matrix) -> [Matrix; 2] {
    let partners = diagonalised(&(matrix.transpose() * matrix)).vectors;
    let vectors = matrix * &partners;
    let norms = (0..vectors.ncols()).map(|a| {
        let column = vectors.columns(a..a + 1);
        (0..column.nrows()).map(|i| column[(i, 0)].powi(2)).sum::<f64>().sqrt()
    });
    let norms: Vec<f64> = norms.collect();
    let largest = norms.iter().copied().fold(0.0, f64::max);
    let needed: Vec<usize> = (0..norms.len())
        .filter(|&a| norms[a] > NEGLIGIBLE_OCCUPATION * largest)
        .collect();
    [vectors, partners].map(|all| Matrix::from_fn(all.nrows(), needed.len(), |i, a| all[(i, needed[a])]))
}

#[cfg(test)]
mod tests {
    use qc_integral::EriTensor;
    use qc_shell::{
        Shell,
        ShellKind,
    };
    use qc_symmetry::{
        Irrep,
        Symmetry,
        SymmetryAdaptedBasis,
    };
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::*;
    use crate::InCoreJk;
    use crate::test_utils::{
        build_jk,
        check_antisymmetric_exchange,
        four_s,
        symmetric_matrix,
    };

    /// Vectors that reproduce the integrals nearly to rounding errors.
    fn builder(basis: &AoBasis) -> FactorizedJk<'_> {
        FactorizedJk::new(EriFactors::cholesky(basis, 1e-13, &MemoryBudget::unlimited()).unwrap())
    }

    /// Two s, two p and a d shell on each of three centres, 39 functions with more vectors than one
    /// batch.
    fn three_centres() -> AoBasis {
        [[0.0, 0.0, 0.2], [0.1, 1.4, -0.9], [0.0, -1.5, -0.8]]
            .into_iter()
            .flat_map(|center| {
                [(0, 2.1), (0, 0.4), (1, 1.3), (1, 0.3), (2, 0.8)]
                    .map(|(l, exponent)| Shell::new(center, l, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap())
            })
            .collect()
    }

    /// `Σ_a c_a c_aᵀ` for `rank` vectors without structure.
    fn occupied(n: usize, rank: usize) -> Matrix {
        let orbitals = Matrix::from_fn(n, rank, |i, a| ((i * (2 * a + 3) + a) as f64 + 0.5).sin());
        &orbitals * orbitals.transpose()
    }

    #[test]
    fn test_vs_in_core() {
        let basis = three_centres();
        let n = basis.n_functions();
        let mut exact = InCoreJk::new(EriTensor::compute(&basis, 0.0, &MemoryBudget::unlimited()).unwrap());
        let mut factorized = builder(&basis);
        let n_vectors = factorized.factors().n_vectors();
        assert!(
            n_vectors > BATCH_SIZE && !n_vectors.is_multiple_of(BATCH_SIZE),
            "{n_vectors} vectors"
        );

        for (name, density) in [
            ("one orbital", occupied(n, 1)),
            ("five orbitals", occupied(n, 5)),
            ("negative definite", Matrix::zeros(n, n) - occupied(n, 5)),
            ("difference of two densities", occupied(n, 7) - symmetric_product(n)),
            ("indefinite of full rank", symmetric_matrix(n, 0)),
            ("zero", Matrix::zeros(n, n)),
        ] {
            let (expected_j, expected_k) = build_jk(&mut exact, &density);
            let (j, k) = build_jk(&mut factorized, &density);
            assert_approx_eq!(abs mat => j, expected_j, 1e-10, "{name} J");
            assert_approx_eq!(abs mat => k, expected_k, 1e-10, "{name} K");
            for matrix in [&j, &k] {
                assert_eq!(*matrix, matrix.transpose().to_owned(), "{name} symmetry");
            }
        }
    }

    #[test]
    fn test_antisymmetric_exchange_vs_in_core() {
        let basis = three_centres();
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        let irreps = [(Irrep::IDENTITY, (0..basis.n_functions()).collect())];
        check_antisymmetric_exchange("three centres", &mut builder(&basis), &adapted, &irreps, 1e-10);
    }

    /// `c dᵀ + d cᵀ`, the density of a rotation between two orbitals, with one eigenvalue of each
    /// sign.
    fn symmetric_product(n: usize) -> Matrix {
        let [c, d] = [0.7, 1.9].map(|x| Matrix::from_fn(n, 1, |i, _| (x * i as f64 + x).cos()));
        &c * d.transpose() + &d * c.transpose()
    }

    #[test]
    fn test_vs_definition() {
        // Direct sums over the integrals of few vectors, which are far from the exact ones.
        let basis = four_s();
        let factors = EriFactors::cholesky(&basis, 1e-1, &MemoryBudget::unlimited()).unwrap();
        let mut builder = FactorizedJk::new(factors);
        let n = basis.n_functions();
        let density = symmetric_matrix(n, 0);
        let (j, k) = build_jk(&mut builder, &density);

        let factors = builder.factors();
        let eri = |i: usize, j: usize, k: usize, l: usize| -> f64 {
            let pair = |i: usize, j: usize| i.max(j) * (i.max(j) + 1) / 2 + i.min(j);
            (0..factors.n_vectors())
                .map(|p| factors.vector(p)[pair(i, j)] * factors.vector(p)[pair(k, l)])
                .sum()
        };
        let sum = |term: &dyn Fn(usize, usize) -> f64| -> f64 {
            (0..n)
                .flat_map(|l| (0..n).map(move |s| (l, s)))
                .map(|(l, s)| term(l, s))
                .sum()
        };
        let expected_j = Matrix::from_fn(n, n, |m, v| sum(&|l, s| eri(m, v, l, s) * density[(l, s)]));
        let expected_k = Matrix::from_fn(n, n, |m, v| sum(&|l, s| eri(m, l, v, s) * density[(l, s)]));
        assert_approx_eq!(abs mat => j, expected_j, 1e-13, "J");
        assert_approx_eq!(abs mat => k, expected_k, 1e-13, "K");
    }

    #[test]
    fn test_requests_and_several_densities() {
        // Each density gets the matrices it gets alone, and only the requested ones. The sizes of
        // the matrix products differ, so the rounding errors do too.
        let basis = three_centres();
        let n = basis.n_functions();
        let mut builder = builder(&basis);
        let densities = [occupied(n, 3), symmetric_matrix(n, 1), Matrix::zeros(n, n)];
        let views = densities.each_ref().map(Matrix::as_ref);
        let separate = densities.each_ref().map(|density| build_jk(&mut builder, density));
        for request in [JkRequest::J, JkRequest::K, JkRequest::JK] {
            let together = builder.build(&views, request);
            assert_eq!(together.len(), 3);
            for (jk, (j, k)) in together.iter().zip(&separate) {
                for (computed, expected, included) in [(&jk.j, j, request.includes_j()), (&jk.k, k, request.includes_k())] {
                    assert_eq!(computed.is_some(), included, "{request:?}");
                    if let Some(computed) = computed {
                        assert_approx_eq!(abs mat => computed, expected, 1e-12, "{request:?}");
                    }
                }
            }
            assert!(builder.build(&[], request).is_empty());
        }
    }

    #[test]
    fn test_signed_terms() {
        // Only the orbitals of a density are kept, not the rounding errors of its other
        // eigenvalues.
        let counts = |blocks: &[Matrix]| -> Vec<Vec<(f64, usize)>> {
            let count = |terms: &SignedTerms| (terms.sign, terms.vectors.ncols());
            signed_terms(blocks)
                .iter()
                .map(|terms| terms.iter().map(count).collect())
                .collect()
        };
        assert_eq!(counts(&[occupied(39, 5)]), [[(1.0, 5)]]);
        assert_eq!(counts(&[symmetric_product(39)]), [[(-1.0, 1), (1.0, 1)]]);
        assert_eq!(counts(&[Matrix::zeros(3, 3)]), [[]]);
        // What is negligible depends on the largest eigenvalue of all blocks.
        let mut small = Matrix::zeros(3, 3);
        small.add_scaled(1e-16, &occupied(3, 1));
        assert_eq!(counts(&[occupied(39, 5), small]), [vec![(1.0, 5)], vec![]]);
    }

    #[test]
    fn test_no_functions() {
        let basis = AoBasis::new(Vec::new());
        let (j, k) = build_jk(&mut builder(&basis), &Matrix::zeros(0, 0));
        assert_eq!((j, k), (Matrix::zeros(0, 0), Matrix::zeros(0, 0)));
    }

    #[test]
    fn test_basis_is_the_vectors() {
        let basis = four_s();
        assert!(std::ptr::eq(builder(&basis).basis(), &basis));
    }

    #[test]
    #[should_panic(expected = "square matrix over the 4 basis functions")]
    fn test_wrong_shape_panics() {
        builder(&four_s()).build(&[Matrix::zeros(4, 3).as_ref()], JkRequest::J);
    }

    #[test]
    #[should_panic(expected = "the density must be symmetric")]
    fn test_asymmetric_density_panics() {
        let mut density = Matrix::identity(4);
        density[(2, 1)] = 1e-6;
        builder(&four_s()).build(&[density.as_ref()], JkRequest::K);
    }

    #[test]
    #[should_panic(expected = "infinite or NaN elements")]
    fn test_nan_density_panics() {
        let mut density = Matrix::identity(4);
        density[(0, 0)] = f64::NAN;
        builder(&four_s()).build(&[density.as_ref()], JkRequest::K);
    }
}
