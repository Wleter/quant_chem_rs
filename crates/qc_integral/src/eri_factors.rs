//! Electron-repulsion integrals as products of vectors over function pairs.

use qc_matrix::MatrixRef;
use qc_shell::AoBasis;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::eri_tensor::triangle_len;

pub(crate) mod cholesky;
pub(crate) mod density_fitting;

pub use density_fitting::DensityFittingError;

/// Approximate electron-repulsion integrals `(ij|kl)` (chemists' notation) over the functions of an
/// [`AoBasis`], held in memory as `M` vectors `L_P` over function pairs.
///
/// The integrals are
///
/// `(ij|kl) ≈ Σ_P L_ij,P L_kl,P`
///
/// where `M` is a few times the number of functions `N`, so the `~M N²/2` elements take less memory
/// than the `~N⁴/8` of an [`EriTensor`](crate::EriTensor), and Coulomb and exchange matrices become
/// matrix products. Each vector is stored for the pairs `i ≥ j` only, at `i(i + 1)/2 + j`.
///
/// [`EriFactors::cholesky`] computes the vectors to a given accuracy,
/// [`EriFactors::density_fitting`] with an auxiliary basis, which fixes their number and accuracy.
///
/// # Memory
///
/// The elements are reserved from a [`MemoryBudget`] and held for the lifetime of the vectors. The
/// type is deliberately not `Clone`: a copy would double the memory outside the budget.
#[derive(Debug)]
pub struct EriFactors<'a> {
    basis: &'a AoBasis,
    n_vectors: usize,
    /// The vectors one after another.
    values: Vec<f64>,
    /// The share of the budget held by `values`.
    _reservation: MemoryReservation,
}

impl<'a> EriFactors<'a> {
    /// Default threshold of [`EriFactors::cholesky`], in Eₕ.
    pub const DEFAULT_CHOLESKY_THRESHOLD: f64 = 1e-6;

    /// Computes the vectors by a Cholesky decomposition of the integrals over `basis`, such that
    /// each integral is reproduced to within `threshold` (in Eₕ).
    ///
    /// The integrals form a positive semi-definite matrix `(ij|kl)` over the function pairs. Its
    /// decomposition with pivoting takes the products `φ_i φ_j` that the vectors so far describe
    /// worst, until the error of every diagonal element `(ij|ij)` is below `threshold`. By the
    /// Cauchy–Schwarz inequality this limits the errors of all other elements too. See N. H. F.
    /// Beebe, J. Linderberg, Int. J. Quantum Chem. 12, 683 (1977),
    /// <https://doi.org/10.1002/qua.560120408>, and H. Koch, A. Sánchez de Merás, T. B. Pedersen,
    /// J. Chem. Phys. 118, 9481 (2003), <https://doi.org/10.1063/1.1578621>.
    ///
    /// Integrals that can't matter at this accuracy are not computed. Rounding errors limit the
    /// accuracy to about `1e-13` relative to the largest integral, so smaller thresholds only add
    /// vectors.
    ///
    /// Products that are equivalent by the symmetry of the molecule are not chosen together, so the
    /// approximate integrals have this symmetry only to within `threshold`.
    ///
    /// The chosen products depend on the geometry. A potential energy curve therefore has small
    /// steps, of the size of the error of the energy.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the vectors don't fit in `budget` or can't be allocated. Their
    /// number is known only at the end, so this can happen after most of the work.
    ///
    /// # Panics
    ///
    /// Panics if `threshold` is not finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_integral::{
    ///     EriFactors,
    ///     EriTensor,
    /// };
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    /// use qc_utils::memory::MemoryBudget;
    ///
    /// let shell = |z| Shell::new([0.0, 0.0, z], 0, ShellKind::Spherical, vec![0.8], vec![1.0]);
    /// let basis = AoBasis::new(vec![shell(0.0)?, shell(1.4)?]);
    /// let budget = MemoryBudget::unlimited();
    /// let factors = EriFactors::cholesky(&basis, 1e-10, &budget)?;
    ///
    /// // (10|00) from the rows of the pairs 10 and 00.
    /// let vectors = factors.vectors();
    /// let integral: f64 = (0..factors.n_vectors())
    ///     .map(|p| vectors[(1, p)] * vectors[(0, p)])
    ///     .sum();
    /// let exact = EriTensor::compute(&basis, 0.0, &budget)?.get(1, 0, 0, 0);
    /// assert!((integral - exact).abs() < 1e-10);
    ///
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn cholesky(basis: &'a AoBasis, threshold: f64, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        assert!(
            threshold.is_finite() && threshold > 0.0,
            "the Cholesky threshold must be finite and positive, got {threshold}"
        );
        Ok(Self::new(basis, cholesky::decompose(basis, threshold, budget)?))
    }

    /// Computes the vectors by density fitting (resolution of the identity) with the functions of
    /// `auxiliary`.
    ///
    /// Each product `φ_i φ_j` is replaced by the combination of auxiliary functions `P` closest to
    /// it in the Coulomb norm `√(ρ|ρ)`, which gives
    ///
    /// `(ij|kl) ≈ Σ_PQ (ij|P) [V⁻¹]_PQ (Q|kl)` with `V_PQ = (P|Q)`
    ///
    /// and vectors `L_ij,P = Σ_Q (ij|Q) [V^{-1/2}]_QP`, up to a rotation among them. See B. I.
    /// Dunlap, J. W. D. Connolly, J. R. Sabin, J. Chem. Phys. 71, 3396 (1979),
    /// <https://doi.org/10.1063/1.438728>, and F. Weigend, Phys. Chem. Chem. Phys. 4, 4285 (2002),
    /// <https://doi.org/10.1039/b204199p>, for exchange.
    ///
    /// The error depends only on how well `auxiliary` describes the products. It is not estimated
    /// here, and basis sets are designed for a purpose: those for Coulomb and exchange matrices
    /// ("JK-fit") are not accurate for correlation energies, those for Coulomb matrices alone
    /// ("J-fit") not for exchange. Diagonal elements `(ij|ij)` are never overestimated.
    ///
    /// There is one vector per auxiliary function. Combinations of auxiliary functions that
    /// nearly vanish (a linearly dependent `auxiliary`) are left out, so there can be fewer.
    /// Products `φ_i φ_j` whose integrals are all below [`EriTensor::DEFAULT_SCREENING_THRESHOLD`](crate::EriTensor::DEFAULT_SCREENING_THRESHOLD)
    /// are taken as zero.
    ///
    /// # Errors
    ///
    /// Returns [`DensityFittingError::Memory`] if the vectors don't fit in `budget` or can't be
    /// allocated, before any integral with `basis` is computed, and
    /// [`DensityFittingError::Metric`] if `V` can't be diagonalised.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_integral::{
    ///     EriFactors,
    ///     EriTensor,
    /// };
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    /// use qc_utils::memory::MemoryBudget;
    ///
    /// let s = |exponent| Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![exponent], vec![1.0]);
    /// let basis = AoBasis::new(vec![s(0.8)?, s(0.3)?]);
    /// // The products of two s functions on one centre are s functions with the sum of the exponents.
    /// let auxiliary = AoBasis::new(vec![s(1.6)?, s(1.1)?, s(0.6)?]);
    /// let budget = MemoryBudget::unlimited();
    /// let factors = EriFactors::density_fitting(&basis, &auxiliary, &budget)?;
    /// assert_eq!(factors.n_vectors(), 3);
    ///
    /// // (10|00) from the rows of the pairs 10 and 00.
    /// let vectors = factors.vectors();
    /// let integral: f64 = (0..3).map(|p| vectors[(1, p)] * vectors[(0, p)]).sum();
    /// let exact = EriTensor::compute(&basis, 0.0, &budget)?.get(1, 0, 0, 0);
    /// assert!((integral - exact).abs() < 1e-12);
    ///
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn density_fitting(
        basis: &'a AoBasis,
        auxiliary: &AoBasis,
        budget: &MemoryBudget,
    ) -> Result<Self, DensityFittingError> {
        Ok(Self::new(basis, density_fitting::fit(basis, auxiliary, budget)?))
    }

    /// Creates the factors from the vectors, one after another, and their share of the budget.
    fn new(basis: &'a AoBasis, (values, reservation): (Vec<f64>, MemoryReservation)) -> Self {
        Self {
            basis,
            // Without functions there are no pairs and no vectors.
            n_vectors: values.len().checked_div(triangle_len(basis.n_functions())).unwrap_or(0),
            values,
            _reservation: reservation,
        }
    }

    /// Returns the basis whose functions the pairs refer to.
    pub fn basis(&self) -> &'a AoBasis {
        self.basis
    }

    /// Returns the number of basis functions `N`.
    pub fn n_functions(&self) -> usize {
        self.basis.n_functions()
    }

    /// Returns the number of vectors `M`.
    pub fn n_vectors(&self) -> usize {
        self.n_vectors
    }

    /// Returns the vectors as the columns of an `N(N + 1)/2 × M` matrix, in atomic units (their
    /// products are in Eₕ). The pair of the functions `i ≥ j` is row `i(i + 1)/2 + j`.
    pub fn vectors(&self) -> MatrixRef<'_> {
        MatrixRef::from_column_major_slice(&self.values, triangle_len(self.n_functions()), self.n_vectors)
    }

    /// Returns the elements of the vectors, one vector after another.
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Returns the vector `L_p`, column `p` of [`vectors`](Self::vectors).
    ///
    /// # Panics
    ///
    /// Panics if `p` is not less than [`n_vectors`](Self::n_vectors).
    pub fn vector(&self, p: usize) -> &[f64] {
        assert!(p < self.n_vectors, "vector {p} out of range for {} vectors", self.n_vectors);
        let n_pairs = triangle_len(self.n_functions());
        &self.values[p * n_pairs..][..n_pairs]
    }
}

#[cfg(test)]
pub(crate) mod test_utils {
    use qc_matrix::Matrix;
    use qc_shell::{
        Shell,
        ShellKind,
    };

    use super::*;
    use crate::EriTensor;
    use crate::eri_tensor::symmetric_index;

    pub(crate) fn shell(center: [f64; 3], l: usize, exponents: &[f64], coefficients: &[f64]) -> Shell {
        Shell::new(center, l, ShellKind::Spherical, exponents.to_vec(), coefficients.to_vec()).unwrap()
    }

    /// Two atoms with general contractions, polarisation and diffuse functions, `distance` bohr
    /// apart.
    pub(crate) fn diatomic(distance: f64) -> AoBasis {
        [[0.0; 3], [0.3, 0.0, distance]]
            .into_iter()
            .flat_map(|center| {
                [
                    shell(center, 0, &[230.0, 35.0, 7.8, 2.2, 0.67], &[0.003, 0.02, 0.1, 0.3, 0.6]),
                    shell(center, 0, &[230.0, 35.0, 7.8, 2.2, 0.67], &[-0.001, -0.01, -0.05, -0.2, 0.7]),
                    shell(center, 0, &[0.05], &[1.0]),
                    shell(center, 1, &[5.0, 1.2, 0.3], &[0.1, 0.4, 0.6]),
                    shell(center, 1, &[0.3], &[1.0]),
                    shell(center, 2, &[0.9], &[1.0]),
                ]
            })
            .collect()
    }

    /// Even-tempered Cartesian shells up to d on the atoms of [`diatomic`], `n` exponents each.
    pub(crate) fn even_tempered(distance: f64, n: i32) -> AoBasis {
        [[0.0; 3], [0.3, 0.0, distance]]
            .into_iter()
            .flat_map(|center| (0..=2).flat_map(move |l| (0..n).map(move |k| (center, l, 0.15 * 2.5_f64.powi(k)))))
            .map(|(center, l, exponent)| Shell::new(center, l, ShellKind::Cartesian, vec![exponent], vec![1.0]).unwrap())
            .collect()
    }

    /// Returns the exact integrals minus those of `factors`, over the unique function pairs.
    pub(super) fn errors(factors: &EriFactors<'_>) -> Matrix {
        let exact = EriTensor::compute(factors.basis(), 0.0, &MemoryBudget::unlimited()).unwrap();
        let n_pairs = triangle_len(factors.n_functions());
        let exact = Matrix::from_fn(n_pairs, n_pairs, |p, q| exact.as_slice()[symmetric_index(p, q)]);
        exact - factors.vectors() * factors.vectors().transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::test_utils::diatomic;
    use super::*;

    #[test]
    fn test_vector_is_a_column() {
        let basis = diatomic(1.5);
        let factors = EriFactors::cholesky(&basis, 1e-2, &MemoryBudget::unlimited()).unwrap();
        let vectors = factors.vectors();
        assert!(factors.n_vectors() > 1);
        for p in 0..factors.n_vectors() {
            let column: Vec<f64> = (0..vectors.nrows()).map(|ij| vectors[(ij, p)]).collect();
            assert_eq!(factors.vector(p), column, "vector {p}");
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn test_vector_out_of_range_panics() {
        let basis = AoBasis::new(Vec::new());
        let factors = EriFactors::cholesky(&basis, 1e-2, &MemoryBudget::unlimited()).unwrap();
        factors.vector(0);
    }
}
