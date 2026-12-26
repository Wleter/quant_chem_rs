//! Electron-repulsion integrals as products of vectors over function pairs.

use qc_matrix::MatrixRef;
use qc_shell::AoBasis;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::eri_tensor::triangle_len;

mod cholesky;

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
/// [`EriFactors::cholesky`] computes the vectors to a given accuracy.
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
        let (values, reservation) = cholesky::decompose(basis, threshold, budget)?;
        Ok(Self {
            basis,
            // Without functions there are no pairs and no vectors.
            n_vectors: values.len().checked_div(triangle_len(basis.n_functions())).unwrap_or(0),
            values,
            _reservation: reservation,
        })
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
}
