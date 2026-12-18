//! Orthonormal combinations of the basis functions.

use qc_matrix::{
    EigenError,
    Matrix,
    MatrixRef,
    SymmetricEigen,
};

/// A matrix `X` with `Xᵀ S X = 1` for the overlap matrix `S` of a basis.
///
/// Its columns are the coefficients of orthonormal combinations of the basis functions. In this
/// orthonormal basis the Roothaan–Hall equations `F C = S C ε` become the ordinary eigenvalue
/// problem `(Xᵀ F X) C' = C' ε` with `C = X C'` (Szabo and Ostlund, *Modern Quantum Chemistry*,
/// section 3.4.5).
///
/// With the eigendecomposition `S = U diag(s) Uᵀ`, `X` is
///
/// - symmetric, `X = U diag(s^-1/2) Uᵀ = S^-1/2`, if every eigenvalue reaches the threshold. These
///   are the orthonormal functions closest to the basis functions.
/// - canonical, `X = U' diag(s'^-1/2)`, if some eigenvalue is below the threshold. `U'` and `s'`
///   leave out these eigenvalues, whose eigenvectors are combinations of basis functions that
///   almost vanish, so `X` has fewer columns than rows.
///
/// # Examples
///
/// ```
/// use qc_matrix::Matrix;
/// use qc_scf::Orthogonalization;
///
/// // Two functions with overlap 0.5 are independent, two equal ones are not.
/// let overlap = |s: f64| Matrix::from_column_major(2, 2, vec![1.0, s, s, 1.0]);
/// assert_eq!(
///     Orthogonalization::new(overlap(0.5).as_ref(), 1e-8)?.n_orbitals(),
///     2
/// );
/// assert_eq!(
///     Orthogonalization::new(overlap(1.0).as_ref(), 1e-8)?.n_orbitals(),
///     1
/// );
/// # Ok::<(), qc_matrix::EigenError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Orthogonalization {
    /// `X`, basis functions × orthonormal functions.
    matrix: Matrix,
}

impl Orthogonalization {
    /// Creates the orthogonalisation for the overlap matrix `overlap`, leaving out eigenvectors
    /// whose eigenvalue is below `threshold`.
    ///
    /// A threshold of about `1e-8` suits normalised basis functions. Rounding errors in
    /// `Xᵀ S X` grow as the inverse of the smallest eigenvalue kept, so they can reach about
    /// `1e-16 / threshold`.
    ///
    /// # Errors
    ///
    /// Returns an [`EigenError`] if `overlap` cannot be diagonalised.
    ///
    /// # Panics
    ///
    /// Panics if `overlap` is not square, or if `threshold` is not positive and finite.
    pub fn new(overlap: MatrixRef<'_>, threshold: f64) -> Result<Self, EigenError> {
        assert!(
            threshold > 0.0 && threshold.is_finite(),
            "the overlap threshold must be positive and finite, got {threshold}"
        );
        let SymmetricEigen { values, vectors } = overlap.symmetric_eigen()?;

        // The eigenvalues ascend, so the ones to leave out come first.
        let n = values.len();
        let n_dropped = values.partition_point(|&value| value < threshold);
        let canonical = Matrix::from_fn(n, n - n_dropped, |i, k| {
            vectors[(i, n_dropped + k)] / values[n_dropped + k].sqrt()
        });
        let matrix = if n_dropped == 0 {
            canonical * vectors.transpose()
        } else {
            canonical
        };
        Ok(Self { matrix })
    }

    /// Returns `X`, with one row per basis function and one column per orthonormal function.
    pub fn matrix(&self) -> &Matrix {
        &self.matrix
    }

    /// Returns the number of orthonormal functions, which is the number of molecular orbitals
    /// that can be formed.
    pub fn n_orbitals(&self) -> usize {
        self.matrix.ncols()
    }

    /// Returns how many combinations of basis functions were left out as linearly dependent.
    pub fn n_dropped(&self) -> usize {
        self.matrix.nrows() - self.matrix.ncols()
    }
}

#[cfg(test)]
mod tests {
    use qc_operator::{
        OperatorMatrix,
        overlap,
    };
    use qc_shell::{
        AoBasis,
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use qc_basis::test_utils::{
        CC_PVDZ,
        ao_basis,
        molecule,
    };

    const THRESHOLD: f64 = 1e-8;

    /// Water, positions in bohr.
    const H2O: &[(&str, [f64; 3])] = &[
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ];

    /// The overlap matrix of two normalised functions with overlap `s`. Its eigenvalues are
    /// `1 − s` and `1 + s`.
    fn pair_overlap(s: f64) -> Matrix {
        Matrix::from_column_major(2, 2, vec![1.0, s, s, 1.0])
    }

    /// Returns `Xᵀ S X`.
    fn transformed(orthogonalization: &Orthogonalization, overlap: &Matrix) -> Matrix {
        let x = orthogonalization.matrix();
        x.transpose() * overlap * x
    }

    #[test]
    fn test_symmetric_closed_form() {
        let s = 0.6_f64;
        let orthogonalization = Orthogonalization::new(pair_overlap(s).as_ref(), THRESHOLD).unwrap();
        let (plus, minus) = ((1.0 + s).sqrt().recip(), (1.0 - s).sqrt().recip());
        let (diagonal, off_diagonal) = (0.5 * (plus + minus), 0.5 * (plus - minus));
        let expected = Matrix::from_column_major(2, 2, vec![diagonal, off_diagonal, off_diagonal, diagonal]);

        assert_approx_eq!(abs mat => orthogonalization.matrix(), expected, 1e-14);
        assert_eq!((orthogonalization.n_orbitals(), orthogonalization.n_dropped()), (2, 0));
    }

    #[test]
    fn test_canonical_closed_form() {
        // The eigenvalue 1 − s = 5e-9 is left out. The remaining eigenvector is (1, 1)/√2, with
        // an arbitrary sign that cancels in X Xᵀ.
        let s = 1.0 - 5e-9;
        let orthogonalization = Orthogonalization::new(pair_overlap(s).as_ref(), THRESHOLD).unwrap();
        assert_eq!((orthogonalization.n_orbitals(), orthogonalization.n_dropped()), (1, 1));

        let x = orthogonalization.matrix();
        let expected = Matrix::from_fn(2, 2, |_, _| 0.5 / (1.0 + s));
        assert_approx_eq!(abs mat => x * x.transpose(), expected, 1e-14);
    }

    #[test]
    fn test_threshold_both_sides() {
        for (smallest, n_dropped) in [(0.9e-8, 1), (1.1e-8, 0)] {
            let overlap = pair_overlap(1.0 - smallest);
            let orthogonalization = Orthogonalization::new(overlap.as_ref(), THRESHOLD).unwrap();
            assert_eq!(orthogonalization.n_dropped(), n_dropped, "eigenvalue {smallest:e}");
            // Rounding errors are amplified by up to 1/1.1e-8.
            let identity = Matrix::identity(orthogonalization.n_orbitals());
            assert_approx_eq!(
                abs mat => transformed(&orthogonalization, &overlap), identity, 1e-7, "eigenvalue {smallest:e}"
            );
        }
    }

    #[test]
    fn test_h2o() {
        let overlap = ao_basis(&molecule(H2O, 0, 1), CC_PVDZ, ShellKind::Spherical).matrix(&overlap());
        let orthogonalization = Orthogonalization::new(overlap.as_ref(), THRESHOLD).unwrap();
        let x = orthogonalization.matrix();

        assert_eq!((orthogonalization.n_orbitals(), orthogonalization.n_dropped()), (24, 0));
        assert_approx_eq!(abs mat => transformed(&orthogonalization, &overlap), Matrix::identity(24), 1e-13);
        assert_approx_eq!(abs mat => x, x.transpose(), 1e-13, "X = Xᵀ");
    }

    #[test]
    fn test_linearly_dependent_basis() {
        // A second copy of the first p shell adds no new functions, and an s shell whose exponent
        // differs by 1e-6 from an existing one almost none.
        let water = ao_basis(&molecule(H2O, 0, 1), CC_PVDZ, ShellKind::Spherical);
        let mut shells = water.shells().to_vec();
        let p_shell = shells.iter().find(|shell| shell.l() == 1).unwrap().clone();
        let s_shell = |exponent| Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap();
        shells.extend([p_shell, s_shell(0.5), s_shell(0.5 * (1.0 + 1e-6))]);

        let overlap = AoBasis::new(shells).matrix(&overlap());
        let orthogonalization = Orthogonalization::new(overlap.as_ref(), THRESHOLD).unwrap();
        let x = orthogonalization.matrix();
        assert_eq!((orthogonalization.n_orbitals(), orthogonalization.n_dropped()), (25, 4));
        assert_approx_eq!(abs mat => transformed(&orthogonalization, &overlap), Matrix::identity(25), 1e-12);

        // S X Xᵀ S is S without the eigenvalues left out, so they differ by less than the
        // threshold: the orthonormal functions still span the basis.
        let spanned = &overlap * x * (x.transpose() * &overlap);
        assert_approx_eq!(abs mat => spanned, overlap, THRESHOLD);
    }

    #[test]
    fn test_empty_basis() {
        let orthogonalization = Orthogonalization::new(Matrix::zeros(0, 0).as_ref(), THRESHOLD).unwrap();
        assert_eq!((orthogonalization.n_orbitals(), orthogonalization.n_dropped()), (0, 0));
    }

    #[test]
    fn test_not_finite() {
        let result = Orthogonalization::new(pair_overlap(f64::NAN).as_ref(), THRESHOLD);
        assert_eq!(result.unwrap_err(), EigenError::NotFinite);
    }

    #[test]
    #[should_panic(expected = "the overlap threshold must be positive and finite, got 0")]
    fn test_zero_threshold_panics() {
        let _ = Orthogonalization::new(pair_overlap(0.5).as_ref(), 0.0);
    }
}
