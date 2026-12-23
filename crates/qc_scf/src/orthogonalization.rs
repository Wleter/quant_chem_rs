//! Orthonormal combinations of the basis functions, per symmetry block.

use qc_matrix::{
    EigenError,
    Matrix,
    MatrixRef,
    SymmetricEigen,
};
use qc_symmetry::{
    Block,
    SymmetryAdaptedBasis,
    SymmetryLabel,
};

/// A matrix `X` with `Xᵀ S X = 1` for the overlap matrix `S` of a basis, whose columns are grouped
/// in symmetry blocks.
///
/// Its columns are the coefficients of orthonormal combinations of the basis functions. In this
/// orthonormal basis the Roothaan–Hall equations `F C = S C ε` become the ordinary eigenvalue
/// problem `(Xᵀ F X) C' = C' ε` with `C = X C'` (Szabo and Ostlund, *Modern Quantum Chemistry*,
/// section 3.4.5). For a Fock matrix of the symmetry, `Xᵀ F X` has no elements between blocks.
///
/// `X = U diag(X_b)` is built from the symmetry-adapted functions `U` of a
/// [`SymmetryAdaptedBasis`]: in each block `b`, with the eigendecomposition `S_b = V diag(s) Vᵀ` of
/// the block of `Uᵀ S U`, `X_b` is
///
/// - symmetric, `X_b = V diag(s^-1/2) Vᵀ = S_b^-1/2`, if every eigenvalue reaches the threshold.
///   These are the orthonormal functions closest to the symmetry-adapted functions.
/// - canonical, `X_b = V' diag(s'^-1/2)`, if some eigenvalue is below the threshold. `V'` and `s'`
///   leave out these eigenvalues, whose eigenvectors are combinations of functions that almost
///   vanish, so `X` has fewer columns than rows.
///
/// For spherical functions `U` is orthogonal, so the eigenvalues, and with them the functions left
/// out, are those of `S` itself whatever the symmetry. Cartesian shells enter as their
/// normalised `r^{2k} S_{l−2k,m}` functions, which are orthonormal within a shell, so the same
/// holds there (roadmap D10).
///
/// The blocks of the two functions of a `Λ > 0` pair have the same `X_b`, so that their orthonormal
/// functions correspond to each other in order and sign.
///
/// # Examples
///
/// ```
/// use qc_matrix::Matrix;
/// use qc_scf::Orthogonalization;
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_symmetry::{
///     Symmetry,
///     SymmetryAdaptedBasis,
/// };
///
/// // Two s functions, here with given overlaps: with 0.5 they are independent, equal ones are not.
/// let s = |z| Shell::new([0.0, 0.0, z], 0, ShellKind::Spherical, vec![1.0], vec![1.0]);
/// let basis = AoBasis::new(vec![s(0.0)?, s(1.0)?]);
/// let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
/// let overlap = |s: f64| Matrix::from_column_major(2, 2, vec![1.0, s, s, 1.0]);
/// assert_eq!(
///     Orthogonalization::new(&overlap(0.5), &adapted, 1e-8)?.n_orbitals(),
///     2
/// );
/// assert_eq!(
///     Orthogonalization::new(&overlap(1.0), &adapted, 1e-8)?.n_orbitals(),
///     1
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Orthogonalization {
    /// `X`, basis functions × orthonormal functions.
    matrix: Matrix,
    /// The orthonormal functions of each symmetry block; blocks without any are left out.
    blocks: Vec<Block>,
}

impl Orthogonalization {
    /// Creates the orthogonalisation for the overlap matrix `overlap` of the basis of `adapted`,
    /// leaving out eigenvectors whose eigenvalue is below `threshold`.
    ///
    /// A threshold of about `1e-8` suits normalised basis functions. Rounding errors in
    /// `Xᵀ S X` grow as the inverse of the smallest eigenvalue kept, so they can reach about
    /// `1e-16 / threshold`.
    ///
    /// The elements of `Uᵀ S U` between blocks are not used, so `overlap` must have the symmetry.
    ///
    /// # Errors
    ///
    /// Returns an [`EigenError`] if a block of the overlap matrix cannot be diagonalised.
    ///
    /// # Panics
    ///
    /// Panics if `overlap` is not square over the basis functions of `adapted`, or if `threshold`
    /// is not positive and finite.
    pub fn new(overlap: &Matrix, adapted: &SymmetryAdaptedBasis<'_>, threshold: f64) -> Result<Self, EigenError> {
        assert!(
            threshold > 0.0 && threshold.is_finite(),
            "the overlap threshold must be positive and finite, got {threshold}"
        );
        let n = adapted.basis().n_functions();
        assert_eq!(
            (overlap.nrows(), overlap.ncols()),
            (n, n),
            "the overlap matrix must be square over the {n} basis functions"
        );
        let u = adapted.transform();
        let adapted_overlap = u.transpose() * overlap * u;

        let mut block_matrices = Vec::with_capacity(adapted.blocks().len());
        let mut previous: Option<(SymmetryLabel, Matrix)> = None;
        for block in adapted.blocks() {
            let range = block.functions();
            let species = block.label().species();
            // The blocks of a pair follow each other and have equal overlap matrices.
            let x_block = match previous.take() {
                Some((previous_species, x_block)) if previous_species == species => x_block,
                _ => {
                    let block_overlap = Matrix::from_fn(range.len(), range.len(), |i, j| {
                        adapted_overlap[(range.start + i, range.start + j)]
                    });
                    orthonormal_combinations(block_overlap.as_ref(), threshold)?
                }
            };
            block_matrices.push(u.columns(range) * &x_block);
            previous = Some((species, x_block));
        }

        let n_orbitals = block_matrices.iter().map(Matrix::ncols).sum();
        let mut matrix = Matrix::zeros(n, n_orbitals);
        let mut blocks = Vec::new();
        let mut start = 0;
        for (block, columns) in adapted.blocks().iter().zip(&block_matrices) {
            let end = start + columns.ncols();
            if end > start {
                matrix.submatrix_mut(0, start, n, columns.ncols()).copy_from(columns.as_ref());
                blocks.push(Block::new(block.label(), start..end));
            }
            start = end;
        }
        Ok(Self { matrix, blocks })
    }

    /// Returns `X`, with one row per basis function and one column per orthonormal function.
    pub fn matrix(&self) -> &Matrix {
        &self.matrix
    }

    /// Returns the symmetry blocks of the orthonormal functions, the columns of
    /// [`matrix`](Self::matrix), in order and without gaps. Blocks without functions are left out.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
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

/// Returns `X` with `Xᵀ S X = 1` for the overlap matrix `overlap` of some functions: symmetric if
/// no eigenvalue is below `threshold`, canonical without those eigenvalues otherwise.
fn orthonormal_combinations(overlap: MatrixRef<'_>, threshold: f64) -> Result<Matrix, EigenError> {
    let SymmetricEigen { values, vectors } = overlap.symmetric_eigen()?;

    // The eigenvalues ascend, so the ones to leave out come first.
    let n = values.len();
    let n_dropped = values.partition_point(|&value| value < threshold);
    let canonical = Matrix::from_fn(n, n - n_dropped, |i, k| {
        vectors[(i, n_dropped + k)] / values[n_dropped + k].sqrt()
    });
    Ok(if n_dropped == 0 {
        canonical * vectors.transpose()
    } else {
        canonical
    })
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
    use qc_symmetry::Symmetry;
    use qc_utils::assert_approx_eq;

    use super::*;
    use qc_basis::test_utils::{
        CC_PVDZ,
        CC_PVDZ_HCNO,
        ao_basis,
        molecule,
    };

    const THRESHOLD: f64 = 1e-8;

    /// Orthogonalises two s functions with the given overlap matrix, without symmetry.
    fn orthogonalize_pair(overlap: &Matrix) -> Result<Orthogonalization, EigenError> {
        let s = |z| Shell::new([0.0, 0.0, z], 0, ShellKind::Spherical, vec![1.0], vec![1.0]).unwrap();
        let basis = AoBasis::new(vec![s(0.0), s(1.0)]);
        Orthogonalization::new(overlap, &SymmetryAdaptedBasis::new(&Symmetry::None, &basis), THRESHOLD)
    }

    /// Orthogonalises `basis` with its overlap matrix and the given symmetry.
    fn orthogonalize(basis: &AoBasis, symmetry: &Symmetry) -> (Orthogonalization, Matrix) {
        let overlap = basis.matrix(&overlap());
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        (Orthogonalization::new(&overlap, &adapted, THRESHOLD).unwrap(), overlap)
    }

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
        let orthogonalization = orthogonalize_pair(&pair_overlap(s)).unwrap();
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
        let orthogonalization = orthogonalize_pair(&pair_overlap(s)).unwrap();
        assert_eq!((orthogonalization.n_orbitals(), orthogonalization.n_dropped()), (1, 1));

        let x = orthogonalization.matrix();
        let expected = Matrix::from_fn(2, 2, |_, _| 0.5 / (1.0 + s));
        assert_approx_eq!(abs mat => x * x.transpose(), expected, 1e-14);
    }

    #[test]
    fn test_threshold_both_sides() {
        for (smallest, n_dropped) in [(0.9e-8, 1), (1.1e-8, 0)] {
            let overlap = pair_overlap(1.0 - smallest);
            let orthogonalization = orthogonalize_pair(&overlap).unwrap();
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
        let basis = ao_basis(&molecule(H2O, 0, 1), CC_PVDZ, ShellKind::Spherical);
        let (orthogonalization, overlap) = orthogonalize(&basis, &Symmetry::None);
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

        let (orthogonalization, overlap) = orthogonalize(&AoBasis::new(shells), &Symmetry::None);
        let x = orthogonalization.matrix();
        assert_eq!((orthogonalization.n_orbitals(), orthogonalization.n_dropped()), (25, 4));
        assert_approx_eq!(abs mat => transformed(&orthogonalization, &overlap), Matrix::identity(25), 1e-12);

        // S X Xᵀ S is S without the eigenvalues left out, so they differ by less than the
        // threshold: the orthonormal functions still span the basis.
        let spanned = &overlap * x * (x.transpose() * &overlap);
        assert_approx_eq!(abs mat => spanned, overlap, THRESHOLD);
    }

    #[test]
    fn test_symmetry_blocks() {
        // N2: XᵀSX = 1 with the blocks of the symmetry-adapted functions, none dropped.
        let n2 = molecule(&[("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])], 0, 1);
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let symmetry = Symmetry::detect(&n2, &basis);
        let (orthogonalization, overlap) = orthogonalize(&basis, &symmetry);
        assert_eq!(orthogonalization.n_dropped(), 0);
        assert_approx_eq!(abs mat => transformed(&orthogonalization, &overlap), Matrix::identity(28), 1e-13);
        assert_eq!(
            orthogonalization.blocks(),
            SymmetryAdaptedBasis::new(&symmetry, &basis).blocks()
        );
    }

    #[test]
    fn test_same_functions_dropped_with_symmetry() {
        // N2 with a copy of the first p and d shell on both atoms, and an s shell on each atom
        // whose exponent differs by 1e-6 from one already there: the same number is dropped
        // with and without symmetry, for both kinds, and the orthonormal functions span the
        // basis.
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            let n2 = molecule(&[("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])], 0, 1);
            let mut shells = ao_basis(&n2, CC_PVDZ_HCNO, kind).shells().to_vec();
            for z in [-1.037, 1.037] {
                for l in [1, 2] {
                    let at_atom = |shell: &&Shell| shell.l() == l && shell.center() == [0.0, 0.0, z];
                    let copy = shells.iter().find(at_atom).unwrap().clone();
                    shells.push(copy);
                }
                let s = |exponent| Shell::new([0.0, 0.0, z], 0, kind, vec![exponent], vec![1.0]).unwrap();
                shells.extend([s(0.5), s(0.5 * (1.0 + 1e-6))]);
            }
            let basis = AoBasis::new(shells);
            let symmetry = Symmetry::detect(&n2, &basis);
            assert!(matches!(&symmetry, Symmetry::Linear(linear) if linear.inversion_center().is_some()));

            let (plain, overlap) = orthogonalize(&basis, &Symmetry::None);
            let (blocked, _) = orthogonalize(&basis, &symmetry);
            assert!(plain.n_dropped() > 0, "{kind:?}");
            assert_eq!(blocked.n_dropped(), plain.n_dropped(), "{kind:?}");
            let n = blocked.n_orbitals();
            assert_approx_eq!(abs mat => transformed(&blocked, &overlap), Matrix::identity(n), 1e-7, "{kind:?}");
            let x = blocked.matrix();
            let spanned = &overlap * x * (x.transpose() * &overlap);
            assert_approx_eq!(abs mat => spanned, overlap, THRESHOLD, "{kind:?}");
        }
    }

    #[test]
    fn test_empty_basis() {
        let basis = AoBasis::new(Vec::new());
        let (orthogonalization, _) = orthogonalize(&basis, &Symmetry::None);
        assert_eq!((orthogonalization.n_orbitals(), orthogonalization.n_dropped()), (0, 0));
        assert!(orthogonalization.blocks().is_empty());
    }

    #[test]
    fn test_not_finite() {
        let result = orthogonalize_pair(&pair_overlap(f64::NAN));
        assert_eq!(result.unwrap_err(), EigenError::NotFinite);
    }

    #[test]
    #[should_panic(expected = "the overlap threshold must be positive and finite, got 0")]
    fn test_zero_threshold_panics() {
        let basis = AoBasis::new(Vec::new());
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        let _ = Orthogonalization::new(&Matrix::zeros(0, 0), &adapted, 0.0);
    }

    #[test]
    #[should_panic(expected = "the overlap matrix must be square over the 0 basis functions")]
    fn test_wrong_shape_panics() {
        let basis = AoBasis::new(Vec::new());
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        let _ = Orthogonalization::new(&Matrix::zeros(2, 2), &adapted, THRESHOLD);
    }
}
