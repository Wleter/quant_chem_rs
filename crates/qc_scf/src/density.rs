//! One-electron density matrices.

use qc_matrix::{
    Matrix,
    MatrixRef,
};

/// The density matrix of a determinant, resolved by spin.
///
/// A density matrix counts electrons. With the coefficients `C_occ` of the orbitals occupied by
/// electrons of one spin, the density of that spin is `C_occ C_occᵀ`, and its trace with the
/// overlap matrix is their number. The accessor says which electrons are counted:
///
/// - [`alpha`](Self::alpha): those with spin up, `P^α`, with `tr(P^α S) = N_α`.
/// - [`beta`](Self::beta): those with spin down, `P^β`, with `tr(P^β S) = N_β`.
/// - [`total`](Self::total): all, `P = P^α + P^β`, with `tr(P S) = N`.
/// - [`spin`](Self::spin): the excess of spin up, `P^α − P^β`, with the trace `N_α − N_β`.
///
/// For a closed shell `P^β = P^α`, so `P = 2 C_occ C_occᵀ`. Densities are equal if those of both
/// spins are, however they were created.
#[derive(Clone, Debug)]
pub struct Density {
    /// `P^α`.
    alpha: Matrix,
    /// `P^β`, or `None` for a closed shell, where it equals `P^α`.
    beta: Option<Matrix>,
}

impl Density {
    /// Creates the density of doubly occupied orbitals with the given coefficients, one column
    /// per orbital.
    pub fn closed_shell(occupied: MatrixRef<'_>) -> Self {
        Self {
            alpha: occupied * occupied.transpose(),
            beta: None,
        }
    }

    /// Creates the density of orbitals occupied by one electron each, with the coefficients of
    /// those with spin up and of those with spin down, one column per orbital.
    ///
    /// # Panics
    ///
    /// Panics if the two have different numbers of basis functions.
    pub fn open_shell(occupied_alpha: MatrixRef<'_>, occupied_beta: MatrixRef<'_>) -> Self {
        assert_eq!(
            occupied_alpha.nrows(),
            occupied_beta.nrows(),
            "the orbitals of both spins must be over the same basis functions"
        );
        Self {
            alpha: occupied_alpha * occupied_alpha.transpose(),
            beta: Some(occupied_beta * occupied_beta.transpose()),
        }
    }

    /// Creates the density of a closed shell from its symmetric spin-up part `P^α`.
    ///
    /// # Panics
    ///
    /// Panics if `alpha` is not square.
    pub fn from_closed_shell_alpha(alpha: Matrix) -> Self {
        assert_eq!(alpha.nrows(), alpha.ncols(), "a density matrix is square");
        Self { alpha, beta: None }
    }

    /// Creates the density of an open shell from its symmetric parts `P^α` and `P^β`.
    ///
    /// # Panics
    ///
    /// Panics if `alpha` and `beta` are not square matrices of the same size.
    pub fn from_alpha_beta(alpha: Matrix, beta: Matrix) -> Self {
        assert_eq!(alpha.nrows(), alpha.ncols(), "a density matrix is square");
        assert_eq!(
            (beta.nrows(), beta.ncols()),
            (alpha.nrows(), alpha.ncols()),
            "the densities of both spins must be over the same basis functions"
        );
        Self { alpha, beta: Some(beta) }
    }

    /// Returns the density `P^α` of the spin-up electrons.
    pub fn alpha(&self) -> &Matrix {
        &self.alpha
    }

    /// Returns the density `P^β` of the spin-down electrons.
    pub fn beta(&self) -> &Matrix {
        self.beta.as_ref().unwrap_or(&self.alpha)
    }

    /// Returns the density `P = P^α + P^β` of all electrons.
    pub fn total(&self) -> Matrix {
        self.alpha.clone() + self.beta()
    }

    /// Returns the spin density `P^α − P^β`, zero for a closed shell.
    pub fn spin(&self) -> Matrix {
        self.alpha.clone() - self.beta()
    }

    /// Returns the expectation value `⟨S²⟩` of the squared total spin of the determinant with this
    /// density, for basis functions with the overlap matrix `overlap`.
    ///
    /// It is `M (M + 1) + N_β − tr(P^α S P^β S)` with `M = (N_α − N_β)/2` (Szabo and Ostlund,
    /// *Modern Quantum Chemistry*, equation 2.271). If the spin-down electrons occupy orbitals
    /// within the space of the spin-up ones, the last two terms cancel, and the determinant has the
    /// definite spin `M`.
    ///
    /// # Panics
    ///
    /// Panics if `overlap` has another size than the density matrices.
    pub fn s_squared(&self, overlap: &Matrix) -> f64 {
        let (alpha, beta) = (&self.alpha, self.beta());
        let (n_alpha, n_beta) = (alpha.elementwise_dot(overlap), beta.elementwise_dot(overlap));
        let m = 0.5 * (n_alpha - n_beta);
        // tr(A B) is the elementwise product of A and Bᵀ, and (P^β S)ᵀ = S P^β.
        let shared = (alpha * overlap).elementwise_dot(&(overlap * beta));
        m * (m + 1.0) + n_beta - shared
    }
}

impl PartialEq for Density {
    fn eq(&self, other: &Self) -> bool {
        self.alpha == other.alpha && self.beta() == other.beta()
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_closed_shell() {
        // Two orbitals over three orthonormal functions hold four electrons.
        let occupied = Matrix::from_column_major(3, 2, vec![0.6, 0.0, 0.8, 0.0, 1.0, 0.0]);
        let density = Density::closed_shell(occupied.as_ref());
        let trace = |matrix: &Matrix| (0..3).map(|i| matrix[(i, i)]).sum::<f64>();
        assert!((trace(density.alpha()) - 2.0).abs() < 1e-15);
        assert!((trace(&density.total()) - 4.0).abs() < 1e-15);
        assert!((density.alpha()[(0, 2)] - 0.48).abs() < 1e-15);
        assert!((density.total()[(2, 0)] - 0.96).abs() < 1e-15);
        assert_eq!(Density::from_closed_shell_alpha(density.alpha().clone()), density);
        assert_eq!(density.beta(), density.alpha());
        assert_eq!(density.spin(), Matrix::zeros(3, 3));
        assert_eq!(Density::open_shell(occupied.as_ref(), occupied.as_ref()), density);
    }

    #[test]
    fn test_open_shell() {
        // Two spin-up electrons and one spin-down electron over two orthonormal functions.
        let alpha = Matrix::identity(2);
        let beta = Matrix::from_column_major(2, 1, vec![0.6, 0.8]);
        let density = Density::open_shell(alpha.as_ref(), beta.as_ref());
        assert_eq!(density.alpha(), &alpha);
        let expected = |values: [f64; 4]| Matrix::from_column_major(2, 2, values.to_vec());
        assert_approx_eq!(abs mat => density.beta(), expected([0.36, 0.48, 0.48, 0.64]), 1e-15);
        assert_approx_eq!(abs mat => density.total(), expected([1.36, 0.48, 0.48, 1.64]), 1e-15);
        assert_approx_eq!(abs mat => density.spin(), expected([0.64, -0.48, -0.48, 0.36]), 1e-15);
        assert_ne!(density, Density::closed_shell(alpha.as_ref()));
        assert_eq!(
            Density::from_alpha_beta(density.alpha().clone(), density.beta().clone()),
            density
        );
        // The spin-down orbital lies in the space of the others: a doublet.
        assert_approx_eq!(abs => density.s_squared(&Matrix::identity(2)), 0.75, 1e-15);
    }

    #[test]
    fn test_s_squared() {
        // One electron of each spin in normalised orbitals with overlap s: ⟨S²⟩ = 1 − s², a
        // singlet for equal orbitals, half singlet and half triplet for orthogonal ones.
        let s = 0.3;
        let overlap = Matrix::from_column_major(2, 2, vec![1.0, s, s, 1.0]);
        let first = Matrix::from_column_major(2, 1, vec![1.0, 0.0]);
        let second = Matrix::from_column_major(2, 1, vec![0.0, 1.0]);
        let density = Density::open_shell(first.as_ref(), second.as_ref());
        assert_approx_eq!(abs => density.s_squared(&overlap), 1.0 - s * s, 1e-15);
        assert_approx_eq!(abs => Density::closed_shell(first.as_ref()).s_squared(&overlap), 0.0, 1e-15);
        let none = Matrix::zeros(2, 0);
        let electron = Density::open_shell(first.as_ref(), none.as_ref());
        assert_approx_eq!(abs => electron.s_squared(&overlap), 0.75, 1e-15);
    }
}
