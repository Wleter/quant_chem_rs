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
/// - [`total`](Self::total): all, `P = P^α + P^β`, with `tr(P S) = N`.
///
/// For a closed shell `P^β = P^α`, so `P = 2 C_occ C_occᵀ`.
#[derive(Clone, Debug, PartialEq)]
pub struct Density {
    /// `P^α`, equal to `P^β`.
    alpha: Matrix,
}

impl Density {
    /// Creates the density of doubly occupied orbitals with the given coefficients, one column
    /// per orbital.
    pub fn closed_shell(occupied: MatrixRef<'_>) -> Self {
        Self {
            alpha: occupied * occupied.transpose(),
        }
    }

    /// Creates the density of a closed shell from its symmetric spin-up part `P^α`.
    ///
    /// # Panics
    ///
    /// Panics if `alpha` is not square.
    pub fn from_closed_shell_alpha(alpha: Matrix) -> Self {
        assert_eq!(alpha.nrows(), alpha.ncols(), "a density matrix is square");
        Self { alpha }
    }

    /// Returns the density `P^α` of the spin-up electrons.
    pub fn alpha(&self) -> &Matrix {
        &self.alpha
    }

    /// Returns the density `P = P^α + P^β` of all electrons.
    pub fn total(&self) -> Matrix {
        self.alpha.clone() + &self.alpha
    }
}

#[cfg(test)]
mod tests {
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
    }
}
