//! The interface for building Coulomb and exchange matrices.

use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_shell::AoBasis;

/// Builds Coulomb matrices `J` and exchange matrices `K` from density matrices.
///
/// With the electron-repulsion integrals `(μν|λσ)` in chemists' notation,
///
/// - `J[D]_μν = Σ_λσ (μν|λσ) D_λσ`
/// - `K[D]_μν = Σ_λσ (μλ|νσ) D_λσ`
///
/// Both are linear in `D` and contain no further factors. The factors in a Fock matrix depend on
/// what `D` counts and are left to the caller. For densities `P^σ = C^σ_occ C^σ_occᵀ` of the
/// electrons of spin `σ` and their sum `P`, the two-electron part for electrons of spin `σ` is
/// `J[P] − K[P^σ]`.
///
/// The trait is object-safe, so code can work with any implementation as `&mut dyn JkBuilder`.
pub trait JkBuilder {
    /// Returns the basis whose functions the densities and matrices refer to.
    fn basis(&self) -> &AoBasis;

    /// Returns the matrices selected by `request` for each of `densities`, in the same order.
    ///
    /// Densities are symmetric `N × N` matrices over the `N` functions of the
    /// [`basis`](Self::basis), and the returned matrices are symmetric too. Passing several
    /// densities at once (e.g. of α and β electrons) lets an implementation go through the
    /// integrals only once.
    ///
    /// # Panics
    ///
    /// Panics if a density is not `N × N` or not symmetric up to rounding errors.
    fn build(&mut self, densities: &[MatrixRef<'_>], request: JkRequest) -> Vec<Jk>;
}

/// Which matrices [`JkBuilder::build`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JkRequest {
    /// Only the Coulomb matrix.
    J,
    /// Only the exchange matrix.
    K,
    /// Both matrices.
    JK,
}

impl JkRequest {
    /// Returns whether the Coulomb matrix is requested.
    pub fn includes_j(self) -> bool {
        matches!(self, Self::J | Self::JK)
    }

    /// Returns whether the exchange matrix is requested.
    pub fn includes_k(self) -> bool {
        matches!(self, Self::K | Self::JK)
    }
}

/// The Coulomb and exchange matrices of one density, in Eₕ for a dimensionless density.
#[derive(Clone, Debug, PartialEq)]
pub struct Jk {
    /// The Coulomb matrix, `Some` exactly when the request includes it.
    pub j: Option<Matrix>,
    /// The exchange matrix, `Some` exactly when the request includes it.
    pub k: Option<Matrix>,
}
