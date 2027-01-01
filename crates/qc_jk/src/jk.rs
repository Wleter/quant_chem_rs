//! The interface for building Coulomb and exchange matrices.

use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_parallel::Threads;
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
    /// [`basis`](Self::basis), and the returned matrices are symmetric too. What both stand for is
    /// given by [`density_form`](Self::density_form). Passing several
    /// densities at once (e.g. of α and β electrons) lets an implementation go through the
    /// integrals only once.
    ///
    /// # Panics
    ///
    /// Panics if a density is not `N × N`, not symmetric up to rounding errors, or not in the form
    /// [`density_form`](Self::density_form).
    fn build(&mut self, densities: &[MatrixRef<'_>], request: JkRequest) -> Vec<Jk>;

    /// Returns the exchange matrix `K[D]` of each of the antisymmetric matrices `densities`, in the
    /// same order. The exchange matrices are antisymmetric too.
    ///
    /// The density matrix of complex orbitals is Hermitian, `D = X + iY` with a symmetric `X` and
    /// an antisymmetric `Y`, both real. As `K` is linear, `K[D] = K[X] + i K[Y]`, and this is
    /// `K[Y]`. The matrices have the same [`density_form`](Self::density_form) as those of
    /// [`build`](Self::build).
    ///
    /// There is no Coulomb matrix in the form [`DensityForm::Real`], because `Y` doesn't change the
    /// number of electrons at any point. The same is true in the form [`DensityForm::Axial`] for
    /// matrices without elements between functions of different angular momenta. With such elements
    /// there is one, which this doesn't compute.
    ///
    /// # Panics
    ///
    /// Panics if a matrix is not `N × N` or not antisymmetric up to rounding errors.
    fn antisymmetric_exchange(&mut self, densities: &[MatrixRef<'_>]) -> Vec<Matrix>;

    /// Returns what the densities and matrices of [`build`](Self::build) stand for, which is
    /// [`DensityForm::Real`] unless a builder says otherwise.
    fn density_form(&self) -> DensityForm {
        DensityForm::Real
    }

    /// Returns the threads that share the work of [`build`](Self::build), only the calling one
    /// unless a builder says otherwise. They are free between two calls, for other work of the code
    /// that uses the matrices.
    fn threads(&self) -> Threads {
        Threads::serial()
    }
}

/// What the matrices over the basis functions stand for in [`JkBuilder::build`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DensityForm {
    /// The matrices themselves, for real orbitals.
    #[default]
    Real,
    /// Matrices over functions with a definite angular momentum about the axis of a linear
    /// molecule, for orbitals whose radial parts can differ between `m` and `−m`.
    ///
    /// The basis functions that go as `cos(mφ)` and `sin(mφ)` with the azimuth `φ`, written `c` and
    /// `s`, make up the functions `χ_±m = (c ± i s)/√2`. The block of a matrix between the `χ_m` is
    /// stored in the place of that between the `c`, and the block between the `χ_−m` in that
    /// between the `s`. An orbital with the angular momentum `m` thus has the coefficients of its
    /// `χ_m` at the functions `c`, and one with `−m` those of its `χ_−m` at the `s`. The matrices
    /// are real. In general there are also elements between functions with different angular
    /// momenta, but none for a density of orbitals that each have a definite one.
    ///
    /// The overlap matrix and that of an operator with axial symmetry, such as the kinetic energy,
    /// are the same in both forms. So are energies such as `Σ_μν h_μν D_μν`, and Coulomb and
    /// exchange matrices if the blocks of `m` and `−m` are equal.
    Axial,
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
