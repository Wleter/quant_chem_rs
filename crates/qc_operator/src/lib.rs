//! One-electron operators and their matrices over a basis.
//!
//! An [`Operator`] says what its matrix elements `⟨φ_μ|O|φ_ν⟩` are. How they are computed is hidden
//! behind [`OperatorMatrix::matrix`]. There are three kinds, which can be multiplied by numbers and
//! added to each other:
//!
//! - [`LocalRule`]: a closure that combines the one-dimensional integrals of the three directions.
//!   [`overlap`], [`kinetic`] and [`position`] are made this way.
//! - [`Potential`]: a sum of terms [`inverse_distance`], which don't factorise into the three
//!   directions, such as the attraction to the nuclei.
//! - [`CorePotentials`]: the effective core potentials of the atoms of a molecule.
//!
//! All operators are real. Those of momentum and angular momentum are `−i` times the real operators
//! `∇` and `r × ∇`. All quantities are in Hartree atomic units.
//!
//! # Examples
//!
//! ```
//! use qc_operator::{
//!     OperatorMatrix,
//!     Potential,
//!     inverse_distance,
//!     kinetic,
//! };
//! use qc_shell::{
//!     AoBasis,
//!     Shell,
//!     ShellKind,
//! };
//!
//! // The hydrogen atom with one s Gaussian exp(−α r²). The best exponent is α = 8 / 9π, with the
//! // energy −4 / 3π.
//! let pi = std::f64::consts::PI;
//! let nuclei = [(1.0, [0.0; 3])];
//! let s = Shell::new(
//!     [0.0; 3],
//!     0,
//!     ShellKind::Spherical,
//!     vec![8.0 / (9.0 * pi)],
//!     vec![1.0],
//! )?;
//! let basis = AoBasis::new(vec![s]);
//!
//! let attraction: Potential = nuclei
//!     .iter()
//!     .map(|&(charge, position)| -charge * inverse_distance(position))
//!     .sum();
//! let hamiltonian = basis.matrix(&(kinetic() + attraction));
//! assert!((hamiltonian[(0, 0)] + 4.0 / (3.0 * pi)).abs() < 1e-14);
//! # Ok::<(), qc_shell::ShellError>(())
//! ```

mod axis;
mod combination;
mod core_potentials;
mod local_rule;
mod potential;

pub use axis::{
    Axis,
    Order,
};
pub use combination::{
    OperatorSum,
    Scaled,
};
pub use core_potentials::CorePotentials;
pub use local_rule::{
    LocalRule,
    kinetic,
    overlap,
    position,
};
pub use potential::{
    Potential,
    inverse_distance,
    smeared_inverse_distance,
};
use qc_matrix::Matrix;
use qc_shell::AoBasis;

/// A real one-electron operator.
pub trait Operator {
    /// Returns the matrix `⟨φ_μ|O|φ_ν⟩` over the functions of `basis`.
    fn matrix_over(&self, basis: &AoBasis) -> Matrix;
}

/// Matrices of operators as a method of the basis, `basis.matrix(&operator)`.
pub trait OperatorMatrix {
    /// Returns the matrix `⟨φ_μ|O|φ_ν⟩` of `operator` over the basis functions.
    fn matrix(&self, operator: &impl Operator) -> Matrix;
}

impl OperatorMatrix for AoBasis {
    fn matrix(&self, operator: &impl Operator) -> Matrix {
        operator.matrix_over(self)
    }
}

#[cfg(test)]
mod differential;

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests;
