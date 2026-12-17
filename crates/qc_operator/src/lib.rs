//! One-electron operators and their matrices over a basis. **Experimental:** the way operators are
//! written is still being tried out.
//!
//! An [`Operator`] turns into its matrix `⟨φ_μ|O|φ_ν⟩` with [`OperatorMatrix::matrix`]. There are
//! three ways to get one:
//!
//! - [`DifferentialOperator`]: a formula in the coordinates and derivatives. [`kinetic`] and
//!   [`identity`] (the overlap) are made this way.
//! - [`LocalRule`]: a closure that combines the one-dimensional integrals of the three directions.
//! - [`Attraction`]: the potential of nuclei or other charges, which doesn't factorise into the
//!   three directions.
//!
//! All operators are real. Those of momentum and angular momentum are `−i` times a real operator,
//! [`gradient`] and [`position`] `× ∇`. All quantities are in Hartree atomic units.
//!
//! # Examples
//!
//! ```
//! use qc_operator::{
//!     LocalRule,
//!     OperatorMatrix,
//!     Order,
//!     gradient,
//!     kinetic,
//!     position,
//! };
//! use qc_shell::{
//!     AoBasis,
//!     PairSymmetry,
//!     Shell,
//!     ShellKind,
//! };
//!
//! let shell = |l| {
//!     Shell::new(
//!         [0.0, 0.0, 0.5],
//!         l,
//!         ShellKind::Spherical,
//!         vec![0.8],
//!         vec![1.0],
//!     )
//! };
//! let basis = AoBasis::new(vec![shell(0)?, shell(1)?]);
//!
//! // The kinetic energy of a normalised s Gaussian with exponent α is 3α/2.
//! let t = basis.matrix(&kinetic());
//! assert!((t[(0, 0)] - 1.2).abs() < 1e-14);
//!
//! // The z component of r × ∇, as a formula and as a rule. It is the derivative with respect to the
//! // angle around the z axis, so it turns p_y (∝ sin φ) into p_x (∝ cos φ).
//! let [x, y, _] = position();
//! let [dx, dy, _] = gradient();
//! let formula = basis.matrix(&(&x * &dy - &y * &dx));
//! let order = Order {
//!     position: 1,
//!     derivative: 1,
//! };
//! let rule = LocalRule::new(order, PairSymmetry::Antisymmetric, |[x, y, z]| {
//!     (x.position() * y.derivative() - x.derivative() * y.position()) * z.overlap()
//! });
//! assert!((formula[(1, 2)] - 1.0).abs() < 1e-14);
//! assert!((basis.matrix(&rule)[(1, 2)] - 1.0).abs() < 1e-14);
//! # Ok::<(), qc_shell::ShellError>(())
//! ```

mod attraction;
mod axis;
mod differential;
mod separable;

pub use attraction::Attraction;
pub use axis::{
    Axis,
    Order,
};
pub use differential::{
    DifferentialOperator,
    gradient,
    identity,
    kinetic,
    position,
};
use qc_matrix::Matrix;
use qc_shell::AoBasis;
pub use separable::{
    LocalRule,
    SeparableOperator,
};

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
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests;
