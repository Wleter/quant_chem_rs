//! Sums and multiples of operators.

use std::ops::{
    Add,
    Mul,
};

use qc_matrix::Matrix;
use qc_shell::AoBasis;

use crate::{
    LocalRule,
    Operator,
    Potential,
};

/// The sum of two operators of any kind, written `a + b`.
///
/// The matrices of both are computed one after the other and added, so each keeps its own
/// symmetry.
#[derive(Clone, Debug)]
pub struct OperatorSum<A, B> {
    left: A,
    right: B,
}

/// A multiple of an operator, written `factor * operator`.
#[derive(Clone, Debug)]
pub struct Scaled<O> {
    factor: f64,
    operator: O,
}

impl<A: Operator, B: Operator> Operator for OperatorSum<A, B> {
    fn matrix_over(&self, basis: &AoBasis) -> Matrix {
        self.left.matrix_over(basis) + self.right.matrix_over(basis)
    }
}

impl<O: Operator> Operator for Scaled<O> {
    fn matrix_over(&self, basis: &AoBasis) -> Matrix {
        let n = basis.n_functions();
        let mut matrix = Matrix::zeros(n, n);
        matrix.add_scaled(self.factor, &self.operator.matrix_over(basis));
        matrix
    }
}

/// Implements `operator + other` for an operator type and any other operator.
macro_rules! impl_add {
    ($operator:ty $(, $parameter:ident)*) => {
        impl<$($parameter,)* Other: Operator> Add<Other> for $operator {
            type Output = OperatorSum<Self, Other>;

            fn add(self, other: Other) -> Self::Output {
                OperatorSum {
                    left: self,
                    right: other,
                }
            }
        }
    };
}

impl_add!(LocalRule<F>, F);
impl_add!(Potential);
impl_add!(OperatorSum<A, B>, A, B);
impl_add!(Scaled<O>, O);

/// Implements `factor * operator` for an operator type. [`Potential`] scales its coefficients.
macro_rules! impl_scale {
    ($operator:ty, $($parameter:ident),+) => {
        impl<$($parameter),+> Mul<$operator> for f64 {
            type Output = Scaled<$operator>;

            fn mul(self, operator: $operator) -> Self::Output {
                Scaled {
                    factor: self,
                    operator,
                }
            }
        }
    };
}

impl_scale!(LocalRule<F>, F);
impl_scale!(OperatorSum<A, B>, A, B);
impl_scale!(Scaled<O>, O);
