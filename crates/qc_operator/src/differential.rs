//! Operators written as formulas in the coordinates and derivatives, to check local rules.
//!
//! The order and the symmetry, which a [`LocalRule`] has to declare, follow from the formula.

use std::collections::BTreeMap;
use std::ops::{
    Add,
    Mul,
    Neg,
    Sub,
};

use qc_shell::PairSymmetry;

use crate::{
    Axis,
    LocalRule,
    Order,
};

/// A polynomial in the coordinates `x, y, z` and the derivatives `∂/∂x, ∂/∂y, ∂/∂z`.
///
/// Built from [`position`], [`gradient`] and [`identity`] with `+`, `−`, `*` and numbers. Products
/// are products of operators, so their order matters: `∂/∂x x = x ∂/∂x + 1`. The order of the
/// integrals and the symmetry of the matrix follow from the formula.
///
/// Two operators are equal if they are the same polynomial, however it was written. The
/// coefficients are compared exactly, so rounding errors can make operators differ that are equal
/// on paper.
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialOperator {
    /// Coefficients of `x^n (∂/∂x)^m · y^… · z^…`, coordinates left of the derivatives in each
    /// direction. Never zero.
    terms: BTreeMap<[Power; 3], f64>,
}

/// The factor `x^position (d/dx)^derivative` of one direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Power {
    position: usize,
    derivative: usize,
}

/// Returns the identity, whose matrix is the overlap matrix.
pub fn identity() -> DifferentialOperator {
    DifferentialOperator::monomial([Power::default(); 3])
}

/// Returns the coordinates `[x, y, z]` with respect to the origin, in bohr.
pub fn position() -> [DifferentialOperator; 3] {
    along_each_axis(Power {
        position: 1,
        derivative: 0,
    })
}

/// Returns the derivatives `[∂/∂x, ∂/∂y, ∂/∂z]`.
pub fn gradient() -> [DifferentialOperator; 3] {
    along_each_axis(Power {
        position: 0,
        derivative: 1,
    })
}

/// Returns the kinetic energy `−½ ∇²`.
pub fn kinetic() -> DifferentialOperator {
    let [dx, dy, dz] = gradient();
    -0.5 * (&dx * &dx + &dy * &dy + &dz * &dz)
}

/// Returns the three operators with `power` in one direction.
fn along_each_axis(power: Power) -> [DifferentialOperator; 3] {
    std::array::from_fn(|axis| {
        let mut powers = [Power::default(); 3];
        powers[axis] = power;
        DifferentialOperator::monomial(powers)
    })
}

impl DifferentialOperator {
    fn monomial(powers: [Power; 3]) -> Self {
        Self {
            terms: BTreeMap::from([(powers, 1.0)]),
        }
    }

    /// Returns the sum of the given terms.
    fn from_terms(terms: impl IntoIterator<Item = ([Power; 3], f64)>) -> Self {
        let mut sum = BTreeMap::new();
        for (powers, coefficient) in terms {
            *sum.entry(powers).or_insert(0.0) += coefficient;
        }
        sum.retain(|_, coefficient| *coefficient != 0.0);
        Self { terms: sum }
    }

    /// Returns the adjoint operator `O†`, defined by `⟨O† f|g⟩ = ⟨f|O g⟩`.
    ///
    /// The coordinates are their own adjoints, the derivatives change sign, and products are
    /// reversed.
    pub fn adjoint(&self) -> Self {
        let terms = self.terms.iter().flat_map(|(powers, &coefficient)| {
            let derivatives = powers.map(|power| Power { position: 0, ..power });
            let positions = powers.map(|power| Power { derivative: 0, ..power });
            let order: usize = powers.iter().map(|power| power.derivative).sum();
            let sign = if order.is_multiple_of(2) { 1.0 } else { -1.0 };
            let reversed = &Self::monomial(derivatives) * &Self::monomial(positions);
            (sign * coefficient * reversed).terms
        });
        Self::from_terms(terms)
    }

    /// Returns the highest powers in the formula.
    pub fn order(&self) -> Order {
        let powers = || self.terms.keys().flatten();
        Order {
            position: powers().map(|power| power.position).max().unwrap_or(0),
            derivative: powers().map(|power| power.derivative).max().unwrap_or(0),
        }
    }

    /// Returns the symmetry of the matrix, found by comparing the operator with its adjoint.
    pub fn symmetry(&self) -> PairSymmetry {
        let adjoint = self.adjoint();
        if adjoint == *self {
            PairSymmetry::Symmetric
        } else if -adjoint == *self {
            PairSymmetry::Antisymmetric
        } else {
            PairSymmetry::General
        }
    }

    /// Returns the operator as a local rule.
    pub fn rule(&self) -> LocalRule<impl Fn([Axis<'_>; 3]) -> f64> {
        self.rule_with_symmetry(self.symmetry())
    }

    /// Returns the operator as a local rule that declares `symmetry`.
    pub fn rule_with_symmetry(&self, symmetry: PairSymmetry) -> LocalRule<impl Fn([Axis<'_>; 3]) -> f64> {
        LocalRule::new(self.order(), symmetry, |axes| self.element(axes))
    }

    /// Returns the integral between two primitives.
    fn element(&self, axes: [Axis<'_>; 3]) -> f64 {
        let terms = self.terms.iter().map(|(powers, coefficient)| {
            let factors = axes.iter().zip(powers);
            coefficient
                * factors
                    .map(|(axis, p)| axis.element(p.position, p.derivative))
                    .product::<f64>()
        });
        terms.sum()
    }
}

impl Power {
    /// Returns the terms of the product `self · other` of operators of one direction, from
    /// `(d/dx)^b x^c = Σ_k k! C(b, k) C(c, k) x^{c−k} (d/dx)^{b−k}`.
    fn product(self, other: Self) -> impl Iterator<Item = (Self, f64)> {
        let (b, c) = (self.derivative, other.position);
        let mut coefficient = 1.0;
        (0..=b.min(c)).map(move |k| {
            let term = Self {
                position: self.position + c - k,
                derivative: b - k + other.derivative,
            };
            let current = coefficient;
            coefficient *= ((b - k) * (c - k)) as f64 / (k + 1) as f64;
            (term, current)
        })
    }
}

impl Add for DifferentialOperator {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::from_terms(self.terms.into_iter().chain(other.terms))
    }
}

impl Sub for DifferentialOperator {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Neg for DifferentialOperator {
    type Output = Self;

    fn neg(self) -> Self {
        -1.0 * self
    }
}

impl Mul<DifferentialOperator> for f64 {
    type Output = DifferentialOperator;

    fn mul(self, operator: DifferentialOperator) -> DifferentialOperator {
        DifferentialOperator::from_terms(operator.terms.into_iter().map(|(powers, c)| (powers, self * c)))
    }
}

impl Mul for &DifferentialOperator {
    type Output = DifferentialOperator;

    fn mul(self, other: Self) -> DifferentialOperator {
        let mut terms = Vec::new();
        for (left, c_left) in &self.terms {
            for (right, c_right) in &other.terms {
                for (x, c_x) in left[0].product(right[0]) {
                    for (y, c_y) in left[1].product(right[1]) {
                        for (z, c_z) in left[2].product(right[2]) {
                            terms.push(([x, y, z], c_left * c_right * c_x * c_y * c_z));
                        }
                    }
                }
            }
        }
        DifferentialOperator::from_terms(terms)
    }
}

impl Mul for DifferentialOperator {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        &self * &other
    }
}
