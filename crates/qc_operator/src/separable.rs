//! Operators whose integrals are sums of products of one-dimensional integrals.

use qc_matrix::Matrix;
use qc_shell::{
    AoBasis,
    PairSymmetry,
    Shell,
    cartesian_components,
};

use crate::axis::AxisTable;
use crate::{
    Axis,
    Operator,
    Order,
};

/// An operator given by its integral between two primitive Gaussians `x^i y^j z^k exp(−α r²)`,
/// which factorise into the three directions.
///
/// The loops over basis functions, primitives and components, and the transformation to spherical
/// functions, are the same for all these operators and come with the [`Operator`] implementation.
pub trait SeparableOperator {
    /// Returns the highest powers used in [`element`](Self::element).
    fn order(&self) -> Order;

    /// Returns the symmetry of the operator's matrix, which holds in every basis.
    fn symmetry(&self) -> PairSymmetry;

    /// Returns the integral between two primitives from the integrals in the directions `x, y, z`.
    fn element(&self, axes: [Axis<'_>; 3]) -> f64;
}

impl<O: SeparableOperator> Operator for O {
    fn matrix_over(&self, basis: &AoBasis) -> Matrix {
        let mut tables: [AxisTable; 3] = Default::default();
        basis.matrix_from_shell_pairs(self.symmetry(), |a, b, block| {
            add_shell_pair(self, a, b, &mut tables, block);
        })
    }
}

/// Adds the contracted integrals between the components of `a` and `b` to the row-major `block`.
fn add_shell_pair(operator: &impl SeparableOperator, a: &Shell, b: &Shell, tables: &mut [AxisTable; 3], block: &mut [f64]) {
    let order = operator.order();
    let (center_a, center_b) = (a.center(), b.center());
    for (&alpha, &c_a) in a.exponents().iter().zip(a.coefficients()) {
        for (&beta, &c_b) in b.exponents().iter().zip(b.coefficients()) {
            for (k, table) in tables.iter_mut().enumerate() {
                table.compute(order, [a.l(), b.l()], [alpha, beta], [center_a[k], center_b[k]]);
            }
            let mut elements = block.iter_mut();
            for component_a in cartesian_components(a.l()) {
                // `elements` comes second, so that the end of the components doesn't consume one.
                for (component_b, element) in cartesian_components(b.l()).zip(elements.by_ref()) {
                    let axes = std::array::from_fn(|k| tables[k].axis(component_a[k], component_b[k]));
                    *element += c_a * c_b * operator.element(axes);
                }
            }
        }
    }
}

/// A [`SeparableOperator`] given by a closure.
///
/// See the [crate] documentation for an example.
#[derive(Clone, Debug)]
pub struct LocalRule<F> {
    order: Order,
    symmetry: PairSymmetry,
    element: F,
}

impl<F: Fn([Axis<'_>; 3]) -> f64> LocalRule<F> {
    /// Creates the operator with the integral `element` between two primitives.
    ///
    /// Building the matrix panics if `element` uses powers above `order`. The `symmetry` is not
    /// checked: a wrong one gives a wrong matrix, [`PairSymmetry::General`] is always right.
    pub fn new(order: Order, symmetry: PairSymmetry, element: F) -> Self {
        Self {
            order,
            symmetry,
            element,
        }
    }
}

impl<F: Fn([Axis<'_>; 3]) -> f64> SeparableOperator for LocalRule<F> {
    fn order(&self) -> Order {
        self.order
    }

    fn symmetry(&self) -> PairSymmetry {
        self.symmetry
    }

    fn element(&self, axes: [Axis<'_>; 3]) -> f64 {
        (self.element)(axes)
    }
}
