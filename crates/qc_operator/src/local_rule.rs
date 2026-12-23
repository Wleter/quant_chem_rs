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

/// An operator given by a closure for its integral between two primitive Gaussians
/// `x^i y^j z^k exp(−α r²)`, which factorise into the three directions.
///
/// The closure gets the one-dimensional integrals of the directions `x, y, z`. The loops over basis
/// functions, primitives and components, and the transformation to spherical functions, are the
/// same for all these operators and happen when the matrix is computed.
///
/// # Examples
///
/// ```
/// use qc_operator::{
///     LocalRule,
///     OperatorMatrix,
///     Order,
/// };
/// use qc_shell::{
///     AoBasis,
///     PairSymmetry,
///     Shell,
///     ShellKind,
/// };
///
/// let p = Shell::new(
///     [0.0, 0.0, 0.5],
///     1,
///     ShellKind::Spherical,
///     vec![0.8],
///     vec![1.0],
/// )?;
/// let basis = AoBasis::new(vec![p]);
///
/// // The z component of r × ∇. It is the derivative with respect to the angle around the z axis,
/// // so it turns p_y (∝ sin φ) into p_x (∝ cos φ).
/// let order = Order {
///     position: 1,
///     derivative: 1,
/// };
/// let rotation = LocalRule::new(order, PairSymmetry::Antisymmetric, |[x, y, z]| {
///     (x.position() * y.derivative() - x.derivative() * y.position()) * z.overlap()
/// });
/// assert!((basis.matrix(&rotation)[(0, 1)] - 1.0).abs() < 1e-14);
/// # Ok::<(), qc_shell::ShellError>(())
/// ```
#[derive(Clone, Debug)]
pub struct LocalRule<F> {
    order: Order,
    symmetry: PairSymmetry,
    element: F,
}

/// Returns the identity, whose matrix is the overlap `⟨φ_μ|φ_ν⟩`.
pub fn overlap() -> LocalRule<impl Fn([Axis<'_>; 3]) -> f64> {
    LocalRule::new(Order::default(), PairSymmetry::Symmetric, |[x, y, z]| {
        x.overlap() * y.overlap() * z.overlap()
    })
}

/// Returns the kinetic energy `−½ ∇²`, in Eₕ.
pub fn kinetic() -> LocalRule<impl Fn([Axis<'_>; 3]) -> f64> {
    let order = Order {
        position: 0,
        derivative: 2,
    };
    LocalRule::new(order, PairSymmetry::Symmetric, |axes| {
        let [x, y, z] = axes.map(Axis::overlap);
        let [d2x, d2y, d2z] = axes.map(|axis| axis.element(0, 2));
        -0.5 * (d2x * y * z + x * d2y * z + x * y * d2z)
    })
}

/// Returns the coordinate `x`, `y` or `z` (`component` 0, 1 or 2) of the electron, in bohr from the
/// origin.
///
/// # Panics
///
/// Panics if `component` is greater than 2.
pub fn position(component: usize) -> LocalRule<impl Fn([Axis<'_>; 3]) -> f64> {
    assert!(component < 3, "a position has the components 0, 1 and 2, got {component}");
    let order = Order {
        position: 1,
        derivative: 0,
    };
    LocalRule::new(order, PairSymmetry::Symmetric, move |axes| {
        let power = |k| usize::from(k == component);
        axes[0].element(power(0), 0) * axes[1].element(power(1), 0) * axes[2].element(power(2), 0)
    })
}

impl<F: Fn([Axis<'_>; 3]) -> f64> LocalRule<F> {
    /// Creates the operator with the integral `element` between two primitives.
    ///
    /// `order` gives the highest powers used in `element`. Computing the matrix panics if `element`
    /// uses higher ones. The `symmetry` is that of the operator's matrix, which holds in every
    /// basis. It is not checked: a wrong one gives a wrong matrix, [`PairSymmetry::General`] is
    /// always right.
    pub fn new(order: Order, symmetry: PairSymmetry, element: F) -> Self {
        Self {
            order,
            symmetry,
            element,
        }
    }

    /// Adds the contracted integrals between the components of `a` and `b` to the row-major
    /// `block`.
    fn add_shell_pair(&self, a: &Shell, b: &Shell, tables: &mut [AxisTable; 3], block: &mut [f64]) {
        let (center_a, center_b) = (a.center(), b.center());
        for (&alpha, &c_a) in a.exponents().iter().zip(a.coefficients()) {
            for (&beta, &c_b) in b.exponents().iter().zip(b.coefficients()) {
                for (k, table) in tables.iter_mut().enumerate() {
                    table.compute(self.order, [a.l(), b.l()], [alpha, beta], [center_a[k], center_b[k]]);
                }
                let mut elements = block.iter_mut();
                for component_a in cartesian_components(a.l()) {
                    // `elements` comes second, so that the end of the components doesn't consume
                    // one.
                    for (component_b, element) in cartesian_components(b.l()).zip(elements.by_ref()) {
                        let axes = std::array::from_fn(|k| tables[k].axis(component_a[k], component_b[k]));
                        *element += c_a * c_b * (self.element)(axes);
                    }
                }
            }
        }
    }
}

impl<F: Fn([Axis<'_>; 3]) -> f64> Operator for LocalRule<F> {
    fn matrix_over(&self, basis: &AoBasis) -> Matrix {
        let mut tables: [AxisTable; 3] = Default::default();
        basis.matrix_from_shell_pairs(self.symmetry, |a, b, block| {
            self.add_shell_pair(a, b, &mut tables, block);
        })
    }
}
