//! Integrals over products of two primitive Gaussians in one direction.
//!
//! With `G_i(x) = (x − A)^i exp(−α (x − A)²)` and `G_j(x) = (x − B)^j exp(−β (x − B)²)`, the
//! overlaps `S_ij = ∫ G_i G_j dx` follow from `S_00 = √(π/p) exp(−αβ/p (A − B)²)`, `p = α + β`, by
//! the Obara–Saika recurrences (Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure
//! Theory* (2000), section 9.3.1)
//!
//! ```text
//! S_{i+1,j} = (P − A) S_ij + (i S_{i−1,j} + j S_{i,j−1}) / 2p,
//! S_{i,j+1} = (P − B) S_ij + (i S_{i−1,j} + j S_{i,j−1}) / 2p,    P = (αA + βB)/p.
//! ```
//!
//! Positions and derivatives change the powers only: `x G_i = G_{i+1} + A G_i` and
//! `dG_j/dx = j G_{j−1} − 2β G_{j+1}`.

use std::f64::consts::PI;

/// The highest powers of the coordinate and of the derivative that an operator has in any single
/// direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Order {
    /// Highest power of the coordinate, 1 for `x ∂/∂y`.
    pub position: usize,
    /// Highest derivative, 2 for the Laplacian.
    pub derivative: usize,
}

/// The overlaps `S_ij` of one primitive pair in one direction.
#[derive(Clone, Debug, Default)]
pub(crate) struct AxisTable {
    order: Order,
    /// The bra centre `A`.
    center_a: f64,
    /// The ket exponent `β`.
    beta: f64,
    n_j: usize,
    /// `S_ij` at `i n_j + j`.
    overlaps: Vec<f64>,
}

impl AxisTable {
    /// Computes the overlaps needed for an operator of the given `order` between functions with
    /// powers up to `l_a` and `l_b`, exponents `alpha`, `beta` and centres `a`, `b`.
    pub(crate) fn compute(&mut self, order: Order, [l_a, l_b]: [usize; 2], [alpha, beta]: [f64; 2], [a, b]: [f64; 2]) {
        let (n_i, n_j) = (l_a + order.position + 1, l_b + order.derivative + 1);
        self.order = order;
        self.center_a = a;
        self.beta = beta;
        self.n_j = n_j;
        self.overlaps.clear();
        self.overlaps.resize(n_i * n_j, 0.0);

        let p = alpha + beta;
        let half_inv_p = 0.5 / p;
        let (pa, pb) = (beta * (b - a) / p, alpha * (a - b) / p);
        let s = &mut self.overlaps;
        s[0] = (PI / p).sqrt() * (-alpha * beta / p * (a - b) * (a - b)).exp();
        for j in 1..n_j {
            let lower = if j > 1 { (j - 1) as f64 * s[j - 2] } else { 0.0 };
            s[j] = pb * s[j - 1] + half_inv_p * lower;
        }
        for i in 1..n_i {
            for j in 0..n_j {
                let mut lower = 0.0;
                if i > 1 {
                    lower += (i - 1) as f64 * s[(i - 2) * n_j + j];
                }
                if j > 0 {
                    lower += j as f64 * s[(i - 1) * n_j + j - 1];
                }
                s[i * n_j + j] = pa * s[(i - 1) * n_j + j] + half_inv_p * lower;
            }
        }
    }

    /// Returns the integrals between the powers `i` and `j`.
    pub(crate) fn axis(&self, i: usize, j: usize) -> Axis<'_> {
        Axis { table: self, i, j }
    }

    /// Returns `∫ G_i x^n (d/dx)^m G_j dx`.
    fn element(&self, i: usize, j: usize, n: usize, m: usize) -> f64 {
        if m > 0 {
            let lower = if j > 0 {
                j as f64 * self.element(i, j - 1, n, m - 1)
            } else {
                0.0
            };
            lower - 2.0 * self.beta * self.element(i, j + 1, n, m - 1)
        } else if n > 0 {
            self.element(i + 1, j, n - 1, 0) + self.center_a * self.element(i, j, n - 1, 0)
        } else {
            self.overlaps[i * self.n_j + j]
        }
    }
}

/// The integrals `⟨a|x^n (d/dx)^m|b⟩` in one direction, between the factors `a` and `b` that two
/// primitive basis functions have in this direction.
///
/// The coordinate `x` is measured from the origin, and derivatives act on the ket before the
/// coordinate multiplies.
#[derive(Clone, Copy, Debug)]
pub struct Axis<'a> {
    table: &'a AxisTable,
    i: usize,
    j: usize,
}

impl Axis<'_> {
    /// Returns the overlap `⟨a|b⟩`, the factor of a direction in which the operator doesn't act.
    pub fn overlap(self) -> f64 {
        self.element(0, 0)
    }

    /// Returns `⟨a|x|b⟩`.
    pub fn position(self) -> f64 {
        self.element(1, 0)
    }

    /// Returns `⟨a|d/dx|b⟩`.
    pub fn derivative(self) -> f64 {
        self.element(0, 1)
    }

    /// Returns `⟨a|x^position (d/dx)^derivative|b⟩`.
    ///
    /// # Panics
    ///
    /// Panics if a power exceeds the [`Order`] of the operator.
    pub fn element(self, position: usize, derivative: usize) -> f64 {
        let order = self.table.order;
        assert!(
            position <= order.position && derivative <= order.derivative,
            "x^{position} (d/dx)^{derivative} exceeds the declared {order:?} of the operator"
        );
        self.table.element(self.i, self.j, position, derivative)
    }
}
