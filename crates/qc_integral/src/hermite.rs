//! Hermite Gaussians: expansion coefficients `E_t^{ij}` of products of one-dimensional Cartesian
//! Gaussians ([`HermiteE`]) and Hermite Coulomb integrals `R_{tuv}` ([`HermiteCoulomb`]).
//!
//! For two primitives with exponents `a`, `b` on centres `A_x`, `B_x`, the product
//!
//! ```text
//! (x − A_x)^i exp(−a (x − A_x)²) · (x − B_x)^j exp(−b (x − B_x)²)
//!     = Σ_{t=0}^{i+j} E_t^{ij} Λ_t(x),    Λ_t(x) = (∂/∂P_x)^t exp(−p (x − P_x)²),
//! ```
//!
//! with `p = a + b` and `P_x = (a A_x + b B_x) / p`, expands in Hermite Gaussians `Λ_t`. Only
//! `Λ_0` has a non-zero integral, `∫ Λ_0 dx = √(π / p)`, so the one-dimensional overlap is
//! `E_0^{ij} √(π / p)`. The coefficients follow from `E_0^{00} = exp(−μ X_AB²)` with
//! `μ = a b / p`, `X_AB = A_x − B_x`, and the recurrences
//!
//! ```text
//! E_t^{i+1,j} = E_{t−1}^{ij} / (2p) + X_PA E_t^{ij} + (t + 1) E_{t+1}^{ij},
//! E_t^{i,j+1} = E_{t−1}^{ij} / (2p) + X_PB E_t^{ij} + (t + 1) E_{t+1}^{ij},
//! ```
//!
//! where `X_PA = P_x − A_x = −b X_AB / p`, `X_PB = P_x − B_x = a X_AB / p`, and `E_t^{ij} = 0`
//! for `t < 0` or `t > i + j`.
//!
//! The Coulomb integral of a three-dimensional Hermite Gaussian `Λ_{tuv} = Λ_t Λ_u Λ_v` with a
//! point `C` is
//!
//! ```text
//! ∫ Λ_{tuv}(r) / |r − C| d³r = (2π / p) R_{tuv},
//! R_{tuv} = (∂/∂P_x)^t (∂/∂P_y)^u (∂/∂P_z)^v F_0(p |P − C|²),
//! ```
//!
//! with the Boys function `F_0`. The derivatives follow from the auxiliary integrals
//! `R^n_{000} = (−2p)^n F_n(p |P − C|²)` and the recurrences
//!
//! ```text
//! R^n_{t+1,u,v} = t R^{n+1}_{t−1,u,v} + X_PC R^{n+1}_{tuv},
//! R^n_{t,u+1,v} = u R^{n+1}_{t,u−1,v} + Y_PC R^{n+1}_{tuv},
//! R^n_{t,u,v+1} = v R^{n+1}_{t,u,v−1} + Z_PC R^{n+1}_{tuv},
//! ```
//!
//! with `X_PC = P_x − C_x` etc. and `R_{tuv} = R^0_{tuv}`.
//!
//! See Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory* (2000), chapter 9.

/// Table of the coefficients `E_t^{ij}` for `i ≤ i_max`, `j ≤ j_max`, all `t`, for one
/// primitive pair and one Cartesian direction.
///
/// The buffer is kept between calls of [`HermiteE::compute`], so reusing one table for many
/// primitive pairs does not allocate once it has grown to the largest size needed.
#[derive(Clone, Debug, Default)]
pub(crate) struct HermiteE {
    j_max: usize,
    t_len: usize,
    /// `E_t^{ij}` at `(i (j_max + 1) + j) t_len + t`, with `t_len = i_max + j_max + 1`. Entries
    /// with `t > i + j` are zero.
    values: Vec<f64>,
}

impl HermiteE {
    /// Fills the table for `i ≤ i_max`, `j ≤ j_max`, exponents `a`, `b` and the centre
    /// separation `x_ab = A_x − B_x` (bohr).
    pub(crate) fn compute(&mut self, i_max: usize, j_max: usize, a: f64, b: f64, x_ab: f64) {
        let t_len = i_max + j_max + 1;
        self.j_max = j_max;
        self.t_len = t_len;
        self.values.clear();
        self.values.resize((i_max + 1) * (j_max + 1) * t_len, 0.0);

        let p = a + b;
        let half_inv_p = 0.5 / p;
        let x_pa = -b * x_ab / p;
        let x_pb = a * x_ab / p;
        self.values[0] = (-a * b / p * x_ab * x_ab).exp();

        // Raise i along j = 0, then raise j for every i. Each step reads the finished row
        // `source` and writes the row `target`, which is still all zero.
        for i in 0..i_max {
            self.raise(self.index(i, 0), self.index(i + 1, 0), i, half_inv_p, x_pa);
        }
        for i in 0..=i_max {
            for j in 0..j_max {
                self.raise(self.index(i, j), self.index(i, j + 1), i + j, half_inv_p, x_pb);
            }
        }
    }

    /// Returns `E_t^{ij}`.
    ///
    /// The indices must lie within the bounds of the last [`HermiteE::compute`] call. `t` may
    /// exceed `i + j` (the value is then zero).
    #[inline]
    pub(crate) fn get(&self, i: usize, j: usize, t: usize) -> f64 {
        debug_assert!(j <= self.j_max && t < self.t_len);
        self.values[self.index(i, j) + t]
    }

    fn index(&self, i: usize, j: usize) -> usize {
        (i * (self.j_max + 1) + j) * self.t_len
    }

    /// Writes the row `E^{n+1}` starting at `target` from the row `E^n` at `source`, where `n`
    /// is the total power `i + j` of the source row and `x` is `X_PA` or `X_PB`.
    fn raise(&mut self, source: usize, target: usize, n: usize, half_inv_p: f64, x: f64) {
        for t in 0..=n + 1 {
            let lower = if t > 0 { self.values[source + t - 1] } else { 0.0 };
            let same = if t <= n { self.values[source + t] } else { 0.0 };
            let upper = if t < n { self.values[source + t + 1] } else { 0.0 };
            self.values[target + t] = half_inv_p * lower + x * same + (t + 1) as f64 * upper;
        }
    }
}

/// Table of the Hermite Coulomb integrals `R_{tuv}` for `t + u + v ≤ n_max`, for one Gaussian
/// exponent `p` and one separation `P − C`.
///
/// The buffer is kept between calls of [`HermiteCoulomb::compute`], so reusing one table does
/// not allocate once it has grown to the largest size needed.
#[derive(Clone, Debug, Default)]
pub(crate) struct HermiteCoulomb {
    dim: usize,
    /// `R^n_{tuv}` at `((n dim + t) dim + u) dim + v` with `dim = n_max + 1`. Entries with
    /// `t + u + v > n_max − n` are zero. The `n = 0` block, the first `dim³` entries, holds the
    /// final `R_{tuv}`.
    values: Vec<f64>,
}

impl HermiteCoulomb {
    /// Fills the table for `t + u + v ≤ n_max` with `n_max = boys.len() − 1`, the exponent `p`
    /// and `pc = P − C` (bohr).
    ///
    /// `boys` must hold `F_0(T), …, F_{n_max}(T)` at `T = p |P − C|²`.
    pub(crate) fn compute(&mut self, p: f64, pc: [f64; 3], boys: &[f64]) {
        let n_max = boys.len() - 1;
        let dim = n_max + 1;
        self.dim = dim;
        self.values.clear();
        self.values.resize(dim.pow(4), 0.0);

        let mut power = 1.0;
        for (n, &f) in boys.iter().enumerate() {
            let index = self.index(n, 0, 0, 0);
            self.values[index] = power * f;
            power *= -2.0 * p;
        }

        // Level n needs t + u + v ≤ n_max − n and reads level n + 1 one order lower. Every
        // index is raised in the first direction with a non-zero power, so each entry has
        // exactly one recurrence.
        for n in (0..n_max).rev() {
            let order = n_max - n;
            for t in 0..=order {
                for u in 0..=order - t {
                    for v in 0..=order - t - u {
                        let value = if t > 0 {
                            self.raised(n, [t, u, v], 0, pc[0])
                        } else if u > 0 {
                            self.raised(n, [t, u, v], 1, pc[1])
                        } else if v > 0 {
                            self.raised(n, [t, u, v], 2, pc[2])
                        } else {
                            continue;
                        };
                        let index = self.index(n, t, u, v);
                        self.values[index] = value;
                    }
                }
            }
        }
    }

    /// Returns the `R_{tuv}` block, `R_{tuv}` at `(t dim + u) dim + v` with `dim = n_max + 1`.
    pub(crate) fn values(&self) -> &[f64] {
        &self.values[..self.dim.pow(3)]
    }

    fn index(&self, n: usize, t: usize, u: usize, v: usize) -> usize {
        ((n * self.dim + t) * self.dim + u) * self.dim + v
    }

    /// Returns `R^n_{tuv}` from level `n + 1` by the recurrence lowering index `k` of `tuv`
    /// (which must be positive), with `x = P_k − C_k`.
    fn raised(&self, n: usize, tuv: [usize; 3], k: usize, x: f64) -> f64 {
        let mut lower = tuv;
        lower[k] -= 1;
        let mut value = x * self.values[self.index(n + 1, lower[0], lower[1], lower[2])];
        if lower[k] > 0 {
            let mut lowest = lower;
            lowest[k] -= 1;
            value += lower[k] as f64 * self.values[self.index(n + 1, lowest[0], lowest[1], lowest[2])];
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    /// Returns `∫ (x − x_a)^i (x − x_b)^j exp(−a (x − x_a)² − b (x − x_b)²) dx` by quadrature,
    /// independent of the recurrences.
    fn overlap_by_quadrature(i: usize, j: usize, a: f64, b: f64, x_a: f64, x_b: f64) -> f64 {
        // The trapezoidal rule converges exponentially for smooth integrands that decay to
        // zero at both ends, as these do on [−15, 15] for the exponents used here.
        let (start, end, n) = (-15.0, 15.0, 3000);
        let h = (end - start) / n as f64;
        (0..=n)
            .map(|k| {
                let x = start + k as f64 * h;
                let weight = if k == 0 || k == n { 0.5 } else { 1.0 };
                weight
                    * (x - x_a).powi(i as i32)
                    * (x - x_b).powi(j as i32)
                    * (-a * (x - x_a).powi(2) - b * (x - x_b).powi(2)).exp()
            })
            .sum::<f64>()
            * h
    }

    #[test]
    fn test_hermite_e_overlap_vs_quadrature() {
        let mut e = HermiteE::default();
        for (a, b, x_a, x_b) in [(0.8, 1.3, 0.4, -0.7), (2.0, 0.3, 0.0, 0.0), (0.5, 0.5, -1.1, 0.9)] {
            e.compute(4, 6, a, b, x_a - x_b);
            let p: f64 = a + b;
            for i in 0..=4 {
                for j in 0..=6 {
                    let overlap = e.get(i, j, 0) * (std::f64::consts::PI / p).sqrt();
                    let expected = overlap_by_quadrature(i, j, a, b, x_a, x_b);
                    assert_approx_eq!(overlap, expected, 1e-12, "a = {a}, b = {b}, i = {i}, j = {j}");
                }
            }
        }
    }

    #[test]
    fn test_hermite_e_first_moment() {
        // `∫ x Λ_t dx` is `P_x √(π/p)` for t = 0, `√(π/p)` for t = 1 and 0 otherwise, so the
        // first moment of the product is `(E_0 P_x + E_1) √(π/p)`.
        let (a, b, x_a, x_b) = (0.9, 1.6, 0.3, -0.5);
        let p: f64 = a + b;
        let x_p = (a * x_a + b * x_b) / p;
        let mut e = HermiteE::default();
        e.compute(3, 3, a, b, x_a - x_b);
        for i in 0..=3 {
            for j in 0..=3 {
                let moment = (e.get(i, j, 0) * x_p + e.get(i, j, 1)) * (std::f64::consts::PI / p).sqrt();
                // x (x − B)^j = (x − B)^{j+1} + B (x − B)^j
                let expected =
                    overlap_by_quadrature(i, j + 1, a, b, x_a, x_b) + x_b * overlap_by_quadrature(i, j, a, b, x_a, x_b);
                assert_approx_eq!(moment, expected, 1e-12, "i = {i}, j = {j}");
            }
        }
    }

    #[test]
    fn test_hermite_e_highest_coefficient_and_zeros() {
        // The top coefficient is `E_{i+j}^{ij} = E_0^{00} / (2p)^{i+j}`; above it all vanish.
        let (a, b, x_ab) = (1.2, 0.7, 0.8);
        let p = a + b;
        let mut e = HermiteE::default();
        e.compute(3, 4, a, b, x_ab);
        for i in 0..=3 {
            for j in 0..=4 {
                let expected = e.get(0, 0, 0) / (2.0 * p).powi((i + j) as i32);
                assert_approx_eq!(e.get(i, j, i + j), expected, 1e-14, "i = {i}, j = {j}");
                for t in i + j + 1..8 {
                    assert_eq!(e.get(i, j, t), 0.0, "i = {i}, j = {j}, t = {t}");
                }
            }
        }
    }

    #[test]
    fn test_hermite_e_reuse_with_smaller_size() {
        let mut large = HermiteE::default();
        large.compute(4, 4, 1.0, 2.0, 0.5);
        large.compute(1, 2, 0.6, 0.4, -0.3);
        let mut fresh = HermiteE::default();
        fresh.compute(1, 2, 0.6, 0.4, -0.3);
        for i in 0..=1 {
            for j in 0..=2 {
                for t in 0..=3 {
                    assert_eq!(large.get(i, j, t), fresh.get(i, j, t));
                }
            }
        }
    }

    #[test]
    fn test_hermite_coulomb_explicit_derivatives() {
        // Derivatives of F_0(p r²) by the chain rule with dF_n/dT = −F_{n+1}, written with
        // q = −2p. All directions and mixed derivatives up to third order.
        let p = 1.3;
        let [x, y, z] = [0.4, -0.7, 0.25];
        let mut f = [0.0; 4];
        crate::boys::boys_reference(p * (x * x + y * y + z * z), &mut f);
        let q = -2.0 * p;
        let mut r = HermiteCoulomb::default();
        r.compute(p, [x, y, z], &f);
        let dim = f.len();
        assert_eq!(r.values().len(), dim.pow(3));
        let get = |t: usize, u: usize, v: usize| r.values()[(t * dim + u) * dim + v];

        let cases = [
            ([0, 0, 0], f[0]),
            ([1, 0, 0], x * q * f[1]),
            ([0, 1, 0], y * q * f[1]),
            ([0, 0, 1], z * q * f[1]),
            ([2, 0, 0], q * f[1] + x * x * q * q * f[2]),
            ([0, 2, 0], q * f[1] + y * y * q * q * f[2]),
            ([0, 0, 2], q * f[1] + z * z * q * q * f[2]),
            ([1, 1, 0], x * y * q * q * f[2]),
            ([1, 0, 1], x * z * q * q * f[2]),
            ([0, 1, 1], y * z * q * q * f[2]),
            ([3, 0, 0], 3.0 * x * q * q * f[2] + x.powi(3) * q.powi(3) * f[3]),
            ([0, 0, 3], 3.0 * z * q * q * f[2] + z.powi(3) * q.powi(3) * f[3]),
            ([2, 1, 0], y * q * q * f[2] + x * x * y * q.powi(3) * f[3]),
            ([0, 1, 2], y * q * q * f[2] + z * z * y * q.powi(3) * f[3]),
            ([1, 1, 1], x * y * z * q.powi(3) * f[3]),
        ];
        for ([t, u, v], expected) in cases {
            assert_approx_eq!(get(t, u, v), expected, 1e-14, "R_{t}{u}{v}");
        }
    }

    #[test]
    fn test_hermite_coulomb_reuse_with_smaller_size() {
        let mut f_large = [0.0; 7];
        crate::boys::boys_reference(2.0, &mut f_large);
        let mut f_small = [0.0; 3];
        crate::boys::boys_reference(0.6, &mut f_small);

        let mut reused = HermiteCoulomb::default();
        reused.compute(1.0, [0.5, 0.3, -1.2], &f_large);
        reused.compute(0.8, [0.2, -0.4, 0.6], &f_small);
        let mut fresh = HermiteCoulomb::default();
        fresh.compute(0.8, [0.2, -0.4, 0.6], &f_small);
        assert_eq!(reused.values().len(), 27);
        assert_eq!(reused.values(), fresh.values());
    }
}
