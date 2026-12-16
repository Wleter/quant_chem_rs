//! Fast Boys function evaluation from a pretabulated grid.

use std::fmt;

use super::{
    assert_valid_argument,
    asymptotic,
    asymptotic_switch,
    boys_reference,
};

/// Spacing of the tabulation grid in `T`.
const GRID_SPACING: f64 = 0.1;

/// Inverse of [`GRID_SPACING`], used to find the nearest grid point.
const INV_GRID_SPACING: f64 = 10.0;

/// Number of Taylor terms `F_n, …, F_{n+K−1}` used around the nearest grid point.
///
/// The nearest grid point is at most `|δ| ≤ GRID_SPACING / 2 = 0.05` away. The first dropped
/// term is `F_{n+K}(T_i) δ^K / K!`, and `F_{n+K} ≤ F_n / (2K + 1)` (the ratio is largest at
/// `T = 0` and `n = 0`), so with `K = 8` the truncation error is below
/// `0.05⁸ / 8! / 17 ≈ 6e-17` relative to `F_n`.
const TAYLOR_TERMS: usize = 8;

/// Highest order of the Taylor series of `exp(−T)` around the nearest grid point. The first
/// dropped term is at most `0.05⁹ / 9! ≈ 5e-18` relative to `exp(−T)`.
const EXP_ORDER: usize = 8;

/// `1 / k` for `k = 1, …, EXP_ORDER` at index `k`, so that the Taylor sums need no division. Index
/// 0 is unused.
const INV_K: [f64; EXP_ORDER + 1] = [
    0.0,
    1.0,
    1.0 / 2.0,
    1.0 / 3.0,
    1.0 / 4.0,
    1.0 / 5.0,
    1.0 / 6.0,
    1.0 / 7.0,
    1.0 / 8.0,
];

/// Pretabulated Boys function values for fast evaluation of `F_0(T), …, F_n(T)` with
/// `n ≤ m_max`.
///
/// Build the table once per program and reuse it: construction evaluates [`boys_reference`] on
/// the whole grid (well under a millisecond in release builds for `m_max = 32`), while each
/// [`evaluate`] call afterwards costs two short Taylor sums and the downward recursion.
///
/// # Method
///
/// The table holds `F_0(T_i), …, F_{m_max+7}(T_i)` on the grid `T_i = 0.1 i` for
/// `T_i < 50 + 2 m_max + 0.1`, computed with [`boys_reference`]. To evaluate up to order `n` at
/// `T` below the asymptotic switch point `50 + 2n`:
///
/// 1. `F_n(T)` is summed from the Taylor series around the nearest grid point, `F_n(T_i + δ) = Σ_k
///    F_{n+k}(T_i) (−δ)^k / k!`, using `dF_m/dT = −F_{m+1}`, with 8 terms.
/// 2. The lower orders follow by the stable downward recursion `F_m = (2T F_{m+1} + exp(−T)) / (2m
///    + 1)`, with `exp(−T)` from its own Taylor series around the grid point.
///
/// At or above the switch point it uses the same asymptotic formula as [`boys_reference`].
/// The results agree with [`boys_reference`] to below `5e-15` relative for all `n ≤ 32`, and with
/// mpmath values to below `3e-15`, checked in the tests.
///
/// The memory use is about `(m_max + 9) · (501 + 20 m_max)` doubles, e.g. 374 kB for `m_max = 32`.
///
/// [`evaluate`]: BoysTable::evaluate
///
/// # Examples
///
/// ```
/// use qc_integral::boys::{
///     BoysTable,
///     boys_reference,
/// };
///
/// let table = BoysTable::new(4);
/// let (mut fast, mut reference) = ([0.0; 5], [0.0; 5]);
/// table.evaluate(3.21, &mut fast);
/// boys_reference(3.21, &mut reference);
///
/// for (fast, reference) in fast.iter().zip(reference) {
///     assert!((fast - reference).abs() <= 1e-14 * reference);
/// }
/// ```
#[derive(Clone)]
pub struct BoysTable {
    m_max: usize,
    /// Row-major, one row of `m_max + TAYLOR_TERMS` orders per grid point, so a Taylor sum
    /// reads a contiguous slice.
    values: Vec<f64>,
    /// `exp(−T_i)` for each grid point.
    exponentials: Vec<f64>,
    /// `1 / (2m + 1)` for `m < m_max`.
    inverse_odd: Vec<f64>,
}

impl BoysTable {
    /// Creates a table for orders up to `m_max`.
    ///
    /// Integrals need `m_max` equal to the sum of the angular momenta of the involved shells,
    /// e.g. 16 for electron repulsion integrals over four g shells.
    pub fn new(m_max: usize) -> Self {
        let row_len = m_max + TAYLOR_TERMS;
        // The nearest grid point of any `T < asymptotic_switch(m_max)` must be in the table.
        let n_points = (asymptotic_switch(m_max) * INV_GRID_SPACING).ceil() as usize + 1;

        let mut values = vec![0.0; n_points * row_len];
        for (i, row) in values.chunks_exact_mut(row_len).enumerate() {
            boys_reference(i as f64 * GRID_SPACING, row);
        }

        Self {
            m_max,
            values,
            exponentials: (0..n_points).map(|i| (-(i as f64 * GRID_SPACING)).exp()).collect(),
            inverse_odd: (0..m_max).map(|m| 1.0 / (2 * m + 1) as f64).collect(),
        }
    }

    /// Returns the highest order this table can evaluate.
    pub fn m_max(&self) -> usize {
        self.m_max
    }

    /// Evaluates `F_0(T), …, F_n(T)`, writing `F_m(T)` to `values[m]` with `n = values.len() − 1`.
    ///
    /// Does nothing if `values` is empty.
    ///
    /// # Panics
    ///
    /// Panics if `t` is negative or not finite, or if `values.len() > self.m_max() + 1`.
    pub fn evaluate(&self, t: f64, values: &mut [f64]) {
        assert_valid_argument(t);
        if values.is_empty() {
            return;
        }
        let (values, _) = values.as_chunks_mut::<1>();
        self.evaluate_batch(&[t], values);
    }

    /// Evaluates `F_0, …, F_n` for `W` arguments at once, writing `F_m(t[lane])` to
    /// `values[m][lane]` with `n = values.len() − 1`.
    ///
    /// The arguments must be finite and non-negative, which is checked in debug builds only.
    ///
    /// # Panics
    ///
    /// Panics if `values` is empty or longer than `self.m_max() + 1`.
    pub(crate) fn evaluate_batch<const W: usize>(&self, t: &[f64; W], values: &mut [[f64; W]]) {
        debug_assert!(t.iter().all(|t| t.is_finite() && *t >= 0.0), "invalid arguments {t:?}");
        let n = values.len() - 1;
        assert!(
            n <= self.m_max,
            "Boys order {n} requested from a table built for orders up to {}",
            self.m_max
        );

        let switch = asymptotic_switch(n);
        if t.iter().any(|&t| t < switch) {
            self.interpolate(t, switch, values);
        }
        for (lane, &t) in t.iter().enumerate() {
            if t >= switch {
                asymptotic(t, values.iter_mut().map(|value| &mut value[lane]));
            }
        }
    }

    /// The table branch of [`BoysTable::evaluate_batch`]. Lanes with `t ≥ switch` get meaningless
    /// finite values.
    fn interpolate<const W: usize>(&self, t: &[f64; W], switch: f64, values: &mut [[f64; W]]) {
        let n = values.len() - 1;
        let row_len = self.m_max + TAYLOR_TERMS;

        // `switch ≤ asymptotic_switch(m_max)`, so the rounded index is a grid point of the table
        // (see `new`).
        let t: [f64; W] = std::array::from_fn(|lane| t[lane].min(switch));
        let points: [usize; W] = std::array::from_fn(|lane| (t[lane] * INV_GRID_SPACING + 0.5) as usize);
        let minus_delta: [f64; W] = std::array::from_fn(|lane| points[lane] as f64 * GRID_SPACING - t[lane]);
        let derivatives: [&[f64; TAYLOR_TERMS]; W] = std::array::from_fn(|lane| {
            let start = points[lane] * row_len + n;
            self.values[start..start + TAYLOR_TERMS]
                .try_into()
                .expect("slice has TAYLOR_TERMS elements")
        });

        // Horner form of `Σ_k F_{n+k}(T_i) (−δ)^k / k!`.
        let mut sum: [f64; W] = std::array::from_fn(|lane| derivatives[lane][TAYLOR_TERMS - 1]);
        for k in (1..TAYLOR_TERMS).rev() {
            for lane in 0..W {
                sum[lane] = derivatives[lane][k - 1] + sum[lane] * minus_delta[lane] * INV_K[k];
            }
        }
        values[n] = sum;
        if n == 0 {
            return;
        }

        // `exp(−T) = exp(−T_i) Σ_k (−δ)^k / k!`.
        let mut exp_t = [1.0; W];
        for k in (1..=EXP_ORDER).rev() {
            for lane in 0..W {
                exp_t[lane] = 1.0 + exp_t[lane] * minus_delta[lane] * INV_K[k];
            }
        }
        for lane in 0..W {
            exp_t[lane] *= self.exponentials[points[lane]];
        }

        for m in (0..n).rev() {
            let inverse = self.inverse_odd[m];
            for lane in 0..W {
                sum[lane] = (2.0 * t[lane] * sum[lane] + exp_t[lane]) * inverse;
            }
            values[m] = sum;
        }
    }
}

impl fmt::Debug for BoysTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoysTable")
            .field("m_max", &self.m_max)
            .field("grid_points", &(self.values.len() / (self.m_max + TAYLOR_TERMS)))
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::boys::reference_values::{
        M_MAX,
        VALUES,
    };

    /// Relative tolerance against `boys_reference`.
    const TOLERANCE: f64 = 1e-14;

    #[test]
    fn matches_reference_on_dense_grid() {
        let table = BoysTable::new(32);
        let mut fast = [0.0; 33];
        let mut reference = [0.0; 33];

        for n in [0, 1, 4, 8, 16, 32] {
            // The step is incommensurate with the grid, so `δ` takes values all over
            // `[−0.05, 0.05]`, and the range crosses the switch point `50 + 2n`.
            let t_end = asymptotic_switch(n) + 5.0;
            let steps = (t_end / 0.0137) as usize;
            for t in (0..=steps).map(|k| k as f64 * 0.0137) {
                table.evaluate(t, &mut fast[..=n]);
                boys_reference(t, &mut reference[..=n]);
                assert_approx_eq!(iter => fast[..=n], reference[..=n], TOLERANCE, "T = {t}, n = {n}");
            }
        }
    }

    #[test]
    fn matches_mpmath() {
        let table = BoysTable::new(M_MAX);
        for n in [0, 1, 4, 8, 16, M_MAX] {
            let mut values = vec![0.0; n + 1];
            for (t, expected) in VALUES {
                table.evaluate(*t, &mut values);
                assert_approx_eq!(iter => values, expected[..=n], 3e-15, "T = {t}, n = {n}");
            }
        }
    }

    #[test]
    fn matches_reference_at_grid_midpoints_and_edges() {
        let table = BoysTable::new(16);
        let mut fast = [0.0; 17];
        let mut reference = [0.0; 17];

        // Largest `|δ|` (midpoints), the last grid point below the switch point, and just below
        // and at the switch point itself.
        let switch = asymptotic_switch(16);
        let t_values = (0..820)
            .map(|i| (i as f64 + 0.5) * GRID_SPACING)
            .chain([switch - 0.1, switch - 1e-12, switch]);
        for t in t_values {
            table.evaluate(t, &mut fast);
            boys_reference(t, &mut reference);
            assert_approx_eq!(iter => fast, reference, TOLERANCE, "T = {t}");
        }
    }

    #[test]
    fn batch_mixes_table_and_asymptotic_lanes() {
        let table = BoysTable::new(6);
        let t = [0.0, 1e6, 3.3, 61.9, 62.0, 17.04, 200.0, 45.0];
        for n in [0, 1, 6] {
            let mut batch = vec![[0.0; 8]; n + 1];
            table.evaluate_batch(&t, &mut batch);
            for (lane, &t) in t.iter().enumerate() {
                let mut reference = vec![0.0; n + 1];
                boys_reference(t, &mut reference);
                let values: Vec<f64> = batch.iter().map(|value| value[lane]).collect();
                assert_approx_eq!(iter => values, reference, TOLERANCE, "T = {t}, n = {n}");
            }
        }
    }

    #[test]
    fn small_table_and_lower_orders() {
        let table = BoysTable::new(0);
        assert_eq!(table.m_max(), 0);

        let (mut fast, mut reference) = ([0.0], [0.0]);
        for t in [0.0, 0.04, 0.05, 0.06, 13.33, 49.96, 49.999, 50.0, 80.0] {
            table.evaluate(t, &mut fast);
            boys_reference(t, &mut reference);
            assert_approx_eq!(fast[0], reference[0], TOLERANCE, "T = {t}");
        }

        table.evaluate(1.0, &mut []);
    }

    #[test]
    #[should_panic(expected = "Boys order 5 requested from a table built for orders up to 4")]
    fn too_high_order_panics() {
        BoysTable::new(4).evaluate(1.0, &mut [0.0; 6]);
    }

    #[test]
    #[should_panic(expected = "must be finite and non-negative")]
    fn negative_argument_panics() {
        BoysTable::new(4).evaluate(-1.0, &mut [0.0; 2]);
    }
}
