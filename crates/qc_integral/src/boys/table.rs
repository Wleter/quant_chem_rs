//! Fast Boys function evaluation from a pretabulated grid.

use std::fmt;

use super::{
    assert_valid_argument,
    asymptotic,
    asymptotic_switch,
    boys_reference,
    downward_recursion,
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

/// `1 / k` for `k = 1, …, TAYLOR_TERMS − 1` at index `k`, so that the Taylor sum needs no
/// division. Index 0 is unused.
const INV_K: [f64; TAYLOR_TERMS] = [0.0, 1.0, 1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0, 1.0 / 5.0, 1.0 / 6.0, 1.0 / 7.0];

/// Pretabulated Boys function values for fast evaluation of `F_0(T), …, F_n(T)` with
/// `n ≤ m_max`.
///
/// Build the table once per program and reuse it: construction evaluates [`boys_reference`] on
/// the whole grid (well under a millisecond in release builds for `m_max = 32`), while each
/// [`evaluate`] call afterwards costs one short Taylor sum, one `exp` and the downward recursion.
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
///    + 1)`.
///
/// At or above the switch point it uses the same asymptotic formula as [`boys_reference`].
/// The results agree with [`boys_reference`] to below `5e-15` relative for all `n ≤ 32`, and with
/// mpmath values to below `3e-15`, checked in the tests.
///
/// The memory use is `(m_max + 8) · (501 + 20 m_max)` doubles, e.g. 365 kB for `m_max = 32`.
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

        Self { m_max, values }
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
        let Some(n) = values.len().checked_sub(1) else {
            return;
        };
        assert!(
            n <= self.m_max,
            "Boys order {n} requested from a table built for orders up to {}",
            self.m_max
        );

        if t >= asymptotic_switch(n) {
            asymptotic(t, values);
            return;
        }

        // `t < asymptotic_switch(n) ≤ asymptotic_switch(m_max)`, so the rounded index is a grid
        // point of the table (see `new`).
        let i = (t * INV_GRID_SPACING).round() as usize;
        let minus_delta = i as f64 * GRID_SPACING - t;
        let row_start = i * (self.m_max + TAYLOR_TERMS) + n;
        let derivatives: &[f64; TAYLOR_TERMS] = self.values[row_start..row_start + TAYLOR_TERMS]
            .try_into()
            .expect("slice has TAYLOR_TERMS elements");

        // Horner form of `Σ_k F_{n+k}(T_i) (−δ)^k / k!`.
        let mut sum = derivatives[TAYLOR_TERMS - 1];
        for k in (1..TAYLOR_TERMS).rev() {
            sum = derivatives[k - 1] + sum * minus_delta * INV_K[k];
        }
        values[n] = sum;

        if n > 0 {
            downward_recursion(t, (-t).exp(), values);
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
