//! The Boys function `F_m(T)`, which every Coulomb-type integral over Gaussians reduces to.
//!
//! The Boys function of order `m` is
//!
//! ```text
//! F_m(T) = ∫₀¹ t^{2m} exp(−T t²) dt,    T ≥ 0.
//! ```
//!
//! It is positive, decreases with both `m` and `T`, starts at `F_m(0) = 1 / (2m + 1)` and
//! behaves as `F_m(T) ≈ (2m − 1)!! / 2^{m+1} · √(π / T^{2m+1})` for large `T`. Neighbouring
//! orders are connected by
//!
//! ```text
//! (2m + 1) F_m(T) = 2T F_{m+1}(T) + exp(−T),
//! ```
//!
//! which is stable when run downwards in `m` (all terms positive) and loses precision upwards
//! when `m` is comparable to `T`. See Helgaker, Jørgensen, Olsen, *Molecular
//! Electronic-Structure Theory* (2000), chapter 9.

mod table;

#[cfg(test)]
// Generated file: compact layout and full 17-digit mpmath output are kept as written, so that
// regeneration gives no diff.
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
mod reference_values;

pub use table::BoysTable;

/// Smallest `T` at which both evaluation paths switch to the asymptotic formula for `m_max = 0`.
const ASYMPTOTIC_T_MIN: f64 = 50.0;

/// Increase of the asymptotic switch point per order of `m_max`.
///
/// The asymptotic formula drops the upper incomplete gamma function from
/// `2 T^{m+1/2} F_m(T) = Γ(m + 1/2) − Γ(m + 1/2, T)`. Its relative error is
/// `Γ(m + 1/2, T) / Γ(m + 1/2) ≈ T^{m−1/2} exp(−T) / Γ(m + 1/2)`. At
/// `T = ASYMPTOTIC_T_MIN + ASYMPTOTIC_T_PER_M · m` this stays below `1e-18` for
/// `m = 0, 16, 32, 64`, so the switch introduces no error visible in `f64`.
const ASYMPTOTIC_T_PER_M: f64 = 2.0;

/// Evaluates the Boys functions `F_0(T), …, F_{m_max}(T)` accurately but without precomputed
/// tables, writing `F_m(T)` to `values[m]` with `m_max = values.len() − 1`.
///
/// This is the simple reference path: it is meant for tests of [`BoysTable`] and for places
/// where speed doesn't matter. Its cost grows linearly with `T` below the asymptotic switch
/// point.
///
/// Does nothing if `values` is empty.
///
/// # Method
///
/// - For `T < 50 + 2 m_max` the highest order is summed from the series
///
///   ```text
///   F_m(T) = exp(−T) Σ_{k≥0} (2T)^k / ((2m + 1)(2m + 3)⋯(2m + 2k + 1))
///   ```
///
///   and the lower orders follow by downward recursion. All terms are positive, so neither step
///   cancels.
/// - Otherwise `F_0(T) = ½ √(π / T)` (the error function in the exact expression equals 1 to
///   machine precision there), and `F_m(T) = F_{m−1}(T) (2m − 1) / (2T)` upwards.
///
/// The relative error is below `3e-15` (about ten units in the last place, largest for long
/// series just below the switch point) for all `m ≤ 32`, checked in the tests against values
/// computed with mpmath.
///
/// # Panics
///
/// Panics if `t` is negative or not finite.
///
/// # Examples
///
/// ```
/// use qc_integral::boys::boys_reference;
///
/// let mut values = [0.0; 3];
/// boys_reference(0.0, &mut values);
/// assert_eq!(values, [1.0, 1.0 / 3.0, 1.0 / 5.0]);
/// ```
pub fn boys_reference(t: f64, values: &mut [f64]) {
    assert_valid_argument(t);
    let Some(m_max) = values.len().checked_sub(1) else {
        return;
    };

    if t < asymptotic_switch(m_max) {
        let exp_t = (-t).exp();
        values[m_max] = exp_t * series_sum(m_max, t);
        downward_recursion(t, exp_t, values);
    } else {
        asymptotic(t, values);
    }
}

/// Panics unless `t` is a valid Boys function argument (finite and non-negative).
fn assert_valid_argument(t: f64) {
    assert!(
        t.is_finite() && t >= 0.0,
        "Boys function argument must be finite and non-negative, got {t}"
    );
}

/// The `T` from which on the asymptotic formula is accurate to `f64` precision for all orders
/// up to `m_max`.
fn asymptotic_switch(m_max: usize) -> f64 {
    ASYMPTOTIC_T_MIN + ASYMPTOTIC_T_PER_M * m_max as f64
}

/// Fills `values[..m_max]` from `values[m_max]` by `F_m = (2T F_{m+1} + exp(−T)) / (2m + 1)`,
/// with `exp_t = exp(−T)` and `m_max = values.len() − 1`.
fn downward_recursion(t: f64, exp_t: f64, values: &mut [f64]) {
    let two_t = 2.0 * t;
    for m in (0..values.len().saturating_sub(1)).rev() {
        values[m] = (two_t * values[m + 1] + exp_t) / (2 * m + 1) as f64;
    }
}

/// Fills `values` with the asymptotic `F_0(T) = ½ √(π / T)`, `F_m = F_{m−1} (2m − 1) / (2T)`.
///
/// Accurate to `f64` precision only for `T ≥ asymptotic_switch(values.len() − 1)`.
fn asymptotic(t: f64, values: &mut [f64]) {
    let Some((first, rest)) = values.split_first_mut() else {
        return;
    };
    *first = 0.5 * (std::f64::consts::PI / t).sqrt();

    let inv_two_t = 0.5 / t;
    let mut previous = *first;
    for (m, value) in (1..).zip(rest) {
        previous *= (2 * m - 1) as f64 * inv_two_t;
        *value = previous;
    }
}

/// Sums `Σ_{k≥0} (2T)^k / ((2m + 1)(2m + 3)⋯(2m + 2k + 1))`, which is `exp(T) F_m(T)`.
///
/// Stops once the remaining tail is provably below half an ulp of the partial sum. The terms
/// rise while `2T > 2m + 2k + 3` and then fall with a ratio that keeps decreasing, so after the
/// peak the tail is bounded by the geometric series `term · r / (1 − r)` with the current ratio
/// `r`. That takes about `2T` terms.
fn series_sum(m: usize, t: f64) -> f64 {
    let two_t = 2.0 * t;
    let mut denominator = (2 * m + 1) as f64;
    let mut term = 1.0 / denominator;
    let mut sum = term;

    // The loop terminates for every finite `t ≥ 0` (`boys_reference` asserts this before
    // calling): `denominator` grows by 2 per step, so `ratio = 2T / denominator` falls below 1
    // after about `T` steps and then decreases towards 0. From there `term` shrinks faster
    // than geometrically to 0 (possibly underflowing to exactly 0), so the left side of the stop
    // test goes to 0. The right side never decreases, because `sum` only grows from its positive
    // first term. Hence the test eventually holds, after about `2T` steps (`T < 50 + 2m` here).
    // A non-finite `t` would make `ratio` infinite or NaN and the loop endless.
    loop {
        denominator += 2.0;
        let ratio = two_t / denominator;
        term *= ratio;
        sum += term;

        if ratio < 1.0 && term * ratio / (1.0 - ratio) <= 0.5 * f64::EPSILON * sum {
            return sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        M_MAX,
        VALUES,
    };
    use super::*;

    /// Relative tolerance against the mpmath values.
    const TOLERANCE: f64 = 1e-14;

    #[test]
    fn matches_mpmath_for_all_orders_and_switch_points() {
        // Different `m_max` move the asymptotic switch point (50, 52, 58, 66, 82, 114), each of
        // which has grid points just below, at and above it.
        for m_max in [0, 1, 4, 8, 16, M_MAX] {
            let mut values = vec![0.0; m_max + 1];
            for (t, expected) in VALUES {
                boys_reference(*t, &mut values);
                assert_approx_eq!(iter => values, expected[..=m_max], TOLERANCE, "T = {t}, m_max = {m_max}");
            }
        }
    }

    #[test]
    fn zero_argument_is_exact() {
        let mut values = [0.0; M_MAX + 1];
        boys_reference(0.0, &mut values);

        for (m, value) in values.iter().enumerate() {
            assert_eq!(*value, 1.0 / (2 * m + 1) as f64, "m = {m}");
        }
    }

    /// The asymptotic branch doesn't use the recursion with `exp(−T)`, so this checks that the
    /// dropped term is negligible there, and that the series branch is self-consistent.
    #[test]
    fn satisfies_downward_recursion() {
        let mut values = [0.0; M_MAX + 1];
        for t in [0.3, 7.0, 45.0, 113.0, 115.0, 300.0] {
            boys_reference(t, &mut values);
            for m in 0..M_MAX {
                let recursed = (2.0 * t * values[m + 1] + (-t).exp()) / (2 * m + 1) as f64;
                assert_approx_eq!(values[m], recursed, TOLERANCE, "T = {t}, m = {m}");
            }
        }
    }

    #[test]
    fn decreasing_in_order_and_argument() {
        let mut previous = [f64::INFINITY; M_MAX + 1];
        let mut values = [0.0; M_MAX + 1];
        for t in [0.0, 0.1, 1.0, 10.0, 49.0, 60.0, 113.9, 114.1, 1e3] {
            boys_reference(t, &mut values);
            for m in 0..=M_MAX {
                assert!(values[m] > 0.0 && values[m] < previous[m], "T = {t}, m = {m}");
                if m > 0 {
                    assert!(values[m] < values[m - 1], "T = {t}, m = {m}");
                }
            }
            previous = values;
        }
    }

    #[test]
    fn empty_output_is_allowed() {
        boys_reference(1.0, &mut []);
    }

    #[test]
    #[should_panic(expected = "must be finite and non-negative")]
    fn negative_argument_panics() {
        boys_reference(-1e-3, &mut [0.0]);
    }

    #[test]
    #[should_panic(expected = "must be finite and non-negative")]
    fn nan_argument_panics() {
        boys_reference(f64::NAN, &mut [0.0]);
    }
}
