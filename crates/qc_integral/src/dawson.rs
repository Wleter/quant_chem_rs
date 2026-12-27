//! The functions `G_m(T)`, to which the integrals of `exp(−ζ r²) / r²` over Gaussians reduce, as
//! those of `1 / r` do to the Boys function.
//!
//! The function of order `m` is
//!
//! ```text
//! G_m(T) = ∫₀¹ (1 − w²)^m exp(−T (1 − w²)) dw,    T ≥ 0.
//! ```
//!
//! `G_0(T) = D(√T) / √T` with Dawson's integral `D`, and `G_m = (−d/dT)^m G_0`. All are positive
//! and decrease with both `m` and `T`, from `G_m(0) = (2m)!! / (2m + 1)!!` to `G_m(T) ≈ m! / (2
//! T^{m+1})` for large `T`. Integration by parts connects three neighbouring orders,
//!
//! ```text
//! m G_{m−1}(T) = (m + 1/2 + T) G_m(T) − T G_{m+1}(T),    m ≥ 1,
//! ```
//!
//! which is stable when run downwards in `m`.

use crate::boys::{
    assert_valid_argument,
    asymptotic_switch,
};

#[cfg(test)]
// Generated file: compact layout and full 17-digit mpmath output are kept as written, so that
// regeneration gives no diff.
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
mod reference_values;

/// Writes `G_m(T)` to `values[m]`.
///
/// The two highest orders are sums of positive terms, the others follow by downward recursion. The
/// relative error is below `1e-14` for all `m ≤ 32`.
///
/// # Panics
///
/// Panics if `t` is negative or not finite.
pub(crate) fn dawson_functions(t: f64, values: &mut [f64]) {
    assert_valid_argument(t);
    let n = values.len();
    for (m, value) in values.iter_mut().enumerate().skip(n.saturating_sub(2)) {
        *value = if t < asymptotic_switch(m) {
            (-t).exp() * series_sum(m, t)
        } else {
            asymptotic(m, t)
        };
    }
    for m in (1..n.saturating_sub(1)).rev() {
        values[m - 1] = ((m as f64 + 0.5 + t) * values[m] - t * values[m + 1]) / m as f64;
    }
}

/// Returns `exp(T) G_m(T) = Σ_{k≥0} T^k / k! ∫₀¹ (1 − w²)^m w^{2k} dw`.
fn series_sum(m: usize, t: f64) -> f64 {
    let mut term: f64 = (1..=m).map(|i| (2 * i) as f64 / (2 * i + 1) as f64).product();
    let mut sum = term;
    let mut k = 0.0;
    loop {
        // The ratio of the next term to this one is below `bound`, which decreases with k, so the
        // rest of the series is below a geometric one.
        let bound = t / (k + m as f64 + 1.5);
        if bound < 1.0 && term * bound / (1.0 - bound) <= 0.5 * f64::EPSILON * sum {
            return sum;
        }
        term *= bound * (k + 0.5) / (k + 1.0);
        sum += term;
        k += 1.0;
    }
}

/// Returns `G_m(T)` for `T ≥ asymptotic_switch(m)`, where it is `½ Σ_j (2j − 1)!! / (2j)!! (m + j)!
/// / T^{m+j+1}` up to a relative error of about `exp(−T)`.
///
/// The series diverges in the end, but for these `T` its terms fall below the rounding error first.
fn asymptotic(m: usize, t: f64) -> f64 {
    let mut term = 0.5 / t * (1..=m).map(|i| i as f64 / t).product::<f64>();
    let mut sum = term;
    let mut j = 0.0;
    while term > 0.1 * f64::EPSILON * sum {
        term *= (j + 0.5) / (j + 1.0) * (m as f64 + j + 1.0) / t;
        sum += term;
        j += 1.0;
    }
    sum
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
    fn test_vs_mpmath() {
        // The grid has points on both sides of the asymptotic switch for each of these orders.
        for m_max in [0, 1, 4, 8, 16, M_MAX] {
            let mut values = vec![0.0; m_max + 1];
            for (t, expected) in VALUES {
                dawson_functions(*t, &mut values);
                assert_approx_eq!(iter => values, expected[..=m_max], TOLERANCE, "T = {t}, m_max = {m_max}");
            }
        }
    }

    #[test]
    fn test_no_orders() {
        dawson_functions(1.0, &mut []);
    }

    #[test]
    #[should_panic(expected = "must be finite and non-negative")]
    fn test_negative_argument() {
        dawson_functions(-1e-3, &mut [0.0]);
    }
}
