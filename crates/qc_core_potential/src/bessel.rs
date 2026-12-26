//! Modified spherical Bessel functions of the first kind.

/// Writes `exp(−x) i_λ(x)` for `λ = 0, 1, …` into `values`, with `x ≥ 0`.
///
/// `i_λ` is the modified spherical Bessel function of the first kind, `i_0(x) = sinh(x)/x`. The
/// factor `exp(−x)` keeps the values between 0 and 1.
///
/// All orders follow from the recurrence `i_{λ−1} − i_{λ+1} = (2λ + 1) i_λ / x`, used in the
/// direction in which rounding errors don't grow much:
///
/// - Upwards from `i_0` and `i_1`, errors grow by about `exp(λ²/x)`. This is used for large `x`,
///   where it is a small factor.
/// - Downwards, errors shrink. For other `x`, the ratios `i_λ / i_{λ−1}` are found this way, from
///   an approximate one of an order so high that its error doesn't matter.
pub(crate) fn scaled_bessel_i(x: f64, values: &mut [f64]) {
    let Some(highest) = values.len().checked_sub(1) else {
        return;
    };
    values[0] = if x == 0.0 { 1.0 } else { -(-2.0 * x).exp_m1() / (2.0 * x) };
    if highest == 0 {
        return;
    }

    if x >= f64::max(8.0, 0.5 * (highest * highest) as f64) {
        values[1] = (0.5 * (1.0 + (-2.0 * x).exp()) - values[0]) / x;
        for l in 1..highest {
            values[l + 1] = values[l - 1] - (2 * l + 1) as f64 / x * values[l];
        }
        return;
    }
    // The error of the ratio of order λ falls by the product of the squared ratios below the
    // starting order, about exp(−start²/x + λ²/x).
    let start = highest + 6 + (40.0 * x).sqrt() as usize;
    let nu = start as f64 + 0.5;
    let mut ratio = x / (nu + (nu * nu + x * x).sqrt());
    for l in (1..start).rev() {
        ratio = x / ((2 * l + 1) as f64 + x * ratio);
        if l <= highest {
            values[l] = ratio;
        }
    }
    for l in 1..=highest {
        values[l] *= values[l - 1];
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    /// Returns `exp(−x) i_λ(x)` from the power series `x^λ/(2λ+1)!! Σ_j (x²/2)^j / (j!
    /// (2λ+3)(2λ+5)…)`, whose terms are all positive.
    fn series(l: usize, x: f64) -> f64 {
        let mut term: f64 = (1..=l).map(|k| x / (2 * k + 1) as f64).product::<f64>() * (-x).exp();
        let mut sum = 0.0;
        let mut j = 0;
        while j as f64 <= x || term > 1e-18 * sum {
            sum += term;
            j += 1;
            term *= 0.5 * x * x / (j * (2 * (l + j) + 1)) as f64;
        }
        sum
    }

    #[test]
    fn test_vs_power_series() {
        // 12 is beyond the order of g functions on both sides of a potential with l ≤ 5.
        for n_orders in [2, 5, 9, 13] {
            for k in 0..600 {
                let x = 1e-6 * 1.035_f64.powi(k);
                if x > 300.0 {
                    break;
                }
                let mut values = vec![0.0; n_orders];
                scaled_bessel_i(x, &mut values);
                for (l, &value) in values.iter().enumerate() {
                    // The rounding errors of the series grow with the number of its terms.
                    assert_approx_eq!(value, series(l, x), 1e-13, "{n_orders} orders, l = {l}, x = {x}");
                }
            }
        }
    }

    #[test]
    fn test_limits() {
        let mut values = [f64::NAN; 6];
        scaled_bessel_i(0.0, &mut values);
        assert_eq!(values, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        // For exp(−2x) = 0, i_λ is a polynomial in 1/x: Σ_j (−1)^j (λ+j)! / (j! (λ−j)! (2x)^j) /
        // (2x).
        for x in [50.0, 1e4, 1e8] {
            scaled_bessel_i(x, &mut values);
            let y = 1.0 / (2.0 * x);
            assert_approx_eq!(values[0], y, 1e-15);
            assert_approx_eq!(values[1], y * (1.0 - 2.0 * y), 1e-15);
            assert_approx_eq!(values[2], y * (1.0 - 6.0 * y + 12.0 * y * y), 1e-15);
        }
    }
}
