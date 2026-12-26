//! Adaptive numerical integration of several functions at once.

/// The nodes `x ≥ 0` of the Kronrod rule with 21 points on `[−1, 1]`, from QUADPACK (Piessens et
/// al., 1983, routine QK21). Those with an odd index are the nodes of the Gauss rule with 10
/// points.
#[allow(clippy::excessive_precision, reason = "digits of the source")]
const NODES: [f64; 11] = [
    0.995657163025808080735527280689003,
    0.973906528517171720077964012084452,
    0.930157491355708226001207180059508,
    0.865063366688984510732096688423493,
    0.780817726586416897063717578345042,
    0.679409568299024406234327365114874,
    0.562757134668604683339000099272694,
    0.433395394129247190799265943165784,
    0.294392862701460198131126603103866,
    0.148874338981631210884826001129720,
    0.0,
];

/// The weights of the Kronrod rule for [`NODES`].
#[allow(clippy::excessive_precision, reason = "digits of the source")]
const KRONROD_WEIGHTS: [f64; 11] = [
    0.011694638867371874278064396062192,
    0.032558162307964727478818972459390,
    0.054755896574351996031381300244580,
    0.075039674810919952767043140916190,
    0.093125454583697605535065465083366,
    0.109387158802297641899210590325805,
    0.123491976262065851077958109831074,
    0.134709217311473325928054001771707,
    0.142775938577060080797094273138717,
    0.147739104901338491374841515972068,
    0.149445554002916905664936468389821,
];

/// The weights of the Gauss rule for the nodes with an odd index.
#[allow(clippy::excessive_precision, reason = "digits of the source")]
const GAUSS_WEIGHTS: [f64; 5] = [
    0.066671344308688137593568809893332,
    0.149451349150580593145776339657697,
    0.219086362515982043995534934228163,
    0.269266719309996355091226921569469,
    0.295524224714752870173892994651338,
];

/// The error allowed for each component on each panel: the larger of `absolute` and `relative`
/// times the integral of the absolute value over the panel. One of them must be positive, because
/// rounding errors never vanish.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tolerance {
    pub(crate) absolute: f64,
    pub(crate) relative: f64,
}

/// Integration of vector-valued functions with Gauss–Kronrod rules on panels, which are halved
/// until the error is small enough. It keeps its buffers between integrals.
#[derive(Clone, Debug, Default)]
pub(crate) struct AdaptiveQuadrature {
    /// The panels still to be integrated.
    panels: Vec<[f64; 2]>,
    /// The function values at one point.
    values: Vec<f64>,
    /// The sums over the points of a panel: by the Kronrod rule, for the difference between Kronrod
    /// and Gauss rule, and of absolute values.
    kronrod: Vec<f64>,
    difference: Vec<f64>,
    magnitude: Vec<f64>,
    integral: Vec<f64>,
}

impl AdaptiveQuadrature {
    /// Returns the integrals of the `n_components` components of `f` from the first to the last of
    /// the ascending `breakpoints`.
    ///
    /// `f(x, values)` writes the components at `x` into `values`, whose previous content is
    /// arbitrary. The first panels are those between neighbouring breakpoints. A feature of `f`
    /// much narrower than a panel can be missed, unless it is at the end of the panel, where the
    /// points are dense.
    pub(crate) fn integrate(
        &mut self,
        breakpoints: &[f64],
        tolerance: Tolerance,
        n_components: usize,
        mut f: impl FnMut(f64, &mut [f64]),
    ) -> &[f64] {
        self.integral.clear();
        self.integral.resize(n_components, 0.0);
        self.values.resize(n_components, 0.0);
        self.panels.clear();
        self.panels.extend(breakpoints.array_windows().filter(|[a, b]| a < b));
        while let Some([a, b]) = self.panels.pop() {
            self.integrate_panel(a, b, n_components, &mut f);
            if self.is_accurate(tolerance) {
                for (integral, kronrod) in self.integral.iter_mut().zip(&self.kronrod) {
                    *integral += kronrod;
                }
            } else {
                let middle = 0.5 * (a + b);
                self.panels.extend([[a, middle], [middle, b]]);
            }
        }
        &self.integral
    }

    /// Computes the sums over the points of the panel from `a` to `b`.
    fn integrate_panel(&mut self, a: f64, b: f64, n_components: usize, f: &mut impl FnMut(f64, &mut [f64])) {
        for sums in [&mut self.kronrod, &mut self.difference, &mut self.magnitude] {
            sums.clear();
            sums.resize(n_components, 0.0);
        }
        let (center, half_length) = (0.5 * (a + b), 0.5 * (b - a));
        for (k, (&node, &weight)) in NODES.iter().zip(&KRONROD_WEIGHTS).enumerate() {
            let kronrod_weight = half_length * weight;
            let gauss_weight = if k % 2 == 1 { half_length * GAUSS_WEIGHTS[k / 2] } else { 0.0 };
            let signs: &[f64] = if node == 0.0 { &[1.0] } else { &[-1.0, 1.0] };
            for sign in signs {
                f(center + sign * half_length * node, &mut self.values);
                let sums = self.kronrod.iter_mut().zip(&mut self.difference).zip(&mut self.magnitude);
                for (((kronrod, difference), magnitude), &value) in sums.zip(&self.values) {
                    *kronrod += kronrod_weight * value;
                    *difference += (kronrod_weight - gauss_weight) * value;
                    *magnitude += kronrod_weight * value.abs();
                }
            }
        }
    }

    /// Returns whether the error of every component on the last panel is within `tolerance`.
    ///
    /// The difference `δ` of the two rules is the error of the Gauss rule. That of the Kronrod rule
    /// is much smaller, estimated as in QUADPACK by `s min(1, (200 δ/s)^{3/2})` with `s` the
    /// integral of the absolute value.
    fn is_accurate(&self, tolerance: Tolerance) -> bool {
        self.difference.iter().zip(&self.magnitude).all(|(difference, &magnitude)| {
            let scaled = 200.0 * difference.abs();
            let error = if scaled < magnitude {
                scaled * (scaled / magnitude).sqrt()
            } else {
                magnitude
            };
            // No refinement removes NaN.
            error.is_nan() || error <= tolerance.absolute.max(tolerance.relative * magnitude)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use qc_utils::assert_approx_eq;

    use super::*;

    const TIGHT: Tolerance = Tolerance {
        absolute: 1e-14,
        relative: 0.0,
    };

    #[test]
    fn test_rules_are_exact_for_polynomials() {
        // The Kronrod rule is exact up to degree 31, the Gauss rule up to 19. Odd powers cancel.
        let mut quadrature = AdaptiveQuadrature::default();
        let mut powers = |x: f64, values: &mut [f64]| {
            values
                .iter_mut()
                .enumerate()
                .for_each(|(k, value)| *value = x.powi(2 * k as i32));
        };
        quadrature.values.resize(16, 0.0);
        quadrature.integrate_panel(-1.0, 1.0, 16, &mut powers);
        for k in 0..16 {
            let exact = 2.0 / (2 * k + 1) as f64;
            assert_approx_eq!(quadrature.kronrod[k], exact, 5e-15, "x^{}", 2 * k);
            if k < 10 {
                assert_approx_eq!(abs => quadrature.difference[k], 0.0, 1e-15, "x^{}", 2 * k);
            }
        }
        assert!(quadrature.difference[10] > 1e-7);
    }

    #[test]
    fn test_adaptive_integration() {
        // Gaussians of very different widths at a breakpoint, together with a smooth function.
        let mut quadrature = AdaptiveQuadrature::default();
        let exponents = [1.0_f64, 1e3, 1e6];
        let mut n_points = 0;
        let integrals = quadrature.integrate(&[-6.0, 0.3, 0.3, 7.0], TIGHT, 4, |x, values| {
            n_points += 1;
            for (value, a) in values.iter_mut().zip(exponents) {
                *value = (-a * (x - 0.3) * (x - 0.3)).exp();
            }
            values[3] = x.cos();
        });
        for (integral, a) in integrals.iter().zip(exponents) {
            assert_approx_eq!(abs => *integral, (PI / a).sqrt(), 5e-15, "exponent {a}");
        }
        assert_approx_eq!(abs => integrals[3], 7.0_f64.sin() + 6.0_f64.sin(), 5e-15);
        assert!(n_points < 2000, "{n_points} points");

        assert_eq!(
            quadrature.integrate(&[1.0, 1.0], TIGHT, 1, |_, values| values[0] = 1.0),
            [0.0]
        );
    }

    #[test]
    fn test_functions_that_are_not_smooth() {
        // At a step the panels are halved until they are as short as the tolerance.
        let mut quadrature = AdaptiveQuadrature::default();
        let step = quadrature.integrate(&[0.0, 1.0], TIGHT, 1, |x, values| {
            values[0] = if x < 0.3 { 1.0 } else { 0.0 };
        });
        assert_approx_eq!(step[0], 0.3, 1e-13);
        // NaN is returned instead of refined.
        assert!(quadrature.integrate(&[0.0, 1.0], TIGHT, 1, |_, values| values[0] = f64::NAN)[0].is_nan());
    }
}
