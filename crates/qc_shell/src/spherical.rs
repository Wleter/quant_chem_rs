//! Transformation from Cartesian components to real solid harmonics.
//!
//! The real solid harmonics are polynomials in `x, y, z` (Helgaker, Jørgensen, Olsen,
//! *Molecular Electronic-Structure Theory* (2000), section 6.4):
//!
//! ```text
//! S_lm ∝ Σ_{t=0}^{⌊(l−|m|)/2⌋} Σ_{u=0}^{t} Σ_{w} (−1)^{t + (w − w_m)/2} (1/4)^t
//!        C(l, t) C(l − t, |m| + t) C(t, u) C(|m|, w) x^{2t + |m| − 2u − w} y^{2u + w} z^{l − 2t − |m|},
//! ```
//!
//! where `C` are binomial coefficients and `w` runs over the even numbers `0, 2, …, ≤ |m|` for
//! `m ≥ 0` (`w_m = 0`) and over the odd numbers `1, 3, …, ≤ |m|` for `m < 0` (`w_m = 1`). Each
//! row of the transformation is then normalised numerically with the overlaps of the Cartesian
//! components of a [`Shell`](crate::Shell), so the result does not depend on the normalisation
//! constant of `S_lm` and only the signs of the formula enter. The resulting functions agree with
//! PySCF/libcint (checked up to g).

use qc_matrix::Matrix;

use crate::shell::{
    cartesian_components,
    cartesian_index,
    n_cartesian,
    odd_double_factorial,
};

/// Returns the `(2l + 1) × (l + 1)(l + 2)/2` matrix `C` whose row `m + l` holds the coefficients
/// of the normalised real solid harmonic `S_lm` in the Cartesian components of a shell (in the
/// order of [`cartesian_components`]).
///
/// A block of integrals over Cartesian components transforms as `C_a · block · C_bᵀ`. For s and
/// p the result is the identity, which keeps p in the order `x, y, z` (rather than `m = −1, 0, 1`,
/// i.e. `y, z, x`), as in PySCF.
pub fn cartesian_to_spherical(l: usize) -> Matrix {
    let n_cart = n_cartesian(l);
    if l <= 1 {
        return Matrix::identity(n_cart);
    }
    let components: Vec<[usize; 3]> = cartesian_components(l).collect();

    let mut transformation = Matrix::zeros(2 * l + 1, n_cart);
    for (row, m) in (-(l as isize)..=l as isize).enumerate() {
        let m_abs = m.unsigned_abs();
        let w_start = usize::from(m < 0);
        for t in 0..=(l - m_abs) / 2 {
            for u in 0..=t {
                for w in (w_start..=m_abs).step_by(2) {
                    let sign = if (t + (w - w_start) / 2).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    let value = sign
                        * 0.25_f64.powi(t as i32)
                        * binomial(l, t)
                        * binomial(l - t, m_abs + t)
                        * binomial(t, u)
                        * binomial(m_abs, w);
                    let power = [2 * t + m_abs - 2 * u - w, 2 * u + w, l - 2 * t - m_abs];
                    transformation[(row, cartesian_index(l, power))] += value;
                }
            }
        }

        let mut norm_squared: f64 = 0.0;
        for (a, &power_a) in components.iter().enumerate() {
            for (b, &power_b) in components.iter().enumerate() {
                norm_squared += transformation[(row, a)] * transformation[(row, b)] * component_overlap(l, power_a, power_b);
            }
        }
        let scale = norm_squared.sqrt().recip();
        for a in 0..n_cart {
            transformation[(row, a)] *= scale;
        }
    }
    transformation
}

/// Applies `transformation` (`n_new × dims[axis]`) to index `axis` of the row-major array
/// `block` of shape `dims`, returning the array with that index replaced by one of length
/// `n_new`.
///
/// With a matrix from [`cartesian_to_spherical`] this transforms one shell index of a block of
/// integrals.
///
/// # Panics
///
/// Panics if `transformation` doesn't have `dims[axis]` columns, or `block` is shorter than the
/// product of `dims`.
pub fn transform_axis(block: &[f64], dims: [usize; 4], axis: usize, transformation: &Matrix) -> Vec<f64> {
    let outer: usize = dims[..axis].iter().product();
    let inner: usize = dims[axis + 1..].iter().product();
    let (n_new, n_old) = (transformation.nrows(), transformation.ncols());
    assert_eq!(n_old, dims[axis], "transformation does not match the transformed index");

    let mut result = vec![0.0; outer * n_new * inner];
    for o in 0..outer {
        for m in 0..n_new {
            let target = &mut result[(o * n_new + m) * inner..][..inner];
            for x in 0..n_old {
                let coefficient = transformation[(m, x)];
                let source = &block[(o * n_old + x) * inner..][..inner];
                for (t, s) in target.iter_mut().zip(source) {
                    *t += coefficient * s;
                }
            }
        }
    }
    result
}

/// Returns the overlap of the Cartesian components `a` and `b` of a shell of angular momentum
/// `l` (axial normalisation, see [`Shell`](crate::Shell)).
///
/// Per direction, `∫ x^{n} exp(−2α x²) dx` is proportional to `(n − 1)!!` for even `n` and zero
/// for odd `n`; the common factors cancel against the normalisation of `x^l`.
fn component_overlap(l: usize, a: [usize; 3], b: [usize; 3]) -> f64 {
    let mut value = 1.0 / odd_double_factorial(l);
    for k in 0..3 {
        let n = a[k] + b[k];
        if n % 2 == 1 {
            return 0.0;
        }
        value *= odd_double_factorial(n / 2);
    }
    value
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_d_harmonics() {
        // Normalised in the axial convention (⟨xx|xx⟩ = 1, ⟨xx|yy⟩ = ⟨xy|xy⟩ = 1/3):
        // xy and yz need √3, x² − y² needs √3/2, and z² − (x² + y²)/2 is already normalised.
        let c = cartesian_to_spherical(2);
        let (r3, h) = (3.0_f64.sqrt(), 0.5);
        #[rustfmt::skip]
        let expected = [
            // xx,       xy,  xz,  yy,       yz,  zz
            [0.0,        r3,  0.0, 0.0,      0.0, 0.0], // m = −2: xy
            [0.0,        0.0, 0.0, 0.0,      r3,  0.0], // m = −1: yz
            [-h,         0.0, 0.0, -h,       0.0, 1.0], // m = 0: z² − (x² + y²)/2
            [0.0,        0.0, r3,  0.0,      0.0, 0.0], // m = 1: xz
            [r3 * h,     0.0, 0.0, -r3 * h,  0.0, 0.0], // m = 2: x² − y²
        ];
        for (m, row) in expected.iter().enumerate() {
            for (a, &value) in row.iter().enumerate() {
                assert_approx_eq!(c[(m, a)], value, 1e-15, "row {m}, component {a}");
            }
        }
    }

    #[test]
    fn test_orthonormal() {
        // Real solid harmonics of one l are orthonormal: C G Cᵀ = 1 with the component
        // overlaps G. A wrong sign or coefficient in the formula breaks the orthogonality.
        for l in 0..=6 {
            let components: Vec<[usize; 3]> = cartesian_components(l).collect();
            let n = components.len();
            let overlaps = Matrix::from_fn(n, n, |a, b| component_overlap(l, components[a], components[b]));
            let c = cartesian_to_spherical(l);
            let product = &c * &overlaps * c.transpose();
            assert_approx_eq!(abs mat => product, Matrix::identity(2 * l + 1), 1e-14, "l = {l}");
        }
    }

    #[test]
    fn test_s_and_p_are_identity() {
        assert_eq!(cartesian_to_spherical(0), Matrix::identity(1));
        assert_eq!(cartesian_to_spherical(1), Matrix::identity(3));
    }
}
