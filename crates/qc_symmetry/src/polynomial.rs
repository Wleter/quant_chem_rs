//! Homogeneous polynomials in `x, y, z`, stored as coefficients of the Cartesian components of
//! their degree (in the order of [`cartesian_components`]).

use qc_shell::{
    cartesian_components,
    cartesian_index,
    n_cartesian,
};

/// An orthonormal right-handed frame: the rows are the unit vectors `e₁`, `e₂`, `e₃` of the frame
/// in the coordinates of the molecule.
pub(crate) type Frame = [[f64; 3]; 3];

/// The frame of the molecule's own axes.
pub(crate) const IDENTITY_FRAME: Frame = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Returns `p · (v · r)`, for `p` of degree `l`.
fn times_linear(p: &[f64], l: usize, v: [f64; 3]) -> Vec<f64> {
    let mut product = vec![0.0; n_cartesian(l + 1)];
    for (power, &c) in cartesian_components(l).zip(p) {
        for (axis, &v_axis) in v.iter().enumerate() {
            let mut raised = power;
            raised[axis] += 1;
            product[cartesian_index(l + 1, raised)] += c * v_axis;
        }
    }
    product
}

/// Returns `p · r²`, for `p` of degree `l`.
pub(crate) fn times_r_squared(p: &[f64], l: usize) -> Vec<f64> {
    let mut product = vec![0.0; n_cartesian(l + 2)];
    for (power, &c) in cartesian_components(l).zip(p) {
        for axis in 0..3 {
            let mut raised = power;
            raised[axis] += 2;
            product[cartesian_index(l + 2, raised)] += c;
        }
    }
    product
}

/// Returns the polynomial `p(e₁ · r, e₂ · r, e₃ · r)` of degree `l` in the coordinates `r` of the
/// molecule, where `p` is given in the coordinates of `frame`.
pub(crate) fn in_molecule_coordinates(p: &[f64], l: usize, frame: &Frame) -> Vec<f64> {
    let mut result = vec![0.0; n_cartesian(l)];
    for (power, &c) in cartesian_components(l).zip(p) {
        if c == 0.0 {
            continue;
        }
        let mut monomial = vec![1.0];
        let mut degree = 0;
        for (axis, &n) in power.iter().enumerate() {
            for _ in 0..n {
                monomial = times_linear(&monomial, degree, frame[axis]);
                degree += 1;
            }
        }
        for (r, m) in result.iter_mut().zip(&monomial) {
            *r += c * m;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_identity_frame() {
        for l in 0..=4 {
            for (index, _) in cartesian_components(l).enumerate() {
                let mut p = vec![0.0; n_cartesian(l)];
                p[index] = 1.0;
                assert_eq!(in_molecule_coordinates(&p, l, &IDENTITY_FRAME), p, "l = {l}");
            }
        }
    }

    #[test]
    fn test_rotated_frame() {
        // e₁ = (x + y)/√2, e₂ = (−x + y)/√2, e₃ = z: x′² = (x² + 2xy + y²)/2 and
        // x′y′ = (y² − x²)/2.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let frame = [[h, h, 0.0], [-h, h, 0.0], [0.0, 0.0, 1.0]];
        // Components xx, xy, xz, yy, yz, zz.
        let [xx, xy] = [0, 1];

        let mut x_squared = vec![0.0; 6];
        x_squared[xx] = 1.0;
        let expected = [0.5, 1.0, 0.0, 0.5, 0.0, 0.0];
        for (a, b) in in_molecule_coordinates(&x_squared, 2, &frame).iter().zip(expected) {
            assert_approx_eq!(*a, b, 1e-15);
        }

        let mut x_y = vec![0.0; 6];
        x_y[xy] = 1.0;
        let expected = [-0.5, 0.0, 0.0, 0.5, 0.0, 0.0];
        for (a, b) in in_molecule_coordinates(&x_y, 2, &frame).iter().zip(expected) {
            assert_approx_eq!(*a, b, 1e-15);
        }
    }

    #[test]
    fn test_r_squared() {
        // r² · x = x³ + xy² + xz².
        let product = times_r_squared(&[1.0, 0.0, 0.0], 1);
        let mut expected = vec![0.0; 10];
        for power in [[3, 0, 0], [1, 2, 0], [1, 0, 2]] {
            expected[cartesian_index(3, power)] = 1.0;
        }
        assert_eq!(product, expected);
    }
}
