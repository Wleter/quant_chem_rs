//! The functions of one shell rewritten as functions with a definite angular momentum `m` about
//! the third axis of a frame.

use qc_matrix::Matrix;
use qc_shell::{
    ShellKind,
    cartesian_overlaps,
    cartesian_to_spherical,
    n_cartesian,
    solid_harmonics,
};

use crate::polynomial::{
    Frame,
    in_molecule_coordinates,
    times_r_squared,
};

/// A combination of the functions of one shell with a definite `m` about `e₃` of a frame.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AxialFunction {
    /// The degree `l − 2k` of the harmonic `S_{l−2k,m}` the function is made of.
    pub(crate) l: usize,
    /// The angular momentum about `e₃`: in the azimuth `φ` about `e₃` (measured from `e₁` towards
    /// `e₂`), the function goes as `cos(mφ)` for `m ≥ 0` and as `sin(|m|φ)` for `m < 0`.
    pub(crate) m: i32,
    /// The coefficients in the functions of the shell.
    pub(crate) coefficients: Vec<f64>,
}

impl AxialFunction {
    /// Returns whether the function is even under reflection in the plane of `e₁` and `e₂`:
    /// the power of the third coordinate in `S_lm` is `l − |m|` minus an even number, and `r²` is
    /// even.
    pub(crate) fn is_even_in_plane(&self) -> bool {
        (self.l + self.m.unsigned_abs() as usize).is_multiple_of(2)
    }
}

/// Returns the functions of a shell of angular momentum `l` and `kind` rewritten as functions
/// with definite `m` about `e₃` of `frame`, as many as the shell has.
///
/// The real solid harmonics `S_lm` in the coordinates of the frame are such functions. A spherical
/// shell holds exactly the harmonics of `l`, so its functions are the `S_lm` of the frame, an
/// orthogonal transformation of its own. A Cartesian shell also holds `r^{2k} S_{l−2k,m}` (for d
/// the s-type `r²`); these are orthogonal to each other since their angular parts are, so the
/// result is orthonormal in the overlaps of the shell's functions. The order is by `l − 2k`
/// descending, then `m` ascending.
pub(crate) fn axial_functions(l: usize, kind: ShellKind, frame: &Frame) -> Vec<AxialFunction> {
    let overlaps = cartesian_overlaps(l);
    match kind {
        ShellKind::Spherical => {
            // The shell's functions are orthonormal, so the coefficients of a function in its span
            // are its overlaps with them.
            let shell_functions = cartesian_to_spherical(l);
            let projection = &shell_functions * &overlaps;
            harmonics_in_molecule_coordinates(l, frame)
                .map(|(m, p)| AxialFunction {
                    l,
                    m,
                    coefficients: (0..2 * l + 1)
                        .map(|mu| (0..n_cartesian(l)).map(|a| projection[(mu, a)] * p[a]).sum())
                        .collect(),
                })
                .collect()
        }
        ShellKind::Cartesian => (0..=l / 2)
            .flat_map(|k| {
                let l_harmonic = l - 2 * k;
                harmonics_in_molecule_coordinates(l_harmonic, frame).map(move |(m, mut p)| {
                    for degree in (l_harmonic..l).step_by(2) {
                        p = times_r_squared(&p, degree);
                    }
                    (l_harmonic, m, p)
                })
            })
            .map(|(l, m, mut p)| {
                let norm = quadratic_form(&overlaps, &p).sqrt();
                p.iter_mut().for_each(|c| *c /= norm);
                AxialFunction { l, m, coefficients: p }
            })
            .collect(),
    }
}

/// Returns `m` and the harmonic `S_lm` of the coordinates of `frame` as a polynomial in the
/// coordinates of the molecule, for `m = −l, …, l`.
fn harmonics_in_molecule_coordinates(l: usize, frame: &Frame) -> impl Iterator<Item = (i32, Vec<f64>)> {
    let harmonics = solid_harmonics(l);
    (-(l as i32)..=l as i32).enumerate().map(move |(row, m)| {
        let in_frame: Vec<f64> = (0..n_cartesian(l)).map(|a| harmonics[(row, a)]).collect();
        (m, in_molecule_coordinates(&in_frame, l, frame))
    })
}

/// Returns `pᵀ G p`.
fn quadratic_form(g: &Matrix, p: &[f64]) -> f64 {
    p.iter()
        .enumerate()
        .flat_map(|(a, pa)| p.iter().enumerate().map(move |(b, pb)| pa * g[(a, b)] * pb))
        .sum()
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::polynomial::IDENTITY_FRAME;
    use crate::test_utils::{
        rotated_frame,
        tilted_frame,
    };

    /// The overlaps of the functions of a shell with each other.
    fn shell_metric(l: usize, kind: ShellKind) -> Matrix {
        match kind {
            ShellKind::Spherical => Matrix::identity(2 * l + 1),
            ShellKind::Cartesian => cartesian_overlaps(l),
        }
    }

    fn coefficient_matrix(functions: &[AxialFunction]) -> Matrix {
        let n = functions.len();
        Matrix::from_fn(n, n, |a, i| functions[i].coefficients[a])
    }

    #[test]
    fn test_orthonormal() {
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            for l in 0..=5 {
                let functions = axial_functions(l, kind, &tilted_frame());
                let t = coefficient_matrix(&functions);
                let product = t.transpose() * shell_metric(l, kind) * &t;
                assert_approx_eq!(abs mat => product, Matrix::identity(t.ncols()), 1e-13, "{kind:?}, l = {l}");
            }
        }
    }

    #[test]
    fn test_cartesian_d_in_own_frame() {
        // The five d harmonics as in a spherical shell, then r² normalised: ⟨r²|r²⟩ = 3 · 1 + 6 ·
        // 1/3.
        let functions = axial_functions(2, ShellKind::Cartesian, &IDENTITY_FRAME);
        let d = cartesian_to_spherical(2);
        for (row, function) in functions[..5].iter().enumerate() {
            assert_eq!(function.m, row as i32 - 2);
            for a in 0..6 {
                assert_approx_eq!(function.coefficients[a], d[(row, a)], 1e-15);
            }
        }
        let r_squared = &functions[5];
        assert_eq!(r_squared.m, 0);
        let expected = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0].map(|c| c / 5.0_f64.sqrt());
        for (a, b) in r_squared.coefficients.iter().zip(expected) {
            assert_approx_eq!(*a, b, 1e-15);
        }
    }

    #[test]
    fn test_reflection_parity() {
        // Reflecting in the plane of e₁ and e₂ turns e₃ round: in the frame (e₁, e₂, −e₃) every
        // function is the same up to the sign of its parity.
        let frame = tilted_frame();
        let mut reflected = frame;
        reflected[2] = frame[2].map(|x| -x);
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            for l in 0..=4 {
                let functions = axial_functions(l, kind, &frame);
                for (f, g) in functions.iter().zip(axial_functions(l, kind, &reflected)) {
                    let sign = if f.is_even_in_plane() { 1.0 } else { -1.0 };
                    for (a, b) in f.coefficients.iter().zip(&g.coefficients) {
                        assert_approx_eq!(abs => *b, sign * a, 1e-13, "{kind:?}, l = {l}, m = {}", f.m);
                    }
                }
            }
        }
    }

    #[test]
    fn test_m_under_rotation_about_axis() {
        // In a frame turned by θ about e₃ the azimuth is φ − θ, so cos(m(φ − θ)) gives
        // f′_m = cos(mθ) f_m + sin(mθ) f_−m and sin(m(φ − θ)) gives f′_−m = cos(mθ) f_−m − sin(mθ)
        // f_m (m > 0). This fixes both m and the relative normalisation and sign of f_m and
        // f_−m.
        let theta: f64 = 0.37;
        let frame = tilted_frame();
        let turned = rotated_frame(&frame, theta);
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            for l in 0..=4 {
                let functions = axial_functions(l, kind, &frame);
                let turned_functions = axial_functions(l, kind, &turned);
                for (i, (f, f_turned)) in functions.iter().zip(&turned_functions).enumerate() {
                    let m = f.m;
                    // m runs consecutively within each l − 2k, so −m is 2m places before.
                    let partner = &functions[(i as i32 - 2 * m) as usize];
                    assert_eq!(partner.m, -m);
                    let (cos, sin) = ((m.abs() as f64 * theta).cos(), (m.abs() as f64 * theta).sin());
                    let sign = if m >= 0 { 1.0 } else { -1.0 };
                    for a in 0..f.coefficients.len() {
                        let expected = if m == 0 {
                            f.coefficients[a]
                        } else {
                            cos * f.coefficients[a] + sign * sin * partner.coefficients[a]
                        };
                        assert_approx_eq!(abs => f_turned.coefficients[a], expected, 1e-13, "{kind:?}, l = {l}, m = {m}");
                    }
                }
            }
        }
    }
}
