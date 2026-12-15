//! One-electron integrals over contracted Cartesian shells: overlap and kinetic energy.
//!
//! Each matrix is indexed by basis functions in shell order, with the functions of a shell in
//! the order of [`cartesian_components`]. Shell pairs are expanded in Hermite Gaussians (see
//! the `hermite` module): with the one-dimensional overlaps `S_ij = E_0^{ij} √(π / p)` the
//! three-dimensional integrals factorise into products over `x`, `y` and `z`.

use std::f64::consts::PI;

use faer::Mat;

use crate::hermite::HermiteE;
use crate::shell::{
    Shell,
    cartesian_components,
};

/// Returns the overlap matrix `S_μν = ⟨φ_μ|φ_ν⟩` of the Cartesian functions of `shells`.
///
/// The diagonal is 1 for the axial functions `x^l`, `y^l`, `z^l` and smaller for the others
/// (see the normalisation on [`Shell`]).
///
/// # Examples
///
/// ```
/// use qc_integral::{
///     Shell,
///     overlap,
/// };
///
/// let p = Shell::new([0.0; 3], 1, vec![0.8], vec![1.0])?;
/// let s = overlap(&[p]);
/// assert!((s[(0, 0)] - 1.0).abs() < 1e-14 && s[(0, 1)] == 0.0);
/// # Ok::<(), qc_integral::ShellError>(())
/// ```
pub fn overlap(shells: &[Shell]) -> Mat<f64> {
    symmetric_matrix(shells, 0, |e, _, a, b| {
        overlap_1d(e, 0, a, b) * overlap_1d(e, 1, a, b) * overlap_1d(e, 2, a, b)
    })
}

/// Returns the kinetic-energy matrix `T_μν = ⟨φ_μ|−½∇²|φ_ν⟩` (Eₕ) of the Cartesian functions of
/// `shells`.
///
/// The Laplacian acts on the ket. With `G_j = x^j exp(−β x²)` (centre at the origin),
/// `∂²G_j/∂x² = j(j − 1) G_{j−2} − 2β(2j + 1) G_j + 4β² G_{j+2}`, so each direction needs the
/// one-dimensional overlaps up to `j + 2`.
pub fn kinetic(shells: &[Shell]) -> Mat<f64> {
    symmetric_matrix(shells, 2, |e, beta, a, b| {
        let s = [0, 1, 2].map(|k| overlap_1d(e, k, a, b));
        let d = [0, 1, 2].map(|k| {
            let (i, j) = (a[k], b[k]);
            let mut value = 4.0 * beta * beta * e[k].get(i, j + 2, 0) - 2.0 * beta * (2 * j + 1) as f64 * e[k].get(i, j, 0);
            if j >= 2 {
                value += (j * (j - 1)) as f64 * e[k].get(i, j - 2, 0);
            }
            value
        });
        -0.5 * (d[0] * s[1] * s[2] + s[0] * d[1] * s[2] + s[0] * s[1] * d[2])
    })
}

/// Returns `E_0^{ij}` in direction `k` for the components `a` (bra) and `b` (ket).
#[inline]
fn overlap_1d(e: &[HermiteE; 3], k: usize, a: [usize; 3], b: [usize; 3]) -> f64 {
    e[k].get(a[k], b[k], 0)
}

/// Builds the symmetric matrix of a one-electron operator from its shell-pair blocks.
///
/// `primitive(e, β, a, b)` returns the integral over the unnormalised primitives with ket
/// exponent `β` and Cartesian components `a`, `b`, divided by `(π / p)^{3/2}`, from the Hermite
/// tables `e` of the three directions. The tables are filled up to `l_ket + extra_j` on the ket.
fn symmetric_matrix<F>(shells: &[Shell], extra_j: usize, primitive: F) -> Mat<f64>
where
    F: Fn(&[HermiteE; 3], f64, [usize; 3], [usize; 3]) -> f64,
{
    let offsets: Vec<usize> = shells
        .iter()
        .scan(0, |offset, shell| {
            let start = *offset;
            *offset += shell.n_cartesian();
            Some(start)
        })
        .collect();
    let n = shells.iter().map(Shell::n_cartesian).sum();
    let mut matrix = Mat::zeros(n, n);

    let mut e: [HermiteE; 3] = Default::default();
    let mut block = Vec::new();
    for (a, (shell_a, &offset_a)) in shells.iter().zip(&offsets).enumerate() {
        for (shell_b, &offset_b) in shells[a..].iter().zip(&offsets[a..]) {
            let n_b = shell_b.n_cartesian();
            block.clear();
            block.resize(shell_a.n_cartesian() * n_b, 0.0);
            shell_pair_block(shell_a, shell_b, extra_j, &mut e, &mut block, &primitive);

            for (i, row) in block.chunks_exact(n_b).enumerate() {
                for (j, &value) in row.iter().enumerate() {
                    matrix[(offset_a + i, offset_b + j)] = value;
                    matrix[(offset_b + j, offset_a + i)] = value;
                }
            }
        }
    }
    matrix
}

/// Adds the contracted integrals of the pair `(a, b)` to `block`, row-major with the
/// components of `a` as rows.
fn shell_pair_block<F>(a: &Shell, b: &Shell, extra_j: usize, e: &mut [HermiteE; 3], block: &mut [f64], primitive: &F)
where
    F: Fn(&[HermiteE; 3], f64, [usize; 3], [usize; 3]) -> f64,
{
    let n_b = b.n_cartesian();
    let (center_a, center_b) = (a.center(), b.center());
    for (&alpha, &c_a) in a.exponents().iter().zip(a.coefficients()) {
        for (&beta, &c_b) in b.exponents().iter().zip(b.coefficients()) {
            for (k, e) in e.iter_mut().enumerate() {
                e.compute(a.l(), b.l() + extra_j, alpha, beta, center_a[k] - center_b[k]);
            }
            let prefactor = c_a * c_b * (PI / (alpha + beta)).powf(1.5);
            for (i, component_a) in cartesian_components(a.l()).enumerate() {
                for (j, component_b) in cartesian_components(b.l()).enumerate() {
                    block[i * n_b + j] += prefactor * primitive(e, beta, component_a, component_b);
                }
            }
        }
    }
}

#[cfg(test)]
// Generated file: one shell per line and full `repr` floats are kept as written, so that
// regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        H2O_STO3G,
        HIGH_L,
    };
    use super::*;

    /// Relative tolerance for closed forms and identities without cancellation.
    const TOLERANCE: f64 = 1e-12;

    /// Absolute tolerance for whole matrices. Small off-diagonal elements come from sums with
    /// cancellation, so their relative error is not meaningful (up to 1.6e-12 against PySCF for
    /// an element of 2e-5). The largest absolute deviation from PySCF is 1.4e-14, on a kinetic
    /// diagonal element of about 29 Eₕ.
    const MATRIX_TOLERANCE: f64 = 1e-13;

    /// Asserts `|computed − reference| ≤ MATRIX_TOLERANCE` elementwise.
    fn assert_matrix_close(computed: Mat<f64>, reference: Mat<f64>, what: &str) {
        let zeros = Mat::zeros(reference.nrows(), reference.ncols());
        // A zero reference makes the macro compare absolutely.
        assert_approx_eq!(mat => computed - reference, zeros, MATRIX_TOLERANCE, "{what}");
    }

    #[test]
    fn test_s_type_closed_forms() {
        // For normalised s primitives with exponents a, b at distance R:
        // S = (4ab / p²)^{3/4} exp(−μR²), T = μ (3 − 2μR²) S, with p = a + b, μ = ab / p.
        let (a, b) = (1.3_f64, 0.4_f64);
        let center_b = [0.3, -0.5, 0.9];
        let shells = [
            Shell::new([0.0; 3], 0, vec![a], vec![1.0]).unwrap(),
            Shell::new(center_b, 0, vec![b], vec![1.0]).unwrap(),
        ];
        let (p, mu) = (a + b, a * b / (a + b));
        let r2: f64 = center_b.iter().map(|x| x * x).sum();
        let s = (4.0 * a * b / (p * p)).powf(0.75) * (-mu * r2).exp();

        assert_approx_eq!(overlap(&shells)[(0, 1)], s, TOLERANCE);
        assert_approx_eq!(kinetic(&shells)[(0, 1)], mu * (3.0 - 2.0 * mu * r2) * s, TOLERANCE);
        // Diagonal: S = 1, T = 3a/2.
        assert_approx_eq!(kinetic(&shells)[(0, 0)], 1.5 * a, TOLERANCE);
    }

    #[test]
    fn test_overlap_diagonal_normalisation() {
        // ⟨x^i y^j z^k|x^i y^j z^k⟩ = (2i − 1)!! (2j − 1)!! (2k − 1)!! / (2l − 1)!!.
        let double_factorial = |n: usize| (1..2 * n).step_by(2).map(|k| k as f64).product::<f64>();
        for l in 0..=5 {
            let shell = Shell::new([0.2, -0.1, 0.4], l, vec![3.1, 0.9, 0.25], vec![0.2, 0.5, 0.4]).unwrap();
            let s = overlap(&[shell]);
            for (n, [i, j, k]) in cartesian_components(l).enumerate() {
                let expected = double_factorial(i) * double_factorial(j) * double_factorial(k) / double_factorial(l);
                assert_approx_eq!(s[(n, n)], expected, TOLERANCE, "l = {l}, component {n}");
            }
        }
    }

    #[test]
    fn test_one_electron_vs_pyscf() {
        for (name, system) in [("H2O STO-3G", &H2O_STO3G), ("high l", &HIGH_L)] {
            let shells = system.shells();
            assert_matrix_close(overlap(&shells), system.matrix(system.overlap), &format!("{name} overlap"));
            assert_matrix_close(kinetic(&shells), system.matrix(system.kinetic), &format!("{name} kinetic"));
        }
    }

    #[test]
    fn test_shell_order_permutation() {
        // Reversing the shell order swaps bra and ket of every off-diagonal block, so the
        // recurrences run with the angular momenta exchanged. The matrices must only permute.
        let shells = HIGH_L.shells();
        let reversed: Vec<Shell> = shells.iter().rev().cloned().collect();
        let n = HIGH_L.n_functions();
        // Basis-function index in the reversed order for each original index.
        let mut permutation = Vec::with_capacity(n);
        let mut offset = n;
        for shell in &shells {
            offset -= shell.n_cartesian();
            permutation.extend(offset..offset + shell.n_cartesian());
        }
        for (name, f) in [("overlap", overlap as fn(&[Shell]) -> Mat<f64>), ("kinetic", kinetic)] {
            let (original, swapped) = (f(&shells), f(&reversed));
            let permuted = Mat::from_fn(n, n, |i, j| swapped[(permutation[i], permutation[j])]);
            assert_matrix_close(permuted, original, name);
        }
    }

    #[test]
    fn test_no_shells() {
        assert_eq!(overlap(&[]).nrows(), 0);
        assert_eq!(kinetic(&[]).ncols(), 0);
    }
}
