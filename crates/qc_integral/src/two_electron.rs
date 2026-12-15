//! Electron-repulsion integrals (ERIs) over contracted shells, in chemists' notation
//!
//! ```text
//! (ab|cd) = ∫∫ φ_a(r₁) φ_b(r₁) |r₁ − r₂|⁻¹ φ_c(r₂) φ_d(r₂) d³r₁ d³r₂.
//! ```
//!
//! Both pairs are expanded in Hermite Gaussians (`hermite` module), the bra pair with exponent
//! `p` and centre `P`, the ket pair with `q` and `Q`. For primitives,
//!
//! ```text
//! (ab|cd) = 2π^{5/2} / (p q √(p + q))
//!           Σ_{tuv} E^{ab}_{tuv} Σ_{τνφ} (−1)^{τ+ν+φ} E^{cd}_{τνφ} R_{t+τ, u+ν, v+φ}(α, P − Q),
//! ```
//!
//! with `E_{tuv} = E_t^x E_u^y E_v^z`, the reduced exponent `α = p q / (p + q)` and the Hermite
//! Coulomb integrals `R_{tuv}` of `α` and `P − Q`. The sign comes from the ket's Hermite
//! Gaussians being derivatives with respect to `Q`, while `R` is differentiated with respect to
//! `P − Q`. See Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory* (2000),
//! chapter 9.
//!
//! This module holds the simple reference path for one shell quartet, which a faster path
//! will be tested against.

use std::f64::consts::PI;

use qc_matrix::Matrix;

use crate::boys::boys_reference;
use crate::hermite::{
    HermiteCoulomb,
    HermiteE,
};
use crate::shell::{
    Shell,
    ShellKind,
    cartesian_components,
};
use crate::spherical::cartesian_to_spherical;

/// Returns the electron-repulsion integrals `(ab|cd)` of the shells `[a, b, c, d]`, row-major
/// over the functions of `a`, `b`, `c`, `d` (the index of `d` runs fastest), each shell in its
/// own order (see [`Shell`]).
///
/// This is the reference path: it evaluates the Boys function with [`boys_reference`], rebuilds
/// the ket's Hermite coefficients for every bra primitive pair and allocates its scratch per
/// call, so it is simple rather than fast.
pub(crate) fn electron_repulsion_quartet(shells: [&Shell; 4]) -> Vec<f64> {
    let [a, b, c, d] = shells;
    let l_bra = a.l() + b.l();
    let l_ket = c.l() + d.l();
    // Orders of R_{tuv} needed: t + u + v ≤ l_bra + l_ket.
    let dim = l_bra + l_ket + 1;
    // The ket sums below are indexed by the bra's Hermite indices, t + u + v ≤ l_bra.
    let bra_dim = l_bra + 1;

    let bra_components: Vec<[[usize; 3]; 2]> = component_pairs(a, b);
    let ket_components: Vec<[[usize; 3]; 2]> = component_pairs(c, d);
    let n_ket = ket_components.len();
    let mut block = vec![0.0; bra_components.len() * n_ket];

    let mut e_bra: [HermiteE; 3] = Default::default();
    let mut e_ket: [HermiteE; 3] = Default::default();
    let mut boys = vec![0.0; dim];
    let mut coulomb = HermiteCoulomb::default();
    // For each ket component pair: Σ_{τνφ} (−1)^{τ+ν+φ} E^{cd}_{τνφ} R_{t+τ,u+ν,v+φ} at
    // (t bra_dim + u) bra_dim + v.
    let mut ket_sums = vec![0.0; n_ket * bra_dim.pow(3)];

    for (&alpha, &c_a) in a.exponents().iter().zip(a.coefficients()) {
        for (&beta, &c_b) in b.exponents().iter().zip(b.coefficients()) {
            let p = alpha + beta;
            let center_p = pair_center(alpha, a.center(), beta, b.center());
            fill_hermite_e(&mut e_bra, a, alpha, b, beta);

            for (&gamma, &c_c) in c.exponents().iter().zip(c.coefficients()) {
                for (&delta, &c_d) in d.exponents().iter().zip(d.coefficients()) {
                    let q = gamma + delta;
                    let center_q = pair_center(gamma, c.center(), delta, d.center());
                    fill_hermite_e(&mut e_ket, c, gamma, d, delta);

                    let reduced = p * q / (p + q);
                    let pq: [f64; 3] = std::array::from_fn(|k| center_p[k] - center_q[k]);
                    boys_reference(reduced * pq.iter().map(|x| x * x).sum::<f64>(), &mut boys);
                    coulomb.compute(reduced, pq, &boys);
                    let r = coulomb.values();

                    for (sums, [comp_c, comp_d]) in ket_sums.chunks_exact_mut(bra_dim.pow(3)).zip(&ket_components) {
                        sums.fill(0.0);
                        for (tuv, e) in hermite_terms(&e_ket, *comp_c, *comp_d) {
                            let sign = if tuv.iter().sum::<usize>().is_multiple_of(2) {
                                1.0
                            } else {
                                -1.0
                            };
                            let weight = sign * e;
                            for t in 0..bra_dim {
                                for u in 0..bra_dim - t {
                                    for v in 0..bra_dim - t - u {
                                        let r_index = ((t + tuv[0]) * dim + u + tuv[1]) * dim + v + tuv[2];
                                        sums[(t * bra_dim + u) * bra_dim + v] += weight * r[r_index];
                                    }
                                }
                            }
                        }
                    }

                    let prefactor = c_a * c_b * c_c * c_d * 2.0 * PI.powf(2.5) / (p * q * (p + q).sqrt());
                    for (row, [comp_a, comp_b]) in block.chunks_exact_mut(n_ket).zip(&bra_components) {
                        for (value, sums) in row.iter_mut().zip(ket_sums.chunks_exact(bra_dim.pow(3))) {
                            let sum: f64 = hermite_terms(&e_bra, *comp_a, *comp_b)
                                .map(|([t, u, v], e)| e * sums[(t * bra_dim + u) * bra_dim + v])
                                .sum();
                            *value += prefactor * sum;
                        }
                    }
                }
            }
        }
    }

    let mut dims = shells.map(Shell::n_cartesian);
    for (axis, shell) in shells.into_iter().enumerate() {
        if shell.kind() == ShellKind::Spherical && shell.l() >= 2 {
            block = transform_axis(&block, dims, axis, &cartesian_to_spherical(shell.l()));
            dims[axis] = shell.n_functions();
        }
    }
    block
}

/// Returns the pairs of Cartesian components of `a` and `b`, `b` running fastest.
fn component_pairs(a: &Shell, b: &Shell) -> Vec<[[usize; 3]; 2]> {
    cartesian_components(a.l())
        .flat_map(|comp_a| cartesian_components(b.l()).map(move |comp_b| [comp_a, comp_b]))
        .collect()
}

/// Returns the centre `(α A + β B) / (α + β)` of the product of two primitives.
fn pair_center(alpha: f64, center_a: [f64; 3], beta: f64, center_b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| (alpha * center_a[k] + beta * center_b[k]) / (alpha + beta))
}

/// Fills the Hermite coefficients of the primitive pair `(α on a, β on b)` in all directions.
fn fill_hermite_e(e: &mut [HermiteE; 3], a: &Shell, alpha: f64, b: &Shell, beta: f64) {
    let (center_a, center_b) = (a.center(), b.center());
    for (k, e) in e.iter_mut().enumerate() {
        e.compute(a.l(), b.l(), alpha, beta, center_a[k] - center_b[k]);
    }
}

/// Returns the terms `([t, u, v], E_t^x E_u^y E_v^z)` of the Hermite expansion of the product
/// of the Cartesian components `i` and `j`.
fn hermite_terms(e: &[HermiteE; 3], i: [usize; 3], j: [usize; 3]) -> impl Iterator<Item = ([usize; 3], f64)> {
    (0..=i[0] + j[0]).flat_map(move |t| {
        (0..=i[1] + j[1]).flat_map(move |u| {
            (0..=i[2] + j[2]).map(move |v| {
                let value = e[0].get(i[0], j[0], t) * e[1].get(i[1], j[1], u) * e[2].get(i[2], j[2], v);
                ([t, u, v], value)
            })
        })
    })
}

/// Applies `transformation` (`n_new × dims[axis]`) to index `axis` of the row-major array
/// `block` of shape `dims`, returning the array with that index replaced by one of length
/// `n_new`.
fn transform_axis(block: &[f64], dims: [usize; 4], axis: usize, transformation: &Matrix) -> Vec<f64> {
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

#[cfg(test)]
// Generated file: one shell per line and full `repr` floats are kept as written, so that
// regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        ERI,
        ERI_SPHERICAL,
    };
    use super::*;
    use crate::test_utils::EriSystem;

    /// Relative tolerance for closed forms without cancellation.
    const TOLERANCE: f64 = 1e-12;

    /// Absolute tolerance for whole quartets, whose small elements carry cancellation (see
    /// the one-electron tests). The largest deviation from PySCF is 3.2e-16, on an element of
    /// 0.05 (largest element 1.13); permuted and translated quartets agree to 9e-17.
    const QUARTET_TOLERANCE: f64 = 1e-14;

    fn s_shell(center: [f64; 3], exponent: f64) -> Shell {
        Shell::new(center, 0, ShellKind::Cartesian, vec![exponent], vec![1.0]).unwrap()
    }

    /// Asserts `|computed − reference| ≤ tolerance` elementwise.
    fn assert_close(computed: &[f64], reference: &[f64], tolerance: f64, what: &str) {
        assert_eq!(computed.len(), reference.len(), "{what}: length");
        for (i, (&x, &y)) in computed.iter().zip(reference).enumerate() {
            assert!(
                (x - y).abs() <= tolerance,
                "{what}: element {i}: {x} vs. {y}, difference {:e}",
                x - y
            );
        }
    }

    #[test]
    fn test_s_type_closed_form() {
        // |φ|² of a normalised s primitive with exponent α is a unit charge with exponent 2α.
        // Two such charges with exponents a, b at distance R repel by erf(√γ R) / R with
        // γ = a b / (a + b), i.e. 2 √(γ/π) F_0(γ R²) (2 √(α/π) on one centre with a = b = 2α).
        let (alpha, beta) = (1.3, 0.4);
        let center_b = [0.3, -0.5, 0.9];
        let r2: f64 = center_b.iter().map(|x| x * x).sum();
        let shell_a = s_shell([0.0; 3], alpha);
        let shell_b = s_shell(center_b, beta);
        let gamma = (2.0 * alpha) * (2.0 * beta) / (2.0 * alpha + 2.0 * beta);
        let mut f0 = [0.0];
        boys_reference(gamma * r2, &mut f0);
        let expected = 2.0 * (gamma / PI).sqrt() * f0[0];
        let computed = electron_repulsion_quartet([&shell_a, &shell_a, &shell_b, &shell_b]);
        assert_approx_eq!(computed[0], expected, TOLERANCE);

        let one_centre = electron_repulsion_quartet([&shell_a; 4]);
        assert_approx_eq!(one_centre[0], 2.0 * (alpha / PI).sqrt(), TOLERANCE);
    }

    #[test]
    fn test_distant_charges() {
        // Far apart, the charge distributions φ_a φ_a and φ_b φ_b interact as point charges if
        // they are spherically symmetric: Σ_k (p_k p_k|ss) = 3 / R for Cartesian p and
        // Σ_m (d_m d_m|ss) = 5 / R for spherical d. The Boys argument is large (asymptotic
        // branch) and the Gaussian overlaps across 60 bohr are far below f64 precision.
        let center_a = [0.3, -0.2, 0.1];
        let center_b = [36.3, -48.2, 0.1];
        let r = 60.0;
        let s = Shell::new(center_b, 0, ShellKind::Cartesian, vec![0.9, 0.2], vec![0.5, 0.6]).unwrap();
        for (l, kind) in [(1, ShellKind::Cartesian), (2, ShellKind::Spherical)] {
            let shell = Shell::new(center_a, l, kind, vec![1.1, 0.3], vec![0.4, 0.7]).unwrap();
            let n = shell.n_functions();
            let values = electron_repulsion_quartet([&shell, &shell, &s, &s]);
            // (i i|s s) sits at row-major index (i n + i).
            let trace: f64 = (0..n).map(|i| values[i * n + i]).sum();
            assert_approx_eq!(trace, n as f64 / r, TOLERANCE, "l = {l}");
        }
    }

    #[test]
    fn test_quartets_vs_pyscf() {
        for (name, system) in [("Cartesian", &ERI), ("spherical", &ERI_SPHERICAL)] {
            let shells: Vec<Shell> = system.shells.iter().map(|s| s.shell()).collect();
            for quartet in system.quartets {
                let computed = electron_repulsion_quartet(quartet.shells.map(|i| &shells[i]));
                let what = format!("{name} {:?}", quartet.shells);
                assert_close(&computed, quartet.values, QUARTET_TOLERANCE, &what);
            }
        }
    }

    /// Returns the shells of `system` moved by `shift`, with alternating kinds starting with
    /// spherical.
    fn mixed_shells(system: &EriSystem, shift: [f64; 3]) -> Vec<Shell> {
        let kinds = [ShellKind::Spherical, ShellKind::Cartesian];
        let data = system.shells.iter().enumerate();
        data.map(|(i, s)| {
            let center = std::array::from_fn(|k| s.center[k] + shift[k]);
            Shell::new(center, s.l, kinds[i % 2], s.exponents.to_vec(), s.coefficients.to_vec()).unwrap()
        })
        .collect()
    }

    #[test]
    fn test_permutational_symmetry() {
        // For real functions (ab|cd) = (ba|cd) = (ab|dc) = (ba|dc) = (cd|ab) = (dc|ab) =
        // (cd|ba) = (dc|ba). Each permutation runs the recurrences with other angular momenta
        // on bra and ket and transforms other indices to spherical functions.
        let shells = mixed_shells(&ERI, [0.0; 3]);
        let permutations = [
            [1, 0, 2, 3],
            [0, 1, 3, 2],
            [1, 0, 3, 2],
            [2, 3, 0, 1],
            [3, 2, 0, 1],
            [2, 3, 1, 0],
            [3, 2, 1, 0],
        ];
        for quartet in [[3, 6, 8, 9], [4, 9, 8, 5], [6, 4, 7, 2]] {
            let quartet = quartet.map(|i| &shells[i]);
            let dims = quartet.map(Shell::n_functions);
            let original = electron_repulsion_quartet(quartet);
            for permutation in permutations {
                let permuted = electron_repulsion_quartet(permutation.map(|k| quartet[k]));
                let permuted_dims = permutation.map(|k| dims[k]);
                // Element `index` of the original sits at `index[permutation[k]]` along axis k.
                let reordered: Vec<f64> = multi_indices(dims)
                    .map(|index| permuted[flat_index(permutation.map(|k| index[k]), permuted_dims)])
                    .collect();
                let what = format!("{:?} permuted by {permutation:?}", quartet.map(Shell::l));
                assert_close(&reordered, &original, QUARTET_TOLERANCE, &what);
            }
        }
    }

    /// Returns all multi-indices of a row-major array of shape `dims`, in storage order.
    fn multi_indices(dims: [usize; 4]) -> impl Iterator<Item = [usize; 4]> {
        (0..dims.iter().product()).map(move |mut flat| {
            let mut index = [0; 4];
            for axis in (0..4).rev() {
                index[axis] = flat % dims[axis];
                flat /= dims[axis];
            }
            index
        })
    }

    fn flat_index(index: [usize; 4], dims: [usize; 4]) -> usize {
        (0..4).fold(0, |flat, axis| flat * dims[axis] + index[axis])
    }

    #[test]
    fn test_translation_invariance() {
        let unshifted = mixed_shells(&ERI, [0.0; 3]);
        let shifted = mixed_shells(&ERI, [1.3, -0.7, 2.1]);
        for quartet in [[2, 5, 7, 9], [4, 6, 4, 7]] {
            let original = electron_repulsion_quartet(quartet.map(|i| &unshifted[i]));
            let moved = electron_repulsion_quartet(quartet.map(|i| &shifted[i]));
            assert_close(&moved, &original, QUARTET_TOLERANCE, &format!("{quartet:?}"));
        }
    }
}
