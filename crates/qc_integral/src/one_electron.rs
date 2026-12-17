//! One-electron integrals over contracted shells: attraction to point charges and Gaussian-smeared
//! charges.
//!
//! Each matrix is indexed by the functions of an [`AoBasis`]. Integrals are computed over Cartesian
//! components and then transformed ([`AoBasis::matrix_from_shell_pairs`]). Shell pairs are expanded
//! in Hermite Gaussians (`hermite` module), so that the potential of a charge becomes a sum over
//! Hermite Coulomb integrals `R_{tuv}`.

use std::f64::consts::PI;

use qc_matrix::Matrix;
use qc_shell::{
    AoBasis,
    PairSymmetry,
    Shell,
    cartesian_components,
};

use crate::boys::BoysTable;
use crate::hermite::{
    HermiteCoulomb,
    HermiteE,
};

/// A point charge, such as a nucleus, as a source of an electrostatic potential.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointCharge {
    /// Charge in units of the elementary charge, positive for nuclei.
    pub charge: f64,
    /// Position in bohr.
    pub position: [f64; 3],
}

/// A charge with the Gaussian density `q (α/π)^{3/2} exp(−α |r − C|²)`, as a source of an
/// electrostatic potential.
///
/// Its potential `q erf(√α |r − C|) / |r − C|` is finite everywhere and approaches that of a
/// [`PointCharge`] at distances beyond `1/√α`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCharge {
    /// Total charge `q` in units of the elementary charge, positive for nuclei.
    pub charge: f64,
    /// Exponent `α` of the density in bohr⁻².
    pub exponent: f64,
    /// Centre `C` in bohr.
    pub position: [f64; 3],
}

/// Returns the matrix `V_μν = ⟨φ_μ|−Σ_C Z_C / |r − C||φ_ν⟩` (Eₕ) of the potential energy of an
/// electron in the field of the point `charges`, over the functions of `basis`.
///
/// With the nuclei as charges this is the nuclear-attraction matrix. For a primitive pair with
/// Gaussian product exponent `p` and centre `P`, the integral of each charge is
/// `−Z_C (2π / p) Σ_{tuv} E_t^x E_u^y E_v^z R_{tuv}(P − C)`. The `R_{tuv}` of all charges are
/// summed with their charges first, so the sum over `tuv` runs once per component pair. The
/// Boys function comes from a [`BoysTable`] built for the highest angular momentum of `basis`.
///
/// # Panics
///
/// Panics if a charge position is not finite.
pub fn nuclear_attraction(basis: &AoBasis, charges: &[PointCharge]) -> Matrix {
    let sources = charges
        .iter()
        .map(|c| ChargeSource {
            charge: c.charge,
            exponent: None,
            position: c.position,
        })
        .collect();
    charge_attraction(basis, sources)
}

/// Returns the matrix `V_μν = ⟨φ_μ|−Σ_C q_C erf(√α_C |r − C|) / |r − C||φ_ν⟩` (Eₕ) of the
/// potential energy of an electron in the field of Gaussian-smeared `charges`, over the functions
/// of `basis`.
///
/// The integral of each charge is that of a point charge, see [`nuclear_attraction`], with the
/// exponent `p` in `R_{tuv}` replaced by `ρ = p α / (p + α)`, times `√(ρ / p)`. For the Boys
/// function this means `F_m(T) → (α / (p + α))^{m + 1/2} F_m(T α / (p + α))`
/// (<https://arxiv.org/abs/2603.16989>, eq. 11).
///
/// # Panics
///
/// Panics if a charge position is not finite or an exponent is not positive and finite.
///
/// # Examples
///
/// ```
/// use qc_integral::{
///     GaussianCharge,
///     gaussian_charge_attraction,
/// };
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
///
/// // A normalised s function with exponent a has the density of a Gaussian charge with exponent
/// // 2a. Two such charges with the same exponent α and centre repel each other by √(2α/π).
/// let s = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.5], vec![1.0])?;
/// let charge = GaussianCharge {
///     charge: -1.0,
///     exponent: 1.0,
///     position: [0.0; 3],
/// };
/// let v = gaussian_charge_attraction(&AoBasis::new(vec![s]), &[charge]);
/// assert!((v[(0, 0)] - (2.0 / std::f64::consts::PI).sqrt()).abs() < 1e-14);
/// # Ok::<(), qc_shell::ShellError>(())
/// ```
pub fn gaussian_charge_attraction(basis: &AoBasis, charges: &[GaussianCharge]) -> Matrix {
    assert!(
        charges.iter().all(|c| c.exponent > 0.0 && c.exponent.is_finite()),
        "Gaussian charge exponents must be positive and finite"
    );
    let sources = charges
        .iter()
        .map(|c| ChargeSource {
            charge: c.charge,
            exponent: Some(c.exponent),
            position: c.position,
        })
        .collect();
    charge_attraction(basis, sources)
}

/// Returns the potential-energy matrix of an electron in the field of `charges`.
fn charge_attraction(basis: &AoBasis, charges: Vec<ChargeSource>) -> Matrix {
    assert!(
        charges.iter().all(|c| c.position.iter().all(|x| x.is_finite())),
        "charge positions must be finite"
    );
    let l_max = basis.shells().iter().map(Shell::l).max().unwrap_or(0);
    let mut operator = ChargeAttraction {
        charges,
        boys_table: BoysTable::new(2 * l_max),
        boys: Vec::new(),
        coulomb: HermiteCoulomb::default(),
        weighted: Vec::new(),
        dim: 0,
    };
    let mut e: [HermiteE; 3] = Default::default();
    basis.matrix_from_shell_pairs(PairSymmetry::Symmetric, |a, b, block| {
        operator.add_shell_pair(a, b, &mut e, block);
    })
}

/// Data of one primitive pair, shared by all its Cartesian component pairs.
struct PrimitivePair {
    /// Exponent of the Gaussian product, `p = α + β`.
    p: f64,
    /// Centre of the Gaussian product, `P = (α A + β B) / p`.
    center: [f64; 3],
    /// `l_bra + l_ket`.
    l_total: usize,
}

/// A point charge or a Gaussian-smeared one.
struct ChargeSource {
    charge: f64,
    /// Exponent `α` of a Gaussian density, `None` for a point charge.
    exponent: Option<f64>,
    position: [f64; 3],
}

struct ChargeAttraction {
    charges: Vec<ChargeSource>,
    boys_table: BoysTable,
    /// Scratch for `F_0..F_{l_total}`.
    boys: Vec<f64>,
    coulomb: HermiteCoulomb,
    /// `Σ_C Z_C √(ρ/p) R_{tuv}(ρ, P − C)` of the current primitive pair, layout of
    /// [`HermiteCoulomb::values`]. For point charges `ρ = p`.
    weighted: Vec<f64>,
    /// `l_total + 1` of the current primitive pair.
    dim: usize,
}

impl ChargeAttraction {
    /// Adds the contracted integrals of the pair `(a, b)` to `block`, row-major with the
    /// components of `a` as rows.
    fn add_shell_pair(&mut self, a: &Shell, b: &Shell, e: &mut [HermiteE; 3], block: &mut [f64]) {
        let n_b = b.n_cartesian();
        let (center_a, center_b) = (a.center(), b.center());
        for (&alpha, &c_a) in a.exponents().iter().zip(a.coefficients()) {
            for (&beta, &c_b) in b.exponents().iter().zip(b.coefficients()) {
                for (k, e) in e.iter_mut().enumerate() {
                    e.compute(a.l(), b.l(), alpha, beta, center_a[k] - center_b[k]);
                }
                let p = alpha + beta;
                let pair = PrimitivePair {
                    p,
                    center: std::array::from_fn(|k| (alpha * center_a[k] + beta * center_b[k]) / p),
                    l_total: a.l() + b.l(),
                };
                let prefactor = c_a * c_b * self.prepare(&pair);
                for (i, component_a) in cartesian_components(a.l()).enumerate() {
                    for (j, component_b) in cartesian_components(b.l()).enumerate() {
                        block[i * n_b + j] += prefactor * self.integral(e, component_a, component_b);
                    }
                }
            }
        }
    }

    /// Sums the Hermite Coulomb integrals of all charges for a new primitive pair and returns the
    /// factor common to all its component pairs.
    fn prepare(&mut self, pair: &PrimitivePair) -> f64 {
        let dim = pair.l_total + 1;
        self.dim = dim;
        self.boys.resize(dim, 0.0);
        self.weighted.clear();
        self.weighted.resize(dim.pow(3), 0.0);
        for source in &self.charges {
            let pc: [f64; 3] = std::array::from_fn(|k| pair.center[k] - source.position[k]);
            // ρ/p = α/(p + α), which is 1 for a point charge.
            let ratio = source.exponent.map_or(1.0, |alpha| alpha / (pair.p + alpha));
            let rho = pair.p * ratio;
            let t = rho * pc.iter().map(|x| x * x).sum::<f64>();
            self.boys_table.evaluate(t, &mut self.boys);
            self.coulomb.compute(rho, pc, &self.boys);
            let weight = source.charge * ratio.sqrt();
            for (w, r) in self.weighted.iter_mut().zip(self.coulomb.values()) {
                *w += weight * r;
            }
        }
        -2.0 * PI / pair.p
    }

    /// Returns the integral over the unnormalised primitives with Cartesian components `a`
    /// (bra) and `b` (ket), divided by the factor returned by [`Self::prepare`].
    fn integral(&self, e: &[HermiteE; 3], a: [usize; 3], b: [usize; 3]) -> f64 {
        let dim = self.dim;
        let mut sum = 0.0;
        for t in 0..=a[0] + b[0] {
            let e_t = e[0].get(a[0], b[0], t);
            for u in 0..=a[1] + b[1] {
                let e_tu = e_t * e[1].get(a[1], b[1], u);
                let row = &self.weighted[(t * dim + u) * dim..][..=a[2] + b[2]];
                for (v, w) in row.iter().enumerate() {
                    sum += e_tu * e[2].get(a[2], b[2], v) * w;
                }
            }
        }
        sum
    }
}

#[cfg(test)]
// Generated file: one shell per line and full `repr` floats are kept as written, so that
// regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_shell::{
        ShellKind,
        cartesian_to_spherical,
    };
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        H2O_STO3G,
        HIGH_L,
        HIGH_L_SPHERICAL,
    };
    use super::*;
    use crate::test_utils::System;
    use crate::two_electron::electron_repulsion_quartet;

    /// Relative tolerance for closed forms and identities without cancellation.
    const TOLERANCE: f64 = 1e-12;

    /// Absolute tolerance for whole potential matrices, whose elements reach 62 Eₕ. The largest
    /// error against the mpmath reference values is 1.1e-14, on a spherical f–f diagonal element
    /// of −13.2 Eₕ.
    const POTENTIAL_TOLERANCE: f64 = 5e-14;

    #[test]
    fn test_s_type_closed_form() {
        // For normalised s primitives with exponents a, b at distance R, with p = a + b and
        // μ = ab / p: V = −Z (2π / p) (2a/π)^{3/4} (2b/π)^{3/4} exp(−μR²) F_0(p |P − C|²).
        let (a, b) = (1.3_f64, 0.4_f64);
        let center_b = [0.3, -0.5, 0.9];
        let basis = AoBasis::new(vec![
            Shell::new([0.0; 3], 0, ShellKind::Cartesian, vec![a], vec![1.0]).unwrap(),
            Shell::new(center_b, 0, ShellKind::Cartesian, vec![b], vec![1.0]).unwrap(),
        ]);
        let (p, mu) = (a + b, a * b / (a + b));
        let r2: f64 = center_b.iter().map(|x| x * x).sum();
        let charge = PointCharge {
            charge: 2.5,
            position: [-0.4, 0.2, 0.6],
        };
        let center_p = center_b.map(|x| b * x / p);
        let pc2: f64 = (0..3).map(|k| (center_p[k] - charge.position[k]).powi(2)).sum();
        let mut f0 = [0.0];
        crate::boys::boys_reference(p * pc2, &mut f0);
        let norms = (4.0 * a * b / (PI * PI)).powf(0.75);
        let v = -charge.charge * 2.0 * PI / p * norms * (-mu * r2).exp() * f0[0];
        assert_approx_eq!(nuclear_attraction(&basis, &[charge])[(0, 1)], v, TOLERANCE);
    }

    #[test]
    fn test_distant_charge() {
        // Outside a spherically symmetric charge distribution its potential is that of a point
        // charge. This holds for an s function and for the sum of the three p functions on
        // one centre; the Gaussian tails at 60 bohr are far below f64 precision. The large
        // Boys argument p R² exercises the asymptotic branch.
        let center = [0.3, -0.2, 0.1];
        let basis = AoBasis::new(vec![
            Shell::new(center, 0, ShellKind::Cartesian, vec![1.1, 0.3], vec![0.5, 0.6]).unwrap(),
            Shell::new(center, 1, ShellKind::Cartesian, vec![0.8, 0.2], vec![0.4, 0.7]).unwrap(),
        ]);
        let charge = PointCharge {
            charge: 3.0,
            position: [36.3, -48.2, 0.1],
        };
        let r = 60.0;
        let v = nuclear_attraction(&basis, &[charge]);
        assert_approx_eq!(v[(0, 0)], -charge.charge / r, TOLERANCE);
        assert_approx_eq!(v[(1, 1)] + v[(2, 2)] + v[(3, 3)], -3.0 * charge.charge / r, TOLERANCE);
    }

    #[test]
    fn test_nuclear_attraction_is_linear_in_charges() {
        let basis = HIGH_L.basis();
        let [first, rest @ ..] = HIGH_L.charges else {
            panic!("HIGH_L has charges");
        };
        let doubled = PointCharge {
            charge: 2.0 * first.charge,
            ..*first
        };
        let sum = nuclear_attraction(&basis, &[*first]) + nuclear_attraction(&basis, rest);
        let all = nuclear_attraction(&basis, HIGH_L.charges);
        assert_approx_eq!(abs mat => all, sum, POTENTIAL_TOLERANCE, "sum of charges");
        assert_approx_eq!(
            abs mat => nuclear_attraction(&basis, &[doubled]),
            nuclear_attraction(&basis, &[*first, *first]),
            POTENTIAL_TOLERANCE,
            "doubled charge",
        );
        let n = basis.n_functions();
        assert_eq!(nuclear_attraction(&basis, &[]), Matrix::zeros(n, n), "no charges");
    }

    #[test]
    #[should_panic(expected = "charge positions must be finite")]
    fn test_non_finite_charge_position_panics() {
        let shell = Shell::new([0.0; 3], 0, ShellKind::Cartesian, vec![1.0], vec![1.0]).unwrap();
        let charge = PointCharge {
            charge: 1.0,
            position: [0.0, f64::NAN, 0.0],
        };
        nuclear_attraction(&AoBasis::new(vec![shell]), &[charge]);
    }

    #[test]
    fn test_gaussian_charges_vs_electron_repulsion() {
        // The square of a normalised s function with exponent α/2 is the density of a unit charge
        // with exponent α, so the attraction is −Σ_C q_C (μν|s_C s_C). Exponents from very diffuse
        // to tight, positive and negative charges, on and off the centres of the shells.
        let charges = [
            (-1.3, 0.04, HIGH_L.shells[0].center),
            (2.0, 1.1, [0.5, -1.2, 0.8]),
            (-0.6, 900.0, HIGH_L.shells[5].center),
        ]
        .map(|(charge, exponent, position)| GaussianCharge {
            charge,
            exponent,
            position,
        });
        for system in [&HIGH_L, &HIGH_L_SPHERICAL] {
            let basis = system.basis();
            let shells = basis.shells();
            let mut expected = Matrix::zeros(basis.n_functions(), basis.n_functions());
            for charge in &charges {
                let exponents = vec![charge.exponent / 2.0];
                let s = Shell::new(charge.position, 0, ShellKind::Spherical, exponents, vec![1.0]).unwrap();
                for (a, shell_a) in shells.iter().enumerate() {
                    for (b, shell_b) in shells.iter().enumerate() {
                        let block = electron_repulsion_quartet([shell_a, shell_b, &s, &s]);
                        let mut values = block.iter();
                        for mu in basis.functions(a) {
                            for nu in basis.functions(b) {
                                expected[(mu, nu)] -= charge.charge * values.next().unwrap();
                            }
                        }
                    }
                }
            }
            let computed = gaussian_charge_attraction(&basis, &charges);
            assert_approx_eq!(abs mat => computed, expected, POTENTIAL_TOLERANCE, "{:?}", shells[0].kind());
        }
    }

    #[test]
    fn test_tight_gaussian_charge_is_a_point_charge() {
        // The relative difference is of order p/α.
        let basis = HIGH_L.basis();
        let smeared: Vec<GaussianCharge> = HIGH_L
            .charges
            .iter()
            .map(|c| GaussianCharge {
                charge: c.charge,
                exponent: 1e16,
                position: c.position,
            })
            .collect();
        assert_approx_eq!(
            abs mat => gaussian_charge_attraction(&basis, &smeared),
            nuclear_attraction(&basis, HIGH_L.charges),
            POTENTIAL_TOLERANCE
        );
    }

    #[test]
    #[should_panic(expected = "exponents must be positive and finite")]
    fn test_gaussian_charge_without_width_panics() {
        let charge = GaussianCharge {
            charge: 1.0,
            exponent: 0.0,
            position: [0.0; 3],
        };
        gaussian_charge_attraction(&HIGH_L.basis(), &[charge]);
    }

    /// Returns the basis of `system` with the kind of shell `i` set to `kind(i)`.
    fn basis_with_kinds(system: &System, kind: impl Fn(usize) -> ShellKind) -> AoBasis {
        let data = system.shells.iter().enumerate();
        data.map(|(i, s)| Shell::new(s.center, s.l, kind(i), s.exponents.to_vec(), s.coefficients.to_vec()).unwrap())
            .collect()
    }

    #[test]
    fn test_mixed_kinds() {
        // For any mix of kinds, M = T M_cart Tᵀ, where M_cart is the matrix over the Cartesian
        // versions of the shells and T is block diagonal with `cartesian_to_spherical(l)` for
        // the spherical shells and the identity for the Cartesian ones. Alternating kinds give
        // spherical–Cartesian, Cartesian–spherical and equal-kind blocks of all sizes.
        let alternating = |i: usize| {
            if i.is_multiple_of(2) {
                ShellKind::Spherical
            } else {
                ShellKind::Cartesian
            }
        };
        let mixed = basis_with_kinds(&HIGH_L, alternating);
        let cartesian = HIGH_L.basis();

        let mut t = Matrix::zeros(mixed.n_functions(), cartesian.n_functions());
        for (index, shell) in mixed.shells().iter().enumerate() {
            let block = match shell.kind() {
                ShellKind::Spherical => cartesian_to_spherical(shell.l()),
                ShellKind::Cartesian => Matrix::identity(shell.n_cartesian()),
            };
            let (row, col) = (mixed.functions(index).start, cartesian.functions(index).start);
            t.submatrix_mut(row, col, block.nrows(), block.ncols())
                .copy_from(block.as_ref());
        }

        assert_approx_eq!(
            abs mat => nuclear_attraction(&mixed, HIGH_L.charges),
            &t * nuclear_attraction(&cartesian, HIGH_L.charges) * t.transpose(),
            POTENTIAL_TOLERANCE
        );
    }

    #[test]
    fn test_nuclear_attraction_vs_mpmath() {
        let systems = [
            ("H2O STO-3G", &H2O_STO3G),
            ("high l", &HIGH_L),
            ("high l spherical", &HIGH_L_SPHERICAL),
        ];
        for (name, system) in systems {
            let basis = system.basis();
            assert_approx_eq!(
                abs mat => nuclear_attraction(&basis, system.charges),
                system.matrix(system.nuclear_attraction),
                POTENTIAL_TOLERANCE,
                "{name}"
            );
        }
    }

    #[test]
    fn test_shell_order_permutation() {
        // Reversing the shell order swaps bra and ket of every off-diagonal block, so the
        // recurrences run with the angular momenta exchanged and spherical shells are
        // transformed on the other side. The matrix must only permute.
        for system in [&HIGH_L, &HIGH_L_SPHERICAL] {
            let basis = system.basis();
            let shells = basis.shells();
            let reversed: AoBasis = shells.iter().rev().cloned().collect();
            let n = basis.n_functions();
            // Basis-function index in the reversed order for each original index.
            let permutation: Vec<usize> = (0..shells.len()).rev().flat_map(|shell| reversed.functions(shell)).collect();
            let original = nuclear_attraction(&basis, system.charges);
            let swapped = nuclear_attraction(&reversed, system.charges);
            let permuted = Matrix::from_fn(n, n, |i, j| swapped[(permutation[i], permutation[j])]);
            assert_approx_eq!(abs mat => permuted, original, POTENTIAL_TOLERANCE, "{:?}", shells[0].kind());
        }
    }

    #[test]
    fn test_no_shells() {
        let basis = AoBasis::new(Vec::new());
        assert_eq!(nuclear_attraction(&basis, HIGH_L.charges).nrows(), 0);
    }
}
