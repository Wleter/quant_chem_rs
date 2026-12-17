//! One-electron integrals over contracted shells: overlap, kinetic energy and attraction to
//! point charges and Gaussian-smeared charges.
//!
//! Each matrix is indexed by basis functions in shell order, with the functions of a shell in
//! its own order (see [`Shell`]): Cartesian components for Cartesian shells, real solid
//! harmonics for spherical ones. Integrals are computed over Cartesian components and then
//! transformed (`spherical` module). Shell pairs are expanded in Hermite Gaussians (`hermite`
//! module): with the one-dimensional overlaps `S_ij = E_0^{ij} √(π / p)` the overlap and kinetic
//! integrals factorise into products over `x`, `y` and `z`, and the potential of a point charge
//! becomes a sum over Hermite Coulomb integrals `R_{tuv}`.

use std::f64::consts::PI;

use qc_matrix::{
    Matrix,
    MatrixRef,
};

use crate::boys::BoysTable;
use crate::hermite::{
    HermiteCoulomb,
    HermiteE,
};
use crate::shell::{
    Shell,
    ShellKind,
    cartesian_components,
    function_offsets,
};
use crate::spherical::cartesian_to_spherical;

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

/// Returns the overlap matrix `S_μν = ⟨φ_μ|φ_ν⟩` of the functions of `shells`.
///
/// The diagonal is 1 for spherical functions and for the axial Cartesian functions `x^l`, `y^l`,
/// `z^l`, and smaller for the other Cartesian ones (see the normalisation on [`Shell`]).
///
/// # Examples
///
/// ```
/// use qc_integral::{
///     Shell,
///     ShellKind,
///     overlap,
/// };
///
/// // The five spherical d functions on one centre are orthonormal.
/// let d = Shell::new([0.0; 3], 2, ShellKind::Spherical, vec![0.8], vec![1.0])?;
/// let s = overlap(&[d]);
/// assert_eq!(s.nrows(), 5);
/// assert!((s[(2, 2)] - 1.0).abs() < 1e-14 && s[(0, 1)].abs() < 1e-14);
/// # Ok::<(), qc_integral::ShellError>(())
/// ```
pub fn overlap(shells: &[Shell]) -> Matrix {
    symmetric_matrix(shells, &mut Overlap)
}

/// Returns the kinetic-energy matrix `T_μν = ⟨φ_μ|−½∇²|φ_ν⟩` (Eₕ) of the functions of `shells`.
///
/// The Laplacian acts on the ket. With `G_j = x^j exp(−β x²)` (centre at the origin),
/// `∂²G_j/∂x² = j(j − 1) G_{j−2} − 2β(2j + 1) G_j + 4β² G_{j+2}`, so each direction needs the
/// one-dimensional overlaps up to `j + 2`.
pub fn kinetic(shells: &[Shell]) -> Matrix {
    symmetric_matrix(shells, &mut Kinetic { beta: 0.0 })
}

/// Returns the matrix `V_μν = ⟨φ_μ|−Σ_C Z_C / |r − C||φ_ν⟩` (Eₕ) of the potential energy of an
/// electron in the field of the point `charges`, over the functions of `shells`.
///
/// With the nuclei as charges this is the nuclear-attraction matrix. For a primitive pair with
/// Gaussian product exponent `p` and centre `P`, the integral of each charge is
/// `−Z_C (2π / p) Σ_{tuv} E_t^x E_u^y E_v^z R_{tuv}(P − C)`. The `R_{tuv}` of all charges are
/// summed with their charges first, so the sum over `tuv` runs once per component pair. The
/// Boys function comes from a [`BoysTable`] built for the highest angular momentum of `shells`.
///
/// # Panics
///
/// Panics if a charge position is not finite.
pub fn nuclear_attraction(shells: &[Shell], charges: &[PointCharge]) -> Matrix {
    let sources = charges
        .iter()
        .map(|c| ChargeSource {
            charge: c.charge,
            exponent: None,
            position: c.position,
        })
        .collect();
    charge_attraction(shells, sources)
}

/// Returns the matrix `V_μν = ⟨φ_μ|−Σ_C q_C erf(√α_C |r − C|) / |r − C||φ_ν⟩` (Eₕ) of the
/// potential energy of an electron in the field of Gaussian-smeared `charges`, over the functions
/// of `shells`.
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
///     Shell,
///     ShellKind,
///     gaussian_charge_attraction,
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
/// let v = gaussian_charge_attraction(&[s], &[charge]);
/// assert!((v[(0, 0)] - (2.0 / std::f64::consts::PI).sqrt()).abs() < 1e-14);
/// # Ok::<(), qc_integral::ShellError>(())
/// ```
pub fn gaussian_charge_attraction(shells: &[Shell], charges: &[GaussianCharge]) -> Matrix {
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
    charge_attraction(shells, sources)
}

/// Returns the potential-energy matrix of an electron in the field of `charges`.
fn charge_attraction(shells: &[Shell], charges: Vec<ChargeSource>) -> Matrix {
    assert!(
        charges.iter().all(|c| c.position.iter().all(|x| x.is_finite())),
        "charge positions must be finite"
    );
    let l_max = shells.iter().map(Shell::l).max().unwrap_or(0);
    let mut operator = ChargeAttraction {
        charges,
        boys_table: BoysTable::new(2 * l_max),
        boys: Vec::new(),
        coulomb: HermiteCoulomb::default(),
        weighted: Vec::new(),
        dim: 0,
    };
    symmetric_matrix(shells, &mut operator)
}

/// Data of one primitive pair, shared by all its Cartesian component pairs.
struct PrimitivePair {
    /// Ket exponent `β`.
    beta: f64,
    /// Exponent of the Gaussian product, `p = α + β`.
    p: f64,
    /// Centre of the Gaussian product, `P = (α A + β B) / p`.
    center: [f64; 3],
    /// `l_bra + l_ket`.
    l_total: usize,
}

/// A one-electron operator evaluated over primitive pairs from Hermite expansion tables.
trait PrimitiveIntegral {
    /// Powers beyond the ket's `l` that [`Self::integral`] reads from the `E` tables.
    const EXTRA_J: usize;

    /// Prepares the data of a new primitive pair and returns the factor common to all its
    /// component pairs.
    fn prepare(&mut self, pair: &PrimitivePair) -> f64;

    /// Returns the integral over the unnormalised primitives with Cartesian components `a`
    /// (bra) and `b` (ket), divided by the factor returned by [`Self::prepare`].
    fn integral(&self, e: &[HermiteE; 3], a: [usize; 3], b: [usize; 3]) -> f64;
}

struct Overlap;

impl PrimitiveIntegral for Overlap {
    const EXTRA_J: usize = 0;

    fn prepare(&mut self, pair: &PrimitivePair) -> f64 {
        (PI / pair.p).powf(1.5)
    }

    fn integral(&self, e: &[HermiteE; 3], a: [usize; 3], b: [usize; 3]) -> f64 {
        overlap_1d(e, 0, a, b) * overlap_1d(e, 1, a, b) * overlap_1d(e, 2, a, b)
    }
}

struct Kinetic {
    beta: f64,
}

impl PrimitiveIntegral for Kinetic {
    const EXTRA_J: usize = 2;

    fn prepare(&mut self, pair: &PrimitivePair) -> f64 {
        self.beta = pair.beta;
        (PI / pair.p).powf(1.5)
    }

    fn integral(&self, e: &[HermiteE; 3], a: [usize; 3], b: [usize; 3]) -> f64 {
        let beta = self.beta;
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
    }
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

impl PrimitiveIntegral for ChargeAttraction {
    const EXTRA_J: usize = 0;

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

/// Returns `E_0^{ij}` in direction `k` for the components `a` (bra) and `b` (ket).
#[inline]
fn overlap_1d(e: &[HermiteE; 3], k: usize, a: [usize; 3], b: [usize; 3]) -> f64 {
    e[k].get(a[k], b[k], 0)
}

/// Builds the symmetric matrix of a one-electron operator from its shell-pair blocks.
///
/// Each block is computed over Cartesian components and transformed to real solid harmonics on
/// the side of each spherical shell with `l ≥ 2`.
fn symmetric_matrix<O: PrimitiveIntegral>(shells: &[Shell], operator: &mut O) -> Matrix {
    let offsets = function_offsets(shells.iter().map(Shell::n_functions));
    let n = shells.iter().map(Shell::n_functions).sum();
    let mut matrix = Matrix::zeros(n, n);

    // Transformations for every l up to the largest of a spherical shell, used for l ≥ 2.
    let l_max_spherical = shells.iter().filter(|s| s.kind() == ShellKind::Spherical).map(Shell::l).max();
    let transformations: Vec<Matrix> = (0..=l_max_spherical.unwrap_or(0)).map(cartesian_to_spherical).collect();
    let transformation =
        |shell: &Shell| (shell.kind() == ShellKind::Spherical && shell.l() >= 2).then(|| &transformations[shell.l()]);

    let mut e: [HermiteE; 3] = Default::default();
    let mut block = Vec::new();
    for (a, (shell_a, &offset_a)) in shells.iter().zip(&offsets).enumerate() {
        for (shell_b, &offset_b) in shells[a..].iter().zip(&offsets[a..]) {
            block.clear();
            block.resize(shell_a.n_cartesian() * shell_b.n_cartesian(), 0.0);
            shell_pair_block(shell_a, shell_b, operator, &mut e, &mut block);

            let cartesian = MatrixRef::from_row_major_slice(&block, shell_a.n_cartesian(), shell_b.n_cartesian());
            let rows = match transformation(shell_a) {
                Some(c) => c * cartesian,
                None => cartesian.to_owned(),
            };
            let transformed = match transformation(shell_b) {
                Some(c) => rows * c.transpose(),
                None => rows,
            };
            for i in 0..transformed.nrows() {
                for j in 0..transformed.ncols() {
                    matrix[(offset_a + i, offset_b + j)] = transformed[(i, j)];
                    matrix[(offset_b + j, offset_a + i)] = transformed[(i, j)];
                }
            }
        }
    }
    matrix
}

/// Adds the contracted integrals of the pair `(a, b)` to `block`, row-major with the
/// components of `a` as rows.
fn shell_pair_block<O: PrimitiveIntegral>(a: &Shell, b: &Shell, operator: &mut O, e: &mut [HermiteE; 3], block: &mut [f64]) {
    let n_b = b.n_cartesian();
    let (center_a, center_b) = (a.center(), b.center());
    for (&alpha, &c_a) in a.exponents().iter().zip(a.coefficients()) {
        for (&beta, &c_b) in b.exponents().iter().zip(b.coefficients()) {
            for (k, e) in e.iter_mut().enumerate() {
                e.compute(a.l(), b.l() + O::EXTRA_J, alpha, beta, center_a[k] - center_b[k]);
            }
            let p = alpha + beta;
            let pair = PrimitivePair {
                beta,
                p,
                center: std::array::from_fn(|k| (alpha * center_a[k] + beta * center_b[k]) / p),
                l_total: a.l() + b.l(),
            };
            let prefactor = c_a * c_b * operator.prepare(&pair);
            for (i, component_a) in cartesian_components(a.l()).enumerate() {
                for (j, component_b) in cartesian_components(b.l()).enumerate() {
                    block[i * n_b + j] += prefactor * operator.integral(e, component_a, component_b);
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
        HIGH_L_SPHERICAL,
    };
    use super::*;
    use crate::shell::odd_double_factorial;
    use crate::test_utils::System;
    use crate::two_electron::electron_repulsion_quartet;

    /// Relative tolerance for closed forms and identities without cancellation.
    const TOLERANCE: f64 = 1e-12;

    /// Absolute tolerance for whole matrices. Small off-diagonal elements come from sums with
    /// cancellation, so their relative error is not meaningful (up to 1.6e-12 against PySCF for
    /// an element of 2e-5). The largest absolute deviation from PySCF is 1.4e-14, on a kinetic
    /// diagonal element of about 29 Eₕ.
    const MATRIX_TOLERANCE: f64 = 1e-13;

    /// Absolute tolerance for whole potential matrices, whose elements reach 62 Eₕ. The largest
    /// error against the mpmath reference values is 1.1e-14, on a spherical f–f diagonal element
    /// of −13.2 Eₕ.
    const POTENTIAL_TOLERANCE: f64 = 5e-14;

    #[test]
    fn test_s_type_closed_forms() {
        // For normalised s primitives with exponents a, b at distance R:
        // S = (4ab / p²)^{3/4} exp(−μR²), T = μ (3 − 2μR²) S, with p = a + b, μ = ab / p.
        let (a, b) = (1.3_f64, 0.4_f64);
        let center_b = [0.3, -0.5, 0.9];
        let shells = [
            Shell::new([0.0; 3], 0, ShellKind::Cartesian, vec![a], vec![1.0]).unwrap(),
            Shell::new(center_b, 0, ShellKind::Cartesian, vec![b], vec![1.0]).unwrap(),
        ];
        let (p, mu) = (a + b, a * b / (a + b));
        let r2: f64 = center_b.iter().map(|x| x * x).sum();
        let s = (4.0 * a * b / (p * p)).powf(0.75) * (-mu * r2).exp();

        assert_approx_eq!(overlap(&shells)[(0, 1)], s, TOLERANCE);
        assert_approx_eq!(kinetic(&shells)[(0, 1)], mu * (3.0 - 2.0 * mu * r2) * s, TOLERANCE);
        // Diagonal: S = 1, T = 3a/2.
        assert_approx_eq!(kinetic(&shells)[(0, 0)], 1.5 * a, TOLERANCE);

        // V = −Z (2π / p) (2a/π)^{3/4} (2b/π)^{3/4} exp(−μR²) F_0(p |P − C|²).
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
        assert_approx_eq!(nuclear_attraction(&shells, &[charge])[(0, 1)], v, TOLERANCE);
    }

    #[test]
    fn test_distant_charge() {
        // Outside a spherically symmetric charge distribution its potential is that of a point
        // charge. This holds for an s function and for the sum of the three p functions on
        // one centre; the Gaussian tails at 60 bohr are far below f64 precision. The large
        // Boys argument p R² exercises the asymptotic branch.
        let center = [0.3, -0.2, 0.1];
        let shells = [
            Shell::new(center, 0, ShellKind::Cartesian, vec![1.1, 0.3], vec![0.5, 0.6]).unwrap(),
            Shell::new(center, 1, ShellKind::Cartesian, vec![0.8, 0.2], vec![0.4, 0.7]).unwrap(),
        ];
        let charge = PointCharge {
            charge: 3.0,
            position: [36.3, -48.2, 0.1],
        };
        let r = 60.0;
        let v = nuclear_attraction(&shells, &[charge]);
        assert_approx_eq!(v[(0, 0)], -charge.charge / r, TOLERANCE);
        assert_approx_eq!(v[(1, 1)] + v[(2, 2)] + v[(3, 3)], -3.0 * charge.charge / r, TOLERANCE);
    }

    #[test]
    fn test_nuclear_attraction_is_linear_in_charges() {
        let shells = HIGH_L.shells();
        let [first, rest @ ..] = HIGH_L.charges else {
            panic!("HIGH_L has charges");
        };
        let doubled = PointCharge {
            charge: 2.0 * first.charge,
            ..*first
        };
        let sum = nuclear_attraction(&shells, &[*first]) + nuclear_attraction(&shells, rest);
        let all = nuclear_attraction(&shells, HIGH_L.charges);
        assert_approx_eq!(abs mat => all, sum, POTENTIAL_TOLERANCE, "sum of charges");
        assert_approx_eq!(
            abs mat => nuclear_attraction(&shells, &[doubled]),
            nuclear_attraction(&shells, &[*first, *first]),
            POTENTIAL_TOLERANCE,
            "doubled charge",
        );
        let n = HIGH_L.n_functions();
        assert_eq!(nuclear_attraction(&shells, &[]), Matrix::zeros(n, n), "no charges");
    }

    #[test]
    #[should_panic(expected = "charge positions must be finite")]
    fn test_non_finite_charge_position_panics() {
        let shell = Shell::new([0.0; 3], 0, ShellKind::Cartesian, vec![1.0], vec![1.0]).unwrap();
        let charge = PointCharge {
            charge: 1.0,
            position: [0.0, f64::NAN, 0.0],
        };
        nuclear_attraction(&[shell], &[charge]);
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
            let shells = system.shells();
            let offsets = function_offsets(shells.iter().map(Shell::n_functions));
            let mut expected = Matrix::zeros(system.n_functions(), system.n_functions());
            for charge in &charges {
                let exponents = vec![charge.exponent / 2.0];
                let s = Shell::new(charge.position, 0, ShellKind::Spherical, exponents, vec![1.0]).unwrap();
                for (a, &offset_a) in shells.iter().zip(&offsets) {
                    for (b, &offset_b) in shells.iter().zip(&offsets) {
                        let block = electron_repulsion_quartet([a, b, &s, &s]);
                        for (index, value) in block.iter().enumerate() {
                            let (i, j) = (index / b.n_functions(), index % b.n_functions());
                            expected[(offset_a + i, offset_b + j)] -= charge.charge * value;
                        }
                    }
                }
            }
            let computed = gaussian_charge_attraction(&shells, &charges);
            assert_approx_eq!(abs mat => computed, expected, POTENTIAL_TOLERANCE, "{:?}", shells[0].kind());
        }
    }

    #[test]
    fn test_tight_gaussian_charge_is_a_point_charge() {
        // The relative difference is of order p/α.
        let shells = HIGH_L.shells();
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
            abs mat => gaussian_charge_attraction(&shells, &smeared),
            nuclear_attraction(&shells, HIGH_L.charges),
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
        gaussian_charge_attraction(&HIGH_L.shells(), &[charge]);
    }

    #[test]
    fn test_overlap_diagonal_normalisation() {
        // ⟨x^i y^j z^k|x^i y^j z^k⟩ = (2i − 1)!! (2j − 1)!! (2k − 1)!! / (2l − 1)!!.
        let df = odd_double_factorial;
        for l in 0..=5 {
            let shell = Shell::new(
                [0.2, -0.1, 0.4],
                l,
                ShellKind::Cartesian,
                vec![3.1, 0.9, 0.25],
                vec![0.2, 0.5, 0.4],
            )
            .unwrap();
            let s = overlap(&[shell]);
            for (n, [i, j, k]) in cartesian_components(l).enumerate() {
                let expected = df(i) * df(j) * df(k) / df(l);
                assert_approx_eq!(s[(n, n)], expected, TOLERANCE, "l = {l}, component {n}");
            }
        }
    }

    #[test]
    fn test_spherical_shell_is_orthonormal() {
        // The 2l + 1 functions of a contracted spherical shell are orthonormal, for every l.
        for l in 0..=6 {
            let shell = Shell::new(
                [0.2, -0.1, 0.4],
                l,
                ShellKind::Spherical,
                vec![3.1, 0.9, 0.25],
                vec![0.2, 0.5, 0.4],
            )
            .unwrap();
            let n = 2 * l + 1;
            assert_approx_eq!(abs mat => overlap(&[shell]), Matrix::identity(n), MATRIX_TOLERANCE, "l = {l}");
        }
    }

    /// Returns the shells of `system` with the kind of shell `i` set to `kind(i)`.
    fn shells_with_kinds(system: &System, kind: impl Fn(usize) -> ShellKind) -> Vec<Shell> {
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
        let mixed = shells_with_kinds(&HIGH_L, alternating);
        let cartesian = HIGH_L.shells();

        let n_rows = mixed.iter().map(Shell::n_functions).sum();
        let n_cols = HIGH_L.n_functions();
        let mut t = Matrix::zeros(n_rows, n_cols);
        let (mut row, mut col) = (0, 0);
        for shell in &mixed {
            let block = match shell.kind() {
                ShellKind::Spherical => cartesian_to_spherical(shell.l()),
                ShellKind::Cartesian => Matrix::identity(shell.n_cartesian()),
            };
            t.submatrix_mut(row, col, block.nrows(), block.ncols())
                .copy_from(block.as_ref());
            (row, col) = (row + block.nrows(), col + block.ncols());
        }

        let transform = |m: Matrix| &t * m * t.transpose();
        assert_approx_eq!(abs mat => overlap(&mixed), transform(overlap(&cartesian)), MATRIX_TOLERANCE, "overlap");
        assert_approx_eq!(abs mat => kinetic(&mixed), transform(kinetic(&cartesian)), MATRIX_TOLERANCE, "kinetic");
        assert_approx_eq!(
            abs mat => nuclear_attraction(&mixed, HIGH_L.charges),
            transform(nuclear_attraction(&cartesian, HIGH_L.charges)),
            POTENTIAL_TOLERANCE,
            "nuclear attraction",
        );
    }

    #[test]
    fn test_one_electron_vs_reference() {
        // Overlap and kinetic energy from PySCF, nuclear attraction from mpmath.
        let systems = [
            ("H2O STO-3G", &H2O_STO3G),
            ("high l", &HIGH_L),
            ("high l spherical", &HIGH_L_SPHERICAL),
        ];
        for (name, system) in systems {
            let shells = system.shells();
            assert_approx_eq!(
                abs mat => overlap(&shells),
                system.matrix(system.overlap),
                MATRIX_TOLERANCE,
                "{name} overlap"
            );
            assert_approx_eq!(
                abs mat => kinetic(&shells),
                system.matrix(system.kinetic),
                MATRIX_TOLERANCE,
                "{name} kinetic"
            );
            assert_approx_eq!(
                abs mat => nuclear_attraction(&shells, system.charges),
                system.matrix(system.nuclear_attraction),
                POTENTIAL_TOLERANCE,
                "{name} nuclear attraction"
            );
        }
    }

    #[test]
    fn test_shell_order_permutation() {
        // Reversing the shell order swaps bra and ket of every off-diagonal block, so the
        // recurrences run with the angular momenta exchanged and spherical shells are
        // transformed on the other side. The matrices must only permute.
        for system in [&HIGH_L, &HIGH_L_SPHERICAL] {
            let shells = system.shells();
            let reversed: Vec<Shell> = shells.iter().rev().cloned().collect();
            let n = system.n_functions();
            // Basis-function index in the reversed order for each original index.
            let mut permutation = Vec::with_capacity(n);
            let mut offset = n;
            for shell in &shells {
                offset -= shell.n_functions();
                permutation.extend(offset..offset + shell.n_functions());
            }
            let check = |name: &str, original: Matrix, swapped: Matrix, tolerance: f64| {
                let permuted = Matrix::from_fn(n, n, |i, j| swapped[(permutation[i], permutation[j])]);
                assert_approx_eq!(abs mat => permuted, original, tolerance, "{:?} {name}", shells[0].kind());
            };
            check("overlap", overlap(&shells), overlap(&reversed), MATRIX_TOLERANCE);
            check("kinetic", kinetic(&shells), kinetic(&reversed), MATRIX_TOLERANCE);
            check(
                "nuclear attraction",
                nuclear_attraction(&shells, system.charges),
                nuclear_attraction(&reversed, system.charges),
                POTENTIAL_TOLERANCE,
            );
        }
    }

    #[test]
    fn test_no_shells() {
        assert_eq!(overlap(&[]).nrows(), 0);
        assert_eq!(kinetic(&[]).ncols(), 0);
        assert_eq!(nuclear_attraction(&[], HIGH_L.charges).nrows(), 0);
    }
}
