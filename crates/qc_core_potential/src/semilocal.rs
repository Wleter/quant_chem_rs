//! Integrals of the semi-local part of a potential.
//!
//! With the potential at the origin, the element between two functions is
//!
//! ```text
//! Σ_{lm} ∫ r² U_l(r) P^a_{lm}(r) P^b_{lm}(r) dr,   P^a_{lm}(r) = ∫ Y_{lm}(Ω) φ_a(r, Ω) dΩ.
//! ```
//!
//! The angular integrals `P` are done analytically. For a shell at `A`, the exponential function is
//! expanded in Legendre polynomials of the angle between `r` and `A`,
//!
//! ```text
//! exp(−α |r − A|²) = exp(−α (r − A)²) Σ_λ (2λ + 1) M_λ(2α r A) P_λ(cos γ),   M_λ(x) = exp(−x) i_λ(x),
//! ```
//!
//! and the powers of `x − A_x`, `y − A_y` and `z − A_z` in powers of `x`, `y` and `z`. Each term is
//! then a function of `r`, which contains the contraction, times a constant integral over the
//! angles.
//!
//! The radial integral is done numerically for each pair of shells, on panels that are refined
//! until it has converged. See R. Flores-Moreno et al., J. Comput. Chem. 27, 1009 (2006),
//! <https://doi.org/10.1002/jcc.20410>, for this division into analytical and numerical integrals.

use std::f64::consts::PI;
use std::ops::Range;

use qc_matrix::Matrix;
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
    binomial,
    cartesian_components,
    cartesian_index,
    cartesian_to_spherical,
    n_cartesian,
    odd_double_factorial,
    solid_harmonics,
};

use crate::bessel::scaled_bessel_i;
use crate::quadrature::{
    AdaptiveQuadrature,
    Tolerance,
};
use crate::{
    CorePotential,
    RadialTerm,
};

/// Exponent beyond which a Gaussian counts as zero, `exp(−50) = 2e-22`.
const NEGLIGIBLE_EXPONENT: f64 = 50.0;

/// Error allowed for an element on each panel, in Eₕ.
const TOLERANCE: Tolerance = Tolerance {
    absolute: 1e-14,
    relative: 0.0,
};

/// Error allowed in the bounds of the elements, for which the order of magnitude is enough.
const BOUND_TOLERANCE: Tolerance = Tolerance {
    absolute: 0.0,
    relative: 0.01,
};

/// Pairs of shells whose elements are below this bound (Eₕ) are left out.
const SCREENING_THRESHOLD: f64 = 1e-15;

impl CorePotential {
    /// Returns the matrix `⟨φ_μ|Σ_l Σ_m |lm⟩ U_l(r) ⟨lm||φ_ν⟩` of the semi-local part, in Eₕ, over
    /// the functions of `basis`, for the potential of an atom at `center` in bohr.
    ///
    /// The numerical integration is refined until the estimated error of each element is about
    /// `1e-13`, or the rounding error of large ones.
    ///
    /// # Panics
    ///
    /// Panics if `center` is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_core_potential::{
    ///     CorePotential,
    ///     RadialTerm,
    /// };
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    ///
    /// // exp(−r²) for s functions only.
    /// let term = RadialTerm {
    ///     coefficient: 1.0,
    ///     power: 0,
    ///     exponent: 1.0,
    /// };
    /// let potential = CorePotential::new(2, vec![], vec![vec![term]]);
    ///
    /// let shell = |l| Shell::new([0.0; 3], l, ShellKind::Spherical, vec![0.5], vec![1.0]);
    /// let basis = AoBasis::new(vec![shell(0)?, shell(1)?]);
    /// let matrix = potential.semilocal_matrix([0.0; 3], &basis);
    /// // The s function squared is (1/π)^(3/2) exp(−r²). p functions don't feel the potential.
    /// assert!((matrix[(0, 0)] - 0.5_f64.powf(1.5)).abs() < 1e-14);
    /// assert_eq!(matrix[(1, 1)], 0.0);
    /// # Ok::<(), qc_shell::ShellError>(())
    /// ```
    pub fn semilocal_matrix(&self, center: [f64; 3], basis: &AoBasis) -> Matrix {
        assert!(center.iter().all(|x| x.is_finite()), "the centre must be finite: {center:?}");
        let mut matrix = Matrix::zeros(basis.n_functions(), basis.n_functions());
        let parts = self.semilocal();
        if parts.iter().all(Vec::is_empty) {
            return matrix;
        }

        let l_max = basis.shells().iter().map(Shell::l).max().unwrap_or(0);
        let harmonics: Vec<Matrix> = (0..l_max + parts.len()).map(solid_harmonics).collect();
        let shells: Vec<ProjectedShell> = basis
            .shells()
            .iter()
            .map(|shell| ProjectedShell::new(shell, center, parts.len(), &harmonics))
            .collect();
        let bounds = element_bounds(parts, &shells);

        let mut integrator = PairIntegrator::new(parts);
        for (a, shell_a) in shells.iter().enumerate() {
            for (b, shell_b) in shells.iter().enumerate().skip(a) {
                if bounds[a] * bounds[b] < SCREENING_THRESHOLD {
                    continue;
                }
                let block = integrator.integrate(shell_a, shell_b, TOLERANCE);
                let rows = block.chunks_exact(shell_b.n_functions);
                for (mu, row) in basis.functions(a).zip(rows) {
                    for (nu, &value) in basis.functions(b).zip(row) {
                        matrix[(mu, nu)] = value;
                        matrix[(nu, mu)] = value;
                    }
                }
            }
        }
        matrix
    }
}

/// Returns a number `q` for each shell such that the elements between the functions of two shells
/// are at most the product of theirs.
///
/// With the absolute values of all coefficients, the potential is positive and bounds the original
/// one, so its elements obey the Cauchy–Schwarz inequality `|V_ab|² ≤ V_aa V_bb`.
fn element_bounds(parts: &[Vec<RadialTerm>], shells: &[ProjectedShell]) -> Vec<f64> {
    let mut absolute = parts.to_vec();
    for term in absolute.iter_mut().flatten() {
        term.coefficient = term.coefficient.abs();
    }
    let mut integrator = PairIntegrator::new(&absolute);
    shells
        .iter()
        .map(|shell| {
            let block = integrator.integrate(shell, shell, BOUND_TOLERANCE);
            let diagonal = block.iter().step_by(shell.n_functions + 1);
            diagonal.fold(0.0, |largest: f64, &value| largest.max(value)).sqrt()
        })
        .collect()
}

/// The distances from the potential at which a contraction of Gaussians around `distance` has to be
/// integrated.
#[derive(Clone, Copy, Debug)]
struct Extent {
    distance: f64,
    /// Where the most diffuse Gaussian becomes negligible, on both sides.
    range: [f64; 2],
    /// A few widths of the tightest Gaussian.
    tight_width: f64,
}

impl Extent {
    /// Returns the extent for the `exponents` of the Gaussians, which must not be empty.
    fn new(distance: f64, exponents: impl Iterator<Item = f64> + Clone) -> Self {
        let smallest = exponents.clone().fold(f64::INFINITY, f64::min);
        let largest = exponents.fold(0.0, f64::max);
        let half_range = (NEGLIGIBLE_EXPONENT / smallest).sqrt();
        Self {
            distance,
            range: [(distance - half_range).max(0.0), distance + half_range],
            tight_width: 5.0 / largest.sqrt(),
        }
    }

    /// Returns the points that enclose the tightest Gaussian and separate its two sides.
    fn breakpoints(&self) -> [f64; 3] {
        [
            self.distance - self.tight_width,
            self.distance,
            self.distance + self.tight_width,
        ]
    }
}

/// The projections `P_{lm}(r)` of the functions of a shell on spherical harmonics around the
/// potential.
#[derive(Clone, Debug)]
struct ProjectedShell {
    n_functions: usize,
    /// The number of spherical harmonics, those of all `l` in ascending order.
    n_harmonics: usize,
    extent: Extent,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
    /// The number of orders `λ` in the terms.
    n_orders: usize,
    terms: Vec<ProjectionTerm>,
}

/// The term `r^power T_λ(r) C` of the projections on the harmonics of one `l`, with `T_λ(r) =
/// Σ_p c_p exp(−α_p (r − A)²) M_λ(2α_p r A)`.
#[derive(Clone, Debug)]
struct ProjectionTerm {
    power: usize,
    /// The order `λ`.
    order: usize,
    /// The positions of the harmonics with this `l`.
    harmonics: Range<usize>,
    /// The matrix `C`, row-major, with a row for each function and a column for each harmonic.
    coefficients: Vec<f64>,
}

impl ProjectedShell {
    /// Prepares the projections of `shell` on the harmonics with `l < n_l` around `center`.
    ///
    /// `harmonics` are the [`solid_harmonics`] of every angular momentum below `shell.l() + n_l`.
    fn new(shell: &Shell, center: [f64; 3], n_l: usize, harmonics: &[Matrix]) -> Self {
        let position: [f64; 3] = std::array::from_fn(|k| shell.center()[k] - center[k]);
        let distance = position.iter().map(|x| x * x).sum::<f64>().sqrt();
        // For a shell at the potential the direction doesn't matter, as only λ = 0 contributes.
        let direction = if distance > 0.0 {
            position.map(|x| x / distance)
        } else {
            [0.0, 0.0, 1.0]
        };
        let highest_order = if distance > 0.0 { shell.l() + n_l - 1 } else { 0 };
        let legendre: Vec<Vec<f64>> = (0..=highest_order)
            .map(|order| legendre_expansion(order, direction, &harmonics[order]))
            .collect();

        let mut terms = Vec::new();
        for (l, harmonics) in harmonics.iter().enumerate().take(n_l) {
            for power in 0..=shell.l() {
                // The parts of the polynomial with this power of r have the angular momentum
                // `power` if the functions are harmonics, also around another point. Those of
                // Cartesian functions have power − 2, power − 4, … as well. Orders of the other
                // parity vanish.
                let lowest_order = match shell.kind() {
                    ShellKind::Spherical => l.abs_diff(power),
                    ShellKind::Cartesian if l >= power => l - power,
                    ShellKind::Cartesian => (power - l) % 2,
                };
                for order in (lowest_order..=(l + power).min(highest_order)).step_by(2) {
                    let coefficients = angular_integrals(shell, position, power, order, &legendre[order], l, harmonics);
                    if coefficients.iter().any(|&c| c != 0.0) {
                        terms.push(ProjectionTerm {
                            power,
                            order,
                            harmonics: l * l..(l + 1) * (l + 1),
                            coefficients,
                        });
                    }
                }
            }
        }
        Self {
            n_functions: shell.n_functions(),
            n_harmonics: n_l * n_l,
            extent: Extent::new(distance, shell.exponents().iter().copied()),
            exponents: shell.exponents().to_vec(),
            coefficients: shell.coefficients().to_vec(),
            n_orders: highest_order + 1,
            terms,
        }
    }

    /// Writes the projections at the distance `r` into `scratch.values`, row-major with a row for
    /// each function.
    fn evaluate(&self, r: f64, scratch: &mut ProjectionScratch) {
        let ProjectionScratch { bessel, radial, values } = scratch;
        bessel.resize(self.n_orders, 0.0);
        radial.clear();
        radial.resize(self.n_orders, 0.0);
        let distance = self.extent.distance;
        for (&exponent, &coefficient) in self.exponents.iter().zip(&self.coefficients) {
            let gaussian_exponent = exponent * (r - distance) * (r - distance);
            if gaussian_exponent < NEGLIGIBLE_EXPONENT {
                let factor = coefficient * (-gaussian_exponent).exp();
                scaled_bessel_i(2.0 * exponent * r * distance, bessel);
                for (radial, bessel) in radial.iter_mut().zip(&*bessel) {
                    *radial += factor * bessel;
                }
            }
        }

        values.clear();
        values.resize(self.n_functions * self.n_harmonics, 0.0);
        for term in &self.terms {
            let factor = r.powi(term.power as i32) * radial[term.order];
            let rows = values.chunks_exact_mut(self.n_harmonics);
            for (row, coefficients) in rows.zip(term.coefficients.chunks_exact(term.harmonics.len())) {
                for (value, coefficient) in row[term.harmonics.clone()].iter_mut().zip(coefficients) {
                    *value += factor * coefficient;
                }
            }
        }
    }
}

/// Buffers for the projections of a shell at one distance.
#[derive(Clone, Debug, Default)]
struct ProjectionScratch {
    bessel: Vec<f64>,
    /// The functions `T_λ(r)`.
    radial: Vec<f64>,
    values: Vec<f64>,
}

/// Returns the coefficients of `(2λ + 1) P_λ(direction · r)`, for a unit vector `r`, in the
/// Cartesian components of `λ = order`, whose [`solid_harmonics`] are given.
fn legendre_expansion(order: usize, direction: [f64; 3], harmonics: &Matrix) -> Vec<f64> {
    // P_λ(a · b) = Σ_μ S_λμ(a) S_λμ(b).
    let monomials: Vec<f64> = cartesian_components(order)
        .map(|powers| (0..3).map(|k| direction[k].powi(powers[k] as i32)).product())
        .collect();
    let mut expansion = vec![0.0; monomials.len()];
    for m in 0..harmonics.nrows() {
        let at_direction: f64 = monomials.iter().enumerate().map(|(i, x)| harmonics[(m, i)] * x).sum();
        for (i, value) in expansion.iter_mut().enumerate() {
            *value += (2 * order + 1) as f64 * at_direction * harmonics[(m, i)];
        }
    }
    expansion
}

/// Returns the coefficients `C` of a [`ProjectionTerm`] for the functions of `shell` at `position`
/// relative to the potential.
///
/// They are the integrals over the unit sphere of the harmonics of `l`, the Legendre polynomial of
/// `order` given by `legendre` (see [`legendre_expansion`]), and the part of the function's
/// polynomial with the given `power` of `r`.
fn angular_integrals(
    shell: &Shell,
    position: [f64; 3],
    power: usize,
    order: usize,
    legendre: &[f64],
    l: usize,
    harmonics: &Matrix,
) -> Vec<f64> {
    let n_harmonics = 2 * l + 1;
    // With S_lm as in `solid_harmonics`, Y_lm = √((2l + 1)/4π) S_lm.
    let norm = ((2 * l + 1) as f64 / (4.0 * PI)).sqrt();

    // The integrals for the monomials of degree `power` in place of the function's polynomial.
    let mut moments = vec![0.0; n_cartesian(power) * n_harmonics];
    for (moments, p) in moments.chunks_exact_mut(n_harmonics).zip(cartesian_components(power)) {
        for (u, q) in cartesian_components(l).enumerate() {
            let integral: f64 = cartesian_components(order)
                .zip(legendre)
                .map(|(s, coefficient)| coefficient * sphere_integral(std::array::from_fn(|k| p[k] + q[k] + s[k])))
                .sum();
            for (m, moment) in moments.iter_mut().enumerate() {
                *moment += norm * harmonics[(m, u)] * integral;
            }
        }
    }

    // (x − A_x)^i = Σ_p C(i, p) (−A_x)^{i − p} x^p, the same for y and z.
    let mut cartesian = Matrix::zeros(shell.n_cartesian(), n_harmonics);
    for (row, powers) in cartesian_components(shell.l()).enumerate() {
        for p in cartesian_components(power).filter(|p| (0..3).all(|k| p[k] <= powers[k])) {
            let factor: f64 = (0..3)
                .map(|k| binomial(powers[k], p[k]) * (-position[k]).powi((powers[k] - p[k]) as i32))
                .product();
            let moments = &moments[cartesian_index(power, p) * n_harmonics..][..n_harmonics];
            for (m, moment) in moments.iter().enumerate() {
                cartesian[(row, m)] += factor * moment;
            }
        }
    }
    let functions = match shell.kind() {
        ShellKind::Cartesian => cartesian,
        ShellKind::Spherical => cartesian_to_spherical(shell.l()) * cartesian,
    };
    // The transpose in column-major order is the matrix in row-major order.
    functions.transpose().to_owned().as_slice().to_vec()
}

/// Returns `∫ x^i y^j z^k dΩ` over the unit sphere, `4π (i−1)!! (j−1)!! (k−1)!! / (i+j+k+1)!!` if
/// all powers are even, and zero otherwise.
fn sphere_integral(powers: [usize; 3]) -> f64 {
    if powers.iter().any(|p| p % 2 == 1) {
        return 0.0;
    }
    let numerator: f64 = powers.iter().map(|p| odd_double_factorial(p / 2)).product();
    4.0 * PI * numerator / odd_double_factorial(powers.iter().sum::<usize>() / 2 + 1)
}

/// The radial integrals of pairs of shells, with buffers used for all of them.
struct PairIntegrator<'a> {
    parts: &'a [Vec<RadialTerm>],
    extent: Extent,
    quadrature: AdaptiveQuadrature,
    scratch: [ProjectionScratch; 2],
    /// The values `r² U_l(r)` for each spherical harmonic.
    potential: Vec<f64>,
    breakpoints: Vec<f64>,
}

impl<'a> PairIntegrator<'a> {
    /// Creates the integrator for the semi-local `parts`, which must have terms.
    fn new(parts: &'a [Vec<RadialTerm>]) -> Self {
        Self {
            parts,
            extent: Extent::new(0.0, parts.iter().flatten().map(|term| term.exponent)),
            quadrature: AdaptiveQuadrature::default(),
            scratch: Default::default(),
            potential: Vec::new(),
            breakpoints: Vec::new(),
        }
    }

    /// Returns the elements between the functions of `a` and `b`, row-major.
    fn integrate(&mut self, a: &ProjectedShell, b: &ProjectedShell, tolerance: Tolerance) -> &[f64] {
        let extents = [self.extent, a.extent, b.extent];
        let start = extents.iter().fold(0.0, |start: f64, extent| start.max(extent.range[0]));
        let end = extents.iter().fold(f64::INFINITY, |end, extent| end.min(extent.range[1]));
        self.breakpoints.clear();
        if start < end {
            let inner = extents
                .iter()
                .flat_map(Extent::breakpoints)
                .filter(|r| (start..end).contains(r));
            self.breakpoints.extend([start, end].into_iter().chain(inner));
            self.breakpoints.sort_unstable_by(f64::total_cmp);
        }

        let Self {
            parts,
            quadrature,
            scratch: [scratch_a, scratch_b],
            potential,
            breakpoints,
            ..
        } = self;
        let same_shell = std::ptr::eq(a, b);
        quadrature.integrate(breakpoints, tolerance, a.n_functions * b.n_functions, |r, block| {
            weighted_potential(parts, r, potential);
            a.evaluate(r, scratch_a);
            let values_b = if same_shell {
                &scratch_a.values
            } else {
                b.evaluate(r, scratch_b);
                &scratch_b.values
            };
            let rows_a = scratch_a.values.chunks_exact(a.n_harmonics);
            for (elements, row_a) in block.chunks_exact_mut(b.n_functions).zip(rows_a) {
                for (element, row_b) in elements.iter_mut().zip(values_b.chunks_exact(b.n_harmonics)) {
                    let products = row_a.iter().zip(row_b).zip(&*potential);
                    *element = products.map(|((a, b), u)| a * u * b).sum();
                }
            }
        })
    }
}

/// Writes `r² U_l(r)` into `values`, `2l + 1` times for each `l`.
fn weighted_potential(parts: &[Vec<RadialTerm>], r: f64, values: &mut Vec<f64>) {
    values.clear();
    for (l, terms) in parts.iter().enumerate() {
        let value: f64 = terms
            .iter()
            .map(|term| term.coefficient * r.powi(term.power + 2) * (-term.exponent * r * r).exp())
            .sum();
        values.extend(std::iter::repeat_n(value, 2 * l + 1));
    }
}
