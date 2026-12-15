//! Contracted Cartesian Gaussian shells and their component ordering and normalisation.

use thiserror::Error;

/// A shell of contracted Cartesian Gaussian functions with common centre, angular momentum and
/// radial contraction.
///
/// The shell holds the `(l + 1)(l + 2) / 2` functions
///
/// ```text
/// φ_{ijk}(r) = N_{ijk} (x − A_x)^i (y − A_y)^j (z − A_z)^k Σ_p c_p exp(−α_p |r − A|²),
/// i + j + k = l,
/// ```
///
/// in lexicographic order of `(i, j, k)` from `x^l` downwards: `x, y, z` for p and
/// `xx, xy, xz, yy, yz, zz` for d (see [`cartesian_components`]).
///
/// # Normalisation
///
/// The contraction coefficients passed to [`Shell::new`] refer to normalised primitives, as in
/// basis-set libraries. The shell then scales the contraction so that the axial functions
/// `x^l`, `y^l`, `z^l` have unit norm. The same factor is used for all components, so a general
/// component `x^i y^j z^k` has the norm
///
/// ```text
/// ⟨φ_{ijk}|φ_{ijk}⟩ = (2i − 1)!! (2j − 1)!! (2k − 1)!! / (2l − 1)!!,
/// ```
///
/// for example `1/3` for `xy`. Up to p this agrees with PySCF/libcint. For `l ≥ 2` libcint only
/// normalises the radial part, so its functions are larger by `√(4π / (2l + 1))`.
///
/// All quantities are in atomic units (bohr, bohr⁻²).
#[derive(Clone, Debug, PartialEq)]
pub struct Shell {
    center: [f64; 3],
    l: usize,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
}

/// Error returned by [`Shell::new`] for inconsistent shell data.
///
/// Primitive indices are 0-based positions in the exponent and coefficient lists.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum ShellError {
    /// The shell has no primitives.
    #[error("a shell needs at least one primitive")]
    NoPrimitives,
    /// The exponent and coefficient lists have different lengths.
    #[error("{n_exponents} exponents but {n_coefficients} contraction coefficients")]
    LengthMismatch { n_exponents: usize, n_coefficients: usize },
    /// The centre contains NaN or an infinity.
    #[error("non-finite shell centre {center:?}")]
    NonFiniteCenter { center: [f64; 3] },
    /// An exponent is zero, negative, NaN or infinite.
    #[error("exponent {exponent} of primitive {index} is not positive and finite")]
    InvalidExponent { index: usize, exponent: f64 },
    /// A contraction coefficient is NaN or infinite.
    #[error("contraction coefficient {coefficient} of primitive {index} is not finite")]
    NonFiniteCoefficient { index: usize, coefficient: f64 },
    /// The contracted function has zero norm (all coefficients zero or cancelling), or its norm
    /// overflows `f64` because of extreme exponents.
    #[error("the contracted function has zero or non-representable norm")]
    ZeroNorm,
}

impl Shell {
    /// Creates a shell at `center` (bohr) with angular momentum `l` from primitive `exponents`
    /// (bohr⁻²) and contraction `coefficients` for normalised primitives.
    ///
    /// The stored coefficients include the primitive and contraction normalisation described on
    /// [`Shell`], see [`Shell::coefficients`].
    ///
    /// # Errors
    ///
    /// Returns a [`ShellError`] if there are no primitives, the two lists differ in length, the
    /// centre or a coefficient is not finite, an exponent is not positive and finite, or the
    /// contraction has zero norm.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_integral::Shell;
    ///
    /// // Hydrogen 1s in STO-3G.
    /// let shell = Shell::new(
    ///     [0.0; 3],
    ///     0,
    ///     vec![3.42525091, 0.62391373, 0.1688554],
    ///     vec![0.15432897, 0.53532814, 0.44463454],
    /// )?;
    /// assert_eq!(shell.n_cartesian(), 1);
    /// # Ok::<(), qc_integral::ShellError>(())
    /// ```
    pub fn new(center: [f64; 3], l: usize, exponents: Vec<f64>, coefficients: Vec<f64>) -> Result<Self, ShellError> {
        if exponents.len() != coefficients.len() {
            return Err(ShellError::LengthMismatch {
                n_exponents: exponents.len(),
                n_coefficients: coefficients.len(),
            });
        }
        if exponents.is_empty() {
            return Err(ShellError::NoPrimitives);
        }
        if !center.iter().all(|x| x.is_finite()) {
            return Err(ShellError::NonFiniteCenter { center });
        }
        if let Some((index, &exponent)) = exponents.iter().enumerate().find(|(_, a)| !(a.is_finite() && **a > 0.0)) {
            return Err(ShellError::InvalidExponent { index, exponent });
        }
        if let Some((index, &coefficient)) = coefficients.iter().enumerate().find(|(_, c)| !c.is_finite()) {
            return Err(ShellError::NonFiniteCoefficient { index, coefficient });
        }

        let mut coefficients: Vec<f64> = exponents
            .iter()
            .zip(&coefficients)
            .map(|(&a, &c)| c / axial_norm(l, 2.0 * a).sqrt())
            .collect();

        let mut norm_squared = 0.0;
        for (&a, &c) in exponents.iter().zip(&coefficients) {
            for (&b, &d) in exponents.iter().zip(&coefficients) {
                norm_squared += c * d * axial_norm(l, a + b);
            }
        }
        if !(norm_squared.is_finite() && norm_squared > 0.0) {
            return Err(ShellError::ZeroNorm);
        }
        let scale = norm_squared.sqrt().recip();
        coefficients.iter_mut().for_each(|c| *c *= scale);

        Ok(Self {
            center,
            l,
            exponents,
            coefficients,
        })
    }

    /// Returns the centre in bohr.
    pub fn center(&self) -> [f64; 3] {
        self.center
    }

    /// Returns the angular momentum `l`.
    pub fn l(&self) -> usize {
        self.l
    }

    /// Returns the primitive exponents in bohr⁻².
    pub fn exponents(&self) -> &[f64] {
        &self.exponents
    }

    /// Returns the contraction coefficients of the unnormalised primitives
    /// `x^l exp(−α_p r²)`.
    ///
    /// They include the primitive normalisation and the renormalisation of the contraction, so
    /// they differ from the coefficients passed to [`Shell::new`].
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// Returns the number of Cartesian functions, `(l + 1)(l + 2) / 2`.
    pub fn n_cartesian(&self) -> usize {
        n_cartesian(self.l)
    }
}

/// Returns the number of Cartesian components of angular momentum `l`, `(l + 1)(l + 2) / 2`.
pub fn n_cartesian(l: usize) -> usize {
    (l + 1) * (l + 2) / 2
}

/// Returns the exponent triples `[i, j, k]` of `x^i y^j z^k` with `i + j + k = l` in the order
/// used for the functions of a [`Shell`].
///
/// The order is descending in `i`, then descending in `j`: `[l, 0, 0]`, `[l − 1, 1, 0]`,
/// `[l − 1, 0, 1]`, `[l − 2, 2, 0]`, …, `[0, 0, l]` (PySCF/libcint order).
///
/// # Examples
///
/// ```
/// use qc_integral::cartesian_components;
///
/// let d: Vec<_> = cartesian_components(2).collect();
/// assert_eq!(
///     d,
///     [
///         [2, 0, 0],
///         [1, 1, 0],
///         [1, 0, 1],
///         [0, 2, 0],
///         [0, 1, 1],
///         [0, 0, 2]
///     ]
/// );
/// ```
pub fn cartesian_components(l: usize) -> impl Iterator<Item = [usize; 3]> {
    (0..=l)
        .rev()
        .flat_map(move |i| (0..=l - i).rev().map(move |j| [i, j, l - i - j]))
}

/// Returns `∫ x^{2l} exp(−s |r|²) d³r = (2l − 1)!! / (2s)^l · (π / s)^{3/2}`, the squared norm of
/// `x^l exp(−α r²)` for `s = 2α`.
fn axial_norm(l: usize, s: f64) -> f64 {
    let double_factorial: f64 = (1..2 * l).step_by(2).map(|k| k as f64).product();
    double_factorial / (2.0 * s).powi(l as i32) * (std::f64::consts::PI / s).powf(1.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shell(exponents: Vec<f64>, coefficients: Vec<f64>) -> Result<Shell, ShellError> {
        Shell::new([0.0; 3], 1, exponents, coefficients)
    }

    #[test]
    fn test_cartesian_components() {
        for l in 0..=6 {
            let components: Vec<_> = cartesian_components(l).collect();
            assert_eq!(components.len(), n_cartesian(l), "l = {l}");
            assert!(components.iter().all(|c| c.iter().sum::<usize>() == l), "l = {l}");
            // Strictly decreasing in lexicographic order, hence also free of duplicates.
            assert!(components.windows(2).all(|w| w[0] > w[1]), "l = {l}");
        }
        assert_eq!(cartesian_components(0).collect::<Vec<_>>(), [[0, 0, 0]]);
        assert_eq!(cartesian_components(1).collect::<Vec<_>>(), [[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    }

    #[test]
    fn test_single_primitive_normalisation() {
        // `x^l exp(−α r²)` normalised to 1: N² = (4α)^l / (2l − 1)!! · (2α / π)^{3/2}.
        let alpha = 0.7_f64;
        for (l, double_factorial) in [(0, 1.0), (1, 1.0), (2, 3.0), (3, 15.0), (4, 105.0)] {
            let shell = Shell::new([0.0; 3], l, vec![alpha], vec![2.5]).unwrap();
            let expected =
                ((4.0 * alpha).powi(l as i32) / double_factorial * (2.0 * alpha / std::f64::consts::PI).powf(1.5)).sqrt();
            qc_utils::assert_approx_eq!(shell.coefficients()[0], expected, 1e-14, "l = {l}");
        }
    }

    #[test]
    fn test_contraction_sign_is_kept() {
        let shell = Shell::new([0.0; 3], 0, vec![1.0, 0.2], vec![-0.4, -0.9]).unwrap();
        assert!(shell.coefficients().iter().all(|&c| c < 0.0));
    }

    #[test]
    fn test_shell_errors() {
        assert_eq!(shell(vec![], vec![]), Err(ShellError::NoPrimitives));
        assert_eq!(
            shell(vec![1.0], vec![1.0, 2.0]),
            Err(ShellError::LengthMismatch {
                n_exponents: 1,
                n_coefficients: 2
            })
        );
        let center = [0.0, f64::NAN, 0.0];
        assert!(matches!(
            Shell::new(center, 0, vec![1.0], vec![1.0]),
            Err(ShellError::NonFiniteCenter { .. })
        ));
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                matches!(
                    shell(vec![1.0, bad], vec![1.0, 1.0]),
                    Err(ShellError::InvalidExponent { index: 1, .. })
                ),
                "exponent {bad}"
            );
        }
        assert!(matches!(
            shell(vec![1.0], vec![f64::INFINITY]),
            Err(ShellError::NonFiniteCoefficient { index: 0, .. })
        ));
        assert_eq!(shell(vec![1.0, 2.0], vec![0.0, 0.0]), Err(ShellError::ZeroNorm));
        // Equal exponents with opposite coefficients cancel exactly.
        assert_eq!(shell(vec![1.0, 1.0], vec![0.5, -0.5]), Err(ShellError::ZeroNorm));
    }
}
