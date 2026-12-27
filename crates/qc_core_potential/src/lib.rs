//! Effective core potentials (ECPs), which replace the core electrons of heavy atoms.
//!
//! An electron outside the core of an atom feels the core electrons by their repulsion and because
//! its orbital must be orthogonal to theirs. An ECP describes both by a potential fitted to
//! accurate atomic calculations, usually relativistic ones, so that only the outer electrons are
//! left to compute.
//!
//! A [`CorePotential`] is the potential of one element, made of [`RadialTerm`]s.
//! [`CorePotential::local_matrix`] and [`CorePotential::semilocal_matrix`] give the matrices of its
//! two parts over basis functions. [`replaced_shells`] tells which shells the electrons that a
//! potential replaces are from.

mod bessel;
mod local;
mod quadrature;
mod semilocal;
mod shells;

pub use local::UnsupportedLocalPower;
pub use shells::replaced_shells;

/// The term `c r^n exp(−ζ r²)` of a potential, in Eₕ at the distance `r` in bohr.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialTerm {
    /// The coefficient `c` in Eₕ bohr⁻ⁿ.
    pub coefficient: f64,
    /// The power `n` of the distance, at least −2.
    pub power: i32,
    /// The exponent `ζ` in bohr⁻².
    pub exponent: f64,
}

/// The effective core potential of an element.
///
/// With `r` the distance from the nucleus, an outer electron has the potential energy
///
/// ```text
/// −(Z − N_core) / r + U_L(r) + Σ_{l<L} Σ_m |lm⟩ U_l(r) ⟨lm|
/// ```
///
/// where `N_core` is the number of replaced electrons. The *local* part `U_L` is an ordinary
/// potential. The *semi-local* parts `U_l` act only on the component of an orbital that has the
/// angular momentum `l` around the atom, because the core has orbitals of some `l` only. They hold
/// what is added to the local part. The first term, the attraction to the nucleus and its core, is
/// not part of this type.
///
/// # Examples
///
/// ```
/// use qc_core_potential::{
///     CorePotential,
///     RadialTerm,
/// };
///
/// let term = |coefficient, exponent| RadialTerm {
///     coefficient,
///     power: 0,
///     exponent,
/// };
/// // A core of two electrons that repels s functions more than others.
/// let potential = CorePotential::new(2, vec![term(-1.5, 2.0)], vec![vec![term(9.0, 1.2)]]);
/// assert_eq!(potential.core_electrons(), 2);
/// assert_eq!(potential.semilocal()[0], [term(9.0, 1.2)]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct CorePotential {
    core_electrons: u32,
    local: Vec<RadialTerm>,
    semilocal: Vec<Vec<RadialTerm>>,
}

impl CorePotential {
    /// Creates the potential that replaces `core_electrons` electrons, from the terms of its
    /// `local` part and of the `semilocal` part of each `l = 0, 1, …`. A part without terms is
    /// zero.
    ///
    /// # Panics
    ///
    /// Panics if a coefficient is not finite, an exponent is not positive and finite, or a power is
    /// below −2, for which the potential energy of an s function would be infinite.
    pub fn new(core_electrons: u32, local: Vec<RadialTerm>, semilocal: Vec<Vec<RadialTerm>>) -> Self {
        for term in local.iter().chain(semilocal.iter().flatten()) {
            assert!(term.coefficient.is_finite(), "coefficients must be finite: {term:?}");
            assert!(
                term.exponent > 0.0 && term.exponent.is_finite(),
                "exponents must be positive and finite: {term:?}"
            );
            assert!(term.power >= -2, "powers must be at least -2: {term:?}");
        }
        Self {
            core_electrons,
            local,
            semilocal,
        }
    }

    /// Returns the number of electrons the potential replaces.
    pub fn core_electrons(&self) -> u32 {
        self.core_electrons
    }

    /// Returns the terms of the local part.
    pub fn local(&self) -> &[RadialTerm] {
        &self.local
    }

    /// Returns the terms of the semi-local parts, those of `l` at the index `l`.
    pub fn semilocal(&self) -> &[Vec<RadialTerm>] {
        &self.semilocal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_term(coefficient: f64, power: i32, exponent: f64) -> CorePotential {
        let term = RadialTerm {
            coefficient,
            power,
            exponent,
        };
        CorePotential::new(2, Vec::new(), vec![Vec::new(), vec![term]])
    }

    #[test]
    fn test_strongest_singularity_is_allowed() {
        assert_eq!(with_term(1.0, -2, 0.5).semilocal()[1].len(), 1);
    }

    #[test]
    #[should_panic(expected = "powers must be at least -2")]
    fn test_too_singular() {
        with_term(1.0, -3, 0.5);
    }

    #[test]
    #[should_panic(expected = "exponents must be positive")]
    fn test_growing_term() {
        with_term(1.0, 0, 0.0);
    }

    #[test]
    #[should_panic(expected = "coefficients must be finite")]
    fn test_infinite_coefficient() {
        with_term(f64::INFINITY, 0, 1.0);
    }
}
