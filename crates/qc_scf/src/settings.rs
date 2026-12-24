//! How an SCF calculation is carried out.

use qc_matrix::Matrix;

use crate::{
    Convergence,
    Density,
    Occupation,
    ScfSystem,
};

/// How an SCF calculation is carried out: where it starts, which orbitals are occupied, when it
/// stops and how it gets there.
///
/// [`ScfSettings::new`] takes the thresholds, which have no default, and chooses the rest. Other
/// choices are made by setting the fields.
///
/// # Examples
///
/// ```
/// use qc_scf::{
///     Acceleration,
///     Convergence,
///     Guess,
///     Occupation,
///     ScfSettings,
/// };
///
/// let convergence = Convergence {
///     energy: 1e-10,
///     commutator: 1e-7,
///     max_iterations: 100,
/// };
/// let settings: ScfSettings = ScfSettings::new(convergence);
/// assert_eq!(settings.guess, Guess::Sap);
/// assert_eq!(settings.occupation, Occupation::Aufbau);
/// assert_eq!(settings.acceleration, Acceleration::Diis { history: 8 });
/// assert_eq!((settings.damping, settings.level_shift), (None, None));
///
/// let plain = ScfSettings {
///     acceleration: Acceleration::None,
///     ..settings
/// };
/// assert_eq!(plain.convergence, convergence);
/// ```
///
/// The type `O` of the occupation depends on the method: an [`Occupation`] if both spins share
/// their orbitals, a [`SpinOccupation`](crate::SpinOccupation) if each spin has its own.
#[derive(Clone, Debug, PartialEq)]
pub struct ScfSettings<O = Occupation> {
    /// Where the iterations start.
    pub guess: Guess,
    /// Which orbitals the electrons occupy.
    pub occupation: O,
    /// When the iterations count as converged, and when they give up.
    pub convergence: Convergence,
    /// How the Fock matrices of earlier iterations are used to converge faster.
    pub acceleration: Acceleration,
    /// Mixing of each Fock matrix with the previous one, off if `None`.
    pub damping: Option<Damping>,
    /// Raising the energies of the unoccupied orbitals, off if `None`.
    pub level_shift: Option<LevelShift>,
}

impl<O: Default> ScfSettings<O> {
    /// Returns settings with the given thresholds, the default [`Guess`] and [`Acceleration`], the
    /// orbitals of lowest energy occupied, and neither damping nor level shift.
    pub fn new(convergence: Convergence) -> Self {
        Self {
            guess: Guess::default(),
            occupation: O::default(),
            convergence,
            acceleration: Acceleration::default(),
            damping: None,
            level_shift: None,
        }
    }
}

/// Where the SCF iterations start: the matrix whose orbitals are filled first.
///
/// The guess changes the number of iterations, not the equations solved. Where they have several
/// solutions, it can change which one is found.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Guess {
    /// The core Hamiltonian, in which the electrons don't feel each other. Every electron sees the
    /// bare nuclei, so the orbitals of heavy atoms are too low and too compact.
    Core,
    /// The superposition of the potentials of the neutral atoms (SAP, Lehtola, Visscher, Engel,
    /// <https://doi.org/10.1063/5.0004046>), see
    /// [`ScfSystem::sap_hamiltonian`](crate::ScfSystem::sap_hamiltonian).
    ///
    /// The potentials are non-relativistic, available for all elements up to 118, and independent
    /// of the basis.
    #[default]
    Sap,
    /// The Fock matrix of a given density, in the same basis functions in the same order.
    ///
    /// The converged density of a neighbouring geometry is a good start, which also tends to keep
    /// a scan in the same electronic state. It needs one more build of the Fock matrix before the
    /// first iteration.
    Density(Density),
}

/// How the Fock matrices of earlier iterations are used to converge faster.
///
/// This changes the path to the solution, not the equations solved. Where they have several
/// solutions, it can change which one is found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acceleration {
    /// Plain Roothaan–Hall iterations: the orbitals come from the last Fock matrix alone. They
    /// converge slowly, and for many molecules they oscillate without end.
    None,
    /// Pulay's direct inversion in the iterative subspace (DIIS,
    /// <https://doi.org/10.1002/jcc.540030413>).
    ///
    /// The orbitals come from the combination `Σ_i c_i F_i`, `Σ_i c_i = 1`, of the last Fock
    /// matrices for which the same combination of their commutators `Xᵀ (F P^σ S − S P^σ F) X` is
    /// smallest.
    Diis {
        /// The largest number of Fock matrices combined. The last one always takes part, so 0 and
        /// 1 both give plain iterations.
        history: usize,
    },
}

impl Default for Acceleration {
    /// Returns DIIS with a history of 8 Fock matrices.
    fn default() -> Self {
        Self::Diis { history: 8 }
    }
}

/// Damping: the matrix whose orbitals are filled next is `(1 − factor) F + factor F_prev`, with
/// `F` the new Fock matrix (after [`Acceleration`]) and `F_prev` the previous such matrix.
///
/// Damping calms oscillations between iterations, typically in the first ones, and slows the
/// convergence near the solution, so it is usually limited by [`Damping::active`]. It doesn't
/// change the solution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Damping {
    /// The weight of the previous matrix, in `[0, 1)`; 0 is no damping.
    pub factor: f64,
    /// When the damping is used.
    pub active: Active,
}

impl Damping {
    /// Returns `(1 − factor) new + factor previous`.
    ///
    /// # Panics
    ///
    /// Panics if the factor is not in `[0, 1)`, or the matrices have different shapes.
    pub fn mix(&self, new: &Matrix, previous: &Matrix) -> Matrix {
        assert!(
            (0.0..1.0).contains(&self.factor),
            "the damping factor {} is not in [0, 1)",
            self.factor
        );
        assert_eq!(
            (new.nrows(), new.ncols()),
            (previous.nrows(), previous.ncols()),
            "matrices of different shapes"
        );
        Matrix::from_fn(new.nrows(), new.ncols(), |i, j| {
            (1.0 - self.factor) * new[(i, j)] + self.factor * previous[(i, j)]
        })
    }
}

/// Level shifting (Saunders and Hillier, <https://doi.org/10.1002/qua.560070407>): the matrix
/// whose orbitals are filled next is `F + shift (S − S Q S)` with `Q = Σ_i n_i c_i c_iᵀ`, where
/// `c_i` are the coefficients of the current orbitals and `n_i` is 1 for a full one, ½ for one with
/// one electron of two, and 0 for an empty one. It raises the energies of the empty orbitals by
/// `shift`, those of the half-filled ones by `shift / 2`, and leaves the full ones.
///
/// `Q` is the density `P^σ` of one spin if each spin has its own orbitals, and half the total
/// density if both share them.
///
/// The larger gaps between full, half-filled and empty orbitals keep them from swapping between
/// iterations, and a large enough shift makes the energy fall in every iteration, at the price of
/// slower convergence. The solutions are the same as without the shift, and so are the orbital
/// energies of the result. Which solution the iterations reach can differ: a large shift that
/// stays active can hold the electrons in the orbitals they occupy first, even where others become
/// lower, and so end in a configuration of higher energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelShift {
    /// The shift in Eₕ, at least 0.
    pub shift: f64,
    /// When the shift is used.
    pub active: Active,
}

impl LevelShift {
    /// Returns `shift (S − S Q S)` for the system and the matrix `Q` of the occupied orbitals, see
    /// [`LevelShift`].
    ///
    /// # Panics
    ///
    /// Panics if the shift is negative or not finite, or `filling` is not over the basis
    /// functions of `system`.
    pub fn matrix(&self, system: &ScfSystem<'_>, filling: &Matrix) -> Matrix {
        assert!(
            self.shift.is_finite() && self.shift >= 0.0,
            "the level shift {} is not finite and at least 0",
            self.shift
        );
        let s = system.overlap();
        let mut shift = Matrix::zeros(s.nrows(), s.ncols());
        shift.add_scaled(self.shift, s);
        shift.add_scaled(-self.shift, &(s * filling * s));
        shift
    }
}

/// When a convergence aid ([`Damping`], [`LevelShift`]) is used. It is decided anew in each
/// iteration, from the iteration's number (from 1) and the largest element of its commutator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Active {
    /// In every iteration.
    Always,
    /// In the first iterations, up to and including the given one.
    Iterations(usize),
    /// While the largest commutator element (see [`Convergence::commutator`]) is above the
    /// threshold, in Eₕ.
    CommutatorAbove(f64),
}

impl Active {
    /// Returns whether the aid is used after iteration `iteration` with the largest commutator
    /// element `commutator`.
    pub fn is_active(self, iteration: usize, commutator: f64) -> bool {
        match self {
            Self::Always => true,
            Self::Iterations(last) => iteration <= last,
            Self::CommutatorAbove(threshold) => commutator > threshold,
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_damping_mix() {
        let damping = Damping {
            factor: 0.25,
            active: Active::Always,
        };
        let new = Matrix::from_fn(2, 2, |i, j| (i + 2 * j) as f64);
        let previous = Matrix::from_fn(2, 2, |i, j| 4.0 - (i * j) as f64);
        let expected = Matrix::from_fn(2, 2, |i, j| 0.75 * new[(i, j)] + 0.25 * previous[(i, j)]);
        assert_approx_eq!(abs mat => damping.mix(&new, &previous), expected, 1e-15);
    }

    #[test]
    #[should_panic(expected = "the damping factor 1 is not in [0, 1)")]
    fn test_full_damping_panics() {
        let damping = Damping {
            factor: 1.0,
            active: Active::Always,
        };
        let _ = damping.mix(&Matrix::zeros(1, 1), &Matrix::zeros(1, 1));
    }

    #[test]
    fn test_active() {
        assert!(Active::Always.is_active(1000, 0.0));
        assert!(Active::Iterations(3).is_active(3, 1.0));
        assert!(!Active::Iterations(3).is_active(4, 1.0));
        assert!(Active::CommutatorAbove(1e-3).is_active(50, 2e-3));
        assert!(!Active::CommutatorAbove(1e-3).is_active(1, 1e-3));
    }
}
