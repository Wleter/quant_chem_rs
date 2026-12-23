//! From solutions that are not minima of the energy to lower ones.

use std::f64::consts::FRAC_PI_4;

use log::debug;
use qc_iteration::DavidsonError;
use qc_jk::JkBuilder;
use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_scf::{
    Density,
    Guess,
    ScfError,
    ScfSystem,
};

use crate::uhf::electronic_energy;
use crate::{
    HartreeFockError,
    UhfResult,
    UhfSettings,
    uhf,
};

use super::rotations::OrbitalSet;
use super::{
    LowestRotation,
    RotationSpin,
    Stability,
    spin_sets,
    stability,
};

/// How many rotations are followed at most, one after the other.
const MAX_STEPS: usize = 10;

/// How many times the angle of a rotation is halved at most.
const MAX_HALVINGS: usize = 8;

/// The end of [`uhf_follow`].
#[derive(Clone, Debug)]
pub struct FollowedUhf {
    /// The last solution, the lowest in energy.
    pub solution: UhfResult,
    /// The stability of `solution`, or why it is not known. It can have negative eigenvalues, see
    /// [`uhf_follow`].
    pub stability: Result<Stability, DavidsonError>,
    /// The rotations that led to `solution`, in order. It is empty if `solution` is the one the
    /// search started from.
    pub steps: Vec<FollowedRotation>,
    /// Why [`uhf`] failed after a further rotation from `solution`, or `None` if it didn't.
    pub failure: Option<HartreeFockError>,
}

/// A rotation that led from one solution to a lower one.
#[derive(Clone, Debug, PartialEq)]
pub struct FollowedRotation {
    /// The total energy of the solution that was left, in Eₕ.
    pub energy: f64,
    /// The rotation.
    pub rotation: LowestRotation,
}

/// Goes from `solution`, a result of [`uhf`] for `system`, to lower solutions until no rotation of
/// the orbitals that keeps the symmetry lowers the energy.
///
/// If the solution is not a minimum (see [`uhf_stability`](crate::uhf_stability)), its orbitals are
/// rotated along the eigenvector of the lowest eigenvalue, and [`uhf`] starts again from their
/// density, with `settings` except for the guess. This is repeated up to ten times. So a singlet,
/// for which `uhf` gives the restricted solution, reaches one with different orbitals for the two
/// spins where that is lower, as for stretched bonds.
///
/// The orbital that a rotation changes most turns by 45°, into equal parts of itself and an empty
/// orbital, in the direction of lower energy. If neither direction lowers the energy, the angle is
/// halved until one does.
///
/// Only [totally symmetric](crate::RotationSymmetry::is_totally_symmetric) rotations are followed,
/// because the orbitals keep the symmetry that `system` was created with. They also keep the number
/// of occupied orbitals of each symmetry, so they are compatible with a fixed
/// [`occupation`](qc_scf::ScfSettings::occupation). The last solution can therefore still be
/// unstable, which [`FollowedUhf::stability`] tells, and a `system` with less symmetry can have a
/// lower one. For example, the separation of the spins in a stretched H2 molecule needs a system
/// that doesn't distinguish `σg` from `σu`. The last solution is also unstable if the ten rotations
/// don't suffice, or if the iterations after a rotation don't end in a lower solution, in which
/// case the solution before it is returned.
///
/// The solution found is a minimum, but not necessarily the lowest one.
///
/// A failure on the way doesn't lose the solution reached before it: that solution is returned,
/// with the reason in [`FollowedUhf::failure`] if [`uhf`] fails after a rotation, or in
/// [`FollowedUhf::stability`] if the iterations for an eigenvalue don't converge.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases, or if `solution` has another number of basis
/// functions.
pub fn uhf_follow(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    mut solution: UhfResult,
    settings: &UhfSettings,
) -> FollowedUhf {
    let mut steps = Vec::new();
    loop {
        let sets = spin_sets(&solution);
        let (stability, eigenvectors) = match stability(system, jk, &sets, &[RotationSpin::Unrestricted]) {
            Ok(found) => found,
            Err(error) => {
                return FollowedUhf {
                    solution,
                    stability: Err(error),
                    steps,
                    failure: None,
                };
            }
        };
        let followed = stability
            .rotations
            .iter()
            .zip(&eigenvectors)
            .find(|(rotation, _)| !rotation.is_stable() && rotation.symmetry.is_totally_symmetric())
            .filter(|_| steps.len() < MAX_STEPS);
        let next = match followed {
            Some((rotation, eigenvector)) => {
                debug!(
                    "following the {} rotation with the eigenvalue {:.3e} Hartree",
                    rotation.symmetry, rotation.eigenvalue
                );
                lower_solution(system, jk, &solution, &sets, eigenvector, settings)
                    .map(|next| next.map(|next| (next, rotation.clone())))
            }
            None => Ok(None),
        };
        match next {
            Ok(Some((next, rotation))) => {
                steps.push(FollowedRotation {
                    energy: solution.energy,
                    rotation,
                });
                solution = next;
            }
            Ok(None) => {
                return FollowedUhf {
                    solution,
                    stability: Ok(stability),
                    steps,
                    failure: None,
                };
            }
            Err(error) => {
                return FollowedUhf {
                    solution,
                    stability: Ok(stability),
                    steps,
                    failure: Some(error),
                };
            }
        }
    }
}

/// Returns the solution that [`uhf`] finds after a rotation of the orbitals `sets` of `solution`
/// along `eigenvector`, or `None` if it is not lower than `solution`.
fn lower_solution(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &UhfResult,
    sets: &[OrbitalSet<'_>; 2],
    eigenvector: &[Matrix],
    settings: &UhfSettings,
) -> Result<Option<UhfResult>, HartreeFockError> {
    let density = lower_density(system, jk, sets, eigenvector, solution.electronic_energy).map_err(ScfError::from)?;
    let Some(density) = density else {
        return Ok(None);
    };
    let settings = UhfSettings {
        guess: Guess::Density(density),
        ..settings.clone()
    };
    let next = uhf(system, jk, &settings)?;
    // Differences below the threshold of the convergence are not significant.
    Ok((next.energy < solution.energy - settings.convergence.energy).then_some(next))
}

/// Returns the density after a rotation of the orbitals of both spins along `eigenvector` that
/// lowers the energy of the electrons below `energy`, or `None` if no angle does.
fn lower_density(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    sets: &[OrbitalSet<'_>; 2],
    eigenvector: &[Matrix],
    energy: f64,
) -> Result<Option<Density>, EigenError> {
    let turns = [
        PrincipalTurns::new(&sets[0], &eigenvector[0])?,
        PrincipalTurns::new(&sets[1], &eigenvector[1])?,
    ];
    let largest = turns.iter().flat_map(|turns| &turns.angles).copied().fold(0.0, f64::max);
    let mut angle = FRAC_PI_4 / largest;
    for _ in 0..=MAX_HALVINGS {
        // To second order both directions are equal, but not beyond.
        let [forward, backward] = [angle, -angle].map(|angle| {
            let [alpha, beta] = [&turns[0], &turns[1]].map(|turns| turns.occupied_after(angle));
            let density = Density::open_shell(alpha.as_ref(), beta.as_ref());
            (electronic_energy(system, jk, &density), density)
        });
        let (rotated_energy, density) = if backward.0 < forward.0 { backward } else { forward };
        if rotated_energy < energy {
            return Ok(Some(density));
        }
        angle *= 0.5;
    }
    Ok(None)
}

/// The rotation `exp(θ (X − Xᵀ))` of the orbitals of one spin, where `X` has the element `(a, i)`
/// for the occupied orbital `i` and the empty orbital `a`.
///
/// With the singular values `s_k` and the right singular vectors `V` of `X`, each occupied orbital
/// `(C_occ V)_k` turns by the angle `θ s_k` towards one empty orbital, `(C_empty X V)_k / s_k`.
pub(super) struct PrincipalTurns {
    /// The occupied orbitals `C_occ V`.
    occupied: Matrix,
    /// The empty orbitals they turn to, times `s_k`: `C_empty X V`.
    empty: Matrix,
    /// The angles `s_k` for `θ = 1`.
    angles: Vec<f64>,
}

impl PrincipalTurns {
    pub(super) fn new(set: &OrbitalSet<'_>, x: &Matrix) -> Result<Self, EigenError> {
        let squares = (x.transpose() * x).as_ref().symmetric_eigen()?;
        Ok(Self {
            occupied: &set.occupied_coefficients * &squares.vectors,
            empty: &set.empty_coefficients * x * &squares.vectors,
            // Zeros can come out slightly negative.
            angles: squares.values.iter().map(|square| square.max(0.0).sqrt()).collect(),
        })
    }

    /// Returns coefficients of orbitals that span the occupied space after the rotation with `θ`,
    /// which determine the density.
    pub(super) fn occupied_after(&self, theta: f64) -> Matrix {
        Matrix::from_fn(self.occupied.nrows(), self.occupied.ncols(), |mu, k| {
            let s = self.angles[k];
            // sin(θ s) / s, whose limit for s = 0 is θ.
            let towards_empty = if s == 0.0 { theta } else { (theta * s).sin() / s };
            (theta * s).cos() * self.occupied[(mu, k)] + towards_empty * self.empty[(mu, k)]
        })
    }
}
