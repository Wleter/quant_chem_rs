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
    ScfSettings,
    ScfSystem,
    SpinOccupation,
};

use crate::uhf::electronic_energy;
use crate::{
    HartreeFockError,
    RohfResult,
    RohfSettings,
    UhfResult,
    UhfSettings,
    rohf,
    uhf,
};

use super::rohf::analyse_rohf;
use super::{
    LowestRotation,
    SpinGenerators,
    Stability,
    analyse_uhf,
};

/// How many rotations are followed at most, one after the other.
const MAX_STEPS: usize = 10;

/// How many times the angle of a rotation is halved at most.
const MAX_HALVINGS: usize = 8;

/// The end of [`uhf_follow`] or [`rohf_follow`], with a solution of the type `S`.
#[derive(Clone, Debug)]
pub struct Followed<S> {
    /// The last solution, the lowest in energy.
    pub solution: S,
    /// The stability of `solution`, or why it is not known. It can have negative eigenvalues, see
    /// [`uhf_follow`].
    pub stability: Result<Stability, DavidsonError>,
    /// The rotations that led to `solution`, in order. It is empty if `solution` is the one the
    /// search started from.
    pub steps: Vec<FollowedRotation>,
    /// Why the iterations failed after a further rotation from `solution`, or `None` if they
    /// didn't.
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
/// The orbital that a rotation changes most turns by 45°, into equal parts of itself and another
/// orbital, in the direction of lower energy. If neither direction lowers the energy, the angle is
/// halved until one does.
///
/// Only [totally symmetric](crate::RotationSymmetry::is_totally_symmetric) rotations are followed,
/// because the orbitals keep the symmetry that `system` was created with. They also keep the number
/// of occupied orbitals of each symmetry, so they are compatible with a fixed
/// [`occupation`](qc_scf::ScfSettings::occupation). The last solution can therefore still be
/// unstable, which [`Followed::stability`] tells, and a `system` with less symmetry can have a
/// lower one. For example, the separation of the spins in a stretched H2 molecule needs a system
/// that doesn't distinguish `σg` from `σu`. The last solution is also unstable if the ten rotations
/// don't suffice, or if the iterations after a rotation don't end in a lower solution, in which
/// case the solution before it is returned.
///
/// [Imaginary](crate::RotationKind::Imaginary) rotations are analysed but not followed either, because
/// `uhf` and [`rohf`] compute only orbitals with real coefficients.
///
/// Orbitals with a [definite angular momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals)
/// `m` keep it. The solution found is then a minimum among those with the same number of occupied
/// orbitals for every `m`. The rotations that change `m` are analysed but not followed, see
/// [`rhf_stability`](crate::rhf_stability).
///
/// The solution found is a minimum, but not necessarily the lowest one.
///
/// A failure on the way doesn't lose the solution reached before it: that solution is returned,
/// with the reason in [`Followed::failure`] if [`uhf`] fails after a rotation, or in
/// [`Followed::stability`] if the iterations for an eigenvalue don't converge.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases or are for different kinds of orbitals, or if
/// `solution` has another number of basis functions.
pub fn uhf_follow(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: UhfResult,
    settings: &UhfSettings,
) -> Followed<UhfResult> {
    follow(system, jk, solution, settings)
}

/// Goes from `solution`, a result of [`rohf`] for `system`, to lower restricted open-shell
/// solutions until no rotation of the orbitals that keeps the symmetry lowers the energy.
///
/// As [`uhf_follow`], with the rotations of [`rohf_stability`](crate::rohf_stability) and the
/// iterations of [`rohf`]. The numbers of closed and of open orbitals of each symmetry stay the
/// same in a rotation.
///
/// The solution found is a minimum, but not necessarily the lowest one: the rotation of lowest
/// curvature can lead to a higher minimum than another one. In triplet O2 at 4 bohr, for example,
/// it ends 0.06 Eₕ above the solution that the rotation with the next eigenvalue leads to.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases or are for different kinds of orbitals, or if
/// `solution` has another number of basis functions.
pub fn rohf_follow(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: RohfResult,
    settings: &RohfSettings,
) -> Followed<RohfResult> {
    follow(system, jk, solution, settings)
}

/// A solution whose instabilities can be followed.
pub(super) trait Followable: Sized {
    /// Runs the iterations of the method.
    fn solve(
        system: &ScfSystem<'_>,
        jk: &mut dyn JkBuilder,
        settings: &ScfSettings<SpinOccupation>,
    ) -> Result<Self, HartreeFockError>;

    /// Returns the stability, and for each of its real rotations the matrix `κ` of the rotation
    /// `exp(θ κ)` of the orbitals of spin up and of spin down. There is `None` for imaginary ones.
    fn analyse(
        &self,
        system: &ScfSystem<'_>,
        jk: &mut dyn JkBuilder,
    ) -> Result<(Stability, Vec<Option<SpinGenerators>>), DavidsonError>;

    /// Returns the coefficients of all orbitals and the indices of the occupied ones, for spin up
    /// and spin down.
    fn orbitals(&self) -> [(&Matrix, Vec<usize>); 2];

    /// Returns the total energy.
    fn energy(&self) -> f64;

    /// Returns the energy of the electrons.
    fn electronic_energy(&self) -> f64;
}

impl Followable for UhfResult {
    fn solve(
        system: &ScfSystem<'_>,
        jk: &mut dyn JkBuilder,
        settings: &ScfSettings<SpinOccupation>,
    ) -> Result<Self, HartreeFockError> {
        uhf(system, jk, settings)
    }

    fn analyse(
        &self,
        system: &ScfSystem<'_>,
        jk: &mut dyn JkBuilder,
    ) -> Result<(Stability, Vec<Option<SpinGenerators>>), DavidsonError> {
        analyse_uhf(system, jk, self)
    }

    fn orbitals(&self) -> [(&Matrix, Vec<usize>); 2] {
        [&self.alpha, &self.beta].map(|set| (set.orbitals.coefficients(), set.occupied.clone()))
    }

    fn energy(&self) -> f64 {
        self.energy
    }

    fn electronic_energy(&self) -> f64 {
        self.electronic_energy
    }
}

impl Followable for RohfResult {
    fn solve(
        system: &ScfSystem<'_>,
        jk: &mut dyn JkBuilder,
        settings: &ScfSettings<SpinOccupation>,
    ) -> Result<Self, HartreeFockError> {
        rohf(system, jk, settings)
    }

    fn analyse(
        &self,
        system: &ScfSystem<'_>,
        jk: &mut dyn JkBuilder,
    ) -> Result<(Stability, Vec<Option<SpinGenerators>>), DavidsonError> {
        let (stability, generators) = analyse_rohf(system, jk, self)?;
        // Both spins turn together.
        let of_spins = generators.into_iter().map(|kappa| kappa.map(|kappa| [kappa.clone(), kappa]));
        let of_spins = of_spins.collect();
        Ok((stability, of_spins))
    }

    fn orbitals(&self) -> [(&Matrix, Vec<usize>); 2] {
        let coefficients = self.orbitals.coefficients();
        [
            (coefficients, [self.closed.as_slice(), &self.open].concat()),
            (coefficients, self.closed.clone()),
        ]
    }

    fn energy(&self) -> f64 {
        self.energy
    }

    fn electronic_energy(&self) -> f64 {
        self.electronic_energy
    }
}

/// Follows the instabilities of `solution`, see [`uhf_follow`].
fn follow<S: Followable>(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    mut solution: S,
    settings: &ScfSettings<SpinOccupation>,
) -> Followed<S> {
    let mut steps = Vec::new();
    loop {
        let (stability, generators) = match solution.analyse(system, jk) {
            Ok(found) => found,
            Err(error) => {
                return Followed {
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
            .zip(&generators)
            .filter_map(|(rotation, generators)| Some((rotation, generators.as_ref()?)))
            .find(|(rotation, _)| !rotation.is_stable() && rotation.symmetry.is_totally_symmetric())
            .filter(|_| steps.len() < MAX_STEPS);
        let next = match followed {
            Some((rotation, generators)) => {
                debug!(
                    "following the {} rotation with the eigenvalue {:.3e} Hartree",
                    rotation.symmetry, rotation.eigenvalue
                );
                lower_solution(system, jk, &solution, generators, settings)
                    .map(|next| next.map(|next| (next, rotation.clone())))
            }
            None => Ok(None),
        };
        let failure = match next {
            Ok(Some((next, rotation))) => {
                steps.push(FollowedRotation {
                    energy: solution.energy(),
                    rotation,
                });
                solution = next;
                continue;
            }
            Ok(None) => None,
            Err(error) => Some(error),
        };
        return Followed {
            solution,
            stability: Ok(stability),
            steps,
            failure,
        };
    }
}

/// Returns the solution that the iterations find after a rotation of the orbitals of `solution`
/// with the matrices `generators` of the two spins, or `None` if it is not lower than `solution`.
fn lower_solution<S: Followable>(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &S,
    generators: &SpinGenerators,
    settings: &ScfSettings<SpinOccupation>,
) -> Result<Option<S>, HartreeFockError> {
    let Some(density) = lower_density(system, jk, solution, generators).map_err(ScfError::from)? else {
        return Ok(None);
    };
    let settings = ScfSettings {
        guess: Guess::Density(density),
        ..settings.clone()
    };
    let next = S::solve(system, jk, &settings)?;
    // Differences below the threshold of the convergence are not significant.
    Ok((next.energy() < solution.energy() - settings.convergence.energy).then_some(next))
}

/// Returns the density after a rotation of the orbitals of `solution` with the matrices
/// `generators` of the two spins that lowers the energy, or `None` if no angle does.
fn lower_density<S: Followable>(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &S,
    generators: &SpinGenerators,
) -> Result<Option<Density>, EigenError> {
    let turns = DensityRotation::new(solution, generators)?;
    let mut angle = FRAC_PI_4 / turns.largest_angle();
    for _ in 0..=MAX_HALVINGS {
        // To second order both directions are equal, but not beyond.
        let [forward, backward] = [angle, -angle].map(|angle| {
            let density = turns.density_after(angle);
            (electronic_energy(system, jk, &density), density)
        });
        let (rotated_energy, density) = if backward.0 < forward.0 { backward } else { forward };
        if rotated_energy < solution.electronic_energy() {
            return Ok(Some(density));
        }
        angle *= 0.5;
    }
    Ok(None)
}

/// The change of the density when the orbitals of each spin are rotated.
pub(super) struct DensityRotation {
    /// The rotation and the indices of the occupied orbitals, for spin up and spin down.
    of_spins: [(OrbitalRotation, Vec<usize>); 2],
}

impl DensityRotation {
    pub(super) fn new<S: Followable>(solution: &S, generators: &SpinGenerators) -> Result<Self, EigenError> {
        let [(alpha, occupied_alpha), (beta, occupied_beta)] = solution.orbitals();
        Ok(Self {
            of_spins: [
                (OrbitalRotation::new(alpha, &generators[0])?, occupied_alpha),
                (OrbitalRotation::new(beta, &generators[1])?, occupied_beta),
            ],
        })
    }

    /// Returns the largest angle by which an orbital turns for `θ = 1`.
    fn largest_angle(&self) -> f64 {
        self.of_spins
            .iter()
            .flat_map(|(rotation, _)| &rotation.angles)
            .copied()
            .fold(0.0, f64::max)
    }

    /// Returns the density after the rotation with `θ`.
    pub(super) fn density_after(&self, theta: f64) -> Density {
        let [alpha, beta] = self.of_spins.each_ref().map(|(rotation, occupied)| {
            let rotated = rotation.orbitals_after(theta);
            Matrix::from_fn(rotated.nrows(), occupied.len(), |mu, i| rotated[(mu, occupied[i])])
        });
        Density::open_shell(alpha.as_ref(), beta.as_ref())
    }
}

/// The rotation of the orbitals `C` to `C exp(θ κ)` with an antisymmetric matrix `κ`.
///
/// The symmetric matrix `−κ²` has the eigenvectors `V` and the eigenvalues `s_k²`, in pairs. The
/// rotation turns the two orbitals `(C V)_k` of a pair into each other by the angle `θ s_k`:
///
/// `C exp(θ κ) = [C V cos(θ s) + C κ V sin(θ s) / s] Vᵀ`
struct OrbitalRotation {
    /// The orbitals `C V`.
    orbitals: Matrix,
    /// The orbitals they turn to, times `s_k`: `C κ V`.
    partners: Matrix,
    /// The eigenvectors `V`.
    vectors: Matrix,
    /// The angles `s_k` for `θ = 1`.
    angles: Vec<f64>,
}

impl OrbitalRotation {
    fn new(coefficients: &Matrix, generator: &Matrix) -> Result<Self, EigenError> {
        // κᵀ κ = −κ²
        let squares = (generator.transpose() * generator).as_ref().symmetric_eigen()?;
        Ok(Self {
            orbitals: coefficients * &squares.vectors,
            partners: coefficients * generator * &squares.vectors,
            vectors: squares.vectors,
            // Zeros can come out slightly negative.
            angles: squares.values.iter().map(|square| square.max(0.0).sqrt()).collect(),
        })
    }

    /// Returns the coefficients of all orbitals after the rotation with `θ`.
    fn orbitals_after(&self, theta: f64) -> Matrix {
        let turned = Matrix::from_fn(self.orbitals.nrows(), self.orbitals.ncols(), |mu, k| {
            let s = self.angles[k];
            // sin(θ s) / s, whose limit for s = 0 is θ.
            let towards_partner = if s == 0.0 { theta } else { (theta * s).sin() / s };
            (theta * s).cos() * self.orbitals[(mu, k)] + towards_partner * self.partners[(mu, k)]
        });
        &turned * self.vectors.transpose()
    }
}
