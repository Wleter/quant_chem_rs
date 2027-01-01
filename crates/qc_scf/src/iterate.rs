//! The SCF iterations, shared by all methods.

use log::debug;
use qc_iteration::Diis;
use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_parallel::Threads;
use qc_symmetry::SymmetryLabel;
use thiserror::Error;

use crate::{
    Acceleration,
    Active,
    Density,
    Guess,
    OccupationError,
    Orbitals,
    ScfIteration,
    ScfSettings,
    ScfSystem,
};

/// What distinguishes one SCF method from another, for [`iterate`].
///
/// A method works with one or more sets of orbitals, each the eigenfunctions of its own Fock
/// matrix: one set if the electrons of both spins share their orbitals (restricted methods), two
/// if they don't (unrestricted). Every list over the sets has the same order.
pub trait ScfMethod {
    /// Returns the number of sets of orbitals.
    fn n_sets(&self) -> usize;

    /// Fills the orbitals of each set with electrons.
    ///
    /// # Errors
    ///
    /// Returns an [`OccupationError`] if the occupation asked for doesn't fit the orbitals.
    fn occupy(&self, orbitals: &[Orbitals]) -> Result<Occupied, OccupationError>;

    /// Computes the energy and the Fock matrices of `density`.
    ///
    /// The density is that of [`occupy`](Self::occupy) or the one of [`Guess::Density`], which can
    /// come from another method.
    fn evaluate(&mut self, density: &Density) -> ScfStep;

    /// Returns the threads that share the work of the iterations outside of the method, only the
    /// calling one unless the method says otherwise.
    fn threads(&self) -> Threads {
        Threads::serial()
    }
}

/// The occupied orbitals of an [`ScfMethod`].
#[derive(Clone, Debug, PartialEq)]
pub struct Occupied {
    /// The occupied orbitals of each set.
    pub orbitals: Vec<FilledOrbitals>,
    /// The density of the electrons in them.
    pub density: Density,
}

/// The indices of the occupied orbitals of one set.
///
/// An orbital holds at most two electrons if both spins share the orbitals of the set, and one if
/// the set is for one spin.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FilledOrbitals {
    /// The orbitals with as many electrons as they can hold, in ascending energy.
    pub full: Vec<usize>,
    /// The orbitals with one electron that can hold two, in ascending energy. These are the open
    /// shell of a restricted method.
    pub half: Vec<usize>,
}

impl FilledOrbitals {
    /// Creates the occupied orbitals of a set without half-filled ones from the indices of the
    /// full ones, in ascending energy.
    pub fn all_full(full: Vec<usize>) -> Self {
        Self { full, half: Vec::new() }
    }

    /// Returns the same orbitals with every index replaced by `new(index)`.
    pub fn map_indices(&self, new: impl Fn(usize) -> usize) -> Self {
        let map = |indices: &[usize]| {
            let mut mapped: Vec<usize> = indices.iter().map(|&i| new(i)).collect();
            mapped.sort_unstable();
            mapped
        };
        Self {
            full: map(&self.full),
            half: map(&self.half),
        }
    }

    /// Returns the indices of the same orbitals in a list whose `k`-th orbital is the present
    /// `order[k]`, see [`Orbitals::with_energies`].
    pub fn reordered(&self, order: &[usize]) -> Self {
        let mut position = vec![0; order.len()];
        for (new, &old) in order.iter().enumerate() {
            position[old] = new;
        }
        self.map_indices(|i| position[i])
    }

    /// Returns the species of a degenerate pair of `orbitals` of which the electrons of one spin
    /// occupy only one orbital, or `None` if there is none.
    fn half_filled_pair(&self, orbitals: &Orbitals) -> Option<SymmetryLabel> {
        // The electrons of one spin are in the full orbitals, those of the other also in the
        // half-filled ones.
        orbitals
            .half_filled_pair(&self.full)
            .or_else(|| orbitals.half_filled_pair(&[self.full.as_slice(), &self.half].concat()))
    }

    /// Returns `Σ_i n_i c_i c_iᵀ` over the occupied `orbitals` with the coefficients `c_i`, where
    /// `n_i` is 1 for full and ½ for half-filled ones.
    fn filling_matrix(&self, orbitals: &Orbitals) -> Matrix {
        let full = orbitals.coefficients_of(&self.full);
        let mut filling = &full * full.transpose();
        if !self.half.is_empty() {
            let half = orbitals.coefficients_of(&self.half);
            filling.add_scaled(0.5, &(&half * half.transpose()));
        }
        filling
    }
}

/// The energy and the Fock matrices of a density, see [`ScfMethod::evaluate`]. In Eₕ.
#[derive(Clone, Debug, PartialEq)]
pub struct ScfStep {
    /// The energy of the electrons, without the nuclear repulsion.
    pub electronic_energy: f64,
    /// The Fock matrix of each set of orbitals.
    pub focks: Vec<Matrix>,
    /// A matrix for each set that vanishes when the density solves the equations of the method,
    /// such as [`ScfSystem::commutator`]. All have the same shape.
    pub commutators: Vec<Matrix>,
}

/// A converged SCF solution. Energies are in Eₕ.
#[derive(Clone, Debug)]
pub struct ScfSolution {
    /// The total energy, including the nuclear repulsion.
    pub energy: f64,
    /// The energy of the electrons, without the nuclear repulsion.
    pub electronic_energy: f64,
    /// Each set of orbitals.
    ///
    /// The orbitals `occupied` give `density` exactly. They are eigenfunctions of the Fock matrix
    /// that the iterations before the last gave, which agrees with the Fock matrix of `density` to
    /// the precision of the convergence. A level shift is removed from their energies (see
    /// [`Orbitals::remove_level_shift`]).
    pub orbitals: Vec<Orbitals>,
    /// The occupied orbitals of each set.
    pub occupied: Vec<FilledOrbitals>,
    /// The density.
    pub density: Density,
    /// Every iteration, in order. The last one has the energy of the solution.
    pub history: Vec<ScfIteration>,
}

/// Why SCF iterations gave no solution.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum ScfError {
    /// The occupation per symmetry of the settings doesn't fit the orbitals of the system.
    #[error("the occupation doesn't fit the orbitals")]
    Occupation(#[from] OccupationError),
    /// The iterations didn't meet the [`Convergence`](crate::Convergence) thresholds.
    #[error(
        "SCF not converged after {iterations} iterations: last energy change {energy_change:e} Eₕ, \
         largest commutator element {commutator:e} Eₕ"
    )]
    NotConverged {
        iterations: usize,
        /// The absolute energy difference of the last two iterations, in Eₕ; infinite if there
        /// were fewer than two.
        energy_change: f64,
        /// The largest element of the commutators in the last iteration, in Eₕ; infinite if there
        /// was none.
        commutator: f64,
        /// Every iteration, in order.
        history: Vec<ScfIteration>,
    },
    /// At the end of the iterations, the electrons of one spin occupied only one orbital of a
    /// degenerate `Λ > 0` pair of a linear molecule.
    ///
    /// The density is then not symmetric about the axis. Its Fock matrix mixes orbitals of
    /// different `Λ`, which orbitals of definite `Λ` cannot follow, so the iterations usually don't
    /// converge. Orbitals with a [definite angular
    /// momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals) have symmetric densities, so
    /// this doesn't concern them.
    #[error(
        "only one orbital of a degenerate {species} pair is occupied after {} iterations, so the electron density \
         doesn't have the symmetry of the linear molecule: use a plane through the axis as the only symmetry \
         (`symmetry: {{ plane: \"xz\" }}` in input files), which puts the electron in a real orbital such as πx, \
         orbitals with a definite angular momentum such as π+ (`symmetry: \"angular_momentum\"`), whose energy is \
         different, or an occupation per symmetry without such a pair",
        history.len()
    )]
    HalfFilledPair {
        /// The species of the pair, such as `πu`.
        species: SymmetryLabel,
        /// Every iteration, in order.
        history: Vec<ScfIteration>,
    },
    /// A Fock matrix could not be extrapolated or diagonalised, e.g. because the iterations
    /// diverged.
    #[error("cannot extrapolate or diagonalise the Fock matrix")]
    Eigen(#[from] EigenError),
}

/// Iterates `method` to a self-consistent solution for `system`.
///
/// [`ScfSettings::guess`] determines the first orbitals, the same in every set for
/// [`Guess::Core`] and [`Guess::Sap`]. Every iteration fills the orbitals and computes the Fock
/// matrices of their density. The next orbitals are those of the Fock matrices, or of their
/// combination with earlier ones if [`ScfSettings::acceleration`] asks for it, mixed with the
/// previous such matrices if [`ScfSettings::damping`] is active, and with a level shift if
/// [`ScfSettings::level_shift`] is. DIIS combines the Fock matrices of all sets with the same
/// coefficients, which make their commutators small together.
///
/// The iterations have converged when the energy change and the largest element of all commutators
/// are below the thresholds of [`ScfSettings::convergence`]. Every iteration is logged at debug
/// level. [`ScfSettings::occupation`] is left to [`ScfMethod::occupy`].
///
/// If the orbitals have a [definite angular
/// momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals), the elements of the density of
/// [`Guess::Density`] between different angular momenta are left out. It can so be a density of
/// real orbitals or, in a scan, one for another direction of the axis.
///
/// # Errors
///
/// - [`ScfError::Occupation`] if the method cannot fill the orbitals.
/// - [`ScfError::HalfFilledPair`] if the electrons of one spin occupy only one orbital of a
///   degenerate pair when the thresholds are met or the iterations run out. Before that it is
///   allowed.
/// - [`ScfError::NotConverged`] if the thresholds are not met in time.
/// - [`ScfError::Eigen`] if a Fock matrix cannot be extrapolated or diagonalised.
///
/// # Panics
///
/// Panics if the density of [`Guess::Density`] and `system` have different numbers of basis
/// functions, or `method` returns lists of another length than [`ScfMethod::n_sets`].
pub fn iterate<O>(
    system: &ScfSystem<'_>,
    method: &mut dyn ScfMethod,
    settings: &ScfSettings<O>,
) -> Result<ScfSolution, ScfError> {
    let n_sets = method.n_sets();
    let convergence = &settings.convergence;
    let mut diis = match settings.acceleration {
        Acceleration::None => None,
        Acceleration::Diis { history } => Some(Diis::new(history).with_threads(&method.threads())),
    };
    // The matrices whose orbitals are filled next, without the level shift.
    let mut effective_focks = match &settings.guess {
        Guess::Core => vec![system.core_hamiltonian().clone(); n_sets],
        Guess::Sap => vec![system.sap_hamiltonian(); n_sets],
        Guess::Density(density) => {
            assert_eq!(
                density.alpha().nrows(),
                system.n_functions(),
                "the guessed density and the system have different numbers of basis functions"
            );
            if system.symmetry().has_axial_orbitals() {
                method.evaluate(&system.without_mixing(density)).focks
            } else {
                method.evaluate(density).focks
            }
        }
    };
    assert_eq!(effective_focks.len(), n_sets, "one Fock matrix per set of orbitals");
    // The level shifts added to `effective_focks`, if any, and their size.
    let mut level_shift: Option<(Vec<Matrix>, f64)> = None;
    let mut previous_energy = f64::INFINITY;
    let mut energy_change = f64::INFINITY;
    let mut largest_commutator = f64::INFINITY;
    let mut history = Vec::new();
    // The species of a pair with one occupied orbital in the last iteration.
    let mut half_filled = None;
    for iteration in 1..=convergence.max_iterations {
        let orbitals = match &level_shift {
            Some((shifts, _)) => effective_focks
                .iter()
                .zip(shifts)
                .map(|(fock, shift)| Orbitals::of(system, &(fock.clone() + shift)))
                .collect::<Result<Vec<_>, _>>()?,
            None => effective_focks
                .iter()
                .map(|fock| Orbitals::of(system, fock))
                .collect::<Result<Vec<_>, _>>()?,
        };
        let Occupied {
            orbitals: occupied,
            density,
        } = method.occupy(&orbitals)?;
        assert_eq!(occupied.len(), n_sets, "the occupied orbitals of each set");
        half_filled = orbitals
            .iter()
            .zip(&occupied)
            .find_map(|(orbitals, occupied)| occupied.half_filled_pair(orbitals));
        let ScfStep {
            electronic_energy,
            focks,
            commutators,
        } = method.evaluate(&density);
        assert_eq!(
            (focks.len(), commutators.len()),
            (n_sets, n_sets),
            "one Fock matrix and commutator per set of orbitals"
        );

        let energy = electronic_energy + system.nuclear_repulsion();
        energy_change = electronic_energy - previous_energy;
        previous_energy = electronic_energy;
        // A NaN, which `f64::max` would drop, must not count as converged.
        largest_commutator = commutators
            .iter()
            .map(Matrix::max_abs)
            .fold(0.0, |a, b| if a > b || a.is_nan() { a } else { b });
        history.push(ScfIteration {
            energy,
            energy_change: (iteration > 1).then_some(energy_change),
            commutator: largest_commutator,
        });
        debug!("SCF iteration {iteration:3}: energy {energy:.10} Hartree, commutator {largest_commutator:.2e}");
        if energy_change.abs() < convergence.energy && largest_commutator < convergence.commutator {
            if let Some(species) = half_filled {
                return Err(ScfError::HalfFilledPair { species, history });
            }
            let (orbitals, occupied) = match level_shift {
                Some((_, size)) => orbitals
                    .iter()
                    .zip(&occupied)
                    .map(|(orbitals, occupied)| orbitals.remove_level_shift(occupied, size))
                    .unzip(),
                None => (orbitals, occupied),
            };
            return Ok(ScfSolution {
                energy,
                electronic_energy,
                orbitals,
                occupied,
                density,
                history,
            });
        }

        let extrapolated = match &mut diis {
            Some(diis) => split_columns(&diis.extrapolate(join_columns(focks), join_columns(commutators))?, n_sets),
            None => focks,
        };
        let is_active = |active: Active| active.is_active(iteration, largest_commutator);
        effective_focks = match settings.damping {
            Some(damping) if is_active(damping.active) => extrapolated
                .iter()
                .zip(&effective_focks)
                .map(|(new, previous)| damping.mix(new, previous))
                .collect(),
            _ => extrapolated,
        };
        level_shift = settings
            .level_shift
            .filter(|level_shift| is_active(level_shift.active))
            .map(|level_shift| {
                let shifts = orbitals
                    .iter()
                    .zip(&occupied)
                    .map(|(orbitals, occupied)| level_shift.matrix(system, &occupied.filling_matrix(orbitals)));
                (shifts.collect(), level_shift.shift)
            });
    }
    if let Some(species) = half_filled {
        return Err(ScfError::HalfFilledPair { species, history });
    }
    Err(ScfError::NotConverged {
        iterations: convergence.max_iterations,
        energy_change: energy_change.abs(),
        commutator: largest_commutator,
        history,
    })
}

/// Returns the matrix with the columns of all `matrices`, which have the same number of rows, one
/// after the other.
fn join_columns(mut matrices: Vec<Matrix>) -> Matrix {
    if matrices.len() == 1 {
        return matrices.remove(0);
    }
    let nrows = matrices.first().map_or(0, Matrix::nrows);
    let ncols = matrices.iter().map(Matrix::ncols).sum();
    let data = matrices.iter().flat_map(|matrix| matrix.as_slice()).copied().collect();
    Matrix::from_column_major(nrows, ncols, data)
}

/// Splits `matrix` into `n` matrices with equally many columns, the inverse of [`join_columns`].
fn split_columns(matrix: &Matrix, n: usize) -> Vec<Matrix> {
    let ncols = matrix.ncols() / n;
    (0..n)
        .map(|k| matrix.columns(k * ncols..(k + 1) * ncols).to_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_operator::CorePotentials;
    use qc_shell::ShellKind;
    use qc_symmetry::Symmetry;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::{
        Convergence,
        Damping,
        LevelShift,
    };

    const CONVERGENCE: Convergence = Convergence {
        energy: 1e-11,
        commutator: 1e-10,
        max_iterations: 100,
    };

    /// One electron of each spin with the energy `Σ_σ tr(P^σ (h + a_σ D)) + b tr(P^α D) tr(P^β D)`,
    /// so `F^α = h + (a_α + b tr(P^β D)) D` and likewise for β. `D` is not diagonal in the orbitals
    /// of `h`, so the orbitals change until the solution, and `a_α ≠ a_β` makes the sets differ.
    struct Coupled<'a> {
        system: &'a ScfSystem<'a>,
        d: Matrix,
        a: [f64; 2],
        b: f64,
    }

    impl ScfMethod for Coupled<'_> {
        fn n_sets(&self) -> usize {
            2
        }

        fn occupy(&self, orbitals: &[Orbitals]) -> Result<Occupied, OccupationError> {
            let coefficients = [0, 1].map(|set: usize| orbitals[set].coefficients_of(&[0]));
            Ok(Occupied {
                orbitals: vec![FilledOrbitals::all_full(vec![0]); 2],
                density: Density::open_shell(coefficients[0].as_ref(), coefficients[1].as_ref()),
            })
        }

        fn evaluate(&mut self, density: &Density) -> ScfStep {
            let h = self.system.core_hamiltonian();
            let densities = [density.alpha(), density.beta()];
            let d = densities.map(|p| p.elementwise_dot(&self.d));
            let focks = [0, 1].map(|set: usize| {
                let mut fock = h.clone();
                fock.add_scaled(self.a[set] + self.b * d[1 - set], &self.d);
                fock
            });
            let one_electron: f64 = (0..2)
                .map(|set| densities[set].elementwise_dot(h) + self.a[set] * d[set])
                .sum();
            ScfStep {
                electronic_energy: one_electron + self.b * d[0] * d[1],
                commutators: (0..2)
                    .map(|set| self.system.commutator(&focks[set], densities[set]))
                    .collect(),
                focks: focks.to_vec(),
            }
        }
    }

    #[test]
    fn test_two_coupled_sets() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = ScfSystem::new(&h2, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
        let mut method = Coupled {
            system: &system,
            d: Matrix::from_column_major(2, 2, vec![1.0, 0.0, 0.0, 0.0]),
            a: [0.3, -0.4],
            b: 0.5,
        };
        let damping = Damping {
            factor: 0.3,
            active: Active::Iterations(3),
        };
        let level_shift = LevelShift {
            shift: 0.4,
            active: Active::Always,
        };
        let mut energies = Vec::new();
        for (damping, level_shift) in [(None, None), (Some(damping), Some(level_shift))] {
            for acceleration in [Acceleration::None, Acceleration::default()] {
                let settings: ScfSettings = ScfSettings {
                    damping,
                    level_shift,
                    acceleration,
                    ..ScfSettings::new(CONVERGENCE)
                };
                let label = format!("{acceleration:?}, {damping:?}, {level_shift:?}");
                let solution = iterate(&system, &mut method, &settings).unwrap();
                assert!(solution.history.len() > 3, "{label}: the orbitals must change");
                // The orbitals are those of the Fock matrices built anew from their density.
                let step = method.evaluate(&solution.density);
                assert_eq!(step.electronic_energy, solution.electronic_energy, "{label}");
                for (set, orbitals) in solution.orbitals.iter().enumerate() {
                    let expected = Orbitals::of(&system, &step.focks[set]).unwrap();
                    assert_approx_eq!(
                        abs iter => orbitals.energies(), expected.energies(), 1e-8, "{label}, set {set}"
                    );
                }
                // Set 0 is repelled from the first atom, set 1 attracted to it.
                let spin = solution.density.spin();
                assert!(spin[(0, 0)] < -0.1 && spin[(1, 1)] > 0.1, "{label}");
                energies.push(solution.energy);
            }
        }
        assert_approx_eq!(abs iter => energies, vec![energies[0]; 4], 1e-10, "every path");
    }

    /// Two electrons in each full and one spin-up electron in each half-filled orbital of `filled`,
    /// with the energy `2 tr(Q h) + b tr(Q D)²` of half the total density `Q`, so
    /// `F = h + b tr(Q D) D`.
    struct Shared<'a> {
        system: &'a ScfSystem<'a>,
        d: Matrix,
        b: f64,
        filled: FilledOrbitals,
    }

    impl ScfMethod for Shared<'_> {
        fn n_sets(&self) -> usize {
            1
        }

        fn occupy(&self, orbitals: &[Orbitals]) -> Result<Occupied, OccupationError> {
            Ok(Occupied {
                orbitals: vec![self.filled.clone()],
                density: restricted_density(&orbitals[0], &self.filled),
            })
        }

        fn evaluate(&mut self, density: &Density) -> ScfStep {
            let h = self.system.core_hamiltonian();
            let mut half = Matrix::zeros(h.nrows(), h.ncols());
            half.add_scaled(0.5, &density.total());
            let d = half.elementwise_dot(&self.d);
            let mut fock = h.clone();
            fock.add_scaled(self.b * d, &self.d);
            ScfStep {
                electronic_energy: 2.0 * half.elementwise_dot(h) + self.b * d * d,
                commutators: vec![self.system.commutator(&fock, &half)],
                focks: vec![fock],
            }
        }
    }

    /// The density of two electrons in each full and one spin-up electron in each half-filled
    /// orbital.
    fn restricted_density(orbitals: &Orbitals, filled: &FilledOrbitals) -> Density {
        let alpha = [filled.full.as_slice(), &filled.half].concat();
        Density::open_shell(
            orbitals.coefficients_of(&alpha).as_ref(),
            orbitals.coefficients_of(&filled.full).as_ref(),
        )
    }

    #[test]
    fn test_half_filled_orbitals() {
        let water = molecule(&[("O", [0.0; 3]), ("H", [0.0, 1.43, 1.11]), ("H", [0.0, -1.43, 1.11])], 0, 1);
        let basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        let system = ScfSystem::new(&water, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
        // Repulsion from the 2s function of the O atom. The third to fifth orbitals are close and
        // change their order with it, so all three are half-filled. The gaps to the full and the
        // empty ones are large enough that every path ends in the same configuration.
        let mut d = Matrix::zeros(7, 7);
        d[(1, 1)] = 1.0;
        let filled = FilledOrbitals {
            full: vec![0, 1],
            half: vec![2, 3, 4],
        };
        let mut method = Shared {
            system: &system,
            d,
            b: 0.3,
            filled: filled.clone(),
        };
        let level_shift = LevelShift {
            shift: 1.0,
            active: Active::Always,
        };
        let mut energies = Vec::new();
        for level_shift in [None, Some(level_shift)] {
            for acceleration in [Acceleration::None, Acceleration::default()] {
                let settings: ScfSettings = ScfSettings {
                    level_shift,
                    acceleration,
                    ..ScfSettings::new(CONVERGENCE)
                };
                let label = format!("{acceleration:?}, {level_shift:?}");
                let solution = iterate(&system, &mut method, &settings).unwrap();
                assert!(solution.history.len() > 3, "{label}: the orbitals must change");
                assert_eq!(solution.occupied, vec![filled.clone()], "{label}");
                let orbitals = &solution.orbitals[0];
                let density = restricted_density(orbitals, &filled);
                assert_approx_eq!(abs mat => density.alpha(), solution.density.alpha(), 1e-14, "{label}");
                assert_approx_eq!(abs mat => density.beta(), solution.density.beta(), 1e-14, "{label}");
                // The orbital energies are those of the Fock matrix without the shift.
                let step = method.evaluate(&solution.density);
                let expected = Orbitals::of(&system, &step.focks[0]).unwrap();
                assert_approx_eq!(abs iter => orbitals.energies(), expected.energies(), 1e-8, "{label}");
                energies.push(solution.energy);
            }
        }
        assert_approx_eq!(abs iter => energies, vec![energies[0]; 4], 1e-10, "every path");
    }

    /// Orbitals of a Fock matrix that doesn't depend on the density, occupied by their labels.
    struct Fixed {
        fock: Matrix,
        full: Vec<&'static str>,
        half: Vec<&'static str>,
    }

    impl ScfMethod for Fixed {
        fn n_sets(&self) -> usize {
            1
        }

        fn occupy(&self, orbitals: &[Orbitals]) -> Result<Occupied, OccupationError> {
            let labels = orbitals[0].labels();
            let indices = |names: &[&str]| {
                (0..labels.len())
                    .filter(|&i| names.contains(&labels[i].to_string().as_str()))
                    .collect()
            };
            let filled = FilledOrbitals {
                full: indices(&self.full),
                half: indices(&self.half),
            };
            assert_eq!(
                (filled.full.len(), filled.half.len()),
                (self.full.len(), self.half.len()),
                "every label exists"
            );
            Ok(Occupied {
                density: restricted_density(&orbitals[0], &filled),
                orbitals: vec![filled],
            })
        }

        fn evaluate(&mut self, _density: &Density) -> ScfStep {
            ScfStep {
                electronic_energy: -1.0,
                focks: vec![self.fock.clone()],
                commutators: vec![Matrix::zeros(1, 1)],
            }
        }
    }

    #[test]
    fn test_half_filled_pair() {
        // An open shell has the symmetry of the molecule if the electrons of each spin occupy both
        // orbitals of a pair or none.
        let n2 = molecule(&[("N", [0.0; 3]), ("N", [0.0, 0.0, 2.07])], 0, 1);
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let system = ScfSystem::new(&n2, &basis, &CorePotentials::default(), &Symmetry::detect(&n2, &basis), 1e-8).unwrap();
        let settings: ScfSettings = ScfSettings {
            acceleration: Acceleration::None,
            ..ScfSettings::new(CONVERGENCE)
        };
        for (full, half, is_symmetric) in [
            (vec!["1πux", "1πuy"], vec!["1πgx", "1πgy"], true),
            (vec!["1σg"], vec!["1πux", "1πuy"], true),
            (vec!["1σg"], vec!["1πux"], false),
            (vec!["1πux"], vec!["1πuy"], false),
            (vec!["1πux"], vec![], false),
        ] {
            let label = format!("full {full:?}, half {half:?}");
            let mut method = Fixed {
                fock: system.sap_hamiltonian(),
                full,
                half,
            };
            match iterate(&system, &mut method, &settings) {
                Ok(_) => assert!(is_symmetric, "{label}"),
                Err(ScfError::HalfFilledPair { species, .. }) => {
                    assert!(!is_symmetric, "{label}");
                    assert_eq!(species.to_string(), "πu", "{label}");
                }
                Err(error) => panic!("{label}: {error}"),
            }
        }
    }

    #[test]
    fn test_join_and_split_columns() {
        let matrices: Vec<Matrix> = (0..3)
            .map(|k| Matrix::from_fn(2, 4, |i, j| (100 * k + 10 * i + j) as f64))
            .collect();
        let joined = join_columns(matrices.clone());
        assert_eq!((joined.nrows(), joined.ncols()), (2, 12));
        assert_eq!(joined[(1, 6)], 112.0);
        assert_eq!(split_columns(&joined, 3), matrices);
        assert_eq!(split_columns(&join_columns(matrices[..1].to_vec()), 1), matrices[..1]);
    }
}
