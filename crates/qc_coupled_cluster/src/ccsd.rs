//! CCSD correlation energies.

use std::time::{
    Duration,
    Instant,
};

use log::debug;
use qc_hartree_fock::{
    RhfResult,
    RohfReference,
    SpinOrbitals,
    UhfResult,
};
use qc_iteration::{
    Diis,
    DiisVector,
};
use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_operator::{
    OperatorMatrix,
    overlap,
};
use qc_orbital_integrals::{
    BlockSource,
    CorrelatedOrbitals,
    FrozenCore,
    FrozenCoreError,
    RestrictedOpenOrbitals,
};
use qc_parallel::Threads;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};
use thiserror::Error;

use crate::closed_shell::ClosedShellEquations;
use crate::equations::{
    Amplitudes,
    CcsdEquations,
};
use crate::restricted_open_shell::{
    RestrictedOpenAmplitudes,
    RestrictedOpenShellEquations,
};
use crate::spatial_blocks::to_matrix;
use crate::spin_tensor::SpinTensor;

/// When the CCSD iterations stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcsdConvergence {
    /// The norm of the change of all amplitudes in an iteration must be below this. Each distinct
    /// amplitude counts once: `√(Σ_ia (Δt_i^a)² + Σ_{i<j, a<b} (Δt_ij^ab)²)` over the spin
    /// orbitals.
    ///
    /// The change is the difference between the amplitudes that are inserted in the equations and
    /// those that the equations give, so it vanishes only at the solution.
    pub amplitudes: f64,
    /// The energy change between two iterations must be below this, in Eₕ.
    pub energy: f64,
    /// The largest number of iterations.
    pub max_iterations: usize,
}

/// How the CCSD equations are solved.
///
/// # Examples
///
/// ```
/// use qc_coupled_cluster::{
///     CcsdConvergence,
///     CcsdSettings,
/// };
///
/// let convergence = CcsdConvergence {
///     amplitudes: 1e-7,
///     energy: 1e-9,
///     max_iterations: 100,
/// };
/// let settings = CcsdSettings::new(convergence);
/// assert_eq!(settings.diis_history, 8);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcsdSettings {
    /// When the iterations count as converged, and when they give up.
    pub convergence: CcsdConvergence,
    /// The largest number of iterations whose amplitudes are combined to converge faster (DIIS, see
    /// [`Diis`]). With 0 or 1 every iteration starts from the amplitudes of the last one.
    ///
    /// The history takes memory for two sets of amplitudes per iteration.
    pub diis_history: usize,
}

impl CcsdSettings {
    /// Returns settings with the given thresholds and a DIIS history of 8 iterations.
    pub fn new(convergence: CcsdConvergence) -> Self {
        Self {
            convergence,
            diis_history: 8,
        }
    }
}

/// A solution of the CCSD equations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcsdResult {
    /// The correlation energy in Eₕ, to be added to the Hartree–Fock energy.
    pub correlation_energy: f64,
    /// The T₁ diagnostic of Lee and Taylor (<https://doi.org/10.1002/qua.560360824>), a measure of
    /// how well a single determinant describes the molecule.
    ///
    /// With the number `N` of correlated electrons, it is
    ///
    /// - `√(Σ_ia (t_i^a)² / N)` over spatial orbitals for a closed shell, the original definition,
    /// - `√(Σ_ia (t_i^a)² / (2 N))` over spin orbitals for unrestricted orbitals. Some programs,
    ///   such as Psi4, leave out the 2, which gives values larger by `√2`.
    /// - `½ √(S / N)` for restricted open-shell orbitals, as in Psi4. With the amplitudes `α_ia` of
    ///   spin up and `β_ia` of spin down over spatial orbitals, `S` is the sum of `(α_ia + β_ia)²`
    ///   for closed `i` and empty `a`, `2 β_ia²` for closed `i` and open `a`, and `2 α_ia²` for
    ///   open `i` and empty `a`. The difference of both spins in the closed shells is left out,
    ///   because it describes their spin polarisation and not a failure of the single determinant.
    ///
    /// All agree for a closed shell. As a rule of thumb, CCSD is less reliable for closed shells
    /// above 0.02. Large values for unrestricted orbitals mostly show spin contamination, and their
    /// size says little about the error of the energy.
    pub t1_diagnostic: f64,
    /// The number of iterations.
    pub n_iterations: usize,
}

/// A solution of the CCSD equations with the correction (T).
#[derive(Clone, Copy, Debug)]
pub struct CcsdTResult {
    /// The solution of the CCSD equations. Its correlation energy is without the correction.
    pub ccsd: CcsdResult,
    /// The correction (T) for the excitations of three electrons in Eₕ.
    pub triples_energy: f64,
    /// The time that the correction took after the iterations, with the preparation of its
    /// integrals.
    pub triples_time: Duration,
}

impl CcsdTResult {
    /// Returns the result with a correction whose computation began at `start` and has just ended.
    fn new(ccsd: CcsdResult, triples_energy: f64, start: Instant) -> Self {
        let triples_time = start.elapsed();
        debug!(
            "CCSD(T): triples correction {triples_energy:.10} Eₕ, {:.3} s",
            triples_time.as_secs_f64()
        );
        Self {
            ccsd,
            triples_energy,
            triples_time,
        }
    }

    /// Returns the CCSD(T) correlation energy in Eₕ, to be added to the Hartree–Fock energy.
    pub fn correlation_energy(&self) -> f64 {
        self.ccsd.correlation_energy + self.triples_energy
    }
}

/// Error returned if a CCSD energy cannot be computed.
#[derive(Debug, Error)]
pub enum CcsdError {
    /// The frozen core doesn't fit the orbitals.
    #[error(transparent)]
    FrozenCore(#[from] FrozenCoreError),
    /// The iterations didn't meet the thresholds of the [`CcsdConvergence`].
    #[error(
        "CCSD not converged after {iterations} iterations: last energy change {energy_change:e} Eₕ, \
         change of the amplitudes {amplitude_change:e}"
    )]
    NotConverged {
        /// The number of iterations, fewer than allowed if the energy was no longer finite.
        iterations: usize,
        /// The absolute energy change in the last iteration in Eₕ, infinite if there was none.
        energy_change: f64,
        /// The norm of the change of the amplitudes in the last iteration, infinite if there was
        /// none.
        amplitude_change: f64,
    },
    /// The amplitudes cannot be extrapolated.
    #[error("cannot extrapolate the amplitudes")]
    Eigen(#[from] EigenError),
    /// The integrals and amplitudes don't fit in the memory budget.
    #[error(transparent)]
    Memory(#[from] MemoryError),
}

/// Returns the CCSD correlation energy of the restricted Hartree–Fock solution `reference`.
///
/// The orbitals of `core` are left out of the occupied orbitals, [`FrozenCore::none`] correlates
/// all electrons. `eri` must have the integrals over the basis functions of `reference`, normally
/// those of its Hartree–Fock calculation. If they are in symmetry blocks, it has to be the same
/// symmetry as that of `reference`.
///
/// # Method
///
/// The equations are written over spatial orbitals, and the single excitations enter as changes of
/// the orbitals of the integrals (Koch et al., <https://doi.org/10.1016/0009-2614(94)00898-1>).
///
/// They are iterated from the amplitudes of MP2 until the changes of the energy and of the
/// amplitudes are below the thresholds of `settings`. Each iteration starts from the combination of
/// the earlier amplitudes for which the same combination of their changes is smallest (DIIS,
/// Scuseria, Lee and Schaefer, <https://doi.org/10.1016/0009-2614(86)80461-4>). Every iteration is
/// logged at debug level. An iteration takes of the order of `n_occ² n_empty⁴` operations.
///
/// The contractions of the iterations and the DIIS extrapolation are divided among the `threads`,
/// the transformation of the integrals is not. The results for different numbers of threads may
/// differ by rounding errors.
///
/// With integrals in symmetry blocks, no quantity has elements that vanish by symmetry. `n` irreps
/// with similar numbers of orbitals divide the operations by up to `n²` and the memory by up to
/// `n`. For linear molecules the integrals can be over real functions or over those with a definite
/// angular momentum about the axis ([`EriBlocks::compute_axial`](qc_integral::EriBlocks::compute_axial),
/// [`EriFactorBlocks::cholesky_axial`](qc_integral::EriFactorBlocks::cholesky_axial)), which have more
/// irreps. Other forms of the integrals are used without symmetry, and the energy
/// is the same.
///
/// Only the amplitudes of pairs of electrons with different spins are computed, because those of
/// pairs with the same spin follow from them.
///
/// # Accuracy
///
/// The energy is linear in the errors of the amplitudes and of the orbitals, so `reference` has to
/// be converged to a smaller commutator than the Hartree–Fock energy alone needs. For two electrons
/// CCSD is exact in the given basis.
///
/// With vectors of a Cholesky decomposition or density fitting as `eri`, the energy also has their
/// error, as in MP2.
///
/// The iterations can diverge if occupied and empty orbitals are close in energy, as in stretched
/// bonds.
///
/// # Memory
///
/// All tensors are reserved from `budget`. The largest are the integrals over four empty orbitals,
/// `n_empty⁴ / 2` numbers. Computing them takes about a third as many more, or fewer if these don't
/// fit, but then it takes longer. With many electrons, the integrals over three empty orbitals,
/// `2 n_occ n_empty³` numbers, and the DIIS history, up to `2 n_occ² n_empty²` numbers per
/// iteration kept, are as large.
///
/// With integrals in symmetry blocks, all of these are divided by about the number of irreps. The
/// integrals over three empty orbitals are then `3 n_occ n_empty³` numbers before the division, and
/// computing those over four empty ones takes up to about as many more as they have themselves, or
/// fewer if these don't fit.
///
/// Vectors as `eri` don't reduce the memory, because all integrals over orbitals are assembled from
/// them. In symmetry blocks, the vectors for all pairs of orbitals are kept meanwhile. For `M`
/// vectors they have up to `M (n_occ + n_empty)²` numbers, divided by about the number of irreps,
/// and the work is not split if these don't fit.
///
/// # Errors
///
/// - [`CcsdError::FrozenCore`] if `core` can't be separated from the other occupied orbitals (see
///   [`CorrelatedOrbitals::new`]).
/// - [`CcsdError::NotConverged`] if the thresholds are not met within
///   [`CcsdConvergence::max_iterations`], or if the iterations diverge.
/// - [`CcsdError::Eigen`] if the extrapolation fails.
/// - [`CcsdError::Memory`] if the tensors don't fit in the budget.
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions, or if `eri`
/// is in symmetry blocks and the orbitals don't have its symmetry. Panics for orbitals of [definite
/// angular momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals) if `eri` is not over functions
/// that have one too.
///
/// # Examples
///
/// ```
/// use qc_coupled_cluster::{
///     CcsdConvergence,
///     CcsdSettings,
///     rhf_ccsd,
/// };
/// # use qc_hartree_fock::rhf;
/// # use qc_integral::EriTensor;
/// # use qc_jk::InCoreJk;
/// # use qc_molecule::{
/// #     Atom,
/// #     Element,
/// #     Molecule,
/// # };
/// # use qc_operator::CorePotentials;
/// use qc_orbital_integrals::FrozenCore;
/// use qc_parallel::Threads;
/// # use qc_scf::{
/// #     Convergence,
/// #     ScfSettings,
/// #     ScfSystem,
/// # };
/// # use qc_shell::{
/// #     AoBasis,
/// #     Shell,
/// #     ShellKind,
/// # };
/// # use qc_symmetry::Symmetry;
/// # use qc_utils::memory::MemoryBudget;
/// #
/// # let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
/// # let hydrogen = Element::from_symbol("H").unwrap();
/// # let molecule = Molecule::new(positions.map(|r| Atom::new(hydrogen, r)).to_vec(), 0, 1)?;
/// # let mut shells = Vec::new();
/// # for position in positions {
/// #     let exponents = vec![3.42525091, 0.62391373, 0.1688554];
/// #     let coefficients = vec![0.15432897, 0.53532814, 0.44463454];
/// #     shells.push(Shell::new(position, 0, ShellKind::Spherical, exponents, coefficients)?);
/// # }
/// # let basis = AoBasis::new(shells);
/// # let symmetry = Symmetry::detect(&molecule, &basis);
/// # let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8)?;
/// # let budget = MemoryBudget::unlimited();
/// # let mut jk = InCoreJk::new(EriTensor::compute(&basis, 1e-12, &budget)?);
/// # let convergence = Convergence {
/// #     energy: 1e-10,
/// #     commutator: 1e-9,
/// #     max_iterations: 100,
/// # };
/// // H2 in STO-3G with a bond length of 1.4 bohr.
/// let reference = rhf(&system, &mut jk, &ScfSettings::new(convergence))?;
/// let settings = CcsdSettings::new(CcsdConvergence {
///     amplitudes: 1e-7,
///     energy: 1e-9,
///     max_iterations: 100,
/// });
/// let threads = Threads::serial();
/// let ccsd = rhf_ccsd(&reference, &FrozenCore::none(), jk.eri(), &settings, &budget, &threads)?;
///
/// // Szabo and Ostlund, section 4.1, have −0.0206 for the exact correlation energy.
/// assert!((ccsd.correlation_energy - (-0.0206)).abs() < 1e-4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn rhf_ccsd<'a>(
    reference: &RhfResult,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<CcsdResult, CcsdError> {
    let orbitals = CorrelatedOrbitals::new(&reference.orbitals, &reference.occupied, core)?;
    let equations = ClosedShellEquations::new(&orbitals, eri.into(), budget, threads)?;
    Ok(solve(&equations, settings, threads)?.result(&equations))
}

/// Returns the CCSD(T) correlation energy of the restricted Hartree–Fock solution `reference`.
///
/// This is CCSD with a correction for the excitations of three electrons, which matter for weak
/// interactions in particular. The arguments, the iterations and the symmetry blocks are those of
/// [`rhf_ccsd`].
///
/// # Method
///
/// The correction is computed once from the converged amplitudes, as the terms of fourth-order
/// perturbation theory with triple excitations and one of fifth order that couples them to the
/// single ones (Raghavachari, Trucks, Pople and Head-Gordon,
/// <https://doi.org/10.1016/S0009-2614(89)87395-6>). It takes of the order of `n_occ³ n_empty⁴`
/// operations, which are divided among the `triples_threads`, while `threads` are those of the
/// iterations. For two electrons it is zero. For the same amplitudes it is the same for any number
/// of threads.
///
/// # Accuracy
///
/// The correction is linear in the errors of the amplitudes. Like any perturbation theory, it
/// fails if occupied and empty orbitals are close in energy, as in stretched bonds, where it
/// becomes much too large.
///
/// # Memory
///
/// The integrals over four empty orbitals and the DIIS history are freed after the iterations.
/// The correction then needs the integrals over three empty orbitals twice for a short time,
/// `2 n_occ n_empty³` numbers, and `2 n_empty³` numbers for each thread. Both are divided by about
/// the number of irreps. Fewer threads work if the budget isn't enough for all. With one thread
/// this is less than CCSD needs, unless there are many electrons in a small basis set.
///
/// # Errors
///
/// The same as for [`rhf_ccsd`].
///
/// # Panics
///
/// The same as for [`rhf_ccsd`].
pub fn rhf_ccsd_t<'a>(
    reference: &RhfResult,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
    threads: &Threads,
    triples_threads: &Threads,
) -> Result<CcsdTResult, CcsdError> {
    let orbitals = CorrelatedOrbitals::new(&reference.orbitals, &reference.occupied, core)?;
    let equations = ClosedShellEquations::new(&orbitals, eri.into(), budget, threads)?;
    let solution = solve(&equations, settings, threads)?;
    let ccsd = solution.result(&equations);
    let start = Instant::now();
    let triples_energy = equations.into_triples(solution.amplitudes)?.energy(triples_threads)?;
    Ok(CcsdTResult::new(ccsd, triples_energy, start))
}

/// Returns the CCSD correlation energy of the unrestricted Hartree–Fock solution `reference`.
///
/// The orbitals of `core` are left out of the occupied orbitals of both spins. `eri` must have the
/// integrals over the basis functions of `reference`. If they are in symmetry blocks, it has to be
/// the same symmetry as that of `reference`, and no quantity has elements that vanish by symmetry,
/// as in [`rhf_ccsd`]. Orbitals of [definite angular
/// momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals) may be different ones for `m` and
/// `−m`. If they are the same, their integrals are shared.
///
/// The iterations and the accuracy are those of [`rhf_ccsd`]. The equations are those of Stanton,
/// Gauss, Watts and Bartlett (<https://doi.org/10.1063/1.460620>) over spin orbitals, with separate
/// amplitudes for the combinations of spins `αα`, `αβ` and `ββ`. An iteration takes several times
/// as long as for a closed shell of the same size.
///
/// # Memory
///
/// As for [`rhf_ccsd`], but the integrals over four empty orbitals are `1.5 n_empty⁴` numbers, and
/// about a ninth as many more while they are computed. The DIIS history has up to three blocks of
/// `t_ij^ab` for each of the two sets of amplitudes per iteration.
///
/// Symmetry blocks divide all of these by about the number of irreps. The integrals over three
/// empty orbitals, `4 n_occ n_empty³` numbers for `n_occ` occupied orbitals of each spin, are then
/// stored in several orders, as `14 n_occ n_empty³` numbers before the division.
///
/// # Errors
///
/// The same as for [`rhf_ccsd`].
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions, or if `eri`
/// is in symmetry blocks and the orbitals don't have its symmetry. Panics for orbitals of [definite
/// angular momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals) if `eri` is not over functions
/// that have one too.
pub fn uhf_ccsd<'a>(
    reference: &UhfResult,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<CcsdResult, CcsdError> {
    let equations = unrestricted_equations(reference, core, eri.into(), budget, threads)?;
    Ok(solve(&equations, settings, threads)?.result(&equations))
}

/// Returns the CCSD(T) correlation energy of the unrestricted Hartree–Fock solution `reference`.
///
/// This is CCSD with a correction for the excitations of three electrons. The arguments, the
/// iterations, the symmetry blocks and the orbitals of definite angular momentum are those of
/// [`uhf_ccsd`], the correction is that of [`rhf_ccsd_t`]. For a closed shell the energy is the
/// same as there.
///
/// The correction takes several times as long as for a closed shell of the same size.
///
/// # Memory
///
/// The integrals over four empty orbitals and the DIIS history are freed after the iterations. The
/// correction then needs up to `7 n_occ n_empty³` numbers for `n_occ` occupied orbitals of each
/// spin while it is prepared, `3 n_occ n_empty³` afterwards, and `1.5 n_empty³` for each thread, of
/// which fewer work if the budget isn't enough for all. All are divided by about the number of
/// irreps.
///
/// # Errors
///
/// The same as for [`rhf_ccsd`].
///
/// # Panics
///
/// The same as for [`uhf_ccsd`].
pub fn uhf_ccsd_t<'a>(
    reference: &UhfResult,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
    threads: &Threads,
    triples_threads: &Threads,
) -> Result<CcsdTResult, CcsdError> {
    let equations = unrestricted_equations(reference, core, eri.into(), budget, threads)?;
    let solution = solve(&equations, settings, threads)?;
    let ccsd = solution.result(&equations);
    let start = Instant::now();
    let triples_energy = equations.into_triples(solution.amplitudes)?.energy(triples_threads)?;
    Ok(CcsdTResult::new(ccsd, triples_energy, start))
}

/// Returns the equations for the orbitals of `reference` without `core`.
fn unrestricted_equations<'a>(
    reference: &UhfResult,
    core: &FrozenCore,
    eri: BlockSource<'_>,
    budget: &'a MemoryBudget,
    threads: &'a Threads,
) -> Result<CcsdEquations<'a>, CcsdError> {
    let correlated = |set: &SpinOrbitals| CorrelatedOrbitals::new(&set.orbitals, &set.occupied, core);
    let (alpha, beta) = (correlated(&reference.alpha)?, correlated(&reference.beta)?);
    Ok(CcsdEquations::unrestricted(&alpha, &beta, eri, budget, threads)?)
}

/// Returns the CCSD correlation energy of the restricted open-shell Hartree–Fock solution
/// `reference` (see
/// [`RohfResult::with_fock_matrices`](qc_hartree_fock::RohfResult::with_fock_matrices)).
///
/// The amplitudes of both spins are independent, as in [`uhf_ccsd`]. Several other definitions of
/// CCSD exist for such a solution, which restrict the amplitudes to keep the total spin of the wave
/// function and give slightly different energies, among them that of [`rohf_rccsd`]. The Fock
/// matrices have elements between occupied and empty orbitals, which enter the equations.
///
/// The orbitals of `core` are left out of the closed orbitals (see
/// [`CorrelatedOrbitals::semicanonical`]), so they are the same for both spins. `eri` must have the
/// integrals over the basis functions of `reference`, in symmetry blocks only for the same symmetry
/// as that of `reference`. For a closed shell the energy is that of [`rhf_ccsd`]. Method, accuracy,
/// time and memory are otherwise those of [`uhf_ccsd`].
///
/// # Errors
///
/// The same as for [`rhf_ccsd`].
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions, or if `eri`
/// is in symmetry blocks and the orbitals don't have its symmetry. Panics for orbitals of [definite
/// angular momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals) if `eri` is not over functions
/// that have one too.
pub fn rohf_ccsd<'a>(
    reference: &RohfReference<'_>,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<CcsdResult, CcsdError> {
    let (_, _, ccsd) = solve_restricted_open(reference, core, eri.into(), settings, budget, threads)?;
    Ok(ccsd)
}

/// Returns the CCSD(T) correlation energy of the restricted open-shell Hartree–Fock solution
/// `reference` (see
/// [`RohfResult::with_fock_matrices`](qc_hartree_fock::RohfResult::with_fock_matrices)).
///
/// This is CCSD with independent amplitudes of both spins and a correction for the excitations of
/// three electrons. The arguments, the iterations, the symmetry blocks and the orbitals of definite
/// angular momentum are those of [`rohf_ccsd`]. For a closed shell the energy is that of
/// [`rhf_ccsd_t`].
///
/// # Method
///
/// The correction is that of Watts, Gauss and Bartlett (<https://doi.org/10.1063/1.464480>). The
/// orbitals of each spin diagonalise its Fock matrix within the occupied and within the empty ones
/// (see [`CorrelatedOrbitals::semicanonical`]), and the elements between both enter the correction.
/// So it doesn't depend on how the closed, open and empty orbitals are chosen within each of the
/// three sets.
///
/// Time and memory are otherwise those of [`uhf_ccsd_t`].
///
/// # Errors
///
/// The same as for [`rhf_ccsd`].
///
/// # Panics
///
/// The same as for [`rohf_ccsd`].
pub fn rohf_ccsd_t<'a>(
    reference: &RohfReference<'_>,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
    threads: &Threads,
    triples_threads: &Threads,
) -> Result<CcsdTResult, CcsdError> {
    let (equations, amplitudes, ccsd) = solve_restricted_open(reference, core, eri.into(), settings, budget, threads)?;
    let start = Instant::now();
    let triples_energy = equations.into_triples(amplitudes)?.energy(triples_threads)?;
    Ok(CcsdTResult::new(ccsd, triples_energy, start))
}

/// Returns the equations with independent amplitudes of both spins for the semi-canonical orbitals
/// of `reference` without `core`, and their solution.
fn solve_restricted_open<'a>(
    reference: &RohfReference<'_>,
    core: &FrozenCore,
    eri: BlockSource<'_>,
    settings: &CcsdSettings,
    budget: &'a MemoryBudget,
    threads: &'a Threads,
) -> Result<(CcsdEquations<'a>, Amplitudes<'a>, CcsdResult), CcsdError> {
    let focks = [&reference.fock_alpha, &reference.fock_beta];
    let [alpha, beta] = CorrelatedOrbitals::semicanonical(reference, core)?;
    let equations = CcsdEquations::with_coupling(&alpha, &beta, focks, eri, budget, threads)?;
    let solution = solve(&equations, settings, threads)?;
    let overlap = eri.basis().matrix(&overlap());
    let ccsd = CcsdResult {
        t1_diagnostic: restricted_open_t1_diagnostic(&solution.amplitudes.singles, equations.orbitals(), eri, &overlap),
        ..solution.result(&equations)
    };
    Ok((equations, solution.amplitudes, ccsd))
}

/// Returns the partially spin-restricted CCSD correlation energy (RCCSD) of the restricted
/// open-shell Hartree–Fock solution `reference` (see
/// [`RohfResult::with_fock_matrices`](qc_hartree_fock::RohfResult::with_fock_matrices)).
///
/// The amplitudes of both spins are not independent as in [`rohf_ccsd`], but restricted so that
/// `S₊ T|0⟩ = 0`, where `S₊` raises the spin of an electron and `|0⟩` is the Hartree–Fock
/// determinant (Knowles, Hampel and Werner, <https://doi.org/10.1063/1.465990>). The linear terms of
/// the wave function `exp(T)|0⟩` then have the total spin of the determinant, but its products of
/// amplitudes still don't have it exactly. This is the RCCSD method of Molpro.
///
/// The energy is usually a little higher than that of [`rohf_ccsd`], by 0.06 mEₕ for OH at its
/// equilibrium distance in cc-pVDZ. For a closed shell both are that of [`rhf_ccsd`], and without
/// closed orbitals they are the same too.
///
/// # Method
///
/// The equations are written over spatial orbitals common to both spins, whose Fock matrices are
/// not diagonal, with the integrals of [`rhf_ccsd`]. In each iteration, what is left of them is
/// projected on the space of the restricted amplitudes. The solution doesn't depend on how the
/// closed, open and empty orbitals are chosen within each of the three sets.
///
/// The sums over pairs of empty orbitals take about as long as for a closed shell, the others
/// nearly as long as in [`rohf_ccsd`]. With integrals in symmetry blocks, no quantity has elements
/// that vanish by symmetry, as in [`rhf_ccsd`].
///
/// The orbitals of `core` are left out of the closed orbitals. `eri` must have the integrals over
/// the basis functions of `reference`. If they are in symmetry blocks, it has to be the same
/// symmetry as that of `reference`.
///
/// # Memory
///
/// The integrals are as many as for [`rhf_ccsd`], where the open orbitals count both as occupied
/// and as empty ones. The largest are `n_empty⁴ / 2` numbers, a third of those of [`rohf_ccsd`].
/// The DIIS history is that of [`rohf_ccsd`]. Symmetry blocks divide all of them by about the
/// number of irreps.
///
/// # Errors
///
/// The same as for [`rhf_ccsd`].
///
/// # Panics
///
/// Panics if `core`, `eri` and `reference` have different numbers of basis functions, or if `eri`
/// is in symmetry blocks and the orbitals don't have its symmetry. Panics for orbitals of [definite
/// angular momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals) if `eri` is not over functions
/// that have one too.
pub fn rohf_rccsd<'a>(
    reference: &RohfReference<'_>,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<CcsdResult, CcsdError> {
    let (_, _, ccsd) = solve_spin_restricted(reference, core, eri.into(), settings, budget, threads)?;
    Ok(ccsd)
}

/// Returns the correlation energy of partially spin-restricted CCSD with the correction (T),
/// RCCSD(T), for the restricted open-shell Hartree–Fock solution `reference` (see
/// [`RohfResult::with_fock_matrices`](qc_hartree_fock::RohfResult::with_fock_matrices)).
///
/// The arguments, the iterations, the symmetry blocks and the orbitals of definite angular momentum
/// are those of [`rohf_rccsd`]. For a closed shell the energy is that of [`rhf_ccsd_t`], and
/// without closed orbitals that of [`rohf_ccsd_t`].
///
/// # Method
///
/// The converged amplitudes are rotated to the orbitals of [`rohf_ccsd_t`], which are different for
/// both spins, and the correction is computed from them as there. It is not restricted to keep the
/// total spin. This is the definition behind the published energies of two distant NH molecules in
/// <https://arxiv.org/abs/0909.3417>.
///
/// # Accuracy
///
/// The energy of two distant molecules that both have open shells is not exactly the sum of their
/// energies, unlike for [`rohf_ccsd_t`]. For two NH molecules in cc-pVDZ the difference is
/// −0.5 µEₕ, and −3.2 µEₕ without the correction. It vanishes if only one of the molecules has open
/// shells.
///
/// # Memory
///
/// The integrals of [`rohf_rccsd`] are freed after the iterations. The integrals that the
/// correction needs are then computed for the orbitals of each spin. They and the correction need
/// up to `7 n_occ n_empty³` numbers for `n_occ` occupied orbitals of each spin, divided by about
/// the number of irreps, as in [`uhf_ccsd_t`]. This is less than the iterations need,
/// unless there are many electrons in a small basis set.
///
/// # Errors
///
/// The same as for [`rhf_ccsd`].
///
/// # Panics
///
/// The same as for [`rohf_rccsd`].
pub fn rohf_rccsd_t<'a>(
    reference: &RohfReference<'_>,
    core: &FrozenCore,
    eri: impl Into<BlockSource<'a>>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
    threads: &Threads,
    triples_threads: &Threads,
) -> Result<CcsdTResult, CcsdError> {
    let eri = eri.into();
    let (equations, amplitudes, ccsd) = solve_spin_restricted(reference, core, eri, settings, budget, threads)?;
    let start = Instant::now();
    let [alpha, beta] = CorrelatedOrbitals::semicanonical(reference, core)?;
    let focks = [&reference.fock_alpha, &reference.fock_beta];
    let triples = equations.into_triples(amplitudes, [&alpha, &beta], focks, eri)?;
    let triples_energy = triples.energy(triples_threads)?;
    Ok(CcsdTResult::new(ccsd, triples_energy, start))
}

/// Returns the equations with restricted amplitudes for the orbitals of `reference` without `core`,
/// and their solution.
fn solve_spin_restricted<'a>(
    reference: &RohfReference<'_>,
    core: &FrozenCore,
    eri: BlockSource<'_>,
    settings: &CcsdSettings,
    budget: &'a MemoryBudget,
    threads: &'a Threads,
) -> Result<(RestrictedOpenShellEquations<'a>, RestrictedOpenAmplitudes<'a>, CcsdResult), CcsdError> {
    let focks = [&reference.fock_alpha, &reference.fock_beta];
    let [alpha, beta] = RestrictedOpenOrbitals::new(reference.result, core)?.of_spins();
    let equations = RestrictedOpenShellEquations::new(&alpha, &beta, focks, eri, budget, threads)?;
    let solution = solve(&equations, settings, threads)?;
    let ccsd = CcsdResult {
        t1_diagnostic: equations.t1_diagnostic(&solution.amplitudes)?,
        ..solution.result(&equations)
    };
    Ok((equations, solution.amplitudes, ccsd))
}

/// Returns the T₁ diagnostic for restricted open-shell orbitals, see [`CcsdResult::t1_diagnostic`].
///
/// `orbitals` are those of spin up and spin down in the order of `singles`, arranged for `eri`.
/// They may differ within the closed, open and empty ones. `overlap` is the overlap matrix of the
/// basis functions.
///
/// The closed orbitals are those occupied by spin down, the orbitals empty for both spins those
/// empty for spin up. The amplitudes of the other spin are projected on them, and what the
/// projection leaves out belongs to the open orbitals.
fn restricted_open_t1_diagnostic(
    singles: &SpinTensor,
    orbitals: [&CorrelatedOrbitals; 2],
    eri: BlockSource<'_>,
    overlap: &Matrix,
) -> f64 {
    let [alpha, beta] = orbitals;
    let n_electrons = alpha.occupied.len() + beta.occupied.len();
    if n_electrons == 0 {
        return 0.0;
    }
    let [t_alpha, t_beta] = [0, 1].map(|spin| to_matrix(&singles.blocks[spin].tensor));
    let square = |matrix: &Matrix| matrix.elementwise_dot(matrix);
    let closed = eri.operator_elements(overlap, [&beta.occupied, &alpha.occupied]);
    let empty = eri.operator_elements(overlap, [&beta.empty, &alpha.empty]);
    let closed_alpha = closed * &t_alpha;
    let empty_beta = &t_beta * empty;
    let from_open = square(&t_alpha) - square(&closed_alpha);
    let to_open = square(&t_beta) - square(&empty_beta);
    let sum = square(&(closed_alpha + empty_beta)) + 2.0 * (from_open + to_open);
    0.5 * (sum / n_electrons as f64).sqrt()
}

/// The CCSD equations of a molecule for given orbitals, in a form for certain kinds of orbitals.
pub(crate) trait Equations {
    type Amplitudes: CcsdAmplitudes;

    /// Returns the number of correlated electrons.
    fn n_electrons(&self) -> usize;

    /// Returns the amplitudes from which the iterations start, those of first-order perturbation
    /// theory. Their energy is that of MP2 if the Fock matrix is diagonal within the occupied and
    /// within the empty orbitals.
    fn first_order_amplitudes(&self) -> Result<Self::Amplitudes, MemoryError>;

    /// Returns the correlation energy of `amplitudes` in Eₕ.
    fn energy(&self, amplitudes: &Self::Amplitudes) -> Result<f64, MemoryError>;

    /// Returns the amplitudes that the CCSD equations give if `amplitudes` are inserted in all
    /// terms except those with orbital energies. The solution of the equations is unchanged by it.
    fn updated(&self, amplitudes: &Self::Amplitudes) -> Result<Self::Amplitudes, MemoryError>;
}

/// The amplitudes of the excitations of one and two electrons.
pub(crate) trait CcsdAmplitudes: DiisVector<Error = CcsdError> {
    /// Subtracts `other`.
    fn subtract(&mut self, other: &Self);

    /// Returns the Euclidean norm, in which every distinct amplitude over spin orbitals counts
    /// once.
    fn norm(&self) -> f64;

    /// Returns the Euclidean norm of the amplitudes of one electron over spin orbitals.
    fn singles_norm(&self) -> f64;
}

/// The converged amplitudes.
struct Solution<A> {
    amplitudes: A,
    energy: f64,
    n_iterations: usize,
}

impl<A: CcsdAmplitudes> Solution<A> {
    /// Returns the result, with the T₁ diagnostic over spin orbitals.
    fn result(&self, equations: &impl Equations<Amplitudes = A>) -> CcsdResult {
        // Without electrons there are no amplitudes either.
        let n_electrons = equations.n_electrons().max(1) as f64;
        CcsdResult {
            correlation_energy: self.energy,
            t1_diagnostic: self.amplitudes.singles_norm() / (2.0 * n_electrons).sqrt(),
            n_iterations: self.n_iterations,
        }
    }
}

/// Iterates `equations` from the amplitudes of first-order perturbation theory.
fn solve<E: Equations>(
    equations: &E,
    settings: &CcsdSettings,
    threads: &Threads,
) -> Result<Solution<E::Amplitudes>, CcsdError> {
    let convergence = &settings.convergence;
    let mut diis = (settings.diis_history > 1).then(|| Diis::new(settings.diis_history).with_threads(threads));
    let mut amplitudes = equations.first_order_amplitudes()?;
    let mut energy = equations.energy(&amplitudes)?;
    debug!("CCSD: correlation energy {energy:.10} Eₕ of the first-order amplitudes");
    let (mut iterations, mut energy_change, mut amplitude_change) = (0, f64::INFINITY, f64::INFINITY);
    while iterations < convergence.max_iterations {
        iterations += 1;
        let updated = equations.updated(&amplitudes)?;
        // The sign of the change matters neither for its norm nor for the extrapolation.
        let mut change = amplitudes;
        change.subtract(&updated);
        amplitude_change = change.norm();
        let previous_energy = std::mem::replace(&mut energy, equations.energy(&updated)?);
        energy_change = (energy - previous_energy).abs();
        debug!(
            "CCSD iteration {iterations}: correlation energy {energy:.10} Eₕ, change {energy_change:.1e} Eₕ, \
             amplitudes {amplitude_change:.1e}"
        );
        if energy_change < convergence.energy && amplitude_change < convergence.amplitudes {
            return Ok(Solution {
                amplitudes: updated,
                energy,
                n_iterations: iterations,
            });
        }
        if !(energy_change.is_finite() && amplitude_change.is_finite()) {
            break;
        }
        amplitudes = match &mut diis {
            Some(diis) => diis.extrapolate(updated, change)?,
            None => updated,
        };
    }
    Err(CcsdError::NotConverged {
        iterations,
        energy_change,
        amplitude_change,
    })
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ,
        CC_PVDZ_HCNO,
        ao_basis,
        molecule,
    };
    use qc_hartree_fock::{
        RohfSettings,
        UhfSettings,
        rhf,
        rohf,
        uhf,
    };
    use qc_integral::{
        EriBlocks,
        EriTensor,
    };
    use qc_jk::{
        BlockJk,
        InCoreJk,
    };
    use qc_molecule::Molecule;
    use qc_mp2::{
        rhf_mp2,
        uhf_mp2,
    };
    use qc_operator::CorePotentials;
    use qc_orbital_integrals::OrbitalSet;
    use qc_scf::{
        Convergence,
        ScfSettings,
        ScfSystem,
    };
    use qc_shell::{
        AoBasis,
        ShellKind,
    };
    use qc_symmetry::{
        Irrep,
        Symmetry,
        SymmetryAdaptedBasis,
    };
    use qc_utils::assert_approx_eq;

    use super::*;

    const CC_PVDZ_H_HE: &str = include_str!("../../qc_basis/test_data/cc-pvdz_h_he.json");

    fn first_energy(equations: impl Equations) -> f64 {
        let amplitudes = equations.first_order_amplitudes().unwrap();
        equations.energy(&amplitudes).unwrap()
    }

    #[test]
    fn test_first_amplitudes_give_mp2_energy() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let convergence = Convergence {
            energy: 1e-9,
            commutator: 1e-7,
            max_iterations: 100,
        };
        for multiplicity in [1, 2] {
            // OH⁻ and OH.
            let hydroxyl = [("O", [0.0; 3]), ("H", [0.0, 0.0, 1.8324])];
            let molecule = molecule(&hydroxyl, multiplicity as i32 - 2, multiplicity);
            let basis = ao_basis(&molecule, CC_PVDZ, ShellKind::Spherical);
            let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
            let mut jk = InCoreJk::new(EriTensor::compute(&basis, 0.0, &budget).unwrap());
            let none = FrozenCore::none();
            let (computed, expected) = if multiplicity == 1 {
                let reference = rhf(&system, &mut jk, &ScfSettings::new(convergence)).unwrap();
                let orbitals = CorrelatedOrbitals::new(&reference.orbitals, &reference.occupied, &none).unwrap();
                let equations = ClosedShellEquations::new(&orbitals, jk.eri().into(), &budget, &threads).unwrap();
                (
                    first_energy(equations),
                    rhf_mp2(&reference, &none, jk.eri(), &budget, &threads).unwrap(),
                )
            } else {
                let reference = uhf(&system, &mut jk, &UhfSettings::new(convergence)).unwrap();
                let [alpha, beta] = [&reference.alpha, &reference.beta]
                    .map(|set| CorrelatedOrbitals::new(&set.orbitals, &set.occupied, &none).unwrap());
                let equations = CcsdEquations::unrestricted(&alpha, &beta, jk.eri().into(), &budget, &threads).unwrap();
                (
                    first_energy(equations),
                    uhf_mp2(&reference, &none, jk.eri(), &budget, &threads).unwrap(),
                )
            };
            assert_approx_eq!(abs => computed, expected.total(), 1e-13, "multiplicity {multiplicity}");
        }
    }

    /// The symmetry of a linear molecule with orbitals of definite angular momentum.
    fn axial(molecule: &Molecule, basis: &AoBasis) -> Symmetry {
        match Symmetry::detect(molecule, basis) {
            Symmetry::Linear(linear) => Symmetry::Linear(linear.with_axial_orbitals()),
            other => panic!("not linear: {other:?}"),
        }
    }

    #[test]
    fn test_degenerate_orbitals_of_a_closed_shell() {
        // Three distant He atoms, not symmetric under inversion. Their empty π orbitals have the
        // same energy and irrep, so any combinations of those of −m are orbitals too.
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let helium = molecule(&[0.0, 100.0, 250.0].map(|z| ("He", [0.0, 0.0, z])), 0, 1);
        let basis = ao_basis(&helium, CC_PVDZ_H_HE, ShellKind::Spherical);
        let symmetry = axial(&helium, &basis);
        let system = ScfSystem::new(&helium, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let mut jk = BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap())
            .for_axial_densities();
        let settings = ScfSettings::new(Convergence {
            energy: 1e-11,
            commutator: 1e-10,
            max_iterations: 100,
        });
        let reference = rhf(&system, &mut jk, &settings).unwrap();
        let mut orbitals = CorrelatedOrbitals::new(&reference.orbitals, &reference.occupied, &FrozenCore::none()).unwrap();
        let settings = CcsdSettings::new(CcsdConvergence {
            amplitudes: 1e-9,
            energy: 1e-11,
            max_iterations: 60,
        });
        let eri = BlockSource::from(jk.eri());
        let energy = |orbitals: &CorrelatedOrbitals| {
            let equations = ClosedShellEquations::new(orbitals, eri, &budget, &threads).unwrap();
            solve(&equations, &settings, &Threads::serial()).unwrap().energy
        };
        let expected = energy(&orbitals);
        assert!(expected < -0.09, "{expected}");

        let empty = &mut orbitals.empty;
        let of_pi: Vec<usize> = (0..empty.len())
            .filter(|&p| empty.irreps[p] == Irrep::axial(-1, None))
            .collect();
        assert_approx_eq!(abs => empty.energies[of_pi[0]], empty.energies[of_pi[1]], 1e-9);
        rotate(empty, [of_pi[0], of_pi[1]], 0.3);
        assert!(!eri.arranged(&orbitals.empty).is_self_conjugate());
        assert_approx_eq!(abs => energy(&orbitals), expected, 1e-10);
    }

    /// Replaces two orbitals by combinations of them.
    fn rotate(set: &mut OrbitalSet, [p, q]: [usize; 2], angle: f64) {
        for mu in 0..set.coefficients.nrows() {
            let (x, y) = (set.coefficients[(mu, p)], set.coefficients[(mu, q)]);
            set.coefficients[(mu, p)] = angle.cos() * x + angle.sin() * y;
            set.coefficients[(mu, q)] = angle.cos() * y - angle.sin() * x;
        }
    }

    #[test]
    fn test_open_orbitals_of_sets_arranged_differently() {
        // Triplet NH with orbitals of definite angular momentum, where those of m and −m are the
        // same up to signs.
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let molecule = molecule(&[("N", [0.0; 3]), ("H", [0.0, 0.0, 1.96])], 0, 3);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let symmetry = axial(&molecule, &basis);
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let mut jk = BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap())
            .for_axial_densities();
        let settings = RohfSettings::new(Convergence {
            energy: 1e-11,
            commutator: 1e-10,
            max_iterations: 100,
        });
        let result = rohf(&system, &mut jk, &settings).unwrap();
        let reference = result.with_fock_matrices(&system, &mut jk);
        let orbitals = RestrictedOpenOrbitals::new(reference.result, &FrozenCore::none()).unwrap();
        let settings = CcsdSettings::new(CcsdConvergence {
            amplitudes: 1e-9,
            energy: 1e-11,
            max_iterations: 60,
        });
        // The energy with the signs of all orbitals of −m changed by `sign`, and the first two
        // empty orbitals of π+ beside the open one rotated by `angle`. Neither changes the state,
        // but the rotated empty orbitals are no longer the same for m and −m, unlike the occupied
        // ones.
        let energy = |sign: f64, angle: f64| {
            let mut spins = orbitals.of_spins();
            let n = basis.n_functions();
            for set in spins.iter_mut().flat_map(|spin| [&mut spin.occupied, &mut spin.empty]) {
                for (p, irrep) in set.irreps.iter().enumerate() {
                    if *irrep > irrep.inverse() {
                        let column = &mut set.coefficients.as_mut_slice()[p * n..][..n];
                        column.iter_mut().for_each(|x| *x *= sign);
                    }
                }
            }
            let empty = &mut spins[1].empty;
            let mut of_pi = (0..empty.len()).filter(|&p| empty.irreps[p] == Irrep::axial(1, None)).skip(1);
            let [p, q] = [(); 2].map(|()| of_pi.next().unwrap());
            rotate(empty, [p, q], angle);
            let [alpha, beta] = &spins;
            let eri = BlockSource::from(jk.eri());
            assert!(eri.arranged(&alpha.occupied).is_self_conjugate());
            assert_eq!(eri.arranged(&beta.empty).is_self_conjugate(), angle == 0.0);
            let focks = [&reference.fock_alpha, &reference.fock_beta];
            let equations = RestrictedOpenShellEquations::new(alpha, beta, focks, eri, &budget, &threads).unwrap();
            solve(&equations, &settings, &Threads::serial()).unwrap().energy
        };
        let expected = energy(1.0, 0.0);
        assert!(expected < -0.1, "{expected}");
        for sign in [1.0, -1.0] {
            assert_approx_eq!(abs => energy(sign, 0.3), expected, 1e-9, "sign {sign}");
        }
    }
}
