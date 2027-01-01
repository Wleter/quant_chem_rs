//! Running a calculation from its resolved input.

mod stability;

use std::collections::BTreeMap;
use std::error::Error;
use std::time::Instant;

use log::{
    debug,
    info,
};
use qc_coupled_cluster::CcsdError;
use qc_hartree_fock::{
    Followed,
    HartreeFockError,
    RhfResult,
    RohfResult,
    RohfSettings,
    SpinOrbitals,
    Stability,
    UhfResult,
    UhfSettings,
    rhf,
    rhf_stability,
    rohf,
    rohf_follow,
    rohf_stability,
    uhf,
    uhf_follow,
    uhf_stability,
};
use qc_iteration::DavidsonError;
use qc_jk::{
    Jk,
    JkBuilder,
    JkRequest,
};
use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_molecule::Molecule;
use qc_operator::{
    CorePotentials,
    OperatorMatrix,
    Potential,
    kinetic,
};
use qc_properties::{
    dipole_moment,
    lowdin_charges,
    mulliken_charges,
};
use qc_scf::input::{
    SpinOccupationInput,
    StabilityInput,
};
use qc_scf::{
    Density,
    Occupation,
    Orbitals,
    ScfError,
    ScfIteration,
    ScfSettings,
    ScfSystem,
    Spin,
    SpinOccupation,
};
use qc_symmetry::SymmetryAdaptedBasis;

use self::stability::{
    OrbitalKind,
    StabilityReport,
};
use crate::correlation::Reference;
use crate::interaction::run_fragments;
use crate::output::error_text;
use crate::{
    AtomicCharges,
    CalculationOutput,
    ConvergenceSummary,
    Energies,
    EnergyComponents,
    InteractionSummary,
    IterationSummary,
    Method,
    OccupationPerSymmetry,
    OrbitalSummary,
    ProgramInfo,
    ResolvedInput,
    RunInfo,
    SpinSquared,
    Status,
    Timings,
};

/// The converged state of a calculation, from which one at another geometry can start.
#[derive(Clone, Debug)]
pub(crate) struct Solution {
    pub(crate) density: Density,
    /// The occupied orbitals per symmetry species, in the form of `scf.occupation` in the input.
    pub(crate) occupation: OccupationPerSymmetry,
    /// The solutions of the fragments for the interaction energy, in their order; empty if there
    /// are none.
    pub(crate) fragments: Vec<Solution>,
}

/// What the output takes from the result of any Hartree–Fock method.
struct HartreeFockSolution {
    energy: Energies,
    density: Density,
    history: Vec<ScfIteration>,
    /// `⟨S²⟩`, of unrestricted methods; restricted ones have a definite spin.
    s_squared: Option<f64>,
    orbitals: Vec<OrbitalSummary>,
    occupation: OccupationPerSymmetry,
    /// The stability analysis, if there was one.
    stability: Option<StabilityReport>,
    /// The solution as methods for the correlation energy need it.
    reference: Reference,
}

impl From<RhfResult> for HartreeFockSolution {
    fn from(result: RhfResult) -> Self {
        Self {
            energy: hartree_fock_energy(result.energy, result.electronic_energy),
            s_squared: None,
            orbitals: shared_orbitals(&result.orbitals, &result.occupied, &[]),
            occupation: OccupationPerSymmetry::ClosedShell(counts_per_symmetry(result.occupation())),
            stability: None,
            density: result.density.clone(),
            history: result.history.clone(),
            reference: Reference::Rhf(result),
        }
    }
}

impl From<UhfResult> for HartreeFockSolution {
    fn from(result: UhfResult) -> Self {
        let summaries = |set: &SpinOrbitals, spin| orbital_summaries(&set.orbitals, Some(spin), &[(&set.occupied, 1)]);
        let mut orbitals = summaries(&result.alpha, Spin::Alpha);
        orbitals.extend(summaries(&result.beta, Spin::Beta));
        // Stable, so that of equal energies the spin-up orbital comes first.
        orbitals.sort_by(|a, b| a.energy.total_cmp(&b.energy));
        Self {
            energy: hartree_fock_energy(result.energy, result.electronic_energy),
            s_squared: Some(result.s_squared),
            orbitals,
            occupation: per_spin(result.occupation()),
            stability: None,
            density: result.density.clone(),
            history: result.history.clone(),
            reference: Reference::Uhf(result),
        }
    }
}

impl From<RohfResult> for HartreeFockSolution {
    fn from(result: RohfResult) -> Self {
        Self {
            energy: hartree_fock_energy(result.energy, result.electronic_energy),
            s_squared: None,
            orbitals: shared_orbitals(&result.orbitals, &result.closed, &result.open),
            occupation: per_spin(result.occupation()),
            stability: None,
            density: result.density.clone(),
            history: result.history.clone(),
            reference: Reference::Rohf(result),
        }
    }
}

impl ResolvedInput {
    /// Runs the calculation and returns its output.
    ///
    /// Failures are part of the output, as its [`status`](CalculationOutput::status) and
    /// [`error`](CalculationOutput::error), together with everything found before them.
    /// `program` and `run` are recorded in the output as they are. The start of each part is logged
    /// at info level.
    pub fn run(&self, program: ProgramInfo, run: RunInfo) -> CalculationOutput {
        self.run_to_solution(program, run, &mut |_| ())
    }

    /// Runs the calculation and returns its output. Calls `on_solution` with the solution of
    /// Hartree–Fock if it converged, before the correlation energy is computed.
    ///
    /// The fragments for the interaction energy come first: the memory of each is free again for
    /// the next, and nothing is computed for a molecule that lacks one of them.
    pub(crate) fn run_to_solution(
        &self,
        program: ProgramInfo,
        run: RunInfo,
        on_solution: &mut dyn FnMut(Solution),
    ) -> CalculationOutput {
        let start = Instant::now();
        let mut output = CalculationOutput::empty(Status::Converged, program, run, Some(self.input().clone()));
        let mut timings = Timings::default();
        let mut fragments = Vec::new();
        if !self.fragments().is_empty() {
            let (summary, solutions) = timed("fragments", &mut timings.fragments, || {
                run_fragments(self.fragments(), &output.program, &output.run)
            });
            output.interaction = Some(summary);
            fragments = solutions;
        }
        let failed_fragment = output.interaction.as_ref().and_then(InteractionSummary::failure);
        if output.interaction.is_some() && failed_fragment.is_none() {
            info!("whole molecule");
        }
        let mut on_solution = |solution| {
            on_solution(Solution {
                fragments: std::mem::take(&mut fragments),
                ..solution
            });
        };
        let result = match failed_fragment {
            Some(failure) => Err(failure),
            None => self.run_method(&mut output, &mut timings, &mut on_solution).map_err(|error| {
                let is_not_converged = matches!(
                    error.downcast_ref(),
                    Some(HartreeFockError::Scf(ScfError::NotConverged { .. }))
                ) || matches!(error.downcast_ref(), Some(CcsdError::NotConverged { .. }));
                let status = if is_not_converged {
                    Status::NotConverged
                } else {
                    Status::Failed
                };
                (status, error_text(&*error))
            }),
        };
        match result {
            Ok(()) => {
                if let (Some(interaction), Some(energy)) = (&mut output.interaction, &output.energy) {
                    interaction.add_energy(energy, output.correlation.as_ref());
                }
            }
            Err((status, error)) => {
                output.status = status;
                output.error = Some(error);
            }
        }
        output.peak_memory_bytes = Some(self.memory().peak());
        timings.total = start.elapsed().as_secs_f64();
        output.timings = self.input().output.timings.then_some(timings);
        output
    }

    /// Adds the results of the method to `output` and the times of its parts to `timings`. After an
    /// error they hold what was found before it. Calls `on_solution` as
    /// [`run_to_solution`](Self::run_to_solution), but without fragments.
    fn run_method(
        &self,
        output: &mut CalculationOutput,
        timings: &mut Timings,
        on_solution: &mut dyn FnMut(Solution),
    ) -> Result<(), Box<dyn Error>> {
        self.log_core_potentials();
        if self.input().output.system {
            output.system = Some(self.summary()?);
        }
        match self.method() {
            Method::Rhf {
                settings,
                overlap_threshold,
                stability,
            } => self.run_hartree_fock(*overlap_threshold, output, timings, on_solution, |system, jk, timings| {
                solve_rhf(system, jk, settings, *stability, timings)
            }),
            Method::Uhf {
                settings,
                overlap_threshold,
                stability,
            } => self.run_hartree_fock(*overlap_threshold, output, timings, on_solution, |system, jk, timings| {
                solve_uhf(system, jk, settings, *stability, timings)
            }),
            Method::Rohf {
                settings,
                overlap_threshold,
                stability,
            } => self.run_hartree_fock(*overlap_threshold, output, timings, on_solution, |system, jk, timings| {
                solve_rohf(system, jk, settings, *stability, timings)
            }),
        }
    }

    /// Logs the number of electrons that effective core potentials replace on the atoms of each
    /// element.
    fn log_core_potentials(&self) {
        let atoms = self.molecule().atoms().iter();
        let replaced: BTreeMap<_, _> = atoms
            .filter(|atom| !atom.ghost && atom.core_electrons > 0)
            .map(|atom| (atom.element, atom.core_electrons))
            .collect();
        for (element, core_electrons) in replaced {
            info!("{element}: {core_electrons} core electrons replaced by the effective core potential of the basis set");
        }
    }

    /// Computes the integrals, runs the iterations of the method and its stability analysis with
    /// `solve`, which adds their times, and adds the results.
    fn run_hartree_fock(
        &self,
        overlap_threshold: f64,
        output: &mut CalculationOutput,
        timings: &mut Timings,
        on_solution: &mut dyn FnMut(Solution),
        solve: impl FnOnce(&ScfSystem<'_>, &mut dyn JkBuilder, &mut Timings) -> Result<HartreeFockSolution, HartreeFockError>,
    ) -> Result<(), Box<dyn Error>> {
        let switches = &self.input().output;

        let system = timed("one-electron integrals", &mut timings.one_electron, || {
            ScfSystem::new(
                self.molecule(),
                self.ao_basis(),
                self.core_potentials(),
                self.symmetry(),
                overlap_threshold,
            )
        })?;
        let n_dropped = system.orthogonalization().n_dropped();
        if n_dropped > 0 {
            output.warnings.push(format!(
                "{n_dropped} combinations of basis functions were left out as linearly dependent; where this number \
                 changes between geometries, the energy jumps"
            ));
        }

        // Before the expensive parts, because it can fail.
        let core = match self.correlation() {
            Some(correlation) => Some(timed("frozen core", &mut timings.frozen_core, || {
                correlation.frozen_core(&system, self.memory())
            })?),
            None => None,
        };

        let adapted = SymmetryAdaptedBasis::new(self.symmetry(), self.ao_basis());
        let (mut eri, integrals, warning) = timed("electron-repulsion integrals", &mut timings.electron_repulsion, || {
            self.integrals().compute(&adapted, self.memory(), self.stage_threads())
        })?;
        output.warnings.extend(warning);
        output.integrals = Some(integrals);

        let result = solve(&system, eri.jk(), timings);
        let history = match &result {
            Ok(result) => result.history.as_slice(),
            Err(HartreeFockError::Scf(
                ScfError::NotConverged { history, .. } | ScfError::HalfFilledPair { history, .. },
            )) => history,
            Err(_) => &[],
        };
        output.convergence = convergence_summary(history);
        if switches.history {
            output.history = Some(history.iter().map(IterationSummary::from).collect());
        }
        let result = result?;
        // Computed before any result is written, because an output with an error has no energy.
        let charges = switches
            .charges
            .then(|| atomic_charges(&system, self.molecule(), &result.density))
            .transpose()?;
        on_solution(Solution {
            occupation: result.occupation.clone(),
            density: result.density.clone(),
            fragments: Vec::new(),
        });
        let mut energy = result.energy;
        if let (Some(correlation), Some(core)) = (self.correlation(), &core) {
            let (correlation_energy, summary, triples_time) =
                timed(correlation.description(), &mut timings.correlation, || {
                    correlation.energy(
                        &result.reference,
                        core,
                        &system,
                        &mut eri,
                        self.memory(),
                        self.stage_threads(),
                    )
                })?;
            if let (Some(whole), Some(triples)) = (&mut timings.correlation, triples_time) {
                *whole -= triples.as_secs_f64();
                timings.triples = Some(triples.as_secs_f64());
            }
            energy = with_correlation(&energy, correlation_energy);
            output.correlation = Some(summary);
        }

        output.energy = Some(energy);
        output.spin_squared = result.s_squared.map(|expectation| {
            let s = 0.5 * f64::from(self.molecule().multiplicity() - 1);
            SpinSquared {
                expectation,
                exact: s * (s + 1.0),
            }
        });
        if let Some(StabilityReport { summary, warnings }) = result.stability {
            output.stability = summary;
            output.warnings.extend(warnings);
        }
        if switches.energy_components {
            output.energy_components = Some(energy_components(
                self.molecule(),
                self.core_potentials(),
                eri.jk(),
                &result.density,
            ));
        }
        if switches.orbitals {
            output.orbitals = Some(result.orbitals);
        }
        if switches.occupation_per_symmetry {
            output.occupation_per_symmetry = Some(result.occupation);
        }
        if switches.dipole {
            output.dipole = Some(dipole_moment(self.molecule(), self.ao_basis(), &result.density, [0.0; 3]));
        }
        output.charges = charges;
        Ok(())
    }
}

/// Returns the solution of restricted Hartree–Fock with the analysis that `stability` asks for.
fn solve_rhf(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    settings: &ScfSettings,
    stability: StabilityInput,
    timings: &mut Timings,
) -> Result<HartreeFockSolution, HartreeFockError> {
    let result = timed("SCF iterations", &mut timings.scf, || rhf(system, jk, settings))?;
    let report = match stability {
        StabilityInput::None => None,
        StabilityInput::Check => {
            let found = timed("stability analysis", &mut timings.stability, || {
                rhf_stability(system, jk, &result)
            });
            let occupation = SpinOccupation {
                alpha: result.occupation(),
                beta: result.occupation(),
            };
            let kind = OrbitalKind::new(system.symmetry().has_axial_orbitals(), &occupation);
            Some(StabilityReport::of_rhf(&found, &kind))
        }
        StabilityInput::Follow => unreachable!("an input that follows from restricted Hartree–Fock isn't resolved"),
    };
    Ok(HartreeFockSolution {
        stability: report,
        ..result.into()
    })
}

/// Returns the solution of unrestricted Hartree–Fock with the analysis that `stability` asks for,
/// after following instabilities if it does.
fn solve_uhf(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    settings: &UhfSettings,
    stability: StabilityInput,
    timings: &mut Timings,
) -> Result<HartreeFockSolution, HartreeFockError> {
    let result = timed("SCF iterations", &mut timings.scf, || uhf(system, jk, settings))?;
    let check = |jk: &mut dyn JkBuilder, result: &UhfResult| uhf_stability(system, jk, result);
    let follow = |jk: &mut dyn JkBuilder, result| uhf_follow(system, jk, result, settings);
    let kind = |result: &UhfResult| OrbitalKind::new(system.symmetry().has_axial_orbitals(), &result.occupation());
    Ok(with_stability(result, jk, stability, timings, kind, check, follow))
}

/// As [`solve_uhf`], for restricted open-shell Hartree–Fock.
fn solve_rohf(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    settings: &RohfSettings,
    stability: StabilityInput,
    timings: &mut Timings,
) -> Result<HartreeFockSolution, HartreeFockError> {
    let result = timed("SCF iterations", &mut timings.scf, || rohf(system, jk, settings))?;
    let check = |jk: &mut dyn JkBuilder, result: &RohfResult| rohf_stability(system, jk, result);
    let follow = |jk: &mut dyn JkBuilder, result| rohf_follow(system, jk, result, settings);
    let kind = |result: &RohfResult| OrbitalKind::new(system.symmetry().has_axial_orbitals(), &result.occupation());
    Ok(with_stability(result, jk, stability, timings, kind, check, follow))
}

/// Returns `result` with the analysis that `stability` asks for: that of `check`, or that of
/// `follow` with the solution it ends at. `kind` returns the kind of the orbitals of a solution.
fn with_stability<R: Into<HartreeFockSolution>>(
    result: R,
    jk: &mut dyn JkBuilder,
    stability: StabilityInput,
    timings: &mut Timings,
    kind: impl FnOnce(&R) -> OrbitalKind,
    check: impl FnOnce(&mut dyn JkBuilder, &R) -> Result<Stability, DavidsonError>,
    follow: impl FnOnce(&mut dyn JkBuilder, R) -> Followed<R>,
) -> HartreeFockSolution {
    let time = &mut timings.stability;
    let (result, report) = match stability {
        StabilityInput::None => (result, None),
        StabilityInput::Check => {
            let found = timed("stability analysis", time, || check(jk, &result));
            let report = StabilityReport::of_checked(&found, &kind(&result));
            (result, Some(report))
        }
        StabilityInput::Follow => {
            let followed = timed("stability analysis", time, || follow(jk, result));
            let report = StabilityReport::of_followed(&followed, &kind(&followed.solution));
            (followed.solution, Some(report))
        }
    };
    HartreeFockSolution {
        stability: report,
        ..result.into()
    }
}

/// Returns the result of `part`, and writes the time it took in seconds to `time`. Logs `name` when
/// the part starts and its time when it ends.
fn timed<T>(name: &str, time: &mut Option<f64>, part: impl FnOnce() -> T) -> T {
    info!("{name}");
    let start = Instant::now();
    let result = part();
    let elapsed = start.elapsed().as_secs_f64();
    debug!("{name}: {elapsed:.3} s");
    *time = Some(elapsed);
    result
}

/// Returns the state of the last iteration, or `None` if there were no iterations.
fn convergence_summary(history: &[ScfIteration]) -> Option<ConvergenceSummary> {
    history.last().map(|last| ConvergenceSummary {
        n_iterations: history.len(),
        energy_change: last.energy_change,
        commutator: last.commutator,
    })
}

/// Returns the energies of a Hartree–Fock solution without a correlation energy.
fn hartree_fock_energy(total: f64, electronic: f64) -> Energies {
    Energies {
        total,
        electronic,
        hartree_fock: None,
        correlation: None,
    }
}

/// Returns the energies of a calculation with the energies `hartree_fock` of its Hartree–Fock
/// solution and the energy `correlation` in addition.
fn with_correlation(hartree_fock: &Energies, correlation: f64) -> Energies {
    Energies {
        total: hartree_fock.total + correlation,
        electronic: hartree_fock.electronic + correlation,
        hartree_fock: Some(hartree_fock.total),
        correlation: Some(correlation),
    }
}

/// Returns the parts of the Hartree–Fock energy of `density`.
fn energy_components(
    molecule: &Molecule,
    core_potentials: &CorePotentials,
    jk: &mut dyn JkBuilder,
    density: &Density,
) -> EnergyComponents {
    let total = density.total();
    let spins = [density.alpha(), density.beta()];
    let (mut coulomb, mut exchange) = (0.0, 0.0);
    for (spin, built) in spins.iter().zip(jk.build(&spins.map(Matrix::as_ref), JkRequest::JK)) {
        let Jk { j: Some(j), k: Some(k) } = built else {
            panic!("a J/K builder returns both requested matrices for each density");
        };
        // ½ tr(P J[P]) = ½ Σ_σ tr(P J[P^σ]).
        coulomb += 0.5 * total.elementwise_dot(&j);
        // −½ Σ_σ tr(P^σ K[P^σ]).
        exchange -= 0.5 * spin.elementwise_dot(&k);
    }
    let basis = jk.basis();
    let expectation = |operator: &Matrix| total.elementwise_dot(operator);
    EnergyComponents {
        kinetic: expectation(&basis.matrix(&kinetic())),
        nuclear_attraction: expectation(&basis.matrix(&Potential::nuclei(molecule))),
        core_potential: (!core_potentials.is_empty()).then(|| expectation(&basis.matrix(core_potentials))),
        coulomb,
        exchange,
        nuclear_repulsion: molecule.nuclear_repulsion(),
    }
}

/// Returns the charges of the atoms of `molecule`, whose electrons have the density matrix
/// `density`.
fn atomic_charges(system: &ScfSystem, molecule: &Molecule, density: &Density) -> Result<AtomicCharges, EigenError> {
    let (basis, overlap) = (system.basis(), system.overlap());
    Ok(AtomicCharges {
        mulliken: mulliken_charges(molecule, basis, overlap, density),
        lowdin: lowdin_charges(molecule, basis, overlap, density)?,
    })
}

/// Returns all `orbitals`, which both spins share, with two electrons in those with the indices
/// `closed` and one in those with the indices `open`.
fn shared_orbitals(orbitals: &Orbitals, closed: &[usize], open: &[usize]) -> Vec<OrbitalSummary> {
    orbital_summaries(orbitals, None, &[(closed, 2), (open, 1)])
}

/// Returns all `orbitals` with their labels, energies and electrons. They are for the electrons of
/// one `spin`, or for both without it. `occupied` has the indices of occupied orbitals and the
/// number of electrons in each of them.
fn orbital_summaries(orbitals: &Orbitals, spin: Option<Spin>, occupied: &[(&[usize], u8)]) -> Vec<OrbitalSummary> {
    let mut summaries: Vec<OrbitalSummary> = orbitals
        .labels()
        .iter()
        .zip(orbitals.energies())
        .map(|(label, &energy)| OrbitalSummary {
            label: label.to_string(),
            spin,
            energy,
            occupation: 0,
        })
        .collect();
    for &(indices, n_electrons) in occupied {
        for &i in indices {
            summaries[i].occupation = n_electrons;
        }
    }
    summaries
}

/// Returns the numbers of orbitals per symmetry species that the electrons of each spin occupy in
/// `occupation`, that of given orbitals.
fn per_spin(occupation: SpinOccupation) -> OccupationPerSymmetry {
    OccupationPerSymmetry::PerSpin(SpinOccupationInput {
        alpha: counts_per_symmetry(occupation.alpha),
        beta: counts_per_symmetry(occupation.beta),
    })
}

/// Returns the numbers of orbitals per symmetry species in `occupation`, that of given orbitals.
fn counts_per_symmetry(occupation: Occupation) -> BTreeMap<String, usize> {
    match occupation {
        Occupation::PerSymmetry(counts) => counts
            .into_iter()
            .map(|(species, count)| (species.to_string(), count))
            .collect(),
        Occupation::Aufbau => unreachable!("the occupation of given orbitals is counted per symmetry"),
    }
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
pub(crate) mod tests {
    use std::path::Path;

    use qc_hartree_fock::{
        RotationKind,
        RotationSpin,
    };
    use qc_utils::assert_approx_eq;
    use qc_utils::input::deserialize_validated;
    use serde_json::Value;

    use super::reference_values::{
        H2O_CC_PVDZ,
        N2_CC_PVDZ,
        O2_CC_PVDZ,
        O2_ROHF_CC_PVDZ,
        OH_CC_PVDZ,
        OH_ROHF_CC_PVDZ,
        RB_DEF2_SVP,
        RB_ROHF_DEF2_SVP,
        RBHE_CATION_DEF2_SVP,
    };
    use super::*;
    use crate::input::tests::{
        crates_dir,
        parse,
        resolve_single_point,
    };
    use crate::{
        CalculationInput,
        CorrelationSummary,
        IntegralStorage,
        Units,
    };

    /// The total energy of a system and its parts, in Eₕ.
    pub(super) struct EnergyReference {
        pub(super) total: f64,
        pub(super) components: EnergyComponents,
        /// `⟨S²⟩`, zero for a closed shell.
        pub(super) s_squared: f64,
    }

    /// Water at the geometry of `H2O_CC_PVDZ`.
    const H2O: &str = "{ element: 'O', position: [0, -0.143225816552, 0] },
        { element: 'H', position: [1.638036840407, 1.136548822547, 0] },
        { element: 'H', position: [-1.638036840407, 1.136548822547, 0] }";
    /// N2 at the geometry of `N2_CC_PVDZ`.
    const N2: &str = "{ element: 'N', position: [0, 0, -1.037] }, { element: 'N', position: [0, 0, 1.037] }";
    /// Triplet O2 at the geometry of `O2_CC_PVDZ`.
    const O2: &str = "{ element: 'O', position: [0, 0, -1.141] }, { element: 'O', position: [0, 0, 1.141] }";
    /// OH at the geometry of `OH_CC_PVDZ`.
    const OH: &str = "{ element: 'O', position: [0, 0, 0] }, { element: 'H', position: [0, 0, 1.8324] }";
    /// H2 at 1.4 bohr.
    const H2: &str = "{ element: 'H', position: [0, 0, 0] }, { element: 'H', position: [0, 0, 1.4] }";

    /// An RHF input for `atoms` in bohr with a basis file of `qc_basis`, and `extra` entries added
    /// at the top level.
    fn input(atoms: &str, basis: &str, extra: &str) -> String {
        format!(
            "{{ molecule: {{ charge: 0, multiplicity: 1, unit: 'bohr', atoms: [{atoms}] }},
                basis: {{ file: 'qc_basis/test_data/{basis}.json' }}, method: 'rhf', {extra} }}"
        )
    }

    /// As [`input`] with a basis file for H, C, N and O, for UHF with the given multiplicity.
    fn uhf_input(atoms: &str, multiplicity: u32, extra: &str) -> String {
        input(atoms, "cc-pvdz_h_c_n_o", extra)
            .replace("'rhf'", "'uhf'")
            .replace("multiplicity: 1", &format!("multiplicity: {multiplicity}"))
    }

    /// As [`uhf_input`] for ROHF.
    fn rohf_input(atoms: &str, multiplicity: u32, extra: &str) -> String {
        uhf_input(atoms, multiplicity, extra).replace("'uhf'", "'rohf'")
    }

    fn counts<const N: usize>(counts: [(&str, usize); N]) -> BTreeMap<String, usize> {
        counts.map(|(species, count)| (species.to_owned(), count)).into()
    }

    pub(crate) fn program() -> ProgramInfo {
        ProgramInfo {
            name: "test".to_owned(),
            version: "1.2.3".to_owned(),
            git_commit: None,
        }
    }

    pub(crate) fn run_info() -> RunInfo {
        RunInfo {
            started: "2026-12-23T12:00:00+01:00".to_owned(),
        }
    }

    fn run_input(input: CalculationInput) -> CalculationOutput {
        let output = resolve_single_point(input, &crates_dir()).unwrap().run(program(), run_info());
        check_schema(&output);
        output
    }

    fn run(json5_text: &str) -> CalculationOutput {
        run_input(parse(json5_text).unwrap())
    }

    /// Checks that `output`, written to a file, matches its schema and reads back equal.
    pub(crate) fn check_schema(output: &CalculationOutput) {
        let schema = serde_json::to_value(schemars::schema_for!(CalculationOutput)).unwrap();
        let written: Value = serde_json::from_str(&serde_json::to_string_pretty(output).unwrap()).unwrap();
        let validator = jsonschema::validator_for(&schema).unwrap();
        let errors: Vec<String> = validator
            .iter_errors(&written)
            .map(|e| format!("{}: {e}", e.instance_path()))
            .collect();
        assert!(errors.is_empty(), "{errors:#?}");
        assert_eq!(&serde_json::from_value::<CalculationOutput>(written).unwrap(), output);
    }

    /// The entries of the written output.
    fn keys(output: &CalculationOutput) -> Vec<String> {
        let Value::Object(entries) = serde_json::to_value(output).unwrap() else {
            panic!("the output is an object");
        };
        let mut keys: Vec<String> = entries.into_iter().map(|(key, _)| key).collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn test_energies_vs_pyscf() {
        for (name, atoms, basis, reference) in [
            ("H2O", H2O, "cc-pvdz_h_o", H2O_CC_PVDZ),
            ("N2", N2, "cc-pvdz_h_c_n_o", N2_CC_PVDZ),
        ] {
            let output = run(&input(atoms, basis, ""));
            assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
            assert_eq!(output.warnings, [""; 0], "{name}");
            let energy = output.energy.unwrap();
            assert_approx_eq!(abs => energy.total, reference.total, 1e-9, "{name}");
            let repulsion = reference.components.nuclear_repulsion;
            assert_approx_eq!(abs => energy.electronic, reference.total - repulsion, 1e-9, "{name}");
        }
    }

    /// The `correlation` section for MP2 with these further `entries`, and tightly converged
    /// iterations: the error of the MP2 energy is linear in the commutator.
    fn mp2(entries: &str) -> String {
        format!(
            "correlation: {{ method: 'mp2', {entries} }},
             scf: {{ convergence: {{ energy: [1e-11, 'Hartree'], commutator: [1e-10, 'Hartree'] }} }}"
        )
    }

    #[test]
    fn test_mp2_vs_pyscf() {
        // PySCF values as in `qc_mp2/tests/energies/reference_values.rs`.
        let water = |entries: &str| input(H2O, "cc-pvdz_h_o", &mp2(entries));
        let nitrogen = |entries: &str| input(N2, "cc-pvdz_h_c_n_o", &mp2(entries));
        let hydroxyl = |entries: &str| uhf_input(OH, 2, &format!("symmetry: {{ plane: 'xz' }}, {}", mp2(entries)));
        let fitted = |entries: &str| {
            let auxiliary = "auxiliary_basis: { file: 'qc_basis/test_data/def2-universal-jkfit_h_o.json' }";
            format!("integrals: {{ storage: 'density_fitting', {auxiliary} }}, {}", mp2(entries))
        };
        let cation = "{ element: 'Rb', position: [0, 0, 0] }, { element: 'He', position: [0, 0, 4] }";
        let cation = |entries: &str| input(cation, "def2-svp_he_rb", &mp2(entries)).replace("charge: 0", "charge: 1");
        let (h2o, n2, oh) = (-75.98979581991837, -108.9541534668966, -75.39384686732507);
        for (name, input, hartree_fock, [same_spin, opposite_spin], n_frozen) in [
            ("H2O", water(""), h2o, [-0.05306660264457923, -0.16128099876391408], 0),
            (
                "H2O, standard core",
                water("frozen_core: 'standard'"),
                h2o,
                [-0.0523497765244422, -0.15988018334233114],
                1,
            ),
            (
                "H2O, rotated",
                water("frozen_core: { O: 1 }, core_separation: 'rotated'"),
                h2o,
                [-0.05234470301871507, -0.1598833487263348],
                1,
            ),
            (
                "N2, 1s frozen",
                nitrogen("frozen_core: { N: 1 }"),
                n2,
                [-0.08176690237560834, -0.22447400381397567],
                2,
            ),
            ("OH", hydroxyl(""), oh, [-0.03680950921470964, -0.11418838375014115], 0),
            (
                "OH, standard core",
                hydroxyl("frozen_core: 'standard'"),
                oh,
                [-0.03615886323714128, -0.11281587793290734],
                1,
            ),
            (
                "H2O, fitted",
                self::input(H2O, "cc-pvdz_h_o", &fitted("")),
                -75.98976274456614,
                [-0.053210871584005115, -0.16110702515245567],
                0,
            ),
            // With a potential for 28 electrons of Rb; 4s4p are frozen.
            (
                "RbHe+, rotated",
                cation("frozen_core: { Rb: 4 }, core_separation: 'rotated'"),
                -26.499520454394812,
                [0.0, -0.02490588780877863],
                4,
            ),
        ] {
            compare_mp2(name, &input, hartree_fock, [same_spin, opposite_spin], None, n_frozen);
        }
    }

    #[test]
    fn test_rohf_mp2_vs_pyscf() {
        // PySCF values as in `qc_mp2/tests/energies/reference_values.rs`.
        let oxygen = |entries: &str| rohf_input(O2, 3, &mp2(entries));
        let hydroxyl = |extra: &str| rohf_input(OH, 2, &format!("symmetry: {{ plane: 'xz' }}, {extra}"));
        let auxiliary = "auxiliary_basis: { file: 'qc_basis/test_data/def2-universal-jkfit_h_o.json' }";
        let fitted = format!("integrals: {{ storage: 'density_fitting', {auxiliary} }}, {}", mp2(""));
        let (o2, oh) = (-149.60806838928977, -75.39001127551896);
        for (name, input, hartree_fock, pairs, singles, n_frozen) in [
            (
                "O2",
                oxygen(""),
                o2,
                [-0.1157162256984211, -0.2551388767274075],
                -0.012108386038996097,
                0,
            ),
            (
                "O2, standard core",
                oxygen("frozen_core: 'standard'"),
                o2,
                [-0.11441565846674354, -0.2524097626701884],
                -0.01206577720548801,
                2,
            ),
            (
                "OH, rotated",
                hydroxyl(&mp2("frozen_core: { O: 1 }, core_separation: 'rotated'")),
                oh,
                [-0.03630393708270426, -0.1138913021301477],
                -0.0026980611339107374,
                1,
            ),
            (
                "OH, fitted",
                hydroxyl(&fitted),
                -75.38998810575261,
                [-0.037080090774686346, -0.11516600619509357],
                -0.0027246290765280175,
                0,
            ),
            // Without unpaired electrons it is the MP2 of the RHF solution.
            (
                "H2O",
                input(H2O, "cc-pvdz_h_o", &mp2("")).replace("'rhf'", "'rohf'"),
                -75.98979581991837,
                [-0.05306660264457923, -0.16128099876391408],
                0.0,
                0,
            ),
        ] {
            compare_mp2(name, &input, hartree_fock, pairs, Some(singles), n_frozen);
        }
    }

    /// Runs `input` and compares the energies with those of the same solution from PySCF.
    fn compare_mp2(
        name: &str,
        input: &str,
        hartree_fock: f64,
        [same_spin, opposite_spin]: [f64; 2],
        singles: Option<f64>,
        n_frozen: usize,
    ) {
        let output = run(input);
        assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
        let summary = output.correlation.unwrap();
        assert_eq!(summary.n_frozen_orbitals, n_frozen, "{name}");
        let pairs = [summary.same_spin.unwrap(), summary.opposite_spin.unwrap()];
        assert_approx_eq!(abs => pairs[0], same_spin, 1e-9, "{name}, same spin");
        assert_approx_eq!(abs => pairs[1], opposite_spin, 1e-9, "{name}, opposite spin");
        assert_eq!((summary.t1_diagnostic, summary.n_iterations), (None, None), "{name}");
        assert_eq!(summary.singles.is_some(), singles.is_some(), "{name}");
        if let (Some(value), Some(expected)) = (summary.singles, singles) {
            assert_approx_eq!(abs => value, expected, 1e-9, "{name}, singles");
        }
        // Absent rather than `null` where there are none, and still readable.
        let json = serde_json::to_value(&summary).unwrap();
        assert_eq!(json.get("singles").is_some(), singles.is_some(), "{name}");
        assert_eq!(serde_json::from_value::<CorrelationSummary>(json).unwrap(), summary, "{name}");

        let energy = output.energy.unwrap();
        let correlation = energy.correlation.unwrap();
        assert_approx_eq!(abs => energy.hartree_fock.unwrap(), hartree_fock, 1e-9, "{name}");
        let sum = pairs[0] + pairs[1] + summary.singles.unwrap_or(0.0);
        assert_eq!(correlation, sum, "{name}");
        assert_eq!(energy.total, energy.hartree_fock.unwrap() + correlation, "{name}");
        let timings = output.timings.unwrap();
        assert!(timings.frozen_core.is_some() && timings.correlation.is_some(), "{name}");
    }

    /// As [`mp2`], for CCSD with tight thresholds.
    fn ccsd(entries: &str) -> String {
        let convergence = "convergence: { amplitudes: 1e-9, energy: [1e-11, 'Hartree'] }";
        mp2(&format!("{convergence}, {entries}")).replace("'mp2'", "'ccsd'")
    }

    #[test]
    fn test_ccsd_vs_pyscf() {
        // PySCF values as in `qc_coupled_cluster/tests/energies/reference_values.rs`, those of
        // RCCSD as in `restricted_reference_values.rs` there.
        let water = |entries: &str| input(H2O, "cc-pvdz_h_o", &ccsd(entries));
        let plane = "symmetry: { plane: 'xz' }";
        let uhf_hydroxyl = |entries: &str| uhf_input(OH, 2, &format!("{plane}, {}", ccsd(entries)));
        let rohf_hydroxyl = |extra: &str| rohf_input(OH, 2, &format!("{plane}, {extra}"));
        let auxiliary = "auxiliary_basis: { file: 'qc_basis/test_data/def2-universal-jkfit_h_o.json' }";
        let fitted = format!("integrals: {{ storage: 'density_fitting', {auxiliary} }}, {}", ccsd(""));
        let rotated = "frozen_core: { O: 1 }, core_separation: 'rotated'";
        for (name, input, correlation, t1_diagnostic, n_frozen) in [
            ("H2O", water(""), -0.22391001238679, Some(0.007872082999), 0),
            (
                "H2O, standard core",
                water("frozen_core: 'standard'"),
                -0.222029807767,
                None,
                1,
            ),
            ("H2O, rotated", water(rotated), -0.222035007694, None, 1),
            ("OH, UHF", uhf_hydroxyl(""), -0.16551240739579, Some(0.005073530793), 0),
            (
                "OH, ROHF",
                rohf_hydroxyl(&ccsd("")),
                -0.16931757202168,
                Some(0.004410470573),
                0,
            ),
            ("OH, ROHF, rotated", rohf_hydroxyl(&ccsd(rotated)), -0.167472328385, None, 1),
            ("OH, ROHF, fitted", rohf_hydroxyl(&fitted), -0.169359803949, None, 0),
            (
                "OH, ROHF, RCCSD",
                rohf_hydroxyl(&ccsd("variant: 'rohf_rccsd'")),
                -0.169259340825,
                Some(0.004391738916),
                0,
            ),
            (
                "OH, ROHF, RCCSD, rotated",
                rohf_hydroxyl(&ccsd(&format!("variant: 'rohf_rccsd', {rotated}"))),
                -0.167415080968,
                None,
                1,
            ),
        ] {
            let output = run(&input);
            assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
            let energy = output.energy.unwrap();
            assert_approx_eq!(abs => energy.correlation.unwrap(), correlation, 1e-9, "{name}");
            assert_eq!(
                energy.total,
                energy.hartree_fock.unwrap() + energy.correlation.unwrap(),
                "{name}"
            );
            let summary = output.correlation.unwrap();
            assert_eq!(summary.n_frozen_orbitals, n_frozen, "{name}");
            if let Some(expected) = t1_diagnostic {
                assert_approx_eq!(abs => summary.t1_diagnostic.unwrap(), expected, 1e-8, "{name}, T₁");
            }

            // The variant is named only where there are several.
            let json = serde_json::to_value(&summary).unwrap();
            let is_rohf = name.contains("ROHF");
            let variant = if name.contains("RCCSD") { "rohf_rccsd" } else { "rohf_uccsd" };
            assert_eq!(json.get("variant"), is_rohf.then(|| Value::from(variant)).as_ref(), "{name}");
            let mut expected = vec!["method", "n_frozen_orbitals", "n_iterations", "t1_diagnostic"];
            expected.extend(is_rohf.then_some("variant"));
            let mut entries: Vec<&str> = json.as_object().unwrap().keys().map(String::as_str).collect();
            entries.sort_unstable();
            assert_eq!(entries, expected, "{name}");
        }
    }

    #[test]
    fn test_threads_of_stages_change_no_result() {
        let run_with = |parallel: &str| {
            let correlation = ccsd("").replace("'ccsd'", "'ccsd(t)'");
            let output = run(&input(
                H2O,
                "cc-pvdz_h_o",
                &format!("{correlation}, parallel: {{ {parallel} }}"),
            ));
            (output.energy.unwrap(), output.correlation.unwrap().triples.unwrap())
        };
        let (expected, expected_triples) = run_with("threads: 1");
        for stage in ["electron_repulsion", "scf", "correlation", "triples"] {
            let (energy, triples) = run_with(&format!("threads: 3, stages: {{ {stage}: {{ threads: 1 }} }}"));
            assert_approx_eq!(abs => energy.total, expected.total, 1e-11);
            assert_approx_eq!(abs => triples, expected_triples, 1e-11);
        }
    }

    #[test]
    fn test_ccsd_t_vs_pyscf() {
        // PySCF values as in `qc_coupled_cluster/tests/energies/reference_values.rs`, those of
        // RCCSD as in `restricted_reference_values.rs` there.
        let water = |entries: &str| input(H2O, "cc-pvdz_h_o", &ccsd(entries));
        let plane = "symmetry: { plane: 'xz' }";
        let uhf_hydroxyl = |extra: &str| uhf_input(OH, 2, &format!("{plane}, {extra}"));
        let rohf_hydroxyl = |extra: &str| rohf_input(OH, 2, &format!("{plane}, {extra}"));
        let rotated = "frozen_core: { O: 1 }, core_separation: 'rotated'";
        let auxiliary = "auxiliary_basis: { file: 'qc_basis/test_data/def2-universal-jkfit_h_o.json' }";
        let fitted = format!("integrals: {{ storage: 'density_fitting', {auxiliary} }}, {}", ccsd(""));
        for (name, input, correlation, triples, n_frozen) in [
            ("H2O", water(""), -0.223910012387, -0.003885575803, 0),
            (
                "H2O, standard core",
                water("frozen_core: 'standard'"),
                -0.222029807767,
                -0.003861235994,
                1,
            ),
            (
                "H2O, rotated",
                water("frozen_core: { O: 1 }, core_separation: 'rotated'"),
                -0.222035007694,
                -0.003861271808,
                1,
            ),
            (
                "H2O, fitted",
                input(H2O, "cc-pvdz_h_o", &fitted),
                -0.223940867838,
                -0.003886426727,
                0,
            ),
            // Orbitals with a definite angular momentum.
            (
                "N2",
                input(N2, "cc-pvdz_h_c_n_o", &ccsd("")),
                -0.313040805327,
                -0.011930551966,
                0,
            ),
            ("OH, UHF", uhf_hydroxyl(&ccsd("")), -0.165512407396, -0.001751141809, 0),
            ("OH, ROHF", rohf_hydroxyl(&ccsd("")), -0.169317572022, -0.001779695820, 0),
            (
                "OH, ROHF, rotated",
                rohf_hydroxyl(&ccsd(rotated)),
                -0.167472328385,
                -0.001758056155,
                1,
            ),
            (
                "OH, ROHF, fitted",
                rohf_hydroxyl(&fitted),
                -0.169359803949,
                -0.001780049752,
                0,
            ),
            (
                "OH, ROHF, RCCSD",
                rohf_hydroxyl(&ccsd("variant: 'rohf_rccsd'")),
                -0.169259340825,
                -0.001788918654,
                0,
            ),
            (
                "OH, ROHF, RCCSD, rotated",
                rohf_hydroxyl(&ccsd(&format!("variant: 'rohf_rccsd', {rotated}"))),
                -0.167415080968,
                -0.001767086619,
                1,
            ),
        ] {
            let without = run(&input);
            assert_eq!(without.timings.unwrap().triples, None, "{name}");
            let without = without.energy.unwrap();
            let output = run(&input.replace("'ccsd'", "'ccsd(t)'"));
            assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
            let timings = output.timings.unwrap();
            let parts = [timings.electron_repulsion, timings.scf, timings.correlation, timings.triples].map(Option::unwrap);
            assert!(parts.iter().all(|&time| time > 0.0), "{name}: {timings:?}");
            assert!(parts.iter().sum::<f64>() <= timings.total, "{name}: {timings:?}");
            let summary = output.correlation.unwrap();
            let computed = summary.triples.unwrap();
            assert_approx_eq!(abs => computed, triples, 1e-9, "{name}, (T)");
            assert_eq!(summary.n_frozen_orbitals, n_frozen, "{name}");
            let energy = output.energy.unwrap();
            assert_approx_eq!(abs => energy.correlation.unwrap(), correlation + triples, 1e-9, "{name}");
            assert_eq!(
                energy.total,
                energy.hartree_fock.unwrap() + energy.correlation.unwrap(),
                "{name}"
            );
            // The energy of CCSD is that of the method without the correction.
            assert_approx_eq!(abs => energy.correlation.unwrap() - computed, without.correlation.unwrap(), 1e-14, "{name}");

            let json = serde_json::to_value(&summary).unwrap();
            assert_eq!(json["method"], "ccsd(t)", "{name}");
            let mut entries: Vec<&str> = json.as_object().unwrap().keys().map(String::as_str).collect();
            entries.sort_unstable();
            let mut expected = vec!["method", "n_frozen_orbitals", "n_iterations", "t1_diagnostic", "triples"];
            let variant = if name.contains("RCCSD") { "rohf_rccsd" } else { "rohf_uccsd" };
            if name.contains("ROHF") {
                expected.push("variant");
                assert_eq!(json["variant"], variant, "{name}");
            }
            assert_eq!(entries, expected, "{name}");
        }
    }

    #[test]
    fn test_ccsd_settings() {
        let water = |entries: &str| {
            run(&input(
                H2O,
                "sto-3g_h_o",
                &format!("correlation: {{ method: 'ccsd', {entries} }}"),
            ))
        };
        let n_iterations = |entries: &str| water(entries).correlation.unwrap().n_iterations.unwrap();
        let default = n_iterations("");
        assert!(n_iterations("diis_history: 0") > default);
        // Each threshold alone asks for more iterations.
        assert!(n_iterations("convergence: { amplitudes: 1e-11 }") > default);
        assert!(n_iterations("convergence: { energy: [1e-13, 'Hartree'] }") > default);
        // A tenth of a wavenumber is 5e-7 Eₕ.
        assert!(n_iterations("convergence: { amplitudes: 1e-3, energy: [0.1, 'cm_inv'] }") < default);

        let output = water("convergence: { max_iterations: 2 }");
        assert_eq!(output.status, Status::NotConverged);
        let error = output.error.as_ref().unwrap();
        assert!(error.starts_with("CCSD not converged after 2 iterations"), "{error}");
        assert_eq!((&output.energy, &output.correlation), (&None, &None));
        // That of the SCF iterations, which converged.
        assert!(output.convergence.unwrap().commutator < 1e-7);
    }

    #[test]
    fn test_only_energies_include_correlation() {
        let switches = "output: { energy_components: true }";
        let plain = run(&input(H2O, "cc-pvdz_h_o", switches));
        let correlated = run(&input(
            H2O,
            "cc-pvdz_h_o",
            &format!("{switches}, correlation: {{ method: 'mp2' }}"),
        ));
        let (energy, with_correlation) = (plain.energy.unwrap(), correlated.energy.unwrap());
        assert_eq!((energy.hartree_fock, energy.correlation), (None, None));
        assert_eq!(plain.correlation, None);
        assert_eq!(with_correlation.hartree_fock, Some(energy.total));
        let difference = with_correlation.electronic - energy.electronic;
        assert_approx_eq!(abs => difference, with_correlation.correlation.unwrap(), 1e-12);
        assert_eq!(correlated.energy_components, plain.energy_components);
        assert_eq!(correlated.dipole, plain.dipole);
        assert_eq!(correlated.charges, plain.charges);
    }

    #[test]
    fn test_mp2_of_followed_solution() {
        // H2 at 5 bohr dissociates into atoms without correlation; the restricted solution, a
        // saddle point, is far higher and has a large correlation energy.
        let atoms = "{ element: 'H', position: [0, 0, 0] }, { element: 'H', position: [0, 0, 5] }";
        let energy = |stability: &str| {
            let extra = format!(
                "symmetry: {{ plane: 'xz' }}, scf: {{ stability: '{stability}' }}, correlation: {{ method: 'mp2' }}"
            );
            run(&uhf_input(atoms, 1, &extra)).energy.unwrap()
        };
        let (saddle_point, followed) = (energy("none"), energy("follow"));
        assert!(followed.hartree_fock < saddle_point.hartree_fock);
        assert!(saddle_point.correlation.unwrap() < -0.05, "{saddle_point:?}");
        assert!((-0.01..0.0).contains(&followed.correlation.unwrap()), "{followed:?}");
    }

    #[test]
    fn test_correlation_failures() {
        // Rb 4p and He 1s mix at 4 bohr, so whole orbitals can't be frozen.
        let atoms = "{ element: 'Rb', position: [0, 0, 0] }, { element: 'He', position: [0, 0, 4] }";
        let text = input(atoms, "def2-svp_he_rb", &mp2("frozen_core: { Rb: 4 }")).replace("charge: 0", "charge: 1");
        // Three orbitals end inside a shell.
        let partly = text.replace("Rb: 4", "Rb: 3");
        for (text, message, is_solved) in [(&text, "\"rotated\"", true), (&partly, "fill whole shells", false)] {
            let output = run(text);
            assert_eq!(output.status, Status::Failed);
            assert_eq!((&output.energy, &output.correlation), (&None, &None));
            assert!(output.error.as_ref().unwrap().contains(message), "{:?}", output.error);
            // The core is computed before the iterations, and separated from their orbitals.
            assert_eq!(output.convergence.is_some(), is_solved);
        }
    }

    #[test]
    fn test_symmetry_plane_of_linear_molecule() {
        let output = run(&input(N2, "cc-pvdz_h_c_n_o", "symmetry: { plane: 'xz' }"));
        assert_approx_eq!(abs => output.energy.unwrap().total, N2_CC_PVDZ.total, 1e-9);
        assert_eq!(output.system.unwrap().point_group, "Cs");
        // The five occupied σ orbitals and the π orbital in the plane are a′, the other π is a″.
        let occupation = OccupationPerSymmetry::ClosedShell(counts([("a′", 6), ("a″", 1)]));
        assert_eq!(output.occupation_per_symmetry, Some(occupation));
    }

    #[test]
    fn test_energy_components_vs_pyscf() {
        // The errors of the components are linear in the commutator.
        let tight = "output: { energy_components: true },
            scf: { convergence: { energy: [1e-11, 'Hartree'], commutator: [1e-10, 'Hartree'] } }";
        for (name, input, reference) in [
            ("H2O", input(H2O, "cc-pvdz_h_o", tight), H2O_CC_PVDZ.components),
            ("N2", input(N2, "cc-pvdz_h_c_n_o", tight), N2_CC_PVDZ.components),
            ("O2", uhf_input(O2, 3, tight), O2_CC_PVDZ.components),
            (
                "OH",
                uhf_input(OH, 2, &format!("symmetry: {{ plane: 'xz' }}, {tight}")),
                OH_CC_PVDZ.components,
            ),
            ("O2, ROHF", rohf_input(O2, 3, tight), O2_ROHF_CC_PVDZ.components),
            (
                "OH, ROHF",
                rohf_input(OH, 2, &format!("symmetry: {{ plane: 'xz' }}, {tight}")),
                OH_ROHF_CC_PVDZ.components,
            ),
        ] {
            let output = run(&input);
            let parts = output.energy_components.unwrap();
            assert_approx_eq!(abs => parts.kinetic, reference.kinetic, 1e-8, "{name} kinetic");
            assert_approx_eq!(abs => parts.nuclear_attraction, reference.nuclear_attraction, 1e-8, "{name} attraction");
            assert_approx_eq!(abs => parts.coulomb, reference.coulomb, 1e-8, "{name} coulomb");
            assert_approx_eq!(abs => parts.exchange, reference.exchange, 1e-8, "{name} exchange");
            assert_approx_eq!(abs => parts.nuclear_repulsion, reference.nuclear_repulsion, 1e-12, "{name} repulsion");
            assert_eq!(parts.core_potential, None, "{name}");
            let sum = parts.kinetic + parts.nuclear_attraction + parts.coulomb + parts.exchange + parts.nuclear_repulsion;
            assert_approx_eq!(abs => sum, output.energy.unwrap().total, 1e-11, "{name} sum");
        }
    }

    #[test]
    fn test_core_potentials_vs_pyscf() {
        let tight = "output: { energy_components: true },
            scf: { convergence: { energy: [1e-11, 'Hartree'], commutator: [1e-10, 'Hartree'] } }";
        let rubidium = "{ element: 'Rb', position: [0, 0, 0] }";
        let cation = format!("{rubidium}, {{ element: 'He', position: [0, 0, 6] }}");
        let cation = input(&cation, "def2-svp_he_rb", tight).replace("charge: 0", "charge: 1");
        let atom = uhf_input(rubidium, 2, tight).replace("cc-pvdz_h_c_n_o", "def2-svp_he_rb");
        for (name, input, reference, n_alpha) in [
            ("RbHe+", &cation, RBHE_CATION_DEF2_SVP, 5),
            ("Rb", &atom, RB_DEF2_SVP, 5),
            ("Rb, ROHF", &atom.replace("'uhf'", "'rohf'"), RB_ROHF_DEF2_SVP, 5),
        ] {
            let output = run(input);
            assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
            assert_eq!(output.warnings, [""; 0], "{name}");
            let total = output.energy.unwrap().total;
            assert_approx_eq!(abs => total, reference.total, 1e-9, "{name}");
            let system = output.system.unwrap();
            assert_eq!(system.n_alpha, n_alpha, "{name}");
            assert_eq!(system.elements.last().unwrap().core_electrons, 28, "{name}");

            let (parts, expected) = (output.energy_components.unwrap(), reference.components);
            let core_potential = parts.core_potential.unwrap();
            for (part, value, expected) in [
                ("kinetic", parts.kinetic, expected.kinetic),
                ("attraction", parts.nuclear_attraction, expected.nuclear_attraction),
                ("core potential", core_potential, expected.core_potential.unwrap()),
                ("coulomb", parts.coulomb, expected.coulomb),
                ("exchange", parts.exchange, expected.exchange),
                ("repulsion", parts.nuclear_repulsion, expected.nuclear_repulsion),
            ] {
                assert_approx_eq!(abs => value, expected, 1e-8, "{name} {part}");
            }
            let sum = parts.kinetic
                + parts.nuclear_attraction
                + core_potential
                + parts.coulomb
                + parts.exchange
                + parts.nuclear_repulsion;
            assert_approx_eq!(abs => sum, total, 1e-11, "{name} sum");
        }
    }

    #[test]
    fn test_dipole_and_charges_vs_pyscf() {
        // OH⁻ away from the origin, on which its dipole moment depends. PySCF values as `OH_MINUS`
        // in `qc_properties/src/reference_values.rs`. The errors are linear in the commutator.
        let atoms = "{ element: 'O', position: [0.5, -0.4, 0.3] }, { element: 'H', position: [0.5, 0.7, 1.7] }";
        let tight = "scf: { convergence: { energy: [1e-11, 'Hartree'], commutator: [1e-10, 'Hartree'] } }";
        let output = run(&input(atoms, "cc-pvdz_h_o", tight).replace("charge: 0", "charge: -1"));
        let dipole = [-0.49999999999999734, 0.6163911341300654, -0.024593102016266855];
        assert_approx_eq!(abs iter => output.dipole.unwrap(), dipole, 1e-8);
        let charges = output.charges.unwrap();
        assert_approx_eq!(abs iter => charges.mulliken, [-0.991472091405809, -0.00852790859418251], 1e-8);
        assert_approx_eq!(abs iter => charges.lowdin, [-1.0646272710568123, 0.06462727105684452], 1e-8);
    }

    #[test]
    fn test_units_missing_in_file() {
        let units: Units = serde_json::from_str(r#"{ "energy": "Hartree", "length": "bohr" }"#).unwrap();
        assert_eq!(units, Units::default());
    }

    #[test]
    fn test_orbitals_and_occupation() {
        let output = run(&input(N2, "cc-pvdz_h_c_n_o", ""));
        let orbitals = output.orbitals.unwrap();
        assert_eq!(orbitals.len(), 28);
        assert_eq!(orbitals.iter().map(|orbital| u32::from(orbital.occupation)).sum::<u32>(), 14);
        let mut occupied: Vec<&str> = orbitals[..7].iter().map(|orbital| orbital.label.as_str()).collect();
        occupied.sort_unstable();
        assert_eq!(occupied, ["1πux", "1πuy", "1σg", "1σu", "2σg", "2σu", "3σg"]);
        assert!(orbitals.is_sorted_by_key(|orbital| orbital.energy));

        // The occupation in the output is a valid `scf.occupation` for the same state.
        let occupation = output.occupation_per_symmetry.unwrap();
        let expected = OccupationPerSymmetry::ClosedShell(counts([("σg", 3), ("σu", 2), ("πu", 1)]));
        assert_eq!(occupation, expected);
        let occupation = serde_json::to_string(&occupation).unwrap();
        let fixed = run(&input(N2, "cc-pvdz_h_c_n_o", &format!("scf: {{ occupation: {occupation} }}")));
        assert_approx_eq!(abs => fixed.energy.unwrap().total, output.energy.unwrap().total, 1e-11);
        assert!(orbitals.iter().all(|orbital| orbital.spin.is_none()));
        assert_eq!(output.spin_squared, None);
    }

    #[test]
    fn test_uhf_vs_pyscf() {
        for (name, input, reference, exact) in [
            ("O2", uhf_input(O2, 3, ""), O2_CC_PVDZ, 2.0),
            ("OH", uhf_input(OH, 2, "symmetry: { plane: 'xz' }"), OH_CC_PVDZ, 0.75),
        ] {
            let output = run(&input);
            assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
            let energy = output.energy.unwrap();
            assert_approx_eq!(abs => energy.total, reference.total, 1e-9, "{name}");
            let spin_squared = output.spin_squared.unwrap();
            // Linear in the error of the orbitals, which is about the default commutator.
            assert_approx_eq!(abs => spin_squared.expectation, reference.s_squared, 1e-6, "{name}");
            assert_eq!(spin_squared.exact, exact, "{name}");
        }
    }

    #[test]
    fn test_angular_momentum_vs_pyscf() {
        // Total energies and dipole moments along z of OH with an unpaired electron in π+, from
        // PySCF as `OH` in `qc_hartree_fock/tests/axial_orbitals/reference_values.rs`.
        let extra = "symmetry: 'angular_momentum', output: { energy_components: true }";
        for (name, input, energy, dipole) in [
            ("UHF", uhf_input(OH, 2, extra), -75.39163098048662, 0.710284885),
            ("ROHF", rohf_input(OH, 2, extra), -75.38950004287604, 0.71064466),
        ] {
            for (storage, tolerance) in [("exact", 1e-9), ("cholesky", 1e-5)] {
                let input = input.replace("method:", &format!("integrals: {{ storage: '{storage}' }}, method:"));
                let output = run(&input);
                assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
                assert_eq!(output.system.unwrap().point_group, "C∞v");
                let total = output.energy.unwrap().total;
                assert_approx_eq!(abs => total, energy, tolerance, "{name}, {storage}");
                assert_approx_eq!(abs => output.dipole.unwrap()[2], dipole, 10.0 * tolerance.max(1e-7), "{name}");
                let parts = output.energy_components.unwrap();
                let sum =
                    parts.kinetic + parts.nuclear_attraction + parts.coulomb + parts.exchange + parts.nuclear_repulsion;
                assert_approx_eq!(abs => sum, total, 1e-11, "{name}, {storage}");
                let labels: Vec<String> = output.orbitals.unwrap().into_iter().map(|orbital| orbital.label).collect();
                assert!(labels.iter().any(|label| label == "1π+") && labels.iter().any(|label| label == "1π−"));

                // The occupation in the output is a valid `scf.occupation` for the same state.
                let occupation = output.occupation_per_symmetry.unwrap();
                let OccupationPerSymmetry::PerSpin(SpinOccupationInput { alpha, beta }) = &occupation else {
                    panic!("an occupation for each spin");
                };
                assert_eq!(*alpha, counts([("σ", 3), ("π+", 1), ("π−", 1)]), "{name}");
                assert!([counts([("σ", 3), ("π+", 1)]), counts([("σ", 3), ("π−", 1)])].contains(beta));
                let scf = format!(
                    "scf: {{ occupation: {} }}, method:",
                    serde_json::to_string(&occupation).unwrap()
                );
                let fixed = run(&input.replace("method:", &scf));
                assert_eq!(fixed.occupation_per_symmetry, Some(occupation), "{name}, {storage}");
                assert_approx_eq!(abs => fixed.energy.unwrap().total, total, 1e-9, "{name}, {storage}");
            }
        }

        // One count for both orbitals of the pair is no species here.
        let scf = "scf: { occupation: { alpha: { sigma: 3, pi: 1 }, beta: { sigma: 3, 'pi+': 1 } } }";
        let output = run(&uhf_input(OH, 2, &format!("symmetry: 'angular_momentum', {scf}")));
        let error = output.error.unwrap();
        assert!(error.contains("such as π+, not for π"), "{error}");
    }

    #[test]
    fn test_mp2_with_angular_momentum_vs_pyscf() {
        // OH with an unpaired electron in π+ and 1s of O frozen, as `OH` in
        // `qc_mp2/tests/axial_orbitals/reference_values.rs`.
        let extra = |core: &str| format!("symmetry: 'angular_momentum', {}", mp2(core));
        for (name, input, hartree_fock, pairs, singles, n_frozen) in [
            (
                "UHF",
                uhf_input(OH, 2, &extra("")),
                -75.3916309804866,
                [-0.03768635217601216, -0.11545978194029774],
                None,
                0,
            ),
            (
                "ROHF, frozen core",
                rohf_input(OH, 2, &extra("frozen_core: 'standard', core_separation: 'rotated'")),
                -75.38950004287591,
                [-0.0371458792475405, -0.11468234059065126],
                Some(-0.001221522079176383),
                1,
            ),
        ] {
            compare_mp2(name, &input, hartree_fock, pairs, singles, n_frozen);
        }
    }

    #[test]
    fn test_ccsd_with_angular_momentum_vs_pyscf() {
        // OH with an unpaired electron in π+, as `OH` in
        // `qc_coupled_cluster/tests/axial_orbitals/reference_values.rs`.
        let extra = |entries: &str| format!("symmetry: 'angular_momentum', {}", ccsd(entries));
        let core = "frozen_core: 'standard', core_separation: 'rotated'";
        for (name, input, correlation, t1_diagnostic, triples) in [
            (
                "UHF",
                uhf_input(OH, 2, &extra("")),
                -0.16764215428382703,
                0.005087139235392615,
                -0.0018260550857613635,
            ),
            (
                "ROHF, frozen core",
                rohf_input(OH, 2, &extra(core)),
                -0.1679004924141616,
                0.005051046499203052,
                -0.001828091484395755,
            ),
            (
                "RCCSD",
                rohf_input(OH, 2, &extra("variant: 'rohf_rccsd'")),
                -0.16968672459856105,
                0.00444391784810693,
                -0.0018614580465447482,
            ),
        ] {
            let output = run(&input);
            assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
            assert_approx_eq!(abs => output.energy.unwrap().correlation.unwrap(), correlation, 1e-9, "{name}");
            let summary = output.correlation.unwrap();
            assert_approx_eq!(abs => summary.t1_diagnostic.unwrap(), t1_diagnostic, 1e-8, "{name}, T₁");

            let output = run(&input.replace("'ccsd'", "'ccsd(t)'"));
            assert_eq!(output.status, Status::Converged, "{name}, (T): {:?}", output.error);
            assert_approx_eq!(abs => output.correlation.unwrap().triples.unwrap(), triples, 1e-9, "{name}, (T)");
            assert_approx_eq!(
                abs => output.energy.unwrap().correlation.unwrap(), correlation + triples, 1e-9, "{name}, (T)"
            );
        }
    }

    #[test]
    fn test_uhf_orbitals_and_occupation() {
        let output = run(&uhf_input(O2, 3, ""));
        let orbitals = output.orbitals.unwrap();
        assert_eq!(orbitals.len(), 2 * 28);
        assert!(orbitals.is_sorted_by_key(|orbital| orbital.energy));
        let n_electrons = |spin| -> u32 {
            let of_spin = orbitals.iter().filter(|orbital| orbital.spin == Some(spin));
            of_spin.map(|orbital| u32::from(orbital.occupation)).sum()
        };
        assert_eq!((n_electrons(Spin::Alpha), n_electrons(Spin::Beta)), (9, 7));
        let is_unpaired = |orbital: &&OrbitalSummary| orbital.label.starts_with("1πg") && orbital.occupation == 1;
        assert_eq!(orbitals.iter().filter(is_unpaired).count(), 2);

        // The occupation in the output is a valid `scf.occupation` for the same state.
        let occupation = output.occupation_per_symmetry.unwrap();
        let expected = OccupationPerSymmetry::PerSpin(SpinOccupationInput {
            alpha: counts([("σg", 3), ("σu", 2), ("πu", 1), ("πg", 1)]),
            beta: counts([("σg", 3), ("σu", 2), ("πu", 1)]),
        });
        assert_eq!(occupation, expected);
        let occupation = serde_json::to_string(&occupation).unwrap();
        let fixed = run(&uhf_input(O2, 3, &format!("scf: {{ occupation: {occupation} }}")));
        assert_approx_eq!(abs => fixed.energy.unwrap().total, output.energy.unwrap().total, 1e-11);
    }

    #[test]
    fn test_uhf_failures() {
        // A Π state needs a lower symmetry than that of the linear molecule.
        let output = run(&uhf_input(OH, 2, "output: { history: true }"));
        assert_eq!((output.status, &output.energy), (Status::Failed, &None));
        let error = output.error.unwrap();
        assert!(
            error.contains("plane: \"xz\"") && error.contains("symmetry: \"angular_momentum\""),
            "{error}"
        );
        assert!(!output.history.unwrap().is_empty());

        // The error names the spin.
        let occupation = "alpha: { sigma_g: 3, sigma_u: 2, pi_u: 1, pi_g: 1 }, beta: { sigma_g: 1 }";
        let output = run(&uhf_input(O2, 3, &format!("scf: {{ occupation: {{ {occupation} }} }}")));
        assert_eq!(output.status, Status::Failed);
        let error = output.error.unwrap();
        assert!(
            error.contains("wrong occupation of the beta orbitals: the occupation holds 1 electrons"),
            "{error}"
        );

        // One electron: no spin-down orbital is occupied.
        let output = run(&uhf_input("{ element: 'H', position: [0, 0, 0] }", 2, ""));
        assert_eq!(output.status, Status::Converged, "{:?}", output.error);
        assert_approx_eq!(abs => output.spin_squared.unwrap().expectation, 0.75, 1e-12);
    }

    #[test]
    fn test_rohf_vs_pyscf() {
        for (name, input, reference) in [
            ("O2", rohf_input(O2, 3, ""), O2_ROHF_CC_PVDZ),
            ("OH", rohf_input(OH, 2, "symmetry: { plane: 'xz' }"), OH_ROHF_CC_PVDZ),
        ] {
            let output = run(&input);
            assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
            assert_approx_eq!(abs => output.energy.unwrap().total, reference.total, 1e-9, "{name}");
            // The spin is that of the input.
            assert_eq!(output.spin_squared, None, "{name}");
        }
        // Without unpaired electrons the solution is that of RHF.
        let singlet = run(&rohf_input(N2, 1, ""));
        assert_approx_eq!(abs => singlet.energy.unwrap().total, N2_CC_PVDZ.total, 1e-9);
    }

    #[test]
    fn test_compressed_integrals() {
        // PySCF energies as in `qc_hartree_fock/tests/compressed_integrals/reference_values.rs`,
        // with the sizes from the auxiliary basis sets.
        let jkfit = "integrals: { storage: 'density_fitting',
            auxiliary_basis: { file: 'qc_basis/test_data/def2-universal-jkfit_h_o.json' } }";
        let autoaux = "integrals: { storage: 'density_fitting' }";
        for (name, input, energy) in [
            ("H2O, JKFIT", input(H2O, "cc-pvdz_h_o", jkfit), -75.9897627445662),
            ("H2O, AutoAux", input(H2O, "cc-pvdz_h_o", autoaux), -75.98980166174594),
            ("O2, UHF, AutoAux", uhf_input(O2, 3, autoaux), -149.6274437700835),
            ("O2, ROHF, JKFIT", rohf_input(O2, 3, jkfit), -149.60792333229247),
        ] {
            let output = run(&input);
            assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
            assert_eq!(output.warnings, [""; 0], "{name}");
            assert_approx_eq!(abs => output.energy.unwrap().total, energy, 1e-9, "{name}");
            let integrals = output.integrals.unwrap();
            assert_eq!(integrals.storage, IntegralStorage::DensityFitting, "{name}");
            assert_eq!(integrals.n_vectors, integrals.n_auxiliary_functions, "{name}");
            // Without symmetry, numbers of 8 bytes for the pairs of 24 or 28 functions.
            let n_pairs = if name.starts_with("H2O") { 300 } else { 406 };
            let one_block = run(&input.replace("integrals:", "symmetry: 'none', integrals:"));
            assert_approx_eq!(abs => one_block.energy.unwrap().total, energy, 1e-9, "{name}");
            let one_block = one_block.integrals.unwrap();
            assert_eq!(one_block.n_vectors, integrals.n_vectors, "{name}");
            assert_eq!(one_block.memory_bytes, 8 * n_pairs * integrals.n_vectors.unwrap(), "{name}");
            // The plane has 192 even and 108 odd pairs, and D∞h eight products of irreps.
            let largest_part = if name.starts_with("H2O") { 192 } else { 406 / 4 };
            assert!(
                integrals.memory_bytes < 8 * largest_part * integrals.n_vectors.unwrap(),
                "{name}"
            );
        }

        // With all default thresholds and the full symmetry of O2.
        let output = run(&uhf_input(O2, 3, "integrals: { storage: 'cholesky' }"));
        assert_eq!(output.status, Status::Converged, "{:?}", output.error);
        assert_approx_eq!(abs => output.energy.unwrap().total, O2_CC_PVDZ.total, 1e-5);
        let integrals = output.integrals.unwrap();
        assert_eq!(integrals.storage, IntegralStorage::Cholesky);
        assert_eq!(integrals.n_auxiliary_functions, None);
        assert!(integrals.memory_bytes < 8 * 406 / 4 * integrals.n_vectors.unwrap());

        // 18 functions are a′ and 6 are a″, which gives 192 even and 108 odd pairs. Without
        // symmetry there are 300 pairs.
        for (extra, n_elements) in [
            ("", 192 * 193 / 2 + 108 * 109 / 2),
            ("symmetry: 'none'", 300 * 301 / 2),
            ("correlation: { method: 'mp2' }", 192 * 193 / 2 + 108 * 109 / 2),
            ("correlation: { method: 'ccsd' }", 192 * 193 / 2 + 108 * 109 / 2),
        ] {
            let exact = run(&input(H2O, "cc-pvdz_h_o", extra)).integrals.unwrap();
            assert_eq!((exact.storage, exact.n_vectors), (IntegralStorage::Exact, None), "{extra}");
            assert_eq!(exact.memory_bytes, 8 * n_elements, "{extra}");
        }
        // For open shells too. Of 19 functions 14 are a′ and 5 are a″.
        let rccsd = "symmetry: { plane: 'xz' }, correlation: { method: 'ccsd', variant: 'rohf_rccsd' }";
        let exact = run(&rohf_input(OH, 2, rccsd)).integrals.unwrap();
        assert_eq!(exact.memory_bytes, 8 * (120 * 121 / 2 + 70 * 71 / 2));
        let ccsd = "symmetry: { plane: 'xz' }, correlation: { method: 'ccsd' }";
        for input in [uhf_input(OH, 2, ccsd), rohf_input(OH, 2, ccsd)] {
            let exact = run(&input).integrals.unwrap();
            assert_eq!(exact.memory_bytes, 8 * (120 * 121 / 2 + 70 * 71 / 2));
        }
        // For linear molecules, all methods use the fewer integrals over functions with a definite
        // angular momentum, about a ninth of those without symmetry, not a fifth.
        let summary = |input: String| run(&input).integrals.unwrap();
        let methods = ["method: 'mp2'", "method: 'ccsd'", "method: 'ccsd', variant: 'rohf_rccsd'"];
        let correlation = methods.map(|method| format!("correlation: {{ {method} }}"));
        for storage in ["exact", "density_fitting"] {
            let entries = |extra: &str| format!("integrals: {{ storage: '{storage}' }}, {extra}");
            let restricted = |extra: &str| summary(input(N2, "cc-pvdz_h_c_n_o", &entries(extra))).memory_bytes;
            let unrestricted = |extra: &str| summary(uhf_input(O2, 3, &entries(extra))).memory_bytes;
            let restricted_open = |extra: &str| summary(rohf_input(O2, 3, &entries(extra)));
            for correlation in &correlation[..2] {
                assert_eq!(restricted(correlation), restricted(""), "{storage}, {correlation}");
                assert_eq!(unrestricted(correlation), unrestricted(""), "{storage}, {correlation}");
            }
            let expected = restricted_open("");
            for correlation in &correlation {
                let computed = restricted_open(correlation);
                assert_eq!(computed.memory_bytes, expected.memory_bytes, "{storage}, {correlation}");
                assert_eq!(computed.n_vectors, expected.n_vectors, "{storage}, {correlation}");
            }
            let ratio = expected.memory_bytes as f64 / restricted_open("symmetry: 'none'").memory_bytes as f64;
            assert!(ratio < 0.15, "{storage}: {ratio}");
        }
    }

    #[test]
    fn test_exact_integrals_memory_error() {
        let memory = "memory: [1, 'KiB']";
        let output = run(&input(H2O, "cc-pvdz_h_o", memory));
        assert_eq!((output.status, &output.integrals), (Status::Failed, &None));
        let error = output.error.unwrap();
        assert!(error.contains("electron-repulsion tensor"), "{error}");
    }

    #[test]
    fn test_symmetry_changes_no_energy() {
        let tight = "scf: { convergence: { energy: [1e-12, 'Hartree'], commutator: [1e-9, 'Hartree'] } }";
        // OH has a hole in one of its π orbitals, so it has only a plane.
        let plane = "symmetry: { plane: 'xz' }";
        for (name, input, symmetry) in [
            ("H2O", input(H2O, "cc-pvdz_h_o", tight), "symmetry: 'detect'"),
            ("N2", input(N2, "cc-pvdz_h_c_n_o", tight), "symmetry: 'detect'"),
            ("O2", uhf_input(O2, 3, tight), "symmetry: 'detect'"),
            ("OH", uhf_input(OH, 2, tight), plane),
            ("O2, ROHF", rohf_input(O2, 3, tight), "symmetry: 'detect'"),
            ("OH, ROHF", rohf_input(OH, 2, tight), plane),
        ] {
            let [blocks, one_block] = [symmetry, "symmetry: 'none'"].map(|symmetry| {
                let output = run(&input.replace(tight, &format!("{tight}, {symmetry}")));
                assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
                (output.energy.unwrap().total, output.integrals.unwrap().memory_bytes)
            });
            assert_approx_eq!(abs => blocks.0, one_block.0, 1e-10, "{name}");
            assert!(blocks.1 < one_block.1, "{name}");
        }
    }

    #[test]
    fn test_symmetry_and_compressed_integrals() {
        // Fitted integrals are the same with symmetry. The vectors of a Cholesky decomposition are
        // not. Each integral differs by up to about the threshold, and the energies of ten and more
        // electrons by a few times that.
        let tight = "scf: { convergence: { energy: [1e-12, 'Hartree'], commutator: [1e-9, 'Hartree'] } }";
        let plane = "symmetry: { plane: 'xz' }";
        let he_h2 = "{ element: 'He', position: [3, 0, 5] }, { element: 'H', position: [0, 0, 0.7] },
            { element: 'H', position: [0, 0, -0.7] }";
        let he2 = "{ element: 'He', position: [0, 0, -2.8] }, { element: 'He', position: [0, 0, 2.8] }";
        let ccsd = "correlation: { method: 'ccsd', convergence: { amplitudes: 1e-9, energy: [1e-11, 'Hartree'] } }";
        let rccsd = ccsd.replace("'ccsd',", "'ccsd', variant: 'rohf_rccsd',");
        let [ccsd_t, rccsd_t] = [ccsd, &rccsd].map(|entries| entries.replace("'ccsd'", "'ccsd(t)'"));
        let mp2 = "correlation: { method: 'mp2' }";
        for (name, input, symmetry, correlation) in [
            ("He-H2", input(he_h2, "cc-pvdz_h_he", tight), "symmetry: 'detect'", ccsd),
            ("He2", input(he2, "cc-pvdz_h_he", tight), "symmetry: 'detect'", ccsd),
            ("N2", input(N2, "cc-pvdz_h_c_n_o", tight), "symmetry: 'detect'", mp2),
            ("O2", uhf_input(O2, 3, tight), "symmetry: 'detect'", mp2),
            ("OH, ROHF", rohf_input(OH, 2, tight), plane, mp2),
            ("OH, RCCSD", rohf_input(OH, 2, tight), plane, &rccsd),
            ("OH, UHF-CCSD", uhf_input(OH, 2, tight), plane, ccsd),
            ("OH, ROHF-CCSD", rohf_input(OH, 2, tight), plane, ccsd),
            ("O2, UHF-CCSD", uhf_input(O2, 3, tight), "symmetry: 'detect'", ccsd),
            ("O2, RCCSD", rohf_input(O2, 3, tight), "symmetry: 'detect'", &rccsd),
            ("OH, UHF-CCSD(T)", uhf_input(OH, 2, tight), plane, &ccsd_t),
            ("OH, ROHF-CCSD(T)", rohf_input(OH, 2, tight), plane, &ccsd_t),
            ("O2, RCCSD(T)", rohf_input(O2, 3, tight), "symmetry: 'detect'", &rccsd_t),
        ] {
            for (integrals, tolerance) in [
                ("integrals: { storage: 'density_fitting' }", 1e-10),
                ("integrals: { storage: 'cholesky', cholesky_threshold: 1e-6 }", 1e-5),
                ("integrals: { storage: 'exact' }", 1e-10),
            ] {
                let [blocks, one_block] = [symmetry, "symmetry: 'none'"].map(|symmetry| {
                    let entries = [tight, symmetry, correlation, integrals].join(", ");
                    let output = run(&input.replace(tight, &entries));
                    assert_eq!(output.status, Status::Converged, "{name}: {:?}", output.error);
                    assert_eq!(output.warnings, [""; 0], "{name}");
                    output.energy.unwrap()
                });
                assert_approx_eq!(abs => blocks.total, one_block.total, tolerance, "{name}, {integrals}");
            }
        }
    }

    #[test]
    fn test_compressed_integrals_memory_error() {
        for storage in ["cholesky", "density_fitting"] {
            let extra = format!("memory: [1, 'KiB'], integrals: {{ storage: '{storage}' }}");
            let output = run(&input(H2O, "cc-pvdz_h_o", &extra));
            assert_eq!((output.status, &output.integrals), (Status::Failed, &None), "{storage}");
            assert!(output.error.unwrap().contains("memory"), "{storage}");
        }
    }

    #[test]
    fn test_rohf_orbitals_and_occupation() {
        let output = run(&rohf_input(O2, 3, ""));
        let orbitals = output.orbitals.unwrap();
        assert_eq!(orbitals.len(), 28);
        assert!(orbitals.iter().all(|orbital| orbital.spin.is_none()));
        let with_electrons = |n| orbitals.iter().filter(move |orbital| orbital.occupation == n);
        assert_eq!(with_electrons(2).count(), 7);
        let mut open: Vec<&str> = with_electrons(1).map(|orbital| orbital.label.as_str()).collect();
        open.sort_unstable();
        assert_eq!(open, ["1πgx", "1πgy"]);

        // The occupation in the output is a valid `scf.occupation` for the same state.
        let occupation = output.occupation_per_symmetry.unwrap();
        let expected = OccupationPerSymmetry::PerSpin(SpinOccupationInput {
            alpha: counts([("σg", 3), ("σu", 2), ("πu", 1), ("πg", 1)]),
            beta: counts([("σg", 3), ("σu", 2), ("πu", 1)]),
        });
        assert_eq!(occupation, expected);
        let occupation = serde_json::to_string(&occupation).unwrap();
        let fixed = run(&rohf_input(O2, 3, &format!("scf: {{ occupation: {occupation} }}")));
        assert_approx_eq!(abs => fixed.energy.unwrap().total, output.energy.unwrap().total, 1e-11);
    }

    #[test]
    fn test_rohf_failures() {
        // A Π state needs a lower symmetry than that of the linear molecule.
        let output = run(&rohf_input(OH, 2, ""));
        assert_eq!((output.status, &output.energy), (Status::Failed, &None));
        assert!(output.error.unwrap().contains("plane: \"xz\""));

        // Seven spin-down electrons, two of them in an orbital pair without spin-up electrons.
        let occupation = "alpha: { sigma_g: 3, sigma_u: 2, pi_u: 2 }, beta: { sigma_g: 3, sigma_u: 2, pi_g: 1 }";
        let output = run(&rohf_input(O2, 3, &format!("scf: {{ occupation: {{ {occupation} }} }}")));
        assert_eq!(output.status, Status::Failed);
        let error = output.error.unwrap();
        assert!(
            error.contains("1 orbitals of symmetry πg are to be occupied by beta electrons, but only 0 by alpha"),
            "{error}"
        );
    }

    #[test]
    fn test_resolved_input_gives_same_energy() {
        let first = run(&input(H2O, "sto-3g_h_o", "output: { history: true }"));
        let text = serde_json::to_string(first.input.as_ref().unwrap()).unwrap();
        let again: CalculationInput = deserialize_validated(serde_json::from_str(&text).unwrap()).unwrap();
        let second = run_input(again);
        assert_eq!(second.input, first.input);
        assert_eq!(second.energy, first.energy);
        assert_eq!(second.history, first.history);
    }

    #[test]
    fn test_switches() {
        let always = [
            "convergence",
            "energy",
            "input",
            "integrals",
            "peak_memory_bytes",
            "program",
            "run",
            "status",
            "units",
            "warnings",
        ];
        let sorted = |extra: &[&'static str]| {
            let mut keys = [always.as_slice(), extra].concat();
            keys.sort_unstable();
            keys
        };
        let output = |switches: &str| run(&input(H2, "sto-3g_h_o", switches));

        let default = output("");
        assert_eq!(
            keys(&default),
            sorted(&[
                "system",
                "orbitals",
                "occupation_per_symmetry",
                "dipole",
                "charges",
                "timings"
            ])
        );
        let timings = default.timings.unwrap();
        let parts = [timings.one_electron, timings.electron_repulsion, timings.scf].map(Option::unwrap);
        assert!(parts.iter().sum::<f64>() <= timings.total, "{timings:?}");

        let off = output(
            "output: { system: false, orbitals: false, occupation_per_symmetry: false, dipole: false, charges: false,
                timings: false }",
        );
        assert_eq!(keys(&off), sorted(&[]));

        let on = output("output: { energy_components: true, history: true }");
        assert_eq!(
            keys(&on),
            sorted(&[
                "system",
                "orbitals",
                "occupation_per_symmetry",
                "dipole",
                "charges",
                "timings",
                "energy_components",
                "history"
            ])
        );
        let (history, convergence) = (on.history.unwrap(), on.convergence.unwrap());
        assert_eq!(history.len(), convergence.n_iterations);
        assert_eq!(history.last().unwrap().energy, on.energy.unwrap().total);
        assert_eq!(history.last().unwrap().commutator, convergence.commutator);
    }

    #[test]
    fn test_not_converged() {
        let output = run(&input(
            H2O,
            "sto-3g_h_o",
            "scf: { convergence: { max_iterations: 2 } }, output: { history: true, energy_components: true }",
        ));
        assert_eq!(output.status, Status::NotConverged);
        assert!(
            output
                .error
                .as_ref()
                .unwrap()
                .starts_with("SCF not converged after 2 iterations")
        );
        let convergence = output.convergence.as_ref().unwrap();
        assert_eq!(convergence.n_iterations, 2);
        assert!(convergence.commutator > 1e-7);
        let history = output.history.as_ref().unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].energy_change, None);
        assert_eq!(history[1].energy_change, convergence.energy_change);
        assert!(output.timings.as_ref().unwrap().scf.is_some());
        assert_eq!(
            keys(&output),
            [
                "convergence",
                "error",
                "history",
                "input",
                "integrals",
                "peak_memory_bytes",
                "program",
                "run",
                "status",
                "system",
                "timings",
                "units",
                "warnings"
            ]
        );
    }

    #[test]
    fn test_failures() {
        // 24 functions need far more than 1 KiB; the system is described all the same.
        let output = run(&input(H2O, "cc-pvdz_h_o", "memory: [1, 'KiB']"));
        assert_eq!(output.status, Status::Failed);
        assert!(
            output.error.as_ref().unwrap().contains("memory limit of 1.00 KiB"),
            "{:?}",
            output.error
        );
        assert_eq!(output.system.unwrap().n_functions, 24);
        assert_eq!((output.energy, output.convergence), (None, None));

        // The reason is in the source of the error.
        let output = run(&input(H2, "sto-3g_h_o", "scf: { occupation: { sigma_g: 2 } }"));
        assert_eq!(output.status, Status::Failed);
        let error = output.error.unwrap();
        assert!(
            error.contains("doesn't fit the orbitals: 2 orbitals of symmetry σg"),
            "{error}"
        );
    }

    #[test]
    fn test_input_errors() {
        // An input that can't be resolved is recorded as written.
        let input = parse(&input(H2, "missing", "")).unwrap();
        let error = input.clone().resolve(Path::new(".")).unwrap_err();
        let output = CalculationOutput::failed(program(), run_info(), Some(input.clone()), &error);
        check_schema(&output);
        assert_eq!(output.status, Status::Failed);
        assert_eq!(output.input, Some(input));
        // Each part of the message once.
        assert_eq!(output.error.unwrap().matches("missing.json").count(), 1);

        let error = parse("{}").unwrap_err();
        let output = CalculationOutput::failed(program(), run_info(), None, &error);
        check_schema(&output);
        assert_eq!(serde_json::to_value(&output).unwrap()["input"], Value::Null);
    }

    #[test]
    fn test_warnings() {
        // Every shell of H2 twice: one combination is dropped for each pair of equal functions.
        let shell = "{ function_type: 'gto', angular_momentum: [0], exponents: [0.8, 0.2], coefficients: [[0.5, 0.6]] }";
        let output = run(&input(H2, "", "").replace(
            "file: 'qc_basis/test_data/.json'",
            &format!("elements: {{ H: {{ electron_shells: [{shell}, {shell}] }} }}"),
        ));
        assert_eq!(output.warnings.len(), 1);
        assert!(output.warnings[0].starts_with("2 combinations"), "{:?}", output.warnings);

        // Eight electron pairs in singlet O2: aufbau fills one of the two πg orbitals.
        let o2 = "{ element: 'O', position: [0, 0, 0] }, { element: 'O', position: [0, 0, 2.28] }";
        let output = run(&input(o2, "sto-3g_h_o", ""));
        assert_eq!(output.status, Status::Failed);
        assert_eq!(output.energy, None);
        assert!(output.convergence.is_some());
        let error = output.error.unwrap();
        assert!(
            error.contains("degenerate πg pair") && error.contains("plane: \"xz\""),
            "{error}"
        );
        // The error names the way out.
        let output = run(&input(o2, "sto-3g_h_o", "symmetry: { plane: 'xz' }"));
        assert_eq!(output.status, Status::Converged, "{:?}", output.error);
    }

    /// H2 at 5 bohr, where the restricted solution is unstable.
    const H2_STRETCHED: &str = "{ element: 'H', position: [0, 0, -2.5] }, { element: 'H', position: [0, 0, 2.5] }";
    /// The energies of its restricted and its lowest unrestricted solution, from PySCF as
    /// `H2_STRETCHED` and `H2_STRETCHED_FOLLOWED` in
    /// `qc_hartree_fock/src/stability/reference_values.rs`.
    const H2_STRETCHED_ENERGIES: (f64, f64) = (-0.8524243656065387, -0.9990589140885882);
    /// The lowest eigenvalue at the restricted solution, from there too.
    const H2_STRETCHED_EIGENVALUE: f64 = -0.32348042854740267;

    #[test]
    fn test_stability_check() {
        let check = "scf: { stability: 'check' }";
        let output = run(&input(H2_STRETCHED, "cc-pvdz_h_c_n_o", check));
        assert_eq!(output.status, Status::Converged, "{:?}", output.error);
        assert_approx_eq!(abs => output.energy.unwrap().total, H2_STRETCHED_ENERGIES.0, 1e-9);
        let stability = output.stability.unwrap();
        assert_eq!((stability.stable, stability.followed), (false, None));
        let lowest = stability.lowest.unwrap();
        assert_approx_eq!(abs => lowest.eigenvalue, H2_STRETCHED_EIGENVALUE, 1e-6);
        assert_eq!((lowest.symmetry.as_str(), lowest.spin), ("Σu⁺", RotationSpin::Triplet));
        assert!(output.timings.unwrap().stability.is_some());
        // The warning names all that is needed to reach the lower solution.
        assert_eq!(output.warnings.len(), 1);
        for part in [
            "triplet",
            "Σu⁺",
            "`method: \"uhf\"`",
            "`scf.stability: \"follow\"`",
            "plane: \"xz\"",
        ] {
            assert!(output.warnings[0].contains(part), "{part}: {}", output.warnings[0]);
        }

        let output = run(&uhf_input(O2, 3, check));
        assert_eq!(output.warnings, [""; 0]);
        let stability = output.stability.unwrap();
        assert!(stability.stable);
        assert_approx_eq!(abs => stability.lowest.unwrap().eigenvalue, 0.02278740363793939, 1e-6);

        let output = run(&uhf_input(O2, 3, ""));
        assert_eq!((output.stability, output.timings.unwrap().stability), (None, None));
    }

    #[test]
    fn test_stability_follow() {
        let follow = "scf: { stability: 'follow' }, output: { history: true, energy_components: true }";
        let output = run(&uhf_input(H2_STRETCHED, 1, &format!("symmetry: {{ plane: 'xz' }}, {follow}")));
        assert_eq!(output.status, Status::Converged, "{:?}", output.error);
        assert_eq!(output.warnings, [""; 0]);
        let energy = output.energy.unwrap().total;
        assert_approx_eq!(abs => energy, H2_STRETCHED_ENERGIES.1, 1e-9);
        assert_approx_eq!(abs => output.spin_squared.unwrap().expectation, 0.9854448495591752, 1e-5);
        let stability = output.stability.unwrap();
        assert!(stability.stable);
        let followed = stability.followed.unwrap();
        assert_eq!(followed.len(), 1);
        assert_approx_eq!(abs => followed[0].energy, H2_STRETCHED_ENERGIES.0, 1e-9);
        assert_approx_eq!(abs => followed[0].rotation.eigenvalue, H2_STRETCHED_EIGENVALUE, 1e-6);
        assert_eq!(followed[0].rotation.symmetry, "A′");
        // Everything else belongs to the last solution.
        assert_eq!(output.history.unwrap().last().unwrap().energy, energy);
        let parts = output.energy_components.unwrap();
        let sum = parts.kinetic + parts.nuclear_attraction + parts.coulomb + parts.exchange + parts.nuclear_repulsion;
        assert_approx_eq!(abs => sum, energy, 1e-11);

        // With the full symmetry the lower solution can't be reached.
        let output = run(&uhf_input(H2_STRETCHED, 1, follow));
        assert_eq!(output.status, Status::Converged, "{:?}", output.error);
        assert_approx_eq!(abs => output.energy.unwrap().total, H2_STRETCHED_ENERGIES.0, 1e-9);
        let stability = output.stability.unwrap();
        assert_eq!((stability.stable, stability.followed), (false, Some(Vec::new())));
        assert_eq!(output.warnings.len(), 1);
        assert!(output.warnings[0].contains("plane: \"xz\"") && !output.warnings[0].contains("follow\""));
    }

    #[test]
    fn test_rohf_stability() {
        // Near its minimum, the solution of O2 with cylindrical density is unstable. Eigenvalue and
        // energies from PySCF as `O2_ROHF` and `O2_ROHF_FOLLOWED` in
        // `qc_hartree_fock/src/stability/reference_values.rs`.
        let (eigenvalue, lower_energy) = (-0.011085785280351867, -149.60825691252055);
        for (stability, followed) in [("check", None), ("follow", Some(Vec::new()))] {
            let output = run(&rohf_input(O2, 3, &format!("scf: {{ stability: '{stability}' }}")));
            assert_eq!(output.status, Status::Converged, "{:?}", output.error);
            assert_approx_eq!(abs => output.energy.unwrap().total, O2_ROHF_CC_PVDZ.total, 1e-9);
            assert!(output.timings.unwrap().stability.is_some());
            let summary = output.stability.unwrap();
            assert_eq!((summary.stable, summary.followed), (false, followed));
            let lowest = summary.lowest.unwrap();
            assert_approx_eq!(abs => lowest.eigenvalue, eigenvalue, 1e-6);
            assert_eq!((lowest.symmetry.as_str(), lowest.spin), ("Δu", RotationSpin::Restricted));
            // The way to the lower solution, which is not another method.
            assert_eq!(output.warnings.len(), 1);
            let warning = &output.warnings[0];
            assert!(warning.contains("Δu") && warning.contains("plane: \"xz\""), "{warning}");
            assert!(!warning.contains("`method"), "{warning}");
            assert_eq!(warning.contains("follow\""), stability == "check", "{warning}");
        }

        // The warning leads to it.
        let output = run(&rohf_input(O2, 3, "symmetry: { plane: 'xz' }, scf: { stability: 'follow' }"));
        assert_approx_eq!(abs => output.energy.unwrap().total, lower_energy, 1e-9);
        assert_eq!(output.warnings, [""; 0]);
        let summary = output.stability.unwrap();
        assert!(summary.stable);
        let followed = summary.followed.unwrap();
        assert_eq!(followed.len(), 1);
        assert_approx_eq!(abs => followed[0].energy, O2_ROHF_CC_PVDZ.total, 1e-9);
        assert_eq!(followed[0].rotation.symmetry, "A′");
    }

    #[test]
    fn test_stability_with_angular_momentum() {
        // A stretched OH and O2⁺ with an unpaired electron in π+. Energies and eigenvalues from
        // PySCF as `OH_STRETCHED_UHF` and `O2_CATION_UHF` in
        // `qc_hartree_fock/src/stability/tests/axial/reference_values.rs`.
        let extra = |stability: &str| format!("symmetry: 'angular_momentum', scf: {{ stability: '{stability}' }}");
        let oh = "{ element: 'O', position: [0, 0, 0] }, { element: 'H', position: [0, 0, 3.0] }";
        let (energy, eigenvalue, lower_energy) = (-75.2563585520288, -0.13315673588840377, -75.29828137441318);
        for storage in ["exact", "cholesky"] {
            let tolerance = if storage == "exact" { 1e-9 } else { 1e-5 };
            let run = |stability: &str| {
                let input = uhf_input(oh, 2, &extra(stability));
                run(&input.replace("method:", &format!("integrals: {{ storage: '{storage}' }}, method:")))
            };
            let output = run("check");
            assert_eq!(output.status, Status::Converged, "{:?}", output.error);
            assert_approx_eq!(abs => output.energy.unwrap().total, energy, tolerance, "{storage}");
            let summary = output.stability.unwrap();
            assert!(!summary.stable);
            let lowest = summary.lowest.unwrap();
            assert_approx_eq!(abs => lowest.eigenvalue, eigenvalue, 10.0 * tolerance.max(1e-7), "{storage}");
            assert_eq!(lowest.symmetry, "Σ");
            assert_eq!(output.warnings.len(), 1);
            assert!(output.warnings[0].contains("follow\"") && !output.warnings[0].contains("plane"));

            let output = run("follow");
            assert_approx_eq!(abs => output.energy.unwrap().total, lower_energy, tolerance, "{storage}");
            // What is left is the rotation of π+ towards a real orbital.
            let summary = output.stability.unwrap();
            assert!(!summary.stable);
            assert_eq!(summary.followed.unwrap().len(), 1);
            let lowest = summary.lowest.unwrap();
            assert_approx_eq!(abs => lowest.eigenvalue, -0.009296981090655116, 10.0 * tolerance.max(1e-7), "{storage}");
            assert_eq!(lowest.symmetry, "Δ");
            assert_eq!(output.warnings.len(), 1);
            let warning = &output.warnings[0];
            assert!(
                warning.contains("real orbitals with a plane") && warning.contains("expected"),
                "{warning}"
            );
        }

        // The lower solution has no inversion centre.
        let cation = "{ element: 'O', position: [0, 0, -1.055] }, { element: 'O', position: [0, 0, 1.055] }";
        let input = uhf_input(cation, 2, &extra("follow")).replace("charge: 0", "charge: 1");
        let output = run(&input);
        assert_eq!(output.status, Status::Converged, "{:?}", output.error);
        let summary = output.stability.unwrap();
        assert_eq!((summary.stable, summary.followed), (false, Some(Vec::new())));
        assert_eq!(summary.lowest.unwrap().symmetry, "Σu");
        assert_eq!(output.warnings.len(), 1);
        assert!(
            output.warnings[0].contains("real orbitals with a plane"),
            "{}",
            output.warnings[0]
        );
    }

    #[test]
    fn test_imaginary_instability() {
        // O2⁺ with an unpaired electron in a real π orbital. The eigenvalue is from PySCF as
        // `O2_CATION_ROHF` in `qc_hartree_fock/src/stability/reference_values.rs`.
        let cation = "{ element: 'O', position: [0, 0, -1.055] }, { element: 'O', position: [0, 0, 1.055] }";
        let run = |storage: &str, symmetry: &str| {
            let extra = format!("symmetry: {symmetry}, scf: {{ stability: 'follow' }}");
            let input = rohf_input(cation, 2, &extra).replace("charge: 0", "charge: 1");
            let output = run(&input.replace("method:", &format!("integrals: {{ storage: '{storage}' }}, method:")));
            assert_eq!(output.status, Status::Converged, "{:?}", output.error);
            output
        };
        for storage in ["exact", "cholesky"] {
            let real = run(storage, "{ plane: 'xz' }");
            let summary = real.stability.unwrap();
            assert_eq!((summary.stable, summary.followed), (false, Some(Vec::new())));
            let lowest = summary.lowest.unwrap();
            assert_eq!((lowest.kind, lowest.symmetry.as_str()), (RotationKind::Imaginary, "A″"));
            assert_approx_eq!(abs => lowest.eigenvalue, -0.0010268956524104311, 1e-5, "{storage}");
            assert_eq!(real.warnings.len(), 1);
            assert!(
                real.warnings[0].contains("`symmetry: \"angular_momentum\"`"),
                "{}",
                real.warnings[0]
            );

            // The symmetry in the warning leads to a lower solution, which is a minimum.
            let axial = run(storage, "'angular_momentum'");
            assert!(axial.energy.unwrap().total < real.energy.unwrap().total - 1e-4, "{storage}");
            assert!(axial.stability.unwrap().stable, "{storage}");
            assert_eq!(axial.warnings, [""; 0]);
        }
    }

    #[test]
    fn test_failure_after_rotation() {
        // As many iterations as the first solution needs are too few after the rotation.
        let start = run(&uhf_input(H2_STRETCHED, 1, "symmetry: 'none'"));
        let n = start.convergence.as_ref().unwrap().n_iterations;
        let extra = format!(
            "symmetry: 'none', output: {{ history: true }},
             scf: {{ stability: 'follow', convergence: {{ max_iterations: {n} }} }}"
        );
        let output = run(&uhf_input(H2_STRETCHED, 1, &extra));
        assert_eq!((output.status, &output.error), (Status::Converged, &None));
        assert_eq!((&output.energy, &output.orbitals), (&start.energy, &start.orbitals));
        assert_eq!(output.convergence, start.convergence);
        assert!(!output.stability.unwrap().stable);
        assert_eq!(output.warnings.len(), 2, "{:?}", output.warnings);
        assert!(output.warnings[0].contains("not a minimum"));
        assert!(output.warnings[1].contains("SCF not converged"));
    }
}
