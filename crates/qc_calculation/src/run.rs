//! Running a calculation from its resolved input.

use std::collections::BTreeMap;
use std::error::Error;
use std::time::Instant;

use log::{
    debug,
    info,
};
use qc_hartree_fock::{
    HartreeFockError,
    RhfResult,
    SpinOrbitals,
    UhfResult,
    rhf,
    uhf,
};
use qc_integral::EriTensor;
use qc_jk::{
    InCoreJk,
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
    OperatorMatrix,
    Potential,
    kinetic,
};
use qc_properties::{
    dipole_moment,
    lowdin_charges,
    mulliken_charges,
};
use qc_scf::input::SpinOccupationInput;
use qc_scf::{
    Density,
    Occupation,
    Orbitals,
    ScfError,
    ScfIteration,
    ScfSystem,
    Spin,
};

use crate::output::error_text;
use crate::{
    AtomicCharges,
    CalculationOutput,
    ConvergenceSummary,
    Energies,
    EnergyComponents,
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
}

/// What the output takes from the result of any Hartree–Fock method.
struct HartreeFockSolution {
    energy: Energies,
    density: Density,
    history: Vec<ScfIteration>,
    /// `⟨S²⟩`, of unrestricted methods.
    s_squared: Option<f64>,
    orbitals: Vec<OrbitalSummary>,
    occupation: OccupationPerSymmetry,
}

impl From<RhfResult> for HartreeFockSolution {
    fn from(result: RhfResult) -> Self {
        Self {
            energy: Energies {
                total: result.energy,
                electronic: result.electronic_energy,
            },
            s_squared: None,
            orbitals: orbital_summaries(&result.orbitals, &result.occupied, None),
            occupation: OccupationPerSymmetry::Restricted(counts_per_symmetry(result.occupation())),
            density: result.density,
            history: result.history,
        }
    }
}

impl From<UhfResult> for HartreeFockSolution {
    fn from(result: UhfResult) -> Self {
        let summaries = |set: &SpinOrbitals, spin| orbital_summaries(&set.orbitals, &set.occupied, Some(spin));
        let mut orbitals = summaries(&result.alpha, Spin::Alpha);
        orbitals.extend(summaries(&result.beta, Spin::Beta));
        // Stable, so that of equal energies the spin-up orbital comes first.
        orbitals.sort_by(|a, b| a.energy.total_cmp(&b.energy));
        let occupation = result.occupation();
        Self {
            energy: Energies {
                total: result.energy,
                electronic: result.electronic_energy,
            },
            s_squared: Some(result.s_squared),
            orbitals,
            occupation: OccupationPerSymmetry::Unrestricted(SpinOccupationInput {
                alpha: counts_per_symmetry(occupation.alpha),
                beta: counts_per_symmetry(occupation.beta),
            }),
            density: result.density,
            history: result.history,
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
        self.run_to_solution(program, run).0
    }

    /// Runs the calculation and returns its output, and the solution if it converged.
    pub(crate) fn run_to_solution(&self, program: ProgramInfo, run: RunInfo) -> (CalculationOutput, Option<Solution>) {
        let start = Instant::now();
        let mut output = CalculationOutput::empty(Status::Converged, program, run, Some(self.input().clone()));
        let mut timings = Timings::default();
        let solution = match self.run_method(&mut output, &mut timings) {
            Ok(solution) => Some(solution),
            Err(error) => {
                output.status = match error.downcast_ref() {
                    Some(HartreeFockError::Scf(ScfError::NotConverged { .. })) => Status::NotConverged,
                    _ => Status::Failed,
                };
                output.error = Some(error_text(&*error));
                None
            }
        };
        timings.total = start.elapsed().as_secs_f64();
        output.timings = self.input().output.timings.then_some(timings);
        (output, solution)
    }

    /// Adds the results of the method to `output` and the times of its parts to `timings`. After an
    /// error they hold what was found before it.
    fn run_method(&self, output: &mut CalculationOutput, timings: &mut Timings) -> Result<Solution, Box<dyn Error>> {
        if self.input().output.system {
            output.system = Some(self.summary()?);
        }
        match self.method() {
            Method::Rhf {
                settings,
                overlap_threshold,
            } => self.run_hartree_fock(*overlap_threshold, output, timings, |system, jk| {
                rhf(system, jk, settings).map(Into::into)
            }),
            Method::Uhf {
                settings,
                overlap_threshold,
            } => self.run_hartree_fock(*overlap_threshold, output, timings, |system, jk| {
                uhf(system, jk, settings).map(Into::into)
            }),
        }
    }

    /// Computes the integrals, runs the iterations of the method with `solve`, and adds the
    /// results.
    fn run_hartree_fock(
        &self,
        overlap_threshold: f64,
        output: &mut CalculationOutput,
        timings: &mut Timings,
        solve: impl FnOnce(&ScfSystem<'_>, &mut dyn JkBuilder) -> Result<HartreeFockSolution, HartreeFockError>,
    ) -> Result<Solution, Box<dyn Error>> {
        let switches = &self.input().output;

        let system = timed("one-electron integrals", &mut timings.one_electron, || {
            ScfSystem::new(self.molecule(), self.ao_basis(), self.symmetry(), overlap_threshold)
        })?;
        let n_dropped = system.orthogonalization().n_dropped();
        if n_dropped > 0 {
            output.warnings.push(format!(
                "{n_dropped} combinations of basis functions were left out as linearly dependent; where this number \
                 changes between geometries, the energy jumps"
            ));
        }

        let eri = timed("electron-repulsion integrals", &mut timings.electron_repulsion, || {
            EriTensor::compute(self.ao_basis(), self.input().integrals.schwarz_threshold, self.memory())
        })?;
        let mut jk = InCoreJk::new(eri);

        let result = timed("SCF iterations", &mut timings.scf, || solve(&system, &mut jk));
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

        output.energy = Some(result.energy);
        output.spin_squared = result.s_squared.map(|expectation| {
            let s = 0.5 * f64::from(self.molecule().multiplicity() - 1);
            SpinSquared {
                expectation,
                exact: s * (s + 1.0),
            }
        });
        if switches.energy_components {
            output.energy_components = Some(energy_components(self.molecule(), &mut jk, &result.density));
        }
        if switches.orbitals {
            output.orbitals = Some(result.orbitals);
        }
        if switches.occupation_per_symmetry {
            output.occupation_per_symmetry = Some(result.occupation.clone());
        }
        if switches.dipole {
            output.dipole = Some(dipole_moment(self.molecule(), self.ao_basis(), &result.density, [0.0; 3]));
        }
        output.charges = charges;
        Ok(Solution {
            occupation: result.occupation,
            density: result.density,
        })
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

/// Returns the parts of the Hartree–Fock energy of `density`.
fn energy_components(molecule: &Molecule, jk: &mut dyn JkBuilder, density: &Density) -> EnergyComponents {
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

/// Returns all `orbitals` with their labels, energies and electrons, of which those with the
/// indices `occupied` hold one, or two if the orbitals are not for one `spin`.
fn orbital_summaries(orbitals: &Orbitals, occupied: &[usize], spin: Option<Spin>) -> Vec<OrbitalSummary> {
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
    for &i in occupied {
        summaries[i].occupation = if spin.is_some() { 1 } else { 2 };
    }
    summaries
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

    use qc_utils::assert_approx_eq;
    use qc_utils::input::deserialize_validated;
    use serde_json::Value;

    use super::reference_values::{
        H2O_CC_PVDZ,
        N2_CC_PVDZ,
        O2_CC_PVDZ,
        OH_CC_PVDZ,
    };
    use super::*;
    use crate::input::tests::{
        crates_dir,
        parse,
        resolve_single_point,
    };
    use crate::{
        CalculationInput,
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

    #[test]
    fn test_symmetry_plane_of_linear_molecule() {
        let output = run(&input(N2, "cc-pvdz_h_c_n_o", "symmetry: { plane: 'xz' }"));
        assert_approx_eq!(abs => output.energy.unwrap().total, N2_CC_PVDZ.total, 1e-9);
        assert_eq!(output.system.unwrap().point_group, "Cs");
        // The five occupied σ orbitals and the π orbital in the plane are a′, the other π is a″.
        let occupation = OccupationPerSymmetry::Restricted(counts([("a′", 6), ("a″", 1)]));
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
        ] {
            let output = run(&input);
            let parts = output.energy_components.unwrap();
            assert_approx_eq!(abs => parts.kinetic, reference.kinetic, 1e-8, "{name} kinetic");
            assert_approx_eq!(abs => parts.nuclear_attraction, reference.nuclear_attraction, 1e-8, "{name} attraction");
            assert_approx_eq!(abs => parts.coulomb, reference.coulomb, 1e-8, "{name} coulomb");
            assert_approx_eq!(abs => parts.exchange, reference.exchange, 1e-8, "{name} exchange");
            assert_approx_eq!(abs => parts.nuclear_repulsion, reference.nuclear_repulsion, 1e-12, "{name} repulsion");
            let sum = parts.kinetic + parts.nuclear_attraction + parts.coulomb + parts.exchange + parts.nuclear_repulsion;
            assert_approx_eq!(abs => sum, output.energy.unwrap().total, 1e-11, "{name} sum");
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
        let expected = OccupationPerSymmetry::Restricted(counts([("σg", 3), ("σu", 2), ("πu", 1)]));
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
        let expected = OccupationPerSymmetry::Unrestricted(SpinOccupationInput {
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
        assert!(output.error.unwrap().contains("plane: \"xz\""));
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
}
