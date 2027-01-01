//! The output file of a calculation.

use std::collections::BTreeMap;
use std::error::Error;

use qc_hartree_fock::{
    RotationKind,
    RotationSpin,
};
use qc_scf::input::SpinOccupationInput;
use qc_scf::{
    ScfIteration,
    Spin,
};
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};

use crate::{
    CalculationInput,
    CorrelationSummary,
    IntegralsSummary,
    InteractionSummary,
    SystemSummary,
};

/// The output file of a calculation, written whether or not it succeeded.
///
/// [`status`](Self::status) says which of the results to expect: a calculation that is not
/// `converged` has no `energy`, so that an energy that isn't a solution can't be taken for one.
/// Numbers are in the units of [`units`](Self::units). The parts that
/// [`OutputInput`](crate::OutputInput) switches are absent when switched off.
///
/// If a correlation energy was computed, it is part of [`energy`](Self::energy). All other results
/// are those of the Hartree–Fock solution, without the effect of the correlation on them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CalculationOutput {
    /// How the calculation ended.
    pub status: Status,
    /// Why there is no result; present exactly when `status` is not `converged`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub error: Option<String>,
    /// What to keep in mind about the results.
    pub warnings: Vec<String>,
    /// The program that ran the calculation.
    pub program: ProgramInfo,
    /// This run of the program.
    pub run: RunInfo,
    /// The units of all numbers outside `input`.
    pub units: Units,
    /// The input with every default filled in, which gives the same calculation when run again;
    /// the input as written if it could not be resolved, and null if it could not be parsed.
    pub input: Option<CalculationInput>,
    /// Which point of a scan this is; absent for a single calculation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "PointSummary")]
    pub point: Option<PointSummary>,
    /// The size and symmetry of the calculation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "SystemSummary")]
    pub system: Option<SystemSummary>,
    /// The electron-repulsion integrals, once they were computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "IntegralsSummary")]
    pub integrals: Option<IntegralsSummary>,
    /// The energy, if the calculation converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Energies")]
    pub energy: Option<Energies>,
    /// The correlation energy in detail, if the input asks for it and the calculation converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "CorrelationSummary")]
    pub correlation: Option<CorrelationSummary>,
    /// The interaction energy between parts of the molecule, if the input asks for it. If one of
    /// their calculations fails, the whole calculation counts as failed for the same reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "InteractionSummary")]
    pub interaction: Option<InteractionSummary>,
    /// The parts of the Hartree–Fock energy, if the calculation converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "EnergyComponents")]
    pub energy_components: Option<EnergyComponents>,
    /// The state of the last SCF iteration, if there was one. If instabilities were followed, that
    /// of the iterations which gave the result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "ConvergenceSummary")]
    pub convergence: Option<ConvergenceSummary>,
    /// Every SCF iteration, in order. If instabilities were followed, those which gave the result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<IterationSummary>")]
    pub history: Option<Vec<IterationSummary>>,
    /// The expectation value of the squared total spin, if an unrestricted calculation converged.
    /// The solutions of restricted methods have the definite spin of the input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "SpinSquared")]
    pub spin_squared: Option<SpinSquared>,
    /// Whether the solution is a minimum of the energy, if `scf.stability` in the input asks for it
    /// and the analysis succeeded; otherwise a warning says why it is not known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "StabilitySummary")]
    pub stability: Option<StabilitySummary>,
    /// The orbitals in ascending energy, those of both spins together, if the calculation
    /// converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<OrbitalSummary>")]
    pub orbitals: Option<Vec<OrbitalSummary>>,
    /// The number of occupied orbitals of each symmetry species, a degenerate pair counted once, if
    /// the calculation converged. It has the form of `scf.occupation` in the input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "OccupationPerSymmetry")]
    pub occupation_per_symmetry: Option<OccupationPerSymmetry>,
    /// The components `x`, `y`, `z` of the electric dipole moment, if the calculation converged.
    ///
    /// It points from the negative to the positive charge. The components are along the axes of the
    /// atom positions. That of an ion depends on the reference point, which is the origin of these
    /// positions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "[f64; 3]")]
    pub dipole: Option<[f64; 3]>,
    /// The charges of the atoms, if the calculation converged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "AtomicCharges")]
    pub charges: Option<AtomicCharges>,
    /// The time the parts of the calculation took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Timings")]
    pub timings: Option<Timings>,
    /// The most memory that the large arrays took at the same time, in bytes: those which `memory`
    /// in the input limits. Absent if the calculation didn't start. It helps to choose how many
    /// points of a scan run at the same time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "usize")]
    pub peak_memory_bytes: Option<usize>,
}

/// One point of a scan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PointSummary {
    /// The number of the point, from 1.
    pub number: usize,
    /// The values of the variables of the grid.
    pub variables: BTreeMap<String, f64>,
    /// The number of the point whose density the iterations started from; absent if they started
    /// from the `scf.guess` of the input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "usize")]
    pub start_point: Option<usize>,
}

/// How a calculation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// The result meets the convergence thresholds.
    Converged,
    /// The iterations, of Hartree–Fock or of the method for the correlation energy, ended before
    /// they met the convergence thresholds. The `error` says which.
    NotConverged,
    /// The calculation could not be carried out, for example because its input is invalid or it
    /// needs more memory than allowed.
    Failed,
}

/// The program that ran a calculation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ProgramInfo {
    /// The name of the program.
    pub name: String,
    /// The version of the program.
    pub version: String,
    /// The git commit the program was built from, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub git_commit: Option<String>,
}

/// One run of a program.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RunInfo {
    /// When the run started, as an ISO 8601 date and time with its offset from UTC.
    pub started: String,
}

/// The units of the numbers in a [`CalculationOutput`].
///
/// An entry that a file lacks has its [`default`](Self::default) value.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct Units {
    /// The unit of energies, commutators included.
    pub energy: String,
    /// The unit of lengths.
    pub length: String,
    /// The unit of angles.
    pub angle: String,
    /// The unit of charges, the elementary charge.
    pub charge: String,
    /// The unit of dipole moments.
    pub dipole: String,
    /// The unit of times.
    pub time: String,
}

impl Default for Units {
    /// Returns hartree, bohr, radians, the elementary charge `e`, `e bohr` and seconds, the units
    /// every output is written in.
    fn default() -> Self {
        Self {
            energy: "Hartree".to_owned(),
            length: "bohr".to_owned(),
            angle: "rad".to_owned(),
            charge: "e".to_owned(),
            dipole: "e bohr".to_owned(),
            time: "s".to_owned(),
        }
    }
}

/// The energy of a converged calculation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Energies {
    /// The total energy, including the repulsion of the nuclei and, if it was computed, the
    /// correlation energy.
    pub total: f64,
    /// The energy of the electrons: `total` without the repulsion of the nuclei.
    pub electronic: f64,
    /// The total energy of the Hartree–Fock solution; absent if `total` is this energy, because no
    /// correlation energy was computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub hartree_fock: Option<f64>,
    /// The correlation energy, `total` minus `hartree_fock`; absent if it was not computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub correlation: Option<f64>,
}

/// The parts of a Hartree–Fock energy, which add up to the total energy of the solution, without a
/// correlation energy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnergyComponents {
    /// The kinetic energy of the electrons.
    pub kinetic: f64,
    /// The attraction of the electrons to the nuclei, whose charges are reduced by the core
    /// electrons that effective core potentials replace.
    pub nuclear_attraction: f64,
    /// The energy of the electrons in the effective core potentials; absent without any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub core_potential: Option<f64>,
    /// The Coulomb repulsion of the electron density with itself.
    pub coulomb: f64,
    /// The exchange energy.
    pub exchange: f64,
    /// The repulsion of the nuclei, with the same charges as in `nuclear_attraction`.
    pub nuclear_repulsion: f64,
}

/// The state of the last SCF iteration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConvergenceSummary {
    /// The number of iterations.
    pub n_iterations: usize,
    /// The energy of the last iteration minus that of the one before; absent after a single
    /// iteration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub energy_change: Option<f64>,
    /// The largest element of the commutator in absolute value, see `scf.convergence`.
    pub commutator: f64,
}

/// One SCF iteration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IterationSummary {
    /// The total energy.
    pub energy: f64,
    /// The energy minus that of the iteration before; absent in the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub energy_change: Option<f64>,
    /// The largest element of the commutator in absolute value.
    pub commutator: f64,
}

impl From<&ScfIteration> for IterationSummary {
    fn from(iteration: &ScfIteration) -> Self {
        Self {
            energy: iteration.energy,
            energy_change: iteration.energy_change,
            commutator: iteration.commutator,
        }
    }
}

/// The expectation value `⟨S²⟩` of the squared total spin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpinSquared {
    /// The value for the unrestricted determinant. What it has above `exact` measures how much
    /// states of higher spin contaminate it.
    pub expectation: f64,
    /// The value `S (S + 1)` of a state with the multiplicity `2 S + 1` of the input.
    pub exact: f64,
}

/// Whether a converged solution is a minimum of the energy among those with other orbitals.
///
/// A solution of `"rhf"` is compared with those that have different orbitals for the two spins too,
/// one of `"rohf"` only with others of `"rohf"`. The other orbitals can also be complex. With
/// `symmetry: "angular_momentum"` the comparison includes solutions whose orbitals have no definite
/// angular momentum about the axis. A state with an unpaired electron in `π+` is therefore often
/// not stable: the energy decreases with the symmetry `Δ` or `Δg` towards the solution with that
/// electron in a real π orbital.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StabilitySummary {
    /// Whether no rotation of the orbitals lowers the energy.
    pub stable: bool,
    /// The rotation of the orbitals with the lowest eigenvalue; absent if there is nothing to
    /// rotate, because all orbitals are equally occupied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "RotationSummary")]
    pub lowest: Option<RotationSummary>,
    /// The rotations that were followed from one solution to the next, in order; absent unless
    /// `scf.stability` is `follow`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Vec<FollowedSummary>")]
    pub followed: Option<Vec<FollowedSummary>>,
}

/// A rotation between differently occupied orbitals.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RotationSummary {
    /// The curvature of the energy along the rotation, an eigenvalue of the orbital Hessian.
    /// Negative if the rotation lowers the energy; above `−1e-5` hartree it counts as zero.
    pub eigenvalue: f64,
    /// The symmetry of the rotation, such as `Σu⁺`, `Πg`, `A″`, or `A` without symmetry. Only
    /// `Σ⁺`, `Σg⁺`, `A′` and `A` keep the symmetry of the calculation, and `Σ` and `Σg`, which
    /// stand for rotations between orbitals of the same angular momentum. Between orbitals of
    /// definite angular momentum, `Π`, `Δ`, … change it by 1, 2, …
    pub symmetry: String,
    /// Whether the rotation has real or imaginary coefficients. If the energy decreases along an
    /// imaginary one, the lower solution has complex orbitals, and it is not followed.
    #[serde(default)]
    pub kind: RotationKind,
    /// How the rotation acts on the electrons of the two spins.
    pub spin: RotationSpin,
}

/// A rotation that led from one solution to a lower one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FollowedSummary {
    /// The total energy of the solution that was left.
    pub energy: f64,
    /// The rotation.
    pub rotation: RotationSummary,
}

/// The numbers of occupied orbitals per symmetry species, in the form of `scf.occupation` for the
/// method.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum OccupationPerSymmetry {
    /// Doubly occupied orbitals, of restricted closed-shell methods.
    ClosedShell(BTreeMap<String, usize>),
    /// Orbitals occupied by the electrons of each spin, of methods for open shells.
    PerSpin(SpinOccupationInput),
}

/// One orbital.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OrbitalSummary {
    /// The number among the orbitals of its symmetry and the symmetry, such as `2σg` or `1πux`.
    pub label: String,
    /// The spin of the electrons the orbital is for; absent if it is for both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Spin")]
    pub spin: Option<Spin>,
    /// The orbital energy.
    pub energy: f64,
    /// The number of electrons in the orbital.
    pub occupation: u8,
}

/// The charges of the atoms from two ways to share the electrons among them, each in the order of
/// the atoms and with the charge of the molecule as its sum.
///
/// They depend strongly on the basis set, so compare them only within one. The charge of a ghost
/// atom is minus the number of electrons in its basis functions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AtomicCharges {
    /// The Mulliken charges: electrons in the overlap of two functions are shared equally.
    pub mulliken: Vec<f64>,
    /// The Löwdin charges: electrons are counted in the orthonormal functions closest to the basis
    /// functions.
    pub lowdin: Vec<f64>,
}

/// The wall-clock time the parts of a calculation took. Parts that were not reached are absent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Timings {
    /// The one-electron integrals and the orthogonalisation of the basis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub one_electron: Option<f64>,
    /// The orbitals of the free atoms that make up the frozen core.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub frozen_core: Option<f64>,
    /// The electron-repulsion integrals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub electron_repulsion: Option<f64>,
    /// The SCF iterations, also when they did not converge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub scf: Option<f64>,
    /// The stability analysis, with the SCF iterations after the rotations that were followed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub stability: Option<f64>,
    /// The correlation energy without the correction (T), with the transformation of the integrals
    /// to orbitals. In an output of CCSD(T) without `triples`, from an older version of the program
    /// or of a calculation that failed, it includes the correction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub correlation: Option<f64>,
    /// The correction (T) of CCSD(T), with the preparation of its integrals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub triples: Option<f64>,
    /// The calculations of the fragments for the interaction energy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub fragments: Option<f64>,
    /// The whole calculation after the input was resolved.
    pub total: f64,
}

impl CalculationOutput {
    /// Returns the output of a calculation that could not start because of `error`.
    ///
    /// `input` is the input as written, or `None` if it could not be parsed.
    pub fn failed(program: ProgramInfo, run: RunInfo, input: Option<CalculationInput>, error: &dyn Error) -> Self {
        Self {
            error: Some(error_text(error)),
            ..Self::empty(Status::Failed, program, run, input)
        }
    }

    /// Returns an output without results, error or warnings.
    pub(crate) fn empty(status: Status, program: ProgramInfo, run: RunInfo, input: Option<CalculationInput>) -> Self {
        Self {
            status,
            error: None,
            warnings: Vec::new(),
            program,
            run,
            units: Units::default(),
            input,
            point: None,
            system: None,
            integrals: None,
            energy: None,
            correlation: None,
            interaction: None,
            energy_components: None,
            convergence: None,
            history: None,
            spin_squared: None,
            stability: None,
            orbitals: None,
            occupation_per_symmetry: None,
            dipole: None,
            charges: None,
            timings: None,
            peak_memory_bytes: None,
        }
    }
}

/// Returns the message of `error` followed by those of its sources, separated by colons.
///
/// Some errors include the message of their source in their own; it is not repeated then.
pub fn error_text(error: &dyn Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(error) = source {
        let message = error.to_string();
        if !text.contains(&message) {
            text.push_str(": ");
            text.push_str(&message);
        }
        source = error.source();
    }
    text
}
