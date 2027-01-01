//! The input file of a calculation and its resolution into the data a method needs.

use std::num::NonZeroUsize;
use std::path::Path;

use qc_basis::input::{
    BasisInput,
    BasisInputError,
};
use qc_basis::{
    AoBasisError,
    BasisSet,
};
use qc_core_potential::UnsupportedLocalPower;
use qc_hartree_fock::{
    RohfSettings,
    UhfSettings,
};
use qc_molecule::input::{
    MoleculeInput,
    MoleculeInputError,
};
use qc_molecule::{
    Molecule,
    MoleculeError,
};
use qc_operator::CorePotentials;
use qc_orbital_integrals::FrozenCoreError;
use qc_parallel::{
    Threads,
    ThreadsError,
};
use qc_scan::input::{
    ScanInput,
    ScanInputError,
};
use qc_scf::input::{
    ScfInput,
    ScfInputError,
    SpinOccupationInput,
    StabilityInput,
};
use qc_scf::{
    Guess,
    ScfSettings,
};
use qc_shell::AoBasis;
use qc_symmetry::Symmetry;
use qc_symmetry::input::{
    SymmetryInput,
    SymmetryInputError,
};
use qc_utils::file_hash::file_sha256;
use qc_utils::input::{
    choice_by_type,
    sections_by_tag,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryInput,
    MemoryInputError,
};
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use sysinfo::{
    MemoryRefreshKind,
    ProcessRefreshKind,
    ProcessesToUpdate,
    System,
};
use thiserror::Error;

use crate::correlation::Correlation;
use crate::integrals::Integrals;
use crate::interaction::{
    Fragment,
    equalize,
};
use crate::run::Solution;
use crate::{
    CorrelationInput,
    CorrelationInputError,
    IntegralsInput,
    IntegralsInputError,
    InteractionInput,
    InteractionInputError,
    OccupationPerSymmetry,
    ResolvedScan,
};

/// The input file of a calculation.
///
/// Written out with every default (JSON5, entries as in the sections' own documentation):
///
/// ```json5
/// {
///   $schema: "input.schema.json",  // optional, for editors
///   molecule: { charge: 0, multiplicity: 1, xyz_file: "water.xyz" },
///   basis: { file: "cc-pvdz.json" },
///   symmetry: "detect",          // or "angular_momentum", "none", { plane: "xz" }
///   memory: [8, "GiB"],          // default: half of what the program can have
///   parallel: { threads: 8 },    // default: all that the computer has
///   integrals: { storage: "exact", schwarz_threshold: 1e-12 },  // see IntegralsInput
///   output: {
///     system: true, orbitals: true, occupation_per_symmetry: true, dipole: true, charges: true,
///     timings: true, energy_components: false, history: false,
///   },
///   method: "rhf",               // or "uhf", "rohf"
///   scf: { /* see qc_scf::input */ },
///   // Optional, for the correlation energy; see CorrelationInput:
///   correlation: { method: "mp2", frozen_core: "none", core_separation: "canonical" },
///   // Optional, for the interaction energy between parts of the molecule; see InteractionInput:
///   interaction: { fragments: [
///     { atoms: [1], charge: 0, multiplicity: 1 },
///     { atoms: [2, 3], charge: 0, multiplicity: 1 },
///   ] },
/// }
/// ```
///
/// Deserialise it with `qc_utils::input::deserialize_validated` to get every schema violation
/// with its location (e.g. `scf.convergence.energy`), then call [`resolve`](Self::resolve).
///
/// An input with a `scan` computes many geometries. The scan places the atoms, so that `molecule`
/// has only `charge` and `multiplicity`:
///
/// ```json5
/// {
///   molecule: { charge: 0, multiplicity: 1 },
///   scan: {
///     coordinates: "diatomic",   // the entries of qc_scan::input
///     atoms: ["H", "H"],
///     grid: { type: "linear", name: "R", start: 1, end: 5, n: 9, unit: "bohr" },
///     start: "previous_point",   // or "independent"
///     occupation: "lowest",      // or "previous_point"
///   },
///   basis: { file: "cc-pvdz.json" },
///   parallel: { points: "auto" }, // or how many points run at the same time
///   method: "rhf",
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(extend("unevaluatedProperties" = false))]
pub struct CalculationInput {
    /// The path or URL of the JSON Schema of this file, from which editors offer completion and
    /// checks. It doesn't affect the calculation.
    #[serde(rename = "$schema", default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "String")]
    pub schema: Option<String>,
    /// The molecule: atoms, charge and spin multiplicity. With a `scan`, only the charge and the
    /// multiplicity.
    pub molecule: MoleculeInput,
    /// The geometries of a potential energy scan. Without it, only the geometry of `molecule` is
    /// computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "ScanSection")]
    pub scan: Option<ScanSection>,
    /// The basis set. An effective core potential that it has for an element is always used. The
    /// charge and multiplicity in `molecule` are those of the whole molecule, with all electrons.
    pub basis: BasisInput,
    /// Which symmetry of the molecule the calculation uses.
    #[serde(default)]
    pub symmetry: SymmetryInput,
    /// The most memory the large arrays of the calculation may take together, such as
    /// `[8, "GiB"]`. Without it, half of the physical memory of the computer, or of what the
    /// program may use of it if that is less, as in a job on a cluster.
    ///
    /// Points of a scan that run at the same time have equal shares of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "MemoryInput")]
    pub memory: Option<MemoryInput>,
    /// How the work is divided among the processors.
    #[serde(default)]
    pub parallel: ParallelInput,
    /// How the electron-repulsion integrals are held in memory.
    #[serde(default)]
    pub integrals: IntegralsInput,
    /// The method for the correlation energy, which is computed from the Hartree–Fock solution and
    /// added to its energy. Without it, the energy is that of Hartree–Fock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "CorrelationInput")]
    pub correlation: Option<CorrelationInput>,
    /// The parts of the molecule between which the interaction energy is computed, with the
    /// counterpoise correction. Each takes a calculation of its own, about as long as that of the
    /// molecule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "InteractionInput")]
    pub interaction: Option<InteractionInput>,
    /// Which results are written to the output file.
    #[serde(default)]
    pub output: OutputInput,
    /// The method and its settings.
    #[serde(flatten)]
    pub method: MethodInput,
}

/// The `scan` section of an input file: the geometries, and what a calculation takes over from the
/// points before it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[schemars(extend("unevaluatedProperties" = false))]
pub struct ScanSection {
    /// The coordinates and the grid of their variables.
    #[serde(flatten)]
    pub geometries: ScanInput,
    /// What the SCF iterations at each point start from.
    #[serde(default)]
    pub start: ScanStart,
    /// Which orbitals are occupied at each point.
    #[serde(default)]
    pub occupation: ScanOccupation,
}

/// The `start` entry of a scan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScanStart {
    /// The converged density of the previous point, which takes fewer iterations and tends to stay
    /// in the same electronic state. Where the scan jumps back to the start of a line, for example
    /// to the first distance at the next angle, it is the density of the first point of the
    /// previous line, if the atoms are closer to their positions there. Points whose Hartree–Fock
    /// iterations did not converge are passed over. The first point starts from `scf.guess`.
    #[default]
    PreviousPoint,
    /// The guess in `scf.guess` at every point, so that no point depends on another.
    Independent,
}

/// The `occupation` entry of a scan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScanOccupation {
    /// The orbitals of lowest energy at every point, or those given in `scf.occupation`. With
    /// `rohf` and `start: "previous_point"`, the orbitals with two electrons among them are those
    /// most similar to the ones at the point whose density is the start.
    #[default]
    Lowest,
    /// As many orbitals per symmetry species as at the point whose density is the start, so that
    /// the scan stays in one electronic configuration. It needs the same symmetry at every point,
    /// see `symmetry`, and `start: "previous_point"`. The first point has the orbitals of lowest
    /// energy, or those given in `scf.occupation`.
    PreviousPoint,
}

/// The `parallel` section of an input file: how the work is divided among the processors.
///
/// The electron-repulsion integrals, the Coulomb and exchange matrices of Hartree–Fock and the
/// extrapolation (DIIS) in its iterations, the transformation of the integrals to orbitals, MP2,
/// the iterations of CCSD, and the correction (T) use several threads, everything else one.
///
/// ```json5
/// {
///   threads: 12,
///   stages: { scf: { threads: 4 }, correlation: { threads: 6 } },  // the others have 12
/// }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ParallelInput {
    /// The number of threads. Without it, as many as can run at the same time on the processors
    /// that the program may use. Results for different numbers of threads may differ by rounding
    /// errors.
    ///
    /// Each of several processes that share the points of a scan has this many threads, so together
    /// they should have no more than the computer.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "NonZeroUsize")]
    pub threads: Option<NonZeroUsize>,
    /// How many points of a scan run at the same time. The threads are divided among them, and each
    /// has an equal share of the `memory`. Only for an input with a `scan`.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "SimultaneousPoints")]
    pub points: Option<SimultaneousPoints>,
    /// Limits for single stages of the calculation. Without it, each uses all threads.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "StagesInput")]
    pub stages: Option<StagesInput>,
}

/// The `stages` entry of the `parallel` section: what single stages of a calculation may use.
///
/// More threads can make a stage slower, above all if the molecule is small or if there are more
/// threads than processor cores. A stage that isn't given uses all threads. A limit for a stage
/// that the calculation doesn't have is ignored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct StagesInput {
    /// The electron-repulsion integrals: the exact ones, or their Cholesky decomposition or density
    /// fitting.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "StageInput")]
    pub electron_repulsion: Option<StageInput>,
    /// The iterations of Hartree–Fock and the analysis of its stability.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "StageInput")]
    pub scf: Option<StageInput>,
    /// The correlation energy without the correction (T): the transformation of the integrals to
    /// orbitals, MP2 and the iterations of CCSD.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "StageInput")]
    pub correlation: Option<StageInput>,
    /// The correction (T) of CCSD(T). Each thread needs memory of its own here.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "StageInput")]
    pub triples: Option<StageInput>,
}

/// What one of the [`StagesInput`] may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StageInput {
    /// The largest number of threads. If the calculation has fewer, for example because several
    /// points of a scan share them, the stage uses all of these.
    pub threads: NonZeroUsize,
}

/// The threads of each stage of a calculation, see [`StagesInput`].
#[derive(Clone, Debug)]
pub(crate) struct StageThreads {
    pub(crate) electron_repulsion: Threads,
    pub(crate) scf: Threads,
    pub(crate) correlation: Threads,
    pub(crate) triples: Threads,
}

impl StageThreads {
    /// Returns `threads` for the stages without a lower limit in `stages`. The others get threads
    /// of their own, which sleep during the other stages. Using only some of `threads` instead was
    /// measured to be up to 15 % slower than having no more threads than these.
    ///
    /// # Errors
    ///
    /// Returns a [`ThreadsError`] if the operating system refuses to start the threads.
    pub(crate) fn new(stages: &StagesInput, threads: &Threads) -> Result<Self, ThreadsError> {
        let mut started = vec![threads.clone()];
        let mut limited = |stage: Option<StageInput>| {
            let Some(StageInput { threads: most }) = stage.filter(|stage| stage.threads.get() < threads.n_threads()) else {
                return Ok(threads.clone());
            };
            if let Some(same) = started.iter().find(|started| started.n_threads() == most.get()) {
                return Ok(same.clone());
            }
            let own = Threads::new(most)?;
            started.push(own.clone());
            Ok(own)
        };
        Ok(Self {
            electron_repulsion: limited(stages.electron_repulsion)?,
            scf: limited(stages.scf)?,
            correlation: limited(stages.correlation)?,
            triples: limited(stages.triples)?,
        })
    }
}

/// The `points` entry of the `parallel` section: `"auto"` or a number.
///
/// Points that run at the same time are on different lines of the scan, because each point of a
/// line starts from the one before it. So there are never more than lines, and a scan of one
/// variable has one point at a time. With `start: "independent"`, every point is a line of its own.
/// There are never more than threads either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(transform = choice_by_type)]
pub enum SimultaneousPoints {
    /// As many as fit in the `memory` by a rough estimate, which is more often too high than too
    /// low. If points fail for lack of memory, give a smaller number.
    #[default]
    Auto,
    /// This number.
    #[serde(untagged)]
    Number(NonZeroUsize),
}

/// The `output` section of an input file: the optional parts of a
/// [`CalculationOutput`](crate::CalculationOutput).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct OutputInput {
    /// The basis set, basis functions, electrons and symmetry.
    pub system: bool,
    /// The label, energy and occupation of every orbital.
    pub orbitals: bool,
    /// The number of occupied orbitals per symmetry species.
    pub occupation_per_symmetry: bool,
    /// The electric dipole moment of the Hartree–Fock solution about the origin of the coordinates.
    /// Its error is proportional to the commutator that is left, so small moments need a tight
    /// `scf.convergence.commutator`.
    pub dipole: bool,
    /// The Mulliken and Löwdin charges of the atoms in the Hartree–Fock solution.
    pub charges: bool,
    /// The time each part of the calculation took.
    pub timings: bool,
    /// The kinetic, nuclear-attraction, Coulomb, exchange and nuclear-repulsion energies of the
    /// Hartree–Fock solution.
    pub energy_components: bool,
    /// The energy and convergence of every SCF iteration.
    pub history: bool,
}

impl Default for OutputInput {
    /// Returns everything but the energy components and the history.
    fn default() -> Self {
        Self {
            system: true,
            orbitals: true,
            occupation_per_symmetry: true,
            dipole: true,
            charges: true,
            timings: true,
            energy_components: false,
            history: false,
        }
    }
}

/// The `method` entry of an input file, with the section of its settings beside it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "method", rename_all = "snake_case")]
#[schemars(transform = sections_by_tag)]
pub enum MethodInput {
    /// Restricted Hartree–Fock of a closed-shell molecule.
    Rhf {
        /// The SCF settings.
        #[serde(default)]
        scf: ScfInput,
    },
    /// Unrestricted Hartree–Fock, with separate orbitals for the electrons of each spin, for
    /// molecules with unpaired electrons.
    Uhf {
        /// The SCF settings.
        #[serde(default)]
        scf: ScfInput<SpinOccupationInput>,
    },
    /// Restricted open-shell Hartree–Fock, with the same orbitals for both spins and all unpaired
    /// electrons of spin up, for molecules with unpaired electrons. Unlike the unrestricted
    /// solution, this one has a definite total spin.
    Rohf {
        /// The SCF settings.
        #[serde(default)]
        scf: ScfInput<SpinOccupationInput>,
    },
}

impl CalculationInput {
    /// Makes the molecule and its fragments occupy as many orbitals per symmetry species as in
    /// `solution`, one of the same method and fragments.
    pub(crate) fn keep_occupation(&mut self, solution: &Solution) {
        let has_form = self.method.set_occupation(Some(solution.occupation.clone()));
        assert!(has_form, "the solution is one of the same method");
        let fragments = self.interaction.iter_mut().flat_map(|interaction| &mut interaction.fragments);
        for (fragment, solution) in fragments.zip(&solution.fragments) {
            fragment.occupation = Some(solution.occupation.clone());
        }
    }
}

impl MethodInput {
    /// Sets the `occupation` in the settings, or removes it. Returns `false` without a change if it
    /// doesn't have the form for the method.
    pub(crate) fn set_occupation(&mut self, occupation: Option<OccupationPerSymmetry>) -> bool {
        match (self, occupation) {
            (Self::Rhf { scf }, None) => scf.occupation = None,
            (Self::Rhf { scf }, Some(OccupationPerSymmetry::ClosedShell(counts))) => scf.occupation = Some(counts),
            (Self::Uhf { scf } | Self::Rohf { scf }, None) => scf.occupation = None,
            (Self::Uhf { scf } | Self::Rohf { scf }, Some(OccupationPerSymmetry::PerSpin(counts))) => {
                scf.occupation = Some(counts);
            }
            (Self::Rhf { .. }, Some(OccupationPerSymmetry::PerSpin(_)))
            | (Self::Uhf { .. } | Self::Rohf { .. }, Some(OccupationPerSymmetry::ClosedShell(_))) => return false,
        }
        true
    }
}

/// The method of a [`ResolvedInput`], with its settings converted from the input.
#[derive(Clone, Debug, PartialEq)]
pub enum Method {
    /// Restricted Hartree–Fock.
    Rhf {
        /// The SCF settings.
        settings: ScfSettings,
        /// The overlap eigenvalues below which combinations of basis functions are dropped, see
        /// `qc_scf::ScfSystem::new`.
        overlap_threshold: f64,
        /// What is done about the stability of the solution, never [`StabilityInput::Follow`].
        stability: StabilityInput,
    },
    /// Unrestricted Hartree–Fock.
    Uhf {
        /// The SCF settings.
        settings: UhfSettings,
        /// As for restricted Hartree–Fock.
        overlap_threshold: f64,
        /// What is done about the stability of the solution.
        stability: StabilityInput,
    },
    /// Restricted open-shell Hartree–Fock.
    Rohf {
        /// The SCF settings.
        settings: RohfSettings,
        /// As for restricted Hartree–Fock.
        overlap_threshold: f64,
        /// What is done about the stability of the solution.
        stability: StabilityInput,
    },
}

impl Method {
    /// Returns the overlap eigenvalue below which combinations of basis functions are dropped.
    pub fn overlap_threshold(&self) -> f64 {
        match self {
            Self::Rhf { overlap_threshold, .. }
            | Self::Uhf { overlap_threshold, .. }
            | Self::Rohf { overlap_threshold, .. } => *overlap_threshold,
        }
    }
}

/// Error returned by [`CalculationInput::resolve`]. The message names the section at fault.
#[derive(Debug, Error)]
pub enum CalculationInputError {
    /// The `molecule` section is invalid or its file can't be read.
    #[error("`molecule`: {0}")]
    Molecule(#[from] MoleculeInputError),
    /// The `scan` section is invalid or its file can't be read.
    #[error("`scan`: {0}")]
    Scan(#[from] ScanInputError),
    /// Both `molecule` and `scan` place the atoms.
    #[error("`molecule`: with a `scan`, which places the atoms, only `charge` and `multiplicity` can be given")]
    GeometryWithScan,
    /// The scan is to keep the occupation of the previous point but not to start from it.
    #[error("`scan`: `occupation: \"previous_point\"` needs `start: \"previous_point\"`")]
    OccupationWithoutStart,
    /// Restricted Hartree–Fock is asked for a molecule with unpaired electrons.
    #[error(
        "`method`: \"rhf\" needs a singlet, but the multiplicity of the `molecule` is {multiplicity}; use \"uhf\" or \
         \"rohf\" for unpaired electrons"
    )]
    NotSinglet {
        /// The multiplicity of the molecule.
        multiplicity: u32,
    },
    /// Restricted Hartree–Fock is asked to follow instabilities, which lead to solutions with
    /// different orbitals for the two spins.
    #[error("`scf`: `stability: \"follow\"` needs the `method` \"uhf\" or \"rohf\"; \"rhf\" can only \"check\"")]
    FollowWithRhf,
    /// The `correlation` section is invalid.
    #[error("`correlation`: {0}")]
    Correlation(#[from] CorrelationInputError),
    /// The frozen core doesn't fit the atoms of the molecule.
    #[error("`correlation.frozen_core`: {0}")]
    FrozenCore(#[from] FrozenCoreError),
    /// The `interaction` section is invalid, or a fragment can't be computed.
    #[error("`interaction`: {0}")]
    Interaction(#[from] InteractionInputError),
    /// The `basis` section is invalid or its file can't be read.
    #[error("`basis`: {0}")]
    Basis(#[from] BasisInputError),
    /// The basis set doesn't fit the molecule, e.g. it has no functions for one of its elements.
    #[error("`basis`: {0}")]
    AoBasis(#[from] AoBasisError),
    /// The effective core potentials of the basis set leave a molecule that can't exist.
    #[error("`basis`: with the effective core potentials of the basis set, {0}")]
    CoreElectrons(MoleculeError),
    /// An effective core potential of the basis set has a term without integrals.
    #[error("`basis`: {0}")]
    CorePotential(#[from] UnsupportedLocalPower),
    /// The `integrals` section is invalid, or its auxiliary basis set doesn't fit the molecule.
    #[error("`integrals`: {0}")]
    Integrals(#[from] IntegralsInputError),
    /// The molecule doesn't have the given symmetry.
    #[error("`symmetry`: {0}")]
    Symmetry(#[from] SymmetryInputError),
    /// The `scf` section is invalid.
    #[error("`scf`: {0}")]
    Scf(#[from] ScfInputError),
    /// The `memory` entry is invalid.
    #[error("`memory`: {0}")]
    Memory(#[from] MemoryInputError),
    /// The number of points at the same time is given for a calculation of one geometry.
    #[error("`parallel`: `points` needs a `scan`")]
    PointsWithoutScan,
    /// The threads of the `parallel` section can't be started.
    #[error("`parallel`: {0}")]
    Threads(#[from] ThreadsError),
    /// No `memory` is given, and the size of the physical memory can't be found out.
    #[error("the size of the physical memory is unknown, so `memory` must be given, e.g. [8, \"GiB\"]")]
    UnknownPhysicalMemory,
}

/// What [`CalculationInput::resolve`] makes of an input.
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "a program holds one of these, so its size doesn't matter"
)]
pub enum ResolvedCalculation {
    /// The calculation of one geometry, from an input without `scan`.
    SinglePoint(ResolvedInput),
    /// The calculations of all geometries of a `scan`.
    Scan(ResolvedScan),
}

impl ResolvedCalculation {
    /// Returns the input with every default filled in, see [`ResolvedInput::input`].
    pub fn input(&self) -> &CalculationInput {
        match self {
            Self::SinglePoint(resolved) => resolved.input(),
            Self::Scan(resolved) => resolved.input(),
        }
    }
}

/// What a calculation may use of the computer. Clones share the same budget and threads.
#[derive(Clone, Debug)]
pub(crate) struct Resources {
    memory: MemoryBudget,
    threads: Threads,
    stages: StagesInput,
    stage_threads: StageThreads,
}

impl Resources {
    /// Returns resources with a budget of `memory_limit` bytes and `n_threads` threads, of which
    /// the `stages` may use as many as they say. The threads are started.
    ///
    /// # Errors
    ///
    /// Returns a [`ThreadsError`] if the operating system refuses to start them.
    fn new(memory_limit: usize, n_threads: NonZeroUsize, stages: StagesInput) -> Result<Self, ThreadsError> {
        let threads = Threads::new(n_threads)?;
        Ok(Self {
            memory: MemoryBudget::new(memory_limit),
            stage_threads: StageThreads::new(&stages, &threads)?,
            threads,
            stages,
        })
    }

    /// Returns the limit of the memory in bytes.
    pub(crate) fn memory_limit(&self) -> usize {
        self.memory.limit()
    }

    /// Returns the number of threads.
    pub(crate) fn n_threads(&self) -> usize {
        self.threads.n_threads()
    }

    /// Returns the same threads and as much memory, with a budget of its own.
    pub(crate) fn with_own_budget(&self) -> Self {
        Self {
            memory: MemoryBudget::new(self.memory.limit()),
            ..self.clone()
        }
    }

    /// Divides the memory and the number of threads into `n_parts` shares. Each has threads of its
    /// own, unless there is only one share.
    ///
    /// # Errors
    ///
    /// Returns a [`ThreadsError`] if the operating system refuses to start the threads.
    pub(crate) fn divide(&self, n_parts: NonZeroUsize) -> Result<Vec<Self>, ThreadsError> {
        let n_parts = n_parts.get();
        if n_parts == 1 {
            return Ok(vec![self.with_own_budget()]);
        }
        let n_threads = self.n_threads();
        (0..n_parts)
            .map(|part| {
                let share = n_threads / n_parts + usize::from(part < n_threads % n_parts);
                let share = NonZeroUsize::new(share).unwrap_or(NonZeroUsize::MIN);
                Self::new(self.memory.limit() / n_parts, share, self.stages)
            })
            .collect()
    }
}

/// The [`CalculationInput`] of one geometry with every default filled in, and the data built from
/// it.
#[derive(Debug)]
pub struct ResolvedInput {
    input: CalculationInput,
    molecule: Molecule,
    basis_set: BasisSet,
    ao_basis: AoBasis,
    core_potentials: CorePotentials,
    symmetry: Symmetry,
    integrals: Integrals<AoBasis>,
    correlation: Option<Correlation>,
    /// The parts of the molecule for the interaction energy, empty if the input asks for none.
    fragments: Vec<Fragment>,
    resources: Resources,
    method: Method,
}

impl CalculationInput {
    /// Returns the name of the first section in which `self` and `other` describe different
    /// results, or `None` if they give the same ones.
    ///
    /// Settings that decide only whether and how fast a calculation gets to its result are not
    /// compared: `memory`, `parallel`, `output`, and in `scf` the guess, the acceleration, the
    /// damping, the level shift, the number of iterations, and whether the stability is checked
    /// (but following instabilities changes the result); in `correlation` the DIIS history and the
    /// number of iterations. Compare resolved inputs, in which the hashes
    /// stand for the content of the files.
    pub fn difference(&self, other: &Self) -> Option<&'static str> {
        let (is_same_method, is_same_scf) = match (&self.method, &other.method) {
            (MethodInput::Rhf { scf }, MethodInput::Rhf { scf: other }) => (true, has_same_results(scf, other)),
            (MethodInput::Uhf { scf }, MethodInput::Uhf { scf: other })
            | (MethodInput::Rohf { scf }, MethodInput::Rohf { scf: other }) => (true, has_same_results(scf, other)),
            (MethodInput::Rhf { .. } | MethodInput::Uhf { .. } | MethodInput::Rohf { .. }, _) => (false, false),
        };
        let is_same_correlation = match (&self.correlation, &other.correlation) {
            (Some(correlation), Some(other)) => correlation.has_same_result(other),
            (None, None) => true,
            (Some(_), None) | (None, Some(_)) => false,
        };
        [
            ("molecule", self.molecule == other.molecule),
            ("scan", self.scan == other.scan),
            ("basis", self.basis == other.basis),
            ("symmetry", self.symmetry == other.symmetry),
            ("integrals", self.integrals == other.integrals),
            ("correlation", is_same_correlation),
            ("interaction", self.interaction == other.interaction),
            ("method", is_same_method),
            ("scf", is_same_scf),
        ]
        .into_iter()
        .find_map(|(section, is_equal)| (!is_equal).then_some(section))
    }

    /// Reads the files the input names, fills in every default and builds the molecule, its
    /// basis, the symmetry, the memory budget and the method's settings.
    ///
    /// Relative paths are resolved against `base_dir`, normally the directory of the input file.
    /// The SHA-256 of each file is recorded beside its path in the resolved input; a hash that is
    /// already given must match. Without `memory`, half of what the program can have is used, and
    /// without `parallel.threads`, all threads that the computer can run at the same time. They are
    /// started here. Nothing is computed beyond what the input needs to be checked: no integrals,
    /// no symmetry blocks.
    ///
    /// # Errors
    ///
    /// Returns a [`CalculationInputError`] for the first section that is invalid: inconsistent
    /// entries, a file that can't be read, has another hash or doesn't parse, a basis set without
    /// the molecule's elements, a symmetry plane the atoms don't lie in, a method that doesn't suit
    /// the multiplicity or the stability analysis asked for, a frozen core of elements that the
    /// molecule doesn't have, settings of an iterative correlation method for one without
    /// iterations, a variant of CCSD for a method that has only one, fragments that don't make up
    /// the molecule, invalid SCF settings or memory size, more threads than the operating system
    /// allows, or, without `memory`, an unknown physical memory size. In a scan, what is wrong with
    /// a geometry is an error only if no point can be computed; otherwise the output of that point
    /// says it.
    pub fn resolve(mut self, base_dir: &Path) -> Result<ResolvedCalculation, CalculationInputError> {
        // Hashes first, so that the files are checked against them when they are read.
        if let (Some(path), None) = (&self.molecule.xyz_file, &self.molecule.xyz_file_sha256) {
            let hash = file_sha256(&base_dir.join(path)).map_err(MoleculeInputError::from)?;
            self.molecule.xyz_file_sha256 = Some(hash);
        }
        if let (Some(path), None) = (&self.basis.file, &self.basis.file_sha256) {
            let hash = file_sha256(&base_dir.join(path)).map_err(BasisInputError::from)?;
            self.basis.file_sha256 = Some(hash);
        }
        self.integrals.fill_defaults(base_dir)?;
        if let Some(correlation) = &mut self.correlation {
            correlation.fill_defaults(&self.method)?;
        }
        let scan = match &mut self.scan {
            None if self.parallel.points.is_some() => return Err(CalculationInputError::PointsWithoutScan),
            None => None,
            Some(section) => {
                let MoleculeInput {
                    charge: _,
                    multiplicity: _,
                    unit: None,
                    atoms: None,
                    xyz_file: None,
                    xyz_file_sha256: None,
                } = self.molecule
                else {
                    return Err(CalculationInputError::GeometryWithScan);
                };
                if (section.start, section.occupation) == (ScanStart::Independent, ScanOccupation::PreviousPoint) {
                    return Err(CalculationInputError::OccupationWithoutStart);
                }
                section.geometries.fill_defaults(base_dir)?;
                self.parallel.points.get_or_insert_default();
                Some((section.geometries.to_scan(base_dir)?, section.start, section.occupation))
            }
        };
        let basis_set = self.basis.to_basis_set(base_dir)?;
        let integrals = self.integrals.to_integrals(base_dir, &basis_set)?;
        let memory = match self.memory {
            Some(memory) => memory,
            None => *self.memory.insert(default_memory()?),
        };
        let n_threads = *self.parallel.threads.get_or_insert_with(default_threads);
        let resources = Resources::new(memory.bytes()?, n_threads, self.parallel.stages.unwrap_or_default())?;

        Ok(match scan {
            None => ResolvedCalculation::SinglePoint(ResolvedInput::new(self, base_dir, basis_set, &integrals, resources)?),
            Some((scan, start, occupation)) => ResolvedCalculation::Scan(ResolvedScan::new(
                self, scan, start, occupation, basis_set, integrals, resources,
            )?),
        })
    }
}

/// Returns whether calculations with these `scf` sections have the same results, see
/// [`CalculationInput::difference`].
fn has_same_results<O: Clone + PartialEq>(scf: &ScfInput<O>, other: &ScfInput<O>) -> bool {
    let mut aligned = other.clone();
    aligned.guess = scf.guess;
    aligned.acceleration = scf.acceleration;
    aligned.diis_history = scf.diis_history;
    aligned.damping = scf.damping.clone();
    aligned.level_shift = scf.level_shift.clone();
    aligned.convergence.max_iterations = scf.convergence.max_iterations;
    if ![scf.stability, other.stability].contains(&StabilityInput::Follow) {
        aligned.stability = scf.stability;
    }
    *scf == aligned
}

/// Returns the default memory limit: half of the physical memory, or of what the control group of
/// the program may use if that is less, which is how clusters and containers limit the memory.
fn default_memory() -> Result<MemoryInput, CalculationInputError> {
    let mut system = System::new();
    system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
    let group_limit = sysinfo::get_current_pid().ok().and_then(|pid| {
        system.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), false, ProcessRefreshKind::nothing());
        Some(system.process(pid)?.cgroup_limits()?.total_memory)
    });
    match smaller_limit(system.total_memory(), group_limit) / 2 {
        0 => Err(CalculationInputError::UnknownPhysicalMemory),
        bytes => Ok(MemoryInput::from_bytes(bytes)),
    }
}

/// Returns the smaller of the two sizes in bytes that is known. Unknown ones are 0 or `None`.
fn smaller_limit(physical: u64, group_limit: Option<u64>) -> u64 {
    match (physical, group_limit) {
        (physical, None | Some(0)) => physical,
        (0, Some(limit)) => limit,
        (physical, Some(limit)) => physical.min(limit),
    }
}

/// Returns the number of threads that can run at the same time on the processors that the program
/// may use, or 1 if it is unknown.
fn default_threads() -> NonZeroUsize {
    std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
}

impl ResolvedInput {
    /// Builds the molecule of `input`, an input without `scan` whose defaults are filled in, its
    /// basis functions and effective core potentials, its symmetry and the settings of the method.
    pub(crate) fn new(
        input: CalculationInput,
        base_dir: &Path,
        basis_set: BasisSet,
        integrals: &Integrals<BasisSet>,
        resources: Resources,
    ) -> Result<Self, CalculationInputError> {
        let molecule = input
            .molecule
            .to_molecule(base_dir)?
            .with_core_electrons(|element| basis_set.core_electrons(element))
            .map_err(CalculationInputError::CoreElectrons)?;
        if let (MethodInput::Rhf { .. }, multiplicity @ 2..) = (&input.method, molecule.multiplicity()) {
            return Err(CalculationInputError::NotSinglet { multiplicity });
        }
        if matches!(&input.method, MethodInput::Rhf { scf } if scf.stability == StabilityInput::Follow) {
            return Err(CalculationInputError::FollowWithRhf);
        }
        let correlation = match &input.correlation {
            Some(correlation) => {
                correlation.frozen_core.selection().n_orbitals(molecule.atoms())?;
                Some(correlation.to_correlation()?)
            }
            None => None,
        };
        let mut fragments = match &input.interaction {
            Some(interaction) => interaction.to_fragments(&input, &molecule, &basis_set, integrals, &resources)?,
            None => Vec::new(),
        };
        let ao_basis = basis_set.ao_basis(&molecule)?;
        let core_potentials = CorePotentials::new(&molecule, |element| basis_set.core_potential(element))?;
        let integrals = integrals.on_molecule(&molecule)?;
        let mut symmetry = input.symmetry.to_symmetry(&molecule, &ao_basis)?;
        if let (Integrals::Cholesky { .. }, false) = (&integrals, fragments.is_empty()) {
            let of_fragments = fragments.iter_mut().map(|fragment| &mut fragment.calculation.symmetry);
            equalize(&mut of_fragments.chain([&mut symmetry]).collect::<Vec<_>>());
        }
        let method = match &input.method {
            MethodInput::Rhf { scf } => Method::Rhf {
                settings: scf.to_settings()?,
                overlap_threshold: scf.overlap_threshold,
                stability: scf.stability,
            },
            MethodInput::Uhf { scf } => Method::Uhf {
                settings: scf.to_settings()?,
                overlap_threshold: scf.overlap_threshold,
                stability: scf.stability,
            },
            MethodInput::Rohf { scf } => Method::Rohf {
                settings: scf.to_settings()?,
                overlap_threshold: scf.overlap_threshold,
                stability: scf.stability,
            },
        };

        Ok(Self {
            input,
            molecule,
            basis_set,
            ao_basis,
            core_potentials,
            symmetry,
            integrals,
            correlation,
            fragments,
            resources,
            method,
        })
    }

    /// Makes the SCF iterations start from the density of `solution`, one in the same basis
    /// functions at other positions, whatever guess the input has, and those of the fragments from
    /// their own.
    pub(crate) fn start_from(&mut self, solution: &Solution) {
        for (fragment, solution) in self.fragments.iter_mut().zip(&solution.fragments) {
            fragment.calculation.start_from(solution);
        }
        let density = solution.density.clone();
        match &mut self.method {
            Method::Rhf { settings, .. } => settings.guess = Guess::Density(density),
            Method::Uhf { settings, .. } | Method::Rohf { settings, .. } => settings.guess = Guess::Density(density),
        }
    }

    /// Returns the input with every default filled in: the memory limit, the settings of the
    /// method and the hash of every file. Run again from the same directory, it gives the same
    /// calculation.
    pub fn input(&self) -> &CalculationInput {
        &self.input
    }

    /// Returns the molecule, in bohr, without the electrons that effective core potentials replace.
    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }

    /// Returns the basis set the basis functions come from.
    pub fn basis_set(&self) -> &BasisSet {
        &self.basis_set
    }

    /// Returns the basis functions on the atoms of the molecule.
    pub fn ao_basis(&self) -> &AoBasis {
        &self.ao_basis
    }

    /// Returns the effective core potentials of the atoms, those of the basis set.
    pub fn core_potentials(&self) -> &CorePotentials {
        &self.core_potentials
    }

    /// Returns the symmetry the calculation uses.
    pub fn symmetry(&self) -> &Symmetry {
        &self.symmetry
    }

    /// Returns the electron-repulsion integrals to compute.
    pub(crate) fn integrals(&self) -> &Integrals<AoBasis> {
        &self.integrals
    }

    /// Returns the correlation energy to compute, if any.
    pub(crate) fn correlation(&self) -> Option<&Correlation> {
        self.correlation.as_ref()
    }

    /// Returns the parts of the molecule for the interaction energy, if any.
    pub(crate) fn fragments(&self) -> &[Fragment] {
        &self.fragments
    }

    /// Returns the memory budget the large arrays of the calculation are reserved from.
    pub fn memory(&self) -> &MemoryBudget {
        &self.resources.memory
    }

    /// Returns the threads that share the work of the calculation.
    pub fn threads(&self) -> &Threads {
        &self.resources.threads
    }

    /// Returns the threads of each stage, [`threads`](Self::threads) unless the stage has a lower
    /// limit.
    pub(crate) fn stage_threads(&self) -> &StageThreads {
        &self.resources.stage_threads
    }

    /// Returns the method and its settings.
    pub fn method(&self) -> &Method {
        &self.method
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;

    use qc_basis::input::BasisInputError;
    use qc_utils::file_hash::FileHashError;
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };
    use qc_utils::memory::MemoryUnit;
    use serde_json::json;

    use super::*;
    use crate::IntegralStorage;

    /// SHA-256 of `qc_molecule/test_data/h2o.xyz` and `qc_basis/test_data/cc-pvdz_h_o.json`,
    /// from `sha256sum`.
    const H2O_XYZ_SHA256: &str = "593a2158206f3ec1df0c254a3c5f0fdf68cb46d52df52b478f33df2b2f1323ad";
    const CC_PVDZ_SHA256: &str = "68172d5bf4d4839b93c18792868be67b2c38ede0ce702150868ae9134957bb3b";

    /// The `crates` directory, so that inputs can name the test data of other crates.
    pub(crate) fn crates_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned()
    }

    /// Water in cc-pVDZ from files, with `extra` entries added at the top level.
    pub(crate) fn water_input(extra: &str) -> String {
        format!(
            "{{ molecule: {{ charge: 0, multiplicity: 1, xyz_file: 'qc_molecule/test_data/h2o.xyz' }},
                basis: {{ file: 'qc_basis/test_data/cc-pvdz_h_o.json' }}, method: 'rhf', {extra} }}"
        )
    }

    pub(crate) fn parse(json5_text: &str) -> Result<CalculationInput, InputError> {
        deserialize_validated(json5::from_str(json5_text).unwrap())
    }

    /// Resolves an input without a scan.
    pub(crate) fn resolve_single_point(
        input: CalculationInput,
        base_dir: &Path,
    ) -> Result<ResolvedInput, CalculationInputError> {
        match input.resolve(base_dir)? {
            ResolvedCalculation::SinglePoint(resolved) => Ok(resolved),
            ResolvedCalculation::Scan(_) => panic!("the input has a scan"),
        }
    }

    fn resolve(json5_text: &str) -> Result<ResolvedInput, CalculationInputError> {
        resolve_single_point(parse(json5_text).unwrap(), &crates_dir())
    }

    /// Sorted paths of all schema violations of `json5_text`.
    pub(crate) fn violation_paths(json5_text: &str) -> Vec<String> {
        match parse(json5_text) {
            Err(InputError::Schema(violations)) => {
                let mut paths: Vec<String> = violations.into_iter().map(|v| v.path).collect();
                paths.sort_unstable();
                paths
            }
            other => panic!("expected schema violations, got {other:?}"),
        }
    }

    #[test]
    fn test_smaller_limit() {
        for (physical, group_limit, expected) in [
            (100, None, 100),
            (100, Some(40), 40),
            (100, Some(u64::MAX), 100),
            (100, Some(0), 100),
            (0, Some(40), 40),
            (0, None, 0),
        ] {
            assert_eq!(smaller_limit(physical, group_limit), expected, "{physical}, {group_limit:?}");
        }
    }

    #[test]
    fn test_simultaneous_points() {
        let points = |value: &str| parse(&water_input(&format!("parallel: {{ points: {value} }}")));
        for (text, expected, written) in [
            ("'auto'", SimultaneousPoints::Auto, json!("auto")),
            ("3", SimultaneousPoints::Number(NonZeroUsize::new(3).unwrap()), json!(3)),
        ] {
            let parallel = points(text).unwrap().parallel;
            assert_eq!(parallel.points, Some(expected));
            assert_eq!(serde_json::to_value(parallel).unwrap(), json!({ "points": written }));
        }
        for text in ["0", "1.5", "'all'", "{}"] {
            let violations = violation_paths(&water_input(&format!("parallel: {{ points: {text} }}")));
            assert!(
                violations.iter().all(|path| path == "parallel.points"),
                "{text}: {violations:?}"
            );
        }
        // One geometry has no points.
        let error = resolve(&water_input("parallel: { points: 2 }")).unwrap_err();
        assert!(matches!(error, CalculationInputError::PointsWithoutScan), "{error:?}");
    }

    fn stage_numbers(threads: &StageThreads) -> [usize; 4] {
        [
            &threads.electron_repulsion,
            &threads.scf,
            &threads.correlation,
            &threads.triples,
        ]
        .map(Threads::n_threads)
    }

    #[test]
    fn test_threads_of_stages() {
        let numbers = |parallel: &str| {
            let resolved = resolve(&water_input(&format!("parallel: {{ {parallel} }}"))).unwrap();
            stage_numbers(resolved.stage_threads())
        };
        assert_eq!(numbers("threads: 4"), [4; 4]);
        assert_eq!(numbers("threads: 4, stages: {}"), [4; 4]);
        let each = "electron_repulsion: { threads: 5 }, scf: { threads: 1 }, correlation: { threads: 2 }, \
                    triples: { threads: 3 }";
        assert_eq!(numbers(&format!("threads: 4, stages: {{ {each} }}")), [4, 1, 2, 3]);
        assert_eq!(numbers("threads: 4, stages: { scf: { threads: 2 } }"), [4, 2, 4, 4]);

        // Written as given, without the stages that have no limit.
        let stages = json!({ "scf": { "threads": 2 } });
        let input = parse(&water_input(&format!("parallel: {{ stages: {stages} }}"))).unwrap();
        assert_eq!(serde_json::to_value(input.parallel).unwrap(), json!({ "stages": stages }));

        for (stages, path) in [
            ("{ scf: { threads: 0 } }", "parallel.stages.scf.threads"),
            ("{ scf: {} }", "parallel.stages.scf"),
            ("{ scf: 2 }", "parallel.stages.scf"),
            ("{ mp2: { threads: 2 } }", "parallel.stages"),
        ] {
            let paths = violation_paths(&water_input(&format!("parallel: {{ stages: {stages} }}")));
            assert_eq!(paths, [path], "{stages}");
        }
    }

    #[test]
    fn test_divided_resources() {
        let number = |n| NonZeroUsize::new(n).unwrap();
        let stages = StagesInput {
            scf: Some(StageInput { threads: number(2) }),
            ..StagesInput::default()
        };
        let resources = Resources::new(1000, number(5), stages).unwrap();
        let shares = |n: usize| -> Vec<(usize, usize)> {
            let parts = resources.divide(NonZeroUsize::new(n).unwrap()).unwrap();
            parts.iter().map(|part| (part.memory_limit(), part.n_threads())).collect()
        };
        assert_eq!(shares(1), [(1000, 5)]);
        assert_eq!(shares(3), [(333, 2), (333, 2), (333, 1)]);
        assert_eq!(shares(5), [(200, 1); 5]);
        // The limit of a stage is that of each part.
        let parts = resources.divide(number(2)).unwrap();
        let stages: Vec<_> = parts.iter().map(|part| stage_numbers(&part.stage_threads)).collect();
        assert_eq!(stages, [[3, 2, 3, 3], [2; 4]]);
        assert_eq!(stage_numbers(&resources.with_own_budget().stage_threads), [5, 2, 5, 5]);
    }

    #[test]
    fn test_defaults_are_filled_in() {
        let resolved = resolve(&water_input("")).unwrap();
        let input = resolved.input();

        assert_eq!(input.molecule.xyz_file_sha256.as_deref(), Some(H2O_XYZ_SHA256));
        assert_eq!(input.basis.file_sha256.as_deref(), Some(CC_PVDZ_SHA256));
        assert_eq!(input.symmetry, SymmetryInput::Detect);
        assert_eq!(input.integrals.storage, IntegralStorage::Exact);
        assert_eq!(input.integrals.schwarz_threshold, Some(1e-12));
        assert_eq!(input.output, OutputInput::default());
        assert_eq!(input.correlation, None);
        assert_eq!(
            input.method,
            MethodInput::Rhf {
                scf: ScfInput::default()
            }
        );

        let mut system = System::new();
        system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        let half = system.total_memory() / 2;
        assert_eq!(input.memory, Some(MemoryInput::from_bytes(half)));
        assert_eq!(resolved.memory().limit() as u64, half);
        let n_threads = std::thread::available_parallelism().unwrap();
        assert_eq!(input.parallel.threads, Some(n_threads));
        assert_eq!(resolved.threads().n_threads(), n_threads.get());

        assert_eq!(resolved.molecule().atoms().len(), 3);
        assert_eq!(resolved.ao_basis().n_functions(), 24);
        assert!(matches!(resolved.symmetry(), Symmetry::Planar(_)));
        assert_eq!(
            resolved.method(),
            &Method::Rhf {
                settings: <ScfInput>::default().to_settings().unwrap(),
                overlap_threshold: 1e-8,
                stability: StabilityInput::None,
            }
        );
    }

    #[test]
    fn test_resolved_input_resolves_to_itself() {
        let text = water_input(
            "symmetry: 'none', memory: [1.5, 'GiB'], parallel: { threads: 3 }, scf: { guess: 'core' },
             correlation: { method: 'ccsd', frozen_core: { O: 1 }, convergence: { energy: [1e-8, 'eV'] } }",
        );
        let first = resolve(&text).unwrap();
        assert_eq!(first.memory().limit(), 3 << 29);
        assert_eq!(first.threads().n_threads(), 3);

        let value = serde_json::to_value(first.input()).unwrap();
        let second: CalculationInput = deserialize_validated(value).unwrap();
        let second = resolve_single_point(second, &crates_dir()).unwrap();

        assert_eq!(second.input(), first.input());
        assert_eq!(second.molecule(), first.molecule());
        assert_eq!(second.ao_basis(), first.ao_basis());
        assert_eq!(second.symmetry(), &Symmetry::None);
        assert_eq!(second.method(), first.method());
        assert_eq!(second.memory().limit(), first.memory().limit());
        assert_eq!(second.threads().n_threads(), 3);
    }

    #[test]
    fn test_core_potentials() {
        let text = "{ molecule: { charge: 1, multiplicity: 1, unit: 'bohr', atoms: [
                { element: 'Rb', position: [0, 0, 0] },
                { element: 'He', position: [0, 0, 6] },
                { element: 'Rb', position: [0, 0, 9], ghost: true } ] },
            basis: { file: 'qc_basis/test_data/def2-svp_he_rb.json' }, method: 'rhf' }";
        let first = resolve(text).unwrap();
        let core_electrons: Vec<_> = first.molecule().atoms().iter().map(|atom| atom.core_electrons).collect();
        assert_eq!(core_electrons, [28, 0, 0]);
        // Rb⁺ has 36 electrons, He 2.
        assert_eq!(first.molecule().n_electrons(), 38 - 28);
        assert!(!first.core_potentials().is_empty());
        assert!(first.core_potentials().fit(first.molecule()));

        // The input keeps the molecule with all electrons.
        let value = serde_json::to_value(first.input()).unwrap();
        let second = resolve_single_point(deserialize_validated(value).unwrap(), &crates_dir()).unwrap();
        assert_eq!(second.molecule(), first.molecule());
        assert_eq!(second.core_potentials(), first.core_potentials());

        assert!(resolve(&water_input("")).unwrap().core_potentials().is_empty());
    }

    #[test]
    fn test_core_potential_errors() {
        // One s shell and a potential whose local part has the term c r^(n − 2) exp(−ζ r²).
        let input = |element: &str, charge: i32, core_electrons: u32, n: u32| {
            let input = format!(
                "{{ molecule: {{ charge: {charge}, multiplicity: 1, unit: 'bohr', atoms: [{{ element: '{element}', position: [0, 0, 0] }}] }},
                    basis: {{ elements: {{ {element}: {{
                        electron_shells: [{{ function_type: 'gto', angular_momentum: [0], exponents: [0.5], coefficients: [[1]] }}],
                        ecp_electrons: {core_electrons},
                        ecp_potentials: [{{ ecp_type: 'scalar_ecp', angular_momentum: [1], r_exponents: [{n}],
                            gaussian_exponents: [1.5], coefficients: [[2]] }}] }} }} }},
                    method: 'rhf' }}"
            );
            resolve(&input)
        };
        assert_eq!(input("Be", 0, 2, 2).unwrap().molecule().n_electrons(), 2);

        let error = input("Be", 0, 2, 3).unwrap_err();
        assert!(
            matches!(
                error,
                CalculationInputError::CorePotential(UnsupportedLocalPower { power: 1 })
            ),
            "{error:?}"
        );
        assert!(error.to_string().starts_with("`basis`: "), "{error}");

        // Without its core electrons the atom has less charge than the molecule needs.
        let error = input("Be", 4, 2, 2).unwrap_err();
        assert!(
            matches!(
                error,
                CalculationInputError::CoreElectrons(MoleculeError::ChargeTooLarge {
                    charge: 4,
                    nuclear_charge: 2
                })
            ),
            "{error:?}"
        );
        assert!(error.to_string().starts_with("`basis`: "), "{error}");
    }

    #[test]
    fn test_schema_violations_keep_their_paths() {
        let paths = violation_paths(&water_input(
            "colour: 'red', memory: [8, 'GB'], integrals: { schwarz_threshold: -1 },
             output: { history: 1 },
             scf: { convergence: { energy: [-1e-10, 'Hartree'] } }",
        ));
        assert_eq!(
            paths,
            [
                "(root)",
                "integrals.schwarz_threshold",
                "memory.1",
                "output.history",
                "scf.convergence.energy.0"
            ]
        );

        assert_eq!(
            violation_paths(&water_input("").replace("multiplicity: 1", "multiplicity: 0")),
            ["molecule.multiplicity"]
        );
        assert_eq!(violation_paths(&water_input("").replace("'rhf'", "'ccsd'")), ["method"]);
        for (entries, path) in [
            ("frozen_core: 'standard'", "correlation"),
            ("method: 'mp3'", "correlation.method"),
            ("method: 'ccsd_t'", "correlation.method"),
            ("method: 'mp2', scf: {}", "correlation"),
            ("method: 'mp2', frozen_core: 'small'", "correlation.frozen_core"),
            ("method: 'mp2', frozen_core: { Xx: 1 }", "correlation.frozen_core"),
            ("method: 'mp2', frozen_core: { O: -1 }", "correlation.frozen_core.O"),
            ("method: 'mp2', core_separation: 'none'", "correlation.core_separation"),
            ("method: 'ccsd', diis_history: -1", "correlation.diis_history"),
            ("method: 'ccsd', variant: 'rccsd'", "correlation.variant"),
            (
                "method: 'ccsd', convergence: { amplitudes: 0 }",
                "correlation.convergence.amplitudes",
            ),
            (
                "method: 'ccsd', convergence: { energy: 1e-9 }",
                "correlation.convergence.energy",
            ),
            (
                "method: 'ccsd', convergence: { energy: [0, 'Hartree'] }",
                "correlation.convergence.energy.0",
            ),
            (
                "method: 'ccsd', convergence: { max_iterations: 0 }",
                "correlation.convergence.max_iterations",
            ),
            ("method: 'ccsd', convergence: { commutator: 1 }", "correlation.convergence"),
        ] {
            let input = water_input(&format!("correlation: {{ {entries} }}"));
            assert_eq!(violation_paths(&input), [path], "{entries}");
        }
        assert_eq!(violation_paths(&water_input("").replace("method: 'rhf',", "")), ["(root)"]);
    }

    #[test]
    fn test_resolve_errors() {
        // The atoms of `h2o.xyz` are in the yz plane.
        assert!(resolve(&water_input("symmetry: { plane: 'yz' }")).is_ok());
        let error = resolve(&water_input("symmetry: { plane: 'xy' }")).unwrap_err();
        assert!(matches!(error, CalculationInputError::Symmetry(_)), "{error:?}");
        assert_eq!(violation_paths(&water_input("symmetry: { plane: 'z' }")), ["symmetry.plane"]);

        let wrong_hash = "0".repeat(64);
        let error = resolve(&water_input("").replace("h2o.xyz'", &format!("h2o.xyz', xyz_file_sha256: '{wrong_hash}'")))
            .unwrap_err();
        assert!(
            matches!(
                error,
                CalculationInputError::Molecule(MoleculeInputError::FileHash(FileHashError::Mismatch { .. }))
            ),
            "{error:?}"
        );
        assert!(error.to_string().starts_with("`molecule`: `"), "{error}");

        let error = resolve(&water_input("").replace("cc-pvdz_h_o", "missing")).unwrap_err();
        assert!(
            matches!(
                error,
                CalculationInputError::Basis(BasisInputError::FileHash(FileHashError::Read { .. }))
            ),
            "{error:?}"
        );

        let nitrogen = water_input("").replace(
            "xyz_file: 'qc_molecule/test_data/h2o.xyz'",
            "unit: 'bohr', atoms: [{ element: 'N', position: [0, 0, 0] }, { element: 'N', position: [0, 0, 2.07] }]",
        );
        assert!(matches!(
            resolve(&nitrogen).unwrap_err(),
            CalculationInputError::AoBasis(AoBasisError::Element { atom: 0, .. })
        ));

        let error = resolve(&water_input(
            "scf: { damping: { factor: 0.5, until_iteration: 3, while_commutator_above: [0.1, 'Hartree'] } }",
        ))
        .unwrap_err();
        assert!(matches!(error, CalculationInputError::Scf(ScfInputError::TwoConditions(_))));

        // The method doesn't suit the spin.
        let triplet = water_input("").replace("multiplicity: 1", "multiplicity: 3");
        let error = resolve(&triplet).unwrap_err();
        assert!(
            matches!(error, CalculationInputError::NotSinglet { multiplicity: 3 }),
            "{error:?}"
        );
        assert!(resolve(&triplet.replace("'rhf'", "'uhf'")).is_ok());
        assert!(resolve(&triplet.replace("'rhf'", "'rohf'")).is_ok());
        let scan = "{ molecule: { charge: 0, multiplicity: 3 }, method: 'uhf',
            basis: { file: 'qc_basis/test_data/cc-pvdz_h_he.json' },
            scan: { coordinates: 'diatomic', atoms: ['H', 'H'],
                grid: { type: 'points', name: 'R', values: [1.4], unit: 'bohr' } } }";
        assert!(parse(scan).unwrap().resolve(&crates_dir()).is_ok());
        let error = parse(&scan.replace("'uhf'", "'rhf'"))
            .unwrap()
            .resolve(&crates_dir())
            .unwrap_err();
        assert!(
            matches!(error, CalculationInputError::NotSinglet { multiplicity: 3 }),
            "{error:?}"
        );

        let correlated = |entries: &str| water_input(&format!("correlation: {{ method: 'mp2', {entries} }}"));
        for method in ["'rhf'", "'uhf'", "'rohf'"] {
            assert!(resolve(&correlated("frozen_core: 'standard'").replace("'rhf'", method)).is_ok());
        }
        assert!(resolve(&correlated("frozen_core: { O: 1 }")).is_ok());
        let error = resolve(&correlated("frozen_core: { O: 1, N: 1 }")).unwrap_err();
        assert!(
            matches!(
                error,
                CalculationInputError::FrozenCore(FrozenCoreError::ElementNotInMolecule { .. })
            ),
            "{error:?}"
        );
        assert_eq!(
            error.to_string(),
            "`correlation.frozen_core`: frozen orbitals are given for N, which is not in the molecule"
        );

        for entry in ["convergence: {}", "diis_history: 8", "variant: 'rohf_rccsd'"] {
            let error = resolve(&correlated(entry)).unwrap_err();
            let name = entry.split(':').next().unwrap();
            assert_eq!(
                error.to_string(),
                format!("`correlation`: `{name}` has no effect with `method: \"mp2\"`, only with \"ccsd\" and \"ccsd(t)\"")
            );
            let ccsd = correlated(entry).replace("'mp2'", "'ccsd'");
            assert!(resolve(&ccsd.replace("'rhf'", "'rohf'")).is_ok());
            for method in ["'rhf'", "'uhf'"] {
                let result = resolve(&ccsd.replace("'rhf'", method));
                if name != "variant" {
                    assert!(result.is_ok(), "{entry}, {method}");
                    continue;
                }
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "`correlation`: `variant` has no effect with the Hartree–Fock `method` of this input, only with \"rohf\""
                );
            }
        }

        let triples = correlated("frozen_core: 'standard'").replace("'mp2'", "'ccsd(t)'");
        for method in ["'rhf'", "'uhf'", "'rohf'"] {
            assert!(resolve(&triples.replace("'rhf'", method)).is_ok(), "{method}");
        }

        let follow = water_input("scf: { stability: 'follow' }");
        let error = resolve(&follow).unwrap_err();
        assert!(matches!(error, CalculationInputError::FollowWithRhf), "{error:?}");

        let error = resolve(&water_input("symmetry: 'angular_momentum'")).unwrap_err();
        assert_eq!(
            error.to_string(),
            "`symmetry`: \"angular_momentum\" needs a linear molecule, but the atoms are not all on one line"
        );
        for method in ["'uhf'", "'rohf'"] {
            assert!(resolve(&follow.replace("'rhf'", method)).is_ok());
        }

        let mut input = parse(&water_input("")).unwrap();
        input.memory = Some(MemoryInput(0.0, MemoryUnit::GiB));
        assert!(matches!(
            input.resolve(&crates_dir()).unwrap_err(),
            CalculationInputError::Memory(MemoryInputError::NotPositive(_))
        ));
    }

    #[test]
    fn test_difference() {
        let water = parse(&water_input("")).unwrap();
        for extra in [
            "memory: [1, 'GiB'], parallel: { threads: 2 }, output: { history: true }",
            "scf: { guess: 'core', diis_history: 5, damping: { factor: 0.5 }, level_shift: { shift: [0.3, 'Hartree'] },
                convergence: { max_iterations: 7 } }",
            "scf: { acceleration: 'none' }",
            "scf: { stability: 'check' }",
        ] {
            assert_eq!(water.difference(&parse(&water_input(extra)).unwrap()), None, "{extra}");
        }
        for (extra, section) in [
            ("symmetry: 'none'", "symmetry"),
            ("integrals: { schwarz_threshold: 0 }", "integrals"),
            ("correlation: { method: 'mp2' }", "correlation"),
            ("scf: { overlap_threshold: 1e-6 }", "scf"),
            ("scf: { occupation: { a: 5 } }", "scf"),
            ("scf: { convergence: { energy: [1e-8, 'Hartree'] } }", "scf"),
        ] {
            let other = parse(&water_input(extra)).unwrap();
            assert_eq!(water.difference(&other), Some(section), "{extra}");
        }
        let ccsd = |entries: &str| parse(&water_input(&format!("correlation: {{ method: 'ccsd', {entries} }}"))).unwrap();
        let default = ccsd("diis_history: 8, convergence: {}");
        let aided = ccsd("diis_history: 5, convergence: { max_iterations: 7 }");
        assert_eq!(default.difference(&aided), None);
        for other in [
            ccsd("diis_history: 8, convergence: { amplitudes: 1e-6 }"),
            ccsd("diis_history: 8, convergence: {}, frozen_core: 'standard'"),
            parse(&water_input("correlation: { method: 'mp2' }")).unwrap(),
            parse(&water_input(
                "correlation: { method: 'ccsd(t)', diis_history: 8, convergence: {} }",
            ))
            .unwrap(),
            water.clone(),
        ] {
            assert_eq!(default.difference(&other), Some("correlation"));
        }
        let unrestricted = |extra: &str| parse(&water_input(extra).replace("'rhf'", "'uhf'")).unwrap();
        let uhf = unrestricted("");
        assert_eq!(water.difference(&uhf), Some("method"));
        assert_eq!(uhf.difference(&unrestricted("scf: { guess: 'core' }")), None);
        let follow = unrestricted("scf: { stability: 'follow' }");
        assert_eq!(uhf.difference(&follow), Some("scf"));
        assert_eq!(follow.difference(&unrestricted("scf: { stability: 'check' }")), Some("scf"));
        let occupied = unrestricted("scf: { occupation: { alpha: { a: 5 }, beta: { a: 5 } } }");
        assert_eq!(uhf.difference(&occupied), Some("scf"));
        let restricted_open = |extra: &str| parse(&water_input(extra).replace("'rhf'", "'rohf'")).unwrap();
        let rohf = restricted_open("");
        for other in [&water, &uhf] {
            assert_eq!(rohf.difference(other), Some("method"));
            assert_eq!(other.difference(&rohf), Some("method"));
        }
        assert_eq!(rohf.difference(&restricted_open("scf: { guess: 'core' }")), None);
        let open_shell_ccsd = |variant: &str| restricted_open(&format!("correlation: {{ method: 'ccsd', {variant} }}"));
        let (unnamed, uccsd, rccsd) = (
            // As recorded before there were several variants.
            open_shell_ccsd(""),
            open_shell_ccsd("variant: 'rohf_uccsd'"),
            open_shell_ccsd("variant: 'rohf_rccsd'"),
        );
        assert_eq!(unnamed.difference(&uccsd), None);
        assert_eq!(uccsd.difference(&unnamed), None);
        for other in [&unnamed, &uccsd] {
            assert_eq!(rccsd.difference(other), Some("correlation"));
            assert_eq!(other.difference(&rccsd), Some("correlation"));
        }
        assert_eq!(rccsd.difference(&rccsd), None);
        assert_eq!(rohf.difference(&restricted_open("scf: { stability: 'check' }")), None);
        let follow = restricted_open("scf: { stability: 'follow' }");
        assert_eq!(rohf.difference(&follow), Some("scf"));
        let charged = parse(&water_input("").replace("charge: 0", "charge: 2")).unwrap();
        assert_eq!(water.difference(&charged), Some("molecule"));
        let other_basis = parse(&water_input("").replace("cc-pvdz_h_o", "sto-3g_h_o")).unwrap();
        assert_eq!(water.difference(&other_basis), Some("basis"));
    }

    #[test]
    fn test_method_selects_its_section() {
        let schema = serde_json::to_value(schemars::schema_for!(CalculationInput)).unwrap();
        assert_eq!(schema["properties"]["method"]["oneOf"][0]["const"], "rhf");
        assert_eq!(schema["properties"]["method"]["oneOf"][1]["const"], "uhf");
        assert_eq!(schema["properties"]["method"]["oneOf"][2]["const"], "rohf");
        // The form of the occupation depends on the method.
        let (flat, per_spin) = (
            "scf: { occupation: { a: 5 } }",
            "scf: { occupation: { alpha: { a: 5 }, beta: { a: 5 } } }",
        );
        assert!(parse(&water_input(flat)).is_ok());
        for method in ["'uhf'", "'rohf'"] {
            let open_shell = |extra: &str| water_input(extra).replace("'rhf'", method);
            assert!(parse(&open_shell(per_spin)).is_ok(), "{method}");
            let paths = violation_paths(&open_shell(flat));
            assert!(
                !paths.is_empty() && paths.iter().all(|path| path == "scf.occupation"),
                "{method}"
            );
        }
        assert_eq!(
            violation_paths(&water_input(per_spin)),
            ["scf.occupation.alpha", "scf.occupation.beta"]
        );
        assert_eq!(schema["unevaluatedProperties"], false);
    }
}
