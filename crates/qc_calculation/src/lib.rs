//! A calculation as a whole: its input file, the data resolved from it, and what it reports.
//!
//! An input file is one [`CalculationInput`]: the sections of the other crates (`molecule`,
//! `basis`, `symmetry`, `memory`, `scf`) plus `parallel`, `integrals`, `correlation`, `interaction`
//! and the `method`. Every entry not required has a default. [`CalculationInput::resolve`] reads
//! the files it names, fills in every default and builds what the method needs, giving a
//! [`ResolvedInput`]. Its [`input`](ResolvedInput::input) is the input written out in full, which
//! is recorded with the results and gives the same calculation when run again.
//! [`ResolvedInput::summary`] describes the molecule in its basis before anything expensive is
//! computed, and [`ResolvedInput::run`] computes the [`CalculationOutput`], which is written to a
//! file whether or not the calculation succeeded.
//!
//! An input with a `scan` section resolves to a [`ResolvedScan`] instead, whose points are
//! calculations of their own: each has a [`ResolvedInput`] and gives a [`CalculationOutput`].
//!
//! An [`Extrapolation`] combines the energies of two calculations that differ in the basis set.
//!
//! # Examples
//!
//! ```no_run
//! use std::path::Path;
//!
//! use qc_calculation::{
//!     CalculationInput,
//!     ProgramInfo,
//!     ResolvedCalculation,
//!     RunInfo,
//! };
//! use qc_utils::input::deserialize_validated;
//!
//! let text = std::fs::read_to_string("water.json5")?;
//! let input: CalculationInput = deserialize_validated(json5::from_str(&text)?)?;
//! let resolved = input.resolve(Path::new("."))?;
//! let program = ProgramInfo {
//!     name: "my_program".to_owned(),
//!     version: "0.1.0".to_owned(),
//!     git_commit: None,
//! };
//! let started = "2026-12-23T12:00:00+01:00".to_owned();
//! let run = RunInfo { started };
//! match resolved {
//!     ResolvedCalculation::SinglePoint(calculation) => {
//!         let output = calculation.run(program, run);
//!         println!("{}", serde_json::to_string_pretty(&output)?);
//!     }
//!     ResolvedCalculation::Scan(scan) => {
//!         let mut runner = scan.runner(program, run);
//!         for index in 0..scan.n_points() {
//!             let (output, _) = runner.run_point(index);
//!             println!("{index}: {:?}", output.energy);
//!         }
//!     }
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod correlation;
mod extrapolation;
mod input;
mod integrals;
mod interaction;
mod memory_estimate;
mod output;
mod run;
mod scan;
mod summary;

pub use correlation::{
    CcsdConvergenceInput,
    CcsdVariant,
    CorrelationInput,
    CorrelationInputError,
    CorrelationMethod,
    CorrelationSummary,
    FrozenCoreInput,
};
pub use extrapolation::{
    ExtrapolatedBasis,
    Extrapolation,
    ExtrapolationError,
    ExtrapolationOutput,
};
pub use input::{
    CalculationInput,
    CalculationInputError,
    Method,
    MethodInput,
    OutputInput,
    ParallelInput,
    ResolvedCalculation,
    ResolvedInput,
    ScanOccupation,
    ScanSection,
    ScanStart,
    SimultaneousPoints,
    StageInput,
    StagesInput,
};
pub use integrals::{
    AuxiliaryBasisInput,
    GeneratedAuxiliaryBasis,
    IntegralStorage,
    IntegralsInput,
    IntegralsInputError,
    IntegralsSummary,
};
pub use interaction::{
    FragmentInput,
    FragmentSummary,
    InteractionEnergy,
    InteractionInput,
    InteractionInputError,
    InteractionSummary,
};
pub use output::{
    AtomicCharges,
    CalculationOutput,
    ConvergenceSummary,
    Energies,
    EnergyComponents,
    FollowedSummary,
    IterationSummary,
    OccupationPerSymmetry,
    OrbitalSummary,
    PointSummary,
    ProgramInfo,
    RotationSummary,
    RunInfo,
    SpinSquared,
    StabilitySummary,
    Status,
    Timings,
    Units,
    error_text,
};
pub use scan::{
    ResolvedScan,
    SavedPoint,
    SavedPointError,
    ScanRunner,
};
pub use summary::{
    AtomSummary,
    BlockSummary,
    ElementSummary,
    FunctionTypeSummary,
    SystemSummary,
};
