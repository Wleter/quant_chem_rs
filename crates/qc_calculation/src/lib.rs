//! A calculation as a whole: its input file, the data resolved from it, and what it reports.
//!
//! An input file is one [`CalculationInput`]: the sections of the other crates (`molecule`,
//! `basis`, `symmetry`, `memory`, `scf`) plus `integrals` and the `method`. Every entry not
//! required has a default. [`CalculationInput::resolve`] reads the files it names, fills in every
//! default and builds what the method needs, giving a [`ResolvedInput`]. Its
//! [`input`](ResolvedInput::input) is the input written out in full, which is recorded with the
//! results and gives the same calculation when run again. [`ResolvedInput::summary`] describes the
//! molecule in its basis before anything expensive is computed.
//!
//! # Examples
//!
//! ```no_run
//! use std::path::Path;
//!
//! use qc_calculation::CalculationInput;
//! use qc_utils::input::deserialize_validated;
//!
//! let text = std::fs::read_to_string("water.json5")?;
//! let input: CalculationInput = deserialize_validated(json5::from_str(&text)?)?;
//! let resolved = input.resolve(Path::new("."))?;
//! println!("{}", serde_json::to_string_pretty(resolved.input())?);
//! println!("{}", serde_json::to_string_pretty(&resolved.summary()?)?);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod input;
mod summary;

pub use input::{
    CalculationInput,
    CalculationInputError,
    IntegralsInput,
    Method,
    MethodInput,
    ResolvedInput,
};
pub use summary::{
    AtomSummary,
    BlockSummary,
    ElementSummary,
    FunctionTypeSummary,
    SystemSummary,
};
