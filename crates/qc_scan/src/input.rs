//! The description of a scan in input files.
//!
//! A [`ScanInput`] says with `coordinates` how the values of named variables place the atoms, and
//! with `grid` which values the variables take:
//!
//! ```json5
//! {
//!   coordinates: "jacobi",
//!   atom: "He",
//!   diatom: ["H", "H"],
//!   grid: {
//!     type: "cartesian",
//!     components: [
//!       { type: "points", name: "r", values: [1.4], unit: "bohr" },
//!       { type: "gauss_legendre_cos", name: "theta", start: 0, end: 180, n: 8, unit: "deg" },
//!       // Dense near the minimum, sparse further out.
//!       { type: "sum", components: [
//!         { type: "linear", name: "R", start: 3, end: 8, n: 21, unit: "bohr" },
//!         { type: "log", name: "R", start: 8, end: 50, n: 15, unit: "bohr" },
//!       ] },
//!     ],
//!   },
//! }
//! ```
//!
//! A [`GridInput`] is either a list of values of one variable (`linear`, `log`, `points`,
//! `gauss_legendre`, `gauss_legendre_cos`) or a combination of other grids:
//!
//! - `cartesian`: every combination of the points of its components.
//! - `line`: the components advance together, the first points of all, then the second ones, …
//! - `sum`: the points of the first component, then those of the second, …
//!
//! Deserialise a scan with `qc_utils::input::deserialize_validated` to get every schema violation
//! with its location (e.g. `grid.components.1.n`), then call [`ScanInput::to_scan`].

mod grid;
mod scan;

pub use grid::{
    GridInput,
    GridInputError,
    GridInputErrorKind,
};
pub use scan::{
    CoordinatesInput,
    ScanInput,
    ScanInputError,
};
