//! Methods that make iterations converge faster, independent of what is iterated.
//!
//! - [`Diis`] extrapolates an iteration from its last iterates and their errors.

mod diis;

pub use diis::Diis;
