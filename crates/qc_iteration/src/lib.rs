//! Iterative numerical methods, independent of what is iterated.
//!
//! - [`Diis`] makes an iteration converge faster, by extrapolation from its last iterates and their
//!   errors.
//! - [`lowest_eigenpairs`] finds the lowest eigenvalues of a large symmetric matrix from its
//!   products with vectors.

mod davidson;
mod diis;

pub use davidson::{
    DavidsonError,
    DavidsonSettings,
    LowestEigenpairs,
    lowest_eigenpairs,
};
pub use diis::{
    Diis,
    DiisVector,
};
