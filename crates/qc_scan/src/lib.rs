//! Scans of potential energy curves and surfaces: which geometries are computed.
//!
//! A [`Grid`] is a list of points, each with a value for every named variable (such as `R` and
//! `theta`). It is described in input files by a [`GridInput`](input::GridInput), which builds it
//! from ranges, quadrature nodes and given values by products, sums and pairing.

mod grid;
pub mod input;

pub use grid::{
    Grid,
    GridValue,
    Quantity,
    Variable,
};
