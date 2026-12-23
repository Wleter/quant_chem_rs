//! Scans of potential energy curves and surfaces: which geometries are computed.
//!
//! A [`Scan`] is a list of geometries. It consists of a [`Grid`], a list of points with a value for
//! every named variable (such as `R` and `theta`), and of coordinates, which place the atoms
//! according to these values. Both are described in input files by a
//! [`ScanInput`](input::ScanInput), which builds the scan.

mod formula;
mod grid;
pub mod input;
mod scan;

pub use grid::{
    Grid,
    GridProduct,
    GridValue,
    Quantity,
    Variable,
};
pub use scan::{
    Geometry,
    Scan,
};
