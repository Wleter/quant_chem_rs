//! Test fixtures: shell data and reference matrices of generated reference systems.

use faer::Mat;

use crate::{
    PointCharge,
    Shell,
    ShellKind,
};

/// One shell as written by a reference script, with the coefficients for normalised primitives
/// as passed to [`Shell::new`].
pub(crate) struct ShellData {
    pub(crate) center: [f64; 3],
    pub(crate) l: usize,
    pub(crate) kind: ShellKind,
    pub(crate) exponents: &'static [f64],
    pub(crate) coefficients: &'static [f64],
}

/// A basis and point charges with reference one-electron matrices, row-major in the order of
/// the Cartesian functions.
pub(crate) struct System {
    pub(crate) shells: &'static [ShellData],
    pub(crate) charges: &'static [PointCharge],
    pub(crate) overlap: &'static [f64],
    pub(crate) kinetic: &'static [f64],
    pub(crate) nuclear_attraction: &'static [f64],
}

impl System {
    pub(crate) fn shells(&self) -> Vec<Shell> {
        self.shells
            .iter()
            .map(|s| Shell::new(s.center, s.l, s.kind, s.exponents.to_vec(), s.coefficients.to_vec()).unwrap())
            .collect()
    }

    pub(crate) fn n_functions(&self) -> usize {
        self.shells().iter().map(Shell::n_functions).sum()
    }

    /// Returns one of the reference matrices of this system as a square matrix.
    pub(crate) fn matrix(&self, values: &[f64]) -> Mat<f64> {
        let n = self.n_functions();
        assert_eq!(values.len(), n * n, "reference matrix size");
        Mat::from_fn(n, n, |i, j| values[i * n + j])
    }
}
