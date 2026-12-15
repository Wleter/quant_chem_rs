//! Test fixtures: shell data and reference matrices of generated reference systems.

use qc_matrix::Matrix;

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

impl ShellData {
    pub(crate) fn shell(&self) -> Shell {
        Shell::new(
            self.center,
            self.l,
            self.kind,
            self.exponents.to_vec(),
            self.coefficients.to_vec(),
        )
        .unwrap()
    }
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
        self.shells.iter().map(ShellData::shell).collect()
    }

    pub(crate) fn n_functions(&self) -> usize {
        self.shells().iter().map(Shell::n_functions).sum()
    }

    /// Returns one of the reference matrices of this system as a square matrix.
    pub(crate) fn matrix(&self, values: &[f64]) -> Matrix {
        let n = self.n_functions();
        assert_eq!(values.len(), n * n, "reference matrix size");
        Matrix::from_fn(n, n, |i, j| values[i * n + j])
    }
}

/// Reference electron-repulsion integrals of one shell quartet.
pub(crate) struct Quartet {
    /// Indices of the four shells `(ab|cd)` in [`EriSystem::shells`].
    pub(crate) shells: [usize; 4],
    /// `(ab|cd)` row-major over the functions of `a`, `b`, `c`, `d`.
    pub(crate) values: &'static [f64],
}

/// A basis with reference electron-repulsion integrals of selected shell quartets.
pub(crate) struct EriSystem {
    pub(crate) shells: &'static [ShellData],
    pub(crate) quartets: &'static [Quartet],
}

/// A basis with reference elements of its whole electron-repulsion tensor.
pub(crate) struct EriTensorSystem {
    pub(crate) shells: &'static [ShellData],
    /// Unique elements `(ij|kl)` (`i ≥ j`, `k ≥ l`, `ij ≥ kl`) with their indices.
    pub(crate) elements: &'static [([usize; 4], f64)],
    /// Number of unique elements of the whole tensor.
    pub(crate) n_unique: usize,
    /// Sum of all unique elements.
    pub(crate) sum: f64,
    /// Sum of the squares of all unique elements.
    pub(crate) sum_of_squares: f64,
}

impl EriTensorSystem {
    pub(crate) fn shells(&self) -> Vec<Shell> {
        self.shells.iter().map(ShellData::shell).collect()
    }
}
