//! Test fixtures: shell data and reference matrices of generated reference systems.

use qc_matrix::Matrix;
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};

use crate::PointCharge;
use crate::eri_factors::test_utils::shell;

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

/// A basis and point charges with the reference matrix of their attraction, row-major.
pub(crate) struct System {
    pub(crate) shells: &'static [ShellData],
    pub(crate) charges: &'static [PointCharge],
    pub(crate) nuclear_attraction: &'static [f64],
}

impl System {
    pub(crate) fn basis(&self) -> AoBasis {
        self.shells.iter().map(ShellData::shell).collect()
    }

    /// Returns one of the reference matrices of this system as a square matrix.
    pub(crate) fn matrix(&self, values: &[f64]) -> Matrix {
        let n = self.basis().n_functions();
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
    pub(crate) fn basis(&self) -> AoBasis {
        self.shells.iter().map(ShellData::shell).collect()
    }
}

/// The nuclei of [`interleaved_basis`].
pub(crate) const INTERLEAVED: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, -1.3]), ("N", [0.0, 0.0, 1.3])];

/// Returns s, p and f shells on two equal atoms, in an order in which the contracted s shells of
/// the second atom are not consecutive. So they are no group, unlike their images on the first one.
pub(crate) fn interleaved_basis() -> AoBasis {
    let shells = |(_, center)| {
        [
            shell(center, 0, &[7.8, 2.2, 0.67], &[0.1, 0.3, 0.6]),
            shell(center, 0, &[7.8, 2.2, 0.67], &[-0.05, -0.2, 0.7]),
            shell(center, 1, &[1.2, 0.3], &[0.4, 0.6]),
            shell(center, 3, &[0.8], &[1.0]),
        ]
    };
    let [[s1, s2, p1, f1], [s3, s4, p2, f2]] = INTERLEAVED.map(shells);
    AoBasis::new(vec![s1, s2, s3, p1, s4, p2, f1, f2])
}

/// Along z. Like the other molecules here, with positions in bohr for
/// `qc_basis::test_utils::molecule`.
pub(crate) const N2: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])];
/// Off the origin and along (1, 2, 2).
pub(crate) const N2_TILTED: [(&str, [f64; 3]); 2] = [("N", [0.4, -0.7, 0.2]), ("N", [1.1, 0.7, 1.6])];
pub(crate) const CO2: [(&str, [f64; 3]); 3] = [("O", [0.0, 0.0, -2.2]), ("C", [0.0; 3]), ("O", [0.0, 0.0, 2.2])];
pub(crate) const CO_TILTED: [(&str, [f64; 3]); 2] = [("C", [0.4, -0.7, 0.2]), ("O", [1.1, 0.7, 1.6])];
/// In the plane x = 0.
pub(crate) const H2O: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.2217]),
    ("H", [0.0, 1.4309, -0.8867]),
    ("H", [0.0, -1.4309, -0.8867]),
];
/// In no coordinate plane.
pub(crate) const HNO_TILTED: [(&str, [f64; 3]); 3] =
    [("H", [1.5, 1.2, 0.3]), ("N", [0.0, 0.0, 0.0]), ("O", [-0.6, 0.9, 2.0])];
