//! Bases, densities and calls for the tests of all builders.

use qc_matrix::Matrix;
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};

use crate::{
    JkBuilder,
    JkRequest,
};

/// Four s functions at positions without symmetry, so that all unique integrals differ.
pub(crate) fn four_s() -> AoBasis {
    [
        ([0.0, 0.0, 0.0], 1.1),
        ([0.9, 0.2, -0.3], 0.6),
        ([-0.4, 1.3, 0.5], 0.8),
        ([0.3, -0.7, 1.6], 0.4),
    ]
    .into_iter()
    .map(|(center, exponent)| Shell::new(center, 0, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap())
    .collect()
}

/// A symmetric matrix without structure, different for each `seed`.
pub(crate) fn symmetric_matrix(n: usize, seed: usize) -> Matrix {
    Matrix::from_fn(n, n, |i, j| {
        ((seed + 1) as f64 * 1.7 + (i * j) as f64 * 2.3 + (i + j) as f64).sin()
    })
}

/// Returns `J` and `K` of one density.
pub(crate) fn build_jk(builder: &mut dyn JkBuilder, density: &Matrix) -> (Matrix, Matrix) {
    let jk = builder.build(&[density.as_ref()], JkRequest::JK).pop().unwrap();
    (jk.j.unwrap(), jk.k.unwrap())
}
