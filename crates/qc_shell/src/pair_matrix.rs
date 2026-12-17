//! Matrices over an [`AoBasis`], assembled from blocks of shell pairs.

use qc_matrix::{
    Matrix,
    MatrixRef,
};

use crate::{
    AoBasis,
    Shell,
    ShellKind,
    cartesian_to_spherical,
};

/// How a matrix over basis functions changes under transposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairSymmetry {
    /// `M_νμ = M_μν`, e.g. the overlap.
    Symmetric,
    /// `M_νμ = −M_μν`, e.g. the gradient.
    Antisymmetric,
    /// No relation between `M_νμ` and `M_μν`.
    General,
}

impl AoBasis {
    /// Returns the matrix over the basis functions with the blocks computed by `fill`.
    ///
    /// `fill(a, b, block)` gets a bra shell, a ket shell and a block of zeros, row-major over the
    /// Cartesian components of `a` and `b`, and writes the matrix elements over these components.
    /// They are then transformed for spherical shells. With a `symmetry` other than
    /// [`PairSymmetry::General`], `fill` is called for one order of each pair of shells only, and
    /// the other elements follow from the symmetry.
    pub fn matrix_from_shell_pairs(
        &self,
        symmetry: PairSymmetry,
        mut fill: impl FnMut(&Shell, &Shell, &mut [f64]),
    ) -> Matrix {
        let shells = self.shells();
        let mut matrix = Matrix::zeros(self.n_functions(), self.n_functions());

        // Transformations for every l up to the largest of a spherical shell, used for l ≥ 2.
        let l_max_spherical = shells.iter().filter(|s| s.kind() == ShellKind::Spherical).map(Shell::l).max();
        let transformations: Vec<Matrix> = (0..=l_max_spherical.unwrap_or(0)).map(cartesian_to_spherical).collect();
        let transformation =
            |shell: &Shell| (shell.kind() == ShellKind::Spherical && shell.l() >= 2).then(|| &transformations[shell.l()]);

        let mut block = Vec::new();
        for (a, shell_a) in shells.iter().enumerate() {
            let first_b = if symmetry == PairSymmetry::General { 0 } else { a };
            for (b, shell_b) in shells.iter().enumerate().skip(first_b) {
                block.clear();
                block.resize(shell_a.n_cartesian() * shell_b.n_cartesian(), 0.0);
                fill(shell_a, shell_b, &mut block);

                let cartesian = MatrixRef::from_row_major_slice(&block, shell_a.n_cartesian(), shell_b.n_cartesian());
                let rows = match transformation(shell_a) {
                    Some(c) => c * cartesian,
                    None => cartesian.to_owned(),
                };
                let transformed = match transformation(shell_b) {
                    Some(c) => rows * c.transpose(),
                    None => rows,
                };
                for (i, mu) in self.functions(a).enumerate() {
                    for (j, nu) in self.functions(b).enumerate() {
                        let value = transformed[(i, j)];
                        matrix[(mu, nu)] = value;
                        match symmetry {
                            PairSymmetry::Symmetric => matrix[(nu, mu)] = value,
                            PairSymmetry::Antisymmetric => matrix[(nu, mu)] = -value,
                            PairSymmetry::General => {}
                        }
                    }
                }
            }
        }
        matrix
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;

    /// Shells of both kinds, with and without a transformation.
    fn basis() -> AoBasis {
        let kinds = [ShellKind::Spherical, ShellKind::Cartesian];
        [(0, 0), (2, 0), (1, 1), (2, 1), (3, 0)]
            .into_iter()
            .map(|(l, kind)| Shell::new([0.0; 3], l, kinds[kind], vec![0.7 + l as f64], vec![1.0]).unwrap())
            .collect()
    }

    /// A number without structure for each Cartesian component of a shell.
    fn component_values(shell: &Shell, seed: f64) -> Vec<f64> {
        (0..shell.n_cartesian())
            .map(|i| (seed + shell.exponents()[0] * (i + 1) as f64).sin())
            .collect()
    }

    /// Returns [`component_values`] over the functions of the basis, `C v` for spherical shells.
    fn function_values(basis: &AoBasis, seed: f64) -> Vec<f64> {
        let values = basis.shells().iter().flat_map(|shell| {
            let v = component_values(shell, seed);
            let v = Matrix::from_column_major(v.len(), 1, v);
            let transformed = match shell.kind() {
                ShellKind::Spherical => cartesian_to_spherical(shell.l()) * v,
                ShellKind::Cartesian => v,
            };
            transformed.as_slice().to_vec()
        });
        values.collect()
    }

    #[test]
    fn test_blocks_and_symmetry() {
        // The blocks u_a v_bᵀ + σ v_a u_bᵀ are symmetric for σ = 1, antisymmetric for σ = −1 and
        // neither for σ = 0.
        let basis = basis();
        let (u, v) = (function_values(&basis, 0.3), function_values(&basis, 1.9));
        for (symmetry, sigma) in [
            (PairSymmetry::Symmetric, 1.0),
            (PairSymmetry::Antisymmetric, -1.0),
            (PairSymmetry::General, 0.0),
        ] {
            let mut n_calls = 0;
            let matrix = basis.matrix_from_shell_pairs(symmetry, |a, b, block| {
                n_calls += 1;
                let [u_a, u_b] = [a, b].map(|shell| component_values(shell, 0.3));
                let [v_a, v_b] = [a, b].map(|shell| component_values(shell, 1.9));
                for (index, value) in block.iter_mut().enumerate() {
                    let (i, j) = (index / b.n_cartesian(), index % b.n_cartesian());
                    *value += u_a[i] * v_b[j] + sigma * v_a[i] * u_b[j];
                }
            });
            let n = basis.n_functions();
            let expected = Matrix::from_fn(n, n, |i, j| u[i] * v[j] + sigma * v[i] * u[j]);
            assert_approx_eq!(abs mat => matrix, expected, 1e-13, "{symmetry:?}");
            assert_eq!(n_calls, if symmetry == PairSymmetry::General { 25 } else { 15 });
        }
    }
}
