//! Symmetry-adapted combinations of the basis functions, in labelled blocks.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::ops::Range;

use qc_matrix::Matrix;
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
    cartesian_overlaps,
};

use crate::irrep::Irrep;
use crate::label::{
    Component,
    LinearLabel,
    Parity,
    Reflection,
    SymmetryLabel,
};
use crate::polynomial::IDENTITY_FRAME;
use crate::shell_functions::{
    AxialFunction,
    axial_functions,
};
use crate::symmetry::{
    LinearSymmetry,
    PlanarSymmetry,
    Symmetry,
    TOLERANCE,
    distance,
    inverted_shell,
};

/// The basis functions combined into symmetry-adapted functions, grouped in blocks of one
/// [`SymmetryLabel`] each.
///
/// The [`transform`](Self::transform) `U` is square: its column `i` holds the coefficients of
/// symmetry-adapted function `i` in the basis functions. A matrix `M` over the basis of an operator
/// that commutes with the symmetry operations (overlap, core Hamiltonian, Fock matrix) becomes
/// block-diagonal as `Uᵀ M U`: its elements between functions of different blocks vanish.
///
/// Within each shell, the functions are orthonormal in the overlaps of the shell's functions,
/// and pairs on centres related by inversion are combined as `(φ_A ± φ_B)/√2`. So `U` is
/// orthogonal for spherical shells and leaves the eigenvalues of the overlap unchanged. Cartesian
/// shells are split into `r^{2k} S_{l−2k,m}` (with [`Symmetry::None`] too), e.g. a d shell into
/// five d functions and the s-type `r²`, which are orthonormal within the shell.
///
/// In a linear symmetry [`with_axial_orbitals`](LinearSymmetry::with_axial_orbitals), a function
/// labelled `π+` or `π−` is the real function in whose place the matrix elements of the complex one
/// are stored.
///
/// It borrows the basis, so that matrices can be checked to belong to it.
#[derive(Clone, Debug)]
pub struct SymmetryAdaptedBasis<'a> {
    basis: &'a AoBasis,
    symmetry: Symmetry,
    transform: Matrix,
    blocks: Vec<Block>,
    /// The coefficients of the shell functions of each shell.
    shell_functions: Vec<Matrix>,
    /// For each shell function the symmetry-adapted functions that contain it.
    contributions: Vec<Vec<(usize, f64)>>,
}

/// Consecutive symmetry-adapted functions with the same label, such as columns of
/// [`SymmetryAdaptedBasis::transform`] or orthonormal functions built from them.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    label: SymmetryLabel,
    functions: Range<usize>,
}

/// A symmetry-adapted function as a label and its coefficients in some shell functions, see
/// [`SymmetryAdaptedBasis::shell_functions`].
type Column = (SymmetryLabel, Vec<(usize, f64)>);

impl<'a> SymmetryAdaptedBasis<'a> {
    /// Combines the functions of `basis` into functions adapted to `symmetry`.
    ///
    /// The blocks are sorted by label, see [`SymmetryLabel`]; within a block the functions follow
    /// the order of the shells.
    ///
    /// # Panics
    ///
    /// Panics if `symmetry` is linear and a shell is not on its axis, or the inversion maps a shell
    /// onto no equal shell, or if `symmetry` is planar and a shell is not in the plane, i.e. if
    /// `symmetry` doesn't fit this basis.
    pub fn new(symmetry: &Symmetry, basis: &'a AoBasis) -> Self {
        let axial = |frame| -> Vec<Vec<AxialFunction>> {
            let shells = basis.shells().iter();
            shells.map(|shell| axial_functions(shell.l(), shell.kind(), frame)).collect()
        };
        let (shell_functions, mut columns) = match symmetry {
            Symmetry::None => (unlabelled_functions(basis), no_symmetry_columns(basis)),
            Symmetry::Linear(linear) => {
                let functions = axial(linear.frame());
                let columns = linear_columns(linear, basis, &functions);
                (
                    functions.iter().map(|functions| coefficient_matrix(functions)).collect(),
                    columns,
                )
            }
            Symmetry::Planar(planar) => {
                let functions = axial(planar.frame());
                let columns = planar_columns(planar, basis, &functions);
                (
                    functions.iter().map(|functions| coefficient_matrix(functions)).collect(),
                    columns,
                )
            }
        };
        assert_eq!(
            columns.len(),
            basis.n_functions(),
            "one symmetry-adapted function per basis function"
        );
        columns.sort_by_key(|(label, _)| *label);

        let n = basis.n_functions();
        // The shell of each function.
        let shells: Vec<usize> = (0..basis.shells().len())
            .flat_map(|shell| basis.functions(shell).map(move |_| shell))
            .collect();
        let mut transform = Matrix::zeros(n, n);
        let mut blocks: Vec<Block> = Vec::new();
        let mut contributions = vec![Vec::new(); n];
        for (column, (label, coefficients)) in columns.into_iter().enumerate() {
            for (function, factor) in coefficients {
                contributions[function].push((column, factor));
                let functions = basis.functions(shells[function]);
                let shell_functions: &Matrix = &shell_functions[shells[function]];
                for (row, i) in functions.clone().enumerate() {
                    transform[(i, column)] = factor * shell_functions[(row, function - functions.start)];
                }
            }
            match blocks.last_mut() {
                Some(block) if block.label == label => block.functions.end += 1,
                _ => blocks.push(Block::new(label, column..column + 1)),
            }
        }
        Self {
            basis,
            symmetry: symmetry.clone(),
            transform,
            blocks,
            shell_functions,
            contributions,
        }
    }

    /// Returns the basis.
    pub fn basis(&self) -> &'a AoBasis {
        self.basis
    }

    /// Returns the symmetry that the functions are adapted to.
    pub fn symmetry(&self) -> &Symmetry {
        &self.symmetry
    }

    /// Returns the `N × N` transform `U`, whose columns are the symmetry-adapted functions.
    pub fn transform(&self) -> &Matrix {
        &self.transform
    }

    /// Returns the inverse `U⁻¹` of the [`transform`](Self::transform), computed at each call.
    ///
    /// A function with the coefficients `c` in the basis functions has the coefficients `U⁻¹ c` in
    /// the symmetry-adapted ones. So a density matrix `D` over the basis functions becomes
    /// `U⁻¹ D U⁻ᵀ`, unlike the matrix `M` of an operator, which becomes `Uᵀ M U`. The two only
    /// agree for spherical shells, where `U` is orthogonal.
    ///
    /// The symmetry-adapted functions are orthonormal in the overlaps `G` within the shells
    /// (`Uᵀ G U = 1`), so the inverse is `Uᵀ G`, without solving linear equations.
    pub fn inverse_transform(&self) -> Matrix {
        self.transform.transpose() * &shell_metric(self.basis)
    }

    /// Returns `U P U⁻¹ C` for the `coefficients` `C` of functions in the basis functions, a column
    /// for each, where `P` exchanges the symmetry-adapted functions that go as `cos(mφ)` with those
    /// that go as `sin(mφ)`, for every angular momentum `m > 0` about the axis.
    ///
    /// The functions of a pair belong to the same shells, so the work is proportional to the number
    /// of basis functions for each column. Without a linear symmetry the result is `C` up to
    /// rounding errors.
    ///
    /// # Panics
    ///
    /// Panics if `coefficients` doesn't have one row per basis function.
    #[must_use]
    pub fn exchange_pairs(&self, coefficients: &Matrix) -> Matrix {
        assert_eq!(
            coefficients.nrows(),
            self.basis.n_functions(),
            "the coefficients must have one row per basis function"
        );
        // For each adapted function the other one of its pair, or itself.
        let starts: BTreeMap<Irrep, usize> = self
            .blocks
            .iter()
            .map(|block| (block.label.axial_irrep(), block.functions.start))
            .collect();
        let blocks = self.blocks.iter();
        let partners: Vec<usize> = blocks
            .flat_map(|block| {
                let start = starts[&block.label.axial_irrep().inverse()];
                start..start + block.functions.len()
            })
            .collect();

        // The exchange within the functions of a shell, for each angular momentum and kind.
        let mut exchanges: Vec<(&Shell, Matrix)> = Vec::new();
        let mut exchanged = Matrix::zeros(coefficients.nrows(), coefficients.ncols());
        for (index, (shell, own)) in self.basis.shells().iter().zip(&self.shell_functions).enumerate() {
            let functions = self.basis.functions(index);
            // Shells of equal angular momentum and kind have the same combinations.
            let is_known = |(other, _): &(&Shell, Matrix)| other.l() == shell.l() && other.kind() == shell.kind();
            let position = exchanges.iter().position(is_known).unwrap_or_else(|| {
                // The same for the combinations within the shell: the partner is in the partners of
                // the adapted functions that contain a combination.
                let partner = |function: usize| {
                    let (adapted, _) = self.contributions[functions.start + function][0];
                    let contains = |other: &usize| {
                        let contributions = &self.contributions[functions.start + other];
                        contributions.iter().any(|&(other, _)| other == partners[adapted])
                    };
                    (0..functions.len())
                        .find(contains)
                        .expect("both functions of a pair are in the shell")
                };
                let partner_of: Vec<usize> = (0..functions.len()).map(partner).collect();
                let others = Matrix::from_fn(own.nrows(), own.ncols(), |i, f| own[(i, partner_of[f])]);
                // The inverse of the combinations is their transpose times the overlaps, as for U.
                exchanges.push((shell, others * own.transpose() * &shell_overlaps(shell)));
                exchanges.len() - 1
            });
            let (_, exchange) = &exchanges[position];
            for column in 0..coefficients.ncols() {
                let start = column * coefficients.nrows() + functions.start;
                let source = &coefficients.as_slice()[start..][..functions.len()];
                let target = &mut exchanged.as_mut_slice()[start..][..functions.len()];
                for (factor, terms) in source.iter().zip(exchange.as_slice().chunks_exact(functions.len())) {
                    for (target, term) in target.iter_mut().zip(terms) {
                        *target += factor * term;
                    }
                }
            }
        }
        exchanged
    }

    /// Returns the blocks in order. Their function ranges cover `0..N` without gaps.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Returns combinations of the functions of the shell with index `shell` that are
    /// symmetry-adapted except for the inversion, which exchanges shells.
    ///
    /// The result is square, with a column of coefficients for each combination. Shells of equal
    /// angular momentum and kind have the same combinations. They are the building blocks of the
    /// symmetry-adapted functions, see [`contributions`](Self::contributions).
    ///
    /// # Panics
    ///
    /// Panics if `shell` is not the index of a shell of the basis.
    pub fn shell_functions(&self, shell: usize) -> &Matrix {
        &self.shell_functions[shell]
    }

    /// Returns the symmetry-adapted functions that contain a combination of
    /// [`shell_functions`](Self::shell_functions), as indices with the factors of the combination
    /// in them.
    ///
    /// `function` counts the combinations of all shells like the basis functions: those of a shell
    /// have the range [`AoBasis::functions`]. There are two adapted functions if the inversion
    /// moves the shell, with factors `±1/√2`, and otherwise one with the factor 1.
    ///
    /// # Panics
    ///
    /// Panics if `function` is not below the number of functions.
    pub fn contributions(&self, function: usize) -> &[(usize, f64)] {
        &self.contributions[function]
    }
}

impl Block {
    /// Creates the block of the functions with indices `functions`, all of symmetry `label`.
    pub fn new(label: SymmetryLabel, functions: Range<usize>) -> Self {
        Self { label, functions }
    }

    /// Returns the label shared by the functions of the block.
    pub fn label(&self) -> SymmetryLabel {
        self.label
    }

    /// Returns the indices of the functions of the block.
    pub fn functions(&self) -> Range<usize> {
        self.functions.clone()
    }
}

/// Returns the overlaps of the functions within each shell of `basis`, zero between shells.
fn shell_metric(basis: &AoBasis) -> Matrix {
    let n = basis.n_functions();
    let mut metric = Matrix::zeros(n, n);
    for (index, shell) in basis.shells().iter().enumerate() {
        let functions = basis.functions(index);
        metric
            .submatrix_mut(functions.start, functions.start, functions.len(), functions.len())
            .copy_from(shell_overlaps(shell).as_ref());
    }
    metric
}

/// Returns the overlaps of the functions of `shell`.
fn shell_overlaps(shell: &Shell) -> Matrix {
    match shell.kind() {
        ShellKind::Spherical => Matrix::identity(shell.n_functions()),
        ShellKind::Cartesian => cartesian_overlaps(shell.l()),
    }
}

/// Returns a matrix with the coefficients of a function in each column.
fn coefficient_matrix(functions: &[AxialFunction]) -> Matrix {
    Matrix::from_fn(functions.len(), functions.len(), |i, f| functions[f].coefficients[i])
}

/// Returns the functions of each shell without symmetry: spherical shells unchanged, Cartesian ones
/// split into `r^{2k} S_{l−2k,m}`.
fn unlabelled_functions(basis: &AoBasis) -> Vec<Matrix> {
    let functions = basis.shells().iter().map(|shell| match shell.kind() {
        ShellKind::Spherical => Matrix::identity(shell.n_functions()),
        ShellKind::Cartesian => coefficient_matrix(&axial_functions(shell.l(), shell.kind(), &IDENTITY_FRAME)),
    });
    functions.collect()
}

/// Every function in one block.
fn no_symmetry_columns(basis: &AoBasis) -> Vec<Column> {
    (0..basis.n_functions()).map(|i| (SymmetryLabel::A, vec![(i, 1.0)])).collect()
}

/// Functions with definite `m` about the axis, combined into g and u pairs with an inversion
/// centre. `functions` are those of each shell.
fn linear_columns(linear: &LinearSymmetry, basis: &AoBasis, functions: &[Vec<AxialFunction>]) -> Vec<Column> {
    let mut columns = Vec::with_capacity(basis.n_functions());
    let axial_orbitals = linear.has_axial_orbitals();
    for (shell_index, (shell, functions)) in basis.shells().iter().zip(functions).enumerate() {
        assert!(linear.contains(shell.center()), "shell {shell_index} is not on the axis");
        let own = basis.functions(shell_index);
        let label = |m: i32, parity| {
            SymmetryLabel::Linear(LinearLabel {
                lambda: m.unsigned_abs(),
                parity,
                component: match (m.signum(), axial_orbitals) {
                    (1, false) => Some(Component::X),
                    (-1, false) => Some(Component::Y),
                    (1, true) => Some(Component::Plus),
                    (-1, true) => Some(Component::Minus),
                    _ => None,
                },
            })
        };

        let Some(center) = linear.inversion_center() else {
            for (i, f) in own.zip(functions) {
                columns.push((label(f.m, None), vec![(i, 1.0)]));
            }
            continue;
        };
        // Inversion through the centre maps a function at A with angular part p onto (−1)^l times
        // the same function at the image of A.
        let even_l = shell.l() % 2 == 0;
        if distance(shell.center(), center) <= TOLERANCE {
            let parity = if even_l { Parity::Gerade } else { Parity::Ungerade };
            for (i, f) in own.zip(functions) {
                columns.push((label(f.m, Some(parity)), vec![(i, 1.0)]));
            }
            continue;
        }
        let partner = inverted_shell(basis, shell_index, center)
            .unwrap_or_else(|| panic!("inversion maps shell {shell_index} onto no equal shell"));
        if partner < shell_index {
            continue;
        }
        let theirs = basis.functions(partner);
        let sign = if even_l { 1.0 } else { -1.0 };
        for ((i, j), f) in own.zip(theirs).zip(functions) {
            for (parity, partner_sign) in [(Parity::Gerade, sign), (Parity::Ungerade, -sign)] {
                let coefficients = vec![(i, FRAC_1_SQRT_2), (j, partner_sign * FRAC_1_SQRT_2)];
                columns.push((label(f.m, Some(parity)), coefficients));
            }
        }
    }
    columns
}

/// Functions even or odd under reflection in the plane: those with definite `m` about its normal,
/// given by `functions` for each shell. Every shell lies in the plane, so the reflection maps each
/// onto itself.
fn planar_columns(planar: &PlanarSymmetry, basis: &AoBasis, functions: &[Vec<AxialFunction>]) -> Vec<Column> {
    let mut columns = Vec::with_capacity(basis.n_functions());
    for (shell_index, (shell, functions)) in basis.shells().iter().zip(functions).enumerate() {
        assert!(planar.contains(shell.center()), "shell {shell_index} is not in the plane");
        for (i, f) in basis.functions(shell_index).zip(functions) {
            let reflection = if f.is_even_in_plane() {
                Reflection::Even
            } else {
                Reflection::Odd
            };
            columns.push((SymmetryLabel::Planar(reflection), vec![(i, 1.0)]));
        }
    }
    columns
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ,
        CC_PVDZ_HCNO,
        ao_basis,
        molecule,
    };
    use qc_molecule::Molecule;
    use qc_operator::{
        OperatorMatrix,
        Potential,
        kinetic,
        overlap,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::test_utils::{
        rotate,
        rotation,
    };

    const N2: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])];
    const CO: [(&str, [f64; 3]); 2] = [("C", [0.0, 0.0, -1.2]), ("O", [0.0, 0.0, 0.93])];
    const HCN: [(&str, [f64; 3]); 3] = [("H", [0.0, 0.0, -3.0]), ("C", [0.0, 0.0, -1.0]), ("N", [0.0, 0.0, 1.18])];
    const CO2: [(&str, [f64; 3]); 3] = [("O", [0.0, 0.0, -2.2]), ("C", [0.0; 3]), ("O", [0.0, 0.0, 2.2])];
    const O: [(&str, [f64; 3]); 1] = [("O", [0.1, 0.2, 0.3])];

    /// The atoms rotated by 1.1 about `(1, 2, 3)/√14` and shifted.
    fn tilted(atoms: &[(&'static str, [f64; 3])]) -> Vec<(&'static str, [f64; 3])> {
        let norm = 14.0_f64.sqrt();
        let r = rotation([1.0 / norm, 2.0 / norm, 3.0 / norm], 1.1);
        let shift = [0.4, -0.7, 0.2];
        atoms
            .iter()
            .map(|&(symbol, position)| {
                let rotated = rotate(&r, position);
                (symbol, std::array::from_fn(|k| rotated[k] + shift[k]))
            })
            .collect()
    }

    fn closed_shell(atoms: &[(&str, [f64; 3])], kind: ShellKind) -> (Molecule, AoBasis) {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
        (molecule, basis)
    }

    /// Checks that `U` is orthonormal in the shell metric, its inverse, and that the overlap and
    /// the core Hamiltonian have no elements between blocks and equal x and y blocks, relative to
    /// their largest element.
    fn check(molecule: &Molecule, adapted: &SymmetryAdaptedBasis<'_>) {
        let basis = adapted.basis();
        let u = adapted.transform();
        let n = basis.n_functions();
        let orthonormality = u.transpose() * shell_metric(basis) * u;
        assert_approx_eq!(abs mat => orthonormality, Matrix::identity(n), 1e-13);
        assert_approx_eq!(abs mat => u * &adapted.inverse_transform(), Matrix::identity(n), 1e-13);

        let block_of = |i: usize| adapted.blocks().iter().position(|b| b.functions().contains(&i)).unwrap();
        for matrix in [
            basis.matrix(&overlap()),
            basis.matrix(&(kinetic() + Potential::nuclei(molecule))),
        ] {
            let adapted_matrix = u.transpose() * &matrix * u;
            let scale = matrix.max_abs();
            for i in 0..n {
                for j in 0..n {
                    if block_of(i) != block_of(j) {
                        assert!(
                            adapted_matrix[(i, j)].abs() <= 1e-14 * scale,
                            "element ({i}, {j}) between blocks {} and {}: {:e}",
                            adapted.blocks()[block_of(i)].label(),
                            adapted.blocks()[block_of(j)].label(),
                            adapted_matrix[(i, j)]
                        );
                    }
                }
            }

            // The x and y blocks of a pair have equal matrices.
            for x_block in adapted.blocks() {
                let SymmetryLabel::Linear(
                    label @ LinearLabel {
                        component: Some(Component::X),
                        ..
                    },
                ) = x_block.label()
                else {
                    continue;
                };
                let y_label = SymmetryLabel::Linear(LinearLabel {
                    component: Some(Component::Y),
                    ..label
                });
                let y_block = adapted.blocks().iter().find(|b| b.label() == y_label).unwrap();
                for (i, k) in x_block.functions().zip(y_block.functions()) {
                    for (j, l) in x_block.functions().zip(y_block.functions()) {
                        assert_approx_eq!(abs => adapted_matrix[(i, j)], adapted_matrix[(k, l)], 1e-14 * scale, "{label}");
                    }
                }
            }
        }
    }

    fn block_sizes(adapted: &SymmetryAdaptedBasis<'_>) -> Vec<(String, usize)> {
        adapted
            .blocks()
            .iter()
            .map(|block| (block.label().to_string(), block.functions().len()))
            .collect()
    }

    fn sizes(expected: &[(&str, usize)]) -> Vec<(String, usize)> {
        expected.iter().map(|&(label, n)| (label.to_owned(), n)).collect()
    }

    #[test]
    fn test_homonuclear_diatomic() {
        // Per N atom 3s 2p 1d: σ from 3 s, 2 p_z and d_z²; π from 2 p and 1 d; δ from 1 d. Each
        // pair of equal functions gives one g and one u function.
        let expected = sizes(&[
            ("σg", 6),
            ("σu", 6),
            ("πgx", 3),
            ("πgy", 3),
            ("πux", 3),
            ("πuy", 3),
            ("δgx", 1),
            ("δgy", 1),
            ("δux", 1),
            ("δuy", 1),
        ]);
        for atoms in [N2.to_vec(), tilted(&N2)] {
            let (molecule, basis) = closed_shell(&atoms, ShellKind::Spherical);
            let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
            assert_eq!(block_sizes(&adapted), expected);
            check(&molecule, &adapted);
        }
    }

    #[test]
    fn test_cartesian() {
        // The Cartesian d shells add one s-type σg and σu function.
        let (molecule, basis) = closed_shell(&tilted(&N2), ShellKind::Cartesian);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        assert_eq!(adapted.blocks()[0].functions().len(), 7);
        assert_eq!(adapted.blocks()[1].functions().len(), 7);
        check(&molecule, &adapted);
    }

    #[test]
    fn test_axial_orbitals() {
        // The same functions as for real orbitals, only the labels differ.
        let n2 = molecule(&[("N", [0.0, 0.0, -1.035]), ("N", [0.0, 0.0, 1.035])], 0, 1);
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let Symmetry::Linear(linear) = Symmetry::detect(&n2, &basis) else {
            panic!("N2 is linear");
        };
        let axial = SymmetryAdaptedBasis::new(&Symmetry::Linear(linear.clone().with_axial_orbitals()), &basis);
        let real = SymmetryAdaptedBasis::new(&Symmetry::Linear(linear), &basis);
        assert_eq!(axial.transform(), real.transform());
        let labels: Vec<String> = axial.blocks().iter().map(|block| block.label().to_string()).collect();
        assert_eq!(labels, ["σg", "σu", "πg+", "πg−", "πu+", "πu−", "δg+", "δg−", "δu+", "δu−"]);
        for (axial, real) in axial.blocks().iter().zip(real.blocks()) {
            assert_eq!(axial.functions(), real.functions());
            assert_eq!(axial.label().axial_irrep(), real.label().axial_irrep());
            assert_eq!(axial.label().irrep(), real.label().irrep());
        }
    }

    #[test]
    fn test_exchange_pairs() {
        for (atoms, kind) in [
            (CO.to_vec(), ShellKind::Spherical),
            (tilted(&N2), ShellKind::Spherical),
            (tilted(&N2), ShellKind::Cartesian),
            (tilted(&CO2), ShellKind::Cartesian),
        ] {
            let (molecule, basis) = closed_shell(&atoms, kind);
            let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
            // The functions of the partner of each block, by name.
            let partner = |name: &str| match name.strip_suffix('x') {
                Some(species) => format!("{species}y"),
                None => name
                    .strip_suffix('y')
                    .map_or(name.to_owned(), |species| format!("{species}x")),
            };
            let u = adapted.transform();
            let columns = adapted.blocks().iter().flat_map(|block| {
                let name = partner(&block.label().to_string());
                let other = adapted.blocks().iter().find(|other| other.label().to_string() == name);
                other.unwrap().functions()
            });
            let columns: Vec<usize> = columns.collect();
            assert!(columns.iter().enumerate().any(|(i, &column)| i != column));
            let expected = Matrix::from_fn(u.nrows(), u.ncols(), |mu, i| u[(mu, columns[i])]);
            assert_approx_eq!(abs mat => adapted.exchange_pairs(u), expected, 1e-14, "{atoms:?}, {kind:?}");

            let plain = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
            assert_approx_eq!(abs mat => plain.exchange_pairs(u), u, 1e-14);
        }
    }

    #[test]
    fn test_without_inversion() {
        let expected = sizes(&[("σ", 12), ("πx", 6), ("πy", 6), ("δx", 2), ("δy", 2)]);
        for atoms in [CO.to_vec(), tilted(&CO)] {
            let (molecule, basis) = closed_shell(&atoms, ShellKind::Spherical);
            let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
            assert_eq!(block_sizes(&adapted), expected);
            check(&molecule, &adapted);
        }

        // N2 with the inversion left out on purpose.
        let (molecule, basis) = closed_shell(&N2, ShellKind::Spherical);
        let Symmetry::Linear(linear) = Symmetry::detect(&molecule, &basis) else {
            panic!("N2 is linear");
        };
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::Linear(linear.without_inversion()), &basis);
        assert_eq!(block_sizes(&adapted), expected);
        check(&molecule, &adapted);
    }

    #[test]
    fn test_polyatomic() {
        // HCN: H 2s1p, C and N 3s2p1d. CO2: the C functions are g or u by their own l.
        let (molecule, basis) = closed_shell(&tilted(&HCN), ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        assert_eq!(
            block_sizes(&adapted),
            sizes(&[("σ", 15), ("πx", 7), ("πy", 7), ("δx", 2), ("δy", 2)])
        );
        check(&molecule, &adapted);

        let (molecule, basis) = closed_shell(&tilted(&CO2), ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        assert_eq!(
            block_sizes(&adapted),
            sizes(&[
                ("σg", 10),
                ("σu", 8),
                ("πgx", 4),
                ("πgy", 4),
                ("πux", 5),
                ("πuy", 5),
                ("δgx", 2),
                ("δgy", 2),
                ("δux", 1),
                ("δuy", 1),
            ])
        );
        check(&molecule, &adapted);
    }

    #[test]
    fn test_atom() {
        // O 3s2p1d: s and d are g, p is u.
        let (molecule, basis) = closed_shell(&O, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        assert_eq!(
            block_sizes(&adapted),
            sizes(&[
                ("σg", 4),
                ("σu", 2),
                ("πgx", 1),
                ("πgy", 1),
                ("πux", 2),
                ("πuy", 2),
                ("δgx", 1),
                ("δgy", 1),
            ])
        );
        check(&molecule, &adapted);
    }

    #[test]
    fn test_no_symmetry() {
        // Spherical functions stay as they are; Cartesian d shells are split into d and r².
        let water = [("O", [0.0, 0.0, 0.0]), ("H", [0.0, 1.43, 1.1]), ("H", [0.0, -1.43, 1.1])];
        let molecule = molecule(&water, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        assert_eq!(adapted.transform(), &Matrix::identity(basis.n_functions()));
        assert_eq!(block_sizes(&adapted), sizes(&[("a", 24)]));

        let basis = ao_basis(&molecule, CC_PVDZ, ShellKind::Cartesian);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        assert_eq!(block_sizes(&adapted), sizes(&[("a", 25)]));
        check(&molecule, &adapted);
    }

    #[test]
    fn test_planar() {
        // Water in the yz plane, HNO in general orientation: per atom with 3s2p1d the s, the two
        // in-plane p and the d with even |m| about the normal are a′, the other p and two d a″;
        // H 2s1p gives 4 a′ and 1 a″.
        let water = [("O", [0.0, 0.0, 0.0]), ("H", [0.0, 1.43, 1.1]), ("H", [0.0, -1.43, 1.1])];
        let hno = [("N", [0.0, 0.0, 0.0]), ("O", [2.29, 0.0, 0.0]), ("H", [-0.618, 1.902, 0.0])];
        for (atoms, expected) in [
            (water.to_vec(), [("a′", 18), ("a″", 6)]),
            (tilted(&water), [("a′", 18), ("a″", 6)]),
            (tilted(&hno), [("a′", 24), ("a″", 9)]),
        ] {
            for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
                let (molecule, basis) = closed_shell(&atoms, kind);
                let symmetry = Symmetry::detect(&molecule, &basis);
                assert!(matches!(symmetry, Symmetry::Planar(_)), "{symmetry:?}");
                let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
                if kind == ShellKind::Spherical {
                    assert_eq!(block_sizes(&adapted), sizes(&expected));
                }
                check(&molecule, &adapted);
            }
        }
    }

    #[test]
    fn test_plane_of_linear_molecule() {
        // A plane containing the axis of N2, as at the collinear points of a scan: per N atom
        // 10 a′ and 4 a″.
        let (molecule, basis) = closed_shell(&tilted(&N2), ShellKind::Spherical);
        let Symmetry::Linear(linear) = Symmetry::detect(&molecule, &basis) else {
            panic!("N2 is linear");
        };
        let plane = PlanarSymmetry::new(linear.origin(), linear.perpendicular());
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::Planar(plane), &basis);
        assert_eq!(block_sizes(&adapted), sizes(&[("a′", 20), ("a″", 8)]));
        check(&molecule, &adapted);
    }

    #[test]
    #[should_panic(expected = "is not in the plane")]
    fn test_off_plane_panics() {
        // The plane z = 0 is perpendicular to N2 and contains neither atom.
        let (_, basis) = closed_shell(&N2, ShellKind::Spherical);
        let plane = PlanarSymmetry::new([0.0; 3], [0.0, 0.0, 1.0]);
        SymmetryAdaptedBasis::new(&Symmetry::Planar(plane), &basis);
    }

    #[test]
    #[should_panic(expected = "is not on the axis")]
    fn test_other_basis_panics() {
        let (molecule, basis) = closed_shell(&N2, ShellKind::Spherical);
        let symmetry = Symmetry::detect(&molecule, &basis);
        let (_, other) = closed_shell(
            &HCN.map(|(symbol, [x, y, z])| (symbol, [x + 0.5, y, z])),
            ShellKind::Spherical,
        );
        SymmetryAdaptedBasis::new(&symmetry, &other);
    }
}
