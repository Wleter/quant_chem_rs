//! Densities and matrices over functions with a definite angular momentum about the axis of a
//! linear molecule.
//!
//! The adapted functions `c` and `s`, which go as `cos(mφ)` and `sin(mφ)` with the azimuth `φ`
//! about the axis, are combined into `χ_±m = (c ± i s)/√2`, whose complex conjugates are `χ_∓m`.
//! Functions with `m = 0` stay as they are. In all indices `χ_m` has the place of `c` and `χ_−m`
//! that of `s`. The conjugate of the function `p` is written `p̄`.
//!
//! A density over the real functions becomes the Hermitian matrix `Z` in
//! `D(r, r') = Σ_pq Z_pq χ_p(r) χ_q(r')*`, and the matrix of an operator the Hermitian matrix
//! `L_pq = ∫ χ_p Ĵ χ_q*`. Both consist of a real symmetric and an imaginary antisymmetric part:
//!
//! - The real part comes from the elements between two functions `c` or two functions `s`, which
//!   don't change under the reflection `φ → −φ`. It obeys `Z_p̄q̄ = Z_pq`.
//! - The imaginary part comes from those between `c` and `s`, which change their sign. It obeys
//!   `Z_p̄q̄ = −Z_pq`. A density with the symmetry of the molecule has none.
//!
//! The integrals are real, so the matrix of each part of the density is the same part of the
//! matrix. If all functions are real, there is only the real part, and it is the matrix over the
//! adapted functions itself.
//!
//! # Antisymmetric matrices
//!
//! The matrix given for the exchange of complex orbitals over the real functions is antisymmetric.
//! `Z` and `L` are defined by the same sums, and both parts come from the same elements and behave
//! in the same way for the conjugate functions. But `Z` is the opposite of its Hermitian conjugate,
//! so the real part is antisymmetric and the imaginary one symmetric.
//!
//! # Blocks of `m` and `−m`
//!
//! In [`DensityForm::Axial`] the given matrix is `Z` itself, which is real. It is the sum of the
//! real part above, the average of `Z_pq` and `Z_p̄q̄`, and half of their difference, which is
//! symmetric and obeys `Z_p̄q̄ = −Z_pq`. For the difference `D(r, r') = −D(r', r)`, so it has no
//! Coulomb matrix. This holds for elements between any two angular momenta. If `Z` is
//! antisymmetric, so are both parts.
//!
//! The matrix of an operator in this form has the elements `∫ χ_p* Ĵ χ_q` between the orbitals
//! themselves, but `L_pq` is that between their conjugates, `∫ χ_p Ĵ χ_q*` = `∫ χ_p̄* Ĵ χ_q̄`. So the
//! result is `L_p̄q̄`: the real part of `L` minus its part for the difference.

use std::cmp::Ordering;
use std::f64::consts::{
    FRAC_1_SQRT_2,
    SQRT_2,
};
use std::ops::Range;

use qc_integral::PairBlock;
use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_symmetry::{
    Irrep,
    Symmetry,
    SymmetryAdaptedBasis,
};

use crate::DensityForm;
use crate::adapted::{
    AdaptedFunctions,
    BlockDensity,
};
use crate::symmetric::IndexSymmetry;

/// The functions over which integrals are stored, in the order of the storage. They are real or
/// have a definite angular momentum.
#[derive(Debug)]
pub(crate) struct AxialFunctions {
    /// The real functions in the places of these.
    pub(crate) adapted: AdaptedFunctions,
    /// The functions of each irrep.
    blocks: Vec<AxialBlock>,
    /// For each function its conjugate.
    conjugates: Vec<usize>,
    /// Whether all functions are real.
    is_real: bool,
    /// What the matrices over the basis functions stand for.
    form: DensityForm,
}

/// The functions of one irrep.
#[derive(Clone, Debug)]
struct AxialBlock {
    kind: AngularKind,
    functions: Range<usize>,
    /// The irrep of the conjugate functions.
    inverse: usize,
    /// The conjugate functions, in the same order.
    conjugates: Range<usize>,
}

impl AxialBlock {
    /// Returns the places of the real functions `c` and `s` that these functions are made of. Both
    /// are the functions themselves if these are real.
    fn cosines_and_sines(&self) -> [Range<usize>; 2] {
        match self.kind {
            AngularKind::Zero | AngularKind::Positive => [self.functions.clone(), self.conjugates.clone()],
            AngularKind::Negative => [self.conjugates.clone(), self.functions.clone()],
        }
    }
}

/// The dependence of functions on the azimuth, and of the real functions in their places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AngularKind {
    /// `m = 0`, the functions are real.
    Zero,
    /// `m > 0`, in the place of a cosine.
    Positive,
    /// `m < 0`, in the place of a sine.
    Negative,
}

impl AngularKind {
    /// Returns the sign of `m`.
    fn sign(self) -> f64 {
        match self {
            Self::Zero => 0.0,
            Self::Positive => 1.0,
            Self::Negative => -1.0,
        }
    }
}

/// Which part of a matrix over the functions a real matrix is, given by its behaviour when the
/// indices are exchanged and when both functions are replaced by their conjugates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    /// Symmetric, the same for the conjugates: the real part for a symmetric matrix over the real
    /// functions, or the average of the elements for `m` and those for `−m`.
    Real,
    /// Antisymmetric, with the opposite sign for the conjugates: the imaginary part for a symmetric
    /// matrix over the real functions, or half the difference between the elements for `m` and
    /// those for `−m` of an antisymmetric matrix.
    Imaginary,
    /// Symmetric, with the opposite sign for the conjugates: half the difference between the
    /// elements for `m` and those for `−m` of a symmetric matrix, or the imaginary part for an
    /// antisymmetric matrix over the real functions.
    Difference,
    /// Antisymmetric, the same for the conjugates: the real part for an antisymmetric matrix over
    /// the real functions, or the average of the elements for `m` and those for `−m`.
    Antisymmetric,
}

impl Part {
    /// Returns how the part changes when its indices are exchanged.
    pub(crate) fn index_symmetry(self) -> IndexSymmetry {
        match self {
            Self::Real | Self::Difference => IndexSymmetry::Symmetric,
            Self::Imaginary | Self::Antisymmetric => IndexSymmetry::Antisymmetric,
        }
    }

    /// Returns whether an element stays the same if both functions are replaced by their
    /// conjugates. Otherwise its sign changes.
    fn is_even(self) -> bool {
        matches!(self, Self::Real | Self::Antisymmetric)
    }

    /// Returns the factor that an element gets if both functions are replaced by their conjugates.
    pub(crate) fn sign_of_conjugate(self) -> f64 {
        if self.is_even() { 1.0 } else { -1.0 }
    }
}

/// The parts of several densities, see [`AxialFunctions::densities`].
pub(crate) struct DensityParts {
    /// Those of the first density, then those of the second one, and so on.
    pub(crate) parts: Vec<(Part, BlockDensity)>,
    /// The number of parts of each density.
    counts: Vec<usize>,
    /// That of the densities over the basis functions.
    symmetry: IndexSymmetry,
}

impl AxialFunctions {
    /// `irreps` has the functions of `adapted` for each irrep in the order of the storage, as
    /// [`EriBlocks::irreps`](qc_integral::EriBlocks::irreps).
    pub(crate) fn new(adapted: &SymmetryAdaptedBasis<'_>, irreps: &[(Irrep, Vec<usize>)]) -> Self {
        let adapted = AdaptedFunctions::new(adapted, irreps);
        let ranges = &adapted.irreps;
        let block = |(index, (irrep, _)): (usize, &(Irrep, Vec<usize>))| {
            let inverse = irreps.iter().position(|(other, _)| *other == irrep.inverse());
            let inverse = inverse.expect("both functions of a pair are in the basis");
            AxialBlock {
                // The irrep with m > 0 comes before that with −m.
                kind: match index.cmp(&inverse) {
                    Ordering::Equal => AngularKind::Zero,
                    Ordering::Less => AngularKind::Positive,
                    Ordering::Greater => AngularKind::Negative,
                },
                functions: ranges[index].clone(),
                inverse,
                // Functions with m and −m are in the same order.
                conjugates: ranges[inverse].clone(),
            }
        };
        let blocks: Vec<AxialBlock> = irreps.iter().enumerate().map(block).collect();
        Self {
            conjugates: blocks.iter().flat_map(|block| block.conjugates.clone()).collect(),
            is_real: blocks.iter().all(|block| block.kind == AngularKind::Zero),
            form: DensityForm::Real,
            blocks,
            adapted,
        }
    }

    /// Returns the functions for densities in [`DensityForm::Axial`]. `adapted` are those that they
    /// were made for.
    ///
    /// # Panics
    ///
    /// Panics if `adapted` doesn't have the symmetry of a linear molecule, or if these are real
    /// functions in spite of an angular momentum.
    pub(crate) fn for_axial_densities(self, adapted: &SymmetryAdaptedBasis<'_>) -> Self {
        assert!(
            matches!(adapted.symmetry(), Symmetry::Linear(_)),
            "only the orbitals of a linear molecule have an angular momentum about its axis"
        );
        let has_angular_momentum = adapted.blocks().iter().any(|block| {
            let irrep = block.label().axial_irrep();
            irrep != irrep.inverse()
        });
        assert!(
            has_angular_momentum != self.is_real,
            "the integrals must be over functions with a definite angular momentum"
        );
        Self {
            form: DensityForm::Axial,
            ..self
        }
    }

    /// Returns what the matrices over the basis functions stand for.
    pub(crate) fn form(&self) -> DensityForm {
        self.form
    }

    /// Returns whether all functions are real.
    pub(crate) fn is_real(&self) -> bool {
        self.is_real
    }

    /// Returns the parts of the matrices `densities` over the basis functions, with the given
    /// `symmetry`, that differ from zero. The part that stays the same for the conjugate functions
    /// is always there.
    ///
    /// # Panics
    ///
    /// Panics if a density is not a matrix over the basis functions with this symmetry.
    pub(crate) fn densities(&self, densities: &[MatrixRef<'_>], symmetry: IndexSymmetry) -> DensityParts {
        let parts = densities.iter().map(|&density| self.density(density, symmetry));
        let parts: Vec<Vec<(Part, BlockDensity)>> = parts.collect();
        DensityParts {
            counts: parts.iter().map(Vec::len).collect(),
            parts: parts.into_iter().flatten().collect(),
            symmetry,
        }
    }

    /// Returns the parts of one density.
    fn density(&self, density: MatrixRef<'_>, symmetry: IndexSymmetry) -> Vec<(Part, BlockDensity)> {
        let real = self.adapted.transformed_density(density, symmetry);
        let irreps = &self.adapted.irreps;
        let largest = real.max_abs();
        let even = match symmetry {
            IndexSymmetry::Symmetric => Part::Real,
            IndexSymmetry::Antisymmetric => Part::Antisymmetric,
        };
        if self.is_real {
            return vec![(even, BlockDensity::new(real, irreps, largest))];
        }
        let odd = match (self.form, symmetry) {
            (DensityForm::Real, IndexSymmetry::Symmetric) | (DensityForm::Axial, IndexSymmetry::Antisymmetric) => {
                Part::Imaginary
            }
            (DensityForm::Real, IndexSymmetry::Antisymmetric) | (DensityForm::Axial, IndexSymmetry::Symmetric) => {
                Part::Difference
            }
        };
        let parts = match self.form {
            DensityForm::Real => [even, odd].map(|part| (part, self.hermitian_part(part, &real))),
            DensityForm::Axial => [even, odd].map(|part| {
                let mut matrix = self.with_conjugate(part, &real);
                matrix.as_mut_slice().iter_mut().for_each(|x| *x *= 0.5);
                (part, matrix)
            }),
        };
        let parts = parts.map(|(part, matrix)| (part, BlockDensity::new(matrix, irreps, largest)));
        let is_needed = |(part, density): &(Part, BlockDensity)| {
            part.is_even() || density.connects.iter().flatten().any(|&connects| connects)
        };
        parts.into_iter().filter(is_needed).collect()
    }

    /// Returns the real or the imaginary part of `Z = A D A†` for the density `D` = `real` over the
    /// real functions: the real one if `part` stays the same for the conjugate functions.
    ///
    /// Since `c = (χ_m + χ_−m)/√2` and `s = −i (χ_m − χ_−m)/√2`, the row of `A` for `χ_±m` has the
    /// elements `1/√2` for `c` and `∓i/√2` for `s`.
    fn hermitian_part(&self, part: Part, real: &Matrix) -> Matrix {
        let factor = |kind| if kind == AngularKind::Zero { 1.0 } else { FRAC_1_SQRT_2 };
        let n = real.nrows();
        let mut hermitian = Matrix::zeros(n, n);
        for block_q in &self.blocks {
            let [c_q, s_q] = block_q.cosines_and_sines();
            for ((q, c_q), s_q) in block_q.functions.clone().zip(c_q).zip(s_q) {
                let target = &mut hermitian.as_mut_slice()[q * n..][..n];
                for block_p in &self.blocks {
                    let factor = factor(block_p.kind) * factor(block_q.kind);
                    let [c_p, s_p] = block_p.cosines_and_sines();
                    // Two columns of D with the factors of their elements.
                    let (x, y) = if part.is_even() {
                        (
                            (&column(real, c_q)[c_p], factor),
                            (&column(real, s_q)[s_p], factor * block_p.kind.sign() * block_q.kind.sign()),
                        )
                    } else {
                        (
                            (&column(real, s_q)[c_p], factor * block_q.kind.sign()),
                            (&column(real, c_q)[s_p], -factor * block_p.kind.sign()),
                        )
                    };
                    write_sum(&mut target[block_p.functions.clone()], x, y);
                }
            }
        }
        hermitian
    }

    /// Returns the matrix over the basis functions of an operator for each of the `densities`,
    /// given the matrices that it has for their parts.
    pub(crate) fn matrices(&self, densities: &DensityParts, matrices: Vec<Matrix>) -> Vec<Matrix> {
        let mut parts = densities.parts.iter().map(|&(part, _)| part).zip(matrices);
        let counts = densities.counts.iter();
        counts
            .map(|&count| self.matrix(&parts.by_ref().take(count).collect::<Vec<_>>(), densities.symmetry))
            .collect()
    }

    /// Returns the matrix over the basis functions, with the given `symmetry`, of an operator given
    /// by the `parts` of its matrix `L`.
    fn matrix(&self, parts: &[(Part, Matrix)], symmetry: IndexSymmetry) -> Matrix {
        let mut real = Matrix::zeros(self.conjugates.len(), self.conjugates.len());
        for (part, matrix) in parts {
            if self.is_real || self.form == DensityForm::Axial {
                // L_p̄q̄ in the second case.
                real.add_scaled(part.sign_of_conjugate(), matrix);
            } else {
                self.add_real_matrix(*part, matrix, &mut real);
            }
        }
        self.adapted.matrix(&real, symmetry)
    }

    /// Adds the matrix over the real functions that belongs to the given part of `L` to `real`.
    ///
    /// With `c = (χ_m + χ_−m)/√2` and `s = −i (χ_m − χ_−m)/√2`, an element between two of them is a
    /// sum over the functions with `±m` in both. Of its terms, those for the conjugates of both
    /// functions are equal, which leaves `L_pq` and `L_pq̄`.
    fn add_real_matrix(&self, part: Part, matrix: &Matrix, real: &mut Matrix) {
        let factor = |kind| if kind == AngularKind::Zero { 1.0 } else { SQRT_2 };
        let n = real.nrows();
        for block_q in &self.blocks {
            for block_p in &self.blocks {
                let is_sine = [block_p, block_q].map(|block| block.kind == AngularKind::Negative);
                let sign = match (part.is_even(), is_sine) {
                    (true, [false, false]) => 1.0,
                    (true, [true, true]) | (false, [false, true]) => -1.0,
                    // Zero, or the transpose of an element of the last case.
                    _ => continue,
                };
                let factor = 0.5 * factor(block_p.kind) * factor(block_q.kind);
                let functions = block_p.functions.clone();
                for (q, conjugate_q) in block_q.functions.clone().zip(block_q.conjugates.clone()) {
                    let x = &column(matrix, q)[functions.clone()];
                    let y = &column(matrix, conjugate_q)[functions.clone()];
                    if part.is_even() {
                        let target = &mut real.as_mut_slice()[q * n..][functions.clone()];
                        for ((target, x), y) in target.iter_mut().zip(x).zip(y) {
                            *target += factor * (x + sign * y);
                        }
                    } else {
                        for ((p, x), y) in functions.clone().zip(x).zip(y) {
                            let value = factor * (x + sign * y);
                            real[(p, q)] += value;
                            real[(q, p)] -= part.index_symmetry().sign() * value;
                        }
                    }
                }
            }
        }
    }

    /// Returns whether the pairs in `block` contribute to the Coulomb matrix of `density`, the
    /// given `part` of a whole one.
    pub(crate) fn is_needed_for_coulomb(&self, (part, density): &(Part, BlockDensity), block: &PairBlock) -> bool {
        // The two orders of a pair cancel each other for the difference between m and −m. Those of
        // antisymmetric densities are not asked for.
        *part != Part::Difference && density.connects[self.blocks[block.p].inverse][block.q]
    }

    /// Returns the density for sums over the integrals `(pq|r̄s̄)` with the stored `pairs` `rs`:
    /// `Z_r̄s + Z_s̄r`, or `Z_r̄r` if both functions are the same.
    pub(crate) fn packed_density(&self, density: &Matrix, pairs: &[(usize, usize)]) -> Vec<f64> {
        let (n, elements) = (density.nrows(), density.as_slice());
        let packed = pairs.iter().map(|&(r, s)| {
            let factor = if r == s { 1.0 } else { 2.0 };
            factor * elements[self.conjugates[r] + s * n]
        });
        packed.collect()
    }

    /// Writes the elements `∫ χ_p Ĵ χ_q` = `L_pq̄`, given as `packed` for the stored `pairs` `pq`,
    /// to all places in the `part` of `L` that they determine.
    pub(crate) fn unpack(&self, part: Part, packed: &[f64], pairs: &[(usize, usize)], matrix: &mut Matrix) {
        for (&(p, q), &value) in pairs.iter().zip(packed) {
            let (conjugate_p, conjugate_q) = (self.conjugates[p], self.conjugates[q]);
            matrix[(p, conjugate_q)] = value;
            matrix[(q, conjugate_p)] = value;
            if !self.is_real {
                matrix[(conjugate_p, q)] = part.sign_of_conjugate() * value;
                matrix[(conjugate_q, p)] = part.sign_of_conjugate() * value;
            }
        }
    }

    /// Returns the sum of `matrix` and the same matrix for the conjugates of both functions, with
    /// the sign of `part`.
    pub(crate) fn with_conjugate(&self, part: Part, matrix: &Matrix) -> Matrix {
        let n = matrix.nrows();
        let mut sum = matrix.clone();
        for (q, &conjugate_q) in self.conjugates.iter().enumerate() {
            let target = &mut sum.as_mut_slice()[q * n..][..n];
            let conjugate = column(matrix, conjugate_q);
            for block in &self.blocks {
                let conjugate = &conjugate[block.conjugates.clone()];
                for (target, x) in target[block.functions.clone()].iter_mut().zip(conjugate) {
                    *target += part.sign_of_conjugate() * x;
                }
            }
        }
        sum
    }
}

fn column(matrix: &Matrix, index: usize) -> &[f64] {
    let n = matrix.nrows();
    &matrix.as_slice()[index * n..][..n]
}

/// Sets `target` to the sum of the vectors `x` and `y`, each multiplied by its factor.
///
/// A vector with the factor 0 doesn't count, whatever its elements.
fn write_sum(target: &mut [f64], (x, factor_x): (&[f64], f64), (y, factor_y): (&[f64], f64)) {
    for (target, x) in target.iter_mut().zip(x) {
        *target = if factor_x == 0.0 { 0.0 } else { factor_x * x };
    }
    if factor_y != 0.0 {
        for (target, y) in target.iter_mut().zip(y) {
            *target += factor_y * y;
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        ao_basis,
        molecule,
    };
    use qc_integral::EriBlocks;
    use qc_parallel::Threads;
    use qc_shell::ShellKind;
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::*;
    use crate::in_core_blocks::tests::N2;
    use crate::test_utils::{
        antisymmetric_matrix,
        symmetric_matrix,
    };

    /// Calls `check` with the functions of N2 in cc-pVDZ, which have `|m|` up to 2.
    fn with_functions(check: impl FnOnce(&AxialFunctions)) {
        let molecule = molecule(&N2, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        let eri = EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        check(&AxialFunctions::new(&adapted, eri.irreps()));
    }

    /// The real and imaginary part of the coefficient of each real function `u` in `χ_p`.
    fn coefficient(functions: &AxialFunctions, u: usize, p: usize) -> [f64; 2] {
        let conjugate = functions.conjugates[p];
        match functions
            .blocks
            .iter()
            .find(|block| block.functions.contains(&p))
            .unwrap()
            .kind
        {
            AngularKind::Zero if u == p => [1.0, 0.0],
            AngularKind::Positive if u == p => [FRAC_1_SQRT_2, 0.0],
            AngularKind::Positive if u == conjugate => [0.0, FRAC_1_SQRT_2],
            AngularKind::Negative if u == conjugate => [FRAC_1_SQRT_2, 0.0],
            AngularKind::Negative if u == p => [0.0, -FRAC_1_SQRT_2],
            _ => [0.0, 0.0],
        }
    }

    #[test]
    fn test_parts_vs_definition() {
        let n = |functions: &AxialFunctions| functions.conjugates.len();
        with_functions(|functions| {
            check_parts(functions, &symmetric_matrix(n(functions), 5), [Part::Real, Part::Imaginary]);
            let antisymmetric = antisymmetric_matrix(n(functions), 5);
            check_parts(functions, &antisymmetric, [Part::Antisymmetric, Part::Difference]);
        });
    }

    /// Checks that `parts` are the real and the imaginary part of the matrix over the functions
    /// with a definite angular momentum for the matrix `real` over the real functions, in both
    /// directions.
    fn check_parts(functions: &AxialFunctions, real: &Matrix, parts: [Part; 2]) {
        let n = functions.conjugates.len();
        assert!(!functions.is_real());
        let [re, im] = [0, 1].map(|i| Matrix::from_fn(n, n, |u, p| coefficient(functions, u, p)[i]));
        let [z_re, z_im] = parts.map(|part| functions.hermitian_part(part, real));

        // D = V Z V†, whose imaginary part vanishes, with the coefficients V of the functions.
        let mut density = &(&re * &z_re) * re.transpose();
        density.add_scaled(1.0, &(&(&im * &z_re) * im.transpose()));
        density.add_scaled(-1.0, &(&(&im * &z_im) * re.transpose()));
        density.add_scaled(1.0, &(&(&re * &z_im) * im.transpose()));
        assert_approx_eq!(abs mat => density, real, 1e-14);

        // L = Vᵀ J V* for an operator with the matrix J.
        let mut l_re = &(re.transpose() * real) * &re;
        l_re.add_scaled(1.0, &(&(im.transpose() * real) * &im));
        let mut l_im = &(im.transpose() * real) * &re;
        l_im.add_scaled(-1.0, &(&(re.transpose() * real) * &im));
        let mut back = Matrix::zeros(n, n);
        functions.add_real_matrix(parts[0], &l_re, &mut back);
        functions.add_real_matrix(parts[1], &l_im, &mut back);
        assert_approx_eq!(abs mat => back, real, 1e-14);

        for (part, matrix) in parts.into_iter().zip([&z_re, &z_im]) {
            assert!(matrix.max_abs() > 0.1);
            for (p, q) in (0..n).flat_map(|p| (0..n).map(move |q| (p, q))) {
                let conjugate = matrix[(functions.conjugates[p], functions.conjugates[q])];
                assert_eq!(conjugate, part.sign_of_conjugate() * matrix[(p, q)], "{part:?} {p}, {q}");
                assert_eq!(
                    matrix[(q, p)],
                    part.index_symmetry().sign() * matrix[(p, q)],
                    "{part:?} {p}, {q}"
                );
            }
        }
    }
}
