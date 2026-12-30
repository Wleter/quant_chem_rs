//! Electron-repulsion integrals over symmetry-adapted functions as products of vectors, in blocks.

use qc_matrix::MatrixRef;
use qc_symmetry::{
    Irrep,
    SymmetryAdaptedBasis,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::DensityFittingError;
use crate::eri_factors::cholesky::SCREENING_FACTOR;
use crate::eri_tensor::{
    EriTensor,
    PRIMITIVE_THRESHOLD_FACTOR,
};
use crate::screened_pairs::ScreenedPairs;
use crate::symmetry_pairs::{
    FunctionPairs,
    PairBlock,
    PairMap,
    PairSet,
    adapted_groups,
};

mod cholesky;
mod density_fitting;

/// Approximate electron-repulsion integrals `(pq|rs)` (chemists' notation) over the functions of a
/// [`SymmetryAdaptedBasis`], held in memory as vectors `L_P` over function pairs, without the
/// elements that vanish by symmetry.
///
/// The integrals are
///
/// `(pq|rs) ≈ Σ_P L_pq,P L_rs,P`
///
/// as in [`EriFactors`](crate::EriFactors). Each vector has an [`Irrep`], and its elements vanish
/// unless the product of the irreps of `p` and `q` is this one. With `n` irreps of similar size,
/// `1/n` of the elements is left.
///
/// # Order of the elements
///
/// The pairs `pq` have the order of [`EriBlocks`](crate::EriBlocks#order-of-the-elements): sorted
/// by the product of their irreps, then by the irrep of `p`. The vectors are sorted by their
/// irreps, so [`blocks`](Self::blocks) has a matrix for each product. With a single irrep this is
/// the order of [`EriFactors`](crate::EriFactors).
///
/// # Memory
///
/// The elements are reserved from a [`MemoryBudget`] and held for the lifetime of the vectors. The
/// type is deliberately not `Clone`: a copy would double the memory outside the budget.
#[derive(Debug)]
pub struct EriFactorBlocks<'a> {
    adapted: &'a SymmetryAdaptedBasis<'a>,
    pairs: FunctionPairs,
    /// The vectors for each product of irreps.
    vectors: Vec<Vectors>,
}

/// Vectors one after another, and their share of the budget.
type Vectors = (Vec<f64>, MemoryReservation);

/// The vectors of an [`EriFactorBlocks`] with the same irrep, see [`EriFactorBlocks::blocks`].
#[derive(Clone, Copy, Debug)]
pub struct EriFactorBlock<'a> {
    /// The irrep of the vectors, the product of the irreps of the two functions of each pair.
    pub irrep: Irrep,
    /// The pairs, grouped by the irreps of their functions, in ascending [`start`](PairBlock::start)
    /// without gaps.
    pub pair_blocks: &'a [PairBlock],
    /// The number of pairs.
    pub n_pairs: usize,
    /// The vectors as the columns of a matrix with a row for each pair, in atomic units (their
    /// products are in Eₕ). There can be none.
    pub vectors: MatrixRef<'a>,
    /// The elements of `vectors`.
    values: &'a [f64],
}

impl<'a> EriFactorBlock<'a> {
    /// Returns the elements of the vectors, one vector after the other.
    pub fn as_slice(&self) -> &'a [f64] {
        self.values
    }

    /// Returns the vector with the index `p`, column `p` of [`vectors`](Self::vectors).
    ///
    /// # Panics
    ///
    /// Panics if there are not more than `p` vectors.
    pub fn vector(&self, p: usize) -> &'a [f64] {
        &self.values[p * self.n_pairs..][..self.n_pairs]
    }
}

impl<'a> EriFactorBlocks<'a> {
    /// Computes the vectors by a Cholesky decomposition of the integrals over the functions of
    /// `adapted`, such that each integral is reproduced to within `threshold` (in Eₕ).
    ///
    /// The integrals between pairs with different products of irreps vanish, so the matrix
    /// `(pq|rs)` is decomposed for each product separately, as in
    /// [`EriFactors::cholesky`](crate::EriFactors::cholesky). The approximate integrals have the
    /// symmetry of the adapted functions exactly. They differ from those computed without symmetry
    /// or with another one by up to about `threshold`, and so do energies.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the vectors don't fit in `budget` or can't be allocated. Their
    /// number is known only at the end, so this can happen after most of the work.
    ///
    /// # Panics
    ///
    /// Panics if `threshold` is not finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_integral::{
    ///     EriBlocks,
    ///     EriFactorBlocks,
    /// };
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    /// use qc_symmetry::{
    ///     PlanarSymmetry,
    ///     Symmetry,
    ///     SymmetryAdaptedBasis,
    /// };
    /// use qc_utils::memory::MemoryBudget;
    ///
    /// // A p shell in the plane z = 0: two functions are even (a′), and one is odd (a″).
    /// let p = Shell::new([0.0; 3], 1, ShellKind::Spherical, vec![0.8], vec![1.0])?;
    /// let basis = AoBasis::new(vec![p]);
    /// let plane = PlanarSymmetry::new([0.0; 3], [0.0, 0.0, 1.0]);
    /// let adapted = SymmetryAdaptedBasis::new(&Symmetry::Planar(plane), &basis);
    /// let budget = MemoryBudget::unlimited();
    /// let factors = EriFactorBlocks::cholesky(&adapted, 1e-10, &budget)?;
    ///
    /// // Three pairs a′a′ and one a″a″ are even, two pairs a″a′ are odd.
    /// let blocks: Vec<_> = factors.blocks().collect();
    /// assert_eq!([blocks[0].n_pairs, blocks[1].n_pairs], [4, 2]);
    /// // The first even pair is that of the first even function with itself.
    /// let vectors = blocks[0].vectors;
    /// let integral: f64 = (0..vectors.ncols()).map(|p| vectors[(0, p)].powi(2)).sum();
    /// let exact = EriBlocks::compute(&adapted, 0.0, &budget)?.get(0, 0, 0, 0);
    /// assert!((integral - exact).abs() < 1e-10);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn cholesky(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        threshold: f64,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        assert!(
            threshold.is_finite() && threshold > 0.0,
            "the Cholesky threshold must be finite and positive, got {threshold}"
        );
        let pairs = FunctionPairs::new(adapted);
        let mut shell_pairs = ShellPairs::new(adapted, &pairs, SCREENING_FACTOR * threshold);
        let vectors = cholesky::decompose(&pairs, &mut shell_pairs, threshold, budget)?;
        Ok(Self { adapted, pairs, vectors })
    }

    /// Computes the vectors by density fitting (resolution of the identity) with the functions of
    /// `auxiliary`, which must be adapted to the same symmetry as `adapted`.
    ///
    /// The fitted integrals are those of
    /// [`EriFactors::density_fitting`](crate::EriFactors::density_fitting), up to rounding errors.
    /// A product `φ_p φ_q` only needs the auxiliary functions whose irrep is the product of those
    /// of `p` and `q`, and there is one vector for each of these functions. Combinations of
    /// auxiliary functions that nearly vanish are left out, as are functions with an irrep that no
    /// product has.
    ///
    /// # Errors
    ///
    /// Returns [`DensityFittingError::Memory`] if the vectors don't fit in `budget` or can't be
    /// allocated, before any integral with the functions of `adapted` and `auxiliary` together is
    /// computed, and [`DensityFittingError::Metric`] if the matrix `(P|Q)` can't be diagonalised.
    ///
    /// # Panics
    ///
    /// Panics if the [symmetries](SymmetryAdaptedBasis::symmetry) of `adapted` and `auxiliary`
    /// differ, for example in the direction of a plane or an axis. Functions with the same irrep
    /// would then not belong together.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_integral::{
    ///     EriBlocks,
    ///     EriFactorBlocks,
    /// };
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    /// use qc_symmetry::{
    ///     PlanarSymmetry,
    ///     Symmetry,
    ///     SymmetryAdaptedBasis,
    /// };
    /// use qc_utils::memory::MemoryBudget;
    ///
    /// let shell = |l, exponent| Shell::new([0.0; 3], l, ShellKind::Spherical, vec![exponent], vec![1.0]);
    /// let basis = AoBasis::new(vec![shell(0, 0.8)?, shell(1, 0.3)?]);
    /// // The products of s and p functions on one centre are p functions with the sum of the exponents.
    /// let auxiliary = AoBasis::new(vec![shell(0, 1.6)?, shell(1, 1.1)?]);
    /// let symmetry = Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [0.0, 0.0, 1.0]));
    /// let [basis, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(&symmetry, basis));
    /// let budget = MemoryBudget::unlimited();
    /// let factors = EriFactorBlocks::density_fitting(&basis, &auxiliary, &budget)?;
    /// assert_eq!(factors.n_vectors(), 4);
    ///
    /// // The odd functions are the last ones, and s p_z is the first odd pair.
    /// let odd = factors.blocks().nth(1).unwrap().vectors;
    /// assert_eq!(odd.ncols(), 1);
    /// let exact = EriBlocks::compute(&basis, 0.0, &budget)?.get(3, 0, 3, 0);
    /// assert!((odd[(0, 0)].powi(2) - exact).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn density_fitting(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        auxiliary: &SymmetryAdaptedBasis<'_>,
        budget: &MemoryBudget,
    ) -> Result<Self, DensityFittingError> {
        assert_eq!(
            adapted.symmetry(),
            auxiliary.symmetry(),
            "the basis and the auxiliary basis must be adapted to the same symmetry"
        );
        let primitive_threshold = PRIMITIVE_THRESHOLD_FACTOR * EriTensor::DEFAULT_SCREENING_THRESHOLD;
        let pairs = FunctionPairs::new(adapted);
        let shell_pairs = ShellPairs::new(adapted, &pairs, primitive_threshold);
        let vectors = density_fitting::fit(adapted, &pairs, &shell_pairs, auxiliary, budget)?;
        Ok(Self { adapted, pairs, vectors })
    }

    /// Returns the functions that the pairs refer to.
    pub fn adapted_basis(&self) -> &'a SymmetryAdaptedBasis<'a> {
        self.adapted
    }

    /// Returns the irreps of the functions in the order of the storage, each with the indices of
    /// its adapted functions in this order.
    pub fn irreps(&self) -> &[(Irrep, Vec<usize>)] {
        &self.pairs.irreps
    }

    /// Returns the number of vectors of all irreps together.
    pub fn n_vectors(&self) -> usize {
        self.blocks().map(|block| block.vectors.ncols()).sum()
    }

    /// Returns the vectors of each product of two irreps, in the order of the storage.
    pub fn blocks(&self) -> impl Iterator<Item = EriFactorBlock<'_>> {
        let FunctionPairs {
            products,
            blocks,
            n_pairs,
            ..
        } = &self.pairs;
        let pairs = products.iter().zip(blocks).zip(n_pairs);
        pairs
            .zip(&self.vectors)
            .map(|(((&irrep, pair_blocks), &n_pairs), (values, _))| EriFactorBlock {
                irrep,
                pair_blocks,
                n_pairs,
                // Each product of irreps has at least one pair.
                vectors: MatrixRef::from_column_major_slice(values, n_pairs, values.len() / n_pairs),
                values,
            })
    }
}

/// The pairs of shell groups and how they contribute to the pairs of adapted functions.
#[derive(Debug)]
struct ShellPairs {
    screened: ScreenedPairs,
    maps: Vec<PairMap>,
    sets: Vec<PairSet>,
}

impl ShellPairs {
    /// Prepares the pairs without negligible primitives, see [`ScreenedPairs::from_groups`].
    fn new(adapted: &SymmetryAdaptedBasis<'_>, pairs: &FunctionPairs, primitive_threshold: f64) -> Self {
        let screened = ScreenedPairs::from_groups(&adapted_groups(adapted), primitive_threshold);
        let shell_pairs = screened.pairs().iter();
        let maps: Vec<PairMap> = shell_pairs.map(|pair| PairMap::new(pair, adapted, pairs)).collect();
        let sets = PairSet::split(screened.pairs(), &maps, adapted, pairs);
        Self { screened, maps, sets }
    }
}

#[cfg(test)]
mod tests {
    use qc_basis::BasisSet;
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        DEF2_UNIVERSAL_JKFIT,
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_matrix::Matrix;
    use qc_shell::{
        AoBasis,
        ShellKind,
    };
    use qc_symmetry::Symmetry;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::eri_factors::test_utils::{
        diatomic,
        even_tempered,
        shell,
    };
    use crate::eri_tensor::{
        symmetric_index,
        triangle_len,
    };
    use crate::test_utils::{
        CO_TILTED,
        CO2,
        H2O,
        HNO_TILTED,
        N2,
        N2_TILTED,
    };
    use crate::{
        EriBlocks,
        EriFactors,
    };

    /// Returns the symmetry of `atoms` with `basis`.
    fn symmetry(atoms: &[(&str, [f64; 3])], basis: &AoBasis) -> Symmetry {
        Symmetry::detect(&molecule(atoms, 0, 1), basis)
    }

    /// The nuclei of [`diatomic`].
    fn diatomic_atoms(distance: f64) -> [(&'static str, [f64; 3]); 2] {
        [("N", [0.0; 3]), ("N", [0.3, 0.0, distance])]
    }

    fn cholesky<'a>(adapted: &'a SymmetryAdaptedBasis<'a>, threshold: f64) -> EriFactorBlocks<'a> {
        EriFactorBlocks::cholesky(adapted, threshold, &MemoryBudget::unlimited()).unwrap()
    }

    fn integrals(vectors: MatrixRef<'_>) -> Matrix {
        vectors * vectors.transpose()
    }

    /// Checks the errors of the Cholesky vectors and returns their number for each threshold.
    fn check_cholesky(name: &str, basis: &AoBasis, symmetry: &Symmetry, n_irreps: usize, thresholds: &[f64]) -> Vec<usize> {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let exact = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::unlimited()).unwrap();
        let mut n_vectors = Vec::new();
        for &threshold in thresholds {
            let factors = cholesky(&adapted, threshold);
            assert_eq!(factors.irreps(), exact.irreps());
            assert_eq!(factors.irreps().len(), n_irreps, "{name}");
            assert_eq!(factors.blocks().count(), exact.triangles().count());
            for (block, triangle) in factors.blocks().zip(exact.triangles()) {
                assert_eq!(block.pair_blocks, triangle.pair_blocks);
                assert_eq!(block.n_pairs, triangle.n_pairs);
                for pairs in block.pair_blocks {
                    assert_eq!(factors.irreps()[pairs.p].0 * factors.irreps()[pairs.q].0, block.irrep);
                }
                let computed = integrals(block.vectors);
                for pq in 0..block.n_pairs {
                    for rs in 0..=pq {
                        let error = triangle.values[symmetric_index(pq, rs)] - computed[(pq, rs)];
                        assert!(error.abs() < threshold, "{name}, {threshold:e}: {pq}, {rs}: {error:e}");
                        // The residual is positive semi-definite, up to the neglected integrals.
                        assert!(pq != rs || error > -0.1 * threshold, "{name}, {threshold:e}: {pq}: {error:e}");
                    }
                }
            }
            n_vectors.push(factors.n_vectors());
        }
        assert!(n_vectors.is_sorted_by(|x, y| x < y), "{name}: more accuracy, more vectors");
        n_vectors
    }

    #[test]
    fn test_cholesky_errors_are_below_the_threshold() {
        // Eight irreps and general contractions, near atoms and atoms so far apart that whole sets
        // of shell pairs are neglected.
        for (name, distance) in [("near", 2.5), ("far", 14.0)] {
            let basis = diatomic(distance);
            let symmetry = symmetry(&diatomic_atoms(distance), &basis);
            check_cholesky(name, &basis, &symmetry, 8, &[1e-2, 1e-4, 1e-6, 1e-8, 1e-10]);
        }
    }

    #[test]
    fn test_cholesky_for_molecules() {
        for (atoms, n_irreps) in [
            (&N2_TILTED[..], 8),
            // An atom on the inversion centre beside two that are exchanged.
            (&CO2, 8),
            (&CO_TILTED, 4),
            (&H2O, 2),
            (&HNO_TILTED, 2),
        ] {
            for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
                let basis = ao_basis(&molecule(atoms, 0, 1), CC_PVDZ_HCNO, kind);
                let name = format!("{atoms:?}, {kind:?}");
                check_cholesky(&name, &basis, &symmetry(atoms, &basis), n_irreps, &[1e-3, 1e-6]);
            }
        }
    }

    #[test]
    fn test_cholesky_with_high_l_and_interleaved_shells() {
        // The contracted shells of the second atom are not consecutive, so they are no group,
        // unlike their images on the first one.
        let centers = [[0.0, 0.0, -1.3], [0.0, 0.0, 1.3]];
        let shells = |center| {
            [
                shell(center, 0, &[7.8, 2.2, 0.67], &[0.1, 0.3, 0.6]),
                shell(center, 0, &[7.8, 2.2, 0.67], &[-0.05, -0.2, 0.7]),
                shell(center, 1, &[1.2, 0.3], &[0.4, 0.6]),
                shell(center, 3, &[0.8], &[1.0]),
            ]
        };
        let [[s1, s2, p1, f1], [s3, s4, p2, f2]] = centers.map(shells);
        let basis = AoBasis::new(vec![s1, s2, s3, p1, s4, p2, f1, f2]);
        let atoms = centers.map(|center| ("N", center));
        check_cholesky("interleaved", &basis, &symmetry(&atoms, &basis), 8, &[1e-3, 1e-6, 1e-9]);
    }

    #[test]
    fn test_cholesky_without_symmetry_is_that_of_the_plain_vectors() {
        let basis = ao_basis(&molecule(&H2O, 0, 1), CC_PVDZ_HCNO, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        for threshold in [1e-3, 1e-6, 1e-9] {
            let blocks = cholesky(&adapted, threshold);
            let plain = EriFactors::cholesky(&basis, threshold, &MemoryBudget::unlimited()).unwrap();
            let [block] = blocks.blocks().collect::<Vec<_>>().try_into().unwrap();
            assert_eq!(block.irrep, Irrep::IDENTITY);
            let difference = integrals(block.vectors) - integrals(plain.vectors());
            assert!(difference.max_abs() < threshold, "{threshold:e}: {:e}", difference.max_abs());
        }
    }

    #[test]
    fn test_symmetry_hardly_changes_the_number_of_cholesky_vectors() {
        for atoms in [&N2[..], &CO_TILTED, &H2O] {
            let basis = ao_basis(&molecule(atoms, 0, 1), CC_PVDZ_HCNO, ShellKind::Spherical);
            let adapted = SymmetryAdaptedBasis::new(&symmetry(atoms, &basis), &basis);
            for threshold in [1e-4, 1e-6, 1e-8] {
                let n_vectors = cholesky(&adapted, threshold).n_vectors();
                let plain = EriFactors::cholesky(&basis, threshold, &MemoryBudget::unlimited()).unwrap();
                let difference = n_vectors.abs_diff(plain.n_vectors());
                assert!(
                    20 * difference <= plain.n_vectors(),
                    "{atoms:?}, {threshold:e}: {n_vectors} and {}",
                    plain.n_vectors()
                );
            }
        }
    }

    /// Returns the integrals of `plain` between the pairs of functions of `adapted`, all pairs in
    /// the order of the products of irreps.
    fn transformed(plain: &EriFactors<'_>, adapted: &SymmetryAdaptedBasis<'_>) -> Matrix {
        let pairs = FunctionPairs::new(adapted);
        let n = plain.n_functions();
        let u = adapted.transform();
        let starts: Vec<usize> = (0..pairs.n_pairs.len()).map(|g| pairs.n_pairs[..g].iter().sum()).collect();
        let mut vectors = Matrix::zeros(triangle_len(n), plain.n_vectors());
        for v in 0..plain.n_vectors() {
            let vector = plain.vector(v);
            let matrix = u.transpose() * &Matrix::from_fn(n, n, |i, j| vector[symmetric_index(i, j)]) * u;
            for p in 0..n {
                for q in 0..=p {
                    let position = pairs.position(p, q);
                    vectors[(starts[position.product] + position.index, v)] = matrix[(p, q)];
                }
            }
        }
        integrals(vectors.as_ref())
    }

    /// Compares the fitted integrals with those without symmetry and returns the number of vectors.
    fn check_fitting(name: &str, symmetry: &Symmetry, basis: &AoBasis, auxiliary: &AoBasis, n_irreps: usize) -> usize {
        let budget = MemoryBudget::unlimited();
        let plain = EriFactors::density_fitting(basis, auxiliary, &budget).unwrap();
        let [adapted, auxiliary] = [basis, auxiliary].map(|basis| SymmetryAdaptedBasis::new(symmetry, basis));
        let factors = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &budget).unwrap();
        assert_eq!(factors.irreps().len(), n_irreps, "{name}");
        assert_eq!(factors.n_vectors(), plain.n_vectors(), "{name}");

        let expected = transformed(&plain, &adapted);
        let mut computed = Matrix::zeros(expected.nrows(), expected.ncols());
        let mut start = 0;
        for block in factors.blocks() {
            let n = block.n_pairs;
            computed
                .submatrix_mut(start, start, n, n)
                .copy_from(integrals(block.vectors).as_ref());
            start += n;
        }
        assert_eq!(start, expected.nrows());
        let error = (computed - expected).max_abs();
        assert!(error < 1e-11, "{name}: {error:e}");
        factors.n_vectors()
    }

    #[test]
    fn test_fitting_vs_plain_vectors() {
        let generated = BasisSet::from_bse_json(CC_PVDZ_HCNO).unwrap().autoaux();
        for (atoms, n_irreps) in [(&N2_TILTED[..], 8), (&CO_TILTED, 4), (&HNO_TILTED, 2)] {
            let molecule = molecule(atoms, 0, 1);
            let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
            let auxiliary = generated.ao_basis(&molecule).unwrap();
            check_fitting(&format!("{atoms:?}"), &symmetry(atoms, &basis), &basis, &auxiliary, n_irreps);
        }
        let water = molecule(&H2O, 0, 1);
        let auxiliary = ao_basis(&water, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            let basis = ao_basis(&water, CC_PVDZ_HCNO, kind);
            check_fitting("H2O", &symmetry(&H2O, &basis), &basis, &auxiliary, 2);
            check_fitting("H2O, no symmetry", &Symmetry::None, &basis, &auxiliary, 1);
        }
    }

    #[test]
    fn test_fitting_with_linearly_dependent_auxiliary_functions() {
        // Cartesian auxiliary functions, and each of them twice.
        let basis = diatomic(2.5);
        let symmetry = symmetry(&diatomic_atoms(2.5), &basis);
        let single = even_tempered(2.5, 4);
        let repeated: AoBasis = single.shells().iter().chain(single.shells()).cloned().collect();
        let [expected, n_vectors] = [("single", &single), ("repeated", &repeated)]
            .map(|(name, auxiliary)| check_fitting(name, &symmetry, &basis, auxiliary, 8));
        assert_eq!(n_vectors, expected);
    }

    #[test]
    fn test_auxiliary_functions_with_other_irreps_are_left_out() {
        // The product of s functions is even, so the odd p function of the auxiliary basis has no
        // integrals with it.
        let s = |exponent| shell([0.0; 3], 0, &[exponent], &[1.0]);
        let basis = AoBasis::new(vec![s(0.8)]);
        let auxiliary = AoBasis::new(vec![s(1.6), shell([0.0; 3], 1, &[1.0], &[1.0])]);
        let symmetry = Symmetry::Planar(qc_symmetry::PlanarSymmetry::new([0.0; 3], [0.0, 0.0, 1.0]));
        let [adapted, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(&symmetry, basis));
        let factors = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &MemoryBudget::unlimited()).unwrap();
        assert_eq!((factors.blocks().count(), factors.n_vectors()), (1, 3));
        // (00|00) = 2 √(α/π), exact because the auxiliary s function is the product.
        let expected = 2.0 * (0.8 / std::f64::consts::PI).sqrt();
        let vectors = factors.blocks().next().unwrap().vectors;
        assert_approx_eq!(integrals(vectors)[(0, 0)], expected, 1e-13);
    }

    #[test]
    fn test_memory_is_reserved_and_released() {
        // H2O STO-3G has 6 even functions and 1 odd one: 22 even and 6 odd pairs.
        let water = molecule(&H2O, 0, 1);
        let basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        let auxiliary = ao_basis(&water, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        let symmetry = symmetry(&H2O, &basis);
        let [adapted, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(&symmetry, basis));
        for is_fitted in [false, true] {
            let compute = |budget: &MemoryBudget| {
                if is_fitted {
                    EriFactorBlocks::density_fitting(&adapted, &auxiliary, budget)
                } else {
                    Ok(EriFactorBlocks::cholesky(&adapted, 1e-6, budget)?)
                }
            };
            let budget = MemoryBudget::unlimited();
            let factors = compute(&budget).unwrap();
            assert!(std::ptr::eq(factors.adapted_basis(), &adapted));
            let blocks: Vec<_> = factors.blocks().collect();
            assert_eq!([blocks[0].n_pairs, blocks[1].n_pairs], [22, 6]);
            let bytes = (22 * blocks[0].vectors.ncols() + 6 * blocks[1].vectors.ncols()) * size_of::<f64>();
            assert_eq!(budget.used(), bytes);
            drop(blocks);
            drop(factors);
            assert_eq!(budget.used(), 0);

            assert!(compute(&MemoryBudget::new(bytes)).is_ok());
            // One byte short: the last vectors don't fit, and nothing stays reserved.
            let budget = MemoryBudget::new(bytes - 1);
            let error = compute(&budget).unwrap_err();
            assert!(matches!(
                error,
                DensityFittingError::Memory(MemoryError::ExceedsBudget { limit, .. }) if limit == bytes - 1
            ));
            assert_eq!(budget.used(), 0);
        }
    }

    #[test]
    fn test_no_functions() {
        let empty = AoBasis::new(Vec::new());
        let some = AoBasis::new(vec![shell([0.0; 3], 0, &[0.8], &[1.0])]);
        let [empty, some] = [&empty, &some].map(|basis| SymmetryAdaptedBasis::new(&Symmetry::None, basis));
        let budget = MemoryBudget::unlimited();
        let factors = cholesky(&empty, 1e-6);
        assert_eq!((factors.blocks().count(), factors.n_vectors()), (0, 0));
        for (basis, auxiliary, n_blocks) in [(&empty, &some, 0), (&some, &empty, 1)] {
            let factors = EriFactorBlocks::density_fitting(basis, auxiliary, &budget).unwrap();
            assert_eq!((factors.blocks().count(), factors.n_vectors()), (n_blocks, 0));
        }
    }

    #[test]
    #[should_panic(expected = "must be adapted to the same symmetry")]
    fn test_fitting_with_another_plane_panics() {
        // Both planes contain the only centre, so each fits both bases.
        let basis = AoBasis::new(vec![shell([0.0; 3], 1, &[0.8], &[1.0])]);
        let [adapted, auxiliary] = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]].map(|normal| {
            let plane = qc_symmetry::PlanarSymmetry::new([0.0; 3], normal);
            SymmetryAdaptedBasis::new(&Symmetry::Planar(plane), &basis)
        });
        let _ = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &MemoryBudget::unlimited());
    }

    #[test]
    #[should_panic(expected = "the Cholesky threshold must be finite and positive")]
    fn test_zero_threshold_panics() {
        let basis = AoBasis::new(Vec::new());
        cholesky(&SymmetryAdaptedBasis::new(&Symmetry::None, &basis), 0.0);
    }
}
