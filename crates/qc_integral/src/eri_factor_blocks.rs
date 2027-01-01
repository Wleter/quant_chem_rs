//! Electron-repulsion integrals over symmetry-adapted functions as products of vectors, in blocks.

use qc_matrix::MatrixRef;
use qc_parallel::Threads;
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
    FunctionKind,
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
/// # Functions with a definite angular momentum
///
/// [`cholesky`](Self::cholesky) and [`density_fitting`](Self::density_fitting) give the vectors over
/// the adapted functions themselves, which are real. For linear molecules,
/// [`cholesky_axial`](Self::cholesky_axial) and
/// [`density_fitting_axial`](Self::density_fitting_axial) give them over the functions `χ_m` with a
/// definite angular momentum `m` about the axis, which are described for
/// [`EriBlocks`](crate::EriBlocks#functions-with-a-definite-angular-momentum). The vectors stay
/// real, and give the integrals with the conjugates of `r` and `s`,
///
/// `(pq|r̄s̄) ≈ Σ_P L_pq,P L_rs,P`.
///
/// The irrep of a vector has the sum `M` of the `m` of `p` and `q`. The vectors for `−M` are those
/// for `M` with the conjugates of `p` and `q`, `L_p̄q̄,P = L_pq,P`, so only those with `M ≥ 0` are
/// stored.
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
    /// The `threads` share the work. The vectors are the same for any number of them.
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
    /// use qc_parallel::Threads;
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
    /// let factors = EriFactorBlocks::cholesky(&adapted, 1e-10, &budget, &Threads::serial())?;
    ///
    /// // Three pairs a′a′ and one a″a″ are even, two pairs a″a′ are odd.
    /// let blocks: Vec<_> = factors.blocks().collect();
    /// assert_eq!([blocks[0].n_pairs, blocks[1].n_pairs], [4, 2]);
    /// // The first even pair is that of the first even function with itself.
    /// let vectors = blocks[0].vectors;
    /// let integral: f64 = (0..vectors.ncols()).map(|p| vectors[(0, p)].powi(2)).sum();
    /// let exact = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial())?.get(0, 0, 0, 0);
    /// assert!((integral - exact).abs() < 1e-10);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn cholesky(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        threshold: f64,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        Self::cholesky_over(FunctionKind::Real, adapted, threshold, budget, threads)
    }

    /// Computes the vectors by a Cholesky decomposition as [`cholesky`](Self::cholesky), but over
    /// [functions with a definite angular momentum](#functions-with-a-definite-angular-momentum)
    /// about the axis of a linear molecule.
    ///
    /// Without a linear symmetry, the result is that of [`cholesky`](Self::cholesky). Each of the
    /// integrals `(pq|r̄s̄)` is reproduced to within `threshold` (in Eₕ).
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the vectors don't fit in `budget` or can't be allocated, see
    /// [`cholesky`](Self::cholesky).
    ///
    /// # Panics
    ///
    /// Panics if `threshold` is not finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_basis::test_utils::molecule;
    /// use qc_integral::EriFactorBlocks;
    /// use qc_parallel::Threads;
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    /// use qc_symmetry::{
    ///     Symmetry,
    ///     SymmetryAdaptedBasis,
    /// };
    /// use qc_utils::memory::MemoryBudget;
    ///
    /// // An atom is linear about the z axis, and a p shell has functions with m = 0, 1 and −1.
    /// let p = Shell::new([0.0; 3], 1, ShellKind::Spherical, vec![0.8], vec![1.0])?;
    /// let basis = AoBasis::new(vec![p]);
    /// let symmetry = Symmetry::detect(&molecule(&[("He", [0.0; 3])], 0, 1), &basis);
    /// let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    /// let factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-10, &MemoryBudget::unlimited(), &Threads::serial())?;
    ///
    /// // The products with M = 0 are χ₀χ₀ and χ₋₁χ₁, that with M = 1 is χ₁χ₀, and that with M = 2
    /// // is χ₁χ₁.
    /// let n_pairs: Vec<usize> = factors.blocks().map(|block| block.n_pairs).collect();
    /// assert_eq!(n_pairs, [2, 1, 1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn cholesky_axial(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        threshold: f64,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        Self::cholesky_over(FunctionKind::Axial, adapted, threshold, budget, threads)
    }

    fn cholesky_over(
        kind: FunctionKind,
        adapted: &'a SymmetryAdaptedBasis<'a>,
        threshold: f64,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        assert!(
            threshold.is_finite() && threshold > 0.0,
            "the Cholesky threshold must be finite and positive, got {threshold}"
        );
        let pairs = FunctionPairs::new(adapted, kind);
        let shell_pairs = ShellPairs::new(adapted, &pairs, SCREENING_FACTOR * threshold, threads);
        let vectors = cholesky::decompose(&pairs, &shell_pairs, threshold, budget, threads)?;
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
    /// The `threads` share the work, except for the diagonalisation of `(P|Q)` for each irrep. The
    /// vectors are the same for any number of them.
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
    /// use qc_parallel::Threads;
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
    /// let factors = EriFactorBlocks::density_fitting(&basis, &auxiliary, &budget, &Threads::serial())?;
    /// assert_eq!(factors.n_vectors(), 4);
    ///
    /// // The odd functions are the last ones, and s p_z is the first odd pair.
    /// let odd = factors.blocks().nth(1).unwrap().vectors;
    /// assert_eq!(odd.ncols(), 1);
    /// let exact = EriBlocks::compute(&basis, 0.0, &budget, &Threads::serial())?.get(3, 0, 3, 0);
    /// assert!((odd[(0, 0)].powi(2) - exact).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn density_fitting(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        auxiliary: &SymmetryAdaptedBasis<'_>,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, DensityFittingError> {
        Self::density_fitting_over(FunctionKind::Real, adapted, auxiliary, budget, threads)
    }

    /// Computes the vectors by density fitting as [`density_fitting`](Self::density_fitting), but
    /// over [functions with a definite angular
    /// momentum](#functions-with-a-definite-angular-momentum) about the axis of a linear molecule.
    ///
    /// The fitted integrals are the same up to rounding errors, and without a linear symmetry the
    /// vectors are too.
    ///
    /// # Method
    ///
    /// The product of two functions whose `m` add up to `M` goes as `exp(iMφ)` with the azimuth `φ`
    /// about the axis. Its real part, from which the vectors are made, only needs the auxiliary
    /// functions that go as `cos(Mφ)`.
    ///
    /// # Errors
    ///
    /// The same as for [`density_fitting`](Self::density_fitting).
    ///
    /// # Panics
    ///
    /// Panics if the [symmetries](SymmetryAdaptedBasis::symmetry) of `adapted` and `auxiliary`
    /// differ.
    pub fn density_fitting_axial(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        auxiliary: &SymmetryAdaptedBasis<'_>,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, DensityFittingError> {
        Self::density_fitting_over(FunctionKind::Axial, adapted, auxiliary, budget, threads)
    }

    fn density_fitting_over(
        kind: FunctionKind,
        adapted: &'a SymmetryAdaptedBasis<'a>,
        auxiliary: &SymmetryAdaptedBasis<'_>,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, DensityFittingError> {
        assert_eq!(
            adapted.symmetry(),
            auxiliary.symmetry(),
            "the basis and the auxiliary basis must be adapted to the same symmetry"
        );
        let primitive_threshold = PRIMITIVE_THRESHOLD_FACTOR * EriTensor::DEFAULT_SCREENING_THRESHOLD;
        let pairs = FunctionPairs::new(adapted, kind);
        let shell_pairs = ShellPairs::new(adapted, &pairs, primitive_threshold, threads);
        let vectors = density_fitting::fit(kind, adapted, &pairs, &shell_pairs, auxiliary, budget, threads)?;
        Ok(Self { adapted, pairs, vectors })
    }

    /// Returns the adapted functions that the pairs refer to. For functions with a definite angular
    /// momentum, `χ_m` and `χ_−m` have the indices of the functions `c` and `s` they are made of.
    pub fn adapted_basis(&self) -> &'a SymmetryAdaptedBasis<'a> {
        self.adapted
    }

    /// Returns whether all functions are real, so that the vectors are over the adapted functions
    /// themselves.
    ///
    /// This is so for [`cholesky`](Self::cholesky) and [`density_fitting`](Self::density_fitting),
    /// and for the other methods if no function has an angular momentum about an axis of the
    /// molecule.
    pub fn has_real_functions(&self) -> bool {
        self.pairs.has_real_functions()
    }

    /// Returns the irreps of the functions in the order of the storage, each with the indices of
    /// its adapted functions in this order.
    pub fn irreps(&self) -> &[(Irrep, Vec<usize>)] {
        &self.pairs.irreps
    }

    /// Returns the number of vectors of all irreps together.
    ///
    /// Vectors for an angular momentum `M > 0` count twice, because they are also those for `−M`,
    /// which are not stored.
    pub fn n_vectors(&self) -> usize {
        let count = |irrep: Irrep| if irrep == irrep.inverse() { 1 } else { 2 };
        self.blocks().map(|block| count(block.irrep) * block.vectors.ncols()).sum()
    }

    /// Returns the vectors of each product of two irreps, in the order of the storage. For
    /// functions with a definite angular momentum there are only the products with `M ≥ 0`.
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
    fn new(adapted: &SymmetryAdaptedBasis<'_>, pairs: &FunctionPairs, primitive_threshold: f64, threads: &Threads) -> Self {
        let screened = ScreenedPairs::from_groups(&adapted_groups(adapted), primitive_threshold, threads);
        let maps = threads.map(screened.pairs(), |pair| PairMap::new(pair, adapted, pairs));
        let sets = PairSet::split(screened.pairs(), &maps, adapted, pairs);
        Self { screened, maps, sets }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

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
    use crate::eri_blocks::tests::{
        KINDS,
        axial_transform,
    };
    use crate::eri_factors::test_utils::{
        diatomic,
        even_tempered,
        shell,
    };
    use crate::eri_tensor::symmetric_index;
    use crate::test_utils::{
        CO_TILTED,
        CO2,
        H2O,
        HNO_TILTED,
        INTERLEAVED,
        N2,
        N2_TILTED,
        interleaved_basis,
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
        EriFactorBlocks::cholesky(adapted, threshold, &MemoryBudget::unlimited(), &Threads::serial()).unwrap()
    }

    fn integrals(vectors: MatrixRef<'_>) -> Matrix {
        vectors * vectors.transpose()
    }

    /// Checks the errors of the Cholesky vectors over both kinds of functions, which have the given
    /// numbers of irreps.
    fn check_cholesky(name: &str, basis: &AoBasis, symmetry: &Symmetry, n_irreps: [usize; 2], thresholds: &[f64]) {
        for (kind, n_irreps) in KINDS.into_iter().zip(n_irreps) {
            check_cholesky_over(kind, &format!("{name}, {kind:?}"), basis, symmetry, n_irreps, thresholds);
        }
    }

    fn check_cholesky_over(
        kind: FunctionKind,
        name: &str,
        basis: &AoBasis,
        symmetry: &Symmetry,
        n_irreps: usize,
        thresholds: &[f64],
    ) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let budget = MemoryBudget::unlimited();
        let exact = match kind {
            FunctionKind::Real => EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()),
            FunctionKind::Axial => EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()),
        };
        let exact = exact.unwrap();
        let mut n_vectors = Vec::new();
        for &threshold in thresholds {
            let factors = EriFactorBlocks::cholesky_over(kind, &adapted, threshold, &budget, &Threads::serial()).unwrap();
            assert_eq!(factors.has_real_functions(), exact.has_real_functions());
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
    }

    #[test]
    fn test_cholesky_errors_are_below_the_threshold() {
        // Eight irreps and general contractions, near atoms and atoms so far apart that whole sets
        // of shell pairs are neglected.
        for (name, distance) in [("near", 2.5), ("far", 14.0)] {
            let basis = diatomic(distance);
            let symmetry = symmetry(&diatomic_atoms(distance), &basis);
            check_cholesky(name, &basis, &symmetry, [8, 10], &[1e-2, 1e-4, 1e-6, 1e-8, 1e-10]);
        }
    }

    #[test]
    fn test_cholesky_for_molecules() {
        for (atoms, n_irreps) in [
            (&N2_TILTED[..], [8, 10]),
            // An atom on the inversion centre beside two that are exchanged.
            (&CO2, [8, 10]),
            (&CO_TILTED, [4, 5]),
            (&H2O, [2, 2]),
            (&HNO_TILTED, [2, 2]),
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
        let basis = interleaved_basis();
        check_cholesky(
            "interleaved",
            &basis,
            &symmetry(&INTERLEAVED, &basis),
            [8, 14],
            &[1e-3, 1e-6, 1e-9],
        );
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
    fn test_cholesky_of_many_pairs() {
        // 561 pairs, whose vectors are computed in two parts.
        let basis = ao_basis(&molecule(&HNO_TILTED, 0, 1), CC_PVDZ_HCNO, ShellKind::Spherical);
        check_cholesky("one irrep", &basis, &Symmetry::None, [1, 1], &[1e-3, 1e-6, 1e-9]);
    }

    #[test]
    fn test_same_for_any_number_of_threads() {
        let budget = MemoryBudget::unlimited();
        for (atoms, has_symmetry) in [(&CO2[..], true), (&HNO_TILTED, true), (&HNO_TILTED, false)] {
            let molecule = molecule(atoms, 0, 1);
            let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
            let auxiliary = BasisSet::from_bse_json(CC_PVDZ_HCNO).unwrap().autoaux();
            let auxiliary = auxiliary.ao_basis(&molecule).unwrap();
            let symmetry = if has_symmetry {
                Symmetry::detect(&molecule, &basis)
            } else {
                Symmetry::None
            };
            let [adapted, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(&symmetry, basis));
            for kind in KINDS {
                let [one, four] = [1, 4].map(|n| {
                    let threads = Threads::new(NonZeroUsize::new(n).unwrap()).unwrap();
                    let fitted = EriFactorBlocks::density_fitting_over(kind, &adapted, &auxiliary, &budget, &threads);
                    let cholesky = EriFactorBlocks::cholesky_over(kind, &adapted, 1e-6, &budget, &threads);
                    [cholesky.unwrap(), fitted.unwrap()]
                });
                for (one, four) in one.iter().zip(&four) {
                    let mut blocks = one.blocks().zip(four.blocks());
                    assert!(
                        blocks.all(|(x, y)| x.as_slice() == y.as_slice()),
                        "{atoms:?}, {has_symmetry}, {kind:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_symmetry_hardly_changes_the_number_of_cholesky_vectors() {
        for atoms in [&N2[..], &CO_TILTED, &H2O] {
            let basis = ao_basis(&molecule(atoms, 0, 1), CC_PVDZ_HCNO, ShellKind::Spherical);
            let adapted = SymmetryAdaptedBasis::new(&symmetry(atoms, &basis), &basis);
            for threshold in [1e-4, 1e-6, 1e-8] {
                let budget = MemoryBudget::unlimited();
                let plain = EriFactors::cholesky(&basis, threshold, &budget).unwrap();
                for kind in KINDS {
                    let factors =
                        EriFactorBlocks::cholesky_over(kind, &adapted, threshold, &budget, &Threads::serial()).unwrap();
                    let n_vectors = factors.n_vectors();
                    assert!(
                        20 * n_vectors.abs_diff(plain.n_vectors()) <= plain.n_vectors(),
                        "{atoms:?}, {kind:?}, {threshold:e}: {n_vectors} and {}",
                        plain.n_vectors()
                    );
                }
            }
        }
    }

    /// Returns the integrals `(pq|r̄s̄)` of `plain` between the stored pairs of functions of `kind`
    /// over `adapted`, all pairs in the order of the products of irreps.
    fn transformed(plain: &EriFactors<'_>, adapted: &SymmetryAdaptedBasis<'_>, kind: FunctionKind) -> Matrix {
        let pairs = FunctionPairs::new(adapted, kind);
        let (n, n_vectors) = (plain.n_functions(), plain.n_vectors());
        let u = adapted.transform();
        let starts: Vec<usize> = (0..pairs.n_pairs.len()).map(|g| pairs.n_pairs[..g].iter().sum()).collect();
        // The real parts of the vectors over the complex functions, then the imaginary ones. The
        // integral is Σ_v L_pq,v (L_rs,v)*, whose real part is the sum over both.
        let mut vectors = Matrix::zeros(pairs.n_pairs.iter().sum(), 2 * n_vectors);
        for v in 0..n_vectors {
            let vector = plain.vector(v);
            let real = u.transpose() * &Matrix::from_fn(n, n, |i, j| vector[symmetric_index(i, j)]) * u;
            let parts = match kind {
                FunctionKind::Real => [real, Matrix::zeros(n, n)],
                FunctionKind::Axial => {
                    let [re, im] = axial_transform(adapted);
                    let product = |x: &Matrix, y: &Matrix| x.transpose() * &real * y;
                    [product(&re, &re) - product(&im, &im), product(&re, &im) + product(&im, &re)]
                }
            };
            for (part, matrix) in parts.iter().enumerate() {
                for (p, q) in (0..n).flat_map(|p| (0..=p).map(move |q| (p, q))) {
                    if let Some(position) = pairs.position(p, q) {
                        let row = starts[position.product] + position.index;
                        vectors[(row, v + part * n_vectors)] = matrix[(p, q)];
                    }
                }
            }
        }
        integrals(vectors.as_ref())
    }

    /// Compares the fitted integrals over both kinds of functions, which have the given numbers of
    /// irreps, with those without symmetry. Returns the number of vectors.
    fn check_fitting(name: &str, symmetry: &Symmetry, basis: &AoBasis, auxiliary: &AoBasis, n_irreps: [usize; 2]) -> usize {
        let budget = MemoryBudget::unlimited();
        let plain = EriFactors::density_fitting(basis, auxiliary, &budget).unwrap();
        let [adapted, auxiliary] = [basis, auxiliary].map(|basis| SymmetryAdaptedBasis::new(symmetry, basis));
        for (kind, n_irreps) in KINDS.into_iter().zip(n_irreps) {
            let name = format!("{name}, {kind:?}");
            let factors =
                EriFactorBlocks::density_fitting_over(kind, &adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
            assert_eq!(factors.irreps().len(), n_irreps, "{name}");
            assert_eq!(factors.n_vectors(), plain.n_vectors(), "{name}");

            let expected = transformed(&plain, &adapted, kind);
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
        }
        plain.n_vectors()
    }

    #[test]
    fn test_fitting_vs_plain_vectors() {
        let generated = BasisSet::from_bse_json(CC_PVDZ_HCNO).unwrap().autoaux();
        for (atoms, n_irreps) in [(&N2_TILTED[..], [8, 10]), (&CO_TILTED, [4, 5]), (&HNO_TILTED, [2, 2])] {
            let molecule = molecule(atoms, 0, 1);
            let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
            let auxiliary = generated.ao_basis(&molecule).unwrap();
            check_fitting(&format!("{atoms:?}"), &symmetry(atoms, &basis), &basis, &auxiliary, n_irreps);
        }
        let water = molecule(&H2O, 0, 1);
        let auxiliary = ao_basis(&water, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            let basis = ao_basis(&water, CC_PVDZ_HCNO, kind);
            check_fitting("H2O", &symmetry(&H2O, &basis), &basis, &auxiliary, [2, 2]);
            check_fitting("H2O, no symmetry", &Symmetry::None, &basis, &auxiliary, [1, 1]);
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
            .map(|(name, auxiliary)| check_fitting(name, &symmetry, &basis, auxiliary, [8, 10]));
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
        let factors =
            EriFactorBlocks::density_fitting(&adapted, &auxiliary, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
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
                    EriFactorBlocks::density_fitting(&adapted, &auxiliary, budget, &Threads::serial())
                } else {
                    Ok(EriFactorBlocks::cholesky(&adapted, 1e-6, budget, &Threads::serial())?)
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
            let factors = EriFactorBlocks::density_fitting(basis, auxiliary, &budget, &Threads::serial()).unwrap();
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
        let _ = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &MemoryBudget::unlimited(), &Threads::serial());
    }

    #[test]
    #[should_panic(expected = "the Cholesky threshold must be finite and positive")]
    fn test_zero_threshold_panics() {
        let basis = AoBasis::new(Vec::new());
        cholesky(&SymmetryAdaptedBasis::new(&Symmetry::None, &basis), 0.0);
    }
}
