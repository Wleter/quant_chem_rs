//! Integrals over orbitals in symmetry blocks from any form of the integrals over functions.

use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
    EriFactors,
    EriTensor,
};
use qc_matrix::Matrix;
use qc_parallel::Threads;
use qc_shell::AoBasis;
use qc_symmetry::Irrep;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::transform::transform_into;
use crate::transformed_vectors::transform_factors;
use crate::{
    BlockHalfTransformed,
    EriSource,
    OrbitalSet,
};

/// The integrals over functions from which methods with symmetry blocks start.
///
/// References to [`EriBlocks`], [`EriFactorBlocks`], [`EriTensor`] and [`EriFactors`] and an
/// [`EriSource`] convert to it, so all can be passed directly to functions that take
/// `impl Into<BlockSource>`.
#[derive(Clone, Copy, Debug)]
pub enum BlockSource<'a> {
    /// All integrals that don't vanish by symmetry.
    Blocks(&'a EriBlocks<'a>),
    /// Integrals approximated by products of vectors, without the elements that vanish by symmetry.
    FactorBlocks(&'a EriFactorBlocks<'a>),
    /// Integrals over the basis functions, without use of the symmetry. Tensors over orbitals are
    /// then a single block.
    Plain(EriSource<'a>),
}

impl<'a> BlockSource<'a> {
    /// Returns the basis on whose functions the integrals are based.
    pub fn basis(self) -> &'a AoBasis {
        match self {
            Self::Blocks(eri) => eri.adapted_basis().basis(),
            Self::FactorBlocks(factors) => factors.adapted_basis().basis(),
            Self::Plain(eri) => eri.basis(),
        }
    }

    /// Returns the `orbitals` of a Hartree–Fock solution in the form that
    /// [`transform`](Self::transform) needs:
    ///
    /// - For [`Blocks`](Self::Blocks) and [`FactorBlocks`](Self::FactorBlocks) over real functions,
    ///   the same orbitals with the irreps of real functions, sorted by them.
    /// - For both over functions with a definite angular momentum, orbitals that have one too,
    ///   sorted by irrep. Those with `m` and `−m` take the place of the two orbitals of a `Λ > 0`
    ///   pair (see [`OrbitalSet`](OrbitalSet#orbitals-in-tensors)). Only this kind of integrals
    ///   takes orbitals of the form [`OrbitalForm::Axial`](crate::OrbitalForm::Axial), which may
    ///   differ between `m` and `−m`.
    /// - For [`Plain`](Self::Plain), the same orbitals in the same order, all with
    ///   [`Irrep::IDENTITY`].
    ///
    /// The orbital energies stay with their orbitals. Those of an irrep are consecutive, in the
    /// order of the blocks of an [`IndexSpace`].
    ///
    /// # Panics
    ///
    /// Panics for functions with a definite angular momentum if only one of the real orbitals of a
    /// pair is in the set, or if their energies differ, so that the orbitals don't have the axial
    /// symmetry. Panics for [`OrbitalForm::Axial`](crate::OrbitalForm::Axial) and integrals over
    /// real functions.
    #[must_use]
    pub fn arranged(self, orbitals: &OrbitalSet) -> OrbitalSet {
        match self {
            Self::Plain(_) => {
                orbitals.assert_real();
                OrbitalSet {
                    irreps: vec![Irrep::IDENTITY; orbitals.len()],
                    ..orbitals.clone()
                }
            }
            _ if self.has_real_functions() => orbitals.over_real_functions(),
            Self::Blocks(eri) => orbitals.over_axial_functions(eri.adapted_basis()),
            Self::FactorBlocks(factors) => orbitals.over_axial_functions(factors.adapted_basis()),
        }
    }

    /// Returns the elements `⟨p|A|q⟩` of a real one-electron operator between two sets of
    /// [`arranged`](Self::arranged) orbitals, which may be parts of such sets.
    ///
    /// `matrix` has its elements over the basis functions, in the form of the Hartree–Fock solution
    /// from which the orbitals come. For [`OrbitalForm::Axial`](crate::OrbitalForm::Axial) the
    /// elements between functions with `m < 0`, which differ from those with `m > 0` for a Fock
    /// matrix, are in the place of the functions that go as `sin(mφ)`. The operator must have the
    /// symmetry of the integrals, and then the elements between orbitals of different irreps vanish
    /// up to rounding errors.
    ///
    /// # Panics
    ///
    /// Panics if the coefficients or `matrix` don't have the size of the basis.
    #[must_use]
    pub fn operator_elements(self, matrix: &Matrix, [p, q]: [&OrbitalSet; 2]) -> Matrix {
        let adapted = match self {
            Self::Blocks(eri) => Some(eri.adapted_basis()),
            Self::FactorBlocks(factors) => Some(factors.adapted_basis()),
            Self::Plain(_) => None,
        };
        match adapted.filter(|_| !self.has_real_functions()) {
            // Arranged orbitals have the coefficients for m < 0 in the place of cos(mφ).
            Some(adapted) => {
                let [p, q] = [p, q].map(|set| set.with_negative_exchanged(adapted));
                p.transpose() * matrix * &q
            }
            None => p.coefficients.transpose() * matrix * &q.coefficients,
        }
    }

    /// Returns whether the integrals are over real functions, not over those with a [definite
    /// angular momentum](EriBlocks#functions-with-a-definite-angular-momentum) about the axis of a
    /// linear molecule.
    pub fn has_real_functions(self) -> bool {
        match self {
            Self::Blocks(eri) => eri.has_real_functions(),
            Self::FactorBlocks(factors) => factors.has_real_functions(),
            Self::Plain(_) => true,
        }
    }

    /// Returns the integrals `(pq|rs)` over the given sets of orbitals, with the pairs `pq` as rows
    /// and `rs` as columns.
    ///
    /// For complex orbitals the columns are the pairs of the conjugates `r̄` and `s̄`, so the
    /// elements are `(pq|r̄s̄)`, see [`BlockHalfTransformed`](BlockHalfTransformed#complex-orbitals).
    ///
    /// The orbitals of each set have to be [`arranged`](Self::arranged), or a part of such a set.
    ///
    /// Vectors are transformed for both pairs, and multiplied. If the third and the fourth set are
    /// the same as the first and the second one in memory, that is done only once, and the products
    /// take half the operations. Copies of the same orbitals only cost time.
    ///
    /// The work is divided among `threads`, except for [`Plain`](Self::Plain). With
    /// [`FactorBlocks`](Self::FactorBlocks) their number can change the rounding errors.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the result and the intermediate quantities don't fit in
    /// `budget`. For [`Blocks`](Self::Blocks) the work is not split to fit, see
    /// [`BlockHalfTransformed::new`]. For [`Plain`](Self::Plain) it is, see
    /// [`transform`](crate::transform), and for [`FactorBlocks`](Self::FactorBlocks) too: the
    /// vectors are transformed for one irrep after the other, and if those don't fit, for some
    /// vectors at a time.
    ///
    /// # Panics
    ///
    /// Panics if the orbitals are not arranged, or if the coefficients of a set don't have one row
    /// per basis function.
    pub fn transform(
        self,
        orbitals: [&OrbitalSet; 4],
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<BlockTensor, MemoryError> {
        let [p, q, r, s] = orbitals;
        match self {
            Self::Blocks(eri) => BlockHalfTransformed::new(eri, [r, s], budget, threads)?.transform([p, q], budget, threads),
            Self::FactorBlocks(factors) => transform_factors(factors, orbitals, budget, threads),
            Self::Plain(eri) => {
                assert!(
                    orbitals
                        .iter()
                        .all(|set| set.irreps.iter().all(|&irrep| irrep == Irrep::IDENTITY)),
                    "integrals over basis functions give a single block, so the orbitals must have no irreps"
                );
                let [p, q, r, s] = orbitals.map(|set| IndexSpace::from_irreps(&set.irreps));
                let mut integrals = BlockTensor::zeros(&[p, q], &[r, s], budget, "transformed integrals")?;
                let coefficients: [&Matrix; 4] = orbitals.map(|set| &set.coefficients);
                transform_into(eri, coefficients, budget, integrals.as_mut_slice())?;
                Ok(integrals)
            }
        }
    }
}

impl<'a> From<&'a EriBlocks<'a>> for BlockSource<'a> {
    fn from(eri: &'a EriBlocks<'a>) -> Self {
        Self::Blocks(eri)
    }
}

impl<'a> From<&'a EriFactorBlocks<'a>> for BlockSource<'a> {
    fn from(factors: &'a EriFactorBlocks<'a>) -> Self {
        Self::FactorBlocks(factors)
    }
}

impl<'a> From<EriSource<'a>> for BlockSource<'a> {
    fn from(eri: EriSource<'a>) -> Self {
        Self::Plain(eri)
    }
}

impl<'a> From<&'a EriTensor<'a>> for BlockSource<'a> {
    fn from(eri: &'a EriTensor<'a>) -> Self {
        Self::Plain(eri.into())
    }
}

impl<'a> From<&'a EriFactors<'a>> for BlockSource<'a> {
    fn from(factors: &'a EriFactors<'a>) -> Self {
        Self::Plain(factors.into())
    }
}
