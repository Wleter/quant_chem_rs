//! Integrals over orbitals from vectors over symmetry-adapted functions, in symmetry blocks.

use std::ops::Range;

use qc_integral::{
    EriFactorBlock,
    EriFactorBlocks,
};
use qc_matrix::{
    MatrixMut,
    MatrixRef,
};
use qc_symmetry::Irrep;
use qc_tensor::BlockTensor;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::OrbitalSet;
use crate::block_half_transform::{
    OrbitalPairs,
    PackedPairs,
    Workspace,
};
use crate::transform::{
    BATCH_SIZE,
    part_size,
};

/// The vectors `B_pq,P` that give electron-repulsion integrals over orbitals as
/// `(pq|rs) ≈ Σ_P B_pq,P B_rs,P`, without the elements that vanish by symmetry.
///
/// They are `B_pq,P = Σ_ij C̃_ip C̃_jq L_ij,P` for the vectors `L_P` of [`EriFactorBlocks`] and the
/// coefficients `C̃` of the orbitals in the symmetry-adapted functions. The transformation takes
/// most of the time if there are few orbitals, so this type keeps the vectors for all integrals
/// with the same pair of sets. [`BlockSource::transform`](crate::BlockSource::transform) computes integrals
/// at once, and needs less memory.
///
/// The orbitals have to be sorted by irrep, as for a
/// [`BlockHalfTransformed`](crate::BlockHalfTransformed#orbitals).
///
/// # Examples
///
/// ```
/// use qc_integral::{
///     EriBlocks,
///     EriFactorBlocks,
/// };
/// use qc_matrix::Matrix;
/// use qc_orbital_integrals::{
///     OrbitalSet,
///     TransformedVectors,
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
///     SymmetryLabel,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// // The functions x, y and z of a p shell in the plane z = 0, each an orbital.
/// let p = Shell::new([0.0; 3], 1, ShellKind::Spherical, vec![0.8], vec![1.0])?;
/// let basis = AoBasis::new(vec![p]);
/// let plane = PlanarSymmetry::new([0.0; 3], [0.0, 0.0, 1.0]);
/// let adapted = SymmetryAdaptedBasis::new(&Symmetry::Planar(plane), &basis);
/// let budget = MemoryBudget::unlimited();
/// let factors = EriFactorBlocks::cholesky(&adapted, 1e-12, &budget)?;
/// let [even, odd] = ["a′", "a″"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
/// let orbitals = OrbitalSet {
///     coefficients: Matrix::identity(3),
///     energies: vec![-0.5, -0.4, -0.3],
///     irreps: vec![even, even, odd],
/// };
///
/// let vectors = TransformedVectors::new(&factors, [&orbitals, &orbitals], &budget)?;
/// let integrals = vectors.integrals(&vectors, &budget)?;
/// // (pq|rs) with even products of p and q: xx, yx, xy, yy and zz.
/// let (irrep, matrix) = integrals.matrices().next().unwrap();
/// assert_eq!((irrep, matrix.nrows(), matrix.ncols()), (even, 5, 5));
/// let exact = EriBlocks::compute(&adapted, 0.0, &budget)?.get(0, 0, 2, 2);
/// assert!((matrix[(0, 4)] - exact).abs() < 1e-11);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct TransformedVectors {
    orbitals: OrbitalPairs,
    /// The vectors of each irrep, in the order of the [`EriFactorBlocks`].
    blocks: Vec<TransformedBlock>,
    /// `B_pq,P` with `P` running fastest, then the pair `pq` in the order of the rows of a
    /// [`BlockTensor`].
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

/// Where the vectors of one irrep are.
#[derive(Debug)]
struct TransformedBlock {
    /// The irrep of the vectors, the product of those of `p` and `q`.
    irrep: Irrep,
    n_vectors: usize,
    /// The positions in [`TransformedVectors::values`].
    range: Range<usize>,
}

impl TransformedVectors {
    /// Transforms the vectors `factors` to the pairs `pq` of the `orbitals`.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the result doesn't fit in `budget`. For each irrep it has the
    /// number of vectors times that of pairs of orbitals. The work is not split to fit.
    ///
    /// # Panics
    ///
    /// Panics if the orbitals of a set are not sorted by irrep, if one doesn't have the irrep given
    /// for it, or if the coefficients don't have one row per basis function.
    pub fn new(
        factors: &EriFactorBlocks<'_>,
        orbitals: [&OrbitalSet; 2],
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let inverse = factors.adapted_basis().inverse_transform();
        let orbitals = OrbitalPairs::new(factors.irreps(), &inverse, orbitals);
        let mut len = 0;
        let blocks = factors.blocks().map(|block| {
            let (start, n_vectors) = (len, block.vectors.ncols());
            len += n_vectors * orbitals.n_pairs(block.irrep);
            TransformedBlock {
                irrep: block.irrep,
                n_vectors,
                range: start..len,
            }
        });
        let blocks: Vec<TransformedBlock> = blocks.collect();
        let (mut values, reservation) = budget.filled_vec(len, 0.0, "transformed vectors")?;
        let mut workspace = Workspace::default();
        for (block, TransformedBlock { n_vectors, range, .. }) in factors.blocks().zip(&blocks) {
            let transformed = &mut values[range.clone()];
            transform_vectors(&block, 0..*n_vectors, &orbitals, &mut workspace, transformed);
        }
        Ok(Self {
            orbitals,
            blocks,
            values,
            _reservation: reservation,
        })
    }

    /// Returns the integrals `(pq|rs)` with the pairs `pq` of these vectors as rows and the pairs
    /// `rs` of `ket` as columns.
    ///
    /// If `ket` is `self`, this takes half the operations.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the tensor doesn't fit in `budget`.
    ///
    /// # Panics
    ///
    /// Panics if both are not from the same [`EriFactorBlocks`], as far as their numbers of vectors
    /// differ.
    pub fn integrals(&self, ket: &Self, budget: &MemoryBudget) -> Result<BlockTensor, MemoryError> {
        let (rows, columns) = (self.orbitals.spaces(), ket.orbitals.spaces());
        let mut integrals = BlockTensor::zeros(&rows, &columns, budget, "transformed integrals")?;
        for (product, matrix) in integrals.matrices_mut() {
            let bra = self.of_product(product);
            if std::ptr::eq(self, ket) {
                matrix.add_gram(1.0, bra);
            } else {
                matrix.add_product(1.0, bra.transpose(), ket.of_product(product));
            }
        }
        Ok(integrals)
    }

    /// Writes some columns of a matrix of [`integrals`](Self::integrals) to `target`, column by
    /// column: the integrals `(pq|rs)` for all pairs `pq` whose irreps have the given `product`,
    /// and for the pairs `rs` with the positions `columns` in this matrix.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer pairs `rs`, if `target` doesn't have the length of the result, or
    /// for the same vectors as [`integrals`](Self::integrals).
    pub fn write_columns(&self, ket: &Self, product: Irrep, columns: Range<usize>, target: &mut [f64]) {
        let n_columns = ket.orbitals.n_pairs(product);
        assert!(
            columns.start <= columns.end && columns.end <= n_columns,
            "the pairs {columns:?} are not among the {n_columns} pairs of orbitals"
        );
        let (n_rows, n_columns) = (self.orbitals.n_pairs(product), columns.len());
        let target = MatrixMut::from_column_major_slice(target, n_rows, n_columns);
        if n_rows * n_columns > 0 {
            let (n_vectors, values) = ket.block(product);
            let values = &values[n_vectors * columns.start..n_vectors * columns.end];
            let ket = MatrixRef::from_column_major_slice(values, n_vectors, n_columns);
            target.copy_from_product(self.of_product(product).transpose(), ket);
        }
    }

    /// Returns the matrix with the vectors `P` as rows and the pairs of orbitals with the given
    /// `product` of irreps as columns. There must be at least one pair.
    fn of_product(&self, product: Irrep) -> MatrixRef<'_> {
        let (n_vectors, values) = self.block(product);
        MatrixRef::from_column_major_slice(values, n_vectors, self.orbitals.n_pairs(product))
    }

    /// Returns the number of vectors and the elements of [`of_product`](Self::of_product).
    fn block(&self, product: Irrep) -> (usize, &[f64]) {
        // The functions are real, so both pairs of an integral have the same product, and the
        // vectors have its irrep.
        let block = self.blocks.iter().find(|block| block.irrep == product);
        let block = block.expect("the orbitals have irreps of functions");
        (block.n_vectors, &self.values[block.range.clone()])
    }
}

/// Writes `B_xy,P` for the given `vectors` `P` of `block` and the pairs `xy` of `orbitals` to
/// `transformed`, with `P` running fastest.
fn transform_vectors(
    block: &EriFactorBlock<'_>,
    vectors: Range<usize>,
    orbitals: &OrbitalPairs,
    workspace: &mut Workspace,
    transformed: &mut [f64],
) {
    if transformed.is_empty() {
        return;
    }
    let n_pairs = block.n_pairs;
    let functions = PackedPairs {
        blocks: block.pair_blocks,
        n_pairs,
        is_conjugated: false,
    };
    let packed = &block.as_slice()[n_pairs * vectors.start..n_pairs * vectors.end];
    for (batch, packed) in packed.chunks(n_pairs * BATCH_SIZE).enumerate() {
        let start = batch * BATCH_SIZE;
        let rows = start..start + packed.len() / n_pairs;
        orbitals.transform(packed, functions, workspace, |block| {
            block.copy_to_rows(transformed, vectors.len(), rows.clone());
        });
    }
}

/// Returns the integrals `(pq|rs)` over the given sets of orbitals, see
/// [`BlockSource::transform`](crate::BlockSource::transform).
///
/// The vectors are transformed for one irrep after the other, and for as many of them at a time as
/// fit in what the result leaves of `budget`.
pub(crate) fn transform_factors(
    factors: &EriFactorBlocks<'_>,
    [p, q, r, s]: [&OrbitalSet; 4],
    budget: &MemoryBudget,
) -> Result<BlockTensor, MemoryError> {
    let inverse = factors.adapted_basis().inverse_transform();
    let bra = OrbitalPairs::new(factors.irreps(), &inverse, [p, q]);
    let same_pairs = std::ptr::eq(p, r) && std::ptr::eq(q, s);
    let ket = (!same_pairs).then(|| OrbitalPairs::new(factors.irreps(), &inverse, [r, s]));
    let columns = ket.as_ref().unwrap_or(&bra).spaces();
    let mut integrals = BlockTensor::zeros(&bra.spaces(), &columns, budget, "transformed integrals")?;
    let mut workspace = Workspace::default();
    for (product, mut matrix) in integrals.matrices_mut() {
        // The functions are real, so both pairs of an integral have the same product.
        let block = factors.blocks().find(|block| block.irrep == product);
        let block = block.expect("the orbitals have irreps of functions");
        let (n_pq, n_rs, n_vectors) = (matrix.nrows(), matrix.ncols(), block.vectors.ncols());
        let per_vector = if same_pairs { n_pq } else { n_pq + n_rs };
        let part = part_size(budget, per_vector, n_vectors);
        let (mut transformed, _reservation) = budget.filled_vec(per_vector * part, 0.0, "transformed vectors")?;
        for start in (0..n_vectors).step_by(part) {
            let vectors = start..(start + part).min(n_vectors);
            let n_part = vectors.len();
            let (left, right) = transformed[..per_vector * n_part].split_at_mut(n_pq * n_part);
            transform_vectors(&block, vectors.clone(), &bra, &mut workspace, left);
            let left = MatrixRef::from_column_major_slice(left, n_part, n_pq);
            if let Some(ket) = &ket {
                transform_vectors(&block, vectors, ket, &mut workspace, right);
                let right = MatrixRef::from_column_major_slice(right, n_part, n_rs);
                matrix.reborrow().add_product(1.0, left.transpose(), right);
            } else {
                matrix.reborrow().add_gram(1.0, left);
            }
        }
    }
    Ok(integrals)
}
