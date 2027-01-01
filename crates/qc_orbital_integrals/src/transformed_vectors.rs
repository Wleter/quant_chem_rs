//! Integrals over orbitals from vectors over symmetry-adapted functions, in symmetry blocks.

use std::ops::Range;

use qc_integral::{
    EriFactorBlock,
    EriFactorBlocks,
};
use qc_matrix::{
    MatrixMut,
    MatrixRef,
    Product,
    add_gram,
    add_products,
};
use qc_parallel::{
    SharedSums,
    Threads,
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
    ProductMatrix,
    Workspaces,
    fill_matrices,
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
/// # Complex orbitals
///
/// If the vectors are over [functions with a definite angular
/// momentum](EriFactorBlocks#functions-with-a-definite-angular-momentum) `m`, so are those over
/// orbitals, and the integrals are `(pq|r̄s̄) ≈ Σ_P B_pq,P B_rs,P` with the conjugates of `r` and
/// `s`, as for a [`BlockHalfTransformed`](crate::BlockHalfTransformed#complex-orbitals). The sets don't
/// need to have the conjugates of their orbitals. If both have them, with the same coefficients,
/// the vectors for pairs whose `m` add up to `−M` are those for `M`, and are stored once.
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
///     OrbitalForm,
///     OrbitalSet,
///     TransformedVectors,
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
/// let factors = EriFactorBlocks::cholesky(&adapted, 1e-12, &budget, &Threads::serial())?;
/// let [even, odd] = ["a′", "a″"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
/// let orbitals = OrbitalSet {
///     coefficients: Matrix::identity(3),
///     energies: vec![-0.5, -0.4, -0.3],
///     irreps: vec![even, even, odd],
///     form: OrbitalForm::Real,
/// };
///
/// let threads = Threads::serial();
/// let vectors = TransformedVectors::new(&factors, [&orbitals, &orbitals], &budget, &threads)?;
/// let integrals = vectors.integrals(&vectors, &budget, &threads)?;
/// // (pq|rs) with even products of p and q: xx, yx, xy, yy and zz.
/// let (irrep, matrix) = integrals.matrices().next().unwrap();
/// assert_eq!((irrep, matrix.nrows(), matrix.ncols()), (even, 5, 5));
/// let exact = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial())?.get(0, 0, 2, 2);
/// assert!((matrix[(0, 4)] - exact).abs() < 1e-11);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct TransformedVectors {
    orbitals: OrbitalPairs,
    /// The vectors for each product of irreps, in the order of the [`EriFactorBlocks`].
    blocks: Vec<TransformedBlock>,
    /// `B_pq,P` with `P` running fastest, then the pair `pq` in the order of the rows of a
    /// [`BlockTensor`].
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

/// Where the vectors for the pairs with one product of irreps are.
#[derive(Debug)]
struct TransformedBlock {
    /// The product of the irreps of `p` and `q`.
    irrep: Irrep,
    n_vectors: usize,
    /// The positions in [`TransformedVectors::values`].
    range: Range<usize>,
}

impl TransformedVectors {
    /// Transforms the vectors `factors` to the pairs `pq` of the `orbitals`, in batches that are
    /// divided among `threads`. Their number doesn't change the result.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the result doesn't fit in `budget`. For each irrep it has the
    /// number of vectors times that of pairs of orbitals, where an irrep and its inverse count once
    /// if the sets have the conjugates of all their orbitals. The work is not split to fit, but
    /// fewer threads work if the budget has no memory left for their intermediate results.
    ///
    /// # Panics
    ///
    /// Panics if the orbitals of a set are not sorted by irrep, if one doesn't have the irrep given
    /// for it, or if the coefficients don't have one row per basis function.
    pub fn new(
        factors: &EriFactorBlocks<'_>,
        orbitals: [&OrbitalSet; 2],
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let inverse = factors.adapted_basis().inverse_transform();
        let orbitals = OrbitalPairs::new(factors.irreps(), &inverse, orbitals);
        let mut len = 0;
        let mut blocks = Vec::new();
        for block in factors.blocks() {
            let inverse = block.irrep.inverse();
            let needs_inverse = inverse != block.irrep && !orbitals.is_self_conjugate();
            for irrep in [block.irrep].into_iter().chain(needs_inverse.then_some(inverse)) {
                let (start, n_vectors) = (len, block.vectors.ncols());
                len += n_vectors * orbitals.n_pairs(irrep);
                blocks.push(TransformedBlock {
                    irrep,
                    n_vectors,
                    range: start..len,
                });
            }
        }
        let (mut values, reservation) = budget.filled_vec(len, 0.0, "transformed vectors")?;
        let mut workspaces = Workspaces::new([&orbitals], budget, threads);
        for block in &blocks {
            let source = VectorsOfProduct::new(factors, block.irrep);
            source.transform(
                0..block.n_vectors,
                &orbitals,
                &mut workspaces,
                &mut values[block.range.clone()],
            );
        }
        drop(workspaces);
        Ok(Self {
            orbitals,
            blocks,
            values,
            _reservation: reservation,
        })
    }

    /// Returns the integrals `(pq|rs)` with the pairs `pq` of these vectors as rows and the pairs
    /// `rs` of `ket` as columns, `(pq|r̄s̄)` for [complex orbitals](#complex-orbitals).
    ///
    /// If `ket` is `self`, this takes half the operations. The `threads` share the products of
    /// matrices, as in [`add_products`], so their number can change the rounding errors.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the tensor doesn't fit in `budget`.
    ///
    /// # Panics
    ///
    /// Panics if both are not from the same [`EriFactorBlocks`], as far as their numbers of vectors
    /// differ.
    pub fn integrals(&self, ket: &Self, budget: &MemoryBudget, threads: &Threads) -> Result<BlockTensor, MemoryError> {
        let columns = ket.orbitals.spaces().map(|space| space.inverse());
        let mut integrals = BlockTensor::zeros(&self.orbitals.spaces(), &columns, budget, "transformed integrals")?;
        fill_matrices(&mut integrals, [&self.orbitals, &ket.orbitals], |matrices| {
            for matrix in matrices {
                let n_columns = matrix.n_columns();
                let ProductMatrix { product, n_rows, values } = matrix;
                if std::ptr::eq(self, ket) {
                    // If the vectors for the inverse product are not stored, its matrix is a copy.
                    let stored = self.of_product(product);
                    let vectors = MatrixRef::from_column_major_slice(stored.values, stored.n_vectors, n_rows);
                    let matrix = MatrixMut::from_column_major_slice(values, n_rows, n_columns);
                    add_gram(matrix, 1.0, vectors, threads);
                } else {
                    self.write_columns(ket, product, 0..n_columns, values, threads);
                }
            }
            Ok(())
        })?;
        Ok(integrals)
    }

    /// Writes some columns of a matrix of [`integrals`](Self::integrals) to `target`, column by
    /// column: the integrals `(pq|rs)` for all pairs `pq` whose irreps have the given `product`,
    /// and for the pairs `rs` with the positions `columns` in this matrix. The `threads` share the
    /// work as in `integrals`.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer pairs `rs`, if `target` doesn't have the length of the result, or
    /// for the same vectors as [`integrals`](Self::integrals).
    pub fn write_columns(&self, ket: &Self, product: Irrep, columns: Range<usize>, target: &mut [f64], threads: &Threads) {
        let n_columns = ket.orbitals.n_pairs(product);
        assert!(
            columns.start <= columns.end && columns.end <= n_columns,
            "the pairs {columns:?} are not among the {n_columns} pairs of orbitals"
        );
        let n_rows = self.orbitals.n_pairs(product);
        target.fill(0.0);
        let mut target = MatrixMut::from_column_major_slice(target, n_rows, columns.len());
        if n_rows * columns.len() == 0 {
            return;
        }
        let (bra, ket) = (self.of_product(product), ket.of_product(product));
        for &[ket_stored, ket_pair, ket_len] in &ket.pairs {
            let part = columns.start.max(ket_pair)..columns.end.min(ket_pair + ket_len);
            if part.is_empty() {
                continue;
            }
            let ket = ket.vectors(ket_stored + part.start - ket_pair, part.len());
            for &[bra_stored, bra_pair, bra_len] in bra.pairs.iter().filter(|[.., len]| *len > 0) {
                let target = target.reborrow();
                let product = Product {
                    target: target.into_submatrix(bra_pair, part.start - columns.start, bra_len, part.len()),
                    a: bra.vectors(bra_stored, bra_len).transpose(),
                    b: ket,
                };
                add_products(1.0, [product], threads);
            }
        }
    }

    /// Returns whether the vectors for a product of irreps are also those for the inverse product,
    /// because both sets have the conjugates of all their orbitals with the same coefficients. For
    /// real orbitals this is always so.
    pub fn is_self_conjugate(&self) -> bool {
        self.orbitals.is_self_conjugate()
    }

    /// Returns the vectors for the pairs of orbitals whose irreps have the given `product`. There
    /// must be at least one pair.
    fn of_product(&self, product: Irrep) -> StoredVectors<'_> {
        let find = |product: Irrep| self.blocks.iter().find(|block| block.irrep == product);
        let (block, pairs) = if let Some(block) = find(product) {
            (block, vec![[0, 0, self.orbitals.n_pairs(product)]])
        } else {
            let inverse = product.inverse();
            let block = find(inverse).expect("the orbitals have irreps of functions");
            (block, self.orbitals.conjugate_pairs(inverse))
        };
        StoredVectors {
            n_vectors: block.n_vectors,
            values: &self.values[block.range.clone()],
            pairs,
        }
    }
}

/// The vectors `B_pq,P` for one product of the irreps of `p` and `q`, as they are stored.
struct StoredVectors<'a> {
    n_vectors: usize,
    /// The elements with `P` running fastest, then the stored pair.
    values: &'a [f64],
    /// Which stored pairs are for which pairs `pq`: the first of some consecutive stored ones, the
    /// first pair among those with this product, and their number.
    pairs: Vec<[usize; 3]>,
}

impl<'a> StoredVectors<'a> {
    /// Returns the matrix with the vectors `P` as rows and the `len` stored pairs from `start` on
    /// as columns.
    fn vectors(&self, start: usize, len: usize) -> MatrixRef<'a> {
        let values = &self.values[self.n_vectors * start..][..self.n_vectors * len];
        MatrixRef::from_column_major_slice(values, self.n_vectors, len)
    }
}

/// The vectors over functions from which those for the pairs of orbitals with one product of irreps
/// are made.
struct VectorsOfProduct<'a> {
    block: EriFactorBlock<'a>,
    /// Whether the block has the inverse of the product, so that its elements are taken for the
    /// conjugates of its functions.
    is_conjugated: bool,
}

impl<'a> VectorsOfProduct<'a> {
    /// `product` has to be that of the irreps of two functions of `factors`.
    fn new(factors: &'a EriFactorBlocks<'_>, product: Irrep) -> Self {
        let find = |irrep: Irrep| factors.blocks().find(|block| block.irrep == irrep);
        let (block, is_conjugated) = match find(product) {
            Some(block) => (Some(block), false),
            None => (find(product.inverse()), true),
        };
        Self {
            block: block.expect("the orbitals have irreps of functions"),
            is_conjugated,
        }
    }

    /// Writes `B_xy,P` for the given `vectors` `P` and the pairs `xy` of `orbitals` to
    /// `transformed`, with `P` running fastest.
    fn transform(
        &self,
        vectors: Range<usize>,
        orbitals: &OrbitalPairs,
        workspaces: &mut Workspaces<'_>,
        transformed: &mut [f64],
    ) {
        if transformed.is_empty() {
            return;
        }
        let n_pairs = self.block.n_pairs;
        let functions = PackedPairs {
            blocks: self.block.pair_blocks,
            n_pairs,
            is_conjugated: self.is_conjugated,
        };
        let packed = &self.block.as_slice()[n_pairs * vectors.start..n_pairs * vectors.end];
        let transformed = SharedSums::new(transformed);
        let batches: Vec<(usize, &[f64])> = packed.chunks(n_pairs * BATCH_SIZE).enumerate().collect();
        let cost = vectors.len() * orbitals.cost(functions);
        workspaces.for_each(cost, batches, |workspace, (batch, packed)| {
            let start = batch * BATCH_SIZE;
            let rows = start..start + packed.len() / n_pairs;
            orbitals.transform(packed, functions, workspace, |block| {
                block.copy_to_rows(transformed, 0, vectors.len(), rows.clone());
            });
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
    threads: &Threads,
) -> Result<BlockTensor, MemoryError> {
    let inverse = factors.adapted_basis().inverse_transform();
    let bra = OrbitalPairs::new(factors.irreps(), &inverse, [p, q]);
    let same_pairs = std::ptr::eq(p, r) && std::ptr::eq(q, s);
    let ket = (!same_pairs).then(|| OrbitalPairs::new(factors.irreps(), &inverse, [r, s]));
    let ket_pairs = ket.as_ref().unwrap_or(&bra);
    let columns = ket_pairs.spaces().map(|space| space.inverse());
    let mut integrals = BlockTensor::zeros(&bra.spaces(), &columns, budget, "transformed integrals")?;
    let mut workspaces = Workspaces::new([&bra, ket_pairs], budget, threads);
    fill_matrices(&mut integrals, [&bra, ket_pairs], |matrices| {
        for matrix in matrices {
            let source = VectorsOfProduct::new(factors, matrix.product);
            let (n_pq, n_rs, n_vectors) = (matrix.n_rows, matrix.n_columns(), source.block.vectors.ncols());
            let mut matrix = MatrixMut::from_column_major_slice(matrix.values, n_pq, n_rs);
            let per_vector = if same_pairs { n_pq } else { n_pq + n_rs };
            let part = part_size(budget, per_vector, n_vectors);
            let (mut transformed, _reservation) = budget.filled_vec(per_vector * part, 0.0, "transformed vectors")?;
            for start in (0..n_vectors).step_by(part) {
                let vectors = start..(start + part).min(n_vectors);
                let n_part = vectors.len();
                let (left, right) = transformed[..per_vector * n_part].split_at_mut(n_pq * n_part);
                source.transform(vectors.clone(), &bra, &mut workspaces, left);
                let left = MatrixRef::from_column_major_slice(left, n_part, n_pq);
                let target = matrix.reborrow();
                if let Some(ket) = &ket {
                    source.transform(vectors, ket, &mut workspaces, right);
                    let right = MatrixRef::from_column_major_slice(right, n_part, n_rs);
                    let (a, b) = (left.transpose(), right);
                    add_products(1.0, [Product { target, a, b }], threads);
                } else {
                    add_gram(target, 1.0, left, threads);
                }
            }
        }
        Ok(())
    })?;
    Ok(integrals)
}
