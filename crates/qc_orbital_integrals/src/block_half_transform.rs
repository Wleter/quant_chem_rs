//! Integrals over orbitals from integrals over symmetry-adapted functions, in symmetry blocks.

use std::collections::BTreeMap;
use std::ops::Range;

use qc_integral::{
    EriBlocks,
    EriTriangle,
    PairBlock,
};
use qc_matrix::{
    Matrix,
    MatrixMut,
    MatrixRef,
    interleave_columns,
    unpack_symmetric,
};
use qc_symmetry::Irrep;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::OrbitalSet;
use crate::transform::{
    BATCH_SIZE,
    gather_columns,
};

/// The largest accepted coefficient of an orbital in symmetry-adapted functions of other irreps
/// than its own, relative to its largest coefficient.
///
/// For orbitals with the right irreps these coefficients are rounding errors, about 1e-15. An
/// orbital with a wrong irrep has all its coefficients there.
const IRREP_TOLERANCE: f64 = 1e-10;

/// Electron-repulsion integrals `(ij|rs)` with the pair `rs` over orbitals and the pair `ij` still
/// over symmetry-adapted functions, without those that vanish by symmetry.
///
/// It is the first half of the transformation from [`EriBlocks`] to a [`BlockTensor`] of integrals
/// over orbitals. The second half, [`transform`](Self::transform), can be repeated for several sets
/// of orbitals `p` and `q`. For integrals given by vectors there are
/// [`TransformedVectors`](crate::TransformedVectors).
///
/// # Orbitals
///
/// The orbitals of every [`OrbitalSet`] have to be [sorted by irrep](OrbitalSet::sorted_by_irrep),
/// as the values of an index of a [`BlockTensor`] are. Energies of the same set then belong to the
/// tensor's elements in their order. The four sets are independent of each other. A set can have
/// any part of the orbitals, for example a few at a time if the integrals over all of them don't
/// fit in memory.
///
/// # Method
///
/// An orbital with the coefficients `C` in the basis functions has `C̃ = U⁻¹ C` in the
/// symmetry-adapted functions `φ̃_p = Σ_μ U_μp φ_μ`, and only those of its own irrep contribute. So
///
/// `(pq|rs) = Σ_ijkl C̃_ip C̃_jq C̃_kr C̃_ls (ij|kl)`
///
/// is computed for each product of irreps separately, by matrix products over one irrep of `k` and
/// `l` at a time and then of `i` and `j`, on one thread. With `n` irreps of similar size this takes
/// about `1/n²` of the operations of [`transform`](crate::transform). Within a pair, the index
/// that is cheaper to transform comes first, so the order of the sets in a pair doesn't matter for
/// the time.
///
/// # Examples
///
/// ```
/// use qc_integral::EriBlocks;
/// use qc_matrix::Matrix;
/// use qc_orbital_integrals::{
///     BlockHalfTransformed,
///     OrbitalSet,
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
/// let eri = EriBlocks::compute(&adapted, 0.0, &budget)?;
/// let [even, odd] = ["a′", "a″"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
/// let orbitals = OrbitalSet {
///     coefficients: Matrix::identity(3),
///     energies: vec![-0.5, -0.4, -0.3],
///     irreps: vec![even, even, odd],
/// };
///
/// let half = BlockHalfTransformed::new(&eri, [&orbitals, &orbitals], &budget)?;
/// let integrals = half.transform([&orbitals, &orbitals], &budget)?;
/// // (pq|rs) with even products of p and q: xx, yx, xy, yy and zz.
/// let (irrep, matrix) = integrals.matrices().next().unwrap();
/// assert_eq!((irrep, matrix.nrows(), matrix.ncols()), (even, 5, 5));
/// assert!((matrix[(0, 4)] - eri.get(0, 0, 2, 2)).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct BlockHalfTransformed<'a> {
    eri: &'a EriBlocks<'a>,
    /// `U⁻¹`, from basis functions to symmetry-adapted ones.
    inverse: Matrix,
    /// The irreps of the orbitals `r` and `s`.
    ket: [IndexSpace; 2],
    /// Where the integrals for each triangle of `eri` are, in the same order.
    halves: Vec<Half>,
    /// The integrals `(ij|rs)` with the pair `ij` running fastest, in the order of `eri`, then `rs`
    /// in the order of the columns of a [`BlockTensor`].
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

/// The integrals `(ij|rs)` whose pairs have the same product of irreps.
#[derive(Debug)]
struct Half {
    product: Irrep,
    /// The number of pairs `ij`.
    n_pairs: usize,
    /// Their positions in [`BlockHalfTransformed::values`].
    range: Range<usize>,
}

impl<'a> BlockHalfTransformed<'a> {
    /// Transforms the pair `rs` to the orbitals in `ket`.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the result doesn't fit in `budget`. For each product of irreps
    /// it has the number of pairs of functions `i ≥ j` times that of pairs of orbitals `rs`. The
    /// work is not split to fit.
    ///
    /// # Panics
    ///
    /// Panics if the orbitals of a set are not sorted by irrep, if one doesn't have the irrep given
    /// for it, if the coefficients don't have one row per basis function, or if `eri` is not over
    /// [real functions](EriBlocks::has_real_functions).
    pub fn new(eri: &'a EriBlocks<'a>, ket: [&OrbitalSet; 2], budget: &MemoryBudget) -> Result<Self, MemoryError> {
        assert!(eri.has_real_functions(), "the integrals must be over real functions");
        let inverse = eri.adapted_basis().inverse_transform();
        let orbitals = OrbitalPairs::new(eri.irreps(), &inverse, ket);
        let mut len = 0;
        let halves: Vec<Half> = eri
            .triangles()
            .map(|triangle| {
                let (product, n_pairs) = (product(eri, &triangle), triangle.n_pairs);
                let start = len;
                len += n_pairs * orbitals.n_pairs(product);
                Half {
                    product,
                    n_pairs,
                    range: start..len,
                }
            })
            .collect();
        let (mut values, reservation) = budget.filled_vec(len, 0.0, "half-transformed integrals")?;

        let mut columns = Vec::new();
        let mut workspace = Workspace::default();
        for (triangle, half) in eri.triangles().zip(&halves) {
            let (n_pairs, half) = (half.n_pairs, &mut values[half.range.clone()]);
            if half.is_empty() {
                continue;
            }
            for start in (0..n_pairs).step_by(BATCH_SIZE) {
                let batch = start..(start + BATCH_SIZE).min(n_pairs);
                columns.resize(n_pairs * batch.len(), 0.0);
                gather_columns(triangle.values, n_pairs, batch.clone(), &mut columns);
                orbitals.transform(&columns, n_pairs, triangle.pair_blocks, &mut workspace, |block| {
                    block.copy_to_rows(half, n_pairs, batch.clone());
                });
            }
        }
        Ok(Self {
            eri,
            inverse,
            ket: orbitals.spaces(),
            halves,
            values,
            _reservation: reservation,
        })
    }

    /// Returns how many numbers [`new`](Self::new) stores for the pairs `rs` of the orbitals in
    /// `ket`.
    pub fn size(eri: &EriBlocks<'_>, ket: [&OrbitalSet; 2]) -> usize {
        let [r, s] = ket.map(|set| IndexSpace::from_irreps(&set.irreps));
        let n_orbital_pairs = |product: Irrep| -> usize {
            let pairs = r.blocks().iter().flat_map(|r| s.blocks().iter().map(move |s| (r, s)));
            pairs
                .filter(|((irrep_r, _), (irrep_s, _))| *irrep_r * *irrep_s == product)
                .map(|((_, n_r), (_, n_s))| n_r * n_s)
                .sum()
        };
        eri.triangles()
            .map(|triangle| triangle.n_pairs * n_orbital_pairs(product(eri, &triangle)))
            .sum()
    }

    /// Returns the integrals `(pq|rs)` with the orbitals `p` and `q` in `bra`.
    ///
    /// The tensor has the pairs `pq` as rows and `rs` as columns. The space of an index is
    /// [`IndexSpace::from_irreps`] of the irreps of its set, and the position of an orbital in the
    /// index is that in the set.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the tensor doesn't fit in `budget`.
    ///
    /// # Panics
    ///
    /// Panics for the same sets of orbitals as [`new`](Self::new).
    pub fn transform(&self, bra: [&OrbitalSet; 2], budget: &MemoryBudget) -> Result<BlockTensor, MemoryError> {
        let orbitals = OrbitalPairs::new(self.eri.irreps(), &self.inverse, bra);
        let mut integrals = BlockTensor::zeros(&orbitals.spaces(), &self.ket, budget, "transformed integrals")?;
        let matrices: Vec<(Irrep, usize)> = integrals.matrices().map(|(irrep, matrix)| (irrep, matrix.nrows())).collect();
        let mut remaining = integrals.as_mut_slice();
        let mut workspace = Workspace::default();
        for (irrep, n_rows) in matrices {
            // The functions are real, so both pairs of an integral have the same product.
            let mut halves = self.eri.triangles().zip(&self.halves);
            let (triangle, half) = halves
                .find(|(_, half)| half.product == irrep)
                .expect("the orbitals have irreps of functions");
            let (n_pairs, half) = (half.n_pairs, &self.values[half.range.clone()]);
            let (matrix, rest) = remaining.split_at_mut(n_rows * (half.len() / n_pairs));
            remaining = rest;
            let batches = half.chunks(n_pairs * BATCH_SIZE);
            for (half, columns) in batches.zip(matrix.chunks_mut(n_rows * BATCH_SIZE)) {
                orbitals.transform(half, n_pairs, triangle.pair_blocks, &mut workspace, |block| {
                    block.copy_to_columns(columns, n_rows);
                });
            }
        }
        Ok(integrals)
    }
}

/// Returns the product of the irreps of the functions in each pair of `triangle`.
fn product(eri: &EriBlocks<'_>, triangle: &EriTriangle<'_>) -> Irrep {
    let pair = triangle.pair_blocks.first().expect("a product is that of some pair");
    eri.irreps()[pair.p].0 * eri.irreps()[pair.q].0
}

/// Two sets of orbitals and the order of their pairs in the rows or columns of a [`BlockTensor`].
#[derive(Debug)]
pub(crate) struct OrbitalPairs {
    sets: [AdaptedOrbitals; 2],
    /// For irrep `x` of the first and `y` of the second orbital, numbered as in
    /// [`EriBlocks::irreps`], the position of their first pair among those with the same product,
    /// at `starts[y][x]`.
    starts: Vec<Vec<usize>>,
    /// The number of pairs with each product of irreps.
    n_pairs: BTreeMap<Irrep, usize>,
}

/// The orbitals of an [`OrbitalSet`] in symmetry-adapted functions.
#[derive(Debug)]
struct AdaptedOrbitals {
    space: IndexSpace,
    /// For each irrep of [`EriBlocks::irreps`] the coefficients `C̃`, with a row for each function
    /// and a column for each orbital of this irrep.
    coefficients: Vec<Matrix>,
}

/// Memory for the intermediate results of [`OrbitalPairs::transform`], reused by the batches.
#[derive(Default)]
pub(crate) struct Workspace {
    unpacked: Vec<f64>,
    partial: Vec<f64>,
    transformed: Vec<f64>,
}

/// Matrices over orbitals `x` and `y` with one irrep each, from [`OrbitalPairs::transform`].
pub(crate) struct TransformedBlock<'a> {
    /// The position of the first pair `xy`, among those with the same product of irreps.
    start: usize,
    /// The numbers of orbitals `x` and `y`.
    dims: [usize; 2],
    /// The distances in `values` between neighbours `x` and `y`.
    strides: [usize; 2],
    /// The distance between the same elements of successive matrices.
    matrix_stride: usize,
    values: &'a [f64],
}

impl OrbitalPairs {
    /// `irreps` has the functions of each irrep, as [`EriBlocks::irreps`], and `inverse` is `U⁻¹`.
    ///
    /// # Panics
    ///
    /// Panics for the same sets of orbitals as [`BlockHalfTransformed::new`].
    pub(crate) fn new(irreps: &[(Irrep, Vec<usize>)], inverse: &Matrix, sets: [&OrbitalSet; 2]) -> Self {
        let sets = sets.map(|set| AdaptedOrbitals::new(irreps, inverse, set));
        let mut n_pairs = BTreeMap::new();
        let mut starts = Vec::with_capacity(irreps.len());
        for ((irrep_y, _), y) in irreps.iter().zip(&sets[1].coefficients) {
            let row = irreps.iter().zip(&sets[0].coefficients).map(|((irrep_x, _), x)| {
                let n: &mut usize = n_pairs.entry(*irrep_x * *irrep_y).or_default();
                let start = *n;
                *n += x.ncols() * y.ncols();
                start
            });
            starts.push(row.collect());
        }
        Self { sets, starts, n_pairs }
    }

    pub(crate) fn spaces(&self) -> [IndexSpace; 2] {
        self.sets.each_ref().map(|set| set.space.clone())
    }

    /// Returns the number of pairs whose irreps have the given product.
    pub(crate) fn n_pairs(&self, product: Irrep) -> usize {
        self.n_pairs.get(&product).copied().unwrap_or(0)
    }

    /// Transforms both indices of symmetric matrices `A_b` over functions to orbitals, and calls
    /// `write` with the results for each pair of irreps that has orbitals.
    ///
    /// `packed` has the elements of the matrices one after the other, each for the `n_functions`
    /// pairs of functions in `pair_blocks`.
    pub(crate) fn transform(
        &self,
        packed: &[f64],
        n_functions: usize,
        pair_blocks: &[PairBlock],
        workspace: &mut Workspace,
        mut write: impl FnMut(TransformedBlock<'_>),
    ) {
        let n_matrices = packed.len() / n_functions;
        for &PairBlock { p: k, q: l, start } in pair_blocks {
            // The orbitals of either set can belong to the irrep of k, and those of the other one
            // to that of l. If both irreps are the same, this is only one case.
            let mut is_unpacked = false;
            for set_of_l in 0..if k == l { 1 } else { 2 } {
                let left = &self.sets[set_of_l].coefficients[l];
                let right = &self.sets[1 - set_of_l].coefficients[k];
                let (n_left, n_right) = (left.ncols(), right.ncols());
                if n_left == 0 || n_right == 0 {
                    continue;
                }
                if !is_unpacked {
                    let packed = packed.chunks_exact(n_functions).map(|matrix| &matrix[start..]);
                    unpack(packed, [left.nrows(), right.nrows()], k == l, &mut workspace.unpacked);
                    is_unpacked = true;
                }
                workspace.transform(left, right, n_matrices);
                // The order is (left, matrix, right).
                let (stride_left, stride_right) = (1, n_left * n_matrices);
                let (irreps, dims, strides) = if set_of_l == 0 {
                    ([l, k], [n_left, n_right], [stride_left, stride_right])
                } else {
                    ([k, l], [n_right, n_left], [stride_right, stride_left])
                };
                write(TransformedBlock {
                    start: self.starts[irreps[1]][irreps[0]],
                    dims,
                    strides,
                    matrix_stride: n_left,
                    values: &workspace.transformed,
                });
            }
        }
    }
}

/// Writes the elements between functions `l` and `k` of matrices `A_b`, whose numbers are in
/// `dims`, to `unpacked`, with `l` running fastest, then `b`, then `k`.
///
/// Each item of `packed` begins with the elements of a matrix, with `l` running fastest, up to `k`
/// if it `is_triangle`.
fn unpack<'a>(
    packed: impl ExactSizeIterator<Item = &'a [f64]>,
    [n_l, n_k]: [usize; 2],
    is_triangle: bool,
    unpacked: &mut Vec<f64>,
) {
    unpacked.resize(n_l * packed.len() * n_k, 0.0);
    if is_triangle {
        unpack_symmetric(packed.map(|matrix| &matrix[..n_l * (n_l + 1) / 2]), n_l, unpacked);
    } else {
        interleave_columns(packed.map(|matrix| &matrix[..n_l * n_k]), n_l, unpacked);
    }
}

impl Workspace {
    /// Computes `leftᵀ A_b right` for all matrices `A_b` in `unpacked`, and writes them to
    /// `transformed`, with the columns of `left` running fastest, then `b`, then those of `right`.
    fn transform(&mut self, left: &Matrix, right: &Matrix, n_matrices: usize) {
        let [n_l, n_left] = [left.nrows(), left.ncols()];
        let [n_k, n_right] = [right.nrows(), right.ncols()];
        let unpacked = self.unpacked.as_slice();
        self.transformed.resize(n_left * n_matrices * n_right, 0.0);
        if n_left * n_k * (n_l + n_right) <= n_right * n_l * (n_k + n_left) {
            self.partial.resize(n_left * n_matrices * n_k, 0.0);
            MatrixMut::from_column_major_slice(&mut self.partial, n_left, n_matrices * n_k).copy_from_product(
                left.transpose(),
                MatrixRef::from_column_major_slice(unpacked, n_l, n_matrices * n_k),
            );
            MatrixMut::from_column_major_slice(&mut self.transformed, n_left * n_matrices, n_right).copy_from_product(
                MatrixRef::from_column_major_slice(&self.partial, n_left * n_matrices, n_k),
                right.as_ref(),
            );
        } else {
            self.partial.resize(n_l * n_matrices * n_right, 0.0);
            MatrixMut::from_column_major_slice(&mut self.partial, n_l * n_matrices, n_right).copy_from_product(
                MatrixRef::from_column_major_slice(unpacked, n_l * n_matrices, n_k),
                right.as_ref(),
            );
            MatrixMut::from_column_major_slice(&mut self.transformed, n_left, n_matrices * n_right).copy_from_product(
                left.transpose(),
                MatrixRef::from_column_major_slice(&self.partial, n_l, n_matrices * n_right),
            );
        }
    }
}

impl TransformedBlock<'_> {
    /// Copies the matrices to the `rows` of `columns`, one row for each matrix. There is a column
    /// with `n_rows` elements for each pair `xy`.
    pub(crate) fn copy_to_rows(&self, columns: &mut [f64], n_rows: usize, rows: Range<usize>) {
        let [n_x, n_y] = self.dims;
        for (x, y) in (0..n_y).flat_map(|y| (0..n_x).map(move |x| (x, y))) {
            let xy = self.start + x + n_x * y;
            let elements = &self.values[x * self.strides[0] + y * self.strides[1]..];
            let elements = elements.chunks(self.matrix_stride);
            for (target, elements) in columns[xy * n_rows..][rows.clone()].iter_mut().zip(elements) {
                *target = elements[0];
            }
        }
    }

    /// Copies every matrix to the rows of its pairs `xy` in one of the `columns`, which have
    /// `n_rows` elements each.
    fn copy_to_columns(&self, columns: &mut [f64], n_rows: usize) {
        let [n_x, n_y] = self.dims;
        for (b, column) in columns.chunks_exact_mut(n_rows).enumerate() {
            let matrix = &self.values[b * self.matrix_stride..];
            let targets = column[self.start..][..n_x * n_y].chunks_exact_mut(n_x);
            for (y, target) in targets.enumerate() {
                let elements = &matrix[y * self.strides[1]..];
                if self.strides[0] == 1 {
                    target.copy_from_slice(&elements[..n_x]);
                } else {
                    for (target, &value) in target.iter_mut().zip(elements.iter().step_by(self.strides[0])) {
                        *target = value;
                    }
                }
            }
        }
    }
}

impl AdaptedOrbitals {
    /// `functions` and `inverse` are the arguments of [`OrbitalPairs::new`].
    ///
    /// # Panics
    ///
    /// Panics if the orbitals are not sorted by irrep, if one doesn't have its irrep, or if the
    /// coefficients don't have one row per basis function.
    fn new(functions: &[(Irrep, Vec<usize>)], inverse: &Matrix, orbitals: &OrbitalSet) -> Self {
        let OrbitalSet {
            coefficients, irreps, ..
        } = orbitals;
        let n = inverse.nrows();
        assert_eq!(
            (coefficients.nrows(), coefficients.ncols()),
            (n, irreps.len()),
            "the coefficients of the orbitals must have one row for each of the {n} basis functions and a column for \
             each orbital"
        );
        assert!(irreps.is_sorted(), "the orbitals must be sorted by irrep");
        let adapted = inverse * coefficients;
        for (orbital, irrep) in irreps.iter().enumerate() {
            let column = adapted.columns(orbital..orbital + 1);
            let largest = (0..n).fold(0.0, |largest: f64, i| largest.max(column[(i, 0)].abs()));
            let mut others = functions.iter().filter(|(other, _)| other != irrep);
            assert!(
                functions.iter().any(|(other, _)| other == irrep)
                    && others.all(|(_, functions)| {
                        functions.iter().all(|&i| column[(i, 0)].abs() <= IRREP_TOLERANCE * largest)
                    }),
                "orbital {orbital} of a set doesn't have the irrep given for it"
            );
        }
        let coefficients = functions.iter().map(|(irrep, functions)| {
            let first = irreps.partition_point(|other| other < irrep);
            let end = irreps.partition_point(|other| other <= irrep);
            Matrix::from_fn(functions.len(), end - first, |i, orbital| {
                adapted[(functions[i], first + orbital)]
            })
        });
        Self {
            space: IndexSpace::from_irreps(irreps),
            coefficients: coefficients.collect(),
        }
    }
}

#[cfg(test)]
mod tests;
