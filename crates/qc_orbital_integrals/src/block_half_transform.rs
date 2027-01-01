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
use qc_parallel::{
    SharedSums,
    Threads,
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

/// The smallest number of multiplications for each thread of a transformation. With the other work
/// on these integrals they take some 20 µs, longer than waking a thread.
const MIN_COST: usize = 1 << 17;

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
/// as the values of an index of a [`BlockTensor`] are, and have the irreps of the functions of the
/// integrals. [`BlockSource::arranged`](crate::BlockSource::arranged) gives such sets. Energies of the same set then belong to the
/// tensor's elements in their order. The four sets are independent of each other. A set can have
/// any part of the orbitals, for example a few at a time if the integrals over all of them don't
/// fit in memory.
///
/// # Complex orbitals
///
/// If the integrals are over [functions with a definite angular
/// momentum](EriBlocks#functions-with-a-definite-angular-momentum) `m`, so are those over orbitals.
/// The tensor then has the elements `(pq|r̄s̄)`, without complex conjugation but with the conjugates
/// of the orbitals `r` and `s` of the given sets, whose spaces are
/// [inverse](IndexSpace::inverse) to those of the sets. This is the form in which sums over pairs
/// of orbitals need no copies (see [`BlockTensor`]). For real orbitals `r̄` is `r`.
///
/// The sets don't need to have the conjugates of their orbitals. If all have them, with the same
/// coefficients, the integrals between pairs whose `m` add up to `−M` are those for `M`, and are
/// copied.
///
/// # Method
///
/// An orbital with the coefficients `C` in the basis functions has `C̃ = U⁻¹ C` in the
/// symmetry-adapted functions `φ̃_p = Σ_μ U_μp φ_μ`, and only those of its own irrep contribute. So
///
/// `(pq|rs) = Σ_ijkl C̃_ip C̃_jq C̃_kr C̃_ls (ij|kl)`
///
/// is computed for each product of irreps separately, by matrix products over one irrep of `k` and
/// `l` at a time and then of `i` and `j`. With `n` irreps of similar size this takes
/// about `1/n²` of the operations of [`transform`](crate::transform). Within a pair, the index
/// that is cheaper to transform comes first, so the order of the sets in a pair doesn't matter for
/// the time.
///
/// The threads share batches of pairs `ij` in the first half and of pairs `rs` in the second one.
/// Their number doesn't change the results.
///
/// An orbital with the angular momentum `m` has the same real coefficients in the functions `χ_m`
/// as the real function `√2 Re ψ` that it is given by has in the functions `c` with
/// `χ_±m = (c ± i s)/√2`. Integrals are stored for `M ≥ 0` only. Those for orbital pairs with `−M`
/// are computed from the same integrals over functions, `(īj̄|kl) = (ij|k̄l̄)`, with the coefficients
/// that the orbitals have in the conjugate functions.
///
/// # Examples
///
/// ```
/// use qc_integral::EriBlocks;
/// use qc_matrix::Matrix;
/// use qc_orbital_integrals::{
///     BlockHalfTransformed,
///     OrbitalForm,
///     OrbitalSet,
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
/// let eri = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial())?;
/// let [even, odd] = ["a′", "a″"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
/// let orbitals = OrbitalSet {
///     coefficients: Matrix::identity(3),
///     energies: vec![-0.5, -0.4, -0.3],
///     irreps: vec![even, even, odd],
///     form: OrbitalForm::Real,
/// };
///
/// let threads = Threads::serial();
/// let half = BlockHalfTransformed::new(&eri, [&orbitals, &orbitals], &budget, &threads)?;
/// let integrals = half.transform([&orbitals, &orbitals], &budget, &threads)?;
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
    /// The orbitals `r` and `s`.
    ket: OrbitalPairs,
    /// Where the integrals for each product of irreps are.
    halves: Vec<Half>,
    /// The integrals `(ij|rs)` with the pair `ij` running fastest, in the order of `eri`, then `rs`
    /// in the order of the columns of a [`BlockTensor`].
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

/// The integrals `(ij|r̄s̄)` for all pairs `rs` whose irreps have the same product.
#[derive(Clone, Debug)]
struct Half {
    /// The product of the irreps of `r` and `s`.
    product: Irrep,
    /// The index among the triangles of the integrals over functions.
    triangle: usize,
    /// Whether the triangle is that of the inverse of `product`. The rows are then the pairs of the
    /// conjugates of its functions.
    is_conjugated: bool,
    /// The number of pairs `ij`.
    n_pairs: usize,
    /// The positions in [`BlockHalfTransformed::values`].
    range: Range<usize>,
}

impl Half {
    /// Returns what has to be stored for all triangles of `eri`, in the order of the storage.
    ///
    /// `n_orbital_pairs` gives the number of pairs `rs` with a product of irreps. If `r` and `s`
    /// are from sets that are `self_conjugate`, the integrals for a product and its inverse are the
    /// same, and there is only one of the two.
    fn all(eri: &EriBlocks<'_>, n_orbital_pairs: impl Fn(Irrep) -> usize, self_conjugate: bool) -> Vec<Self> {
        let mut len = 0;
        let mut halves = Vec::new();
        for (index, triangle) in eri.triangles().enumerate() {
            let product = product(eri, &triangle);
            let needs_inverse = !self_conjugate && product != product.inverse();
            let inverse = needs_inverse.then_some((product.inverse(), true));
            for (product, is_conjugated) in [(product, false)].into_iter().chain(inverse) {
                let start = len;
                len += triangle.n_pairs * n_orbital_pairs(product);
                halves.push(Self {
                    product,
                    triangle: index,
                    is_conjugated,
                    n_pairs: triangle.n_pairs,
                    range: start..len,
                });
            }
        }
        halves
    }
}

impl<'a> BlockHalfTransformed<'a> {
    /// Transforms the pair `rs` to the orbitals in `ket`, with the work divided among `threads`.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the result doesn't fit in `budget`. For each product of irreps
    /// it has the number of pairs of functions `i ≥ j` times that of pairs of orbitals `rs`, where
    /// a product and its inverse count once if the sets have the conjugates of all their orbitals.
    /// The work is not split to fit, but fewer threads work if the budget has no memory left for
    /// their intermediate results.
    ///
    /// # Panics
    ///
    /// Panics if the orbitals of a set are not sorted by irrep, if one doesn't have the irrep given
    /// for it, or if the coefficients don't have one row per basis function.
    pub fn new(
        eri: &'a EriBlocks<'a>,
        ket: [&OrbitalSet; 2],
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let inverse = eri.adapted_basis().inverse_transform();
        let orbitals = OrbitalPairs::new(eri.irreps(), &inverse, ket);
        let halves = Half::all(eri, |product| orbitals.n_pairs(product), orbitals.is_self_conjugate);
        let len = halves.last().map_or(0, |half| half.range.end);
        let (mut values, reservation) = budget.filled_vec(len, 0.0, "half-transformed integrals")?;

        let triangles: Vec<EriTriangle<'_>> = eri.triangles().collect();
        let functions = |half: &Half| PackedPairs {
            blocks: triangles[half.triangle].pair_blocks,
            n_pairs: half.n_pairs,
            is_conjugated: half.is_conjugated,
        };
        let (mut cost, mut batches) = (0, Vec::new());
        for half in halves.iter().filter(|half| !half.range.is_empty()) {
            // Gathering the columns takes time for each integral too.
            cost += half.n_pairs * (orbitals.cost(functions(half)) + half.n_pairs);
            let starts = (0..half.n_pairs).step_by(BATCH_SIZE);
            batches.extend(starts.map(|start| (half, start..half.n_pairs.min(start + BATCH_SIZE))));
        }
        let target = SharedSums::new(&mut values);
        Workspaces::new([&orbitals], budget, threads).for_each(cost, batches, |workspace, (half, batch)| {
            let n_pairs = half.n_pairs;
            let mut columns = std::mem::take(&mut workspace.gathered);
            columns.resize(n_pairs * batch.len(), 0.0);
            gather_columns(triangles[half.triangle].values, n_pairs, batch.clone(), &mut columns);
            orbitals.transform(&columns, functions(half), workspace, |block| {
                block.copy_to_rows(target, half.range.start, n_pairs, batch.clone());
            });
            workspace.gathered = columns;
        });
        Ok(Self {
            eri,
            inverse,
            ket: orbitals,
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
        let self_conjugate = ket.iter().all(|set| set.is_self_conjugate());
        Half::all(eri, n_orbital_pairs, self_conjugate)
            .last()
            .map_or(0, |half| half.range.end)
    }

    /// Returns the integrals `(pq|rs)` with the orbitals `p` and `q` in `bra`, computed by the
    /// `threads`.
    ///
    /// The tensor has the pairs `pq` as rows and `rs` as columns. The space of `p` and `q` is
    /// [`IndexSpace::from_irreps`] of the irreps of the set, and that of `r` and `s` its
    /// [inverse](IndexSpace::inverse), which is the same for real orbitals (see [Complex
    /// orbitals](#complex-orbitals)). The position of an orbital in the index is that in the set.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the tensor doesn't fit in `budget`.
    ///
    /// # Panics
    ///
    /// Panics for the same sets of orbitals as [`new`](Self::new).
    pub fn transform(
        &self,
        bra: [&OrbitalSet; 2],
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<BlockTensor, MemoryError> {
        let orbitals = OrbitalPairs::new(self.eri.irreps(), &self.inverse, bra);
        let columns = self.ket.spaces().map(|space| space.inverse());
        let mut integrals = BlockTensor::zeros(&orbitals.spaces(), &columns, budget, "transformed integrals")?;
        fill_matrices(&mut integrals, [&orbitals, &self.ket], |matrices| {
            let (mut cost, mut batches) = (0, Vec::new());
            for matrix in matrices {
                let n_columns = matrix.n_columns();
                let of_matrix = self.batches(matrix);
                cost += of_matrix
                    .first()
                    .map_or(0, |batch| n_columns * orbitals.cost(batch.functions));
                batches.extend(of_matrix);
            }
            Workspaces::new([&orbitals], budget, threads).for_each(cost, batches, |workspace, mut batch| {
                orbitals.transform(batch.halves, batch.functions, workspace, |block| {
                    block.copy_to_columns(&mut batch.columns);
                });
            });
            Ok(())
        })?;
        Ok(integrals)
    }

    /// Divides the computation of a matrix of the tensor into batches of columns.
    fn batches<'b>(&'b self, matrix: ProductMatrix<'b>) -> Vec<HalfBatch<'b>> {
        let n_columns = matrix.n_columns();
        let ProductMatrix { product, n_rows, values } = matrix;
        let find = |product: Irrep| self.halves.iter().find(|half| half.product == product);
        let mut columns: Vec<&mut [f64]> = values.chunks_exact_mut(n_rows).collect();
        let (half, is_conjugated) = if let Some(half) = find(product) {
            (half, half.is_conjugated)
        } else {
            // The integrals for the conjugates of r and s are stored in the order of these.
            let mut stored: Vec<&mut [f64]> = (0..n_columns).map(|_| Default::default()).collect();
            for [from, to, len] in self.ket.conjugate_pairs(product.inverse()) {
                for column in 0..len {
                    stored[from + column] = std::mem::take(&mut columns[to + column]);
                }
            }
            columns = stored;
            (find(product.inverse()).expect("the orbitals have irreps of functions"), true)
        };
        let triangle = self.eri.triangles().nth(half.triangle).expect("each half has a triangle");
        let functions = PackedPairs {
            blocks: triangle.pair_blocks,
            n_pairs: half.n_pairs,
            is_conjugated,
        };
        let mut columns = columns.into_iter();
        let halves = self.values[half.range.clone()].chunks(half.n_pairs * BATCH_SIZE);
        halves
            .map(|halves| HalfBatch {
                functions,
                halves,
                columns: columns.by_ref().take(BATCH_SIZE).collect(),
            })
            .collect()
    }
}

/// Half-transformed integrals `(ij|rs)` for some pairs `rs`, and where `(pq|rs)` belong.
struct HalfBatch<'a> {
    functions: PackedPairs<'a>,
    /// The integrals with the pair `ij` running fastest.
    halves: &'a [f64],
    /// The column of the result for each pair `rs`.
    columns: Vec<&'a mut [f64]>,
}

/// A matrix of a [`BlockTensor`] of integrals `(pq|rs)`.
pub(crate) struct ProductMatrix<'a> {
    /// The product of the irreps of `p` and `q`.
    pub(crate) product: Irrep,
    pub(crate) n_rows: usize,
    /// The elements, column by column.
    pub(crate) values: &'a mut [f64],
}

impl ProductMatrix<'_> {
    pub(crate) fn n_columns(&self) -> usize {
        self.values.len() / self.n_rows
    }
}

/// Fills the matrices of `integrals` with the pairs `pq` of `bra` as rows and the conjugates of the
/// pairs `rs` of `ket` as columns.
///
/// `compute` is called once with the matrices to be computed, which are zero. If the sets have the
/// conjugates of all orbitals, the matrix for a product of irreps is also that for the inverse
/// product, up to the order of the pairs, and is copied.
pub(crate) fn fill_matrices(
    integrals: &mut BlockTensor,
    [bra, ket]: [&OrbitalPairs; 2],
    compute: impl FnOnce(Vec<ProductMatrix<'_>>) -> Result<(), MemoryError>,
) -> Result<(), MemoryError> {
    // Of an irrep and its inverse, the first one is computed.
    let is_copied = |irrep: Irrep| irrep > irrep.inverse() && bra.is_self_conjugate && ket.is_self_conjugate;
    let mut end = 0;
    let matrices = integrals.matrices().map(|(irrep, matrix)| {
        let start = end;
        end += matrix.nrows() * matrix.ncols();
        (irrep, matrix.nrows(), start..end)
    });
    let matrices: Vec<(Irrep, usize, Range<usize>)> = matrices.collect();
    let values = integrals.as_mut_slice();
    let mut rest = &mut *values;
    let slices = matrices.iter().map(|&(product, n_rows, ref range)| {
        let (values, others) = std::mem::take(&mut rest).split_at_mut(range.len());
        rest = others;
        ProductMatrix { product, n_rows, values }
    });
    compute(slices.filter(|matrix| !is_copied(matrix.product)).collect())?;
    let (copied, computed): (Vec<_>, Vec<_>) = matrices.into_iter().partition(|&(irrep, ..)| is_copied(irrep));
    for (irrep, n_rows, range) in copied {
        let inverse = irrep.inverse();
        let source = computed.iter().find(|&&(other, ..)| other == inverse);
        let (.., source) = source.expect("the conjugates of all orbitals are in the sets");
        let rows = bra.conjugate_pairs(inverse);
        for [from, to, n_columns] in ket.conjugate_pairs(inverse) {
            for column in 0..n_columns {
                let from = source.start + (from + column) * n_rows;
                let to = range.start + (to + column) * n_rows;
                for &[from_row, to_row, len] in &rows {
                    values.copy_within(from + from_row..from + from_row + len, to + to_row);
                }
            }
        }
    }
    Ok(())
}

/// Returns the product of the irreps of the functions in each pair of `triangle`.
fn product(eri: &EriBlocks<'_>, triangle: &EriTriangle<'_>) -> Irrep {
    let pair = triangle.pair_blocks.first().expect("a product is that of some pair");
    eri.irreps()[pair.p].0 * eri.irreps()[pair.q].0
}

/// Two sets of orbitals and the order of their pairs in the rows or columns of a [`BlockTensor`].
#[derive(Debug)]
pub(crate) struct OrbitalPairs {
    /// The irreps of the functions, as in [`EriBlocks::irreps`].
    irreps: Vec<Irrep>,
    /// For each irrep the index of its inverse.
    inverses: Vec<usize>,
    /// Whether both sets have the conjugates of all their orbitals, so that the integrals for a
    /// product of irreps are also those for its inverse.
    is_self_conjugate: bool,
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

/// The pairs of functions `i ≥ j` that the rows of packed matrices belong to.
#[derive(Clone, Copy)]
pub(crate) struct PackedPairs<'a> {
    pub(crate) blocks: &'a [PairBlock],
    pub(crate) n_pairs: usize,
    /// Whether the elements are those for the conjugates of the functions in `blocks`.
    pub(crate) is_conjugated: bool,
}

/// Memory for the intermediate results of [`OrbitalPairs::transform`], reused by the batches.
#[derive(Default)]
pub(crate) struct Workspace {
    /// Matrices over functions that are not stored one after the other.
    gathered: Vec<f64>,
    unpacked: Vec<f64>,
    partial: Vec<f64>,
    transformed: Vec<f64>,
}

/// Threads that transform batches of matrices, with a [`Workspace`] for each.
pub(crate) struct Workspaces<'a> {
    threads: &'a Threads,
    each: Vec<Workspace>,
    /// For the workspaces of all threads but the first one.
    _reservation: Option<MemoryReservation>,
}

impl<'a> Workspaces<'a> {
    /// Prepares the transformation to any of the `orbitals`.
    ///
    /// The workspaces of other threads than the calling one take at most a quarter of what is left
    /// of `budget`. If this is not enough for all `threads`, fewer are used. The one of the calling
    /// thread is always needed, and not reserved.
    pub(crate) fn new<const N: usize>(orbitals: [&OrbitalPairs; N], budget: &MemoryBudget, threads: &'a Threads) -> Self {
        let size = orbitals.iter().map(|orbitals| orbitals.workspace_size()).max().unwrap_or(0);
        let bytes = (size * size_of::<f64>()).max(1);
        let available = budget.limit().saturating_sub(budget.used()) / 4;
        let n_others = (threads.n_threads() - 1).min(available / bytes);
        let reservation = budget.reserve(n_others * bytes, "workspaces of the transformation").ok();
        let n_threads = if reservation.is_some() { 1 + n_others } else { 1 };
        Self {
            threads,
            each: (0..n_threads).map(|_| Workspace::default()).collect(),
            _reservation: reservation,
        }
    }

    /// Calls `transform` for each of the `batches`, which take about `cost` multiplications
    /// together.
    pub(crate) fn for_each<T: Send>(&mut self, cost: usize, batches: Vec<T>, transform: impl Fn(&mut Workspace, T) + Sync) {
        let n_threads = (cost / MIN_COST).clamp(1, self.each.len());
        self.threads.map_with(&mut self.each[..n_threads], batches, transform);
    }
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
        let is_self_conjugate = sets.iter().all(|set| set.is_self_conjugate());
        let position = |(irrep, _): &(Irrep, _)| irreps.iter().position(|(other, _)| *other == irrep.inverse());
        let inverses = irreps
            .iter()
            .map(|irrep| position(irrep).expect("the basis has the conjugates of its functions"));
        let inverses: Vec<usize> = inverses.collect();
        let sets = sets.map(|set| AdaptedOrbitals::new(irreps, &inverses, inverse, set));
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
        Self {
            irreps: irreps.iter().map(|&(irrep, _)| irrep).collect(),
            inverses,
            is_self_conjugate,
            sets,
            starts,
            n_pairs,
        }
    }

    pub(crate) fn spaces(&self) -> [IndexSpace; 2] {
        self.sets.each_ref().map(|set| set.space.clone())
    }

    /// Returns whether both sets have the conjugates of all their orbitals, with equal
    /// coefficients.
    pub(crate) fn is_self_conjugate(&self) -> bool {
        self.is_self_conjugate
    }

    /// Returns the number of pairs whose irreps have the given product.
    pub(crate) fn n_pairs(&self, product: Irrep) -> usize {
        self.n_pairs.get(&product).copied().unwrap_or(0)
    }

    /// Returns where the conjugates of the pairs `xy` with the given `product` of irreps are among
    /// the pairs with the inverse product: the first of some consecutive pairs, the first of their
    /// conjugates, and their number. The sets must have the conjugates of all orbitals.
    pub(crate) fn conjugate_pairs(&self, product: Irrep) -> Vec<[usize; 3]> {
        let n_irreps = self.irreps.len();
        let pairs = (0..n_irreps).flat_map(|y| (0..n_irreps).map(move |x| [x, y]));
        pairs
            .filter(|&[x, y]| self.irreps[x] * self.irreps[y] == product)
            .map(|[x, y]| {
                let [n_x, n_y] = [(0, x), (1, y)].map(|(set, irrep)| self.sets[set].coefficients[irrep].ncols());
                let conjugate = self.starts[self.inverses[y]][self.inverses[x]];
                [self.starts[y][x], conjugate, n_x * n_y]
            })
            .collect()
    }

    /// Returns an upper bound for the numbers in a [`Workspace`], if there are no more orbitals
    /// than functions.
    fn workspace_size(&self) -> usize {
        let n_functions = self.sets[0].coefficients.iter().map(Matrix::nrows);
        let (largest, total) = (n_functions.clone().max().unwrap_or(0), n_functions.sum::<usize>());
        BATCH_SIZE * (3 * largest * largest + total * (total + 1) / 2)
    }

    /// Returns the number of multiplications in [`transform`](Self::transform) for one matrix.
    pub(crate) fn cost(&self, functions: PackedPairs<'_>) -> usize {
        let blocks = functions.blocks.iter();
        let costs = blocks.flat_map(|block| {
            self.factors(block, functions.is_conjugated)
                .map(|(_, [left, right])| multiplications(left, right).into_iter().min().unwrap_or(0))
        });
        costs.sum()
    }

    /// Returns the coefficients with which the matrices over the functions `l` and `k` of a block
    /// are multiplied from the left and from the right, and the set of the left ones.
    ///
    /// The orbitals of either set can belong to the irrep of `k`, and those of the other one to
    /// that of `l`. If both irreps are the same, this is only one case. Cases without orbitals are
    /// left out.
    fn factors(&self, block: &PairBlock, is_conjugated: bool) -> impl Iterator<Item = (usize, [&Matrix; 2])> {
        let [k, l] = self.irreps_of(block, is_conjugated);
        (0..if k == l { 1 } else { 2 })
            .map(move |set_of_l| {
                let (left, right) = (&self.sets[set_of_l], &self.sets[1 - set_of_l]);
                (set_of_l, [&left.coefficients[l], &right.coefficients[k]])
            })
            .filter(|(_, [left, right])| left.ncols() * right.ncols() > 0)
    }

    /// Returns the irreps of the functions `k` and `l` of a block, or of their conjugates.
    fn irreps_of(&self, block: &PairBlock, is_conjugated: bool) -> [usize; 2] {
        [block.p, block.q].map(|irrep| if is_conjugated { self.inverses[irrep] } else { irrep })
    }

    /// Transforms both indices of symmetric matrices `A_b` over functions to orbitals, and calls
    /// `write` with the results for each pair of irreps that has orbitals.
    ///
    /// `packed` has the elements of the matrices one after the other, each for the pairs in
    /// `functions`.
    pub(crate) fn transform(
        &self,
        packed: &[f64],
        functions: PackedPairs<'_>,
        workspace: &mut Workspace,
        mut write: impl FnMut(TransformedBlock<'_>),
    ) {
        let n_matrices = packed.len() / functions.n_pairs;
        for block in functions.blocks {
            let [k, l] = self.irreps_of(block, functions.is_conjugated);
            let mut is_unpacked = false;
            for (set_of_l, [left, right]) in self.factors(block, functions.is_conjugated) {
                let (n_left, n_right) = (left.ncols(), right.ncols());
                if !is_unpacked {
                    let packed = packed.chunks_exact(functions.n_pairs).map(|matrix| &matrix[block.start..]);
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

/// Returns the number of multiplications in `leftᵀ A right` if `A` is multiplied by `left` first,
/// and if by `right` first.
fn multiplications(left: &Matrix, right: &Matrix) -> [usize; 2] {
    let [n_l, n_left] = [left.nrows(), left.ncols()];
    let [n_k, n_right] = [right.nrows(), right.ncols()];
    [n_left * n_k * (n_l + n_right), n_right * n_l * (n_k + n_left)]
}

impl Workspace {
    /// Computes `leftᵀ A_b right` for all matrices `A_b` in `unpacked`, and writes them to
    /// `transformed`, with the columns of `left` running fastest, then `b`, then those of `right`.
    fn transform(&mut self, left: &Matrix, right: &Matrix, n_matrices: usize) {
        let [n_l, n_left] = [left.nrows(), left.ncols()];
        let [n_k, n_right] = [right.nrows(), right.ncols()];
        let unpacked = self.unpacked.as_slice();
        self.transformed.resize(n_left * n_matrices * n_right, 0.0);
        let [left_first, right_first] = multiplications(left, right);
        if left_first <= right_first {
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
    /// Copies the matrices to the `rows` of a matrix, one row for each of them. It has a column
    /// with `n_rows` elements for each pair `xy`, and begins at the position `first` in `target`.
    pub(crate) fn copy_to_rows(&self, target: SharedSums<'_>, first: usize, n_rows: usize, rows: Range<usize>) {
        let [n_x, n_y] = self.dims;
        for (x, y) in (0..n_y).flat_map(|y| (0..n_x).map(move |x| (x, y))) {
            let xy = self.start + x + n_x * y;
            let elements = &self.values[x * self.strides[0] + y * self.strides[1]..];
            for (row, value) in rows.clone().zip(elements.iter().step_by(self.matrix_stride)) {
                target.set(first + xy * n_rows + row, *value);
            }
        }
    }

    /// Copies every matrix to the rows of its pairs `xy` in one of the `columns`.
    fn copy_to_columns(&self, columns: &mut [&mut [f64]]) {
        let [n_x, n_y] = self.dims;
        for (b, column) in columns.iter_mut().enumerate() {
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
    /// `functions` and `inverse` are the arguments of [`OrbitalPairs::new`], and `inverses` has the
    /// index of the inverse of each irrep.
    ///
    /// # Panics
    ///
    /// Panics if the orbitals are not sorted by irrep, if one doesn't have its irrep, or if the
    /// coefficients don't have one row per basis function.
    fn new(functions: &[(Irrep, Vec<usize>)], inverses: &[usize], inverse: &Matrix, orbitals: &OrbitalSet) -> Self {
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
        // An orbital with the angular momentum ±m is given by a function that goes as cos(mφ), and
        // these functions have the places of those with m > 0, whose irreps come first.
        let cosines = |irrep: usize| &functions[irrep.min(inverses[irrep])].1;
        let adapted = inverse * coefficients;
        for (orbital, irrep) in irreps.iter().enumerate() {
            let column = adapted.columns(orbital..orbital + 1);
            let largest = (0..n).fold(0.0, |largest: f64, i| largest.max(column[(i, 0)].abs()));
            let own = functions.iter().position(|(other, _)| other == irrep).map(cosines);
            let mut others = functions.iter().map(|(_, functions)| functions);
            assert!(
                own.is_some_and(|own| {
                    others.all(|others| {
                        others == own || others.iter().all(|&i| column[(i, 0)].abs() <= IRREP_TOLERANCE * largest)
                    })
                }),
                "orbital {orbital} of a set doesn't have the irrep given for it"
            );
        }
        let coefficients = functions.iter().enumerate().map(|(index, (irrep, _))| {
            let functions = cosines(index);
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
