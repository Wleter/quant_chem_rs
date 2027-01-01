//! The sums over pairs of empty orbitals in symmetry blocks.

use std::collections::BTreeMap;
use std::ops::Range;

use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
};
use qc_matrix::{
    MatrixMut,
    MatrixRef,
    Product,
    add_products,
};
use qc_orbital_integrals::{
    BlockHalfTransformed,
    BlockSource,
    OrbitalSet,
    TransformedVectors,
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

use crate::ladder::{
    Exchange,
    MIN_PARTS,
    PURPOSE,
    SUM_PURPOSE,
    both_orders,
    for_each_plain_pair,
};

/// An orbital as the position of its irrep in [`IndexSpace::blocks`], and its number among the
/// orbitals of this irrep. The order of such pairs is that of the orbitals in the space.
pub(crate) type Orbital = (usize, usize);

/// The order of the pairs `pq` of orbitals of one space, each stored only once.
///
/// Pairs with the same product of irreps are numbered together. Those with `p` and `q` of different
/// irreps are the full rectangle for `p` in the later irrep, for both kinds of [`Exchange`]. Those
/// of the same irrep are the pairs from [`Exchange::first`] on. In both, `p` runs fastest.
#[derive(Debug)]
pub(crate) struct PairSpace {
    exchange: Exchange,
    /// The number of orbitals of each irrep.
    dims: Vec<usize>,
    /// The products of the irreps of the pairs, with the number of pairs.
    products: Vec<(Irrep, usize)>,
    /// For each irrep of `p` and each irrep of `q` up to it, the position of their product in
    /// `products`, and that of their first pair among those with this product.
    blocks: Vec<Vec<(usize, usize)>>,
}

impl PairSpace {
    pub(crate) fn new(exchange: Exchange, space: &IndexSpace) -> Self {
        let mut products: Vec<(Irrep, usize)> = Vec::new();
        let mut blocks = Vec::with_capacity(space.blocks().len());
        for (p, &(irrep_p, n_p)) in space.blocks().iter().enumerate() {
            let row = space.blocks()[..=p].iter().enumerate().map(|(q, &(irrep_q, n_q))| {
                let irrep = irrep_p * irrep_q;
                let product = products.iter().position(|&(other, _)| other == irrep).unwrap_or_else(|| {
                    products.push((irrep, 0));
                    products.len() - 1
                });
                let n_pairs = &mut products[product].1;
                let start = *n_pairs;
                *n_pairs += if p == q { exchange.n_pairs(n_p) } else { n_p * n_q };
                (product, start)
            });
            blocks.push(row.collect());
        }
        Self {
            exchange,
            dims: space.blocks().iter().map(|&(_, dim)| dim).collect(),
            products,
            blocks,
        }
    }

    /// Returns whether the pair `pq` is stored, and not `qp` or neither of them.
    fn is_stored(&self, p: Orbital, q: Orbital) -> bool {
        p.0 > q.0 || p.0 == q.0 && p.1 >= self.exchange.first(q.1)
    }

    /// Returns the positions of the stored pairs `pq` for all `p` of the irrep `p_irrep`, which
    /// must not be before that of `q`, and the first of these `p`. The positions are one after the
    /// other in the order of `p`.
    fn positions(&self, p_irrep: usize, q: Orbital) -> (Range<usize>, usize) {
        let (n, start) = (self.dims[p_irrep], self.blocks[p_irrep][q.0].1);
        if p_irrep == q.0 {
            let positions = self.exchange.positions(n, q.1);
            (start + positions.start..start + positions.end, self.exchange.first(q.1))
        } else {
            (start + n * q.1..start + n * (q.1 + 1), 0)
        }
    }

    /// Returns the position of the stored pair `pq` among those with the same product of irreps.
    fn position(&self, p: Orbital, q: Orbital) -> usize {
        let (positions, first) = self.positions(p.0, q);
        positions.start + p.1 - first
    }

    /// Returns the stored pairs `pq` whose irreps have the given product, in their order.
    pub(crate) fn pairs(&self, product: Irrep) -> Vec<(Orbital, Orbital)> {
        let mut pairs = Vec::new();
        for (p_irrep, row) in self.blocks.iter().enumerate() {
            for (q_irrep, &(index, _)) in row.iter().enumerate() {
                if self.products[index].0 != product {
                    continue;
                }
                for q in 0..self.dims[q_irrep] {
                    let first = if p_irrep == q_irrep { self.exchange.first(q) } else { 0 };
                    pairs.extend((first..self.dims[p_irrep]).map(|p| ((p_irrep, p), (q_irrep, q))));
                }
            }
        }
        pairs
    }
}

/// The order of all pairs `pq` of orbitals of two spaces in the rows or columns of a
/// [`BlockTensor`]. If both spaces are the same, each pair occurs in both orders.
#[derive(Debug)]
pub(crate) struct OrderedPairs {
    /// The numbers of orbitals `p` and `q` of each irrep.
    dims: [Vec<usize>; 2],
    /// The pairs for each product of their irreps.
    products: BTreeMap<Irrep, ProductPairs>,
    /// For each irrep of `p` and each irrep of `q`, the first pair among those with the same
    /// product.
    starts: Vec<Vec<usize>>,
}

/// Pairs of two orbitals whose irreps have the same product.
#[derive(Debug, Default)]
struct ProductPairs {
    /// The number of pairs.
    len: usize,
    /// The irreps of both orbitals, as positions in [`IndexSpace::blocks`], with the first pair
    /// that has them.
    parts: Vec<([usize; 2], usize)>,
}

impl OrderedPairs {
    pub(crate) fn new(spaces: [&IndexSpace; 2]) -> Self {
        let [p_irreps, q_irreps] = spaces.map(IndexSpace::blocks);
        let mut products: BTreeMap<Irrep, ProductPairs> = BTreeMap::new();
        let mut starts = vec![vec![0; q_irreps.len()]; p_irreps.len()];
        for (q, &(irrep_q, n_q)) in q_irreps.iter().enumerate() {
            for (p, &(irrep_p, n_p)) in p_irreps.iter().enumerate() {
                let pairs = products.entry(irrep_p * irrep_q).or_default();
                pairs.parts.push(([p, q], pairs.len));
                starts[p][q] = pairs.len;
                pairs.len += n_p * n_q;
            }
        }
        Self {
            dims: [p_irreps, q_irreps].map(|irreps| irreps.iter().map(|&(_, dim)| dim).collect()),
            products,
            starts,
        }
    }

    /// Returns the position of `pq` among the pairs with the same product of irreps.
    pub(crate) fn position(&self, p: Orbital, q: Orbital) -> usize {
        self.starts[p.0][q.0] + p.1 + self.dims[0][p.0] * q.1
    }

    /// Returns all pairs whose irreps have the given product.
    pub(crate) fn pairs(&self, product: Irrep) -> impl Iterator<Item = (Orbital, Orbital)> {
        let parts = self.products.get(&product).into_iter().flat_map(|pairs| &pairs.parts);
        parts.flat_map(|&([p_irrep, q_irrep], _)| {
            let (n_p, n_q) = (self.dims[0][p_irrep], self.dims[1][q_irrep]);
            (0..n_q).flat_map(move |q| (0..n_p).map(move |p| ((p_irrep, p), (q_irrep, q))))
        })
    }
}

/// Sums over pairs of empty orbitals, one for each row: which amplitudes they are computed from and
/// to what they are added.
///
/// The pairs `ij` of all of them have the same product of irreps. The vectors have one entry for
/// each tensor.
#[derive(Debug)]
pub(crate) struct PairSums {
    n_rows: usize,
    sources: Vec<Vec<PairTerm>>,
    targets: Vec<Vec<PairTerm>>,
}

/// The part of a tensor in one row of [`PairSums`].
#[derive(Debug)]
struct PairTerm {
    row: usize,
    /// The row `ij` of the tensor among those with the same product of irreps.
    ij: usize,
    factor: f64,
}

impl PairSums {
    pub(crate) fn new(n_tensors: usize) -> Self {
        let none = || (0..n_tensors).map(|_| Vec::new()).collect();
        Self {
            n_rows: 0,
            sources: none(),
            targets: none(),
        }
    }

    /// Adds a sum. Both the amplitudes and what it is added to are given by the index of a tensor,
    /// the position of `ij` in it, and a factor.
    pub(crate) fn push(&mut self, sources: &[(usize, usize, f64)], targets: &[(usize, usize, f64)]) {
        let row = self.n_rows;
        for (all, terms) in [(&mut self.sources, sources), (&mut self.targets, targets)] {
            for &(tensor, ij, factor) in terms {
                all[tensor].push(PairTerm { row, ij, factor });
            }
        }
        self.n_rows += 1;
    }
}

/// Returns the positions of the elements of `tensor` whose rows have the given irrep, and the
/// number of these rows.
pub(crate) fn matrix_positions(tensor: &BlockTensor, irrep: Irrep) -> (Range<usize>, usize) {
    let mut start = 0;
    for (other, matrix) in tensor.matrices() {
        let end = start + matrix.nrows() * matrix.ncols();
        if other == irrep {
            return (start..end, matrix.nrows());
        }
        start = end;
    }
    panic!("the tensor has no rows with the irrep {irrep:?}")
}

/// The smallest number of elements, rows times pairs, that a thread packs or unpacks at once in
/// [`BlockPairIntegrals::add_sums`]. They take about as long as waking a thread.
const MIN_PART: usize = 1 << 13;

/// The combinations `(ac|bd) + (ad|bc)` or `(ac|bd) − (ad|bc)` of integrals over empty orbitals.
///
/// Orbitals with a definite angular momentum need the conjugates of `c` and `d`, `(ac̄|bd̄) ±
/// (ad̄|bc̄)`, because these integrals are summed with amplitudes over `c` and `d`. The irreps of `a`
/// and `b` then have the same product as those of `c` and `d`. The matrices are symmetric like
/// those over real orbitals, because the integrals are real and so equal to their complex
/// conjugates.
#[derive(Debug)]
pub(crate) struct BlockPairIntegrals {
    /// The pairs `ab`, and also `cd`.
    pairs: PairSpace,
    /// The first element of the matrix for each product of irreps in [`PairSpace::products`].
    starts: Vec<usize>,
    /// Symmetric matrices with the pairs `ab` as rows and `cd` as columns, whose irreps have the
    /// same product.
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

impl BlockPairIntegrals {
    /// Returns zeros, to which the integrals are added by [`add`](Self::add).
    pub(crate) fn zeros(exchange: Exchange, empty: &IndexSpace, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let pairs = PairSpace::new(exchange, empty);
        let mut len = 0;
        let starts = pairs.products.iter().map(|&(_, n_pairs)| {
            let start = len;
            len += n_pairs * n_pairs;
            start
        });
        let starts = starts.collect();
        let (values, reservation) = budget.filled_vec(len, 0.0, PURPOSE)?;
        Ok(Self {
            pairs,
            starts,
            values,
            _reservation: reservation,
        })
    }

    /// Returns the stored integrals, one matrix after the other.
    #[cfg(test)]
    pub(crate) fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Adds the integrals `(ac̄|bd̄)` for one pair `bd` and the irreps of `a` and `c` to the
    /// combinations in which they occur. They are the elements of `matrix` in row `a` and column
    /// `c`. The integrals for all pairs `bd`, in both orders, have to be added.
    pub(crate) fn add(&mut self, b: Orbital, d: Orbital, [a_irrep, c_irrep]: [usize; 2], matrix: &[f64]) {
        let (pairs, n_a) = (&self.pairs, self.pairs.dims[a_irrep]);
        if a_irrep < b.0 {
            return;
        }
        // The elements a of a column of `matrix` belong to pairs ab with the same b.
        let (ab, first) = pairs.positions(a_irrep, b);
        let product = pairs.blocks[a_irrep][b.0].0;
        let n_pairs = pairs.products[product].1;
        let stored = &mut self.values[self.starts[product]..][..n_pairs * n_pairs];
        let mut add = |cd: usize, column: &[f64], factor: f64| {
            let stored = &mut stored[n_pairs * cd..][ab.clone()];
            for (value, integral) in stored.iter_mut().zip(&column[first..]) {
                *value += factor * integral;
            }
        };
        for (c, column) in matrix.chunks_exact(n_a).enumerate() {
            let c = (c_irrep, c);
            // (ac|bd) in the combinations with ab and cd
            if pairs.is_stored(c, d) {
                add(pairs.position(c, d), column, 1.0);
            }
            // and in those with ab and dc, where it is the second term.
            if pairs.is_stored(d, c) {
                add(pairs.position(d, c), column, pairs.exchange.sign());
            }
        }
    }

    /// Adds `Σ_cd z_r^cd (ac|bd) ± Σ_cd z_r^cd (bc|ad)` for rows `r` to `targets`, for the pairs
    /// `ab` for which `is_included` returns `true`, in both orders. The sign is that of the
    /// exchange.
    ///
    /// `z_r` is a combination of `taus`. `rows` returns the sums for a product of the irreps of
    /// `ij`. All tensors have the same indices in the order `ij|ab`, with the conjugates of the
    /// empty orbitals in the columns, so the irreps of `i` and `j` have the same product as those
    /// of `a` and `b`. `columns` is the order of the pairs of empty orbitals.
    ///
    /// The pairs are divided among `threads`.
    pub(crate) fn add_sums(
        &self,
        columns: &OrderedPairs,
        rows: impl Fn(Irrep) -> PairSums,
        is_included: impl Fn(Orbital, Orbital) -> bool,
        (targets, taus): (&mut [BlockTensor], &[BlockTensor]),
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<(), MemoryError> {
        let sign = self.pairs.exchange.sign();
        for (&(product, n_pairs), &first) in self.pairs.products.iter().zip(&self.starts) {
            let sums = rows(product);
            let n_rows = sums.n_rows;
            // For each stored pair the columns of `ab` and `ba`, and whether it is included.
            let pairs: Vec<([usize; 2], bool)> = self
                .pairs
                .pairs(product)
                .into_iter()
                .map(|(a, b)| ([columns.position(a, b), columns.position(b, a)], is_included(a, b)))
                .collect();
            if n_rows == 0 || !pairs.iter().any(|&(_, is_included)| is_included) {
                continue;
            }
            let (positions, n_ij) = matrix_positions(&taus[0], product);
            let n_parts = (n_rows * n_pairs / MIN_PART).clamp(1, threads.n_threads());
            let n_pairs_of_part = n_pairs.div_ceil(n_parts);

            let (mut packed, _packed_reservation) = budget.filled_vec(n_rows * n_pairs, 0.0, SUM_PURPOSE)?;
            for (tau, terms) in taus.iter().zip(&sums.sources).filter(|(_, terms)| !terms.is_empty()) {
                let tau = &tau.as_slice()[positions.clone()];
                let parts = pairs.chunks(n_pairs_of_part).zip(packed.chunks_mut(n_rows * n_pairs_of_part));
                threads.map(parts, |(pairs, packed)| {
                    for (&([cd, dc], _), packed) in pairs.iter().zip(packed.chunks_exact_mut(n_rows)) {
                        let [direct, exchanged] = [cd, dc].map(|pair| &tau[n_ij * pair..][..n_ij]);
                        // The pairs cd and dc are one term of the sum, but c = d occurs only once.
                        let weight = if cd == dc { 0.5 } else { 1.0 };
                        for &PairTerm { row, ij, factor } in terms {
                            packed[row] += weight * factor * (direct[ij] + sign * exchanged[ij]);
                        }
                    }
                });
            }

            // The included pairs are products with some columns of the integrals.
            let (mut products, _products_reservation) = budget.filled_vec(n_rows * n_pairs, 0.0, SUM_PURPOSE)?;
            let packed = MatrixRef::from_column_major_slice(&packed, n_rows, n_pairs);
            let integrals = &self.values[first..][..n_pairs * n_pairs];
            let (mut rest, mut start) = (products.as_mut_slice(), 0);
            let runs = pairs.chunk_by(|(_, is_included), (_, next)| is_included == next);
            let of_runs = runs.filter_map(|run| {
                let ab = start..start + run.len();
                start = ab.end;
                let n_columns = ab.len();
                let products = rest
                    .split_off_mut(..n_rows * n_columns)
                    .expect("there is a column for each pair");
                let integrals = &integrals[n_pairs * ab.start..n_pairs * ab.end];
                run[0].1.then(|| Product {
                    target: MatrixMut::from_column_major_slice(products, n_rows, n_columns),
                    a: packed,
                    b: MatrixRef::from_column_major_slice(integrals, n_pairs, n_columns),
                })
            });
            add_products(1.0, of_runs, threads);

            for (target, terms) in targets.iter_mut().zip(&sums.targets).filter(|(_, terms)| !terms.is_empty()) {
                // The columns ab and ba belong to one pair only, so to one thread.
                let target = SharedSums::new(&mut target.as_mut_slice()[positions.clone()]);
                let parts = pairs.chunks(n_pairs_of_part).zip(products.chunks(n_rows * n_pairs_of_part));
                threads.map(parts, |(pairs, products)| {
                    let products = pairs.iter().zip(products.chunks_exact(n_rows));
                    for (&([ab, ba], _), sums) in products.filter(|((_, is_included), _)| *is_included) {
                        let orders = [(ab, 1.0), (ba, sign)];
                        for (column, sign) in orders.into_iter().take(if ab == ba { 1 } else { 2 }) {
                            for &PairTerm { row, ij, factor } in terms {
                                target.add(n_ij * column + ij, sign * factor * sums[row]);
                            }
                        }
                    }
                });
            }
        }
        Ok(())
    }
}

/// Returns the numbers for the four indices of a sub-block.
pub(crate) fn four(numbers: &[usize]) -> [usize; 4] {
    numbers.try_into().expect("the tensor has four indices")
}

/// The integrals `(ac|bd)` over four empty spatial orbitals in symmetry blocks, for the sum
/// `Σ_cd τ_ij^cd (ac|bd)`.
///
/// Instead of `(ac|bd)`, the combinations `(ac|bd) ± (ad|bc)` are stored. They are symmetric (`+`)
/// or antisymmetric (`−`) in `ab` and in `cd`, so only the pairs `a ≥ b` and `c ≥ d` are needed,
/// and both together have half as many elements. The sum separates in the same way, because
/// `τ_ij^cd + τ_ij^dc` only meets the symmetric and `τ_ij^cd − τ_ij^dc` only the antisymmetric
/// integrals.
///
/// Both separate again by the product of the irreps of `a` and `b`, which is that of `c` and `d`
/// too.
#[derive(Debug)]
pub(crate) struct BlockLadder {
    /// The symmetric and the antisymmetric combinations of the integrals.
    integrals: [BlockPairIntegrals; 2],
    /// The order of the pairs of empty orbitals in the amplitudes.
    columns: OrderedPairs,
}

impl BlockLadder {
    /// Computes the integrals over the `empty` orbitals, which have to be
    /// [arranged](BlockSource::arranged), from the integrals `eri`.
    ///
    /// If the memory for intermediate quantities doesn't fit in `budget` beside the result, the
    /// integrals are computed in more parts, which takes longer. Vectors transformed to all pairs
    /// of empty orbitals have to fit in any case.
    pub(crate) fn new(
        eri: BlockSource<'_>,
        empty: &OrbitalSet,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let space = IndexSpace::from_irreps(&empty.irreps);
        let mut ladder = Self::zeros(&space, budget)?;
        for_each_pair(eri, empty, &[empty], budget, threads, |_, b, d, ac, matrix| {
            ladder.add(b, d, ac, matrix)
        })?;
        Ok(ladder)
    }

    /// Computes the integrals from the [vectors](conjugate_pair_vectors) for all pairs of the empty
    /// orbitals, whose irreps are those of `space`. See [`new`](Self::new) for the memory.
    pub(crate) fn from_vectors(
        vectors: &TransformedVectors,
        space: &IndexSpace,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let mut ladder = Self::zeros(space, budget)?;
        let ket = (vectors, space);
        for_each_factor_pair(ket, &[ket], budget, threads, |_, b, d, ac, matrix| {
            ladder.add(b, d, ac, matrix)
        })?;
        Ok(ladder)
    }

    fn zeros(space: &IndexSpace, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let zeros = |exchange| BlockPairIntegrals::zeros(exchange, space, budget);
        Ok(Self {
            integrals: [zeros(Exchange::Symmetric)?, zeros(Exchange::Antisymmetric)?],
            columns: OrderedPairs::new([space, space]),
        })
    }

    /// Adds what the integrals `(ac̄|bd̄)` for one pair `bd` give to both combinations, see
    /// [`BlockPairIntegrals::add`].
    fn add(&mut self, b: Orbital, d: Orbital, ac: [usize; 2], matrix: &[f64]) {
        for integrals in &mut self.integrals {
            integrals.add(b, d, ac, matrix);
        }
    }

    /// Adds `Σ_cd τ_ij^cd (ac|bd)` to `target`, for `i` and `j` in the space `occupied`.
    ///
    /// Both tensors have the indices in the order `ijab`, with the pairs `ij` as rows, and `tau`
    /// must be unchanged if both pairs are exchanged, `τ_ij^ab = τ_ji^ba`.
    pub(crate) fn add_to(
        &self,
        target: &mut BlockTensor,
        tau: &BlockTensor,
        occupied: &IndexSpace,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<(), MemoryError> {
        let ordered = OrderedPairs::new([occupied, occupied]);
        for integrals in &self.integrals {
            // The sums X_ij^ab for i ≥ j are enough, because X_ji^ba = X_ij^ab. For i = j the
            // antisymmetric part is zero.
            let exchange = integrals.pairs.exchange;
            let stored = PairSpace::new(exchange, occupied);
            let rows = |product| {
                let mut sums = PairSums::new(1);
                for (i, j) in stored.pairs(product) {
                    let [ij, ji] = [ordered.position(i, j), ordered.position(j, i)];
                    let targets = [(0, ij, 0.5), (0, ji, 0.5 * exchange.sign())];
                    sums.push(&[(0, ij, 1.0)], &targets[..if i == j { 1 } else { 2 }]);
                }
                sums
            };
            let (targets, taus) = (std::slice::from_mut(&mut *target), std::slice::from_ref(tau));
            integrals.add_sums(&self.columns, rows, |_, _| true, (targets, taus), budget, threads)?;
        }
        Ok(())
    }

    /// Adds sums over pairs of empty orbitals for restricted open-shell orbitals to `targets`,
    /// which have the same part with `S₊ T|0⟩ = 0` as `Σ_cd τ_ij^cd (ac|bd)`. Their other part is
    /// different.
    ///
    /// `targets` and `taus` are for two electrons with spin up, with different spins (`i` and `a`
    /// for spin up), and with spin down, in the order `ij|ab`. For each irrep of the `occupied`
    /// orbitals, the first `n_closed` ones are closed and the others open, and for each irrep of
    /// the empty ones, the first `n_open` are open. `taus` must be zero for the excitations that a
    /// spin doesn't have. Elements of `targets` for such excitations have no meaning.
    ///
    /// # Method
    ///
    /// The restriction relates the amplitudes of different spins, and projecting on it only needs
    /// certain sums of what is left of their equations. With `X` for different spins, `Y` for the
    /// same spin, a bar for spin down, and `a`, `b` empty for both spins, these are
    ///
    /// - `X_ij^ab + X_ij^ba + X_ji^ab + X_ji^ba` and `Y_ij^ab + Y_īj̄^āb̄ + ½ (X_ij^ab − X_ij^ba −
    ///   X_ji^ab + X_ji^ba)` for closed `i`, `j`,
    /// - `X_xj^ab + X_xj^ba` and `Y_xj^ab + ½ (X_xj^ab − X_xj^ba)` for open `x` and closed `j`.
    ///
    /// Since the integrals are the same for all spins, the amplitudes are added before the sums
    /// over `cd`. This leaves as many sums for closed orbitals as in a closed shell. If `a` or `b`
    /// is an open orbital, the sums are done for all spins, but there are few such pairs `ab`.
    pub(crate) fn add_to_projected(
        &self,
        targets: &mut [BlockTensor; 3],
        taus: &[BlockTensor; 3],
        (occupied, n_closed): (&IndexSpace, &[usize]),
        n_open: &[usize],
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<(), MemoryError> {
        const ALPHA: usize = 0;
        const OPPOSITE: usize = 1;
        const BETA: usize = 2;
        let is_closed = |(irrep, i): Orbital| i < n_closed[irrep];
        let is_open = |(irrep, a): Orbital| a < n_open[irrep];
        let has_open = |a: Orbital, b: Orbital| is_open(a) || is_open(b);
        let without_open = |a: Orbital, b: Orbital| !has_open(a, b);
        let ordered = OrderedPairs::new([occupied, occupied]);
        let both = |(i, j): (Orbital, Orbital)| [ordered.position(i, j), ordered.position(j, i)];
        // An open orbital comes first in a pair with a closed one.
        let open_first = |(i, j): (Orbital, Orbital)| if is_closed(j) { (i, j) } else { (j, i) };
        let [symmetric, antisymmetric] = &self.integrals;

        let stored = PairSpace::new(Exchange::Symmetric, occupied);
        let rows = |product| {
            let mut sums = PairSums::new(3);
            for (i, j) in stored
                .pairs(product)
                .into_iter()
                .map(open_first)
                .filter(|&(_, j)| is_closed(j))
            {
                let [ij, ji] = both((i, j));
                if is_closed(i) && i != j {
                    sums.push(
                        &[(OPPOSITE, ij, 1.0), (OPPOSITE, ji, 1.0)],
                        &[(OPPOSITE, ij, 0.25), (OPPOSITE, ji, 0.25)],
                    );
                } else {
                    sums.push(&[(OPPOSITE, ij, 1.0)], &[(OPPOSITE, ij, 0.5)]);
                }
            }
            sums
        };
        symmetric.add_sums(&self.columns, rows, without_open, (targets, taus), budget, threads)?;

        // Amplitudes for the same spin are antisymmetric, so half of them is enough before they
        // are antisymmetrised.
        let stored = PairSpace::new(Exchange::Antisymmetric, occupied);
        let rows = |product| {
            let mut sums = PairSums::new(3);
            for (i, j) in stored.pairs(product).into_iter().map(open_first) {
                let [ij, ji] = both((i, j));
                let mut sources = vec![(ALPHA, ij, 0.5)];
                if is_closed(j) {
                    sources.push((OPPOSITE, ij, 0.5));
                }
                if is_closed(i) {
                    sources.extend([(OPPOSITE, ji, -0.5), (BETA, ij, 0.5)]);
                }
                sums.push(&sources, &[(ALPHA, ij, 1.0), (ALPHA, ji, -1.0)]);
            }
            sums
        };
        antisymmetric.add_sums(&self.columns, rows, without_open, (targets, taus), budget, threads)?;

        let opposite_rows = |product| {
            let mut sums = PairSums::new(3);
            for (i, j) in ordered.pairs(product).filter(|&(_, j)| is_closed(j)) {
                let ij = ordered.position(i, j);
                sums.push(&[(OPPOSITE, ij, 1.0)], &[(OPPOSITE, ij, 0.5)]);
            }
            sums
        };
        symmetric.add_sums(&self.columns, opposite_rows, has_open, (targets, taus), budget, threads)?;
        let rows = |product| {
            let mut sums = opposite_rows(product);
            for (i, j) in stored.pairs(product) {
                if is_closed(i) && is_closed(j) {
                    let [ij, ji] = both((i, j));
                    sums.push(&[(BETA, ij, 0.5)], &[(BETA, ij, 1.0), (BETA, ji, -1.0)]);
                }
            }
            sums
        };
        antisymmetric.add_sums(&self.columns, rows, has_open, (targets, taus), budget, threads)
    }
}

/// Returns for each irrep of `space` the position of its inverse in `conjugates`, that of the
/// conjugate orbitals.
///
/// # Panics
///
/// Panics if `conjugates` doesn't have the conjugates of all orbitals.
fn conjugate_irreps(space: &IndexSpace, conjugates: &IndexSpace) -> Vec<usize> {
    let conjugate = |&(irrep, _): &(Irrep, usize)| {
        let position = conjugates.blocks().iter().position(|&(other, _)| other == irrep.inverse());
        position.expect("the conjugates of all orbitals are in the space")
    };
    space.blocks().iter().map(conjugate).collect()
}

/// Returns the space of the conjugates of the orbitals of `space`, with the irreps in ascending
/// order.
fn conjugate_space(space: &IndexSpace) -> IndexSpace {
    let irreps = space.blocks().iter();
    let irreps: Vec<Irrep> = irreps
        .flat_map(|&(irrep, dim)| std::iter::repeat_n(irrep.inverse(), dim))
        .collect();
    IndexSpace::from_irreps(&irreps)
}

/// Passes on the integrals `(ac̄|bd̄)` for the pairs `bd` in both orders, from those computed for
/// one order.
///
/// The transformations give integrals `(pq|r̄s̄)`, where `p`, `q`, `r` and `s` are from given sets.
/// There are two ways to get `(ac̄|bd̄)` from them:
///
/// - If the sets have the conjugates of all their orbitals, with the same coefficients, all four
///   are from these sets. `(pq|r̄s̄)` is the integral for `c = q̄`, and both for `b = r̄`, `d = s` and
///   for `b = s̄`, `d = r`.
/// - Otherwise `q` and `r` are from the sets of the conjugate orbitals, so `(pq|r̄s̄)` is the
///   integral for `c = q̄`, `b = r̄` and `d = s`. Its complex conjugate `(ca̅|db̅)` is that for the
///   other order of `b` and `d`, with `a` and `c` exchanged.
#[derive(Debug)]
struct BothOrders {
    /// For each irrep of `q` the position of that of `q̄` among the irreps of `c`.
    bra_conjugates: Vec<usize>,
    /// For each irrep of `b` the position of that of `b̄`. Used in the first case only.
    ket_conjugates: Vec<usize>,
    /// Memory for a transposed matrix, in the second case only.
    transposed: Option<(Vec<f64>, MemoryReservation)>,
}

impl BothOrders {
    /// Prepares the integrals with `a` and `c` in the space `bra`, and `b` and `d` in `ket`.
    fn new([bra, ket]: [&IndexSpace; 2], self_conjugate: bool, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let transposed = if self_conjugate {
            None
        } else {
            let largest = bra.blocks().iter().map(|&(_, dim)| dim).max().unwrap_or(0);
            Some(budget.filled_vec(largest * largest, 0.0, PURPOSE)?)
        };
        let (bra_conjugates, ket_conjugates) = if self_conjugate {
            (conjugate_irreps(bra, bra), conjugate_irreps(ket, ket))
        } else {
            (conjugate_irreps(&conjugate_space(bra), bra), Vec::new())
        };
        Ok(Self {
            bra_conjugates,
            ket_conjugates,
            transposed,
        })
    }

    /// Calls `add` with `b`, `d`, the irreps of `a` and `c`, and the matrix of the integrals
    /// `(ac̄|bd̄)`, for both orders of a pair.
    ///
    /// `matrix` has `n_p` rows `p` and the columns `q`, with the given irreps. `pair` has two
    /// orbitals of the space of `b` and `d`: `r` and `s` in the first case, and `r̄` and `s` in the
    /// second one. Each pair must be given in one order only.
    fn pass_on(
        &mut self,
        pair: [Orbital; 2],
        [p_irrep, q_irrep]: [usize; 2],
        n_p: usize,
        matrix: &[f64],
        mut add: impl FnMut(Orbital, Orbital, [usize; 2], &[f64]),
    ) {
        let (a_irrep, c_irrep) = (p_irrep, self.bra_conjugates[q_irrep]);
        if let Some((transposed, _)) = &mut self.transposed {
            let [b, d] = pair;
            add(b, d, [a_irrep, c_irrep], matrix);
            if b != d {
                let n_q = matrix.len() / n_p;
                let transposed = &mut transposed[..matrix.len()];
                for (q, column) in matrix.chunks_exact(n_p).enumerate() {
                    for (p, value) in column.iter().enumerate() {
                        transposed[q + n_q * p] = *value;
                    }
                }
                add(d, b, [c_irrep, a_irrep], transposed);
            }
        } else {
            let [r, s] = pair;
            for (r, s) in both_orders(r, s) {
                add((self.ket_conjugates[r.0], r.1), s, [a_irrep, c_irrep], matrix);
            }
        }
    }
}

/// Computes `(ac̄|bd̄)` for all pairs `bd` of the orbitals `ket`, in both orders, with `a` and `c`
/// from each set of `bras`. All sets have to be [arranged](BlockSource::arranged).
///
/// `add` is called with the index of the set, `b`, `d`, the irreps of `a` and `c`, and the matrix
/// of the integrals with the rows `a` and the columns `c`. `c̄` and `d̄` are the complex conjugates,
/// the orbitals themselves if they are real. `add` is not called where there are no orbitals.
///
/// The sets don't need to have the conjugates of their orbitals. If all have them, with the same
/// coefficients, more parts of the transformation are shared.
///
/// Exact integrals are computed for a third of the orbitals `d` at a time, those from vectors in
/// parts that need little memory beside the vectors. If the intermediate quantities don't fit in
/// `budget`, it is done for fewer orbitals at a time. Only vectors in symmetry blocks have to fit
/// for all pairs of orbitals.
pub(crate) fn for_each_pair(
    eri: BlockSource<'_>,
    ket: &OrbitalSet,
    bras: &[&OrbitalSet],
    budget: &MemoryBudget,
    threads: &Threads,
    mut add: impl FnMut(usize, Orbital, Orbital, [usize; 2], &[f64]),
) -> Result<(), MemoryError> {
    match eri {
        BlockSource::Blocks(eri) => for_each_block_pair(eri, ket, bras, budget, threads, add),
        BlockSource::FactorBlocks(factors) => {
            let with_vectors = |set: &OrbitalSet| {
                let vectors = conjugate_pair_vectors(factors, set, budget, threads)?;
                Ok::<_, MemoryError>((vectors, IndexSpace::from_irreps(&set.irreps)))
            };
            let (ket_vectors, ket_space) = with_vectors(ket)?;
            // The vectors for `ket` are also those of the same set among the bras.
            let others = bras
                .iter()
                .map(|bra| (!std::ptr::eq(*bra, ket)).then(|| with_vectors(bra)).transpose());
            let others: Vec<_> = others.collect::<Result<_, _>>()?;
            let bras: Vec<_> = others
                .iter()
                .map(|other| match other {
                    Some((vectors, space)) => (vectors, space),
                    None => (&ket_vectors, &ket_space),
                })
                .collect();
            for_each_factor_pair((&ket_vectors, &ket_space), &bras, budget, threads, add)
        }
        // All orbitals are real and have the same irrep.
        BlockSource::Plain(eri) => {
            let bras: Vec<_> = bras.iter().map(|bra| &bra.coefficients).collect();
            for_each_plain_pair(eri, &ket.coefficients, &bras, budget, |bra, b, d, matrix| {
                for (b, d) in both_orders((0, b), (0, d)) {
                    add(bra, b, d, [0, 0], matrix);
                }
            })
        }
    }
}

/// Returns the vectors for all pairs `pq̄` of the orbitals of `set`, whose second one is a complex
/// conjugate, as [`for_each_factor_pair`] needs them.
pub(crate) fn conjugate_pair_vectors(
    factors: &EriFactorBlocks<'_>,
    set: &OrbitalSet,
    budget: &MemoryBudget,
    threads: &Threads,
) -> Result<TransformedVectors, MemoryError> {
    if set.is_self_conjugate() {
        TransformedVectors::new(factors, [set, set], budget, threads)
    } else {
        TransformedVectors::new(factors, [set, &set.conjugated()], budget, threads)
    }
}

/// Does the same as [`for_each_pair`] for exact integrals in symmetry blocks.
fn for_each_block_pair(
    eri: &EriBlocks<'_>,
    ket: &OrbitalSet,
    bras: &[&OrbitalSet],
    budget: &MemoryBudget,
    threads: &Threads,
    mut add: impl FnMut(usize, Orbital, Orbital, [usize; 2], &[f64]),
) -> Result<(), MemoryError> {
    let n = ket.len();
    let self_conjugate = ket.is_self_conjugate() && bras.iter().all(|bra| bra.is_self_conjugate());
    // The sets of q in the integrals (pq|r̄s̄), see `BothOrders`, where p is from `bras`.
    let conjugated: Vec<OrbitalSet> = if self_conjugate {
        Vec::new()
    } else {
        bras.iter().map(|bra| bra.conjugated()).collect()
    };
    let bras: Vec<[&OrbitalSet; 2]> = bras
        .iter()
        .enumerate()
        .map(|(index, &bra)| [bra, conjugated.get(index).unwrap_or(bra)])
        .collect();
    let space = |set: &OrbitalSet| IndexSpace::from_irreps(&set.irreps);
    let ket_space = space(ket);
    let both_orders = bras
        .iter()
        .map(|[bra, _]| BothOrders::new([&space(bra), &ket_space], self_conjugate, budget));
    let mut both_orders = both_orders.collect::<Result<Vec<_>, _>>()?;
    let bra_spaces: Vec<[IndexSpace; 2]> = bras.iter().map(|bra| bra.map(space)).collect();

    // The orbitals s, and r or its conjugate.
    let orbitals: Vec<Orbital> = ket_space
        .blocks()
        .iter()
        .enumerate()
        .flat_map(|(irrep, &(_, dim))| (0..dim).map(move |number| (irrep, number)))
        .collect();
    let part = |range: Range<usize>| ket.select(&range.collect::<Vec<_>>());
    let mut start = 0;
    while start < n {
        // Every pair has its first orbital in this part or in an earlier one.
        let mut r_set = part(start..n);
        if !self_conjugate {
            r_set = r_set.conjugated();
        }
        let r_space = space(&r_set);
        let available = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
        let fits = |len: &usize| {
            let s_set = part(start..start + len);
            let columns = [&space(&s_set), &r_space].map(IndexSpace::inverse);
            let half = BlockHalfTransformed::size(eri, [&s_set, &r_set]);
            let integrals = bra_spaces.iter().map(|rows| BlockTensor::size(rows, &columns));
            half + integrals.max().unwrap_or(0) <= available
        };
        let max_len = n.div_ceil(MIN_PARTS).min(n - start);
        // If not even a single orbital fits, the transformation returns the error.
        let len = (1..=max_len).rev().find(fits).unwrap_or(1);
        let s_set = part(start..start + len);
        // (pq|r̄s̄) = (pq|s̄r̄)
        let half = BlockHalfTransformed::new(eri, [&s_set, &r_set], budget, threads)?;

        // The orbitals of each irrep of a set, which are some of `orbitals`.
        let by_irrep = |range: Range<usize>| -> Vec<&[Orbital]> {
            orbitals[range].chunk_by(|(irrep, _), (next, _)| irrep == next).collect()
        };
        let s_orbitals = by_irrep(start..start + len);
        let r_orbitals = by_irrep(start..n);
        // The position in `r_orbitals` for each irrep of r, whose conjugates they are if the sets
        // are not self-conjugate.
        let r_irreps: Vec<usize> = if self_conjugate {
            (0..r_orbitals.len()).collect()
        } else {
            conjugate_irreps(&r_space, &space(&part(start..n)))
        };
        for (index, (&bra, both_orders)) in bras.iter().zip(&mut both_orders).enumerate() {
            let integrals = half.transform(bra, budget, threads)?;
            for block in integrals.sub_blocks() {
                let [p_irrep, q_irrep, s_irrep, r_irrep] = four(&block.irreps);
                // The first two indices are the rows, so the elements for each pair sr are
                // contiguous.
                let n_elements = block.dims[0] * block.dims[1];
                for (r_index, &r) in r_orbitals[r_irreps[r_irrep]].iter().enumerate() {
                    for (s_index, &s) in s_orbitals[s_irrep].iter().enumerate().filter(|&(_, &s)| s <= r) {
                        let position = s_index * block.strides[2] + r_index * block.strides[3];
                        let matrix = &block.values[position..][..n_elements];
                        both_orders.pass_on([r, s], [p_irrep, q_irrep], block.dims[0], matrix, |b, d, ac, matrix| {
                            add(index, b, d, ac, matrix);
                        });
                    }
                }
            }
        }
        start += len;
    }
    Ok(())
}

/// Does the same as [`for_each_pair`] with vectors in symmetry blocks. `ket` and each of the `bras`
/// are the [vectors](conjugate_pair_vectors) for all pairs of the orbitals of a set, with the space
/// of these orbitals.
///
/// The integrals are computed for one orbital `r` and all `s` of an irrep at a time, or for fewer
/// `s` if they don't fit in `budget`. If the sets have the conjugates of all orbitals, those for a
/// pair with an angular momentum `M` about the axis are also those for the pair of the conjugates,
/// with `−M`, and are computed once.
pub(crate) fn for_each_factor_pair(
    (ket, ket_space): (&TransformedVectors, &IndexSpace),
    bras: &[(&TransformedVectors, &IndexSpace)],
    budget: &MemoryBudget,
    threads: &Threads,
    mut add: impl FnMut(usize, Orbital, Orbital, [usize; 2], &[f64]),
) -> Result<(), MemoryError> {
    let irreps = ket_space.blocks();
    let max_len = irreps.iter().map(|&(_, dim)| dim).max().unwrap_or(0);
    for (index, &(bra, bra_space)) in bras.iter().enumerate() {
        let self_conjugate = ket.is_self_conjugate() && bra.is_self_conjugate();
        // The spaces of r and q in the integrals (pq|r̄s̄), see `BothOrders`.
        let [r_space, q_space] = [ket_space, bra_space].map(|space| {
            if self_conjugate {
                space.clone()
            } else {
                conjugate_space(space)
            }
        });
        let sr_pairs = OrderedPairs::new([ket_space, &r_space]);
        let pq_pairs = OrderedPairs::new([bra_space, &q_space]);
        let max_pairs = pq_pairs.products.values().map(|pairs| pairs.len).max().unwrap_or(0);
        if max_pairs * max_len == 0 {
            continue;
        }
        let mut both_orders = BothOrders::new([bra_space, ket_space], self_conjugate, budget)?;
        let available = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
        // If not even a single orbital fits, the reservation returns the error.
        let max_len = (available / max_pairs).clamp(1, max_len);
        let (mut values, _reservation) = budget.filled_vec(max_pairs * max_len, 0.0, PURPOSE)?;
        // For each irrep of `ket_space` the position in `r_space` of the irrep of r, whose
        // conjugate is in `ket_space` if the sets are not self-conjugate.
        let r_irreps: Vec<usize> = if self_conjugate {
            (0..irreps.len()).collect()
        } else {
            conjugate_irreps(ket_space, &r_space)
        };

        let conjugates = self_conjugate.then(|| [ket_space, bra_space].map(|space| conjugate_irreps(space, space)));

        for (last_irrep, &(_, n_last)) in irreps.iter().enumerate() {
            let r_irrep = r_irreps[last_irrep];
            for (s_irrep, &(irrep_s, n_s)) in irreps[..=last_irrep].iter().enumerate() {
                // The product for the pairs sr is also that for pq, because the integrals are over
                // the conjugates of r and s.
                let product = irrep_s * r_space.blocks()[r_irrep].0;
                let conjugates = conjugates.as_ref().filter(|_| product != product.inverse());
                if conjugates.is_some() && product > product.inverse() {
                    continue;
                }
                let Some(ProductPairs { len: n_pq, parts }) = pq_pairs.products.get(&product) else {
                    continue;
                };
                for r in 0..n_last {
                    let n_s_of_r = if s_irrep == last_irrep { r + 1 } else { n_s };
                    for start in (0..n_s_of_r).step_by(max_len) {
                        let s_part = start..(start + max_len).min(n_s_of_r);
                        let values = &mut values[..n_pq * s_part.len()];
                        let first = sr_pairs.position((s_irrep, 0), (r_irrep, r));
                        let columns = first + s_part.start..first + s_part.end;
                        bra.write_columns(ket, product, columns, values, threads);
                        for (s, values) in s_part.zip(values.chunks_exact(*n_pq)) {
                            for &([p, q], start) in parts {
                                let n_p = pq_pairs.dims[0][p];
                                let matrix = &values[start..][..n_p * pq_pairs.dims[1][q]];
                                let mut pass_on = |rs, pq| {
                                    both_orders.pass_on(rs, pq, n_p, matrix, |b, d, ac, matrix| {
                                        add(index, b, d, ac, matrix);
                                    });
                                };
                                pass_on([(last_irrep, r), (s_irrep, s)], [p, q]);
                                if let Some([ket, bra]) = conjugates {
                                    // (pq|r̄s̄) = (p̄q̄|rs)
                                    pass_on([(ket[last_irrep], r), (ket[s_irrep], s)], [bra[p], bra[q]]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use qc_integral::{
        EriFactors,
        EriTensor,
    };
    use qc_matrix::Matrix;
    use qc_orbital_integrals::CorrelatedOrbitals;
    use qc_tensor::add_block_contraction;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::equations::tests::{
        basis,
        orbital_set,
    };
    use crate::spatial_blocks::OrbitalSpaces;
    use crate::spatial_blocks::tests::{
        for_each_linear_molecule,
        for_each_symmetry,
        irregular_doubles,
    };

    /// Compares the sum with the contraction of all integrals `(ac|bd)`.
    fn check(name: &str, eri: BlockSource<'_>, orbitals: &CorrelatedOrbitals) {
        let [occupied, empty] = [&orbitals.occupied, &orbitals.empty].map(|set| eri.arranged(set));
        check_arranged(name, eri, orbitals, [&occupied, &empty]);
    }

    /// Does the same as [`check`] for the sets of occupied and empty orbitals in the form for
    /// `eri`. `orbitals` are in the same order, with the irreps that decide which amplitudes
    /// vanish.
    fn check_arranged(name: &str, eri: BlockSource<'_>, orbitals: &CorrelatedOrbitals, [occupied, empty]: [&OrbitalSet; 2]) {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let spaces = OrbitalSpaces::new(occupied, empty, &budget, &threads);
        let tau = irregular_doubles(&spaces, orbitals);
        // Added to something that is not zero.
        let start = |indices: &[usize]| indices.iter().fold(0.3, |x, &index| (x + index as f64).sin());
        let [mut computed, mut expected] = [(); 2].map(|()| spaces.tensor_from_fn("ij|ab", start));
        let ladder = BlockLadder::new(eri, empty, &budget, &threads).unwrap();
        ladder
            .add_to(&mut computed, &tau, &spaces.occupied, &budget, &threads)
            .unwrap();
        // Divided among threads, if there are enough orbitals.
        let several = Threads::new(NonZeroUsize::new(3).unwrap()).unwrap();
        let mut divided = spaces.tensor_from_fn("ij|ab", start);
        BlockLadder::new(eri, empty, &budget, &several)
            .unwrap()
            .add_to(&mut divided, &tau, &spaces.occupied, &budget, &several)
            .unwrap();
        assert_approx_eq!(abs iter => divided.as_slice(), computed.as_slice(), 1e-12, "{name}, 3 threads");
        let integrals = eri.transform([empty; 4], &budget, &threads).unwrap();
        add_block_contraction(
            expected.labelled_mut("ijab"),
            1.0,
            tau.labelled("ijcd"),
            integrals.labelled("acbd"),
            &budget,
            &threads,
        )
        .unwrap();
        assert_approx_eq!(abs iter => computed.as_slice(), expected.as_slice(), 1e-12, "{name}");
    }

    #[test]
    fn test_sum_vs_plain_contraction() {
        let basis = basis();
        let eri = EriTensor::compute(&basis, 0.0, &MemoryBudget::unlimited()).unwrap();
        for (n_occupied, n_empty) in [(1, 1), (1, 3), (2, 1), (2, 4), (3, 2), (3, 5), (2, 0), (0, 2), (10, 30)] {
            let set = |n, seed: f64| {
                let coefficients = Matrix::from_fn(5, n, |i, p| (seed + 1.3 * i as f64 + 2.9 * p as f64).sin());
                orbital_set(coefficients, vec![0.0; n])
            };
            let orbitals = CorrelatedOrbitals {
                occupied: set(n_occupied, 2.1),
                empty: set(n_empty, 0.8),
            };
            check(&format!("{n_occupied} occupied, {n_empty} empty"), (&eri).into(), &orbitals);
        }
    }

    #[test]
    fn test_sum_in_blocks_vs_plain_contraction() {
        for_each_symmetry(|name, sources, orbitals| {
            for eri in sources {
                check(name, eri, orbitals);
            }
        });
    }

    #[test]
    fn test_sum_over_axial_orbitals_vs_plain_contraction() {
        for_each_linear_molecule(|name, [axial, _, factors], CorrelatedOrbitals { occupied, empty }| {
            for eri in [axial, factors] {
                let arranged = CorrelatedOrbitals {
                    occupied: eri.arranged(occupied),
                    empty: eri.arranged(empty),
                };
                check_arranged(name, eri, &arranged, [&arranged.occupied, &arranged.empty]);
            }
        });
    }

    #[test]
    fn test_integrals_in_parts() {
        let unlimited = MemoryBudget::unlimited();
        let check = |name: &str, sources: &[BlockSource<'_>], empty: &OrbitalSet| {
            for &blocks in sources {
                let expected = BlockLadder::new(blocks, empty, &unlimited, &Threads::serial()).unwrap();
                let stored: usize = expected.integrals.iter().map(|integrals| integrals.values.len()).sum();
                // From too little memory to that for the largest parts. With few orbitals the
                // vectors take several times the memory of the integrals.
                let [mut n_failed, mut n_computed] = [0; 2];
                for numbers in (stored..12 * stored).step_by(stored / 10 + 1) {
                    let budget = MemoryBudget::new(8 * numbers);
                    let Ok(ladder) = BlockLadder::new(blocks, empty, &budget, &Threads::serial()) else {
                        n_failed += 1;
                        continue;
                    };
                    assert_eq!(budget.used(), 8 * stored);
                    for (computed, expected) in ladder.integrals.iter().zip(&expected.integrals) {
                        assert_approx_eq!(abs iter => computed.values, expected.values, 1e-12, "{name}, {numbers} numbers");
                    }
                    n_computed += 1;
                }
                assert!(
                    n_failed > 0 && n_computed > 0,
                    "{name}: {n_failed} failed, {n_computed} computed"
                );
            }
        };
        for_each_symmetry(|name, [blocks, _, factors], orbitals| check(name, &[blocks, factors], &orbitals.empty));
        // The parts separate the orbitals of m and −m.
        for_each_linear_molecule(|name, [axial, _, factors], orbitals| {
            check(name, &[axial, factors], &axial.arranged(&orbitals.empty));
        });
    }

    #[test]
    fn test_vectors_vs_exact_integrals() {
        let budget = MemoryBudget::unlimited();
        let basis = basis();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let factors = EriFactors::cholesky(&basis, 1e-12, &budget).unwrap();
        let coefficients = Matrix::from_fn(5, 4, |i, p| (0.8 + 1.3 * i as f64 + 2.9 * p as f64).sin());
        let empty = orbital_set(coefficients, vec![0.0; 4]);
        let [exact, vectors] = [BlockSource::from(&eri), (&factors).into()]
            .map(|eri| BlockLadder::new(eri, &empty, &budget, &Threads::serial()).unwrap());
        for (computed, expected) in vectors.integrals.iter().zip(&exact.integrals) {
            assert_approx_eq!(abs iter => computed.values, expected.values, 1e-10);
        }
    }
}
