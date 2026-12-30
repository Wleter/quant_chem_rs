//! The sums over pairs of empty orbitals in symmetry blocks.

use std::collections::BTreeMap;
use std::ops::Range;

use qc_integral::EriBlocks;
use qc_matrix::{
    MatrixMut,
    MatrixRef,
};
use qc_orbital_integrals::{
    BlockHalfTransformed,
    BlockSource,
    OrbitalSet,
    TransformedVectors,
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

/// The combinations `(ac|bd) + (ad|bc)` or `(ac|bd) − (ad|bc)` of integrals over empty orbitals.
///
/// Orbitals with a definite angular momentum need the conjugates of `c` and `d`, `(ac̄|bd̄) ±
/// (ad̄|bc̄)`, because these integrals are summed with amplitudes over `c` and `d`. The irreps of `a`
/// and `b` then have the same product as those of `c` and `d`, and the matrices are symmetric like
/// those over real orbitals.
#[derive(Debug)]
pub(crate) struct BlockPairIntegrals {
    /// The pairs `ab`, and also `cd`.
    pairs: PairSpace,
    /// For each irrep the position of its inverse, that of the conjugate orbitals.
    conjugates: Vec<usize>,
    /// The first element of the matrix for each product of irreps in [`PairSpace::products`].
    starts: Vec<usize>,
    /// Symmetric matrices with the pairs `ab` as rows and `cd` as columns, whose irreps have the
    /// same product.
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

impl BlockPairIntegrals {
    /// Returns zeros, to which the integrals are added by [`add`](Self::add).
    ///
    /// # Panics
    ///
    /// Panics if `empty` has the orbitals of an irrep, but not their conjugates.
    pub(crate) fn zeros(exchange: Exchange, empty: &IndexSpace, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let pairs = PairSpace::new(exchange, empty);
        let conjugates = conjugate_irreps(empty);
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
            conjugates,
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

    /// Adds the integrals `(ac|bd)` for one pair `b ≥ d` and the irreps of `a` and `c` to the
    /// combinations in which they occur. The element of `matrix` in row `a` and column `c` is
    /// `(ac|b̄d̄)` with the conjugates of `b` and `d`, which is `(ac|bd)` for real orbitals.
    pub(crate) fn add(&mut self, b: Orbital, d: Orbital, [a_irrep, c_irrep]: [usize; 2], matrix: &[f64]) {
        let (pairs, n_a) = (&self.pairs, self.pairs.dims[a_irrep]);
        // (ac|b̄d̄) is stored for the orbitals a, b̄, and for c̄, d, whose conjugates it is over.
        let c_irrep = self.conjugates[c_irrep];
        for (b, d) in both_orders(b, d) {
            let b = (self.conjugates[b.0], b.1);
            if a_irrep < b.0 {
                continue;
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
    }

    /// Adds `Σ_cd z_r^cd (ac|bd) ± Σ_cd z_r^cd (bc|ad)` for rows `r` to `targets`, for the pairs
    /// `ab` for which `is_included` returns `true`, in both orders. The sign is that of the
    /// exchange.
    ///
    /// `z_r` is a combination of `taus`. `rows` returns the sums for a product of the irreps of
    /// `ij`. All tensors have the same indices in the order `ij|ab`, with the conjugates of the
    /// empty orbitals in the columns, so the irreps of `i` and `j` have the same product as those
    /// of `a` and `b`. `columns` is the order of the pairs of empty orbitals.
    pub(crate) fn add_sums(
        &self,
        columns: &OrderedPairs,
        rows: impl Fn(Irrep) -> PairSums,
        is_included: impl Fn(Orbital, Orbital) -> bool,
        targets: &mut [BlockTensor],
        taus: &[BlockTensor],
        budget: &MemoryBudget,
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

            let (mut packed, _packed_reservation) = budget.filled_vec(n_rows * n_pairs, 0.0, SUM_PURPOSE)?;
            for (tau, terms) in taus.iter().zip(&sums.sources).filter(|(_, terms)| !terms.is_empty()) {
                let tau = &tau.as_slice()[positions.clone()];
                for (&([cd, dc], _), packed) in pairs.iter().zip(packed.chunks_exact_mut(n_rows)) {
                    let [direct, exchanged] = [cd, dc].map(|pair| &tau[n_ij * pair..][..n_ij]);
                    // The pairs cd and dc are one term of the sum, but c = d occurs only once.
                    let weight = if cd == dc { 0.5 } else { 1.0 };
                    for &PairTerm { row, ij, factor } in terms {
                        packed[row] += weight * factor * (direct[ij] + sign * exchanged[ij]);
                    }
                }
            }

            // The included pairs are products with some columns of the integrals.
            let (mut products, _products_reservation) = budget.filled_vec(n_rows * n_pairs, 0.0, SUM_PURPOSE)?;
            let packed = MatrixRef::from_column_major_slice(&packed, n_rows, n_pairs);
            let integrals = &self.values[first..][..n_pairs * n_pairs];
            let mut start = 0;
            for run in pairs.chunk_by(|(_, is_included), (_, next)| is_included == next) {
                let ab = start..start + run.len();
                start = ab.end;
                if !run[0].1 {
                    continue;
                }
                let n_columns = ab.len();
                let products = &mut products[n_rows * ab.start..n_rows * ab.end];
                let integrals = &integrals[n_pairs * ab.start..n_pairs * ab.end];
                MatrixMut::from_column_major_slice(products, n_rows, n_columns).add_product(
                    1.0,
                    packed,
                    MatrixRef::from_column_major_slice(integrals, n_pairs, n_columns),
                );
            }

            for (target, terms) in targets.iter_mut().zip(&sums.targets).filter(|(_, terms)| !terms.is_empty()) {
                let target = &mut target.as_mut_slice()[positions.clone()];
                let products = pairs.iter().zip(products.chunks_exact(n_rows));
                for (&([ab, ba], _), sums) in products.filter(|((_, is_included), _)| *is_included) {
                    let orders = [(ab, 1.0), (ba, sign)];
                    for (column, sign) in orders.into_iter().take(if ab == ba { 1 } else { 2 }) {
                        let target = &mut target[n_ij * column..][..n_ij];
                        for &PairTerm { row, ij, factor } in terms {
                            target[ij] += sign * factor * sums[row];
                        }
                    }
                }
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
    pub(crate) fn new(eri: BlockSource<'_>, empty: &OrbitalSet, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let space = IndexSpace::from_irreps(&empty.irreps);
        let mut ladder = Self::zeros(&space, budget)?;
        for_each_pair(eri, empty, &[empty], budget, |_, b, d, ac, matrix| {
            ladder.add(b, d, ac, matrix)
        })?;
        Ok(ladder)
    }

    /// Computes the integrals from `vectors` for all pairs of the empty orbitals, whose irreps are
    /// those of `space`. See [`new`](Self::new) for the memory.
    pub(crate) fn from_vectors(
        vectors: &TransformedVectors,
        space: &IndexSpace,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let mut ladder = Self::zeros(space, budget)?;
        let ket = (vectors, space);
        for_each_factor_pair(ket, &[ket], budget, |_, b, d, ac, matrix| ladder.add(b, d, ac, matrix))?;
        Ok(ladder)
    }

    fn zeros(space: &IndexSpace, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let zeros = |exchange| BlockPairIntegrals::zeros(exchange, space, budget);
        Ok(Self {
            integrals: [zeros(Exchange::Symmetric)?, zeros(Exchange::Antisymmetric)?],
            columns: OrderedPairs::new([space, space]),
        })
    }

    /// Adds what the integrals `(ac|bd)` for one pair `b ≥ d` give to both combinations, see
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
            integrals.add_sums(&self.columns, rows, |_, _| true, targets, taus, budget)?;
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
        symmetric.add_sums(&self.columns, rows, without_open, targets, taus, budget)?;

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
        antisymmetric.add_sums(&self.columns, rows, without_open, targets, taus, budget)?;

        let opposite_rows = |product| {
            let mut sums = PairSums::new(3);
            for (i, j) in ordered.pairs(product).filter(|&(_, j)| is_closed(j)) {
                let ij = ordered.position(i, j);
                sums.push(&[(OPPOSITE, ij, 1.0)], &[(OPPOSITE, ij, 0.5)]);
            }
            sums
        };
        symmetric.add_sums(&self.columns, opposite_rows, has_open, targets, taus, budget)?;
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
        antisymmetric.add_sums(&self.columns, rows, has_open, targets, taus, budget)
    }
}

/// Returns for each irrep of `space` the position of its inverse, that of the conjugate orbitals.
///
/// # Panics
///
/// Panics if the space has the orbitals of an irrep, but not their conjugates.
fn conjugate_irreps(space: &IndexSpace) -> Vec<usize> {
    let conjugate = |&(irrep, _): &(Irrep, usize)| {
        let position = space.blocks().iter().position(|&(other, _)| other == irrep.inverse());
        position.expect("the conjugates of all orbitals are in the space")
    };
    space.blocks().iter().map(conjugate).collect()
}

/// Computes `(ac|bd)` for all pairs `b ≥ d` of the orbitals `ket`, with `a` and `c` from each set
/// of `bras`. All sets have to be [arranged](BlockSource::arranged).
///
/// `add` is called with the index of the set, `b`, `d`, the irreps of `a` and `c`, and the matrix
/// of the integrals, whose element in row `a` and column `c` is `(ac|b̄d̄)` with the conjugates of
/// `b` and `d`, which is `(ac|bd)` for real orbitals. It is not called where there are no orbitals.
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
    mut add: impl FnMut(usize, Orbital, Orbital, [usize; 2], &[f64]),
) -> Result<(), MemoryError> {
    match eri {
        BlockSource::Blocks(eri) => for_each_block_pair(eri, ket, bras, budget, add),
        BlockSource::FactorBlocks(factors) => {
            let with_vectors = |set: &OrbitalSet| {
                let vectors = TransformedVectors::new(factors, [set, set], budget)?;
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
            for_each_factor_pair((&ket_vectors, &ket_space), &bras, budget, add)
        }
        // All orbitals have the same irrep.
        BlockSource::Plain(eri) => {
            let bras: Vec<_> = bras.iter().map(|bra| &bra.coefficients).collect();
            for_each_plain_pair(eri, &ket.coefficients, &bras, budget, |bra, b, d, matrix| {
                add(bra, (0, b), (0, d), [0, 0], matrix);
            })
        }
    }
}

/// Does the same as [`for_each_pair`] for exact integrals in symmetry blocks.
fn for_each_block_pair(
    eri: &EriBlocks<'_>,
    ket: &OrbitalSet,
    bras: &[&OrbitalSet],
    budget: &MemoryBudget,
    mut add: impl FnMut(usize, Orbital, Orbital, [usize; 2], &[f64]),
) -> Result<(), MemoryError> {
    let n = ket.len();
    let ket_space = IndexSpace::from_irreps(&ket.irreps);
    let bra_spaces: Vec<IndexSpace> = bras.iter().map(|bra| IndexSpace::from_irreps(&bra.irreps)).collect();
    let orbitals: Vec<Orbital> = ket_space
        .blocks()
        .iter()
        .enumerate()
        .flat_map(|(irrep, &(_, dim))| (0..dim).map(move |number| (irrep, number)))
        .collect();
    let part = |range: Range<usize>| ket.select(&range.collect::<Vec<_>>());
    let mut start = 0;
    while start < n {
        // (ac|b̄d̄) = (ac|d̄b̄) for these d and b ≥ d.
        let b_set = part(start..n);
        let available = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
        let fits = |len: &usize| {
            let d_set = part(start..start + len);
            let db = [&d_set, &b_set].map(|set| IndexSpace::from_irreps(&set.irreps).inverse());
            let half = BlockHalfTransformed::size(eri, [&d_set, &b_set]);
            let integrals = bra_spaces
                .iter()
                .map(|bra| BlockTensor::size(&[bra.clone(), bra.clone()], &db));
            half + integrals.max().unwrap_or(0) <= available
        };
        let max_len = n.div_ceil(MIN_PARTS).min(n - start);
        // If not even a single orbital fits, the transformation returns the error.
        let len = (1..=max_len).rev().find(fits).unwrap_or(1);
        let d_set = part(start..start + len);
        let half = BlockHalfTransformed::new(eri, [&d_set, &b_set], budget)?;

        // The orbitals d and b of each irrep, which are some of `orbitals`.
        let by_irrep = |range: Range<usize>| -> Vec<&[Orbital]> {
            orbitals[range].chunk_by(|(irrep, _), (next, _)| irrep == next).collect()
        };
        let (d_orbitals, b_orbitals) = (by_irrep(start..start + len), by_irrep(start..n));
        for (index, bra) in bras.iter().enumerate() {
            let integrals = half.transform([bra, bra], budget)?;
            for block in integrals.sub_blocks() {
                let [a_irrep, c_irrep, d_irrep, b_irrep] = four(&block.irreps);
                // The first two indices are the rows, so the elements for each pair bd are
                // contiguous.
                let n_elements = block.dims[0] * block.dims[1];
                for (b_index, &b) in b_orbitals[b_irrep].iter().enumerate() {
                    for (d_index, &d) in d_orbitals[d_irrep].iter().enumerate().filter(|&(_, &d)| d <= b) {
                        let position = d_index * block.strides[2] + b_index * block.strides[3];
                        add(index, b, d, [a_irrep, c_irrep], &block.values[position..][..n_elements]);
                    }
                }
            }
        }
        start += len;
    }
    Ok(())
}

/// Does the same as [`for_each_pair`] with vectors in symmetry blocks. `ket` and each of the `bras`
/// are the vectors for all pairs of the orbitals of a set, with the space of these orbitals.
///
/// The integrals are computed for one orbital `b` and all `d` of an irrep at a time, or for fewer
/// `d` if they don't fit in `budget`. If the sets have the conjugates of all orbitals, those for a
/// pair `bd` with an angular momentum `M` about the axis are also those for the pair of the
/// conjugates, with `−M`, and are computed once.
pub(crate) fn for_each_factor_pair(
    (ket, ket_space): (&TransformedVectors, &IndexSpace),
    bras: &[(&TransformedVectors, &IndexSpace)],
    budget: &MemoryBudget,
    mut add: impl FnMut(usize, Orbital, Orbital, [usize; 2], &[f64]),
) -> Result<(), MemoryError> {
    let irreps = ket_space.blocks();
    let max_len = irreps.iter().map(|&(_, n_d)| n_d).max().unwrap_or(0);
    let db_pairs = OrderedPairs::new([ket_space, ket_space]);
    for (index, &(bra, bra_space)) in bras.iter().enumerate() {
        let ac_pairs = OrderedPairs::new([bra_space, bra_space]);
        let conjugates =
            (ket.is_self_conjugate() && bra.is_self_conjugate()).then(|| [ket_space, bra_space].map(conjugate_irreps));
        let max_pairs = ac_pairs.products.values().map(|pairs| pairs.len).max().unwrap_or(0);
        if max_pairs * max_len == 0 {
            continue;
        }
        let available = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
        // If not even a single orbital fits, the reservation returns the error.
        let max_len = (available / max_pairs).clamp(1, max_len);
        let (mut values, _reservation) = budget.filled_vec(max_pairs * max_len, 0.0, PURPOSE)?;

        for (b_irrep, &(irrep_b, n_b)) in irreps.iter().enumerate() {
            for (d_irrep, &(irrep_d, n_d)) in irreps[..=b_irrep].iter().enumerate() {
                // The product for the pairs db is also that for ac, because the integrals are
                // over the conjugates of b and d.
                let product = irrep_d * irrep_b;
                let conjugates = conjugates.as_ref().filter(|_| product != product.inverse());
                if conjugates.is_some() && product > product.inverse() {
                    continue;
                }
                let Some(ProductPairs { len: n_ac, parts }) = ac_pairs.products.get(&product) else {
                    continue;
                };
                for b in 0..n_b {
                    let n_d_of_b = if d_irrep == b_irrep { b + 1 } else { n_d };
                    for start in (0..n_d_of_b).step_by(max_len) {
                        let d_part = start..(start + max_len).min(n_d_of_b);
                        let values = &mut values[..n_ac * d_part.len()];
                        let first = db_pairs.position((d_irrep, 0), (b_irrep, b));
                        let columns = first + d_part.start..first + d_part.end;
                        bra.write_columns(ket, product, columns, values);
                        for (d, values) in d_part.zip(values.chunks_exact(*n_ac)) {
                            for &([a, c], start) in parts {
                                let n_elements = ac_pairs.dims[0][a] * ac_pairs.dims[1][c];
                                let matrix = &values[start..][..n_elements];
                                add(index, (b_irrep, b), (d_irrep, d), [a, c], matrix);
                                if let Some([ket, bra]) = conjugates {
                                    // (ac|b̄d̄) = (āc̄|bd). The order of b and d is that of their
                                    // conjugates too: irreps are sorted by |m| first, and b and d
                                    // don't have opposite m here.
                                    add(index, (ket[b_irrep], b), (ket[d_irrep], d), [bra[a], bra[c]], matrix);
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
        let spaces = OrbitalSpaces::new(occupied, empty, &budget);
        let tau = irregular_doubles(&spaces, orbitals);
        // Added to something that is not zero.
        let start = |indices: &[usize]| indices.iter().fold(0.3, |x, &index| (x + index as f64).sin());
        let [mut computed, mut expected] = [(); 2].map(|()| spaces.tensor_from_fn("ij|ab", start));
        let ladder = BlockLadder::new(eri, empty, &budget).unwrap();
        ladder.add_to(&mut computed, &tau, &spaces.occupied, &budget).unwrap();
        let integrals = eri.transform([empty; 4], &budget).unwrap();
        add_block_contraction(
            expected.labelled_mut("ijab"),
            1.0,
            tau.labelled("ijcd"),
            integrals.labelled("acbd"),
            &budget,
        )
        .unwrap();
        assert_approx_eq!(abs iter => computed.as_slice(), expected.as_slice(), 1e-12, "{name}");
    }

    #[test]
    fn test_sum_vs_plain_contraction() {
        let basis = basis();
        let eri = EriTensor::compute(&basis, 0.0, &MemoryBudget::unlimited()).unwrap();
        for (n_occupied, n_empty) in [(1, 1), (1, 3), (2, 1), (2, 4), (3, 2), (3, 5), (2, 0), (0, 2)] {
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
                let expected = BlockLadder::new(blocks, empty, &unlimited).unwrap();
                let stored: usize = expected.integrals.iter().map(|integrals| integrals.values.len()).sum();
                // From too little memory to that for the largest parts. With few orbitals the
                // vectors take several times the memory of the integrals.
                let [mut n_failed, mut n_computed] = [0; 2];
                for numbers in (stored..12 * stored).step_by(stored / 10 + 1) {
                    let budget = MemoryBudget::new(8 * numbers);
                    let Ok(ladder) = BlockLadder::new(blocks, empty, &budget) else {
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
        let [exact, vectors] =
            [BlockSource::from(&eri), (&factors).into()].map(|eri| BlockLadder::new(eri, &empty, &budget).unwrap());
        for (computed, expected) in vectors.integrals.iter().zip(&exact.integrals) {
            assert_approx_eq!(abs iter => computed.values, expected.values, 1e-10);
        }
    }
}
