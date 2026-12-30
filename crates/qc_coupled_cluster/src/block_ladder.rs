//! The sum over pairs of empty orbitals in symmetry blocks.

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
    SubBlock,
    SubBlockMut,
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
    for_each_pair,
};

/// An orbital as the position of its irrep in [`IndexSpace::blocks`], and its number among the
/// orbitals of this irrep. The order of such pairs is that of the orbitals in the space.
type Orbital = (usize, usize);

/// The order of the pairs `pq` of orbitals of one space, each stored only once.
///
/// Pairs with the same product of irreps are numbered together. Those with `p` and `q` of different
/// irreps are the full rectangle for `p` in the later irrep, for both kinds of [`Exchange`], and
/// those of the same irrep are its [pairs](Exchange::pairs). In both, `p` runs fastest.
#[derive(Debug)]
struct PairSpace {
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
    fn new(exchange: Exchange, space: &IndexSpace) -> Self {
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

    /// Returns the number of pairs whose irreps have the given product.
    fn n_pairs(&self, product: Irrep) -> usize {
        let same = self.products.iter().find(|&&(irrep, _)| irrep == product);
        same.map_or(0, |&(_, n_pairs)| n_pairs)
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

    /// Returns the position of `pq` or `qp`, whichever is stored, and the factor of the element for
    /// `pq` relative to the stored one. `None` stands for a pair whose element is zero.
    fn signed_position(&self, p: Orbital, q: Orbital) -> Option<(usize, f64)> {
        if self.is_stored(p, q) {
            Some((self.position(p, q), 1.0))
        } else if self.is_stored(q, p) {
            Some((self.position(q, p), self.exchange.sign()))
        } else {
            None
        }
    }
}

/// The combinations `(ac|bd) + (ad|bc)` or `(ac|bd) − (ad|bc)` of integrals over real empty
/// orbitals.
#[derive(Debug)]
struct BlockPairIntegrals {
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
    fn zeros(exchange: Exchange, empty: &IndexSpace, budget: &MemoryBudget) -> Result<Self, MemoryError> {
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

    /// Adds the integrals `(ac|bd)` for one pair `b ≥ d` and the irreps of `a` and `c` to the
    /// combinations in which they occur. The element of `matrix` in row `a` and column `c` is
    /// `(ac|bd)`.
    fn add(&mut self, b: Orbital, d: Orbital, [a_irrep, c_irrep]: [usize; 2], matrix: &[f64]) {
        let (pairs, n_a) = (&self.pairs, self.pairs.dims[a_irrep]);
        for (b, d) in both_orders(b, d) {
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

    /// Adds the part of `Σ_cd τ_ij^cd (ac|bd)` for these combinations to `target`, see
    /// [`BlockLadder::add_to`].
    fn add_sums(
        &self,
        target: &mut BlockTensor,
        tau: &BlockTensor,
        occupied: &IndexSpace,
        budget: &MemoryBudget,
    ) -> Result<(), MemoryError> {
        // The sums X_ij^ab for i ≥ j are enough, because X_ji^ba = X_ij^ab. For i = j the
        // antisymmetric part is zero.
        let (pairs, exchange) = (&self.pairs, self.pairs.exchange);
        let occupied = PairSpace::new(exchange, occupied);
        // For each product of the irreps of ab, the number of pairs ij and the position of the
        // matrix with them as rows and with ab as columns.
        let mut len = 0;
        let sums = pairs.products.iter().map(|&(product, n_pairs)| {
            let (start, n_rows) = (len, occupied.n_pairs(product.inverse()));
            len += n_rows * n_pairs;
            (n_rows, start)
        });
        let sums: Vec<(usize, usize)> = sums.collect();
        if len == 0 {
            return Ok(());
        }

        // The amplitudes are in the same order as the sums, with cd for ab.
        let (mut packed, _packed_reservation) = budget.filled_vec(len, 0.0, SUM_PURPOSE)?;
        for block in tau.sub_blocks() {
            let [i, j, c_irrep, d_irrep] = four(&block.irreps);
            if i < j || c_irrep < d_irrep {
                continue;
            }
            let rows = stored_elements(&occupied, [i, j], &block);
            let exchanged = tau.sub_block(&[i, j, d_irrep, c_irrep]);
            let (n_rows, start) = sums[pairs.blocks[c_irrep][d_irrep].0];
            for d in 0..block.dims[3] {
                let (positions, first) = pairs.positions(c_irrep, (d_irrep, d));
                for (cd, c) in positions.zip(first..) {
                    let direct = &block.values[c * block.strides[2] + d * block.strides[3]..];
                    let exchanged = &exchanged.values[d * exchanged.strides[2] + c * exchanged.strides[3]..];
                    // The pairs cd and dc are one term of the sum, but c = d occurs only once.
                    let weight = if (c_irrep, c) == (d_irrep, d) { 0.5 } else { 1.0 };
                    let column = &mut packed[start + n_rows * cd..][..n_rows];
                    for &(row, ij) in &rows {
                        column[row] = weight * (direct[ij] + exchange.sign() * exchanged[ij]);
                    }
                }
            }
        }

        let (mut products, _products_reservation) = budget.filled_vec(len, 0.0, SUM_PURPOSE)?;
        for ((&(_, n_pairs), &first), &(n_rows, start)) in pairs.products.iter().zip(&self.starts).zip(&sums) {
            let range = start..start + n_rows * n_pairs;
            if range.is_empty() {
                continue;
            }
            MatrixMut::from_column_major_slice(&mut products[range.clone()], n_rows, n_pairs).add_product(
                1.0,
                MatrixRef::from_column_major_slice(&packed[range], n_rows, n_pairs),
                MatrixRef::from_column_major_slice(&self.values[first..][..n_pairs * n_pairs], n_pairs, n_pairs),
            );
        }

        target.for_each_sub_block_mut(|block: SubBlockMut<'_>| {
            let [i_irrep, j_irrep, a_irrep, b_irrep] = four(&block.irreps);
            let (n_rows, start) = sums[pairs.blocks[a_irrep.max(b_irrep)][a_irrep.min(b_irrep)].0];
            let [n_i, n_j, n_a, n_b] = four(&block.dims);
            let ij = (0..n_j).flat_map(|j| (0..n_i).map(move |i| (i, j)));
            let rows: Vec<(usize, usize, f64)> = ij
                .filter_map(|(i, j)| {
                    let (row, sign) = occupied.signed_position((i_irrep, i), (j_irrep, j))?;
                    Some((row, i * block.strides[0] + j * block.strides[1], 0.5 * sign))
                })
                .collect();
            for b in 0..n_b {
                for a in 0..n_a {
                    let Some((ab, sign)) = pairs.signed_position((a_irrep, a), (b_irrep, b)) else {
                        continue;
                    };
                    let sums = &products[start + n_rows * ab..][..n_rows];
                    let target = &mut block.values[a * block.strides[2] + b * block.strides[3]..];
                    for &(row, ij, factor) in &rows {
                        target[ij] += sign * factor * sums[row];
                    }
                }
            }
        });
        Ok(())
    }
}

/// Returns the positions of the stored pairs `ij` in `pairs`, and those of their elements in
/// `block`, whose first two indices are `i` and `j` with the given irreps.
fn stored_elements(pairs: &PairSpace, [i_irrep, j_irrep]: [usize; 2], block: &SubBlock<'_>) -> Vec<(usize, usize)> {
    (0..block.dims[1])
        .flat_map(|j| {
            let (positions, first) = pairs.positions(i_irrep, (j_irrep, j));
            positions
                .zip(first..)
                .map(move |(ij, i)| (ij, i * block.strides[0] + j * block.strides[1]))
        })
        .collect()
}

/// Returns the numbers for the four indices of a sub-block.
pub(crate) fn four(numbers: &[usize]) -> [usize; 4] {
    numbers.try_into().expect("the tensor has four indices")
}

/// The integrals `(ac|bd)` over four empty orbitals of a closed shell in symmetry blocks, for the
/// sum `Σ_cd τ_ij^cd (ac|bd)`.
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
    /// The integrals for each [`Exchange`].
    integrals: [BlockPairIntegrals; 2],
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
        let add = |b: Orbital, d: Orbital, ac: [usize; 2], matrix: &[f64]| ladder.add(b, d, ac, matrix);
        match eri {
            BlockSource::Blocks(eri) => for_each_block_pair(eri, empty, &space, budget, add)?,
            BlockSource::FactorBlocks(factors) => {
                let vectors = TransformedVectors::new(factors, [empty, empty], budget)?;
                for_each_factor_pair(&vectors, &space, budget, add)?;
            }
            // All orbitals have the same irrep.
            BlockSource::Plain(eri) => {
                let (coefficients, mut add) = (&empty.coefficients, add);
                for_each_pair(eri, coefficients, &[coefficients], budget, |_, b, d, matrix| {
                    add((0, b), (0, d), [0, 0], matrix);
                })?;
            }
        }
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
        for_each_factor_pair(vectors, space, budget, |b, d, ac, matrix| ladder.add(b, d, ac, matrix))?;
        Ok(ladder)
    }

    fn zeros(space: &IndexSpace, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let zeros = |exchange| BlockPairIntegrals::zeros(exchange, space, budget);
        Ok(Self {
            integrals: [zeros(Exchange::Symmetric)?, zeros(Exchange::Antisymmetric)?],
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
        for integrals in &self.integrals {
            integrals.add_sums(target, tau, occupied, budget)?;
        }
        Ok(())
    }
}

/// Computes `(ac|bd)` over the `empty` orbitals for all pairs `b ≥ d`.
///
/// `add` is called with `b`, `d`, the irreps of `a` and `c`, and the matrix of the integrals, whose
/// element in row `a` and column `c` is `(ac|bd)`.
///
/// The integrals are computed for a third of the orbitals `d` at a time, or for fewer if they don't
/// fit in `budget`.
fn for_each_block_pair(
    eri: &EriBlocks<'_>,
    empty: &OrbitalSet,
    space: &IndexSpace,
    budget: &MemoryBudget,
    mut add: impl FnMut(Orbital, Orbital, [usize; 2], &[f64]),
) -> Result<(), MemoryError> {
    let n = empty.len();
    let orbitals: Vec<Orbital> = space
        .blocks()
        .iter()
        .enumerate()
        .flat_map(|(irrep, &(_, dim))| (0..dim).map(move |number| (irrep, number)))
        .collect();
    let part = |range: Range<usize>| empty.select(&range.collect::<Vec<_>>());
    let mut start = 0;
    while start < n {
        // (ac|bd) = (ac|db) for these d and b ≥ d.
        let b_set = part(start..n);
        let available = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
        let fits = |len: &usize| {
            let d_set = part(start..start + len);
            let ket = [&d_set, &b_set].map(|set| IndexSpace::from_irreps(&set.irreps));
            let half = BlockHalfTransformed::size(eri, [&d_set, &b_set]);
            half + BlockTensor::size(&[space.clone(), space.clone()], &ket) <= available
        };
        let max_len = n.div_ceil(MIN_PARTS).min(n - start);
        // If not even a single orbital fits, the transformation returns the error.
        let len = (1..=max_len).rev().find(fits).unwrap_or(1);
        let d_set = part(start..start + len);
        let half = BlockHalfTransformed::new(eri, [&d_set, &b_set], budget)?;
        let integrals = half.transform([empty, empty], budget)?;
        drop(half);

        // The orbitals d and b of each irrep, which are some of `orbitals`.
        let by_irrep = |range: Range<usize>| -> Vec<&[Orbital]> {
            orbitals[range].chunk_by(|(irrep, _), (next, _)| irrep == next).collect()
        };
        let (d_orbitals, b_orbitals) = (by_irrep(start..start + len), by_irrep(start..n));
        for block in integrals.sub_blocks() {
            let [a_irrep, c_irrep, d_irrep, b_irrep] = four(&block.irreps);
            // The first two indices are the rows, so the elements for each pair bd are contiguous.
            let n_elements = block.dims[0] * block.dims[1];
            for (b_index, &b) in b_orbitals[b_irrep].iter().enumerate() {
                for (d_index, &d) in d_orbitals[d_irrep].iter().enumerate().filter(|&(_, &d)| d <= b) {
                    let position = d_index * block.strides[2] + b_index * block.strides[3];
                    add(b, d, [a_irrep, c_irrep], &block.values[position..][..n_elements]);
                }
            }
        }
        start += len;
    }
    Ok(())
}

/// Pairs of two orbitals whose irreps have the same product.
#[derive(Default)]
struct OrderedPairs {
    /// The number of pairs.
    len: usize,
    /// The irreps of both orbitals, as positions in [`IndexSpace::blocks`], with the first pair
    /// that has them.
    parts: Vec<([usize; 2], usize)>,
}

/// Computes `(ac|bd)` for all pairs `b ≥ d` from the `vectors` for all pairs of empty orbitals,
/// otherwise like [`for_each_block_pair`].
///
/// The integrals are computed for one orbital `b` and all `d` of an irrep at a time, or for fewer
/// `d` if they don't fit in `budget`.
fn for_each_factor_pair(
    vectors: &TransformedVectors,
    space: &IndexSpace,
    budget: &MemoryBudget,
    mut add: impl FnMut(Orbital, Orbital, [usize; 2], &[f64]),
) -> Result<(), MemoryError> {
    // The pairs ac for each product of their irreps, which are also the pairs db, in the order of
    // the rows and columns of a `BlockTensor`.
    let irreps = space.blocks();
    let mut products: BTreeMap<Irrep, OrderedPairs> = BTreeMap::new();
    for (c, &(irrep_c, n_c)) in irreps.iter().enumerate() {
        for (a, &(irrep_a, n_a)) in irreps.iter().enumerate() {
            let pairs = products.entry(irrep_a * irrep_c).or_default();
            pairs.parts.push(([a, c], pairs.len));
            pairs.len += n_a * n_c;
        }
    }

    let max_pairs = products.values().map(|pairs| pairs.len).max().unwrap_or(0);
    let max_len = irreps.iter().map(|&(_, n_d)| n_d).max().unwrap_or(0);
    if max_pairs == 0 {
        return Ok(());
    }
    let available = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
    // If not even a single orbital fits, the reservation returns the error.
    let max_len = (available / max_pairs).clamp(1, max_len);
    let (mut values, _reservation) = budget.filled_vec(max_pairs * max_len, 0.0, PURPOSE)?;

    for (b_irrep, &(irrep_b, n_b)) in irreps.iter().enumerate() {
        for (d_irrep, &(irrep_d, n_d)) in irreps[..=b_irrep].iter().enumerate() {
            // The product for the pairs db, which is also that for ac because the orbitals are
            // real.
            let product = irrep_d * irrep_b;
            let first_db = products[&product].parts.iter().find(|(pair, _)| *pair == [d_irrep, b_irrep]);
            let &(_, first_db) = first_db.expect("every pair of irreps is in the list of its product");
            let OrderedPairs {
                len: n_ac,
                parts: ac_parts,
            } = &products[&product];
            for b in 0..n_b {
                let n_d_of_b = if d_irrep == b_irrep { b + 1 } else { n_d };
                for start in (0..n_d_of_b).step_by(max_len) {
                    let d_part = start..(start + max_len).min(n_d_of_b);
                    let values = &mut values[..n_ac * d_part.len()];
                    let first = first_db + n_d * b;
                    let columns = first + d_part.start..first + d_part.end;
                    vectors.write_columns(vectors, product, columns, values);
                    for (d, values) in d_part.zip(values.chunks_exact(*n_ac)) {
                        for &([a, c], start) in ac_parts {
                            let n_elements = irreps[a].1 * irreps[c].1;
                            add((b_irrep, b), (d_irrep, d), [a, c], &values[start..][..n_elements]);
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
        for_each_symmetry,
        irregular_doubles,
    };

    /// Compares the sum with the contraction of all integrals `(ac|bd)`.
    fn check(name: &str, eri: BlockSource<'_>, orbitals: &CorrelatedOrbitals) {
        let budget = MemoryBudget::unlimited();
        let [occupied, empty] = [&orbitals.occupied, &orbitals.empty].map(|set| eri.arranged(set));
        let spaces = OrbitalSpaces::new(&occupied, &empty, &budget);
        let tau = irregular_doubles(&spaces, orbitals);
        // Added to something that is not zero.
        let start = |indices: &[usize]| indices.iter().fold(0.3, |x, &index| (x + index as f64).sin());
        let [mut computed, mut expected] = [(); 2].map(|()| spaces.tensor_from_fn("ij|ab", start));
        let ladder = BlockLadder::new(eri, &empty, &budget).unwrap();
        ladder.add_to(&mut computed, &tau, &spaces.occupied, &budget).unwrap();
        let integrals = eri.transform([&empty; 4], &budget).unwrap();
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
    fn test_integrals_in_parts() {
        let unlimited = MemoryBudget::unlimited();
        for_each_symmetry(|name, [blocks, _, factors], CorrelatedOrbitals { empty, .. }| {
            for blocks in [blocks, factors] {
                let expected = BlockLadder::new(blocks, empty, &unlimited).unwrap();
                let stored: usize = expected.integrals.iter().map(|integrals| integrals.values.len()).sum();
                // From too little memory to that for the largest parts.
                let [mut n_failed, mut n_computed] = [0; 2];
                for numbers in (stored..7 * stored).step_by(stored / 10 + 1) {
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
