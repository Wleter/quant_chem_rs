//! Tensors over spin orbitals, stored in blocks of equal spins.

use qc_tensor::{
    Labelled,
    LabelledMut,
    add_contraction,
    add_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

/// The spin of an orbital.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Spin {
    Alpha,
    Beta,
}

impl Spin {
    pub(crate) const BOTH: [Self; 2] = [Self::Alpha, Self::Beta];
}

/// The set of orbitals over which an index runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Space {
    Occupied,
    Empty,
}

impl Space {
    /// Returns the set for which `label` stands: `i` to `n` are occupied orbitals, `a` to `h` empty
    /// ones.
    pub(crate) fn of(label: char) -> Self {
        match label {
            'a'..='h' => Self::Empty,
            'i'..='n' => Self::Occupied,
            _ => panic!("{label:?} is not the name of an orbital index"),
        }
    }
}

/// The numbers of orbitals of both spins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OrbitalCounts {
    /// The numbers of occupied orbitals with spin up and down.
    pub(crate) occupied: [usize; 2],
    /// The numbers of empty orbitals with spin up and down.
    pub(crate) empty: [usize; 2],
}

impl OrbitalCounts {
    fn get(&self, space: Space, spin: Spin) -> usize {
        match space {
            Space::Occupied => self.occupied[spin as usize],
            Space::Empty => self.empty[spin as usize],
        }
    }
}

/// The elements of a tensor for one combination of spins of its indices.
#[derive(Debug)]
pub(crate) struct SpinBlock {
    pub(crate) spins: Vec<Spin>,
    /// The numbers of orbitals, in the order in which the indices are stored.
    pub(crate) dims: Vec<usize>,
    /// The elements, with the first stored index running fastest.
    pub(crate) values: Vec<f64>,
    /// The share of the memory budget held by `values`.
    _reservation: MemoryReservation,
}

/// A tensor over spin orbitals with zero, two or four indices.
///
/// The first half of the indices are those of the bra, the others those of the ket. An element is
/// zero unless both halves have the same numbers of indices with spin up.
///
/// With four indices, the tensor changes its sign if the first two indices are exchanged or the
/// last two, provided that both run over the same [`Space`]. Only blocks that don't follow from
/// each other by such exchanges are stored: `αααα`, `αβαβ` and `ββββ` for `t_ij^ab`, but also
/// `αββα`, `βααβ` and `βαβα` for `⟨mb‖ej⟩`.
///
/// The elements can also be stored in another order of the indices (see
/// [`in_order`](Self::in_order)), so that a contraction is a matrix product without reordered
/// copies. All blocks are stored then, because two that follow from each other are different
/// matrices in such an order.
#[derive(Debug)]
pub(crate) struct SpinTensor {
    spaces: Vec<Space>,
    /// The positions of the indices in the order in which they are stored, the fastest first.
    storage: Vec<usize>,
    /// Whether only one of the blocks is stored that follow from each other by exchanging indices.
    is_reduced: bool,
    counts: OrbitalCounts,
    pub(crate) blocks: Vec<SpinBlock>,
}

/// How a block for certain spins is obtained from a stored one.
#[derive(Clone, Debug, PartialEq)]
struct BlockView {
    /// The index of the stored block.
    block: usize,
    /// The names of the indices of the stored block, in its order.
    labels: Vec<char>,
}

impl SpinTensor {
    /// Returns a tensor of zeros whose indices run over the orbitals for which `labels` stand (see
    /// [`Space::of`]).
    pub(crate) fn zeros(labels: &str, counts: OrbitalCounts, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        Self::with_storage(labels, labels, true, counts, budget)
    }

    /// Returns a tensor of zeros with the indices `labels`, whose elements are stored in the order
    /// `stored` of these indices, the first one running fastest, and for all spins.
    ///
    /// For example, `"imae"` stored as `"iame"` is a matrix with the pairs `ia` as rows and `me` as
    /// columns.
    pub(crate) fn in_order(
        labels: &str,
        stored: &str,
        counts: OrbitalCounts,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        Self::with_storage(labels, stored, false, counts, budget)
    }

    fn with_storage(
        labels: &str,
        stored: &str,
        is_reduced: bool,
        counts: OrbitalCounts,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let spaces: Vec<Space> = labels.chars().map(Space::of).collect();
        assert!(matches!(spaces.len(), 0 | 2 | 4), "unsupported tensor {labels:?}");
        let storage: Vec<usize> = stored.chars().filter_map(|label| labels.find(label)).collect();
        assert!(
            stored.len() == labels.len() && (0..labels.len()).all(|k| storage.contains(&k)),
            "{stored:?} is not an order of {labels:?}"
        );
        let mut tensor = Self {
            spaces,
            storage,
            is_reduced,
            counts,
            blocks: Vec::new(),
        };
        let rank = tensor.spaces.len();
        let names: Vec<char> = labels.chars().collect();
        for combination in 0..1_usize << rank {
            // The last index changes fastest, so that `αβαβ` comes before its equivalents.
            let spins: Vec<Spin> = (0..rank).map(|k| Spin::BOTH[combination >> (rank - 1 - k) & 1]).collect();
            let n_beta = |spins: &[Spin]| spins.iter().filter(|&&spin| spin == Spin::Beta).count();
            let (bra, ket) = spins.split_at(rank / 2);
            if n_beta(bra) != n_beta(ket) || tensor.find(&names, &spins).is_some() {
                continue;
            }
            let dims: Vec<usize> = tensor
                .storage
                .iter()
                .map(|&k| counts.get(tensor.spaces[k], spins[k]))
                .collect();
            let len = if dims.contains(&0) {
                0
            } else {
                dims.iter().fold(1_usize, |len, &dim| len.saturating_mul(dim))
            };
            let (values, reservation) = budget.filled_vec(len, 0.0, "coupled-cluster tensors")?;
            tensor.blocks.push(SpinBlock {
                spins,
                dims,
                values,
                _reservation: reservation,
            });
        }
        Ok(tensor)
    }

    /// Returns where the elements with the indices `labels` of the given `spins` are stored, and
    /// their sign there. `None` if they are zero because of the spins.
    fn find(&self, labels: &[char], spins: &[Spin]) -> Option<(f64, BlockView)> {
        orders(self.spaces.len(), |pair| self.is_antisymmetric(pair))
            .into_iter()
            .find_map(|(sign, order)| {
                let is_stored = |block: &SpinBlock| block.spins.iter().zip(&order).all(|(&stored, &k)| stored == spins[k]);
                let block = self.blocks.iter().position(is_stored)?;
                let labels = self.storage.iter().map(|&k| labels[order[k]]).collect();
                Some((sign, BlockView { block, labels }))
            })
    }

    /// Returns whether exchanging the two indices of `pair`, 0 for the first two and 1 for the last
    /// two, changes the sign, and only one of both orders is stored if their spins differ.
    fn is_antisymmetric(&self, pair: usize) -> bool {
        self.is_reduced && self.spaces.len() == 4 && self.spaces[2 * pair] == self.spaces[2 * pair + 1]
    }

    /// Returns the elements of the stored block with the index `block` for adding to them, where
    /// `labels` are the names of the indices of the tensor.
    pub(crate) fn block_mut(&mut self, block: usize, labels: &[char]) -> LabelledMut<'_> {
        let labels: String = self.storage.iter().map(|&k| labels[k]).collect();
        let SpinBlock { values, dims, .. } = &mut self.blocks[block];
        LabelledMut::new(values, dims, &labels)
    }

    /// Returns the elements to which `view` refers.
    fn labelled(&self, view: &BlockView) -> Labelled<'_> {
        let block = &self.blocks[view.block];
        Labelled::new(&block.values, &block.dims, &String::from_iter(&view.labels))
    }

    /// Returns a copy, whose memory is reserved from `budget` for `purpose`.
    pub(crate) fn try_clone(&self, budget: &MemoryBudget, purpose: &str) -> Result<Self, MemoryError> {
        let copy = |block: &SpinBlock| {
            let (mut values, reservation) = budget.filled_vec(block.values.len(), 0.0, purpose)?;
            values.copy_from_slice(&block.values);
            Ok(SpinBlock {
                spins: block.spins.clone(),
                dims: block.dims.clone(),
                values,
                _reservation: reservation,
            })
        };
        Ok(Self {
            spaces: self.spaces.clone(),
            storage: self.storage.clone(),
            is_reduced: self.is_reduced,
            counts: self.counts,
            blocks: self.blocks.iter().map(copy).collect::<Result<_, MemoryError>>()?,
        })
    }

    /// Returns for each stored block how many combinations of spins it stands for, 4 for the block
    /// `αβαβ` of `t_ij^ab`.
    pub(crate) fn multiplicities(&self) -> Vec<usize> {
        let rank = self.spaces.len();
        let names: Vec<char> = (b'0'..).take(rank).map(char::from).collect();
        let mut multiplicities = vec![0; self.blocks.len()];
        for combination in 0..1_usize << rank {
            let spins: Vec<Spin> = (0..rank).map(|k| Spin::BOTH[combination >> k & 1]).collect();
            if let Some((_, view)) = self.find(&names, &spins) {
                multiplicities[view.block] += 1;
            }
        }
        multiplicities
    }

    /// Adds `factor · other`, which must have the same kind of indices.
    pub(crate) fn add_scaled(&mut self, factor: f64, other: &Self) {
        assert_eq!(
            (&self.spaces, &self.storage, self.is_reduced, self.counts),
            (&other.spaces, &other.storage, other.is_reduced, other.counts),
            "different tensors"
        );
        for (block, other) in self.blocks.iter_mut().zip(&other.blocks) {
            for (x, y) in block.values.iter_mut().zip(&other.values) {
                *x += factor * y;
            }
        }
    }

    /// Divides each element by the energies of its bra orbitals minus those of its ket orbitals,
    /// `ε_i + ε_j − ε_a − ε_b` for `t_ij^ab`.
    ///
    /// `energies` returns those of the orbitals of a set with the given spin. The elements must be
    /// stored in the order of the indices. Differences above `largest` are replaced by it.
    pub(crate) fn divide_by_energies<'a>(&mut self, energies: impl Fn(Space, Spin) -> &'a [f64], largest: f64) {
        assert!(self.storage.is_sorted(), "the tensor is stored in another order");
        for block in &mut self.blocks {
            if block.values.is_empty() {
                continue;
            }
            let of_index: Vec<&[f64]> = self
                .spaces
                .iter()
                .zip(&block.spins)
                .map(|(&space, &spin)| energies(space, spin))
                .collect();
            let Some((&first, others)) = of_index.split_first() else {
                continue;
            };
            let n_bra = of_index.len() / 2;
            for (combination, run) in block.values.chunks_exact_mut(first.len()).enumerate() {
                let (mut sum, mut rest) = (0.0, combination);
                for (k, energies) in others.iter().enumerate() {
                    let energy = energies[rest % energies.len()];
                    sum += if k + 1 < n_bra { energy } else { -energy };
                    rest /= energies.len();
                }
                for (value, energy) in run.iter_mut().zip(first) {
                    *value /= (energy + sum).min(largest);
                }
            }
        }
    }
}

/// Returns the orders of `rank` indices in which each pair for which `exchanged` returns `true` is
/// in both orders, with the sign of the permutation.
fn orders(rank: usize, exchanged: impl Fn(usize) -> bool) -> Vec<(f64, Vec<usize>)> {
    let mut orders = vec![(1.0, (0..rank).collect::<Vec<_>>())];
    for pair in (0..rank / 2).filter(|&pair| exchanged(pair)) {
        for k in 0..orders.len() {
            let (sign, mut order) = orders[k].clone();
            order.swap(2 * pair, 2 * pair + 1);
            orders.push((-sign, order));
        }
    }
    orders
}

/// A [`SpinTensor`] while terms are added to it.
///
/// The terms are written as in the formulas over spin orbitals, and the sums over the spins of the
/// indices are done here. Each method takes the letters of the pairs of indices over which the term
/// is antisymmetrised: `"ij"` stands for `P(ij)`, `"ijab"` for `P(ij) P(ab)` and `""` for a term
/// without a permutation. Together with the permutations given, each term has to be antisymmetric
/// in every pair of indices in which the tensor is.
///
/// In blocks where both indices of such a pair have the same spin, the permutations of all terms
/// are done together at the end, by [`finish`](Self::finish), so that each product is computed once.
#[derive(Debug)]
pub(crate) struct SpinSum<'a> {
    labels: Vec<char>,
    tensor: SpinTensor,
    budget: &'a MemoryBudget,
}

/// The part of a product that comes from one combination of stored blocks.
struct BlockProduct {
    factor: f64,
    /// The names of the indices of the target, in its order.
    labels: Vec<char>,
    a: BlockView,
    b: BlockView,
}

impl<'a> SpinSum<'a> {
    /// Returns an empty sum with the indices `labels`, whose memory is reserved from `budget`.
    ///
    /// The letters say over which orbitals the indices run (see [`Space::of`]) and name them in the
    /// terms that are added.
    pub(crate) fn new(labels: &str, counts: OrbitalCounts, budget: &'a MemoryBudget) -> Result<Self, MemoryError> {
        Ok(Self {
            labels: labels.chars().collect(),
            tensor: SpinTensor::zeros(labels, counts, budget)?,
            budget,
        })
    }

    /// Returns an empty sum with the indices `labels`, whose elements are stored in the order
    /// `stored` and for all spins (see [`SpinTensor::in_order`]).
    ///
    /// Its terms can't be permuted, and need not be antisymmetric.
    pub(crate) fn in_order(
        labels: &str,
        stored: &str,
        counts: OrbitalCounts,
        budget: &'a MemoryBudget,
    ) -> Result<Self, MemoryError> {
        Ok(Self {
            labels: labels.chars().collect(),
            tensor: SpinTensor::in_order(labels, stored, counts, budget)?,
            budget,
        })
    }

    /// Adds `factor` times `source`, whose indices have the names `labels`, antisymmetrised over
    /// `permuted`.
    pub(crate) fn add(&mut self, permuted: &str, factor: f64, source: &SpinTensor, labels: &str) {
        let source_labels: Vec<char> = labels.chars().collect();
        for block in 0..self.tensor.blocks.len() {
            for (weight, labels) in self.permutations(block, permuted) {
                let target = &self.tensor.blocks[block];
                let spins: Vec<Spin> = source_labels
                    .iter()
                    .map(|label| target.spins[position(&labels, *label).expect("both tensors have the same indices")])
                    .collect();
                if let Some((sign, view)) = source.find(&source_labels, &spins) {
                    let target = self.tensor.block_mut(block, &labels);
                    add_permuted(target, factor * weight * sign, source.labelled(&view));
                }
            }
        }
    }

    /// Adds `factor · Σ_m source` to a sum with two indices, where `labels` are the names of the
    /// four indices of `source` and the index `m` that is summed over, for both spins, occurs twice
    /// among them.
    pub(crate) fn add_trace(&mut self, factor: f64, source: &SpinTensor, labels: &str) {
        let source_labels: Vec<char> = labels.chars().collect();
        let [row, column] = self.labels[..] else {
            panic!("the sum must have two indices, not {:?}", self.labels);
        };
        for target in &mut self.tensor.blocks {
            let [n_rows, n_columns] = target.dims[..] else {
                unreachable!("a tensor with two indices has two dimensions");
            };
            for spin in Spin::BOTH {
                let spins: Vec<Spin> = source_labels
                    .iter()
                    .map(|label| match *label {
                        label if label == row => target.spins[0],
                        label if label == column => target.spins[1],
                        _ => spin,
                    })
                    .collect();
                let Some((sign, view)) = source.find(&source_labels, &spins) else {
                    continue;
                };
                let block = &source.blocks[view.block];
                // The distances between elements that are neighbours in each of the three indices.
                let (mut stride, mut n_summed) = (1, 0);
                let (mut row_stride, mut column_stride, mut summed_stride) = (0, 0, 0);
                for (&label, &dim) in view.labels.iter().zip(&block.dims) {
                    if label == row {
                        row_stride = stride;
                    } else if label == column {
                        column_stride = stride;
                    } else {
                        summed_stride += stride;
                        n_summed = dim;
                    }
                    stride *= dim;
                }
                for m in 0..n_summed {
                    for c in 0..n_columns {
                        let start = summed_stride * m + column_stride * c;
                        for r in 0..n_rows {
                            target.values[r + n_rows * c] += factor * sign * block.values[start + row_stride * r];
                        }
                    }
                }
            }
        }
    }

    /// Adds `factor · Σ a · b`, summed over the indices that both tensors have, for both spins of
    /// each, and antisymmetrised over `permuted`. The tensors are given with the names of their
    /// indices.
    ///
    /// Combinations of spins that give the same product, such as `e` and `f` with the spins `αβ`
    /// and `βα` in `Σ_ef τ_ij^ef ⟨ab‖ef⟩`, are computed once.
    pub(crate) fn add_product(
        &mut self,
        permuted: &str,
        factor: f64,
        (a, a_labels): (&SpinTensor, &str),
        (b, b_labels): (&SpinTensor, &str),
    ) -> Result<(), MemoryError> {
        let a_labels: Vec<char> = a_labels.chars().collect();
        let b_labels: Vec<char> = b_labels.chars().collect();
        let summed: Vec<char> = a_labels
            .iter()
            .filter(|label| !self.labels.contains(label))
            .copied()
            .collect();
        for block in 0..self.tensor.blocks.len() {
            let mut products: Vec<BlockProduct> = Vec::new();
            for (weight, labels) in self.permutations(block, permuted) {
                for combination in 0..1_usize << summed.len() {
                    let spin = |label: &char| match position(&labels, *label) {
                        Some(k) => self.tensor.blocks[block].spins[k],
                        None => {
                            let k = position(&summed, *label).expect("summed indices are in both factors");
                            Spin::BOTH[combination >> k & 1]
                        }
                    };
                    let a_spins: Vec<Spin> = a_labels.iter().map(spin).collect();
                    let b_spins: Vec<Spin> = b_labels.iter().map(spin).collect();
                    let (Some((a_sign, mut a_view)), Some((b_sign, mut b_view))) =
                        (a.find(&a_labels, &a_spins), b.find(&b_labels, &b_spins))
                    else {
                        continue;
                    };
                    // The names of summed indices don't matter. Numbered by their order in the
                    // block of `a`, they show which products are equal.
                    let in_a: Vec<char> = a_view.labels.iter().filter(|label| summed.contains(label)).copied().collect();
                    for label in a_view.labels.iter_mut().chain(&mut b_view.labels) {
                        if let Some(k) = position(&in_a, *label) {
                            *label = char::from(b'0' + k as u8);
                        }
                    }
                    let factor = factor * weight * a_sign * b_sign;
                    match products
                        .iter_mut()
                        .find(|product| product.labels == labels && product.a == a_view && product.b == b_view)
                    {
                        Some(product) => product.factor += factor,
                        None => products.push(BlockProduct {
                            factor,
                            labels: labels.clone(),
                            a: a_view,
                            b: b_view,
                        }),
                    }
                }
            }
            for product in products {
                add_contraction(
                    self.tensor.block_mut(block, &product.labels),
                    product.factor,
                    a.labelled(&product.a),
                    b.labelled(&product.b),
                    self.budget,
                )?;
            }
        }
        Ok(())
    }

    /// Returns the stored blocks, to add terms that are computed elsewhere.
    ///
    /// [`finish`](Self::finish) replaces `X_pq` by `X_pq − X_qp` for antisymmetric pairs of indices
    /// with the same spin. A term that is antisymmetric by itself is therefore added for one order
    /// of `p` and `q` only.
    pub(crate) fn blocks_mut(&mut self) -> &mut [SpinBlock] {
        &mut self.tensor.blocks
    }

    /// Returns the orders of the names of the indices in which a term has to be added to the stored
    /// block with the index `block`, each with its factor.
    ///
    /// If the indices of a permuted pair have different spins, both orders are added. If they have
    /// the same spin, the term is added once and permuted by [`finish`](Self::finish). A term that is
    /// antisymmetric in such a pair by itself is doubled by that, so it gets the factor 1/2.
    fn permutations(&self, block: usize, permuted: &str) -> Vec<(f64, Vec<char>)> {
        let spins = &self.tensor.blocks[block].spins;
        let is_permuted = |pair: usize| {
            self.labels[2 * pair..2 * pair + 2]
                .iter()
                .all(|&label| permuted.contains(label))
        };
        let n_permuted = (0..self.labels.len() / 2).filter(|&pair| is_permuted(pair)).count();
        assert_eq!(
            2 * n_permuted,
            permuted.len(),
            "{permuted:?} are not pairs of {:?}",
            self.labels
        );
        let mut weight = 1.0;
        for pair in 0..self.labels.len() / 2 {
            let is_antisymmetric = self.tensor.is_antisymmetric(pair);
            assert!(
                is_antisymmetric || !is_permuted(pair),
                "cannot permute different kinds of orbitals"
            );
            if is_antisymmetric && !is_permuted(pair) && spins[2 * pair] == spins[2 * pair + 1] {
                weight *= 0.5;
            }
        }
        orders(self.labels.len(), |pair| {
            is_permuted(pair) && spins[2 * pair] != spins[2 * pair + 1]
        })
        .into_iter()
        .map(|(sign, order)| (sign * weight, order.iter().map(|&k| self.labels[k]).collect()))
        .collect()
    }

    /// Returns the sum of all terms.
    pub(crate) fn finish(mut self) -> SpinTensor {
        let antisymmetric = [0, 1].map(|pair| self.tensor.is_antisymmetric(pair));
        for block in &mut self.tensor.blocks {
            if block.values.is_empty() {
                continue;
            }
            if antisymmetric[0] && block.spins[0] == block.spins[1] {
                let n = block.dims[0];
                for matrix in block.values.chunks_exact_mut(n * n) {
                    antisymmetrize(matrix, 1, n);
                }
            }
            if antisymmetric[1] && block.spins[2] == block.spins[3] {
                antisymmetrize(&mut block.values, block.dims[0] * block.dims[1], block.dims[2]);
            }
        }
        self.tensor
    }
}

/// Replaces `X_rs` by `X_rs − X_sr`, where each `X_rs` is a run of `len` elements and `r` and `s`
/// have `n` values.
fn antisymmetrize(values: &mut [f64], len: usize, n: usize) {
    for s in 0..n {
        for r in 0..s {
            let (before, after) = values.split_at_mut(len * (r + n * s));
            let upper = &mut after[..len];
            let lower = &mut before[len * (s + n * r)..][..len];
            for (x, y) in upper.iter_mut().zip(lower) {
                *x -= *y;
                *y = -*x;
            }
        }
        values[len * (s + n * s)..][..len].fill(0.0);
    }
}

/// Returns `factor · Σ a · b`, summed over all indices for both spins of each.
pub(crate) fn full_contraction(
    factor: f64,
    a: (&SpinTensor, &str),
    b: (&SpinTensor, &str),
    budget: &MemoryBudget,
) -> Result<f64, MemoryError> {
    let mut sum = SpinSum::new("", a.0.counts, budget)?;
    sum.add_product("", factor, a, b)?;
    Ok(sum.finish().blocks[0].values[0])
}

/// Returns the position of `label` in `labels`.
fn position(labels: &[char], label: char) -> Option<usize> {
    labels.iter().position(|&other| other == label)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::LazyLock;

    use super::*;

    impl SpinTensor {
        /// Returns the element with the given spatial orbitals and spins, zero if the spins don't
        /// allow it.
        pub(crate) fn element(&self, index: &[(usize, Spin)]) -> f64 {
            let spins: Vec<Spin> = index.iter().map(|&(_, spin)| spin).collect();
            // The names are the positions in `index`.
            let names: Vec<char> = (b'0'..).take(index.len()).map(char::from).collect();
            let Some((sign, view)) = self.find(&names, &spins) else {
                return 0.0;
            };
            let block = &self.blocks[view.block];
            let (mut start, mut stride) = (0, 1);
            for (name, dim) in view.labels.iter().zip(&block.dims) {
                start += stride * index[position(&names, *name).unwrap()].0;
                stride *= dim;
            }
            sign * block.values[start]
        }
    }

    /// Returns a tensor with irregular elements between −0.1 and 0.1, different for each `seed`,
    /// and the symmetry of the tensor type.
    pub(crate) fn irregular(labels: &str, counts: OrbitalCounts, seed: f64) -> SpinTensor {
        // Only antisymmetrises, the factors 1/2 don't matter.
        irregular_sum(labels, counts, seed).finish()
    }

    fn irregular_sum(labels: &str, counts: OrbitalCounts, seed: f64) -> SpinSum<'static> {
        static BUDGET: LazyLock<MemoryBudget> = LazyLock::new(MemoryBudget::unlimited);
        let mut sum = SpinSum::new(labels, counts, &BUDGET).unwrap();
        for (k, block) in sum.tensor.blocks.iter_mut().enumerate() {
            for (position, value) in block.values.iter_mut().enumerate() {
                *value = 0.1 * (seed + k as f64 + 1.7 * position as f64).sin();
            }
        }
        sum
    }

    const COUNTS: OrbitalCounts = OrbitalCounts {
        occupied: [3, 2],
        empty: [2, 4],
    };

    /// All spin orbitals over which `label` runs.
    fn spin_orbitals(label: char, counts: OrbitalCounts) -> Vec<(usize, Spin)> {
        let space = Space::of(label);
        let of_spin = |spin| (0..counts.get(space, spin)).map(move |k| (k, spin));
        Spin::BOTH.into_iter().flat_map(of_spin).collect()
    }

    #[test]
    fn test_stored_blocks() {
        let budget = MemoryBudget::unlimited();
        for (labels, n_blocks) in [("", 1), ("ia", 2), ("ijab", 3), ("mnie", 4), ("mbej", 6)] {
            let tensor = SpinTensor::zeros(labels, COUNTS, &budget).unwrap();
            assert_eq!(tensor.blocks.len(), n_blocks, "{labels}");
        }
        let doubles = SpinTensor::zeros("ijab", COUNTS, &budget).unwrap();
        assert_eq!(doubles.blocks[1].spins, [Spin::Alpha, Spin::Beta, Spin::Alpha, Spin::Beta]);
        assert_eq!(doubles.blocks[1].dims, [3, 2, 2, 4]);
        assert_eq!(doubles.multiplicities(), [1, 4, 1]);
    }

    #[test]
    fn test_antisymmetry_of_elements() {
        let tensor = irregular("ijab", COUNTS, 0.3);
        let (occupied, empty) = (spin_orbitals('i', COUNTS), spin_orbitals('a', COUNTS));
        for &i in &occupied {
            for &j in &occupied {
                for &a in &empty {
                    for &b in &empty {
                        let element = tensor.element(&[i, j, a, b]);
                        assert_eq!(element, -tensor.element(&[j, i, a, b]));
                        assert_eq!(element, -tensor.element(&[i, j, b, a]));
                    }
                }
            }
        }
    }

    #[test]
    fn test_different_permutations_vs_direct_sum() {
        // One term without a permutation, one with P(ab) and one with P(ij) P(ab).
        let budget = MemoryBudget::unlimited();
        let doubles = irregular("ijab", COUNTS, 0.3);
        let singles = irregular("ia", COUNTS, 1.1);
        let matrix = irregular("ab", COUNTS, 2.9);
        let mut sum = SpinSum::new("ijab", COUNTS, &budget).unwrap();
        sum.add("", 1.5, &doubles, "ijab");
        sum.add_product("ab", 0.7, (&doubles, "ijae"), (&matrix, "be")).unwrap();
        sum.add_product("ijab", -0.4, (&singles, "ia"), (&singles, "jb")).unwrap();
        let sum = sum.finish();

        let (occupied, empty) = (spin_orbitals('i', COUNTS), spin_orbitals('a', COUNTS));
        for &i in &occupied {
            for &j in &occupied {
                for &a in &empty {
                    for &b in &empty {
                        let product = |a, b| -> f64 {
                            let terms = empty
                                .iter()
                                .map(|&e| doubles.element(&[i, j, a, e]) * matrix.element(&[b, e]));
                            terms.sum()
                        };
                        let single = |i, a| singles.element(&[i, a]);
                        let expected = 1.5 * doubles.element(&[i, j, a, b]) + 0.7 * (product(a, b) - product(b, a))
                            - 0.8 * (single(i, a) * single(j, b) - single(i, b) * single(j, a));
                        let computed = sum.element(&[i, j, a, b]);
                        assert!(
                            (computed - expected).abs() < 1e-15,
                            "{i:?} {j:?} {a:?} {b:?}: {computed} {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_storage_order() {
        let budget = MemoryBudget::unlimited();
        let doubles = irregular("ijab", COUNTS, 0.3);
        let mut pairs = SpinSum::in_order("ijab", "iajb", COUNTS, &budget).unwrap();
        pairs.add("", 1.0, &doubles, "ijab");
        let pairs = pairs.finish();
        assert_eq!(pairs.blocks.len(), 6);
        assert_eq!(pairs.blocks[1].spins, [Spin::Alpha, Spin::Beta, Spin::Alpha, Spin::Beta]);
        assert_eq!(pairs.blocks[1].dims, [3, 2, 2, 4]);
        assert_eq!(pairs.blocks[2].spins, [Spin::Alpha, Spin::Beta, Spin::Beta, Spin::Alpha]);
        assert_eq!(pairs.blocks[2].dims, [3, 4, 2, 2]);
        // The second element is that with the next i, the fourth that with the next a.
        let index = |i, a| [(i, Spin::Alpha), (0, Spin::Beta), (a, Spin::Beta), (0, Spin::Alpha)];
        assert_eq!(pairs.blocks[2].values[1], doubles.element(&index(1, 0)));
        assert_eq!(pairs.blocks[2].values[3], doubles.element(&index(0, 1)));

        let (occupied, empty) = (spin_orbitals('i', COUNTS), spin_orbitals('a', COUNTS));
        for &i in &occupied {
            for &j in &occupied {
                for &a in &empty {
                    for &b in &empty {
                        let index = [i, j, a, b];
                        assert_eq!(pairs.element(&index), doubles.element(&index), "{index:?}");
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "is not an order of")]
    fn test_storage_order_of_other_indices_panics() {
        let _ = SpinTensor::in_order("ijab", "iajc", COUNTS, &MemoryBudget::unlimited());
    }

    #[test]
    fn test_trace_vs_direct_sum() {
        let budget = MemoryBudget::unlimited();
        for stored in ["mbej", "mejb"] {
            let mut source = SpinSum::in_order("mbej", stored, COUNTS, &budget).unwrap();
            source.add("", 1.0, &irregular("mbej", COUNTS, 0.7), "mbej");
            let source = source.finish();
            let mut trace = irregular_sum("ae", COUNTS, 1.4);
            trace.add_trace(-2.0, &source, "maem");
            let (trace, before) = (trace.finish(), irregular("ae", COUNTS, 1.4));
            for &a in &spin_orbitals('a', COUNTS) {
                for &e in &spin_orbitals('e', COUNTS) {
                    let occupied = spin_orbitals('m', COUNTS);
                    let sum: f64 = occupied.iter().map(|&m| source.element(&[m, a, e, m])).sum();
                    let expected = if a.1 == e.1 {
                        before.element(&[a, e]) - 2.0 * sum
                    } else {
                        0.0
                    };
                    let computed = trace.element(&[a, e]);
                    assert!(
                        (computed - expected).abs() < 1e-15,
                        "{stored} {a:?} {e:?}: {computed} {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_divide_by_energies() {
        let occupied = [[-3.0, -2.0, -1.5], [-2.5, -1.0, f64::NAN]];
        let empty = [[0.5, 1.0, f64::NAN, f64::NAN], [0.25, 0.75, 2.0, 3.0]];
        let energies = |space: Space, spin: Spin| match space {
            Space::Occupied => &occupied[spin as usize][..COUNTS.occupied[spin as usize]],
            Space::Empty => &empty[spin as usize][..COUNTS.empty[spin as usize]],
        };
        let original = irregular("ijab", COUNTS, 0.3);
        let mut divided = irregular("ijab", COUNTS, 0.3);
        divided.divide_by_energies(energies, f64::INFINITY);
        let index = [(2, Spin::Alpha), (1, Spin::Beta), (1, Spin::Alpha), (3, Spin::Beta)];
        assert_eq!(divided.element(&index), original.element(&index) / (-1.5 - 1.0 - 1.0 - 3.0));
        let index = [(0, Spin::Beta), (1, Spin::Beta), (0, Spin::Beta), (2, Spin::Beta)];
        assert_eq!(divided.element(&index), original.element(&index) / (-2.5 - 1.0 - 0.25 - 2.0));
        // The first difference is below the limit, the second one above.
        let mut limited = irregular("ijab", COUNTS, 0.3);
        limited.divide_by_energies(energies, -6.0);
        let index = [(2, Spin::Alpha), (1, Spin::Beta), (1, Spin::Alpha), (3, Spin::Beta)];
        assert_eq!(limited.element(&index), divided.element(&index));
        let index = [(0, Spin::Beta), (1, Spin::Beta), (0, Spin::Beta), (2, Spin::Beta)];
        assert_eq!(limited.element(&index), original.element(&index) / -6.0);
    }

    #[test]
    #[should_panic(expected = "are not pairs of")]
    fn test_permutation_of_unknown_indices_panics() {
        let budget = MemoryBudget::unlimited();
        let doubles = irregular("ijab", COUNTS, 0.3);
        SpinSum::new("ijab", COUNTS, &budget)
            .unwrap()
            .add("mn", 1.0, &doubles, "ijab");
    }
}
