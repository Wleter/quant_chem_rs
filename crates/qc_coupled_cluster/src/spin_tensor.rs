//! Tensors over spin orbitals, stored in blocks of equal spins and irreps.

use qc_matrix::Matrix;
use qc_orbital_integrals::{
    BlockSource,
    CorrelatedOrbitals,
    OrbitalSet,
};
use qc_parallel::Threads;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
    LabelledBlocks,
    LabelledBlocksMut,
    add_block_contraction,
    add_block_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::block_ladder::OrderedPairs;
use crate::spatial_blocks::{
    OrbitalSpaces,
    PURPOSE,
    divide_by_energies,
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

/// Returns the occupied or the empty ones of `orbitals`.
pub(crate) fn orbital_set(orbitals: &CorrelatedOrbitals, space: Space) -> &OrbitalSet {
    match space {
        Space::Occupied => &orbitals.occupied,
        Space::Empty => &orbitals.empty,
    }
}

/// Returns the `orbitals` of spin up and of spin down [arranged](BlockSource::arranged) for `eri`.
pub(crate) fn arranged(orbitals: [&CorrelatedOrbitals; 2], eri: BlockSource<'_>) -> [CorrelatedOrbitals; 2] {
    orbitals.map(|orbitals| CorrelatedOrbitals {
        occupied: eri.arranged(&orbitals.occupied),
        empty: eri.arranged(&orbitals.empty),
    })
}

/// The orbitals of both spins as spaces of tensor indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpinSpaces {
    /// The occupied orbitals with spin up and down.
    pub(crate) occupied: [IndexSpace; 2],
    /// The empty orbitals with spin up and down.
    pub(crate) empty: [IndexSpace; 2],
}

impl SpinSpaces {
    /// Returns the spaces of the `orbitals` of spin up and of spin down.
    pub(crate) fn new(orbitals: [&CorrelatedOrbitals; 2]) -> Self {
        Self {
            occupied: orbitals.map(|orbitals| IndexSpace::from_irreps(&orbitals.occupied.irreps)),
            empty: orbitals.map(|orbitals| IndexSpace::from_irreps(&orbitals.empty.irreps)),
        }
    }

    pub(crate) fn get(&self, space: Space, spin: Spin) -> &IndexSpace {
        match space {
            Space::Occupied => &self.occupied[spin as usize],
            Space::Empty => &self.empty[spin as usize],
        }
    }
}

/// The elements of a tensor for one combination of spins of its indices.
#[derive(Debug)]
pub(crate) struct SpinBlock {
    pub(crate) spins: Vec<Spin>,
    /// The elements that don't vanish by symmetry, with the indices in the order in which they are
    /// stored.
    pub(crate) tensor: BlockTensor,
}

/// A tensor over spin orbitals with two or four indices.
///
/// The first half of the indices are those of the bra, the others those of the ket. An element is
/// zero unless both halves have the same numbers of indices with spin up.
///
/// With four indices, the tensor changes its sign if the first two indices are exchanged or the
/// last two, provided that both run over the same [`Space`]. Only blocks that don't follow from
/// each other by such exchanges are stored: `αααα`, `αβαβ` and `ββββ` for `t_ij^ab`, but also
/// `αββα`, `βααβ` and `βαβα` for `⟨mb‖ej⟩`. The indices of the bra are the rows of these blocks and
/// those of the ket the columns.
///
/// The elements can also be stored in another order of the indices (see
/// [`in_order`](Self::in_order)), so that a contraction is a matrix product without reordered
/// copies. All blocks are stored then, because two that follow from each other are different
/// matrices in such an order.
///
/// Every block is a [`BlockTensor`], so only the elements allowed by the irreps of the orbitals are
/// stored.
///
/// # Complex orbitals
///
/// Orbitals with a definite angular momentum about the axis of a linear molecule are complex, but
/// all elements are real. In integrals `⟨pq‖rs⟩` the orbitals of the bra are complex conjugates and
/// those of the ket are not, and the amplitudes `t_ij^ab` are like `⟨ij‖ab⟩`. As real numbers, the
/// elements are also those with bra and ket exchanged, so here the indices of the bra stand for the
/// orbitals and those of the ket for their conjugates, whose spaces are
/// [inverse](IndexSpace::inverse).
///
/// In the equations over spin orbitals an index that is summed over always joins an orbital and its
/// conjugate, after the complex conjugate of one of the factors is taken where that is needed (see
/// [`SpinSum`]). So the orbitals `m` and `−m` can be different ones, not conjugate to each other.
#[derive(Debug)]
pub(crate) struct SpinTensor {
    spaces: Vec<Space>,
    /// The positions of the indices in the order in which they are stored, the fastest first.
    storage: Vec<usize>,
    /// Whether only one of the blocks is stored that follow from each other by exchanging indices.
    is_reduced: bool,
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
    pub(crate) fn zeros(labels: &str, spaces: &SpinSpaces, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let (bra, ket) = labels.split_at(labels.len() / 2);
        Self::with_storage(labels, &format!("{bra}|{ket}"), true, spaces, budget)
    }

    /// Returns a tensor of zeros with the indices `labels`, whose elements are stored in the order
    /// `stored` of these indices, the first one running fastest, and for all spins. A bar separates
    /// the indices of the rows from those of the columns.
    ///
    /// For example, `"imae"` stored as `"ia|me"` is a matrix with the pairs `ia` as rows and `me`
    /// as columns.
    pub(crate) fn in_order(
        labels: &str,
        stored: &str,
        spaces: &SpinSpaces,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        Self::with_storage(labels, stored, false, spaces, budget)
    }

    /// Returns the elements `⟨p|A|q⟩` of a one-electron operator, where the two `labels` stand for
    /// `p` and `q`.
    ///
    /// `operators` are its matrices over the basis functions for spin up and spin down. `p` is one
    /// of the `bra` orbitals and `q` one of the `ket` orbitals, given for both spins and
    /// [arranged](BlockSource::arranged) for `eri`. These can be different orbitals, but there must
    /// be the same number of each irrep.
    pub(crate) fn of_operator(
        labels: &str,
        operators: [&Matrix; 2],
        [bra, ket]: [[&CorrelatedOrbitals; 2]; 2],
        eri: BlockSource<'_>,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let spaces = SpinSpaces::new(bra);
        assert_eq!(spaces, SpinSpaces::new(ket), "different numbers of orbitals");
        let mut elements = Self::zeros(labels, &spaces, budget)?;
        let [row, column] = [elements.spaces[0], elements.spaces[1]];
        let (row_label, column_label) = labels.split_at(1);
        for block in &mut elements.blocks {
            let spin = block.spins[0] as usize;
            let sets = [orbital_set(bra[spin], row), orbital_set(ket[spin], column)];
            let matrix = eri.operator_elements(operators[spin], sets);
            block.tensor = OrbitalSpaces::new(&bra[spin].occupied, &bra[spin].empty, budget, &Threads::serial())
                .tensor_from_matrix(&format!("{row_label}|{column_label}"), &matrix)?;
        }
        Ok(elements)
    }

    fn with_storage(
        labels: &str,
        stored: &str,
        is_reduced: bool,
        orbitals: &SpinSpaces,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let spaces: Vec<Space> = labels.chars().map(Space::of).collect();
        assert!(matches!(spaces.len(), 2 | 4), "unsupported tensor {labels:?}");
        let n_rows = stored.find('|').expect("the order has a bar");
        let storage: Vec<usize> = stored.chars().filter_map(|label| labels.find(label)).collect();
        assert!(
            stored.len() == labels.len() + 1 && (0..labels.len()).all(|k| storage.contains(&k)),
            "{stored:?} is not an order of {labels:?}"
        );
        let mut tensor = Self {
            spaces,
            storage,
            is_reduced,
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
            let space = |&k: &usize| {
                let space = orbitals.get(tensor.spaces[k], spins[k]);
                if k < rank / 2 { space.clone() } else { space.inverse() }
            };
            let indices: Vec<IndexSpace> = tensor.storage.iter().map(space).collect();
            let (rows, columns) = indices.split_at(n_rows);
            let block = BlockTensor::zeros(rows, columns, budget, PURPOSE)?;
            tensor.blocks.push(SpinBlock { spins, tensor: block });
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
    pub(crate) fn block_mut(&mut self, block: usize, labels: &[char]) -> LabelledBlocksMut<'_> {
        let labels: String = self.storage.iter().map(|&k| labels[k]).collect();
        self.blocks[block].tensor.labelled_mut(&labels)
    }

    /// Returns the stored elements for indices with the given `spins`, the factor 1 or −1 with
    /// which they have to be multiplied, and which of the indices each index of the stored tensor
    /// is. `None` if the elements are zero because of the spins.
    pub(crate) fn stored(&self, spins: &[Spin]) -> Option<(f64, &BlockTensor, Vec<usize>)> {
        let names: Vec<char> = ('a'..).take(spins.len()).collect();
        let (sign, view) = self.find(&names, spins)?;
        let order = view.labels.iter().filter_map(|&label| position(&names, label));
        Some((sign, &self.blocks[view.block].tensor, order.collect()))
    }

    /// Returns the elements to which `view` refers.
    fn labelled(&self, view: &BlockView) -> LabelledBlocks<'_> {
        self.blocks[view.block].tensor.labelled(&String::from_iter(&view.labels))
    }

    /// Returns a copy, whose memory is reserved from `budget` for `purpose`.
    pub(crate) fn try_clone(&self, budget: &MemoryBudget, purpose: &str) -> Result<Self, MemoryError> {
        let copy = |block: &SpinBlock| {
            Ok(SpinBlock {
                spins: block.spins.clone(),
                tensor: block.tensor.try_clone(budget, purpose)?,
            })
        };
        Ok(Self {
            spaces: self.spaces.clone(),
            storage: self.storage.clone(),
            is_reduced: self.is_reduced,
            blocks: self.blocks.iter().map(copy).collect::<Result<_, MemoryError>>()?,
        })
    }

    /// Returns a copy with the same blocks and the same order of the indices, but other rows and
    /// columns. `labels` are any names of the indices, with a bar between rows and columns.
    ///
    /// The indices must be stored in their own order, with those of the bra as rows.
    pub(crate) fn divided(&self, labels: &str, budget: &MemoryBudget, threads: &Threads) -> Result<Self, MemoryError> {
        assert!(self.is_reduced, "the tensor is stored in another order");
        let n_rows = labels.find('|').expect("the labels have a bar");
        let names = labels.replace('|', "");
        let divided = |block: &SpinBlock| {
            let spaces: Vec<IndexSpace> = block.tensor.spaces().cloned().collect();
            let (rows, columns) = spaces.split_at(n_rows);
            let mut tensor = BlockTensor::zeros(rows, columns, budget, PURPOSE)?;
            add_block_permuted(tensor.labelled_mut(&names), 1.0, block.tensor.labelled(&names), threads);
            Ok(SpinBlock {
                spins: block.spins.clone(),
                tensor,
            })
        };
        Ok(Self {
            spaces: self.spaces.clone(),
            storage: self.storage.clone(),
            is_reduced: true,
            blocks: self.blocks.iter().map(divided).collect::<Result<_, MemoryError>>()?,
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
        self.assert_same_kind(other);
        for (block, other) in self.blocks.iter_mut().zip(&other.blocks) {
            for (x, y) in block.tensor.as_mut_slice().iter_mut().zip(other.tensor.as_slice()) {
                *x += factor * y;
            }
        }
    }

    /// Returns the sum of the products of all elements with those of `other` for the same spin
    /// orbitals. Both must have the same kind of indices.
    pub(crate) fn dot(&self, other: &Self) -> f64 {
        self.assert_same_kind(other);
        let blocks = self.blocks.iter().zip(&other.blocks).zip(self.multiplicities());
        blocks
            .map(|((block, other), multiplicity)| {
                let elements = block.tensor.as_slice().iter().zip(other.tensor.as_slice());
                multiplicity as f64 * elements.map(|(x, y)| x * y).sum::<f64>()
            })
            .sum()
    }

    /// Panics unless `other` has the same kind of indices, stored in the same way.
    fn assert_same_kind(&self, other: &Self) {
        assert_eq!(
            (&self.spaces, &self.storage, self.is_reduced),
            (&other.spaces, &other.storage, other.is_reduced),
            "different tensors"
        );
        for (block, other) in self.blocks.iter().zip(&other.blocks) {
            assert!(block.tensor.spaces().eq(other.tensor.spaces()), "different orbitals");
        }
    }

    /// Divides each element by the energies of its bra orbitals minus those of its ket orbitals,
    /// `ε_i + ε_j − ε_a − ε_b` for `t_ij^ab`.
    ///
    /// `orbitals` are those of spin up and of spin down, sorted by irrep. The indices of the bra
    /// must be occupied orbitals and those of the ket empty ones, and the elements must be stored
    /// in the order of the indices.
    pub(crate) fn divide_by_energies(&mut self, orbitals: [&CorrelatedOrbitals; 2]) {
        assert!(self.storage.is_sorted(), "the tensor is stored in another order");
        for block in &mut self.blocks {
            let sets = self.spaces.iter().zip(&block.spins);
            let sets: Vec<&OrbitalSet> = sets
                .map(|(&space, &spin)| orbital_set(orbitals[spin as usize], space))
                .collect();
            divide_by_energies(&mut block.tensor, &sets, f64::INFINITY);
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
///
/// If an index is in the bra of a term and in the ket of the sum, or in the bras or the kets of
/// both factors of a product, all orbitals of a factor are replaced by their
/// [conjugates](SpinTensor#complex-orbitals). One choice has to fit all indices, as it does in any
/// equation that holds for complex orbitals. This is checked for real ones too.
#[derive(Debug)]
pub(crate) struct SpinSum<'a> {
    labels: Vec<char>,
    tensor: SpinTensor,
    budget: &'a MemoryBudget,
    threads: &'a Threads,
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
    /// Returns an empty sum with the indices `labels`, whose memory is reserved from `budget`, and
    /// whose terms are computed by `threads`.
    ///
    /// The letters say over which orbitals the indices run (see [`Space::of`]) and name them in the
    /// terms that are added.
    pub(crate) fn new(
        labels: &str,
        spaces: &SpinSpaces,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        Ok(Self {
            labels: labels.chars().collect(),
            tensor: SpinTensor::zeros(labels, spaces, budget)?,
            budget,
            threads,
        })
    }

    /// Returns an empty sum with the indices `labels`, whose elements are stored in the order
    /// `stored` and for all spins (see [`SpinTensor::in_order`]).
    ///
    /// Its terms can't be permuted, and need not be antisymmetric.
    pub(crate) fn in_order(
        labels: &str,
        stored: &str,
        spaces: &SpinSpaces,
        budget: &'a MemoryBudget,
        threads: &'a Threads,
    ) -> Result<Self, MemoryError> {
        Ok(Self {
            labels: labels.chars().collect(),
            tensor: SpinTensor::in_order(labels, stored, spaces, budget)?,
            budget,
            threads,
        })
    }

    /// Adds `factor` times `source`, whose indices have the names `labels`, antisymmetrised over
    /// `permuted`.
    ///
    /// # Panics
    ///
    /// Panics if only some of the indices are on the same side, bra or ket, in both tensors.
    pub(crate) fn add(&mut self, permuted: &str, factor: f64, source: &SpinTensor, labels: &str) {
        let source_labels: Vec<char> = labels.chars().collect();
        let conjugated = conjugated_source(&with_sides(&self.labels), &with_sides(&source_labels));
        for block in 0..self.tensor.blocks.len() {
            for (weight, labels) in self.permutations(block, permuted) {
                let target = &self.tensor.blocks[block];
                let spins: Vec<Spin> = source_labels
                    .iter()
                    .map(|label| target.spins[position(&labels, *label).expect("both tensors have the same indices")])
                    .collect();
                if let Some((sign, view)) = source.find(&source_labels, &spins) {
                    let target = self.tensor.block_mut(block, &labels);
                    let source = source.labelled(&view).conjugated_if(conjugated);
                    add_block_permuted(target, factor * weight * sign, source, self.threads);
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
                let block = &source.blocks[view.block].tensor;
                let is_summed = |label: char| label != row && label != column;
                let summed = position_of(&view.labels, is_summed);
                let n_irreps = block.spaces().nth(summed).map_or(0, |space| space.blocks().len());
                target.tensor.for_each_sub_block_mut(|target| {
                    for m_irrep in 0..n_irreps {
                        let irreps: Vec<usize> = view
                            .labels
                            .iter()
                            .map(|&label| match label {
                                label if label == row => target.irreps[0],
                                label if label == column => target.irreps[1],
                                _ => m_irrep,
                            })
                            .collect();
                        let block = block.sub_block(&irreps);
                        // The distance between neighbours in the rows, the columns and the sum.
                        let stride = |label| block.strides[position_of(&view.labels, |other| other == label)];
                        let (row_stride, column_stride) = (stride(row), stride(column));
                        let labels = view.labels.iter().zip(&block.strides);
                        let summed_stride: usize =
                            labels.filter(|(label, _)| is_summed(**label)).map(|(_, stride)| stride).sum();
                        for m in 0..block.dims[summed] {
                            for c in 0..target.dims[1] {
                                let start = summed_stride * m + column_stride * c;
                                for r in 0..target.dims[0] {
                                    target.values[r * target.strides[0] + c * target.strides[1]] +=
                                        factor * sign * block.values[start + row_stride * r];
                                }
                            }
                        }
                    }
                });
            }
        }
    }

    /// Adds `factor · Σ a · b`, summed over the indices that both tensors have, for both spins of
    /// each, and antisymmetrised over `permuted`. The tensors are given with the names of their
    /// indices.
    ///
    /// Combinations of spins that give the same product, such as `e` and `f` with the spins `αβ`
    /// and `βα` in `Σ_ef τ_ij^ef ⟨ab‖ef⟩`, are computed once.
    ///
    /// # Panics
    ///
    /// Panics if there is no choice of conjugate factors that fits all indices.
    pub(crate) fn add_product(
        &mut self,
        permuted: &str,
        factor: f64,
        (a, a_labels): (&SpinTensor, &str),
        (b, b_labels): (&SpinTensor, &str),
    ) -> Result<(), MemoryError> {
        let a_labels: Vec<char> = a_labels.chars().collect();
        let b_labels: Vec<char> = b_labels.chars().collect();
        let [a_conjugated, b_conjugated] = conjugated_factors(
            &with_sides(&self.labels),
            [&a_labels, &b_labels].map(|labels| with_sides(labels)),
        );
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
                add_block_contraction(
                    self.tensor.block_mut(block, &product.labels),
                    product.factor,
                    a.labelled(&product.a).conjugated_if(a_conjugated),
                    b.labelled(&product.b).conjugated_if(b_conjugated),
                    self.budget,
                    self.threads,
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
        for pair in [0, 1] {
            if !self.tensor.is_antisymmetric(pair) {
                continue;
            }
            for block in &mut self.tensor.blocks {
                if block.spins[2 * pair] == block.spins[2 * pair + 1] {
                    antisymmetrize(&mut block.tensor, pair);
                }
            }
        }
        self.tensor
    }
}

/// Replaces `X_pq` by `X_pq − X_qp` for the two orbitals `pq` of the rows (`pair = 0`) or of the
/// columns (`pair = 1`) of a tensor, which have the same space.
fn antisymmetrize(tensor: &mut BlockTensor, pair: usize) {
    let space = tensor.spaces().nth(2 * pair).expect("the tensor has four indices");
    let pairs = OrderedPairs::new([space, space]);
    let shapes: Vec<_> = tensor
        .matrices()
        .map(|(irrep, matrix)| (irrep, matrix.nrows(), matrix.ncols()))
        .collect();
    let mut rest = tensor.as_mut_slice();
    for (row_irrep, n_rows, n_columns) in shapes {
        let (values, others) = rest.split_at_mut(n_rows * n_columns);
        rest = others;
        let product = if pair == 0 { row_irrep } else { row_irrep.inverse() };
        // The positions of pq and qp, once for each two orbitals.
        let positions: Vec<[usize; 2]> = pairs
            .pairs(product)
            .map(|(p, q)| [pairs.position(p, q), pairs.position(q, p)])
            .filter(|[pq, qp]| pq >= qp)
            .collect();
        if pair == 0 {
            for column in values.chunks_exact_mut(n_rows) {
                for &[pq, qp] in &positions {
                    let difference = column[pq] - column[qp];
                    column[qp] = -difference;
                    column[pq] = difference;
                }
            }
        } else {
            for &[pq, qp] in &positions {
                let (before, after) = values.split_at_mut(n_rows * pq);
                let after = &mut after[..n_rows];
                if pq == qp {
                    after.fill(0.0);
                    continue;
                }
                for (x, y) in after.iter_mut().zip(&mut before[n_rows * qp..]) {
                    *x -= *y;
                    *y = -*x;
                }
            }
        }
    }
}

/// The name of an index, and whether it stands for the orbitals or for their complex conjugates.
/// Which of the two is `true` doesn't matter, as long as it is the same for all tensors.
pub(crate) type SidedLabel = (char, bool);

/// Returns the names of the indices of a [`SpinTensor`], with `true` for those of the bra.
fn with_sides(labels: &[char]) -> Vec<SidedLabel> {
    let n_bra = labels.len() / 2;
    let labels = labels.iter().enumerate();
    labels.map(|(k, &label)| (label, k < n_bra)).collect()
}

/// Returns whether the indices that two tensors share stand for the same orbitals in both, or for
/// the conjugates of each other if `exchanged`.
fn are_joined(first: &[SidedLabel], second: &[SidedLabel], exchanged: bool) -> bool {
    first.iter().all(|&(label, side)| {
        let mut others = second.iter().filter(|&&(other, _)| other == label);
        others.all(|&(_, other)| (side == other) != exchanged)
    })
}

/// Returns whether all orbitals of `source` have to be replaced by their conjugates before it is
/// added to `target`.
///
/// # Panics
///
/// Panics if neither fits all indices.
pub(crate) fn conjugated_source(target: &[SidedLabel], source: &[SidedLabel]) -> bool {
    let conjugated = [false, true]
        .into_iter()
        .find(|&conjugated| are_joined(target, source, conjugated));
    conjugated.expect("the term is not one of complex orbitals")
}

/// Returns for both factors of a product whether all their orbitals have to be replaced by their
/// conjugates before the product is added to `target`. A sum over an index joins the orbitals in
/// one factor and their conjugates in the other one.
///
/// # Panics
///
/// Panics if no choice fits all indices.
pub(crate) fn conjugated_factors(target: &[SidedLabel], [a, b]: [Vec<SidedLabel>; 2]) -> [bool; 2] {
    let choices = [[false, false], [false, true], [true, false], [true, true]];
    let conjugated = choices.into_iter().find(|&[of_a, of_b]| {
        are_joined(target, &a, of_a) && are_joined(target, &b, of_b) && are_joined(&a, &b, of_a == of_b)
    });
    conjugated.expect("the product is not one of complex orbitals")
}

/// Returns the position of the first of `labels` for which `is_wanted` returns `true`.
fn position_of(labels: &[char], is_wanted: impl Fn(char) -> bool) -> usize {
    let mut labels = labels.iter();
    labels.position(|&label| is_wanted(label)).expect("the tensor has the index")
}

/// Returns the position of `label` in `labels`.
fn position(labels: &[char], label: char) -> Option<usize> {
    labels.iter().position(|&other| other == label)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::LazyLock;

    use qc_orbital_integrals::OrbitalForm;

    use qc_matrix::Matrix;
    use qc_symmetry::{
        Irrep,
        SymmetryLabel,
    };

    use super::*;
    use crate::block_ladder::Orbital;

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
            let block = &self.blocks[view.block].tensor;
            // The irrep and the number within it of each index in the stored order.
            let orbitals: Vec<Orbital> = view
                .labels
                .iter()
                .zip(block.spaces())
                .map(|(&name, space)| locate(space, index[position(&names, name).unwrap()].0))
                .collect();
            let irreps = block
                .spaces()
                .zip(&orbitals)
                .map(|(space, orbital)| space.blocks()[orbital.0].0);
            if irreps.fold(Irrep::IDENTITY, |product, irrep| product * irrep) != Irrep::IDENTITY {
                return 0.0;
            }
            let block = block.sub_block(&orbitals.iter().map(|orbital| orbital.0).collect::<Vec<_>>());
            let start: usize = orbitals
                .iter()
                .zip(&block.strides)
                .map(|(orbital, stride)| orbital.1 * stride)
                .sum();
            sign * block.values[start]
        }
    }

    /// Returns the irrep of the orbital `index` of `space`, counted through all irreps, and its
    /// number within the irrep.
    fn locate(space: &IndexSpace, mut index: usize) -> Orbital {
        for (irrep, &(_, dim)) in space.blocks().iter().enumerate() {
            if index < dim {
                return (irrep, index);
            }
            index -= dim;
        }
        panic!("the space has too few orbitals")
    }

    /// Returns the spaces of the given numbers of orbitals with spin up and down, all with the same
    /// irrep.
    pub(crate) fn without_symmetry(occupied: [usize; 2], empty: [usize; 2]) -> SpinSpaces {
        let space = |n| IndexSpace::from_irreps(&vec![Irrep::IDENTITY; n]);
        SpinSpaces {
            occupied: occupied.map(space),
            empty: empty.map(space),
        }
    }

    /// Returns a tensor with irregular elements between −0.1 and 0.1, different for each `seed`,
    /// and the symmetry of the tensor type.
    pub(crate) fn irregular(labels: &str, spaces: &SpinSpaces, seed: f64) -> SpinTensor {
        // Only antisymmetrises, the factors 1/2 don't matter.
        irregular_sum(labels, spaces, seed).finish()
    }

    fn irregular_sum(labels: &str, spaces: &SpinSpaces, seed: f64) -> SpinSum<'static> {
        static BUDGET: LazyLock<MemoryBudget> = LazyLock::new(MemoryBudget::unlimited);
        static SERIAL: LazyLock<Threads> = LazyLock::new(Threads::serial);
        let mut sum = SpinSum::new(labels, spaces, &BUDGET, &SERIAL).unwrap();
        for (k, block) in sum.tensor.blocks.iter_mut().enumerate() {
            for (position, value) in block.tensor.as_mut_slice().iter_mut().enumerate() {
                *value = 0.1 * (seed + k as f64 + 1.7 * position as f64).sin();
            }
        }
        sum
    }

    /// Three and two occupied, two and four empty orbitals with spin up and down.
    fn spaces() -> SpinSpaces {
        without_symmetry([3, 2], [2, 4])
    }

    /// The same numbers of orbitals without symmetry, with two and with four irreps. Some of these
    /// are missing for one spin or one kind of orbitals.
    fn all_spaces() -> [SpinSpaces; 3] {
        let [a, b, c, d] = ["σg", "πux", "πuy", "δgy"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
        let space = IndexSpace::from_irreps;
        [
            spaces(),
            SpinSpaces {
                occupied: [space(&[a, a, b]), space(&[a, b])],
                empty: [space(&[a, b]), space(&[a, a, b, b])],
            },
            SpinSpaces {
                occupied: [space(&[a, b, c]), space(&[b, b])],
                empty: [space(&[b, d]), space(&[a, b, c, d])],
            },
        ]
    }

    /// All spin orbitals over which `label` runs.
    fn spin_orbitals(label: char, spaces: &SpinSpaces) -> Vec<(usize, Spin)> {
        let space = Space::of(label);
        let of_spin = |spin| (0..spaces.get(space, spin).dim()).map(move |k| (k, spin));
        Spin::BOTH.into_iter().flat_map(of_spin).collect()
    }

    /// The numbers of orbitals in the stored order of the indices.
    fn dims(block: &SpinBlock) -> Vec<usize> {
        block.tensor.spaces().map(IndexSpace::dim).collect()
    }

    #[test]
    fn test_stored_blocks() {
        let budget = MemoryBudget::unlimited();
        for (labels, n_blocks) in [("ia", 2), ("ijab", 3), ("mnie", 4), ("mbej", 6)] {
            let tensor = SpinTensor::zeros(labels, &spaces(), &budget).unwrap();
            assert_eq!(tensor.blocks.len(), n_blocks, "{labels}");
        }
        let doubles = SpinTensor::zeros("ijab", &spaces(), &budget).unwrap();
        assert_eq!(doubles.blocks[1].spins, [Spin::Alpha, Spin::Beta, Spin::Alpha, Spin::Beta]);
        assert_eq!(dims(&doubles.blocks[1]), [3, 2, 2, 4]);
        assert_eq!(doubles.multiplicities(), [1, 4, 1]);
    }

    #[test]
    fn test_antisymmetry_of_elements() {
        for spaces in all_spaces() {
            let tensor = irregular("ijab", &spaces, 0.3);
            let (occupied, empty) = (spin_orbitals('i', &spaces), spin_orbitals('a', &spaces));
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
    }

    #[test]
    fn test_different_permutations_vs_direct_sum() {
        for spaces in all_spaces() {
            // One term without a permutation, one with P(ab) and one with P(ij) P(ab).
            let budget = MemoryBudget::unlimited();
            let threads = Threads::serial();
            let doubles = irregular("ijab", &spaces, 0.3);
            let singles = irregular("ia", &spaces, 1.1);
            let matrix = irregular("ab", &spaces, 2.9);
            let mut sum = SpinSum::new("ijab", &spaces, &budget, &threads).unwrap();
            sum.add("", 1.5, &doubles, "ijab");
            sum.add_product("ab", 0.7, (&doubles, "ijae"), (&matrix, "be")).unwrap();
            sum.add_product("ijab", -0.4, (&singles, "ia"), (&singles, "jb")).unwrap();
            let sum = sum.finish();

            let (occupied, empty) = (spin_orbitals('i', &spaces), spin_orbitals('a', &spaces));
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
    }

    #[test]
    fn test_storage_order() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let doubles = irregular("ijab", &spaces(), 0.3);
        let mut pairs = SpinSum::in_order("ijab", "ia|jb", &spaces(), &budget, &threads).unwrap();
        pairs.add("", 1.0, &doubles, "ijab");
        let pairs = pairs.finish();
        assert_eq!(pairs.blocks.len(), 6);
        assert_eq!(pairs.blocks[1].spins, [Spin::Alpha, Spin::Beta, Spin::Alpha, Spin::Beta]);
        assert_eq!(dims(&pairs.blocks[1]), [3, 2, 2, 4]);
        assert_eq!(pairs.blocks[2].spins, [Spin::Alpha, Spin::Beta, Spin::Beta, Spin::Alpha]);
        assert_eq!(dims(&pairs.blocks[2]), [3, 4, 2, 2]);
        // The second element is that with the next i, the fourth that with the next a.
        let index = |i, a| [(i, Spin::Alpha), (0, Spin::Beta), (a, Spin::Beta), (0, Spin::Alpha)];
        assert_eq!(pairs.blocks[2].tensor.as_slice()[1], doubles.element(&index(1, 0)));
        assert_eq!(pairs.blocks[2].tensor.as_slice()[3], doubles.element(&index(0, 1)));

        let (occupied, empty) = (spin_orbitals('i', &spaces()), spin_orbitals('a', &spaces()));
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
        let _ = SpinTensor::in_order("ijab", "ia|jc", &spaces(), &MemoryBudget::unlimited());
    }

    #[test]
    fn test_trace_vs_direct_sum() {
        for spaces in all_spaces() {
            let budget = MemoryBudget::unlimited();
            let threads = Threads::serial();
            for stored in ["mb|ej", "me|jb"] {
                let mut source = SpinSum::in_order("mbej", stored, &spaces, &budget, &threads).unwrap();
                source.add("", 1.0, &irregular("mbej", &spaces, 0.7), "mbej");
                let source = source.finish();
                let mut trace = irregular_sum("ae", &spaces, 1.4);
                trace.add_trace(-2.0, &source, "maem");
                let (trace, before) = (trace.finish(), irregular("ae", &spaces, 1.4));
                for &a in &spin_orbitals('a', &spaces) {
                    for &e in &spin_orbitals('e', &spaces) {
                        let occupied = spin_orbitals('m', &spaces);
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
    }

    #[test]
    fn test_divide_by_energies() {
        let set = |energies: &[f64]| OrbitalSet {
            coefficients: Matrix::zeros(1, energies.len()),
            energies: energies.to_vec(),
            irreps: vec![Irrep::IDENTITY; energies.len()],
            form: OrbitalForm::Real,
        };
        let orbitals = [
            CorrelatedOrbitals {
                occupied: set(&[-3.0, -2.0, -1.5]),
                empty: set(&[0.5, 1.0]),
            },
            CorrelatedOrbitals {
                occupied: set(&[-2.5, -1.0]),
                empty: set(&[0.25, 0.75, 2.0, 3.0]),
            },
        ];
        let original = irregular("ijab", &spaces(), 0.3);
        let mut divided = irregular("ijab", &spaces(), 0.3);
        divided.divide_by_energies(orbitals.each_ref());
        let index = [(2, Spin::Alpha), (1, Spin::Beta), (1, Spin::Alpha), (3, Spin::Beta)];
        assert_eq!(divided.element(&index), original.element(&index) / (-1.5 - 1.0 - 1.0 - 3.0));
        let index = [(0, Spin::Beta), (1, Spin::Beta), (0, Spin::Beta), (2, Spin::Beta)];
        assert_eq!(divided.element(&index), original.element(&index) / (-2.5 - 1.0 - 0.25 - 2.0));
    }

    #[test]
    fn test_dot_vs_direct_sum() {
        for spaces in all_spaces() {
            let [a, b] = [0.3, 1.9].map(|seed| irregular("ijab", &spaces, seed));
            let (occupied, empty) = (spin_orbitals('i', &spaces), spin_orbitals('a', &spaces));
            let mut expected = 0.0;
            for &i in &occupied {
                for &j in &occupied {
                    for &c in &empty {
                        for &d in &empty {
                            expected += a.element(&[i, j, c, d]) * b.element(&[i, j, c, d]);
                        }
                    }
                }
            }
            assert!(expected.abs() > 1e-4);
            assert!((a.dot(&b) - expected).abs() < 1e-15);
        }
    }

    #[test]
    #[should_panic(expected = "the product is not one of complex orbitals")]
    fn test_product_that_mixes_bra_and_ket_panics() {
        // The index a is in the bra of the integrals and in the ket of the sum, i in both bras.
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let integrals = irregular("mbej", &spaces(), 0.3);
        let singles = irregular("ia", &spaces(), 1.1);
        let mut sum = SpinSum::new("ijab", &spaces(), &budget, &threads).unwrap();
        let _ = sum.add_product("", 1.0, (&integrals, "iaej"), (&singles, "be"));
    }

    #[test]
    #[should_panic(expected = "are not pairs of")]
    fn test_permutation_of_unknown_indices_panics() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let doubles = irregular("ijab", &spaces(), 0.3);
        SpinSum::new("ijab", &spaces(), &budget, &threads)
            .unwrap()
            .add("mn", 1.0, &doubles, "ijab");
    }
}
