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

    fn flipped(self) -> Self {
        match self {
            Self::Alpha => Self::Beta,
            Self::Beta => Self::Alpha,
        }
    }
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
    /// Whether the orbitals of both spins are the same, so that no tensor changes if all spins are
    /// flipped.
    pub(crate) closed_shell: bool,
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
    pub(crate) dims: Vec<usize>,
    /// The elements, with the first index running fastest.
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
/// `αββα`, `βααβ` and `βαβα` for `⟨mb‖ej⟩`. For a closed shell, blocks that follow from flipping
/// all spins are left out too.
#[derive(Debug)]
pub(crate) struct SpinTensor {
    spaces: Vec<Space>,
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
        let spaces: Vec<Space> = labels.chars().map(Space::of).collect();
        assert!(matches!(spaces.len(), 0 | 2 | 4), "unsupported tensor {labels:?}");
        let mut tensor = Self {
            spaces,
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
                .spaces
                .iter()
                .zip(&spins)
                .map(|(&space, &spin)| counts.get(space, spin))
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
        let flips: &[bool] = if self.counts.closed_shell { &[false, true] } else { &[false] };
        for &flip in flips {
            for (sign, order) in orders(self.spaces.len(), |pair| self.is_antisymmetric(pair)) {
                let is_stored = |block: &SpinBlock| {
                    block.spins.iter().zip(&order).all(|(&stored, &k)| {
                        let spin = if flip { spins[k].flipped() } else { spins[k] };
                        stored == spin
                    })
                };
                if let Some(block) = self.blocks.iter().position(is_stored) {
                    let labels = order.iter().map(|&k| labels[k]).collect();
                    return Some((sign, BlockView { block, labels }));
                }
            }
        }
        None
    }

    /// Returns whether exchanging the two indices of `pair`, 0 for the first two and 1 for the last
    /// two, changes the sign.
    fn is_antisymmetric(&self, pair: usize) -> bool {
        self.spaces.len() == 4 && self.spaces[2 * pair] == self.spaces[2 * pair + 1]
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

    /// Subtracts `other`, which must have the same kind of indices.
    pub(crate) fn subtract(&mut self, other: &Self) {
        assert_eq!(
            (&self.spaces, self.counts),
            (&other.spaces, other.counts),
            "different tensors"
        );
        for (block, other) in self.blocks.iter_mut().zip(&other.blocks) {
            for (x, y) in block.values.iter_mut().zip(&other.values) {
                *x -= y;
            }
        }
    }

    /// Divides each element by the energies of its bra orbitals minus those of its ket orbitals,
    /// `ε_i + ε_j − ε_a − ε_b` for `t_ij^ab`.
    ///
    /// `energies` returns those of the orbitals of a set with the given spin.
    pub(crate) fn divide_by_energies<'a>(&mut self, energies: impl Fn(Space, Spin) -> &'a [f64]) {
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
                    *value /= energy + sum;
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

    /// Adds `factor` times `source`, whose indices have the names `labels`, antisymmetrised over
    /// `permuted`.
    pub(crate) fn add(&mut self, permuted: &str, factor: f64, source: &SpinTensor, labels: &str) {
        let source_labels: Vec<char> = labels.chars().collect();
        for block in 0..self.tensor.blocks.len() {
            for (weight, labels) in self.permutations(block, permuted) {
                let target = &mut self.tensor.blocks[block];
                let spins: Vec<Spin> = source_labels
                    .iter()
                    .map(|label| target.spins[position(&labels, *label).expect("both tensors have the same indices")])
                    .collect();
                if let Some((sign, view)) = source.find(&source_labels, &spins) {
                    let target = LabelledMut::new(&mut target.values, &target.dims, &String::from_iter(labels));
                    add_permuted(target, factor * weight * sign, source.labelled(&view));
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
            let target = &mut self.tensor.blocks[block];
            for product in products {
                add_contraction(
                    LabelledMut::new(&mut target.values, &target.dims, &String::from_iter(product.labels)),
                    product.factor,
                    a.labelled(&product.a),
                    b.labelled(&product.b),
                    self.budget,
                )?;
            }
        }
        Ok(())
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
        let budget = MemoryBudget::unlimited();
        let mut sum = SpinSum::new(labels, counts, &budget).unwrap();
        for (k, block) in sum.tensor.blocks.iter_mut().enumerate() {
            let dims = block.dims.clone();
            for (position, value) in block.values.iter_mut().enumerate() {
                let irregular = |position: usize| (seed + k as f64 + 1.7 * position as f64).sin();
                // For a closed shell, X_ijab with the spins αβαβ equals X_jiba.
                let exchanged = if counts.closed_shell && dims.len() == 4 {
                    let [n_i, n_j, n_a, _] = dims[..] else { unreachable!() };
                    let (i, rest) = (position % n_i, position / n_i);
                    let (j, rest) = (rest % n_j, rest / n_j);
                    let (a, b) = (rest % n_a, rest / n_a);
                    j + n_i * (i + n_j * (b + n_a * a))
                } else {
                    position
                };
                *value = 0.05 * (irregular(position) + irregular(exchanged));
            }
        }
        // Only antisymmetrises, the factors 1/2 don't matter.
        sum.finish()
    }

    const OPEN_SHELL: OrbitalCounts = OrbitalCounts {
        occupied: [3, 2],
        empty: [2, 4],
        closed_shell: false,
    };
    const CLOSED_SHELL: OrbitalCounts = OrbitalCounts {
        occupied: [2, 2],
        empty: [3, 3],
        closed_shell: true,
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
        let n_blocks = |labels, counts| SpinTensor::zeros(labels, counts, &budget).unwrap().blocks.len();
        for (labels, open_shell, closed_shell) in [("", 1, 1), ("ia", 2, 1), ("ijab", 3, 2), ("mnie", 4, 2), ("mbej", 6, 3)]
        {
            assert_eq!(n_blocks(labels, OPEN_SHELL), open_shell, "{labels}");
            assert_eq!(n_blocks(labels, CLOSED_SHELL), closed_shell, "{labels}");
        }
        let doubles = SpinTensor::zeros("ijab", OPEN_SHELL, &budget).unwrap();
        assert_eq!(doubles.blocks[1].spins, [Spin::Alpha, Spin::Beta, Spin::Alpha, Spin::Beta]);
        assert_eq!(doubles.blocks[1].dims, [3, 2, 2, 4]);
        assert_eq!(doubles.multiplicities(), [1, 4, 1]);
        let doubles = SpinTensor::zeros("ijab", CLOSED_SHELL, &budget).unwrap();
        assert_eq!(doubles.multiplicities(), [2, 4]);
    }

    #[test]
    fn test_antisymmetry_of_elements() {
        for counts in [OPEN_SHELL, CLOSED_SHELL] {
            let tensor = irregular("ijab", counts, 0.3);
            let (occupied, empty) = (spin_orbitals('i', counts), spin_orbitals('a', counts));
            for &i in &occupied {
                for &j in &occupied {
                    for &a in &empty {
                        for &b in &empty {
                            let element = tensor.element(&[i, j, a, b]);
                            assert_eq!(element, -tensor.element(&[j, i, a, b]));
                            assert_eq!(element, -tensor.element(&[i, j, b, a]));
                            if counts.closed_shell {
                                let flipped = [i, j, a, b].map(|(k, spin)| (k, spin.flipped()));
                                assert_eq!(element, tensor.element(&flipped));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_different_permutations_vs_direct_sum() {
        // One term without a permutation, one with P(ab) and one with P(ij) P(ab).
        let budget = MemoryBudget::unlimited();
        for counts in [OPEN_SHELL, CLOSED_SHELL] {
            let doubles = irregular("ijab", counts, 0.3);
            let singles = irregular("ia", counts, 1.1);
            let matrix = irregular("ab", counts, 2.9);
            let mut sum = SpinSum::new("ijab", counts, &budget).unwrap();
            sum.add("", 1.5, &doubles, "ijab");
            sum.add_product("ab", 0.7, (&doubles, "ijae"), (&matrix, "be")).unwrap();
            sum.add_product("ijab", -0.4, (&singles, "ia"), (&singles, "jb")).unwrap();
            let sum = sum.finish();

            let (occupied, empty) = (spin_orbitals('i', counts), spin_orbitals('a', counts));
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
    fn test_divide_by_energies() {
        let occupied = [[-3.0, -2.0, -1.5], [-2.5, -1.0, f64::NAN]];
        let empty = [[0.5, 1.0, f64::NAN, f64::NAN], [0.25, 0.75, 2.0, 3.0]];
        let energies = |space: Space, spin: Spin| match space {
            Space::Occupied => &occupied[spin as usize][..OPEN_SHELL.occupied[spin as usize]],
            Space::Empty => &empty[spin as usize][..OPEN_SHELL.empty[spin as usize]],
        };
        let original = irregular("ijab", OPEN_SHELL, 0.3);
        let mut divided = irregular("ijab", OPEN_SHELL, 0.3);
        divided.divide_by_energies(energies);
        let index = [(2, Spin::Alpha), (1, Spin::Beta), (1, Spin::Alpha), (3, Spin::Beta)];
        assert_eq!(divided.element(&index), original.element(&index) / (-1.5 - 1.0 - 1.0 - 3.0));
        let index = [(0, Spin::Beta), (1, Spin::Beta), (0, Spin::Beta), (2, Spin::Beta)];
        assert_eq!(divided.element(&index), original.element(&index) / (-2.5 - 1.0 - 0.25 - 2.0));
    }

    #[test]
    #[should_panic(expected = "are not pairs of")]
    fn test_permutation_of_unknown_indices_panics() {
        let budget = MemoryBudget::unlimited();
        let doubles = irregular("ijab", OPEN_SHELL, 0.3);
        SpinSum::new("ijab", OPEN_SHELL, &budget)
            .unwrap()
            .add("mn", 1.0, &doubles, "ijab");
    }
}
