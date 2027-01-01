//! Antisymmetrised integrals over spin orbitals.

use std::collections::BTreeMap;

use qc_matrix::Matrix;
use qc_orbital_integrals::{
    BlockHalfTransformed,
    BlockSource,
    CorrelatedOrbitals,
    HalfTransformed,
    OrbitalSet,
    TransformedVectors,
};
use qc_parallel::Threads;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
    add_block_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::block_ladder::conjugate_pair_vectors;
use crate::ladder::OpenShellLadder;
use crate::spin_tensor::{
    Space,
    Spin,
    SpinSpaces,
    SpinSum,
    SpinTensor,
    orbital_set,
};

/// The integrals `⟨pq‖rs⟩` of the CCSD equations, named by the kinds of the orbitals `p`, `q`, `r`
/// and `s`: `o` for occupied, `v` for empty (virtual) ones.
///
/// All integrals are real, so `⟨pq‖rs⟩ = ⟨rs‖pq⟩`, and those with bra and ket exchanged are not
/// stored. Of the large integrals `⟨ef‖mb⟩`, the order with the two empty orbitals first is stored:
/// the equations sum over these, and such sums are fastest over the first indices.
#[derive(Debug)]
pub(crate) struct Integrals {
    /// `⟨mn‖ij⟩`
    pub(crate) oooo: SpinTensor,
    /// `⟨mn‖ie⟩`
    pub(crate) ooov: SpinTensor,
    /// `⟨mn‖ef⟩`
    pub(crate) oovv: SpinTensor,
    /// `⟨mn‖ef⟩` in the order `menf`, for sums over one of the pairs `me` and `nf`.
    pub(crate) oovv_pairs: SpinTensor,
    /// `⟨mb‖ej⟩` in the order `mejb`, for sums over the pair `me`.
    pub(crate) ovvo_pairs: SpinTensor,
    /// `⟨ef‖mb⟩`, for sums over the pair `ef`.
    pub(crate) vvov: SpinTensor,
    /// `⟨ef‖mb⟩` in the order `e|fmb`, for sums over `e`. `None` if the elements of `vvov` have an
    /// order for such sums.
    vvov_by_first: Option<SpinTensor>,
    /// `⟨ef‖mb⟩` divided as `efm|b`, for sums over `b` or over the other three. `None` if the
    /// elements of `vvov` have the same order.
    vvov_by_last: Option<SpinTensor>,
    /// `⟨ab‖ef⟩`
    pub(crate) vvvv: OpenShellLadder,
}

impl Integrals {
    /// Computes the integrals over `orbitals`, those of spin up and of spin down, from the
    /// integrals `eri`. The orbitals have to be [arranged](BlockSource::arranged), and `spaces` are
    /// theirs. Integrals given by vectors are assembled completely.
    pub(crate) fn new(
        eri: BlockSource<'_>,
        orbitals: [&CorrelatedOrbitals; 2],
        spaces: &SpinSpaces,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        // The largest first, because the transformation needs scratch space beside them.
        let mut classes = IntegralClasses::new(eri, orbitals, budget);
        let vvvv = if let BlockSource::FactorBlocks(factors) = eri {
            // Other integrals need the vectors for the pairs of empty orbitals too.
            let vv = orbitals.map(|orbitals| conjugate_pair_vectors(factors, &orbitals.empty, budget, threads));
            let [alpha, beta] = vv;
            let (alpha, beta) = (alpha?, beta?);
            let [alpha_space, beta_space] = &spaces.empty;
            let vvvv = OpenShellLadder::from_vectors([(&alpha, alpha_space), (&beta, beta_space)], budget, threads)?;
            for (spin, vectors) in [(Spin::Alpha, alpha), (Spin::Beta, beta)] {
                let pair = classes.pair_sets(([Space::Empty; 2], spin), Conjugated::Second);
                classes.vectors.insert(pair, vectors);
            }
            vvvv
        } else {
            OpenShellLadder::new(eri, orbitals.map(|orbitals| &orbitals.empty), budget, threads)?
        };
        let zeros = |labels| SpinTensor::zeros(labels, spaces, budget);
        let mut vvov = zeros("efmb")?;
        let mut oooo = zeros("mnij")?;
        let mut ooov = zeros("mnie")?;
        let mut oovv = zeros("mnef")?;
        let mut ovvo_pairs = SpinTensor::in_order("mbej", "me|jb", spaces, budget)?;
        let mut tensors = [
            ("efmb", &mut vvov),
            ("mnij", &mut oooo),
            ("mnie", &mut ooov),
            ("mnef", &mut oovv),
            ("mbej", &mut ovvo_pairs),
        ];
        add_antisymmetrized(&mut tensors, classes, threads)?;
        let mut oovv_pairs = SpinSum::in_order("mnef", "me|nf", spaces, budget, threads)?;
        oovv_pairs.add("", 1.0, &oovv, "mnef");
        // With a single irrep in each space, the elements have the same order for every division
        // into rows and columns.
        let has_blocks = (spaces.occupied.iter().chain(&spaces.empty)).any(|space| space.blocks().len() > 1);
        let (vvov_by_first, vvov_by_last) = if has_blocks {
            let mut by_first = SpinSum::in_order("efmb", "e|fmb", spaces, budget, threads)?;
            by_first.add("", 1.0, &vvov, "efmb");
            (Some(by_first.finish()), Some(vvov.divided("efm|b", budget, threads)?))
        } else {
            (None, None)
        };
        Ok(Self {
            oooo,
            ooov,
            oovv,
            oovv_pairs: oovv_pairs.finish(),
            ovvo_pairs,
            vvov,
            vvov_by_first,
            vvov_by_last,
            vvvv,
        })
    }

    /// Returns the integrals for the excitations of three electrons. All others are freed.
    pub(crate) fn into_triples_integrals(self) -> TriplesIntegrals {
        let Self { ooov, oovv, vvov, .. } = self;
        TriplesIntegrals { ooov, oovv, vvov }
    }

    /// Returns `⟨ef‖mb⟩` for sums over `e` alone.
    pub(crate) fn vvov_by_first(&self) -> &SpinTensor {
        self.vvov_by_first.as_ref().unwrap_or(&self.vvov)
    }

    /// Returns `⟨ef‖mb⟩` for sums over `b` alone, or over `e`, `f` and `m`.
    pub(crate) fn vvov_by_last(&self) -> &SpinTensor {
        self.vvov_by_last.as_ref().unwrap_or(&self.vvov)
    }
}

/// The integrals `⟨pq‖rs⟩` for the excitations of three electrons, named as in [`Integrals`].
#[derive(Debug)]
pub(crate) struct TriplesIntegrals {
    /// `⟨mn‖ie⟩`
    pub(crate) ooov: SpinTensor,
    /// `⟨mn‖ef⟩`
    pub(crate) oovv: SpinTensor,
    /// `⟨ef‖mb⟩`
    pub(crate) vvov: SpinTensor,
}

impl TriplesIntegrals {
    /// Computes only these integrals, with the arguments of [`Integrals::new`].
    pub(crate) fn new(
        eri: BlockSource<'_>,
        orbitals: [&CorrelatedOrbitals; 2],
        spaces: &SpinSpaces,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let zeros = |labels| SpinTensor::zeros(labels, spaces, budget);
        let (mut vvov, mut ooov, mut oovv) = (zeros("efmb")?, zeros("mnie")?, zeros("mnef")?);
        let mut tensors = [("efmb", &mut vvov), ("mnie", &mut ooov), ("mnef", &mut oovv)];
        add_antisymmetrized(&mut tensors, IntegralClasses::new(eri, orbitals, budget), threads)?;
        Ok(Self { ooov, oovv, vvov })
    }
}

/// The kinds and the spin of the two orbitals of a pair `pq` in the integrals `(pq|rs)`.
type OrbitalPair = ([Space; 2], Spin);

/// The orbital of a pair in chemists' notation that is a complex conjugate. The other one is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Conjugated {
    First,
    Second,
}

/// Two sets of orbitals: those of an [`OrbitalPair`], and which of them are replaced by their
/// conjugates. `None` if the conjugates are in the same sets.
type PairSets = (OrbitalPair, Option<Conjugated>);

/// Integrals `(pq|rs)` in chemists' notation with certain kinds of orbitals in both pairs.
///
/// At least one orbital of the pair `rs` is occupied, and it is transformed first.
///
/// For complex orbitals one orbital of each pair is a conjugate, `s` and either `q` or `p`. If the
/// conjugate of each orbital is in the same set, with the same coefficients, both cases are the
/// same integrals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct IntegralClass {
    rs: OrbitalPair,
    pq: PairSets,
}

/// Computes the integrals of several [classes](IntegralClass), which share parts of the
/// transformation.
struct IntegralClasses<'a> {
    eri: BlockSource<'a>,
    /// The orbitals of spin up and of spin down.
    orbitals: [&'a CorrelatedOrbitals; 2],
    /// The conjugates of the orbitals of each spin. `None` if they are the same sets.
    conjugates: [Option<CorrelatedOrbitals>; 2],
    /// Vectors in symmetry blocks that are already transformed to pairs of orbitals.
    vectors: BTreeMap<PairSets, TransformedVectors>,
    budget: &'a MemoryBudget,
}

impl<'a> IntegralClasses<'a> {
    fn new(eri: BlockSource<'a>, orbitals: [&'a CorrelatedOrbitals; 2], budget: &'a MemoryBudget) -> Self {
        let conjugates = orbitals.map(|CorrelatedOrbitals { occupied, empty }| {
            let self_conjugate = occupied.is_self_conjugate() && empty.is_self_conjugate();
            (!self_conjugate).then(|| CorrelatedOrbitals {
                occupied: occupied.conjugated(),
                empty: empty.conjugated(),
            })
        });
        Self {
            eri,
            orbitals,
            conjugates,
            vectors: BTreeMap::new(),
            budget,
        }
    }

    /// Returns the sets for a pair of which one orbital is a conjugate.
    fn pair_sets(&self, pair: OrbitalPair, conjugated: Conjugated) -> PairSets {
        (pair, self.conjugates[pair.1 as usize].is_some().then_some(conjugated))
    }

    /// Returns the sets of the two orbitals of a pair.
    fn sets(&self, ((spaces, spin), conjugated): PairSets) -> [&OrbitalSet; 2] {
        let set = |space, is_conjugated: bool| {
            let conjugates = self.conjugates[spin as usize].as_ref().filter(|_| is_conjugated);
            orbital_set(conjugates.unwrap_or(self.orbitals[spin as usize]), space)
        };
        [
            set(spaces[0], conjugated == Some(Conjugated::First)),
            set(spaces[1], conjugated == Some(Conjugated::Second)),
        ]
    }

    /// Returns the sets for the pair `rs` of a class. The integrals from them are over the
    /// conjugates of these orbitals, so that `s` is the conjugate one.
    fn rs_sets(&self, class: IntegralClass) -> PairSets {
        self.pair_sets(class.rs, Conjugated::First)
    }

    /// Calls `f` with the integrals of each class, which have the pairs `pq` as rows and `rs` as
    /// columns. The spaces of the conjugate orbitals are [inverse](IndexSpace::inverse), up to the
    /// order of the irreps. Classes for which a spin has no occupied orbitals can be left out.
    fn for_each(
        mut self,
        mut classes: Vec<IntegralClass>,
        threads: &Threads,
        mut f: impl FnMut(IntegralClass, &BlockTensor),
    ) -> Result<(), MemoryError> {
        let budget = self.budget;
        match self.eri {
            BlockSource::Blocks(eri) => {
                classes.sort_unstable();
                for classes in classes.chunk_by(|class, next| class.rs == next.rs) {
                    let half = BlockHalfTransformed::new(eri, self.sets(self.rs_sets(classes[0])), budget, threads)?;
                    for &class in classes {
                        f(class, &half.transform(self.sets(class.pq), budget, threads)?);
                    }
                }
            }
            BlockSource::FactorBlocks(factors) => {
                let pairs: Vec<PairSets> = classes.iter().flat_map(|&class| [class.pq, self.rs_sets(class)]).collect();
                for pair in pairs {
                    if !self.vectors.contains_key(&pair) {
                        let vectors = TransformedVectors::new(factors, self.sets(pair), budget, threads)?;
                        self.vectors.insert(pair, vectors);
                    }
                }
                for class in classes {
                    let [pq, rs] = [class.pq, self.rs_sets(class)].map(|pair| &self.vectors[&pair]);
                    f(class, &pq.integrals(rs, budget, threads)?);
                }
            }
            BlockSource::Plain(eri) => {
                // Without symmetry one half-transformed quantity has all pairs rs of a spin.
                classes.sort_unstable_by_key(|class| (class.rs.1, class.pq, class.rs.0));
                for classes in classes.chunk_by(|class, next| class.rs.1 == next.rs.1) {
                    let orbitals = self.orbitals[classes[0].rs.1 as usize];
                    let (o, v) = (&orbitals.occupied.coefficients, &orbitals.empty.coefficients);
                    let (n_occupied, n_empty) = (o.ncols(), v.ncols());
                    if n_occupied == 0 {
                        continue;
                    }
                    let columns = [o.as_slice(), v.as_slice()].concat();
                    let all = Matrix::from_column_major(o.nrows(), n_occupied + n_empty, columns);
                    let half = HalfTransformed::new(eri, [o, &all], budget)?;
                    for classes in classes.chunk_by(|class, next| class.pq == next.pq) {
                        let bra = self.sets(classes[0].pq);
                        let of_bra = half.with_bra(bra.map(|set| &set.coefficients), budget)?;
                        for &class in classes {
                            let pairs = match class.rs.0[1] {
                                Space::Occupied => 0..n_occupied * n_occupied,
                                Space::Empty => n_occupied * n_occupied..n_occupied * (n_occupied + n_empty),
                            };
                            let [rows, columns] = [bra, self.sets(self.rs_sets(class))]
                                .map(|sets| sets.map(|set| IndexSpace::from_irreps(&set.irreps)));
                            let mut integrals = BlockTensor::zeros(&rows, &columns, budget, "transformed integrals")?;
                            of_bra.compute(pairs, integrals.as_mut_slice());
                            f(class, &integrals);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Where integrals in chemists' notation are added.
struct Use {
    tensor: usize,
    block: usize,
    sign: f64,
    /// The names of the indices of the tensor.
    names: Vec<char>,
    /// The names of the indices, in the order of the integrals.
    labels: String,
    /// Whether the complex conjugates of the integrals are added, which are the same numbers for
    /// the conjugates of all orbitals.
    conjugated: bool,
}

/// Adds `⟨pq‖rs⟩ = (pr|qs) − (ps|qr)` to `tensors`, given with the names of their indices.
///
/// For complex orbitals `(pr|qs)` stands for `(p̄r|q̄s)`, since those of the bra are conjugates.
/// `tensors` have the numbers for the conjugates of all orbitals, with `r` and `s` as conjugates
/// (see [`SpinTensor`](SpinTensor#complex-orbitals)).
///
/// In each term, at least one of the two pairs of orbitals must have an occupied one. Integrals in
/// chemists' notation that occur several times, in different blocks of spins or as both terms of
/// the same block, are computed once.
fn add_antisymmetrized(
    tensors: &mut [(&str, &mut SpinTensor)],
    classes: IntegralClasses<'_>,
    threads: &Threads,
) -> Result<(), MemoryError> {
    let mut uses: BTreeMap<IntegralClass, Vec<Use>> = BTreeMap::new();
    for (index, (labels, tensor)) in tensors.iter().enumerate() {
        let names: Vec<char> = labels.chars().collect();
        for (block, spins) in tensor.blocks.iter().map(|block| &block.spins).enumerate() {
            for (sign, [p, r, q, s]) in [(1.0, [0, 2, 1, 3]), (-1.0, [0, 3, 1, 2])] {
                if spins[p] != spins[r] || spins[q] != spins[s] {
                    continue;
                }
                let space = |k: usize| Space::of(names[k]);
                // Occupied orbitals first, in each pair and among the pairs, because of `Ord` of
                // `Space`: these transformations are cheapest.
                let mut pairs = [[p, r], [q, s]];
                for pair in &mut pairs {
                    pair.sort_by_key(|&k| space(k));
                }
                pairs.sort_by_key(|pair| (pair.map(space), spins[pair[0]]));
                let [first, other] = pairs;
                assert_eq!(space(first[0]), Space::Occupied, "integrals over empty orbitals only");
                let [rs, pq] = [first, other].map(|pair| (pair.map(space), spins[pair[0]]));
                // The indices of the bra come first. The second orbital of `first` is the conjugate
                // one in the integrals of a class, and has to be in the ket of the tensor.
                let is_bra = |k: usize| k < 2;
                let conjugated = !is_bra(first[0]);
                let same_side = is_bra(first[0]) == is_bra(other[0]);
                let mut other = other;
                let mut pq = classes.pair_sets(pq, if same_side { Conjugated::Second } else { Conjugated::First });
                if pq.1 == Some(Conjugated::First) && space(other[0]) == space(other[1]) {
                    // With p and q exchanged, the integrals are those of another class.
                    other.swap(0, 1);
                    pq.1 = Some(Conjugated::Second);
                }
                uses.entry(IntegralClass { rs, pq }).or_default().push(Use {
                    tensor: index,
                    block,
                    sign,
                    names: names.clone(),
                    labels: other.iter().chain(&first).map(|&k| names[k]).collect(),
                    conjugated,
                });
            }
        }
    }
    classes.for_each(uses.keys().copied().collect(), threads, |class, integrals| {
        for Use {
            tensor,
            block,
            sign,
            names,
            labels,
            conjugated,
        } in &uses[&class]
        {
            let target = tensors[*tensor].1.block_mut(*block, names);
            add_block_permuted(target, *sign, integrals.labelled(labels).conjugated_if(*conjugated), threads);
        }
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use qc_integral::{
        EriFactors,
        EriTensor,
    };
    use qc_orbital_integrals::{
        EriSource,
        transform,
    };
    use qc_tensor::{
        Labelled,
        LabelledMut,
        add_permuted,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::equations::tests::{
        basis,
        orbitals,
    };

    /// Returns `⟨pq‖rs⟩ = (pr|qs) − (ps|qr)` over any orbitals for which `labels` stand, with every
    /// term of every block transformed on its own.
    pub(crate) fn antisymmetrized(
        labels: &str,
        eri: EriSource<'_>,
        orbitals: [&CorrelatedOrbitals; 2],
        spaces: &SpinSpaces,
    ) -> SpinTensor {
        let budget = MemoryBudget::unlimited();
        let mut tensor = SpinTensor::zeros(labels, spaces, &budget).unwrap();
        let names: Vec<char> = labels.chars().collect();
        for block in 0..tensor.blocks.len() {
            let spins = tensor.blocks[block].spins.clone();
            for (sign, order) in [(1.0, [0, 2, 1, 3]), (-1.0, [0, 3, 1, 2])] {
                let [p, r, q, s] = order;
                if spins[p] != spins[r] || spins[q] != spins[s] {
                    continue;
                }
                let coefficients = order.map(|k| match Space::of(names[k]) {
                    Space::Occupied => &orbitals[spins[k] as usize].occupied.coefficients,
                    Space::Empty => &orbitals[spins[k] as usize].empty.coefficients,
                });
                let integrals = transform(eri, coefficients, &budget).unwrap();
                let order: String = order.iter().map(|&k| names[k]).collect();
                // With a single irrep both have the order of a dense tensor.
                let dims = integrals.dims();
                let source = Labelled::new(integrals.as_slice(), &dims, &order);
                let target = &mut tensor.blocks[block].tensor;
                let dims: Vec<usize> = target.spaces().map(IndexSpace::dim).collect();
                add_permuted(LabelledMut::new(target.as_mut_slice(), &dims, labels), sign, source);
            }
        }
        tensor
    }

    #[test]
    fn test_integrals_vs_separate_transformations() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let exact = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let factors = EriFactors::cholesky(&basis, 1e-8, &budget).unwrap();
        for n_occupied in [[3, 2], [2, 3], [1, 0], [5, 2]] {
            let [alpha, beta] = [orbitals(n_occupied[0], 0.2), orbitals(n_occupied[1], 1.5)];
            let spaces = SpinSpaces::new([&alpha, &beta]);
            for eri in [EriSource::from(&exact), EriSource::from(&factors)] {
                let integrals = Integrals::new(eri.into(), [&alpha, &beta], &spaces, &budget, &threads).unwrap();
                for (labels, stored, tensor) in [
                    ("mnij", "mn|ij", &integrals.oooo),
                    ("mnie", "mn|ie", &integrals.ooov),
                    ("mnef", "mn|ef", &integrals.oovv),
                    ("mnef", "me|nf", &integrals.oovv_pairs),
                    ("mbej", "me|jb", &integrals.ovvo_pairs),
                    ("efmb", "ef|mb", &integrals.vvov),
                ] {
                    let reference = antisymmetrized(labels, eri, [&alpha, &beta], &spaces);
                    let mut expected = SpinSum::in_order(labels, stored, &spaces, &budget, &threads).unwrap();
                    expected.add("", 1.0, &reference, labels);
                    let expected = expected.finish();
                    // Tensors that store fewer blocks have these in common.
                    for block in &tensor.blocks {
                        let same_spins = expected.blocks.iter().find(|other| other.spins == block.spins).unwrap();
                        let case = format!("{labels} as {stored}, {:?}, {n_occupied:?}", block.spins);
                        assert_approx_eq!(
                            abs iter => block.tensor.as_slice(), same_spins.tensor.as_slice(), 1e-13, "{case}"
                        );
                    }
                }
            }
        }
    }
}
