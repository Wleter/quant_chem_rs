//! Antisymmetrised integrals over spin orbitals.

use std::collections::BTreeMap;

use qc_matrix::Matrix;
use qc_orbital_integrals::{
    CorrelatedOrbitals,
    EriSource,
    HalfTransformed,
};
use qc_tensor::{
    Tensor4,
    add_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::ladder::OpenShellLadder;
use crate::spin_tensor::{
    OrbitalCounts,
    Space,
    Spin,
    SpinSum,
    SpinTensor,
};

/// The integrals `⟨pq‖rs⟩` of the CCSD equations, named by the kinds of the orbitals `p`, `q`, `r`
/// and `s`: `o` for occupied, `v` for empty (virtual) ones.
///
/// Real orbitals give `⟨pq‖rs⟩ = ⟨rs‖pq⟩`, so the integrals with bra and ket exchanged are not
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
    /// `⟨ef‖mb⟩`
    pub(crate) vvov: SpinTensor,
    /// `⟨ab‖ef⟩`
    pub(crate) vvvv: OpenShellLadder,
}

impl Integrals {
    /// Computes the integrals over `orbitals`, those of spin up and of spin down, from the
    /// integrals `eri` over the basis functions. Integrals given by vectors are assembled
    /// completely.
    pub(crate) fn new(
        eri: EriSource<'_>,
        orbitals: [&CorrelatedOrbitals; 2],
        counts: OrbitalCounts,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        // The largest first, because the transformation needs scratch space beside them.
        let vvvv = OpenShellLadder::new(eri, orbitals.map(|orbitals| &orbitals.empty.coefficients), budget)?;
        let zeros = |labels| SpinTensor::zeros(labels, counts, budget);
        let mut vvov = zeros("efmb")?;
        let mut oooo = zeros("mnij")?;
        let mut ooov = zeros("mnie")?;
        let mut oovv = zeros("mnef")?;
        let mut ovvo_pairs = SpinTensor::in_order("mbej", "mejb", counts, budget)?;
        let mut tensors = [
            ("efmb", &mut vvov),
            ("mnij", &mut oooo),
            ("mnie", &mut ooov),
            ("mnef", &mut oovv),
            ("mbej", &mut ovvo_pairs),
        ];
        add_antisymmetrized(&mut tensors, eri, orbitals, budget)?;
        let mut oovv_pairs = SpinSum::in_order("mnef", "menf", counts, budget)?;
        oovv_pairs.add("", 1.0, &oovv, "mnef");
        Ok(Self {
            oooo,
            ooov,
            oovv,
            oovv_pairs: oovv_pairs.finish(),
            ovvo_pairs,
            vvov,
            vvvv,
        })
    }
}

/// The kinds and the spin of the two orbitals of a pair `pq` in the integrals `(pq|rs)`.
type OrbitalPair = ([Space; 2], Spin);

/// Where integrals in chemists' notation are added.
struct Use {
    tensor: usize,
    block: usize,
    sign: f64,
    /// The names of the indices of the tensor.
    names: Vec<char>,
    /// The names of the indices, in the order of the integrals.
    labels: String,
}

/// The uses of the integrals with the same second pair, for each kind of the first one.
type UsesOfFirstPairs = BTreeMap<[Space; 2], Vec<Use>>;

/// Adds `⟨pq‖rs⟩ = (pr|qs) − (ps|qr)` to `tensors`, given with the names of their indices.
///
/// In each term, at least one of the two pairs of orbitals must have an occupied one. This pair is
/// transformed first, once for all integrals. Integrals in chemists' notation that occur several
/// times, in different blocks of spins or as both terms of the same block, are computed once.
fn add_antisymmetrized(
    tensors: &mut [(&str, &mut SpinTensor)],
    eri: EriSource<'_>,
    orbitals: [&CorrelatedOrbitals; 2],
    budget: &MemoryBudget,
) -> Result<(), MemoryError> {
    // For each spin of the pair transformed first, the other pairs, and for these the first ones.
    let mut transformations: [BTreeMap<OrbitalPair, UsesOfFirstPairs>; 2] = Default::default();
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
                transformations[spins[first[0]] as usize]
                    .entry((other.map(space), spins[other[0]]))
                    .or_default()
                    .entry(first.map(space))
                    .or_default()
                    .push(Use {
                        tensor: index,
                        block,
                        sign,
                        names: names.clone(),
                        labels: other.iter().chain(&first).map(|&k| names[k]).collect(),
                    });
            }
        }
    }

    let coefficients = |space: Space, spin: Spin| match space {
        Space::Occupied => &orbitals[spin as usize].occupied.coefficients,
        Space::Empty => &orbitals[spin as usize].empty.coefficients,
    };
    for (spin, transformations) in Spin::BOTH.into_iter().zip(transformations) {
        let (o, v) = (coefficients(Space::Occupied, spin), coefficients(Space::Empty, spin));
        let (n_occupied, n_empty) = (o.ncols(), v.ncols());
        if n_occupied == 0 {
            continue;
        }
        let all = Matrix::from_column_major(o.nrows(), n_occupied + n_empty, [o.as_slice(), v.as_slice()].concat());
        let half = HalfTransformed::new(eri, [o, &all], budget)?;
        for ((other, other_spin), first_pairs) in transformations {
            let bra = other.map(|space| coefficients(space, other_spin));
            let of_bra = half.with_bra(bra, budget)?;
            for ([_, second], uses) in first_pairs {
                let (n_second, pairs) = match second {
                    Space::Occupied => (n_occupied, 0..n_occupied * n_occupied),
                    Space::Empty => (n_empty, n_occupied * n_occupied..n_occupied * (n_occupied + n_empty)),
                };
                let dims = [bra[0].ncols(), bra[1].ncols(), n_occupied, n_second];
                let mut integrals = Tensor4::zeros(dims, budget, "transformed integrals")?;
                of_bra.compute(pairs, integrals.as_mut_slice());
                for Use {
                    tensor,
                    block,
                    sign,
                    names,
                    labels,
                } in uses
                {
                    let target = tensors[tensor].1.block_mut(block, &names);
                    add_permuted(target, sign, integrals.labelled(&labels));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use qc_integral::{
        EriFactors,
        EriTensor,
    };
    use qc_orbital_integrals::transform;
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
        counts: OrbitalCounts,
    ) -> SpinTensor {
        let budget = MemoryBudget::unlimited();
        let mut tensor = SpinTensor::zeros(labels, counts, &budget).unwrap();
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
                add_permuted(tensor.block_mut(block, &names), sign, integrals.labelled(&order));
            }
        }
        tensor
    }

    #[test]
    fn test_integrals_vs_separate_transformations() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let exact = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let factors = EriFactors::cholesky(&basis, 1e-8, &budget).unwrap();
        for n_occupied in [[3, 2], [2, 3], [1, 0], [5, 2]] {
            let [alpha, beta] = [orbitals(n_occupied[0], 0.2), orbitals(n_occupied[1], 1.5)];
            let counts = OrbitalCounts {
                occupied: n_occupied,
                empty: n_occupied.map(|n| 5 - n),
            };
            for eri in [EriSource::from(&exact), EriSource::from(&factors)] {
                let integrals = Integrals::new(eri, [&alpha, &beta], counts, &budget).unwrap();
                for (labels, stored, tensor) in [
                    ("mnij", "mnij", &integrals.oooo),
                    ("mnie", "mnie", &integrals.ooov),
                    ("mnef", "mnef", &integrals.oovv),
                    ("mnef", "menf", &integrals.oovv_pairs),
                    ("mbej", "mejb", &integrals.ovvo_pairs),
                    ("efmb", "efmb", &integrals.vvov),
                ] {
                    let reference = antisymmetrized(labels, eri, [&alpha, &beta], counts);
                    let mut expected = SpinSum::in_order(labels, stored, counts, &budget).unwrap();
                    expected.add("", 1.0, &reference, labels);
                    let expected = expected.finish();
                    // Tensors that store fewer blocks have these in common.
                    for block in &tensor.blocks {
                        let same_spins = expected.blocks.iter().find(|other| other.spins == block.spins).unwrap();
                        let case = format!("{labels} as {stored}, {:?}, {n_occupied:?}", block.spins);
                        assert_eq!(block.dims, same_spins.dims, "{case}");
                        assert_approx_eq!(abs iter => block.values, same_spins.values, 1e-13, "{case}");
                    }
                }
            }
        }
    }
}
