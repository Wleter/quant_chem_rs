//! Antisymmetrised integrals over spin orbitals.

use std::cmp::Reverse;

use qc_orbital_integrals::{
    CorrelatedOrbitals,
    EriSource,
    transform,
};
use qc_tensor::{
    LabelledMut,
    add_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::spin_tensor::{
    OrbitalCounts,
    Space,
    Spin,
    SpinBlock,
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
    /// `⟨mb‖ej⟩`
    pub(crate) ovvo: SpinTensor,
    /// `⟨ef‖mb⟩`
    pub(crate) vvov: SpinTensor,
    /// `⟨ef‖ab⟩`
    pub(crate) vvvv: SpinTensor,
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
        let integrals = |labels| antisymmetrized(labels, eri, orbitals, counts, budget);
        // The largest first, because the transformation needs scratch space beside them.
        let vvvv = integrals("efab")?;
        let vvov = integrals("efmb")?;
        Ok(Self {
            oooo: integrals("mnij")?,
            ooov: integrals("mnie")?,
            oovv: integrals("mnef")?,
            ovvo: integrals("mbej")?,
            vvov,
            vvvv,
        })
    }
}

/// The orbitals over which an index of integrals runs.
type OrbitalSet = (Space, Spin);

/// Where integrals in chemists' notation are added.
struct Use {
    block: usize,
    sign: f64,
    /// The names of the indices, in the order of the integrals.
    labels: String,
}

/// Returns `⟨pq‖rs⟩ = (pr|qs) − (ps|qr)` over the orbitals for which `labels` stand.
///
/// Integrals in chemists' notation that occur several times, in different blocks of spins or as
/// both terms of the same block, are transformed once.
fn antisymmetrized(
    labels: &str,
    eri: EriSource<'_>,
    orbitals: [&CorrelatedOrbitals; 2],
    counts: OrbitalCounts,
    budget: &MemoryBudget,
) -> Result<SpinTensor, MemoryError> {
    let mut tensor = SpinTensor::zeros(labels, counts, budget)?;
    let names: Vec<char> = labels.chars().collect();
    let mut transformations: Vec<([OrbitalSet; 4], Vec<Use>)> = Vec::new();
    for (block, SpinBlock { spins, .. }) in tensor.blocks.iter().enumerate() {
        for (sign, [p, r, q, s]) in [(1.0, [0, 2, 1, 3]), (-1.0, [0, 3, 1, 2])] {
            if spins[p] != spins[r] || spins[q] != spins[s] {
                continue;
            }
            let set = |k: usize| {
                let spin = if counts.closed_shell { Spin::Alpha } else { spins[k] };
                (Space::of(names[k]), spin)
            };
            // Among the equivalent orders of the indices, the one in which the transformation is
            // cheapest: the smaller set of each pair first, the pair with fewer products last.
            let mut pairs = [[p, r], [q, s]];
            for pair in &mut pairs {
                pair.sort_by_key(|&k| set(k));
            }
            pairs.sort_by_key(|pair| Reverse(pair.map(set)));
            let order = pairs.concat();
            let sets = [0, 1, 2, 3].map(|k| set(order[k]));
            let labels = order.iter().map(|&k| names[k]).collect();
            let place = Use { block, sign, labels };
            match transformations.iter_mut().find(|(other, _)| *other == sets) {
                Some((_, uses)) => uses.push(place),
                None => transformations.push((sets, vec![place])),
            }
        }
    }
    for (sets, uses) in transformations {
        let coefficients = sets.map(|(space, spin)| {
            let orbitals = orbitals[spin as usize];
            match space {
                Space::Occupied => &orbitals.occupied,
                Space::Empty => &orbitals.empty,
            }
        });
        let integrals = transform(eri, coefficients, budget)?;
        for Use {
            block,
            sign,
            labels: order,
        } in uses
        {
            let SpinBlock { values, dims, .. } = &mut tensor.blocks[block];
            add_permuted(LabelledMut::new(values, dims, labels), sign, integrals.labelled(&order));
        }
    }
    Ok(tensor)
}
