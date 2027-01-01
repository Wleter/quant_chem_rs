//! The restriction of amplitudes to those that keep the spin, `S₊ T|0⟩ = 0`.

use std::ops::Range;

use qc_tensor::{
    BlockTensor,
    SubBlock,
};
use qc_utils::memory::MemoryError;

use super::SPIN_PAIRS;
use super::amplitudes::{
    OpenShellSpaces,
    RestrictedOpenAmplitudes,
    TargetBlock,
    add_elements,
};
use crate::spin_tensor::Spin;

/// The tensors of double excitations by their index, in the order of the [`SPIN_PAIRS`].
const ALPHA: usize = 0;
const OPPOSITE: usize = 1;
const BETA: usize = 2;

/// A term of a restricted amplitude `t_ij^ab`: the index of a tensor of the unrestricted ones, the
/// order in which it has the indices, and a factor.
type Term = (usize, &'static str, f64);

/// Returns the amplitudes with `S₊ T|0⟩ = 0` that are closest to the given ones, where the distance
/// counts every distinct amplitude once.
///
/// `singles` are the `t_i^a` in the order `i|a` for both spins, and `doubles` the `t_ij^ab` in the
/// order `ij|ab` for the [`SPIN_PAIRS`], over all orbitals of `spaces`. Those for the same spin
/// must be antisymmetric in `ij` and in `ab`. Elements for excitations that a spin doesn't have are
/// not used.
///
/// # Method
///
/// The letters are `i`, `j` for closed, `x`, `y` for open and `a`, `b` for empty orbitals, and a
/// bar marks spin down. The amplitudes `t_ij̄^ab̄` for different spins determine others, and only
/// amplitudes of the same group are related:
///
/// - `t_ij^ab = t_īj̄^āb̄ = t_ij̄^ab̄ − t_ij̄^bā`, where `t_ij̄^ab̄` is symmetric if both pairs are
///   exchanged, so it has no part that is symmetric in one pair and antisymmetric in the other,
/// - `t_xj^ab = t_xj̄^ab̄ − t_xj̄^bā`,
/// - `t_īj̄^āȳ = t_ij̄^aȳ − t_jī^aȳ`,
/// - `t_ī^ā = t_i^a + Σ_x t_xī^ax̄`.
///
/// In each group the closest amplitudes follow from a least-squares fit, which gives the factors of
/// [`terms`]. All others are not restricted.
pub(super) fn project<'a>(
    spaces: &OpenShellSpaces<'a>,
    singles: &[BlockTensor; 2],
    doubles: &[BlockTensor; 3],
) -> Result<RestrictedOpenAmplitudes<'a>, MemoryError> {
    let correction = singles_correction(spaces, singles, &doubles[OPPOSITE])?;
    let corrected = |spin: Spin, sign: f64| {
        spaces.tensor_of_spins(&[spin], |irreps, target| {
            for (factor, source) in [(1.0, &singles[spin as usize]), (sign, &correction)] {
                let source = source.sub_block(irreps);
                let start = position(target.skipped, &source.strides);
                add_elements(
                    target.dims,
                    (&mut *target.values, target.strides),
                    factor,
                    (&source.values[start..], &source.strides),
                );
            }
        })
    };
    let restricted = |index: usize| {
        spaces.tensor_of_spins(&SPIN_PAIRS[index], |irreps, mut target| {
            add_restricted(spaces, index, doubles, irreps, &mut target);
            if index == OPPOSITE {
                add_through_open(spaces, &correction, irreps, &mut target);
            }
        })
    };
    Ok(RestrictedOpenAmplitudes {
        singles: [corrected(Spin::Alpha, 1.0)?, corrected(Spin::Beta, -1.0)?],
        doubles: [restricted(ALPHA)?, restricted(OPPOSITE)?, restricted(BETA)?],
        budget: spaces.budget(),
        threads: spaces.all.threads,
    })
}

/// Returns the terms of the restricted `t_ij^ab` for the spins with the index `target`, if the
/// orbitals `i`, `j`, `a` and `b` are open or not. For different spins, those of
/// [`add_through_open`] are added.
fn terms(target: usize, is_open: [bool; 4]) -> &'static [Term] {
    const THIRD: f64 = 1.0 / 3.0;
    const SIXTH: f64 = 1.0 / 6.0;
    match (target, is_open) {
        // All three amplitudes are related. For the same spin, both are equal.
        (OPPOSITE, [false, false, false, false]) => &[
            (OPPOSITE, "ijab", THIRD),
            (OPPOSITE, "jiba", THIRD),
            (OPPOSITE, "jiab", SIXTH),
            (OPPOSITE, "ijba", SIXTH),
            (ALPHA, "ijab", SIXTH),
            (BETA, "ijab", SIXTH),
        ],
        (_, [false, false, false, false]) => &[
            (OPPOSITE, "ijab", SIXTH),
            (OPPOSITE, "jiba", SIXTH),
            (OPPOSITE, "jiab", -SIXTH),
            (OPPOSITE, "ijba", -SIXTH),
            (ALPHA, "ijab", THIRD),
            (BETA, "ijab", THIRD),
        ],
        // An open and a closed orbital are excited.
        (OPPOSITE, [true, false, false, false]) => &[
            (OPPOSITE, "ijab", 2.0 * THIRD),
            (OPPOSITE, "ijba", THIRD),
            (ALPHA, "ijab", THIRD),
        ],
        (ALPHA, [true, false, ..]) => &[
            (ALPHA, "ijab", 2.0 * THIRD),
            (OPPOSITE, "ijab", THIRD),
            (OPPOSITE, "ijba", -THIRD),
        ],
        (ALPHA, [false, true, ..]) => &[
            (ALPHA, "ijab", 2.0 * THIRD),
            (OPPOSITE, "jiba", THIRD),
            (OPPOSITE, "jiab", -THIRD),
        ],
        // Two closed orbitals are excited, one of them to an open one.
        (OPPOSITE, [false, false, false, true]) => &[
            (OPPOSITE, "ijab", 2.0 * THIRD),
            (OPPOSITE, "jiab", THIRD),
            (BETA, "ijab", THIRD),
        ],
        (BETA, [.., false, true]) => &[
            (BETA, "ijab", 2.0 * THIRD),
            (OPPOSITE, "ijab", THIRD),
            (OPPOSITE, "jiab", -THIRD),
        ],
        (BETA, [.., true, false]) => &[
            (BETA, "ijab", 2.0 * THIRD),
            (OPPOSITE, "jiba", THIRD),
            (OPPOSITE, "ijba", -THIRD),
        ],
        // The others are not restricted.
        (ALPHA, _) => &[(ALPHA, "ijab", 1.0)],
        (BETA, _) => &[(BETA, "ijab", 1.0)],
        _ => &[(OPPOSITE, "ijab", 1.0)],
    }
}

/// Adds the [`terms`] of the restricted amplitudes to a block for the spins with the index `index`.
/// `irreps` are those of its indices in the common spaces.
fn add_restricted(
    spaces: &OpenShellSpaces<'_>,
    index: usize,
    doubles: &[BlockTensor; 3],
    irreps: &[usize],
    target: &mut TargetBlock<'_>,
) {
    let TargetBlock {
        dims,
        skipped,
        strides,
        values,
    } = target;
    // For each index the orbitals that are open or not, counted in the common space.
    let parts: Vec<[(bool, Range<usize>); 2]> = (0..4)
        .map(|k| {
            let all = skipped[k]..skipped[k] + dims[k];
            let (irrep, is_occupied) = (irreps[k], k < 2);
            // The closed orbitals come before the open ones, and the empty ones after them.
            let n_first = if is_occupied {
                spaces.n_closed[irrep]
            } else {
                spaces.n_open[irrep]
            };
            let limit = n_first.clamp(all.start, all.end);
            [(!is_occupied, all.start..limit), (is_occupied, limit..all.end)]
        })
        .collect();
    for combination in 0..16 {
        let part: [&(bool, Range<usize>); 4] = std::array::from_fn(|k| &parts[k][combination >> k & 1]);
        let dims = part.map(|(_, range)| range.len());
        if dims.contains(&0) {
            continue;
        }
        let first = part.map(|(_, range)| range.start);
        let start: usize = (0..4).map(|k| (first[k] - skipped[k]) * strides[k]).sum();
        for &(tensor, order, factor) in terms(index, part.map(|&(is_open, _)| is_open)) {
            // The positions of i, j, a and b in the order of the source.
            let positions = ['i', 'j', 'a', 'b'].map(|label| order.find(label).expect("the order has all four indices"));
            let mut source_irreps = [0; 4];
            for (&irrep, position) in irreps.iter().zip(positions) {
                source_irreps[position] = irrep;
            }
            let source = doubles[tensor].sub_block(&source_irreps);
            let source_strides = positions.map(|position| source.strides[position]);
            let source_start = position(&first, &source_strides);
            add_elements(
                &dims,
                (&mut values[start..], strides),
                factor,
                (&source.values[source_start..], &source_strides),
            );
        }
    }
}

/// Returns what is added to `t_i^a` and to each `t_xī^ax̄`, and subtracted from `t_ī^ā`, for closed
/// `i` and empty `a`. It is zero for open orbitals.
fn singles_correction(
    spaces: &OpenShellSpaces<'_>,
    [alpha, beta]: &[BlockTensor; 2],
    opposite: &BlockTensor,
) -> Result<BlockTensor, MemoryError> {
    let open = spaces.open_orbitals();
    let mut correction = spaces.all.tensor("i|a")?;
    correction.for_each_sub_block_mut(|block| {
        let [i_irrep, a_irrep] = block.irreps[..] else {
            unreachable!("single excitations have two indices")
        };
        let [alpha, beta] = [alpha, beta].map(|singles| singles.sub_block(&block.irreps));
        // The t_xī^ax̄ of each open orbital, with the position of i = a = 0.
        let through_open: Vec<(SubBlock<'_>, usize)> = open
            .iter()
            .map(|&[(x_occupied, x), (x_empty, x_number)]| {
                let source = opposite.sub_block(&[x_occupied, i_irrep, a_irrep, x_empty]);
                let start = x * source.strides[0] + x_number * source.strides[3];
                (source, start)
            })
            .collect();
        for a in spaces.n_open[a_irrep]..block.dims[1] {
            for i in 0..spaces.n_closed[i_irrep] {
                let sum: f64 = through_open
                    .iter()
                    .map(|(source, start)| source.values[start + position(&[i, a], &source.strides[1..3])])
                    .sum();
                let [up, down] = [&alpha, &beta].map(|singles| singles.values[position(&[i, a], &singles.strides)]);
                block.values[position(&[i, a], &block.strides)] = (down - up - sum) / (2 + open.len()) as f64;
            }
        }
    });
    Ok(correction)
}

/// Adds the `correction` of the single excitations to the `t_xī^ax̄` for all open orbitals `x` in a
/// block for different spins. `irreps` are those of its indices in the common spaces.
fn add_through_open(spaces: &OpenShellSpaces<'_>, correction: &BlockTensor, irreps: &[usize], target: &mut TargetBlock<'_>) {
    for [(x_occupied, x), (x_empty, x_number)] in spaces.open_orbitals() {
        if [x_occupied, x_empty] != [irreps[0], irreps[3]] {
            continue;
        }
        let source = correction.sub_block(&irreps[1..3]);
        // Occupied orbitals of spin up and empty ones of spin down are all orbitals of the common
        // spaces.
        let target_start = x * target.strides[0] + x_number * target.strides[3];
        let source_start = position(&target.skipped[1..3], &source.strides);
        add_elements(
            &target.dims[1..3],
            (&mut target.values[target_start..], &target.strides[1..3]),
            1.0,
            (&source.values[source_start..], &source.strides),
        );
    }
}

/// Returns the position of the element with the given `indices`.
fn position(indices: &[usize], strides: &[usize]) -> usize {
    indices.iter().zip(strides).map(|(index, stride)| index * stride).sum()
}

#[cfg(test)]
mod tests {
    use qc_iteration::DiisVector;
    use qc_parallel::Threads;
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::*;
    use crate::restricted_open_shell::amplitudes::tests::{
        Irreps,
        irregular,
        spaces,
    };

    /// The position of a spatial orbital among the occupied and among the empty orbitals. An open
    /// one is in both.
    type Orbital = [Option<usize>; 2];
    type SpinOrbital = (Orbital, Spin);

    /// All orbitals, in the order of their irreps.
    fn orbitals(irreps: Irreps) -> Vec<Orbital> {
        let (mut occupied, mut empty) = (0.., 0..);
        let mut orbitals = Vec::new();
        for &(_, [n_closed, n_open, n_empty]) in irreps {
            orbitals.extend((0..n_closed).map(|_| [occupied.next(), None]));
            orbitals.extend((0..n_open).map(|_| [occupied.next(), empty.next()]));
            orbitals.extend((0..n_empty).map(|_| [None, empty.next()]));
        }
        orbitals
    }

    /// `T` as a function of spin orbitals, zero unless it excites occupied to empty ones.
    struct Excitations {
        orbitals: Vec<Orbital>,
        /// The numbers of occupied and of empty orbitals.
        n: [usize; 2],
        /// All `t_i^a` for both spins, and all `t_ij^ab` for the [`SPIN_PAIRS`], the first index
        /// running fastest. They are zero for excitations that a spin doesn't have.
        singles: [Vec<f64>; 2],
        doubles: [Vec<f64>; 3],
    }

    impl Excitations {
        fn new(irreps: Irreps, spaces: &OpenShellSpaces<'_>, amplitudes: &RestrictedOpenAmplitudes<'_>) -> Self {
            let (singles, doubles) = spaces.with_zeros(amplitudes).unwrap();
            Self {
                orbitals: orbitals(irreps),
                n: [spaces.all.occupied.dim(), spaces.all.empty.dim()],
                singles: singles.map(|singles| spaces.all.all_elements(&singles, "i|a")),
                doubles: doubles.map(|doubles| spaces.all.all_elements(&doubles, "ij|ab")),
            }
        }

        /// The index of an occupied orbital, `None` for an empty one.
        fn occupied(&self, ([occupied, empty], spin): SpinOrbital) -> Option<usize> {
            occupied.filter(|_| empty.is_none() || spin == Spin::Alpha)
        }

        /// The index of an empty orbital, `None` for an occupied one.
        fn empty(&self, ([occupied, empty], spin): SpinOrbital) -> Option<usize> {
            empty.filter(|_| occupied.is_none() || spin == Spin::Beta)
        }

        fn single(&self, i: SpinOrbital, a: SpinOrbital) -> f64 {
            match (self.occupied(i), self.empty(a)) {
                (Some(p), Some(q)) if i.1 == a.1 => self.singles[i.1 as usize][p + self.n[0] * q],
                _ => 0.0,
            }
        }

        fn double(&self, i: SpinOrbital, j: SpinOrbital, a: SpinOrbital, b: SpinOrbital) -> f64 {
            // Spin up first in both pairs.
            if (i.1, j.1) == (Spin::Beta, Spin::Alpha) {
                return -self.double(j, i, a, b);
            }
            if (a.1, b.1) == (Spin::Beta, Spin::Alpha) {
                return -self.double(i, j, b, a);
            }
            let Some(index) = SPIN_PAIRS.iter().position(|&pair| pair == [i.1, j.1]) else {
                unreachable!("spin up comes first");
            };
            match (self.occupied(i), self.occupied(j), self.empty(a), self.empty(b)) {
                (Some(p), Some(q), Some(r), Some(s)) if [i.1, j.1] == [a.1, b.1] => {
                    let [n_occupied, n_empty] = self.n;
                    self.doubles[index][p + n_occupied * (q + n_occupied * (r + n_empty * s))]
                }
                _ => 0.0,
            }
        }

        /// The largest coefficient of a determinant in `S₊ T|0⟩ = [S₊, T]|0⟩`, with
        /// `S₊ = Σ_p a†_p a_p̄` over all orbitals.
        fn largest_raised(&self) -> f64 {
            use Spin::{
                Alpha,
                Beta,
            };
            let all = &self.orbitals;
            let mut largest = 0.0_f64;
            let spin_orbitals: Vec<SpinOrbital> = all.iter().flat_map(|&p| [(p, Alpha), (p, Beta)]).collect();
            // S₊ replaces a created spin-down orbital by spin up, or an annihilated spin-up orbital
            // by spin down with the opposite sign, or removes the excitation x → x̄.
            for &i in all {
                for &a in all {
                    let is_excitation = self.occupied((i, Beta)).is_some() && self.empty((a, Alpha)).is_some();
                    if !is_excitation {
                        continue;
                    }
                    let mut raised = self.single((i, Beta), (a, Beta)) - self.single((i, Alpha), (a, Alpha));
                    for &x in all {
                        raised += self.double((i, Beta), (x, Alpha), (a, Alpha), (x, Beta));
                    }
                    largest = largest.max(raised.abs());
                }
            }
            let select = |index: &dyn Fn(SpinOrbital) -> Option<usize>| -> Vec<SpinOrbital> {
                spin_orbitals.iter().copied().filter(|&p| index(p).is_some()).collect()
            };
            let (occupied, empty) = (select(&|p| self.occupied(p)), select(&|p| self.empty(p)));
            for &i in &occupied {
                for &j in &occupied {
                    for &a in &empty {
                        for &b in &empty {
                            let mut raised = 0.0;
                            if a.1 == Alpha {
                                raised += self.double(i, j, (a.0, Beta), b);
                            }
                            if b.1 == Alpha {
                                raised += self.double(i, j, a, (b.0, Beta));
                            }
                            if i.1 == Beta {
                                raised -= self.double((i.0, Alpha), j, a, b);
                            }
                            if j.1 == Beta {
                                raised -= self.double(i, (j.0, Alpha), a, b);
                            }
                            largest = largest.max(raised.abs());
                        }
                    }
                }
            }
            largest
        }
    }

    fn scalar_product(a: &RestrictedOpenAmplitudes<'_>, b: &RestrictedOpenAmplitudes<'_>) -> f64 {
        let blocks = a.blocks().into_iter().zip(b.blocks());
        blocks
            .map(|((weight, a), (_, b))| weight * a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>())
            .sum()
    }

    /// Without symmetry, and with 2 and 4 irreps, of which some lack a kind of orbitals.
    const CASES: [Irreps; 10] = [
        &[("a", [2, 1, 3])],
        &[("a", [3, 2, 2])],
        &[("a", [1, 3, 2])],
        &[("a", [2, 0, 3])],
        &[("a", [0, 2, 2])],
        &[("a", [2, 1, 0])],
        &[("a′", [2, 1, 2]), ("a″", [1, 1, 1])],
        &[("a′", [2, 0, 1]), ("a″", [0, 2, 2])],
        &[("σ", [2, 1, 1]), ("δy", [0, 0, 1]), ("πx", [1, 0, 2]), ("πy", [0, 1, 1])],
        &[("σ", [0, 1, 0]), ("δy", [1, 0, 0]), ("πx", [1, 0, 1]), ("πy", [1, 1, 1])],
    ];

    /// The amplitudes for the excitations that each spin has, not restricted.
    fn unrestricted<'a>(
        spaces: &OpenShellSpaces<'a>,
        singles: &[BlockTensor; 2],
        doubles: &[BlockTensor; 3],
    ) -> RestrictedOpenAmplitudes<'a> {
        let part = |spins: &[Spin], source: &BlockTensor| {
            spaces
                .tensor_of_spins(spins, |irreps, target| {
                    let source = source.sub_block(irreps);
                    let start = position(target.skipped, &source.strides);
                    let source = (&source.values[start..], source.strides.as_slice());
                    add_elements(target.dims, (target.values, target.strides), 1.0, source);
                })
                .unwrap()
        };
        RestrictedOpenAmplitudes {
            singles: [ALPHA, 1].map(|s| part(&[Spin::BOTH[s]], &singles[s])),
            doubles: [ALPHA, OPPOSITE, BETA].map(|index| part(&SPIN_PAIRS[index], &doubles[index])),
            budget: spaces.budget(),
            threads: spaces.all.threads,
        }
    }

    #[test]
    fn test_projected_amplitudes_have_no_raised_part() {
        let (budget, threads) = (MemoryBudget::unlimited(), Threads::serial());
        for irreps in CASES {
            let spaces = spaces(irreps, &budget, &threads);
            let (singles, doubles) = irregular(&spaces, 0.7);
            let raised = |t| Excitations::new(irreps, &spaces, &t).largest_raised();
            let count = |kind: usize| irreps.iter().map(|(_, n)| n[kind]).sum::<usize>();
            let is_restricted = count(0) == 0 || count(2) == 0;
            assert!(
                is_restricted || raised(unrestricted(&spaces, &singles, &doubles)) > 0.01,
                "{irreps:?}"
            );
            let largest = raised(project(&spaces, &singles, &doubles).unwrap());
            assert!(largest < 1e-14, "{irreps:?}: {largest:e}");
        }
    }

    #[test]
    fn test_projection_is_orthogonal() {
        let (budget, threads) = (MemoryBudget::unlimited(), Threads::serial());
        for irreps in CASES {
            let spaces = spaces(irreps, &budget, &threads);
            let (singles, doubles) = irregular(&spaces, 0.7);
            let projected = project(&spaces, &singles, &doubles).unwrap();
            // t − P t has no part in the space of all P u.
            let mut removed = unrestricted(&spaces, &singles, &doubles);
            removed.add_scaled(-1.0, &projected);
            let (singles, doubles) = irregular(&spaces, 2.3);
            let other = project(&spaces, &singles, &doubles).unwrap();
            assert_approx_eq!(abs => scalar_product(&removed, &other), 0.0, 1e-13, "{irreps:?}");
            // P P t = P t
            let (singles, doubles) = spaces.with_zeros(&projected).unwrap();
            let twice = project(&spaces, &singles, &doubles).unwrap();
            for ((_, twice), (_, once)) in twice.blocks().into_iter().zip(projected.blocks()) {
                assert_approx_eq!(abs iter => twice, once, 1e-14, "{irreps:?}");
            }
        }
    }
}
