//! The restriction of amplitudes to those that keep the spin, `S₊ T|0⟩ = 0`.

use crate::equations::Amplitudes;

/// Replaces `amplitudes` by the closest ones with `S₊ T|0⟩ = 0`, where the distance counts every
/// distinct amplitude once.
///
/// The first `n_closed` occupied orbitals of spin up are closed, and the empty orbitals of spin
/// down start with the open ones.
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
/// In each group the closest amplitudes follow from a least-squares fit. All others are not
/// restricted.
pub(super) fn project(amplitudes: &mut Amplitudes<'_>, n_closed: usize) {
    let [t_alpha, t_beta] = &mut amplitudes.singles.blocks[..] else {
        unreachable!("single excitations have two blocks of spins");
    };
    let [same_alpha, opposite, same_beta] = &mut amplitudes.doubles.blocks[..] else {
        unreachable!("double excitations have three blocks of spins");
    };
    let (n_alpha, n_empty) = (t_alpha.dims[0], t_alpha.dims[1]);
    let n_open = n_alpha - n_closed;
    let n_empty_beta = n_open + n_empty;
    assert_eq!(t_beta.dims, [n_closed, n_empty_beta], "the orbitals of both spins differ");

    // Positions of the elements. Open orbitals `x` count from 0, those empty for spin down follow
    // them.
    let alpha = |i: usize, j: usize, a: usize, b: usize| i + n_alpha * (j + n_alpha * (a + n_empty * b));
    let beta = |i: usize, j: usize, a: usize, b: usize| i + n_closed * (j + n_closed * (a + n_empty_beta * b));
    let mixed = |i: usize, j: usize, a: usize, b: usize| i + n_alpha * (j + n_closed * (a + n_empty * b));
    let (same_alpha, opposite, same_beta) = (&mut same_alpha.values, &mut opposite.values, &mut same_beta.values);

    for a in 0..n_empty {
        for i in 0..n_closed {
            let (up, down) = (i + n_alpha * a, i + n_closed * (n_open + a));
            let through_open = |x: usize| mixed(n_closed + x, i, a, x);
            let sum: f64 = (0..n_open).map(|x| opposite[through_open(x)]).sum();
            let correction = (t_beta.values[down] - t_alpha.values[up] - sum) / (2 + n_open) as f64;
            t_alpha.values[up] += correction;
            t_beta.values[down] -= correction;
            for x in 0..n_open {
                opposite[through_open(x)] += correction;
            }
        }
    }

    for b in 0..n_empty {
        for a in b..n_empty {
            let (a_beta, b_beta) = (n_open + a, n_open + b);
            for j in 0..n_closed {
                for i in j..n_closed {
                    // The elements that are equal come first, then those with one pair exchanged.
                    let [ijab, jiba, jiab, ijba] = [
                        mixed(i, j, a, b_beta),
                        mixed(j, i, b, a_beta),
                        mixed(j, i, a, b_beta),
                        mixed(i, j, b, a_beta),
                    ];
                    let direct = opposite[ijab] + opposite[jiba];
                    let exchanged = opposite[jiab] + opposite[ijba];
                    let symmetric = 0.25 * (direct + exchanged);
                    let same_spin = same_alpha[alpha(i, j, a, b)] + same_beta[beta(i, j, a_beta, b_beta)];
                    // The same-spin amplitudes are twice the antisymmetric part.
                    let antisymmetric = (same_spin + 0.5 * (direct - exchanged)) / 6.0;
                    opposite[ijab] = symmetric + antisymmetric;
                    opposite[jiba] = symmetric + antisymmetric;
                    opposite[jiab] = symmetric - antisymmetric;
                    opposite[ijba] = symmetric - antisymmetric;
                    set_antisymmetric(same_alpha, alpha, [i, j, a, b], 2.0 * antisymmetric);
                    set_antisymmetric(same_beta, beta, [i, j, a_beta, b_beta], 2.0 * antisymmetric);
                }
                for x in n_closed..n_alpha {
                    let [ab, ba] = [mixed(x, j, a, b_beta), mixed(x, j, b, a_beta)];
                    let antisymmetric = restrict(opposite, [ab, ba], same_alpha[alpha(x, j, a, b)]);
                    set_antisymmetric(same_alpha, alpha, [x, j, a, b], antisymmetric);
                }
            }
        }
    }
    for y in 0..n_open {
        for a in 0..n_empty {
            let a_beta = n_open + a;
            for j in 0..n_closed {
                for i in j..n_closed {
                    let [ij, ji] = [mixed(i, j, a, y), mixed(j, i, a, y)];
                    let antisymmetric = restrict(opposite, [ij, ji], same_beta[beta(i, j, a_beta, y)]);
                    set_antisymmetric(same_beta, beta, [i, j, a_beta, y], antisymmetric);
                }
            }
        }
    }
}

/// Changes `same_spin` and the elements of `opposite` at the positions `p` and `q` as little as
/// possible so that `same_spin = opposite[p] − opposite[q]`, and returns the new `same_spin`.
///
/// If `p` and `q` are the same, `same_spin` must be zero, and nothing changes.
fn restrict(opposite: &mut [f64], [p, q]: [usize; 2], same_spin: f64) -> f64 {
    let correction = (same_spin - (opposite[p] - opposite[q])) / 3.0;
    opposite[p] += correction;
    opposite[q] -= correction;
    same_spin - correction
}

/// Sets the element `ijab` to `value` and those with one or both pairs exchanged accordingly.
/// `value` must be zero for `i = j` or `a = b`.
fn set_antisymmetric(
    values: &mut [f64],
    position: impl Fn(usize, usize, usize, usize) -> usize,
    [i, j, a, b]: [usize; 4],
    value: f64,
) {
    values[position(i, j, a, b)] = value;
    values[position(j, i, b, a)] = value;
    if i != j && a != b {
        values[position(j, i, a, b)] = -value;
        values[position(i, j, b, a)] = -value;
    }
}

#[cfg(test)]
mod tests {
    use qc_iteration::DiisVector;
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::*;
    use crate::spin_tensor::tests::irregular;
    use crate::spin_tensor::{
        OrbitalCounts,
        Spin,
    };

    /// A group of spatial orbitals and an index in it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Orbital {
        Closed(usize),
        Open(usize),
        Empty(usize),
    }

    /// The numbers of closed, open and empty orbitals.
    type Numbers = [usize; 3];

    fn orbitals([n_closed, n_open, n_empty]: Numbers) -> Vec<Orbital> {
        let closed = (0..n_closed).map(Orbital::Closed);
        closed
            .chain((0..n_open).map(Orbital::Open))
            .chain((0..n_empty).map(Orbital::Empty))
            .collect()
    }

    fn amplitudes([n_closed, n_open, n_empty]: Numbers, seed: f64, budget: &MemoryBudget) -> Amplitudes<'_> {
        let counts = OrbitalCounts {
            occupied: [n_closed + n_open, n_closed],
            empty: [n_empty, n_open + n_empty],
        };
        Amplitudes {
            singles: irregular("ia", counts, seed),
            doubles: irregular("ijab", counts, 1.7 * seed),
            budget,
        }
    }

    type SpinOrbital = (Orbital, Spin);

    /// `T` as a function of spin orbitals, zero unless it excites occupied to empty ones.
    struct Excitations<'a> {
        numbers: Numbers,
        amplitudes: &'a Amplitudes<'a>,
    }

    impl Excitations<'_> {
        /// The index of an occupied orbital, `None` for an empty one.
        fn occupied(&self, (orbital, spin): SpinOrbital) -> Option<(usize, Spin)> {
            match orbital {
                Orbital::Closed(i) => Some((i, spin)),
                Orbital::Open(x) if spin == Spin::Alpha => Some((self.numbers[0] + x, spin)),
                _ => None,
            }
        }

        /// The index of an empty orbital, `None` for an occupied one.
        fn empty(&self, (orbital, spin): SpinOrbital) -> Option<(usize, Spin)> {
            match (orbital, spin) {
                (Orbital::Open(x), Spin::Beta) => Some((x, spin)),
                (Orbital::Empty(a), Spin::Alpha) => Some((a, spin)),
                (Orbital::Empty(a), Spin::Beta) => Some((self.numbers[1] + a, spin)),
                _ => None,
            }
        }

        fn single(&self, i: SpinOrbital, a: SpinOrbital) -> f64 {
            match (self.occupied(i), self.empty(a)) {
                (Some(i), Some(a)) => self.amplitudes.singles.element(&[i, a]),
                _ => 0.0,
            }
        }

        fn double(&self, i: SpinOrbital, j: SpinOrbital, a: SpinOrbital, b: SpinOrbital) -> f64 {
            match (self.occupied(i), self.occupied(j), self.empty(a), self.empty(b)) {
                (Some(i), Some(j), Some(a), Some(b)) => self.amplitudes.doubles.element(&[i, j, a, b]),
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
            let all = orbitals(self.numbers);
            let mut largest = 0.0_f64;
            let spin_orbitals: Vec<SpinOrbital> = all.iter().flat_map(|&p| [(p, Alpha), (p, Beta)]).collect();
            // S₊ replaces a created spin-down orbital by spin up, or an annihilated spin-up orbital
            // by spin down with the opposite sign, or removes the excitation x → x̄.
            for &i in &all {
                for &a in &all {
                    let occupied = self.occupied((i, Beta)).is_some() && self.empty((a, Alpha)).is_some();
                    if !occupied {
                        continue;
                    }
                    let mut raised = self.single((i, Beta), (a, Beta)) - self.single((i, Alpha), (a, Alpha));
                    for &x in &all {
                        raised += self.double((i, Beta), (x, Alpha), (a, Alpha), (x, Beta));
                    }
                    largest = largest.max(raised.abs());
                }
            }
            let occupied: Vec<SpinOrbital> = spin_orbitals
                .iter()
                .copied()
                .filter(|&p| self.occupied(p).is_some())
                .collect();
            let empty: Vec<SpinOrbital> = spin_orbitals.iter().copied().filter(|&p| self.empty(p).is_some()).collect();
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

    fn scalar_product(a: &Amplitudes<'_>, b: &Amplitudes<'_>) -> f64 {
        let blocks = a.blocks().into_iter().zip(b.blocks());
        blocks
            .map(|((weight, a), (_, b))| weight * a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>())
            .sum()
    }

    const CASES: [Numbers; 6] = [[2, 1, 3], [3, 2, 2], [1, 3, 2], [2, 0, 3], [0, 2, 2], [2, 1, 0]];

    #[test]
    fn test_projected_amplitudes_have_no_raised_part() {
        let budget = MemoryBudget::unlimited();
        for numbers in CASES {
            let mut t = amplitudes(numbers, 0.7, &budget);
            let raised = |t: &Amplitudes<'_>| Excitations { numbers, amplitudes: t }.largest_raised();
            let is_restricted = numbers[0] == 0 || numbers[2] == 0;
            assert!(is_restricted || raised(&t) > 0.01, "{numbers:?}");
            project(&mut t, numbers[0]);
            assert!(raised(&t) < 1e-15, "{numbers:?}: {:e}", raised(&t));
        }
    }

    #[test]
    fn test_projection_is_orthogonal() {
        let budget = MemoryBudget::unlimited();
        for numbers in CASES {
            let (t, mut u) = (amplitudes(numbers, 0.7, &budget), amplitudes(numbers, 2.3, &budget));
            let mut projected = t.try_clone().unwrap();
            project(&mut projected, numbers[0]);
            // t − P t has no part in the space of all P u.
            let mut removed = t;
            removed.add_scaled(-1.0, &projected);
            project(&mut u, numbers[0]);
            assert_approx_eq!(abs => scalar_product(&removed, &u), 0.0, 1e-15, "{numbers:?}");
            // P P t = P t
            let mut twice = projected.try_clone().unwrap();
            project(&mut twice, numbers[0]);
            for ((_, twice), (_, once)) in twice.blocks().into_iter().zip(projected.blocks()) {
                assert_approx_eq!(abs iter => twice, once, 1e-15, "{numbers:?}");
            }
        }
    }
}
