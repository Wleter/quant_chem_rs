//! The sums over pairs of empty orbitals, the largest ones in the equations.

use std::ops::Range;

use qc_matrix::Matrix;
use qc_orbital_integrals::{
    BlockSource,
    EriSource,
    HalfTransformed,
    OrbitalSet,
    TransformedVectors,
};
use qc_parallel::Threads;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
    add_block_contraction,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::block_ladder::{
    BlockPairIntegrals,
    Orbital,
    OrderedPairs,
    PairSpace,
    PairSums,
    for_each_factor_pair,
    for_each_pair,
    matrix_positions,
};
use crate::spin_tensor::{
    SpinSum,
    SpinTensor,
};

/// Least number of parts in which exact integrals are computed.
///
/// A part has pairs of orbitals `d ≤ b`, and is computed for a rectangle that contains them. More
/// parts have less superfluous pairs in memory, but each goes through the integrals over basis
/// functions once.
pub(crate) const MIN_PARTS: usize = 3;

/// What the memory is used for, in error messages.
pub(crate) const PURPOSE: &str = "integrals over four empty orbitals";
pub(crate) const SUM_PURPOSE: &str = "sum over pairs of empty orbitals";

/// How a quantity changes if the two orbitals of a pair are exchanged.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Exchange {
    Symmetric,
    Antisymmetric,
}

impl Exchange {
    pub(crate) fn sign(self) -> f64 {
        match self {
            Self::Symmetric => 1.0,
            Self::Antisymmetric => -1.0,
        }
    }

    /// Returns the first orbital `p` of the pairs `pq` that are stored: those with `p ≥ q`, or `p >
    /// q` if exchanging the two changes the sign.
    pub(crate) fn first(self, q: usize) -> usize {
        match self {
            Self::Symmetric => q,
            Self::Antisymmetric => q + 1,
        }
    }

    /// Returns the number of stored pairs of `n` orbitals.
    pub(crate) fn n_pairs(self, n: usize) -> usize {
        match self {
            Self::Symmetric => n * (n + 1) / 2,
            Self::Antisymmetric => n * n.saturating_sub(1) / 2,
        }
    }

    /// Returns the positions of the pairs `pq` of `n` orbitals with the given `q`. They are one
    /// after the other in the order of `p`.
    pub(crate) fn positions(self, n: usize, q: usize) -> Range<usize> {
        self.n_before(n, q)..self.n_before(n, q + 1)
    }

    /// Returns the number of pairs of `n` orbitals whose second orbital comes before `q`, which can
    /// be `n`.
    fn n_before(self, n: usize, q: usize) -> usize {
        // The pairs of the orbitals from q on are those of n − q orbitals.
        self.n_pairs(n) - self.n_pairs(n - q)
    }
}

/// Returns a pair in both orders, or once if both orbitals are the same.
pub(crate) fn both_orders<T: Copy + PartialEq>(p: T, q: T) -> impl Iterator<Item = (T, T)> {
    [(p, q), (q, p)].into_iter().take(if p == q { 1 } else { 2 })
}

/// Computes `(ac|bd)` for all pairs `b ≥ d` of the orbitals `ket`, with `a` and `c` from each set
/// of `bras`, from integrals over the basis functions.
///
/// `add` is called with the index of the set, `b`, `d` and the matrix of the integrals, whose
/// element in row `a` and column `c` is `(ac|bd)`. It is not called for sets without orbitals.
///
/// Exact integrals are computed for a third of the orbitals `d` at a time, those from vectors for
/// all of them. If the half-transformed integrals don't fit in `budget`, it is done for fewer
/// orbitals at a time.
pub(crate) fn for_each_plain_pair(
    eri: EriSource<'_>,
    ket: &Matrix,
    bras: &[&Matrix],
    budget: &MemoryBudget,
    mut add: impl FnMut(usize, usize, usize, &[f64]),
) -> Result<(), MemoryError> {
    let n = ket.ncols();
    let max_bra = bras.iter().map(|bra| bra.ncols() * bra.ncols()).max().unwrap_or(0);
    if n * max_bra == 0 {
        return Ok(());
    }
    // The numbers needed for any part and for each of its orbitals d: the half-transformed and the
    // finished integrals. Vectors are also transformed for the pair ac, and need twice the memory
    // while they are transformed for bd.
    let size = HalfTransformed::size(eri);
    let (fixed, per_orbital, max_part) = match eri {
        EriSource::Exact(_) => (0, n * size + max_bra, n.div_ceil(MIN_PARTS)),
        EriSource::Factorized(_) => (max_bra * size, 2 * n * size + max_bra, n),
    };
    let mut start = 0;
    while start < n {
        let free = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
        let part = (free.saturating_sub(fixed) / per_orbital).clamp(1, max_part);
        let part = part.min(n - start);
        let (mut matrices, _reservation) = budget.filled_vec(max_bra * part, 0.0, PURPOSE)?;
        // (ac|bd) = (ac|db) for these d and b ≥ d.
        let d = ket.columns(start..start + part).to_owned();
        let b = ket.columns(start..n).to_owned();
        let half = HalfTransformed::new(eri, [&d, &b], budget)?;
        for (index, bra) in bras.iter().enumerate().filter(|(_, bra)| bra.ncols() > 0) {
            let n_bra = bra.ncols() * bra.ncols();
            let integrals = half.with_bra([bra, bra], budget)?;
            for b in 0..n - start {
                let n_d = part.min(b + 1);
                let matrices = &mut matrices[..n_bra * n_d];
                integrals.compute(part * b..part * b + n_d, matrices);
                for (d, matrix) in matrices.chunks_exact(n_bra).enumerate() {
                    add(index, start + b, start + d, matrix);
                }
            }
        }
        start += part;
    }
    Ok(())
}

/// The integrals `⟨ab‖ef⟩` over four empty orbitals of open shells, for the sum
/// `½ Σ_ef τ_ij^ef ⟨ab‖ef⟩` over spin orbitals.
///
/// - For two electrons of the same spin, `⟨ab‖ef⟩ = (ae|bf) − (af|be)` is stored for the pairs `a >
///   b` and `e > f`, a quarter of all elements.
/// - For different spins, `⟨ab‖ef⟩ = (ae|bf)` with `a`, `e` of spin up and `b`, `f` of spin down
///   has no such symmetry and is stored completely. The other orders of the spins give the same
///   integrals.
///
/// Both separate by the product of the irreps of `a` and `b`, which is that of `e` and `f` too.
///
/// Complex orbitals with different coefficients for `m` and `−m` need as many integrals, because
/// all of these are equal to their complex conjugates.
#[derive(Debug)]
pub(crate) struct OpenShellLadder {
    /// The integrals for two electrons with spin up and for two with spin down.
    same_spin: [SameSpinIntegrals; 2],
    opposite_spin: OppositeSpinIntegrals,
}

/// The integrals `(ae|bf) − (af|be)` over the empty orbitals of one spin.
#[derive(Debug)]
struct SameSpinIntegrals {
    integrals: BlockPairIntegrals,
    /// The order of the pairs of empty orbitals in the amplitudes.
    columns: OrderedPairs,
}

impl SameSpinIntegrals {
    fn zeros(empty: &IndexSpace, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        Ok(Self {
            integrals: BlockPairIntegrals::zeros(Exchange::Antisymmetric, empty, budget)?,
            columns: OrderedPairs::new([empty, empty]),
        })
    }

    /// Adds a part of `Σ_{e>f} τ_ij^ef ⟨ab‖ef⟩` to `target`, a block of a [`SpinSum`] with `ij` as
    /// rows and `ab` as columns, from which [`SpinSum::finish`] makes all of it: half of it for the
    /// pairs `i > j`, for `ab` in both orders.
    fn add_to(
        &self,
        target: &mut BlockTensor,
        tau: &BlockTensor,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<(), MemoryError> {
        let occupied = tau.spaces().next().expect("the amplitudes have four indices");
        let ordered = OrderedPairs::new([occupied, occupied]);
        let stored = PairSpace::new(Exchange::Antisymmetric, occupied);
        let rows = |product| {
            let mut sums = PairSums::new(1);
            for (i, j) in stored.pairs(product) {
                let ij = ordered.position(i, j);
                // Without the first factor 1/2, ef and fe would both be summed.
                sums.push(&[(0, ij, 0.5)], &[(0, ij, 0.5)]);
            }
            sums
        };
        let (targets, taus) = (std::slice::from_mut(target), std::slice::from_ref(tau));
        self.integrals
            .add_sums(&self.columns, rows, |_, _| true, (targets, taus), budget, threads)
    }
}

/// The integrals `(ae|bf)` with `a`, `e` of spin up and `b`, `f` of spin down, `(eā|fb̄)` for
/// complex orbitals.
#[derive(Debug)]
struct OppositeSpinIntegrals {
    /// The empty orbitals of spin up and of spin down.
    empty: [IndexSpace; 2],
    /// The order of the pairs `ab`, and also `ef`.
    pairs: OrderedPairs,
    /// The integrals in the order `ef|ab`, the conjugates of `a` and `b` as columns.
    values: BlockTensor,
}

impl OppositeSpinIntegrals {
    fn zeros(empty: [&IndexSpace; 2], budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let pairs = OrderedPairs::new(empty);
        let conjugates = empty.map(IndexSpace::inverse);
        let empty = empty.map(IndexSpace::clone);
        Ok(Self {
            values: BlockTensor::zeros(&empty, &conjugates, budget, PURPOSE)?,
            pairs,
            empty,
        })
    }

    /// Stores the integrals `(eā|fb̄)` for one pair `fb` and the irreps of `e` and `a`, which are
    /// the elements of `matrix` in row `e` and column `a`. For real orbitals they are `(ae|bf)`.
    fn set(&mut self, f: Orbital, b: Orbital, [e_irrep, a_irrep]: [usize; 2], matrix: &[f64]) {
        let [irreps_alpha, irreps_beta] = self.empty.each_ref().map(IndexSpace::blocks);
        let (irrep_e, n_e) = irreps_alpha[e_irrep];
        let (range, n_pairs) = matrix_positions(&self.values, irrep_e * irreps_beta[f.0].0);
        let first_e = self.pairs.position((e_irrep, 0), f);
        let first_a = self.pairs.position((a_irrep, 0), b);
        let values = &mut self.values.as_mut_slice()[range];
        for (a, column) in matrix.chunks_exact(n_e).enumerate() {
            values[n_pairs * (first_a + a) + first_e..][..n_e].copy_from_slice(column);
        }
    }
}

impl OpenShellLadder {
    /// Computes the integrals over the `empty` orbitals of spin up and of spin down, which have to
    /// be [arranged](BlockSource::arranged), from the integrals `eri`.
    ///
    /// If the memory for intermediate quantities doesn't fit in `budget` beside the result, the
    /// integrals are computed in more parts, which takes longer.
    pub(crate) fn new(
        eri: BlockSource<'_>,
        empty: [&OrbitalSet; 2],
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let [alpha, beta] = empty;
        let spaces = empty.map(|set| IndexSpace::from_irreps(&set.irreps));
        let mut ladder = Self::zeros(spaces.each_ref(), budget)?;
        for_each_pair(eri, alpha, &[alpha], budget, threads, |_, b, d, ac, matrix| {
            ladder.same_spin[0].integrals.add(b, d, ac, matrix);
        })?;
        // The integrals with b and d of spin down share the transformation of this pair.
        for_each_pair(eri, beta, &[alpha, beta], budget, threads, |spin, b, d, ac, matrix| {
            ladder.add_with_beta(spin, b, d, ac, matrix);
        })?;
        Ok(ladder)
    }

    /// Computes the integrals from the [vectors](crate::block_ladder::conjugate_pair_vectors) for all pairs of empty
    /// orbitals of spin up and of spin down, given with the spaces of these orbitals. See
    /// [`new`](Self::new) for the memory.
    pub(crate) fn from_vectors(
        vectors: [(&TransformedVectors, &IndexSpace); 2],
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let [alpha, beta] = vectors;
        let mut ladder = Self::zeros([alpha.1, beta.1], budget)?;
        for_each_factor_pair(alpha, &[alpha], budget, threads, |_, b, d, ac, matrix| {
            ladder.same_spin[0].integrals.add(b, d, ac, matrix);
        })?;
        for_each_factor_pair(beta, &[alpha, beta], budget, threads, |spin, b, d, ac, matrix| {
            ladder.add_with_beta(spin, b, d, ac, matrix);
        })?;
        Ok(ladder)
    }

    fn zeros(empty: [&IndexSpace; 2], budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let [alpha, beta] = empty;
        Ok(Self {
            opposite_spin: OppositeSpinIntegrals::zeros(empty, budget)?,
            same_spin: [
                SameSpinIntegrals::zeros(alpha, budget)?,
                SameSpinIntegrals::zeros(beta, budget)?,
            ],
        })
    }

    /// Adds the integrals `(ac̄|bd̄)` for `b` and `d` of spin down, and `a` and `c` of spin up for
    /// `spin = 0` or down for `spin = 1`.
    fn add_with_beta(&mut self, spin: usize, b: Orbital, d: Orbital, ac: [usize; 2], matrix: &[f64]) {
        if spin == 0 {
            self.opposite_spin.set(b, d, ac, matrix);
        } else {
            self.same_spin[1].integrals.add(b, d, ac, matrix);
        }
    }

    /// Adds `½ Σ_ef τ_ij^ef ⟨ab‖ef⟩`, summed over both spins of `e` and `f`, to `target`. Both
    /// tensors have the indices in the order `ijab`.
    pub(crate) fn add_to(
        &self,
        target: &mut SpinSum<'_>,
        tau: &SpinTensor,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<(), MemoryError> {
        for (target, tau) in target.blocks_mut().iter_mut().zip(&tau.blocks) {
            assert_eq!(target.spins, tau.spins, "the sum and the amplitudes have different indices");
            if tau.spins[0] == tau.spins[1] {
                self.same_spin[tau.spins[0] as usize].add_to(&mut target.tensor, &tau.tensor, budget, threads)?;
            } else {
                // The spins αβ and βα of ef give the same term, which cancels the factor 1/2.
                add_block_contraction(
                    target.tensor.labelled_mut("ijab"),
                    1.0,
                    tau.tensor.labelled("ijef"),
                    self.opposite_spin.values.labelled("efab"),
                    budget,
                    threads,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use qc_integral::{
        EriFactors,
        EriTensor,
    };
    use qc_orbital_integrals::CorrelatedOrbitals;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::equations::tests::{
        basis,
        orbital_set,
    };
    use crate::integrals::tests::antisymmetrized;
    use crate::spatial_blocks::tests::{
        for_each_linear_molecule,
        for_each_symmetry,
    };
    use crate::spin_tensor::tests::{
        irregular,
        without_symmetry,
    };

    /// Irregular orbitals over the functions of [`basis`].
    fn orbitals(n: usize, seed: f64) -> Matrix {
        Matrix::from_fn(5, n, |i, p| (seed + 1.3 * i as f64 + 2.9 * p as f64).sin())
    }

    #[test]
    fn test_open_shell_sum_vs_plain_contraction() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        // Numbers of occupied and empty orbitals with spin up and down.
        for (occupied, empty) in [
            ([3, 2], [2, 3]),
            ([2, 1], [4, 5]),
            ([2, 3], [5, 3]),
            ([1, 1], [1, 1]),
            ([2, 0], [3, 5]),
            ([2, 2], [0, 3]),
            ([2, 2], [3, 0]),
        ] {
            let spaces = without_symmetry(occupied, empty);
            let orbitals = [0, 1].map(|spin| CorrelatedOrbitals {
                occupied: orbital_set(orbitals(occupied[spin], 2.1), vec![0.0; occupied[spin]]),
                empty: orbital_set(orbitals(empty[spin], 0.8 + 0.9 * spin as f64), vec![0.0; empty[spin]]),
            });
            let [alpha, beta] = &orbitals;
            let tau = irregular("ijab", &spaces, 1.8);
            let other_term = irregular("ijab", &spaces, 0.4);

            let mut computed = SpinSum::new("ijab", &spaces, &budget, &threads).unwrap();
            computed.add("", 1.0, &other_term, "ijab");
            let ladder =
                OpenShellLadder::new((&eri).into(), [&alpha.empty, &beta.empty], &budget, &Threads::serial()).unwrap();
            ladder.add_to(&mut computed, &tau, &budget, &threads).unwrap();

            let mut expected = SpinSum::new("ijab", &spaces, &budget, &threads).unwrap();
            expected.add("", 1.0, &other_term, "ijab");
            let integrals = antisymmetrized("efab", (&eri).into(), [alpha, beta], &spaces);
            expected.add_product("", 0.5, (&tau, "ijef"), (&integrals, "efab")).unwrap();

            for (computed, expected) in computed.finish().blocks.iter().zip(&expected.finish().blocks) {
                let case = format!("{occupied:?} {empty:?} {:?}", computed.spins);
                let [computed, expected] = [computed, expected].map(|block| block.tensor.as_slice());
                assert_approx_eq!(abs iter => computed, expected, 1e-12, "{case}");
            }
        }
    }

    #[test]
    fn test_open_shell_integrals_in_parts() {
        let basis = basis();
        let unlimited = MemoryBudget::unlimited();
        let eri = EriTensor::compute(&basis, 0.0, &unlimited).unwrap();
        let factors = EriFactors::cholesky(&basis, 1e-8, &unlimited).unwrap();
        let (alpha, beta) = (
            orbital_set(orbitals(4, 0.8), vec![0.0; 4]),
            orbital_set(orbitals(5, 1.7), vec![0.0; 5]),
        );
        let n_vectors = factors.n_vectors();
        // 6² and 10² numbers for the same spin and 20² for different ones. The most memory is
        // needed beside them for b and f of spin down, as for the closed shell with 5 orbitals.
        let stored = 6 * 6 + 10 * 10 + 20 * 20;
        for (source, least) in [
            (BlockSource::from(&eri), stored + 5 * 15 + 5 * 5),
            (BlockSource::from(&factors), stored + (5 + 25) * n_vectors + 5 * 5),
        ] {
            let expected = OpenShellLadder::new(source, [&alpha, &beta], &unlimited, &Threads::serial()).unwrap();
            assert!(
                OpenShellLadder::new(source, [&alpha, &beta], &MemoryBudget::new(8 * least - 1), &Threads::serial())
                    .is_err()
            );
            for numbers in (least..2 * least).step_by(20) {
                let budget = MemoryBudget::new(8 * numbers);
                let ladder = OpenShellLadder::new(source, [&alpha, &beta], &budget, &Threads::serial()).unwrap();
                assert_eq!(budget.used(), 8 * stored);
                compare(&ladder, &expected, 1e-13, &format!("{numbers} numbers"));
            }
        }
    }
    /// Compares all stored integrals.
    fn compare(computed: &OpenShellLadder, expected: &OpenShellLadder, tolerance: f64, case: &str) {
        let blocks = |ladder: &OpenShellLadder| {
            let [alpha, beta] = &ladder.same_spin;
            [
                alpha.integrals.as_slice().to_vec(),
                beta.integrals.as_slice().to_vec(),
                ladder.opposite_spin.values.as_slice().to_vec(),
            ]
        };
        for (computed, expected) in blocks(computed).iter().zip(&blocks(expected)) {
            assert_approx_eq!(abs iter => computed, expected, tolerance, "{case}");
        }
    }

    #[test]
    fn test_integrals_in_blocks_in_parts() {
        let unlimited = MemoryBudget::unlimited();
        let check = |name: &str, sources: [BlockSource<'_>; 2], [empty, beta]: [&OrbitalSet; 2]| {
            for eri in sources {
                let expected = OpenShellLadder::new(eri, [empty, beta], &unlimited, &Threads::serial()).unwrap();
                let stored = expected
                    .same_spin
                    .iter()
                    .map(|ladder| ladder.integrals.as_slice().len())
                    .sum::<usize>()
                    + expected.opposite_spin.values.as_slice().len();
                // From too little memory to that for the largest parts. All vectors have to fit,
                // which are many more numbers than the integrals for so few orbitals.
                let [mut n_failed, mut n_computed] = [0; 2];
                for numbers in (stored..30 * stored).step_by(stored / 4 + 1) {
                    let budget = MemoryBudget::new(8 * numbers);
                    let Ok(ladder) = OpenShellLadder::new(eri, [empty, beta], &budget, &Threads::serial()) else {
                        n_failed += 1;
                        continue;
                    };
                    assert_eq!(budget.used(), 8 * stored);
                    compare(&ladder, &expected, 1e-12, &format!("{name}, {numbers} numbers"));
                    n_computed += 1;
                }
                assert!(
                    n_failed > 0 && n_computed > 0,
                    "{name}: {n_failed} failed, {n_computed} computed"
                );
            }
        };
        // Other orbitals for spin down, with other numbers in each irrep.
        let some = |set: &OrbitalSet| set.select(&(0..set.len()).filter(|p| p % 3 != 0).collect::<Vec<_>>());
        for_each_symmetry(|name, [blocks, _, factors], CorrelatedOrbitals { empty, .. }| {
            check(name, [blocks, factors], [empty, &some(empty)]);
        });
        for_each_linear_molecule(|name, [axial, _, factors], CorrelatedOrbitals { empty, .. }| {
            let empty = axial.arranged(empty);
            check(name, [axial, factors], [&empty, &empty]);
            // Without the conjugates of some orbitals.
            assert!(!some(&empty).is_self_conjugate());
            check(name, [axial, factors], [&empty, &some(&empty)]);
            check(name, [axial, factors], [&some(&empty), &empty]);
        });
    }
}
