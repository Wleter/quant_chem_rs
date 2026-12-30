//! The sums over pairs of empty orbitals, the largest ones in the equations.

use std::ops::Range;

use qc_matrix::{
    Matrix,
    MatrixMut,
    MatrixRef,
};
use qc_orbital_integrals::{
    EriSource,
    HalfTransformed,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::spin_tensor::{
    SpinBlock,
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

    /// Returns the stored pairs `pq` of `n` orbitals in their order.
    pub(crate) fn pairs(self, n: usize) -> impl Iterator<Item = (usize, usize)> {
        (0..n).flat_map(move |q| (self.first(q)..n).map(move |p| (p, q)))
    }
}

/// The combinations `(ac|bd) + (ad|bc)` or `(ac|bd) − (ad|bc)` of integrals over empty orbitals of
/// one kind.
///
/// They are symmetric or antisymmetric in `ab` and in `cd`, so only the pairs of [`Exchange`] are
/// stored.
#[derive(Debug)]
struct PairIntegrals {
    exchange: Exchange,
    /// The number of empty orbitals.
    n_empty: usize,
    /// The matrix with the pairs `ab` as rows and `cd` as columns, or the other way round, since
    /// `(ac|bd) = (ca|db)`.
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

impl PairIntegrals {
    /// Returns zeros, to which the integrals are added by [`add`](Self::add).
    fn zeros(exchange: Exchange, n_empty: usize, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let n_pairs = exchange.n_pairs(n_empty);
        let (values, reservation) = budget.filled_vec(n_pairs * n_pairs, 0.0, PURPOSE)?;
        Ok(Self {
            exchange,
            n_empty,
            values,
            _reservation: reservation,
        })
    }

    /// Adds the integrals `(ac|bd)` for one pair `b ≥ d` to the combinations in which they occur.
    /// The element of `matrix` in row `a` and column `c` is `(ac|bd)`.
    fn add(&mut self, b: usize, d: usize, matrix: &[f64]) {
        let (n, exchange) = (self.n_empty, self.exchange);
        let n_pairs = exchange.n_pairs(n);
        // The elements a of a column of `matrix` belong to pairs ab with the same b.
        let mut add = |ab: Range<usize>, first: usize, cd: usize, column: usize, factor: f64| {
            let stored = &mut self.values[n_pairs * cd..][ab];
            for (value, integral) in stored.iter_mut().zip(&matrix[n * column + first..n * (column + 1)]) {
                *value += factor * integral;
            }
        };
        for (b, d) in both_orders(b, d) {
            let (ab, first) = (exchange.positions(n, b), exchange.first(b));
            // (ac|bd) in the combinations with ab and cd
            for (c, cd) in (exchange.first(d)..n).zip(exchange.positions(n, d)) {
                add(ab.clone(), first, cd, c, 1.0);
            }
            // and in those with ab and dc, where it is the second term.
            let last = if exchange.first(d) == d { d + 1 } else { d };
            for c in 0..last {
                let dc = exchange.positions(n, c).start + d - exchange.first(c);
                add(ab.clone(), first, dc, c, exchange.sign());
            }
        }
    }

    /// Returns the products of `packed` with the integrals, summed over the pairs `cd`. Both have
    /// `n_rows` rows, and all pairs `cd` or `ab` as columns.
    fn product(
        &self,
        packed: &[f64],
        n_rows: usize,
        budget: &MemoryBudget,
    ) -> Result<(Vec<f64>, MemoryReservation), MemoryError> {
        let n_pairs = self.exchange.n_pairs(self.n_empty);
        let (mut product, reservation) = budget.filled_vec(n_rows * n_pairs, 0.0, SUM_PURPOSE)?;
        MatrixMut::from_column_major_slice(&mut product, n_rows, n_pairs).add_product(
            1.0,
            MatrixRef::from_column_major_slice(packed, n_rows, n_pairs),
            MatrixRef::from_column_major_slice(&self.values, n_pairs, n_pairs),
        );
        Ok((product, reservation))
    }
}

/// Returns a pair in both orders, or once if both orbitals are the same.
pub(crate) fn both_orders<T: Copy + PartialEq>(p: T, q: T) -> impl Iterator<Item = (T, T)> {
    [(p, q), (q, p)].into_iter().take(if p == q { 1 } else { 2 })
}

/// Computes `(ac|bd)` for all pairs `b ≥ d` of the orbitals `ket`, with `a` and `c` from each set
/// of `bras`.
///
/// `add` is called with the index of the set, `b`, `d` and the matrix of the integrals, whose
/// element in row `a` and column `c` is `(ac|bd)`. It is not called for sets without orbitals.
///
/// Exact integrals are computed for a third of the orbitals `d` at a time, those from vectors for
/// all of them. If the half-transformed integrals don't fit in `budget`, it is done for fewer
/// orbitals at a time.
pub(crate) fn for_each_pair(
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
#[derive(Debug)]
pub(crate) struct OpenShellLadder {
    /// The integrals for two electrons with spin up and for two with spin down.
    same_spin: [PairIntegrals; 2],
    opposite_spin: OppositeSpinIntegrals,
}

/// The integrals `(ae|bf)` with `a`, `e` of spin up and `b`, `f` of spin down.
#[derive(Debug)]
struct OppositeSpinIntegrals {
    /// The numbers of empty orbitals with spin up and down.
    n_empty: [usize; 2],
    /// The symmetric matrix with the pairs `ef` as rows and `ab` as columns, where `e` and `a` run
    /// fastest.
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

impl OppositeSpinIntegrals {
    /// Stores the integrals `(ae|bf)` for one pair `b ≥ f` and for the pair in the other order. The
    /// element of `matrix` in row `a` and column `e` is `(ae|bf)`.
    fn set(&mut self, b: usize, f: usize, matrix: &[f64]) {
        let [n_alpha, n_beta] = self.n_empty;
        for (b, f) in both_orders(b, f) {
            // (ae|bf) = (ea|bf), so the columns of `matrix` are also those for fixed a.
            for (a, column) in matrix.chunks_exact(n_alpha).enumerate() {
                let ab = a + n_alpha * b;
                self.values[n_alpha * (f + n_beta * ab)..][..n_alpha].copy_from_slice(column);
            }
        }
    }
}

impl OpenShellLadder {
    /// Computes the integrals over the `empty` orbitals of spin up and of spin down from the
    /// integrals `eri` over the basis functions.
    ///
    /// If the memory for intermediate quantities doesn't fit in `budget` beside the result, the
    /// integrals are computed in more parts, which takes longer.
    pub(crate) fn new(eri: EriSource<'_>, empty: [&Matrix; 2], budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let [alpha, beta] = empty;
        let n_empty = empty.map(Matrix::ncols);
        let n_pairs = n_empty[0] * n_empty[1];
        let (values, reservation) = budget.filled_vec(n_pairs * n_pairs, 0.0, PURPOSE)?;
        let mut opposite_spin = OppositeSpinIntegrals {
            n_empty,
            values,
            _reservation: reservation,
        };
        let zeros = |n| PairIntegrals::zeros(Exchange::Antisymmetric, n, budget);
        let mut same_spin = [zeros(n_empty[0])?, zeros(n_empty[1])?];
        for_each_pair(eri, alpha, &[alpha], budget, |_, b, f, matrix| {
            same_spin[0].add(b, f, matrix);
        })?;
        // The integrals with b and f of spin down share the transformation of this pair.
        for_each_pair(eri, beta, &[alpha, beta], budget, |spin, b, f, matrix| match spin {
            0 => opposite_spin.set(b, f, matrix),
            _ => same_spin[1].add(b, f, matrix),
        })?;
        Ok(Self {
            same_spin,
            opposite_spin,
        })
    }

    /// Adds `½ Σ_ef τ_ij^ef ⟨ab‖ef⟩`, summed over both spins of `e` and `f`, to `target`. Both
    /// tensors have the indices in the order `ijab`.
    pub(crate) fn add_to(
        &self,
        target: &mut SpinSum<'_>,
        tau: &SpinTensor,
        budget: &MemoryBudget,
    ) -> Result<(), MemoryError> {
        for (target, tau) in target.blocks_mut().iter_mut().zip(&tau.blocks) {
            assert_eq!(
                (&target.spins, &target.dims),
                (&tau.spins, &tau.dims),
                "the sum and the amplitudes have different indices"
            );
            if tau.values.is_empty() {
                continue;
            }
            if tau.spins[0] == tau.spins[1] {
                let integrals = &self.same_spin[tau.spins[0] as usize];
                add_same_spin(integrals, target, tau, budget)?;
            } else {
                // The spins αβ and βα of ef give the same term, which cancels the factor 1/2.
                let [n_alpha, n_beta] = self.opposite_spin.n_empty;
                assert_eq!(tau.dims[2..], [n_alpha, n_beta], "the amplitudes are for other orbitals");
                let (n_ij, n_ab) = (tau.dims[0] * tau.dims[1], n_alpha * n_beta);
                MatrixMut::from_column_major_slice(&mut target.values, n_ij, n_ab).add_product(
                    1.0,
                    MatrixRef::from_column_major_slice(&tau.values, n_ij, n_ab),
                    MatrixRef::from_column_major_slice(&self.opposite_spin.values, n_ab, n_ab),
                );
            }
        }
        Ok(())
    }
}

/// Adds `Σ_{e>f} τ_ij^ef ⟨ab‖ef⟩` for electrons of the same spin to the block `target` of a
/// [`SpinSum`], for the pairs `i > j` and `a > b` only.
fn add_same_spin(
    integrals: &PairIntegrals,
    target: &mut SpinBlock,
    tau: &SpinBlock,
    budget: &MemoryBudget,
) -> Result<(), MemoryError> {
    let exchange = integrals.exchange;
    let (n_occupied, n_empty) = (tau.dims[0], tau.dims[2]);
    assert_eq!(n_empty, integrals.n_empty, "the amplitudes are for other orbitals");
    let (n_ij, n_ab) = (exchange.n_pairs(n_occupied), exchange.n_pairs(n_empty));
    if n_ij * n_ab == 0 {
        return Ok(());
    }
    let block = n_occupied * n_occupied;
    let (mut packed, _packed_reservation) = budget.filled_vec(n_ij * n_ab, 0.0, SUM_PURPOSE)?;
    for ((e, f), packed) in exchange.pairs(n_empty).zip(packed.chunks_exact_mut(n_ij)) {
        let tau = &tau.values[block * (e + n_empty * f)..][..block];
        for ((i, j), value) in exchange.pairs(n_occupied).zip(packed) {
            *value = tau[i + n_occupied * j];
        }
    }
    let (product, _product_reservation) = integrals.product(&packed, n_ij, budget)?;
    for ((a, b), product) in exchange.pairs(n_empty).zip(product.chunks_exact(n_ij)) {
        let target = &mut target.values[block * (a + n_empty * b)..][..block];
        for ((i, j), value) in exchange.pairs(n_occupied).zip(product) {
            target[i + n_occupied * j] += value;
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
    use qc_orbital_integrals::CorrelatedOrbitals;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::equations::tests::{
        basis,
        orbital_set,
    };
    use crate::integrals::tests::antisymmetrized;
    use crate::spin_tensor::OrbitalCounts;
    use crate::spin_tensor::tests::irregular;

    /// Irregular orbitals over the functions of [`basis`].
    fn orbitals(n: usize, seed: f64) -> Matrix {
        Matrix::from_fn(5, n, |i, p| (seed + 1.3 * i as f64 + 2.9 * p as f64).sin())
    }

    #[test]
    fn test_open_shell_sum_vs_plain_contraction() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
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
            let counts = OrbitalCounts { occupied, empty };
            let orbitals = [0, 1].map(|spin| CorrelatedOrbitals {
                occupied: orbital_set(orbitals(occupied[spin], 2.1), vec![0.0; occupied[spin]]),
                empty: orbital_set(orbitals(empty[spin], 0.8 + 0.9 * spin as f64), vec![0.0; empty[spin]]),
            });
            let [alpha, beta] = &orbitals;
            let tau = irregular("ijab", counts, 1.8);
            let other_term = irregular("ijab", counts, 0.4);

            let mut computed = SpinSum::new("ijab", counts, &budget).unwrap();
            computed.add("", 1.0, &other_term, "ijab");
            let ladder =
                OpenShellLadder::new((&eri).into(), [&alpha.empty.coefficients, &beta.empty.coefficients], &budget).unwrap();
            ladder.add_to(&mut computed, &tau, &budget).unwrap();

            let mut expected = SpinSum::new("ijab", counts, &budget).unwrap();
            expected.add("", 1.0, &other_term, "ijab");
            let integrals = antisymmetrized("efab", (&eri).into(), [alpha, beta], counts);
            expected.add_product("", 0.5, (&tau, "ijef"), (&integrals, "efab")).unwrap();

            for (computed, expected) in computed.finish().blocks.iter().zip(&expected.finish().blocks) {
                let case = format!("{counts:?} {:?}", computed.spins);
                assert_approx_eq!(abs iter => computed.values, expected.values, 1e-12, "{case}");
            }
        }
    }

    #[test]
    fn test_open_shell_integrals_in_parts() {
        let basis = basis();
        let unlimited = MemoryBudget::unlimited();
        let eri = EriTensor::compute(&basis, 0.0, &unlimited).unwrap();
        let factors = EriFactors::cholesky(&basis, 1e-8, &unlimited).unwrap();
        let (alpha, beta) = (orbitals(4, 0.8), orbitals(5, 1.7));
        let n_vectors = factors.n_vectors();
        // 6² and 10² numbers for the same spin and 20² for different ones. The most memory is
        // needed beside them for b and f of spin down, as for the closed shell with 5 orbitals.
        let stored = 6 * 6 + 10 * 10 + 20 * 20;
        for (source, least) in [
            (EriSource::from(&eri), stored + 5 * 15 + 5 * 5),
            (EriSource::from(&factors), stored + (5 + 25) * n_vectors + 5 * 5),
        ] {
            let expected = OpenShellLadder::new(source, [&alpha, &beta], &unlimited).unwrap();
            assert!(OpenShellLadder::new(source, [&alpha, &beta], &MemoryBudget::new(8 * least - 1)).is_err());
            for numbers in (least..2 * least).step_by(20) {
                let budget = MemoryBudget::new(8 * numbers);
                let ladder = OpenShellLadder::new(source, [&alpha, &beta], &budget).unwrap();
                assert_eq!(budget.used(), 8 * stored);
                let blocks = |ladder: &OpenShellLadder| {
                    let [alpha, beta] = &ladder.same_spin;
                    [&alpha.values, &beta.values, &ladder.opposite_spin.values].map(Vec::clone)
                };
                for (computed, expected) in blocks(&ladder).iter().zip(&blocks(&expected)) {
                    assert_approx_eq!(abs iter => computed, expected, 1e-13, "{numbers} numbers");
                }
            }
        }
    }
}
