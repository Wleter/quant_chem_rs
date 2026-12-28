//! The sum over pairs of empty orbitals in the closed-shell equations, the largest one.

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
use qc_tensor::Tensor4;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

/// Least number of parts in which exact integrals are computed.
///
/// A part has pairs of orbitals `d ≤ b`, and is computed for a rectangle that contains them. More
/// parts have less superfluous pairs in memory, but each goes through the integrals over basis
/// functions once.
const MIN_PARTS: usize = 3;

/// How a quantity changes if the two orbitals of a pair are exchanged.
#[derive(Clone, Copy, Debug)]
enum Exchange {
    Symmetric,
    Antisymmetric,
}

impl Exchange {
    const BOTH: [Self; 2] = [Self::Symmetric, Self::Antisymmetric];

    fn sign(self) -> f64 {
        match self {
            Self::Symmetric => 1.0,
            Self::Antisymmetric => -1.0,
        }
    }

    /// Returns the first orbital `p` of the pairs `pq` that are stored: those with `p ≥ q`, or `p >
    /// q` if exchanging the two changes the sign.
    fn first(self, q: usize) -> usize {
        match self {
            Self::Symmetric => q,
            Self::Antisymmetric => q + 1,
        }
    }

    /// Returns the number of stored pairs of `n` orbitals.
    fn n_pairs(self, n: usize) -> usize {
        match self {
            Self::Symmetric => n * (n + 1) / 2,
            Self::Antisymmetric => n * n.saturating_sub(1) / 2,
        }
    }

    /// Returns the positions of the pairs `pq` of `n` orbitals with the given `q`. They are one
    /// after the other in the order of `p`.
    fn positions(self, n: usize, q: usize) -> Range<usize> {
        // The pairs of the orbitals from q on are those of n − q orbitals.
        let before = |q: usize| self.n_pairs(n) - self.n_pairs(n - q);
        before(q)..before(q + 1)
    }

    /// Returns the stored pairs `pq` of `n` orbitals in their order.
    fn pairs(self, n: usize) -> impl Iterator<Item = (usize, usize)> {
        (0..n).flat_map(move |q| (self.first(q)..n).map(move |p| (p, q)))
    }
}

/// The integrals `(ac|bd)` over four empty orbitals, for the sum `Σ_cd τ_ij^cd (ac|bd)`.
///
/// Instead of `(ac|bd)`, the combinations `(ac|bd) ± (ad|bc)` are stored. They are symmetric (`+`)
/// or antisymmetric (`−`) in `ab` and in `cd`, so only the pairs `a ≥ b` and `c ≥ d` are needed,
/// and both together have half as many elements. The sum separates in the same way, because
/// `τ_ij^cd + τ_ij^dc` only meets the symmetric and `τ_ij^cd − τ_ij^dc` only the antisymmetric
/// integrals.
#[derive(Debug)]
pub(crate) struct Ladder {
    /// The number of empty orbitals.
    n_empty: usize,
    /// For each [`Exchange`] the matrix with the pairs `ab` as rows and `cd` as columns, or the
    /// other way round, since `(ac|bd) = (ca|db)`.
    integrals: [Vec<f64>; 2],
    _reservations: [MemoryReservation; 2],
}

impl Ladder {
    /// Computes the integrals over the `empty` orbitals from the integrals `eri` over the basis
    /// functions.
    ///
    /// Exact integrals are computed for a third of the orbitals `d` at a time, those from vectors
    /// for all of them. If the half-transformed integrals don't fit in `budget` beside the result,
    /// it is done for fewer orbitals at a time.
    pub(crate) fn new(eri: EriSource<'_>, empty: &Matrix, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let n = empty.ncols();
        let purpose = "integrals over four empty orbitals";
        let allocate = |exchange: Exchange| {
            let n_pairs = exchange.n_pairs(n);
            budget.filled_vec(n_pairs * n_pairs, 0.0, purpose)
        };
        let (symmetric, symmetric_reservation) = allocate(Exchange::Symmetric)?;
        let (antisymmetric, antisymmetric_reservation) = allocate(Exchange::Antisymmetric)?;
        let mut ladder = Self {
            n_empty: n,
            integrals: [symmetric, antisymmetric],
            _reservations: [symmetric_reservation, antisymmetric_reservation],
        };
        if n == 0 {
            return Ok(ladder);
        }

        // The numbers needed beside the result, for any part and for each of its orbitals d: the
        // half-transformed and the finished integrals. Vectors are also transformed for the pair
        // ac, and need twice the memory while they are transformed for bd.
        let size = HalfTransformed::size(eri);
        let (fixed, per_orbital, max_part) = match eri {
            EriSource::Exact(_) => (0, n * size + n * n, n.div_ceil(MIN_PARTS)),
            EriSource::Factorized(_) => (n * n * size, 2 * n * size + n * n, n),
        };
        let mut start = 0;
        while start < n {
            let free = budget.limit().saturating_sub(budget.used()) / size_of::<f64>();
            let part = (free.saturating_sub(fixed) / per_orbital).clamp(1, max_part);
            let part = part.min(n - start);
            let (mut matrices, _reservation) = budget.filled_vec(n * n * part, 0.0, purpose)?;
            // (ac|bd) = (ac|db) for these d and b ≥ d.
            let d = empty.columns(start..start + part).to_owned();
            let b = empty.columns(start..n).to_owned();
            let half = HalfTransformed::new(eri, [&d, &b], budget)?;
            let integrals = half.with_bra([empty, empty], budget)?;
            for b in 0..n - start {
                let n_d = part.min(b + 1);
                let matrices = &mut matrices[..n * n * n_d];
                integrals.compute(part * b..part * b + n_d, matrices);
                for (d, matrix) in matrices.chunks_exact(n * n).enumerate() {
                    ladder.add_integrals(start + b, start + d, matrix);
                }
            }
            start += part;
        }
        Ok(ladder)
    }

    /// Adds the integrals `(ac|bd)` for one pair `b ≥ d` to the combinations in which they occur.
    /// The element of `matrix` in row `a` and column `c` is `(ac|bd)`.
    fn add_integrals(&mut self, b: usize, d: usize, matrix: &[f64]) {
        let n = self.n_empty;
        // (ac|bd) = (ac|db), so the pair stands for two.
        let both = [(b, d), (d, b)];
        let orders = if b == d { &both[..1] } else { &both };
        for (exchange, stored) in Exchange::BOTH.into_iter().zip(&mut self.integrals) {
            let n_pairs = exchange.n_pairs(n);
            // The elements a of a column of `matrix` belong to pairs ab with the same b.
            let mut add = |ab: Range<usize>, first: usize, cd: usize, column: usize, factor: f64| {
                let stored = &mut stored[n_pairs * cd..][ab];
                for (value, integral) in stored.iter_mut().zip(&matrix[n * column + first..n * (column + 1)]) {
                    *value += factor * integral;
                }
            };
            for &(b, d) in orders {
                let (ab, first) = (exchange.positions(n, b), exchange.first(b));
                // (ac|bd) in the combinations with ab and cd
                for (c, cd) in (exchange.first(d)..n).zip(exchange.positions(n, d)) {
                    add(ab.clone(), first, cd, c, 1.0);
                }
                // and in those with ab and dc, where it is the second term.
                let last = if first == b { d + 1 } else { d };
                for c in 0..last {
                    let dc = exchange.positions(n, c).start + d - exchange.first(c);
                    add(ab.clone(), first, dc, c, exchange.sign());
                }
            }
        }
    }

    /// Adds `Σ_cd τ_ij^cd (ac|bd)` to `target`. Both tensors have the indices in the order `ijab`,
    /// and `tau` must be unchanged if both pairs are exchanged, `τ_ij^ab = τ_ji^ba`.
    pub(crate) fn add_to(&self, target: &mut Tensor4, tau: &Tensor4, budget: &MemoryBudget) -> Result<(), MemoryError> {
        let [n_occupied, _, n_empty, _] = tau.dims();
        assert_eq!(n_empty, self.n_empty, "the amplitudes are for other orbitals");
        let block = n_occupied * n_occupied;
        for (exchange, integrals) in Exchange::BOTH.into_iter().zip(&self.integrals) {
            // For i = j the antisymmetric part is zero.
            let (n_ij, n_ab) = (exchange.n_pairs(n_occupied), exchange.n_pairs(n_empty));
            if n_ij * n_ab == 0 {
                continue;
            }
            let purpose = "sum over pairs of empty orbitals";
            let (mut packed, _packed_reservation) = budget.filled_vec(n_ij * n_ab, 0.0, purpose)?;
            for ((c, d), packed) in exchange.pairs(n_empty).zip(packed.chunks_exact_mut(n_ij)) {
                let [cd, dc] = [c + n_empty * d, d + n_empty * c].map(|pair| &tau.as_slice()[block * pair..][..block]);
                // The pairs cd and dc are one term of the sum, but c = d occurs only once.
                let weight = if c == d { 0.5 } else { 1.0 };
                for ((i, j), value) in exchange.pairs(n_occupied).zip(packed) {
                    let ij = i + n_occupied * j;
                    *value = weight * (cd[ij] + exchange.sign() * dc[ij]);
                }
            }

            let (mut product, _product_reservation) = budget.filled_vec(n_ij * n_ab, 0.0, purpose)?;
            MatrixMut::from_column_major_slice(&mut product, n_ij, n_ab).add_product(
                1.0,
                MatrixRef::from_column_major_slice(&packed, n_ij, n_ab),
                MatrixRef::from_column_major_slice(integrals, n_ab, n_ab),
            );

            // The product is X_ij^ab ± X_ij^ba of the sum X, and X_ji^ba = X_ij^ab.
            let target = target.as_mut_slice();
            for ((a, b), product) in exchange.pairs(n_empty).zip(product.chunks_exact(n_ij)) {
                let [ab, ba] = [a + n_empty * b, b + n_empty * a].map(|pair| block * pair);
                for ((i, j), value) in exchange.pairs(n_occupied).zip(product) {
                    let [ij, ji] = [i + n_occupied * j, j + n_occupied * i];
                    let half = 0.5 * value;
                    target[ab + ij] += half;
                    if i != j {
                        target[ba + ji] += half;
                    }
                    if a != b {
                        target[ba + ij] += exchange.sign() * half;
                        if i != j {
                            target[ab + ji] += exchange.sign() * half;
                        }
                    }
                }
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
    use qc_orbital_integrals::transform;
    use qc_tensor::add_contraction;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::equations::tests::basis;

    /// Irregular orbitals over the functions of [`basis`].
    fn orbitals(n: usize) -> Matrix {
        Matrix::from_fn(5, n, |i, p| (0.8 + 1.3 * i as f64 + 2.9 * p as f64).sin())
    }

    /// Irregular amplitudes with `τ_ij^ab = τ_ji^ba`.
    fn amplitudes(n_occupied: usize, n_empty: usize) -> Tensor4 {
        let dims = [n_occupied, n_occupied, n_empty, n_empty];
        let mut tau = Tensor4::zeros(dims, &MemoryBudget::unlimited(), "test").unwrap();
        let value =
            |i: usize, j: usize, a: usize, b: usize| (1.8 + (i + 3 * a) as f64 * 1.7 + (j + 3 * b) as f64 * 0.6).sin();
        let mut values = tau.as_mut_slice().iter_mut();
        for b in 0..n_empty {
            for a in 0..n_empty {
                for j in 0..n_occupied {
                    for i in 0..n_occupied {
                        *values.next().unwrap() = value(i, j, a, b) + value(j, i, b, a);
                    }
                }
            }
        }
        tau
    }

    #[test]
    fn test_sum_vs_plain_contraction() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        for (n_occupied, n_empty) in [(1, 1), (1, 3), (2, 1), (2, 4), (3, 2), (3, 5), (2, 0), (0, 2)] {
            let empty = orbitals(n_empty);
            let tau = amplitudes(n_occupied, n_empty);
            // Added to something that is not zero.
            let mut computed = amplitudes(n_occupied, n_empty);
            let mut expected = amplitudes(n_occupied, n_empty);
            let ladder = Ladder::new((&eri).into(), &empty, &budget).unwrap();
            ladder.add_to(&mut computed, &tau, &budget).unwrap();
            let integrals = transform(&eri, [&empty; 4], &budget).unwrap();
            add_contraction(
                expected.labelled_mut("ijab"),
                1.0,
                tau.labelled("ijcd"),
                integrals.labelled("acbd"),
                &budget,
            )
            .unwrap();
            let case = format!("{n_occupied} occupied, {n_empty} empty");
            assert_approx_eq!(abs iter => computed.as_slice(), expected.as_slice(), 1e-12, "{case}");
        }
    }

    #[test]
    fn test_integrals_in_parts() {
        let basis = basis();
        let unlimited = MemoryBudget::unlimited();
        let eri = EriTensor::compute(&basis, 0.0, &unlimited).unwrap();
        let factors = EriFactors::cholesky(&basis, 1e-8, &unlimited).unwrap();
        let empty = orbitals(5);
        let n_vectors = factors.n_vectors();
        // 15² + 10² numbers are stored. For one orbital d, the exact integrals (ij|bd) with 15
        // pairs ij are needed and (ac|bd) for one b. Vectors are needed for the pairs bd and ac.
        let stored = 15 * 15 + 10 * 10;
        for (source, least) in [
            (EriSource::from(&eri), stored + 5 * 15 + 5 * 5),
            (EriSource::from(&factors), stored + (5 + 25) * n_vectors + 5 * 5),
        ] {
            let expected = Ladder::new(source, &empty, &unlimited).unwrap();
            assert!(Ladder::new(source, &empty, &MemoryBudget::new(8 * least - 1)).is_err());
            for numbers in (least..3 * least).step_by(20) {
                let budget = MemoryBudget::new(8 * numbers);
                let ladder = Ladder::new(source, &empty, &budget).unwrap();
                assert_eq!(budget.used(), 8 * stored);
                for (computed, expected) in ladder.integrals.iter().zip(&expected.integrals) {
                    assert_approx_eq!(abs iter => computed, expected, 1e-13, "{numbers} numbers");
                }
            }
        }
    }
}
