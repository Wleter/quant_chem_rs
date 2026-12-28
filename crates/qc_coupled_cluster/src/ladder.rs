//! The sum over pairs of empty orbitals in the closed-shell equations, the largest one.

use qc_matrix::{
    Matrix,
    MatrixMut,
    MatrixRef,
};
use qc_orbital_integrals::{
    EriSource,
    transform,
};
use qc_tensor::Tensor4;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

/// Least number of parts in which the integrals are computed.
///
/// Three parts take as long as one, because integrals with `c < d` are left out of each part, and
/// need a third of the memory. More parts take longer.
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

    /// Returns the number of orbitals `q` in the pairs `pq` that are stored: those with `q ≤ p`, or
    /// `q < p` if exchanging the two changes the sign.
    fn n_partners(self, p: usize) -> usize {
        match self {
            Self::Symmetric => p + 1,
            Self::Antisymmetric => p,
        }
    }

    /// Returns the number of stored pairs with a first orbital below `p`, which is the position of
    /// the pair `p0`. The pairs are in the order `00`, `10`, `11`, `20`, … or `10`, `20`, `21`, ….
    fn n_pairs(self, p: usize) -> usize {
        match self {
            Self::Symmetric => p * (p + 1) / 2,
            Self::Antisymmetric => p * p.saturating_sub(1) / 2,
        }
    }

    /// Returns the stored pairs of `n` orbitals in their order.
    fn pairs(self, n: usize) -> impl Iterator<Item = (usize, usize)> {
        (0..n).flat_map(move |p| (0..self.n_partners(p)).map(move |q| (p, q)))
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
    /// The `(ac|bd)` are computed for a third of the orbitals `d` at a time, or for fewer if they
    /// don't fit in `budget` beside the result, which takes longer.
    pub(crate) fn new(eri: EriSource<'_>, empty: &Matrix, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let n = empty.ncols();
        let allocate = |exchange: Exchange| {
            let n_pairs = exchange.n_pairs(n);
            budget.filled_vec(n_pairs * n_pairs, 0.0, "integrals over four empty orbitals")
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

        // For each d the integrals and the half-transformed ones, without which the transformation
        // would go through the integrals over basis functions several times.
        let n_functions = empty.nrows();
        let bytes = size_of::<f64>() * n * (n * n + n_functions * (n_functions + 1) / 2);
        let part = (budget.limit().saturating_sub(budget.used()) / bytes).clamp(1, n.div_ceil(MIN_PARTS));
        for start in (0..n).step_by(part) {
            // Only c ≥ d is needed.
            let c = empty.columns(start..n).to_owned();
            let d = empty.columns(start..(start + part).min(n)).to_owned();
            ladder.store(&transform(eri, [empty, &c, empty, &d], budget)?, start);
        }
        Ok(ladder)
    }

    /// Stores the combinations of the given `(ac|bd)`, in which `c` and `d` start from the orbital
    /// `start`.
    fn store(&mut self, integrals: &Tensor4, start: usize) {
        let n = self.n_empty;
        let [_, n_c, _, n_d] = integrals.dims();
        // (ac|bd) for one pair cd, with a running fastest. (ad|bc) = (bc|ad) is its transpose.
        let mut matrix = vec![0.0; n * n];
        for d in 0..n_d {
            for c in d..n_c {
                for (b, column) in matrix.chunks_exact_mut(n).enumerate() {
                    column.copy_from_slice(integrals.column([c, b, d]));
                }
                for (exchange, stored) in Exchange::BOTH.into_iter().zip(&mut self.integrals) {
                    if d >= exchange.n_partners(c) {
                        continue;
                    }
                    let n_pairs = exchange.n_pairs(n);
                    let mut stored = &mut stored[n_pairs * (exchange.n_pairs(start + c) + start + d)..][..n_pairs];
                    for a in 0..n {
                        let (row, rest) = stored.split_at_mut(exchange.n_partners(a));
                        stored = rest;
                        let transposed = &matrix[n * a..];
                        for ((value, ba), ab) in row.iter_mut().zip(transposed).zip(matrix[a..].iter().step_by(n)) {
                            *value = ab + exchange.sign() * ba;
                        }
                    }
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
        // 15² + 10² numbers are stored, and at least 5³ for one orbital d are computed at a time.
        let least = 8 * (15 * 15 + 10 * 10 + 5 * 5 * 5);
        for source in [EriSource::from(&eri), EriSource::from(&factors)] {
            let expected = Ladder::new(source, &empty, &unlimited).unwrap();
            assert!(Ladder::new(source, &empty, &MemoryBudget::new(least)).is_err());
            let mut n_computed = 0;
            for limit in (least..4 * least).step_by(200) {
                let budget = MemoryBudget::new(limit);
                let Ok(ladder) = Ladder::new(source, &empty, &budget) else {
                    assert_eq!(n_computed, 0, "{limit} bytes are too few, but less was enough");
                    continue;
                };
                n_computed += 1;
                assert_eq!(budget.used(), 8 * (15 * 15 + 10 * 10));
                for (computed, expected) in ladder.integrals.iter().zip(&expected.integrals) {
                    assert_approx_eq!(abs iter => computed, expected, 1e-13, "{limit} bytes");
                }
            }
            assert!(n_computed > 10);
        }
    }
}
