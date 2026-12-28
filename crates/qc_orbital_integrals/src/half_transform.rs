//! Integrals over orbitals of which one pair is transformed once and reused.

use std::ops::Range;

use qc_matrix::{
    Matrix,
    MatrixMut,
    MatrixRef,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::EriSource;
use crate::transform::{
    transform_ket,
    transform_packed,
};

/// Electron-repulsion integrals `(ij|rs)` with the pair `rs` over orbitals and the pair `ij` still
/// over basis functions.
///
/// [`transform`](crate::transform) computes them for every call again, which takes most of the time
/// if there are few orbitals `r`. This type keeps them for several sets of orbitals `p` and `q`, or
/// for integrals `(pq|rs)` that are computed for some pairs `rs` at a time.
///
/// # Examples
///
/// ```
/// use qc_integral::EriTensor;
/// use qc_matrix::Matrix;
/// use qc_orbital_integrals::HalfTransformed;
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// // Two s functions, and the sum and the difference of them as orbitals.
/// let s = |z| Shell::new([0.0, 0.0, z], 0, ShellKind::Spherical, vec![0.8], vec![1.0]);
/// let basis = AoBasis::new(vec![s(0.0)?, s(1.4)?]);
/// let budget = MemoryBudget::unlimited();
/// let eri = EriTensor::compute(&basis, 0.0, &budget)?;
/// let sum = Matrix::from_column_major(2, 1, vec![1.0, 1.0]);
/// let both = Matrix::from_column_major(2, 2, vec![1.0, 1.0, 1.0, -1.0]);
///
/// // (ss|ss) and (ss|sd), then only (sd|sd).
/// let half = HalfTransformed::new(&eri, [&sum, &both], &budget)?;
/// let mut integrals = [0.0; 2];
/// half.with_bra([&sum, &sum], &budget)?
///     .compute(0..2, &mut integrals);
/// assert!(integrals[1].abs() < 1e-14);
/// let difference = Matrix::from_column_major(2, 1, vec![1.0, -1.0]);
/// let mut integral = [0.0];
/// half.with_bra([&sum, &difference], &budget)?
///     .compute(1..2, &mut integral);
/// let expected = 2.0 * (eri.get(0, 0, 0, 0) - eri.get(0, 0, 1, 1));
/// assert!((integral[0] - expected).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct HalfTransformed<'a> {
    source: EriSource<'a>,
    /// The number of pairs `rs`.
    n_pairs: usize,
    /// For exact integrals `(ij|rs)`, with the pair `i ≥ j` running fastest, then `r`, then `s`.
    /// For vectors `B_rs,P = Σ_kl C_kr C_ls L_kl,P`, with `P` running fastest, then `r`, then `s`.
    values: Vec<f64>,
    _reservation: MemoryReservation,
}

impl<'a> HalfTransformed<'a> {
    /// Transforms the pair `rs`.
    ///
    /// `ket` has the coefficients of the orbitals `r` and `s`, as for
    /// [`transform`](crate::transform). It is cheapest with the smaller set first.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the result doesn't fit in `budget` (see
    /// [`size`](Self::size)). Vectors need twice as much memory while they are transformed.
    ///
    /// # Panics
    ///
    /// Panics if a coefficient matrix doesn't have one row per basis function.
    pub fn new(eri: impl Into<EriSource<'a>>, ket: [&Matrix; 2], budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let source = eri.into();
        check_rows(source, ket);
        let [r, s] = ket.map(Matrix::as_ref);
        let n_pairs = r.ncols() * s.ncols();
        let purpose = "half-transformed integrals";
        let (mut values, reservation) = budget.filled_vec(Self::size(source) * n_pairs, 0.0, purpose)?;
        if !values.is_empty() {
            match source {
                EriSource::Exact(eri) => transform_ket(eri.as_slice(), r, s, &mut values),
                EriSource::Factorized(factors) => {
                    let n_vectors = factors.n_vectors();
                    let (mut vectors, _reservation) = budget.filled_vec(values.len(), 0.0, purpose)?;
                    transform_packed(factors.as_slice(), r, s, &mut vectors);
                    let vectors = MatrixRef::from_column_major_slice(&vectors, n_pairs, n_vectors);
                    MatrixMut::from_column_major_slice(&mut values, n_vectors, n_pairs).copy_from(vectors.transpose());
                }
            }
        }
        Ok(Self {
            source,
            n_pairs,
            values,
            _reservation: reservation,
        })
    }

    /// Returns how many numbers are stored for each pair `rs`: the number of pairs of basis
    /// functions `i ≥ j` for exact integrals, and that of vectors for factorized ones.
    pub fn size<'b>(eri: impl Into<EriSource<'b>>) -> usize {
        match eri.into() {
            EriSource::Exact(eri) => {
                let n = eri.basis().n_functions();
                n * (n + 1) / 2
            }
            EriSource::Factorized(factors) => factors.n_vectors(),
        }
    }

    /// Returns the integrals `(pq|rs)` with the orbitals `p` and `q`, whose coefficients are in
    /// `bra`, ready to be computed for any pairs `rs`.
    ///
    /// Vectors are transformed here, exact integrals only when they are computed.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the transformed vectors, one number for each pair `pq` and
    /// vector, don't fit in `budget`.
    ///
    /// # Panics
    ///
    /// Panics if a coefficient matrix doesn't have one row per basis function.
    pub fn with_bra<'b>(&'b self, bra: [&'b Matrix; 2], budget: &MemoryBudget) -> Result<OrbitalIntegrals<'b>, MemoryError> {
        check_rows(self.source, bra);
        let n_bra = bra[0].ncols() * bra[1].ncols();
        let pairs = match self.source {
            EriSource::Exact(_) => BraPairs::Functions(bra),
            EriSource::Factorized(factors) => {
                let (mut vectors, reservation) =
                    budget.filled_vec(n_bra * factors.n_vectors(), 0.0, "transformed vectors")?;
                if !vectors.is_empty() {
                    let [p, q] = bra.map(Matrix::as_ref);
                    transform_packed(factors.as_slice(), p, q, &mut vectors);
                }
                BraPairs::Vectors {
                    vectors,
                    _reservation: reservation,
                }
            }
        };
        Ok(OrbitalIntegrals {
            half: self,
            n_bra,
            pairs,
        })
    }
}

/// Integrals `(pq|rs)` over orbitals that are computed for some pairs `rs` at a time, from
/// [`HalfTransformed::with_bra`].
#[derive(Debug)]
pub struct OrbitalIntegrals<'a> {
    half: &'a HalfTransformed<'a>,
    /// The number of pairs `pq`.
    n_bra: usize,
    pairs: BraPairs<'a>,
}

/// What the integrals `(pq|rs)` are computed from on the side of the pair `pq`.
#[derive(Debug)]
enum BraPairs<'a> {
    /// The coefficients of the orbitals `p` and `q`.
    Functions([&'a Matrix; 2]),
    Vectors {
        /// `B_pq,P = Σ_ij C_ip C_jq L_ij,P`, with `p` running fastest, then `q`, then `P`.
        vectors: Vec<f64>,
        _reservation: MemoryReservation,
    },
}

impl OrbitalIntegrals<'_> {
    /// Writes the integrals for the given `pairs` to `integrals`, with `p` running fastest, then
    /// `q`, then the pair.
    ///
    /// The pair `rs` has the number `r + n_r s`, where `n_r` is the number of orbitals `r`.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer pairs, or if `integrals` doesn't have the length of the result.
    pub fn compute(&self, pairs: Range<usize>, integrals: &mut [f64]) {
        assert!(
            pairs.start <= pairs.end && pairs.end <= self.half.n_pairs,
            "the pairs {pairs:?} are not among the {} pairs of orbitals",
            self.half.n_pairs
        );
        assert_eq!(
            integrals.len(),
            self.n_bra * pairs.len(),
            "the result has {} integrals for each of {} pairs",
            self.n_bra,
            pairs.len()
        );
        if integrals.is_empty() {
            return;
        }
        let size = HalfTransformed::size(self.half.source);
        let half = &self.half.values[size * pairs.start..size * pairs.end];
        match &self.pairs {
            BraPairs::Functions([p, q]) => transform_packed(half, p.as_ref(), q.as_ref(), integrals),
            BraPairs::Vectors { vectors, .. } => {
                integrals.fill(0.0);
                MatrixMut::from_column_major_slice(integrals, self.n_bra, pairs.len()).add_product(
                    1.0,
                    MatrixRef::from_column_major_slice(vectors, self.n_bra, size),
                    MatrixRef::from_column_major_slice(half, size, pairs.len()),
                );
            }
        }
    }
}

fn check_rows(eri: EriSource<'_>, orbitals: [&Matrix; 2]) {
    let n = eri.basis().n_functions();
    for coefficients in orbitals {
        assert_eq!(
            coefficients.nrows(),
            n,
            "the coefficients of the orbitals must have one row for each of the {n} basis functions"
        );
    }
}

#[cfg(test)]
mod tests {
    use qc_integral::{
        EriFactors,
        EriTensor,
    };
    use qc_shell::{
        AoBasis,
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::transform;

    fn basis() -> AoBasis {
        let shell = |center, l, exponent| Shell::new(center, l, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap();
        AoBasis::new(vec![
            shell([0.0, 0.0, 0.0], 0, 0.9),
            shell([0.3, -0.2, 1.4], 1, 0.4),
            shell([-0.5, 0.8, 0.1], 1, 0.7),
        ])
    }

    fn orbitals(n: usize, seed: f64) -> Matrix {
        Matrix::from_fn(7, n, |i, p| (seed + 1.3 * i as f64 + 2.9 * p as f64).sin())
    }

    #[test]
    fn test_vs_transform() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let factors = EriFactors::cholesky(&basis, 1e-3, &budget).unwrap();
        // The 20 pairs rs take more than one batch.
        let [r, s] = [orbitals(4, 0.3), orbitals(5, 1.9)];
        for source in [EriSource::from(&eri), EriSource::from(&factors)] {
            let half = HalfTransformed::new(source, [&r, &s], &budget).unwrap();
            assert_eq!(
                budget.used(),
                8 * 20 * HalfTransformed::size(source) + eri_bytes(&eri, &factors)
            );
            for (n_p, n_q) in [(2, 3), (6, 1), (0, 2)] {
                let [p, q] = [orbitals(n_p, 0.8), orbitals(n_q, 2.4)];
                let expected = transform(source, [&p, &q, &r, &s], &budget).unwrap();
                let integrals = half.with_bra([&p, &q], &budget).unwrap();
                for pairs in [0..20, 0..0, 3..4, 1..19, 17..20] {
                    let n_bra = n_p * n_q;
                    // What was in the buffer before doesn't matter.
                    let mut computed = vec![7.0; n_bra * pairs.len()];
                    integrals.compute(pairs.clone(), &mut computed);
                    let expected = &expected.as_slice()[n_bra * pairs.start..n_bra * pairs.end];
                    assert_approx_eq!(abs iter => &computed, expected, 1e-13, "{n_p} {n_q}, pairs {pairs:?}");
                }
            }
        }
    }

    /// The memory of the integrals over basis functions, which are in the same budget.
    fn eri_bytes(eri: &EriTensor<'_>, factors: &EriFactors<'_>) -> usize {
        8 * (eri.as_slice().len() + factors.as_slice().len())
    }

    #[test]
    #[should_panic(expected = "are not among the 6 pairs")]
    fn test_unknown_pairs_panic() {
        let basis = basis();
        let budget = MemoryBudget::unlimited();
        let eri = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let [r, s] = [orbitals(2, 0.3), orbitals(3, 1.9)];
        let half = HalfTransformed::new(&eri, [&r, &s], &budget).unwrap();
        half.with_bra([&r, &s], &budget).unwrap().compute(5..7, &mut [0.0; 12]);
    }
}
