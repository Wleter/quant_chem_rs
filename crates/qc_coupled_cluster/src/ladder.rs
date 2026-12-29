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
use qc_tensor::Tensor4;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::spin_tensor::{
    OrbitalCounts,
    SpinBlock,
    SpinSum,
    SpinTensor,
};

/// Least number of parts in which exact integrals are computed.
///
/// A part has pairs of orbitals `d ≤ b`, and is computed for a rectangle that contains them. More
/// parts have less superfluous pairs in memory, but each goes through the integrals over basis
/// functions once.
const MIN_PARTS: usize = 3;

/// What the memory is used for, in error messages.
const PURPOSE: &str = "integrals over four empty orbitals";
const SUM_PURPOSE: &str = "sum over pairs of empty orbitals";

/// How a quantity changes if the two orbitals of a pair are exchanged.
#[derive(Clone, Copy, Debug)]
enum Exchange {
    Symmetric,
    Antisymmetric,
}

impl Exchange {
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
        self.n_before(n, q)..self.n_before(n, q + 1)
    }

    /// Returns the number of pairs of `n` orbitals whose second orbital comes before `q`, which can
    /// be `n`.
    fn n_before(self, n: usize, q: usize) -> usize {
        // The pairs of the orbitals from q on are those of n − q orbitals.
        self.n_pairs(n) - self.n_pairs(n - q)
    }

    /// Returns the stored pairs `pq` of `n` orbitals in their order.
    fn pairs(self, n: usize) -> impl Iterator<Item = (usize, usize)> {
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

    /// Returns the products of `packed` with the integrals for the pairs `ab` at the positions
    /// `columns`, summed over the pairs `cd`. Both have `n_rows` rows, `packed` has all pairs `cd`
    /// as columns.
    fn product(
        &self,
        packed: &[f64],
        n_rows: usize,
        columns: Range<usize>,
        budget: &MemoryBudget,
    ) -> Result<(Vec<f64>, MemoryReservation), MemoryError> {
        let n_pairs = self.exchange.n_pairs(self.n_empty);
        let (mut product, reservation) = budget.filled_vec(n_rows * columns.len(), 0.0, SUM_PURPOSE)?;
        let integrals = &self.values[n_pairs * columns.start..n_pairs * columns.end];
        MatrixMut::from_column_major_slice(&mut product, n_rows, columns.len()).add_product(
            1.0,
            MatrixRef::from_column_major_slice(packed, n_rows, n_pairs),
            MatrixRef::from_column_major_slice(integrals, n_pairs, columns.len()),
        );
        Ok((product, reservation))
    }

    /// Adds `Σ_cd z_r^cd (ac|bd) ± Σ_cd z_r^cd (bc|ad)` for each of the `rows` `r` to `targets`,
    /// for the pairs `ab` in both orders whose smaller orbital is one of `smaller`. The sign is
    /// that of the exchange.
    ///
    /// `z_r` is the combination of `taus` given by the row. All tensors have the same dimensions,
    /// in the order `ijab`.
    fn add_sums(
        &self,
        rows: &[PairSum],
        smaller: Range<usize>,
        targets: &mut [Tensor4],
        taus: &[Tensor4],
        budget: &MemoryBudget,
    ) -> Result<(), MemoryError> {
        let (exchange, n_empty) = (self.exchange, self.n_empty);
        let columns = exchange.n_before(n_empty, smaller.start)..exchange.n_before(n_empty, smaller.end);
        let (n_rows, n_pairs) = (rows.len(), exchange.n_pairs(n_empty));
        if n_rows * columns.len() == 0 {
            return Ok(());
        }
        let [n_occupied, _, n_amplitudes, _] = taus[0].dims();
        assert_eq!(n_empty, n_amplitudes, "the amplitudes are for other orbitals");
        let block = n_occupied * n_occupied;

        let (mut packed, _packed_reservation) = budget.filled_vec(n_rows * n_pairs, 0.0, SUM_PURPOSE)?;
        for ((c, d), packed) in exchange.pairs(n_empty).zip(packed.chunks_exact_mut(n_rows)) {
            let [cd, dc] = [c + n_empty * d, d + n_empty * c].map(|pair| block * pair);
            // The pairs cd and dc are one term of the sum, but c = d occurs only once.
            let weight = if c == d { 0.5 } else { 1.0 };
            for (row, value) in rows.iter().zip(packed) {
                for &(tensor, ij, factor) in &row.sources {
                    let tau = taus[tensor].as_slice();
                    *value += weight * factor * (tau[cd + ij] + exchange.sign() * tau[dc + ij]);
                }
            }
        }
        let (product, _product_reservation) = self.product(&packed, n_rows, columns.clone(), budget)?;

        let pairs = exchange.pairs(n_empty).skip(columns.start);
        for ((a, b), product) in pairs.zip(product.chunks_exact(n_rows)) {
            let [ab, ba] = [a + n_empty * b, b + n_empty * a].map(|pair| block * pair);
            for (row, value) in rows.iter().zip(product) {
                for &(tensor, ij, factor) in &row.targets {
                    let target = targets[tensor].as_mut_slice();
                    target[ab + ij] += factor * value;
                    if a != b {
                        target[ba + ij] += exchange.sign() * factor * value;
                    }
                }
            }
        }
        Ok(())
    }
}

/// A sum over pairs of empty orbitals: which amplitudes it is computed from and to what it is
/// added.
///
/// Both are given by the index of a tensor in the order `ijab`, the position of `ij` in it, and a
/// factor.
#[derive(Debug)]
struct PairSum {
    sources: Vec<(usize, usize, f64)>,
    targets: Vec<(usize, usize, f64)>,
}

/// Returns a pair in both orders, or once if both orbitals are the same.
fn both_orders(p: usize, q: usize) -> impl Iterator<Item = (usize, usize)> {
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
fn for_each_pair(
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

/// The integrals `(ac|bd)` over four empty orbitals of a closed shell, for the sum
/// `Σ_cd τ_ij^cd (ac|bd)`.
///
/// Instead of `(ac|bd)`, the combinations `(ac|bd) ± (ad|bc)` are stored. They are symmetric (`+`)
/// or antisymmetric (`−`) in `ab` and in `cd`, so only the pairs `a ≥ b` and `c ≥ d` are needed,
/// and both together have half as many elements. The sum separates in the same way, because
/// `τ_ij^cd + τ_ij^dc` only meets the symmetric and `τ_ij^cd − τ_ij^dc` only the antisymmetric
/// integrals.
#[derive(Debug)]
pub(crate) struct Ladder {
    /// The integrals for each [`Exchange`].
    integrals: [PairIntegrals; 2],
}

impl Ladder {
    /// Computes the integrals over the `empty` orbitals from the integrals `eri` over the basis
    /// functions.
    ///
    /// If the memory for intermediate quantities doesn't fit in `budget` beside the result, the
    /// integrals are computed in more parts, which takes longer.
    pub(crate) fn new(eri: EriSource<'_>, empty: &Matrix, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let zeros = |exchange| PairIntegrals::zeros(exchange, empty.ncols(), budget);
        let mut integrals = [zeros(Exchange::Symmetric)?, zeros(Exchange::Antisymmetric)?];
        for_each_pair(eri, empty, &[empty], budget, |_, b, d, matrix| {
            for integrals in &mut integrals {
                integrals.add(b, d, matrix);
            }
        })?;
        Ok(Self { integrals })
    }

    /// Adds `Σ_cd τ_ij^cd (ac|bd)` to `target`. Both tensors have the indices in the order `ijab`,
    /// and `tau` must be unchanged if both pairs are exchanged, `τ_ij^ab = τ_ji^ba`.
    pub(crate) fn add_to(&self, target: &mut Tensor4, tau: &Tensor4, budget: &MemoryBudget) -> Result<(), MemoryError> {
        let [n_occupied, _, n_empty, _] = tau.dims();
        for integrals in &self.integrals {
            // The sums X_ij^ab for i ≥ j are enough, because X_ji^ba = X_ij^ab. For i = j the
            // antisymmetric part is zero.
            let exchange = integrals.exchange;
            let rows: Vec<PairSum> = exchange
                .pairs(n_occupied)
                .map(|(i, j)| {
                    let (ij, ji) = (i + n_occupied * j, j + n_occupied * i);
                    let mut targets = vec![(0, ij, 0.5)];
                    if i != j {
                        targets.push((0, ji, 0.5 * exchange.sign()));
                    }
                    PairSum {
                        sources: vec![(0, ij, 1.0)],
                        targets,
                    }
                })
                .collect();
            let all = 0..n_empty;
            integrals.add_sums(&rows, all, std::slice::from_mut(target), std::slice::from_ref(tau), budget)?;
        }
        Ok(())
    }

    /// Adds sums over pairs of empty orbitals for restricted open-shell orbitals to `targets`,
    /// which have the same part with `S₊ T|0⟩ = 0` as `Σ_cd τ_ij^cd (ac|bd)`. Their other part is
    /// different.
    ///
    /// `targets` and `taus` are for two electrons with spin up, with different spins (`i` and `a`
    /// for spin up), and with spin down, in the order `ijab`. The indices run over the closed and
    /// then the open orbitals, and over the open and then the other empty orbitals. `counts` are
    /// the numbers of orbitals of both spins. `taus` must be zero for the excitations that a spin
    /// doesn't have. Elements of `targets` for such excitations have no meaning.
    ///
    /// # Method
    ///
    /// The restriction relates the amplitudes of different spins, and projecting on it only needs
    /// certain sums of what is left of their equations. With `X` for different spins, `Y` for the
    /// same spin, a bar for spin down, and `a`, `b` empty for both spins, these are
    ///
    /// - `X_ij^ab + X_ij^ba + X_ji^ab + X_ji^ba` and `Y_ij^ab + Y_īj̄^āb̄ + ½ (X_ij^ab − X_ij^ba −
    ///   X_ji^ab + X_ji^ba)` for closed `i`, `j`,
    /// - `X_xj^ab + X_xj^ba` and `Y_xj^ab + ½ (X_xj^ab − X_xj^ba)` for open `x` and closed `j`.
    ///
    /// Since the integrals are the same for all spins, the amplitudes are added before the sums
    /// over `cd`. This leaves as many sums for closed orbitals as in a closed shell. If `b` is an
    /// open orbital, the sums are done for all spins, but there are few such pairs `ab`.
    pub(crate) fn add_to_projected(
        &self,
        targets: &mut [Tensor4; 3],
        taus: &[Tensor4; 3],
        counts: OrbitalCounts,
        budget: &MemoryBudget,
    ) -> Result<(), MemoryError> {
        const ALPHA: usize = 0;
        const OPPOSITE: usize = 1;
        const BETA: usize = 2;
        let ([n_occupied, n_closed], n_empty) = (counts.occupied, counts.empty[1]);
        let n_open = n_occupied - n_closed;
        let position = |i: usize, j: usize| i + n_occupied * j;
        let [symmetric, antisymmetric] = &self.integrals;

        let mut rows = Vec::new();
        for (i, j) in symmetric.exchange.pairs(n_occupied).filter(|&(_, j)| j < n_closed) {
            let (ij, ji) = (position(i, j), position(j, i));
            rows.push(if i < n_closed && i != j {
                PairSum {
                    sources: vec![(OPPOSITE, ij, 1.0), (OPPOSITE, ji, 1.0)],
                    targets: vec![(OPPOSITE, ij, 0.25), (OPPOSITE, ji, 0.25)],
                }
            } else {
                PairSum {
                    sources: vec![(OPPOSITE, ij, 1.0)],
                    targets: vec![(OPPOSITE, ij, 0.5)],
                }
            });
        }
        symmetric.add_sums(&rows, n_open..n_empty, targets, taus, budget)?;

        // Amplitudes for the same spin are antisymmetric, so half of them is enough before they
        // are antisymmetrised.
        rows.clear();
        for (i, j) in antisymmetric.exchange.pairs(n_occupied) {
            let (ij, ji) = (position(i, j), position(j, i));
            let mut sources = vec![(ALPHA, ij, 0.5)];
            if j < n_closed {
                sources.push((OPPOSITE, ij, 0.5));
            }
            if i < n_closed {
                sources.extend([(OPPOSITE, ji, -0.5), (BETA, ij, 0.5)]);
            }
            rows.push(PairSum {
                sources,
                targets: vec![(ALPHA, ij, 1.0), (ALPHA, ji, -1.0)],
            });
        }
        antisymmetric.add_sums(&rows, n_open..n_empty, targets, taus, budget)?;

        rows.clear();
        for j in 0..n_closed {
            rows.extend((0..n_occupied).map(|i| PairSum {
                sources: vec![(OPPOSITE, position(i, j), 1.0)],
                targets: vec![(OPPOSITE, position(i, j), 0.5)],
            }));
        }
        symmetric.add_sums(&rows, 0..n_open, targets, taus, budget)?;
        rows.extend(antisymmetric.exchange.pairs(n_closed).map(|(i, j)| PairSum {
            sources: vec![(BETA, position(i, j), 0.5)],
            targets: vec![(BETA, position(i, j), 1.0), (BETA, position(j, i), -1.0)],
        }));
        antisymmetric.add_sums(&rows, 0..n_open, targets, taus, budget)
    }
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
    let (product, _product_reservation) = integrals.product(&packed, n_ij, 0..n_ab, budget)?;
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
    use qc_orbital_integrals::{
        CorrelatedOrbitals,
        transform,
    };
    use qc_tensor::add_contraction;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::equations::tests::{
        basis,
        orbital_set,
    };
    use crate::integrals::tests::antisymmetrized;
    use crate::spin_tensor::tests::irregular;

    /// Irregular orbitals over the functions of [`basis`].
    fn orbitals(n: usize, seed: f64) -> Matrix {
        Matrix::from_fn(5, n, |i, p| (seed + 1.3 * i as f64 + 2.9 * p as f64).sin())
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
            let empty = orbitals(n_empty, 0.8);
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
        let empty = orbitals(5, 0.8);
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
                    assert_approx_eq!(abs iter => computed.values, expected.values, 1e-13, "{numbers} numbers");
                }
            }
        }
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
