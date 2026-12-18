//! The in-core electron-repulsion tensor, stored once per 8-fold permutational symmetry class.

use qc_shell::{
    AoBasis,
    function_offsets,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::eri_kernel::{
    EriKernel,
    quartet_cost,
};
use crate::shell_group::ShellGroup;
use crate::shell_pair::ShellPair;

/// Ratio of the threshold for dropping primitive pairs to the screening threshold `τ`.
///
/// An integral changes by at most this factor times `τ (Q_ab + Q_cd)`, up to a negligible
/// second-order term. The Schwarz bounds `Q` are largest for the 1s functions of heavy atoms, about
/// `√(5Z/8)` (8 for `Z = 100`), so the change stays well below `τ`.
const PRIMITIVE_THRESHOLD_FACTOR: f64 = 1e-2;

/// All electron-repulsion integrals `(ij|kl)` (chemists' notation) over the functions of an
/// [`AoBasis`], held in memory.
///
/// For real functions `(ij|kl)` is unchanged under `i ↔ j`, `k ↔ l` and `ij ↔ kl`, so only the
/// elements with `i ≥ j`, `k ≥ l` and `ij ≥ kl` are stored, `~N⁴/8` values for `N` functions
/// (1.6 GB at `N = 200`). With the pair index `ij = i(i + 1)/2 + j` (`i ≥ j`), element
/// `(ij|kl)` is at position `ij(ij + 1)/2 + kl` (`ij ≥ kl`) of [`EriTensor::as_slice`], the same
/// packing as PySCF's `aosym="s8"`.
///
/// # Screening
///
/// By the Cauchy–Schwarz inequality `|(ab|cd)| ≤ Q_ab Q_cd`, where `Q_ab = max √(μν|μν)` over
/// the functions `μ` of shell `a` and `ν` of shell `b`. [`EriTensor::compute`] skips every shell
/// quartet with `Q_ab Q_cd` below the screening threshold `τ` and stores zeros for it, so each
/// stored element differs from the exact one by less than `τ`. Consecutive shells of one atom that
/// share primitives (general contractions) are computed together and count as one shell here.
///
/// In the computed quartets, products of two primitives with a negligible contribution, such as
/// tight functions on distant atoms, are left out. The limit is tied to `τ` such that this changes
/// the elements by much less than `τ`.
///
/// # Memory
///
/// The elements are reserved from a [`MemoryBudget`] and held for the lifetime of the tensor,
/// so the budget counts them until the tensor is dropped. The type is deliberately not
/// `Clone`: a copy would double the memory outside the budget.
///
/// The tensor borrows its basis, so code that receives a tensor can tell which functions its
/// indices refer to (see [`EriTensor::basis`]).
#[derive(Debug)]
pub struct EriTensor<'a> {
    basis: &'a AoBasis,
    /// Unique elements in packed order.
    values: Vec<f64>,
    /// The share of the budget held by `values`.
    _reservation: MemoryReservation,
}

impl<'a> EriTensor<'a> {
    /// Default screening threshold `τ` for [`EriTensor::compute`], in Eₕ.
    ///
    /// Each skipped element is below `τ` in magnitude, so energies change by much less than a
    /// µEₕ for the basis sizes that fit in memory.
    pub const DEFAULT_SCREENING_THRESHOLD: f64 = 1e-12;

    /// Computes the tensor over the functions of `basis`, skipping shell quartets whose
    /// Schwarz bound is below `screening_threshold` (see [Screening](#screening)).
    ///
    /// A threshold of 0 computes every quartet with all primitives. The memory for the elements is
    /// reserved from `budget` before any integral is computed.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the `~N⁴/8` elements don't fit in `budget` or can't be
    /// allocated.
    ///
    /// # Panics
    ///
    /// Panics if `screening_threshold` is negative or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_integral::EriTensor;
    /// use qc_shell::{
    ///     AoBasis,
    ///     Shell,
    ///     ShellKind,
    /// };
    /// use qc_utils::memory::MemoryBudget;
    ///
    /// // A normalised s primitive repels itself by 2 √(α / π).
    /// let alpha = 0.8;
    /// let s = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![alpha], vec![1.0])?;
    /// let basis = AoBasis::new(vec![s]);
    /// let budget = MemoryBudget::new(1 << 20);
    /// let eri = EriTensor::compute(&basis, EriTensor::DEFAULT_SCREENING_THRESHOLD, &budget)?;
    /// let expected = 2.0 * (alpha / std::f64::consts::PI).sqrt();
    /// assert!((eri.get(0, 0, 0, 0) - expected).abs() < 1e-14);
    /// assert_eq!(budget.used(), 8); // one f64
    ///
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compute(basis: &'a AoBasis, screening_threshold: f64, budget: &MemoryBudget) -> Result<Self, MemoryError> {
        assert!(
            screening_threshold.is_finite() && screening_threshold >= 0.0,
            "the screening threshold must be finite and non-negative, got {screening_threshold}"
        );
        let n_functions = basis.n_functions();
        let (mut values, reservation) =
            budget.filled_vec(triangle_len(triangle_len(n_functions)), 0.0, "electron-repulsion tensor")?;
        let groups = ShellGroup::split(basis.shells());
        let offsets = function_offsets(groups.iter().map(ShellGroup::n_functions));

        // Pairs of groups a ≥ b in the order of their pair index a(a + 1)/2 + b.
        let pairs: Vec<[usize; 2]> = (0..groups.len()).flat_map(|a| (0..=a).map(move |b| [a, b])).collect();
        let shell_pairs: Vec<ShellPair> = pairs.iter().map(|&[a, b]| ShellPair::new(&groups[a], &groups[b])).collect();
        let mut kernel = EriKernel::new(shell_pairs.iter().map(ShellPair::l).max().unwrap_or(0));
        let bounds: Vec<f64> = shell_pairs.iter().map(|pair| schwarz_bound(&mut kernel, pair)).collect();
        let shell_pairs: Vec<ShellPair> = shell_pairs
            .into_iter()
            .map(|pair| drop_negligible_primitives(&mut kernel, pair, PRIMITIVE_THRESHOLD_FACTOR * screening_threshold))
            .collect();

        for first in 0..pairs.len() {
            for second in 0..=first {
                if bounds[first] * bounds[second] < screening_threshold {
                    continue;
                }
                let exchanged_cost = quartet_cost(&shell_pairs[second], &shell_pairs[first]);
                let (bra, ket) = if exchanged_cost < quartet_cost(&shell_pairs[first], &shell_pairs[second]) {
                    (second, first)
                } else {
                    (first, second)
                };
                let block = kernel.compute(&shell_pairs[bra], &shell_pairs[ket]);
                let ([a, b], [c, d]) = (pairs[bra], pairs[ket]);
                let quartet = [a, b, c, d];
                let starts = quartet.map(|g| offsets[g]);
                let dims = quartet.map(|g| groups[g].n_functions());
                store_block(&mut values, block, starts, dims, bra == ket);
            }
        }
        Ok(Self {
            basis,
            values,
            _reservation: reservation,
        })
    }

    /// Returns the basis whose functions the indices refer to.
    pub fn basis(&self) -> &'a AoBasis {
        self.basis
    }

    /// Returns the number of basis functions `N`.
    pub fn n_functions(&self) -> usize {
        self.basis.n_functions()
    }

    /// Returns `(ij|kl)` for any order of the indices.
    ///
    /// # Panics
    ///
    /// Panics if an index is not below [`EriTensor::n_functions`].
    pub fn get(&self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        let n = self.n_functions();
        assert!(
            i < n && j < n && k < n && l < n,
            "index ({i}, {j}, {k}, {l}) out of range for {n} functions"
        );
        self.values[symmetric_index(symmetric_index(i, j), symmetric_index(k, l))]
    }

    /// Returns the unique elements in packed order (see [`EriTensor`]).
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }
}

/// Returns the number of index pairs `i ≥ j` below `n`, `n(n + 1)/2`.
fn triangle_len(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Returns the position `i(i + 1)/2 + j` of the pair `{i, j}` with `i ≥ j` after ordering.
fn symmetric_index(i: usize, j: usize) -> usize {
    let (high, low) = if i >= j { (i, j) } else { (j, i) };
    high * (high + 1) / 2 + low
}

/// Returns `Q_ab = max √(μν|μν)` over the function pairs `μν` of `pair`.
fn schwarz_bound(kernel: &mut EriKernel, pair: &ShellPair) -> f64 {
    let block = kernel.compute(pair, pair);
    // The elements (μν|μν) are the diagonal of the block.
    let diagonal = block.iter().step_by(pair.n_functions() + 1);
    diagonal.copied().fold(0.0, f64::max).sqrt()
}

/// Returns `pair` without its smallest primitive pairs, as many as possible with the sum of their
/// Schwarz bounds staying below `threshold`.
///
/// `√(μν|μν)` is a norm of the density `φ_μ φ_ν`, so by the triangle inequality the removed part of
/// each density has a norm below `threshold`, and an integral with a second density of norm `Q`
/// changes by less than `threshold · Q`. A threshold of 0 keeps every primitive pair.
fn drop_negligible_primitives(kernel: &mut EriKernel, pair: ShellPair, threshold: f64) -> ShellPair {
    if threshold == 0.0 {
        return pair;
    }
    let mut bounds: Vec<(usize, f64)> = (0..pair.primitives().len())
        .map(|index| (index, schwarz_bound(kernel, &pair.restricted_to(|i| i == index))))
        .collect();
    bounds.sort_by(|x, y| x.1.total_cmp(&y.1));

    let mut keep = vec![true; bounds.len()];
    let mut dropped = 0.0;
    for (index, bound) in bounds {
        dropped += bound;
        if dropped >= threshold {
            break;
        }
        keep[index] = false;
    }
    if keep.iter().all(|&keep| keep) {
        pair
    } else {
        pair.restricted_to(|index| keep[index])
    }
}

/// Copies the unique elements of a shell-quartet block (row-major, see
/// [`EriKernel::compute`]) into `values`.
///
/// `starts` and `dims` are the first function and the number of functions of the four shell
/// groups. The groups must satisfy `a ≥ b` and `c ≥ d`, the pairs `ab` and `cd` may be in either
/// order; `same_pair` says whether `ab = cd`. Within a quartet, an element is taken only in the
/// orientation `i ≥ j`, `k ≥ l`, and for `ab = cd` only with `ij ≥ kl`, so each unique element is
/// written by exactly one shell quartet and one block entry. For `ab ≠ cd` the function pairs can
/// have `ij < kl`, hence the symmetric index.
fn store_block(values: &mut [f64], block: &[f64], starts: [usize; 4], dims: [usize; 4], same_pair: bool) {
    let mut entries = block.iter();
    for i in starts[0]..starts[0] + dims[0] {
        for j in starts[1]..starts[1] + dims[1] {
            for k in starts[2]..starts[2] + dims[2] {
                for l in starts[3]..starts[3] + dims[3] {
                    let value = *entries.next().expect("block has one entry per function quartet");
                    if i < j || k < l {
                        continue;
                    }
                    let (ij, kl) = (symmetric_index(i, j), symmetric_index(k, l));
                    if same_pair && ij < kl {
                        continue;
                    }
                    values[symmetric_index(ij, kl)] = value;
                }
            }
        }
    }
}

#[cfg(test)]
// Generated file: one shell or element per line and full `repr` floats are kept as written, so
// that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use qc_matrix::Matrix;
    use qc_shell::{
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        H2O_CCPVDZ,
        H2O_STO3G,
    };
    use super::*;
    use crate::test_utils::EriTensorSystem;
    use crate::two_electron::electron_repulsion_quartet;

    /// Absolute tolerance for single elements. The largest error against the mpmath reference
    /// values is 2.7e-15, on the largest element, 4.8 Eₕ (four O 1s functions in STO-3G).
    const ELEMENT_TOLERANCE: f64 = 5e-15;

    /// Relative tolerance for the sums over all unique elements (largest deviation from PySCF
    /// 5.1e-15).
    const SUM_TOLERANCE: f64 = 1e-13;

    /// Computes the tensor with an unlimited budget.
    fn compute(basis: &AoBasis, screening_threshold: f64) -> EriTensor<'_> {
        EriTensor::compute(basis, screening_threshold, &MemoryBudget::unlimited()).unwrap()
    }

    #[test]
    fn test_memory_is_reserved_and_released() {
        // H2O STO-3G: 406 unique elements, 3248 bytes.
        let basis = H2O_STO3G.basis();
        let bytes = 406 * size_of::<f64>();
        let budget = MemoryBudget::new(bytes + 10);
        let _held = budget.reserve(10, "other data").unwrap();
        let tensor = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        assert!(std::ptr::eq(tensor.basis(), &basis));
        assert_eq!(budget.used(), bytes + 10);
        drop(tensor);
        assert_eq!(budget.used(), 10);

        // One byte short: the error names the tensor and the sizes, and nothing stays reserved.
        let budget = MemoryBudget::new(bytes - 1);
        let error = EriTensor::compute(&basis, 0.0, &budget).unwrap_err();
        assert_eq!(
            error,
            MemoryError::ExceedsBudget {
                purpose: "electron-repulsion tensor".to_owned(),
                requested: bytes,
                available: bytes - 1,
                limit: bytes - 1,
            }
        );
        assert_eq!(budget.used(), 0);
    }

    /// The unscreened H2O cc-pVDZ tensor, computed once for all tests that need it.
    fn ccpvdz_full() -> &'static EriTensor<'static> {
        static BASIS: OnceLock<AoBasis> = OnceLock::new();
        static TENSOR: OnceLock<EriTensor<'static>> = OnceLock::new();
        TENSOR.get_or_init(|| compute(BASIS.get_or_init(|| H2O_CCPVDZ.basis()), 0.0))
    }

    fn check_against_reference(name: &str, tensor: &EriTensor, system: &EriTensorSystem) {
        assert_eq!(tensor.as_slice().len(), system.n_unique, "{name}: number of unique elements");
        for &([i, j, k, l], expected) in system.elements {
            let computed = tensor.get(i, j, k, l);
            assert_approx_eq!(abs => computed, expected, ELEMENT_TOLERANCE, "{name} ({i} {j}|{k} {l})");
        }
        let sum: f64 = tensor.as_slice().iter().sum();
        let sum_of_squares: f64 = tensor.as_slice().iter().map(|x| x * x).sum();
        assert_approx_eq!(sum, system.sum, SUM_TOLERANCE, "{name} sum");
        assert_approx_eq!(sum_of_squares, system.sum_of_squares, SUM_TOLERANCE, "{name} sum of squares");
    }

    #[test]
    fn test_vs_reference() {
        // Single elements from mpmath, sums over the whole tensor from PySCF.
        let basis = H2O_STO3G.basis();
        let sto3g = compute(&basis, 0.0);
        // Every unique element is listed for STO-3G, in packed order.
        assert_eq!(H2O_STO3G.elements.len(), H2O_STO3G.n_unique);
        check_against_reference("H2O STO-3G", &sto3g, &H2O_STO3G);
        check_against_reference("H2O cc-pVDZ", ccpvdz_full(), &H2O_CCPVDZ);
    }

    #[test]
    fn test_shells_sharing_primitives() {
        // Three groups of shells with common primitives, next to a single shell. Every shell
        // quartet must agree with the reference kernel, which knows no groups.
        let (a, b, c) = ([0.1, -0.2, 0.3], [0.9, 0.6, -0.5], [-0.7, 0.4, 1.0]);
        let basis: AoBasis = [
            (a, 1, ShellKind::Cartesian, vec![4.0, 1.1, 0.3], vec![0.2, 0.5, 0.4]),
            (a, 1, ShellKind::Cartesian, vec![4.0, 1.1, 0.3], vec![-0.1, 0.3, 0.9]),
            (a, 1, ShellKind::Cartesian, vec![0.3], vec![1.0]),
            (b, 2, ShellKind::Spherical, vec![1.6, 0.5], vec![0.4, 0.7]),
            (b, 2, ShellKind::Spherical, vec![0.5], vec![1.0]),
            (c, 0, ShellKind::Spherical, vec![6.0, 0.8], vec![0.3, 0.8]),
            (c, 0, ShellKind::Spherical, vec![0.8, 0.2], vec![0.6, 0.5]),
            (c, 1, ShellKind::Spherical, vec![0.7], vec![1.0]),
        ]
        .into_iter()
        .map(|(center, l, kind, exponents, coefficients)| Shell::new(center, l, kind, exponents, coefficients).unwrap())
        .collect();
        let shells = basis.shells();
        assert_eq!(ShellGroup::split(shells).len(), 4);

        let tensor = compute(&basis, 0.0);
        let pairs: Vec<[usize; 2]> = (0..shells.len()).flat_map(|a| (0..=a).map(move |b| [a, b])).collect();
        for (bra, &[a, b]) in pairs.iter().enumerate() {
            for &[c, d] in &pairs[..=bra] {
                let expected = electron_repulsion_quartet([a, b, c, d].map(|s| &shells[s]));
                let mut expected = expected.iter();
                for i in basis.functions(a) {
                    for j in basis.functions(b) {
                        for k in basis.functions(c) {
                            for l in basis.functions(d) {
                                assert_approx_eq!(
                                    abs => tensor.get(i, j, k, l),
                                    *expected.next().unwrap(),
                                    ELEMENT_TOLERANCE,
                                    "({i} {j}|{k} {l})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_packed_order_and_index_symmetry() {
        // The STO-3G reference lists all unique elements in packed order, so element n of the
        // slice must be the n-th listed one, and `get` must return it for all 8 index orders.
        let basis = H2O_STO3G.basis();
        let tensor = compute(&basis, 0.0);
        for (n, &([i, j, k, l], _)) in H2O_STO3G.elements.iter().enumerate() {
            let value = tensor.as_slice()[n];
            for [p, q, r, s] in [
                [i, j, k, l],
                [j, i, k, l],
                [i, j, l, k],
                [j, i, l, k],
                [k, l, i, j],
                [l, k, i, j],
                [k, l, j, i],
                [l, k, j, i],
            ] {
                assert_eq!(tensor.get(p, q, r, s), value, "({p}{q}|{r}{s}) is element {n}");
            }
        }
    }

    #[test]
    fn test_pair_matrix_is_positive_semidefinite() {
        // M[ij, kl] = (ij|kl) is the Coulomb metric between the densities φ_i φ_j, so it is
        // positive semi-definite. A pivoted Cholesky decomposition stopped at diagonal residuals
        // below 1e-12 then reproduces M to about that size; a negative eigenvalue would leave a
        // residual of its magnitude.
        let tensor = ccpvdz_full();
        let n_pairs = triangle_len(tensor.n_functions());
        let metric = Matrix::from_fn(n_pairs, n_pairs, |p, q| tensor.as_slice()[symmetric_index(p, q)]);
        let factor = pivoted_cholesky(&metric, 1e-12);
        let residual = metric - &factor * factor.transpose();
        let largest = residual.as_slice().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(largest < 1e-11, "largest residual {largest:e} (rank {})", factor.ncols());
    }

    /// Returns `L` (`n × rank`) with `M ≈ L Lᵀ`, by Cholesky decomposition with diagonal
    /// pivoting, stopping when the largest remaining diagonal element is below `tolerance`.
    fn pivoted_cholesky(m: &Matrix, tolerance: f64) -> Matrix {
        let n = m.nrows();
        let mut diagonal: Vec<f64> = (0..n).map(|i| m[(i, i)]).collect();
        let mut columns: Vec<Vec<f64>> = Vec::new();
        loop {
            let (pivot, &largest) = diagonal
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .expect("non-empty matrix");
            if largest < tolerance {
                break;
            }
            let column: Vec<f64> = (0..n)
                .map(|i| {
                    let previous: f64 = columns.iter().map(|c| c[i] * c[pivot]).sum();
                    (m[(i, pivot)] - previous) / largest.sqrt()
                })
                .collect();
            for (d, x) in diagonal.iter_mut().zip(&column) {
                *d -= x * x;
            }
            columns.push(column);
        }
        Matrix::from_fn(n, columns.len(), |i, k| columns[k][i])
    }

    #[test]
    fn test_screening_drops_only_small_elements() {
        // Two STO-3G waters 15 bohr apart: densities φ_i φ_j with i and j on different molecules
        // are tiny, so their shell pairs get small Schwarz bounds. (Single H2O in cc-pVDZ is too
        // compact for any bound product to fall below 1e-3.) Screened elements must be zero
        // and below τ in magnitude. All others may differ from the unscreened tensor only by the
        // dropped primitive pairs, at most 0.01 τ (Q_ab + Q_cd) with Q ≤ √4.8 (O 1s).
        let monomer = H2O_STO3G.basis();
        let shifted = H2O_STO3G.shells.iter().map(|s| {
            let center = [s.center[0], s.center[1], s.center[2] + 15.0];
            Shell::new(center, s.l, s.kind, s.exponents.to_vec(), s.coefficients.to_vec()).unwrap()
        });
        let dimer: AoBasis = monomer.shells().iter().cloned().chain(shifted).collect();
        let full = compute(&dimer, 0.0);
        for threshold in [EriTensor::DEFAULT_SCREENING_THRESHOLD, 1e-6, 1e-3] {
            let screened = compute(&dimer, threshold);
            let mut n_dropped = 0;
            for (n, (&kept, &exact)) in screened.as_slice().iter().zip(full.as_slice()).enumerate() {
                if kept == 0.0 && exact != 0.0 {
                    assert!(exact.abs() < threshold, "τ = {threshold}: element {n} dropped, exact {exact}");
                    n_dropped += 1;
                } else {
                    let tolerance = 0.05 * threshold + ELEMENT_TOLERANCE;
                    assert_approx_eq!(abs => kept, exact, tolerance, "τ = {threshold}: element {n}");
                }
            }
            assert!(
                n_dropped > 0,
                "τ = {threshold} should drop some elements of the distant dimer"
            );
        }
    }

    #[test]
    fn test_drop_negligible_primitives() {
        // Contracted s functions 6 bohr apart. The bounds are dominated by exp(−αβ/p R²): e⁻³⁶⁰ for
        // the exponents (20, 20), e⁻⁶⁵ = 3e-29 for (20, 2) and (2, 20), e⁻³⁶ = 2e-16 for (2, 2),
        // and at least e⁻⁷ = 8e-4 for the five pairs with an exponent of 0.2.
        let shell = |x: f64| {
            let (exponents, coefficients) = (vec![20.0, 2.0, 0.2], vec![0.2, 0.5, 0.5]);
            Shell::new([x, 0.0, 0.0], 0, ShellKind::Spherical, exponents, coefficients).unwrap()
        };
        let [a, b] = [0.0, 6.0].map(|x| ShellGroup::new(&shell(x)));
        let mut kernel = EriKernel::new(0);
        let full = || ShellPair::new(&a, &b);
        for (threshold, n_kept) in [(0.0, 9), (1e-22, 6), (1e-12, 5), (1e-6, 5), (1e3, 0)] {
            let reduced = drop_negligible_primitives(&mut kernel, full(), threshold);
            assert_eq!(reduced.primitives().len(), n_kept, "threshold {threshold:e}");
            // ‖ρ − ρ'‖ < threshold for the full density ρ and the reduced one ρ', so the norms
            // √(ρ|ρ) and √(ρ'|ρ') differ by less.
            let change = schwarz_bound(&mut kernel, &full()) - schwarz_bound(&mut kernel, &reduced);
            assert!(change.abs() < threshold + 1e-15, "threshold {threshold:e}: {change:e}");
        }
    }

    #[test]
    fn test_no_shells() {
        let basis = AoBasis::new(Vec::new());
        let tensor = compute(&basis, EriTensor::DEFAULT_SCREENING_THRESHOLD);
        assert_eq!((tensor.n_functions(), tensor.as_slice().len()), (0, 0));
    }

    #[test]
    #[should_panic(expected = "the screening threshold must be finite and non-negative")]
    fn test_negative_threshold_panics() {
        compute(&H2O_STO3G.basis(), -1e-12);
    }

    #[test]
    #[should_panic(expected = "out of range for 7 functions")]
    fn test_get_out_of_range_panics() {
        // (7 0|0 0) would map to a valid packed position of an 8-function basis.
        compute(&H2O_STO3G.basis(), 0.0).get(7, 0, 0, 0);
    }
}
