//! Density fitting: products of basis functions expanded in an auxiliary basis.

use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_parallel::{
    SharedSums,
    Threads,
};
use qc_shell::{
    AoBasis,
    function_offsets,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};
use thiserror::Error;

use crate::eri_kernel::{
    EriKernel,
    quartet_cost,
};
use crate::eri_tensor::{
    EriTensor,
    PRIMITIVE_THRESHOLD_FACTOR,
    symmetric_index,
    triangle_len,
};
use crate::screened_pairs::ScreenedPairs;
use crate::shell_group::ShellGroup;
use crate::shell_pair::ShellPair;

/// Smallest accepted eigenvalue of the matrix `(P|Q)` between auxiliary functions scaled to
/// `(P|P) = 1`.
///
/// Rounding errors `ε ≈ 1e-15` of the integrals enter the fitted ones as up to `ε/√λ` for an
/// eigenvalue `λ`, so this value keeps them at about 1e-10. The eigenvalues of the usual auxiliary
/// basis sets are larger, e.g. at least 1e-6 for water in def2-universal-jkfit.
const LINEAR_DEPENDENCE_THRESHOLD: f64 = 1e-10;

/// What the budget is asked for.
pub(crate) const PURPOSE: &str = "density-fitting vectors";

/// Error returned by [`EriFactors::density_fitting`](crate::EriFactors::density_fitting) and
/// [`EriFactorBlocks::density_fitting`](crate::EriFactorBlocks::density_fitting).
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DensityFittingError {
    /// The vectors don't fit in the memory budget or can't be allocated.
    #[error(transparent)]
    Memory(#[from] MemoryError),
    /// The matrix of the Coulomb integrals between the auxiliary functions could not be
    /// diagonalised.
    #[error("cannot orthogonalise the auxiliary basis")]
    Metric(#[from] EigenError),
}

/// Returns the vectors `L = B W` over the packed function pairs of `basis`, one after another, with
/// `B_ij,Q = (ij|Q)` for the functions `Q` of `auxiliary` and `W Wᵀ = V⁻¹` for `V_PQ = (P|Q)`.
///
/// The fitted product `Σ_P d_P P` with `d = V⁻¹ (P|ij)` is the projection of `φ_i φ_j` onto the
/// auxiliary functions in the Coulomb norm `√(ρ|ρ)`. A projection doesn't increase norms, so
/// neglecting a product of the norm `q` changes a fitted integral with a product of the norm `q'`
/// by at most `q q'`, however close to linearly dependent the auxiliary functions are.
pub(super) fn fit(
    basis: &AoBasis,
    auxiliary: &AoBasis,
    budget: &MemoryBudget,
) -> Result<(Vec<f64>, MemoryReservation), DensityFittingError> {
    const THRESHOLD: f64 = EriTensor::DEFAULT_SCREENING_THRESHOLD;
    let integrals = AuxiliaryIntegrals::new(basis, auxiliary);
    let threads = Threads::serial();
    let [mut kernel] = integrals.kernels(&threads).try_into().expect("there is one thread");
    let transformation = inverse_square_root(&integrals.metric(&threads))?;

    let n_rows = triangle_len(basis.n_functions());
    let n_vectors = transformation.ncols();
    let len = n_rows.saturating_mul(n_vectors);
    let (mut vectors, reservation) = budget.filled_vec(len, 0.0, PURPOSE)?;

    let pairs = ScreenedPairs::new(basis, PRIMITIVE_THRESHOLD_FACTOR * THRESHOLD);
    let pairs = pairs.pairs();
    let largest = pairs.iter().map(|pair| pair.bound()).fold(0.0, f64::max);
    // The pairs of one group `a` with all `b ≤ a` make up consecutive rows.
    for pairs in pairs.chunk_by(|x, y| x.functions()[0] == y.functions()[0]) {
        let functions = &pairs[0].functions()[0];
        let rows = triangle_len(functions.start)..triangle_len(functions.end);
        let mut block = Matrix::zeros(rows.len(), auxiliary.n_functions());
        for pair in pairs.iter().filter(|pair| pair.bound() * largest >= THRESHOLD) {
            let [a, b] = pair.functions();
            integrals.for_each(&mut kernel, pair.shell_pair(), |position, q, value| {
                let (i, j) = (a.start + position / b.len(), b.start + position % b.len());
                if i >= j {
                    block[(symmetric_index(i, j) - rows.start, q)] = value;
                }
            });
        }
        let block = block * &transformation;
        for (p, column) in block.as_slice().chunks_exact(rows.len()).enumerate() {
            vectors[p * n_rows..][rows.clone()].copy_from_slice(column);
        }
    }
    Ok((vectors, reservation))
}

/// The auxiliary functions, prepared for integrals with one of them as a charge density.
///
/// Each one is treated as its product with the constant function 1, so `(ij|Q)` and `(P|Q)` are
/// four-centre integrals of the [`EriKernel`].
#[derive(Debug)]
pub(crate) struct AuxiliaryIntegrals {
    /// Only cloned, see [`kernels`](Self::kernels).
    kernel: EriKernel,
    /// The groups of auxiliary functions, each with the index of its first function.
    groups: Vec<(usize, ShellPair)>,
    n_functions: usize,
}

impl AuxiliaryIntegrals {
    /// Prepares the functions of `auxiliary` for integrals with products of functions of `basis`.
    fn new(basis: &AoBasis, auxiliary: &AoBasis) -> Self {
        Self::from_groups(basis, &ShellGroup::split(auxiliary.shells()))
    }

    /// Prepares the functions of `groups`, numbered one group after the other, for integrals with
    /// products of functions of `basis`.
    pub(crate) fn from_groups(basis: &AoBasis, groups: &[ShellGroup]) -> Self {
        let max_l = basis.shells().iter().map(|shell| shell.l()).max().unwrap_or(0);
        let max_auxiliary_l = groups.iter().map(ShellGroup::l).max().unwrap_or(0);
        let offsets = function_offsets(groups.iter().map(ShellGroup::n_functions));
        Self {
            kernel: EriKernel::new(max_auxiliary_l.max(2 * max_l)),
            groups: offsets
                .into_iter()
                .zip(groups)
                .map(|(offset, group)| (offset, ShellPair::new(group, &ShellGroup::one(group.center()))))
                .collect(),
            n_functions: groups.iter().map(ShellGroup::n_functions).sum(),
        }
    }

    /// Returns a kernel for [`for_each`](Self::for_each) for each of the `threads`.
    pub(crate) fn kernels(&self, threads: &Threads) -> Vec<EriKernel> {
        vec![self.kernel.clone(); threads.n_threads()]
    }

    /// Calls `store(position, q, value)` for the integral of every product in `pair`, at `position`
    /// in it, with every auxiliary function `q`, computed by one of the [`kernels`](Self::kernels).
    pub(crate) fn for_each(&self, kernel: &mut EriKernel, pair: &ShellPair, mut store: impl FnMut(usize, usize, f64)) {
        let n_products = pair.n_functions();
        for (start, group) in &self.groups {
            let n_group = group.n_functions();
            if quartet_cost(group, pair) < quartet_cost(pair, group) {
                let block = kernel.compute(group, pair);
                for (q, row) in block.chunks_exact(n_products).enumerate() {
                    for (position, &value) in row.iter().enumerate() {
                        store(position, start + q, value);
                    }
                }
            } else {
                let block = kernel.compute(pair, group);
                for (position, row) in block.chunks_exact(n_group).enumerate() {
                    for (q, &value) in row.iter().enumerate() {
                        store(position, start + q, value);
                    }
                }
            }
        }
    }

    /// Returns the matrix `(P|Q)`.
    pub(crate) fn metric(&self, threads: &Threads) -> Matrix {
        let n = self.n_functions;
        let mut metric = Matrix::zeros(n, n);
        let sums = SharedSums::new(metric.as_mut_slice());
        // The last groups have the most others before them, so they come first.
        threads.map_with(&mut self.kernels(threads), (0..self.groups.len()).rev(), |kernel, i| {
            let (p_start, p) = &self.groups[i];
            for (q_start, q) in &self.groups[..=i] {
                let block = kernel.compute(p, q);
                for (row, values) in block.chunks_exact(q.n_functions()).enumerate() {
                    for (column, &value) in values.iter().enumerate() {
                        let (row, column) = (p_start + row, q_start + column);
                        sums.add(row + column * n, value);
                        // The block of a group with itself has both orders.
                        if p_start != q_start {
                            sums.add(column + row * n, value);
                        }
                    }
                }
            }
        });
        metric
    }
}

/// Returns `W` with `W Wᵀ = V⁻¹` for the positive definite `metric` `V`, with a column for each
/// eigenvector of `V` scaled to a unit diagonal.
///
/// Eigenvectors with eigenvalues below [`LINEAR_DEPENDENCE_THRESHOLD`] are left out. They are the
/// combinations of auxiliary functions that nearly vanish.
pub(crate) fn inverse_square_root(metric: &Matrix) -> Result<Matrix, EigenError> {
    let n = metric.nrows();
    let scale: Vec<f64> = (0..n).map(|p| metric[(p, p)].sqrt().recip()).collect();
    let scaled = Matrix::from_fn(n, n, |p, q| scale[p] * metric[(p, q)] * scale[q]);
    let eigen = scaled.as_ref().symmetric_eigen()?;
    // The eigenvalues are in ascending order.
    let first = eigen.values.partition_point(|&value| value < LINEAR_DEPENDENCE_THRESHOLD);
    Ok(Matrix::from_fn(n, n - first, |p, k| {
        scale[p] * eigen.vectors[(p, first + k)] / eigen.values[first + k].sqrt()
    }))
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_shell::{
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::reference_values::{
        H2O_AUXILIARY,
        H2O_CCPVDZ,
        H2O_FITTED,
    };
    use super::*;
    use crate::EriFactors;
    use crate::eri_factors::test_utils::{
        diatomic,
        errors,
        even_tempered,
        shell,
    };
    use crate::test_utils::ShellData;
    use crate::two_electron::{
        electron_repulsion_quartet,
        mixed_shells,
    };

    /// The shells of a basis or an auxiliary basis.
    pub(super) struct FittingBasis {
        pub(super) shells: &'static [ShellData],
    }

    impl FittingBasis {
        fn basis(&self) -> AoBasis {
            self.shells.iter().map(ShellData::shell).collect()
        }
    }

    /// Fitted integrals as a matrix over function pairs.
    pub(super) struct FittedElements {
        /// Some elements with their row and column.
        pub(super) elements: &'static [([usize; 2], f64)],
        /// The sum of all elements.
        pub(super) sum: f64,
    }

    fn fitted<'a>(basis: &'a AoBasis, auxiliary: &AoBasis) -> EriFactors<'a> {
        EriFactors::density_fitting(basis, auxiliary, &MemoryBudget::unlimited()).unwrap()
    }

    fn integrals(factors: &EriFactors<'_>) -> Matrix {
        factors.vectors() * factors.vectors().transpose()
    }

    #[test]
    fn test_h2o_vs_pyscf() {
        let (basis, auxiliary) = (H2O_CCPVDZ.basis(), H2O_AUXILIARY.basis());
        let factors = fitted(&basis, &auxiliary);
        assert_eq!(factors.n_vectors(), auxiliary.n_functions());
        let integrals = integrals(&factors);
        for &([ij, kl], expected) in H2O_FITTED.elements {
            assert_approx_eq!(abs => integrals[(ij, kl)], expected, 1e-13, "element {ij}, {kl}");
        }
        assert_approx_eq!(integrals.as_slice().iter().sum::<f64>(), H2O_FITTED.sum, 1e-12);
    }

    #[test]
    fn test_integrals_vs_reference_kernel() {
        // The reference kernel has no function 1, but an s function this wide is constant over the
        // other ones, equal to its coefficient.
        let one = shell([0.0; 3], 0, &[1e-24], &[1.0]);
        let scale = one.coefficients()[0].recip();
        let auxiliary = mixed_shells([0.3, -0.2, 0.4]);
        let basis = diatomic(2.5);
        let integrals = AuxiliaryIntegrals::new(&basis, &AoBasis::new(auxiliary.clone()));
        let mut kernel = integrals.kernel.clone();

        let shells = basis.shells();
        for [a, b] in [[0, 0], [3, 2], [5, 4], [9, 1], [11, 5]] {
            let pair = ShellPair::new(&ShellGroup::new(&shells[a]), &ShellGroup::new(&shells[b]));
            let mut computed = Matrix::zeros(pair.n_functions(), integrals.n_functions);
            integrals.for_each(&mut kernel, &pair, |position, q, value| computed[(position, q)] = value);
            let mut start = 0;
            for (index, q) in auxiliary.iter().enumerate() {
                let expected = electron_repulsion_quartet([&shells[a], &shells[b], q, &one]);
                for (n, value) in expected.iter().enumerate() {
                    let element = (n / q.n_functions(), start + n % q.n_functions());
                    assert_approx_eq!(abs => computed[element], scale * value, 1e-13, "({a} {b}|{index}), {n}");
                }
                start += q.n_functions();
            }
        }

        let metric = integrals.metric(&Threads::serial());
        let functions = AoBasis::new(auxiliary.clone());
        for (i, p) in auxiliary.iter().enumerate() {
            for (j, q) in auxiliary.iter().enumerate() {
                let expected = electron_repulsion_quartet([p, &one, q, &one]);
                for (n, value) in expected.iter().enumerate() {
                    let row = functions.functions(i).start + n / q.n_functions();
                    let column = functions.functions(j).start + n % q.n_functions();
                    let expected = scale * scale * value;
                    assert_approx_eq!(abs => metric[(row, column)], expected, 1e-13, "({i}|{j}), {n}");
                }
            }
        }
    }

    #[test]
    fn test_exact_if_the_auxiliary_functions_contain_all_products() {
        // The product of two primitives is a combination of Cartesian functions with the sum of the
        // exponents, up to the sum of the angular momenta, on the centre between them.
        let primitives = [([0.0; 3], 0, 1.1), ([0.0, 0.4, 1.3], 1, 0.7), ([-0.9, 0.2, 0.5], 1, 0.5)];
        let basis: AoBasis = primitives
            .iter()
            .map(|&(center, l, a)| shell(center, l, &[a], &[1.0]))
            .collect();
        let auxiliary: AoBasis = (0..3)
            .flat_map(|i| (0..=i).map(move |j| [primitives[i], primitives[j]]))
            .flat_map(|[(x, l_x, a), (y, l_y, b)]| {
                let center = std::array::from_fn(|k| (a * x[k] + b * y[k]) / (a + b));
                (0..=l_x + l_y).map(move |l| Shell::new(center, l, ShellKind::Cartesian, vec![a + b], vec![1.0]).unwrap())
            })
            .collect();
        let error = errors(&fitted(&basis, &auxiliary)).max_abs();
        assert!(error < 1e-11, "{error:e}");
    }

    #[test]
    fn test_errors_of_a_projection() {
        // More auxiliary functions never increase the error of a diagonal element, which is the
        // squared norm of the part of the product that they don't describe.
        let basis = diatomic(2.5);
        let mut previous = errors(&fitted(&basis, &AoBasis::new(Vec::new())));
        for n in [2, 4, 6] {
            let errors = errors(&fitted(&basis, &even_tempered(2.5, n)));
            for ij in 0..errors.nrows() {
                let error = errors[(ij, ij)];
                assert!(
                    -1e-11 < error && error < previous[(ij, ij)] + 1e-11,
                    "{n}, pair {ij}: {error:e}"
                );
            }
            previous = errors;
        }
    }

    #[test]
    fn test_linearly_dependent_auxiliary_functions() {
        // Repeated functions add nothing, and neither does their exact dependence do any harm.
        let basis = diatomic(2.5);
        let single = even_tempered(2.5, 4);
        let repeated: AoBasis = single.shells().iter().chain(single.shells()).cloned().collect();
        let (expected, factors) = (fitted(&basis, &single), fitted(&basis, &repeated));
        assert_eq!(factors.n_vectors(), expected.n_vectors());
        assert_approx_eq!(abs mat => integrals(&factors), integrals(&expected), 1e-11);
    }

    #[test]
    fn test_distant_atoms() {
        // Products of functions on different atoms are negligible: neglected ones are exactly zero.
        let basis: AoBasis = [0.0, 40.0]
            .map(|z| shell([0.0, 0.0, z], 0, &[0.8], &[1.0]))
            .into_iter()
            .collect();
        let auxiliary: AoBasis = [0.0, 40.0]
            .map(|z| shell([0.0, 0.0, z], 0, &[1.6], &[1.0]))
            .into_iter()
            .collect();
        let factors = fitted(&basis, &auxiliary);
        assert!((0..2).all(|p| factors.vectors()[(1, p)] == 0.0));
        assert!(errors(&factors).max_abs() < 1e-13);
        // Far apart, (00|11) is the repulsion of two unit charges.
        assert_approx_eq!(integrals(&factors)[(0, 2)], 1.0 / 40.0, 1e-12);
    }

    #[test]
    fn test_memory_is_reserved_and_released() {
        let (basis, auxiliary) = (diatomic(2.5), even_tempered(2.5, 2));
        let bytes = triangle_len(basis.n_functions()) * auxiliary.n_functions() * size_of::<f64>();
        let budget = MemoryBudget::new(bytes);
        let factors = EriFactors::density_fitting(&basis, &auxiliary, &budget).unwrap();
        assert!(std::ptr::eq(factors.basis(), &basis));
        assert_eq!(budget.used(), bytes);
        drop(factors);
        assert_eq!(budget.used(), 0);

        let budget = MemoryBudget::new(bytes - 1);
        let error = EriFactors::density_fitting(&basis, &auxiliary, &budget).unwrap_err();
        assert!(matches!(
            error,
            DensityFittingError::Memory(MemoryError::ExceedsBudget { requested, .. }) if requested == bytes
        ));
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn test_no_functions() {
        let (empty, some) = (AoBasis::new(Vec::new()), diatomic(2.5));
        let n_pairs = triangle_len(some.n_functions());
        for (basis, auxiliary, n_pairs) in [(&empty, &some, 0), (&some, &empty, n_pairs), (&empty, &empty, 0)] {
            let factors = fitted(basis, auxiliary);
            assert_eq!((factors.vectors().nrows(), factors.n_vectors()), (n_pairs, 0));
        }
    }

    #[test]
    fn test_metric_that_is_not_finite() {
        let metric = Matrix::from_fn(2, 2, |p, q| if p == q { 1.0 } else { f64::NAN });
        assert_eq!(inverse_square_root(&metric), Err(EigenError::NotFinite));
    }
}
