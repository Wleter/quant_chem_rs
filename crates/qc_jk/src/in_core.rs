//! Coulomb and exchange matrices from an electron-repulsion tensor held in memory.

use qc_integral::EriTensor;
use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_shell::AoBasis;

use crate::symmetric::{
    IndexSymmetry,
    packed_density,
    symmetrised_all,
    unpacked,
};
use crate::{
    Jk,
    JkBuilder,
    JkRequest,
};

/// A [`JkBuilder`] that contracts the densities with a stored [`EriTensor`].
///
/// Each [`build`](JkBuilder::build) goes once through the `~N⁴/8` unique integrals, whatever the
/// number of densities, and runs on one thread. Integrals screened out of the tensor count as
/// zero. The basis is that of the tensor, which it borrows.
///
/// # Examples
///
/// ```
/// use qc_integral::EriTensor;
/// use qc_jk::{
///     InCoreJk,
///     JkBuilder,
///     JkRequest,
/// };
/// use qc_matrix::Matrix;
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// let s = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.8], vec![1.0])?;
/// let basis = AoBasis::new(vec![s]);
/// let eri = EriTensor::compute(&basis, 0.0, &MemoryBudget::unlimited())?;
/// let repulsion = eri.get(0, 0, 0, 0);
///
/// // With a single basis function, J and K are both D (00|00).
/// let density = Matrix::from_column_major(1, 1, vec![2.0]);
/// let jk = InCoreJk::new(eri).build(&[density.as_ref()], JkRequest::JK);
/// assert_eq!(jk[0].j.as_ref().unwrap()[(0, 0)], 2.0 * repulsion);
/// assert_eq!(jk[0].k.as_ref().unwrap()[(0, 0)], 2.0 * repulsion);
///
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct InCoreJk<'a> {
    eri: EriTensor<'a>,
}

impl<'a> InCoreJk<'a> {
    /// Creates a builder that uses the integrals in `eri`.
    pub fn new(eri: EriTensor<'a>) -> Self {
        Self { eri }
    }

    /// Returns the electron-repulsion tensor.
    pub fn eri(&self) -> &EriTensor<'a> {
        &self.eri
    }
}

impl JkBuilder for InCoreJk<'_> {
    fn basis(&self) -> &AoBasis {
        self.eri.basis()
    }

    fn build(&mut self, densities: &[MatrixRef<'_>], request: JkRequest) -> Vec<Jk> {
        let n = self.eri.n_functions();
        let densities = symmetrised_all(densities, n, IndexSymmetry::Symmetric);
        let packed: Vec<Vec<f64>> = densities.iter().map(packed_density).collect();
        let mut coulomb: Vec<Option<Coulomb>> = packed
            .iter()
            .map(|density| request.includes_j().then(|| Coulomb::new(density)))
            .collect();
        let mut exchange: Vec<Option<Exchange>> = densities
            .iter()
            .map(|density| request.includes_k().then(|| Exchange::new(density)))
            .collect();

        self.for_each_row(|ij, (i, j), row| {
            for coulomb in coulomb.iter_mut().flatten() {
                coulomb.add_row(ij, row);
            }
            for exchange in exchange.iter_mut().flatten() {
                exchange.add_row(i, j, row);
            }
        });

        coulomb
            .into_iter()
            .zip(exchange)
            .map(|(coulomb, exchange)| Jk {
                j: coulomb.map(|coulomb| unpacked(&coulomb.values, n)),
                k: exchange.map(|exchange| exchange.into_matrix(IndexSymmetry::Symmetric)),
            })
            .collect()
    }

    fn antisymmetric_exchange(&mut self, densities: &[MatrixRef<'_>]) -> Vec<Matrix> {
        let densities = symmetrised_all(densities, self.eri.n_functions(), IndexSymmetry::Antisymmetric);
        let mut exchange: Vec<Exchange> = densities.iter().map(Exchange::new).collect();
        self.for_each_row(|_, (i, j), row| {
            for exchange in &mut exchange {
                exchange.add_row(i, j, row);
            }
        });
        let exchange = exchange.into_iter();
        exchange
            .map(|exchange| exchange.into_matrix(IndexSymmetry::Antisymmetric))
            .collect()
    }
}

impl InCoreJk<'_> {
    /// Calls `add` for every pair `ij` of functions with its index, the functions `i ≥ j` and the
    /// elements `(ij|kl)` with `kl ≤ ij`.
    fn for_each_row(&self, mut add: impl FnMut(usize, (usize, usize), &[f64])) {
        // The packed tensor is the lower triangle of the matrix (ij|kl) over function pairs, so
        // row ij follows row ij − 1 and has ij + 1 elements.
        let mut remaining = self.eri.as_slice();
        let pairs = (0..self.eri.n_functions()).flat_map(|i| (0..=i).map(move |j| (i, j)));
        for (ij, pair) in pairs.enumerate() {
            let (row, rest) = remaining.split_at(ij + 1);
            remaining = rest;
            add(ij, pair, row);
        }
    }
}

/// Accumulates the Coulomb matrix of one density from the rows of a triangle of integrals.
///
/// Both matrices are packed over the function pairs `kl` with `k ≥ l`, in the order of the
/// triangle.
pub(crate) struct Coulomb<'a> {
    /// The density as given by [`packed_density`] or, for another order of the pairs, by
    /// [`packed_over`](crate::symmetric::packed_over).
    density: &'a [f64],
    /// `J_kl`.
    pub(crate) values: Vec<f64>,
}

impl<'a> Coulomb<'a> {
    pub(crate) fn new(density: &'a [f64]) -> Self {
        Self {
            values: vec![0.0; density.len()],
            density,
        }
    }

    /// Adds the contributions of `row`, the elements `(ij|kl)` with `kl ≤ ij`: each one to
    /// `J_ij`, and those with `kl < ij` also to `J_kl` as `(kl|ij)`.
    pub(crate) fn add_row(&mut self, ij: usize, row: &[f64]) {
        let sum = dot_axpy(&row[..ij], &self.density[..ij], self.density[ij], &mut self.values[..ij]);
        self.values[ij] += sum + row[ij] * self.density[ij];
    }
}

/// Accumulates the exchange matrix of one density from the rows of a triangle of integrals.
///
/// A unique element `(ij|kl)` enters `K_μν = Σ (μλ|νσ) D_λσ` once for each of its distinct index
/// orders. The orders with the pair `ij` first, `(μλ) = (ij)` or `(ji)` and `(νσ) = (kl)` or
/// `(lk)`, are added to a matrix `H`. Those with `kl` first have `μ` and `ν` exchanged and give
/// `Hᵀ` if `D` is symmetric, so `K = H + Hᵀ`, and `−Hᵀ` if it is antisymmetric. For `ij = kl` both
/// groups are the same orders, and the element is added to `H` with half its value.
pub(crate) struct Exchange<'a> {
    pub(crate) density: &'a Matrix,
    /// `H` stored with `H_μν` at `(ν, μ)`, so that the inner loop over `ν` is contiguous.
    pub(crate) half: Matrix,
}

impl<'a> Exchange<'a> {
    pub(crate) fn new(density: &'a Matrix) -> Self {
        Self {
            density,
            half: Matrix::zeros(density.nrows(), density.ncols()),
        }
    }

    /// Adds the contributions of `row`, the elements `(ij|kl)` with `kl ≤ ij`.
    fn add_row(&mut self, i: usize, j: usize, row: &[f64]) {
        // Distinct orders (μ, λ) of the first pair.
        let orders = [(i, j), (j, i)];
        let orders = if i == j { &orders[..1] } else { &orders[..] };

        // For k < i the row has all l ≤ k, for k = i only l ≤ j, where l = j is the pair ij.
        let mut remaining = row;
        for k in 0..i {
            let (elements, rest) = remaining.split_at(k + 1);
            remaining = rest;
            for &(mu, lambda) in orders {
                self.add_off_diagonal(mu, lambda, k, &elements[..k]);
                self.add(mu, lambda, k, k, elements[k]);
            }
        }
        for &(mu, lambda) in orders {
            self.add_off_diagonal(mu, lambda, i, &remaining[..j]);
            for &(nu, sigma) in orders {
                self.add(mu, lambda, nu, sigma, 0.5 * remaining[j]);
            }
        }
    }

    /// Adds `(μλ|kl)` for `l = 0, 1, …` below `k`, given by `elements`, in both orders of `kl`:
    /// `(μλ|kl) D_λl` to `H_μk` and `(μλ|lk) D_λk` to `H_μl`.
    fn add_off_diagonal(&mut self, mu: usize, lambda: usize, k: usize, elements: &[f64]) {
        let n = self.density.nrows();
        let density = &self.density.as_slice()[lambda * n..][..n];
        let half = &mut self.half.as_mut_slice()[mu * n..][..n];
        let len = elements.len();
        half[k] += dot_axpy(elements, &density[..len], density[k], &mut half[..len]);
    }

    /// Adds the single element `(μλ|νσ)` of the given `value`, `(μλ|νσ) D_λσ` to `H_μν`.
    pub(crate) fn add(&mut self, mu: usize, lambda: usize, nu: usize, sigma: usize, value: f64) {
        self.half[(nu, mu)] += value * self.density[(sigma, lambda)];
    }

    /// Returns `K` for a density with the given `symmetry`, `D_σλ = sign · D_λσ`.
    ///
    /// The elements are contracted with `D_σλ`, which gives `sign · H`, and the orders with `kl`
    /// first give `sign · Hᵀ`. So `K = H + sign · Hᵀ` is `sign · (sign · H) + (sign · H)ᵀ`.
    pub(crate) fn into_matrix(self, symmetry: IndexSymmetry) -> Matrix {
        let (n, sign) = (self.half.nrows(), symmetry.sign());
        Matrix::from_fn(n, n, |i, j| self.half[(i, j)] + sign * self.half[(j, i)])
    }
}

/// Returns `Σ_n v_n x_n` and adds `alpha · v_n` to each `y_n`, in one pass over `v`.
///
/// The slices must have equal lengths. The sum is accumulated in independent lanes, because a
/// single running sum fixes the order of the additions and prevents vectorisation.
pub(crate) fn dot_axpy(v: &[f64], x: &[f64], alpha: f64, y: &mut [f64]) -> f64 {
    const LANES: usize = 8;
    debug_assert!(v.len() == x.len() && v.len() == y.len(), "slices of different lengths");

    let (v_chunks, v_tail) = v.as_chunks::<LANES>();
    let (x_chunks, x_tail) = x.as_chunks::<LANES>();
    let (y_chunks, y_tail) = y.as_chunks_mut::<LANES>();

    let mut sums = [0.0; LANES];
    for ((v, x), y) in v_chunks.iter().zip(x_chunks).zip(y_chunks) {
        for lane in 0..LANES {
            sums[lane] += v[lane] * x[lane];
            y[lane] += alpha * v[lane];
        }
    }
    let mut sum: f64 = sums.iter().sum();
    for ((v, x), y) in v_tail.iter().zip(x_tail).zip(y_tail) {
        sum += v * x;
        *y += alpha * v;
    }
    sum
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
pub(crate) mod tests {
    use qc_shell::{
        AoBasis,
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::reference_values::{
        H2O_ATOMS,
        H2O_CARTESIAN,
        H2O_SPHERICAL,
        HIGH_L_CARTESIAN,
        HIGH_L_SPHERICAL,
    };
    use super::*;
    use crate::test_utils::{
        antisymmetric_matrix,
        build_jk,
        four_s,
        symmetric_matrix,
    };
    use qc_basis::test_utils::{
        CC_PVDZ,
        ao_basis,
        molecule,
    };

    /// Absolute tolerance against PySCF, in Eₕ. The largest deviation is 7.7e-14; every element
    /// is a sum of up to `N²` terms with cancellation.
    const PYSCF_TOLERANCE: f64 = 2e-13;

    /// A density with its Coulomb and exchange matrices. All three are symmetric and given by
    /// their rows up to the diagonal.
    pub(crate) struct JkReference {
        pub(super) n_functions: usize,
        pub(super) density: &'static [f64],
        pub(super) coulomb: &'static [f64],
        pub(super) exchange: &'static [f64],
    }

    impl JkReference {
        fn matrix(&self, packed: &[f64]) -> Matrix {
            let n = self.n_functions;
            assert_eq!(packed.len(), n * (n + 1) / 2);
            Matrix::from_fn(n, n, |i, j| {
                let (high, low) = (i.max(j), i.min(j));
                packed[high * (high + 1) / 2 + low]
            })
        }
    }

    fn builder(basis: &AoBasis) -> InCoreJk<'_> {
        InCoreJk::new(EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap())
    }

    /// Water in cc-pVDZ with all functions of the given kind.
    fn h2o(kind: ShellKind) -> AoBasis {
        ao_basis(&molecule(H2O_ATOMS, 0, 1), CC_PVDZ, kind)
    }

    /// Water in cc-pVDZ and its matrices, for the tests of other builders.
    pub(crate) fn h2o_with_reference(kind: ShellKind) -> (AoBasis, &'static JkReference) {
        let reference = match kind {
            ShellKind::Spherical => &H2O_SPHERICAL,
            ShellKind::Cartesian => &H2O_CARTESIAN,
        };
        (h2o(kind), reference)
    }

    /// The `HIGH_L` system of `reference_scripts/one_electron_integrals.py`: s, p, d, f, g on one
    /// centre and p, f on another.
    fn high_l(kind: ShellKind) -> AoBasis {
        let a = (0..=4).map(|l| ([0.1, -0.2, 0.3], l, [1.7, 0.45], [0.6, 0.5]));
        let b = [1, 3].map(|l| ([1.1, 0.7, -0.9], l, [0.9, 0.3], [0.4, 0.7]));
        a.chain(b)
            .map(|(center, l, exponents, coefficients)| {
                Shell::new(center, l, kind, exponents.to_vec(), coefficients.to_vec()).unwrap()
            })
            .collect()
    }

    pub(crate) fn check_vs_pyscf(name: &str, builder: &mut dyn JkBuilder, reference: &JkReference) {
        assert_eq!(builder.basis().n_functions(), reference.n_functions, "{name}");
        let (j, k) = build_jk(builder, &reference.matrix(reference.density));
        assert_approx_eq!(abs mat => j, reference.matrix(reference.coulomb), PYSCF_TOLERANCE, "{name} J");
        assert_approx_eq!(abs mat => k, reference.matrix(reference.exchange), PYSCF_TOLERANCE, "{name} K");
    }

    #[test]
    fn test_h2o_vs_pyscf() {
        check_vs_pyscf("H2O spherical", &mut builder(&h2o(ShellKind::Spherical)), &H2O_SPHERICAL);
    }

    #[test]
    #[ignore = "slow: integral tensors with g functions"]
    fn test_cartesian_and_high_l_vs_pyscf() {
        for (name, basis, reference) in [
            ("H2O Cartesian", h2o(ShellKind::Cartesian), H2O_CARTESIAN),
            ("high l spherical", high_l(ShellKind::Spherical), HIGH_L_SPHERICAL),
            ("high l Cartesian", high_l(ShellKind::Cartesian), HIGH_L_CARTESIAN),
        ] {
            check_vs_pyscf(name, &mut builder(&basis), &reference);
        }
    }

    #[test]
    fn test_basis_is_the_tensors() {
        let basis = four_s();
        assert!(std::ptr::eq(builder(&basis).basis(), &basis));
    }

    #[test]
    fn test_vs_definition() {
        // Direct sums over all N⁴ index orders.
        let basis = four_s();
        let mut builder = builder(&basis);
        let n = basis.n_functions();
        let (density, antisymmetric) = (symmetric_matrix(n, 0), antisymmetric_matrix(n, 0));
        let sum = |term: &dyn Fn(usize, usize) -> f64| -> f64 {
            (0..n)
                .flat_map(|l| (0..n).map(move |s| (l, s)))
                .map(|(l, s)| term(l, s))
                .sum()
        };
        let eri = builder.eri();
        let expected_j = Matrix::from_fn(n, n, |m, v| sum(&|l, s| eri.get(m, v, l, s) * density[(l, s)]));
        let expected_k = Matrix::from_fn(n, n, |m, v| sum(&|l, s| eri.get(m, l, v, s) * density[(l, s)]));
        let expected = Matrix::from_fn(n, n, |m, v| sum(&|l, s| eri.get(m, l, v, s) * antisymmetric[(l, s)]));
        let exchange = builder.antisymmetric_exchange(&[antisymmetric.as_ref()]);
        assert_approx_eq!(abs mat => exchange[0], expected, 1e-14, "K of an antisymmetric matrix");
        let (j, k) = build_jk(&mut builder, &density);
        assert_approx_eq!(abs mat => j, expected_j, 1e-14, "J");
        assert_approx_eq!(abs mat => k, expected_k, 1e-14, "K");
    }

    #[test]
    fn test_requests_and_several_densities() {
        // Each density gets the same matrices as alone, and only the requested ones.
        let basis = four_s();
        let mut builder = builder(&basis);
        let densities = [0, 1, 2].map(|seed| symmetric_matrix(4, seed));
        let views = densities.each_ref().map(Matrix::as_ref);
        let separate = densities.each_ref().map(|density| build_jk(&mut builder, density));
        for request in [JkRequest::J, JkRequest::K, JkRequest::JK] {
            let together = builder.build(&views, request);
            assert_eq!(together.len(), 3);
            for (jk, (j, k)) in together.iter().zip(&separate) {
                assert_eq!(jk.j.as_ref(), request.includes_j().then_some(j), "{request:?}");
                assert_eq!(jk.k.as_ref(), request.includes_k().then_some(k), "{request:?}");
            }
        }
        assert!(builder.build(&[], JkRequest::JK).is_empty());
    }

    #[test]
    fn test_linear_in_density() {
        let basis = four_s();
        let mut builder = builder(&basis);
        let n = basis.n_functions();
        let [a, b] = [0, 1].map(|seed| symmetric_matrix(n, seed));
        let combine = |x: &Matrix, y: &Matrix| Matrix::from_fn(n, n, |i, j| 0.7 * x[(i, j)] - 1.9 * y[(i, j)]);
        let (j_a, k_a) = build_jk(&mut builder, &a);
        let (j_b, k_b) = build_jk(&mut builder, &b);
        let (j, k) = build_jk(&mut builder, &combine(&a, &b));
        assert_approx_eq!(abs mat => j, combine(&j_a, &j_b), 1e-14, "J");
        assert_approx_eq!(abs mat => k, combine(&k_a, &k_b), 1e-14, "K");
    }

    #[test]
    fn test_energy_identities() {
        let basis = four_s();
        let mut builder = builder(&basis);
        let n = basis.n_functions();
        for seed in 0..5 {
            // tr(D J[D]) is twice the electrostatic self-energy of the charge density of D.
            let density = symmetric_matrix(n, seed);
            let (j, _) = build_jk(&mut builder, &density);
            assert!(density.elementwise_dot(&j) > 0.0, "seed {seed}");

            // For one occupied orbital, D = c cᵀ, exchange cancels the self-repulsion exactly.
            let orbital: Vec<f64> = (0..n).map(|i| ((seed + 2) as f64 * (i + 1) as f64).cos()).collect();
            let density = Matrix::from_fn(n, n, |i, j| orbital[i] * orbital[j]);
            let (j, k) = build_jk(&mut builder, &density);
            assert_approx_eq!(density.elementwise_dot(&j), density.elementwise_dot(&k), 1e-12, "seed {seed}");
        }
    }

    #[test]
    fn test_dot_axpy() {
        // Lengths below, at and above multiples of the lane count; exact in small integers.
        for len in [0, 1, 7, 8, 9, 16, 21] {
            let v: Vec<f64> = (0..len).map(|n| n as f64 + 1.0).collect();
            let x: Vec<f64> = (0..len).map(|n| 3.0 - n as f64).collect();
            let mut y: Vec<f64> = (0..len).map(|n| 2.0 * n as f64).collect();
            let expected_y: Vec<f64> = y.iter().zip(&v).map(|(y, v)| y - 2.0 * v).collect();
            let expected_sum: f64 = v.iter().zip(&x).map(|(v, x)| v * x).sum();
            assert_eq!(dot_axpy(&v, &x, -2.0, &mut y), expected_sum, "length {len}");
            assert_eq!(y, expected_y, "length {len}");
        }
    }

    #[test]
    fn test_no_functions() {
        let (j, k) = build_jk(&mut builder(&AoBasis::new(Vec::new())), &Matrix::zeros(0, 0));
        assert_eq!((j, k), (Matrix::zeros(0, 0), Matrix::zeros(0, 0)));
    }

    #[test]
    #[should_panic(expected = "square matrix over the 4 basis functions")]
    fn test_wrong_shape_panics() {
        builder(&four_s()).build(&[Matrix::zeros(4, 3).as_ref()], JkRequest::J);
    }

    #[test]
    #[should_panic(expected = "the density must be antisymmetric")]
    fn test_symmetric_density_for_antisymmetric_exchange_panics() {
        builder(&four_s()).antisymmetric_exchange(&[Matrix::identity(4).as_ref()]);
    }

    #[test]
    #[should_panic(expected = "the density must be symmetric")]
    fn test_asymmetric_density_panics() {
        let mut density = Matrix::identity(4);
        density[(2, 1)] = 1e-6;
        builder(&four_s()).build(&[density.as_ref()], JkRequest::K);
    }
}
