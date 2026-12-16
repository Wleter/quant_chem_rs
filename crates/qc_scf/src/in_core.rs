//! Coulomb and exchange matrices from an electron-repulsion tensor held in memory.

use qc_integral::EriTensor;
use qc_matrix::{
    Matrix,
    MatrixRef,
};

use crate::{
    Jk,
    JkBuilder,
    JkRequest,
};

/// Largest accepted `|D_μν − D_νμ|` relative to the largest element of `D`. It leaves room for
/// the rounding errors of a density computed as a matrix product.
const SYMMETRY_TOLERANCE: f64 = 1e-10;

/// A [`JkBuilder`] that contracts the densities with a stored [`EriTensor`].
///
/// Each [`build`](JkBuilder::build) goes once through the `~N⁴/8` unique integrals, whatever the
/// number of densities, and runs on one thread. Integrals screened out of the tensor count as
/// zero.
///
/// # Examples
///
/// ```
/// use qc_integral::{
///     EriTensor,
///     Shell,
///     ShellKind,
/// };
/// use qc_matrix::Matrix;
/// use qc_scf::{
///     InCoreJk,
///     JkBuilder,
///     JkRequest,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// let s = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.8], vec![1.0])?;
/// let eri = EriTensor::compute(&[s], 0.0, &MemoryBudget::unlimited())?;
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
pub struct InCoreJk {
    eri: EriTensor,
}

impl InCoreJk {
    /// Creates a builder that uses the integrals in `eri`.
    pub fn new(eri: EriTensor) -> Self {
        Self { eri }
    }

    /// Returns the electron-repulsion tensor.
    pub fn eri(&self) -> &EriTensor {
        &self.eri
    }
}

impl JkBuilder for InCoreJk {
    fn n_functions(&self) -> usize {
        self.eri.n_functions()
    }

    fn build(&mut self, densities: &[MatrixRef<'_>], request: JkRequest) -> Vec<Jk> {
        let n = self.n_functions();
        let densities: Vec<Matrix> = densities.iter().map(|&density| symmetrised(density, n)).collect();
        let mut coulomb: Vec<Option<Coulomb>> = densities
            .iter()
            .map(|density| request.includes_j().then(|| Coulomb::new(density)))
            .collect();
        let mut exchange: Vec<Option<Exchange>> = densities
            .iter()
            .map(|density| request.includes_k().then(|| Exchange::new(density)))
            .collect();

        // The packed tensor is the lower triangle of the matrix (ij|kl) over function pairs, so
        // row ij follows row ij − 1 and has ij + 1 elements.
        let mut remaining = self.eri.as_slice();
        for (ij, (i, j)) in (0..n).flat_map(|i| (0..=i).map(move |j| (i, j))).enumerate() {
            let (row, rest) = remaining.split_at(ij + 1);
            remaining = rest;
            for coulomb in coulomb.iter_mut().flatten() {
                coulomb.add_row(ij, row);
            }
            for exchange in exchange.iter_mut().flatten() {
                exchange.add_row(i, j, row);
            }
        }

        coulomb
            .into_iter()
            .zip(exchange)
            .map(|(coulomb, exchange)| Jk {
                j: coulomb.map(|coulomb| coulomb.into_matrix(n)),
                k: exchange.map(Exchange::into_matrix),
            })
            .collect()
    }
}

/// Returns `(D + Dᵀ)/2`.
///
/// # Panics
///
/// Panics if `density` is not `n × n` or not symmetric within [`SYMMETRY_TOLERANCE`].
fn symmetrised(density: MatrixRef<'_>, n: usize) -> Matrix {
    assert_eq!(
        (density.nrows(), density.ncols()),
        (n, n),
        "the density must be a square matrix over the {n} basis functions"
    );
    let mut largest = 0.0_f64;
    let mut asymmetry = 0.0_f64;
    let symmetric = Matrix::from_fn(n, n, |i, j| {
        let (x, y) = (density[(i, j)], density[(j, i)]);
        largest = largest.max(x.abs());
        asymmetry = asymmetry.max((x - y).abs());
        0.5 * (x + y)
    });
    assert!(
        asymmetry <= SYMMETRY_TOLERANCE * largest,
        "the density must be symmetric, but elements differ from their transposes by up to {asymmetry:e}"
    );
    symmetric
}

/// Accumulates the Coulomb matrix of one density from the rows of the packed tensor.
///
/// Matrices over function pairs `kl` (`k ≥ l`) are stored packed, at `k(k + 1)/2 + l`.
struct Coulomb {
    /// `D_kl + D_lk` for `k > l` and `D_kk`, so that a sum over `k ≥ l` covers all `k, l`.
    density: Vec<f64>,
    /// `J_kl`.
    values: Vec<f64>,
}

impl Coulomb {
    fn new(density: &Matrix) -> Self {
        let n = density.nrows();
        let density: Vec<f64> = (0..n)
            .flat_map(|k| (0..=k).map(move |l| if k == l { density[(k, k)] } else { 2.0 * density[(k, l)] }))
            .collect();
        Self {
            values: vec![0.0; density.len()],
            density,
        }
    }

    /// Adds the contributions of `row`, the elements `(ij|kl)` with `kl ≤ ij`: each one to
    /// `J_ij`, and those with `kl < ij` also to `J_kl` as `(kl|ij)`.
    fn add_row(&mut self, ij: usize, row: &[f64]) {
        let sum = dot_axpy(&row[..ij], &self.density[..ij], self.density[ij], &mut self.values[..ij]);
        self.values[ij] += sum + row[ij] * self.density[ij];
    }

    fn into_matrix(self, n: usize) -> Matrix {
        Matrix::from_fn(n, n, |i, j| {
            let (high, low) = (i.max(j), i.min(j));
            self.values[high * (high + 1) / 2 + low]
        })
    }
}

/// Accumulates the exchange matrix of one density from the rows of the packed tensor.
///
/// A unique element `(ij|kl)` enters `K_μν = Σ (μλ|νσ) D_λσ` once for each of its distinct index
/// orders. The orders with the pair `ij` first, `(μλ) = (ij)` or `(ji)` and `(νσ) = (kl)` or
/// `(lk)`, are added to a matrix `H`. Those with `kl` first have `μ` and `ν` exchanged and give
/// `Hᵀ` because `D` is symmetric, so `K = H + Hᵀ`. For `ij = kl` both groups are the same
/// orders, and the element is added to `H` with half its value.
struct Exchange<'a> {
    density: &'a Matrix,
    /// `H` stored with `H_μν` at `(ν, μ)`, so that the inner loop over `ν` is contiguous.
    half: Matrix,
}

impl<'a> Exchange<'a> {
    fn new(density: &'a Matrix) -> Self {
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
    fn add(&mut self, mu: usize, lambda: usize, nu: usize, sigma: usize, value: f64) {
        self.half[(nu, mu)] += value * self.density[(sigma, lambda)];
    }

    fn into_matrix(self) -> Matrix {
        let n = self.half.nrows();
        Matrix::from_fn(n, n, |i, j| self.half[(i, j)] + self.half[(j, i)])
    }
}

/// Returns `Σ_n v_n x_n` and adds `alpha · v_n` to each `y_n`, in one pass over `v`.
///
/// The slices must have equal lengths. The sum is accumulated in independent lanes, because a
/// single running sum fixes the order of the additions and prevents vectorisation.
fn dot_axpy(v: &[f64], x: &[f64], alpha: f64, y: &mut [f64]) -> f64 {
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
mod tests {
    use qc_basis::BasisSet;
    use qc_integral::{
        Shell,
        ShellKind,
    };
    use qc_molecule::{
        Atom,
        Element,
        Molecule,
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

    const CC_PVDZ: &str = include_str!("../../qc_basis/test_data/cc-pvdz_h_o.json");

    /// Absolute tolerance against PySCF, in Eₕ. The largest deviation is 7.7e-14; every element
    /// is a sum of up to `N²` terms with cancellation.
    const PYSCF_TOLERANCE: f64 = 2e-13;

    /// A density with its Coulomb and exchange matrices. All three are symmetric and given by
    /// their rows up to the diagonal.
    pub(super) struct JkReference {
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

    fn builder(shells: &[Shell]) -> InCoreJk {
        InCoreJk::new(EriTensor::compute(shells, 0.0, &MemoryBudget::unlimited()).unwrap())
    }

    /// Water in cc-pVDZ with all functions of the given kind.
    fn h2o(kind: ShellKind) -> InCoreJk {
        let atoms = H2O_ATOMS
            .iter()
            .map(|&(symbol, position)| Atom::new(Element::from_symbol(symbol).unwrap(), position))
            .collect();
        let molecule = Molecule::new(atoms, 0, 1).unwrap();
        let mut basis = BasisSet::from_bse_json(CC_PVDZ).unwrap();
        basis.set_kind(kind);
        builder(&basis.molecule_shells(&molecule).unwrap())
    }

    /// The `HIGH_L` system of `reference_scripts/one_electron_integrals.py`: s, p, d, f, g on one
    /// centre and p, f on another.
    fn high_l(kind: ShellKind) -> InCoreJk {
        let a = (0..=4).map(|l| ([0.1, -0.2, 0.3], l, [1.7, 0.45], [0.6, 0.5]));
        let b = [1, 3].map(|l| ([1.1, 0.7, -0.9], l, [0.9, 0.3], [0.4, 0.7]));
        let shells: Vec<Shell> = a
            .chain(b)
            .map(|(center, l, exponents, coefficients)| {
                Shell::new(center, l, kind, exponents.to_vec(), coefficients.to_vec()).unwrap()
            })
            .collect();
        builder(&shells)
    }

    /// Four s functions at positions without symmetry, so that all unique integrals differ.
    fn four_s() -> InCoreJk {
        let shells: Vec<Shell> = [
            ([0.0, 0.0, 0.0], 1.1),
            ([0.9, 0.2, -0.3], 0.6),
            ([-0.4, 1.3, 0.5], 0.8),
            ([0.3, -0.7, 1.6], 0.4),
        ]
        .into_iter()
        .map(|(center, exponent)| Shell::new(center, 0, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap())
        .collect();
        builder(&shells)
    }

    /// A symmetric matrix without structure, different for each `seed`.
    fn symmetric_matrix(n: usize, seed: usize) -> Matrix {
        Matrix::from_fn(n, n, |i, j| {
            ((seed + 1) as f64 * 1.7 + (i * j) as f64 * 2.3 + (i + j) as f64).sin()
        })
    }

    /// Returns `tr(A B)` for symmetric matrices.
    fn trace_product(a: &Matrix, b: &Matrix) -> f64 {
        a.as_slice().iter().zip(b.as_slice()).map(|(x, y)| x * y).sum()
    }

    fn build_jk(builder: &mut InCoreJk, density: &Matrix) -> (Matrix, Matrix) {
        let jk = builder.build(&[density.as_ref()], JkRequest::JK).pop().unwrap();
        (jk.j.unwrap(), jk.k.unwrap())
    }

    fn check_vs_pyscf(name: &str, mut builder: InCoreJk, reference: &JkReference) {
        assert_eq!(builder.n_functions(), reference.n_functions, "{name}");
        let (j, k) = build_jk(&mut builder, &reference.matrix(reference.density));
        assert_approx_eq!(abs mat => j, reference.matrix(reference.coulomb), PYSCF_TOLERANCE, "{name} J");
        assert_approx_eq!(abs mat => k, reference.matrix(reference.exchange), PYSCF_TOLERANCE, "{name} K");
    }

    #[test]
    fn test_h2o_vs_pyscf() {
        check_vs_pyscf("H2O spherical", h2o(ShellKind::Spherical), &H2O_SPHERICAL);
    }

    #[test]
    #[ignore = "slow: integral tensors with g functions"]
    fn test_cartesian_and_high_l_vs_pyscf() {
        check_vs_pyscf("H2O Cartesian", h2o(ShellKind::Cartesian), &H2O_CARTESIAN);
        check_vs_pyscf("high l spherical", high_l(ShellKind::Spherical), &HIGH_L_SPHERICAL);
        check_vs_pyscf("high l Cartesian", high_l(ShellKind::Cartesian), &HIGH_L_CARTESIAN);
    }

    #[test]
    fn test_vs_definition() {
        // Direct sums over all N⁴ index orders.
        let mut builder = four_s();
        let n = builder.n_functions();
        let density = symmetric_matrix(n, 0);
        let sum = |term: &dyn Fn(usize, usize) -> f64| -> f64 {
            (0..n)
                .flat_map(|l| (0..n).map(move |s| (l, s)))
                .map(|(l, s)| term(l, s))
                .sum()
        };
        let eri = builder.eri();
        let expected_j = Matrix::from_fn(n, n, |m, v| sum(&|l, s| eri.get(m, v, l, s) * density[(l, s)]));
        let expected_k = Matrix::from_fn(n, n, |m, v| sum(&|l, s| eri.get(m, l, v, s) * density[(l, s)]));
        let (j, k) = build_jk(&mut builder, &density);
        assert_approx_eq!(abs mat => j, expected_j, 1e-14, "J");
        assert_approx_eq!(abs mat => k, expected_k, 1e-14, "K");
    }

    #[test]
    fn test_requests_and_several_densities() {
        // Each density gets the same matrices as alone, and only the requested ones.
        let mut builder = four_s();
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
        let mut builder = four_s();
        let n = builder.n_functions();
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
        let mut builder = four_s();
        let n = builder.n_functions();
        for seed in 0..5 {
            // tr(D J[D]) is twice the electrostatic self-energy of the charge density of D.
            let density = symmetric_matrix(n, seed);
            let (j, _) = build_jk(&mut builder, &density);
            assert!(trace_product(&density, &j) > 0.0, "seed {seed}");

            // For one occupied orbital, D = c cᵀ, exchange cancels the self-repulsion exactly.
            let orbital: Vec<f64> = (0..n).map(|i| ((seed + 2) as f64 * (i + 1) as f64).cos()).collect();
            let density = Matrix::from_fn(n, n, |i, j| orbital[i] * orbital[j]);
            let (j, k) = build_jk(&mut builder, &density);
            assert_approx_eq!(trace_product(&density, &j), trace_product(&density, &k), 1e-12, "seed {seed}");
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
        let (j, k) = build_jk(&mut builder(&[]), &Matrix::zeros(0, 0));
        assert_eq!((j, k), (Matrix::zeros(0, 0), Matrix::zeros(0, 0)));
    }

    #[test]
    #[should_panic(expected = "square matrix over the 4 basis functions")]
    fn test_wrong_shape_panics() {
        four_s().build(&[Matrix::zeros(4, 3).as_ref()], JkRequest::J);
    }

    #[test]
    #[should_panic(expected = "the density must be symmetric")]
    fn test_asymmetric_density_panics() {
        let mut density = Matrix::identity(4);
        density[(2, 1)] = 1e-6;
        four_s().build(&[density.as_ref()], JkRequest::K);
    }
}
