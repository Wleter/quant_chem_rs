//! Coulomb and exchange matrices from integrals over symmetry-adapted functions held in memory.

use std::ops::Range;

use qc_integral::{
    EriBlocks,
    EriTriangle,
    PairBlock,
};
use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_shell::AoBasis;

use crate::in_core::{
    Coulomb,
    Exchange,
    dot_axpy,
};
use crate::symmetric::{
    packed_over,
    symmetrised,
};
use crate::{
    Jk,
    JkBuilder,
    JkRequest,
};

/// The elements of a density between two irreps count as zero if all are below this times its
/// largest element.
///
/// For a density with the symmetry of the molecule these elements are only rounding errors of the
/// products it was computed by, up to about 2 `f64::EPSILON` of the largest element in the
/// iterations and stability analyses of small molecules. If they are larger, the integrals are
/// contracted with them, which costs only time. Leaving them out changes an element of `J` or `K`
/// by at most the sum of the absolute integrals times the bound: below 1e-13 of the largest density
/// element for He–H2 in aug-cc-pVTZ, where these sums are up to 32 Eₕ.
const NEGLIGIBLE: f64 = 8.0 * f64::EPSILON;

/// A [`JkBuilder`] that contracts the densities with stored [`EriBlocks`], the integrals over
/// symmetry-adapted functions without those that vanish by symmetry.
///
/// Densities and matrices refer to the functions of the basis, as for every builder, and a density
/// can be any symmetric matrix. If it has the symmetry of the molecule, as in the iterations of
/// Hartree–Fock, most of the integrals are not needed: with `n` irreps of similar size, `J` takes
/// `1/n²` and `K` about `2/n²` of those an [`InCoreJk`](crate::InCoreJk) goes through. Without any
/// symmetry it takes all that are stored, `1/n`.
///
/// Each [`build`](JkBuilder::build) goes at most once through the integrals, whatever the number of
/// densities, and runs on one thread. Integrals screened out count as zero.
///
/// # Method
///
/// The symmetry-adapted functions `φ̃_p = Σ_μ U_μp φ_μ` have the integrals `(pq|rs)`. With the
/// density `D = U D̃ Uᵀ`, `Σ_λσ (μν|λσ) D_λσ` between two of them is `J̃_pq = Σ_rs (pq|rs) D̃_rs`, and
/// likewise for `K`. So the density is transformed as `D̃ = U⁻¹ D U⁻ᵀ`, and the matrices, which
/// obey `J̃ = Uᵀ J U`, as `J = U⁻ᵀ J̃ U⁻¹`. The inverse matters for Cartesian shells, where `U` is
/// not orthogonal. It combines only the functions of a shell and its image, so the transformations
/// take about `N²` operations.
///
/// # Examples
///
/// ```
/// use qc_integral::EriBlocks;
/// use qc_jk::{
///     BlockJk,
///     JkBuilder,
///     JkRequest,
/// };
/// use qc_matrix::Matrix;
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_symmetry::{
///     PlanarSymmetry,
///     Symmetry,
///     SymmetryAdaptedBasis,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// // The functions x, y and z of a p shell in the plane z = 0.
/// let p = Shell::new([0.0; 3], 1, ShellKind::Spherical, vec![0.8], vec![1.0])?;
/// let basis = AoBasis::new(vec![p]);
/// let plane = PlanarSymmetry::new([0.0; 3], [0.0, 0.0, 1.0]);
/// let adapted = SymmetryAdaptedBasis::new(&Symmetry::Planar(plane), &basis);
/// let eri = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::unlimited())?;
///
/// // Two electrons in z repel each other, and exchange cancels the half of it between equal spins.
/// let density = Matrix::from_fn(3, 3, |i, j| if (i, j) == (2, 2) { 2.0 } else { 0.0 });
/// let jk = BlockJk::new(eri).build(&[density.as_ref()], JkRequest::JK);
/// let (j, k) = (jk[0].j.as_ref().unwrap(), jk[0].k.as_ref().unwrap());
/// assert!((j[(2, 2)] - k[(2, 2)]).abs() < 1e-14);
/// assert!(j[(0, 0)] > k[(0, 0)] && k[(0, 0)] > 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct BlockJk<'a> {
    eri: EriBlocks<'a>,
    /// For each function in the order of the storage, its row of `U⁻¹`.
    rows: Vec<SparseVector>,
    /// The columns of `U⁻¹`, whose elements are in the order of the storage.
    columns: Vec<SparseVector>,
    /// The functions of each irrep in the order of the storage.
    irreps: Vec<Range<usize>>,
    /// The pairs of functions of each triangle of the integrals.
    pairs: Vec<Vec<(usize, usize)>>,
}

/// The indices and values of the elements of a vector that are not zero.
type SparseVector = Vec<(usize, f64)>;

impl<'a> BlockJk<'a> {
    /// Creates a builder that uses the integrals in `eri`.
    pub fn new(eri: EriBlocks<'a>) -> Self {
        let mut n = 0;
        let irreps: Vec<Range<usize>> = eri
            .irreps()
            .iter()
            .map(|(_, functions)| {
                let start = n;
                n += functions.len();
                start..n
            })
            .collect();
        let inverse = eri.adapted_basis().inverse_transform();
        let order: Vec<usize> = eri.irreps().iter().flat_map(|(_, functions)| functions).copied().collect();
        let inverse = Matrix::from_fn(n, n, |p, mu| inverse[(order[p], mu)]);
        let pairs = eri.triangles().map(|triangle| {
            let blocks = triangle.pair_blocks.iter();
            let pairs = blocks.flat_map(|block| {
                let (p_functions, q_functions) = (irreps[block.p].clone(), irreps[block.q].clone());
                let same = block.p == block.q;
                p_functions.flat_map(move |p| {
                    let q_end = if same { p + 1 } else { q_functions.end };
                    (q_functions.start..q_end).map(move |q| (p, q))
                })
            });
            pairs.collect()
        });
        Self {
            rows: sparse_columns(inverse.transpose()),
            columns: sparse_columns(inverse.as_ref()),
            pairs: pairs.collect(),
            irreps,
            eri,
        }
    }

    /// Returns the integrals.
    pub fn eri(&self) -> &EriBlocks<'a> {
        &self.eri
    }
}

impl JkBuilder for BlockJk<'_> {
    fn basis(&self) -> &AoBasis {
        self.eri.adapted_basis().basis()
    }

    fn build(&mut self, densities: &[MatrixRef<'_>], request: JkRequest) -> Vec<Jk> {
        let n = self.basis().n_functions();
        let densities: Vec<BlockDensity> = densities
            .iter()
            .map(|&density| BlockDensity::new(transformed(&symmetrised(density, n), &self.rows), &self.irreps))
            .collect();
        let mut coulomb: Vec<Option<Matrix>> = densities
            .iter()
            .map(|_| request.includes_j().then(|| Matrix::zeros(n, n)))
            .collect();
        let mut exchange: Vec<Option<Exchange>> = densities
            .iter()
            .map(|density| request.includes_k().then(|| Exchange::new(&density.matrix)))
            .collect();

        for (triangle, pairs) in self.eri.triangles().zip(&self.pairs) {
            self.add_triangle(&triangle, pairs, &densities, &mut coulomb, &mut exchange);
        }

        coulomb
            .into_iter()
            .zip(exchange)
            .map(|(coulomb, exchange)| Jk {
                j: coulomb.map(|coulomb| transformed(&coulomb, &self.columns)),
                k: exchange.map(|exchange| transformed(&exchange.into_matrix(), &self.columns)),
            })
            .collect()
    }
}

impl BlockJk<'_> {
    /// Adds the contributions of the integrals in `triangle`, between the given `pairs`, to the
    /// matrices of all `densities` in the functions of the storage.
    fn add_triangle(
        &self,
        triangle: &EriTriangle<'_>,
        pairs: &[(usize, usize)],
        densities: &[BlockDensity],
        coulomb: &mut [Option<Matrix>],
        exchange: &mut [Option<Exchange<'_>>],
    ) {
        let blocks = triangle.pair_blocks;
        // An element (pq|rs) contributes to J only if the density connects p with q or r with s,
        // whose irreps have the same product.
        let mut packed: Vec<Option<Coulomb>> = densities
            .iter()
            .zip(&*coulomb)
            .map(|(density, coulomb)| {
                let is_needed = coulomb.is_some() && blocks.iter().any(|block| density.connects[block.p][block.q]);
                is_needed.then(|| Coulomb::new(packed_over(&density.matrix, pairs.iter().copied())))
            })
            .collect();

        let ends = blocks.iter().skip(1).map(|block| block.start).chain([pairs.len()]);
        for (index, (bra, end)) in blocks.iter().zip(ends).enumerate() {
            let kets: Vec<Vec<KetBlock>> = densities
                .iter()
                .zip(&*exchange)
                .map(|(density, exchange)| match exchange {
                    Some(_) => self.exchange_kets(density, &blocks[..=index]),
                    None => Vec::new(),
                })
                .collect();
            if packed.iter().all(Option::is_none) && kets.iter().all(Vec::is_empty) {
                continue;
            }
            for pq in bra.start..end {
                let row = &triangle.values[pq * (pq + 1) / 2..][..=pq];
                for packed in packed.iter_mut().flatten() {
                    packed.add_row(pq, row);
                }
                for (exchange, kets) in exchange.iter_mut().flatten().zip(&kets) {
                    exchange.add_row_of_blocks(pairs[pq], row, kets);
                }
            }
        }

        for (coulomb, packed) in coulomb.iter_mut().zip(packed) {
            if let (Some(coulomb), Some(packed)) = (coulomb, packed) {
                for (&(p, q), &value) in pairs.iter().zip(&packed.values) {
                    coulomb[(p, q)] = value;
                    coulomb[(q, p)] = value;
                }
            }
        }
    }

    /// Returns the blocks of pairs `rs` whose integrals `(pq|rs)` contribute to the exchange matrix
    /// of `density`, for the pairs `pq` of the last one of `blocks`.
    fn exchange_kets(&self, density: &BlockDensity, blocks: &[PairBlock]) -> Vec<KetBlock> {
        let bra = blocks.last().expect("the blocks end with that of the pairs pq");
        let kets = blocks.iter().filter_map(|ket| {
            // The first order of p and q takes the density between q and s and between p and r, the
            // second one that between p and s and between q and r. If the density has a definite
            // irrep, both parts of an order are needed or none.
            let is_needed = |x: usize, y: usize| density.connects[y][ket.q] || density.connects[x][ket.p];
            let orders = match (is_needed(bra.p, bra.q), is_needed(bra.q, bra.p)) {
                (true, true) => 0..2,
                (true, false) => 0..1,
                (false, true) => 1..2,
                (false, false) => return None,
            };
            Some(KetBlock {
                start: ket.start,
                r: self.irreps[ket.p].clone(),
                s: self.irreps[ket.q].clone(),
                orders,
                is_bra: ket == bra,
            })
        });
        kets.collect()
    }
}

/// Pairs `rs` whose integrals with the pairs `pq` of a block contribute to an exchange matrix.
struct KetBlock {
    /// The index of the first pair in the triangle.
    start: usize,
    /// The functions of the irrep of `r`.
    r: Range<usize>,
    /// The functions of the irrep of `s`.
    s: Range<usize>,
    /// Which of the orders `pq` and `qp` contribute.
    orders: Range<usize>,
    /// Whether these are the pairs `pq` themselves, so that a row ends at `rs = pq`.
    is_bra: bool,
}

/// The parts for integrals in blocks. An element `(pq|rs)` enters `H` for the same index orders as
/// without blocks, where `μλ` is `pq` or `qp`. They are grouped differently, by the density they
/// take.
impl Exchange<'_> {
    /// Adds the contributions of `row`, the elements `(pq|rs)` with `rs ≤ pq` of a triangle, for
    /// the pairs `rs` in `kets`.
    fn add_row_of_blocks(&mut self, (p, q): (usize, usize), row: &[f64], kets: &[KetBlock]) {
        let distinct_orders = [(p, q), (q, p)];
        let distinct_orders = if p == q { &distinct_orders[..1] } else { &distinct_orders[..] };
        for ket in kets {
            let orders = if p == q {
                distinct_orders
            } else {
                &distinct_orders[ket.orders.clone()]
            };
            let is_triangle = ket.r == ket.s;
            let r_end = if ket.is_bra { p } else { ket.r.end };
            let mut remaining = &row[ket.start..];
            for r in ket.r.start..r_end {
                let n_s = if is_triangle { r - ket.s.start } else { ket.s.len() };
                let (elements, rest) = remaining.split_at(n_s);
                let (diagonal, rest) = if is_triangle { rest.split_at(1) } else { (&[][..], rest) };
                self.add_elements(orders, r, ket.s.start, elements, diagonal.first());
                remaining = rest;
            }
            if ket.is_bra {
                // The row of r = p ends with the pair pq itself.
                let (elements, last) = remaining.split_at(q - ket.s.start);
                self.add_elements(orders, p, ket.s.start, elements, None);
                for &(mu, lambda) in distinct_orders {
                    for &(nu, sigma) in distinct_orders {
                        self.add(mu, lambda, nu, sigma, 0.5 * last[0]);
                    }
                }
            }
        }
    }

    /// Adds `(xy|rs)` for `s = first, first + 1, …`, given by `elements`, for each of the `orders`
    /// `(x, y)`: `(xy|rs) D_ys` to `H_xr` and, for the other order of both pairs, `(yx|sr) D_xr` to
    /// `H_ys`. The `diagonal` element `(xy|rr)` has only the first of the two.
    ///
    /// The orders are that of a pair with `x ≥ y`, the opposite one, or both in this sequence.
    fn add_elements(&mut self, orders: &[(usize, usize)], r: usize, first: usize, elements: &[f64], diagonal: Option<&f64>) {
        let n = self.density.nrows();
        let density = |x: usize| &self.density.as_slice()[x * n..][..n];
        let half = self.half.as_mut_slice();
        let functions = first..first + elements.len();
        match *orders {
            [(x, y)] => {
                let (density_x, density_y) = (density(x), density(y));
                let target = &mut half[y * n..][functions.clone()];
                let mut sum = dot_axpy(elements, &density_y[functions], density_x[r], target);
                if let Some(diagonal) = diagonal {
                    sum += diagonal * density_y[r];
                }
                half[x * n + r] += sum;
            }
            [(p, q), _] => {
                let (density_p, density_q) = (density(p), density(q));
                let (half_q, half_p) = half.split_at_mut(p * n);
                let (half_q, half_p) = (&mut half_q[q * n..][..n], &mut half_p[..n]);
                let mut sums = dot_axpy_twice(
                    elements,
                    [&density_q[functions.clone()], &density_p[functions.clone()]],
                    [density_p[r], density_q[r]],
                    &mut half_q[functions.clone()],
                    &mut half_p[functions],
                );
                if let Some(diagonal) = diagonal {
                    sums[0] += diagonal * density_q[r];
                    sums[1] += diagonal * density_p[r];
                }
                half_p[r] += sums[0];
                half_q[r] += sums[1];
            }
            _ => unreachable!("a pair has one or two orders"),
        }
    }
}

/// Does the work of two calls of [`dot_axpy`] with the same `v` in one pass over it: returns
/// `Σ_n v_n x_n` for both `x`, and adds `alpha[0] · v_n` to `y0_n` and `alpha[1] · v_n` to `y1_n`.
fn dot_axpy_twice(v: &[f64], x: [&[f64]; 2], alpha: [f64; 2], y0: &mut [f64], y1: &mut [f64]) -> [f64; 2] {
    const LANES: usize = 8;
    debug_assert!(
        [x[0].len(), x[1].len(), y0.len(), y1.len()] == [v.len(); 4],
        "slices of different lengths"
    );

    let (v_chunks, v_tail) = v.as_chunks::<LANES>();
    let [(x0_chunks, x0_tail), (x1_chunks, x1_tail)] = x.map(|x| x.as_chunks::<LANES>());
    let (y0_chunks, y0_tail) = y0.as_chunks_mut::<LANES>();
    let (y1_chunks, y1_tail) = y1.as_chunks_mut::<LANES>();

    let mut sums = [[0.0; LANES]; 2];
    let chunks = v_chunks.iter().zip(x0_chunks).zip(x1_chunks).zip(y0_chunks).zip(y1_chunks);
    for ((((v, x0), x1), y0), y1) in chunks {
        for lane in 0..LANES {
            sums[0][lane] += v[lane] * x0[lane];
            sums[1][lane] += v[lane] * x1[lane];
            y0[lane] += alpha[0] * v[lane];
            y1[lane] += alpha[1] * v[lane];
        }
    }
    let mut sums = sums.map(|sums| sums.iter().sum::<f64>());
    let tails = v_tail.iter().zip(x0_tail).zip(x1_tail).zip(y0_tail).zip(y1_tail);
    for ((((v, x0), x1), y0), y1) in tails {
        sums[0] += v * x0;
        sums[1] += v * x1;
        *y0 += alpha[0] * v;
        *y1 += alpha[1] * v;
    }
    sums
}

/// A density over the functions of the storage.
struct BlockDensity {
    /// The density, with exact zeros between irreps that it doesn't connect.
    matrix: Matrix,
    /// Whether the elements between functions of two irreps differ from zero.
    connects: Vec<Vec<bool>>,
}

impl BlockDensity {
    /// Sets the elements of the symmetric `matrix` between two of the `irreps` to zero if they are
    /// [`NEGLIGIBLE`].
    fn new(mut matrix: Matrix, irreps: &[Range<usize>]) -> Self {
        let n = matrix.nrows();
        let largest = matrix.max_abs();
        // An infinite element has to reach the result, so then nothing but zeros is negligible.
        let negligible = if largest.is_finite() { NEGLIGIBLE * largest } else { 0.0 };
        let connects = irreps.iter().map(|columns| {
            let connects = irreps.iter().map(|rows| {
                let is_zero = columns.clone().all(|j| {
                    let elements = &matrix.as_slice()[j * n..][rows.clone()];
                    // False for NaN, which has to reach the result.
                    elements.iter().all(|x| x.abs() <= negligible)
                });
                if is_zero {
                    for j in columns.clone() {
                        matrix.as_mut_slice()[j * n..][rows.clone()].fill(0.0);
                    }
                }
                !is_zero
            });
            connects.collect()
        });
        Self {
            connects: connects.collect(),
            matrix,
        }
    }
}

/// Returns the elements of each column of `matrix` that are not zero.
fn sparse_columns(matrix: MatrixRef<'_>) -> Vec<SparseVector> {
    let columns = (0..matrix.ncols()).map(|j| {
        let elements = (0..matrix.nrows()).map(|i| (i, matrix[(i, j)]));
        elements.filter(|&(_, x)| x != 0.0).collect()
    });
    columns.collect()
}

/// Returns `Vᵀ S V` for the symmetric matrix `symmetric` = `S` and the columns of `V`.
fn transformed(symmetric: &Matrix, columns: &[SparseVector]) -> Matrix {
    let (n, n_columns) = (symmetric.nrows(), columns.len());
    let mut result = Matrix::zeros(n_columns, n_columns);
    let elements = result.as_mut_slice();
    // The column q of S V.
    let mut product = vec![0.0; n];
    for (q, column) in columns.iter().enumerate() {
        product.fill(0.0);
        for &(k, factor) in column {
            for (sum, x) in product.iter_mut().zip(&symmetric.as_slice()[k * n..][..n]) {
                *sum += factor * x;
            }
        }
        for (p, column) in columns[..=q].iter().enumerate() {
            let element = column.iter().map(|&(k, factor)| factor * product[k]).sum();
            elements[p + q * n_columns] = element;
            elements[q + p * n_columns] = element;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_integral::EriTensor;
    use qc_shell::{
        Shell,
        ShellKind,
    };
    use qc_symmetry::{
        Irrep,
        PlanarSymmetry,
        Symmetry,
        SymmetryAdaptedBasis,
    };
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::*;
    use crate::InCoreJk;
    use crate::in_core::tests::{
        check_vs_pyscf,
        h2o_with_reference,
    };
    use crate::test_utils::{
        build_jk,
        four_s,
        symmetric_matrix,
    };

    const H2O: [(&str, [f64; 3]); 3] = [
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ];
    /// In no coordinate plane.
    const HNO_TILTED: [(&str, [f64; 3]); 3] = [("H", [1.5, 1.2, 0.3]), ("N", [0.0, 0.0, 0.0]), ("O", [-0.6, 0.9, 2.0])];
    const CO: [(&str, [f64; 3]); 2] = [("C", [0.0, 0.0, -1.2]), ("O", [0.0, 0.0, 0.93])];
    const N2: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])];
    /// Off the origin and along (1, 2, 2).
    const N2_TILTED: [(&str, [f64; 3]); 2] = [("N", [0.4, -0.7, 0.2]), ("N", [1.1, 0.7, 1.6])];
    const O2: [(&str, [f64; 3]); 2] = [("O", [0.0, 0.0, -1.141]), ("O", [0.0, 0.0, 1.141])];
    const ATOM: [(&str, [f64; 3]); 1] = [("O", [0.1, 0.2, 0.3])];

    /// Calls `check` with the builder of the integrals over `basis` with `symmetry`.
    fn with_builder(basis: &AoBasis, symmetry: &Symmetry, check: impl FnOnce(&mut BlockJk<'_>)) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let eri = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::unlimited()).unwrap();
        check(&mut BlockJk::new(eri));
    }

    /// Returns the elements of `matrix`, over the adapted functions, between those whose irreps
    /// have the product `irrep`, and zeros for the others.
    fn part_of_irrep(matrix: &Matrix, eri: &EriBlocks<'_>, irrep: Irrep) -> Matrix {
        let mut irreps = vec![Irrep::IDENTITY; matrix.nrows()];
        for (irrep, functions) in eri.irreps() {
            for &p in functions {
                irreps[p] = *irrep;
            }
        }
        let n = matrix.nrows();
        Matrix::from_fn(n, n, |p, q| if irreps[p] * irreps[q] == irrep { matrix[(p, q)] } else { 0.0 })
    }

    /// Returns all products of two irreps of the functions.
    fn products(eri: &EriBlocks<'_>) -> Vec<Irrep> {
        let irreps = eri.irreps().iter().map(|(irrep, _)| *irrep);
        let mut products: Vec<Irrep> = irreps.clone().flat_map(|a| irreps.clone().map(move |b| a * b)).collect();
        products.sort_unstable();
        products.dedup();
        products
    }

    /// Returns densities over the basis functions: a random one without symmetry, and a random one
    /// for each product of two irreps.
    fn densities(eri: &EriBlocks<'_>) -> Vec<Matrix> {
        let u = eri.adapted_basis().transform();
        let n = u.nrows();
        let mut densities = vec![symmetric_matrix(n, 0)];
        for (seed, irrep) in products(eri).into_iter().enumerate() {
            let adapted = part_of_irrep(&symmetric_matrix(n, seed + 1), eri, irrep);
            densities.push(u * &adapted * u.transpose());
        }
        densities
    }

    /// Compares every request for several densities at once with [`InCoreJk`].
    fn check_vs_in_core(name: &str, basis: &AoBasis, symmetry: &Symmetry, n_irreps: usize) {
        let mut reference = InCoreJk::new(EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap());
        with_builder(basis, symmetry, |builder| {
            assert_eq!(builder.eri().irreps().len(), n_irreps, "{name}");
            let densities = densities(builder.eri());
            let densities: Vec<MatrixRef<'_>> = densities.iter().map(Matrix::as_ref).collect();
            let expected = reference.build(&densities, JkRequest::JK);
            for request in [JkRequest::J, JkRequest::K, JkRequest::JK] {
                let built = builder.build(&densities, request);
                assert_eq!(built.len(), densities.len());
                for (index, (jk, expected)) in built.iter().zip(&expected).enumerate() {
                    let matrices = [
                        (request.includes_j(), &jk.j, &expected.j),
                        (request.includes_k(), &jk.k, &expected.k),
                    ];
                    for (is_requested, matrix, expected) in matrices {
                        assert_eq!(matrix.is_some(), is_requested, "{name} {request:?}");
                        if let (Some(matrix), Some(expected)) = (matrix, expected) {
                            assert_eq!(matrix, &matrix.transpose().to_owned(), "{name} {request:?}, density {index}");
                            assert_approx_eq!(abs mat => matrix, expected, 1e-13, "{name} {request:?}, density {index}");
                        }
                    }
                }
            }
        });
    }

    fn check_molecule(atoms: &[(&str, [f64; 3])], kind: ShellKind, n_irreps: usize) {
        let molecule = molecule(atoms, 0, if atoms.len() == 1 { 3 } else { 1 });
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
        let symmetry = Symmetry::detect(&molecule, &basis);
        check_vs_in_core(&format!("{atoms:?} {kind:?}"), &basis, &symmetry, n_irreps);
    }

    #[test]
    fn test_planar_vs_in_core() {
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            check_molecule(&H2O, kind, 2);
        }
        check_molecule(&HNO_TILTED, ShellKind::Spherical, 2);
    }

    #[test]
    fn test_linear_vs_in_core() {
        check_molecule(&CO, ShellKind::Spherical, 4);
        check_molecule(&N2, ShellKind::Spherical, 8);
        check_molecule(&N2_TILTED, ShellKind::Cartesian, 8);
        // No function has the irrep of δuy, which is also that of a product.
        check_molecule(&ATOM, ShellKind::Spherical, 7);
    }

    #[test]
    fn test_no_symmetry_vs_in_core() {
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            let basis = ao_basis(&molecule(&H2O, 0, 1), CC_PVDZ_HCNO, kind);
            check_vs_in_core("H2O without symmetry", &basis, &Symmetry::None, 1);
        }
    }

    #[test]
    fn test_product_without_functions_vs_in_core() {
        // σ, πx and πy functions, g and u, so none have the irrep of the product πx πy.
        let molecule = molecule(&O2, 0, 1);
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        let symmetry = Symmetry::detect(&molecule, &basis);
        check_vs_in_core("O2 STO-3G", &basis, &symmetry, 6);
        with_builder(&basis, &symmetry, |builder| assert_eq!(products(builder.eri()).len(), 8));
    }

    /// Shells up to f on two centres in the plane `x = 0`.
    fn two_centers(kind: ShellKind) -> AoBasis {
        [
            ([0.0, 0.0, 0.0], 0, 1.1),
            ([0.0, 0.8, -0.5], 2, 0.6),
            ([0.0, 0.8, -0.5], 3, 0.9),
        ]
        .into_iter()
        .map(|(center, l, exponent)| Shell::new(center, l, kind, vec![exponent], vec![1.0]).unwrap())
        .collect()
    }

    #[test]
    fn test_vs_definition_over_adapted_functions() {
        // D = U D̃ Uᵀ and J̃ = Uᵀ J U, with J̃ and K̃ as sums over all orders of the indices. Neither
        // needs the inverse of U, which is not orthogonal for the Cartesian shells.
        let basis = two_centers(ShellKind::Cartesian);
        let n = basis.n_functions();
        assert_eq!(n, 17);
        let plane = Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]));
        for symmetry in [plane, Symmetry::None] {
            with_builder(&basis, &symmetry, |builder| {
                let u = builder.eri().adapted_basis().transform().clone();
                let adapted = symmetric_matrix(n, 3);
                let (j, k) = build_jk(builder, &(&u * &adapted * u.transpose()));
                let eri = builder.eri();
                let sum = |term: &dyn Fn(usize, usize) -> f64| -> f64 {
                    (0..n)
                        .flat_map(|r| (0..n).map(move |s| (r, s)))
                        .map(|(r, s)| term(r, s))
                        .sum()
                };
                let expected_j = Matrix::from_fn(n, n, |p, q| sum(&|r, s| eri.get(p, q, r, s) * adapted[(r, s)]));
                let expected_k = Matrix::from_fn(n, n, |p, q| sum(&|r, s| eri.get(p, r, q, s) * adapted[(r, s)]));
                assert_approx_eq!(abs mat => u.transpose() * &j * &u, expected_j, 1e-13, "J, {symmetry:?}");
                assert_approx_eq!(abs mat => u.transpose() * &k * &u, expected_k, 1e-13, "K, {symmetry:?}");
            });
        }
    }

    #[test]
    fn test_f_shells_vs_in_core() {
        let plane = Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]));
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            check_vs_in_core(&format!("{kind:?} up to f"), &two_centers(kind), &plane, 2);
        }
    }

    #[test]
    fn test_h2o_vs_pyscf() {
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            let (basis, reference) = h2o_with_reference(kind);
            let plane = Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]));
            for symmetry in [plane, Symmetry::None] {
                with_builder(&basis, &symmetry, |builder| {
                    check_vs_pyscf(&format!("H2O {kind:?}, {symmetry:?}"), builder, reference);
                });
            }
        }
    }

    #[test]
    fn test_dot_axpy_twice() {
        // Lengths below, at and above multiples of the lane count; exact in small integers.
        for len in [0, 1, 7, 8, 9, 16, 21] {
            let vector = |a: f64, b: f64| -> Vec<f64> { (0..len).map(|n| a + b * n as f64).collect() };
            let v = vector(1.0, 1.0);
            let x = [vector(3.0, -1.0), vector(-2.0, 4.0)];
            let alpha = [-2.0, 3.0];
            let mut y = [vector(0.0, 2.0), vector(5.0, 1.0)];
            let mut expected_y = y.clone();
            let expected_sums = [0, 1].map(|i| dot_axpy(&v, &x[i], alpha[i], &mut expected_y[i]));
            let [y0, y1] = &mut y;
            assert_eq!(
                dot_axpy_twice(&v, [&x[0], &x[1]], alpha, y0, y1),
                expected_sums,
                "length {len}"
            );
            assert_eq!(y, expected_y, "length {len}");
        }
    }

    #[test]
    fn test_negligible_elements() {
        // Functions 0, 1 and 2, 3 of two irreps.
        let irreps = [0..2, 2..4];
        let density = |between: f64| {
            Matrix::from_fn(4, 4, |i, j| match (i / 2, j / 2) {
                (0, 0) => -3.0,
                (1, 1) => 1e-5,
                _ => between,
            })
        };
        // A rounding error of the largest element is dropped, a slightly larger one is not, and
        // neither are NaN and small elements of another irrep.
        let rounding = 3.0 * f64::EPSILON;
        for (between, connects) in [
            (rounding, false),
            (-rounding, false),
            (20.0 * rounding, true),
            (f64::NAN, true),
        ] {
            let blocks = BlockDensity::new(density(between), &irreps);
            assert_eq!(blocks.connects, [[true, connects], [connects, true]], "{between:e}");
            if !connects {
                assert_eq!(blocks.matrix, density(0.0), "{between:e}");
            }
        }
        let zero = BlockDensity::new(Matrix::zeros(4, 4), &irreps);
        assert_eq!(zero.connects, [[false; 2]; 2]);
    }

    #[test]
    fn test_infinite_density_reaches_the_result() {
        let basis = four_s();
        with_builder(&basis, &Symmetry::None, |builder| {
            let mut density = Matrix::identity(4);
            density[(1, 1)] = f64::INFINITY;
            let (j, k) = build_jk(builder, &density);
            assert!(!j[(1, 1)].is_finite() && !k[(1, 1)].is_finite());
        });
    }

    #[test]
    fn test_small_part_of_another_irrep() {
        // The matrices are linear in the density, whose parts have very different sizes here.
        let basis = ao_basis(&molecule(&CO, 0, 1), CC_PVDZ_HCNO, ShellKind::Spherical);
        let symmetry = Symmetry::detect(&molecule(&CO, 0, 1), &basis);
        with_builder(&basis, &symmetry, |builder| {
            let densities = densities(builder.eri());
            let [large, small] = [&densities[1], &densities[2]];
            for factor in [1e-6, 1e-12] {
                let combine = |x: &Matrix, y: &Matrix| {
                    let mut sum = x.clone();
                    sum.add_scaled(factor, y);
                    sum
                };
                let (j, k) = build_jk(builder, &combine(large, small));
                let (j_large, k_large) = build_jk(builder, large);
                let (j_small, k_small) = build_jk(builder, small);
                assert_approx_eq!(abs mat => j, combine(&j_large, &j_small), 1e-14, "J, {factor:e}");
                assert_approx_eq!(abs mat => k, combine(&k_large, &k_small), 1e-14, "K, {factor:e}");
            }
        });
    }

    #[test]
    fn test_basis_is_that_of_the_integrals() {
        let basis = four_s();
        with_builder(&basis, &Symmetry::None, |builder| {
            assert!(std::ptr::eq(builder.basis(), &basis));
            assert!(builder.build(&[], JkRequest::JK).is_empty());
        });
    }

    #[test]
    fn test_no_functions() {
        with_builder(&AoBasis::new(Vec::new()), &Symmetry::None, |builder| {
            let matrices = build_jk(builder, &Matrix::zeros(0, 0));
            assert_eq!(matrices, (Matrix::zeros(0, 0), Matrix::zeros(0, 0)));
        });
    }

    #[test]
    #[should_panic(expected = "square matrix over the 4 basis functions")]
    fn test_wrong_shape_panics() {
        with_builder(&four_s(), &Symmetry::None, |builder| {
            builder.build(&[Matrix::zeros(4, 3).as_ref()], JkRequest::J);
        });
    }

    #[test]
    #[should_panic(expected = "the density must be symmetric")]
    fn test_asymmetric_density_panics() {
        let mut density = Matrix::identity(4);
        density[(2, 1)] = 1e-6;
        with_builder(&four_s(), &Symmetry::None, |builder| {
            builder.build(&[density.as_ref()], JkRequest::K);
        });
    }
}
