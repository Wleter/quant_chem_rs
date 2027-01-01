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
use qc_parallel::Threads;
use qc_shell::AoBasis;

use crate::adapted::BlockDensity;
use crate::axial::{
    AxialFunctions,
    DensityParts,
    Part,
};
use crate::division::{
    Division,
    add_and_clear,
};
use crate::factorized::by_density;
use crate::in_core::{
    Coulomb,
    Exchange,
    dot_axpy,
};
use crate::symmetric::IndexSymmetry;
use crate::{
    DensityForm,
    Jk,
    JkBuilder,
    JkRequest,
};

/// A [`JkBuilder`] that contracts the densities with stored [`EriBlocks`], the integrals over
/// symmetry-adapted functions without those that vanish by symmetry.
///
/// The integrals can be over [real functions](EriBlocks::compute) or, for linear molecules, over
/// those with a [definite angular momentum](EriBlocks::compute_axial) about the axis. Densities and
/// matrices refer to the functions of the basis, as for every builder, and a density can be any
/// symmetric matrix. If it has the symmetry of the molecule, as in the iterations of
/// Hartree–Fock, most of the integrals are not needed: with `n` irreps of similar size, `J` takes
/// `1/n²` and `K` about `2/n²` of those an [`InCoreJk`](crate::InCoreJk) goes through. Without any
/// symmetry it takes all that are stored, `1/n`.
///
/// Each [`build`](JkBuilder::build) goes at most once through the integrals, whatever the number of
/// densities. Integrals screened out count as zero. Every thread adds to matrices of its own, which
/// no memory budget counts.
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
/// For functions with a definite angular momentum, the density becomes a Hermitian matrix
/// `Z = X + iY` over them, and so do the matrices. The integrals are real, so `X` and `Y` are
/// contracted separately, and there is no `Y` if the density has the symmetry of the molecule. An
/// integral and that of the conjugates of all four functions are equal but only one of them is
/// stored. Its contributions are computed once, and copied to the conjugate functions.
///
/// In the form [`DensityForm::Axial`] the density is `Z` itself. The difference between its
/// elements for `m` and those for `−m` is contracted like `Y`, and contributes only to `K`.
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
/// use qc_parallel::Threads;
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
/// let eri = EriBlocks::compute(
///     &adapted,
///     0.0,
///     &MemoryBudget::unlimited(),
///     &Threads::serial(),
/// )?;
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
    functions: AxialFunctions,
    /// The pairs of functions of each triangle of the integrals.
    pairs: Vec<Vec<(usize, usize)>>,
    division: Division,
}

impl<'a> BlockJk<'a> {
    /// Creates a builder that uses the integrals in `eri`.
    pub fn new(eri: EriBlocks<'a>) -> Self {
        let functions = AxialFunctions::new(eri.adapted_basis(), eri.irreps());
        let pairs = eri
            .triangles()
            .map(|triangle| functions.adapted.pairs(triangle.pair_blocks))
            .collect();
        Self {
            eri,
            functions,
            pairs,
            division: Division::serial(),
        }
    }

    /// Returns the builder with `threads` that share the work of each
    /// [`build`](JkBuilder::build). Without them only the calling thread works. The matrices are the
    /// same for any number of threads.
    #[must_use]
    pub fn with_threads(self, threads: &Threads) -> Self {
        Self {
            division: self.division.with_threads(threads),
            ..self
        }
    }

    /// Returns the builder for densities and matrices in the form [`DensityForm::Axial`], which
    /// allows orbitals with different radial parts for the angular momenta `m` and `−m`.
    ///
    /// # Panics
    ///
    /// Panics unless the integrals are over functions with a
    /// [definite angular momentum](EriBlocks::compute_axial) about the axis of a linear
    /// molecule.
    #[must_use]
    pub fn for_axial_densities(self) -> Self {
        let functions = self.functions.for_axial_densities(self.eri.adapted_basis());
        Self { functions, ..self }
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
        let parts = self.functions.densities(densities, IndexSymmetry::Symmetric);
        let [coulomb, exchange] = self.matrices(&parts, request);
        by_density(densities.len(), coulomb, exchange)
    }

    fn antisymmetric_exchange(&mut self, densities: &[MatrixRef<'_>]) -> Vec<Matrix> {
        let parts = self.functions.densities(densities, IndexSymmetry::Antisymmetric);
        let [_, exchange] = self.matrices(&parts, JkRequest::K);
        exchange.expect("the exchange matrices are requested")
    }

    fn density_form(&self) -> DensityForm {
        self.functions.form()
    }

    fn threads(&self) -> Threads {
        self.division.threads.clone()
    }
}

impl BlockJk<'_> {
    /// Returns the Coulomb and the exchange matrices over the basis functions of the densities with
    /// the given `parts`, each `None` if `request` doesn't include it.
    fn matrices(&self, parts: &DensityParts, request: JkRequest) -> [Option<Vec<Matrix>>; 2] {
        let n = self.basis().n_functions();
        let densities = &parts.parts;
        let mut triangles: Vec<NeededTriangle> = self
            .eri
            .triangles()
            .zip(&self.pairs)
            .map(|(triangle, pairs)| self.needed(triangle, pairs, densities, request))
            .collect();
        triangles.sort_by_key(|triangle| !triangle.is_halved);

        // All rows that are needed, and their division among the threads.
        let rows = triangles.iter().enumerate().flat_map(|(t, triangle)| {
            let blocks = triangle.blocks.iter().enumerate();
            blocks.flat_map(move |(b, block)| {
                block.rows.clone().map(move |pq| Row {
                    triangle: t,
                    block: b,
                    pq,
                })
            })
        });
        let rows: Vec<Row> = rows.collect();
        let costs: Vec<usize> = rows.iter().map(|row| triangles[row.triangle].cost(row)).collect();
        let parts_of_rows = self.division.parts(&costs, n * n * densities.len());
        let mut sum = Contributions::new(&triangles, densities, request);
        self.division.threads.sum_parts(
            parts_of_rows,
            || Contributions::new(&triangles, densities, request),
            |part, range| part.add_rows(&rows[range], &triangles),
            |part| sum.add(part),
        );

        let coulomb = request.includes_j().then(|| {
            let mut matrices = vec![Matrix::zeros(n, n); densities.len()];
            for (triangle, packed) in triangles.iter().zip(&sum.coulomb) {
                for ((matrix, packed), &(part, _)) in matrices.iter_mut().zip(packed).zip(densities) {
                    if let Some(packed) = packed {
                        self.functions.unpack(part, &packed.values, triangle.pairs, matrix);
                    }
                }
            }
            matrices
        });
        let exchange = request.includes_k().then(|| {
            let exchange = sum.exchange.into_iter().zip(densities).map(|(exchange, &(part, _))| {
                let exchange = exchange.into_matrix(part.index_symmetry());
                if self.functions.is_real() {
                    exchange
                } else {
                    self.functions.with_conjugate(part, &exchange)
                }
            });
            exchange.collect()
        });
        [coulomb, exchange].map(|matrices| Some(self.functions.matrices(parts, matrices?)))
    }

    /// Returns whether `triangle` has the pairs of the conjugate functions of all its pairs, which
    /// is so if their irreps have a product that is its own inverse.
    fn has_conjugate_pairs(&self, triangle: &EriTriangle<'_>) -> bool {
        let irrep = |index: usize| self.eri.irreps()[index].0;
        triangle.pair_blocks.iter().all(|pairs| {
            let product = irrep(pairs.p) * irrep(pairs.q);
            product == product.inverse()
        })
    }

    /// Returns what the matrices of `densities` need of the integrals in `triangle`, between the
    /// given `pairs`.
    fn needed<'t>(
        &self,
        triangle: EriTriangle<'t>,
        pairs: &'t [(usize, usize)],
        densities: &[(Part, BlockDensity)],
        request: JkRequest,
    ) -> NeededTriangle<'t> {
        let blocks = triangle.pair_blocks;
        // An element contributes to J only if the density connects p̄ with q or r̄ with s, whose
        // irreps have the same product.
        let packed = densities.iter().map(|density| {
            let is_needed = |block| self.functions.is_needed_for_coulomb(density, block);
            let is_needed = request.includes_j() && blocks.iter().any(is_needed);
            is_needed.then(|| self.functions.packed_density(&density.1.matrix, pairs))
        });
        let packed: Vec<Option<Vec<f64>>> = packed.collect();

        let ends = blocks.iter().skip(1).map(|block| block.start).chain([pairs.len()]);
        let needed = blocks.iter().zip(ends).enumerate().map(|(index, (bra, end))| {
            let kets = densities.iter().map(|(_, density)| {
                if request.includes_k() {
                    self.exchange_kets(density, &blocks[..=index])
                } else {
                    Vec::new()
                }
            });
            NeededBlock {
                rows: bra.start..end,
                kets: kets.collect(),
            }
        });
        let needed =
            needed.filter(|block| packed.iter().any(Option::is_some) || block.kets.iter().any(|kets| !kets.is_empty()));
        NeededTriangle {
            blocks: needed.collect(),
            packed,
            is_halved: !self.functions.is_real() && self.has_conjugate_pairs(&triangle),
            values: triangle.values,
            pairs,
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
            let [r, s] = [ket.p, ket.q].map(|irrep| self.functions.adapted.irreps[irrep].clone());
            Some(KetBlock {
                start: ket.start,
                n_pairs: if r == s {
                    r.len() * (r.len() + 1) / 2
                } else {
                    r.len() * s.len()
                },
                r,
                s,
                orders,
                is_bra: ket == bra,
            })
        });
        kets.collect()
    }
}

/// The integrals of a triangle that contribute to the matrices of some densities.
struct NeededTriangle<'a> {
    values: &'a [f64],
    /// The functions of each pair.
    pairs: &'a [(usize, usize)],
    /// Each density over the pairs, `None` where its Coulomb matrix doesn't need the triangle.
    packed: Vec<Option<Vec<f64>>>,
    /// The blocks with at least one contribution.
    blocks: Vec<NeededBlock>,
    /// Whether the contributions to `K` count half. This is so if the triangle also has the pairs
    /// of the conjugate functions, because at the end the contributions of those are added to all.
    is_halved: bool,
}

/// The rows `pq` of a block of pairs.
struct NeededBlock {
    rows: Range<usize>,
    /// For each density, the pairs `rs` that contribute to its exchange matrix.
    kets: Vec<Vec<KetBlock>>,
}

/// A row of a [`NeededTriangle`].
struct Row {
    /// The index of the triangle.
    triangle: usize,
    /// The index of the [`NeededBlock`].
    block: usize,
    /// The pair.
    pq: usize,
}

impl NeededTriangle<'_> {
    /// Returns how many times an element of `row` is multiplied with one of a density, without
    /// regard to its two places in the triangle.
    fn cost(&self, row: &Row) -> usize {
        let coulomb = self.packed.iter().flatten().count() * (row.pq + 1);
        let kets = self.blocks[row.block].kets.iter().flatten();
        let exchange = kets.map(|ket| {
            let n_pairs = if ket.is_bra { row.pq + 1 - ket.start } else { ket.n_pairs };
            ket.orders.len() * n_pairs
        });
        coulomb + exchange.sum::<usize>()
    }
}

/// The matrices of all densities over the functions of the storage, from some of the rows.
struct Contributions<'a> {
    /// For each triangle, the packed Coulomb matrix of each density over its pairs. The triangles
    /// without contributions have empty lists.
    coulomb: Vec<Vec<Option<Coulomb<'a>>>>,
    /// The exchange matrix of each density, nothing if they are not requested.
    exchange: Vec<Exchange<'a>>,
}

impl<'a> Contributions<'a> {
    /// Returns matrices that are zero.
    fn new(triangles: &[NeededTriangle<'_>], densities: &'a [(Part, BlockDensity)], request: JkRequest) -> Self {
        let n_exchange = if request.includes_k() { densities.len() } else { 0 };
        let densities = densities.iter().take(n_exchange);
        Self {
            coulomb: triangles.iter().map(|_| Vec::new()).collect(),
            exchange: densities.map(|(_, density)| Exchange::new(&density.matrix)).collect(),
        }
    }

    /// Adds the contributions of `rows`, which are sorted by their triangle. The matrices must be
    /// zero before.
    ///
    /// The element of the pairs `pq` and `rs` is `(pq|r̄s̄)`, with the conjugates of `r` and `s`. In
    /// terms of the Hermitian matrices of [`axial`](crate::axial), it contributes `(pq|r̄s̄) Z_qs` to
    /// the exchange matrix `L_pr`, as `(pq|rs)` does for real functions.
    fn add_rows(&mut self, rows: &[Row], triangles: &'a [NeededTriangle<'_>]) {
        let (halved, others) = rows.split_at(rows.partition_point(|row| triangles[row.triangle].is_halved));
        if !halved.is_empty() {
            self.add_whole_rows(halved, triangles);
            for exchange in &mut self.exchange {
                exchange.half.as_mut_slice().iter_mut().for_each(|x| *x *= 0.5);
            }
        }
        self.add_whole_rows(others, triangles);
    }

    /// As [`add_rows`](Self::add_rows), but without halving any contribution.
    fn add_whole_rows(&mut self, rows: &[Row], triangles: &'a [NeededTriangle<'_>]) {
        for rows in rows.chunk_by(|x, y| x.triangle == y.triangle) {
            let index = rows[0].triangle;
            let triangle = &triangles[index];
            let coulomb = &mut self.coulomb[index];
            if coulomb.is_empty() {
                let densities = triangle.packed.iter();
                coulomb.extend(densities.map(|density| density.as_deref().map(Coulomb::new)));
            }
            for row in rows {
                let pq = row.pq;
                let values = &triangle.values[pq * (pq + 1) / 2..][..=pq];
                for coulomb in coulomb.iter_mut().flatten() {
                    coulomb.add_row(pq, values);
                }
                for (exchange, kets) in self.exchange.iter_mut().zip(&triangle.blocks[row.block].kets) {
                    exchange.add_row_of_blocks(triangle.pairs[pq], values, kets);
                }
            }
        }
    }

    /// Adds the matrices of `part` to these and sets them to zero.
    fn add(&mut self, part: &mut Self) {
        for (sums, parts) in self.coulomb.iter_mut().zip(&mut part.coulomb) {
            if sums.is_empty() {
                // The memory of the part becomes that of the sum.
                std::mem::swap(sums, parts);
                continue;
            }
            for (sum, part) in sums.iter_mut().flatten().zip(parts.iter_mut().flatten()) {
                add_and_clear(&mut sum.values, &mut part.values);
            }
        }
        for (sum, part) in self.exchange.iter_mut().zip(&mut part.exchange) {
            add_and_clear(sum.half.as_mut_slice(), part.half.as_mut_slice());
        }
    }
}

/// Pairs `rs` whose integrals with the pairs `pq` of a block contribute to an exchange matrix.
struct KetBlock {
    /// The index of the first pair in the triangle.
    start: usize,
    n_pairs: usize,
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

#[cfg(test)]
pub(crate) mod tests {
    use std::num::NonZeroUsize;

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
        check_antisymmetric_exchange,
        check_axial_densities,
        check_equal_blocks,
        four_s,
        symmetric_matrix,
    };

    pub(crate) const H2O: [(&str, [f64; 3]); 3] = [
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ];
    /// In no coordinate plane.
    const HNO_TILTED: [(&str, [f64; 3]); 3] = [("H", [1.5, 1.2, 0.3]), ("N", [0.0, 0.0, 0.0]), ("O", [-0.6, 0.9, 2.0])];
    pub(crate) const CO: [(&str, [f64; 3]); 2] = [("C", [0.0, 0.0, -1.2]), ("O", [0.0, 0.0, 0.93])];
    pub(crate) const N2: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])];
    /// Off the origin and along (1, 2, 2).
    pub(crate) const N2_TILTED: [(&str, [f64; 3]); 2] = [("N", [0.4, -0.7, 0.2]), ("N", [1.1, 0.7, 1.6])];
    pub(crate) const O2: [(&str, [f64; 3]); 2] = [("O", [0.0, 0.0, -1.141]), ("O", [0.0, 0.0, 1.141])];
    pub(crate) const ATOM: [(&str, [f64; 3]); 1] = [("O", [0.1, 0.2, 0.3])];

    /// Returns the builder with its work in many parts, as for a large problem, for `n_threads`
    /// threads.
    fn in_small_parts(builder: BlockJk<'_>, n_threads: usize) -> BlockJk<'_> {
        let builder = builder.with_threads(&Threads::new(NonZeroUsize::new(n_threads).unwrap()).unwrap());
        BlockJk {
            division: builder.division.with_small_parts(),
            ..builder
        }
    }

    /// Calls `check` with the builder of the integrals over functions of `basis` with a definite
    /// angular momentum.
    fn with_axial_builder(basis: &AoBasis, symmetry: &Symmetry, mut check: impl FnMut(&mut BlockJk<'_>)) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let eri = EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        let mut builder = BlockJk::new(eri);
        check(&mut builder);
        check(&mut in_small_parts(builder, 3));
    }

    /// Calls `check` with the builder of the integrals over `basis` with `symmetry`, and again with
    /// it [`in_small_parts`].
    fn with_builder(basis: &AoBasis, symmetry: &Symmetry, mut check: impl FnMut(&mut BlockJk<'_>)) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let eri = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        let mut builder = BlockJk::new(eri);
        check(&mut builder);
        check(&mut in_small_parts(builder, 3));
    }

    /// Returns the elements of `matrix`, over the adapted functions, between those whose irreps
    /// have the product `irrep`, and zeros for the others.
    pub(crate) fn part_of_irrep(matrix: &Matrix, all_irreps: &[(Irrep, Vec<usize>)], irrep: Irrep) -> Matrix {
        let mut irreps = vec![Irrep::IDENTITY; matrix.nrows()];
        for (irrep, functions) in all_irreps {
            for &p in functions {
                irreps[p] = *irrep;
            }
        }
        let n = matrix.nrows();
        Matrix::from_fn(n, n, |p, q| if irreps[p] * irreps[q] == irrep { matrix[(p, q)] } else { 0.0 })
    }

    /// Returns all products of two irreps of the functions.
    pub(crate) fn products(irreps: &[(Irrep, Vec<usize>)]) -> Vec<Irrep> {
        let irreps = irreps.iter().map(|(irrep, _)| *irrep);
        let mut products: Vec<Irrep> = irreps.clone().flat_map(|a| irreps.clone().map(move |b| a * b)).collect();
        products.sort_unstable();
        products.dedup();
        products
    }

    /// Returns densities over the basis functions: a random one without symmetry, and a random one
    /// for each product of two irreps.
    pub(crate) fn densities(adapted: &SymmetryAdaptedBasis<'_>, irreps: &[(Irrep, Vec<usize>)]) -> Vec<Matrix> {
        let u = adapted.transform();
        let n = u.nrows();
        let mut densities = vec![symmetric_matrix(n, 0)];
        for (seed, irrep) in products(irreps).into_iter().enumerate() {
            let adapted = part_of_irrep(&symmetric_matrix(n, seed + 1), irreps, irrep);
            densities.push(u * &adapted * u.transpose());
        }
        densities
    }

    /// Compares every request for several densities at once with [`InCoreJk`].
    fn check_vs_in_core(name: &str, basis: &AoBasis, symmetry: &Symmetry, n_irreps: usize) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        with_builder(basis, symmetry, |builder| {
            assert_eq!(builder.eri().irreps().len(), n_irreps, "{name}");
            let irreps = builder.eri().irreps().to_vec();
            check_antisymmetric_exchange(name, builder, &adapted, &irreps, 1e-13);
            let densities = densities(builder.eri().adapted_basis(), builder.eri().irreps());
            check_builder(name, builder, &densities);
            // The same densities, which are over the basis functions, some of them odd under the
            // reflections that contain the axis.
            with_axial_builder(basis, symmetry, |builder| {
                assert_eq!(builder.eri().has_real_functions(), !matches!(symmetry, Symmetry::Linear(_)));
                let name = format!("{name}, axial");
                check_builder(&name, builder, &densities);
                check_antisymmetric_exchange(&name, builder, &adapted, &irreps, 1e-13);
            });
        });
    }

    fn check_builder(name: &str, builder: &mut BlockJk<'_>, densities: &[Matrix]) {
        let tensor = EriTensor::compute(builder.basis(), 0.0, &MemoryBudget::unlimited()).unwrap();
        let mut reference = InCoreJk::new(tensor);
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
        with_builder(&basis, &symmetry, |builder| {
            assert_eq!(products(builder.eri().irreps()).len(), 8)
        });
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
    fn test_different_blocks_of_m_vs_definition() {
        for (name, atoms, basis_set, kind) in [
            ("CO", CO.as_slice(), CC_PVDZ_HCNO, ShellKind::Spherical),
            ("tilted N2", &N2_TILTED, CC_PVDZ_HCNO, ShellKind::Cartesian),
            ("O2", &O2, STO_3G, ShellKind::Spherical),
        ] {
            let molecule = molecule(atoms, 0, 1);
            let basis = ao_basis(&molecule, basis_set, kind);
            let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
            let eri = EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
            let irreps = eri.irreps().to_vec();
            let mut builder = BlockJk::new(eri).for_axial_densities();
            check_axial_densities(name, &mut builder, &adapted, &irreps, 1e-13);
            check_equal_blocks(name, &mut builder, &adapted, 1e-13);
        }
    }

    #[test]
    fn test_same_bits_with_several_threads() {
        for atoms in [H2O.as_slice(), &N2] {
            let molecule = molecule(atoms, 0, 1);
            let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
            let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
            let run = |n_threads| {
                let builder = BlockJk::new(
                    EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap(),
                );
                let densities = densities(builder.eri().adapted_basis(), builder.eri().irreps());
                let densities: Vec<MatrixRef<'_>> = densities.iter().map(Matrix::as_ref).collect();
                let mut builder = in_small_parts(builder, n_threads);
                assert_eq!(builder.threads().n_threads(), n_threads);
                builder.build(&densities, JkRequest::JK)
            };
            let serial = run(1);
            assert_eq!(run(2), serial);
            assert_eq!(run(5), serial);
        }
    }

    #[test]
    #[should_panic(expected = "over functions with a definite angular momentum")]
    fn test_axial_densities_need_axial_functions() {
        let molecule = molecule(&O2, 0, 1);
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        let eri = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        let _ = BlockJk::new(eri).for_axial_densities();
    }

    #[test]
    #[should_panic(expected = "only the orbitals of a linear molecule")]
    fn test_axial_densities_need_a_linear_molecule() {
        let basis = four_s();
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        let eri = EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        let _ = BlockJk::new(eri).for_axial_densities();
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
            let densities = densities(builder.eri().adapted_basis(), builder.eri().irreps());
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
