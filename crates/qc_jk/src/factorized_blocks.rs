//! Coulomb and exchange matrices from products of vectors over symmetry-adapted functions.

use std::ops::Range;

use qc_integral::{
    EriFactorBlock,
    EriFactorBlocks,
    PairBlock,
};
use qc_matrix::{
    Matrix,
    MatrixMut,
    MatrixRef,
    interleave_columns,
    unpack_symmetric,
};
use qc_parallel::Threads;
use qc_shell::AoBasis;

use crate::adapted::BlockDensity;
use crate::axial::{
    AxialFunctions,
    Part,
};
use crate::division::{
    Division,
    add_and_clear,
};
use crate::factorized::{
    BATCH_SIZE,
    SignedTerms,
    antisymmetric_terms,
    by_density,
    signed_terms,
};
use crate::symmetric::IndexSymmetry;
use crate::{
    DensityForm,
    Jk,
    JkBuilder,
    JkRequest,
};

/// The largest number of elements of the unpacked vectors that enter one matrix product of the
/// exchange matrix, unless two vectors have more. There are at most [`BATCH_SIZE`] vectors.
///
/// Each thread goes several times through its unpacked vectors, 640 KiB with this number. If those
/// of all threads together don't fit in the cache that the cores share, the threads wait for the
/// memory. Two vectors at a time are faster than one even if they are larger than this.
const BATCH_ELEMENTS: usize = 80 << 10;

/// A [`JkBuilder`] for integrals in the form `(pq|rs) ≈ Σ_P L_pq,P L_rs,P` over symmetry-adapted
/// functions, held as [`EriFactorBlocks`].
///
/// The vectors can be over [real functions](EriFactorBlocks::cholesky) or, for linear molecules, over
/// those with a [definite angular momentum](EriFactorBlocks::cholesky_axial) about the axis.
/// Densities and matrices refer to the functions of the basis, as for every builder, and a density
/// can be any symmetric matrix. The matrices are those of a [`FactorizedJk`](crate::FactorizedJk)
/// with the same approximate integrals. If the density has the symmetry of the molecule, as in the
/// iterations of Hartree–Fock, `n` irreps of similar size leave about `1/n²` of the operations of
/// the matrix products. For a density that belongs to another irrep, as in the analysis of the
/// stability, those of `K` are about twice as many, and without any symmetry `K` takes about
/// as long as without blocks.
///
/// Each [`build`](JkBuilder::build) allocates a few matrices of `N²` times a constant number of
/// elements for `N` functions, and about as many more for each thread. No memory budget counts
/// them.
///
/// # Method
///
/// The density `D̃` and the matrices over the adapted functions are related to those over the basis
/// functions as in a [`BlockJk`](crate::BlockJk#method).
///
/// - `J̃_pq = Σ_P L_pq,P Σ_rs L_rs,P D̃_rs` takes only the vectors `P` of those irreps that are the
///   product of two irreps between which `D̃` has elements.
/// - `K̃_pq = Σ_P Σ_a ± X_pa,P X_qa,P` with `X_pa,P = Σ_r L_pr,P c_ra`, for the density written as
///   `D̃ = Σ_a ± c_a c_aᵀ`. The terms are the scaled eigenvectors of the blocks of `D̃` between which
///   it has no elements, normally one for each irrep. For a term and a vector with one irrep each,
///   `X_pa,P` vanishes for all functions `p` but those of a single irrep.
///
/// For functions with a definite angular momentum, the density becomes a Hermitian matrix
/// `Z = X + iY`, as in a `BlockJk`. Its parts are contracted separately, and there is no `Y` if the
/// density has the symmetry of the molecule. The antisymmetric `Y` is written as `Σ_a c_a d_aᵀ`
/// with different vectors `c_a` and `d_a`. The contributions to `K̃` of the vectors that are not
/// stored, those for angular momenta `−M`, are copied from those for `M`.
///
/// In the form [`DensityForm::Axial`] the density is `Z` itself. The difference between its
/// elements for `m` and those for `−m` is contracted separately, and contributes only to `K`.
///
/// # Panics
///
/// In addition to the cases given by [`JkBuilder`], computing exchange matrices panics if a density
/// has infinite or NaN elements.
///
/// # Examples
///
/// ```
/// use qc_integral::EriFactorBlocks;
/// use qc_jk::{
///     FactorizedBlockJk,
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
/// let factors = EriFactorBlocks::cholesky(
///     &adapted,
///     1e-12,
///     &MemoryBudget::unlimited(),
///     &Threads::serial(),
/// )?;
///
/// // Two electrons in z repel each other, and exchange cancels the half of it between equal spins.
/// let density = Matrix::from_fn(3, 3, |i, j| if (i, j) == (2, 2) { 2.0 } else { 0.0 });
/// let jk = FactorizedBlockJk::new(factors).build(&[density.as_ref()], JkRequest::JK);
/// let (j, k) = (jk[0].j.as_ref().unwrap(), jk[0].k.as_ref().unwrap());
/// assert!((j[(2, 2)] - k[(2, 2)]).abs() < 1e-14);
/// assert!(j[(0, 0)] > k[(0, 0)] && k[(0, 0)] > 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct FactorizedBlockJk<'a> {
    factors: EriFactorBlocks<'a>,
    functions: AxialFunctions,
    /// The pairs of functions of each block of vectors.
    pairs: Vec<Vec<(usize, usize)>>,
    division: Division,
}

impl<'a> FactorizedBlockJk<'a> {
    /// Creates a builder that uses the integrals given by `factors`.
    pub fn new(factors: EriFactorBlocks<'a>) -> Self {
        let functions = AxialFunctions::new(factors.adapted_basis(), factors.irreps());
        let pairs = factors
            .blocks()
            .map(|block| functions.adapted.pairs(block.pair_blocks))
            .collect();
        Self {
            factors,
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
    /// Panics unless the vectors are over functions with a
    /// [definite angular momentum](EriFactorBlocks::cholesky_axial) about the axis of a linear
    /// molecule.
    #[must_use]
    pub fn for_axial_densities(self) -> Self {
        let functions = self.functions.for_axial_densities(self.factors.adapted_basis());
        Self { functions, ..self }
    }

    /// Returns the vectors.
    pub fn factors(&self) -> &EriFactorBlocks<'a> {
        &self.factors
    }
}

impl JkBuilder for FactorizedBlockJk<'_> {
    fn basis(&self) -> &AoBasis {
        self.factors.adapted_basis().basis()
    }

    fn build(&mut self, densities: &[MatrixRef<'_>], request: JkRequest) -> Vec<Jk> {
        let parts = self.functions.densities(densities, IndexSymmetry::Symmetric);
        let over_basis = |matrices| self.functions.matrices(&parts, matrices);
        let coulomb = request.includes_j().then(|| over_basis(self.coulomb(&parts.parts)));
        let exchange = request.includes_k().then(|| over_basis(self.exchange(&parts.parts)));
        by_density(densities.len(), coulomb, exchange)
    }

    fn antisymmetric_exchange(&mut self, densities: &[MatrixRef<'_>]) -> Vec<Matrix> {
        let parts = self.functions.densities(densities, IndexSymmetry::Antisymmetric);
        self.functions.matrices(&parts, self.exchange(&parts.parts))
    }

    fn density_form(&self) -> DensityForm {
        self.functions.form()
    }

    fn threads(&self) -> Threads {
        self.division.threads.clone()
    }
}

impl FactorizedBlockJk<'_> {
    /// Returns the Coulomb matrix of each part of a density over the functions of the vectors.
    fn coulomb(&self, densities: &[(Part, BlockDensity)]) -> Vec<Matrix> {
        let n = self.basis().n_functions();
        let mut needed = Vec::new();
        for (block, pairs) in self.factors.blocks().zip(&self.pairs) {
            let is_needed = |density: &(Part, BlockDensity)| {
                let mut pair_blocks = block.pair_blocks.iter();
                pair_blocks.any(|pairs| self.functions.is_needed_for_coulomb(density, pairs))
            };
            let of_block: Vec<usize> = (0..densities.len()).filter(|&d| is_needed(&densities[d])).collect();
            if of_block.is_empty() || block.vectors.ncols() == 0 {
                continue;
            }
            // One column per density, so that all of them are done with one pass over the vectors.
            let packed = of_block
                .iter()
                .flat_map(|&d| self.functions.packed_density(&densities[d].1.matrix, pairs));
            let packed = Matrix::from_column_major(block.n_pairs, of_block.len(), packed.collect());
            needed.push((block, pairs, of_block, packed));
        }

        let parts = needed.iter().enumerate().flat_map(|(index, (block, _, _, packed))| {
            let n_elements = packed.as_slice().len();
            let costs = vec![2 * n_elements; block.vectors.ncols()];
            let parts = self.division.parts(&costs, n_elements).into_iter();
            parts.map(move |vectors| (index, vectors))
        });
        let parts: Vec<(usize, Range<usize>)> = parts.collect();
        let products = self.division.threads.map(&parts, |(index, vectors)| {
            let (block, _, _, packed) = &needed[*index];
            let vectors = block.vectors.columns(vectors.clone());
            vectors * (vectors.transpose() * packed)
        });

        let mut sums: Vec<Option<Matrix>> = vec![None; needed.len()];
        for ((index, _), product) in parts.iter().zip(products) {
            let sum = &mut sums[*index];
            *sum = Some(match sum.take() {
                Some(sum) => sum + &product,
                None => product,
            });
        }
        let mut coulomb = vec![Matrix::zeros(n, n); densities.len()];
        for ((block, pairs, of_block, _), sums) in needed.iter().zip(&sums) {
            let sums = sums.as_ref().expect("a block with vectors has a part");
            for (&d, sums) in of_block.iter().zip(sums.as_slice().chunks_exact(block.n_pairs)) {
                self.functions.unpack(densities[d].0, sums, pairs, &mut coulomb[d]);
            }
        }
        coulomb
    }

    /// Returns the exchange matrix of each part of a density over the functions of the vectors.
    fn exchange(&self, densities: &[(Part, BlockDensity)]) -> Vec<Matrix> {
        let n = self.basis().n_functions();
        let irreps = &self.functions.adapted.irreps;
        let terms = densities
            .iter()
            .map(|(part, density)| BlockTerms::new(*part, density, irreps));
        let terms: Vec<Vec<BlockTerms>> = terms.collect();
        let mut is_needed = vec![false; irreps.len()];
        for (irrep, _) in terms.iter().flatten().flat_map(BlockTerms::all_vectors) {
            is_needed[*irrep] = true;
        }

        let blocks: Vec<(EriFactorBlock, Rectangles)> = self
            .factors
            .blocks()
            .map(|block| {
                let rectangles = Rectangles::new(&block, irreps, &is_needed);
                (block, rectangles)
            })
            .collect();
        // Batches of vectors with the indices of their blocks, and the cost of each.
        let (mut batches, mut costs) = (Vec::new(), Vec::new());
        for (index, (block, rectangles)) in blocks.iter().enumerate() {
            let of_vector: usize = terms.iter().flatten().map(|terms| terms.cost(rectangles, irreps)).sum();
            if of_vector == 0 {
                continue;
            }
            let batch_size = (BATCH_ELEMENTS / rectangles.len).clamp(2, BATCH_SIZE);
            for start in (0..block.vectors.ncols()).step_by(batch_size) {
                let batch = start..(start + batch_size).min(block.vectors.ncols());
                costs.push(batch.len() * of_vector);
                batches.push((index, batch));
            }
        }

        let parts = self.division.parts(&costs, n * n * densities.len());
        let zeros = || vec![Matrix::zeros(n, n); densities.len()];
        let mut sums = zeros();
        // Each thread has its matrices, and scratch space for the vectors and products of a batch.
        let new_part = || (zeros(), Vec::new(), Vec::new());
        let compute = |(exchange, unpacked, half): &mut (Vec<Matrix>, Vec<f64>, Vec<f64>), part: Range<usize>| {
            for (index, batch) in &batches[part] {
                let (block, rectangles) = &blocks[*index];
                // At the end the contributions of the conjugates of all functions are added.
                // Vectors with M = 0 have the pairs of these already, so they count half before.
                let has_conjugate_pairs = block.irrep == block.irrep.inverse();
                let weight = if has_conjugate_pairs && !self.functions.is_real() {
                    0.5
                } else {
                    1.0
                };
                rectangles.unpack(block, batch.clone(), unpacked);
                let unpacked = UnpackedVectors {
                    rectangles,
                    values: unpacked,
                    n_vectors: batch.len(),
                    irreps,
                };
                for (terms, exchange) in terms.iter().zip(&mut *exchange) {
                    for terms in terms {
                        terms.add_exchange(weight, &unpacked, half, exchange);
                    }
                }
            }
        };
        self.division.threads.sum_parts(parts, new_part, compute, |(exchange, _, _)| {
            for (sum, part) in sums.iter_mut().zip(exchange) {
                add_and_clear(sum.as_mut_slice(), part.as_mut_slice());
            }
        });
        if self.functions.is_real() {
            return sums;
        }
        let exchange = sums.iter().zip(densities);
        exchange
            .map(|(exchange, &(part, _))| self.functions.with_conjugate(part, exchange))
            .collect()
    }
}

/// Terms `± Σ_a c_a d_aᵀ` of a matrix `D̃`, with elements in the same irreps.
struct BlockTerms {
    /// 1 or −1.
    sign: f64,
    /// The `c_a`.
    vectors: IrrepParts,
    /// The `d_a` if they are not the `c_a` themselves, which they are for a symmetric matrix.
    partners: Option<IrrepParts>,
}

/// Vectors as the columns of a matrix for each irrep in which they have elements. It is a single
/// one unless the density has elements between irreps.
type IrrepParts = Vec<(usize, Matrix)>;

impl BlockTerms {
    /// Returns all terms of the given `part` of a density.
    ///
    /// # Panics
    ///
    /// Panics if the density has infinite or NaN elements.
    fn new(part: Part, density: &BlockDensity, irreps: &[Range<usize>]) -> Vec<Self> {
        let sets = connected_irreps(&density.connects);
        let blocks = sets.iter().map(|set| {
            let functions: Vec<usize> = set.iter().flat_map(|&irrep| irreps[irrep].clone()).collect();
            Matrix::from_fn(functions.len(), functions.len(), |i, j| {
                density.matrix[(functions[i], functions[j])]
            })
        });
        let blocks: Vec<Matrix> = blocks.collect();
        let divided = |set: &[usize], vectors: &Matrix| -> IrrepParts {
            let mut start = 0;
            let parts = set.iter().map(|&irrep| {
                let first = start;
                start += irreps[irrep].len();
                let part = Matrix::from_fn(start - first, vectors.ncols(), |i, a| vectors[(first + i, a)]);
                (irrep, part)
            });
            parts.collect()
        };
        match part.index_symmetry() {
            IndexSymmetry::Symmetric => {
                let terms = signed_terms(&blocks).into_iter().zip(&sets);
                let terms = terms.flat_map(|(terms, set)| {
                    terms.into_iter().map(|SignedTerms { sign, vectors }| Self {
                        sign,
                        vectors: divided(set, &vectors),
                        partners: None,
                    })
                });
                terms.collect()
            }
            IndexSymmetry::Antisymmetric => {
                let terms = blocks.iter().zip(&sets).map(|(block, set)| {
                    let [vectors, partners] = antisymmetric_terms(block);
                    Self {
                        sign: 1.0,
                        vectors: divided(set, &vectors),
                        partners: Some(divided(set, &partners)),
                    }
                });
                terms.collect()
            }
        }
    }

    /// Returns the `c_a` and the `d_a`.
    fn all_vectors(&self) -> impl Iterator<Item = &(usize, Matrix)> {
        self.vectors.iter().chain(self.partners.iter().flatten())
    }

    /// Returns about how many multiplications [`add_exchange`](Self::add_exchange) takes for one
    /// vector with the given `rectangles`, zero if it adds nothing.
    fn cost(&self, rectangles: &Rectangles, irreps: &[Range<usize>]) -> usize {
        let costs = self.all_vectors().filter_map(|(irrep, vectors)| {
            let n_p = irreps[rectangles.of_irrep[*irrep].as_ref()?.other].len();
            Some(n_p * vectors.ncols() * (vectors.nrows() + n_p))
        });
        costs.sum()
    }

    /// Adds `weight` times the contributions of these terms and of the vectors `L_P` in `unpacked`
    /// to `exchange`. `half` is scratch space.
    fn add_exchange(&self, weight: f64, unpacked: &UnpackedVectors<'_>, half: &mut Vec<f64>, exchange: &mut Matrix) {
        let factor = weight * self.sign;
        if let (None, [(irrep, vectors)]) = (&self.partners, self.vectors.as_slice()) {
            if let Some((p, x)) = unpacked.transform(*irrep, vectors, half) {
                exchange.submatrix_mut(p.start, p.start, p.len(), p.len()).add_gram(factor, x);
            }
            return;
        }
        // The products of different parts need the same order of the rows.
        let mut transformed = |parts: &IrrepParts| -> Vec<(Range<usize>, Matrix)> {
            let parts = parts.iter();
            parts
                .filter_map(|(irrep, vectors)| unpacked.transform_in_order(*irrep, vectors, half))
                .collect()
        };
        let x = transformed(&self.vectors);
        let Some(partners) = &self.partners else {
            for (index, (p, x_p)) in x.iter().enumerate() {
                exchange
                    .submatrix_mut(p.start, p.start, p.len(), p.len())
                    .add_gram(factor, x_p.as_ref());
                for (q, x_q) in &x[..index] {
                    let product = x_p.transpose() * x_q;
                    for (j, q) in q.clone().enumerate() {
                        for (i, p) in p.clone().enumerate() {
                            let value = factor * product[(i, j)];
                            exchange[(p, q)] += value;
                            exchange[(q, p)] += value;
                        }
                    }
                }
            }
            return;
        };
        let y = transformed(partners);
        for (p, x_p) in &x {
            for (q, y_q) in &y {
                exchange.submatrix_mut(p.start, q.start, p.len(), q.len()).add_product(
                    factor,
                    x_p.transpose(),
                    y_q.as_ref(),
                );
            }
        }
    }
}

/// The vectors `L_P` of one irrep and one batch as matrices.
struct UnpackedVectors<'a> {
    rectangles: &'a Rectangles,
    /// The elements from [`Rectangles::unpack`].
    values: &'a [f64],
    n_vectors: usize,
    /// The functions of each irrep.
    irreps: &'a [Range<usize>],
}

impl UnpackedVectors<'_> {
    /// Returns `X_pa,P = Σ_r L_pr,P c_ra` for the vectors `c_a` with elements in the irrep `r`,
    /// with the rows `aP` in any order and the columns `p`, and the functions `p`. They belong to a
    /// single irrep, and there is `None` if no function has it. The elements are written to `half`.
    fn transform<'h>(&self, r: usize, c: &Matrix, half: &'h mut Vec<f64>) -> Option<(Range<usize>, MatrixRef<'h>)> {
        let n_vectors = self.n_vectors;
        let rectangle = self.rectangles.of_irrep[r].as_ref()?;
        let p = self.irreps[rectangle.other].clone();
        let (n_p, n_r, n_terms) = (p.len(), c.nrows(), c.ncols());
        let vectors = &self.values[n_vectors * rectangle.start..][..n_vectors * n_p * n_r];
        half.resize(n_terms * n_vectors * n_p, 0.0);
        let x = if rectangle.is_first {
            MatrixMut::from_column_major_slice(half, n_terms, n_vectors * n_p).copy_from_product(
                c.transpose(),
                MatrixRef::from_column_major_slice(vectors, n_r, n_vectors * n_p),
            );
            MatrixRef::from_column_major_slice(half, n_terms * n_vectors, n_p)
        } else {
            MatrixMut::from_column_major_slice(half, n_p * n_vectors, n_terms)
                .copy_from_product(MatrixRef::from_column_major_slice(vectors, n_p * n_vectors, n_r), c.as_ref());
            MatrixRef::from_row_major_slice(half, n_vectors * n_terms, n_p)
        };
        Some((p, x))
    }

    /// As [`transform`](Self::transform), with `a` running before `P` in the rows.
    fn transform_in_order(&self, r: usize, c: &Matrix, half: &mut Vec<f64>) -> Option<(Range<usize>, Matrix)> {
        let is_first = self.rectangles.of_irrep[r].as_ref()?.is_first;
        let (n_vectors, n_terms) = (self.n_vectors, c.ncols());
        let (p, x) = self.transform(r, c, half)?;
        let ordered = Matrix::from_fn(n_terms * n_vectors, p.len(), |row, p| {
            let (a, vector) = (row % n_terms, row / n_terms);
            x[(if is_first { row } else { vector + n_vectors * a }, p)]
        });
        Some((p, ordered))
    }
}

/// Returns the sets of irreps such that the density has no elements between different sets, given
/// whether it `connects` two irreps. Irreps without any elements are left out.
fn connected_irreps(connects: &[Vec<bool>]) -> Vec<Vec<usize>> {
    let mut is_done = vec![false; connects.len()];
    let mut sets = Vec::new();
    for first in 0..connects.len() {
        if is_done[first] || !connects[first].contains(&true) {
            continue;
        }
        is_done[first] = true;
        let mut set = vec![first];
        let mut position = 0;
        while let Some(&irrep) = set.get(position) {
            for other in 0..connects.len() {
                if connects[irrep][other] && !is_done[other] {
                    is_done[other] = true;
                    set.push(other);
                }
            }
            position += 1;
        }
        sets.push(set);
    }
    sets
}

/// The elements of the vectors of one irrep as matrices over the functions of two irreps, as far as
/// they are needed.
struct Rectangles {
    /// The number of elements for each vector.
    len: usize,
    /// The pairs in the vectors, with the numbers of functions of their irreps `q` and `p`.
    parts: Vec<(PairBlock, [usize; 2])>,
    /// For each irrep, the rectangle with its functions. There is only one, because the product
    /// with the other irrep is that of the vectors.
    of_irrep: Vec<Option<Rectangle>>,
}

/// The elements between the functions of two irreps.
struct Rectangle {
    /// The first element, if there is a single vector.
    start: usize,
    /// The other irrep.
    other: usize,
    /// Whether the functions of this irrep run fastest, and not those of the other one.
    is_first: bool,
}

impl Rectangles {
    /// Takes those elements of `block` for which at least one irrep `is_needed`.
    fn new(block: &EriFactorBlock<'_>, irreps: &[Range<usize>], is_needed: &[bool]) -> Self {
        let (mut len, mut parts) = (0, Vec::new());
        let mut of_irrep: Vec<Option<Rectangle>> = irreps.iter().map(|_| None).collect();
        for &pairs in block.pair_blocks {
            if !is_needed[pairs.p] && !is_needed[pairs.q] {
                continue;
            }
            // If both irreps are the same, the matrix is symmetric, and the second one replaces the
            // first without a difference.
            for (irrep, other, is_first) in [(pairs.p, pairs.q, false), (pairs.q, pairs.p, true)] {
                of_irrep[irrep] = Some(Rectangle {
                    start: len,
                    other,
                    is_first,
                });
            }
            let dims = [pairs.q, pairs.p].map(|irrep| irreps[irrep].len());
            parts.push((pairs, dims));
            len += dims[0] * dims[1];
        }
        Self { len, parts, of_irrep }
    }

    /// Writes the elements of the vectors `batch` of `block` to `unpacked`, one rectangle after the
    /// other. In each, the functions of the irrep that is first run fastest, then the vectors, then
    /// the functions of the other irrep.
    fn unpack(&self, block: &EriFactorBlock<'_>, batch: Range<usize>, unpacked: &mut Vec<f64>) {
        unpacked.resize(self.len * batch.len(), 0.0);
        let mut remaining = unpacked.as_mut_slice();
        for &(pairs, [n_q, n_p]) in &self.parts {
            let (rectangle, rest) = remaining.split_at_mut(n_q * n_p * batch.len());
            remaining = rest;
            let is_triangle = pairs.p == pairs.q;
            let n_pairs = if is_triangle { n_q * (n_q + 1) / 2 } else { n_q * n_p };
            let vectors = batch.clone().map(|vector| &block.vector(vector)[pairs.start..][..n_pairs]);
            if is_triangle {
                unpack_symmetric(vectors, n_q, rectangle);
            } else {
                interleave_columns(vectors, n_q, rectangle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        DEF2_UNIVERSAL_JKFIT,
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_integral::{
        EriFactors,
        EriTensor,
    };
    use qc_shell::ShellKind;
    use qc_symmetry::{
        Irrep,
        Symmetry,
        SymmetryAdaptedBasis,
    };
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::*;
    use crate::in_core_blocks::tests::{
        ATOM,
        CO,
        H2O,
        N2,
        N2_TILTED,
        O2,
        densities,
        part_of_irrep,
        products,
    };
    use crate::test_utils::{
        build_jk,
        check_antisymmetric_exchange,
        check_axial_densities,
        check_equal_blocks,
        four_s,
        symmetric_matrix,
    };
    use crate::{
        FactorizedJk,
        InCoreJk,
    };

    /// Returns the builder with its work in many parts, as for a large problem, for `n_threads`
    /// threads.
    fn in_small_parts(builder: FactorizedBlockJk<'_>, n_threads: usize) -> FactorizedBlockJk<'_> {
        let builder = builder.with_threads(&Threads::new(NonZeroUsize::new(n_threads).unwrap()).unwrap());
        FactorizedBlockJk {
            division: builder.division.with_small_parts(),
            ..builder
        }
    }

    /// As [`with_builder`], for vectors over functions with a definite angular momentum.
    fn with_axial_builder(basis: &AoBasis, symmetry: &Symmetry, mut check: impl FnMut(&mut FactorizedBlockJk<'_>)) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let factors =
            EriFactorBlocks::cholesky_axial(&adapted, 1e-13, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        let mut builder = FactorizedBlockJk::new(factors);
        check(&mut builder);
        check(&mut in_small_parts(builder, 3));
    }

    /// Calls `check` with the builder of vectors over `basis` with `symmetry`, which reproduce the
    /// integrals nearly to rounding errors, and again with it [`in_small_parts`].
    fn with_builder(basis: &AoBasis, symmetry: &Symmetry, mut check: impl FnMut(&mut FactorizedBlockJk<'_>)) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let factors = EriFactorBlocks::cholesky(&adapted, 1e-13, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        let mut builder = FactorizedBlockJk::new(factors);
        check(&mut builder);
        check(&mut in_small_parts(builder, 3));
    }

    /// Returns densities over the basis functions with their names, for vectors over real
    /// functions: those without and with a definite irrep, definite ones with few orbitals in some
    /// of the irreps, one with elements between only two irreps, and zeros.
    fn all_densities(factors: &EriFactorBlocks<'_>) -> Vec<(String, Matrix)> {
        let (adapted, irreps) = (factors.adapted_basis(), factors.irreps());
        let u = adapted.transform();
        let n = u.nrows();
        let over_basis = |density: &Matrix| u * density * u.transpose();
        // Two orbitals in every second irrep, and one in the others but the last.
        let mut occupied = Matrix::zeros(n, n);
        for (index, (_, functions)) in irreps.iter().enumerate() {
            let n_orbitals = if index % 2 == 0 {
                2
            } else {
                usize::from(index + 1 < irreps.len())
            };
            let orbitals = Matrix::from_fn(n, n_orbitals, |i, a| {
                if functions.contains(&i) {
                    ((i * (2 * a + 3) + a) as f64 + 0.5).sin()
                } else {
                    0.0
                }
            });
            occupied.add_product(1.0, orbitals.as_ref(), orbitals.transpose());
        }
        let mut mixed = part_of_irrep(&symmetric_matrix(n, 1), irreps, Irrep::IDENTITY);
        if let [(_, first), .., (_, last)] = irreps {
            for (&p, &q) in first.iter().zip(last) {
                mixed[(p, q)] = 0.4;
                mixed[(q, p)] = 0.4;
            }
        }

        let random = densities(adapted, irreps).into_iter().enumerate();
        let mut densities: Vec<(String, Matrix)> =
            random.map(|(index, density)| (format!("random {index}"), density)).collect();
        densities.extend([
            ("occupied".to_owned(), over_basis(&occupied)),
            ("negative".to_owned(), over_basis(&(Matrix::zeros(n, n) - &occupied))),
            ("two irreps mixed".to_owned(), over_basis(&mixed)),
            ("zero".to_owned(), Matrix::zeros(n, n)),
        ]);
        densities
    }

    /// Compares every request for all `densities` at once with `reference`.
    fn check(
        name: &str,
        builder: &mut FactorizedBlockJk<'_>,
        reference: &mut dyn JkBuilder,
        densities: &[(String, Matrix)],
    ) {
        let views: Vec<MatrixRef<'_>> = densities.iter().map(|(_, density)| density.as_ref()).collect();
        let expected = reference.build(&views, JkRequest::JK);
        for request in [JkRequest::J, JkRequest::K, JkRequest::JK] {
            let built = builder.build(&views, request);
            assert_eq!(built.len(), densities.len());
            for ((jk, expected), (density, _)) in built.iter().zip(&expected).zip(densities) {
                for (matrix, expected, is_requested) in [
                    (&jk.j, &expected.j, request.includes_j()),
                    (&jk.k, &expected.k, request.includes_k()),
                ] {
                    assert_eq!(matrix.is_some(), is_requested, "{name} {request:?}");
                    if let (Some(matrix), Some(expected)) = (matrix, expected) {
                        assert_eq!(matrix, &matrix.transpose().to_owned(), "{name} {request:?}, {density}");
                        assert_approx_eq!(abs mat => matrix, expected, 1e-12, "{name} {request:?}, {density}");
                    }
                }
            }
        }
    }

    fn check_vs_in_core(name: &str, basis: &AoBasis, symmetry: &Symmetry, n_irreps: usize) {
        let mut reference = InCoreJk::new(EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap());
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        with_builder(basis, symmetry, |builder| {
            assert_eq!(builder.factors().irreps().len(), n_irreps, "{name}");
            let irreps = builder.factors().irreps().to_vec();
            check_antisymmetric_exchange(name, builder, &adapted, &irreps, 1e-12);
            let densities = all_densities(builder.factors());
            check(name, builder, &mut reference, &densities);
            // The same densities, some of them odd under the reflections that contain the axis.
            with_axial_builder(basis, symmetry, |builder| {
                assert_eq!(
                    builder.factors().has_real_functions(),
                    !matches!(symmetry, Symmetry::Linear(_))
                );
                let name = format!("{name}, axial");
                check(&name, builder, &mut reference, &densities);
                check_antisymmetric_exchange(&name, builder, &adapted, &irreps, 1e-12);
            });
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
    }

    #[test]
    fn test_linear_vs_in_core() {
        check_molecule(&CO, ShellKind::Spherical, 4);
        check_molecule(&N2, ShellKind::Spherical, 8);
        check_molecule(&N2, ShellKind::Cartesian, 8);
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
            assert_eq!(products(builder.factors().irreps()).len(), 8);
        });
    }

    #[test]
    fn test_fitted_vs_plain_vectors() {
        // Both have the same approximate integrals, whose errors are far above the tolerance.
        let budget = MemoryBudget::unlimited();
        let water = molecule(&H2O, 0, 1);
        let auxiliary = ao_basis(&water, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            let basis = ao_basis(&water, CC_PVDZ_HCNO, kind);
            let mut plain = FactorizedJk::new(EriFactors::density_fitting(&basis, &auxiliary, &budget).unwrap());
            for symmetry in [Symmetry::detect(&water, &basis), Symmetry::None] {
                let [adapted, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(&symmetry, basis));
                let factors = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
                let name = format!("{kind:?}, {symmetry:?}");
                let densities = all_densities(&factors);
                check(&name, &mut FactorizedBlockJk::new(factors), &mut plain, &densities);
            }
        }

        // Functions with a definite angular momentum, both for the basis and the fit.
        let oxygen = molecule(&O2, 0, 1);
        let auxiliary = ao_basis(&oxygen, CC_PVDZ_HCNO, ShellKind::Spherical);
        let basis = ao_basis(&oxygen, STO_3G, ShellKind::Spherical);
        let mut plain = FactorizedJk::new(EriFactors::density_fitting(&basis, &auxiliary, &budget).unwrap());
        let symmetry = Symmetry::detect(&oxygen, &basis);
        let [adapted, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(&symmetry, basis));
        let densities =
            all_densities(&EriFactorBlocks::density_fitting(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap());
        let factors = EriFactorBlocks::density_fitting_axial(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
        assert!(!factors.has_real_functions());
        check("O2, axial", &mut FactorizedBlockJk::new(factors), &mut plain, &densities);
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
            let factors =
                EriFactorBlocks::cholesky_axial(&adapted, 1e-13, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
            let irreps = factors.irreps().to_vec();
            let mut builder = FactorizedBlockJk::new(factors).for_axial_densities();
            check_axial_densities(name, &mut builder, &adapted, &irreps, 1e-12);
            check_equal_blocks(name, &mut builder, &adapted, 1e-12);
        }
    }

    #[test]
    fn test_same_bits_with_several_threads() {
        for atoms in [H2O.as_slice(), &N2] {
            let molecule = molecule(atoms, 0, 1);
            let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
            let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
            let run = |n_threads| {
                let builder = FactorizedBlockJk::new(
                    EriFactorBlocks::cholesky_axial(&adapted, 1e-8, &MemoryBudget::unlimited(), &Threads::serial()).unwrap(),
                );
                let densities = densities(builder.factors().adapted_basis(), builder.factors().irreps());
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
        let factors = EriFactorBlocks::cholesky(&adapted, 1e-13, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        let _ = FactorizedBlockJk::new(factors).for_axial_densities();
    }

    #[test]
    fn test_connected_irreps() {
        // Irrep 0 is connected with 3 through 2, irrep 1 only with itself, and irrep 4 with none.
        let mut connects = vec![vec![false; 5]; 5];
        for (x, y) in [(0, 2), (2, 3), (1, 1)] {
            connects[x][y] = true;
            connects[y][x] = true;
        }
        assert_eq!(connected_irreps(&connects), [vec![0, 2, 3], vec![1]]);
        assert!(connected_irreps(&[]).is_empty());
    }

    #[test]
    fn test_basis_is_that_of_the_vectors() {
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
    fn test_infinite_density_reaches_the_coulomb_matrix() {
        let water = molecule(&H2O, 0, 1);
        let water_basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        let plane = Symmetry::detect(&water, &water_basis);
        for (basis, symmetry) in [(four_s(), Symmetry::None), (water_basis, plane)] {
            with_builder(&basis, &symmetry, |builder| {
                let mut density = Matrix::identity(basis.n_functions());
                density[(1, 1)] = f64::INFINITY;
                let jk = builder.build(&[density.as_ref()], JkRequest::J);
                assert!(!jk[0].j.as_ref().unwrap()[(1, 1)].is_finite());
            });
        }
    }

    #[test]
    #[should_panic(expected = "infinite or NaN elements")]
    fn test_exchange_of_infinite_density_panics() {
        let water = molecule(&H2O, 0, 1);
        let basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        with_builder(&basis, &Symmetry::detect(&water, &basis), |builder| {
            let mut density = Matrix::identity(basis.n_functions());
            density[(1, 1)] = f64::INFINITY;
            builder.build(&[density.as_ref()], JkRequest::K);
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
