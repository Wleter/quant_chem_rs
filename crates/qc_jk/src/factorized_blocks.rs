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
use qc_shell::AoBasis;

use crate::adapted::{
    AdaptedFunctions,
    BlockDensity,
};
use crate::factorized::{
    BATCH_SIZE,
    SignedTerms,
    by_density,
    signed_terms,
};
use crate::symmetric::{
    packed_over,
    unpack_over,
};
use crate::{
    Jk,
    JkBuilder,
    JkRequest,
};

/// A [`JkBuilder`] for integrals in the form `(pq|rs) ≈ Σ_P L_pq,P L_rs,P` over symmetry-adapted
/// functions, held as [`EriFactorBlocks`].
///
/// Densities and matrices refer to the functions of the basis, as for every builder, and a density
/// can be any symmetric matrix. The matrices are those of a [`FactorizedJk`](crate::FactorizedJk)
/// with the same approximate integrals. If the density has the symmetry of the molecule, as in the
/// iterations of Hartree–Fock, `n` irreps of similar size leave about `1/n²` of the operations of
/// the matrix products. For a density that belongs to another irrep, as in the analysis of the
/// stability, those of `K` are about twice as many, and without any symmetry `K` takes about
/// as long as without blocks.
///
/// Each [`build`](JkBuilder::build) allocates a few matrices of `N²` times a constant number of
/// elements for `N` functions, which no memory budget counts.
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
/// # Panics
///
/// In addition to the cases of [`JkBuilder::build`], a build with exchange matrices panics if a
/// density has infinite or NaN elements.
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
/// let factors = EriFactorBlocks::cholesky(&adapted, 1e-12, &MemoryBudget::unlimited())?;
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
    functions: AdaptedFunctions,
    /// The pairs of functions of each block of vectors.
    pairs: Vec<Vec<(usize, usize)>>,
}

impl<'a> FactorizedBlockJk<'a> {
    /// Creates a builder that uses the integrals given by `factors`.
    pub fn new(factors: EriFactorBlocks<'a>) -> Self {
        let functions = AdaptedFunctions::new(factors.adapted_basis(), factors.irreps());
        let pairs = factors.blocks().map(|block| functions.pairs(block.pair_blocks)).collect();
        Self {
            factors,
            functions,
            pairs,
        }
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
        let densities: Vec<BlockDensity> = densities.iter().map(|&density| self.functions.density(density)).collect();
        let over_basis = |matrices: Vec<Matrix>| -> Vec<Matrix> {
            let matrices = matrices.iter();
            matrices.map(|matrix| self.functions.matrix(matrix)).collect()
        };
        let coulomb = request.includes_j().then(|| over_basis(self.coulomb(&densities)));
        let exchange = request.includes_k().then(|| over_basis(self.exchange(&densities)));
        by_density(densities.len(), coulomb, exchange)
    }
}

impl FactorizedBlockJk<'_> {
    /// Returns the Coulomb matrix of each density over the adapted functions.
    fn coulomb(&self, densities: &[BlockDensity]) -> Vec<Matrix> {
        let n = self.basis().n_functions();
        let mut coulomb = vec![Matrix::zeros(n, n); densities.len()];
        for (block, pairs) in self.factors.blocks().zip(&self.pairs) {
            let is_needed = |density: &BlockDensity| {
                let mut pair_blocks = block.pair_blocks.iter();
                pair_blocks.any(|pairs| density.connects[pairs.p][pairs.q])
            };
            let needed: Vec<usize> = (0..densities.len()).filter(|&d| is_needed(&densities[d])).collect();
            if needed.is_empty() || block.vectors.ncols() == 0 {
                continue;
            }
            // One column per density, so that all of them are done with one pass over the vectors.
            let packed = needed
                .iter()
                .flat_map(|&d| packed_over(&densities[d].matrix, pairs.iter().copied()));
            let packed = Matrix::from_column_major(block.n_pairs, needed.len(), packed.collect());
            let sums = block.vectors * (block.vectors.transpose() * packed);
            for (&d, sums) in needed.iter().zip(sums.as_slice().chunks_exact(block.n_pairs)) {
                unpack_over(sums, pairs, &mut coulomb[d]);
            }
        }
        coulomb
    }

    /// Returns the exchange matrix of each density over the adapted functions.
    fn exchange(&self, densities: &[BlockDensity]) -> Vec<Matrix> {
        let n = self.basis().n_functions();
        let irreps = &self.functions.irreps;
        let densities: Vec<Vec<BlockTerms>> = densities.iter().map(|density| BlockTerms::new(density, irreps)).collect();
        let mut exchange = vec![Matrix::zeros(n, n); densities.len()];
        let mut is_needed = vec![false; irreps.len()];
        for (irrep, _) in densities.iter().flatten().flat_map(|terms| &terms.vectors) {
            is_needed[*irrep] = true;
        }

        let (mut unpacked, mut half) = (Vec::new(), Vec::new());
        for block in self.factors.blocks() {
            let rectangles = Rectangles::new(&block, irreps, &is_needed);
            for start in (0..block.vectors.ncols()).step_by(BATCH_SIZE) {
                let batch = start..(start + BATCH_SIZE).min(block.vectors.ncols());
                let n_vectors = batch.len();
                rectangles.unpack(&block, batch, &mut unpacked);
                for (terms, exchange) in densities.iter().zip(&mut exchange) {
                    for terms in terms {
                        terms.add_exchange(&rectangles, &unpacked, n_vectors, irreps, &mut half, exchange);
                    }
                }
            }
        }
        exchange
    }
}

/// Terms of one sign in `D̃ = Σ_a ± c_a c_aᵀ`, with elements in the same irreps.
struct BlockTerms {
    /// 1 or −1.
    sign: f64,
    /// For each irrep in which the `c_a` have elements, these as the columns of a matrix. It is a
    /// single one unless the density has elements between irreps.
    vectors: Vec<(usize, Matrix)>,
}

impl BlockTerms {
    /// Returns all terms of `density`.
    ///
    /// # Panics
    ///
    /// Panics if the density has infinite or NaN elements.
    fn new(density: &BlockDensity, irreps: &[Range<usize>]) -> Vec<Self> {
        let sets = connected_irreps(&density.connects);
        let blocks = sets.iter().map(|set| {
            let functions: Vec<usize> = set.iter().flat_map(|&irrep| irreps[irrep].clone()).collect();
            Matrix::from_fn(functions.len(), functions.len(), |i, j| {
                density.matrix[(functions[i], functions[j])]
            })
        });
        let terms = signed_terms(&blocks.collect::<Vec<_>>());
        let terms = terms.into_iter().zip(&sets).flat_map(|(terms, set)| {
            terms.into_iter().map(move |SignedTerms { sign, vectors }| {
                let mut start = 0;
                let vectors = set.iter().map(|&irrep| {
                    let first = start;
                    start += irreps[irrep].len();
                    let part = Matrix::from_fn(start - first, vectors.ncols(), |i, a| vectors[(first + i, a)]);
                    (irrep, part)
                });
                Self {
                    sign,
                    vectors: vectors.collect(),
                }
            })
        });
        terms.collect()
    }

    /// Adds the contributions of these terms and of the vectors `L_P` in `unpacked` to `exchange`.
    /// `half` is scratch space.
    fn add_exchange(
        &self,
        rectangles: &Rectangles,
        unpacked: &[f64],
        n_vectors: usize,
        irreps: &[Range<usize>],
        half: &mut Vec<f64>,
        exchange: &mut Matrix,
    ) {
        let mut parts: Vec<(Range<usize>, Matrix)> = Vec::new();
        for (r, c) in &self.vectors {
            // Without it, no function has the irrep of the X_pa,P.
            let Some(rectangle) = &rectangles.of_irrep[*r] else {
                continue;
            };
            let p = irreps[rectangle.other].clone();
            let (n_p, n_r, n_terms) = (p.len(), c.nrows(), c.ncols());
            let vectors = &unpacked[n_vectors * rectangle.start..][..n_vectors * n_p * n_r];
            half.resize(n_terms * n_vectors * n_p, 0.0);
            // X_pa,P with the rows aP, in any order, and the columns p.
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
            if self.vectors.len() == 1 {
                exchange.submatrix_mut(p.start, p.start, n_p, n_p).add_gram(self.sign, x);
            } else {
                // The products of different parts need the same order of the rows, a before P.
                let ordered = Matrix::from_fn(n_terms * n_vectors, n_p, |row, p| {
                    let (a, vector) = (row % n_terms, row / n_terms);
                    x[(if rectangle.is_first { row } else { vector + n_vectors * a }, p)]
                });
                parts.push((p, ordered));
            }
        }
        for (index, (p, x)) in parts.iter().enumerate() {
            exchange
                .submatrix_mut(p.start, p.start, p.len(), p.len())
                .add_gram(self.sign, x.as_ref());
            for (q, y) in &parts[..index] {
                let product = x.transpose() * y;
                for (j, q) in q.clone().enumerate() {
                    for (i, p) in p.clone().enumerate() {
                        let value = self.sign * product[(i, j)];
                        exchange[(p, q)] += value;
                        exchange[(q, p)] += value;
                    }
                }
            }
        }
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
        O2,
        densities,
        part_of_irrep,
        products,
    };
    use crate::test_utils::{
        build_jk,
        four_s,
        symmetric_matrix,
    };
    use crate::{
        FactorizedJk,
        InCoreJk,
    };

    /// Calls `check` with the builder of vectors over `basis` with `symmetry`, which reproduce the
    /// integrals nearly to rounding errors.
    fn with_builder(basis: &AoBasis, symmetry: &Symmetry, check: impl FnOnce(&mut FactorizedBlockJk<'_>)) {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let factors = EriFactorBlocks::cholesky(&adapted, 1e-13, &MemoryBudget::unlimited()).unwrap();
        check(&mut FactorizedBlockJk::new(factors));
    }

    /// Returns densities over the basis functions with their names: those without and with a
    /// definite irrep, definite ones with few orbitals in some of the irreps, one with elements
    /// between only two irreps, and zeros.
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

    /// Compares every request for all densities at once with `reference`.
    fn check(name: &str, builder: &mut FactorizedBlockJk<'_>, reference: &mut dyn JkBuilder, tolerance: f64) {
        let densities = all_densities(builder.factors());
        let views: Vec<MatrixRef<'_>> = densities.iter().map(|(_, density)| density.as_ref()).collect();
        let expected = reference.build(&views, JkRequest::JK);
        for request in [JkRequest::J, JkRequest::K, JkRequest::JK] {
            let built = builder.build(&views, request);
            assert_eq!(built.len(), densities.len());
            for ((jk, expected), (density, _)) in built.iter().zip(&expected).zip(&densities) {
                for (matrix, expected, is_requested) in [
                    (&jk.j, &expected.j, request.includes_j()),
                    (&jk.k, &expected.k, request.includes_k()),
                ] {
                    assert_eq!(matrix.is_some(), is_requested, "{name} {request:?}");
                    if let (Some(matrix), Some(expected)) = (matrix, expected) {
                        assert_eq!(matrix, &matrix.transpose().to_owned(), "{name} {request:?}, {density}");
                        assert_approx_eq!(abs mat => matrix, expected, tolerance, "{name} {request:?}, {density}");
                    }
                }
            }
        }
    }

    fn check_vs_in_core(name: &str, basis: &AoBasis, symmetry: &Symmetry, n_irreps: usize) {
        let mut reference = InCoreJk::new(EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap());
        with_builder(basis, symmetry, |builder| {
            assert_eq!(builder.factors().irreps().len(), n_irreps, "{name}");
            check(name, builder, &mut reference, 1e-12);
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
                let factors = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &budget).unwrap();
                let name = format!("{kind:?}, {symmetry:?}");
                check(&name, &mut FactorizedBlockJk::new(factors), &mut plain, 1e-12);
            }
        }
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
