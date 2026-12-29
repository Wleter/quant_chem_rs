//! The electron-repulsion integrals over symmetry-adapted functions, in blocks.

use qc_shell::function_offsets;
use qc_symmetry::{
    Irrep,
    SymmetryAdaptedBasis,
};
use qc_tensor::IndexSpace;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::eri_tensor::{
    PRIMITIVE_THRESHOLD_FACTOR,
    symmetric_index,
    triangle_len,
};
use crate::screened_pairs::{
    ScreenedPair,
    ScreenedPairs,
};
use crate::shell_group::ShellGroup;

/// The electron-repulsion integrals `(pq|rs)` (chemists' notation) over the functions of a
/// [`SymmetryAdaptedBasis`], without those that vanish by symmetry.
///
/// An integral vanishes unless the product of the [`Irrep`]s of `p` and `q` is that of `r` and `s`,
/// which holds in this form because the functions are real. With `n` irreps of similar size, `1/n`
/// of the integrals of an [`EriTensor`](crate::EriTensor) is left: a half for a planar molecule, a quarter for a linear one, and an eighth
/// with an inversion centre.
///
/// # Order of the elements
///
/// The functions are sorted by their irreps, keeping the order of the adapted basis within an irrep
/// (see [`IndexSpace::from_irreps`]). Only pairs `pq` with `p ≥ q` in this order are stored, sorted
/// by the product of their irreps, then by the irrep of `p`. Those with the same irreps of `p` and
/// `q` follow each other with `q` running fastest, up to `p` if both irreps are the same.
///
/// The integrals between the pairs with the same product are the lower triangle of a symmetric
/// matrix, one row after the other. The triangles of the products follow each other in
/// [`as_slice`](Self::as_slice). With a single irrep this is the order of an
/// [`EriTensor`](crate::EriTensor).
///
/// # Screening
///
/// As in an [`EriTensor`](crate::EriTensor), shell quartets with a Schwarz bound below the threshold
/// `τ` are left out. With an inversion centre an element is a sum over the functions on equivalent
/// atoms, so its error can be a few times `τ`.
///
/// # Memory
///
/// The elements are reserved from a [`MemoryBudget`] and held for the lifetime of the tensor. The
/// type is deliberately not `Clone`: a copy would double the memory outside the budget.
#[derive(Debug)]
pub struct EriBlocks<'a> {
    adapted: &'a SymmetryAdaptedBasis<'a>,
    pairs: FunctionPairs,
    /// The position of the first element for each product of irreps.
    starts: Vec<usize>,
    values: Vec<f64>,
    /// The share of the budget held by `values`.
    _reservation: MemoryReservation,
}

impl<'a> EriBlocks<'a> {
    /// Computes the integrals over the functions of `adapted`, leaving out shell quartets whose
    /// Schwarz bound is below `screening_threshold` (see [Screening](#screening)).
    ///
    /// A threshold of 0 computes every quartet with all primitives, and
    /// [`EriTensor::DEFAULT_SCREENING_THRESHOLD`](crate::EriTensor::DEFAULT_SCREENING_THRESHOLD) is a good value otherwise. The memory is reserved
    /// from `budget` before any integral is computed.
    ///
    /// # Method
    ///
    /// The kernel computes the integrals directly over the
    /// [functions of the shells](SymmetryAdaptedBasis::shell_functions) with definite irreps except
    /// for the inversion. They are added to all adapted functions that contain them, so there is no
    /// transformation of the finished integrals and no intermediate storage.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the elements don't fit in `budget` or can't be allocated.
    ///
    /// # Panics
    ///
    /// Panics if `screening_threshold` is negative or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_integral::{
    ///     EriBlocks,
    ///     EriTensor,
    /// };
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
    /// // A p shell in the plane z = 0: two functions are even (a′), and one is odd (a″).
    /// let p = Shell::new([0.0; 3], 1, ShellKind::Spherical, vec![0.8], vec![1.0])?;
    /// let basis = AoBasis::new(vec![p]);
    /// let plane = PlanarSymmetry::new([0.0; 3], [0.0, 0.0, 1.0]);
    /// let adapted = SymmetryAdaptedBasis::new(&Symmetry::Planar(plane), &basis);
    /// let budget = MemoryBudget::unlimited();
    /// let eri = EriBlocks::compute(&adapted, 0.0, &budget)?;
    ///
    /// // Three pairs a′a′ and one a″a″ are even, two pairs are odd: 4 · 5 / 2 + 2 · 3 / 2 elements.
    /// assert_eq!(eri.as_slice().len(), 13);
    /// let plain = EriTensor::compute(&basis, 0.0, &budget)?;
    /// assert!((eri.get(2, 2, 2, 2) - plain.get(2, 2, 2, 2)).abs() < 1e-14);
    /// assert_eq!(eri.get(0, 0, 0, 2), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn compute(
        adapted: &'a SymmetryAdaptedBasis<'a>,
        screening_threshold: f64,
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        assert!(
            screening_threshold.is_finite() && screening_threshold >= 0.0,
            "the screening threshold must be finite and non-negative, got {screening_threshold}"
        );
        let pairs = FunctionPairs::new(adapted);
        let starts = function_offsets(pairs.n_pairs.iter().map(|&n| triangle_len(n)));
        let len = pairs.n_pairs.iter().map(|&n| triangle_len(n)).sum();
        let (mut values, reservation) = budget.filled_vec(len, 0.0, "electron-repulsion tensor")?;

        let mut screened =
            ScreenedPairs::from_groups(&adapted_groups(adapted), PRIMITIVE_THRESHOLD_FACTOR * screening_threshold);
        let maps: Vec<PairMap> = screened
            .pairs()
            .iter()
            .map(|pair| PairMap::new(pair, adapted, &pairs))
            .collect();
        screened.for_each_quartet(screening_threshold, |[bra, ket], block| {
            add_block(&mut values, &starts, block, [&maps[bra], &maps[ket]], bra == ket);
        });
        Ok(Self {
            adapted,
            pairs,
            starts,
            values,
            _reservation: reservation,
        })
    }

    /// Returns the functions that the indices refer to.
    pub fn adapted_basis(&self) -> &'a SymmetryAdaptedBasis<'a> {
        self.adapted
    }

    /// Returns `(pq|rs)` for any order of the indices, 0 if it vanishes by symmetry.
    ///
    /// The indices are those of the adapted functions, the columns of
    /// [`SymmetryAdaptedBasis::transform`].
    ///
    /// # Panics
    ///
    /// Panics if an index is not below the number of functions.
    pub fn get(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let (bra, ket) = (self.pairs.position(p, q), self.pairs.position(r, s));
        if bra.product != ket.product {
            return 0.0;
        }
        self.values[self.starts[bra.product] + symmetric_index(bra.index, ket.index)]
    }

    /// Returns the stored elements (see [Order of the elements](#order-of-the-elements)).
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Returns the irreps of the functions in the order of the storage, each with the indices of
    /// its adapted functions in this order.
    pub fn irreps(&self) -> &[(Irrep, Vec<usize>)] {
        &self.pairs.irreps
    }

    /// Returns the triangles of integrals between the pairs with the same product of irreps, in the
    /// order of the storage.
    pub fn triangles(&self) -> impl Iterator<Item = EriTriangle<'_>> {
        let pairs = self.pairs.blocks.iter().zip(&self.pairs.n_pairs);
        pairs.zip(&self.starts).map(|((blocks, &n_pairs), &start)| EriTriangle {
            pair_blocks: blocks,
            n_pairs,
            values: &self.values[start..][..triangle_len(n_pairs)],
        })
    }
}

/// The integrals `(pq|rs)` of an [`EriBlocks`] between all pairs whose irreps have the same
/// product, see [`EriBlocks::triangles`].
#[derive(Clone, Copy, Debug)]
pub struct EriTriangle<'a> {
    /// The pairs, grouped by the irreps of their functions, in ascending [`start`](PairBlock::start)
    /// without gaps.
    pub pair_blocks: &'a [PairBlock],
    /// The number of pairs.
    pub n_pairs: usize,
    /// The elements with `pq ≥ rs`: row `pq` has `pq + 1` of them and begins at `pq(pq + 1)/2`.
    pub values: &'a [f64],
}

/// The pairs `pq` of functions with given irreps, consecutive in an [`EriTriangle`].
///
/// `q` runs fastest, over all functions of its irrep, or only up to `p` if both irreps are the
/// same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairBlock {
    /// The index of the irrep of `p` in [`EriBlocks::irreps`].
    pub p: usize,
    /// The index of the irrep of `q`, at most that of `p`.
    pub q: usize,
    /// The index of the first pair within the triangle.
    pub start: usize,
}

/// Returns the groups of shells with the functions that [`SymmetryAdaptedBasis::shell_functions`]
/// has for them.
fn adapted_groups(adapted: &SymmetryAdaptedBasis<'_>) -> Vec<ShellGroup> {
    let mut shell = 0;
    ShellGroup::split(adapted.basis().shells())
        .into_iter()
        .map(|group| {
            // The shells of a group have the same angular momentum and kind, so also the same
            // functions.
            let functions = adapted.shell_functions(shell);
            shell += group.contractions().len();
            group.with_functions(functions)
        })
        .collect()
}

/// The pairs of symmetry-adapted functions in the order in which integrals are stored.
#[derive(Debug)]
struct FunctionPairs {
    /// The position of each adapted function: the index of its irrep in the space of all functions,
    /// and its index within the irrep.
    functions: Vec<[usize; 2]>,
    /// The irreps with the indices of their adapted functions.
    irreps: Vec<(Irrep, Vec<usize>)>,
    /// For the irreps of `p` and `q`, `p`'s being the later one, the position of the first pair.
    starts: Vec<Vec<PairPosition>>,
    /// The pairs of irreps for each product of irreps.
    blocks: Vec<Vec<PairBlock>>,
    /// The number of pairs for each product of irreps.
    n_pairs: Vec<usize>,
}

/// Where a pair of functions is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PairPosition {
    /// The index of the product of the irreps.
    product: usize,
    /// The index among the pairs with the same product.
    index: usize,
}

impl FunctionPairs {
    fn new(adapted: &SymmetryAdaptedBasis<'_>) -> Self {
        let blocks = adapted.blocks().iter();
        let irreps: Vec<Irrep> = blocks
            .flat_map(|block| block.functions().map(|_| block.label().irrep()))
            .collect();
        let space = IndexSpace::from_irreps(&irreps);
        let mut members: Vec<(Irrep, Vec<usize>)> = space
            .blocks()
            .iter()
            .map(|&(irrep, dim)| (irrep, Vec::with_capacity(dim)))
            .collect();
        let functions = irreps
            .iter()
            .enumerate()
            .map(|(function, irrep)| {
                let block = members.iter().position(|(other, _)| other == irrep);
                let block = block.expect("the space has all irreps");
                let functions = &mut members[block].1;
                functions.push(function);
                [block, functions.len() - 1]
            })
            .collect();

        let mut products: Vec<Irrep> = Vec::new();
        for &(p, _) in space.blocks() {
            products.extend(space.blocks().iter().map(|&(q, _)| p * q));
        }
        products.sort_unstable();
        products.dedup();
        let product_index = |irrep: Irrep| products.binary_search(&irrep).expect("a product of two irreps");
        let mut n_pairs = vec![0; products.len()];
        let mut blocks = vec![Vec::new(); products.len()];
        let mut starts = Vec::new();
        for (p, &(irrep_p, n_p)) in space.blocks().iter().enumerate() {
            let row = space.blocks()[..=p].iter().enumerate().map(|(q, &(irrep_q, n_q))| {
                let product = product_index(irrep_p * irrep_q);
                let index = n_pairs[product];
                blocks[product].push(PairBlock { p, q, start: index });
                n_pairs[product] += if p == q { triangle_len(n_p) } else { n_p * n_q };
                PairPosition { product, index }
            });
            starts.push(row.collect());
        }
        Self {
            functions,
            irreps: members,
            starts,
            blocks,
            n_pairs,
        }
    }

    /// Returns the position of the pair of the adapted functions `p` and `q` in either order.
    fn position(&self, p: usize, q: usize) -> PairPosition {
        let (p, q) = (self.functions[p], self.functions[q]);
        let ([block_p, p], [block_q, q]) = if p >= q { (p, q) } else { (q, p) };
        let start = self.starts[block_p][block_q];
        let index = if block_p == block_q {
            symmetric_index(p, q)
        } else {
            p * self.irreps[block_q].1.len() + q
        };
        PairPosition {
            product: start.product,
            index: start.index + index,
        }
    }

    /// Returns whether the adapted function `p` comes before `q` in the order of the storage.
    fn is_before(&self, p: usize, q: usize) -> bool {
        self.functions[p] < self.functions[q]
    }
}

/// How the products of the functions of a pair of shell groups enter those of the adapted
/// functions, for each product of irreps.
#[derive(Debug)]
struct PairMap {
    entries: Vec<Vec<PairEntry>>,
    n_functions: usize,
}

/// One product of adapted functions that contains a product of shell functions.
#[derive(Clone, Copy, Debug)]
struct PairEntry {
    /// The index of the product of the shell functions in the integrals of the kernel.
    source: usize,
    /// The index of the pair of adapted functions among those with the same product of irreps.
    target: usize,
    factor: f64,
}

impl PairMap {
    fn new(pair: &ScreenedPair, adapted: &SymmetryAdaptedBasis<'_>, pairs: &FunctionPairs) -> Self {
        let [a, b] = pair.functions();
        let mut entries = vec![Vec::new(); pairs.n_pairs.len()];
        let mut targets: Vec<(PairPosition, f64)> = Vec::new();
        let products = a.clone().flat_map(|i| b.clone().map(move |j| (i, j)));
        for (source, (i, j)) in products.enumerate() {
            targets.clear();
            for &(p, factor_p) in adapted.contributions(i) {
                for &(q, factor_q) in adapted.contributions(j) {
                    // The groups a and b stand for b and a too, so a stored product pq contains
                    // both φ_i φ_j and φ_j φ_i. If the groups are the same, both products are in
                    // the block, and each is only counted in its own order.
                    let factor = if a != b {
                        if p == q { 2.0 } else { 1.0 }
                    } else if pairs.is_before(p, q) {
                        continue;
                    } else {
                        1.0
                    };
                    targets.push((pairs.position(p, q), factor * factor_p * factor_q));
                }
            }
            // For two functions that the inversion maps onto each other, gu and ug are the same
            // stored product with opposite signs.
            targets.sort_unstable_by_key(|&(position, _)| position);
            for equal in targets.chunk_by(|x, y| x.0 == y.0) {
                let factor: f64 = equal.iter().map(|(_, factor)| factor).sum();
                if factor != 0.0 {
                    let PairPosition { product, index: target } = equal[0].0;
                    entries[product].push(PairEntry { source, target, factor });
                }
            }
        }
        Self {
            entries,
            n_functions: a.len() * b.len(),
        }
    }
}

/// Adds the integrals between two pairs of shell groups to the elements that contain them.
///
/// `block` has a row for each product of functions of the first pair and a column for each one of
/// the second. It also stands for the integrals with the two pairs exchanged, unless they are the
/// `same_pair`: then these are in the block, and each element is only counted in its own order.
fn add_block(values: &mut [f64], starts: &[usize], block: &[f64], [bra, ket]: [&PairMap; 2], same_pair: bool) {
    for ((bra_entries, ket_entries), &start) in bra.entries.iter().zip(&ket.entries).zip(starts) {
        let values = &mut values[start..];
        for bra_entry in bra_entries {
            let row = &block[bra_entry.source * ket.n_functions..][..ket.n_functions];
            for ket_entry in ket_entries {
                let value = bra_entry.factor * ket_entry.factor * row[ket_entry.source];
                let (pq, rs) = (bra_entry.target, ket_entry.target);
                if same_pair {
                    if pq >= rs {
                        values[symmetric_index(pq, rs)] += value;
                    }
                } else {
                    values[symmetric_index(pq, rs)] += if pq == rs { 2.0 * value } else { value };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_matrix::Matrix;
    use qc_shell::ShellKind;
    use qc_symmetry::Symmetry;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::EriTensor;

    const N2: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])];
    /// Off the origin and along (1, 2, 2).
    const N2_TILTED: [(&str, [f64; 3]); 2] = [("N", [0.4, -0.7, 0.2]), ("N", [1.1, 0.7, 1.6])];
    const CO2: [(&str, [f64; 3]); 3] = [("O", [0.0, 0.0, -2.2]), ("C", [0.0; 3]), ("O", [0.0, 0.0, 2.2])];
    const CO_TILTED: [(&str, [f64; 3]); 2] = [("C", [0.4, -0.7, 0.2]), ("O", [1.1, 0.7, 1.6])];
    const H2O: [(&str, [f64; 3]); 3] = [
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ];
    /// In no coordinate plane.
    const HNO_TILTED: [(&str, [f64; 3]); 3] = [("H", [1.5, 1.2, 0.3]), ("N", [0.0, 0.0, 0.0]), ("O", [-0.6, 0.9, 2.0])];

    /// Returns `Σ_ijkl U_ip U_jq U_kr U_ls (ij|kl)` for all indices, the first one running fastest,
    /// from the integrals over basis functions.
    fn transformed(eri: &EriTensor<'_>, u: &Matrix) -> Vec<f64> {
        let n = eri.n_functions();
        let indices = |mut position: usize| {
            [(); 4].map(|()| {
                let index = position % n;
                position /= n;
                index
            })
        };
        let mut values: Vec<f64> = (0..n.pow(4))
            .map(|position| {
                let [i, j, k, l] = indices(position);
                eri.get(i, j, k, l)
            })
            .collect();
        // Each step transforms the first index and makes it the last one.
        for _ in 0..4 {
            let matrix = Matrix::from_column_major(n, n.pow(3), values);
            values = (matrix.transpose() * u).as_slice().to_vec();
        }
        values
    }

    /// Compares all integrals with the transformed ones over basis functions.
    fn check(atoms: &[(&str, [f64; 3])], basis_set: &str, kind: ShellKind, symmetry: Option<Symmetry>, n_irreps: usize) {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, basis_set, kind);
        let symmetry = symmetry.unwrap_or_else(|| Symmetry::detect(&molecule, &basis));
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let budget = MemoryBudget::unlimited();
        let blocks = EriBlocks::compute(&adapted, 0.0, &budget).unwrap();
        assert_eq!(blocks.irreps().len(), n_irreps);

        let reference = transformed(&EriTensor::compute(&basis, 0.0, &budget).unwrap(), adapted.transform());
        let n = basis.n_functions();
        let irreps: Vec<Irrep> = (0..n)
            .map(|p| {
                let block = adapted.blocks().iter().find(|block| block.functions().contains(&p));
                block.unwrap().label().irrep()
            })
            .collect();
        let mut largest_error = 0.0_f64;
        for (position, expected) in reference.iter().enumerate() {
            let [p, q, r, s] = [1, n, n * n, n.pow(3)].map(|stride| position / stride % n);
            let value = blocks.get(p, q, r, s);
            if irreps[p] * irreps[q] * irreps[r] * irreps[s] != Irrep::IDENTITY {
                assert_eq!(value, 0.0, "({p} {q}|{r} {s}) vanishes by symmetry");
            }
            largest_error = largest_error.max((value - expected).abs());
        }
        assert!(largest_error < 2e-14, "{atoms:?}, {kind:?}: {largest_error:e}");
    }

    #[test]
    fn test_symmetries_of_molecules() {
        for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
            check(&N2, CC_PVDZ_HCNO, kind, None, 8);
            check(&N2_TILTED, CC_PVDZ_HCNO, kind, None, 8);
            check(&CO_TILTED, CC_PVDZ_HCNO, kind, None, 4);
            check(&H2O, CC_PVDZ_HCNO, kind, None, 2);
            check(&H2O, CC_PVDZ_HCNO, kind, Some(Symmetry::None), 1);
        }
    }

    #[test]
    fn test_symmetries_of_larger_molecules() {
        // An atom on the inversion centre beside two that are exchanged, and a tilted plane.
        check(&CO2, CC_PVDZ_HCNO, ShellKind::Spherical, None, 8);
        check(&HNO_TILTED, CC_PVDZ_HCNO, ShellKind::Spherical, None, 2);
    }

    #[test]
    fn test_one_irrep_has_the_order_of_the_tensor() {
        let molecule = molecule(&H2O, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
        let budget = MemoryBudget::unlimited();
        for threshold in [0.0, EriTensor::DEFAULT_SCREENING_THRESHOLD] {
            let blocks = EriBlocks::compute(&adapted, threshold, &budget).unwrap();
            let tensor = EriTensor::compute(&basis, threshold, &budget).unwrap();
            assert_eq!(blocks.as_slice().len(), tensor.as_slice().len());
            assert_approx_eq!(abs iter => blocks.as_slice(), tensor.as_slice(), 1e-15);
        }
    }

    #[test]
    fn test_documented_order() {
        // The pairs of functions in the documented order, from the irreps of the functions.
        let molecule = molecule(&N2, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        let blocks = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::unlimited()).unwrap();
        let mut functions: Vec<(Irrep, usize)> = adapted
            .blocks()
            .iter()
            .flat_map(|block| block.functions().map(|p| (block.label().irrep(), p)))
            .collect();
        functions.sort();
        let mut pairs = Vec::new();
        for (p, &(irrep_p, function_p)) in functions.iter().enumerate() {
            for &(irrep_q, function_q) in &functions[..=p] {
                pairs.push((irrep_p * irrep_q, irrep_p, irrep_q, function_p, function_q));
            }
        }
        // Stable, so p and q stay in order, q running fastest.
        pairs.sort_by_key(|&(product, p, q, _, _)| (product, p, q));
        let mut stored = blocks.as_slice().iter();
        for equal in pairs.chunk_by(|x, y| x.0 == y.0) {
            for (pq, &(_, _, _, p, q)) in equal.iter().enumerate() {
                for &(_, _, _, r, s) in &equal[..=pq] {
                    assert_eq!(stored.next(), Some(&blocks.get(p, q, r, s)));
                }
            }
        }
        assert_eq!(stored.next(), None);
    }

    #[test]
    fn test_triangles() {
        // The pairs of functions of the blocks, in their documented order, give the elements in the
        // order of the storage.
        let molecule = molecule(&N2, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        for symmetry in [Symmetry::detect(&molecule, &basis), Symmetry::None] {
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            let blocks = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::unlimited()).unwrap();
            let irreps = blocks.irreps();
            assert!(irreps.is_sorted_by_key(|(irrep, _)| *irrep));
            let mut stored = blocks.as_slice().iter();
            for triangle in blocks.triangles() {
                let mut pairs = Vec::new();
                for block in triangle.pair_blocks {
                    assert_eq!(block.start, pairs.len());
                    let [p_functions, q_functions] = [block.p, block.q].map(|irrep| &irreps[irrep].1);
                    for (n, &p) in p_functions.iter().enumerate() {
                        let n_q = if block.p == block.q { n + 1 } else { q_functions.len() };
                        pairs.extend(q_functions[..n_q].iter().map(|&q| (p, q)));
                    }
                }
                let mut values = triangle.values.iter();
                for (pq, &(p, q)) in pairs.iter().enumerate() {
                    for &(r, s) in &pairs[..=pq] {
                        let element = values.next();
                        assert_eq!(element, Some(&blocks.get(p, q, r, s)));
                        assert_eq!(element, stored.next());
                    }
                }
                assert_eq!(values.next(), None);
                assert_eq!(triangle.n_pairs, pairs.len());
            }
            assert_eq!(stored.next(), None);
        }
    }

    #[test]
    fn test_screening() {
        // Two molecules of hydrogen on one axis, far enough apart that many quartets are left out.
        let atoms = [-10.7, -9.3, 9.3, 10.7].map(|z| ("H", [0.0, 0.0, z]));
        let molecule = molecule(&atoms, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        let compute = |threshold| EriBlocks::compute(&adapted, threshold, &MemoryBudget::unlimited()).unwrap();
        let full = compute(0.0);
        for threshold in [1e-12, 1e-6, 1e-3] {
            let screened = compute(threshold);
            let errors = screened.as_slice().iter().zip(full.as_slice()).map(|(x, y)| (x - y).abs());
            let largest = errors.fold(0.0, f64::max);
            assert!(largest > 0.0 && largest < 4.0 * threshold, "{threshold:e}: {largest:e}");
        }
    }

    #[test]
    fn test_memory_is_reserved_and_released() {
        // H2O STO-3G has 6 even functions and 1 odd one: 22 even and 6 odd pairs.
        let molecule = molecule(&H2O, 0, 1);
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        let adapted = SymmetryAdaptedBasis::new(&Symmetry::detect(&molecule, &basis), &basis);
        let bytes = (22 * 23 / 2 + 6 * 7 / 2) * size_of::<f64>();
        let budget = MemoryBudget::new(bytes);
        let blocks = EriBlocks::compute(&adapted, 0.0, &budget).unwrap();
        assert!(std::ptr::eq(blocks.adapted_basis(), &adapted));
        assert_eq!(budget.used(), bytes);
        drop(blocks);
        assert_eq!(budget.used(), 0);
        let error = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::new(bytes - 1)).unwrap_err();
        assert!(matches!(error, MemoryError::ExceedsBudget { .. }), "{error:?}");
    }
}
