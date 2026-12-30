//! Pairs of symmetry-adapted functions, sorted by the products of their irreps, and how pairs of
//! shells contribute to them.

use std::collections::BTreeMap;
use std::ops::Range;

use qc_symmetry::{
    Irrep,
    SymmetryAdaptedBasis,
};
use qc_tensor::IndexSpace;

use crate::eri_tensor::{
    symmetric_index,
    triangle_len,
};
use crate::screened_pairs::ScreenedPair;
use crate::shell_group::ShellGroup;

/// The pairs `pq` of functions with given irreps, consecutive among the pairs with the same product
/// of irreps, i.e. in an [`EriTriangle`](crate::EriTriangle) or an
/// [`EriFactorBlock`](crate::EriFactorBlock).
///
/// `q` runs fastest, over all functions of its irrep, or only up to `p` if both irreps are the
/// same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairBlock {
    /// The index of the irrep of `p` in [`EriBlocks::irreps`](crate::EriBlocks::irreps) or
    /// [`EriFactorBlocks::irreps`](crate::EriFactorBlocks::irreps).
    pub p: usize,
    /// The index of the irrep of `q`, at most that of `p`.
    pub q: usize,
    /// The index of the first pair among those with the same product.
    pub start: usize,
}

/// Returns the groups of shells with the functions that [`SymmetryAdaptedBasis::shell_functions`]
/// has for them.
pub(crate) fn adapted_groups(adapted: &SymmetryAdaptedBasis<'_>) -> Vec<ShellGroup> {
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

/// An irrep with the indices of its adapted functions.
type IrrepFunctions = (Irrep, Vec<usize>);

/// Returns the irreps of the functions of `adapted` in ascending order, each with the indices of
/// its functions, and for each function the index of its irrep and its index within the irrep.
pub(crate) fn functions_by_irrep(adapted: &SymmetryAdaptedBasis<'_>) -> (Vec<IrrepFunctions>, Vec<[usize; 2]>) {
    let blocks = adapted.blocks().iter();
    let irreps: Vec<Irrep> = blocks
        .flat_map(|block| block.functions().map(|_| block.label().irrep()))
        .collect();
    let mut members: Vec<IrrepFunctions> = IndexSpace::from_irreps(&irreps)
        .blocks()
        .iter()
        .map(|&(irrep, dim)| (irrep, Vec::with_capacity(dim)))
        .collect();
    let positions = irreps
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
    (members, positions)
}

/// The pairs of symmetry-adapted functions in the order in which integrals are stored.
#[derive(Debug)]
pub(crate) struct FunctionPairs {
    /// The position of each adapted function: the index of its irrep in the space of all functions,
    /// and its index within the irrep.
    functions: Vec<[usize; 2]>,
    /// The irreps with the indices of their adapted functions.
    pub(crate) irreps: Vec<IrrepFunctions>,
    /// For the irreps of `p` and `q`, `p`'s being the later one, the position of the first pair.
    starts: Vec<Vec<PairPosition>>,
    /// The products of the irreps of two functions, in ascending order.
    pub(crate) products: Vec<Irrep>,
    /// The pairs of irreps for each product of irreps.
    pub(crate) blocks: Vec<Vec<PairBlock>>,
    /// The number of pairs for each product of irreps.
    pub(crate) n_pairs: Vec<usize>,
}

/// Where a pair of functions is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PairPosition {
    /// The index of the product of the irreps.
    pub(crate) product: usize,
    /// The index among the pairs with the same product.
    pub(crate) index: usize,
}

impl FunctionPairs {
    pub(crate) fn new(adapted: &SymmetryAdaptedBasis<'_>) -> Self {
        let (irreps, functions) = functions_by_irrep(adapted);
        let mut products: Vec<Irrep> = Vec::new();
        for &(p, _) in &irreps {
            products.extend(irreps.iter().map(|&(q, _)| p * q));
        }
        products.sort_unstable();
        products.dedup();
        let product_index = |irrep: Irrep| products.binary_search(&irrep).expect("a product of two irreps");
        let mut n_pairs = vec![0; products.len()];
        let mut blocks = vec![Vec::new(); products.len()];
        let mut starts = Vec::new();
        for (p, (irrep_p, functions_p)) in irreps.iter().enumerate() {
            let row = irreps[..=p].iter().enumerate().map(|(q, (irrep_q, functions_q))| {
                let (n_p, n_q) = (functions_p.len(), functions_q.len());
                let product = product_index(*irrep_p * *irrep_q);
                let index = n_pairs[product];
                blocks[product].push(PairBlock { p, q, start: index });
                n_pairs[product] += if p == q { triangle_len(n_p) } else { n_p * n_q };
                PairPosition { product, index }
            });
            starts.push(row.collect());
        }
        Self {
            functions,
            irreps,
            starts,
            products,
            blocks,
            n_pairs,
        }
    }

    /// Returns the position of the pair of the adapted functions `p` and `q` in either order.
    pub(crate) fn position(&self, p: usize, q: usize) -> PairPosition {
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
pub(crate) struct PairMap {
    pub(crate) entries: Vec<Vec<PairEntry>>,
    pub(crate) n_functions: usize,
}

/// One product of adapted functions that contains a product of shell functions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairEntry {
    /// The index of the product of the shell functions in the integrals of the kernel.
    pub(crate) source: usize,
    /// The index of the pair of adapted functions among those with the same product of irreps.
    pub(crate) target: usize,
    pub(crate) factor: f64,
}

impl PairMap {
    pub(crate) fn new(pair: &ScreenedPair, adapted: &SymmetryAdaptedBasis<'_>, pairs: &FunctionPairs) -> Self {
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

/// Pairs of shell groups that share products of adapted functions, so only all of them together
/// give these products.
///
/// The functions `a` and `b` of two groups and their images `a'` and `b'` under the inversion give
/// products of `a ± a'` with `b ± b'`, which need the pairs `ab`, `ab'`, `a'b` and `a'b'`. Without
/// inversion there is one pair in each set.
#[derive(Debug)]
pub(crate) struct PairSet {
    /// The indices of the pairs of groups.
    pub(crate) members: Vec<usize>,
    /// Members that are enough for integrals with functions of the same irrep, with the factors
    /// that make up for the other ones.
    ///
    /// A product of adapted functions is the sum of the parts from each member. The inversion maps
    /// the part from a member onto that from its image, up to the sign that it also gives to all
    /// functions of the same irrep. So both parts have the same integral with such a function, and
    /// one member with the factor 2 stands for both. Members that are their own image have the
    /// factor 1.
    pub(crate) representatives: Vec<(usize, f64)>,
    /// For each product of irreps, the indices of the pairs of adapted functions in ascending
    /// order. No other set has them.
    pub(crate) targets: Vec<Vec<usize>>,
}

impl PairSet {
    /// Divides the pairs of groups `shell_pairs` with the given `maps` into sets, in the order of
    /// their first members.
    pub(crate) fn split(
        shell_pairs: &[ScreenedPair],
        maps: &[PairMap],
        adapted: &SymmetryAdaptedBasis<'_>,
        pairs: &FunctionPairs,
    ) -> Vec<Self> {
        // The first member of the set of each pair of groups.
        let mut first_members: Vec<usize> = (0..maps.len()).collect();
        // Some pair of groups that has each pair of adapted functions.
        let mut owners: Vec<Vec<Option<usize>>> = pairs.n_pairs.iter().map(|&n| vec![None; n]).collect();
        for (index, map) in maps.iter().enumerate() {
            for (owners, entries) in owners.iter_mut().zip(&map.entries) {
                for entry in entries {
                    let owner = *owners[entry.target].get_or_insert(index);
                    let (x, y) = (first_members[owner], first_members[index]);
                    if x != y {
                        let joined = first_members.iter_mut().filter(|first| **first == x.max(y));
                        joined.for_each(|first| *first = x.min(y));
                    }
                }
            }
        }

        let mut sets: BTreeMap<usize, Self> = BTreeMap::new();
        for (index, (&first, map)) in first_members.iter().zip(maps).enumerate() {
            let set = sets.entry(first).or_insert_with(|| Self {
                members: Vec::new(),
                representatives: Vec::new(),
                targets: vec![Vec::new(); pairs.n_pairs.len()],
            });
            set.members.push(index);
            for (targets, entries) in set.targets.iter_mut().zip(&map.entries) {
                targets.extend(entries.iter().map(|entry| entry.target));
            }
        }
        let mut sets: Vec<Self> = sets.into_values().collect();
        for targets in sets.iter_mut().flat_map(|set| &mut set.targets) {
            targets.sort_unstable();
            targets.dedup();
        }

        let images = function_images(adapted);
        for set in &mut sets {
            let image = |index: usize| {
                let [a, b] = shell_pairs[index].functions();
                let [a, b] = [image_range(&images, a)?, image_range(&images, b)?];
                set.members.iter().copied().find(|&other| {
                    let [c, d] = shell_pairs[other].functions();
                    (&a, &b) == (c, d) || (&a, &b) == (d, c)
                })
            };
            let representative = |&index: &usize| match image(index) {
                Some(image) if image < index => None,
                Some(image) if image > index => Some((index, 2.0)),
                // Groups whose images are divided into other groups stand for themselves too.
                _ => Some((index, 1.0)),
            };
            set.representatives = set.members.iter().filter_map(representative).collect();
        }
        sets
    }
}

/// Returns for each function of the shells the one that the inversion maps it onto, up to the sign.
/// Without inversion, this is the function itself.
fn function_images(adapted: &SymmetryAdaptedBasis<'_>) -> Vec<usize> {
    let n = adapted.basis().n_functions();
    // A function and its image are in the same adapted functions.
    let mut members = vec![Vec::new(); n];
    for function in 0..n {
        for &(p, _) in adapted.contributions(function) {
            members[p].push(function);
        }
    }
    let image = |function: usize| {
        let (p, _) = adapted.contributions(function)[0];
        let other = members[p].iter().copied().find(|&other| other != function);
        other.unwrap_or(function)
    };
    (0..n).map(image).collect()
}

/// Returns the images of `functions` if they are consecutive and in the same order.
fn image_range(images: &[usize], functions: &Range<usize>) -> Option<Range<usize>> {
    let start = images[functions.start];
    let range = start..start + functions.len();
    images[functions.clone()].iter().copied().eq(range.clone()).then_some(range)
}
