//! Integrals and sums of products over spatial orbitals, in symmetry blocks.
//!
//! Integrals are in chemists' notation, `(pq|rs)`, and without complex conjugation, as all other
//! quantities.
//!
//! The orbitals are real or have a definite angular momentum `m` about the axis of a linear
//! molecule. In the second case the indices of the columns stand for the conjugates of the
//! orbitals, which have `−m` (see [`BlockTensor`]). All numbers are real, and they stay the same if
//! every orbital is replaced by its conjugate, because both have the same radial part. A sum over
//! an orbital in one factor and its conjugate in the other one is the sum over real orbitals, so
//! the equations are those for real orbitals.

use std::ops::Range;

use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
};
use qc_matrix::Matrix;
use qc_orbital_integrals::{
    BlockHalfTransformed,
    BlockSource,
    EriSource,
    HalfTransformed,
    OrbitalIntegrals,
    OrbitalSet,
    TransformedVectors,
};
use qc_symmetry::Irrep;
use qc_tensor::{
    BlockTensor,
    IndexSpace,
    add_block_contraction,
    add_block_permuted,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::block_ladder::BlockLadder;
use crate::spin_tensor::Space;

/// What the memory of the tensors is used for, in errors.
pub(crate) const PURPOSE: &str = "coupled-cluster tensors";

/// The occupied and the empty orbitals as spaces of tensor indices, and the memory for tensors over
/// them.
#[derive(Debug)]
pub(crate) struct OrbitalSpaces<'a> {
    pub(crate) occupied: IndexSpace,
    pub(crate) empty: IndexSpace,
    pub(crate) budget: &'a MemoryBudget,
}

impl<'a> OrbitalSpaces<'a> {
    pub(crate) fn new(occupied: &OrbitalSet, empty: &OrbitalSet, budget: &'a MemoryBudget) -> Self {
        let [occupied, empty] = [occupied, empty].map(|set| IndexSpace::from_irreps(&set.irreps));
        Self { occupied, empty, budget }
    }

    /// Returns a tensor of zeros over the orbitals for which `labels` stand (see [`Space::of`]). A
    /// bar separates the indices of the rows from those of the columns, as in `"ij|ab"`. The
    /// columns are over the conjugates of the orbitals.
    pub(crate) fn tensor(&self, labels: &str) -> Result<BlockTensor, MemoryError> {
        let (rows, columns) = labels.split_once('|').expect("the labels have a bar");
        let spaces = |labels: &str| -> Vec<IndexSpace> {
            let spaces = labels.chars().map(|label| match Space::of(label) {
                Space::Occupied => self.occupied.clone(),
                Space::Empty => self.empty.clone(),
            });
            spaces.collect()
        };
        let rows = spaces(rows);
        let columns: Vec<IndexSpace> = spaces(columns).iter().map(IndexSpace::inverse).collect();
        BlockTensor::zeros(&rows, &columns, self.budget, PURPOSE)
    }

    /// Returns the elements of `matrix` that don't vanish by symmetry as a tensor. Its rows and
    /// columns are the orbitals for which the two `labels` stand, sorted by irrep.
    pub(crate) fn tensor_from_matrix(&self, labels: &str, matrix: &Matrix) -> Result<BlockTensor, MemoryError> {
        let mut tensor = self.tensor(labels)?;
        let [rows, columns] = starts_of_irreps(&tensor);
        tensor.for_each_sub_block_mut(|block| {
            let (row, column) = (rows[block.irreps[0]], columns[block.irreps[1]]);
            for q in 0..block.dims[1] {
                for p in 0..block.dims[0] {
                    block.values[p * block.strides[0] + q * block.strides[1]] = matrix[(row + p, column + q)];
                }
            }
        });
        Ok(tensor)
    }

    /// Adds `factor · Σ a · b` to `target`, summed over the indices that `a` and `b` share. Each
    /// tensor is given with the names of its indices.
    pub(crate) fn add(
        &self,
        (target, labels): (&mut BlockTensor, &str),
        factor: f64,
        (a, a_labels): (&BlockTensor, &str),
        (b, b_labels): (&BlockTensor, &str),
    ) -> Result<(), MemoryError> {
        add_block_contraction(
            target.labelled_mut(labels),
            factor,
            a.labelled(a_labels),
            b.labelled(b_labels),
            self.budget,
        )
    }
}

/// Adds `factor · Σ_k source` to `target`. Each tensor is given with the names of its indices,
/// two for `target`, and two more for `source` that are both the summed index, as in `"kbkc"`.
pub(crate) fn add_trace(
    (target, labels): (&mut BlockTensor, &str),
    factor: f64,
    (source, source_labels): (&BlockTensor, &str),
) {
    let spaces: Vec<&IndexSpace> = source.spaces().collect();
    let find = |space: usize, irrep: Irrep| {
        let position = spaces[space].blocks().iter().position(|&(other, _)| other == irrep);
        position.expect("both tensors have the same irreps")
    };
    let free: Vec<usize> = labels
        .chars()
        .map(|label| source_labels.find(label).expect("the source has the indices of the target"))
        .collect();
    let summed: Vec<usize> = (0..spaces.len()).filter(|index| !free.contains(index)).collect();
    let (&[row, column], &[first, second]) = (&free[..], &summed[..]) else {
        panic!("a trace of {source_labels:?} can't have the indices {labels:?}")
    };
    let target_spaces: Vec<IndexSpace> = target.spaces().cloned().collect();
    target.for_each_sub_block_mut(|target| {
        let mut irreps = [0; 4];
        for (index, (space, &irrep)) in [row, column].into_iter().zip(target_spaces.iter().zip(&target.irreps)) {
            irreps[index] = find(index, space.blocks()[irrep].0);
        }
        for (number, &(irrep, dim)) in spaces[first].blocks().iter().enumerate() {
            // An orbital meets its conjugate.
            irreps[first] = number;
            irreps[second] = find(second, irrep.inverse());
            let source = source.sub_block(&irreps);
            for c in 0..target.dims[1] {
                for k in 0..dim {
                    let start = k * (source.strides[first] + source.strides[second]) + c * source.strides[column];
                    for r in 0..target.dims[0] {
                        target.values[r * target.strides[0] + c * target.strides[1]] +=
                            factor * source.values[start + r * source.strides[row]];
                    }
                }
            }
        }
    });
}

/// Returns the number of orbitals before those of each irrep, for the rows and for the columns of a
/// tensor with two indices.
fn starts_of_irreps(tensor: &BlockTensor) -> [Vec<usize>; 2] {
    let starts = tensor.spaces().map(|space| {
        let blocks = space.blocks().iter();
        blocks
            .scan(0, |start, &(_, dim)| Some(std::mem::replace(start, *start + dim)))
            .collect()
    });
    let starts: Vec<Vec<usize>> = starts.collect();
    starts.try_into().expect("the tensor has two indices")
}

/// Returns a tensor with one index for the rows and one for the columns as a matrix, with the zeros
/// between orbitals of different irreps.
pub(crate) fn to_matrix(tensor: &BlockTensor) -> Matrix {
    let dims: Vec<usize> = tensor.spaces().map(IndexSpace::dim).collect();
    let [rows, columns] = starts_of_irreps(tensor);
    let mut matrix = Matrix::zeros(dims[0], dims[1]);
    for block in tensor.sub_blocks() {
        let (row, column) = (rows[block.irreps[0]], columns[block.irreps[1]]);
        for q in 0..block.dims[1] {
            for p in 0..block.dims[0] {
                matrix[(row + p, column + q)] = block.values[p * block.strides[0] + q * block.strides[1]];
            }
        }
    }
    matrix
}

/// Divides the elements of `tensor` by the energies of the occupied orbitals minus those of the
/// empty ones, `ε_i + ε_j − ε_a − ε_b` for the order `ij|ab` of the indices. An orbital and its
/// conjugate have the same energy.
///
/// `orbitals` are the sets over which the indices run, sorted by irrep, the occupied ones first.
/// Differences above `largest` are replaced by it.
pub(crate) fn divide_by_energies(tensor: &mut BlockTensor, orbitals: &[&OrbitalSet], largest: f64) {
    let energies: Vec<Vec<&[f64]>> = orbitals.iter().map(|set| set.energies_by_irrep()).collect();
    let n_occupied = orbitals.len() / 2;
    tensor.for_each_sub_block_mut(|block| {
        let of_index: Vec<&[f64]> = energies
            .iter()
            .zip(&block.irreps)
            .map(|(energies, &irrep)| energies[irrep])
            .collect();
        let (first, others) = of_index.split_first().expect("the tensor has indices");
        for combination in 0..others.iter().map(|energies| energies.len()).product() {
            let (mut shift, mut position, mut rest) = (0.0, 0, combination);
            for (index, energies) in (1..).zip(others) {
                let number = rest % energies.len();
                shift += if index < n_occupied {
                    energies[number]
                } else {
                    -energies[number]
                };
                position += number * block.strides[index];
                rest /= energies.len();
            }
            // The first index of the rows has the stride 1.
            for (value, energy) in block.values[position..].iter_mut().zip(*first) {
                *value /= (energy + shift).min(largest);
            }
        }
    });
}

/// The integrals `(pq|rs)` over spatial orbitals, named by the kinds of `p`, `q`, `r` and `s`: `o`
/// for occupied, `v` for empty (virtual) ones.
///
/// A bar in the order of the indices separates rows and columns. The largest integrals are stored
/// in several orders, because a reordered copy in every iteration would need the same memory.
#[derive(Debug)]
pub(crate) struct BlockIntegrals {
    /// `(kc|ij)` in the order `kc|ij`.
    pub(crate) ovoo: BlockTensor,
    /// `(ki|lj)` in the order `ki|lj`.
    pub(crate) oooo: BlockTensor,
    /// `(ac|ki)` in the order `ac|ki`.
    pub(crate) vvoo: BlockTensor,
    /// `(kc|ld)` in the order `kc|ld`.
    pub(crate) ovov: BlockTensor,
    /// `(kd|lc)` in the order `kc|ld`.
    pub(crate) ovov_exchanged: BlockTensor,
    /// `(bd|kc)` in the order `bdk|c`, for sums over `c`.
    pub(crate) vvov_by_last: BlockTensor,
    /// `(bd|kc)` in the order `d|bkc`, for sums over `d`. `None` if the elements of `vvov_by_last`
    /// have the same order.
    vvov_by_first: Option<BlockTensor>,
    /// `(bd|kc)` in the order `cd|kb`, for sums over `cd`.
    pub(crate) vvov_exchanged: BlockTensor,
    /// `(ac|bd)`
    pub(crate) vvvv: BlockLadder,
}

impl BlockIntegrals {
    /// Computes the integrals over the orbitals `o` and `v` of `spaces`, which have to be
    /// [arranged](BlockSource::arranged), from the integrals `eri`. Integrals given by vectors are
    /// assembled completely.
    pub(crate) fn new(
        eri: BlockSource<'_>,
        o: &OrbitalSet,
        v: &OrbitalSet,
        spaces: &OrbitalSpaces<'_>,
    ) -> Result<Self, MemoryError> {
        let budget = spaces.budget;
        // The largest first, because the transformation needs scratch space beside them.
        let (vvvv, by_pairs) = match eri {
            BlockSource::FactorBlocks(factors) => {
                // Both need the vectors for the pairs of empty orbitals.
                let vv = TransformedVectors::new(factors, [v, v], budget)?;
                let vvvv = BlockLadder::from_vectors(&vv, &spaces.empty, budget)?;
                (vvvv, ByPairs::from_vectors(factors, &vv, [o, v], budget)?)
            }
            BlockSource::Blocks(blocks) => {
                let vvvv = BlockLadder::new(eri, v, budget)?;
                (vvvv, ByPairs::from_blocks(blocks, [o, v], budget)?)
            }
            BlockSource::Plain(plain) => {
                let vvvv = BlockLadder::new(eri, v, budget)?;
                (vvvv, ByPairs::from_plain(plain, [o, v], spaces)?)
            }
        };
        let ByPairs {
            vvov,
            ovov,
            ovoo,
            vvoo,
            oooo,
        } = by_pairs;
        // With a single irrep of the empty orbitals the elements have the same order for every
        // division into rows and columns, and (bd|kc) = (db|kc).
        let (vvov_by_last, vvov_by_first) = if spaces.empty.blocks().len() > 1 {
            let mut by_last = spaces.tensor("bdk|c")?;
            add_block_permuted(by_last.labelled_mut("bdkc"), 1.0, vvov.labelled("bdkc"));
            drop(vvov);
            let mut by_first = spaces.tensor("d|bkc")?;
            add_block_permuted(by_first.labelled_mut("dbkc"), 1.0, by_last.labelled("bdkc"));
            (by_last, Some(by_first))
        } else {
            (vvov, None)
        };
        let mut vvov_exchanged = spaces.tensor("cd|kb")?;
        add_block_permuted(vvov_exchanged.labelled_mut("cdkb"), 1.0, vvov_by_last.labelled("bdkc"));
        let mut ovov_exchanged = spaces.tensor("kc|ld")?;
        add_block_permuted(ovov_exchanged.labelled_mut("kcld"), 1.0, ovov.labelled("kdlc"));
        Ok(Self {
            ovoo,
            oooo,
            vvoo,
            ovov,
            ovov_exchanged,
            vvov_by_last,
            vvov_by_first,
            vvov_exchanged,
            vvvv,
        })
    }

    /// Returns `(bd|kc)` in the order `dbkc`, for sums over `d`.
    pub(crate) fn vvov_by_first(&self) -> &BlockTensor {
        self.vvov_by_first.as_ref().unwrap_or(&self.vvov_by_last)
    }
}

/// All integrals with at least one occupied orbital in each pair or in the second one, with pairs
/// as rows and columns.
#[derive(Debug)]
struct ByPairs {
    vvov: BlockTensor,
    ovov: BlockTensor,
    ovoo: BlockTensor,
    vvoo: BlockTensor,
    oooo: BlockTensor,
}

impl ByPairs {
    /// Computes the integrals from the vectors `factors`, which are already transformed to the
    /// pairs of empty orbitals, `vv`.
    fn from_vectors(
        factors: &EriFactorBlocks<'_>,
        vv: &TransformedVectors,
        [o, v]: [&OrbitalSet; 2],
        budget: &MemoryBudget,
    ) -> Result<Self, MemoryError> {
        let ov = TransformedVectors::new(factors, [o, v], budget)?;
        let oo = TransformedVectors::new(factors, [o, o], budget)?;
        Ok(Self {
            vvov: vv.integrals(&ov, budget)?,
            ovov: ov.integrals(&ov, budget)?,
            ovoo: ov.integrals(&oo, budget)?,
            vvoo: vv.integrals(&oo, budget)?,
            oooo: oo.integrals(&oo, budget)?,
        })
    }

    /// Computes the integrals from `eri` over the orbitals `o` and `v`, sorted by irrep.
    fn from_blocks(eri: &EriBlocks<'_>, [o, v]: [&OrbitalSet; 2], budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let half = BlockHalfTransformed::new(eri, [o, v], budget)?;
        let vvov = half.transform([v, v], budget)?;
        let ovov = half.transform([o, v], budget)?;
        drop(half);
        let half = BlockHalfTransformed::new(eri, [o, o], budget)?;
        Ok(Self {
            vvov,
            ovov,
            ovoo: half.transform([o, v], budget)?,
            vvoo: half.transform([v, v], budget)?,
            oooo: half.transform([o, o], budget)?,
        })
    }

    /// Computes the integrals from `eri` over the orbitals `o` and `v`, whose `spaces` have a
    /// single irrep.
    fn from_plain(eri: EriSource<'_>, [o, v]: [&OrbitalSet; 2], spaces: &OrbitalSpaces<'_>) -> Result<Self, MemoryError> {
        let budget = spaces.budget;
        // Without symmetry all come from one half-transformed quantity, with the pair of an
        // occupied orbital and any other one.
        let (n_occupied, n_empty) = (o.len(), v.len());
        let [o, v] = [&o.coefficients, &v.coefficients];
        let all = Matrix::from_column_major(o.nrows(), n_occupied + n_empty, [o.as_slice(), v.as_slice()].concat());
        let half = HalfTransformed::new(eri, [o, &all], budget)?;
        let oo = 0..n_occupied * n_occupied;
        let ov = oo.end..n_occupied * (n_occupied + n_empty);
        let compute = |labels: &str, bra: &OrbitalIntegrals<'_>, ket: &Range<usize>| {
            let mut tensor = spaces.tensor(labels)?;
            bra.compute(ket.clone(), tensor.as_mut_slice());
            Ok::<_, MemoryError>(tensor)
        };
        let bra = half.with_bra([v, v], budget)?;
        let vvov = compute("bd|kc", &bra, &ov)?;
        let vvoo = compute("ac|ki", &bra, &oo)?;
        let bra = half.with_bra([o, v], budget)?;
        Ok(Self {
            vvov,
            ovov: compute("kc|ld", &bra, &ov)?,
            ovoo: compute("kc|ij", &bra, &oo)?,
            vvoo,
            oooo: compute("ki|lj", &half.with_bra([o, o], budget)?, &oo)?,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;

    use qc_basis::test_utils::molecule;
    use qc_integral::{
        EriBlocks,
        EriTensor,
    };
    use qc_orbital_integrals::CorrelatedOrbitals;
    use qc_shell::{
        AoBasis,
        Shell,
        ShellKind,
    };
    use qc_symmetry::{
        Irrep,
        Symmetry,
        SymmetryAdaptedBasis,
    };
    use qc_utils::assert_approx_eq;

    use super::*;

    /// Calls `test` for molecules with 2, 4 and 8 irreps, with the integrals in symmetry blocks,
    /// the same ones over the basis functions, vectors in symmetry blocks that reproduce them to
    /// rounding errors, and irregular orbitals sorted by irrep. They need
    /// not be orthogonal. Some irreps have no occupied or no empty orbitals.
    pub(crate) fn for_each_symmetry(mut test: impl FnMut(&str, [BlockSource<'_>; 3], &CorrelatedOrbitals)) {
        // The atoms, the angular momenta of the shells on each, and for each irrep, in ascending
        // order, the numbers of occupied and empty orbitals.
        type Case<'a> = (&'a str, &'a [(&'a str, [f64; 3])], usize, &'a [&'a [(usize, usize)]]);
        let cases: [Case<'_>; 3] = [
            (
                "plane",
                &[("O", [0.0, 0.0, 0.2]), ("H", [0.0, 1.4, -0.9]), ("N", [0.0, -1.7, -0.6])],
                1,
                &[&[(3, 5), (1, 2)], &[(2, 3), (0, 3)], &[(2, 4), (3, 0)]],
            ),
            (
                "linear",
                &[("C", [0.0, 0.0, -1.2]), ("O", [0.0, 0.0, 0.9])],
                2,
                &[&[(3, 4), (1, 2), (1, 2), (0, 2)], &[(1, 0), (0, 3), (2, 2), (1, 1)]],
            ),
            (
                "linear with inversion",
                &[("N", [0.0, 0.0, -1.0]), ("N", [0.0, 0.0, 1.0])],
                2,
                &[&[(2, 2), (1, 1), (1, 1), (0, 1), (1, 3), (0, 2), (0, 2), (1, 0)]],
            ),
        ];
        let budget = MemoryBudget::unlimited();
        for (name, atoms, max_l, all_counts) in cases {
            let molecule = molecule(atoms, 0, 1);
            let shells = atoms.iter().flat_map(|&(symbol, center)| {
                let exponent = 0.4 + 0.1 * f64::from(symbol.as_bytes()[0] - b'A');
                let shell = move |l| Shell::new(center, l, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap();
                (0..=max_l).map(shell)
            });
            let basis = AoBasis::new(shells.collect());
            let symmetry = Symmetry::detect(&molecule, &basis);
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            let blocks = EriBlocks::compute(&adapted, 0.0, &budget).unwrap();
            let tensor = EriTensor::compute(&basis, 0.0, &budget).unwrap();
            let factors = EriFactorBlocks::cholesky(&adapted, 1e-14, &budget).unwrap();
            for counts in all_counts {
                assert_eq!(blocks.irreps().len(), counts.len(), "{name}");
                let orbitals = |select: fn(&(usize, usize)) -> usize, seed: f64| {
                    let irreps = blocks.irreps().iter().zip(*counts);
                    let irreps: Vec<(Irrep, &[usize])> = irreps
                        .flat_map(|((irrep, functions), n)| std::iter::repeat_n((*irrep, functions.as_slice()), select(n)))
                        .collect();
                    let n = basis.n_functions();
                    let combinations = Matrix::from_fn(n, irreps.len(), |f, p| {
                        let value = (seed + 1.3 * f as f64 + 2.9 * p as f64).sin();
                        if irreps[p].1.contains(&f) { value } else { 0.0 }
                    });
                    let set = OrbitalSet {
                        coefficients: adapted.transform() * &combinations,
                        energies: (0..irreps.len()).map(|p| seed + 0.37 * p as f64).collect(),
                        irreps: irreps.iter().map(|&(irrep, _)| irrep).collect(),
                    };
                    set.sorted_by_irrep()
                };
                let orbitals = CorrelatedOrbitals {
                    occupied: orbitals(|n| n.0, -4.1),
                    empty: orbitals(|n| n.1, 0.6),
                };
                test(
                    &format!("{name}, {counts:?}"),
                    [(&blocks).into(), (&tensor).into(), (&factors).into()],
                    &orbitals,
                );
            }
        }
    }

    /// Calls `test` for linear molecules with integrals over functions with a definite angular
    /// momentum, the same ones over the basis functions, vectors over the former that reproduce
    /// them to rounding errors, and irregular real orbitals with axial symmetry, as in
    /// [`for_each_symmetry`]. Some irreps have no occupied or no empty orbitals.
    pub(crate) fn for_each_linear_molecule(mut test: impl FnMut(&str, [BlockSource<'_>; 3], &CorrelatedOrbitals)) {
        // The numbers of occupied and empty orbitals, or pairs of them, for each irrep of a real
        // function that goes as cos(mφ), in ascending order of `m`, then g before u.
        type Case<'a> = (&'a str, [(&'a str, [f64; 3]); 2], &'a [&'a [(usize, usize)]]);
        // Along (1, 2, 2) and off the origin.
        let [a, b] = [[0.4, -0.7, 0.2], [1.1, 0.7, 1.6]];
        let cases: [Case<'_>; 2] = [
            (
                "CO",
                [("C", a), ("O", b)],
                &[
                    &[(3, 3), (1, 2), (0, 2)],
                    &[(1, 0), (0, 3), (1, 1)],
                    &[(0, 2), (2, 1), (1, 0)],
                ],
            ),
            (
                "N2",
                [("N", a), ("N", b)],
                &[
                    &[(2, 2), (1, 2), (0, 1), (1, 2), (0, 1), (0, 1)],
                    &[(1, 1), (0, 2), (1, 0), (0, 2), (1, 1), (0, 1)],
                ],
            ),
        ];
        let budget = MemoryBudget::unlimited();
        for (name, atoms, all_counts) in cases {
            let molecule = molecule(&atoms, 0, 1);
            let shells = atoms.iter().flat_map(|&(symbol, center)| {
                let exponent = 0.4 + 0.1 * f64::from(symbol.as_bytes()[0] - b'A');
                (0..=2).map(move |l| Shell::new(center, l, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap())
            });
            let basis = AoBasis::new(shells.collect());
            let symmetry = Symmetry::detect(&molecule, &basis);
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            let axial = EriBlocks::compute_axial(&adapted, 0.0, &budget).unwrap();
            assert!(!axial.has_real_functions(), "{name}");
            let factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-14, &budget).unwrap();
            let tensor = EriTensor::compute(&basis, 0.0, &budget).unwrap();
            // The irreps of m ≥ 0 with the first functions of the blocks for cos(mφ) and sin(mφ).
            let mut functions: BTreeMap<Irrep, (usize, Vec<(Irrep, usize)>)> = BTreeMap::new();
            for block in adapted.blocks() {
                let irrep = block.label().axial_irrep();
                let (dim, starts) = functions.entry(irrep.min(irrep.inverse())).or_default();
                *dim = block.functions().len();
                starts.push((irrep, block.functions().start));
            }
            for counts in all_counts {
                assert_eq!(functions.len(), counts.len(), "{name}");
                let orbitals = |select: fn(&(usize, usize)) -> usize, seed: f64| {
                    let (mut columns, mut energies, mut irreps) = (Vec::new(), Vec::new(), Vec::new());
                    for (number, ((dim, starts), n)) in functions.values().zip(*counts).enumerate() {
                        for p in 0..select(n) {
                            // Both orbitals of a pair have the same coefficients and energies.
                            let seed = seed + 0.37 * p as f64 + 0.23 * number as f64;
                            for &(irrep, start) in starts {
                                let mut column = vec![0.0; basis.n_functions()];
                                for f in 0..*dim {
                                    column[start + f] = (3.1 * seed + 1.3 * f as f64).sin();
                                }
                                columns.extend(column);
                                energies.push(seed);
                                irreps.push(irrep);
                            }
                        }
                    }
                    let combinations = Matrix::from_column_major(basis.n_functions(), irreps.len(), columns);
                    OrbitalSet {
                        coefficients: adapted.transform() * &combinations,
                        energies,
                        irreps,
                    }
                };
                let orbitals = CorrelatedOrbitals {
                    occupied: orbitals(|n| n.0, -4.1),
                    empty: orbitals(|n| n.1, 0.6),
                };
                test(
                    &format!("{name}, {counts:?}"),
                    [(&axial).into(), (&tensor).into(), (&factors).into()],
                    &orbitals,
                );
            }
        }
    }

    /// Calls `f` for each index in the orbitals of the irreps `irreps`, with the position of the
    /// element in a sub-block with the given `strides`, and the indices counted through all irreps.
    fn for_each_index(spaces: &[&IndexSpace], irreps: &[usize], strides: &[usize], mut f: impl FnMut(usize, &[usize])) {
        let dims: Vec<usize> = spaces
            .iter()
            .zip(irreps)
            .map(|(space, &irrep)| space.blocks()[irrep].1)
            .collect();
        let starts = spaces
            .iter()
            .zip(irreps)
            .map(|(space, &irrep)| space.blocks()[..irrep].iter().map(|&(_, dim)| dim).sum::<usize>());
        let starts: Vec<usize> = starts.collect();
        for number in 0..dims.iter().product() {
            let (mut rest, mut position, mut indices) = (number, 0, starts.clone());
            for ((index, dim), stride) in indices.iter_mut().zip(&dims).zip(strides) {
                *index += rest % dim;
                position += rest % dim * stride;
                rest /= dim;
            }
            f(position, &indices);
        }
    }

    impl OrbitalSpaces<'_> {
        fn of_labels(&self, labels: &str) -> Vec<&IndexSpace> {
            let labels = labels.chars().filter(|&label| label != '|');
            let spaces = labels.map(|label| match Space::of(label) {
                Space::Occupied => &self.occupied,
                Space::Empty => &self.empty,
            });
            spaces.collect()
        }

        /// Returns the tensor whose elements are given by `value` for the indices counted through
        /// all irreps.
        pub(crate) fn tensor_from_fn(&self, labels: &str, value: impl Fn(&[usize]) -> f64) -> BlockTensor {
            let mut tensor = self.tensor(labels).unwrap();
            let spaces = self.of_labels(labels);
            tensor.for_each_sub_block_mut(|block| {
                for_each_index(&spaces, &block.irreps, &block.strides, |position, indices| {
                    block.values[position] = value(indices);
                });
            });
            tensor
        }

        /// Returns all elements of `tensor` with the zeros, the first index running fastest.
        pub(crate) fn all_elements(&self, tensor: &BlockTensor, labels: &str) -> Vec<f64> {
            let spaces = self.of_labels(labels);
            let mut elements = vec![0.0; spaces.iter().map(|space| space.dim()).product()];
            for block in tensor.sub_blocks() {
                for_each_index(&spaces, &block.irreps, &block.strides, |position, indices| {
                    let pairs = indices.iter().zip(&spaces).rev();
                    let number = pairs.fold(0, |number, (index, space)| number * space.dim() + index);
                    elements[number] = block.values[position];
                });
            }
            elements
        }
    }

    /// Irregular amplitudes `t_ij^ab = t_ji^ba` in the order `ij|ab`, zero if they are not totally
    /// symmetric for the irreps of `orbitals`, and the same for the conjugates of all orbitals.
    /// They are for the orbitals in the same order, sorted by irrep, but `spaces` can be without
    /// irreps.
    pub(crate) fn irregular_doubles(spaces: &OrbitalSpaces<'_>, orbitals: &CorrelatedOrbitals) -> BlockTensor {
        let value =
            |i: usize, j: usize, a: usize, b: usize| (1.8 + (i + 3 * a) as f64 * 1.7 + (j + 3 * b) as f64 * 0.6).sin();
        let (occupied, empty) = (&orbitals.occupied.irreps, &orbitals.empty.irreps);
        let conjugate = |irreps: &[Irrep], p: usize| {
            let start = |irrep| irreps.iter().position(|&other| other == irrep).unwrap();
            start(irreps[p].inverse()) + p - start(irreps[p])
        };
        spaces.tensor_from_fn("ij|ab", |indices| {
            let [i, j, a, b] = indices[..] else { unreachable!() };
            // The columns are the conjugates of a and b.
            if occupied[i] * occupied[j] == empty[a] * empty[b] {
                let [k, l] = [i, j].map(|i| conjugate(occupied, i));
                let [c, d] = [a, b].map(|a| conjugate(empty, a));
                0.25 * (value(i, j, a, b) + value(j, i, b, a) + value(k, l, c, d) + value(l, k, d, c))
            } else {
                0.0
            }
        })
    }

    #[test]
    fn test_integrals_vs_one_block() {
        let budget = MemoryBudget::unlimited();
        for_each_symmetry(|name, sources, CorrelatedOrbitals { occupied, empty }| {
            let [blocks, expected, factors] = sources.map(|eri| {
                let [o, v] = [occupied, empty].map(|set| eri.arranged(set));
                let spaces = OrbitalSpaces::new(&o, &v, &budget);
                let integrals = BlockIntegrals::new(eri, &o, &v, &spaces).unwrap();
                [
                    (&integrals.ovoo, "kcij"),
                    (&integrals.oooo, "kilj"),
                    (&integrals.vvoo, "acki"),
                    (&integrals.ovov, "kcld"),
                    (&integrals.ovov_exchanged, "kcld"),
                    (&integrals.vvov_by_last, "bdkc"),
                    (integrals.vvov_by_first(), "dbkc"),
                    (&integrals.vvov_exchanged, "cdkb"),
                ]
                .map(|(tensor, labels)| spaces.all_elements(tensor, labels))
            });
            for (form, computed, tolerance) in [("exact", blocks, 1e-12), ("vectors", factors, 1e-11)] {
                for (number, (computed, expected)) in computed.iter().zip(&expected).enumerate() {
                    assert!(expected.iter().any(|x| x.abs() > 1e-3), "{name}, {number}");
                    assert_approx_eq!(abs iter => computed, expected, tolerance, "{name}, {form}, {number}");
                }
            }
        });
    }

    #[test]
    fn test_divide_by_energies() {
        let budget = MemoryBudget::unlimited();
        for_each_symmetry(|name, [eri, ..], CorrelatedOrbitals { occupied, empty }| {
            let (occupied, empty) = (eri.arranged(occupied), eri.arranged(empty));
            let spaces = OrbitalSpaces::new(&occupied, &empty, &budget);
            // In the order of the irreps, as the indices are counted.
            let (o, v) = (&occupied.energies, &empty.energies);
            let largest = o[0] + o[0] - v[0] - v[1];
            for limit in [f64::INFINITY, largest] {
                let mut divided = spaces.tensor_from_fn("ij|ab", |_| 1.0);
                divide_by_energies(&mut divided, &[&occupied, &occupied, &empty, &empty], limit);
                let expected = spaces.tensor_from_fn("ij|ab", |indices| {
                    let [i, j, a, b] = indices[..] else { unreachable!() };
                    1.0 / (o[i] + o[j] - v[a] - v[b]).min(limit)
                });
                assert_approx_eq!(iter => divided.as_slice(), expected.as_slice(), 1e-14, "{name}, {limit}");
            }
        });
    }
}
