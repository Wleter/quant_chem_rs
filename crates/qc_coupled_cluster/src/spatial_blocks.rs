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
//!
//! # Orbitals without their conjugates
//!
//! The orbitals `m` and `−m` of an open shell can have different radial parts, or only one of them
//! is in a set. Then `(pq|rs) = (qp|rs)` doesn't hold, and the equations have to say which orbitals
//! are complex conjugates. In the names of the indices these have a star, as in `"k*c|l*d"`. An
//! amplitude `t_ij^ab` is like the integral `(ia|jb)`, so its indices are `i*`, `j*`, `a` and `b`.
//! All numbers are the same if every orbital is replaced by its conjugate, so the star can be on
//! all the other indices of a tensor instead. A sum joins an index with and one without a star,
//! after such a replacement in one factor where that is needed.
//!
//! Names with stars are checked in the same way if the sets have the conjugates of all orbitals,
//! but the tensors are then those described above. The check finds terms in which the stars don't
//! fit together, not those with the wrong one of two integrals such as `(k*c|l*d)` and `(c*k|l*d)`
//! if the stars fit for both.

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
use qc_parallel::Threads;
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

use crate::block_ladder::{
    BlockLadder,
    conjugate_pair_vectors,
};
use crate::spin_tensor::{
    SidedLabel,
    Space,
    conjugated_factors,
    conjugated_source,
};
use crate::triples::TriplesSource;

/// What the memory of the tensors is used for, in errors.
pub(crate) const PURPOSE: &str = "coupled-cluster tensors";

/// The occupied and the empty orbitals as spaces of tensor indices, and the memory and the threads
/// for tensors over them.
#[derive(Debug)]
pub(crate) struct OrbitalSpaces<'a> {
    pub(crate) occupied: IndexSpace,
    pub(crate) empty: IndexSpace,
    /// Whether the sets have the conjugates of all their orbitals, with the same coefficients.
    pub(crate) self_conjugate: bool,
    pub(crate) budget: &'a MemoryBudget,
    pub(crate) threads: &'a Threads,
}

impl<'a> OrbitalSpaces<'a> {
    pub(crate) fn new(occupied: &OrbitalSet, empty: &OrbitalSet, budget: &'a MemoryBudget, threads: &'a Threads) -> Self {
        let self_conjugate = occupied.is_self_conjugate() && empty.is_self_conjugate();
        let [occupied, empty] = [occupied, empty].map(|set| IndexSpace::from_irreps(&set.irreps));
        Self {
            occupied,
            empty,
            self_conjugate,
            budget,
            threads,
        }
    }

    /// Returns a tensor of zeros over the orbitals for which `labels` stand (see [`Space::of`]). A
    /// bar separates the indices of the rows from those of the columns, as in `"ij|ab"`.
    ///
    /// The columns are over the conjugates of the orbitals. Only if the labels have
    /// [stars](self#orbitals-without-their-conjugates) and the sets don't have all conjugates, the
    /// indices without a star are over the conjugates, wherever they are.
    pub(crate) fn tensor(&self, labels: &str) -> Result<BlockTensor, MemoryError> {
        let (rows, columns) = labels.split_once('|').expect("the labels have a bar");
        let by_stars = !self.self_conjugate && labels.contains('*');
        let spaces = |labels: &str, is_column: bool| -> Vec<IndexSpace> {
            let spaces = with_stars(labels).into_iter().map(|(label, has_star)| {
                let space = match Space::of(label) {
                    Space::Occupied => &self.occupied,
                    Space::Empty => &self.empty,
                };
                let is_conjugate = if by_stars { !has_star } else { is_column };
                if is_conjugate { space.inverse() } else { space.clone() }
            });
            spaces.collect()
        };
        BlockTensor::zeros(&spaces(rows, false), &spaces(columns, true), self.budget, PURPOSE)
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
    ///
    /// # Panics
    ///
    /// Panics if the names have [stars](self#orbitals-without-their-conjugates) that don't fit
    /// together.
    pub(crate) fn add(
        &self,
        (target, labels): (&mut BlockTensor, &str),
        factor: f64,
        (a, a_labels): (&BlockTensor, &str),
        (b, b_labels): (&BlockTensor, &str),
    ) -> Result<(), MemoryError> {
        let conjugated = if [labels, a_labels, b_labels].iter().any(|labels| labels.contains('*')) {
            conjugated_factors(&with_stars(labels), [a_labels, b_labels].map(with_stars))
        } else {
            [false; 2]
        };
        let [a_conjugated, b_conjugated] = conjugated.map(|conjugated| conjugated && !self.self_conjugate);
        add_block_contraction(
            target.labelled_mut(&without_stars(labels)),
            factor,
            a.labelled(&without_stars(a_labels)).conjugated_if(a_conjugated),
            b.labelled(&without_stars(b_labels)).conjugated_if(b_conjugated),
            self.budget,
            self.threads,
        )
    }

    /// Adds `factor · source` to `target`, each given with the names of its indices, which have
    /// [stars](self#orbitals-without-their-conjugates).
    ///
    /// # Panics
    ///
    /// Panics if the stars don't fit together.
    pub(crate) fn add_permuted(
        &self,
        (target, labels): (&mut BlockTensor, &str),
        factor: f64,
        (source, source_labels): (&BlockTensor, &str),
    ) {
        let conjugated = conjugated_source(&with_stars(labels), &with_stars(source_labels));
        let source = source.labelled(&without_stars(source_labels));
        add_block_permuted(
            target.labelled_mut(&without_stars(labels)),
            factor,
            source.conjugated_if(conjugated && !self.self_conjugate),
            self.threads,
        );
    }
}

/// Returns the names of indices, each with whether it is followed by a star.
fn with_stars(labels: &str) -> Vec<SidedLabel> {
    let next = labels.chars().skip(1).chain(std::iter::once(' '));
    let labels = labels.chars().zip(next).filter(|&(label, _)| label != '*');
    labels.map(|(label, next)| (label, next == '*')).collect()
}

fn without_stars(labels: &str) -> String {
    labels.replace('*', "")
}

/// Adds `factor · Σ_k source` to `target`. Each tensor is given with the names of its indices,
/// two for `target`, and two more for `source` that are both the summed index, as in `"kbkc"`.
///
/// # Panics
///
/// Panics if the names have [stars](self#orbitals-without-their-conjugates) and the indices of the
/// target don't have the same ones in both tensors, or if not exactly one of the summed indices has
/// one.
pub(crate) fn add_trace(
    (target, labels): (&mut BlockTensor, &str),
    factor: f64,
    (source, source_labels): (&BlockTensor, &str),
) {
    if source_labels.contains('*') {
        let (labels, source_labels) = (with_stars(labels), with_stars(source_labels));
        let summed: Vec<bool> = source_labels
            .iter()
            .filter(|index| !labels.contains(index))
            .map(|&(_, has_star)| has_star)
            .collect();
        assert!(
            summed.len() == 2 && summed[0] != summed[1],
            "the trace is not one of complex orbitals"
        );
    }
    let (labels, source_labels) = (without_stars(labels), without_stars(source_labels));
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
///
/// [Stars](self#orbitals-without-their-conjugates) are on the first orbital of each pair `pq` and
/// `rs`.
#[derive(Debug)]
pub(crate) struct BlockIntegrals {
    /// `(kc|ij)` in the order `k*c|i*j`.
    pub(crate) ovoo: BlockTensor,
    /// `(ki|lj)` in the order `k*i|l*j`.
    pub(crate) oooo: BlockTensor,
    /// `(ac|ki)` in the order `a*c|k*i`.
    pub(crate) vvoo: BlockTensor,
    /// `(kc|ld)` in the order `k*c|l*d`.
    pub(crate) ovov: BlockTensor,
    /// `(ai|kc)` in the order `ia*|k*c`. `None` if it is `(ia|kc)`, because the sets of orbitals
    /// have all conjugates.
    voov: Option<BlockTensor>,
    /// `(kd|lc)` in the order `k*c|l*d`.
    pub(crate) ovov_exchanged: BlockTensor,
    /// `(bd|kc)` in the order `b*dk*|c`, for sums over `c`.
    pub(crate) vvov_by_last: BlockTensor,
    /// `(bd|kc)` in the order `d|b*k*c`, for sums over `d`. `None` if the elements of
    /// `vvov_by_last` have the same order.
    vvov_by_first: Option<BlockTensor>,
    /// `(bd|kc)` in the order `cd|k*b*`, for sums over `cd`.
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
        let (budget, threads) = (spaces.budget, spaces.threads);
        let [o_conjugates, v_conjugates] = [o, v].map(|set| (!spaces.self_conjugate).then(|| set.conjugated()));
        let sets = PairedSets {
            o,
            v,
            o_conjugates: o_conjugates.as_ref().unwrap_or(o),
            v_conjugates: v_conjugates.as_ref().unwrap_or(v),
            self_conjugate: spaces.self_conjugate,
        };
        // The largest first, because the transformation needs scratch space beside them.
        let (vvvv, by_pairs) = match eri {
            BlockSource::FactorBlocks(factors) => {
                // Both need the vectors for the pairs of empty orbitals.
                let vv = conjugate_pair_vectors(factors, v, budget, threads)?;
                let vvvv = BlockLadder::from_vectors(&vv, &spaces.empty, budget, threads)?;
                (vvvv, ByPairs::from_vectors(factors, &vv, &sets, budget, threads)?)
            }
            BlockSource::Blocks(blocks) => {
                let vvvv = BlockLadder::new(eri, v, budget, threads)?;
                (vvvv, ByPairs::from_blocks(blocks, &sets, budget, threads)?)
            }
            BlockSource::Plain(plain) => {
                let vvvv = BlockLadder::new(eri, v, budget, threads)?;
                (vvvv, ByPairs::from_plain(plain, [o, v], spaces)?)
            }
        };
        let ByPairs {
            vvov,
            ovov,
            voov,
            ovoo,
            vvoo,
            oooo,
        } = by_pairs;
        // The spaces of the conjugates are sorted by irrep in the results of the transformation,
        // and in the order of the orbitals themselves in the other tensors.
        let in_order = |tensor: BlockTensor, labels: &str| {
            if spaces.self_conjugate {
                return Ok(tensor);
            }
            let mut result = spaces.tensor(labels)?;
            let labels = labels.replace('|', "");
            spaces.add_permuted((&mut result, &labels), 1.0, (&tensor, &labels));
            Ok::<_, MemoryError>(result)
        };
        let ovov = in_order(ovov, "k*c|l*d")?;
        let voov = voov.map(|voov| in_order(voov, "ia*|k*c")).transpose()?;
        let ovoo = in_order(ovoo, "k*c|i*j")?;
        let vvoo = in_order(vvoo, "a*c|k*i")?;
        let oooo = in_order(oooo, "k*i|l*j")?;
        // With a single irrep of the empty orbitals the elements have the same order for every
        // division into rows and columns, and (bd|kc) = (db|kc) if all orbitals have conjugates.
        let (vvov_by_last, vvov_by_first) = if spaces.empty.blocks().len() > 1 || !spaces.self_conjugate {
            let mut by_last = spaces.tensor("b*dk*|c")?;
            spaces.add_permuted((&mut by_last, "b*dk*c"), 1.0, (&vvov, "b*dk*c"));
            drop(vvov);
            let mut by_first = spaces.tensor("d|b*k*c")?;
            spaces.add_permuted((&mut by_first, "db*k*c"), 1.0, (&by_last, "b*dk*c"));
            (by_last, Some(by_first))
        } else {
            (vvov, None)
        };
        let mut vvov_exchanged = spaces.tensor("cd|k*b*")?;
        spaces.add_permuted((&mut vvov_exchanged, "cdk*b*"), 1.0, (&vvov_by_last, "b*dk*c"));
        let mut ovov_exchanged = spaces.tensor("k*c|l*d")?;
        spaces.add_permuted((&mut ovov_exchanged, "k*cl*d"), 1.0, (&ovov, "k*dl*c"));
        Ok(Self {
            ovoo,
            oooo,
            vvoo,
            ovov,
            voov,
            ovov_exchanged,
            vvov_by_last,
            vvov_by_first,
            vvov_exchanged,
            vvvv,
        })
    }

    /// Returns the integrals for the excitations of three electrons with the amplitudes `singles`
    /// and `doubles`, and frees the others.
    ///
    /// # Panics
    ///
    /// Panics if the sets of orbitals don't have all conjugates.
    pub(crate) fn into_triples_source(self, singles: BlockTensor, doubles: BlockTensor) -> TriplesSource {
        assert!(self.voov.is_none(), "the sets must have the conjugates of all orbitals");
        TriplesSource {
            singles,
            doubles,
            vvov: self.vvov_by_last,
            ovoo: self.ovoo,
            ovov: self.ovov,
        }
    }

    /// Returns `(ai|kc)` in the order `ia*|k*c`.
    pub(crate) fn voov(&self) -> &BlockTensor {
        self.voov.as_ref().unwrap_or(&self.ovov)
    }

    /// Returns `(bd|kc)` in the order `db*k*c`, for sums over `d`.
    pub(crate) fn vvov_by_first(&self) -> &BlockTensor {
        self.vvov_by_first.as_ref().unwrap_or(&self.vvov_by_last)
    }
}

/// The occupied orbitals `o` and the empty ones `v`, and the sets of their conjugates, which are
/// the same sets if these are `self_conjugate`.
#[derive(Debug)]
struct PairedSets<'a> {
    o: &'a OrbitalSet,
    v: &'a OrbitalSet,
    o_conjugates: &'a OrbitalSet,
    v_conjugates: &'a OrbitalSet,
    self_conjugate: bool,
}

/// All integrals with at least one occupied orbital in each pair or in the second one, with pairs
/// as rows and columns, in the orders of [`BlockIntegrals`].
///
/// The transformations give integrals over the conjugates of the orbitals of the second pair. In
/// the rows, an orbital with a star is from the set itself, and in the columns from that of the
/// conjugates.
#[derive(Debug)]
struct ByPairs {
    /// `(bd|kc)` in the order `b*d|k*c`.
    vvov: BlockTensor,
    ovov: BlockTensor,
    /// `None` if it is the same as `ovov`.
    voov: Option<BlockTensor>,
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
        sets: &PairedSets<'_>,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let &PairedSets {
            o,
            v,
            o_conjugates,
            v_conjugates,
            self_conjugate,
        } = sets;
        // The vectors for the columns, and those for the rows if they are different.
        let ov = TransformedVectors::new(factors, [o_conjugates, v], budget, threads)?;
        let oo = TransformedVectors::new(factors, [o_conjugates, o], budget, threads)?;
        let rows = |sets| {
            let vectors = (!self_conjugate).then(|| TransformedVectors::new(factors, sets, budget, threads));
            vectors.transpose()
        };
        let (ov_rows, oo_rows) = (rows([o, v_conjugates])?, rows([o, o_conjugates])?);
        let (ov_rows, oo_rows) = (ov_rows.as_ref().unwrap_or(&ov), oo_rows.as_ref().unwrap_or(&oo));
        Ok(Self {
            vvov: vv.integrals(&ov, budget, threads)?,
            ovov: ov_rows.integrals(&ov, budget, threads)?,
            voov: (!self_conjugate).then(|| ov.integrals(&ov, budget, threads)).transpose()?,
            ovoo: ov_rows.integrals(&oo, budget, threads)?,
            vvoo: vv.integrals(&oo, budget, threads)?,
            oooo: oo_rows.integrals(&oo, budget, threads)?,
        })
    }

    /// Computes the integrals from `eri` over the orbitals of `sets`, sorted by irrep.
    fn from_blocks(
        eri: &EriBlocks<'_>,
        sets: &PairedSets<'_>,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let &PairedSets {
            o,
            v,
            o_conjugates,
            v_conjugates,
            self_conjugate,
        } = sets;
        let half = BlockHalfTransformed::new(eri, [o_conjugates, v], budget, threads)?;
        let vvov = half.transform([v, v_conjugates], budget, threads)?;
        let ovov = half.transform([o, v_conjugates], budget, threads)?;
        let voov = (!self_conjugate).then(|| half.transform([o_conjugates, v], budget, threads));
        let voov = voov.transpose()?;
        drop(half);
        let half = BlockHalfTransformed::new(eri, [o_conjugates, o], budget, threads)?;
        Ok(Self {
            vvov,
            ovov,
            voov,
            ovoo: half.transform([o, v_conjugates], budget, threads)?,
            vvoo: half.transform([v, v_conjugates], budget, threads)?,
            oooo: half.transform([o, o_conjugates], budget, threads)?,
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
            voov: None,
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
    use qc_orbital_integrals::{
        CorrelatedOrbitals,
        OrbitalForm,
    };
    use qc_parallel::Threads;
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
            let blocks = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
            let tensor = EriTensor::compute(&basis, 0.0, &budget).unwrap();
            let factors = EriFactorBlocks::cholesky(&adapted, 1e-14, &budget, &Threads::serial()).unwrap();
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
                        form: OrbitalForm::Real,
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
            let axial = EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
            assert!(!axial.has_real_functions(), "{name}");
            let factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-14, &budget, &Threads::serial()).unwrap();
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
                        form: OrbitalForm::Real,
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

    /// Returns the orbitals of both sets in one, the occupied ones first.
    pub(crate) fn all_orbitals(CorrelatedOrbitals { occupied, empty }: &CorrelatedOrbitals) -> OrbitalSet {
        let columns = [occupied.coefficients.as_slice(), empty.coefficients.as_slice()].concat();
        OrbitalSet {
            coefficients: Matrix::from_column_major(occupied.coefficients.nrows(), occupied.len() + empty.len(), columns),
            energies: [occupied.energies.as_slice(), &empty.energies].concat(),
            irreps: [occupied.irreps.as_slice(), &empty.irreps].concat(),
            form: occupied.form,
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
            let labels = labels.chars().filter(|label| !"|*".contains(*label));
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
        let threads = Threads::serial();
        for_each_symmetry(|name, sources, CorrelatedOrbitals { occupied, empty }| {
            let [blocks, expected, factors] = sources.map(|eri| {
                let [o, v] = [occupied, empty].map(|set| eri.arranged(set));
                let spaces = OrbitalSpaces::new(&o, &v, &budget, &threads);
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
    #[should_panic(expected = "the product is not one of complex orbitals")]
    fn test_product_that_needs_equal_radial_parts_panics() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let set = |n: usize| OrbitalSet {
            coefficients: Matrix::zeros(1, n),
            energies: vec![0.0; n],
            irreps: vec![Irrep::IDENTITY; n],
            form: OrbitalForm::Real,
        };
        let spaces = OrbitalSpaces::new(&set(2), &set(3), &budget, &threads);
        let amplitudes = spaces.tensor("i*|a").unwrap();
        let integrals = spaces.tensor("b*dk*|c").unwrap();
        let mut target = spaces.tensor("i*a|j*b").unwrap();
        // t_i^c (ac|jb), where the target needs t_i^c (ca|jb)
        let _ = spaces.add((&mut target, "i*aj*b"), 1.0, (&amplitudes, "i*c"), (&integrals, "a*cj*b"));
    }

    #[test]
    #[should_panic(expected = "the trace is not one of complex orbitals")]
    fn test_trace_over_two_conjugates_panics() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        let set = OrbitalSet {
            coefficients: Matrix::zeros(1, 2),
            energies: vec![0.0; 2],
            irreps: vec![Irrep::IDENTITY; 2],
            form: OrbitalForm::Real,
        };
        let spaces = OrbitalSpaces::new(&set, &set, &budget, &threads);
        let mut target = spaces.tensor("a*|c").unwrap();
        let source = spaces.tensor("a*c|k*i").unwrap();
        add_trace((&mut target, "a*c"), 1.0, (&source, "a*ck*k*"));
    }

    #[test]
    fn test_divide_by_energies() {
        let budget = MemoryBudget::unlimited();
        let threads = Threads::serial();
        for_each_symmetry(|name, [eri, ..], CorrelatedOrbitals { occupied, empty }| {
            let (occupied, empty) = (eri.arranged(occupied), eri.arranged(empty));
            let spaces = OrbitalSpaces::new(&occupied, &empty, &budget, &threads);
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
