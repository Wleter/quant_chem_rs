//! Tensors without the elements that vanish by symmetry.

use qc_matrix::{
    MatrixMut,
    MatrixRef,
};
use qc_symmetry::Irrep;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::IndexSpace;
use crate::labelled::{
    Axis,
    named_axes,
};
use crate::layout::Layout;

/// A real tensor with any number of indices that stores only the elements allowed by symmetry.
///
/// Every value of an index has an [`Irrep`], given by an [`IndexSpace`]. An element vanishes unless
/// the product of the irreps of all its indices is [`Irrep::IDENTITY`], as for electron-repulsion
/// integrals and for the amplitudes of totally symmetric states.
///
/// # Order of the elements
///
/// The indices are divided into those of the rows and those of the columns. The tensor is then a
/// matrix that is zero unless the irreps of row and column are inverse to each other, so there is
/// one smaller matrix for each irrep of the rows. [`matrices`](Self::matrices) returns them in the
/// order in which they are stored, each column by column.
///
/// The rows `(p, q)` of the matrix of an irrep are ordered by the irrep of `q`, then by that of
/// `p`, both in the order of their spaces, then by `q` and at last by `p`, which runs fastest. The
/// columns, and other numbers of indices, are ordered in the same way, always with the first index
/// running fastest. Without rows or columns the only matrix has one row or column.
///
/// A [contraction](crate::add_block_contraction) needs no copies if its sum runs over all row or
/// over all column indices of both factors, so the division should follow the most expensive sums.
/// If no index has more than one irrep, the elements are in the order of a
/// [`Tensor4`](crate::Tensor4) for every division.
///
/// For complex functions the spaces of the columns should be [inverse](IndexSpace::inverse), e.g.
/// `[occupied, occupied]` and `[empty.inverse(), empty.inverse()]`. Column `n` then belongs to the
/// conjugates of the functions of row `n` of a tensor with the rows `[empty, empty]`, which is what
/// a sum over pairs of functions needs to work without copies.
///
/// # Memory
///
/// The elements are reserved from a [`MemoryBudget`] and held for the lifetime of the tensor. The
/// type is deliberately not `Clone`: a copy has to be reserved too, see
/// [`try_clone`](Self::try_clone).
///
/// # Examples
///
/// ```
/// use qc_symmetry::SymmetryLabel;
/// use qc_tensor::{
///     BlockTensor,
///     IndexSpace,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// let [even, odd] = ["a′", "a″"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
/// let occupied = IndexSpace::from_irreps(&[even, even]);
/// let empty = IndexSpace::from_irreps(&[even, even, even, odd]);
///
/// // t_ijab with the pairs ij as rows and ab as columns. Both a and b are even, or both are odd.
/// let budget = MemoryBudget::unlimited();
/// let (rows, columns) = ([occupied.clone(), occupied], [empty.clone(), empty]);
/// let mut tensor = BlockTensor::zeros(&rows, &columns, &budget, "amplitudes")?;
/// assert_eq!(tensor.as_slice().len(), 4 * (3 * 3 + 1));
///
/// // i = 1, j = 0 and the odd orbital for a and b, whose pair comes after the nine even ones.
/// let (irrep, mut matrix) = tensor.matrices_mut().next().unwrap();
/// assert_eq!(irrep, even);
/// matrix[(1, 9)] = 0.5;
/// assert_eq!(tensor.as_slice()[1 + 4 * 9], 0.5);
/// # Ok::<(), qc_utils::memory::MemoryError>(())
/// ```
#[derive(Debug)]
pub struct BlockTensor {
    layout: Layout,
    values: Vec<f64>,
    /// The share of the budget held by `values`.
    _reservation: MemoryReservation,
}

impl BlockTensor {
    /// Returns a tensor of zeros with the given indices of the rows and of the columns, whose
    /// memory is reserved from `budget`.
    ///
    /// `purpose` is a short description of the tensor for errors. Without any index the tensor is a
    /// single number.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the tensor doesn't fit in the budget or the allocation fails.
    pub fn zeros(
        rows: &[IndexSpace],
        columns: &[IndexSpace],
        budget: &MemoryBudget,
        purpose: &str,
    ) -> Result<Self, MemoryError> {
        let layout = Layout::new(rows.to_vec(), columns.to_vec());
        let (values, reservation) = budget.filled_vec(layout.len(), 0.0, purpose)?;
        Ok(Self {
            layout,
            values,
            _reservation: reservation,
        })
    }

    /// Returns a copy, whose memory is reserved from `budget`. `purpose` describes it for errors.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the copy doesn't fit in the budget or the allocation fails.
    pub fn try_clone(&self, budget: &MemoryBudget, purpose: &str) -> Result<Self, MemoryError> {
        let (mut values, reservation) = budget.filled_vec(self.values.len(), 0.0, purpose)?;
        values.copy_from_slice(&self.values);
        Ok(Self {
            layout: self.layout.clone(),
            values,
            _reservation: reservation,
        })
    }

    /// Returns the stored elements, one matrix after the other.
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Returns the stored elements for modification, one matrix after the other.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Returns the matrices with the irreps of their rows. Those without elements are left out.
    pub fn matrices(&self) -> impl Iterator<Item = (Irrep, MatrixRef<'_>)> {
        self.layout.matrices().iter().map(|matrix| {
            let values = &self.values[matrix.range()];
            let view = MatrixRef::from_column_major_slice(values, matrix.n_rows, matrix.n_columns);
            (matrix.irrep, view)
        })
    }

    /// Returns the matrices for modification, otherwise like [`matrices`](Self::matrices).
    pub fn matrices_mut(&mut self) -> impl Iterator<Item = (Irrep, MatrixMut<'_>)> {
        let mut rest = self.values.as_mut_slice();
        self.layout.matrices().iter().map(move |matrix| {
            let (values, others) = std::mem::take(&mut rest).split_at_mut(matrix.range().len());
            rest = others;
            let view = MatrixMut::from_column_major_slice(values, matrix.n_rows, matrix.n_columns);
            (matrix.irrep, view)
        })
    }

    /// Returns the values of each index, for the indices of the rows first.
    pub fn spaces(&self) -> impl Iterator<Item = &IndexSpace> {
        self.layout.spaces()
    }

    /// Returns the number of elements of a tensor with the given indices, without making it.
    pub fn size(rows: &[IndexSpace], columns: &[IndexSpace]) -> usize {
        Layout::new(rows.to_vec(), columns.to_vec()).len()
    }

    /// Returns the stored elements in parts in which every index has a single irrep.
    pub fn sub_blocks(&self) -> impl Iterator<Item = SubBlock<'_>> {
        self.layout.sub_blocks().map(|irreps| self.sub_block(&irreps))
    }

    /// Returns the elements for one irrep of each index, given by its position in
    /// [`IndexSpace::blocks`], for the indices of the rows first.
    ///
    /// # Panics
    ///
    /// Panics if the elements vanish by symmetry, or if there is not one existing position for each
    /// index.
    pub fn sub_block(&self, irreps: &[usize]) -> SubBlock<'_> {
        let n_irreps: Vec<usize> = self.layout.spaces().map(|space| space.blocks().len()).collect();
        assert!(
            irreps.len() == n_irreps.len() && irreps.iter().zip(&n_irreps).all(|(irrep, n)| irrep < n),
            "the irreps {irreps:?} don't fit indices with {n_irreps:?} irreps"
        );
        let mut strides = Vec::with_capacity(irreps.len());
        let start = self.layout.locate(irreps, &mut strides);
        SubBlock {
            irreps: irreps.to_vec(),
            dims: self.layout.dims(irreps),
            values: &self.values[start..],
            strides,
        }
    }

    /// Calls `f` with each of the parts of [`sub_blocks`](Self::sub_blocks), for modification.
    ///
    /// They are given one by one, because the elements of different parts can lie between each
    /// other.
    pub fn for_each_sub_block_mut(&mut self, mut f: impl FnMut(SubBlockMut<'_>)) {
        for irreps in self.layout.sub_blocks() {
            let mut strides = Vec::with_capacity(irreps.len());
            let start = self.layout.locate(&irreps, &mut strides);
            f(SubBlockMut {
                dims: self.layout.dims(&irreps),
                irreps,
                values: &mut self.values[start..],
                strides,
            });
        }
    }

    /// Returns a view of the tensor with its indices named by the letters of `labels`, those of the
    /// rows first.
    ///
    /// # Panics
    ///
    /// Panics if `labels` doesn't have a different letter for each index.
    pub fn labelled(&self, labels: &str) -> LabelledBlocks<'_> {
        LabelledBlocks {
            values: &self.values,
            axes: axes(&self.layout, labels),
            layout: &self.layout,
            conjugated: false,
        }
    }

    /// Returns a view for modification, otherwise like [`labelled`](Self::labelled).
    ///
    /// # Panics
    ///
    /// Panics if `labels` doesn't have a different letter for each index.
    pub fn labelled_mut(&mut self, labels: &str) -> LabelledBlocksMut<'_> {
        LabelledBlocksMut {
            values: &mut self.values,
            axes: axes(&self.layout, labels),
            layout: &self.layout,
        }
    }
}

/// The elements of a [`BlockTensor`] for one irrep of each index, made by
/// [`BlockTensor::sub_blocks`] or [`BlockTensor::sub_block`].
#[derive(Clone, Debug)]
pub struct SubBlock<'a> {
    /// The irrep of each index as the position in [`IndexSpace::blocks`], for the indices of the
    /// rows first.
    pub irreps: Vec<usize>,
    /// The number of values of each index with its irrep.
    pub dims: Vec<usize>,
    /// The elements, from the first one of the sub-block on. The index with the number `n` within
    /// its irrep is at `n` times its stride, added up for all indices. Elements of other sub-blocks
    /// lie between and behind them.
    pub values: &'a [f64],
    /// The distance between neighbours for each index. It is 1 for the first index if there are
    /// rows.
    pub strides: Vec<usize>,
}

/// The elements of a [`BlockTensor`] for one irrep of each index, for modification. It is made by
/// [`BlockTensor::for_each_sub_block_mut`].
#[derive(Debug)]
pub struct SubBlockMut<'a> {
    /// The irrep of each index, as in [`SubBlock::irreps`].
    pub irreps: Vec<usize>,
    /// The number of values of each index, as in [`SubBlock::dims`].
    pub dims: Vec<usize>,
    /// The elements, in the order of [`SubBlock::values`]. Those of other sub-blocks between and
    /// behind them must not be changed.
    pub values: &'a mut [f64],
    /// The distance between neighbours for each index, as in [`SubBlock::strides`].
    pub strides: Vec<usize>,
}

fn axes(layout: &Layout, labels: &str) -> Vec<Axis> {
    let dims: Vec<usize> = layout.spaces().map(IndexSpace::dim).collect();
    named_axes(&dims, labels)
}

/// A borrowed, read-only [`BlockTensor`] whose indices are named by letters, made by
/// [`BlockTensor::labelled`].
#[derive(Clone, Debug)]
pub struct LabelledBlocks<'a> {
    pub(crate) values: &'a [f64],
    pub(crate) layout: &'a Layout,
    pub(crate) axes: Vec<Axis>,
    /// Whether the indices stand for the conjugates of the functions in `layout`.
    pub(crate) conjugated: bool,
}

impl LabelledBlocks<'_> {
    /// Returns the view in which every index stands for the complex conjugates of its functions if
    /// `conjugated`, and the unchanged one otherwise.
    ///
    /// The elements stay the same, because the complex conjugate of a real number is the number
    /// itself. Every space becomes its [`inverse`](IndexSpace::inverse).
    ///
    /// This is needed for a sum over functions that both factors have as functions, or both as
    /// conjugates, if the conjugate of a function `m` is not the function `−m` of the same index.
    /// It also saves the search for an order without copies if it is.
    #[must_use]
    pub fn conjugated_if(self, conjugated: bool) -> Self {
        Self {
            conjugated: self.conjugated != conjugated,
            ..self
        }
    }
}

/// A borrowed [`BlockTensor`] that can be modified, otherwise like [`LabelledBlocks`]. It is made
/// by [`BlockTensor::labelled_mut`].
#[derive(Debug)]
pub struct LabelledBlocksMut<'a> {
    pub(crate) values: &'a mut [f64],
    pub(crate) layout: &'a Layout,
    pub(crate) axes: Vec<Axis>,
}

#[cfg(test)]
pub(crate) mod tests {
    use qc_symmetry::SymmetryLabel;

    use super::*;

    /// The irreps of a homonuclear diatomic molecule, whose first four are those of a heteronuclear
    /// one.
    pub(crate) fn irreps() -> [Irrep; 8] {
        ["σg", "πux", "πuy", "δgy", "σu", "πgx", "πgy", "δuy"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep())
    }

    /// Returns a space with the given number of values for each of [`irreps`].
    pub(crate) fn space(dims: &[usize]) -> IndexSpace {
        let irreps = irreps().into_iter().zip(dims);
        let irreps: Vec<Irrep> = irreps.flat_map(|(irrep, &dim)| std::iter::repeat_n(irrep, dim)).collect();
        IndexSpace::from_irreps(&irreps)
    }

    /// Returns the values of the indices of all rows or columns with the given irrep, in the
    /// documented order. The values of an index are counted through all its irreps.
    fn combinations(spaces: &[IndexSpace], irrep: Irrep) -> Vec<Vec<usize>> {
        // The irreps with their positions in the space
        let values = |space: &IndexSpace| -> Vec<(usize, (usize, Irrep))> {
            let irreps = space.blocks().iter().enumerate();
            let irreps = irreps.flat_map(|(position, &(irrep, dim))| std::iter::repeat_n((position, irrep), dim));
            irreps.enumerate().collect()
        };
        // Each with the irreps, for sorting.
        type Combination = (Vec<(usize, Irrep)>, Vec<usize>);
        let mut all: Vec<Combination> = vec![(vec![], vec![])];
        for space in spaces {
            all = all
                .iter()
                .flat_map(|(irreps, indices)| {
                    values(space).into_iter().map(move |(index, irrep)| {
                        (
                            [irreps.as_slice(), &[irrep]].concat(),
                            [indices.as_slice(), &[index]].concat(),
                        )
                    })
                })
                .collect();
        }
        all.retain(|(irreps, _)| irreps.iter().fold(Irrep::IDENTITY, |product, &(_, irrep)| product * irrep) == irrep);
        // The last index changes slowest.
        all.sort_by_key(|(irreps, indices)| {
            let positions: Vec<usize> = irreps.iter().rev().map(|&(position, _)| position).collect();
            let reversed: Vec<usize> = indices.iter().rev().copied().collect();
            (positions, reversed)
        });
        all.into_iter().map(|(_, indices)| indices).collect()
    }

    /// Calls `f` with each stored element and the values of its indices.
    pub(crate) fn for_each_element(
        tensor: &mut BlockTensor,
        [rows, columns]: [&[IndexSpace]; 2],
        mut f: impl FnMut(&[usize], &mut f64),
    ) {
        for (irrep, mut matrix) in tensor.matrices_mut() {
            let (rows, columns) = (combinations(rows, irrep), combinations(columns, irrep.inverse()));
            assert_eq!((matrix.nrows(), matrix.ncols()), (rows.len(), columns.len()));
            for (c, column) in columns.iter().enumerate() {
                for (r, row) in rows.iter().enumerate() {
                    f(&[row.as_slice(), column].concat(), &mut matrix[(r, c)]);
                }
            }
        }
    }

    #[test]
    fn test_only_allowed_elements_are_stored() {
        let all = irreps();
        let spaces = [
            space(&[2, 1, 0, 1]),
            space(&[1, 2, 3]),
            space(&[0, 1, 1, 0, 2, 1, 0, 1]),
            space(&[1; 8]),
        ];
        let irrep = |space: &IndexSpace, mut index: usize| {
            for &(irrep, dim) in space.blocks() {
                if index < dim {
                    return irrep;
                }
                index -= dim;
            }
            unreachable!()
        };
        let mut allowed = 0;
        for i in 0..4 {
            for j in 0..6 {
                for k in 0..6 {
                    for l in 0..8 {
                        let irreps = [i, j, k, l].into_iter().zip(&spaces).map(|(i, space)| irrep(space, i));
                        allowed += usize::from(irreps.fold(all[0], |product, irrep| product * irrep) == all[0]);
                    }
                }
            }
        }
        for n_rows in 0..=4 {
            let (rows, columns) = spaces.split_at(n_rows);
            let mut tensor = BlockTensor::zeros(rows, columns, &MemoryBudget::unlimited(), "test").unwrap();
            assert_eq!(tensor.as_slice().len(), allowed, "{n_rows} row indices");
            let mut n_elements = 0;
            for_each_element(&mut tensor, [rows, columns], |_, _| n_elements += 1);
            assert_eq!(n_elements, allowed);
            let sizes = tensor.matrices().map(|(_, matrix)| matrix.nrows() * matrix.ncols());
            assert_eq!(sizes.sum::<usize>(), allowed);
        }
    }

    #[test]
    fn test_sub_blocks() {
        // Each element is the number of its position in the documented order.
        let (rows, columns) = (
            [space(&[2, 1, 0, 1]), space(&[1, 2])],
            [space(&[1, 1, 2]), space(&[3, 0, 0, 2])],
        );
        let mut tensor = BlockTensor::zeros(&rows, &columns, &MemoryBudget::unlimited(), "test").unwrap();
        assert_eq!(BlockTensor::size(&rows, &columns), tensor.as_slice().len());
        let mut expected = std::collections::BTreeMap::new();
        let mut n = 0.0;
        for_each_element(&mut tensor, [&rows, &columns], |indices, value| {
            n += 1.0;
            *value = n;
            expected.insert(indices.to_vec(), n);
        });
        let spaces: Vec<&IndexSpace> = rows.iter().chain(&columns).collect();
        for block in tensor.sub_blocks() {
            let irreps = block.irreps.iter().zip(&spaces);
            let (starts, dims): (Vec<usize>, Vec<usize>) = irreps
                .map(|(&irrep, space)| {
                    let before = space.blocks()[..irrep].iter().map(|&(_, dim)| dim);
                    (before.sum::<usize>(), space.blocks()[irrep].1)
                })
                .unzip();
            assert_eq!(block.dims, dims);
            for number in 0..dims.iter().product() {
                let (mut rest, mut position, mut indices) = (number, 0, Vec::new());
                for ((&start, &dim), &stride) in starts.iter().zip(&dims).zip(&block.strides) {
                    indices.push(start + rest % dim);
                    position += rest % dim * stride;
                    rest /= dim;
                }
                assert_eq!(expected.remove(&indices), Some(block.values[position]), "{indices:?}");
            }
        }
        assert!(expected.is_empty());

        let sub_block = |block: SubBlock<'_>| (block.irreps, block.dims, block.values.to_vec(), block.strides);
        let mut blocks: Vec<_> = tensor.sub_blocks().map(sub_block).collect();
        blocks.reverse();
        tensor.for_each_sub_block_mut(|block| {
            assert_eq!(
                (block.irreps, block.dims, block.values.to_vec(), block.strides),
                blocks.pop().unwrap()
            );
        });
        assert!(blocks.is_empty());
    }

    #[test]
    #[should_panic(expected = "vanish by symmetry")]
    fn test_vanishing_sub_block_panics() {
        let space = [space(&[2, 1])];
        let tensor = BlockTensor::zeros(&space, &space, &MemoryBudget::unlimited(), "test").unwrap();
        tensor.sub_block(&[0, 1]);
    }

    #[test]
    fn test_index_without_values() {
        let (none, some) = (space(&[]), space(&[2, 1]));
        assert_eq!((none.dim(), some.dim()), (0, 3));
        let tensor = BlockTensor::zeros(&[none], &[some], &MemoryBudget::unlimited(), "test").unwrap();
        assert!(tensor.as_slice().is_empty());
        assert_eq!(tensor.matrices().count(), 0);
    }

    #[test]
    fn test_memory_is_reserved_and_released() {
        // 2 · 2 + 1 · 1 elements
        let budget = MemoryBudget::new(5 * 8);
        let space = [space(&[2, 1])];
        let tensor = BlockTensor::zeros(&space, &space, &budget, "first tensor").unwrap();
        assert_eq!(budget.used(), 5 * 8);
        let error = BlockTensor::zeros(&space, &space, &budget, "second tensor").unwrap_err();
        assert!(
            matches!(&error, MemoryError::ExceedsBudget { purpose, requested: 40, .. } if purpose == "second tensor"),
            "{error:?}"
        );
        assert!(tensor.try_clone(&budget, "copy").is_err());
        let enough = MemoryBudget::new(5 * 8);
        let copy = tensor.try_clone(&enough, "copy").unwrap();
        assert_eq!((copy.as_slice(), enough.used()), (tensor.as_slice(), 5 * 8));
        drop(tensor);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    #[should_panic(expected = "the label 'i' is repeated")]
    fn test_repeated_label_panics() {
        let space = [space(&[2, 1])];
        let tensor = BlockTensor::zeros(&space, &space, &MemoryBudget::unlimited(), "test").unwrap();
        tensor.labelled("ii");
    }
}
