//! Where the elements of a tensor with symmetry blocks are stored.

use std::ops::Range;

use qc_symmetry::Irrep;

use crate::IndexSpace;
use crate::permutation::Loop;

/// The order of the elements of a [`BlockTensor`](crate::BlockTensor), whose documentation
/// describes it.
///
/// A _sub-block_ holds the elements for one irrep of each index. It is given by the positions of
/// these irreps in the spaces of the indices, those of the rows first.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    rows: Group,
    columns: Group,
    matrices: Vec<BlockMatrix>,
}

/// The elements whose rows have the same irrep.
#[derive(Clone, Debug)]
pub(crate) struct BlockMatrix {
    /// The product of the irreps of the row indices.
    pub(crate) irrep: Irrep,
    pub(crate) n_rows: usize,
    pub(crate) n_columns: usize,
    /// The position of the first element.
    start: usize,
    /// The positions of the irreps of the rows and of the columns in [`Group::irreps`].
    groups: [usize; 2],
}

impl BlockMatrix {
    /// Returns the positions of the elements.
    pub(crate) fn range(&self) -> Range<usize> {
        self.start..self.start + self.n_rows * self.n_columns
    }
}

/// The indices that together number the rows or the columns.
#[derive(Clone, Debug)]
struct Group {
    spaces: Vec<IndexSpace>,
    /// All combinations of one irrep of each index, those of the first index running fastest.
    combinations: Vec<Combination>,
    /// The products of the irreps, in the order of their first combination.
    irreps: Vec<GroupIrrep>,
}

#[derive(Clone, Copy, Debug)]
struct Combination {
    /// The position of the product in [`Group::irreps`].
    irrep: usize,
    /// The first row or column among those with the same product.
    start: usize,
}

#[derive(Clone, Debug)]
struct GroupIrrep {
    irrep: Irrep,
    /// The number of rows or columns.
    len: usize,
    /// The positions in [`Group::combinations`].
    combinations: Vec<usize>,
}

impl Group {
    fn new(spaces: Vec<IndexSpace>) -> Self {
        // (product of the irreps, number of values) of each combination
        let mut products = vec![(Irrep::IDENTITY, 1)];
        for space in &spaces {
            products = space
                .blocks()
                .iter()
                .flat_map(|&(irrep, dim)| products.iter().map(move |&(other, len)| (other * irrep, len * dim)))
                .collect();
        }
        let mut irreps: Vec<GroupIrrep> = Vec::new();
        let combinations = products
            .into_iter()
            .enumerate()
            .map(|(position, (irrep, len))| {
                let index = irreps.iter().position(|other| other.irrep == irrep).unwrap_or_else(|| {
                    irreps.push(GroupIrrep {
                        irrep,
                        len: 0,
                        combinations: Vec::new(),
                    });
                    irreps.len() - 1
                });
                let group = &mut irreps[index];
                let start = group.len;
                group.len += len;
                group.combinations.push(position);
                Combination { irrep: index, start }
            })
            .collect();
        Self {
            spaces,
            combinations,
            irreps,
        }
    }

    /// Returns the combination of the given irreps, and adds the distances between neighbours of
    /// each index to `strides`, for elements of the group that are `stride` apart.
    fn locate(&self, irreps: &[usize], mut stride: usize, strides: &mut Vec<usize>) -> Combination {
        let (mut position, mut n_combinations) = (0, 1);
        for (space, &irrep) in self.spaces.iter().zip(irreps) {
            position += n_combinations * irrep;
            n_combinations *= space.blocks().len();
            strides.push(stride);
            stride *= space.blocks()[irrep].1;
        }
        self.combinations[position]
    }

    /// Adds the positions of the irreps of the given combination to `irreps`.
    fn decompose(&self, mut combination: usize, irreps: &mut Vec<usize>) {
        for space in &self.spaces {
            let n_irreps = space.blocks().len();
            irreps.push(combination % n_irreps);
            combination /= n_irreps;
        }
    }
}

/// What [`Layout::for_each_common_sub_block`] needs for each of the [`Group::combinations`] of the
/// rows or of the columns of the source.
#[derive(Debug)]
struct CombinationTable {
    n_indices: usize,
    /// The number of values of each index and the distance between neighbours in units of rows or
    /// columns, one combination after the other.
    loops: Vec<(usize, usize)>,
    /// What each combination adds to the numbers of those of the rows and of the columns in the
    /// other layout.
    numbers: Vec<[usize; 2]>,
}

impl CombinationTable {
    /// `weights` has for each index of `group` the factors of the position of its irrep in the
    /// numbers of the combinations in the other layout, and `irreps` these positions for those in
    /// `group`, or `None` if they are the same.
    fn new(group: &Group, weights: &[[usize; 2]], irreps: &[Option<&[usize]>]) -> Self {
        let (n_indices, n_combinations) = (group.spaces.len(), group.combinations.len());
        let mut loops = Vec::with_capacity(n_indices * n_combinations);
        let mut numbers = Vec::with_capacity(n_combinations);
        let mut current = vec![0; n_indices];
        for _ in 0..n_combinations {
            let (mut stride, mut number) = (1, [0; 2]);
            for (index, (space, &irrep)) in group.spaces.iter().zip(&current).enumerate() {
                let dim = space.blocks()[irrep].1;
                loops.push((dim, stride));
                stride *= dim;
                let irrep = irreps[index].map_or(irrep, |irreps| irreps[irrep]);
                for (number, weight) in number.iter_mut().zip(weights[index]) {
                    *number += weight * irrep;
                }
            }
            numbers.push(number);
            // The next combination, where the irrep of the first index runs fastest.
            for (irrep, space) in current.iter_mut().zip(&group.spaces) {
                *irrep += 1;
                if *irrep < space.blocks().len() {
                    break;
                }
                *irrep = 0;
            }
        }
        Self {
            n_indices,
            loops,
            numbers,
        }
    }

    /// Returns the number of values and the distance between neighbours of each index.
    fn loops(&self, combination: usize) -> &[(usize, usize)] {
        &self.loops[combination * self.n_indices..][..self.n_indices]
    }
}

impl Layout {
    pub(crate) fn new(rows: Vec<IndexSpace>, columns: Vec<IndexSpace>) -> Self {
        let (rows, columns) = (Group::new(rows), Group::new(columns));
        let mut matrices = Vec::with_capacity(rows.irreps.len());
        let mut start = 0_usize;
        for (r, row) in rows.irreps.iter().enumerate() {
            let inverse = row.irrep.inverse();
            if let Some(c) = columns.irreps.iter().position(|column| column.irrep == inverse) {
                let n_columns = columns.irreps[c].len;
                matrices.push(BlockMatrix {
                    irrep: row.irrep,
                    n_rows: row.len,
                    n_columns,
                    start,
                    groups: [r, c],
                });
                start += row.len * n_columns;
            }
        }
        Self { rows, columns, matrices }
    }

    /// Returns the number of elements.
    pub(crate) fn len(&self) -> usize {
        self.matrices.last().map_or(0, |matrix| matrix.range().end)
    }

    /// Returns the matrices in the order in which they are stored.
    pub(crate) fn matrices(&self) -> &[BlockMatrix] {
        &self.matrices
    }

    /// Returns the matrix whose rows have the given irrep, or `None` if it has no elements.
    pub(crate) fn matrix(&self, irrep: Irrep) -> Option<&BlockMatrix> {
        self.matrices.iter().find(|matrix| matrix.irrep == irrep)
    }

    /// Returns the number of indices of the rows.
    pub(crate) fn n_row_indices(&self) -> usize {
        self.rows.spaces.len()
    }

    /// Returns the spaces of all indices, those of the rows first.
    pub(crate) fn spaces(&self) -> impl Iterator<Item = &IndexSpace> {
        self.rows.spaces.iter().chain(&self.columns.spaces)
    }

    /// Returns the number of values of each index in a sub-block.
    pub(crate) fn dims(&self, irreps: &[usize]) -> Vec<usize> {
        let irreps = self.spaces().zip(irreps);
        irreps.map(|(space, &irrep)| space.blocks()[irrep].1).collect()
    }

    /// Returns all sub-blocks that are stored.
    pub(crate) fn sub_blocks(&self) -> impl Iterator<Item = Vec<usize>> {
        self.combinations().map(|combination| {
            let mut irreps = Vec::with_capacity(self.rows.spaces.len() + self.columns.spaces.len());
            self.decompose(combination, &mut irreps);
            irreps
        })
    }

    /// Calls `f` for each sub-block of a tensor with the layout `source` and the same sub-block of
    /// one with this layout, whose indices are those of `source` at `positions`.
    ///
    /// The arguments are the positions of the first element in this layout and in `source`, and the
    /// loops over the indices with more than one value, in the order of this layout.
    ///
    /// `irreps` has for each index of this layout the positions of the irreps of `source` in its
    /// space. `None` means that they are the same.
    pub(crate) fn for_each_common_sub_block(
        &self,
        source: &Self,
        positions: &[usize],
        irreps: Option<&[Vec<usize>]>,
        mut f: impl FnMut(usize, usize, &[Loop]),
    ) {
        // The irreps of the rows and of the columns of `source` contribute separately to the
        // numbers of the combinations in this layout, so these are sums of two table entries.
        let n_source_rows = source.n_row_indices();
        let mut weights = vec![[0; 2]; positions.len()];
        let mut irreps_of = vec![None; positions.len()];
        let mut n_combinations = [1; 2];
        for (index, (space, &position)) in self.spaces().zip(positions).enumerate() {
            let group = usize::from(index >= self.n_row_indices());
            weights[position][group] = n_combinations[group];
            n_combinations[group] *= space.blocks().len();
            irreps_of[position] = irreps.map(|irreps| irreps[index].as_slice());
        }
        let rows = CombinationTable::new(&source.rows, &weights[..n_source_rows], &irreps_of[..n_source_rows]);
        let columns = CombinationTable::new(&source.columns, &weights[n_source_rows..], &irreps_of[n_source_rows..]);
        let mut matrix_of_rows = vec![None; self.rows.irreps.len()];
        for matrix in &self.matrices {
            matrix_of_rows[matrix.groups[0]] = Some(matrix);
        }

        let mut loops = Vec::with_capacity(positions.len());
        for source_matrix in &source.matrices {
            let [row_irrep, column_irrep] = source_matrix.groups;
            for &column in &source.columns.irreps[column_irrep].combinations {
                let (column_start, column_loops) = (source.columns.combinations[column].start, columns.loops(column));
                for &row in &source.rows.irreps[row_irrep].combinations {
                    let row_loops = rows.loops(row);
                    let [target_row, target_column] =
                        [0, 1].map(|group| rows.numbers[row][group] + columns.numbers[column][group]);
                    let target_row = self.rows.combinations[target_row];
                    let target_column = self.columns.combinations[target_column];
                    let matrix = matrix_of_rows[target_row.irrep].expect("both layouts have the same sub-blocks");

                    loops.clear();
                    let mut target_stride = 1;
                    for (index, &position) in positions.iter().enumerate() {
                        if index == self.n_row_indices() {
                            target_stride = matrix.n_rows;
                        }
                        let (dim, source_stride) = match position.checked_sub(n_source_rows) {
                            None => row_loops[position],
                            Some(position) => {
                                let (dim, stride) = column_loops[position];
                                (dim, stride * source_matrix.n_rows)
                            }
                        };
                        if dim != 1 {
                            loops.push(Loop {
                                dim,
                                target_stride,
                                source_stride,
                            });
                        }
                        target_stride *= dim;
                    }
                    f(
                        matrix.start + target_row.start + matrix.n_rows * target_column.start,
                        source_matrix.start + source.rows.combinations[row].start + source_matrix.n_rows * column_start,
                        &loops,
                    );
                }
            }
        }
    }

    /// Returns the positions of the irreps of the rows and of the columns of all sub-blocks in
    /// [`Group::combinations`].
    fn combinations(&self) -> impl Iterator<Item = [usize; 2]> {
        self.matrices.iter().flat_map(move |matrix| {
            let [rows, columns] = matrix.groups;
            let rows = &self.rows.irreps[rows].combinations;
            let columns = &self.columns.irreps[columns].combinations;
            columns
                .iter()
                .flat_map(move |&column| rows.iter().map(move |&row| [row, column]))
        })
    }

    fn decompose(&self, [row, column]: [usize; 2], irreps: &mut Vec<usize>) {
        self.rows.decompose(row, irreps);
        self.columns.decompose(column, irreps);
    }

    /// Returns the position of the first element of a sub-block, and writes the distances between
    /// neighbours of each index to `strides`.
    ///
    /// # Panics
    ///
    /// Panics if the elements vanish by symmetry.
    pub(crate) fn locate(&self, irreps: &[usize], strides: &mut Vec<usize>) -> usize {
        strides.clear();
        let (rows, columns) = irreps.split_at(self.n_row_indices());
        let row = self.rows.locate(rows, 1, strides);
        let matrix = self
            .matrices
            .iter()
            .find(|matrix| matrix.groups[0] == row.irrep)
            .expect("the elements vanish by symmetry");
        let column = self.columns.locate(columns, matrix.n_rows, strides);
        assert_eq!(matrix.groups[1], column.irrep, "the elements vanish by symmetry");
        matrix.start + row.start + matrix.n_rows * column.start
    }

    /// Returns whether the elements would have the same positions if the first `n_row_indices`
    /// indices were those of the rows.
    ///
    /// This is so if no index has more than one irrep, because the only sub-block is contiguous
    /// then. If one or two have several, the positions of the sub-blocks are compared. For more
    /// indices with several irreps the sub-blocks are interleaved differently in general, and
    /// `false` is returned without a comparison, which would take longer than small contractions.
    pub(crate) fn can_be_divided(&self, n_row_indices: usize) -> bool {
        if self.n_row_indices() == n_row_indices {
            return true;
        }
        if self.spaces().filter(|space| space.blocks().len() > 1).count() > 2 {
            return false;
        }
        let mut rows: Vec<IndexSpace> = self.spaces().cloned().collect();
        let columns = rows.split_off(n_row_indices);
        let other = Self::new(rows, columns);
        let (mut strides, mut other_strides) = (Vec::new(), Vec::new());
        self.sub_blocks().all(|irreps| {
            let start = self.locate(&irreps, &mut strides);
            let same_start = start == other.locate(&irreps, &mut other_strides);
            // The distance between neighbours has no meaning for an index with a single value.
            let mut indices = self.spaces().zip(&irreps).zip(strides.iter().zip(&other_strides));
            same_start && indices.all(|((space, &irrep), (stride, other))| space.blocks()[irrep].1 == 1 || stride == other)
        })
    }
}
