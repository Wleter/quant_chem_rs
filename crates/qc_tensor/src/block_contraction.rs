//! Contractions and reordered copies of tensors with symmetry blocks.

use std::borrow::Cow;

use qc_matrix::{
    MatrixMut,
    MatrixRef,
};
use qc_symmetry::Irrep;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

use crate::contraction::{
    COPY,
    MatrixProduct,
    Values,
};
use crate::labelled::Axis;
use crate::layout::Layout;
use crate::permutation::{
    Loop,
    add_strided,
};
use crate::{
    IndexSpace,
    LabelledBlocks,
    LabelledBlocksMut,
};

/// Adds `factor · source` to `target`, matching the indices by their labels, like
/// [`add_permuted`](crate::add_permuted) for tensors with symmetry blocks.
///
/// The two tensors may divide their indices differently into rows and columns.
///
/// # Panics
///
/// Panics if the two tensors don't have the same labels, or if an index has different
/// [spaces](IndexSpace) in them.
pub fn add_block_permuted(target: LabelledBlocksMut<'_>, factor: f64, source: LabelledBlocks<'_>) {
    assert_eq!(
        target.axes.len(),
        source.axes.len(),
        "the tensors must have the same indices: {:?} and {:?}",
        target.axes,
        source.axes
    );
    for axis in &target.axes {
        assert!(
            source.axes.contains(axis),
            "the index {axis:?} is not in the other tensor, which has {:?}",
            source.axes
        );
        check_space(
            axis,
            space(target.layout, &target.axes, axis),
            space(source.layout, &source.axes, axis),
        );
    }
    add_reordered(target, factor, source);
}

/// Adds `factor · source` to `target`, which has the same indices.
fn add_reordered(target: LabelledBlocksMut<'_>, factor: f64, source: LabelledBlocks<'_>) {
    // The indices of `target` as positions in `source`.
    let positions: Vec<usize> = target.axes.iter().map(|axis| position(&source.axes, axis)).collect();
    let dims: Vec<&[(Irrep, usize)]> = target.layout.spaces().map(IndexSpace::blocks).collect();
    let (mut target_strides, mut source_strides) = (Vec::new(), Vec::new());
    let (mut target_irreps, mut loops) = (Vec::new(), Vec::new());
    source.layout.for_each_sub_block(|source_irreps| {
        target_irreps.clear();
        target_irreps.extend(positions.iter().map(|&position| source_irreps[position]));
        let target_start = target.layout.locate(&target_irreps, &mut target_strides);
        let source_start = source.layout.locate(source_irreps, &mut source_strides);
        loops.clear();
        for (axis, &position) in positions.iter().enumerate() {
            let dim = dims[axis][target_irreps[axis]].1;
            if dim != 1 {
                loops.push(Loop {
                    dim,
                    target_stride: target_strides[axis],
                    source_stride: source_strides[position],
                });
            }
        }
        add_strided(
            &mut target.values[target_start..],
            factor,
            &source.values[source_start..],
            &loops,
        );
    });
}

/// Adds `factor · Σ a · b` to `target`, summed over the indices that `a` and `b` share, like
/// [`add_contraction`](crate::add_contraction) for tensors with symmetry blocks.
///
/// Every label has to be in exactly two of the three tensors.
///
/// # Method
///
/// The sum is one product of matrices for each irrep of the summed indices together. It is computed
/// directly on the elements of a tensor if its division into rows and columns is that into summed
/// and other indices, and each of the two groups has its indices in the same order in both tensors
/// where it occurs. Otherwise a copy in a suitable order is made. Among the possible orders, the
/// one with the fewest copied elements is taken.
///
/// A sum over one index of a tensor whose rows and columns are pairs therefore needs a copy if more
/// than two of its indices have several irreps. With fewer, the elements can be in the same order
/// for both divisions, and are then used directly.
///
/// # Memory
///
/// The copies are reserved from `budget` until the function returns.
///
/// # Errors
///
/// Returns a [`MemoryError`] if the copies don't fit in the budget. `target` is unchanged then.
///
/// # Panics
///
/// Panics if a label is in only one or in all three of the tensors, if an index of `target` has
/// another [space](IndexSpace) in `a` or `b`, or if the spaces of a summed index are not
/// [inverse](IndexSpace::inverse) to each other.
///
/// # Examples
///
/// ```
/// use qc_symmetry::SymmetryLabel;
/// use qc_tensor::{
///     BlockTensor,
///     IndexSpace,
///     add_block_contraction,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// let budget = MemoryBudget::unlimited();
/// let [even, odd] = ["a′", "a″"].map(|label| label.parse::<SymmetryLabel>().unwrap().irrep());
/// let space = [IndexSpace::from_irreps(&[even, odd])];
///
/// // The matrices [[2, 0], [0, 3]] and [[0, 0], [0, 0]]
/// let mut a = BlockTensor::zeros(&space, &space, &budget, "factor")?;
/// a.as_mut_slice().copy_from_slice(&[2.0, 3.0]);
/// let mut square = BlockTensor::zeros(&space, &space, &budget, "square")?;
///
/// // s_ij = Σ_k a_ik a_kj
/// add_block_contraction(
///     square.labelled_mut("ij"),
///     1.0,
///     a.labelled("ik"),
///     a.labelled("kj"),
///     &budget,
/// )?;
/// assert_eq!(square.as_slice(), [4.0, 9.0]);
/// # Ok::<(), qc_utils::memory::MemoryError>(())
/// ```
pub fn add_block_contraction(
    target: LabelledBlocksMut<'_>,
    factor: f64,
    a: LabelledBlocks<'_>,
    b: LabelledBlocks<'_>,
    budget: &MemoryBudget,
) -> Result<(), MemoryError> {
    let product = MatrixProduct::cheapest(&target.axes, &a.axes, &b.axes, |product| {
        let (left, right) = if product.swapped { (&b, &a) } else { (&a, &b) };
        let copied = |values: &[f64], usable: bool| if usable { 0 } else { values.len() };
        let is_matrix = |tensor: &LabelledBlocks<'_>, rows: &[Axis], columns: &[Axis]| {
            is_divided(tensor.layout, &tensor.axes, rows, columns) || is_divided(tensor.layout, &tensor.axes, columns, rows)
        };
        copied(left.values, is_matrix(left, &product.rows, &product.summed))
            + copied(right.values, is_matrix(right, &product.summed, &product.columns))
            // The transpose of the target is covered by swapping the operands.
            + copied(target.values, is_divided(target.layout, &target.axes, &product.rows, &product.columns))
    });
    let MatrixProduct {
        swapped,
        rows,
        summed,
        columns,
    } = &product;
    let (left, right) = if *swapped { (b, a) } else { (a, b) };
    for (axes, tensor) in [(rows, &left), (columns, &right)] {
        for axis in axes {
            check_space(
                axis,
                space(target.layout, &target.axes, axis),
                space(tensor.layout, &tensor.axes, axis),
            );
        }
    }
    for axis in summed {
        check_space(
            axis,
            space(left.layout, &left.axes, axis),
            &space(right.layout, &right.axes, axis).inverse(),
        );
    }

    let left = Operand::new(left, rows, summed, budget)?;
    let right = Operand::new(right, summed, columns, budget)?;
    let layout = divided(target.layout, &target.axes, rows, columns);
    let add_products = |values: &mut [f64], factor: f64| {
        for matrix in layout.matrices() {
            // Without values of the summed indices for this irrep there is nothing to add.
            if let (Some(left), Some(right)) = (left.matrix(matrix.irrep), right.matrix(matrix.irrep)) {
                MatrixMut::from_column_major_slice(&mut values[matrix.range()], matrix.n_rows, matrix.n_columns)
                    .add_product(factor, left, right);
            }
        }
    };
    if is_divided(target.layout, &target.axes, rows, columns) {
        add_products(target.values, factor);
    } else {
        let (mut values, _reservation) = budget.filled_vec(layout.len(), 0.0, COPY)?;
        add_products(&mut values, 1.0);
        let source = LabelledBlocks {
            values: &values,
            layout: &layout,
            axes: [rows.as_slice(), columns].concat(),
        };
        add_reordered(target, factor, source);
    }
    Ok(())
}

/// Panics unless the index `axis` has the same space in two tensors.
fn check_space(axis: &Axis, first: &IndexSpace, second: &IndexSpace) {
    assert_eq!(first, second, "the index {:?} has different irreps", axis.label);
}

fn position(axes: &[Axis], axis: &Axis) -> usize {
    axes.iter().position(|other| other == axis).expect("the tensor has the index")
}

/// Returns the space of the index `axis` of a tensor with the indices `axes`.
fn space<'a>(layout: &'a Layout, axes: &[Axis], axis: &Axis) -> &'a IndexSpace {
    layout.spaces().nth(position(axes, axis)).expect("each index has a space")
}

/// Returns the layout with the given rows and columns, for the spaces of a tensor with the layout
/// `layout` and the indices `axes`.
///
/// It is `layout` itself if it has these rows and columns already.
fn divided<'a>(layout: &'a Layout, axes: &[Axis], rows: &[Axis], columns: &[Axis]) -> Cow<'a, Layout> {
    if axes.iter().eq(rows.iter().chain(columns)) && layout.n_row_indices() == rows.len() {
        return Cow::Borrowed(layout);
    }
    let [rows, columns] = [rows, columns].map(|group| group.iter().map(|axis| space(layout, axes, axis).clone()).collect());
    Cow::Owned(Layout::new(rows, columns))
}

/// Returns whether the elements of a tensor with the layout `layout` and the indices `axes` are in
/// the order given by `rows` and `columns`.
fn is_divided(layout: &Layout, axes: &[Axis], rows: &[Axis], columns: &[Axis]) -> bool {
    axes.iter().eq(rows.iter().chain(columns)) && layout.can_be_divided(rows.len())
}

/// A tensor as a factor of the matrix products of a contraction.
#[derive(Debug)]
struct Operand<'a> {
    values: Values<'a>,
    layout: Cow<'a, Layout>,
    /// Whether the rows of the factor are the columns of `layout`.
    transposed: bool,
}

impl<'a> Operand<'a> {
    /// Returns `tensor` with the given indices as rows and columns, copied only if its elements are
    /// in another order.
    fn new(tensor: LabelledBlocks<'a>, rows: &[Axis], columns: &[Axis], budget: &MemoryBudget) -> Result<Self, MemoryError> {
        for (transposed, first, second) in [(false, rows, columns), (true, columns, rows)] {
            if is_divided(tensor.layout, &tensor.axes, first, second) {
                return Ok(Self {
                    values: Values::Borrowed(tensor.values),
                    layout: divided(tensor.layout, &tensor.axes, first, second),
                    transposed,
                });
            }
        }
        let layout = divided(tensor.layout, &tensor.axes, rows, columns);
        let (mut values, reservation) = budget.filled_vec(layout.len(), 0.0, COPY)?;
        let copy = LabelledBlocksMut {
            values: &mut values,
            layout: &layout,
            axes: [rows, columns].concat(),
        };
        add_reordered(copy, 1.0, tensor);
        Ok(Self {
            values: Values::Copied {
                values,
                _reservation: reservation,
            },
            layout,
            transposed: false,
        })
    }

    /// Returns the matrix whose rows have the given irrep, or `None` if it has no elements.
    fn matrix(&self, irrep: Irrep) -> Option<MatrixRef<'_>> {
        // The irreps of a row and of a column with a non-zero element are inverse to each other.
        let stored = self.layout.matrix(if self.transposed { irrep.inverse() } else { irrep })?;
        let values = &self.values.as_slice()[stored.range()];
        let matrix = MatrixRef::from_column_major_slice(values, stored.n_rows, stored.n_columns);
        Some(if self.transposed { matrix.transpose() } else { matrix })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_tensor::tests::{
        for_each_element,
        space,
    };
    use crate::permutation::tests::permutations;
    use crate::{
        BlockTensor,
        Labelled,
        LabelledMut,
        add_contraction,
        add_permuted,
    };

    /// The spaces of the indices, by their labels.
    type Spaces = [(char, IndexSpace)];

    /// Different numbers of values in all irreps, some without any, and 1.
    fn spaces(n_irreps: usize) -> Vec<(char, IndexSpace)> {
        let dims: [(char, [usize; 8]); 8] = [
            ('i', [2, 1, 0, 0, 1, 0, 0, 0]),
            ('j', [1, 2, 0, 1, 0, 0, 0, 0]),
            ('m', [1, 0, 1, 0, 0, 0, 1, 0]),
            ('n', [0, 2, 0, 0, 1, 0, 0, 0]),
            ('a', [3, 1, 0, 1, 0, 1, 0, 0]),
            ('b', [2, 3, 1, 0, 0, 0, 0, 1]),
            ('e', [1, 2, 0, 1, 1, 0, 0, 0]),
            ('f', [2, 1, 1, 0, 0, 1, 0, 0]),
        ];
        dims.iter().map(|(label, dims)| (*label, space(&dims[..n_irreps]))).collect()
    }

    fn of_labels(labels: &str, all: &Spaces) -> Vec<IndexSpace> {
        let space = |label| all.iter().find(|(other, _)| *other == label).unwrap().1.clone();
        labels.chars().map(space).collect()
    }

    /// Returns a tensor with small integers without any symmetry between the indices, so that all
    /// sums are exact. The first `n_rows` of the indices `labels` are those of the rows.
    ///
    /// Elements depend on the values of the indices in alphabetical order, so tensors that differ
    /// in the order of `labels` only are the same.
    fn block_tensor(seed: usize, labels: &str, n_rows: usize, all: &Spaces) -> BlockTensor {
        let spaces = of_labels(labels, all);
        let (rows, columns) = spaces.split_at(n_rows);
        let mut tensor = BlockTensor::zeros(rows, columns, &MemoryBudget::unlimited(), "test").unwrap();
        for_each_element(&mut tensor, [rows, columns], |indices, value| {
            let mut sorted: Vec<(char, usize)> = labels.chars().zip(indices.iter().copied()).collect();
            sorted.sort_unstable();
            let hash = sorted
                .iter()
                .fold(seed, |hash, (_, index)| (hash * 31 + index * index + 7 * index + 3) % 1009);
            *value = (hash % 19) as f64 - 9.0;
        });
        tensor
    }

    /// Returns the dimensions and all elements of a tensor, with the zeros.
    fn dense(tensor: &mut BlockTensor, labels: &str, n_rows: usize, all: &Spaces) -> (Vec<usize>, Vec<f64>) {
        let spaces = of_labels(labels, all);
        let dims: Vec<usize> = spaces.iter().map(IndexSpace::dim).collect();
        let mut values = vec![0.0; dims.iter().product()];
        let (rows, columns) = spaces.split_at(n_rows);
        for_each_element(tensor, [rows, columns], |indices, value| {
            let position = indices
                .iter()
                .zip(&dims)
                .rev()
                .fold(0, |position, (i, dim)| position * dim + i);
            values[position] = *value;
        });
        (dims, values)
    }

    /// Compares the contraction with that of the dense tensors for all orders of the indices of all
    /// three tensors, whose first indices, as many as given, are those of the rows.
    fn check_all_orders([target, a, b]: [&str; 3], n_rows: [usize; 3], all: &Spaces) {
        let budget = MemoryBudget::unlimited();
        let [mut dense_a, mut dense_b] = [(1, a), (2, b)].map(|(seed, labels)| block_tensor(seed, labels, 1, all));
        let ((a_dims, a_values), (b_dims, b_values)) = (dense(&mut dense_a, a, 1, all), dense(&mut dense_b, b, 1, all));
        let n_target = n_rows[0];
        let (dims, mut reference) = dense(&mut block_tensor(3, target, n_target, all), target, n_target, all);
        add_contraction(
            LabelledMut::new(&mut reference, &dims, target),
            -2.0,
            Labelled::new(&a_values, &a_dims, a),
            Labelled::new(&b_values, &b_dims, b),
            &budget,
        )
        .unwrap();

        let tensors = |seed, labels: &str, n_rows| -> Vec<(String, BlockTensor)> {
            let orders = permutations(labels).into_iter();
            orders
                .map(|labels| {
                    let tensor = block_tensor(seed, &labels, n_rows, all);
                    (labels, tensor)
                })
                .collect()
        };
        let (a_orders, b_orders) = (tensors(1, a, n_rows[1]), tensors(2, b, n_rows[2]));
        for labels in permutations(target) {
            let mut start = block_tensor(3, &labels, n_target, all);
            let (dims, _) = dense(&mut start, &labels, n_target, all);
            let mut expected = vec![0.0; reference.len()];
            let reference_dims: Vec<usize> = of_labels(target, all).iter().map(IndexSpace::dim).collect();
            add_permuted(
                LabelledMut::new(&mut expected, &dims, &labels),
                1.0,
                Labelled::new(&reference, &reference_dims, target),
            );
            for (a_labels, a) in &a_orders {
                for (b_labels, b) in &b_orders {
                    let mut result = block_tensor(3, &labels, n_target, all);
                    add_block_contraction(
                        result.labelled_mut(&labels),
                        -2.0,
                        a.labelled(a_labels),
                        b.labelled(b_labels),
                        &budget,
                    )
                    .unwrap();
                    let (_, result) = dense(&mut result, &labels, n_target, all);
                    assert!(result == expected, "{labels} = {a_labels} * {b_labels}, rows {n_rows:?}");
                }
            }
        }
    }

    #[test]
    fn test_all_orders() {
        for n_irreps in [1, 2, 4, 8] {
            let all = spaces(n_irreps);
            // Sums over one, two and three indices, over none, and over all.
            for (labels, n_rows) in [
                (["ij", "ie", "je"], [1, 1, 1]),
                (["ia", "me", "imae"], [1, 1, 2]),
                (["mi", "inef", "mnef"], [1, 2, 2]),
                (["ijab", "ijae", "be"], [2, 2, 1]),
                (["ijab", "ijae", "be"], [1, 3, 0]),
                (["ijab", "ia", "jb"], [2, 1, 1]),
                (["", "mnef", "mnef"], [0, 2, 2]),
                (["", "ia", "ia"], [0, 1, 1]),
            ] {
                check_all_orders(labels, n_rows, &all);
            }
        }
    }

    #[test]
    fn test_all_orders_with_one_occupied_irrep() {
        let mut all = spaces(2);
        for (label, space_of_label) in &mut all {
            if "ijmn".contains(*label) {
                *space_of_label = space(&[0, 2]);
            }
        }
        check_all_orders(["iajb", "iaje", "be"], [2, 2, 1], &all);
        check_all_orders(["ijab", "ijae", "be"], [3, 1, 1], &all);
    }

    #[test]
    fn test_pair_sums() {
        // The sums over pairs of the coupled-cluster equations, with some orders of the indices.
        for n_irreps in [2, 8] {
            let all = spaces(n_irreps);
            for [target, a, b] in [
                ["ijab", "ijef", "abef"],
                ["ijab", "efij", "efab"],
                ["ijab", "ijfe", "eafb"],
                ["iajb", "imae", "mbej"],
                ["baji", "iame", "mejb"],
            ] {
                let budget = MemoryBudget::unlimited();
                let [(a_dims, a_values), (b_dims, b_values)] =
                    [(1, a), (2, b)].map(|(seed, labels)| dense(&mut block_tensor(seed, labels, 2, &all), labels, 2, &all));
                let mut result = block_tensor(3, target, 2, &all);
                let (dims, mut expected) = dense(&mut result, target, 2, &all);
                add_contraction(
                    LabelledMut::new(&mut expected, &dims, target),
                    0.5,
                    Labelled::new(&a_values, &a_dims, a),
                    Labelled::new(&b_values, &b_dims, b),
                    &budget,
                )
                .unwrap();
                let (a_blocks, b_blocks) = (block_tensor(1, a, 2, &all), block_tensor(2, b, 2, &all));
                add_block_contraction(
                    result.labelled_mut(target),
                    0.5,
                    a_blocks.labelled(a),
                    b_blocks.labelled(b),
                    &budget,
                )
                .unwrap();
                assert!(dense(&mut result, target, 2, &all).1 == expected, "{target} = {a} * {b}");
            }
        }
    }

    #[test]
    fn test_permutations() {
        // More values than a tile of the copies has.
        let large = [
            ('i', space(&[2, 1])),
            ('j', space(&[1, 3])),
            ('a', space(&[18, 5])),
            ('b', space(&[17, 1])),
        ];
        for all in [spaces(1), spaces(4), spaces(8), large.to_vec()] {
            let sources: Vec<BlockTensor> = (0..=4).map(|n_rows| block_tensor(1, "ijab", n_rows, &all)).collect();
            for labels in permutations("ijab") {
                for n_rows in 0..=4 {
                    let mut target = block_tensor(2, &labels, n_rows, &all);
                    let start = target.as_slice().to_vec();
                    // The source with its elements in the order of the target.
                    let added = block_tensor(1, &labels, n_rows, &all);
                    let expected: Vec<f64> = start.iter().zip(added.as_slice()).map(|(x, y)| x - 2.0 * y).collect();
                    for (source_rows, source) in sources.iter().enumerate() {
                        target.as_mut_slice().copy_from_slice(&start);
                        add_block_permuted(target.labelled_mut(&labels), -2.0, source.labelled("ijab"));
                        assert!(
                            target.as_slice() == expected,
                            "{labels}, {n_rows} from {source_rows} row indices"
                        );
                    }
                }
            }
        }
    }

    /// Contracts tensors whose indices all have the space `space`, within `budget`.
    fn contract(
        [target, a, b]: [(&str, usize); 3],
        space: &IndexSpace,
        budget: &MemoryBudget,
    ) -> Result<BlockTensor, MemoryError> {
        let all: Vec<(char, IndexSpace)> = "ijmabef".chars().map(|label| (label, space.clone())).collect();
        let [mut result, a_tensor, b_tensor] = [target, a, b].map(|(labels, n_rows)| block_tensor(1, labels, n_rows, &all));
        add_block_contraction(
            result.labelled_mut(target.0),
            1.0,
            a_tensor.labelled(a.0),
            b_tensor.labelled(b.0),
            budget,
        )?;
        Ok(result)
    }

    #[test]
    fn test_copies_only_if_needed() {
        // Tensors with four indices have 2⁴ elements, or half of them with two irreps.
        for (space, tensor, copies) in [
            (space(&[2]), 128, [0, 0, 0, 0, 1, 3]),
            (space(&[1, 1]), 64, [0, 0, 0, 2, 1, 3]),
        ] {
            for (labels, n_copies) in [
                [("ijab", 2), ("ijef", 2), ("abef", 2)],
                [("abij", 2), ("efij", 2), ("abef", 2)],
                // A division that fits the sum over one index
                [("ijab", 3), ("ijae", 3), ("be", 1)],
                // and one that doesn't, in the target and in the large factor.
                [("ijab", 2), ("ijae", 2), ("be", 1)],
                [("ijab", 2), ("ijef", 2), ("abfe", 2)],
                [("ijab", 2), ("imae", 2), ("mbej", 2)],
            ]
            .into_iter()
            .zip(copies)
            {
                let bytes = n_copies * tensor;
                let budget = MemoryBudget::new(bytes);
                assert!(contract(labels, &space, &budget).is_ok(), "{labels:?}");
                assert_eq!(budget.used(), 0, "the copies are released");
                if n_copies > 0 {
                    let result = contract(labels, &space, &MemoryBudget::new(bytes - 1));
                    assert!(
                        matches!(result, Err(MemoryError::ExceedsBudget { .. })),
                        "{labels:?}: {result:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_no_copies_if_occupied_orbitals_have_one_irrep() {
        // Only a and b have two irreps, so tensors divided into pairs are in the order that a sum
        // over their last index needs.
        for n_occupied in [1, 2] {
            let occupied = space(&[n_occupied]);
            let empty = space(&[3, 2]);
            let mut all: Vec<(char, IndexSpace)> = "ij".chars().map(|label| (label, occupied.clone())).collect();
            all.extend("abe".chars().map(|label| (label, empty.clone())));
            let (a, b) = (block_tensor(1, "iaje", 2, &all), block_tensor(2, "be", 1, &all));
            let mut target = block_tensor(3, "iajb", 2, &all);
            add_block_contraction(
                target.labelled_mut("iajb"),
                1.0,
                a.labelled("iaje"),
                b.labelled("be"),
                &MemoryBudget::new(0),
            )
            .unwrap();
        }
    }

    #[test]
    fn test_sum_without_values() {
        // No value of e has the second irrep, so the elements of that block get nothing.
        let all = [
            ('i', space(&[1, 1])),
            ('j', space(&[1, 1])),
            ('e', space(&[1])),
            ('f', space(&[])),
        ];
        let budget = MemoryBudget::unlimited();
        for (summed, first) in [("e", 1.0 + 3.0 * 5.0), ("f", 1.0)] {
            let [a_labels, b_labels] = [format!("i{summed}"), format!("{summed}j")];
            let [mut a, mut b] = [&a_labels, &b_labels].map(|labels| block_tensor(1, labels, 1, &all));
            a.as_mut_slice().fill(3.0);
            b.as_mut_slice().fill(5.0);
            let mut target = block_tensor(1, "ij", 1, &all);
            target.as_mut_slice().fill(1.0);
            add_block_contraction(
                target.labelled_mut("ij"),
                1.0,
                a.labelled(&a_labels),
                b.labelled(&b_labels),
                &budget,
            )
            .unwrap();
            assert_eq!(target.as_slice(), [first, 1.0]);
        }
    }

    #[test]
    #[should_panic(expected = "the index 'e' has different irreps")]
    fn test_different_irreps_of_a_summed_index_panic() {
        let all = [('i', space(&[2])), ('j', space(&[2])), ('e', space(&[2, 1]))];
        let other = [('i', space(&[2])), ('j', space(&[2])), ('e', space(&[1, 2]))];
        let _ = add_block_contraction(
            block_tensor(1, "ij", 1, &all).labelled_mut("ij"),
            1.0,
            block_tensor(1, "ie", 1, &all).labelled("ie"),
            block_tensor(1, "ej", 1, &other).labelled("ej"),
            &MemoryBudget::unlimited(),
        );
    }

    #[test]
    #[should_panic(expected = "the index 'i' has different irreps")]
    fn test_different_irreps_in_a_copy_panic() {
        let [first, second] = [[2, 1], [1, 2]].map(|dims| [('i', space(&dims)), ('j', space(&[1, 1]))]);
        add_block_permuted(
            block_tensor(1, "ij", 1, &first).labelled_mut("ij"),
            1.0,
            block_tensor(1, "ij", 1, &second).labelled("ij"),
        );
    }
}
