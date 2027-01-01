//! Contractions and reordered copies of tensors with symmetry blocks.

use std::borrow::Cow;

use qc_matrix::{
    MatrixMut,
    MatrixRef,
    Product,
    add_products,
};
use qc_parallel::Threads;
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
use crate::index_space::invert_if;
use crate::labelled::Axis;
use crate::layout::Layout;
use crate::permutation::{
    Loop,
    add_strided_with,
};
use crate::{
    IndexSpace,
    LabelledBlocks,
    LabelledBlocksMut,
};

/// Adds `factor · source` to `target`, matching the indices by their labels, like
/// [`add_permuted`](crate::add_permuted) for tensors with symmetry blocks.
///
/// The two tensors may divide their indices differently into rows and columns, and an index may
/// have its irreps in different orders in them. Large blocks are divided among `threads`, which
/// doesn't change the result.
///
/// # Panics
///
/// Panics if the two tensors don't have the same labels, or if an index has different irreps or
/// numbers of values in them.
pub fn add_block_permuted(target: LabelledBlocksMut<'_>, factor: f64, source: LabelledBlocks<'_>, threads: &Threads) {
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
        let target_space = space(target.layout, &target.axes, axis);
        let source_space = space(source.layout, &source.axes, axis);
        check_irreps(axis, target_space.has_same_irreps(source_space, source.conjugated));
    }
    add_reordered(target, factor, source, threads);
}

/// Adds `factor · source` to `target`, which has the same indices.
fn add_reordered(target: LabelledBlocksMut<'_>, factor: f64, source: LabelledBlocks<'_>, threads: &Threads) {
    // The indices of `target` as positions in `source`.
    let positions: Vec<usize> = target.axes.iter().map(|axis| position(&source.axes, axis)).collect();
    let irreps = irrep_positions(&target, &source, &positions);
    let add = |target_start: usize, source_start: usize, loops: &[Loop]| {
        add_strided_with(
            threads,
            &mut target.values[target_start..],
            factor,
            &source.values[source_start..],
            loops,
        );
    };
    target
        .layout
        .for_each_common_sub_block(source.layout, &positions, irreps.as_deref(), add);
}

/// Returns for each index of `target` the positions of the irreps of `source` in the space of
/// `target`, or `None` if they are the same for all indices. The indices of `target` are those of
/// `source` at `positions`.
fn irrep_positions(
    target: &LabelledBlocksMut<'_>,
    source: &LabelledBlocks<'_>,
    positions: &[usize],
) -> Option<Vec<Vec<usize>>> {
    let source_spaces: Vec<&IndexSpace> = source.layout.spaces().collect();
    let source_is_conjugated = source.conjugated;
    let spaces = || {
        target
            .layout
            .spaces()
            .zip(positions.iter().map(|&position| source_spaces[position]))
    };
    if spaces().all(|(target, source)| target.has_same_order(source, source_is_conjugated)) {
        return None;
    }
    let of_axis = |(target, source): (&IndexSpace, &IndexSpace)| {
        let irreps = source.blocks().iter();
        irreps
            .map(|&(irrep, _)| {
                let position = target.position(invert_if(source_is_conjugated, irrep));
                position.expect("both spaces have the same irreps")
            })
            .collect()
    };
    Some(spaces().map(of_axis).collect())
}

/// Adds `factor · Σ a · b` to `target`, summed over the indices that `a` and `b` share, like
/// [`add_contraction`](crate::add_contraction) for tensors with symmetry blocks.
///
/// Every label has to be in exactly two of the three tensors.
///
/// # Complex functions
///
/// In a sum over functions with complex conjugates, such as those of [`Irrep::axial`], a function
/// in `a` meets its conjugate in `b`: a value of the index in `a` belongs to the value of `b` with
/// the [inverse](Irrep::inverse) irrep and the same number within this irrep. So the functions of `m`
/// and of `−m` have to be in the same order.
///
/// If the irreps of the shared indices are not in the same order in all tensors, these must not
/// change if every function is replaced by its conjugate, i.e. the elements for the irreps `g₁, g₂,
/// …` and for their inverses are equal, which is not checked. This is so for real integrals and
/// amplitudes if conjugate orbitals have the same coefficients. For real functions it says nothing,
/// because they are their own conjugates.
///
/// Orbitals `m` and `−m` with different coefficients are not conjugate to each other. The spaces of
/// an index then have to be equal in a factor and in `target`, and [inverse](IndexSpace::inverse) to
/// each other in the two factors, also in the order of the irreps. A factor that has the conjugates
/// in all of its indices is used by [`LabelledBlocks::conjugated_if`].
///
/// # Method
///
/// The sum is one product of matrices for each irrep of the summed indices together. It is computed
/// directly on the elements of a tensor if its division into rows and columns is that into summed
/// and other indices, and each of the two groups has its indices in the same order in both tensors
/// where it occurs. Otherwise a copy in a suitable order is made. Among the possible orders, the
/// one with the fewest copied elements is taken.
///
/// For a group of several indices the order of their irreps matters too: a pair of functions and
/// the pair of their conjugates must have the same position in the two factors. Tensors whose rows
/// have the spaces of the functions and whose columns have the [inverse](IndexSpace::inverse) ones, or
/// the other way round, always fit together.
///
/// A sum over one index of a tensor whose rows and columns are pairs therefore needs a copy if more
/// than two of its indices have several irreps. With fewer, the elements can be in the same order
/// for both divisions, and are then used directly.
///
/// The matrix products of all irreps together are divided among `threads`, and large blocks of the
/// copies too. The results for different numbers of threads may differ by rounding errors, see
/// [`add_products`].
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
/// other irreps or numbers of values in `a` or `b`, or if those of a summed index are not inverse
/// to each other. The order of the irreps in an [`IndexSpace`] may differ.
///
/// # Examples
///
/// ```
/// use qc_parallel::Threads;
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
///     &Threads::serial(),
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
    threads: &Threads,
) -> Result<(), MemoryError> {
    let pairs = [
        (
            (a.layout, a.axes.as_slice()),
            (b.layout, b.axes.as_slice()),
            a.conjugated == b.conjugated,
        ),
        ((a.layout, &a.axes), (target.layout, &target.axes), a.conjugated),
        ((b.layout, &b.axes), (target.layout, &target.axes), b.conjugated),
    ];
    // This is always so for real functions, where the comparison would take a noticeable part of
    // the time of a small contraction.
    let fit_as_stored = pairs
        .iter()
        .all(|&(first, second, inverted)| shared_spaces(first, second).all(|(_, x, y)| x.has_same_order(y, inverted)));
    let shared =
        (!fit_as_stored).then(|| pairs.map(|(first, second, inverted)| SharedIndices::new(first, second, inverted)));
    let sizes = [a.values.len(), b.values.len(), target.values.len()];
    let usage = |product: &MatrixProduct| {
        let MatrixProduct {
            swapped,
            rows,
            summed,
            columns,
        } = product;
        let is_matrix = |tensor: &LabelledBlocks<'_>, rows: &[Axis], columns: &[Axis]| {
            is_divided(tensor.layout, &tensor.axes, rows, columns) || is_divided(tensor.layout, &tensor.axes, columns, rows)
        };
        let (a_group, b_group) = if *swapped { (columns, rows) } else { (rows, columns) };
        let fits = [
            is_matrix(&a, a_group, summed),
            is_matrix(&b, summed, b_group),
            // The transpose of the target is covered by swapping the operands.
            is_divided(target.layout, &target.axes, rows, columns),
        ];
        match &shared {
            Some(shared) => Usage::cheapest(fits, sizes, shared),
            None => Usage(fits.map(|fits| if fits { Use::Direct } else { Use::Copied })),
        }
    };
    let product = MatrixProduct::cheapest(&target.axes, &a.axes, &b.axes, |product| usage(product).n_copied(sizes));
    let [a_use, b_use, target_use] = usage(&product).0;
    let MatrixProduct {
        swapped,
        rows,
        summed,
        columns,
    } = &product;
    let (left, right) = if *swapped { (b, a) } else { (a, b) };
    let (left_use, right_use) = if *swapped { (b_use, a_use) } else { (a_use, b_use) };

    // The spaces of a group in one of the two tensors that have it, in a copy of the other one. If
    // both are copied, either will do.
    let of_left = |group, inverted| spaces(left.layout, &left.axes, group, inverted != left.conjugated);
    let of_right = |group, inverted| spaces(right.layout, &right.axes, group, inverted != right.conjugated);
    let of_target = |group, inverted| spaces(target.layout, &target.axes, group, inverted);
    let copied_left = (left_use == Use::Copied).then(|| {
        let rows = match target_use.conjugated() {
            Some(conjugated) => of_target(rows, conjugated),
            None => of_left(rows, false),
        };
        // The right factor has the conjugate functions.
        let summed = match right_use.conjugated() {
            Some(conjugated) => of_right(summed, !conjugated),
            None => of_left(summed, false),
        };
        Layout::new(rows, summed)
    });
    let copied_right = (right_use == Use::Copied).then(|| {
        let summed = of_left(summed, !left_use.conjugated().unwrap_or(false));
        let columns = match target_use.conjugated() {
            Some(conjugated) => of_target(columns, conjugated),
            None => of_right(columns, false),
        };
        Layout::new(summed, columns)
    });
    let copied_target = (target_use == Use::Copied).then(|| {
        Layout::new(
            of_left(rows, left_use.conjugated().unwrap_or(false)),
            of_right(columns, right_use.conjugated().unwrap_or(false)),
        )
    });

    let operand = |tensor, tensor_use: Use, copy: Option<Layout>, rows: &[Axis], columns: &[Axis]| match copy {
        Some(layout) => Operand::copied(tensor, layout, [rows, columns].concat(), budget, threads),
        None => Ok(Operand::direct(tensor, tensor_use == Use::Conjugated, rows, columns)),
    };
    let left = operand(left, left_use, copied_left, rows, summed)?;
    let right = operand(right, right_use, copied_right, summed, columns)?;
    let add_to = |values: &mut [f64], layout: &Layout, factor: f64| {
        let mut rest = values;
        let products = layout.matrices().iter().filter_map(|matrix| {
            // The matrices are stored one after the other.
            let values = rest
                .split_off_mut(..matrix.range().len())
                .expect("the tensor has all matrices");
            let irrep = invert_if(target_use == Use::Conjugated, matrix.irrep);
            // Without values of the summed indices for this irrep there is nothing to add.
            Some(Product {
                target: MatrixMut::from_column_major_slice(values, matrix.n_rows, matrix.n_columns),
                a: left.matrix(irrep)?,
                b: right.matrix(irrep)?,
            })
        });
        add_products(factor, products, threads);
    };
    if let Some(layout) = copied_target {
        let (mut values, _reservation) = budget.filled_vec(layout.len(), 0.0, COPY)?;
        add_to(&mut values, &layout, 1.0);
        let source = LabelledBlocks {
            values: &values,
            layout: &layout,
            axes: [rows.as_slice(), columns].concat(),
            conjugated: false,
        };
        add_reordered(target, factor, source, threads);
    } else {
        add_to(target.values, &divided(target.layout, &target.axes, rows, columns), factor);
    }
    Ok(())
}

/// How the elements of a tensor are used in a contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Use {
    /// As they are stored.
    Direct,
    /// As they are stored, but each as the equal element for the conjugates of all functions.
    Conjugated,
    /// In a copy with another order.
    Copied,
}

impl Use {
    /// Returns whether the elements are taken for the conjugate functions, or `None` for a copy.
    fn conjugated(self) -> Option<bool> {
        (self != Self::Copied).then_some(self == Self::Conjugated)
    }
}

/// How the two factors `a` and `b` and the target of a contraction are used, in this order.
#[derive(Clone, Copy, Debug)]
struct Usage([Use; 3]);

impl Usage {
    /// Returns the usage that copies the fewest elements, for tensors with the given numbers of
    /// elements.
    ///
    /// `fits` tells which tensors have their indices in the order of the matrix product. `shared`
    /// are the indices of `a` and `b`, of `a` and the target, and of `b` and the target.
    fn cheapest(fits: [bool; 3], sizes: [usize; 3], shared: &[SharedIndices; 3]) -> Self {
        const ALL: &[Use] = &[Use::Direct, Use::Conjugated, Use::Copied];
        let options = |fits: bool| if fits { ALL } else { &ALL[2..] }.iter().copied();
        let mut cheapest: Option<(usize, Self)> = None;
        for a in options(fits[0]) {
            // Conjugating all three tensors changes nothing.
            if a == Use::Conjugated {
                continue;
            }
            for b in options(fits[1]) {
                for target in options(fits[2]) {
                    let usage = Self([a, b, target]);
                    let cost = usage.n_copied(sizes);
                    if cheapest.is_none_or(|(lowest, _)| cost < lowest) && usage.is_possible(shared) {
                        cheapest = Some((cost, usage));
                    }
                }
            }
        }
        cheapest.expect("copies of all tensors are always possible").1
    }

    fn is_possible(self, shared: &[SharedIndices; 3]) -> bool {
        let Self([a, b, target]) = self;
        [(a, b), (a, target), (b, target)]
            .into_iter()
            .zip(shared)
            .all(|((first, second), shared)| {
                let conjugated = usize::from((first == Use::Conjugated) != (second == Use::Conjugated));
                if first == Use::Copied || second == Use::Copied {
                    shared.same_irreps[conjugated]
                } else {
                    shared.same_order[conjugated]
                }
            })
    }

    fn n_copied(self, sizes: [usize; 3]) -> usize {
        let copied = self.0.into_iter().zip(sizes).filter(|&(tensor, _)| tensor == Use::Copied);
        copied.map(|(_, size)| size).sum()
    }
}

/// Whether the values of the indices that two tensors share are the same functions, or conjugate to
/// each other for summed indices.
///
/// Both arrays have this for the tensors as they are, and for one of them with all functions
/// replaced by their conjugates.
#[derive(Clone, Copy, Debug)]
struct SharedIndices {
    /// Whether the irreps are the same.
    same_irreps: [bool; 2],
    /// Whether also the values of all indices together have the same order for each product of
    /// their irreps, if the indices have the same order.
    same_order: [bool; 2],
}

impl SharedIndices {
    /// Compares the indices that both tensors have, given by their layouts and axes. The irreps of
    /// the second one are taken as their inverses if `inverted`, as for a summed index.
    ///
    /// # Panics
    ///
    /// Panics if the irreps are not the same for the tensors as they are.
    fn new(first: (&Layout, &[Axis]), second: (&Layout, &[Axis]), inverted: bool) -> Self {
        let common: Vec<(&Axis, &IndexSpace, &IndexSpace)> = shared_spaces(first, second).collect();
        for &(axis, first, second) in &common {
            check_irreps(axis, first.has_same_irreps(second, inverted));
        }
        let all = |compare: fn(&IndexSpace, &IndexSpace, bool) -> bool| {
            [inverted, !inverted].map(|inverted| common.iter().all(|&(_, first, second)| compare(first, second, inverted)))
        };
        let same_irreps = all(IndexSpace::has_same_irreps);
        // If only one index has several irreps, each product comes from one of them.
        let several = common.iter().filter(|(_, first, _)| first.blocks().len() > 1).count();
        Self {
            same_irreps,
            same_order: if several > 1 {
                all(IndexSpace::has_same_order)
            } else {
                same_irreps
            },
        }
    }
}

/// Returns the indices that two tensors share, given by their layouts and axes, with the spaces in
/// both.
fn shared_spaces<'a>(
    first: (&'a Layout, &'a [Axis]),
    second: (&'a Layout, &'a [Axis]),
) -> impl Iterator<Item = (&'a Axis, &'a IndexSpace, &'a IndexSpace)> {
    first.1.iter().zip(first.0.spaces()).filter_map(move |(axis, space)| {
        let position = second.1.iter().position(|other| other == axis)?;
        Some((axis, space, second.0.spaces().nth(position)?))
    })
}

/// Panics unless the index `axis` has `same_irreps` in two tensors.
fn check_irreps(axis: &Axis, same_irreps: bool) {
    assert!(same_irreps, "the index {:?} has different irreps", axis.label);
}

fn position(axes: &[Axis], axis: &Axis) -> usize {
    axes.iter().position(|other| other == axis).expect("the tensor has the index")
}

/// Returns the space of the index `axis` of a tensor with the indices `axes`.
fn space<'a>(layout: &'a Layout, axes: &[Axis], axis: &Axis) -> &'a IndexSpace {
    layout.spaces().nth(position(axes, axis)).expect("each index has a space")
}

/// Returns the spaces of the indices `group` of a tensor with the indices `axes`, or those of the
/// conjugate functions if `inverted`.
fn spaces(layout: &Layout, axes: &[Axis], group: &[Axis], inverted: bool) -> Vec<IndexSpace> {
    let of_axis = |axis| {
        let space = space(layout, axes, axis);
        if inverted { space.inverse() } else { space.clone() }
    };
    group.iter().map(of_axis).collect()
}

/// Returns the layout with the given rows and columns, for the spaces of a tensor with the layout
/// `layout` and the indices `axes`.
///
/// It is `layout` itself if it has these rows and columns already.
fn divided<'a>(layout: &'a Layout, axes: &[Axis], rows: &[Axis], columns: &[Axis]) -> Cow<'a, Layout> {
    if axes.iter().eq(rows.iter().chain(columns)) && layout.n_row_indices() == rows.len() {
        return Cow::Borrowed(layout);
    }
    let [rows, columns] = [rows, columns].map(|group| spaces(layout, axes, group, false));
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
    /// Whether the elements are taken for the conjugates of all functions.
    conjugated: bool,
}

impl<'a> Operand<'a> {
    /// Returns `tensor` with the given indices as rows and columns, which must be a division of its
    /// indices or the transpose of one. If `conjugated`, its elements are taken for the conjugates
    /// of all its functions.
    fn direct(tensor: LabelledBlocks<'a>, conjugated: bool, rows: &[Axis], columns: &[Axis]) -> Self {
        let conjugated = conjugated != tensor.conjugated;
        let transposed = !is_divided(tensor.layout, &tensor.axes, rows, columns);
        let (first, second) = if transposed { (columns, rows) } else { (rows, columns) };
        Self {
            values: Values::Borrowed(tensor.values),
            layout: divided(tensor.layout, &tensor.axes, first, second),
            transposed,
            conjugated,
        }
    }

    /// Returns a copy of `tensor` with the given layout and indices.
    fn copied(
        tensor: LabelledBlocks<'_>,
        layout: Layout,
        axes: Vec<Axis>,
        budget: &MemoryBudget,
        threads: &Threads,
    ) -> Result<Self, MemoryError> {
        let (mut values, reservation) = budget.filled_vec(layout.len(), 0.0, COPY)?;
        let copy = LabelledBlocksMut {
            values: &mut values,
            layout: &layout,
            axes,
        };
        add_reordered(copy, 1.0, tensor, threads);
        Ok(Self {
            values: Values::Copied {
                values,
                _reservation: reservation,
            },
            layout: Cow::Owned(layout),
            transposed: false,
            conjugated: false,
        })
    }

    /// Returns the matrix whose rows have the given irrep, or `None` if it has no elements.
    fn matrix(&self, irrep: Irrep) -> Option<MatrixRef<'_>> {
        // The irreps of a row and of a column with a non-zero element are inverse to each other.
        // So a transposed matrix has the inverse irrep, and so has one for the conjugate functions.
        let stored = self.layout.matrix(invert_if(self.transposed != self.conjugated, irrep))?;
        let values = &self.values.as_slice()[stored.range()];
        let matrix = MatrixRef::from_column_major_slice(values, stored.n_rows, stored.n_columns);
        Some(if self.transposed { matrix.transpose() } else { matrix })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use std::collections::BTreeMap;

    use qc_symmetry::Parity;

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

    #[test]
    fn test_threads() {
        // One large block, several of them, and some large and some small ones. The elements are
        // small integers, so the results are the same for any division.
        for dims in [&[20][..], &[12, 9], &[14, 1, 6, 0]] {
            let all: Vec<(char, IndexSpace)> = "ijabef".chars().map(|label| (label, space(dims))).collect();
            let (a, b) = (block_tensor(1, "ijef", 2, &all), block_tensor(2, "eabf", 2, &all));
            let run = |threads: &Threads| {
                let mut sum = block_tensor(3, "iajb", 2, &all);
                let budget = MemoryBudget::unlimited();
                let (a, b) = (a.labelled("ijef"), b.labelled("eabf"));
                add_block_contraction(sum.labelled_mut("iajb"), -2.0, a, b, &budget, threads).unwrap();
                let mut copy = block_tensor(4, "abij", 2, &all);
                add_block_permuted(copy.labelled_mut("abij"), 3.0, sum.labelled("iajb"), threads);
                [sum, copy].map(|tensor| tensor.as_slice().to_vec())
            };
            let expected = run(&Threads::serial());
            for n_threads in [2, 3, 7] {
                let threads = Threads::new(NonZeroUsize::new(n_threads).unwrap()).unwrap();
                assert!(run(&threads) == expected, "{dims:?}, {n_threads} threads");
            }
        }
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
                        &Threads::serial(),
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
                    &Threads::serial(),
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
                        add_block_permuted(
                            target.labelled_mut(&labels),
                            -2.0,
                            source.labelled("ijab"),
                            &Threads::serial(),
                        );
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
            &Threads::serial(),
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
                &Threads::serial(),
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
                &Threads::serial(),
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
            &Threads::serial(),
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
            &Threads::serial(),
        );
    }

    /// The irreps of functions with definite angular momentum about the axis of a molecule with an
    /// inversion centre. The first five are gerade.
    fn axial_irreps() -> Vec<Irrep> {
        let parities = [Parity::Gerade, Parity::Ungerade].into_iter();
        parities
            .flat_map(|parity| [0, 1, -1, 2, -2].map(|m| Irrep::axial(m, Some(parity))))
            .collect()
    }

    /// Returns a space with the given number of values for each of [`axial_irreps`].
    fn axial_space(dims: &[usize]) -> IndexSpace {
        let irreps = axial_irreps().into_iter().zip(dims);
        let irreps: Vec<Irrep> = irreps.flat_map(|(irrep, &dim)| std::iter::repeat_n(irrep, dim)).collect();
        IndexSpace::from_irreps(&irreps)
    }

    /// An index with a value: its label, and the irrep of the function with its number within the
    /// irrep.
    type IndexValue = (char, Irrep, usize);

    fn values(label: char, space: &IndexSpace) -> Vec<IndexValue> {
        let irreps = space.blocks().iter();
        irreps
            .flat_map(|&(irrep, dim)| (0..dim).map(move |n| (label, irrep, n)))
            .collect()
    }

    /// Returns the element of an irregular tensor that doesn't change if all functions are replaced
    /// by their conjugates. It is a small integer, zero if it vanishes by symmetry, and doesn't
    /// depend on the order of the indices.
    fn axial_element(seed: usize, indices: &[IndexValue]) -> f64 {
        let product = indices
            .iter()
            .fold(Irrep::IDENTITY, |product, &(_, irrep, _)| product * irrep);
        if product != Irrep::IDENTITY {
            return 0.0;
        }
        let irreps = axial_irreps();
        let mut sorted = indices.to_vec();
        sorted.sort_unstable_by_key(|&(label, ..)| label);
        let hash = |inverted| {
            let hash = sorted.iter().fold(seed, |hash, &(_, irrep, n)| {
                let irrep = invert_if(inverted, irrep);
                let index = 10 * n + irreps.iter().position(|&other| other == irrep).unwrap();
                (hash * 31 + index * index + 7 * index + 3) % 1009
            });
            (hash % 19) as f64 - 9.0
        };
        hash(false) + hash(true)
    }

    /// Returns the tensor of [`axial_element`] with the first `n_rows` indices as rows.
    fn axial_tensor(seed: usize, labels: &str, n_rows: usize, spaces: &[IndexSpace]) -> BlockTensor {
        let (rows, columns) = spaces.split_at(n_rows);
        let mut tensor = BlockTensor::zeros(rows, columns, &MemoryBudget::unlimited(), "test").unwrap();
        let all: Vec<Vec<IndexValue>> = labels
            .chars()
            .zip(spaces)
            .map(|(label, space)| values(label, space))
            .collect();
        for_each_element(&mut tensor, [rows, columns], |indices, value| {
            let indices: Vec<IndexValue> = indices.iter().zip(&all).map(|(&i, values)| values[i]).collect();
            *value = axial_element(seed, &indices);
        });
        tensor
    }

    /// Returns `spaces` with the irreps of some indices in the order of the inverse space, in one
    /// of three ways: for none, for the columns, and for every other index.
    fn reordered(spaces: &[IndexSpace], n_rows: usize, way: usize) -> Vec<IndexSpace> {
        let reorder = |(axis, space): (usize, &IndexSpace)| {
            let inverse = space.inverse();
            let is_inverse = [false, axis >= n_rows, axis % 2 == 0][way];
            // Only the order may change, not the functions.
            if is_inverse && inverse.has_same_irreps(space, false) {
                inverse
            } else {
                space.clone()
            }
        };
        spaces.iter().enumerate().map(reorder).collect()
    }

    /// Compares contractions of tensors over complex functions with direct sums, for all orders of
    /// the indices and different orders of the irreps. The summed indices have the inverse spaces
    /// of `all` in `b`.
    fn check_axial([target, a, b]: [&str; 3], n_rows: [usize; 3], all: &Spaces) {
        let spaces_of = |labels: &str, inverted: &str| -> Vec<IndexSpace> {
            let spaces = labels.chars().zip(of_labels(labels, all));
            spaces
                .map(|(label, space)| if inverted.contains(label) { space.inverse() } else { space })
                .collect()
        };
        let summed: String = a.chars().filter(|&label| b.contains(label)).collect();
        let combinations = |labels: &str| -> Vec<Vec<IndexValue>> {
            labels.chars().fold(vec![vec![]], |combinations, label| {
                let values = values(label, &of_labels(&label.to_string(), all)[0]);
                let with = |others: Vec<IndexValue>| {
                    values
                        .iter()
                        .map(move |&value| [others.as_slice(), &[value]].concat())
                        .collect::<Vec<_>>()
                };
                combinations.into_iter().flat_map(with).collect()
            })
        };
        let of_tensor = |labels: &str, indices: &[IndexValue]| -> Vec<IndexValue> {
            indices
                .iter()
                .filter(|(label, ..)| labels.contains(*label))
                .copied()
                .collect()
        };
        let sums = combinations(&summed);
        let mut expected: BTreeMap<Vec<IndexValue>, f64> = BTreeMap::new();
        for mut indices in combinations(target) {
            let (of_a, of_b) = (of_tensor(a, &indices), of_tensor(b, &indices));
            let terms = sums.iter().map(|sum| {
                let conjugates: Vec<IndexValue> = sum.iter().map(|&(label, irrep, n)| (label, irrep.inverse(), n)).collect();
                axial_element(1, &[of_a.as_slice(), sum].concat())
                    * axial_element(2, &[of_b.as_slice(), &conjugates].concat())
            });
            let value = axial_element(3, &indices) - 2.0 * terms.sum::<f64>();
            indices.sort_unstable();
            expected.insert(indices, value);
        }

        let tensors = |seed, labels: &str, n_rows, inverted: &str| -> Vec<(String, BlockTensor)> {
            let orders = permutations(labels).into_iter();
            orders
                .flat_map(|labels| {
                    let spaces = spaces_of(&labels, inverted);
                    [0, 1, 2].map(|way| {
                        let spaces = reordered(&spaces, n_rows, way);
                        (labels.clone(), axial_tensor(seed, &labels, n_rows, &spaces))
                    })
                })
                .collect()
        };
        let a_tensors = tensors(1, a, n_rows[1], "");
        let b_tensors = tensors(2, b, n_rows[2], &summed);
        let targets = tensors(3, target, n_rows[0], "").into_iter().map(|(labels, start)| {
            let spaces: Vec<IndexSpace> = start.spaces().cloned().collect();
            let of_labels: Vec<Vec<IndexValue>> = labels
                .chars()
                .zip(&spaces)
                .map(|(label, space)| values(label, space))
                .collect();
            let mut result = start.try_clone(&MemoryBudget::unlimited(), "test").unwrap();
            for_each_element(&mut result, [&spaces[..n_rows[0]], &spaces[n_rows[0]..]], |indices, value| {
                let mut indices: Vec<IndexValue> = indices.iter().zip(&of_labels).map(|(&i, values)| values[i]).collect();
                indices.sort_unstable();
                *value = expected[&indices];
            });
            (labels, start, result)
        });
        // Every pair of orders with one of the orders of the irreps.
        let mut way = 0;
        for (labels, start, expected) in targets {
            for a_orders in a_tensors.chunks(3) {
                for b_orders in b_tensors.chunks(3) {
                    way = (way + 1) % 9;
                    let ((a_labels, a), (b_labels, b)) = (&a_orders[way % 3], &b_orders[way / 3]);
                    let mut result = start.try_clone(&MemoryBudget::unlimited(), "test").unwrap();
                    add_block_contraction(
                        result.labelled_mut(&labels),
                        -2.0,
                        a.labelled(a_labels),
                        b.labelled(b_labels),
                        &MemoryBudget::unlimited(),
                        &Threads::serial(),
                    )
                    .unwrap();
                    assert!(
                        result.as_slice() == expected.as_slice(),
                        "{labels} = {a_labels} * {b_labels}, rows {n_rows:?}, {way}"
                    );
                }
            }
        }
    }

    /// Spaces with the same number of functions for `m` and `−m`.
    fn axial_spaces() -> Vec<(char, IndexSpace)> {
        let (occupied, empty) = (axial_space(&[1, 1, 1]), axial_space(&[2, 1, 1, 0, 0, 0, 1, 1]));
        let label = |label| (label, if "ijk".contains(label) { &occupied } else { &empty }.clone());
        "ijkabef".chars().map(label).collect()
    }

    #[test]
    fn test_axial_sums_over_pairs() {
        let all = axial_spaces();
        check_axial(["ijab", "ijef", "efab"], [2, 2, 2], &all);
        check_axial(["iajb", "iake", "kejb"], [2, 2, 2], &all);
    }

    #[test]
    fn test_axial_sums() {
        let all = axial_spaces();
        for (labels, n_rows) in [
            (["ij", "ie", "je"], [1, 1, 1]),
            (["ia", "ke", "ikae"], [1, 1, 2]),
            (["ijab", "ijae", "be"], [2, 2, 1]),
            (["ijab", "ijae", "be"], [1, 3, 0]),
            (["ab", "ijae", "ijbe"], [1, 3, 2]),
            (["ijab", "ia", "jb"], [2, 1, 1]),
            (["", "ijab", "ijab"], [0, 2, 2]),
        ] {
            check_axial(labels, n_rows, &all);
        }
    }

    #[test]
    fn test_axial_sums_without_conjugates() {
        // Only one function of a pair, as an open orbital, in a summed index and in the others.
        let mut all = axial_spaces();
        for (label, space) in &mut all {
            if "ik".contains(*label) {
                *space = axial_space(&[1, 2]);
            }
        }
        check_axial(["ia", "ke", "ikae"], [1, 1, 2], &all);
        check_axial(["ijab", "ikae", "kejb"], [2, 2, 2], &all);
    }

    #[test]
    fn test_axial_permutations() {
        let all = axial_spaces();
        let spaces = |labels: &str, n_rows, way| reordered(&of_labels(labels, &all), n_rows, way);
        for way in 0..3 {
            let source = axial_tensor(1, "ijab", 2, &spaces("ijab", 2, way));
            for labels in permutations("ijab") {
                for (n_rows, target_way) in (0..=4).flat_map(|n_rows| (0..3).map(move |way| (n_rows, way))) {
                    let spaces = spaces(&labels, n_rows, target_way);
                    let mut target = axial_tensor(2, &labels, n_rows, &spaces);
                    let added = axial_tensor(1, &labels, n_rows, &spaces);
                    let start = target.as_slice().iter().zip(added.as_slice());
                    let expected: Vec<f64> = start.map(|(x, y)| x - 2.0 * y).collect();
                    add_block_permuted(
                        target.labelled_mut(&labels),
                        -2.0,
                        source.labelled("ijab"),
                        &Threads::serial(),
                    );
                    assert!(target.as_slice() == expected, "{labels}, {n_rows}, {way} {target_way}");
                }
            }
        }
    }

    /// Returns the element of a tensor over functions of which none is the conjugate of another
    /// one, like [`axial_element`]. Each index also has whether it stands for a conjugate.
    fn element_without_partners(seed: usize, indices: &[(IndexValue, bool)]) -> f64 {
        let irreps = indices.iter().map(|&((_, irrep, _), conjugate)| invert_if(conjugate, irrep));
        if irreps.fold(Irrep::IDENTITY, |product, irrep| product * irrep) != Irrep::IDENTITY {
            return 0.0;
        }
        let irreps = axial_irreps();
        let mut sorted = indices.to_vec();
        sorted.sort_unstable_by_key(|&((label, ..), _)| label);
        // The same number for the conjugates of all functions, but not for other changes of `m`.
        let hash = |inverted| {
            let hash = sorted.iter().fold(seed, |hash, &((_, irrep, n), conjugate)| {
                let index = 20 * n + 2 * irreps.iter().position(|&other| other == irrep).unwrap();
                let index = index + usize::from(conjugate != inverted);
                (hash * 31 + index * index + 7 * index + 3) % 1009
            });
            (hash % 19) as f64 - 9.0
        };
        hash(false) + hash(true)
    }

    /// Returns the tensor of [`element_without_partners`], where the indices in `conjugates` stand
    /// for conjugates.
    fn tensor_without_partners(seed: usize, labels: &str, n_rows: usize, all: &Spaces, conjugates: &str) -> BlockTensor {
        let functions = of_labels(labels, all);
        let is_conjugate: Vec<bool> = labels.chars().map(|label| conjugates.contains(label)).collect();
        let spaces = functions.iter().zip(&is_conjugate);
        let spaces: Vec<IndexSpace> = spaces
            .map(|(space, &conjugate)| if conjugate { space.inverse() } else { space.clone() })
            .collect();
        let (rows, columns) = spaces.split_at(n_rows);
        let mut tensor = BlockTensor::zeros(rows, columns, &MemoryBudget::unlimited(), "test").unwrap();
        let values: Vec<Vec<IndexValue>> = labels.chars().zip(&functions).map(|(l, space)| values(l, space)).collect();
        for_each_element(&mut tensor, [rows, columns], |indices, value| {
            // A conjugate has the position of its function.
            let indices = indices.iter().zip(&values).zip(&is_conjugate);
            let indices: Vec<_> = indices.map(|((&i, values), &conjugate)| (values[i], conjugate)).collect();
            *value = element_without_partners(seed, &indices);
        });
        tensor
    }

    #[test]
    fn test_sums_without_conjugate_partners() {
        // As many functions with m as with −m, some of them alone.
        let (occupied, empty) = (axial_space(&[1, 1, 1]), axial_space(&[1, 2, 1, 0, 1]));
        let label = |label| (label, if "ijk".contains(label) { &occupied } else { &empty }.clone());
        let all: Vec<(char, IndexSpace)> = "ijkabef".chars().map(label).collect();
        let budget = MemoryBudget::unlimited();
        // With the indices of the target that stand for conjugates, those of `a` that are summed as
        // conjugates, and the numbers of row indices.
        for ([target, a, b], external, in_a, n_rows) in [
            (["ijab", "ijef", "efab"], "ab", "ef", [2, 2, 2]),
            (["iajb", "iake", "kejb"], "ab", "e", [2, 2, 2]),
            (["ia", "ke", "ikae"], "a", "k", [1, 1, 2]),
            (["ijab", "ijae", "be"], "ab", "", [2, 2, 1]),
            (["ijab", "ijae", "be"], "ab", "e", [1, 3, 0]),
            (["ijab", "ia", "jb"], "ab", "", [2, 1, 1]),
        ] {
            let summed: Vec<char> = a.chars().filter(|&label| b.contains(label)).collect();
            let in_b: String = summed.iter().filter(|label| !in_a.contains(**label)).collect();
            let sums = summed.iter().fold(vec![vec![]], |sums: Vec<Vec<IndexValue>>, &label| {
                let values = values(label, &of_labels(&label.to_string(), &all)[0]);
                let with = |sum: Vec<IndexValue>| {
                    let values = values.iter();
                    values
                        .map(move |&value| [sum.as_slice(), &[value]].concat())
                        .collect::<Vec<_>>()
                };
                sums.into_iter().flat_map(with).collect()
            });
            // Σ a · b for given values of the indices of the target.
            let direct_sum = |indices: &[IndexValue]| -> f64 {
                let factor = |seed, labels: &str, conjugates: &str, sum: &[IndexValue]| {
                    let indices = indices.iter().filter(|(label, ..)| labels.contains(*label));
                    let indices = indices.chain(sum).map(|&value| {
                        let is_conjugate = external.contains(value.0) || conjugates.contains(value.0);
                        (value, is_conjugate)
                    });
                    element_without_partners(seed, &indices.collect::<Vec<_>>())
                };
                sums.iter()
                    .map(|sum| factor(1, a, in_a, sum) * factor(2, b, &in_b, sum))
                    .sum()
            };
            // Each factor as it is and with the conjugates of all its functions.
            let factors = |seed, labels: &str, n_rows, conjugates: &str| -> Vec<(String, bool, BlockTensor)> {
                let conjugates: String = labels
                    .chars()
                    .filter(|&label| external.contains(label) || conjugates.contains(label))
                    .collect();
                let others: String = labels.chars().filter(|&label| !conjugates.contains(label)).collect();
                let orders = permutations(labels).into_iter();
                orders
                    .flat_map(|labels| {
                        [(false, &conjugates), (true, &others)].map(|(conjugated, conjugates)| {
                            let tensor = tensor_without_partners(seed, &labels, n_rows, &all, conjugates);
                            (labels.clone(), conjugated, tensor)
                        })
                    })
                    .collect()
            };
            let (a_tensors, b_tensors) = (factors(1, a, n_rows[1], in_a), factors(2, b, n_rows[2], &in_b));
            for labels in permutations(target) {
                let start = tensor_without_partners(3, &labels, n_rows[0], &all, external);
                let mut expected = start.try_clone(&budget, "test").unwrap();
                let spaces: Vec<IndexSpace> = start.spaces().cloned().collect();
                let functions = of_labels(&labels, &all);
                let values: Vec<Vec<IndexValue>> = labels
                    .chars()
                    .zip(&functions)
                    .map(|(label, space)| values(label, space))
                    .collect();
                for_each_element(
                    &mut expected,
                    [&spaces[..n_rows[0]], &spaces[n_rows[0]..]],
                    |indices, value| {
                        let indices: Vec<IndexValue> = indices.iter().zip(&values).map(|(&i, values)| values[i]).collect();
                        *value -= 2.0 * direct_sum(&indices);
                    },
                );
                for (a_labels, a_conjugated, a) in &a_tensors {
                    for (b_labels, b_conjugated, b) in &b_tensors {
                        let mut result = start.try_clone(&budget, "test").unwrap();
                        add_block_contraction(
                            result.labelled_mut(&labels),
                            -2.0,
                            a.labelled(a_labels).conjugated_if(*a_conjugated),
                            b.labelled(b_labels).conjugated_if(*b_conjugated),
                            &budget,
                            &Threads::serial(),
                        )
                        .unwrap();
                        assert!(
                            result.as_slice() == expected.as_slice(),
                            "{labels} = {a_labels} ({a_conjugated}) * {b_labels} ({b_conjugated}), rows {n_rows:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_permutations_of_conjugates() {
        let (occupied, empty) = (axial_space(&[1, 1, 1]), axial_space(&[1, 2, 1, 0, 1]));
        let label = |label| (label, if "ij".contains(label) { &occupied } else { &empty }.clone());
        let all: Vec<(char, IndexSpace)> = "ijab".chars().map(label).collect();
        let source = tensor_without_partners(1, "ijab", 2, &all, "ij");
        for labels in permutations("ijab") {
            for n_rows in 0..=4 {
                let mut target = tensor_without_partners(2, &labels, n_rows, &all, "ab");
                let added = tensor_without_partners(1, &labels, n_rows, &all, "ab");
                let start = target.as_slice().iter().zip(added.as_slice());
                let expected: Vec<f64> = start.map(|(x, y)| x - 2.0 * y).collect();
                add_block_permuted(
                    target.labelled_mut(&labels),
                    -2.0,
                    source.labelled("ijab").conjugated_if(true),
                    &Threads::serial(),
                );
                assert!(target.as_slice() == expected, "{labels}, {n_rows}");
            }
        }
    }

    #[test]
    fn test_no_copies_with_inverse_columns() {
        // A copy is needed only if rows and columns have their irreps in the same order.
        let all = axial_spaces();
        for (way, budget, fits) in [(1, 0, true), (0, 0, false), (0, usize::MAX, true)] {
            for [target, a, b] in [
                ["ijab", "ijef", "efab"],
                ["ijab", "efij", "efab"],
                ["ijab", "ijef", "abef"],
                ["abij", "ijef", "efab"],
                ["iajb", "iake", "kejb"],
                ["iajb", "keia", "jbke"],
            ] {
                let [mut target_tensor, a_tensor, b_tensor] =
                    [target, a, b].map(|labels| axial_tensor(1, labels, 2, &reordered(&of_labels(labels, &all), 2, way)));
                let result = add_block_contraction(
                    target_tensor.labelled_mut(target),
                    1.0,
                    a_tensor.labelled(a),
                    b_tensor.labelled(b),
                    &MemoryBudget::new(budget),
                    &Threads::serial(),
                );
                assert_eq!(result.is_ok(), fits, "{target} = {a} * {b}, {way}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "the index 'e' has different irreps")]
    fn test_summed_index_without_conjugates_panics() {
        // m = 1 in both factors, where one of them needs m = −1.
        let space = [axial_space(&[1, 1])];
        let tensor = || BlockTensor::zeros(&space, &[space[0].inverse()], &MemoryBudget::unlimited(), "test").unwrap();
        let _ = add_block_contraction(
            tensor().labelled_mut("ij"),
            1.0,
            tensor().labelled("ei"),
            tensor().labelled("ej"),
            &MemoryBudget::unlimited(),
            &Threads::serial(),
        );
    }
}
