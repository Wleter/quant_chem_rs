//! Contractions of two tensors as matrix products.

use qc_matrix::{
    MatrixMut,
    MatrixRef,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::labelled::{
    Axis,
    n_elements,
};
use crate::{
    Labelled,
    LabelledMut,
    add_permuted,
};

/// Adds `factor · Σ a · b` to `target`, summed over the indices that `a` and `b` share.
///
/// Every label has to be in exactly two of the three tensors. Those of `a` and `b` are summed over,
/// the others are the indices of `target`. With the labels `"ijab"` for `target`, `"ijef"` for `a`
/// and `"abef"` for `b` this is `T_ijab += factor · Σ_ef A_ijef B_abef`. Without a common index it
/// is a product of all elements with each other, and with a `target` without indices a scalar
/// product.
///
/// # Method
///
/// The sum is a product of two matrices, whose rows and columns are groups of indices. It is
/// computed directly on the elements of a tensor if its indices are already in the order of such a
/// matrix or of its transpose, i.e. the two groups are not interleaved, and each has its indices in
/// the same order in both tensors where it occurs. Otherwise a copy in a suitable order is made.
/// Among the possible orders, the one with the fewest copied elements is taken. The product takes
/// `2 n_target n_sum` operations, with the numbers of elements of `target` and of terms of the sum.
///
/// If one tensor is much larger than the others, the contraction is fastest with the summed indices
/// of that tensor first, because its elements are then read in the order in which they are stored.
/// Where the tensor is symmetric, the labels can be chosen so: `B_abef = B_efab` can be passed as
/// `"efab"`.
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
/// Panics if a label is in only one or in all three of the tensors, or if an index has different
/// dimensions in two of them.
///
/// # Examples
///
/// ```
/// use qc_tensor::{
///     Labelled,
///     LabelledMut,
///     add_contraction,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// let budget = MemoryBudget::unlimited();
/// let a = [1.0, 2.0, 3.0, 4.0]; // the matrix [[1, 3], [2, 4]]
/// let b = [1.0, 10.0];
///
/// // t_i = Σ_e a_ie b_e
/// let mut t = [0.0; 2];
/// add_contraction(
///     LabelledMut::new(&mut t, &[2], "i"),
///     1.0,
///     Labelled::new(&a, &[2, 2], "ie"),
///     Labelled::new(&b, &[2], "e"),
///     &budget,
/// )?;
/// assert_eq!(t, [31.0, 42.0]);
/// # Ok::<(), qc_utils::memory::MemoryError>(())
/// ```
pub fn add_contraction(
    target: LabelledMut<'_>,
    factor: f64,
    a: Labelled<'_>,
    b: Labelled<'_>,
    budget: &MemoryBudget,
) -> Result<(), MemoryError> {
    let product = MatrixProduct::cheapest(&target.axes, &a.axes, &b.axes, |product| {
        let (left, right) = if product.swapped { (&b, &a) } else { (&a, &b) };
        let copied = |values: &[f64], usable: bool| if usable { 0 } else { values.len() };
        copied(left.values, is_matrix(&left.axes, &product.rows, &product.summed))
            + copied(right.values, is_matrix(&right.axes, &product.summed, &product.columns))
            // The transpose of the target is covered by swapping the operands.
            + copied(target.values, target.axes == [product.rows.as_slice(), &product.columns].concat())
    });
    if target.values.is_empty() || a.values.is_empty() || b.values.is_empty() {
        return Ok(());
    }
    let MatrixProduct {
        swapped,
        rows,
        summed,
        columns,
    } = &product;
    let (left, right) = if *swapped { (b, a) } else { (a, b) };
    let left = Operand::new(left, rows, summed, budget)?;
    let right = Operand::new(right, summed, columns, budget)?;
    let (n_rows, n_columns) = (n_elements(rows), n_elements(columns));

    let axes = [rows.as_slice(), columns].concat();
    if target.axes == axes {
        MatrixMut::from_column_major_slice(target.values, n_rows, n_columns).add_product(
            factor,
            left.matrix(),
            right.matrix(),
        );
    } else {
        let (mut values, _reservation) = budget.filled_vec(n_rows * n_columns, 0.0, COPY)?;
        MatrixMut::from_column_major_slice(&mut values, n_rows, n_columns).add_product(1.0, left.matrix(), right.matrix());
        add_permuted(target, factor, Labelled { values: &values, axes });
    }
    Ok(())
}

/// What the memory of copies is used for, in errors.
pub(crate) const COPY: &str = "reordered tensor of a contraction";

/// A contraction written as the matrix product `target[rows, columns] = Σ left[rows, summed]
/// right[summed, columns]`.
#[derive(Debug)]
pub(crate) struct MatrixProduct {
    /// Whether `left` is the second operand of the contraction, and `right` the first one.
    pub(crate) swapped: bool,
    pub(crate) rows: Vec<Axis>,
    pub(crate) summed: Vec<Axis>,
    pub(crate) columns: Vec<Axis>,
}

impl MatrixProduct {
    /// Returns the product that copies the fewest elements, whose number is given by `n_copied`.
    ///
    /// Within each group of indices, only the orders in the two tensors that have them can save a
    /// copy.
    ///
    /// # Panics
    ///
    /// Panics unless every index is in exactly two of the tensors, with the same dimension.
    pub(crate) fn cheapest(target: &[Axis], a: &[Axis], b: &[Axis], n_copied: impl Fn(&Self) -> usize) -> Self {
        check_labels(target, a, b);
        let mut cheapest: Option<(usize, Self)> = None;
        for (swapped, left, right) in [(false, a, b), (true, b, a)] {
            for rows in common_orders(left, target) {
                for summed in common_orders(left, right) {
                    for columns in common_orders(right, target) {
                        let product = Self {
                            swapped,
                            rows: rows.clone(),
                            summed: summed.clone(),
                            columns,
                        };
                        let cost = n_copied(&product);
                        if cheapest.as_ref().is_none_or(|&(lowest, _)| cost < lowest) {
                            cheapest = Some((cost, product));
                        }
                    }
                }
            }
        }
        cheapest.expect("there is always a product with copies of all tensors").1
    }
}

/// Panics unless every index is in exactly two of the tensors, with the same dimension.
fn check_labels(target: &[Axis], a: &[Axis], b: &[Axis]) {
    for axis in target.iter().chain(a).chain(b) {
        let same_label: Vec<&Axis> = [target, a, b]
            .into_iter()
            .flatten()
            .filter(|other| other.label == axis.label)
            .collect();
        assert_eq!(
            same_label.len(),
            2,
            "the label {:?} must be in exactly two of the three tensors",
            axis.label
        );
        assert_eq!(
            same_label[0].dim, same_label[1].dim,
            "the index {:?} has different dimensions",
            axis.label
        );
    }
}

/// Returns the axes that both tensors have, in the order of `first` and, if it is another one, in
/// that of `second`.
fn common_orders(first: &[Axis], second: &[Axis]) -> Vec<Vec<Axis>> {
    let common = |axes: &[Axis], others: &[Axis]| -> Vec<Axis> {
        axes.iter().filter(|axis| others.contains(axis)).copied().collect()
    };
    let mut orders = vec![common(first, second), common(second, first)];
    orders.dedup();
    orders
}

/// Returns whether a tensor with the indices `axes` is a matrix with the given `rows` and
/// `columns`, or the transpose of one.
fn is_matrix(axes: &[Axis], rows: &[Axis], columns: &[Axis]) -> bool {
    *axes == [rows, columns].concat() || *axes == [columns, rows].concat()
}

/// A tensor as a factor of a matrix product.
#[derive(Debug)]
struct Operand<'a> {
    values: Values<'a>,
    n_rows: usize,
    n_columns: usize,
    /// Whether the elements are stored row by row.
    transposed: bool,
}

/// The elements of a factor, copied if they were in another order.
#[derive(Debug)]
pub(crate) enum Values<'a> {
    Borrowed(&'a [f64]),
    Copied {
        values: Vec<f64>,
        /// The share of the budget held by `values`.
        _reservation: MemoryReservation,
    },
}

impl Values<'_> {
    pub(crate) fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(values) => values,
            Self::Copied { values, .. } => values,
        }
    }
}

impl<'a> Operand<'a> {
    /// Returns `tensor` as a matrix with the given indices as rows and columns, copied only if its
    /// elements are in another order.
    fn new(tensor: Labelled<'a>, rows: &[Axis], columns: &[Axis], budget: &MemoryBudget) -> Result<Self, MemoryError> {
        let axes = [rows, columns].concat();
        let direct = tensor.axes == axes;
        let transposed = !direct && is_matrix(&tensor.axes, rows, columns);
        let values = if direct || transposed {
            Values::Borrowed(tensor.values)
        } else {
            let (mut values, reservation) = budget.filled_vec(tensor.values.len(), 0.0, COPY)?;
            let copy = LabelledMut {
                values: &mut values,
                axes,
            };
            add_permuted(copy, 1.0, tensor);
            Values::Copied {
                values,
                _reservation: reservation,
            }
        };
        Ok(Self {
            values,
            n_rows: n_elements(rows),
            n_columns: n_elements(columns),
            transposed,
        })
    }

    fn matrix(&self) -> MatrixRef<'_> {
        let values = self.values.as_slice();
        if self.transposed {
            MatrixRef::from_row_major_slice(values, self.n_rows, self.n_columns)
        } else {
            MatrixRef::from_column_major_slice(values, self.n_rows, self.n_columns)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::permutation::tests::{
        permutations,
        tensor,
    };

    /// Different dimensions, so that exchanged indices can't go unnoticed.
    const DIMS: [(char, usize); 8] = [('i', 2), ('j', 3), ('m', 4), ('n', 1), ('a', 5), ('b', 3), ('e', 2), ('f', 4)];

    /// Small integers without any symmetry between the indices, so that all sums are exact.
    fn element(seed: usize, indices: &[usize]) -> f64 {
        let hash = indices
            .iter()
            .fold(seed, |hash, index| (hash * 31 + index * index + 7 * index + 3) % 1009);
        (hash % 19) as f64 - 9.0
    }

    /// Compares all orders of the indices of all three tensors with a sum over all indices.
    fn check_all_orders(target: &str, a: &str, b: &str) {
        let a_element = |x: &[usize]| element(1, x);
        let b_element = |x: &[usize]| element(2, x);
        // The elements depend on the values of the indices of their own tensor only, the others are
        // 0.
        let restrict = |labels: &str, x: &[usize]| -> Vec<usize> {
            let used = DIMS
                .iter()
                .zip(x)
                .map(|(&(label, _), &x)| if labels.contains(label) { x } else { 0 });
            used.collect()
        };
        let summed: String = a.chars().filter(|&label| b.contains(label)).collect();
        let sum = |x: &[usize]| -> f64 {
            let term = |s: &[usize]| {
                let all: Vec<usize> = x.iter().zip(s).map(|(x, s)| x + s).collect();
                a_element(&restrict(a, &all)) * b_element(&restrict(b, &all))
            };
            tensor(&summed, &DIMS, term).1.iter().sum()
        };
        let (reference_dims, reference) = tensor(target, &DIMS, sum);

        let tensors = |labels: &str, element: &dyn Fn(&[usize]) -> f64| -> Vec<(String, Vec<usize>, Vec<f64>)> {
            let orders = permutations(labels).into_iter();
            orders
                .map(|labels| {
                    let (dims, values) = tensor(&labels, &DIMS, element);
                    (labels, dims, values)
                })
                .collect()
        };
        let (a_orders, b_orders) = (tensors(a, &a_element), tensors(b, &b_element));
        for labels in permutations(target) {
            let mut expected = vec![1.0; reference.len()];
            let (dims, _) = tensor(&labels, &DIMS, |_| 0.0);
            add_permuted(
                LabelledMut::new(&mut expected, &dims, &labels),
                -2.0,
                Labelled::new(&reference, &reference_dims, target),
            );
            for (a_labels, a_dims, a_values) in &a_orders {
                for (b_labels, b_dims, b_values) in &b_orders {
                    let mut result = vec![1.0; reference.len()];
                    add_contraction(
                        LabelledMut::new(&mut result, &dims, &labels),
                        -2.0,
                        Labelled::new(a_values, a_dims, a_labels),
                        Labelled::new(b_values, b_dims, b_labels),
                        &MemoryBudget::unlimited(),
                    )
                    .unwrap();
                    assert!(result == expected, "{labels} = {a_labels} * {b_labels}");
                }
            }
        }
    }

    #[test]
    fn test_all_orders() {
        // Sums over one, two and three indices, over none, and over all.
        for [target, a, b] in [
            ["ijab", "ijef", "abef"],
            ["ijab", "imae", "mbej"],
            ["ijab", "ijae", "be"],
            ["mi", "inef", "mnef"],
            ["ia", "me", "imae"],
            ["ijab", "ia", "jb"],
            ["", "mnef", "mnef"],
        ] {
            check_all_orders(target, a, b);
        }
    }

    /// Contracts tensors of ones with the given labels, all dimensions 2, within `budget`.
    fn contract(target: &str, a: &str, b: &str, budget: &MemoryBudget) -> Result<Vec<f64>, MemoryError> {
        let shape = |labels: &str| (vec![2; labels.len()], vec![1.0; 1 << labels.len()]);
        let ((a_dims, a_values), (b_dims, b_values)) = (shape(a), shape(b));
        let (dims, mut values) = shape(target);
        add_contraction(
            LabelledMut::new(&mut values, &dims, target),
            1.0,
            Labelled::new(&a_values, &a_dims, a),
            Labelled::new(&b_values, &b_dims, b),
            budget,
        )?;
        Ok(values)
    }

    #[test]
    fn test_copies_only_if_needed() {
        // One tensor of 16 elements takes 128 bytes.
        for (target, a, b, n_copies) in [
            ("ijab", "ijef", "abef", 0),
            ("ijab", "efij", "abef", 0),
            ("abij", "ijef", "abef", 0),
            ("ijab", "ijef", "abfe", 1),
            ("ijab", "ijef", "aebf", 1),
            ("iajb", "ijef", "abef", 1),
            ("ijab", "imae", "mbej", 3),
        ] {
            let bytes = n_copies * 128;
            let budget = MemoryBudget::new(bytes);
            assert_eq!(contract(target, a, b, &budget).unwrap(), [5.0; 16], "{target}, {a}, {b}");
            assert_eq!(budget.used(), 0, "the copies are released");
            if n_copies > 0 {
                let result = contract(target, a, b, &MemoryBudget::new(bytes - 1));
                assert!(
                    matches!(result, Err(MemoryError::ExceedsBudget { .. })),
                    "{target}, {a}, {b}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn test_empty_sum_adds_nothing() {
        let mut target = [3.0; 4];
        add_contraction(
            LabelledMut::new(&mut target, &[2, 2], "ij"),
            1.0,
            Labelled::new(&[], &[2, 0], "ie"),
            Labelled::new(&[], &[0, 2], "ej"),
            &MemoryBudget::unlimited(),
        )
        .unwrap();
        assert_eq!(target, [3.0; 4]);
    }

    #[test]
    #[should_panic(expected = "the label 'e' must be in exactly two")]
    fn test_label_in_one_tensor_panics() {
        let _ = contract("ij", "ie", "j", &MemoryBudget::unlimited());
    }

    #[test]
    #[should_panic(expected = "the label 'i' must be in exactly two")]
    fn test_label_in_all_tensors_panics() {
        let _ = contract("i", "ie", "ie", &MemoryBudget::unlimited());
    }

    #[test]
    #[should_panic(expected = "the index 'e' has different dimensions")]
    fn test_different_dimensions_panic() {
        let _ = add_contraction(
            LabelledMut::new(&mut [0.0], &[1], "i"),
            1.0,
            Labelled::new(&[0.0; 2], &[1, 2], "ie"),
            Labelled::new(&[0.0; 3], &[3], "e"),
            &MemoryBudget::unlimited(),
        );
    }
}
