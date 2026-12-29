//! Views of tensors whose indices are named by letters.

use qc_matrix::Matrix;

/// An index of a tensor: its name and the number of its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Axis {
    pub(crate) label: char,
    pub(crate) dim: usize,
}

/// Returns the number of combinations of values of the indices `axes`, 1 without any index.
pub(crate) fn n_elements(axes: &[Axis]) -> usize {
    axes.iter().map(|axis| axis.dim).product()
}

/// Returns the axes with the names `labels` and the dimensions `dims`, after checking them against
/// the length of the data.
fn checked_axes(len: usize, dims: &[usize], labels: &str) -> Vec<Axis> {
    let axes = named_axes(dims, labels);
    assert_eq!(len, n_elements(&axes), "the data does not match the dimensions {dims:?}");
    axes
}

/// Returns the axes with the names `labels` and the dimensions `dims`.
///
/// # Panics
///
/// Panics if the numbers of labels and dimensions differ, or if a label is repeated.
pub(crate) fn named_axes(dims: &[usize], labels: &str) -> Vec<Axis> {
    assert_eq!(
        labels.chars().count(),
        dims.len(),
        "the labels {labels:?} do not match the dimensions {dims:?}"
    );
    let axes: Vec<Axis> = labels.chars().zip(dims).map(|(label, &dim)| Axis { label, dim }).collect();
    for (i, axis) in axes.iter().enumerate() {
        assert!(
            axes[..i].iter().all(|other| other.label != axis.label),
            "the label {:?} is repeated in {labels:?}",
            axis.label
        );
    }
    axes
}

/// A borrowed, read-only tensor with any number of indices, each named by a letter.
///
/// The elements are contiguous with the first index running fastest, as in
/// [`Tensor4`](crate::Tensor4) and [`Matrix`]. The letters say which indices of different tensors
/// belong together in [`add_contraction`](crate::add_contraction) and
/// [`add_permuted`](crate::add_permuted).
///
/// Views of a [`Tensor4`](crate::Tensor4) come from
/// [`Tensor4::labelled`](crate::Tensor4::labelled).
#[derive(Clone, Debug)]
pub struct Labelled<'a> {
    pub(crate) values: &'a [f64],
    pub(crate) axes: Vec<Axis>,
}

impl<'a> Labelled<'a> {
    /// Returns a view of `values` as a tensor with the dimensions `dims`, whose indices are named
    /// by the letters of `labels`, in the same order.
    ///
    /// Without dimensions and labels the tensor is a single number.
    ///
    /// # Panics
    ///
    /// Panics if the numbers of labels and dimensions differ, if a label is repeated, or if the
    /// length of `values` is not the product of the dimensions.
    pub fn new(values: &'a [f64], dims: &[usize], labels: &str) -> Self {
        Self {
            values,
            axes: checked_axes(values.len(), dims, labels),
        }
    }

    /// Returns a view of `matrix` with the row and the column index named by the two letters of
    /// `labels`.
    ///
    /// # Panics
    ///
    /// Panics if `labels` doesn't have two different letters.
    pub fn from_matrix(matrix: &'a Matrix, labels: &str) -> Self {
        Self::new(matrix.as_slice(), &[matrix.nrows(), matrix.ncols()], labels)
    }
}

/// A borrowed tensor that can be modified, otherwise like [`Labelled`].
#[derive(Debug)]
pub struct LabelledMut<'a> {
    pub(crate) values: &'a mut [f64],
    pub(crate) axes: Vec<Axis>,
}

impl<'a> LabelledMut<'a> {
    /// Returns a view of `values` as a tensor with the dimensions `dims`, whose indices are named
    /// by the letters of `labels`, in the same order.
    ///
    /// Without dimensions and labels the tensor is a single number.
    ///
    /// # Panics
    ///
    /// Panics if the numbers of labels and dimensions differ, if a label is repeated, or if the
    /// length of `values` is not the product of the dimensions.
    pub fn new(values: &'a mut [f64], dims: &[usize], labels: &str) -> Self {
        let axes = checked_axes(values.len(), dims, labels);
        Self { values, axes }
    }

    /// Returns a view of `matrix` with the row and the column index named by the two letters of
    /// `labels`.
    ///
    /// # Panics
    ///
    /// Panics if `labels` doesn't have two different letters.
    pub fn from_matrix(matrix: &'a mut Matrix, labels: &str) -> Self {
        let dims = [matrix.nrows(), matrix.ncols()];
        Self::new(matrix.as_mut_slice(), &dims, labels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "the label 'i' is repeated")]
    fn test_repeated_label_panics() {
        Labelled::new(&[0.0; 4], &[2, 2], "ii");
    }

    #[test]
    #[should_panic(expected = "do not match the dimensions")]
    fn test_wrong_number_of_labels_panics() {
        Labelled::new(&[0.0; 4], &[2, 2], "ija");
    }

    #[test]
    #[should_panic(expected = "the data does not match")]
    fn test_wrong_length_panics() {
        LabelledMut::new(&mut [0.0; 5], &[2, 2], "ij");
    }
}
