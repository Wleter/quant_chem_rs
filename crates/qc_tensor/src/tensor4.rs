//! Dense tensors with four indices.

use std::ops::Index;

use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
    MemoryReservation,
};

use crate::{
    Labelled,
    LabelledMut,
};

/// A dense real tensor `T_pqrs` with four indices.
///
/// The first index runs fastest: element `[p, q, r, s]` of a tensor with the dimensions
/// `[n_p, n_q, n_r, n_s]` is at position `p + n_p (q + n_q (r + n_r s))` of
/// [`as_slice`](Self::as_slice). The buffer is therefore also a column-major matrix with the rows
/// `(p, q)` and the columns `(r, s)`, and the elements of one pair `(r, s)` are a contiguous
/// column-major `n_p × n_q` matrix.
///
/// # Memory
///
/// The elements are reserved from a [`MemoryBudget`] and held for the lifetime of the tensor, so
/// the budget counts them until the tensor is dropped. The type is deliberately not `Clone`: a copy
/// would double the memory outside the budget.
///
/// # Examples
///
/// ```
/// use qc_tensor::Tensor4;
/// use qc_utils::memory::MemoryBudget;
///
/// let budget = MemoryBudget::new(1000);
/// let mut tensor = Tensor4::zeros([2, 3, 4, 5], &budget, "example")?;
/// assert_eq!(budget.used(), 960); // 120 elements of 8 bytes
///
/// tensor.as_mut_slice()[1 + 2 * (2 + 3 * (3 + 4 * 4))] = 7.0;
/// assert_eq!(tensor[[1, 2, 3, 4]], 7.0);
/// # Ok::<(), qc_utils::memory::MemoryError>(())
/// ```
#[derive(Debug)]
pub struct Tensor4 {
    dims: [usize; 4],
    values: Vec<f64>,
    /// The share of the budget held by `values`.
    _reservation: MemoryReservation,
}

impl Tensor4 {
    /// Returns a tensor of zeros with the dimensions `dims`, whose memory is reserved from
    /// `budget`.
    ///
    /// `purpose` is a short description of the tensor for errors, such as
    /// `"transformed integrals"`.
    ///
    /// # Errors
    ///
    /// Returns a [`MemoryError`] if the size overflows, the tensor doesn't fit in the budget, or
    /// the allocation fails.
    pub fn zeros(dims: [usize; 4], budget: &MemoryBudget, purpose: &str) -> Result<Self, MemoryError> {
        // A zero dimension makes the tensor empty, whatever the product of the others.
        let len = if dims.contains(&0) {
            0
        } else {
            dims.iter().fold(1_usize, |len, &dim| len.saturating_mul(dim))
        };
        let (values, reservation) = budget.filled_vec(len, 0.0, purpose)?;
        Ok(Self {
            dims,
            values,
            _reservation: reservation,
        })
    }

    /// Returns the number of values of each index.
    pub fn dims(&self) -> [usize; 4] {
        self.dims
    }

    /// Returns the elements, with the first index running fastest.
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Returns the elements for modification, with the first index running fastest.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Returns a view of the tensor with its indices named by the four letters of `labels`.
    ///
    /// # Panics
    ///
    /// Panics if `labels` doesn't have four different letters.
    pub fn labelled(&self, labels: &str) -> Labelled<'_> {
        Labelled::new(&self.values, &self.dims, labels)
    }

    /// Returns a view for modification, with the indices named by the four letters of `labels`.
    ///
    /// # Panics
    ///
    /// Panics if `labels` doesn't have four different letters.
    pub fn labelled_mut(&mut self, labels: &str) -> LabelledMut<'_> {
        LabelledMut::new(&mut self.values, &self.dims, labels)
    }

    /// Returns the elements `T_pqrs` of all `p` for the given `[q, r, s]`, which are contiguous.
    ///
    /// # Panics
    ///
    /// Panics if an index is not below its dimension.
    pub fn column(&self, index: [usize; 3]) -> &[f64] {
        let [n_p, dims @ ..] = self.dims;
        assert!(
            index.iter().zip(&dims).all(|(i, dim)| i < dim),
            "column {index:?} out of range for a tensor of the dimensions {:?}",
            self.dims
        );
        let [q, r, s] = index;
        let [n_q, n_r, _] = dims;
        &self.values[n_p * (q + n_q * (r + n_r * s))..][..n_p]
    }
}

impl Index<[usize; 4]> for Tensor4 {
    type Output = f64;

    /// Returns the element with the given indices.
    ///
    /// # Panics
    ///
    /// Panics if an index is not below its dimension.
    fn index(&self, index: [usize; 4]) -> &f64 {
        assert!(
            index.iter().zip(&self.dims).all(|(i, dim)| i < dim),
            "index {index:?} out of range for a tensor of the dimensions {:?}",
            self.dims
        );
        let [p, q, r, s] = index;
        let [n_p, n_q, n_r, _] = self.dims;
        &self.values[p + n_p * (q + n_q * (r + n_r * s))]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_element_order() {
        let dims = [2, 3, 4, 5];
        let mut tensor = Tensor4::zeros(dims, &MemoryBudget::unlimited(), "test").unwrap();
        assert_eq!(tensor.dims(), dims);
        for (position, value) in tensor.as_mut_slice().iter_mut().enumerate() {
            *value = position as f64;
        }
        let mut position = 0;
        for s in 0..5 {
            for r in 0..4 {
                for q in 0..3 {
                    let column = [position as f64, position as f64 + 1.0];
                    assert_eq!(tensor.column([q, r, s]), column, "[{q}, {r}, {s}]");
                    for p in 0..2 {
                        assert_eq!(tensor[[p, q, r, s]], position as f64, "[{p}, {q}, {r}, {s}]");
                        position += 1;
                    }
                }
            }
        }
        assert_eq!(position, tensor.as_slice().len());
    }

    #[test]
    fn test_memory_is_reserved_and_released() {
        let budget = MemoryBudget::new(16 * 8);
        let tensor = Tensor4::zeros([2; 4], &budget, "first tensor").unwrap();
        assert_eq!(budget.used(), 16 * 8);
        let error = Tensor4::zeros([1; 4], &budget, "second tensor").unwrap_err();
        assert!(
            matches!(&error, MemoryError::ExceedsBudget { purpose, requested: 8, .. } if purpose == "second tensor"),
            "{error:?}"
        );
        drop(tensor);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn test_size_overflow_is_an_error() {
        let budget = MemoryBudget::unlimited();
        let error = Tensor4::zeros([usize::MAX, 2, 1, 1], &budget, "huge tensor").unwrap_err();
        assert!(matches!(error, MemoryError::SizeOverflow { .. }), "{error:?}");
        let empty = Tensor4::zeros([usize::MAX, 2, 0, 1], &budget, "empty tensor").unwrap();
        assert!(empty.as_slice().is_empty());
    }

    #[test]
    #[should_panic(expected = "index [0, 3, 0, 0] out of range")]
    fn test_index_out_of_range_panics() {
        // The position 6 exists, but belongs to [0, 0, 1, 0].
        let tensor = Tensor4::zeros([2, 3, 4, 5], &MemoryBudget::unlimited(), "test").unwrap();
        let _ = tensor[[0, 3, 0, 0]];
    }

    #[test]
    #[should_panic(expected = "column [3, 0, 0] out of range")]
    fn test_column_out_of_range_panics() {
        let tensor = Tensor4::zeros([2, 3, 4, 5], &MemoryBudget::unlimited(), "test").unwrap();
        let _ = tensor.column([3, 0, 0]);
    }
}
