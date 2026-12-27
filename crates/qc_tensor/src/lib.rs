//! Dense tensors of the quantities that correlated methods work with, such as integrals over
//! molecular orbitals and amplitudes.
//!
//! [`Tensor4`] has four indices and stores its elements in one contiguous buffer with a fixed,
//! documented order, so that contractions can be written as matrix products over pairs of indices.
//! Its memory is reserved from the [`MemoryBudget`](qc_utils::memory::MemoryBudget) of the
//! calculation, because it grows with the fourth power of the size of the molecule.

mod tensor4;

pub use tensor4::Tensor4;
