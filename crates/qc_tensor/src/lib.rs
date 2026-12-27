//! Dense tensors of the quantities that correlated methods work with, such as integrals over
//! molecular orbitals and amplitudes, and their contractions.
//!
//! [`Tensor4`] has four indices and stores its elements in one contiguous buffer with a fixed,
//! documented order. Its memory is reserved from the
//! [`MemoryBudget`](qc_utils::memory::MemoryBudget) of the calculation, because it grows with the
//! fourth power of the size of the molecule.
//!
//! [`add_contraction`] adds a sum over products of two tensors to a third one, and [`add_permuted`]
//! adds a tensor with its indices in another order. Both take views, [`Labelled`] and
//! [`LabelledMut`], that name the indices with letters, so a call reads like the formula.

mod contraction;
mod labelled;
mod permutation;
mod tensor4;

pub use contraction::add_contraction;
pub use labelled::{
    Labelled,
    LabelledMut,
};
pub use permutation::add_permuted;
pub use tensor4::Tensor4;
