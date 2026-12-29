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
//!
//! [`BlockTensor`] leaves out the elements that vanish by the symmetry of the molecule. The values
//! of its indices are grouped by their irreps in an [`IndexSpace`]. [`add_block_contraction`] and
//! [`add_block_permuted`] do the same as the functions above with [`LabelledBlocks`] and
//! [`LabelledBlocksMut`].

mod block_contraction;
mod block_tensor;
mod contraction;
mod index_space;
mod labelled;
mod layout;
mod permutation;
mod tensor4;

pub use block_contraction::{
    add_block_contraction,
    add_block_permuted,
};
pub use block_tensor::{
    BlockTensor,
    LabelledBlocks,
    LabelledBlocksMut,
    SubBlock,
    SubBlockMut,
};
pub use contraction::add_contraction;
pub use index_space::IndexSpace;
pub use labelled::{
    Labelled,
    LabelledMut,
};
pub use permutation::add_permuted;
pub use tensor4::Tensor4;
