//! Dense real matrices for the workspace, independent of the linear-algebra backend.
//!
//! Numerical crates use [`Matrix`] (owned) and the borrowed views [`MatrixRef`] and
//! [`MatrixMut`] instead of a backend's types, so that the backend can be replaced or
//! complemented (distributed memory, GPU) by changing this crate only. The backend today is
//! [faer](https://docs.rs/faer), used internally for heavy operations (matrix products and
//! eigendecompositions), which read the matrices through views of the same memory.
//!
//! # Conventions
//!
//! - Elements are `f64`.
//! - A [`Matrix`] stores its elements column-major in one contiguous buffer ([`Matrix::as_slice`]),
//!   the layout of BLAS/LAPACK and their GPU and distributed variants.
//! - Element `(i, j)` is row `i`, column `j`, both counted from 0. Out-of-range indices panic.
//! - Views address their elements with a row and a column stride, one of which is 1: column-major
//!   views come from matrices and submatrices, row-major ones from
//!   [`MatrixRef::from_row_major_slice`] (e.g. integral blocks or generated reference data) and
//!   from transposition.
//! - Shape mismatches in operations are programming errors and panic.
//!
//! # Examples
//!
//! ```
//! use qc_matrix::{
//!     Matrix,
//!     MatrixRef,
//! };
//!
//! // a = [0 1 2]    b = [1 0]
//! //     [1 2 3]        [0 1]
//! //                    [1 1]
//! let a = Matrix::from_fn(2, 3, |i, j| (i + j) as f64);
//! let b = MatrixRef::from_row_major_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2);
//!
//! let c = &a * b;
//! assert_eq!(c.as_slice(), [2.0, 4.0, 3.0, 5.0]); // [2 3; 4 5], column-major
//!
//! // a aᵀ without copying the transpose.
//! let gram = &a * a.transpose();
//! assert_eq!(gram[(0, 1)], 8.0);
//! ```

mod eigen;
mod matrix;
mod ops;
mod packed;
mod products;
mod view;

pub use eigen::{
    EigenError,
    SymmetricEigen,
};
pub use matrix::Matrix;
pub use packed::{
    interleave_columns,
    unpack_symmetric,
};
pub use products::{
    Product,
    add_gram,
    add_products,
};
pub use view::{
    MatrixMut,
    MatrixRef,
};
