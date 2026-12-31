//! Orbitals and electron-repulsion integrals over them, which correlated methods are built from.
//!
//! [`transform`] computes the integrals from the integrals over basis functions, exact or
//! approximated by products of vectors (see [`EriSource`]), and the coefficients of the orbitals.
//! Each of the four indices has its own set of orbitals, for example occupied and empty ones, so a
//! method computes only the blocks that it needs. [`HalfTransformed`] does the first half of the
//! work once for several blocks. [`BlockHalfTransformed`] does both halves without the integrals
//! that vanish by the symmetry of the molecule, and gives tensors in symmetry blocks, as
//! [`TransformedVectors`] do for approximated integrals. A [`BlockSource`] gives such tensors from
//! any form of the integrals.
//!
//! [`CorrelatedOrbitals`] are the occupied and empty orbitals of a Hartree–Fock solution, without
//! those of a [`FrozenCore`]. The core consists of orbitals of the free atoms, chosen by a
//! [`CoreSelection`] and separated from the other occupied orbitals as [`CoreSeparation`] says.
//! Each is an [`OrbitalSet`], which also has the symmetry of every orbital.
//! [`RestrictedOpenOrbitals`] are those of a restricted open-shell solution, common to both spins.
//!
//! All quantities are in Hartree atomic units, and integrals are in chemists' notation,
//! `(pq|rs) = ∫∫ φ_p(1) φ_q(1) r₁₂⁻¹ φ_r(2) φ_s(2)`.

mod block_half_transform;
mod block_source;
mod frozen_core;
mod half_transform;
mod transform;
mod transformed_vectors;

pub use block_half_transform::BlockHalfTransformed;
pub use block_source::BlockSource;
pub use frozen_core::{
    CoreSelection,
    CoreSeparation,
    CorrelatedOrbitals,
    FrozenCore,
    FrozenCoreError,
    OrbitalForm,
    OrbitalSet,
    RestrictedOpenOrbitals,
};
pub use half_transform::{
    HalfTransformed,
    OrbitalIntegrals,
};
pub use transform::{
    EriSource,
    transform,
};
pub use transformed_vectors::TransformedVectors;
