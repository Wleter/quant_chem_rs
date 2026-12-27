//! Electron-repulsion integrals over molecular orbitals, which correlated methods are built from.
//!
//! [`transform`] computes them from the integrals over basis functions, exact or approximated by
//! products of vectors (see [`EriSource`]), and the coefficients of the orbitals. Each of the four
//! indices has its own set of orbitals, for example occupied and empty ones, so a method computes
//! only the blocks that it needs.
//!
//! All quantities are in Hartree atomic units, and integrals are in chemists' notation,
//! `(pq|rs) = ∫∫ φ_p(1) φ_q(1) r₁₂⁻¹ φ_r(2) φ_s(2)`.

mod transform;

pub use transform::{
    EriSource,
    transform,
};
