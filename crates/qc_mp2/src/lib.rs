//! Second-order Møller–Plesset perturbation theory (MP2), the simplest treatment of the electron
//! correlation that Hartree–Fock theory leaves out.
//!
//! - [`rhf_mp2`] computes the correlation energy for a restricted Hartree–Fock solution.
//! - [`uhf_mp2`] computes it for an unrestricted one.
//! - [`rohf_mp2`] computes it for a restricted open-shell one.
//!
//! A [`FrozenCore`](qc_orbital_integrals::FrozenCore) leaves out the core electrons.
//!
//! All return an [`Mp2Energy`], which keeps the contributions of electron pairs with equal and
//! with opposite spins and of single electrons apart. The integrals over basis functions are exact
//! or products of vectors, see [`BlockSource`](qc_orbital_integrals::BlockSource).
//!
//! All quantities are in Hartree atomic units, and integrals are in chemists' notation,
//! `(pq|rs) = ∫∫ φ_p(1) φ_q(1) r₁₂⁻¹ φ_r(2) φ_s(2)`.

mod energy;

pub use energy::{
    Mp2Energy,
    Mp2Error,
    rhf_mp2,
    rohf_mp2,
    uhf_mp2,
};
