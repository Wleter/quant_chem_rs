//! Coupled cluster with single and double excitations (CCSD) and with a correction for triple ones
//! (CCSD(T)), accurate treatments of the electron correlation that Hartree–Fock theory leaves out.
//!
//! - [`rhf_ccsd`] computes the correlation energy for a restricted Hartree–Fock solution.
//! - [`rhf_ccsd_t`] also computes the correction (T) for the excitations of three electrons.
//! - [`uhf_ccsd`] computes the correlation energy for an unrestricted one, [`uhf_ccsd_t`] also the
//!   correction (T).
//! - [`rohf_ccsd`] computes it for a restricted open-shell one, with independent amplitudes of both
//!   spins, [`rohf_ccsd_t`] also the correction (T).
//! - [`rohf_rccsd`] and [`rohf_rccsd_t`] do the same with amplitudes restricted to keep the total
//!   spin as far as possible.
//!
//! A [`FrozenCore`](qc_orbital_integrals::FrozenCore) leaves out the core electrons. The integrals
//! are exact or products of vectors. Both can be in symmetry blocks, and then all tensors are, see
//! [`BlockSource`](qc_orbital_integrals::BlockSource).
//!
//! The wave function is `exp(T₁ + T₂)` applied to the Hartree–Fock determinant. `T₁` excites single
//! electrons with the amplitudes `t_i^a`, and `T₂` pairs of electrons with the amplitudes
//! `t_ij^ab`. The amplitudes are the solution of nonlinear equations, which are iterated from those
//! of second-order perturbation theory (MP2) with DIIS.
//!
//! All quantities are in Hartree atomic units.
//!
//! # Notation inside the crate
//!
//! The letters `i` to `n` are occupied orbitals and `a` to `h` empty ones.
//!
//! For a closed shell and for [`rohf_rccsd`] the equations are written over spatial orbitals with
//! integrals `(pq|rs)` in chemists' notation, which the other crates use too.
//!
//! For the other open shells they are written over spin orbitals with antisymmetrised integrals in
//! physicists' notation, `⟨pq‖rs⟩ = (pr|qs) − (ps|qr)`. `P(ij)` antisymmetrises,
//! `P(ij) X_ij = X_ij − X_ji`. Only the blocks of the tensors with different combinations of spins
//! are stored, each without the elements that vanish by symmetry.

mod block_ladder;
mod ccsd;
mod closed_shell;
mod equations;
mod integrals;
mod ladder;
mod open_shell_triples;
mod restricted_open_shell;
mod spatial_blocks;
mod spin_tensor;
mod triples;

pub use ccsd::{
    CcsdConvergence,
    CcsdError,
    CcsdResult,
    CcsdSettings,
    CcsdTResult,
    rhf_ccsd,
    rhf_ccsd_t,
    rohf_ccsd,
    rohf_ccsd_t,
    rohf_rccsd,
    rohf_rccsd_t,
    uhf_ccsd,
    uhf_ccsd_t,
};
