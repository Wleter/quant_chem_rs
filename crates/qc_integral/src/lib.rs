//! Molecular integrals over Gaussian basis functions by the McMurchie–Davidson method.
//!
//! The crate works in Hartree atomic units throughout: lengths in bohr, energies in Eₕ.
//!
//! McMurchie–Davidson expands products of Cartesian Gaussians in Hermite Gaussians, whose
//! Coulomb integrals reduce to the [Boys function](boys). See L. E. McMurchie, E. R. Davidson,
//! J. Comput. Phys. 26, 218 (1978), <https://doi.org/10.1016/0021-9991(78)90092-X>, and
//! Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory* (2000), chapter 9.
//!
//! Basis functions come in contracted [`Shell`]s of Cartesian or spherical functions
//! ([`ShellKind`]). [`overlap`], [`kinetic`] and [`nuclear_attraction`] (for a list of
//! [`PointCharge`]s) return the one-electron matrices over a list of shells.

pub mod boys;
mod hermite;
mod one_electron;
mod shell;
mod spherical;
// Not used outside tests until the full ERI tensor (roadmap M3.2) is built from it.
#[allow(dead_code)]
mod two_electron;

#[cfg(test)]
pub(crate) mod test_utils;

pub use one_electron::{
    PointCharge,
    kinetic,
    nuclear_attraction,
    overlap,
};
pub use shell::{
    Shell,
    ShellError,
    ShellKind,
    cartesian_components,
    n_cartesian,
};
