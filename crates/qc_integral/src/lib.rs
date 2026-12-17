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
//! ([`ShellKind`]). [`overlap`], [`kinetic`], [`nuclear_attraction`] (for a list of
//! [`PointCharge`]s) and [`gaussian_charge_attraction`] (for [`GaussianCharge`]s) return the
//! one-electron matrices over a list of shells, and [`EriTensor`] holds all electron-repulsion
//! integrals in memory.

pub mod boys;
mod eri_kernel;
mod eri_tensor;
mod hermite;
mod one_electron;
mod primitive_batches;
mod shell;
mod shell_group;
mod shell_pair;
mod spherical;

#[cfg(test)]
pub(crate) mod test_utils;
#[cfg(test)]
mod two_electron;

pub use eri_tensor::EriTensor;
pub use one_electron::{
    GaussianCharge,
    PointCharge,
    gaussian_charge_attraction,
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
