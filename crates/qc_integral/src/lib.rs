//! Molecular integrals over Gaussian basis functions by the McMurchie–Davidson method.
//!
//! The crate works in Hartree atomic units throughout: lengths in bohr, energies in Eₕ.
//!
//! McMurchie–Davidson expands products of Cartesian Gaussians in Hermite Gaussians, whose
//! Coulomb integrals reduce to the [Boys function](boys). See L. E. McMurchie, E. R. Davidson,
//! J. Comput. Phys. 26, 218 (1978), <https://doi.org/10.1016/0021-9991(78)90092-X>, and
//! Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory* (2000), chapter 9.

pub mod boys;
