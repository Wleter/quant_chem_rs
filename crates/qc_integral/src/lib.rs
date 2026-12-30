//! Molecular integrals over Gaussian basis functions by the McMurchie–Davidson method.
//!
//! The crate works in Hartree atomic units throughout: lengths in bohr, energies in Eₕ.
//!
//! McMurchie–Davidson expands products of Cartesian Gaussians in Hermite Gaussians, whose
//! Coulomb integrals reduce to the [Boys function](boys). See L. E. McMurchie, E. R. Davidson,
//! J. Comput. Phys. 26, 218 (1978), <https://doi.org/10.1016/0021-9991(78)90092-X>, and
//! Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory* (2000), chapter 9.
//!
//! All integrals are over the functions of an [`AoBasis`](qc_shell::AoBasis). [`EriTensor`] holds
//! all electron-repulsion integrals in memory, [`EriFactors`] a compressed form of them, and
//! [`EriBlocks`] those over symmetry-adapted functions without the ones that vanish by symmetry,
//! with [`EriFactorBlocks`] as their compressed form.
//! [`nuclear_attraction`] (for a list of [`PointCharge`]s) and [`gaussian_charge_attraction`] (for
//! [`GaussianCharge`]s) return the matrices of electrostatic potentials, [`gaussian_potential`]
//! that of Gaussians, also divided by the distance or its square ([`GaussianPotential`]s). The
//! crate `qc_operator` builds on the electrostatic ones and has the other one-electron operators.

pub mod boys;
mod dawson;
mod eri_blocks;
mod eri_factor_blocks;
mod eri_factors;
mod eri_kernel;
mod eri_tensor;
mod hermite;
mod one_electron;
mod primitive_batches;
mod screened_pairs;
mod shell_group;
mod shell_pair;
mod symmetry_pairs;

#[cfg(test)]
pub(crate) mod test_utils;
#[cfg(test)]
mod two_electron;

pub use eri_blocks::{
    EriBlocks,
    EriTriangle,
};
pub use eri_factor_blocks::{
    EriFactorBlock,
    EriFactorBlocks,
};
pub use eri_factors::{
    DensityFittingError,
    EriFactors,
};
pub use eri_tensor::EriTensor;
pub use one_electron::{
    DistancePower,
    GaussianCharge,
    GaussianPotential,
    PointCharge,
    gaussian_charge_attraction,
    gaussian_potential,
    nuclear_attraction,
};
pub use symmetry_pairs::PairBlock;
