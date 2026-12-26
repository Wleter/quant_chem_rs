//! Gaussian basis functions: contracted shells and the basis they form together.
//!
//! A [`Shell`] holds the contracted Gaussians of one centre and angular momentum, as Cartesian or
//! spherical functions ([`ShellKind`]). An [`AoBasis`] is a list of shells with the numbering of
//! their functions, the atomic orbitals (AOs) over which all matrices and integrals are given.
//!
//! The crate also fixes the order of the Cartesian components ([`cartesian_components`]) and the
//! transformation to spherical functions ([`cartesian_to_spherical`]), and assembles matrices from
//! blocks of shell pairs ([`AoBasis::matrix_from_shell_pairs`]). It knows neither molecules nor
//! integrals.
//!
//! All quantities are in Hartree atomic units: lengths in bohr, exponents in bohr⁻².

mod ao_basis;
mod pair_matrix;
mod shell;
mod spherical;

pub use ao_basis::{
    AoBasis,
    function_offsets,
};
pub use pair_matrix::PairSymmetry;
pub use shell::{
    Shell,
    ShellError,
    ShellKind,
    cartesian_components,
    cartesian_index,
    n_cartesian,
    odd_double_factorial,
};
pub use spherical::{
    binomial,
    cartesian_overlaps,
    cartesian_to_spherical,
    solid_harmonics,
    transform_axis,
};
