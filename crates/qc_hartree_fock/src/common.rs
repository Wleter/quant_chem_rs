//! What the Hartree–Fock methods share.

use qc_jk::{
    Jk,
    JkBuilder,
    JkRequest,
};
use qc_matrix::Matrix;
use qc_scf::ScfSystem;

use crate::HartreeFockError;

/// Checks that `system` has enough orbitals for its electrons.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases.
pub(crate) fn check_system(system: &ScfSystem<'_>, jk: &dyn JkBuilder) -> Result<(), HartreeFockError> {
    assert!(
        jk.basis() == system.basis(),
        "the J/K builder and the system have different bases"
    );
    // There are never more spin-down than spin-up electrons.
    let n_occupied = system.n_alpha();
    let n_orbitals = system.orthogonalization().n_orbitals();
    if n_occupied > n_orbitals {
        return Err(HartreeFockError::BasisTooSmall { n_occupied, n_orbitals });
    }
    Ok(())
}

/// Returns the Coulomb and the exchange matrix of each of `densities`.
pub(crate) fn coulomb_exchange<const N: usize>(jk: &mut dyn JkBuilder, densities: [&Matrix; N]) -> [(Matrix, Matrix); N] {
    let mut built = jk.build(&densities.map(Matrix::as_ref), JkRequest::JK).into_iter();
    densities.map(|_| {
        let Some(Jk { j: Some(j), k: Some(k) }) = built.next() else {
            panic!("a J/K builder returns both requested matrices for each density");
        };
        (j, k)
    })
}
