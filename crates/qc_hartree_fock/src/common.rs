//! What the Hartree–Fock methods share.

use qc_jk::{
    DensityForm,
    Jk,
    JkBuilder,
    JkRequest,
};
use qc_matrix::Matrix;
use qc_scf::{
    Density,
    Occupation,
    OccupationError,
    Orbitals,
    ScfSystem,
    Spin,
};

use crate::HartreeFockError;

/// Checks that `system` and `jk` belong together.
///
/// # Panics
///
/// Panics if they have different bases, or if the matrices of `jk` stand for another kind of
/// orbitals than those of `system`.
pub(crate) fn check_builder(system: &ScfSystem<'_>, jk: &dyn JkBuilder) {
    assert!(
        jk.basis() == system.basis(),
        "the J/K builder and the system have different bases"
    );
    let form = if system.symmetry().has_axial_orbitals() {
        DensityForm::Axial
    } else {
        DensityForm::Real
    };
    assert_eq!(
        jk.density_form(),
        form,
        "the J/K builder must use the form of matrices that belongs to the orbitals of the system"
    );
}

/// Checks that `system` has enough orbitals for its electrons.
///
/// # Panics
///
/// Panics if `jk` doesn't belong to `system`, see [`check_builder`].
pub(crate) fn check_system(system: &ScfSystem<'_>, jk: &dyn JkBuilder) -> Result<(), HartreeFockError> {
    check_builder(system, jk);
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

/// Returns the energy of the electrons in the determinant with `density`, and the Fock matrices
/// `F^σ = h + J[P] − K[P^σ]` of spin up and spin down, all in Eₕ.
pub(crate) fn energy_and_focks(system: &ScfSystem<'_>, jk: &mut dyn JkBuilder, density: &Density) -> (f64, [Matrix; 2]) {
    let densities = [density.alpha(), density.beta()];
    let core = system.core_hamiltonian();
    let [(j_alpha, k_alpha), (j_beta, k_beta)] = coulomb_exchange(jk, densities);
    // J[P] = J[P^α] + J[P^β].
    let without_exchange = core.clone() + &j_alpha + &j_beta;
    let focks = [without_exchange.clone() - &k_alpha, without_exchange - &k_beta];
    // ½ Σ_σ tr(P^σ (h + F^σ)).
    let twice_energy: f64 = densities
        .iter()
        .zip(&focks)
        .map(|(density, fock)| density.elementwise_dot(core) + density.elementwise_dot(fock))
        .sum();
    (0.5 * twice_energy, focks)
}

/// Returns the indices of the `orbitals` that `n` electrons of `spin` occupy in `occupation`, see
/// [`Orbitals::occupied`]. An error names the spin.
pub(crate) fn occupied_by(
    spin: Spin,
    orbitals: &Orbitals,
    occupation: &Occupation,
    n: usize,
) -> Result<Vec<usize>, OccupationError> {
    orbitals.occupied(occupation, n).map_err(|error| OccupationError::Spin {
        spin,
        source: Box::new(error),
    })
}
