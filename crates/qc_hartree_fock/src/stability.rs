//! Whether Hartree–Fock solutions are minima of the energy.

mod rotations;

use qc_iteration::{
    DavidsonError,
    DavidsonSettings,
    lowest_eigenpairs,
};
use qc_jk::{
    JkBuilder,
    JkRequest,
};
use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_scf::ScfSystem;

use crate::{
    RhfResult,
    UhfResult,
};

pub use rotations::RotationSymmetry;

use rotations::{
    OrbitalSet,
    Rotation,
    rotations_by_symmetry,
};

/// Eigenvalues above minus this count as not negative, in Eₕ. A solution that breaks a symmetry
/// without a preferred direction has eigenvalues that are zero up to the convergence of the
/// orbitals.
const ZERO: f64 = 1e-5;

/// The residual of the eigenvectors, in Eₕ. The errors of the eigenvalues are about its square.
const RESIDUAL: f64 = 1e-5;
const MAX_ITERATIONS: usize = 100;

/// The curvature of the energy at a Hartree–Fock solution, see [`rhf_stability`] and
/// [`uhf_stability`].
#[derive(Clone, Debug, PartialEq)]
pub struct Stability {
    /// The rotation of lowest curvature for each symmetry and [`RotationSpin`], in ascending
    /// eigenvalue. It is empty if there are no empty orbitals.
    pub rotations: Vec<LowestRotation>,
    /// The number of calls of the J/K builder.
    pub n_iterations: usize,
}

/// The rotation of the occupied orbitals into the empty ones along which the curvature of the
/// energy is lowest, among those of one symmetry.
#[derive(Clone, Debug, PartialEq)]
pub struct LowestRotation {
    /// The symmetry of the rotation.
    pub symmetry: RotationSymmetry,
    /// How the rotation acts on the two spins.
    pub spin: RotationSpin,
    /// The eigenvalue of the orbital Hessian in Eₕ. To second order, a rotation by the small angle
    /// `θ` along the normalised eigenvector changes the energy by this times `θ²`.
    pub eigenvalue: f64,
}

/// How a rotation of the orbitals acts on the electrons of the two spins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RotationSpin {
    /// The same rotation for both spins of a closed shell. A lower solution in this direction is
    /// one of restricted Hartree–Fock too.
    Singlet,
    /// Opposite rotations for the two spins of a closed shell. A lower solution in this direction
    /// is one of unrestricted Hartree–Fock only.
    Triplet,
    /// Independent rotations for the two spins of an unrestricted solution.
    Unrestricted,
}

impl Stability {
    /// Returns the rotation with the lowest eigenvalue, or `None` if there are no empty orbitals.
    pub fn lowest(&self) -> Option<&LowestRotation> {
        self.rotations.first()
    }

    /// Returns whether the solution is a minimum: no rotation has a negative eigenvalue. Those
    /// above `−1e-5` Eₕ count as zero.
    pub fn is_stable(&self) -> bool {
        self.rotations.iter().all(LowestRotation::is_stable)
    }
}

impl LowestRotation {
    /// Returns whether the energy doesn't decrease along the rotation, see
    /// [`Stability::is_stable`].
    pub fn is_stable(&self) -> bool {
        self.eigenvalue > -ZERO
    }
}

/// Finds out whether `solution`, the result of [`rhf`](crate::rhf) for `system`, is a minimum of the
/// energy, among both the restricted and the unrestricted determinants.
///
/// The iterations of Hartree–Fock end where the energy is stationary, which can be a saddle point.
/// The second derivatives with respect to rotations between occupied orbitals `i, j` and empty
/// orbitals `a, b` tell (Seeger and Pople, <https://doi.org/10.1063/1.434318>). For real orbitals
/// they form the matrix
///
/// `(ε_a − ε_i) δ_ij δ_ab + c (ai|bj) − (ab|ij) − (aj|ib)`
///
/// with `c = 4` for [singlet](RotationSpin::Singlet) and `c = 0` for
/// [triplet](RotationSpin::Triplet) rotations. A negative eigenvalue means that a lower solution
/// exists in the direction of the eigenvector. A stretched bond typically has one for a triplet
/// rotation. Complex orbitals, and those that mix the spins, are not considered.
///
/// The lowest eigenvalue is computed for each symmetry of rotations by
/// [`lowest_eigenpairs`], with one call of `jk` per iteration. The orbital energies of `solution`
/// enter, so the eigenvalues have errors of the size of theirs.
///
/// # Errors
///
/// Returns a [`DavidsonError`] if the iterations for an eigenvalue don't converge.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases, or if `solution` has another number of basis
/// functions.
pub fn rhf_stability(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &RhfResult,
) -> Result<Stability, DavidsonError> {
    let sets = [OrbitalSet::new(&solution.orbitals, &solution.occupied)];
    stability(system, jk, &sets, &[RotationSpin::Singlet, RotationSpin::Triplet])
}

/// Finds out whether `solution`, the result of [`uhf`](crate::uhf) for `system`, is a minimum of the
/// energy among the unrestricted determinants.
///
/// As [`rhf_stability`], with independent rotations for the two spins. Their second derivatives
/// are, for the spins `σ` and `τ`,
///
/// `δ_στ [(ε_a − ε_i) δ_ij δ_ab − (ab|ij) − (aj|ib)] + 2 (ai|bj)`
///
/// # Errors
///
/// Returns a [`DavidsonError`] if the iterations for an eigenvalue don't converge.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases, or if `solution` has another number of basis
/// functions.
pub fn uhf_stability(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &UhfResult,
) -> Result<Stability, DavidsonError> {
    let sets = [&solution.alpha, &solution.beta].map(|set| OrbitalSet::new(&set.orbitals, &set.occupied));
    stability(system, jk, &sets, &[RotationSpin::Unrestricted])
}

fn stability(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    sets: &[OrbitalSet<'_>],
    spins: &[RotationSpin],
) -> Result<Stability, DavidsonError> {
    assert!(
        jk.basis() == system.basis(),
        "the J/K builder and the system have different bases"
    );
    assert!(
        sets.iter()
            .all(|set| set.occupied_coefficients.nrows() == system.n_functions()),
        "the solution and the system have different numbers of basis functions"
    );
    let settings = DavidsonSettings {
        n_eigenvalues: 1,
        residual: RESIDUAL,
        max_iterations: MAX_ITERATIONS,
    };
    let mut lowest_rotations = Vec::new();
    let mut n_iterations = 0;
    for (symmetry, rotations) in rotations_by_symmetry(sets) {
        let differences: Vec<f64> = rotations.iter().map(|rotation| rotation.energy_difference).collect();
        for &spin in spins {
            let apply = |vectors: MatrixRef<'_>| hessian_product(jk, sets, spin, &rotations, vectors);
            let lowest = lowest_eigenpairs(&differences, apply, &settings)?;
            n_iterations += lowest.n_iterations;
            lowest_rotations.push(LowestRotation {
                symmetry,
                spin,
                eigenvalue: lowest.values[0],
            });
        }
    }
    lowest_rotations.sort_by(|a, b| a.eigenvalue.total_cmp(&b.eigenvalue));
    Ok(Stability {
        rotations: lowest_rotations,
        n_iterations,
    })
}

/// Returns the product of the orbital Hessian with each column of `vectors`, whose rows belong to
/// `rotations`, all those of one symmetry.
fn hessian_product(
    jk: &mut dyn JkBuilder,
    sets: &[OrbitalSet<'_>],
    spin: RotationSpin,
    rotations: &[Rotation],
    vectors: MatrixRef<'_>,
) -> Matrix {
    // The change of each set's density to first order, C_a x C_iᵀ and its transpose.
    let density = |column: usize, index: usize, set: &OrbitalSet<'_>| {
        let mut x = Matrix::zeros(set.empty_coefficients.ncols(), set.occupied_coefficients.ncols());
        for (row, rotation) in rotations.iter().enumerate().filter(|(_, rotation)| rotation.set == index) {
            for term in &rotation.terms {
                x[(term.empty, term.occupied)] += term.coefficient * vectors[(row, column)];
            }
        }
        let half = &set.empty_coefficients * &x * set.occupied_coefficients.transpose();
        Matrix::from_fn(half.nrows(), half.nrows(), |mu, nu| half[(mu, nu)] + half[(nu, mu)])
    };
    let densities: Vec<Matrix> = (0..vectors.ncols())
        .flat_map(|column| sets.iter().enumerate().map(move |(index, set)| (column, index, set)))
        .map(|(column, index, set)| density(column, index, set))
        .collect();
    // The Coulomb matrices of opposite changes in the two spins cancel.
    let request = match spin {
        RotationSpin::Singlet | RotationSpin::Unrestricted => JkRequest::JK,
        RotationSpin::Triplet => JkRequest::K,
    };
    let densities: Vec<MatrixRef<'_>> = densities.iter().map(Matrix::as_ref).collect();
    let built = jk.build(&densities, request);

    let mut products = Matrix::zeros(rotations.len(), vectors.ncols());
    for (column, of_sets) in built.chunks_exact(sets.len()).enumerate() {
        // The change of the Fock matrix of each set, between its empty and occupied orbitals.
        let changes: Vec<Matrix> = sets
            .iter()
            .zip(of_sets)
            .map(|(set, own)| {
                let mut change = Matrix::zeros(set.empty_coefficients.nrows(), set.empty_coefficients.nrows());
                // In a closed shell the one set stands for both spins.
                let n_spins = if spin == RotationSpin::Singlet { 2.0 } else { 1.0 };
                for j in of_sets.iter().filter_map(|jk| jk.j.as_ref()) {
                    change.add_scaled(n_spins, j);
                }
                let k = own.k.as_ref().expect("a J/K builder returns the requested exchange matrix");
                change.add_scaled(-1.0, k);
                set.empty_coefficients.transpose() * &change * &set.occupied_coefficients
            })
            .collect();
        for (row, rotation) in rotations.iter().enumerate() {
            let change = &changes[rotation.set];
            let coupling: f64 = rotation
                .terms
                .iter()
                .map(|term| term.coefficient * change[(term.empty, term.occupied)])
                .sum();
            products[(row, column)] = rotation.energy_difference * vectors[(row, column)] + coupling;
        }
    }
    products
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests;
