//! Whether Hartree–Fock solutions are minima of the energy.

mod follow;
mod rohf;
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
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};

use crate::common::check_builder;
use crate::{
    RhfResult,
    UhfResult,
};

pub use follow::{
    Followed,
    FollowedRotation,
    rohf_follow,
    uhf_follow,
};
pub use rohf::rohf_stability;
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

/// The curvature of the energy at a Hartree–Fock solution, see [`rhf_stability`],
/// [`uhf_stability`] and [`rohf_stability`].
#[derive(Clone, Debug, PartialEq)]
pub struct Stability {
    /// The rotation of lowest curvature for each symmetry and [`RotationSpin`], in ascending
    /// eigenvalue. It is empty if there is nothing to rotate, because all orbitals are equally
    /// occupied.
    pub rotations: Vec<LowestRotation>,
    /// The number of calls of the J/K builder.
    pub n_iterations: usize,
}

/// The rotation between differently occupied orbitals along which the curvature of the energy is
/// lowest, among those of one symmetry.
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RotationSpin {
    /// The same rotation for both spins of a closed shell. A lower solution in this direction is
    /// one of restricted Hartree–Fock too.
    Singlet,
    /// Opposite rotations for the two spins of a closed shell. A lower solution in this direction
    /// is one of unrestricted Hartree–Fock only.
    Triplet,
    /// Independent rotations for the two spins of an unrestricted solution.
    Unrestricted,
    /// The same rotation for both spins of a restricted open-shell solution. A lower solution in
    /// this direction is one of restricted open-shell Hartree–Fock too.
    Restricted,
}

impl Stability {
    /// Returns the rotation with the lowest eigenvalue, or `None` if there is nothing to rotate.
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
/// If the orbitals of `system` have a [definite angular
/// momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals) `m` about the axis, they are complex,
/// with real coefficients in functions that go as `exp(imφ)`. The rotations considered then have
/// real coefficients too. Those that change `m` by `Λ` and by `−Λ` have one symmetry together, and
/// for `Λ > 0` nothing is left out: imaginary coefficients give the same eigenvalues. For `Λ = 0`
/// they are not considered. In a Π state with one electron in `π+`, a negative eigenvalue with the
/// symmetry Δ is common: the energy often decreases towards the solution with that electron in a
/// real π orbital, a combination of `π+` and `π−`.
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
/// Panics if `jk` and `system` have different bases or are for different kinds of orbitals, or if
/// `solution` has another number of basis functions.
pub fn rhf_stability(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &RhfResult,
) -> Result<Stability, DavidsonError> {
    let sets = [OrbitalSet::new(&solution.orbitals, &solution.occupied)];
    let (stability, _) = stability(system, jk, &sets, &[RotationSpin::Singlet, RotationSpin::Triplet])?;
    Ok(stability)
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
/// Panics if `jk` and `system` have different bases or are for different kinds of orbitals, or if
/// `solution` has another number of basis functions.
pub fn uhf_stability(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &UhfResult,
) -> Result<Stability, DavidsonError> {
    let (stability, _) = analyse_uhf(system, jk, solution)?;
    Ok(stability)
}

/// Returns the stability of `solution`, and for each of its rotations the matrix `κ` of the
/// rotation `exp(θ κ)` of the orbitals of spin up and of spin down.
fn analyse_uhf(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &UhfResult,
) -> Result<(Stability, Vec<[Matrix; 2]>), DavidsonError> {
    let sets = [&solution.alpha, &solution.beta].map(|set| OrbitalSet::new(&set.orbitals, &set.occupied));
    let (stability, eigenvectors) = stability(system, jk, &sets, &[RotationSpin::Unrestricted])?;
    let generators = eigenvectors
        .iter()
        .map(|amplitudes| [0, 1].map(|spin| generator(&sets[spin..=spin], &amplitudes[spin..=spin])))
        .collect();
    Ok((stability, generators))
}

/// Returns the stability of the restricted or unrestricted solution with the orbitals `sets`, and
/// the eigenvector of each of its rotations as the [`amplitudes`] of every set.
fn stability(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    sets: &[OrbitalSet<'_>],
    spins: &[RotationSpin],
) -> Result<(Stability, Vec<Vec<Matrix>>), DavidsonError> {
    for set in sets {
        check_bases(system, jk, &set.occupied_coefficients);
    }
    lowest_rotations(
        sets,
        spins,
        |rotations| {
            rotations
                .iter()
                .map(|rotation| sets[rotation.set].energy_difference(rotation))
                .collect()
        },
        |spin, rotations, vectors| hessian_product(jk, sets, spin, rotations, vectors),
    )
}

/// Checks that `system`, `jk` and the `coefficients` of a solution belong together.
///
/// # Panics
///
/// Panics if they don't.
fn check_bases(system: &ScfSystem<'_>, jk: &dyn JkBuilder, coefficients: &Matrix) {
    check_builder(system, jk);
    assert!(
        coefficients.nrows() == system.n_functions(),
        "the solution and the system have different numbers of basis functions"
    );
}

/// Returns the lowest rotation for each symmetry of the rotations of `sets` and each of `spins`,
/// and their eigenvectors as the [`amplitudes`] of every set.
///
/// For the rotations of one symmetry, `diagonal` returns the approximate diagonal of the orbital
/// Hessian, and `product` its product with each column of a matrix whose rows belong to them. The
/// number of iterations is that of the calls of `product`.
fn lowest_rotations(
    sets: &[OrbitalSet<'_>],
    spins: &[RotationSpin],
    diagonal: impl Fn(&[Rotation]) -> Vec<f64>,
    mut product: impl FnMut(RotationSpin, &[Rotation], MatrixRef<'_>) -> Matrix,
) -> Result<(Stability, Vec<Vec<Matrix>>), DavidsonError> {
    let settings = DavidsonSettings {
        n_eigenvalues: 1,
        residual: RESIDUAL,
        max_iterations: MAX_ITERATIONS,
    };
    let mut lowest_rotations = Vec::new();
    let mut n_iterations = 0;
    for (symmetry, rotations) in rotations_by_symmetry(sets) {
        let diagonal = diagonal(&rotations);
        for &spin in spins {
            let apply = |vectors: MatrixRef<'_>| product(spin, &rotations, vectors);
            let lowest = lowest_eigenpairs(&diagonal, apply, &settings)?;
            n_iterations += lowest.n_iterations;
            let rotation = LowestRotation {
                symmetry,
                spin,
                eigenvalue: lowest.values[0],
            };
            let eigenvector = sets
                .iter()
                .enumerate()
                .map(|(index, set)| amplitudes(set, index, &rotations, lowest.vectors.as_ref(), 0))
                .collect();
            lowest_rotations.push((rotation, eigenvector));
        }
    }
    lowest_rotations.sort_by(|(a, _), (b, _)| a.eigenvalue.total_cmp(&b.eigenvalue));
    let (rotations, eigenvectors) = lowest_rotations.into_iter().unzip();
    Ok((Stability { rotations, n_iterations }, eigenvectors))
}

/// Returns the part of the column `column` of `vectors`, whose rows belong to `rotations`, that
/// acts on `set`, the one with the given index: element `(a, i)` belongs to the rotation of the
/// occupied orbital `i` into the empty orbital `a`.
fn amplitudes(set: &OrbitalSet<'_>, index: usize, rotations: &[Rotation], vectors: MatrixRef<'_>, column: usize) -> Matrix {
    let mut x = Matrix::zeros(set.empty_coefficients.ncols(), set.occupied_coefficients.ncols());
    for (row, rotation) in rotations.iter().enumerate().filter(|(_, rotation)| rotation.set == index) {
        for term in &rotation.terms {
            x[(term.empty, term.occupied)] += term.coefficient * vectors[(row, column)];
        }
    }
    x
}

/// Returns the antisymmetric matrix `κ` over all orbitals, the same ones in each of `sets`, whose
/// elements `κ_ai` are the sum of the `amplitudes` of the sets.
fn generator(sets: &[OrbitalSet<'_>], amplitudes: &[Matrix]) -> Matrix {
    let n = sets[0].n_orbitals();
    let mut kappa = Matrix::zeros(n, n);
    for (set, x) in sets.iter().zip(amplitudes) {
        for (i, &occupied) in set.occupied.iter().enumerate() {
            for (a, &empty) in set.empty.iter().enumerate() {
                kappa[(empty, occupied)] += x[(a, i)];
                kappa[(occupied, empty)] -= x[(a, i)];
            }
        }
    }
    kappa
}

/// Returns the product of the orbital Hessian of a restricted or unrestricted solution with each
/// column of `vectors`, whose rows belong to `rotations`, all those of one symmetry.
fn hessian_product(
    jk: &mut dyn JkBuilder,
    sets: &[OrbitalSet<'_>],
    spin: RotationSpin,
    rotations: &[Rotation],
    vectors: MatrixRef<'_>,
) -> Matrix {
    // The change of each set's density to first order, C_a x C_iᵀ and its transpose.
    let density = |column: usize, index: usize, set: &OrbitalSet<'_>| {
        let x = amplitudes(set, index, rotations, vectors, column);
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
        RotationSpin::Restricted => unreachable!("restricted open-shell solutions have their own Hessian"),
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
            let difference = sets[rotation.set].energy_difference(rotation);
            products[(row, column)] = difference * vectors[(row, column)] + coupling;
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
