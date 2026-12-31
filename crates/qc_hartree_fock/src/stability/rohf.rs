//! The curvature of the energy at restricted open-shell solutions.

use qc_iteration::DavidsonError;
use qc_jk::{
    JkBuilder,
    JkRequest,
};
use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_scf::ScfSystem;

use crate::RohfResult;
use crate::common::energy_and_focks;

use super::rotations::{
    OrbitalSet,
    Rotation,
};
use super::{
    RotationKind,
    RotationSpin,
    Stability,
    amplitudes,
    check_bases,
    first_order_matrices,
    generator,
    lowest_rotations,
};

/// Finds out whether `solution`, the result of [`rohf`](crate::rohf) for `system`, is a minimum of
/// the energy among the restricted open-shell determinants.
///
/// Three kinds of rotations change such a determinant: those between closed and open, closed and
/// empty, and open and empty orbitals. Each one turns the orbitals of both spins together. For the
/// rotation `exp(κ)` with the antisymmetric matrix `κ`, the energy changes to second order by
///
/// `½ Σ_σ (tr δP^σ δF^σ + tr F^σ [κ, [κ, P^σ]])`
///
/// with the changes to first order `δP^σ = [κ, P^σ]` of the density of spin `σ` and
/// `δF^σ = J[δP^α + δP^β] − K[δP^σ]` of its Fock matrix, all in the basis of the orbitals. `κ` is
/// real, or `i` times a symmetric matrix for [imaginary](RotationKind::Imaginary) rotations.
/// [`LowestRotation::eigenvalue`](crate::LowestRotation::eigenvalue) refers to rotations normalised
/// over the electrons of both spins: a rotation between a closed and an empty orbital, which
/// changes the orbitals of two electrons, counts twice. Without open orbitals the eigenvalues are
/// therefore those of the [singlet](RotationSpin::Singlet) rotations of
/// [`rhf_stability`](crate::rhf_stability).
///
/// A solution with open orbitals is not compared with unrestricted determinants. It is in general
/// not a stationary point among them, so [`uhf`](crate::uhf) gives a lower energy whether or not
/// this solution is a minimum. Without open orbitals, `rhf_stability` compares with them. What real
/// and imaginary rotations are for orbitals with a definite angular momentum is described there
/// too.
///
/// In a Π state with one electron or hole in a real orbital such as πx, the energy can decrease by
/// an imaginary rotation towards the solution with `π+`.
///
/// The lowest eigenvalue is computed for each symmetry of rotations by
/// [`lowest_eigenpairs`](qc_iteration::lowest_eigenpairs), with one call of `jk` per iteration, after
/// one for the Fock matrices of `solution`.
///
/// # Errors
///
/// Returns a [`DavidsonError`] if the iterations for an eigenvalue don't converge.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases or are for different kinds of orbitals, or if
/// `solution` has another number of basis functions.
pub fn rohf_stability(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &RohfResult,
) -> Result<Stability, DavidsonError> {
    let (stability, _) = analyse_rohf(system, jk, solution)?;
    Ok(stability)
}

/// Returns the stability of `solution`, and for each of its real rotations the matrix `κ` of the
/// rotation `exp(θ κ)` of the orbitals. There is `None` for imaginary ones.
pub(super) fn analyse_rohf(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    solution: &RohfResult,
) -> Result<(Stability, Vec<Option<Matrix>>), DavidsonError> {
    let hessian = RestrictedOpenHessian::new(system, jk, solution);
    let (mut stability, eigenvectors) = lowest_rotations(
        &hessian.sets,
        &[RotationSpin::Restricted],
        |rotations| hessian.diagonal(rotations),
        |kind, _, rotations, vectors| hessian.product(jk, kind, rotations, vectors),
    )?;
    // The Fock matrices of the solution.
    stability.n_iterations += 1;
    let generators = stability.rotations.iter().zip(eigenvectors);
    let generators = generators
        .map(|(rotation, x)| (rotation.kind == RotationKind::Real).then(|| hessian.generator(rotation.kind, x)))
        .collect();
    Ok((stability, generators))
}

/// The orbital Hessian of a restricted open-shell solution, see [`rohf_stability`].
pub(super) struct RestrictedOpenHessian<'a> {
    /// The orbitals between which there are rotations: closed and open, closed and empty, open and
    /// empty.
    pub(super) sets: [OrbitalSet<'a>; 3],
    /// The coefficients of all orbitals.
    coefficients: &'a Matrix,
    /// The number of electrons, 0 or 1, in every orbital, for spin up and spin down.
    occupations: [Vec<f64>; 2],
    /// The Fock matrices of spin up and spin down in the basis of the orbitals.
    focks: [Matrix; 2],
}

/// The element of `κ` for each set of [`RestrictedOpenHessian`] that belongs to a normalised
/// rotation. Rotations between closed and empty orbitals change two electrons.
const AMPLITUDES: [f64; 3] = [1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0];

impl<'a> RestrictedOpenHessian<'a> {
    /// Calls `jk` once.
    pub(super) fn new(system: &ScfSystem<'_>, jk: &mut dyn JkBuilder, solution: &'a RohfResult) -> Self {
        let orbitals = &solution.orbitals;
        let coefficients = orbitals.coefficients();
        check_bases(system, jk, coefficients);
        let (closed, open) = (&solution.closed, &solution.open);
        let empty: Vec<usize> = (0..orbitals.len())
            .filter(|i| !closed.contains(i) && !open.contains(i))
            .collect();
        let occupation = |is_occupied: &dyn Fn(&usize) -> bool| {
            (0..orbitals.len()).map(|i| if is_occupied(&i) { 1.0 } else { 0.0 }).collect()
        };
        let (_, focks) = energy_and_focks(system, jk, &solution.density);
        Self {
            sets: [
                OrbitalSet::between(orbitals, closed, open),
                OrbitalSet::between(orbitals, closed, &empty),
                OrbitalSet::between(orbitals, open, &empty),
            ],
            coefficients,
            occupations: [
                occupation(&|i| closed.contains(i) || open.contains(i)),
                occupation(&|i| closed.contains(i)),
            ],
            focks: focks.map(|fock| coefficients.transpose() * &fock * coefficients),
        }
    }

    /// Returns the diagonal elements for `rotations` without the Coulomb and exchange integrals.
    fn diagonal(&self, rotations: &[Rotation]) -> Vec<f64> {
        rotations
            .iter()
            .map(|rotation| {
                // The terms of a rotation are degenerate.
                let (from, to) = self.sets[rotation.set].orbitals_of(&rotation.terms[0]);
                let difference: f64 = self
                    .occupations
                    .iter()
                    .zip(&self.focks)
                    .map(|(n, fock)| (n[from] - n[to]) * (fock[(to, to)] - fock[(from, from)]))
                    .sum();
                AMPLITUDES[rotation.set].powi(2) * difference
            })
            .collect()
    }

    /// Returns the matrix `κ`, or `κ/i` if it is imaginary, of the normalised rotation with the
    /// [`amplitudes`] `x` of every set.
    fn generator(&self, kind: RotationKind, mut x: Vec<Matrix>) -> Matrix {
        for (x, factor) in x.iter_mut().zip(AMPLITUDES) {
            x.as_mut_slice().iter_mut().for_each(|element| *element *= factor);
        }
        generator(kind, &self.sets, &x)
    }

    /// Returns the product of the Hessian with each column of `vectors`, whose rows belong to
    /// `rotations`, all those of one symmetry and the given `kind`.
    pub(super) fn product(
        &self,
        jk: &mut dyn JkBuilder,
        kind: RotationKind,
        rotations: &[Rotation],
        vectors: MatrixRef<'_>,
    ) -> Matrix {
        let generators: Vec<Matrix> = (0..vectors.ncols())
            .map(|column| {
                let of_set = |(index, set)| amplitudes(set, index, rotations, vectors, column);
                self.generator(kind, self.sets.iter().enumerate().map(of_set).collect())
            })
            .collect();
        // [κ, P^σ], for each generator that of spin up and of spin down. For imaginary rotations it
        // is this antisymmetric matrix times i, as κ is the symmetric one times i.
        let density_changes: Vec<Matrix> = generators
            .iter()
            .flat_map(|kappa| self.occupations.iter().map(move |n| commutator_with_diagonal(kappa, n)))
            .collect();
        let in_ao_basis: Vec<Matrix> = density_changes
            .iter()
            .map(|change| self.coefficients * change * self.coefficients.transpose())
            .collect();
        let densities: Vec<MatrixRef<'_>> = in_ao_basis.iter().map(Matrix::as_ref).collect();
        let built = first_order_matrices(jk, kind, &densities, JkRequest::JK);
        // For imaginary rotations both κ and W below are to be multiplied by i.
        let sign = match kind {
            RotationKind::Real => 1.0,
            RotationKind::Imaginary => -1.0,
        };

        let mut products = Matrix::zeros(rotations.len(), vectors.ncols());
        for (column, kappa) in generators.iter().enumerate() {
            // The energy to second order is ½ tr κ W with
            //
            //     W = Σ_σ [P^σ, δF^σ + ½ [F^σ, κ]] + ½ [δP^σ, F^σ].
            //
            // The elements pq and qp contribute equally, so its derivative with respect to κ_pq is
            // 2 W_qp.
            let mut w = Matrix::zeros(kappa.nrows(), kappa.ncols());
            let of_column = 2 * column..2 * column + 2;
            let (density_changes, built) = (&density_changes[of_column.clone()], &built[of_column]);
            for spin in 0..2 {
                let fock = &self.focks[spin];
                let mut change = Matrix::zeros(self.coefficients.nrows(), self.coefficients.nrows());
                for j in built.iter().filter_map(|jk| jk.j.as_ref()) {
                    change.add_scaled(1.0, j);
                }
                let k = built[spin].k.as_ref();
                change.add_scaled(-1.0, k.expect("a J/K builder returns the requested exchange matrix"));
                let mut change = self.coefficients.transpose() * &change * self.coefficients;
                change.add_scaled(0.5, &commutator(fock, kappa));
                // [P, X] = −[X, P]
                w.add_scaled(-1.0, &commutator_with_diagonal(&change, &self.occupations[spin]));
                w.add_scaled(0.5, &commutator(&density_changes[spin], fock));
            }
            for (row, rotation) in rotations.iter().enumerate() {
                let coupling: f64 = rotation
                    .terms
                    .iter()
                    .map(|term| term.coefficient * w[self.sets[rotation.set].orbitals_of(term)])
                    .sum();
                products[(row, column)] = sign * AMPLITUDES[rotation.set] * coupling;
            }
        }
        products
    }
}

/// Returns `a b − b a`.
fn commutator(a: &Matrix, b: &Matrix) -> Matrix {
    a * b - b * a
}

/// Returns `a d − d a` for the diagonal matrix `d` with the elements `diagonal`.
fn commutator_with_diagonal(a: &Matrix, diagonal: &[f64]) -> Matrix {
    Matrix::from_fn(a.nrows(), a.ncols(), |p, q| a[(p, q)] * (diagonal[q] - diagonal[p]))
}
