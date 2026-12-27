//! Charges of the atoms from a population analysis.

use qc_matrix::{
    EigenError,
    Matrix,
    SymmetricEigen,
};
use qc_molecule::Molecule;
use qc_scf::Density;
use qc_shell::AoBasis;
use qc_symmetry::{
    Symmetry,
    SymmetryAdaptedBasis,
};

/// Returns the Mulliken charge of every atom of `molecule`, in units of `e`.
///
/// The charge of atom `A` is `q_A = Z_A − Σ_{μ∈A} (P S)_μμ` with the density matrix `P` of all
/// electrons and the overlap matrix `S` (Szabo and Ostlund, *Modern Quantum Chemistry*,
/// section 3.4.7). An atom gets the electrons in its own functions, and half of those in the
/// overlap with functions of other atoms, however different the atoms are. Populations of
/// functions can be negative, and with diffuse functions the charges can be far from what is
/// chemically reasonable. They have no limit as the basis grows, so compare them only within one
/// basis set.
///
/// The charges add up to that of the molecule. Ghost atoms have no nuclear charge, so theirs is
/// minus the number of electrons in their functions. If several atoms are at the same point, all
/// functions there count for the one that isn't a ghost, or for the first if all are.
///
/// `overlap` and `density` must be those of `basis`.
///
/// # Panics
///
/// Panics if `overlap` or `density` don't have the size of `basis`, or a shell of `basis` is not at
/// the position of an atom.
///
/// # Examples
///
/// Two s functions with the overlap `s` and two electrons in the first. Mulliken's charges give
/// both to the first atom. Löwdin's orthogonal functions are mixtures of the two, so the second
/// atom gets `1 − √(1 − s²)` electrons.
///
/// ```
/// use qc_matrix::Matrix;
/// use qc_molecule::{
///     Atom,
///     Element,
///     Molecule,
/// };
/// use qc_operator::{
///     OperatorMatrix,
///     overlap,
/// };
/// use qc_properties::{
///     lowdin_charges,
///     mulliken_charges,
/// };
/// use qc_scf::Density;
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
///
/// let hydrogen = Element::from_symbol("H").unwrap();
/// let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
/// let molecule = Molecule::new(positions.map(|r| Atom::new(hydrogen, r)).to_vec(), 0, 1)?;
/// let s = |r| Shell::new(r, 0, ShellKind::Spherical, vec![0.5], vec![1.0]);
/// let basis = AoBasis::new(vec![s(positions[0])?, s(positions[1])?]);
/// let overlap = basis.matrix(&overlap());
/// let first = Matrix::from_column_major(2, 1, vec![1.0, 0.0]);
/// let density = Density::closed_shell(first.as_ref());
///
/// let mulliken = mulliken_charges(&molecule, &basis, &overlap, &density);
/// assert!((mulliken[0] + 1.0).abs() < 1e-14 && (mulliken[1] - 1.0).abs() < 1e-14);
///
/// let lowdin = lowdin_charges(&molecule, &basis, &overlap, &density)?;
/// let expected = (1.0 - overlap[(0, 1)].powi(2)).sqrt();
/// assert!((lowdin[0] + expected).abs() < 1e-14 && (lowdin[1] - expected).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn mulliken_charges(molecule: &Molecule, basis: &AoBasis, overlap: &Matrix, density: &Density) -> Vec<f64> {
    let total = density.total();
    assert_sizes(basis, overlap, &total);
    // Both matrices are symmetric, so (P S)_μμ is the product of their columns μ.
    let populations =
        (0..basis.n_functions()).map(|i| (0..basis.n_functions()).map(|j| total[(j, i)] * overlap[(j, i)]).sum::<f64>());
    charges(molecule, basis, populations)
}

/// Returns the Löwdin charge of every atom of `molecule`, in units of `e`.
///
/// The charge of atom `A` is `q_A = Z_A − Σ_{μ∈A} (S^½ P S^½)_μμ` (Szabo and Ostlund, *Modern
/// Quantum Chemistry*, section 3.4.7): the electrons are counted in the orthonormal functions
/// closest to the basis functions, each of which belongs to the atom of its basis function. These
/// populations are never negative. Otherwise what is said about [`mulliken_charges`] holds here
/// too, including ghost atoms and atoms at the same point, and its example shows both.
///
/// `S` and `P` refer to functions that are orthonormal within each shell. Spherical functions are.
/// The functions of a Cartesian shell are first combined into its normalised `r^{2k} S_{l−2k,m}`.
/// With the Cartesian functions themselves the charges would depend on the orientation of the
/// molecule.
///
/// Linearly dependent basis functions are no problem, because the inverse of `S` isn't needed.
///
/// # Errors
///
/// Returns an [`EigenError`] if the overlap matrix cannot be diagonalised.
///
/// # Panics
///
/// Panics if `overlap` or `density` don't have the size of `basis`, or a shell of `basis` is not at
/// the position of an atom.
pub fn lowdin_charges(
    molecule: &Molecule,
    basis: &AoBasis,
    overlap: &Matrix,
    density: &Density,
) -> Result<Vec<f64>, EigenError> {
    let total = density.total();
    assert_sizes(basis, overlap, &total);

    // Without symmetry, column i of U is a function of the same shell as basis function i.
    let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, basis);
    let u = adapted.transform();
    let root = square_root(&(u.transpose() * overlap * u))?;
    // Over the functions U the density matrix is U⁻¹ P U⁻ᵀ. They are orthonormal in the overlaps
    // within the shells, so U⁻¹ = Uᵀ S_shells.
    let to_orthogonal = root * u.transpose() * &within_shells(overlap, basis);
    let half = &to_orthogonal * &total;
    let populations = (0..basis.n_functions()).map(|i| {
        (0..basis.n_functions())
            .map(|j| half[(i, j)] * to_orthogonal[(i, j)])
            .sum::<f64>()
    });
    Ok(charges(molecule, basis, populations))
}

fn assert_sizes(basis: &AoBasis, overlap: &Matrix, density: &Matrix) {
    let n = basis.n_functions();
    for (name, matrix) in [("overlap", overlap), ("density", density)] {
        assert_eq!(
            (matrix.nrows(), matrix.ncols()),
            (n, n),
            "the {name} matrix must be square over the {n} basis functions"
        );
    }
}

/// Returns the nuclear charges minus the `populations` of the basis functions on each atom.
fn charges(molecule: &Molecule, basis: &AoBasis, populations: impl Iterator<Item = f64>) -> Vec<f64> {
    let atoms = molecule.atoms();
    let mut charges: Vec<f64> = atoms.iter().map(|atom| f64::from(atom.effective_charge())).collect();
    let mut populations = populations;
    for (index, shell) in basis.shells().iter().enumerate() {
        let here = |ghost| {
            atoms
                .iter()
                .position(|atom| atom.position == shell.center() && atom.ghost == ghost)
        };
        let atom = here(false)
            .or_else(|| here(true))
            .unwrap_or_else(|| panic!("shell {index} is not at the position of an atom"));
        charges[atom] -= populations.by_ref().take(shell.n_functions()).sum::<f64>();
    }
    charges
}

/// Returns the square root of a positive semidefinite matrix.
fn square_root(matrix: &Matrix) -> Result<Matrix, EigenError> {
    let SymmetricEigen { values, vectors } = matrix.as_ref().symmetric_eigen()?;
    // Rounding can make an eigenvalue that should be zero slightly negative.
    let scaled = Matrix::from_fn(vectors.nrows(), vectors.ncols(), |i, k| {
        vectors[(i, k)] * values[k].max(0.0).sqrt()
    });
    Ok(scaled * vectors.transpose())
}

/// Returns `overlap` without the elements between functions of different shells.
fn within_shells(overlap: &Matrix, basis: &AoBasis) -> Matrix {
    let mut within = Matrix::zeros(overlap.nrows(), overlap.ncols());
    for shell in 0..basis.shells().len() {
        for j in basis.functions(shell) {
            for i in basis.functions(shell) {
                within[(i, j)] = overlap[(i, j)];
            }
        }
    }
    within
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::molecule;
    use qc_molecule::{
        Atom,
        Element,
    };
    use qc_operator::{
        OperatorMatrix,
        overlap,
    };
    use qc_shell::{
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::reference_values::{
        CO,
        H2O,
        H2O_CARTESIAN,
        H2O_GHOST,
        HNO,
        OH_MINUS,
        RBHE_CATION,
    };
    use crate::test_utils::{
        PYSCF_TOLERANCE,
        solve,
        solve_def2_svp,
    };

    /// Returns the Mulliken and Löwdin charges.
    fn both(molecule: &Molecule, basis: &AoBasis, density: &Density) -> [Vec<f64>; 2] {
        let overlap = basis.matrix(&overlap());
        [
            mulliken_charges(molecule, basis, &overlap, density),
            lowdin_charges(molecule, basis, &overlap, density).unwrap(),
        ]
    }

    #[test]
    fn test_vs_pyscf() {
        for (name, reference, kind) in [
            ("H2O", &H2O, ShellKind::Spherical),
            ("Cartesian H2O", &H2O_CARTESIAN, ShellKind::Cartesian),
            ("H2O with a ghost", &H2O_GHOST, ShellKind::Spherical),
            ("CO", &CO, ShellKind::Spherical),
            ("HNO", &HNO, ShellKind::Spherical),
            ("OH-", &OH_MINUS, ShellKind::Spherical),
        ] {
            let molecule = reference.molecule();
            let (basis, density) = solve(&molecule, kind);
            let [mulliken, lowdin] = both(&molecule, &basis, &density);
            assert_approx_eq!(abs iter => &mulliken, reference.mulliken, PYSCF_TOLERANCE, "{name}, Mulliken");
            assert_approx_eq!(abs iter => &lowdin, reference.lowdin, PYSCF_TOLERANCE, "{name}, Löwdin");
            for charges in [mulliken, lowdin] {
                let sum: f64 = charges.iter().sum();
                assert_approx_eq!(abs => sum, f64::from(reference.charge), 1e-11, "{name}, sum");
            }
        }
    }

    #[test]
    fn test_core_potential_vs_pyscf() {
        let (molecule, basis, density) = solve_def2_svp(&RBHE_CATION);
        let [mulliken, lowdin] = both(&molecule, &basis, &density);
        assert_approx_eq!(abs iter => mulliken, RBHE_CATION.mulliken, PYSCF_TOLERANCE);
        assert_approx_eq!(abs iter => lowdin, RBHE_CATION.lowdin, PYSCF_TOLERANCE);
    }

    #[test]
    fn test_equal_atoms() {
        let n2 = molecule(&[("N", [0.4, -0.3, 0.2]), ("N", [0.4, -0.3, 2.274])], 0, 1);
        let (basis, density) = solve(&n2, ShellKind::Spherical);
        for charges in both(&n2, &basis, &density) {
            assert_approx_eq!(abs iter => charges, [0.0; 2], 1e-9);
        }
    }

    #[test]
    fn test_cartesian_rotation() {
        // Turned by an angle that mixes the Cartesian d functions with each other.
        let (sin, cos) = 0.6_f64.sin_cos();
        let turned = H2O_CARTESIAN.molecule_at(|[x, y, z]| [cos * x - sin * y, sin * x + cos * y, z]);
        let (basis, density) = solve(&turned, ShellKind::Cartesian);
        let [mulliken, lowdin] = both(&turned, &basis, &density);
        assert_approx_eq!(abs iter => mulliken, H2O_CARTESIAN.mulliken, PYSCF_TOLERANCE);
        assert_approx_eq!(abs iter => lowdin, H2O_CARTESIAN.lowdin, PYSCF_TOLERANCE);
    }

    #[test]
    fn test_linearly_dependent_basis() {
        // A second, unoccupied copy of all functions of water makes the overlap matrix singular.
        // Mulliken's charges don't notice functions without electrons, Löwdin's still add up.
        let water = H2O.molecule();
        let (basis, density) = solve(&water, ShellKind::Spherical);
        let n = basis.n_functions();
        let doubled: AoBasis = basis.shells().iter().chain(basis.shells()).cloned().collect();
        let alpha = Matrix::from_fn(
            2 * n,
            2 * n,
            |i, j| {
                if i < n && j < n { density.alpha()[(i, j)] } else { 0.0 }
            },
        );
        let [mulliken, lowdin] = both(&water, &doubled, &Density::from_closed_shell_alpha(alpha));
        assert_approx_eq!(abs iter => mulliken, H2O.mulliken, PYSCF_TOLERANCE);
        // Each function and its copy share their electrons, on the same atom. Eigenvalues that
        // should be zero are about 1e-16, so their square roots are about 1e-8.
        assert_approx_eq!(abs iter => lowdin, H2O.lowdin, 1e-6);
    }

    #[test]
    fn test_ghost_at_nucleus() {
        // Functions at a point shared by a ghost and a nucleus count for the nucleus.
        let hydrogen = Element::from_symbol("H").unwrap();
        let atoms = vec![Atom::ghost(hydrogen, [0.0; 3]), Atom::new(hydrogen, [0.0; 3])];
        let hydride = Molecule::new(atoms, -1, 1).unwrap();
        let s = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.8], vec![1.0]).unwrap();
        let density = Density::closed_shell(Matrix::identity(1).as_ref());
        for charges in both(&hydride, &AoBasis::new(vec![s]), &density) {
            assert_approx_eq!(abs iter => charges, [0.0, -1.0], 1e-14);
        }
    }

    #[test]
    #[should_panic(expected = "shell 0 is not at the position of an atom")]
    fn test_shell_without_atom_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let s = Shell::new([0.0, 0.0, 0.7], 0, ShellKind::Spherical, vec![0.8], vec![1.0]).unwrap();
        let density = Density::closed_shell(Matrix::identity(1).as_ref());
        both(&h2, &AoBasis::new(vec![s]), &density);
    }

    #[test]
    #[should_panic(expected = "the density matrix must be square over the 1 basis functions")]
    fn test_wrong_density_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let s = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.8], vec![1.0]).unwrap();
        let density = Density::closed_shell(Matrix::identity(2).as_ref());
        both(&h2, &AoBasis::new(vec![s]), &density);
    }

    #[test]
    fn test_not_finite() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let s = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.8], vec![1.0]).unwrap();
        let density = Density::closed_shell(Matrix::identity(1).as_ref());
        let overlap = Matrix::from_column_major(1, 1, vec![f64::NAN]);
        let result = lowdin_charges(&h2, &AoBasis::new(vec![s]), &overlap, &density);
        assert_eq!(result.unwrap_err(), EigenError::NotFinite);
    }
}
