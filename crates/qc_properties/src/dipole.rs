//! The electric dipole moment.

use std::array;

use qc_molecule::Molecule;
use qc_operator::{
    OperatorMatrix,
    position,
};
use qc_scf::Density;
use qc_shell::AoBasis;

/// Returns the electric dipole moment of `molecule` about the point `origin` (in bohr), in atomic
/// units `e a₀`.
///
/// It is the sum over nuclei and electrons `μ = Σ_A Z_A (R_A − O) − tr(P (r − O))` (Szabo and
/// Ostlund, *Modern Quantum Chemistry*, section 3.4.7), with `P` the density matrix of all
/// electrons and `O` the origin. It points from the negative to the positive charge. Ghost atoms
/// have no nuclear charge.
///
/// The dipole moment of a neutral molecule doesn't depend on the origin. That of an ion with charge
/// `q` does, `μ(O) = μ(0) − q O`, so it only has a meaning together with the origin.
///
/// `density` must be that of the electrons of `molecule` over the functions of `basis`. An error of
/// the density matrix enters the dipole moment linearly, unlike the energy of a self-consistent
/// solution, where it enters squared.
///
/// # Panics
///
/// Panics if `density` and `basis` have different numbers of functions.
///
/// # Examples
///
/// ```
/// use qc_matrix::Matrix;
/// use qc_molecule::{
///     Atom,
///     Element,
///     Molecule,
/// };
/// use qc_properties::dipole_moment;
/// use qc_scf::Density;
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
///
/// // H⁺ and H⁻ at a distance of 2 bohr: both electrons are in an s function on the second atom.
/// let hydrogen = Element::from_symbol("H").unwrap();
/// let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]];
/// let molecule = Molecule::new(positions.map(|r| Atom::new(hydrogen, r)).to_vec(), 0, 1)?;
/// let s = Shell::new(
///     positions[1],
///     0,
///     ShellKind::Spherical,
///     vec![0.8],
///     vec![1.0],
/// )?;
/// let basis = AoBasis::new(vec![s]);
/// let density = Density::closed_shell(Matrix::identity(1).as_ref());
///
/// let [x, y, z] = dipole_moment(&molecule, &basis, &density, [0.0; 3]);
/// assert_eq!([x, y], [0.0, 0.0]);
/// assert!((z + 2.0).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn dipole_moment(molecule: &Molecule, basis: &AoBasis, density: &Density, origin: [f64; 3]) -> [f64; 3] {
    let total = density.total();
    assert_eq!(
        total.nrows(),
        basis.n_functions(),
        "the density matrix and the basis must have the same number of functions"
    );
    let charge = f64::from(molecule.charge());
    array::from_fn(|k| {
        let nuclei: f64 = molecule
            .atoms()
            .iter()
            .map(|atom| f64::from(atom.effective_charge()) * atom.position[k])
            .sum();
        let electrons = total.elementwise_dot(&basis.matrix(&position(k)));
        nuclei - electrons - charge * origin[k]
    })
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        ao_basis,
        molecule,
    };
    use qc_matrix::Matrix;
    use qc_molecule::{
        Atom,
        Element,
    };
    use qc_shell::ShellKind;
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

    /// Returns the RHF dipole moment of `molecule` in cc-pVDZ about the origin.
    fn rhf_dipole(molecule: &Molecule, kind: ShellKind) -> [f64; 3] {
        let (basis, density) = solve(molecule, kind);
        dipole_moment(molecule, &basis, &density, [0.0; 3])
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
            let dipole = rhf_dipole(&reference.molecule(), kind);
            assert_approx_eq!(abs iter => dipole, reference.dipole, PYSCF_TOLERANCE, "{name}");
        }
    }

    #[test]
    fn test_core_potential_vs_pyscf() {
        let (molecule, basis, density) = solve_def2_svp(&RBHE_CATION);
        let dipole = dipole_moment(&molecule, &basis, &density, [0.0; 3]);
        assert_approx_eq!(abs iter => dipole, RBHE_CATION.dipole, PYSCF_TOLERANCE);
    }

    #[test]
    fn test_inversion_symmetry() {
        // The dipole moment of N2 vanishes, wherever the molecule is.
        let n2 = molecule(&[("N", [0.4, -0.3, 0.2]), ("N", [0.4, -0.3, 2.274])], 0, 1);
        assert_approx_eq!(abs iter => rhf_dipole(&n2, ShellKind::Spherical), [0.0; 3], 1e-9);
    }

    #[test]
    fn test_rotation() {
        // Turning HNO by the cyclic exchange x → y → z → x turns its dipole moment likewise.
        let turn = |[x, y, z]: [f64; 3]| [z, x, y];
        let dipole = rhf_dipole(&HNO.molecule_at(turn), ShellKind::Spherical);
        assert_approx_eq!(abs iter => dipole, turn(HNO.dipole), PYSCF_TOLERANCE);
    }

    #[test]
    fn test_origin() {
        // Moving the origin is the same as moving the molecule the other way. Only the dipole
        // moment of the ion changes.
        let origin = [0.5, -1.0, 2.0];
        for (name, reference) in [("H2O", &H2O), ("OH-", &OH_MINUS)] {
            let original = reference.molecule();
            let (basis, density) = solve(&original, ShellKind::Spherical);
            let about_origin = dipole_moment(&original, &basis, &density, origin);

            let moved = reference.molecule_at(|r| array::from_fn(|k| r[k] - origin[k]));
            let of_moved = rhf_dipole(&moved, ShellKind::Spherical);
            assert_approx_eq!(abs iter => about_origin, of_moved, 1e-9, "{name}");

            let charge = f64::from(reference.charge);
            let expected: [f64; 3] = array::from_fn(|k| reference.dipole[k] - charge * origin[k]);
            assert_approx_eq!(abs iter => about_origin, expected, PYSCF_TOLERANCE, "{name}");
        }
    }

    #[test]
    fn test_ghost_atom() {
        // The electrons of H⁻ stay near the nucleus, and the ghost has no nuclear charge: with both
        // electrons in the s functions on the nucleus the dipole moment is that of a charge −1.
        let hydrogen = Element::from_symbol("H").unwrap();
        let position = [0.3, 0.0, 1.0];
        let atoms = vec![Atom::new(hydrogen, position), Atom::ghost(hydrogen, [0.0, 0.0, 4.0])];
        let hydride = Molecule::new(atoms, -1, 1).unwrap();
        let basis = ao_basis(&hydride, CC_PVDZ_HCNO, ShellKind::Spherical);
        let occupied = Matrix::from_fn(basis.n_functions(), 1, |i, _| if i == 0 { 1.0 } else { 0.0 });
        let density = Density::closed_shell(occupied.as_ref());
        let dipole = dipole_moment(&hydride, &basis, &density, [0.0; 3]);
        assert_approx_eq!(abs iter => dipole, position.map(|x| -x), 1e-13);
    }

    #[test]
    #[should_panic(expected = "the density matrix and the basis must have the same number of functions")]
    fn test_wrong_density_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let density = Density::closed_shell(Matrix::identity(1).as_ref());
        dipole_moment(&h2, &basis, &density, [0.0; 3]);
    }
}
