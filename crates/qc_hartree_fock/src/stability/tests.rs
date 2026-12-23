use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    STO_3G,
    ao_basis,
    molecule,
};
use qc_molecule::Molecule;
use qc_scf::{
    Convergence,
    ScfSettings,
};
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::{
    Parity,
    PlanarSymmetry,
    Reflection,
    Symmetry,
};
use qc_utils::assert_approx_eq;

use super::reference_values::{
    H2_STABLE,
    H2_STRETCHED,
    H2_UNSTABLE,
    N2,
    N2_STRETCHED,
    O2_TRIPLET,
    OH_DOUBLET,
    WATER,
};
use super::*;
use crate::test_utils::{
    PYSCF_TOLERANCE,
    SUGGESTED,
    TIGHT,
    setup_with,
};
use crate::{
    UhfSettings,
    rhf,
    uhf,
};

/// Absolute tolerance for eigenvalues against PySCF, in Eₕ. The iterations end with residuals up
/// to 1e-5, and the square of that over the distance to the next eigenvalue is the error.
const EIGENVALUE_TOLERANCE: f64 = 1e-8;

/// A molecule with the lowest eigenvalues of its orbital Hessian.
pub(super) struct StabilityReference {
    /// Symbols and positions in bohr.
    pub(super) atoms: &'static [(&'static str, [f64; 3])],
    /// Singlets are solved by RHF, others by UHF.
    pub(super) multiplicity: u32,
    pub(super) energy: f64,
    /// The number of all eigenvalues, for rotations of both spins.
    pub(super) n_rotations: usize,
    pub(super) lowest: &'static [f64],
}

/// The eigenvalues of the rotations of one symmetry.
struct Spectrum {
    symmetry: RotationSymmetry,
    spin: RotationSpin,
    values: Vec<f64>,
}

impl StabilityReference {
    fn system(&self) -> (Molecule, AoBasis) {
        let molecule = molecule(self.atoms, 0, self.multiplicity);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        (molecule, basis)
    }
}

/// Solves `molecule` by RHF if it is a singlet and by UHF otherwise. Returns the energy, the
/// stability and all eigenvalues, from the complete Hessian of each symmetry.
fn analyse(
    molecule: &Molecule,
    basis: &AoBasis,
    symmetry: &Symmetry,
    convergence: Convergence,
) -> (f64, Stability, Vec<Spectrum>) {
    let (system, mut jk) = setup_with(molecule, basis, symmetry);
    if molecule.multiplicity() == 1 {
        let solution = rhf(&system, &mut jk, &ScfSettings::new(convergence)).unwrap();
        let sets = [OrbitalSet::new(&solution.orbitals, &solution.occupied)];
        let spectra = complete_spectra(&mut jk, &sets, &[RotationSpin::Singlet, RotationSpin::Triplet]);
        (solution.energy, rhf_stability(&system, &mut jk, &solution).unwrap(), spectra)
    } else {
        let solution = uhf(&system, &mut jk, &UhfSettings::new(convergence)).unwrap();
        let sets = [&solution.alpha, &solution.beta].map(|set| OrbitalSet::new(&set.orbitals, &set.occupied));
        let spectra = complete_spectra(&mut jk, &sets, &[RotationSpin::Unrestricted]);
        (solution.energy, uhf_stability(&system, &mut jk, &solution).unwrap(), spectra)
    }
}

fn complete_spectra(jk: &mut dyn JkBuilder, sets: &[OrbitalSet<'_>], spins: &[RotationSpin]) -> Vec<Spectrum> {
    let mut spectra = Vec::new();
    for (symmetry, rotations) in rotations_by_symmetry(sets) {
        for &spin in spins {
            let unit_vectors = Matrix::identity(rotations.len());
            let hessian = hessian_product(jk, sets, spin, &rotations, unit_vectors.as_ref());
            assert_approx_eq!(abs mat => hessian, hessian.transpose(), 1e-12);
            spectra.push(Spectrum {
                symmetry,
                spin,
                values: hessian.as_ref().symmetric_eigen().unwrap().values,
            });
        }
    }
    spectra
}

/// All eigenvalues in ascending order, those of `Λ > 0` twice.
fn all_values(spectra: &[Spectrum]) -> Vec<f64> {
    let mut values: Vec<f64> = spectra
        .iter()
        .flat_map(|spectrum| {
            let is_pair = matches!(spectrum.symmetry, RotationSymmetry::Linear { lambda: 1.., .. });
            spectrum.values.repeat(if is_pair { 2 } else { 1 })
        })
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

/// Checks that the iterations find the lowest eigenvalue of every symmetry.
fn check_lowest(name: &str, stability: &Stability, spectra: &[Spectrum]) {
    assert_eq!(stability.rotations.len(), spectra.len(), "{name}");
    for spectrum in spectra {
        let rotation = stability
            .rotations
            .iter()
            .find(|rotation| (rotation.symmetry, rotation.spin) == (spectrum.symmetry, spectrum.spin))
            .unwrap();
        let message = format!("{name}, {} {:?}", spectrum.symmetry, spectrum.spin);
        assert_approx_eq!(abs => rotation.eigenvalue, spectrum.values[0], EIGENVALUE_TOLERANCE, "{message}");
    }
    assert!(stability.rotations.is_sorted_by_key(|rotation| rotation.eigenvalue));
}

/// The plane x = 0 as the only symmetry of a molecule along z.
fn plane() -> Symmetry {
    Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]))
}

/// Checks `reference` with the full symmetry, or a plane for a Π state, and without any.
fn check_vs_pyscf(name: &str, reference: &StabilityReference) {
    let (molecule, basis) = reference.system();
    let symmetry = if name == "OH" {
        plane()
    } else {
        Symmetry::detect(&molecule, &basis)
    };
    let mut without_symmetry = Vec::new();
    for symmetry in [Symmetry::None, symmetry] {
        let name = format!("{name}, {symmetry:?}");
        let (energy, stability, spectra) = analyse(&molecule, &basis, &symmetry, TIGHT);
        assert_approx_eq!(abs => energy, reference.energy, PYSCF_TOLERANCE, "{name}");
        let values = all_values(&spectra);
        assert_eq!(values.len(), reference.n_rotations, "{name}");
        assert_approx_eq!(
            abs iter => values[..reference.lowest.len()], reference.lowest, EIGENVALUE_TOLERANCE, "{name}"
        );
        // The symmetries together have every eigenvalue, not only the lowest.
        if without_symmetry.is_empty() {
            without_symmetry = values;
        } else {
            assert_approx_eq!(abs iter => values, without_symmetry, EIGENVALUE_TOLERANCE, "{name}");
        }
        check_lowest(&name, &stability, &spectra);
        let lowest = stability.lowest().unwrap().eigenvalue;
        assert_approx_eq!(abs => lowest, reference.lowest[0], EIGENVALUE_TOLERANCE, "{name}");
        assert_eq!(stability.is_stable(), reference.lowest[0] > -1e-5, "{name}");
    }
}

#[test]
fn test_h2_vs_pyscf() {
    // The bond length from which RHF is unstable lies between 2.2 and 2.4.
    check_vs_pyscf("H2, 2.2", &H2_STABLE);
    check_vs_pyscf("H2, 2.4", &H2_UNSTABLE);
    check_vs_pyscf("H2, 5.0", &H2_STRETCHED);
}

#[test]
fn test_water_vs_pyscf() {
    check_vs_pyscf("H2O", &WATER);
}

#[test]
fn test_n2_vs_pyscf() {
    check_vs_pyscf("N2, 2.074", &N2);
    check_vs_pyscf("N2, 3.0", &N2_STRETCHED);
}

#[test]
fn test_uhf_vs_pyscf() {
    check_vs_pyscf("O2", &O2_TRIPLET);
    // The unpaired π electron has no preferred direction, so an eigenvalue is zero.
    check_vs_pyscf("OH", &OH_DOUBLET);
}

/// The unstable rotations by symmetry and spin, in ascending eigenvalue.
fn unstable(stability: &Stability) -> Vec<(String, RotationSpin)> {
    let unstable = stability.rotations.iter().filter(|rotation| !rotation.is_stable());
    unstable
        .map(|rotation| (rotation.symmetry.to_string(), rotation.spin))
        .collect()
}

#[test]
fn test_symmetries_of_instabilities() {
    let triplet = |symmetry: &str| (symmetry.to_owned(), RotationSpin::Triplet);
    let (h2, basis) = H2_STRETCHED.system();
    let (_, stability, _) = analyse(&h2, &basis, &Symmetry::detect(&h2, &basis), SUGGESTED);
    // From σg to σu.
    assert_eq!(unstable(&stability), [triplet("Σu⁺")]);
    assert!(!stability.lowest().unwrap().symmetry.is_totally_symmetric());

    // With a plane as symmetry the same rotation keeps it.
    let (_, stability, _) = analyse(&h2, &basis, &plane(), SUGGESTED);
    assert_eq!(unstable(&stability), [triplet("A′")]);
    assert!(stability.lowest().unwrap().symmetry.is_totally_symmetric());
}

#[test]
fn test_tilted_molecule() {
    // The bond in a general direction and away from the origin.
    let half_bond = 1.5;
    let direction = [2.0 / 7.0, 3.0 / 7.0, 6.0 / 7.0];
    let atom = |sign: f64| ("N", direction.map(|x| 0.4 + sign * half_bond * x));
    let tilted = molecule(&[atom(-1.0), atom(1.0)], 0, 1);
    let basis = ao_basis(&tilted, CC_PVDZ_HCNO, ShellKind::Spherical);
    let (_, stability, spectra) = analyse(&tilted, &basis, &Symmetry::detect(&tilted, &basis), TIGHT);
    let values = all_values(&spectra);
    assert_approx_eq!(abs iter => values[..10], N2_STRETCHED.lowest, EIGENVALUE_TOLERANCE);
    check_lowest("tilted N2", &stability, &spectra);
}

#[test]
fn test_suggested_convergence_suffices() {
    for reference in [&WATER, &N2_STRETCHED, &O2_TRIPLET] {
        let (molecule, basis) = reference.system();
        let (_, stability, _) = analyse(&molecule, &basis, &Symmetry::detect(&molecule, &basis), SUGGESTED);
        let lowest = stability.lowest().unwrap().eigenvalue;
        assert_approx_eq!(abs => lowest, reference.lowest[0], 1e-6);
    }
}

#[test]
fn test_no_empty_orbitals() {
    // H⁻ with a single function.
    let anion = molecule(&[("H", [0.0; 3])], -1, 1);
    let basis = ao_basis(&anion, STO_3G, ShellKind::Spherical);
    let (_, stability, _) = analyse(&anion, &basis, &Symmetry::None, TIGHT);
    assert_eq!(stability.lowest(), None);
    assert!(stability.is_stable());
}

#[test]
fn test_symmetry_display() {
    let linear = |lambda, parity, reflection| RotationSymmetry::Linear {
        lambda,
        parity,
        reflection,
    };
    let (even, odd) = (Some(Reflection::Even), Some(Reflection::Odd));
    for (symmetry, text, is_totally_symmetric) in [
        (RotationSymmetry::A, "A", true),
        (RotationSymmetry::Planar(Reflection::Even), "A′", true),
        (RotationSymmetry::Planar(Reflection::Odd), "A″", false),
        (linear(0, None, even), "Σ⁺", true),
        (linear(0, Some(Parity::Gerade), even), "Σg⁺", true),
        (linear(0, Some(Parity::Gerade), odd), "Σg⁻", false),
        (linear(0, Some(Parity::Ungerade), even), "Σu⁺", false),
        (linear(1, Some(Parity::Ungerade), None), "Πu", false),
        (linear(2, None, None), "Δ", false),
        (linear(7, Some(Parity::Gerade), None), "Λ7g", false),
    ] {
        assert_eq!(symmetry.to_string(), text);
        assert_eq!(symmetry.is_totally_symmetric(), is_totally_symmetric, "{text}");
    }
}

#[test]
#[should_panic(expected = "different bases")]
fn test_other_basis_panics() {
    let (h2, basis) = H2_STABLE.system();
    let (system, mut jk) = setup_with(&h2, &basis, &Symmetry::None);
    let solution = rhf(&system, &mut jk, &ScfSettings::new(SUGGESTED)).unwrap();
    let (stretched, other_basis) = H2_STRETCHED.system();
    let (_, mut other_jk) = setup_with(&stretched, &other_basis, &Symmetry::None);
    let _ = rhf_stability(&system, &mut other_jk, &solution);
}
