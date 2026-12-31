//! Tests with orbitals of definite angular momentum about the axis of a linear molecule.

use qc_integral::EriBlocks;
use qc_jk::BlockJk;
use qc_operator::CorePotentials;
use qc_symmetry::SymmetryAdaptedBasis;
use qc_utils::memory::MemoryBudget;

use super::*;

// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

use self::reference_values::{
    CH_ROHF,
    CH_UHF,
    CN_STRETCHED_ROHF,
    O2_CATION_ROHF,
    O2_CATION_UHF,
    OH_ROHF,
    OH_STRETCHED_UHF,
    OH_UHF,
};

/// A doublet with the lowest eigenvalues of its orbital Hessian for the rotations between orbitals
/// of the same angular momentum.
struct AxialReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    charge: i32,
    energy: f64,
    /// The number of all eigenvalues.
    n_rotations: usize,
    lowest: &'static [f64],
    /// The energy of the solution that following the instabilities leads to, if there are any that
    /// keep the symmetry.
    followed: Option<f64>,
}

impl AxialReference {
    fn system(&self) -> (Molecule, AoBasis) {
        let molecule = molecule(self.atoms, self.charge, 2);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        (molecule, basis)
    }
}

/// Calls `test` with `molecule` in its linear symmetry with orbitals of definite angular momentum,
/// and the J/K builder for them.
fn with_axial_system<T>(
    molecule: &Molecule,
    basis: &AoBasis,
    test: impl FnOnce(&ScfSystem<'_>, &mut dyn JkBuilder) -> T,
) -> T {
    let Symmetry::Linear(linear) = Symmetry::detect(molecule, basis) else {
        panic!("not linear");
    };
    let symmetry = Symmetry::Linear(linear.with_axial_orbitals());
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(&symmetry, basis);
    let eri = EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited()).unwrap();
    test(&system, &mut BlockJk::new(eri).for_axial_densities())
}

fn uhf_spectra(jk: &mut dyn JkBuilder, solution: &UhfResult) -> Vec<Spectrum> {
    let sets = [&solution.alpha, &solution.beta].map(|set| OrbitalSet::new(&set.orbitals, &set.occupied));
    complete_spectra(jk, &sets, &[RotationSpin::Unrestricted])
}

fn check_vs_reference(name: &str, reference: &AxialReference, energy: f64, stability: &Stability, spectra: &[Spectrum]) {
    assert_approx_eq!(abs => energy, reference.energy, PYSCF_TOLERANCE, "{name}");
    let values = all_values(spectra);
    assert_eq!(values.len(), reference.n_rotations, "{name}");
    assert_approx_eq!(
        abs iter => values[..reference.lowest.len()], reference.lowest, EIGENVALUE_TOLERANCE, "{name}"
    );
    check_lowest(name, stability, spectra);
}

/// The displayed symmetries of the rotations, sorted.
fn symmetries(stability: &Stability) -> Vec<String> {
    let mut names: Vec<String> = stability
        .rotations
        .iter()
        .map(|rotation| rotation.symmetry.to_string())
        .collect();
    names.sort();
    names
}

#[test]
fn test_axial_uhf_vs_pyscf() {
    for (name, reference, expected) in [
        ("OH", &OH_UHF, &["Σ"][..]),
        ("CH", &CH_UHF, &["Σ"]),
        ("O2⁺", &O2_CATION_UHF, &["Σg", "Σu"]),
        ("OH, 3.0", &OH_STRETCHED_UHF, &["Σ"]),
    ] {
        let (molecule, basis) = reference.system();
        with_axial_system(&molecule, &basis, |system, jk| {
            let solution = uhf(system, jk, &UhfSettings::new(TIGHT)).unwrap();
            let stability = uhf_stability(system, jk, &solution).unwrap();
            let spectra = uhf_spectra(jk, &solution);
            check_vs_reference(name, reference, solution.energy, &stability, &spectra);
            assert_eq!(symmetries(&stability), expected, "{name}");
        });
    }
}

#[test]
fn test_axial_rohf_vs_pyscf() {
    for (name, reference) in [
        ("OH", &OH_ROHF),
        ("CH", &CH_ROHF),
        ("O2⁺", &O2_CATION_ROHF),
        ("CN, 3.0", &CN_STRETCHED_ROHF),
    ] {
        let (molecule, basis) = reference.system();
        with_axial_system(&molecule, &basis, |system, jk| {
            let (solution, stability, spectra) = analyse_rohf(system, jk, &axial_settings(name));
            check_vs_reference(name, reference, solution.energy, &stability, &spectra);
        });
    }
}

/// The settings that lead to the solution of the reference.
fn axial_settings(name: &str) -> RohfSettings {
    let mut settings = RohfSettings::new(TIGHT);
    if name.starts_with("CN") {
        // The hole is in a σ orbital, not in a π one.
        let counts = |sigma| {
            Occupation::PerSymmetry(
                [("σ", sigma), ("π+", 1), ("π−", 1)]
                    .map(|(name, n)| (name.parse().unwrap(), n))
                    .into(),
            )
        };
        settings.occupation = SpinOccupation {
            alpha: counts(5),
            beta: counts(4),
        };
    }
    settings
}

#[test]
fn test_axial_closed_shell_has_real_rotations() {
    // The orbitals of ±m are combinations of the real ones. The Σ⁺ rotations of these are among
    // those that keep m, with the same eigenvalues.
    let (n2, basis) = N2_STRETCHED.system();
    let (_, _, real) = analyse(&n2, &basis, &Symmetry::detect(&n2, &basis), TIGHT);
    with_axial_system(&n2, &basis, |system, jk| {
        let solution = rhf(system, jk, &ScfSettings::new(TIGHT)).unwrap();
        let sets = [OrbitalSet::new(&solution.orbitals, &solution.occupied)];
        let axial = complete_spectra(jk, &sets, &[RotationSpin::Singlet, RotationSpin::Triplet]);
        check_lowest("N2", &rhf_stability(system, jk, &solution).unwrap(), &axial);
        let mut n_compared = 0;
        for spectrum in &axial {
            let name = format!("{} {:?}", spectrum.symmetry, spectrum.spin);
            let with_reflection = format!("{}⁺", spectrum.symmetry);
            let real = real
                .iter()
                .find(|real| real.symmetry.to_string() == with_reflection && real.spin == spectrum.spin)
                .unwrap();
            assert!(real.values.len() < spectrum.values.len(), "{name}");
            for value in &real.values {
                let nearest = spectrum
                    .values
                    .iter()
                    .map(|x| (x - value).abs())
                    .fold(f64::INFINITY, f64::min);
                assert!(nearest < EIGENVALUE_TOLERANCE, "{name}: {value} is {nearest:e} off");
            }
            n_compared += 1;
        }
        assert_eq!(n_compared, 4);
    });
}

#[test]
fn test_axial_rotated_density() {
    // The J/K builder panics if a rotation mixes different angular momenta.
    for (name, reference) in [("OH", &OH_UHF), ("O2⁺", &O2_CATION_UHF)] {
        let (molecule, basis) = reference.system();
        with_axial_system(&molecule, &basis, |system, jk| {
            check_rotated_density::<UhfResult>(&format!("UHF of {name}"), system, jk);
            check_rotated_density::<RohfResult>(&format!("ROHF of {name}"), system, jk);
        });
    }
}

/// Checks that `followed` left the solution of `reference` for the lower one, with the same
/// numbers of orbitals.
fn check_followed<S: Followable>(name: &str, reference: &AxialReference, followed: &Followed<S>) {
    assert_approx_eq!(abs => followed.steps[0].energy, reference.energy, PYSCF_TOLERANCE, "{name}");
    let first = &followed.steps[0].rotation;
    assert_approx_eq!(abs => first.eigenvalue, reference.lowest[0], EIGENVALUE_TOLERANCE, "{name}");
    assert_eq!(first.symmetry.to_string(), "Σ", "{name}");
    assert_approx_eq!(abs => followed.solution.energy(), reference.followed.unwrap(), PYSCF_TOLERANCE, "{name}");
    assert!(followed.stability.as_ref().unwrap().is_stable(), "{name}");
    assert_eq!(followed.failure, None, "{name}");
}

#[test]
fn test_axial_follow_vs_pyscf() {
    let (oh, basis) = OH_STRETCHED_UHF.system();
    with_axial_system(&oh, &basis, |system, jk| {
        let settings = UhfSettings::new(TIGHT);
        let start = uhf(system, jk, &settings).unwrap();
        let occupation = start.occupation();
        let followed = uhf_follow(system, jk, start, &settings);
        check_followed("OH", &OH_STRETCHED_UHF, &followed);
        assert_eq!(followed.solution.occupation(), occupation);
    });

    let (cn, basis) = CN_STRETCHED_ROHF.system();
    with_axial_system(&cn, &basis, |system, jk| {
        let settings = axial_settings("CN");
        let start = rohf(system, jk, &settings).unwrap();
        let followed = rohf_follow(system, jk, start, &settings);
        check_followed("CN", &CN_STRETCHED_ROHF, &followed);
        assert_eq!(followed.solution.occupation(), settings.occupation);
    });
}

#[test]
fn test_axial_follow_keeps_inversion() {
    // The rotation mixes πu and πg.
    let (cation, basis) = O2_CATION_UHF.system();
    with_axial_system(&cation, &basis, |system, jk| {
        let settings = UhfSettings::new(TIGHT);
        let start = uhf(system, jk, &settings).unwrap();
        let followed = uhf_follow(system, jk, start.clone(), &settings);
        assert!(followed.steps.is_empty());
        assert_eq!(followed.solution.density, start.density);
        assert_eq!(
            unstable(&followed.stability.unwrap()),
            [("Σu".to_owned(), RotationSpin::Unrestricted)]
        );
    });
}

#[test]
#[should_panic(expected = "form of matrices that belongs to the orbitals")]
fn test_real_builder_panics() {
    let (ch, basis) = CH_UHF.system();
    with_axial_system(&ch, &basis, |system, jk| {
        let solution = uhf(system, jk, &UhfSettings::new(SUGGESTED)).unwrap();
        let (_, mut real) = setup_with(&ch, &basis, &Symmetry::None);
        let _ = uhf_stability(system, &mut real, &solution);
    });
}
