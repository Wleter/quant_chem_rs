//! Tests with orbitals of definite angular momentum about the axis of a linear molecule.

use qc_integral::EriBlocks;
use qc_jk::BlockJk;
use qc_operator::CorePotentials;
use qc_parallel::Threads;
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

/// A doublet with the lowest eigenvalues of its orbital Hessian.
struct AxialReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    charge: i32,
    energy: f64,
    /// The eigenvalues for the real rotations that change the angular momentum by `±Λ`, for
    /// `Λ` = 0, 1, …, those with `Λ > 0` once.
    spectra: &'static [AxialSpectrum],
    /// The lowest eigenvalues for the imaginary rotations that keep the angular momentum.
    lowest_imaginary: &'static [f64],
    /// The solution that following the instabilities leads to, if there are any that keep the
    /// symmetry.
    followed: Option<AxialFollowed>,
}

struct AxialSpectrum {
    /// The number of all eigenvalues.
    n_rotations: usize,
    lowest: &'static [f64],
}

struct AxialFollowed {
    energy: f64,
    /// The lowest eigenvalue for each `Λ`.
    lowest: &'static [f64],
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
    let eri = EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
    test(&system, &mut BlockJk::new(eri).for_axial_densities())
}

fn uhf_spectra(jk: &mut dyn JkBuilder, solution: &UhfResult) -> Vec<Spectrum> {
    let sets = [&solution.alpha, &solution.beta].map(|set| OrbitalSet::new(&set.orbitals, &set.occupied));
    complete_spectra(jk, &sets, &[RotationSpin::Unrestricted])
}

fn check_vs_reference(name: &str, reference: &AxialReference, energy: f64, stability: &Stability, spectra: &[Spectrum]) {
    assert_approx_eq!(abs => energy, reference.energy, PYSCF_TOLERANCE, "{name}");
    for (change, expected) in reference.spectra.iter().enumerate() {
        let name = format!("{name}, Λ = {change}");
        // Those of g and u together.
        for (kind, n_rotations, lowest) in [
            (RotationKind::Real, expected.n_rotations, expected.lowest),
            // Those with Λ > 0 have the eigenvalues of the real ones, and are left out.
            (
                RotationKind::Imaginary,
                if change == 0 { expected.n_rotations } else { 0 },
                if change == 0 { reference.lowest_imaginary } else { &[] },
            ),
        ] {
            let values = values_of(spectra, |spectrum| {
                lambda(spectrum.symmetry) == change && spectrum.kind == kind
            });
            assert_eq!(values.len(), n_rotations, "{name} {kind:?}");
            assert_approx_eq!(
                abs iter => values[..lowest.len()], lowest, EIGENVALUE_TOLERANCE, "{name} {kind:?}"
            );
        }
    }
    assert!(
        spectra
            .iter()
            .all(|spectrum| lambda(spectrum.symmetry) < reference.spectra.len())
    );
    check_lowest(name, stability, spectra);
}

/// The eigenvalues of those `spectra` for which `is_included` holds, in ascending order.
fn values_of(spectra: &[Spectrum], is_included: impl Fn(&Spectrum) -> bool) -> Vec<f64> {
    let spectra = spectra.iter().filter(|spectrum| is_included(spectrum));
    let mut values: Vec<f64> = spectra.flat_map(|spectrum| spectrum.values.clone()).collect();
    values.sort_by(f64::total_cmp);
    values
}

/// The change of the angular momentum by a rotation.
fn lambda(symmetry: RotationSymmetry) -> usize {
    match symmetry {
        RotationSymmetry::Linear { lambda, .. } => lambda as usize,
        other => panic!("not linear: {other}"),
    }
}

/// The displayed symmetries of the real rotations, sorted.
fn symmetries(stability: &Stability) -> Vec<String> {
    let mut names: Vec<String> = stability
        .rotations
        .iter()
        .filter(|rotation| rotation.kind == RotationKind::Real)
        .map(|rotation| rotation.symmetry.to_string())
        .collect();
    names.sort();
    names
}

#[test]
fn test_axial_uhf_vs_pyscf() {
    for (name, reference, expected) in [
        ("OH", &OH_UHF, &["Δ", "Π", "Σ", "Φ"][..]),
        ("CH", &CH_UHF, &["Δ", "Π", "Σ", "Φ"]),
        ("O2⁺", &O2_CATION_UHF, &["Δg", "Δu", "Πg", "Πu", "Σg", "Σu", "Φg", "Φu"]),
        ("OH, 3.0", &OH_STRETCHED_UHF, &["Δ", "Π", "Σ", "Φ"]),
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
fn test_axial_closed_shell_vs_real_orbitals() {
    // The orbitals of ±m are combinations of the real ones, so the rotations between them are
    // combinations of real and imaginary rotations of the real orbitals. For Λ > 0 they are those
    // of both kinds together. For Λ = 0 the real ones are the real Σ⁺ and the imaginary Σ⁻
    // rotations, and the imaginary ones the others.
    let (n2, basis) = N2_STRETCHED.system();
    let (_, _, real) = analyse(&n2, &basis, &Symmetry::detect(&n2, &basis), TIGHT);
    with_axial_system(&n2, &basis, |system, jk| {
        let solution = rhf(system, jk, &ScfSettings::new(TIGHT)).unwrap();
        let sets = [OrbitalSet::new(&solution.orbitals, &solution.occupied)];
        let axial = complete_spectra(jk, &sets, &[RotationSpin::Singlet, RotationSpin::Triplet]);
        check_lowest("N2", &rhf_stability(system, jk, &solution).unwrap(), &axial);
        for spectrum in &axial {
            let symmetry = spectrum.symmetry.to_string();
            let name = format!("{symmetry} {:?} {:?}", spectrum.kind, spectrum.spin);
            // Σ⁺ rotations of the kind of `spectrum`, Σ⁻ rotations of the other one.
            let is_included = |real: &Spectrum| {
                let is_same_symmetry = match real.symmetry.to_string() {
                    with_sign if with_sign == format!("{symmetry}⁺") => real.kind == spectrum.kind,
                    with_sign if with_sign == format!("{symmetry}⁻") => real.kind != spectrum.kind,
                    without_sign => without_sign == symmetry,
                };
                // Imaginary rotations are given once for both spins.
                is_same_symmetry && (real.kind == RotationKind::Imaginary || real.spin == spectrum.spin)
            };
            let expected = values_of(&real, is_included);
            assert_approx_eq!(abs iter => spectrum.values, expected, EIGENVALUE_TOLERANCE, "{name}");
        }
        // Σ, Π, Δ and Φ, each with g and u, for both spins, and the imaginary ones of Σ.
        assert_eq!(axial.len(), 18);
    });
}

#[test]
fn test_axial_rotated_density() {
    // With Λ > 0 the density after the rotation has elements between different angular momenta.
    for (name, reference) in [("OH", &OH_UHF), ("O2⁺", &O2_CATION_UHF)] {
        let (molecule, basis) = reference.system();
        with_axial_system(&molecule, &basis, |system, jk| {
            check_rotated_density::<UhfResult>(&format!("UHF of {name}"), system, jk);
            check_rotated_density::<RohfResult>(&format!("ROHF of {name}"), system, jk);
        });
    }
}

/// Checks that `followed` left the solution of `reference` for the lower one, and that it has only
/// instabilities that change the angular momentum of the orbitals.
fn check_followed<S: Followable>(name: &str, reference: &AxialReference, followed: &Followed<S>) {
    assert_approx_eq!(abs => followed.steps[0].energy, reference.energy, PYSCF_TOLERANCE, "{name}");
    let first = &followed.steps[0].rotation;
    assert_approx_eq!(
        abs => first.eigenvalue, reference.spectra[0].lowest[0], EIGENVALUE_TOLERANCE, "{name}"
    );
    assert_eq!(first.symmetry.to_string(), "Σ", "{name}");
    let lower = reference.followed.as_ref().unwrap();
    assert_approx_eq!(abs => followed.solution.energy(), lower.energy, PYSCF_TOLERANCE, "{name}");
    let stability = followed.stability.as_ref().unwrap();
    let (real, imaginary): (Vec<_>, Vec<_>) = stability
        .rotations
        .iter()
        .partition(|rotation| rotation.kind == RotationKind::Real);
    assert_eq!((real.len(), imaginary.len()), (lower.lowest.len(), 1), "{name}");
    assert!(imaginary[0].is_stable(), "{name}");
    for rotation in real {
        let expected = lower.lowest[lambda(rotation.symmetry)];
        assert_approx_eq!(abs => rotation.eigenvalue, expected, EIGENVALUE_TOLERANCE, "{name}, {}", rotation.symmetry);
    }
    assert!(lower.lowest[0] > 0.0 && !stability.is_stable(), "{name}");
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
    // One rotation mixes πu and πg, the other one π+ and π−.
    let (cation, basis) = O2_CATION_UHF.system();
    with_axial_system(&cation, &basis, |system, jk| {
        let settings = UhfSettings::new(TIGHT);
        let start = uhf(system, jk, &settings).unwrap();
        let followed = uhf_follow(system, jk, start.clone(), &settings);
        assert!(followed.steps.is_empty());
        assert_eq!(followed.solution.density, start.density);
        assert_eq!(
            unstable(&followed.stability.unwrap()),
            ["Σu", "Δg"].map(|symmetry| (symmetry.to_owned(), RotationSpin::Unrestricted))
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
