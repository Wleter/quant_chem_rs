//! Hartree–Fock with orbitals of definite angular momentum about the axis of a linear molecule,
//! for Π states against PySCF with complex orbitals and for other states against real orbitals.

use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    HartreeFockError,
    RohfSettings,
    UhfSettings,
    rhf,
    rohf,
    uhf,
    uhf_stability,
};
use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
};
use qc_jk::{
    BlockJk,
    FactorizedBlockJk,
    JkBuilder,
};
use qc_molecule::Molecule;
use qc_operator::CorePotentials;
use qc_properties::dipole_moment;
use qc_scf::{
    Convergence,
    Density,
    Guess,
    Occupation,
    Orbitals,
    ScfSettings,
    ScfSystem,
    SpinOccupation,
};
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::{
    PlanarSymmetry,
    Symmetry,
    SymmetryAdaptedBasis,
};
use qc_utils::assert_approx_eq;
use qc_utils::memory::MemoryBudget;

// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

use reference_values::{
    CH,
    O2_CATION,
    OH,
};

const CONVERGENCE: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-11,
    max_iterations: 100,
};

/// A ²Π state in cc-pVDZ (spherical) with one electron more in orbitals with `m = 1` than in those
/// with `m = −1`. Energies in Eₕ, dipole moments along z about the origin in e a₀.
struct AxialReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    charge: i32,
    uhf_energy: f64,
    s_squared: f64,
    uhf_dipole: f64,
    alpha_energies: &'static [f64],
    beta_energies: &'static [f64],
    rohf_energy: f64,
    rohf_dipole: f64,
    rohf_energies: &'static [f64],
}

impl AxialReference {
    fn system(&self) -> (Molecule, AoBasis) {
        let molecule = molecule(self.atoms, self.charge, 2);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        (molecule, basis)
    }
}

/// How the electron-repulsion integrals are held.
#[derive(Clone, Copy, Debug)]
enum Integrals {
    Exact,
    /// Cholesky vectors with this threshold.
    Cholesky(f64),
}

/// The symmetry of a linear molecule with orbitals of definite angular momentum.
fn axial(molecule: &Molecule, basis: &AoBasis) -> Symmetry {
    match Symmetry::detect(molecule, basis) {
        Symmetry::Linear(linear) => Symmetry::Linear(linear.with_axial_orbitals()),
        other => panic!("not linear: {other:?}"),
    }
}

/// Calls `test` with the system of `molecule` and the J/K builder for the orbitals of `symmetry`.
fn with_system<T>(
    molecule: &Molecule,
    basis: &AoBasis,
    symmetry: &Symmetry,
    integrals: Integrals,
    test: impl FnOnce(&ScfSystem<'_>, &mut dyn JkBuilder) -> T,
) -> T {
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
    let budget = MemoryBudget::unlimited();
    match integrals {
        Integrals::Exact => {
            let mut jk = BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &budget).unwrap());
            if symmetry.has_axial_orbitals() {
                jk = jk.for_axial_densities();
            }
            test(&system, &mut jk)
        }
        Integrals::Cholesky(threshold) => {
            let mut jk = FactorizedBlockJk::new(EriFactorBlocks::cholesky_axial(&adapted, threshold, &budget).unwrap());
            if symmetry.has_axial_orbitals() {
                jk = jk.for_axial_densities();
            }
            test(&system, &mut jk)
        }
    }
}

/// The occupation with the given counts per species, in the order `alpha`, `beta`.
fn occupation(counts: [&[(&str, usize)]; 2]) -> SpinOccupation {
    let [alpha, beta] =
        counts.map(|counts| Occupation::PerSymmetry(counts.iter().map(|&(name, n)| (name.parse().unwrap(), n)).collect()));
    SpinOccupation { alpha, beta }
}

/// The names of the `occupied` orbitals with an angular momentum, sorted.
fn occupied_pi(orbitals: &Orbitals, occupied: &[usize]) -> Vec<String> {
    let labels = occupied.iter().map(|&i| orbitals.labels()[i].to_string());
    let mut names: Vec<String> = labels.filter(|name| name.contains('π')).collect();
    names.sort();
    names
}

/// Checks UHF and ROHF of `reference` with the occupied orbitals `occupation`, and returns the
/// names of the open orbital of ROHF.
fn check(name: &str, reference: &AxialReference, integrals: Integrals, occupation: &SpinOccupation) -> Vec<String> {
    let (molecule, basis) = reference.system();
    with_system(&molecule, &basis, &axial(&molecule, &basis), integrals, |system, jk| {
        let settings = UhfSettings {
            occupation: occupation.clone(),
            ..UhfSettings::new(CONVERGENCE)
        };
        let result = uhf(system, jk, &settings).unwrap();
        assert_approx_eq!(abs => result.energy, reference.uhf_energy, 1e-9, "{name}, UHF");
        assert_approx_eq!(abs => result.s_squared, reference.s_squared, 1e-8, "{name}, ⟨S²⟩");
        for (set, energies) in [
            (&result.alpha, reference.alpha_energies),
            (&result.beta, reference.beta_energies),
        ] {
            assert_approx_eq!(abs iter => set.orbitals.energies(), energies, 1e-8, "{name}, UHF orbitals");
        }
        let dipole = |density: &Density| dipole_moment(&molecule, &basis, density, [0.0; 3]);
        assert_approx_eq!(
            abs iter => dipole(&result.density), [0.0, 0.0, reference.uhf_dipole], 1e-8, "{name}, UHF dipole"
        );

        let settings = RohfSettings {
            occupation: occupation.clone(),
            ..RohfSettings::new(CONVERGENCE)
        };
        let result = rohf(system, jk, &settings).unwrap();
        assert_approx_eq!(abs => result.energy, reference.rohf_energy, 1e-9, "{name}, ROHF");
        assert_approx_eq!(
            abs iter => result.orbitals.energies(), reference.rohf_energies, 1e-8, "{name}, ROHF orbitals"
        );
        assert_approx_eq!(
            abs iter => dipole(&result.density), [0.0, 0.0, reference.rohf_dipole], 1e-8, "{name}, ROHF dipole"
        );
        occupied_pi(&result.orbitals, &result.open)
    })
}

#[test]
fn test_pi_states_vs_pyscf() {
    for (name, reference) in [("OH", &OH), ("CH", &CH), ("O2⁺", &O2_CATION)] {
        for integrals in [Integrals::Exact, Integrals::Cholesky(1e-11)] {
            let open = check(
                &format!("{name}, {integrals:?}"),
                reference,
                integrals,
                &SpinOccupation::default(),
            );
            assert_eq!(open.len(), 1, "{name}: {open:?}");
        }
    }
}

#[test]
fn test_given_angular_momentum() {
    // The solutions with m = 1 and m = −1 are mirror images.
    for (alpha, beta, open) in [
        (&[("σ", 3), ("π+", 1)], &[("σ", 3)], "1π+"),
        (&[("σ", 3), ("pi-", 1)], &[("σ", 3)], "1π−"),
    ] {
        assert_eq!(check("CH", &CH, Integrals::Exact, &occupation([alpha, beta])), [open]);
    }
    // The hole of OH is in the orbital that β electrons don't occupy.
    let alpha = &[("σ", 3), ("π+", 1), ("π−", 1)];
    let counts = occupation([alpha, &[("σ", 3), ("π−", 1)]]);
    assert_eq!(check("OH", &OH, Integrals::Exact, &counts), ["1π+"]);
    // With an inversion centre.
    let shared = [("σg", 3), ("σu", 2), ("πu+", 1), ("πu−", 1)];
    let alpha = [shared.as_slice(), &[("pi_g-", 1)]].concat();
    let counts = occupation([&alpha, &shared]);
    assert_eq!(check("O2⁺", &O2_CATION, Integrals::Exact, &counts), ["1πg−"]);
}

#[test]
fn test_solution_gives_its_occupation() {
    let (molecule, basis) = OH.system();
    let symmetry = axial(&molecule, &basis);
    with_system(&molecule, &basis, &symmetry, Integrals::Exact, |system, jk| {
        let counts = occupation([&[("σ", 3), ("π+", 1), ("π−", 1)], &[("σ", 3), ("π+", 1)]]);
        let first = uhf(
            system,
            jk,
            &UhfSettings {
                occupation: counts.clone(),
                ..UhfSettings::new(CONVERGENCE)
            },
        )
        .unwrap();
        assert_eq!(first.occupation(), counts);
        // Its density leads straight back to it.
        let settings = UhfSettings {
            guess: Guess::Density(first.density.clone()),
            occupation: counts,
            ..UhfSettings::new(CONVERGENCE)
        };
        let again = uhf(system, jk, &settings).unwrap();
        assert!(again.n_iterations <= 3, "{} iterations", again.n_iterations);
        assert_approx_eq!(abs => again.energy, first.energy, 1e-10);
    });
}

#[test]
fn test_states_with_full_pairs() {
    // Without an angular momentum the orbitals of ±m differ from the real ones only by a unitary
    // transformation, so the solutions are the same.
    let o2 = molecule(&[("O", [0.0, 0.0, -1.141]), ("O", [0.0, 0.0, 1.141])], 0, 3);
    let co = molecule(&[("C", [0.0; 3]), ("O", [0.0, 0.0, 2.132])], 0, 1);
    for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
        let basis = ao_basis(&o2, CC_PVDZ_HCNO, kind);
        let energies = [Symmetry::detect(&o2, &basis), axial(&o2, &basis)].map(|symmetry| {
            with_system(&o2, &basis, &symmetry, Integrals::Exact, |system, jk| {
                [
                    uhf(system, jk, &UhfSettings::new(CONVERGENCE)).unwrap().energy,
                    rohf(system, jk, &RohfSettings::new(CONVERGENCE)).unwrap().energy,
                ]
            })
        });
        assert_approx_eq!(abs iter => energies[1], energies[0], 1e-10, "O2, {kind:?}");

        let basis = ao_basis(&co, CC_PVDZ_HCNO, kind);
        let energies = [Symmetry::detect(&co, &basis), axial(&co, &basis)].map(|symmetry| {
            with_system(&co, &basis, &symmetry, Integrals::Exact, |system, jk| {
                rhf(system, jk, &ScfSettings::new(CONVERGENCE)).unwrap().energy
            })
        });
        assert_approx_eq!(abs => energies[1], energies[0], 1e-10, "CO, {kind:?}");
    }
}

/// OH at the geometry of [`OH`] along the direction (1, 2, 3).
fn tilted_oh() -> Molecule {
    let length = 1.8324 / 14.0_f64.sqrt();
    molecule(&[("O", [0.0; 3]), ("H", [1.0, 2.0, 3.0].map(|x| x * length))], 0, 2)
}

#[test]
fn test_start_from_other_densities() {
    // The density with a real open orbital, and that of a molecule in another direction, have
    // elements between different angular momenta.
    let (molecule, basis) = OH.system();
    let plane = Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]));
    let real = with_system(&molecule, &basis, &plane, Integrals::Exact, |system, jk| {
        uhf(system, jk, &UhfSettings::new(CONVERGENCE)).unwrap()
    });
    // The two are different solutions.
    assert!((real.energy - OH.uhf_energy).abs() > 1e-3);

    let tilted = tilted_oh();
    let tilted_basis = ao_basis(&tilted, CC_PVDZ_HCNO, ShellKind::Spherical);
    for (name, molecule, basis) in [("along z", &molecule, &basis), ("tilted", &tilted, &tilted_basis)] {
        with_system(molecule, basis, &axial(molecule, basis), Integrals::Exact, |system, jk| {
            for guess in [Guess::Sap, Guess::Density(real.density.clone())] {
                let settings = UhfSettings {
                    guess: guess.clone(),
                    ..UhfSettings::new(CONVERGENCE)
                };
                let result = uhf(system, jk, &settings).unwrap();
                assert_approx_eq!(abs => result.energy, OH.uhf_energy, 1e-9, "{name}, UHF");
                let settings = RohfSettings {
                    guess,
                    ..RohfSettings::new(CONVERGENCE)
                };
                let result = rohf(system, jk, &settings).unwrap();
                assert_approx_eq!(abs => result.energy, OH.rohf_energy, 1e-9, "{name}, ROHF");
            }
        });
    }
}

#[test]
fn test_closed_shell_with_angular_momentum() {
    // Singlet NH with both π electrons in π+ is a ¹Δ state.
    let nh = molecule(&[("N", [0.0; 3]), ("H", [0.0, 0.0, 1.96])], 0, 1);
    let basis = ao_basis(&nh, CC_PVDZ_HCNO, ShellKind::Spherical);
    with_system(&nh, &basis, &axial(&nh, &basis), Integrals::Exact, |system, jk| {
        let settings = ScfSettings {
            occupation: occupation([&[("σ", 3), ("π+", 1)], &[]]).alpha,
            ..ScfSettings::new(CONVERGENCE)
        };
        let error = rhf(system, jk, &settings).unwrap_err();
        let species = "π+".parse().unwrap();
        assert_eq!(error, HartreeFockError::AngularMomentum { species });
        assert!(error.to_string().starts_with("more π+ than π− orbitals"), "{error}");
    });
}

#[test]
#[should_panic(expected = "form of matrices that belongs to the orbitals")]
fn test_wrong_form_panics() {
    let (molecule, basis) = CH.system();
    let symmetry = axial(&molecule, &basis);
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let eri = EriBlocks::compute_axial(&adapted, 0.0, &MemoryBudget::unlimited()).unwrap();
    let _ = uhf(&system, &mut BlockJk::new(eri), &UhfSettings::new(CONVERGENCE));
}

#[test]
#[should_panic(expected = "the stability analysis needs real orbitals")]
fn test_stability_panics() {
    let (molecule, basis) = CH.system();
    with_system(
        &molecule,
        &basis,
        &axial(&molecule, &basis),
        Integrals::Exact,
        |system, jk| {
            let solution = uhf(system, jk, &UhfSettings::new(CONVERGENCE)).unwrap();
            let _ = uhf_stability(system, jk, &solution);
        },
    );
}
