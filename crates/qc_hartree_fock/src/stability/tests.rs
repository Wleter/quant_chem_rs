mod axial;

use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    STO_3G,
    ao_basis,
    molecule,
};
use qc_molecule::Molecule;
use qc_scf::{
    Convergence,
    Guess,
    Occupation,
    ScfError,
    ScfSettings,
    SpinOccupation,
};
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::{
    Parity,
    Reflection,
    Symmetry,
};
use qc_utils::assert_approx_eq;

use super::follow::{
    DensityRotation,
    Followable,
};
use super::reference_values::{
    CH2_ROHF,
    H2_STABLE,
    H2_STRETCHED,
    H2_STRETCHED_FOLLOWED,
    H2_UNSTABLE,
    H2_UNSTABLE_FOLLOWED,
    N2,
    N2_STRETCHED,
    N2_STRETCHED_FOLLOWED,
    N2_STRETCHED_ROHF,
    N2_STRETCHED_ROHF_FOLLOWED,
    O2_CATION_ROHF,
    O2_CATION_UHF,
    O2_ROHF,
    O2_ROHF_FOLLOWED,
    O2_SINGLET_FOLLOWED,
    O2_STRETCHED_ROHF,
    O2_STRETCHED_ROHF_FOLLOWED,
    O2_TRIPLET,
    OH_DOUBLET,
    OH_ROHF,
    WATER,
};
use super::rohf::RestrictedOpenHessian;
use super::*;
use crate::test_utils::{
    PYSCF_TOLERANCE,
    SUGGESTED,
    TIGHT,
    per_symmetry,
    plane,
    setup_with,
};
use crate::uhf::electronic_energy;
use crate::{
    HartreeFockError,
    RohfResult,
    RohfSettings,
    UhfSettings,
    rhf,
    rohf,
    uhf,
};

/// Absolute tolerance for eigenvalues against PySCF, in Eₕ. The iterations end with residuals up
/// to 1e-5, and the square of that over the distance to the next eigenvalue is the error.
const EIGENVALUE_TOLERANCE: f64 = 1e-8;

/// A molecule with the lowest eigenvalues of its orbital Hessian.
pub(super) struct StabilityReference {
    /// Symbols and positions in bohr.
    pub(super) atoms: &'static [(&'static str, [f64; 3])],
    pub(super) charge: i32,
    /// The solution is that of ROHF if the name of the reference says so, otherwise that of RHF for
    /// singlets and of UHF for others.
    pub(super) multiplicity: u32,
    pub(super) energy: f64,
    /// The number of all eigenvalues for real rotations, and of those for imaginary ones.
    pub(super) n_rotations: usize,
    /// The lowest eigenvalues for real rotations.
    pub(super) lowest: &'static [f64],
    pub(super) lowest_imaginary: &'static [f64],
}

/// A solution reached by following instabilities: of ROHF if the name of the reference says so,
/// otherwise of UHF for a singlet, from the RHF solution.
pub(super) struct FollowedReference {
    /// Symbols and positions in bohr.
    pub(super) atoms: &'static [(&'static str, [f64; 3])],
    pub(super) energy: f64,
    pub(super) s_squared: f64,
    /// The lowest eigenvalue for imaginary rotations. There is no negative one for real rotations.
    pub(super) lowest_imaginary: f64,
}

impl FollowedReference {
    /// Checks that only the imaginary rotations can have a negative eigenvalue, and the lowest of
    /// theirs.
    fn check_stability(&self, name: &str, stability: &Stability) {
        let (real, imaginary): (Vec<_>, Vec<_>) = stability
            .rotations
            .iter()
            .partition(|rotation| rotation.kind == RotationKind::Real);
        assert!(real.iter().all(|rotation| rotation.is_stable()), "{name}");
        let lowest = imaginary[0].eigenvalue;
        assert_approx_eq!(abs => lowest, self.lowest_imaginary, EIGENVALUE_TOLERANCE, "{name}");
    }
}

/// The eigenvalues of the rotations of one symmetry.
struct Spectrum {
    symmetry: RotationSymmetry,
    kind: RotationKind,
    spin: RotationSpin,
    values: Vec<f64>,
}

impl StabilityReference {
    fn system(&self) -> (Molecule, AoBasis) {
        let molecule = molecule(self.atoms, self.charge, self.multiplicity);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        (molecule, basis)
    }

    fn lowest(&self, kind: RotationKind) -> &[f64] {
        match kind {
            RotationKind::Real => self.lowest,
            RotationKind::Imaginary => self.lowest_imaginary,
        }
    }

    /// Whether no eigenvalue is negative.
    fn is_stable(&self) -> bool {
        self.lowest[0] > -1e-5 && self.lowest_imaginary[0] > -1e-5
    }
}

const KINDS: [RotationKind; 2] = [RotationKind::Real, RotationKind::Imaginary];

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

/// As [`analyse`] by ROHF with `settings`. Returns the solution instead of its energy.
fn analyse_rohf(
    system: &ScfSystem<'_>,
    jk: &mut dyn JkBuilder,
    settings: &RohfSettings,
) -> (RohfResult, Stability, Vec<Spectrum>) {
    let solution = rohf(system, jk, settings).unwrap();
    let stability = rohf_stability(system, jk, &solution).unwrap();
    let hessian = RestrictedOpenHessian::new(system, jk, &solution);
    let spectra = spectra_of(&hessian.sets, &[RotationSpin::Restricted], |kind, _, rotations, vectors| {
        hessian.product(jk, kind, rotations, vectors)
    });
    (solution, stability, spectra)
}

fn complete_spectra(jk: &mut dyn JkBuilder, sets: &[OrbitalSet<'_>], spins: &[RotationSpin]) -> Vec<Spectrum> {
    spectra_of(sets, spins, |kind, spin, rotations, vectors| {
        hessian_product(jk, sets, kind, spin, rotations, vectors)
    })
}

/// All eigenvalues of the Hessian whose products `product` returns.
fn spectra_of(
    sets: &[OrbitalSet<'_>],
    spins: &[RotationSpin],
    mut product: impl FnMut(RotationKind, RotationSpin, &[Rotation], MatrixRef<'_>) -> Matrix,
) -> Vec<Spectrum> {
    let mut spectra = Vec::new();
    for (symmetry, rotations) in rotations_by_symmetry(sets) {
        for (kind, spin) in kinds_and_spins(sets, spins, symmetry) {
            let unit_vectors = Matrix::identity(rotations.len());
            let hessian = product(kind, spin, &rotations, unit_vectors.as_ref());
            assert_approx_eq!(abs mat => hessian, hessian.transpose(), 1e-12);
            spectra.push(Spectrum {
                symmetry,
                kind,
                spin,
                values: hessian.as_ref().symmetric_eigen().unwrap().values,
            });
        }
    }
    spectra
}

/// All eigenvalues for rotations of the given `kind` in ascending order, those of `Λ > 0` twice.
fn all_values(spectra: &[Spectrum], kind: RotationKind) -> Vec<f64> {
    let mut values: Vec<f64> = spectra
        .iter()
        .filter(|spectrum| spectrum.kind == kind)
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
            .find(|rotation| {
                (rotation.symmetry, rotation.kind, rotation.spin) == (spectrum.symmetry, spectrum.kind, spectrum.spin)
            })
            .unwrap();
        let message = format!("{name}, {} {:?} {:?}", spectrum.symmetry, spectrum.kind, spectrum.spin);
        assert_approx_eq!(abs => rotation.eigenvalue, spectrum.values[0], EIGENVALUE_TOLERANCE, "{message}");
    }
    assert!(stability.rotations.is_sorted_by_key(|rotation| rotation.eigenvalue));
}

/// The full symmetry of a molecule with the given name, or a plane for a Π state.
fn symmetry_of(name: &str, molecule: &Molecule, basis: &AoBasis) -> Symmetry {
    if ["OH", "O2⁺"].contains(&name) {
        plane()
    } else {
        Symmetry::detect(molecule, basis)
    }
}

/// Checks `spectra` against the lowest eigenvalues of `reference`, and returns all eigenvalues for
/// each kind of rotations.
fn check_spectra(name: &str, reference: &StabilityReference, spectra: &[Spectrum]) -> [Vec<f64>; 2] {
    KINDS.map(|kind| {
        let mut values = all_values(spectra, kind);
        if kind == RotationKind::Imaginary && spectra.iter().any(|spectrum| spectrum.spin == RotationSpin::Singlet) {
            // Those of the triplet rotations are the same.
            values = values.iter().flat_map(|&value| [value, value]).collect();
        }
        let expected = reference.lowest(kind);
        assert_eq!(values.len(), reference.n_rotations, "{name} {kind:?}");
        assert_approx_eq!(
            abs iter => values[..expected.len()], expected, EIGENVALUE_TOLERANCE, "{name} {kind:?}"
        );
        values
    })
}

/// Checks `reference` with the symmetry of [`symmetry_of`] and without any.
fn check_vs_pyscf(name: &str, reference: &StabilityReference) {
    let (molecule, basis) = reference.system();
    let symmetry = symmetry_of(name, &molecule, &basis);
    let mut without_symmetry = None;
    for symmetry in [Symmetry::None, symmetry] {
        let name = format!("{name}, {symmetry:?}");
        let (energy, stability, spectra) = analyse(&molecule, &basis, &symmetry, TIGHT);
        assert_approx_eq!(abs => energy, reference.energy, PYSCF_TOLERANCE, "{name}");
        let values = check_spectra(&name, reference, &spectra);
        // The symmetries together have every eigenvalue, not only the lowest.
        for (values, expected) in values.iter().zip(without_symmetry.get_or_insert_with(|| values.clone())) {
            assert_approx_eq!(abs iter => values, expected, EIGENVALUE_TOLERANCE, "{name}");
        }
        check_lowest(&name, &stability, &spectra);
        let lowest = stability.lowest().unwrap().eigenvalue;
        let expected = reference.lowest[0].min(reference.lowest_imaginary[0]);
        assert_approx_eq!(abs => lowest, expected, EIGENVALUE_TOLERANCE, "{name}");
        assert_eq!(stability.is_stable(), reference.is_stable(), "{name}");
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
    check_vs_pyscf("O2⁺", &O2_CATION_UHF);
}

#[test]
fn test_rohf_vs_pyscf() {
    for (name, reference) in [
        ("CH2", &CH2_ROHF),
        ("OH", &OH_ROHF),
        ("O2, 2.282", &O2_ROHF),
        ("O2, 4.0", &O2_STRETCHED_ROHF),
        ("N2, 3.0", &N2_STRETCHED_ROHF),
        ("O2⁺", &O2_CATION_ROHF),
    ] {
        let (molecule, basis) = reference.system();
        let symmetry = symmetry_of(name, &molecule, &basis);
        // Without symmetry, the iterations can leave an unstable solution, so they start from the
        // one with symmetry.
        let mut guess = Guess::default();
        let mut with_symmetry = None;
        for symmetry in [symmetry, Symmetry::None] {
            let name = format!("{name}, {symmetry:?}");
            let (system, mut jk) = setup_with(&molecule, &basis, &symmetry);
            let settings = RohfSettings {
                guess,
                ..RohfSettings::new(TIGHT)
            };
            let (solution, stability, spectra) = analyse_rohf(&system, &mut jk, &settings);
            assert_approx_eq!(abs => solution.energy, reference.energy, PYSCF_TOLERANCE, "{name}");
            let values = check_spectra(&name, reference, &spectra);
            for (values, expected) in values.iter().zip(with_symmetry.get_or_insert_with(|| values.clone())) {
                assert_approx_eq!(abs iter => values, expected, EIGENVALUE_TOLERANCE, "{name}");
            }
            check_lowest(&name, &stability, &spectra);
            assert_eq!(stability.is_stable(), reference.is_stable(), "{name}");
            guess = Guess::Density(solution.density);
        }
    }
}

#[test]
fn test_rohf_symmetry_of_instability() {
    // From πu to πg.
    let (o2, basis) = O2_ROHF.system();
    let (system, mut jk) = setup_with(&o2, &basis, &Symmetry::detect(&o2, &basis));
    let (_, stability, _) = analyse_rohf(&system, &mut jk, &RohfSettings::new(SUGGESTED));
    assert_eq!(unstable(&stability), [("Δu".to_owned(), RotationSpin::Restricted)]);
    // The suggested thresholds suffice.
    assert_approx_eq!(abs => stability.lowest().unwrap().eigenvalue, O2_ROHF.lowest[0], 1e-6);
}

#[test]
fn test_imaginary_instability() {
    // The solution with the unpaired electron in π+ is lower than that with a real π orbital. The
    // rotation between the two real ones changes the sign under reflection.
    let (cation, basis) = O2_CATION_ROHF.system();
    let (system, mut jk) = setup_with(&cation, &basis, &plane());
    let settings = RohfSettings::new(SUGGESTED);
    let start = rohf(&system, &mut jk, &settings).unwrap();
    let followed = rohf_follow(&system, &mut jk, start.clone(), &settings);
    // It can't be followed with real coefficients.
    assert!(followed.steps.is_empty() && followed.failure.is_none());
    assert_eq!(followed.solution.density, start.density);
    let stability = followed.stability.unwrap();
    assert_eq!(unstable(&stability), [("i A″".to_owned(), RotationSpin::Restricted)]);
    let lowest = stability.lowest().unwrap();
    assert_eq!(lowest.kind, RotationKind::Imaginary);
    assert_approx_eq!(abs => lowest.eigenvalue, O2_CATION_ROHF.lowest_imaginary[0], 1e-6);
}

#[test]
fn test_rohf_of_closed_shell() {
    // The rotations are the singlet ones of RHF.
    let (n2, basis) = N2_STRETCHED.system();
    let symmetry = Symmetry::detect(&n2, &basis);
    let (system, mut jk) = setup_with(&n2, &basis, &symmetry);
    let (_, _, mut singlet) = analyse(&n2, &basis, &symmetry, TIGHT);
    singlet.retain(|spectrum| spectrum.spin == RotationSpin::Singlet);
    let (_, _, open_shell) = analyse_rohf(&system, &mut jk, &RohfSettings::new(TIGHT));
    for kind in KINDS {
        let [values, expected] = [&open_shell, &singlet].map(|spectra| all_values(spectra, kind));
        assert_approx_eq!(abs iter => values, expected, EIGENVALUE_TOLERANCE, "{kind:?}");
    }
}

#[test]
fn test_rohf_without_empty_orbitals() {
    // With one function per atom, H2⁻ has a closed and an open orbital, triplet H2 two open ones.
    for (charge, multiplicity, n_rotations) in [(-1, 2, 1), (0, 3, 0)] {
        let molecule = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.5])], charge, multiplicity);
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        let (system, mut jk) = setup_with(&molecule, &basis, &Symmetry::None);
        let (_, stability, spectra) = analyse_rohf(&system, &mut jk, &RohfSettings::new(TIGHT));
        for kind in KINDS {
            assert_eq!(all_values(&spectra, kind).len(), n_rotations);
        }
        check_lowest("H2", &stability, &spectra);
    }
}

/// The unstable rotations by symmetry and spin, in ascending eigenvalue. The symmetries of
/// imaginary ones begin with `i `.
fn unstable(stability: &Stability) -> Vec<(String, RotationSpin)> {
    let unstable = stability.rotations.iter().filter(|rotation| !rotation.is_stable());
    unstable
        .map(|rotation| {
            let factor = match rotation.kind {
                RotationKind::Real => "",
                RotationKind::Imaginary => "i ",
            };
            (format!("{factor}{}", rotation.symmetry), rotation.spin)
        })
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
    check_spectra("tilted N2", &N2_STRETCHED, &spectra);
    check_lowest("tilted N2", &stability, &spectra);
}

#[test]
fn test_suggested_convergence_suffices() {
    for reference in [&WATER, &N2_STRETCHED, &O2_TRIPLET] {
        let (molecule, basis) = reference.system();
        let (_, stability, _) = analyse(&molecule, &basis, &Symmetry::detect(&molecule, &basis), SUGGESTED);
        for kind in KINDS {
            let lowest = stability.rotations.iter().find(|rotation| rotation.kind == kind).unwrap();
            assert_approx_eq!(abs => lowest.eigenvalue, reference.lowest(kind)[0], 1e-6);
        }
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
        // Between orbitals with a definite angular momentum.
        (linear(0, None, None), "Σ", true),
        (linear(0, Some(Parity::Gerade), None), "Σg", true),
        (linear(0, Some(Parity::Ungerade), None), "Σu", false),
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

/// Solves `molecule` by UHF and follows its instabilities.
fn follow(
    molecule: &Molecule,
    basis: &AoBasis,
    symmetry: &Symmetry,
    settings: &UhfSettings,
) -> (UhfResult, Followed<UhfResult>) {
    let (system, mut jk) = setup_with(molecule, basis, symmetry);
    let start = uhf(&system, &mut jk, settings).unwrap();
    let followed = uhf_follow(&system, &mut jk, start.clone(), settings);
    (start, followed)
}

#[test]
fn test_followed_vs_pyscf() {
    let both = [Symmetry::None, plane()];
    for (name, reference, symmetries) in [
        ("H2, 2.4", &H2_UNSTABLE_FOLLOWED, &both[..]),
        ("H2, 5.0", &H2_STRETCHED_FOLLOWED, &both),
        ("N2, 3.0", &N2_STRETCHED_FOLLOWED, &both),
        // The solution doesn't have the symmetry of the plane.
        ("O2", &O2_SINGLET_FOLLOWED, &both[..1]),
    ] {
        let molecule = molecule(reference.atoms, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        for symmetry in symmetries {
            let name = format!("{name}, {symmetry:?}");
            let (start, followed) = follow(&molecule, &basis, symmetry, &UhfSettings::new(TIGHT));
            assert_approx_eq!(abs => start.s_squared, 0.0, 1e-8, "{name}");
            let solution = &followed.solution;
            assert_approx_eq!(abs => solution.energy, reference.energy, PYSCF_TOLERANCE, "{name}");
            assert_approx_eq!(abs => solution.s_squared, reference.s_squared, 1e-7, "{name}");
            reference.check_stability(&name, &followed.stability.unwrap());
            // Every step starts from an unstable solution and goes down.
            assert_eq!(followed.steps[0].energy, start.energy, "{name}");
            assert!(followed.steps.iter().all(|step| !step.rotation.is_stable()), "{name}");
            let mut energies: Vec<f64> = followed.steps.iter().map(|step| step.energy).collect();
            energies.push(solution.energy);
            assert!(energies.is_sorted_by(|a, b| a > b), "{name}: {energies:?}");
        }
    }
}

#[test]
fn test_follow_keeps_symmetry() {
    // The rotation that separates the spins mixes σg and σu.
    let (h2, basis) = H2_STRETCHED.system();
    let symmetry = Symmetry::detect(&h2, &basis);
    let (start, followed) = follow(&h2, &basis, &symmetry, &UhfSettings::new(TIGHT));
    assert!(followed.steps.is_empty());
    assert_eq!(followed.solution.energy, start.energy);
    assert_approx_eq!(abs => followed.solution.energy, H2_STRETCHED.energy, PYSCF_TOLERANCE);
    assert_eq!(
        unstable(followed.stability.as_ref().unwrap()),
        [("Σu⁺".to_owned(), RotationSpin::Unrestricted)]
    );
}

#[test]
fn test_follow_until_symmetry_breaks() {
    // Singlet O2 needs two rotations, of which only the first keeps the plane.
    let o2 = molecule(O2_SINGLET_FOLLOWED.atoms, 0, 1);
    let basis = ao_basis(&o2, CC_PVDZ_HCNO, ShellKind::Spherical);
    let settings = UhfSettings::new(TIGHT);
    let (_, with_plane) = follow(&o2, &basis, &plane(), &settings);
    let (_, without) = follow(&o2, &basis, &Symmetry::None, &settings);
    assert_eq!((with_plane.steps.len(), without.steps.len()), (1, 2));
    let left = with_plane.stability.unwrap();
    assert_approx_eq!(abs => with_plane.solution.energy, without.steps[1].energy, PYSCF_TOLERANCE);
    assert_eq!(
        unstable(&left),
        ["A″", "i A″"].map(|symmetry| (symmetry.to_owned(), RotationSpin::Unrestricted))
    );
    let left = left.lowest().unwrap().eigenvalue;
    assert_approx_eq!(abs => left, without.steps[1].rotation.eigenvalue, EIGENVALUE_TOLERANCE);
}

#[test]
fn test_follow_stable_solution() {
    let (o2, basis) = O2_TRIPLET.system();
    let symmetry = Symmetry::detect(&o2, &basis);
    let (start, followed) = follow(&o2, &basis, &symmetry, &UhfSettings::new(TIGHT));
    assert!(followed.steps.is_empty());
    assert!(followed.stability.unwrap().is_stable());
    assert_eq!(followed.solution.density, start.density);
}

#[test]
fn test_follow_with_fixed_occupation() {
    let (n2, basis) = N2_STRETCHED.system();
    let (system, mut jk) = setup_with(&n2, &basis, &plane());
    // The ground configuration, with one orbital of the π pair in each species.
    let counts = per_symmetry(&system, &[("a′", 6), ("a″", 1)]);
    let settings = UhfSettings {
        occupation: SpinOccupation {
            alpha: counts.clone(),
            beta: counts,
        },
        ..UhfSettings::new(TIGHT)
    };
    let start = uhf(&system, &mut jk, &settings).unwrap();
    let followed = uhf_follow(&system, &mut jk, start, &settings);
    assert!(!followed.steps.is_empty());
    assert_eq!(followed.solution.occupation(), settings.occupation);
    assert_approx_eq!(abs => followed.solution.energy, N2_STRETCHED_FOLLOWED.energy, PYSCF_TOLERANCE);
}

#[test]
fn test_follow_keeps_solution_after_failure() {
    let (h2, basis) = H2_STRETCHED.system();
    let (system, mut jk) = setup_with(&h2, &basis, &Symmetry::None);
    let start = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
    let settings = UhfSettings::new(Convergence {
        max_iterations: 1,
        ..TIGHT
    });
    let followed = uhf_follow(&system, &mut jk, start.clone(), &settings);
    let failure = followed.failure.unwrap();
    assert!(
        matches!(failure, HartreeFockError::Scf(ScfError::NotConverged { .. })),
        "{failure}"
    );
    // The solution before the failure is kept.
    assert_eq!(followed.solution.density, start.density);
    assert!(followed.steps.is_empty() && !followed.stability.unwrap().is_stable());
}

/// Solves by ROHF with the full symmetry, then with `symmetry` from that density, and follows the
/// instabilities. `adapt` changes the settings according to the solution with `symmetry`.
fn follow_rohf(
    reference: &StabilityReference,
    symmetry: &Symmetry,
    adapt: impl Fn(&RohfResult, &mut RohfSettings),
) -> (RohfResult, Followed<RohfResult>, f64) {
    let (molecule, basis) = reference.system();
    let (system, mut jk) = setup_with(&molecule, &basis, &Symmetry::detect(&molecule, &basis));
    let symmetric = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
    let (system, mut jk) = setup_with(&molecule, &basis, symmetry);
    let mut settings = RohfSettings {
        guess: Guess::Density(symmetric.density),
        ..RohfSettings::new(TIGHT)
    };
    let start = rohf(&system, &mut jk, &settings).unwrap();
    adapt(&start, &mut settings);
    let followed = rohf_follow(&system, &mut jk, start.clone(), &settings);
    let s_squared = followed.solution.density.s_squared(system.overlap());
    (start, followed, s_squared)
}

#[test]
fn test_followed_rohf_vs_pyscf() {
    for (name, reference, lower) in [
        ("O2, 2.282", &O2_ROHF, &O2_ROHF_FOLLOWED),
        ("O2, 4.0", &O2_STRETCHED_ROHF, &O2_STRETCHED_ROHF_FOLLOWED),
        ("N2, 3.0", &N2_STRETCHED_ROHF, &N2_STRETCHED_ROHF_FOLLOWED),
    ] {
        for symmetry in [Symmetry::None, plane()] {
            let name = format!("{name}, {symmetry:?}");
            let (start, followed, s_squared) = follow_rohf(reference, &symmetry, |_, _| ());
            assert_approx_eq!(abs => start.energy, reference.energy, PYSCF_TOLERANCE, "{name}");
            assert_approx_eq!(abs => followed.solution.energy, lower.energy, PYSCF_TOLERANCE, "{name}");
            assert_approx_eq!(abs => s_squared, lower.s_squared, 1e-10, "{name}");
            lower.check_stability(&name, &followed.stability.unwrap());
            assert!(followed.failure.is_none(), "{name}");
            assert_eq!(followed.steps[0].energy, start.energy, "{name}");
            let eigenvalue = followed.steps[0].rotation.eigenvalue;
            assert_approx_eq!(abs => eigenvalue, reference.lowest[0], EIGENVALUE_TOLERANCE, "{name}");
        }
    }
}

#[test]
fn test_follow_rohf_keeps_symmetry() {
    let (molecule, basis) = O2_ROHF.system();
    let (start, followed, _) = follow_rohf(&O2_ROHF, &Symmetry::detect(&molecule, &basis), |_, _| ());
    assert!(followed.steps.is_empty());
    assert_eq!(followed.solution.density, start.density);
    assert_eq!(
        unstable(&followed.stability.unwrap()),
        [("Δu".to_owned(), RotationSpin::Restricted)]
    );
}

#[test]
fn test_follow_rohf_with_fixed_occupation() {
    let (start, followed, _) = follow_rohf(&O2_ROHF, &plane(), |start, settings| {
        settings.occupation = start.occupation();
    });
    assert!(!followed.steps.is_empty());
    assert_eq!(followed.solution.occupation(), start.occupation());
    assert_approx_eq!(abs => followed.solution.energy, O2_ROHF_FOLLOWED.energy, PYSCF_TOLERANCE);
}

/// Checks that the energy along each lowest real rotation has the curvature of its eigenvalue, and
/// that the rotated orbitals stay orthonormal for any angle.
fn check_rotated_density<S: Followable>(name: &str, system: &ScfSystem<'_>, jk: &mut dyn JkBuilder) {
    let solution = S::solve(system, jk, &ScfSettings::new(TIGHT)).unwrap();
    let (stability, generators) = solution.analyse(system, jk).unwrap();
    for (rotation, generators) in stability.rotations.iter().zip(&generators) {
        let name = format!("{name}, {}", rotation.symmetry);
        assert_eq!(generators.is_some(), rotation.kind == RotationKind::Real, "{name}");
        let Some(generators) = generators else { continue };
        let turns = DensityRotation::new(&solution, generators).unwrap();
        let mut energy = |theta: f64| {
            let density = turns.density_after(theta);
            // P S P = P if the occupied orbitals are orthonormal.
            for density in [density.alpha(), density.beta()] {
                assert_approx_eq!(abs mat => density * system.overlap() * density, density, 1e-12, "{name}");
            }
            electronic_energy(system, jk, &density)
        };
        assert_approx_eq!(abs => energy(0.0), solution.electronic_energy(), 1e-10, "{name}");
        let theta = 1e-2;
        let curvature = (energy(theta) + energy(-theta) - 2.0 * energy(0.0)) / (2.0 * theta * theta);
        // The next term of the expansion is of the order of θ².
        assert_approx_eq!(abs => curvature, rotation.eigenvalue, 1e-3, "{name}");
        energy(1.0);
    }
}

#[test]
fn test_rotated_density() {
    for (name, reference, symmetry) in [
        ("N2", &N2_STRETCHED, plane()),
        ("OH", &OH_DOUBLET, Symmetry::None),
        ("CH2", &CH2_ROHF, plane()),
    ] {
        let (molecule, basis) = reference.system();
        let (system, mut jk) = setup_with(&molecule, &basis, &symmetry);
        check_rotated_density::<UhfResult>(&format!("UHF of {name}"), &system, &mut jk);
        check_rotated_density::<RohfResult>(&format!("ROHF of {name}"), &system, &mut jk);
    }
}
