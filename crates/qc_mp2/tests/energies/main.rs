//! MP2 correlation energies against PySCF, and the relations between them that hold for every
//! molecule.

use std::num::NonZeroUsize;

use qc_basis::BasisSet;
use qc_basis::test_utils::{
    CC_PVDZ,
    CC_PVDZ_HCNO,
    DEF2_UNIVERSAL_JKFIT,
    STO_3G,
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    RhfResult,
    RohfSettings,
    UhfResult,
    UhfSettings,
    rhf,
    rohf,
    uhf,
};
use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
    EriFactors,
    EriTensor,
};
use qc_jk::{
    BlockJk,
    FactorizedBlockJk,
    FactorizedJk,
    InCoreJk,
};
use qc_molecule::{
    Element,
    Molecule,
};
use qc_mp2::{
    Mp2Energy,
    Mp2Error,
    rhf_mp2,
    rohf_mp2,
    uhf_mp2,
};
use qc_operator::CorePotentials;
use qc_orbital_integrals::{
    BlockSource,
    CoreSelection,
    CoreSeparation,
    FrozenCore,
    FrozenCoreError,
};
use qc_parallel::Threads;
use qc_scf::{
    Convergence,
    ScfSettings,
    ScfSystem,
};
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};
use qc_symmetry::{
    PlanarSymmetry,
    Symmetry,
    SymmetryAdaptedBasis,
};
use qc_utils::assert_approx_eq;
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};

// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

use reference_values::{
    CH2_CC_PVDZ,
    FROZEN_H2O,
    FROZEN_HI,
    FROZEN_N2,
    FROZEN_OH,
    FROZEN_RBHE_4,
    FROZEN_RBHE_10,
    H2O_CC_PVDZ,
    H2O_FITTED,
    H2O_STO_3G,
    LI_CC_PVTZ,
    O2_CC_PVDZ,
    OH_CC_PVDZ,
    OH_FITTED,
    ROHF_CH2,
    ROHF_LI,
    ROHF_O2,
    ROHF_OH,
    ROHF_OH_FITTED,
};

const CC_PVDZ_H_HE: &str = include_str!("../../../qc_basis/test_data/cc-pvdz_h_he.json");
const DEF2_SVP_H_I: &str = include_str!("../../../qc_basis/test_data/def2-svp_h_i.json");
const DEF2_SVP_HE_RB: &str = include_str!("../../../qc_basis/test_data/def2-svp_he_rb.json");
const CC_PVTZ_LI: &str = include_str!("../../../../basis_files/cc-pvtz_li.json");

/// The correlation energy is linear in the error of the orbitals.
const TIGHT: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-11,
    max_iterations: 100,
};

/// Absolute tolerance against PySCF, in Eₕ. PySCF's gradient is converged to 1e-9.
const PYSCF_TOLERANCE: f64 = 1e-9;

/// A molecule with its energies in Eₕ, all electrons correlated.
struct Mp2Reference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    multiplicity: u32,
    hartree_fock: f64,
    same_spin: f64,
    opposite_spin: f64,
}

impl Mp2Reference {
    fn system(&self, basis_json: &str) -> (Molecule, AoBasis) {
        system(self.atoms, self.multiplicity, basis_json)
    }

    fn check(&self, name: &str, hartree_fock: f64, correlation: Mp2Energy) {
        for (part, computed, expected) in [
            ("Hartree–Fock", hartree_fock, self.hartree_fock),
            ("same spin", correlation.same_spin, self.same_spin),
            ("opposite spin", correlation.opposite_spin, self.opposite_spin),
            ("total", correlation.total(), self.same_spin + self.opposite_spin),
        ] {
            assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{name}, {part}");
        }
    }
}

/// A molecule with its energies in Eₕ for a frozen core, each as same-spin and opposite-spin part.
struct FrozenCoreReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    charge: i32,
    multiplicity: u32,
    hartree_fock: f64,
    /// `None` if core and valence orbitals mix.
    canonical: Option<[f64; 2]>,
    rotated: [f64; 2],
}

impl FrozenCoreReference {
    /// The Hartree–Fock energy and the correlation energy with the core `selection`, separated in
    /// both ways, canonical first. RHF for a singlet and UHF otherwise.
    fn solve(&self, basis_json: &str, selection: &CoreSelection) -> (f64, [Result<Mp2Energy, Mp2Error>; 2]) {
        let basis_set = BasisSet::from_bse_json(basis_json).unwrap();
        let molecule = molecule(self.atoms, self.charge, self.multiplicity)
            .with_core_electrons(|element| basis_set.core_electrons(element))
            .unwrap();
        let basis = basis_set.ao_basis(&molecule).unwrap();
        let potentials = CorePotentials::new(&molecule, |element| basis_set.core_potential(element)).unwrap();
        let symmetry = Symmetry::detect(&molecule, &basis);
        let symmetry = if self.multiplicity == 1 { symmetry } else { Symmetry::None };
        let system = ScfSystem::new(&molecule, &basis, &potentials, &symmetry, 1e-8).unwrap();
        let budget = MemoryBudget::unlimited();
        let mut jk = InCoreJk::new(EriTensor::compute(&basis, 0.0, &budget).unwrap());
        let cores = [CoreSeparation::Canonical, CoreSeparation::Rotated]
            .map(|separation| FrozenCore::new(&system, selection, separation, &budget).unwrap());
        if self.multiplicity == 1 {
            let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
            let energies = cores.map(|core| rhf_mp2(&reference, &core, jk.eri(), &budget, &Threads::serial()));
            (reference.energy, energies)
        } else {
            let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
            let energies = cores.map(|core| uhf_mp2(&reference, &core, jk.eri(), &budget, &Threads::serial()));
            (reference.energy, energies)
        }
    }
}

/// A molecule with its energies in Eₕ for ROHF, the correlation energies as same-spin,
/// opposite-spin and singles part.
struct RohfReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    multiplicity: u32,
    hartree_fock: f64,
    all_electrons: [f64; 3],
    /// With the 1s shells of C and O frozen, `None` if this isn't compared.
    canonical: Option<[f64; 3]>,
    rotated: Option<[f64; 3]>,
}

fn check_parts(name: &str, computed: Mp2Energy, [same_spin, opposite_spin, singles]: [f64; 3], tolerance: f64) {
    for (part, computed, expected) in [
        ("same spin", computed.same_spin, same_spin),
        ("opposite spin", computed.opposite_spin, opposite_spin),
        ("singles", computed.singles, singles),
        ("total", computed.total(), same_spin + opposite_spin + singles),
    ] {
        assert_approx_eq!(abs => computed, expected, tolerance, "{name}, {part}");
    }
}

/// The energy of the tightly converged ROHF solution and its correlation energies with the cores.
fn restricted_open<const N: usize>(
    molecule: &Molecule,
    basis: &AoBasis,
    symmetry: &Symmetry,
    cores: [(CoreSelection, CoreSeparation); N],
) -> (f64, [Mp2Energy; N]) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    let budget = MemoryBudget::unlimited();
    let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
    let reference = result.with_fock_matrices(&system, &mut jk);
    let energies = cores.map(|(selection, separation)| {
        let core = FrozenCore::new(&system, &selection, separation, &budget).unwrap();
        rohf_mp2(&reference, &core, jk.eri(), &budget, &Threads::serial()).unwrap()
    });
    (result.energy, energies)
}

/// A core with `n` orbitals of each atom of the element `symbol`.
fn frozen(symbol: &str, n: usize) -> CoreSelection {
    CoreSelection::PerElement([(Element::from_symbol(symbol).unwrap(), n)].into())
}

/// The molecule and its basis, with spherical functions.
fn system(atoms: &[(&str, [f64; 3])], multiplicity: u32, basis_json: &str) -> (Molecule, AoBasis) {
    let molecule = molecule(atoms, 0, multiplicity);
    let basis = ao_basis(&molecule, basis_json, ShellKind::Spherical);
    (molecule, basis)
}

fn setup<'a>(molecule: &Molecule, basis: &'a AoBasis, symmetry: &Symmetry) -> (ScfSystem<'a>, InCoreJk<'a>) {
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), symmetry, 1e-8).unwrap();
    let eri = EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap();
    (system, InCoreJk::new(eri))
}

/// The Hartree–Fock energy and the correlation energy with the integrals of `factors` in both, RHF
/// for a singlet and UHF otherwise.
fn factorized(molecule: &Molecule, basis: &AoBasis, factors: EriFactors<'_>) -> (f64, Mp2Energy) {
    let budget = MemoryBudget::unlimited();
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
    let mut jk = FactorizedJk::new(factors);
    if molecule.multiplicity() == 1 {
        let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
        (
            reference.energy,
            rhf_mp2(&reference, &FrozenCore::none(), jk.factors(), &budget, &Threads::serial()).unwrap(),
        )
    } else {
        let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
        (
            reference.energy,
            uhf_mp2(&reference, &FrozenCore::none(), jk.factors(), &budget, &Threads::serial()).unwrap(),
        )
    }
}

/// The tightly converged RHF solution and its correlation energy.
fn restricted(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry) -> (RhfResult, Mp2Energy) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
    let correlation = rhf_mp2(
        &reference,
        &FrozenCore::none(),
        jk.eri(),
        &MemoryBudget::unlimited(),
        &Threads::serial(),
    )
    .unwrap();
    (reference, correlation)
}

/// The tightly converged UHF solution and its correlation energy.
fn unrestricted(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry) -> (UhfResult, Mp2Energy) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
    let correlation = uhf_mp2(
        &reference,
        &FrozenCore::none(),
        jk.eri(),
        &MemoryBudget::unlimited(),
        &Threads::serial(),
    )
    .unwrap();
    (reference, correlation)
}

#[test]
fn test_closed_shells_vs_pyscf() {
    for (name, reference, basis_json) in [("H2O STO-3G", &H2O_STO_3G, STO_3G), ("H2O cc-pVDZ", &H2O_CC_PVDZ, CC_PVDZ)] {
        let (molecule, basis) = reference.system(basis_json);
        let (scf, correlation) = restricted(&molecule, &basis, &Symmetry::detect(&molecule, &basis));
        reference.check(name, scf.energy, correlation);
    }
}

#[test]
fn test_open_shells_vs_pyscf() {
    // Li has a single electron of spin down, so only spin up has pairs of equal spin.
    for (name, reference, basis_json) in [
        ("Li", &LI_CC_PVTZ, CC_PVTZ_LI),
        ("CH2", &CH2_CC_PVDZ, CC_PVDZ_HCNO),
        ("O2", &O2_CC_PVDZ, CC_PVDZ_HCNO),
        ("OH", &OH_CC_PVDZ, CC_PVDZ_HCNO),
    ] {
        let (molecule, basis) = reference.system(basis_json);
        let (scf, correlation) = unrestricted(&molecule, &basis, &Symmetry::None);
        reference.check(name, scf.energy, correlation);
    }
}

#[test]
fn test_frozen_core_vs_pyscf() {
    for (name, reference, basis_json, selection) in [
        ("H2O", &FROZEN_H2O, CC_PVDZ, frozen("O", 1)),
        ("H2O, standard", &FROZEN_H2O, CC_PVDZ, CoreSelection::Standard),
        ("N2", &FROZEN_N2, CC_PVDZ_HCNO, frozen("N", 1)),
        ("OH", &FROZEN_OH, CC_PVDZ, frozen("O", 1)),
        ("HI", &FROZEN_HI, DEF2_SVP_H_I, frozen("I", 4)),
        // Krypton's shells without those that the potential replaces.
        ("HI, standard", &FROZEN_HI, DEF2_SVP_H_I, CoreSelection::Standard),
        ("RbHe+, 4 bohr", &FROZEN_RBHE_4, DEF2_SVP_HE_RB, frozen("Rb", 4)),
        ("RbHe+, 10 bohr", &FROZEN_RBHE_10, DEF2_SVP_HE_RB, frozen("Rb", 4)),
    ] {
        let (hartree_fock, [canonical, rotated]) = reference.solve(basis_json, &selection);
        assert_approx_eq!(abs => hartree_fock, reference.hartree_fock, PYSCF_TOLERANCE, "{name}");
        let check = |separation: &str, computed: Mp2Energy, [same_spin, opposite_spin]: [f64; 2]| {
            assert_approx_eq!(abs => computed.same_spin, same_spin, PYSCF_TOLERANCE, "{name}, {separation}");
            assert_approx_eq!(abs => computed.opposite_spin, opposite_spin, PYSCF_TOLERANCE, "{name}, {separation}");
        };
        check("rotated", rotated.unwrap(), reference.rotated);
        match reference.canonical {
            Some(expected) => check("canonical", canonical.unwrap(), expected),
            // He 1s and Rb 4p mix.
            None => {
                let error = canonical.unwrap_err();
                assert!(
                    matches!(error, Mp2Error::FrozenCore(FrozenCoreError::UnclearCore { .. })),
                    "{name}: {error:?}"
                );
            }
        }
    }
}

#[test]
fn test_restricted_open_shells_vs_pyscf() {
    for (name, reference, basis_json) in [
        ("Li", &ROHF_LI, CC_PVTZ_LI),
        ("CH2", &ROHF_CH2, CC_PVDZ_HCNO),
        ("O2", &ROHF_O2, CC_PVDZ_HCNO),
        ("OH", &ROHF_OH, CC_PVDZ_HCNO),
    ] {
        let (molecule, basis) = system(reference.atoms, reference.multiplicity, basis_json);
        let (hartree_fock, [all, canonical, rotated]) = restricted_open(
            &molecule,
            &basis,
            &Symmetry::None,
            [
                (CoreSelection::None, CoreSeparation::Canonical),
                (CoreSelection::Standard, CoreSeparation::Canonical),
                (CoreSelection::Standard, CoreSeparation::Rotated),
            ],
        );
        assert_approx_eq!(abs => hartree_fock, reference.hartree_fock, PYSCF_TOLERANCE, "{name}");
        check_parts(name, all, reference.all_electrons, PYSCF_TOLERANCE);
        // The standard core of Li is empty.
        let expected = reference.canonical.unwrap_or(reference.all_electrons);
        check_parts(&format!("{name}, canonical"), canonical, expected, PYSCF_TOLERANCE);
        let expected = reference.rotated.unwrap_or(reference.all_electrons);
        check_parts(&format!("{name}, rotated"), rotated, expected, PYSCF_TOLERANCE);
    }
}

#[test]
fn test_restricted_open_shell_with_symmetry() {
    let (o2, basis) = system(ROHF_O2.atoms, 3, CC_PVDZ_HCNO);
    let all_electrons = [(CoreSelection::None, CoreSeparation::Canonical)];
    let (_, [energy]) = restricted_open(&o2, &basis, &Symmetry::detect(&o2, &basis), all_electrons);
    check_parts("O2 with symmetry", energy, ROHF_O2.all_electrons, PYSCF_TOLERANCE);
}

#[test]
fn test_restricted_open_shell_with_fitted_integrals_vs_pyscf() {
    let reference = &ROHF_OH_FITTED;
    let (hydroxyl, basis) = system(reference.atoms, reference.multiplicity, CC_PVDZ);
    let auxiliary = ao_basis(&hydroxyl, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
    let budget = MemoryBudget::unlimited();
    let mut jk = FactorizedJk::new(EriFactors::density_fitting(&basis, &auxiliary, &budget).unwrap());
    let system = ScfSystem::new(&hydroxyl, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
    let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
    assert_approx_eq!(abs => result.energy, reference.hartree_fock, PYSCF_TOLERANCE);
    let solution = result.with_fock_matrices(&system, &mut jk);
    let energy = rohf_mp2(&solution, &FrozenCore::none(), jk.factors(), &budget, &Threads::serial()).unwrap();
    check_parts("OH fitted", energy, reference.all_electrons, PYSCF_TOLERANCE);

    // The same in symmetry blocks, from their own Hartree–Fock solution.
    let plane = Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]));
    let system = ScfSystem::new(&hydroxyl, &basis, &CorePotentials::default(), &plane, 1e-8).unwrap();
    let [adapted, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(&plane, basis));
    let factors = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
    let mut jk = FactorizedBlockJk::new(factors);
    let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
    assert_approx_eq!(abs => result.energy, reference.hartree_fock, PYSCF_TOLERANCE);
    let solution = result.with_fock_matrices(&system, &mut jk);
    let energy = rohf_mp2(&solution, &FrozenCore::none(), jk.factors(), &budget, &Threads::serial()).unwrap();
    check_parts("OH fitted, blocks", energy, reference.all_electrons, PYSCF_TOLERANCE);
}

#[test]
fn test_restricted_open_closed_shell_is_restricted() {
    let (water, basis) = H2O_CC_PVDZ.system(CC_PVDZ);
    let symmetry = Symmetry::detect(&water, &basis);
    let (_, expected) = restricted(&water, &basis, &symmetry);
    let all_electrons = [(CoreSelection::None, CoreSeparation::Canonical)];
    let (_, [energy]) = restricted_open(&water, &basis, &symmetry, all_electrons);
    // The Fock matrices have no elements between occupied and empty orbitals.
    check_parts("H2O", energy, [expected.same_spin, expected.opposite_spin, 0.0], 1e-10);
}

#[test]
fn test_everything_frozen() {
    let helium = FrozenCoreReference {
        atoms: &[("He", [0.0; 3])],
        charge: 0,
        multiplicity: 1,
        hartree_fock: 0.0,
        canonical: None,
        rotated: [0.0; 2],
    };
    for energy in helium.solve(CC_PVDZ_H_HE, &frozen("He", 1)).1 {
        assert_eq!(energy.unwrap().total(), 0.0);
    }
}

#[test]
fn test_density_fitting_vs_pyscf() {
    for (name, reference) in [("H2O fitted", &H2O_FITTED), ("OH fitted", &OH_FITTED)] {
        let (molecule, basis) = reference.system(CC_PVDZ);
        let auxiliary = ao_basis(&molecule, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        let factors = EriFactors::density_fitting(&basis, &auxiliary, &MemoryBudget::unlimited()).unwrap();
        let (hartree_fock, correlation) = factorized(&molecule, &basis, factors);
        reference.check(name, hartree_fock, correlation);
    }
}

#[test]
fn test_cholesky_converges_to_exact_integrals() {
    for (name, reference) in [("H2O", &H2O_CC_PVDZ), ("OH", &OH_CC_PVDZ)] {
        let (molecule, basis) = reference.system(CC_PVDZ);
        for threshold in [1e-4, 1e-6, 1e-8] {
            let factors = EriFactors::cholesky(&basis, threshold, &MemoryBudget::unlimited()).unwrap();
            let (_, correlation) = factorized(&molecule, &basis, factors);
            for (part, computed, expected) in [
                ("same spin", correlation.same_spin, reference.same_spin),
                ("opposite spin", correlation.opposite_spin, reference.opposite_spin),
            ] {
                assert_approx_eq!(abs => computed, expected, threshold, "{name}, {part}, {threshold:e}");
            }
        }
    }
}

/// The core of the 1s orbitals of C and O or of none.
fn cores(system: &ScfSystem<'_>) -> [FrozenCore; 3] {
    let budget = MemoryBudget::unlimited();
    [
        (CoreSelection::None, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Rotated),
    ]
    .map(|(selection, separation)| FrozenCore::new(system, &selection, separation, &budget).unwrap())
}

#[test]
fn test_blocks_vs_plain_integrals() {
    let all_parts = |energy: Mp2Energy| [energy.same_spin, energy.opposite_spin, energy.singles];
    let plane = |normal| Symmetry::Planar(PlanarSymmetry::new([0.0; 3], normal));
    for (name, reference, basis_json, symmetry, n_irreps) in [
        ("H2O", &H2O_CC_PVDZ, CC_PVDZ, None, 2),
        ("H2O without symmetry", &H2O_STO_3G, STO_3G, Some(Symmetry::None), 1),
        ("OH", &OH_CC_PVDZ, CC_PVDZ_HCNO, Some(plane([1.0, 0.0, 0.0])), 2),
        ("O2", &O2_CC_PVDZ, CC_PVDZ_HCNO, None, 8),
    ] {
        let (molecule, basis) = reference.system(basis_json);
        let symmetry = symmetry.unwrap_or_else(|| Symmetry::detect(&molecule, &basis));
        let (system, mut plain) = setup(&molecule, &basis, &symmetry);
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let budget = MemoryBudget::unlimited();
        let mut blocks = BlockJk::new(EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap());
        assert_eq!(blocks.eri().irreps().len(), n_irreps, "{name}");

        // The energies with fitted integrals don't depend on the symmetry either.
        let auxiliary = BasisSet::from_bse_json(basis_json)
            .unwrap()
            .autoaux()
            .ao_basis(&molecule)
            .unwrap();
        let plain_factors = EriFactors::density_fitting(&basis, &auxiliary, &budget).unwrap();
        let auxiliary = SymmetryAdaptedBasis::new(&symmetry, &auxiliary);
        let factors = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap();

        // From the same orbitals, so that only the integrals differ.
        let unrestricted = uhf(&system, &mut blocks, &UhfSettings::new(TIGHT)).unwrap();
        let energy = uhf_mp2(&unrestricted, &FrozenCore::none(), blocks.eri(), &budget, &Threads::serial()).unwrap();
        reference.check(name, unrestricted.energy, energy);
        let restricted_open = rohf(&system, &mut blocks, &RohfSettings::new(TIGHT)).unwrap();
        let restricted_open = restricted_open.with_fock_matrices(&system, &mut plain);
        for core in cores(&system) {
            let pairs = [
                (
                    uhf_mp2(&unrestricted, &core, blocks.eri(), &budget, &Threads::serial()).unwrap(),
                    uhf_mp2(&unrestricted, &core, plain.eri(), &budget, &Threads::serial()).unwrap(),
                ),
                (
                    rohf_mp2(&restricted_open, &core, blocks.eri(), &budget, &Threads::serial()).unwrap(),
                    rohf_mp2(&restricted_open, &core, plain.eri(), &budget, &Threads::serial()).unwrap(),
                ),
            ];
            for (blocks, plain) in pairs {
                check_parts(name, blocks, all_parts(plain), 1e-12);
            }
            let pairs = [
                (
                    uhf_mp2(&unrestricted, &core, &factors, &budget, &Threads::serial()).unwrap(),
                    uhf_mp2(&unrestricted, &core, &plain_factors, &budget, &Threads::serial()).unwrap(),
                ),
                (
                    rohf_mp2(&restricted_open, &core, &factors, &budget, &Threads::serial()).unwrap(),
                    rohf_mp2(&restricted_open, &core, &plain_factors, &budget, &Threads::serial()).unwrap(),
                ),
            ];
            for (blocks, plain) in pairs {
                check_parts(&format!("{name}, fitted"), blocks, all_parts(plain), 1e-10);
            }
        }
        if molecule.multiplicity() == 1 {
            let restricted = rhf(&system, &mut blocks, &ScfSettings::new(TIGHT)).unwrap();
            for core in cores(&system) {
                let plain = rhf_mp2(&restricted, &core, plain.eri(), &budget, &Threads::serial()).unwrap();
                let blocks = rhf_mp2(&restricted, &core, blocks.eri(), &budget, &Threads::serial()).unwrap();
                check_parts(name, blocks, all_parts(plain), 1e-12);
                let plain = rhf_mp2(&restricted, &core, &plain_factors, &budget, &Threads::serial()).unwrap();
                let blocks = rhf_mp2(&restricted, &core, &factors, &budget, &Threads::serial()).unwrap();
                check_parts(&format!("{name}, fitted"), blocks, all_parts(plain), 1e-10);
            }
        }
    }
}

#[test]
fn test_orbitals_with_angular_momentum_vs_plain_integrals() {
    let all_parts = |energy: Mp2Energy| [energy.same_spin, energy.opposite_spin, energy.singles];
    // Off the origin and along (1, 2, 2).
    let [a, b] = [[0.4, -0.7, 0.2], [1.1, 0.7, 1.6]];
    for (name, atoms, multiplicity, kind) in [
        ("N2", [("N", a), ("N", b)], 1, ShellKind::Spherical),
        ("N2, Cartesian", [("N", a), ("N", b)], 1, ShellKind::Cartesian),
        ("CO", [("C", [0.0; 3]), ("O", [0.0, 0.0, 2.1])], 1, ShellKind::Spherical),
        // Both electrons of a half-filled π pair have spin up.
        ("O2", [("O", a), ("O", b)], 3, ShellKind::Spherical),
    ] {
        let molecule = molecule(&atoms, 0, multiplicity);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
        let symmetry = Symmetry::detect(&molecule, &basis);
        let (system, mut plain) = setup(&molecule, &basis, &symmetry);
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let unlimited = MemoryBudget::unlimited();
        let mut axial = BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &unlimited, &Threads::serial()).unwrap());
        assert!(!axial.eri().has_real_functions(), "{name}");
        // The energies with fitted integrals don't depend on the symmetry either.
        let auxiliary = BasisSet::from_bse_json(CC_PVDZ_HCNO).unwrap().autoaux();
        let auxiliary = auxiliary.ao_basis(&molecule).unwrap();
        let plain_factors = EriFactors::density_fitting(&basis, &auxiliary, &unlimited).unwrap();
        let auxiliary = SymmetryAdaptedBasis::new(&symmetry, &auxiliary);
        let factors = EriFactorBlocks::density_fitting_axial(&adapted, &auxiliary, &unlimited, &Threads::serial()).unwrap();
        assert!(!factors.has_real_functions(), "{name}");

        // From the same orbitals, so that only the integrals differ.
        let unrestricted = uhf(&system, &mut axial, &UhfSettings::new(TIGHT)).unwrap();
        let restricted_open = rohf(&system, &mut axial, &RohfSettings::new(TIGHT)).unwrap();
        let restricted_open = restricted_open.with_fock_matrices(&system, &mut plain);
        let restricted = (multiplicity == 1).then(|| rhf(&system, &mut axial, &ScfSettings::new(TIGHT)).unwrap());
        for core in cores(&system) {
            let solve = |eri: BlockSource<'_>, budget: &MemoryBudget| {
                let mut energies = vec![
                    uhf_mp2(&unrestricted, &core, eri, budget, &Threads::serial())?,
                    rohf_mp2(&restricted_open, &core, eri, budget, &Threads::serial())?,
                ];
                if let Some(restricted) = &restricted {
                    energies.push(rhf_mp2(restricted, &core, eri, budget, &Threads::serial())?);
                }
                Ok::<_, Mp2Error>(energies)
            };
            let expected = solve(plain.eri().into(), &unlimited).unwrap();
            let computed = solve(axial.eri().into(), &unlimited).unwrap();
            for (&computed, &expected) in computed.iter().zip(&expected) {
                check_parts(name, computed, all_parts(expected), 1e-12);
            }
            let expected = solve((&plain_factors).into(), &unlimited).unwrap();
            let fitted = solve((&factors).into(), &unlimited).unwrap();
            for (fitted, expected) in fitted.into_iter().zip(expected) {
                check_parts(&format!("{name}, fitted"), fitted, all_parts(expected), 1e-11);
            }

            // In smaller and smaller parts, which separate the orbitals of m and −m, until not even
            // a single orbital fits.
            let limits = (0..).map(|k| (1 << 22) >> k);
            let in_parts: Vec<_> = limits
                .map_while(|limit| solve(axial.eri().into(), &MemoryBudget::new(limit)).ok())
                .collect();
            assert!(in_parts.len() > 3, "{name}");
            for energies in in_parts {
                for (energy, &computed) in energies.into_iter().zip(&computed) {
                    check_parts(name, energy, all_parts(computed), 1e-13);
                }
            }
        }
    }
}

#[test]
fn test_vectors_in_blocks_vs_exact_integrals() {
    // Each with its own Hartree–Fock solution. O2 has 8 irreps and water has 2.
    for (name, reference, basis_json) in [("H2O", &H2O_CC_PVDZ, CC_PVDZ), ("O2", &O2_CC_PVDZ, CC_PVDZ_HCNO)] {
        let (molecule, basis) = reference.system(basis_json);
        let budget = MemoryBudget::unlimited();
        for symmetry in [Symmetry::detect(&molecule, &basis), Symmetry::None] {
            let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            // The threshold bounds the errors of the integrals. Those of the energies are close to
            // it, but not bounded: with other functions other vectors are chosen, and for O2 those
            // over functions with a definite angular momentum happen to give twice the threshold.
            let kinds = [EriFactorBlocks::cholesky, EriFactorBlocks::cholesky_axial]
                .into_iter()
                .zip([1.0, 3.0]);
            let thresholds = [1e-4, 1e-6, 1e-8].into_iter();
            for (threshold, (compute, factor)) in
                thresholds.flat_map(|threshold| kinds.clone().map(move |kind| (threshold, kind)))
            {
                let mut jk = FactorizedBlockJk::new(compute(&adapted, threshold, &budget, &Threads::serial()).unwrap());
                let correlation = if molecule.multiplicity() == 1 {
                    let solution = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
                    rhf_mp2(&solution, &FrozenCore::none(), jk.factors(), &budget, &Threads::serial()).unwrap()
                } else {
                    let solution = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
                    uhf_mp2(&solution, &FrozenCore::none(), jk.factors(), &budget, &Threads::serial()).unwrap()
                };
                for (part, computed, expected) in [
                    ("same spin", correlation.same_spin, reference.same_spin),
                    ("opposite spin", correlation.opposite_spin, reference.opposite_spin),
                ] {
                    let real = jk.factors().has_real_functions();
                    assert_approx_eq!(
                        abs => computed, expected, factor * threshold,
                        "{name}, {part}, {threshold:e}, {symmetry:?}, real functions: {real}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_blocks_in_parts() {
    // 4 occupied and 2 empty orbitals are even, one occupied one is odd.
    let (water, basis) = H2O_STO_3G.system(STO_3G);
    let symmetry = Symmetry::detect(&water, &basis);
    let system = ScfSystem::new(&water, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let eri = EriBlocks::compute(&adapted, 0.0, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
    let mut jk = BlockJk::new(eri);
    let restricted = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
    let unrestricted = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
    let none = FrozenCore::none();

    // Vectors need the integrals and the transformed vectors of one irrep, or of some vectors.
    let factors = EriFactorBlocks::cholesky(&adapted, 1e-8, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
    let solve = |bytes: usize| {
        let budget = MemoryBudget::new(bytes);
        let energy = rhf_mp2(&restricted, &none, &factors, &budget, &Threads::serial());
        assert_eq!(budget.used(), 0);
        energy
    };
    let integrals = 8 * (8 * 8 + 2 * 2);
    let expected = solve(1 << 20).unwrap();
    for n_vectors in [1, 5] {
        let energy = solve(integrals + 8 * 8 * n_vectors).unwrap();
        let expected = [expected.same_spin, expected.opposite_spin, expected.singles];
        check_parts(&format!("{n_vectors} vectors"), energy, expected, 1e-14);
    }
    assert!(solve(integrals + 8 * 8 - 1).is_err());

    // 6 even and 1 odd function give 22 even and 6 odd pairs. For the pairs jb of all j these are
    // 22 · 8 + 6 · 2 half-transformed and 8 · 8 + 2 · 2 integrals, and for a single even orbital j
    // 22 · 2 and 8 · 2.
    let (all, one) = (8 * (22 * 8 + 6 * 2 + 8 * 8 + 2 * 2), 8 * (22 * 2 + 8 * 2));
    let mut expected = None;
    for limit in [all, all - 1, all / 2, one] {
        let budget = MemoryBudget::new(limit);
        let energies = [
            rhf_mp2(&restricted, &none, jk.eri(), &budget, &Threads::serial()).unwrap(),
            uhf_mp2(&unrestricted, &none, jk.eri(), &budget, &Threads::serial()).unwrap(),
        ];
        assert_eq!(budget.used(), 0);
        let expected = *expected.get_or_insert(energies);
        for (energy, expected) in energies.into_iter().zip(expected) {
            check_parts(
                &format!("{limit} bytes"),
                energy,
                [expected.same_spin, expected.opposite_spin, expected.singles],
                1e-14,
            );
        }
    }
    let error = rhf_mp2(&restricted, &none, jk.eri(), &MemoryBudget::new(one - 1), &Threads::serial()).unwrap_err();
    assert!(
        matches!(error, Mp2Error::Memory(MemoryError::ExceedsBudget { .. })),
        "{error:?}"
    );
}

#[test]
fn test_threads_do_not_change_the_energy() {
    // OH⁻ and OH beside H2O, with enough orbitals that the transformation and the sum are divided.
    let atoms = [
        ("O", [0.0, -0.1432, 0.0]),
        ("H", [1.638, 1.1365, 0.0]),
        ("H", [-1.638, 1.1365, 0.0]),
        ("O", [0.3, 0.2, 5.5]),
        ("H", [0.1, 1.9, 6.2]),
    ];
    let [anion, radical] = [(-1, 1), (0, 2)].map(|(charge, multiplicity)| molecule(&atoms, charge, multiplicity));
    let basis = ao_basis(&radical, CC_PVDZ, ShellKind::Spherical);
    let adapted = SymmetryAdaptedBasis::new(&Symmetry::None, &basis);
    let (budget, core) = (MemoryBudget::unlimited(), FrozenCore::none());
    let mut jk = BlockJk::new(EriBlocks::compute(&adapted, 1e-12, &budget, &Threads::serial()).unwrap());
    let factors = EriFactorBlocks::cholesky(&adapted, 1e-6, &budget, &Threads::serial()).unwrap();
    let system = |molecule| ScfSystem::new(molecule, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
    let convergence = Convergence {
        energy: 1e-8,
        commutator: 1e-6,
        max_iterations: 100,
    };

    let restricted = rhf(&system(&anion), &mut jk, &ScfSettings::new(convergence)).unwrap();
    let system = system(&radical);
    let unrestricted = uhf(&system, &mut jk, &UhfSettings::new(convergence)).unwrap();
    let open = rohf(&system, &mut jk, &RohfSettings::new(convergence)).unwrap();
    let open = open.with_fock_matrices(&system, &mut jk);
    for (name, eri) in [("exact", BlockSource::from(jk.eri())), ("vectors", (&factors).into())] {
        let energies = |threads: &Threads| {
            [
                rhf_mp2(&restricted, &core, eri, &budget, threads).unwrap(),
                uhf_mp2(&unrestricted, &core, eri, &budget, threads).unwrap(),
                rohf_mp2(&open, &core, eri, &budget, threads).unwrap(),
            ]
        };
        let expected = energies(&Threads::serial());
        for n_threads in [2, 6] {
            let threads = Threads::new(NonZeroUsize::new(n_threads).unwrap()).unwrap();
            for (method, (computed, expected)) in ["RHF", "UHF", "ROHF"]
                .iter()
                .zip(energies(&threads).into_iter().zip(expected))
            {
                let expected = [expected.same_spin, expected.opposite_spin, expected.singles];
                check_parts(&format!("{method}, {name}, {n_threads} threads"), computed, expected, 1e-13);
            }
        }
    }
}

#[test]
fn test_symmetry_does_not_change_the_energy() {
    // With D∞h, the degenerate π orbitals of O2 are other combinations than without symmetry.
    let (o2, basis) = O2_CC_PVDZ.system(CC_PVDZ_HCNO);
    let (scf, correlation) = unrestricted(&o2, &basis, &Symmetry::detect(&o2, &basis));
    O2_CC_PVDZ.check("O2 with symmetry", scf.energy, correlation);
}

#[test]
fn test_unrestricted_closed_shell_is_restricted() {
    let (water, basis) = H2O_CC_PVDZ.system(CC_PVDZ);
    let symmetry = Symmetry::detect(&water, &basis);
    let (_, expected) = restricted(&water, &basis, &symmetry);
    let (_, correlation) = unrestricted(&water, &basis, &symmetry);
    assert_approx_eq!(abs => correlation.same_spin, expected.same_spin, 1e-10);
    assert_approx_eq!(abs => correlation.opposite_spin, expected.opposite_spin, 1e-10);
}

#[test]
fn test_distant_atoms_are_independent() {
    let (atom, atom_basis) = system(&[("He", [0.0; 3])], 1, CC_PVDZ_H_HE);
    let (_, one) = restricted(&atom, &atom_basis, &Symmetry::None);
    let (pair, pair_basis) = system(&[("He", [0.0; 3]), ("He", [0.0, 0.0, 100.0])], 1, CC_PVDZ_H_HE);
    // With symmetry the orbitals extend over both atoms, and electrons of equal spin on different
    // atoms must cancel exactly.
    let (_, two) = restricted(&pair, &pair_basis, &Symmetry::detect(&pair, &pair_basis));
    assert!(one.total() < -0.02, "{one:?}");
    assert_eq!(one.same_spin, 0.0);
    assert_approx_eq!(abs => two.total(), 2.0 * one.total(), 1e-10);
    assert_approx_eq!(abs => two.same_spin, 0.0, 1e-10);
}

#[test]
fn test_one_electron_has_no_correlation() {
    let (hydrogen, basis) = system(&[("H", [0.0; 3])], 2, CC_PVDZ);
    let (_, correlation) = unrestricted(&hydrogen, &basis, &Symmetry::None);
    assert_eq!((correlation.same_spin, correlation.opposite_spin), (0.0, 0.0));
    let all_electrons = [(CoreSelection::None, CoreSeparation::Canonical)];
    let (_, [energy]) = restricted_open(&hydrogen, &basis, &Symmetry::None, all_electrons);
    check_parts("H", energy, [0.0; 3], 1e-20);
}

#[test]
fn test_no_empty_orbitals() {
    // He with a single function, whose orbital is occupied.
    let shell = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.8], vec![1.0]).unwrap();
    let basis = AoBasis::new(vec![shell]);
    let helium = molecule(&[("He", [0.0; 3])], 0, 1);
    assert_eq!(restricted(&helium, &basis, &Symmetry::None).1.total(), 0.0);
    assert_eq!(unrestricted(&helium, &basis, &Symmetry::None).1.total(), 0.0);
}

#[test]
fn test_memory_budget() {
    let (water, basis) = H2O_STO_3G.system(STO_3G);
    let (system, mut jk) = setup(&water, &basis, &Symmetry::None);
    let restricted = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
    let unrestricted = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
    let restricted_open = rohf(&system, &mut jk, &RohfSettings::new(TIGHT)).unwrap();
    let restricted_open = restricted_open.with_fock_matrices(&system, &mut jk);
    // 5 occupied and 2 empty orbitals: 100 integrals of 8 bytes. The half-transformed ones take
    // 28 pairs of functions times 5 for a single orbital.
    let enough = 8 * (100 + 28 * 5);
    let budget = MemoryBudget::new(enough);
    rhf_mp2(&restricted, &FrozenCore::none(), jk.eri(), &budget, &Threads::serial()).unwrap();
    assert_eq!(budget.used(), 0);
    // The three combinations of spins aren't held together.
    uhf_mp2(&unrestricted, &FrozenCore::none(), jk.eri(), &budget, &Threads::serial()).unwrap();
    rohf_mp2(&restricted_open, &FrozenCore::none(), jk.eri(), &budget, &Threads::serial()).unwrap();
    assert_eq!(budget.used(), 0);

    let budget = MemoryBudget::new(enough - 1);
    for error in [
        rhf_mp2(&restricted, &FrozenCore::none(), jk.eri(), &budget, &Threads::serial()).unwrap_err(),
        uhf_mp2(&unrestricted, &FrozenCore::none(), jk.eri(), &budget, &Threads::serial()).unwrap_err(),
        rohf_mp2(&restricted_open, &FrozenCore::none(), jk.eri(), &budget, &Threads::serial()).unwrap_err(),
    ] {
        assert!(
            matches!(error, Mp2Error::Memory(MemoryError::ExceedsBudget { .. })),
            "{error:?}"
        );
    }
    assert_eq!(budget.used(), 0);
}
