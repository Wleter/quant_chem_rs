//! MP2 correlation energies against PySCF, and the relations between them that hold for every
//! molecule.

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
    UhfResult,
    UhfSettings,
    rhf,
    uhf,
};
use qc_integral::{
    EriFactors,
    EriTensor,
};
use qc_jk::{
    FactorizedJk,
    InCoreJk,
};
use qc_molecule::Molecule;
use qc_mp2::{
    Mp2Energy,
    rhf_mp2,
    uhf_mp2,
};
use qc_operator::CorePotentials;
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
use qc_symmetry::Symmetry;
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
    H2O_CC_PVDZ,
    H2O_FITTED,
    H2O_STO_3G,
    LI_CC_PVTZ,
    O2_CC_PVDZ,
    OH_CC_PVDZ,
    OH_FITTED,
};

const CC_PVDZ_H_HE: &str = include_str!("../../../qc_basis/test_data/cc-pvdz_h_he.json");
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
        (reference.energy, rhf_mp2(&reference, jk.factors(), &budget).unwrap())
    } else {
        let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
        (reference.energy, uhf_mp2(&reference, jk.factors(), &budget).unwrap())
    }
}

/// The tightly converged RHF solution and its correlation energy.
fn restricted(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry) -> (RhfResult, Mp2Energy) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
    let correlation = rhf_mp2(&reference, jk.eri(), &MemoryBudget::unlimited()).unwrap();
    (reference, correlation)
}

/// The tightly converged UHF solution and its correlation energy.
fn unrestricted(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry) -> (UhfResult, Mp2Energy) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
    let correlation = uhf_mp2(&reference, jk.eri(), &MemoryBudget::unlimited()).unwrap();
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
    // 5 occupied and 2 empty orbitals: 100 integrals of 8 bytes. The half-transformed ones take
    // 28 pairs of functions times 5 for a single orbital.
    let enough = 8 * (100 + 28 * 5);
    let budget = MemoryBudget::new(enough);
    rhf_mp2(&restricted, jk.eri(), &budget).unwrap();
    assert_eq!(budget.used(), 0);
    // The three combinations of spins aren't held together.
    uhf_mp2(&unrestricted, jk.eri(), &budget).unwrap();
    assert_eq!(budget.used(), 0);

    let budget = MemoryBudget::new(enough - 1);
    for error in [
        rhf_mp2(&restricted, jk.eri(), &budget).unwrap_err(),
        uhf_mp2(&unrestricted, jk.eri(), &budget).unwrap_err(),
    ] {
        assert!(matches!(error, MemoryError::ExceedsBudget { .. }), "{error:?}");
    }
    assert_eq!(budget.used(), 0);
}
