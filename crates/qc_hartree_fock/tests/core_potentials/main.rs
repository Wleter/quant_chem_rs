//! Hartree–Fock with effective core potentials against PySCF.

use qc_basis::BasisSet;
use qc_basis::test_utils::molecule;
use qc_hartree_fock::{
    RohfSettings,
    UhfSettings,
    rhf,
    rohf,
    uhf,
};
use qc_integral::EriTensor;
use qc_jk::InCoreJk;
use qc_molecule::Molecule;
use qc_operator::CorePotentials;
use qc_scf::{
    Convergence,
    Guess,
    Orbitals,
    ScfSettings,
    ScfSystem,
};
use qc_shell::AoBasis;
use qc_symmetry::Symmetry;
use qc_utils::assert_approx_eq;
use qc_utils::memory::MemoryBudget;

// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

use reference_values::{
    HI,
    HI_SBKJC,
    RB_ROHF,
    RB_UHF,
    RB2,
    RBH_LANL2DZ,
    RBHE_CATION,
    SR,
};

const DEF2_SVP_H_I: &str = include_str!("../../../qc_basis/test_data/def2-svp_h_i.json");
const DEF2_SVP_HE_RB: &str = include_str!("../../../qc_basis/test_data/def2-svp_he_rb.json");
const DEF2_SVP_SR: &str = include_str!("../../../qc_basis/test_data/def2-svp_sr.json");
/// The local part of the potential of Rb contains `1 / r` and `1 / r²`.
const LANL2DZ_H_RB: &str = include_str!("../../../qc_basis/test_data/lanl2dz_h_rb.json");
/// The local part of the potential of I contains `1 / r`.
const SBKJC_VDZ_H_I: &str = include_str!("../../../qc_basis/test_data/sbkjc-vdz_h_i.json");

/// The errors of the orbital energies are several times the commutator.
const CONVERGENCE: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-10,
    max_iterations: 100,
};

/// Absolute tolerance for total and orbital energies, in Eₕ.
const TOLERANCE: f64 = 1e-9;

/// A molecule with its energies in a basis set, in Eₕ.
struct Reference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    charge: i32,
    multiplicity: u32,
    energy: f64,
    /// Of the spin-up electrons for UHF.
    orbital_energies: &'static [f64],
    /// Empty except for UHF.
    beta_energies: &'static [f64],
    /// The orbital energies of [`ScfSystem::sap_hamiltonian`].
    sap_orbital_energies: &'static [f64],
}

impl Reference {
    /// Returns the molecule with every position changed by `transform`, its basis and its core
    /// potentials.
    fn setup(&self, basis_json: &str, transform: impl Fn([f64; 3]) -> [f64; 3]) -> (Molecule, AoBasis, CorePotentials) {
        let basis_set = BasisSet::from_bse_json(basis_json).unwrap();
        let atoms: Vec<_> = self
            .atoms
            .iter()
            .map(|&(symbol, position)| (symbol, transform(position)))
            .collect();
        let molecule = molecule(&atoms, self.charge, self.multiplicity)
            .with_core_electrons(|element| basis_set.core_electrons(element))
            .unwrap();
        let basis = basis_set.ao_basis(&molecule).unwrap();
        let core_potentials = CorePotentials::new(&molecule, |element| basis_set.core_potential(element)).unwrap();
        (molecule, basis, core_potentials)
    }
}

/// Returns the system with the symmetry of the molecule, and its J/K builder.
fn system<'a>(molecule: &Molecule, basis: &'a AoBasis, core_potentials: &CorePotentials) -> (ScfSystem<'a>, InCoreJk<'a>) {
    let symmetry = Symmetry::detect(molecule, basis);
    let system = ScfSystem::new(molecule, basis, core_potentials, &symmetry, 1e-8).unwrap();
    let eri = EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap();
    (system, InCoreJk::new(eri))
}

#[test]
fn test_rhf_vs_pyscf() {
    for (name, reference, basis_json) in [
        ("HI", &HI, DEF2_SVP_H_I),
        ("Sr", &SR, DEF2_SVP_SR),
        ("RbHe+", &RBHE_CATION, DEF2_SVP_HE_RB),
        ("Rb2", &RB2, DEF2_SVP_HE_RB),
        ("RbH, LANL2DZ", &RBH_LANL2DZ, LANL2DZ_H_RB),
        ("HI, SBKJC-VDZ", &HI_SBKJC, SBKJC_VDZ_H_I),
    ] {
        let (molecule, basis, core_potentials) = reference.setup(basis_json, |position| position);
        let (system, mut jk) = system(&molecule, &basis, &core_potentials);
        for guess in [Guess::Sap, Guess::Core] {
            let settings = ScfSettings {
                guess: guess.clone(),
                ..ScfSettings::new(CONVERGENCE)
            };
            let result = rhf(&system, &mut jk, &settings).unwrap();
            assert_approx_eq!(abs => result.energy, reference.energy, TOLERANCE, "{name}, {guess:?}");
            assert_approx_eq!(
                abs iter => result.orbitals.energies(), reference.orbital_energies, TOLERANCE, "{name}, {guess:?}"
            );
        }
    }
}

#[test]
fn test_open_shells_vs_pyscf() {
    let (molecule, basis, core_potentials) = RB_UHF.setup(DEF2_SVP_HE_RB, |position| position);
    let (system, mut jk) = system(&molecule, &basis, &core_potentials);

    let result = uhf(&system, &mut jk, &UhfSettings::new(CONVERGENCE)).unwrap();
    assert_approx_eq!(abs => result.energy, RB_UHF.energy, TOLERANCE, "UHF");
    for (set, energies) in [(&result.alpha, RB_UHF.orbital_energies), (&result.beta, RB_UHF.beta_energies)] {
        assert_approx_eq!(abs iter => set.orbitals.energies(), energies, TOLERANCE, "UHF");
    }

    let result = rohf(&system, &mut jk, &RohfSettings::new(CONVERGENCE)).unwrap();
    assert_approx_eq!(abs => result.energy, RB_ROHF.energy, TOLERANCE, "ROHF");
    assert_approx_eq!(abs iter => result.orbitals.energies(), RB_ROHF.orbital_energies, TOLERANCE, "ROHF");
}

#[test]
fn test_atomic_potentials_vs_pyscf() {
    for (name, reference, basis_json) in [
        ("HI", &HI, DEF2_SVP_H_I),
        ("Sr", &SR, DEF2_SVP_SR),
        ("RbHe+", &RBHE_CATION, DEF2_SVP_HE_RB),
        ("Rb2", &RB2, DEF2_SVP_HE_RB),
        ("RbH, LANL2DZ", &RBH_LANL2DZ, LANL2DZ_H_RB),
        ("HI, SBKJC-VDZ", &HI_SBKJC, SBKJC_VDZ_H_I),
    ] {
        let (molecule, basis, core_potentials) = reference.setup(basis_json, |position| position);
        let (system, _) = system(&molecule, &basis, &core_potentials);
        let orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
        assert_approx_eq!(abs iter => orbitals.energies(), reference.sap_orbital_energies, TOLERANCE, "{name}");
    }
}

#[test]
fn test_energy_of_a_moved_molecule() {
    let (sin, cos) = 0.7_f64.sin_cos();
    let transform = |[x, y, z]: [f64; 3]| [cos * x + sin * z + 1.0, y - 0.5, cos * z - sin * x + 2.0];
    let (molecule, basis, core_potentials) = HI.setup(DEF2_SVP_H_I, transform);
    let (system, mut jk) = system(&molecule, &basis, &core_potentials);
    let result = rhf(&system, &mut jk, &ScfSettings::new(CONVERGENCE)).unwrap();
    assert_approx_eq!(abs => result.energy, HI.energy, TOLERANCE);
}
