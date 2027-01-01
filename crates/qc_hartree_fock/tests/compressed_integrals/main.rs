//! Hartree–Fock energies with approximate electron-repulsion integrals: fitted ones against PySCF,
//! and those of the Cholesky decomposition against the exact ones.

use qc_basis::BasisSet;
use qc_basis::test_utils::{
    CC_PVDZ,
    DEF2_UNIVERSAL_JKFIT,
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    RohfSettings,
    UhfSettings,
    rhf,
    rohf,
    uhf,
};
use qc_integral::{
    EriFactorBlocks,
    EriFactors,
    EriTensor,
};
use qc_jk::{
    FactorizedBlockJk,
    FactorizedJk,
    InCoreJk,
    JkBuilder,
};
use qc_molecule::Molecule;
use qc_operator::CorePotentials;
use qc_parallel::Threads;
use qc_scf::{
    Convergence,
    ScfSettings,
    ScfSystem,
};
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::{
    Symmetry,
    SymmetryAdaptedBasis,
};
use qc_utils::assert_approx_eq;
use qc_utils::memory::MemoryBudget;

// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

use reference_values::{
    H2O_RHF,
    O2_ROHF,
    O2_UHF,
};

const CONVERGENCE: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-9,
    max_iterations: 100,
};

/// A molecule with its total energies in cc-pVDZ (spherical), in Eₕ.
struct FittedReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    multiplicity: u32,
    /// With exact integrals.
    exact: f64,
    /// Fitted in def2-universal-JKFIT.
    jkfit: f64,
    /// Fitted in the auxiliary basis generated from cc-pVDZ.
    autoaux: f64,
}

#[derive(Clone, Copy, Debug)]
enum Method {
    Rhf,
    Uhf,
    Rohf,
}

const SYSTEMS: [(Method, &FittedReference); 3] = [(Method::Rhf, &H2O_RHF), (Method::Uhf, &O2_UHF), (Method::Rohf, &O2_ROHF)];

impl FittedReference {
    fn system(&self) -> (Molecule, AoBasis) {
        let molecule = molecule(self.atoms, 0, self.multiplicity);
        let basis = ao_basis(&molecule, CC_PVDZ, ShellKind::Spherical);
        (molecule, basis)
    }
}

/// Returns the converged total energy with the integrals of `jk` over `basis`.
fn energy(method: Method, molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry, jk: &mut dyn JkBuilder) -> f64 {
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), symmetry, 1e-8).unwrap();
    match method {
        Method::Rhf => rhf(&system, jk, &ScfSettings::new(CONVERGENCE)).unwrap().energy,
        Method::Uhf => uhf(&system, jk, &UhfSettings::new(CONVERGENCE)).unwrap().energy,
        Method::Rohf => rohf(&system, jk, &RohfSettings::new(CONVERGENCE)).unwrap().energy,
    }
}

#[test]
fn test_density_fitting_vs_pyscf() {
    let generated = BasisSet::from_bse_json(CC_PVDZ).unwrap().autoaux();
    for (method, reference) in SYSTEMS {
        let (molecule, basis) = reference.system();
        let jkfit = ao_basis(&molecule, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        let autoaux = generated.ao_basis(&molecule).unwrap();
        for (name, auxiliary, expected) in [("JKFIT", jkfit, reference.jkfit), ("AutoAux", autoaux, reference.autoaux)] {
            let factors = EriFactors::density_fitting(&basis, &auxiliary, &MemoryBudget::unlimited()).unwrap();
            let detected = Symmetry::detect(&molecule, &basis);
            let plain = energy(method, &molecule, &basis, &detected, &mut FactorizedJk::new(factors));
            assert_approx_eq!(abs => plain, expected, 1e-9, "{method:?}, {name}");
            // The symmetry doesn't change the fitted integrals.
            for symmetry in [&detected, &Symmetry::None] {
                let [adapted, auxiliary] = [&basis, &auxiliary].map(|basis| SymmetryAdaptedBasis::new(symmetry, basis));
                for compute in [EriFactorBlocks::density_fitting, EriFactorBlocks::density_fitting_axial] {
                    let factors = compute(&adapted, &auxiliary, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
                    let energy = energy(method, &molecule, &basis, symmetry, &mut FactorizedBlockJk::new(factors));
                    assert_approx_eq!(abs => energy, plain, 1e-10, "{method:?}, {name}, {symmetry:?}");
                }
            }
        }
    }
}

#[test]
fn test_cholesky_converges_to_exact_integrals() {
    for (method, reference) in SYSTEMS {
        let (molecule, basis) = reference.system();
        let eri = EriTensor::compute(&basis, 0.0, &MemoryBudget::unlimited()).unwrap();
        let detected = Symmetry::detect(&molecule, &basis);
        let exact = energy(method, &molecule, &basis, &detected, &mut InCoreJk::new(eri));
        assert_approx_eq!(abs => exact, reference.exact, 1e-9, "{method:?}, exact");
        for threshold in [1e-4, 1e-6, 1e-8] {
            let factors = EriFactors::cholesky(&basis, threshold, &MemoryBudget::unlimited()).unwrap();
            let mut jk = FactorizedJk::new(factors);
            // The vectors have the symmetry of the molecule only to within the threshold, but the
            // iterations must converge with it too.
            for symmetry in [&detected, &Symmetry::None] {
                let energy = energy(method, &molecule, &basis, symmetry, &mut jk);
                assert_approx_eq!(abs => energy, exact, 10.0 * threshold, "{method:?}, {threshold:e}, {symmetry:?}");
            }
            // These have the symmetry of the molecule exactly.
            for symmetry in [&detected, &Symmetry::None] {
                let adapted = SymmetryAdaptedBasis::new(symmetry, &basis);
                for compute in [EriFactorBlocks::cholesky, EriFactorBlocks::cholesky_axial] {
                    let factors = compute(&adapted, threshold, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
                    let energy = energy(method, &molecule, &basis, symmetry, &mut FactorizedBlockJk::new(factors));
                    let case = format!("blocks, {method:?}, {threshold:e}, {symmetry:?}");
                    assert_approx_eq!(abs => energy, exact, 10.0 * threshold, "{case}");
                }
            }
        }
    }
}
