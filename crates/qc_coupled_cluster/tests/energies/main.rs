//! CCSD correlation energies against PySCF, and the relations between them that hold for every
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
use qc_coupled_cluster::{
    CcsdConvergence,
    CcsdError,
    CcsdResult,
    CcsdSettings,
    CcsdTResult,
    rhf_ccsd,
    rhf_ccsd_t,
    rohf_ccsd,
    rohf_ccsd_t,
    rohf_rccsd,
    rohf_rccsd_t,
    uhf_ccsd,
    uhf_ccsd_t,
};
use qc_hartree_fock::{
    RohfSettings,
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
    JkBuilder,
};
use qc_molecule::Molecule;
use qc_operator::CorePotentials;
use qc_orbital_integrals::{
    BlockSource,
    CoreSelection,
    CoreSeparation,
    EriSource,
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
#[rustfmt::skip]
mod restricted_reference_values;

use reference_values::{
    CH2_CC_PVDZ,
    CH2_CC_PVDZ_TRIPLES,
    CO_CC_PVDZ,
    CO_CC_PVDZ_TRIPLES,
    FROZEN_H2O_CANONICAL,
    FROZEN_H2O_CANONICAL_TRIPLES,
    FROZEN_H2O_ROTATED,
    FROZEN_H2O_ROTATED_TRIPLES,
    FROZEN_OH_CANONICAL,
    FROZEN_OH_CANONICAL_TRIPLES,
    FROZEN_OH_ROTATED,
    FROZEN_OH_ROTATED_TRIPLES,
    FROZEN_ROHF_CH2_CANONICAL,
    FROZEN_ROHF_CH2_CANONICAL_TRIPLES,
    FROZEN_ROHF_CH2_ROTATED,
    FROZEN_ROHF_CH2_ROTATED_TRIPLES,
    FROZEN_ROHF_OH_CANONICAL,
    FROZEN_ROHF_OH_CANONICAL_TRIPLES,
    FROZEN_ROHF_OH_ROTATED,
    FROZEN_ROHF_OH_ROTATED_TRIPLES,
    H2_CC_PVDZ,
    H2O_CC_PVDZ,
    H2O_CC_PVDZ_TRIPLES,
    H2O_FITTED,
    H2O_FITTED_TRIPLES,
    H2O_STO_3G,
    H2O_STO_3G_TRIPLES,
    N2_CC_PVDZ,
    N2_CC_PVDZ_TRIPLES,
    O2_CC_PVDZ,
    O2_CC_PVDZ_TRIPLES,
    OH_CC_PVDZ,
    OH_CC_PVDZ_TRIPLES,
    OH_FITTED,
    OH_FITTED_TRIPLES,
    ROHF_CH2_CC_PVDZ,
    ROHF_CH2_CC_PVDZ_TRIPLES,
    ROHF_O2_CC_PVDZ,
    ROHF_O2_CC_PVDZ_TRIPLES,
    ROHF_OH_CC_PVDZ,
    ROHF_OH_CC_PVDZ_TRIPLES,
    ROHF_OH_FITTED,
    ROHF_OH_FITTED_TRIPLES,
};
use restricted_reference_values::{
    FROZEN_RCCSD_CH2_CANONICAL,
    FROZEN_RCCSD_CH2_CANONICAL_TRIPLES,
    FROZEN_RCCSD_CH2_ROTATED,
    FROZEN_RCCSD_CH2_ROTATED_TRIPLES,
    FROZEN_RCCSD_OH_CANONICAL,
    FROZEN_RCCSD_OH_CANONICAL_TRIPLES,
    FROZEN_RCCSD_OH_ROTATED,
    FROZEN_RCCSD_OH_ROTATED_TRIPLES,
    RCCSD_CH2,
    RCCSD_CH2_TRIPLES,
    RCCSD_O2,
    RCCSD_O2_TRIPLES,
    RCCSD_OH,
    RCCSD_OH_TRIPLES,
};

const CC_PVDZ_H_HE: &str = include_str!("../../../qc_basis/test_data/cc-pvdz_h_he.json");

/// The correlation energy is linear in the error of the orbitals.
const TIGHT_SCF: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-10,
    max_iterations: 100,
};

const TIGHT: CcsdSettings = CcsdSettings {
    convergence: CcsdConvergence {
        amplitudes: 1e-10,
        energy: 1e-11,
        max_iterations: 50,
    },
    diis_history: 8,
};

/// Absolute tolerance against PySCF, in Eₕ. PySCF's gradient is converged to 1e-9.
const PYSCF_TOLERANCE: f64 = 1e-9;

/// A molecule with its energies in Eₕ.
struct CcsdReference {
    /// Symbols and positions in bohr.
    atoms: &'static [(&'static str, [f64; 3])],
    multiplicity: u32,
    hartree_fock: f64,
    correlation: f64,
    t1_diagnostic: f64,
}

impl CcsdReference {
    fn system(&self, basis_json: &str) -> (Molecule, AoBasis) {
        system(self.atoms, self.multiplicity, basis_json)
    }

    fn check(&self, name: &str, (hartree_fock, ccsd): (f64, CcsdResult)) {
        assert_approx_eq!(abs => hartree_fock, self.hartree_fock, PYSCF_TOLERANCE, "{name}");
        assert_approx_eq!(abs => ccsd.correlation_energy, self.correlation, PYSCF_TOLERANCE, "{name}");
        // Not variational, so its error is that of the amplitudes.
        assert_approx_eq!(abs => ccsd.t1_diagnostic, self.t1_diagnostic, 1e-8, "{name}");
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

/// The RHF energy and the CCSD solution, both tightly converged.
fn restricted(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry) -> (f64, CcsdResult) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
    let ccsd = rhf_ccsd(
        &reference,
        &FrozenCore::none(),
        jk.eri(),
        &TIGHT,
        &MemoryBudget::unlimited(),
        &Threads::serial(),
    )
    .unwrap();
    (reference.energy, ccsd)
}

/// The UHF energy and the CCSD solution, both tightly converged.
fn unrestricted(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry) -> (f64, CcsdResult) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
    let ccsd = uhf_ccsd(
        &reference,
        &FrozenCore::none(),
        jk.eri(),
        &TIGHT,
        &MemoryBudget::unlimited(),
        &Threads::serial(),
    )
    .unwrap();
    (reference.energy, ccsd)
}

/// The ROHF energy and the CCSD solution, both tightly converged.
fn restricted_open(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry) -> (f64, CcsdResult) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    solve(Method::Rohf, &system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none())
}

#[derive(Clone, Copy, Debug)]
enum Method {
    Rhf,
    Uhf,
    Rohf,
    /// ROHF with restricted amplitudes.
    RohfRestricted,
}

/// The Hartree–Fock energy and the CCSD solution, both tightly converged, with the integrals `eri`
/// of `jk` in both.
fn solve<J: JkBuilder>(
    method: Method,
    system: &ScfSystem<'_>,
    jk: &mut J,
    eri: impl for<'a> Fn(&'a J) -> EriSource<'a>,
    core: &FrozenCore,
) -> (f64, CcsdResult) {
    let budget = MemoryBudget::unlimited();
    match method {
        Method::Rhf => {
            let reference = rhf(system, jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
            (
                reference.energy,
                rhf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap(),
            )
        }
        Method::Uhf => {
            let reference = uhf(system, jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
            (
                reference.energy,
                uhf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap(),
            )
        }
        Method::Rohf => {
            let result = rohf(system, jk, &RohfSettings::new(TIGHT_SCF)).unwrap();
            let reference = result.with_fock_matrices(system, jk);
            (
                result.energy,
                rohf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap(),
            )
        }
        Method::RohfRestricted => {
            let result = rohf(system, jk, &RohfSettings::new(TIGHT_SCF)).unwrap();
            let reference = result.with_fock_matrices(system, jk);
            (
                result.energy,
                rohf_rccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap(),
            )
        }
    }
}

#[test]
fn test_closed_shells_vs_pyscf() {
    for (name, reference, basis_json) in [("H2O STO-3G", &H2O_STO_3G, STO_3G), ("H2O cc-pVDZ", &H2O_CC_PVDZ, CC_PVDZ)] {
        let (molecule, basis) = reference.system(basis_json);
        reference.check(name, restricted(&molecule, &basis, &Symmetry::detect(&molecule, &basis)));
    }
}

#[test]
fn test_hydroxyl_vs_pyscf() {
    let (molecule, basis) = OH_CC_PVDZ.system(CC_PVDZ_HCNO);
    OH_CC_PVDZ.check("OH", unrestricted(&molecule, &basis, &Symmetry::None));
}

#[test]
fn test_methylene_vs_pyscf() {
    let (molecule, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
    CH2_CC_PVDZ.check("CH2", unrestricted(&molecule, &basis, &Symmetry::None));
}

#[test]
fn test_oxygen_vs_pyscf() {
    // With D∞h, the degenerate π orbitals are other combinations than PySCF's.
    let (molecule, basis) = O2_CC_PVDZ.system(CC_PVDZ_HCNO);
    O2_CC_PVDZ.check("O2", unrestricted(&molecule, &basis, &Symmetry::detect(&molecule, &basis)));
}

#[test]
fn test_restricted_open_shells_vs_pyscf() {
    for (name, reference) in [("OH", &ROHF_OH_CC_PVDZ), ("CH2", &ROHF_CH2_CC_PVDZ)] {
        let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
        reference.check(name, restricted_open(&molecule, &basis, &Symmetry::None));
    }
}

#[test]
fn test_restricted_open_oxygen_vs_pyscf() {
    let (molecule, basis) = ROHF_O2_CC_PVDZ.system(CC_PVDZ_HCNO);
    let symmetry = Symmetry::detect(&molecule, &basis);
    ROHF_O2_CC_PVDZ.check("O2", restricted_open(&molecule, &basis, &symmetry));
}

/// The ROHF energy and the solution of CCSD with restricted amplitudes, both tightly converged.
fn spin_restricted(molecule: &Molecule, basis: &AoBasis, symmetry: &Symmetry) -> (f64, CcsdResult) {
    let (system, mut jk) = setup(molecule, basis, symmetry);
    solve(
        Method::RohfRestricted,
        &system,
        &mut jk,
        |jk| jk.eri().into(),
        &FrozenCore::none(),
    )
}

#[test]
fn test_restricted_amplitudes_vs_projected_pyscf() {
    for (name, reference) in [("OH", &RCCSD_OH), ("CH2", &RCCSD_CH2)] {
        let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
        reference.check(name, spin_restricted(&molecule, &basis, &Symmetry::None));
    }
}

#[test]
fn test_restricted_amplitudes_of_oxygen_vs_projected_pyscf() {
    let (molecule, basis) = RCCSD_O2.system(CC_PVDZ_HCNO);
    RCCSD_O2.check("O2", spin_restricted(&molecule, &basis, &Symmetry::detect(&molecule, &basis)));
}

#[test]
fn test_restricted_amplitudes_without_restriction() {
    // Closed shells: the amplitudes of unrestricted CCSD already fulfil the conditions.
    let (molecule, basis) = H2O_STO_3G.system(STO_3G);
    H2O_STO_3G.check("H2O", spin_restricted(&molecule, &basis, &Symmetry::None));
    // Only open shells: no amplitude is restricted.
    let atoms = [("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 3.0])];
    let (molecule, basis) = system(&atoms, 3, CC_PVDZ_HCNO);
    let (_, computed) = spin_restricted(&molecule, &basis, &Symmetry::None);
    let (_, expected) = restricted_open(&molecule, &basis, &Symmetry::None);
    assert!(expected.correlation_energy < -1e-4);
    assert_approx_eq!(abs => computed.correlation_energy, expected.correlation_energy, 1e-10);
}

#[test]
fn test_restricted_amplitudes_of_distant_molecules() {
    // H2 with an H atom 100 bohr away, which has no correlation energy of its own.
    let atoms = [("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4]), ("H", [0.0, 100.0, 0.0])];
    let (hydrogen, basis) = system(&atoms[..2], 1, CC_PVDZ_HCNO);
    let (_, alone) = restricted(&hydrogen, &basis, &Symmetry::None);
    let (all, basis) = system(&atoms, 2, CC_PVDZ_HCNO);
    let (_, together) = spin_restricted(&all, &basis, &Symmetry::None);
    assert!(alone.correlation_energy < -0.03, "{alone:?}");
    assert_approx_eq!(abs => together.correlation_energy, alone.correlation_energy, 1e-9);
}

#[test]
fn test_frozen_core_vs_pyscf() {
    for (method, canonical, rotated) in [
        (Method::Rhf, &FROZEN_H2O_CANONICAL, &FROZEN_H2O_ROTATED),
        (Method::Uhf, &FROZEN_OH_CANONICAL, &FROZEN_OH_ROTATED),
        (Method::Rohf, &FROZEN_ROHF_OH_CANONICAL, &FROZEN_ROHF_OH_ROTATED),
        (Method::Rohf, &FROZEN_ROHF_CH2_CANONICAL, &FROZEN_ROHF_CH2_ROTATED),
        (Method::RohfRestricted, &FROZEN_RCCSD_OH_CANONICAL, &FROZEN_RCCSD_OH_ROTATED),
        (Method::RohfRestricted, &FROZEN_RCCSD_CH2_CANONICAL, &FROZEN_RCCSD_CH2_ROTATED),
    ] {
        let (molecule, basis) = canonical.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&molecule, &basis, &Symmetry::None);
        for (reference, separation) in [(canonical, CoreSeparation::Canonical), (rotated, CoreSeparation::Rotated)] {
            let core = FrozenCore::new(&system, &CoreSelection::Standard, separation, &MemoryBudget::unlimited()).unwrap();
            let computed = solve(method, &system, &mut jk, |jk| jk.eri().into(), &core);
            reference.check(&format!("{method:?}, {separation:?}, {:?}", reference.atoms[0].0), computed);
        }
    }
}

/// The Hartree–Fock energy and the CCSD solutions for each of the `cores`, all tightly converged,
/// with the integrals `eri` of `jk`.
fn solve_in_blocks<J: JkBuilder>(
    method: Method,
    system: &ScfSystem<'_>,
    jk: &mut J,
    eri: impl for<'a> Fn(&'a J) -> BlockSource<'a>,
    cores: &[FrozenCore],
) -> Vec<(f64, CcsdResult)> {
    let budget = MemoryBudget::unlimited();
    match method {
        Method::Rhf => {
            let reference = rhf(system, jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
            let ccsd = |core| rhf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap();
            cores.iter().map(|core| (reference.energy, ccsd(core))).collect()
        }
        Method::RohfRestricted => {
            let result = rohf(system, jk, &RohfSettings::new(TIGHT_SCF)).unwrap();
            let reference = result.with_fock_matrices(system, jk);
            let ccsd = |core| rohf_rccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap();
            cores.iter().map(|core| (result.energy, ccsd(core))).collect()
        }
        Method::Uhf => {
            let reference = uhf(system, jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
            let ccsd = |core| uhf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap();
            cores.iter().map(|core| (reference.energy, ccsd(core))).collect()
        }
        Method::Rohf => {
            let result = rohf(system, jk, &RohfSettings::new(TIGHT_SCF)).unwrap();
            let reference = result.with_fock_matrices(system, jk);
            let ccsd = |core| rohf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap();
            cores.iter().map(|core| (result.energy, ccsd(core))).collect()
        }
    }
}

/// The Hartree–Fock energy and the CCSD solution with integrals in the symmetry blocks of
/// `symmetry`, for every electron correlated and for the standard core separated in both ways. All
/// are tightly converged.
fn in_blocks(
    method: Method,
    molecule: &Molecule,
    basis: &AoBasis,
    symmetry: &Symmetry,
    n_irreps: usize,
) -> [(f64, CcsdResult); 3] {
    let budget = MemoryBudget::unlimited();
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
    let mut jk = BlockJk::new(EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap());
    assert_eq!(jk.eri().irreps().len(), n_irreps);
    let cores = [
        (CoreSelection::None, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Rotated),
    ]
    .map(|(selection, separation)| FrozenCore::new(&system, &selection, separation, &budget).unwrap());
    let results = solve_in_blocks(method, &system, &mut jk, |jk| jk.eri().into(), &cores);
    results.try_into().expect("one result for each core")
}

/// Compares the energies with `symmetry` and in one block, and the numbers of iterations. Returns
/// those with symmetry.
fn check_blocks(
    name: &str,
    method: Method,
    molecule: &Molecule,
    basis: &AoBasis,
    symmetry: &Symmetry,
    n_irreps: usize,
) -> [(f64, CcsdResult); 3] {
    let blocks = in_blocks(method, molecule, basis, symmetry, n_irreps);
    let one_block = in_blocks(method, molecule, basis, &Symmetry::None, 1);
    for ((_, computed), (_, expected)) in blocks.iter().zip(&one_block) {
        assert_approx_eq!(abs => computed.correlation_energy, expected.correlation_energy, 1e-10, "{name}");
        assert_approx_eq!(abs => computed.t1_diagnostic, expected.t1_diagnostic, 1e-9, "{name}");
        assert_eq!(computed.n_iterations, expected.n_iterations, "{name}");
    }
    blocks
}

/// The only symmetry with which an electron in one of two π orbitals along z converges: a plane
/// that contains the molecule.
fn plane_of_pi_orbital() -> Symmetry {
    Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]))
}

#[test]
fn test_symmetry_blocks_vs_pyscf() {
    let (molecule, basis) = H2O_CC_PVDZ.system(CC_PVDZ);
    let [all, canonical, rotated] =
        check_blocks("H2O", Method::Rhf, &molecule, &basis, &Symmetry::detect(&molecule, &basis), 2);
    H2O_CC_PVDZ.check("H2O", all);
    FROZEN_H2O_CANONICAL.check("H2O, canonical core", canonical);
    FROZEN_H2O_ROTATED.check("H2O, rotated core", rotated);
    for (name, reference, n_irreps) in [("N2", &N2_CC_PVDZ, 8), ("CO", &CO_CC_PVDZ, 4)] {
        let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
        let [all, ..] = check_blocks(
            name,
            Method::Rhf,
            &molecule,
            &basis,
            &Symmetry::detect(&molecule, &basis),
            n_irreps,
        );
        reference.check(name, all);
    }
}

#[test]
fn test_symmetry_blocks_of_tilted_molecules() {
    // A rotation, whose rows are orthonormal, so no axis or plane is along x, y or z.
    let rows = [[2.0, -1.0, 2.0], [2.0, 2.0, -1.0], [-1.0, 2.0, 2.0]].map(|row| row.map(|x: f64| x / 3.0));
    for (name, reference, n_irreps) in [("H2O", &H2O_CC_PVDZ, 2), ("N2", &N2_CC_PVDZ, 8), ("CO", &CO_CC_PVDZ, 4)] {
        let tilted = reference.atoms.iter().map(|&(symbol, r)| {
            let rotated = rows.map(|row| 0.4 + row.iter().zip(r).map(|(x, y)| x * y).sum::<f64>());
            (symbol, rotated)
        });
        let (molecule, basis) = system(&tilted.collect::<Vec<_>>(), 1, CC_PVDZ_HCNO);
        let symmetry = Symmetry::detect(&molecule, &basis);
        reference.check(name, in_blocks(Method::Rhf, &molecule, &basis, &symmetry, n_irreps)[0]);
    }
}

#[test]
fn test_orbitals_with_angular_momentum() {
    // Off the origin and along (1, 2, 2), with the distances of the references.
    let tilted = |[a, b]: [&'static str; 2], distance: f64| {
        let end = [1.0, 2.0, 2.0].map(|x| x * distance / 3.0);
        [(a, [0.4, -0.7, 0.2]), (b, [0.4 + end[0], end[1] - 0.7, 0.2 + end[2]])]
    };
    let distance = |reference: &CcsdReference| {
        let [(_, a), (_, b)] = reference.atoms else {
            panic!("two atoms")
        };
        a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt()
    };
    let budget = MemoryBudget::unlimited();
    for (name, elements, reference, kind) in [
        ("N2", ["N", "N"], &N2_CC_PVDZ, ShellKind::Spherical),
        ("N2, Cartesian", ["N", "N"], &N2_CC_PVDZ, ShellKind::Cartesian),
        ("CO", ["C", "O"], &CO_CC_PVDZ, ShellKind::Spherical),
    ] {
        let molecule = molecule(&tilted(elements, distance(reference)), 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
        let symmetry = Symmetry::detect(&molecule, &basis);
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let mut axial = BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap());
        assert!(!axial.eri().has_real_functions(), "{name}");
        // From the same orbitals, so that only the integrals differ.
        let solution = rhf(&system, &mut axial, &ScfSettings::new(TIGHT_SCF)).unwrap();
        let plain = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        // The energies with fitted integrals don't depend on the symmetry either.
        let auxiliary = BasisSet::from_bse_json(CC_PVDZ_HCNO).unwrap().autoaux();
        let auxiliary = auxiliary.ao_basis(&molecule).unwrap();
        let plain_factors = EriFactors::density_fitting(&basis, &auxiliary, &budget).unwrap();
        let auxiliary = SymmetryAdaptedBasis::new(&symmetry, &auxiliary);
        let factors = EriFactorBlocks::density_fitting_axial(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
        assert!(!factors.has_real_functions(), "{name}");
        for separation in [CoreSeparation::Canonical, CoreSeparation::Rotated] {
            for selection in [CoreSelection::None, CoreSelection::Standard] {
                let core = FrozenCore::new(&system, &selection, separation, &budget).unwrap();
                let solve =
                    |eri: BlockSource<'_>| rhf_ccsd(&solution, &core, eri, &TIGHT, &budget, &Threads::serial()).unwrap();
                let case = format!("{name}, {selection:?}, {separation:?}");
                let [computed, _] = [
                    (axial.eri().into(), (&plain).into(), "exact"),
                    ((&factors).into(), (&plain_factors).into(), "fitted"),
                ]
                .map(|(axial, plain, form)| {
                    let (computed, expected) = (solve(axial), solve(plain));
                    let case = format!("{case}, {form}");
                    assert_approx_eq!(abs => computed.correlation_energy, expected.correlation_energy, 1e-11, "{case}");
                    assert_approx_eq!(abs => computed.t1_diagnostic, expected.t1_diagnostic, 1e-11, "{case}");
                    assert_eq!(computed.n_iterations, expected.n_iterations, "{case}");
                    computed
                });
                if selection == CoreSelection::None && kind == ShellKind::Spherical {
                    reference.check(&case, (solution.energy, computed));
                }
            }
        }
    }
}

#[test]
fn test_open_shell_orbitals_with_angular_momentum() {
    // Along (1, 2, 2) and off the origin, with the distance of the references.
    let atoms = [
        ("O", [0.4, -0.7, 0.2]),
        ("O", [0.4 + 2.282 / 3.0, 4.564 / 3.0 - 0.7, 0.2 + 4.564 / 3.0]),
    ];
    let (molecule, basis) = system(&atoms, 3, CC_PVDZ_HCNO);
    let symmetry = Symmetry::detect(&molecule, &basis);
    let budget = MemoryBudget::unlimited();
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let mut axial = BlockJk::new(EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap());
    let auxiliary = BasisSet::from_bse_json(CC_PVDZ_HCNO).unwrap().autoaux();
    let auxiliary = auxiliary.ao_basis(&molecule).unwrap();
    let auxiliary = SymmetryAdaptedBasis::new(&symmetry, &auxiliary);
    // The energies with fitted integrals don't depend on the symmetry either.
    let real = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
    let real_factors = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
    let axial_factors = EriFactorBlocks::density_fitting_axial(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
    let cores = [
        (CoreSelection::None, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Canonical),
        (CoreSelection::Standard, CoreSeparation::Rotated),
    ]
    .map(|(selection, separation)| FrozenCore::new(&system, &selection, separation, &budget).unwrap());
    // From the same orbitals, so that only the integrals differ.
    let unrestricted = uhf(&system, &mut axial, &UhfSettings::new(TIGHT_SCF)).unwrap();
    let restricted = rohf(&system, &mut axial, &RohfSettings::new(TIGHT_SCF)).unwrap();
    let restricted = restricted.with_fock_matrices(&system, &mut axial);
    let forms: [(&str, BlockSource<'_>, BlockSource<'_>); 2] = [
        ("exact", axial.eri().into(), (&real).into()),
        ("fitted", (&axial_factors).into(), (&real_factors).into()),
    ];
    for (method, reference, energy) in [
        (Method::Uhf, &O2_CC_PVDZ, unrestricted.energy),
        (Method::Rohf, &ROHF_O2_CC_PVDZ, restricted.result.energy),
        (Method::RohfRestricted, &RCCSD_O2, restricted.result.energy),
    ] {
        for (number, core) in cores.iter().enumerate() {
            for (form, axial, real) in forms {
                let [computed, expected] = [axial, real].map(|eri| match method {
                    Method::Uhf => uhf_ccsd(&unrestricted, core, eri, &TIGHT, &budget, &Threads::serial()).unwrap(),
                    Method::Rohf => rohf_ccsd(&restricted, core, eri, &TIGHT, &budget, &Threads::serial()).unwrap(),
                    _ => rohf_rccsd(&restricted, core, eri, &TIGHT, &budget, &Threads::serial()).unwrap(),
                });
                let case = format!("{method:?}, {form}, core {number}");
                assert_approx_eq!(abs => computed.correlation_energy, expected.correlation_energy, 1e-11, "{case}");
                assert_approx_eq!(abs => computed.t1_diagnostic, expected.t1_diagnostic, 1e-11, "{case}");
                assert_eq!(computed.n_iterations, expected.n_iterations, "{case}");
                if (number, form) == (0, "exact") {
                    reference.check(&case, (energy, computed));
                }
            }
        }
    }
}

#[test]
fn test_symmetry_blocks_of_a_weak_complex() {
    // Both molecules lie in a plane, and no 1s orbital is a core.
    let atoms = [("He", [3.0, 0.0, 5.0]), ("H", [0.0, 0.0, 0.7]), ("H", [0.0, 0.0, -0.7])];
    let (molecule, basis) = system(&atoms, 1, CC_PVDZ_H_HE);
    let symmetry = Symmetry::detect(&molecule, &basis);
    check_blocks("He–H2", Method::Rhf, &molecule, &basis, &symmetry, 2);
    let atoms = atoms.map(|(symbol, r)| (if symbol == "He" { "H" } else { symbol }, r));
    let (molecule, basis) = system(&atoms, 2, CC_PVDZ_H_HE);
    let symmetry = Symmetry::detect(&molecule, &basis);
    for method in [Method::Uhf, Method::Rohf, Method::RohfRestricted] {
        check_blocks(&format!("H–H2, {method:?}"), method, &molecule, &basis, &symmetry, 2);
    }
}

#[test]
fn test_symmetry_blocks_over_spin_orbitals_vs_pyscf() {
    for (method, references, frozen) in [
        (
            Method::Uhf,
            [&OH_CC_PVDZ, &CH2_CC_PVDZ, &O2_CC_PVDZ],
            [Some([&FROZEN_OH_CANONICAL, &FROZEN_OH_ROTATED]), None],
        ),
        (
            Method::Rohf,
            [&ROHF_OH_CC_PVDZ, &ROHF_CH2_CC_PVDZ, &ROHF_O2_CC_PVDZ],
            [
                Some([&FROZEN_ROHF_OH_CANONICAL, &FROZEN_ROHF_OH_ROTATED]),
                Some([&FROZEN_ROHF_CH2_CANONICAL, &FROZEN_ROHF_CH2_ROTATED]),
            ],
        ),
    ] {
        let [oh, ch2, o2] = references;
        for (name, reference, frozen, n_irreps) in
            [("OH", oh, frozen[0], 2), ("CH2", ch2, frozen[1], 2), ("O2", o2, None, 8)]
        {
            let name = format!("{name}, {method:?}");
            let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
            let symmetry = if oh.atoms == reference.atoms {
                plane_of_pi_orbital()
            } else {
                Symmetry::detect(&molecule, &basis)
            };
            let [all, canonical, rotated] = check_blocks(&name, method, &molecule, &basis, &symmetry, n_irreps);
            reference.check(&name, all);
            if let Some(references) = frozen {
                references[0].check(&format!("{name}, canonical core"), canonical);
                references[1].check(&format!("{name}, rotated core"), rotated);
            }
        }
    }
}

#[test]
fn test_symmetry_blocks_of_restricted_amplitudes_vs_projected_pyscf() {
    let method = Method::RohfRestricted;
    let (molecule, basis) = RCCSD_OH.system(CC_PVDZ_HCNO);
    let [all, canonical, rotated] = check_blocks("OH", method, &molecule, &basis, &plane_of_pi_orbital(), 2);
    RCCSD_OH.check("OH", all);
    FROZEN_RCCSD_OH_CANONICAL.check("OH, canonical core", canonical);
    FROZEN_RCCSD_OH_ROTATED.check("OH, rotated core", rotated);
    let (molecule, basis) = RCCSD_CH2.system(CC_PVDZ_HCNO);
    let symmetry = Symmetry::detect(&molecule, &basis);
    let [all, canonical, rotated] = check_blocks("CH2", method, &molecule, &basis, &symmetry, 2);
    RCCSD_CH2.check("CH2", all);
    FROZEN_RCCSD_CH2_CANONICAL.check("CH2, canonical core", canonical);
    FROZEN_RCCSD_CH2_ROTATED.check("CH2, rotated core", rotated);
    // Both π* orbitals are open, so the symmetry is that of the whole molecule.
    let (molecule, basis) = RCCSD_O2.system(CC_PVDZ_HCNO);
    let symmetry = Symmetry::detect(&molecule, &basis);
    RCCSD_O2.check("O2", check_blocks("O2", method, &molecule, &basis, &symmetry, 8)[0]);
}

#[test]
fn test_everything_frozen() {
    let (helium, basis) = system(&[("He", [0.0; 3])], 1, CC_PVDZ_H_HE);
    let (system, mut jk) = setup(&helium, &basis, &Symmetry::None);
    let one = CoreSelection::PerElement([(helium.atoms()[0].element, 1)].into());
    let core = FrozenCore::new(&system, &one, CoreSeparation::Canonical, &MemoryBudget::unlimited()).unwrap();
    for method in [Method::Rhf, Method::Uhf, Method::Rohf] {
        let (_, ccsd) = solve(method, &system, &mut jk, |jk| jk.eri().into(), &core);
        assert_eq!((ccsd.correlation_energy, ccsd.t1_diagnostic), (0.0, 0.0), "{method:?}");
    }
}

#[test]
fn test_unfitting_core_is_an_error() {
    // Five orbitals fill the shells 1s, 2s and 2p, but only three have an electron of spin down.
    let (oxygen, basis) = system(&[("O", [0.0; 3])], 3, CC_PVDZ);
    let (system, mut jk) = setup(&oxygen, &basis, &Symmetry::None);
    let all = CoreSelection::PerElement([(oxygen.atoms()[0].element, 5)].into());
    let core = FrozenCore::new(&system, &all, CoreSeparation::Canonical, &MemoryBudget::unlimited()).unwrap();
    let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
    let error = uhf_ccsd(
        &reference,
        &core,
        jk.eri(),
        &TIGHT,
        &MemoryBudget::unlimited(),
        &Threads::serial(),
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            CcsdError::FrozenCore(FrozenCoreError::TooFewOccupied { frozen: 5, occupied: 3 })
        ),
        "{error:?}"
    );
}

#[test]
fn test_density_fitting_vs_pyscf() {
    for (method, reference) in [
        (Method::Rhf, &H2O_FITTED),
        (Method::Uhf, &OH_FITTED),
        (Method::Rohf, &ROHF_OH_FITTED),
    ] {
        let (molecule, basis) = reference.system(CC_PVDZ);
        let (system, _) = setup(&molecule, &basis, &Symmetry::None);
        let auxiliary = ao_basis(&molecule, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        let factors = EriFactors::density_fitting(&basis, &auxiliary, &MemoryBudget::unlimited()).unwrap();
        let mut jk = FactorizedJk::new(factors);
        let computed = solve(method, &system, &mut jk, |jk| jk.factors().into(), &FrozenCore::none());
        reference.check(&format!("{method:?}"), computed);
    }
}

#[test]
fn test_cholesky_converges_to_exact_integrals() {
    for (method, reference) in [(Method::Rhf, &H2O_CC_PVDZ), (Method::Rohf, &ROHF_OH_CC_PVDZ)] {
        let (molecule, basis) = reference.system(CC_PVDZ);
        let (system, _) = setup(&molecule, &basis, &Symmetry::None);
        for threshold in [1e-4, 1e-6, 1e-8] {
            let mut jk = FactorizedJk::new(EriFactors::cholesky(&basis, threshold, &MemoryBudget::unlimited()).unwrap());
            let (_, ccsd) = solve(method, &system, &mut jk, |jk| jk.factors().into(), &FrozenCore::none());
            assert_approx_eq!(abs => ccsd.correlation_energy, reference.correlation, threshold, "{method:?}, {threshold:e}");
        }
    }
}

/// The Hartree–Fock energy and the CCSD solution with the vectors `factors` in symmetry blocks in
/// both.
fn with_vectors_in_blocks(method: Method, molecule: &Molecule, factors: EriFactorBlocks<'_>) -> (f64, CcsdResult) {
    let adapted = factors.adapted_basis();
    let system = ScfSystem::new(
        molecule,
        adapted.basis(),
        &CorePotentials::default(),
        adapted.symmetry(),
        1e-8,
    )
    .unwrap();
    let mut jk = FactorizedBlockJk::new(factors);
    solve_in_blocks(method, &system, &mut jk, |jk| jk.factors().into(), &[FrozenCore::none()])[0]
}

#[test]
fn test_fitted_vectors_in_blocks() {
    let budget = MemoryBudget::unlimited();
    let fitted = |method, molecule: &Molecule, basis: &AoBasis, auxiliary: &AoBasis, symmetry: &Symmetry| {
        let [adapted, auxiliary] = [basis, auxiliary].map(|basis| SymmetryAdaptedBasis::new(symmetry, basis));
        let factors = EriFactorBlocks::density_fitting(&adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
        with_vectors_in_blocks(method, molecule, factors)
    };
    let (water, basis) = H2O_FITTED.system(CC_PVDZ);
    let jkfit = ao_basis(&water, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
    for symmetry in [Symmetry::detect(&water, &basis), Symmetry::None] {
        H2O_FITTED.check(
            &format!("{symmetry:?}"),
            fitted(Method::Rhf, &water, &basis, &jkfit, &symmetry),
        );
    }
    for (method, reference) in [(Method::Uhf, &OH_FITTED), (Method::Rohf, &ROHF_OH_FITTED)] {
        let (hydroxyl, basis) = reference.system(CC_PVDZ);
        let jkfit = ao_basis(&hydroxyl, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        let computed = fitted(method, &hydroxyl, &basis, &jkfit, &plane_of_pi_orbital());
        reference.check(&format!("{method:?}"), computed);
    }

    // The symmetry doesn't change the fitted integrals, so neither the energies.
    for (name, method, atoms, multiplicity, basis_json) in [
        (
            "N2",
            Method::Rhf,
            [("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])].as_slice(),
            1,
            CC_PVDZ_HCNO,
        ),
        (
            "He-H2",
            Method::Rhf,
            &[("He", [3.0, 0.0, 5.0]), ("H", [0.0, 0.0, 0.7]), ("H", [0.0, 0.0, -0.7])],
            1,
            CC_PVDZ_H_HE,
        ),
        ("CH2", Method::RohfRestricted, RCCSD_CH2.atoms, 3, CC_PVDZ_HCNO),
        ("CH2", Method::Uhf, RCCSD_CH2.atoms, 3, CC_PVDZ_HCNO),
        ("CH2", Method::Rohf, RCCSD_CH2.atoms, 3, CC_PVDZ_HCNO),
    ] {
        let (molecule, basis) = system(atoms, multiplicity, basis_json);
        let auxiliary = BasisSet::from_bse_json(basis_json)
            .unwrap()
            .autoaux()
            .ao_basis(&molecule)
            .unwrap();
        let [blocks, one_block] = [Symmetry::detect(&molecule, &basis), Symmetry::None]
            .map(|symmetry| fitted(method, &molecule, &basis, &auxiliary, &symmetry));
        assert_approx_eq!(abs => blocks.0, one_block.0, 1e-10, "{name}");
        assert_approx_eq!(abs => blocks.1.correlation_energy, one_block.1.correlation_energy, 1e-10, "{name}");
        assert_eq!(blocks.1.n_iterations, one_block.1.n_iterations, "{name}");
    }
}

#[test]
fn test_cholesky_vectors_in_blocks_converge_to_exact_integrals() {
    for (method, reference) in [
        (Method::Rhf, &H2O_CC_PVDZ),
        (Method::Rhf, &N2_CC_PVDZ),
        (Method::RohfRestricted, &RCCSD_CH2),
        (Method::Uhf, &CH2_CC_PVDZ),
        (Method::Rohf, &ROHF_CH2_CC_PVDZ),
        (Method::Uhf, &O2_CC_PVDZ),
        (Method::RohfRestricted, &RCCSD_O2),
    ] {
        let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
        for symmetry in [Symmetry::detect(&molecule, &basis), Symmetry::None] {
            let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
            for threshold in [1e-4, 1e-6, 1e-8] {
                // The errors of the energies are close to the threshold, but not bounded by it. For
                // N2 those over functions with a definite angular momentum are slightly larger.
                let kinds = [EriFactorBlocks::cholesky, EriFactorBlocks::cholesky_axial];
                for (compute, factor) in kinds.into_iter().zip([1.0, 2.0]) {
                    let factors = compute(&adapted, threshold, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
                    let real = factors.has_real_functions();
                    let (_, ccsd) = with_vectors_in_blocks(method, &molecule, factors);
                    let case = format!("{method:?}, {threshold:e}, {symmetry:?}, real functions: {real}");
                    assert_approx_eq!(abs => ccsd.correlation_energy, reference.correlation, factor * threshold, "{case}");
                }
            }
        }
    }
}

#[test]
fn test_restricted_open_closed_shell_is_restricted() {
    let (water, basis) = H2O_CC_PVDZ.system(CC_PVDZ);
    H2O_CC_PVDZ.check("H2O", restricted_open(&water, &basis, &Symmetry::detect(&water, &basis)));
}

#[test]
fn test_two_electrons_vs_full_configuration_interaction() {
    let (hydrogen, basis) = H2_CC_PVDZ.system(CC_PVDZ);
    let symmetry = Symmetry::detect(&hydrogen, &basis);
    H2_CC_PVDZ.check("H2, RHF", restricted(&hydrogen, &basis, &symmetry));
    H2_CC_PVDZ.check("H2, UHF", unrestricted(&hydrogen, &basis, &symmetry));
}

#[test]
fn test_unrestricted_closed_shell_is_restricted() {
    let (water, basis) = H2O_CC_PVDZ.system(CC_PVDZ);
    let symmetry = Symmetry::detect(&water, &basis);
    let (_, expected) = restricted(&water, &basis, &symmetry);
    let (_, ccsd) = unrestricted(&water, &basis, &symmetry);
    assert_approx_eq!(abs => ccsd.correlation_energy, expected.correlation_energy, 1e-10);
    assert_approx_eq!(abs => ccsd.t1_diagnostic, expected.t1_diagnostic, 1e-10);
}

#[test]
fn test_distant_atoms_are_independent() {
    let (atom, atom_basis) = system(&[("He", [0.0; 3])], 1, CC_PVDZ_H_HE);
    let (_, one) = restricted(&atom, &atom_basis, &Symmetry::None);
    let (pair, pair_basis) = system(&[("He", [0.0; 3]), ("He", [0.0, 0.0, 100.0])], 1, CC_PVDZ_H_HE);
    // With symmetry the orbitals extend over both atoms.
    let (_, two) = restricted(&pair, &pair_basis, &Symmetry::detect(&pair, &pair_basis));
    assert!(one.correlation_energy < -0.03, "{one:?}");
    assert_approx_eq!(abs => two.correlation_energy, 2.0 * one.correlation_energy, 1e-10);
}

#[test]
fn test_one_electron_has_no_correlation() {
    let (hydrogen, basis) = system(&[("H", [0.0; 3])], 2, CC_PVDZ);
    let (_, ccsd) = unrestricted(&hydrogen, &basis, &Symmetry::None);
    assert_approx_eq!(abs => ccsd.correlation_energy, 0.0, 1e-14);
    let (_, ccsd) = restricted_open(&hydrogen, &basis, &Symmetry::None);
    assert_approx_eq!(abs => ccsd.correlation_energy, 0.0, 1e-14);
}

#[test]
fn test_no_empty_orbitals() {
    // He with a single function, whose orbital is occupied.
    let shell = Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![0.8], vec![1.0]).unwrap();
    let basis = AoBasis::new(vec![shell]);
    let helium = molecule(&[("He", [0.0; 3])], 0, 1);
    assert_eq!(restricted(&helium, &basis, &Symmetry::None).1.correlation_energy, 0.0);
    assert_eq!(unrestricted(&helium, &basis, &Symmetry::None).1.correlation_energy, 0.0);
}

#[test]
fn test_extrapolation_needs_fewer_iterations() {
    let (water, basis) = H2O_CC_PVDZ.system(CC_PVDZ);
    let (system, mut jk) = setup(&water, &basis, &Symmetry::detect(&water, &basis));
    let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
    let settings = CcsdSettings::new(CcsdConvergence {
        amplitudes: 1e-7,
        energy: 1e-9,
        max_iterations: 100,
    });
    let [plain, single, short, default] = [0, 1, 3, settings.diis_history].map(|diis_history| {
        let settings = CcsdSettings {
            diis_history,
            ..settings
        };
        let ccsd = rhf_ccsd(
            &reference,
            &FrozenCore::none(),
            jk.eri(),
            &settings,
            &MemoryBudget::unlimited(),
            &Threads::serial(),
        )
        .unwrap();
        // The solution is the same, to the precision of these thresholds.
        assert_approx_eq!(abs => ccsd.correlation_energy, H2O_CC_PVDZ.correlation, 1e-8, "history {diis_history}");
        ccsd.n_iterations
    });
    assert_eq!(plain, single);
    assert!(default <= short && short < plain, "{default}, {short}, {plain} iterations");
}

#[test]
fn test_history_is_reserved_from_the_budget() {
    let (water, basis) = H2O_STO_3G.system(STO_3G);
    let (system, mut jk) = setup(&water, &basis, &Symmetry::None);
    let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
    let run = |diis_history, limit| {
        let settings = CcsdSettings {
            convergence: CcsdConvergence {
                max_iterations: 200,
                ..TIGHT.convergence
            },
            diis_history,
        };
        let budget = MemoryBudget::new(limit);
        let result = rhf_ccsd(
            &reference,
            &FrozenCore::none(),
            jk.eri(),
            &settings,
            &budget,
            &Threads::serial(),
        );
        assert_eq!(budget.used(), 0);
        result
    };
    let enough_without = (1..100).map(|k| 1_000 * k).find(|&limit| run(0, limit).is_ok()).unwrap();
    let error = run(8, enough_without).unwrap_err();
    assert!(
        matches!(error, CcsdError::Memory(MemoryError::ExceedsBudget { .. })),
        "{error:?}"
    );
    // Two sets of 10 singles and 100 doubles for each of the 8 iterations.
    let history = 8 * 2 * 8 * 110;
    run(8, enough_without + history).unwrap();
}

#[test]
fn test_not_converged() {
    let (water, basis) = H2O_STO_3G.system(STO_3G);
    let (system, mut jk) = setup(&water, &basis, &Symmetry::None);
    let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
    let budget = MemoryBudget::unlimited();
    let run = |convergence| {
        let settings = CcsdSettings { convergence, ..TIGHT };
        rhf_ccsd(
            &reference,
            &FrozenCore::none(),
            jk.eri(),
            &settings,
            &budget,
            &Threads::serial(),
        )
    };
    let after = |max_iterations| {
        let convergence = CcsdConvergence {
            max_iterations,
            ..TIGHT.convergence
        };
        match run(convergence).unwrap_err() {
            CcsdError::NotConverged {
                iterations,
                energy_change,
                amplitude_change,
            } => (iterations, energy_change, amplitude_change),
            error => panic!("{error:?}"),
        }
    };
    assert_eq!(after(0), (0, f64::INFINITY, f64::INFINITY));
    let (iterations, energy_change, amplitude_change) = after(3);
    assert_eq!(iterations, 3);

    // Each threshold alone prevents convergence.
    let loose = CcsdConvergence {
        energy: 2.0 * energy_change,
        amplitudes: 2.0 * amplitude_change,
        max_iterations: 3,
    };
    assert_eq!(run(loose).unwrap().n_iterations, 3);
    for convergence in [
        CcsdConvergence {
            energy: 0.5 * energy_change,
            ..loose
        },
        CcsdConvergence {
            amplitudes: 0.5 * amplitude_change,
            ..loose
        },
    ] {
        let error = run(convergence).unwrap_err();
        assert!(matches!(error, CcsdError::NotConverged { iterations: 3, .. }), "{error:?}");
    }
}

#[test]
fn test_memory_budget() {
    let (water, basis) = H2O_STO_3G.system(STO_3G);
    let (system, mut jk) = setup(&water, &basis, &Symmetry::None);
    let restricted = rhf(&system, &mut jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
    let unrestricted = uhf(&system, &mut jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
    // Met by the first iteration.
    let settings = CcsdSettings::new(CcsdConvergence {
        amplitudes: 1.0,
        energy: 1.0,
        max_iterations: 1,
    });
    // The memory runs out in the integrals, in the amplitudes, in the intermediate quantities and
    // in copies for matrix products.
    let run = |limit| {
        let budget = MemoryBudget::new(limit);
        let results = [
            rhf_ccsd(
                &restricted,
                &FrozenCore::none(),
                jk.eri(),
                &settings,
                &budget,
                &Threads::serial(),
            ),
            uhf_ccsd(
                &unrestricted,
                &FrozenCore::none(),
                jk.eri(),
                &settings,
                &budget,
                &Threads::serial(),
            ),
        ];
        assert_eq!(budget.used(), 0, "{limit} bytes");
        results.map(|result| match result {
            Ok(_) => true,
            Err(CcsdError::Memory(MemoryError::ExceedsBudget { .. })) => false,
            Err(error) => panic!("{limit} bytes: {error:?}"),
        })
    };
    let is_enough: Vec<[bool; 2]> = (0..100).map(|k| run(1_000 * k)).collect();
    assert_eq!(is_enough[0], [false; 2]);
    assert_eq!(is_enough[99], [true; 2]);
    // The closed shell has fewer blocks.
    let first_enough = [0, 1].map(|k| is_enough.iter().position(|enough| enough[k]).unwrap());
    assert!(first_enough[0] < first_enough[1], "{first_enough:?} kB");
    assert!(is_enough.is_sorted(), "more memory must not fail");
}

/// The correction (T) from the solution of `system`, both tightly converged, with the integrals
/// `eri` of `jk`. Also checks that the solution of the CCSD equations is that of `rhf_ccsd`.
fn triples<J: JkBuilder>(
    system: &ScfSystem<'_>,
    jk: &mut J,
    eri: impl for<'a> Fn(&'a J) -> BlockSource<'a>,
    core: &FrozenCore,
) -> f64 {
    let budget = MemoryBudget::unlimited();
    let reference = rhf(system, jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
    let result = rhf_ccsd_t(
        &reference,
        core,
        eri(jk),
        &TIGHT,
        &budget,
        &Threads::serial(),
        &Threads::serial(),
    )
    .unwrap();
    assert_eq!(
        result.ccsd,
        rhf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()).unwrap()
    );
    assert_eq!(
        result.correlation_energy(),
        result.ccsd.correlation_energy + result.triples_energy
    );
    result.triples_energy
}

#[test]
fn test_triples_vs_pyscf() {
    for (name, reference, basis_json, expected) in [
        ("H2O STO-3G", &H2O_STO_3G, STO_3G, H2O_STO_3G_TRIPLES),
        ("H2O cc-pVDZ", &H2O_CC_PVDZ, CC_PVDZ, H2O_CC_PVDZ_TRIPLES),
    ] {
        let (molecule, basis) = reference.system(basis_json);
        let (system, mut jk) = setup(&molecule, &basis, &Symmetry::None);
        let computed = triples(&system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none());
        assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{name}");
    }
}

#[test]
fn test_triples_with_frozen_core_vs_pyscf() {
    let (molecule, basis) = FROZEN_H2O_CANONICAL.system(CC_PVDZ);
    let (system, mut jk) = setup(&molecule, &basis, &Symmetry::None);
    for (separation, expected) in [
        (CoreSeparation::Canonical, FROZEN_H2O_CANONICAL_TRIPLES),
        (CoreSeparation::Rotated, FROZEN_H2O_ROTATED_TRIPLES),
    ] {
        let core = FrozenCore::new(&system, &CoreSelection::Standard, separation, &MemoryBudget::unlimited()).unwrap();
        let computed = triples(&system, &mut jk, |jk| jk.eri().into(), &core);
        assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{separation:?}");
    }
}

#[test]
fn test_triples_with_fitted_integrals_vs_pyscf() {
    let (molecule, basis) = H2O_FITTED.system(CC_PVDZ);
    let (system, _) = setup(&molecule, &basis, &Symmetry::None);
    let auxiliary = ao_basis(&molecule, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
    let factors = EriFactors::density_fitting(&basis, &auxiliary, &MemoryBudget::unlimited()).unwrap();
    let mut jk = FactorizedJk::new(factors);
    let computed = triples(&system, &mut jk, |jk| jk.factors().into(), &FrozenCore::none());
    assert_approx_eq!(abs => computed, H2O_FITTED_TRIPLES, PYSCF_TOLERANCE);
}

#[test]
fn test_triples_in_symmetry_blocks_vs_pyscf() {
    let budget = MemoryBudget::unlimited();
    for (name, reference, expected) in [
        ("H2O", &H2O_CC_PVDZ, H2O_CC_PVDZ_TRIPLES),
        ("N2", &N2_CC_PVDZ, N2_CC_PVDZ_TRIPLES),
        ("CO", &CO_CC_PVDZ, CO_CC_PVDZ_TRIPLES),
    ] {
        let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
        let symmetry = Symmetry::detect(&molecule, &basis);
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        // Those over functions with a definite angular momentum are real for a molecule that is not
        // linear.
        for (form, eri) in [
            (
                "real",
                EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap(),
            ),
            (
                "axial",
                EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap(),
            ),
        ] {
            let mut jk = BlockJk::new(eri);
            let computed = triples(&system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none());
            assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{name}, {form}");
        }
    }
}

#[test]
fn test_triples_of_two_electrons_vanish() {
    let (hydrogen, basis) = H2_CC_PVDZ.system(CC_PVDZ);
    let (system, mut jk) = setup(&hydrogen, &basis, &Symmetry::None);
    let core = FrozenCore::none();
    assert_eq!(triples(&system, &mut jk, |jk| jk.eri().into(), &core), 0.0);
    // Neither do two distant atoms have any, although together they have four electrons.
    let atoms = [("He", [0.0; 3]), ("He", [0.0, 0.0, 100.0])];
    let (helium, basis) = self::system(&atoms, 1, CC_PVDZ_H_HE);
    let (system, mut jk) = setup(&helium, &basis, &Symmetry::None);
    let computed = triples(&system, &mut jk, |jk| jk.eri().into(), &core);
    assert!(computed.abs() < 1e-12, "{computed}");
}

#[test]
fn test_triples_without_electrons_or_empty_orbitals() {
    let budget = MemoryBudget::unlimited();
    let (helium, basis) = system(&[("He", [0.0; 3])], 1, CC_PVDZ_H_HE);
    let (system, mut jk) = setup(&helium, &basis, &Symmetry::None);
    let one = CoreSelection::PerElement([(helium.atoms()[0].element, 1)].into());
    let core = FrozenCore::new(&system, &one, CoreSeparation::Canonical, &budget).unwrap();
    assert_eq!(triples(&system, &mut jk, |jk| jk.eri().into(), &core), 0.0);

    // Two atoms with one function each, so both orbitals are occupied.
    let shell = |z| Shell::new([0.0, 0.0, z], 0, ShellKind::Spherical, vec![0.8], vec![1.0]).unwrap();
    let basis = AoBasis::new(vec![shell(0.0), shell(5.0)]);
    let helium = molecule(&[("He", [0.0; 3]), ("He", [0.0, 0.0, 5.0])], 0, 1);
    let (system, mut jk) = setup(&helium, &basis, &Symmetry::None);
    assert_eq!(triples(&system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none()), 0.0);
}

/// The smallest memory limit in bytes for which `fits` returns `true`, to 1 %.
fn smallest_limit(fits: impl Fn(usize) -> bool) -> usize {
    let (mut too_small, mut enough) = (0, 100_000_000);
    assert!(fits(enough));
    while enough - too_small > enough / 100 {
        let limit = (too_small + enough) / 2;
        if fits(limit) { enough = limit } else { too_small = limit }
    }
    enough
}

/// Also with more threads than the memory is enough for.
#[test]
fn test_triples_fit_in_the_memory_of_ccsd() {
    let (water, basis) = H2O_CC_PVDZ.system(CC_PVDZ);
    let (system, mut jk) = setup(&water, &basis, &Symmetry::None);
    let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
    let core = FrozenCore::none();
    let fits = |limit| {
        rhf_ccsd(
            &reference,
            &core,
            jk.eri(),
            &TIGHT,
            &MemoryBudget::new(limit),
            &Threads::serial(),
        )
        .is_ok()
    };
    let budget = MemoryBudget::new(smallest_limit(fits));
    let many = Threads::new(NonZeroUsize::new(64).unwrap()).unwrap();
    let result = rhf_ccsd_t(&reference, &core, jk.eri(), &TIGHT, &budget, &many, &many).unwrap();
    assert_approx_eq!(abs => result.triples_energy, H2O_CC_PVDZ_TRIPLES, PYSCF_TOLERANCE);
    assert_eq!(budget.used(), 0);
}

/// The correction (T) from the open-shell solution of `system`, both tightly converged, with the
/// integrals `eri` of `jk`. Also checks that the solution of the CCSD equations is that without the
/// correction.
fn open_shell_triples<J: JkBuilder>(
    method: Method,
    system: &ScfSystem<'_>,
    jk: &mut J,
    eri: impl for<'a> Fn(&'a J) -> BlockSource<'a>,
    core: &FrozenCore,
) -> f64 {
    let budget = MemoryBudget::unlimited();
    let (result, ccsd) = if let Method::Uhf = method {
        let reference = uhf(system, jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
        (
            uhf_ccsd_t(
                &reference,
                core,
                eri(jk),
                &TIGHT,
                &budget,
                &Threads::serial(),
                &Threads::serial(),
            ),
            uhf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()),
        )
    } else {
        let result = rohf(system, jk, &RohfSettings::new(TIGHT_SCF)).unwrap();
        let reference = result.with_fock_matrices(system, jk);
        match method {
            Method::Rohf => (
                rohf_ccsd_t(
                    &reference,
                    core,
                    eri(jk),
                    &TIGHT,
                    &budget,
                    &Threads::serial(),
                    &Threads::serial(),
                ),
                rohf_ccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()),
            ),
            Method::RohfRestricted => (
                rohf_rccsd_t(
                    &reference,
                    core,
                    eri(jk),
                    &TIGHT,
                    &budget,
                    &Threads::serial(),
                    &Threads::serial(),
                ),
                rohf_rccsd(&reference, core, eri(jk), &TIGHT, &budget, &Threads::serial()),
            ),
            Method::Rhf | Method::Uhf => panic!("{method:?} is not a method for restricted open shells"),
        }
    };
    let result = result.unwrap();
    assert_eq!(result.ccsd, ccsd.unwrap(), "{method:?}");
    result.triples_energy
}

/// The methods for open shells.
const OPEN_SHELL_METHODS: [Method; 3] = [Method::Uhf, Method::Rohf, Method::RohfRestricted];

#[test]
fn test_open_shell_triples_vs_pyscf() {
    for (method, reference, expected) in [
        (Method::Uhf, &OH_CC_PVDZ, OH_CC_PVDZ_TRIPLES),
        (Method::Uhf, &CH2_CC_PVDZ, CH2_CC_PVDZ_TRIPLES),
        (Method::Rohf, &ROHF_OH_CC_PVDZ, ROHF_OH_CC_PVDZ_TRIPLES),
        (Method::Rohf, &ROHF_CH2_CC_PVDZ, ROHF_CH2_CC_PVDZ_TRIPLES),
        (Method::RohfRestricted, &RCCSD_OH, RCCSD_OH_TRIPLES),
        (Method::RohfRestricted, &RCCSD_CH2, RCCSD_CH2_TRIPLES),
    ] {
        let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&molecule, &basis, &Symmetry::None);
        let computed = open_shell_triples(method, &system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none());
        let name = reference.atoms[0].0;
        assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{method:?}, {name}");
    }
}

#[test]
fn test_open_shell_triples_with_frozen_core_vs_pyscf() {
    for (method, reference, canonical, rotated) in [
        (
            Method::Uhf,
            &FROZEN_OH_CANONICAL,
            FROZEN_OH_CANONICAL_TRIPLES,
            FROZEN_OH_ROTATED_TRIPLES,
        ),
        (
            Method::Rohf,
            &FROZEN_ROHF_OH_CANONICAL,
            FROZEN_ROHF_OH_CANONICAL_TRIPLES,
            FROZEN_ROHF_OH_ROTATED_TRIPLES,
        ),
        (
            Method::Rohf,
            &FROZEN_ROHF_CH2_CANONICAL,
            FROZEN_ROHF_CH2_CANONICAL_TRIPLES,
            FROZEN_ROHF_CH2_ROTATED_TRIPLES,
        ),
        (
            Method::RohfRestricted,
            &FROZEN_RCCSD_OH_CANONICAL,
            FROZEN_RCCSD_OH_CANONICAL_TRIPLES,
            FROZEN_RCCSD_OH_ROTATED_TRIPLES,
        ),
        (
            Method::RohfRestricted,
            &FROZEN_RCCSD_CH2_CANONICAL,
            FROZEN_RCCSD_CH2_CANONICAL_TRIPLES,
            FROZEN_RCCSD_CH2_ROTATED_TRIPLES,
        ),
    ] {
        let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&molecule, &basis, &Symmetry::None);
        for (separation, expected) in [(CoreSeparation::Canonical, canonical), (CoreSeparation::Rotated, rotated)] {
            let core = FrozenCore::new(&system, &CoreSelection::Standard, separation, &MemoryBudget::unlimited()).unwrap();
            let computed = open_shell_triples(method, &system, &mut jk, |jk| jk.eri().into(), &core);
            let case = format!("{method:?}, {separation:?}, {}", reference.atoms[0].0);
            assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{case}");
        }
    }
}

#[test]
fn test_open_shell_triples_with_fitted_integrals_vs_pyscf() {
    for (method, reference, expected) in [
        (Method::Uhf, &OH_FITTED, OH_FITTED_TRIPLES),
        (Method::Rohf, &ROHF_OH_FITTED, ROHF_OH_FITTED_TRIPLES),
    ] {
        let (molecule, basis) = reference.system(CC_PVDZ);
        let (system, _) = setup(&molecule, &basis, &Symmetry::None);
        let auxiliary = ao_basis(&molecule, DEF2_UNIVERSAL_JKFIT, ShellKind::Spherical);
        let factors = EriFactors::density_fitting(&basis, &auxiliary, &MemoryBudget::unlimited()).unwrap();
        let mut jk = FactorizedJk::new(factors);
        let computed = open_shell_triples(method, &system, &mut jk, |jk| jk.factors().into(), &FrozenCore::none());
        assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{method:?}");
    }
}

/// Checks the correction (T) with integrals in symmetry blocks, for OH, CH2, O2 and N2. The last
/// one is a closed shell, whose correction is that of the restricted solution.
fn check_open_shell_triples_in_blocks(method: Method, open_shells: [(&CcsdReference, f64); 3]) {
    let budget = MemoryBudget::unlimited();
    let [oh, ch2, o2] = open_shells;
    for (name, (reference, expected)) in [
        ("OH", oh),
        ("CH2", ch2),
        ("O2", o2),
        ("N2", (&N2_CC_PVDZ, N2_CC_PVDZ_TRIPLES)),
    ] {
        let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
        let symmetry = if name == "OH" {
            plane_of_pi_orbital()
        } else {
            Symmetry::detect(&molecule, &basis)
        };
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        // Those over functions with a definite angular momentum are real for planar symmetry.
        for (form, eri) in [
            (
                "real",
                EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap(),
            ),
            (
                "axial",
                EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap(),
            ),
        ] {
            let mut jk = BlockJk::new(eri);
            let computed = open_shell_triples(method, &system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none());
            assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{method:?}, {name}, {form}");
        }
    }
}

#[test]
fn test_unrestricted_triples_in_symmetry_blocks_vs_pyscf() {
    check_open_shell_triples_in_blocks(
        Method::Uhf,
        [
            (&OH_CC_PVDZ, OH_CC_PVDZ_TRIPLES),
            (&CH2_CC_PVDZ, CH2_CC_PVDZ_TRIPLES),
            (&O2_CC_PVDZ, O2_CC_PVDZ_TRIPLES),
        ],
    );
}

#[test]
fn test_restricted_open_triples_in_symmetry_blocks_vs_pyscf() {
    check_open_shell_triples_in_blocks(
        Method::Rohf,
        [
            (&ROHF_OH_CC_PVDZ, ROHF_OH_CC_PVDZ_TRIPLES),
            (&ROHF_CH2_CC_PVDZ, ROHF_CH2_CC_PVDZ_TRIPLES),
            (&ROHF_O2_CC_PVDZ, ROHF_O2_CC_PVDZ_TRIPLES),
        ],
    );
}

#[test]
fn test_triples_of_restricted_amplitudes_in_symmetry_blocks_vs_pyscf() {
    check_open_shell_triples_in_blocks(
        Method::RohfRestricted,
        [
            (&RCCSD_OH, RCCSD_OH_TRIPLES),
            (&RCCSD_CH2, RCCSD_CH2_TRIPLES),
            (&RCCSD_O2, RCCSD_O2_TRIPLES),
        ],
    );
}

#[test]
fn test_triples_of_restricted_amplitudes_with_vectors_in_blocks() {
    // The vectors are transformed to the orbitals of each spin for the correction.
    let budget = MemoryBudget::unlimited();
    let (molecule, basis) = RCCSD_CH2.system(CC_PVDZ_HCNO);
    let symmetry = Symmetry::detect(&molecule, &basis);
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let threshold = 1e-8;
    let mut jk =
        FactorizedBlockJk::new(EriFactorBlocks::cholesky(&adapted, threshold, &budget, &Threads::serial()).unwrap());
    let method = Method::RohfRestricted;
    let computed = open_shell_triples(method, &system, &mut jk, |jk| jk.factors().into(), &FrozenCore::none());
    assert_approx_eq!(abs => computed, RCCSD_CH2_TRIPLES, threshold);
}

#[test]
fn test_open_shell_triples_of_a_distant_molecule() {
    // Two electrons far away have no correction of their own.
    let hydrogen = [("H", [100.0, 0.0, 0.0]), ("H", [100.0, 0.0, 1.4])];
    let atoms = [CH2_CC_PVDZ.atoms, &hydrogen].concat();
    let (molecule, basis) = system(&atoms, 3, CC_PVDZ_HCNO);
    let (system, mut jk) = setup(&molecule, &basis, &Symmetry::None);
    let expected = [CH2_CC_PVDZ_TRIPLES, ROHF_CH2_CC_PVDZ_TRIPLES, RCCSD_CH2_TRIPLES];
    for (method, expected) in OPEN_SHELL_METHODS.into_iter().zip(expected) {
        let computed = open_shell_triples(method, &system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none());
        assert_approx_eq!(abs => computed, expected, PYSCF_TOLERANCE, "{method:?}");
    }
}

#[test]
fn test_open_shell_triples_of_few_electrons_vanish() {
    let one = [("H", [0.0; 3])];
    let two = [("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])];
    for method in OPEN_SHELL_METHODS {
        for (atoms, multiplicity) in [(one.as_slice(), 2), (&two, 1), (&two, 3)] {
            let (molecule, basis) = system(atoms, multiplicity, CC_PVDZ);
            let (system, mut jk) = setup(&molecule, &basis, &Symmetry::None);
            let computed = open_shell_triples(method, &system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none());
            let case = format!("{method:?}, {} atoms, multiplicity {multiplicity}", atoms.len());
            assert_eq!(computed, 0.0, "{case}");
        }
        // Three electrons in two functions leave a single empty orbital.
        let shell = |z| Shell::new([0.0, 0.0, z], 0, ShellKind::Spherical, vec![0.8], vec![1.0]).unwrap();
        let basis = AoBasis::new(vec![shell(0.0), shell(5.0)]);
        let molecule = molecule(&[("He", [0.0; 3]), ("H", [0.0, 0.0, 5.0])], 0, 2);
        let (system, mut jk) = setup(&molecule, &basis, &Symmetry::None);
        let computed = open_shell_triples(method, &system, &mut jk, |jk| jk.eri().into(), &FrozenCore::none());
        assert_eq!(computed, 0.0, "{method:?}");
    }
}

#[test]
fn test_open_shell_triples_fit_in_the_memory_of_ccsd() {
    let (hydroxyl, basis) = OH_CC_PVDZ.system(CC_PVDZ_HCNO);
    let (system, mut jk) = setup(&hydroxyl, &basis, &Symmetry::None);
    let core = FrozenCore::none();
    let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
    let fits = |limit| {
        uhf_ccsd(
            &reference,
            &core,
            jk.eri(),
            &TIGHT,
            &MemoryBudget::new(limit),
            &Threads::serial(),
        )
        .is_ok()
    };
    let budget = MemoryBudget::new(smallest_limit(fits));
    let result = uhf_ccsd_t(
        &reference,
        &core,
        jk.eri(),
        &TIGHT,
        &budget,
        &Threads::serial(),
        &Threads::serial(),
    )
    .unwrap();
    assert_approx_eq!(abs => result.triples_energy, OH_CC_PVDZ_TRIPLES, PYSCF_TOLERANCE);
    assert_eq!(budget.used(), 0);

    let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT_SCF)).unwrap();
    let reference = result.with_fock_matrices(&system, &mut jk);
    let fits = |limit| {
        rohf_ccsd(
            &reference,
            &core,
            jk.eri(),
            &TIGHT,
            &MemoryBudget::new(limit),
            &Threads::serial(),
        )
        .is_ok()
    };
    let budget = MemoryBudget::new(smallest_limit(fits));
    let result = rohf_ccsd_t(
        &reference,
        &core,
        jk.eri(),
        &TIGHT,
        &budget,
        &Threads::serial(),
        &Threads::serial(),
    )
    .unwrap();
    assert_approx_eq!(abs => result.triples_energy, ROHF_OH_CC_PVDZ_TRIPLES, PYSCF_TOLERANCE);
    assert_eq!(budget.used(), 0);
}

#[test]
fn test_same_bits_with_several_threads() {
    let several = Threads::new(NonZeroUsize::new(3).unwrap()).unwrap();
    let core = FrozenCore::none();
    let budget = MemoryBudget::unlimited();
    let same = |name: &str, run: &dyn Fn(&Threads) -> CcsdTResult| {
        let [several, one] = [run(&several), run(&Threads::serial())].map(|result| (result.ccsd, result.triples_energy));
        assert_eq!(several, one, "{name}");
    };

    let (water, basis) = H2O_CC_PVDZ.system(CC_PVDZ);
    let (system, mut jk) = setup(&water, &basis, &Symmetry::None);
    let reference = rhf(&system, &mut jk, &ScfSettings::new(TIGHT_SCF)).unwrap();
    same("RHF", &|threads| {
        rhf_ccsd_t(&reference, &core, jk.eri(), &TIGHT, &budget, threads, threads).unwrap()
    });

    let (hydroxyl, basis) = OH_CC_PVDZ.system(CC_PVDZ_HCNO);
    let (system, mut jk) = setup(&hydroxyl, &basis, &Symmetry::None);
    let reference = uhf(&system, &mut jk, &UhfSettings::new(TIGHT_SCF)).unwrap();
    same("UHF", &|threads| {
        uhf_ccsd_t(&reference, &core, jk.eri(), &TIGHT, &budget, threads, threads).unwrap()
    });
    let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT_SCF)).unwrap();
    let reference = result.with_fock_matrices(&system, &mut jk);
    same("ROHF", &|threads| {
        rohf_ccsd_t(&reference, &core, jk.eri(), &TIGHT, &budget, threads, threads).unwrap()
    });
    same("RCCSD", &|threads| {
        rohf_rccsd_t(&reference, &core, jk.eri(), &TIGHT, &budget, threads, threads).unwrap()
    });
}

#[test]
fn test_memory_budget_of_triples_from_restricted_amplitudes() {
    let (hydroxyl, basis) = RCCSD_OH.system(CC_PVDZ_HCNO);
    let (system, mut jk) = setup(&hydroxyl, &basis, &Symmetry::None);
    let result = rohf(&system, &mut jk, &RohfSettings::new(TIGHT_SCF)).unwrap();
    let reference = result.with_fock_matrices(&system, &mut jk);
    let core = FrozenCore::none();
    let run = |limit| {
        let budget = MemoryBudget::new(limit);
        let result = rohf_rccsd_t(
            &reference,
            &core,
            jk.eri(),
            &TIGHT,
            &budget,
            &Threads::serial(),
            &Threads::serial(),
        );
        assert_eq!(budget.used(), 0, "{limit} bytes");
        result
    };
    let enough = smallest_limit(|limit| run(limit).is_ok());
    assert_approx_eq!(abs => run(enough).unwrap().triples_energy, RCCSD_OH_TRIPLES, PYSCF_TOLERANCE);
    let error = run(enough / 2).unwrap_err();
    assert!(
        matches!(error, CcsdError::Memory(MemoryError::ExceedsBudget { .. })),
        "{error:?}"
    );
}
