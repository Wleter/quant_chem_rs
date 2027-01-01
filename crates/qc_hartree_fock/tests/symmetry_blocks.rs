//! Hartree–Fock solutions and their stability with integrals in symmetry blocks, against those with
//! the integrals over the basis functions. The blocks have the integrals themselves or vectors.

use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    RohfSettings,
    Stability,
    UhfSettings,
    rhf,
    rhf_stability,
    rohf,
    rohf_stability,
    uhf,
    uhf_stability,
};
use qc_integral::{
    EriBlocks,
    EriFactorBlocks,
    EriTensor,
};
use qc_jk::{
    BlockJk,
    FactorizedBlockJk,
    InCoreJk,
    JkBuilder,
};
use qc_operator::CorePotentials;
use qc_parallel::Threads;
use qc_scf::{
    Convergence,
    ScfSettings,
    ScfSystem,
};
use qc_shell::ShellKind;
use qc_symmetry::{
    Symmetry,
    SymmetryAdaptedBasis,
};
use qc_utils::assert_approx_eq;
use qc_utils::memory::MemoryBudget;

const CONVERGENCE: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-10,
    max_iterations: 100,
};

#[derive(Clone, Copy, Debug)]
enum Method {
    Rhf,
    Uhf,
    Rohf,
}

/// Returns the total energy and the stability of the solution with the integrals of `jk`.
fn solve(method: Method, system: &ScfSystem<'_>, jk: &mut dyn JkBuilder) -> (f64, Stability) {
    match method {
        Method::Rhf => {
            let result = rhf(system, jk, &ScfSettings::new(CONVERGENCE)).unwrap();
            (result.energy, rhf_stability(system, jk, &result).unwrap())
        }
        Method::Uhf => {
            let result = uhf(system, jk, &UhfSettings::new(CONVERGENCE)).unwrap();
            (result.energy, uhf_stability(system, jk, &result).unwrap())
        }
        Method::Rohf => {
            let result = rohf(system, jk, &RohfSettings::new(CONVERGENCE)).unwrap();
            (result.energy, rohf_stability(system, jk, &result).unwrap())
        }
    }
}

/// Compares the energy and the lowest eigenvalue for every symmetry of the rotations, most of which
/// change the density by a part that doesn't have the symmetry of the molecule.
fn check(method: Method, atoms: &[(&str, [f64; 3])], multiplicity: u32) {
    let molecule = molecule(atoms, 0, multiplicity);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    let symmetry = Symmetry::detect(&molecule, &basis);
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let budget = MemoryBudget::unlimited();
    let tensor = EriTensor::compute(&basis, 0.0, &budget).unwrap();
    let (expected_energy, expected) = solve(method, &system, &mut InCoreJk::new(tensor));

    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let blocks = EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
    let axial = EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
    // Vectors whose errors are below the tolerances.
    let factors = EriFactorBlocks::cholesky(&adapted, 1e-12, &budget, &Threads::serial()).unwrap();
    let axial_factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-12, &budget, &Threads::serial()).unwrap();
    let builders: [&mut dyn JkBuilder; 4] = [
        &mut BlockJk::new(blocks),
        &mut BlockJk::new(axial),
        &mut FactorizedBlockJk::new(factors),
        &mut FactorizedBlockJk::new(axial_factors),
    ];
    for (form, jk) in ["exact", "axial", "vectors", "axial vectors"].into_iter().zip(builders) {
        let (energy, stability) = solve(method, &system, jk);
        assert_approx_eq!(abs => energy, expected_energy, 1e-10, "{method:?}, {atoms:?}, {form}");
        assert!(expected.rotations.len() > 1);
        assert_eq!(stability.rotations.len(), expected.rotations.len());
        for expected in &expected.rotations {
            let same = |rotation: &&_| {
                let rotation: &qc_hartree_fock::LowestRotation = rotation;
                (rotation.symmetry, rotation.kind, rotation.spin) == (expected.symmetry, expected.kind, expected.spin)
            };
            let rotation = stability.rotations.iter().find(same).unwrap();
            assert_approx_eq!(abs => rotation.eigenvalue, expected.eigenvalue, 1e-9, "{method:?}, {expected:?}, {form}");
        }
    }
}

#[test]
fn test_planar_molecule() {
    let hno = [("H", [1.5, 1.2, 0.3]), ("N", [0.0, 0.0, 0.0]), ("O", [-0.6, 0.9, 2.0])];
    check(Method::Rhf, &hno, 1);
}

#[test]
fn test_linear_molecules() {
    // Off the origin and along (1, 2, 2).
    let [a, b] = [[0.4, -0.7, 0.2], [1.1, 0.7, 1.6]];
    check(Method::Rhf, &[("N", a), ("N", b)], 1);
    check(Method::Uhf, &[("O", a), ("O", b)], 3);
    check(Method::Rohf, &[("O", a), ("O", b)], 3);
}
