//! Systems and settings for the tests of all methods.

use qc_integral::EriTensor;
use qc_jk::InCoreJk;
use qc_molecule::Molecule;
use qc_operator::CorePotentials;
use qc_scf::{
    Convergence,
    Occupation,
    ScfSystem,
};
use qc_shell::AoBasis;
use qc_symmetry::{
    PlanarSymmetry,
    Symmetry,
};
use qc_utils::memory::MemoryBudget;

pub(crate) const CC_PVDZ_H_HE: &str = include_str!("../../qc_basis/test_data/cc-pvdz_h_he.json");
pub(crate) const CC_PVTZ_LI: &str = include_str!("../../../basis_files/cc-pvtz_li.json");

/// The errors of the orbital energies are several times the commutator.
pub(crate) const TIGHT: Convergence = Convergence {
    energy: 1e-11,
    commutator: 1e-11,
    max_iterations: 100,
};

/// The thresholds suggested in [`Convergence`].
pub(crate) const SUGGESTED: Convergence = Convergence {
    energy: 1e-10,
    commutator: 1e-7,
    max_iterations: 100,
};

/// Absolute tolerance for total and orbital energies against PySCF, in Eₕ.
pub(crate) const PYSCF_TOLERANCE: f64 = 1e-9;

/// The system with the symmetry of the molecule, and its J/K builder.
pub(crate) fn setup<'a>(molecule: &Molecule, basis: &'a AoBasis) -> (ScfSystem<'a>, InCoreJk<'a>) {
    setup_with(molecule, basis, &Symmetry::detect(molecule, basis))
}

pub(crate) fn setup_with<'a>(molecule: &Molecule, basis: &'a AoBasis, symmetry: &Symmetry) -> (ScfSystem<'a>, InCoreJk<'a>) {
    let system = ScfSystem::new(molecule, basis, &CorePotentials::default(), symmetry, 1e-8).unwrap();
    let eri = EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap();
    (system, InCoreJk::new(eri))
}

/// The occupation with the given counts per species of the blocks of `system`, the species
/// named as displayed.
pub(crate) fn per_symmetry(system: &ScfSystem<'_>, counts: &[(&str, usize)]) -> Occupation {
    let species = |name: &str| {
        system
            .orthogonalization()
            .blocks()
            .iter()
            .map(|block| block.label().species())
            .find(|species| species.to_string() == name)
            .unwrap_or_else(|| panic!("no species {name}"))
    };
    Occupation::PerSymmetry(counts.iter().map(|&(name, count)| (species(name), count)).collect())
}

/// The plane x = 0 as the only symmetry of a molecule along z.
pub(crate) fn plane() -> Symmetry {
    Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]))
}
