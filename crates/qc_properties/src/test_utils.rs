//! Reference molecules and their densities for the tests of this crate.

use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    ao_basis,
};
use qc_hartree_fock::rhf;
use qc_integral::EriTensor;
use qc_jk::InCoreJk;
use qc_molecule::{
    Atom,
    Element,
    Molecule,
};
use qc_operator::CorePotentials;
use qc_scf::{
    Convergence,
    Density,
    ScfSettings,
    ScfSystem,
};
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::Symmetry;
use qc_utils::memory::MemoryBudget;

/// Absolute tolerance against PySCF in atomic units. Both densities are converged to a commutator
/// of about 1e-10.
pub(crate) const PYSCF_TOLERANCE: f64 = 1e-8;

/// A molecule with the properties of its RHF density in cc-pVDZ.
pub(crate) struct PropertyReference {
    /// Symbols, those of ghost atoms with the prefix `ghost-`, and positions in bohr.
    pub(crate) atoms: &'static [(&'static str, [f64; 3])],
    pub(crate) charge: i32,
    /// The dipole moment about the origin of the coordinates.
    pub(crate) dipole: [f64; 3],
    pub(crate) mulliken: &'static [f64],
    pub(crate) lowdin: &'static [f64],
}

impl PropertyReference {
    pub(crate) fn molecule(&self) -> Molecule {
        self.molecule_at(|position| position)
    }

    /// Returns the molecule with every position changed by `map`.
    pub(crate) fn molecule_at(&self, map: impl Fn([f64; 3]) -> [f64; 3]) -> Molecule {
        let atom = |&(symbol, position): &(&str, _)| match symbol.strip_prefix("ghost-") {
            Some(symbol) => Atom::ghost(Element::from_symbol(symbol).unwrap(), map(position)),
            None => Atom::new(Element::from_symbol(symbol).unwrap(), map(position)),
        };
        Molecule::new(self.atoms.iter().map(atom).collect(), self.charge, 1).unwrap()
    }
}

/// Returns the basis of `molecule` in cc-pVDZ and its tightly converged RHF density.
pub(crate) fn solve(molecule: &Molecule, kind: ShellKind) -> (AoBasis, Density) {
    let basis = ao_basis(molecule, CC_PVDZ_HCNO, kind);
    let symmetry = Symmetry::detect(molecule, &basis);
    let system = ScfSystem::new(molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let eri = EriTensor::compute(&basis, 0.0, &MemoryBudget::unlimited()).unwrap();
    let settings = ScfSettings::new(Convergence {
        energy: 1e-11,
        commutator: 1e-10,
        max_iterations: 100,
    });
    let density = rhf(&system, &mut InCoreJk::new(eri), &settings).unwrap().density;
    (basis, density)
}
