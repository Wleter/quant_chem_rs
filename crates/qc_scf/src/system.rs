//! The part of an SCF calculation that doesn't depend on the orbitals.

use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_molecule::{
    Atom,
    Molecule,
};
use qc_operator::{
    OperatorMatrix,
    Potential,
    kinetic,
    overlap,
};
use qc_shell::AoBasis;
use qc_symmetry::{
    Symmetry,
    SymmetryAdaptedBasis,
};

use crate::Orthogonalization;
use crate::sap::screening_potential;

/// A molecule in a basis: everything an SCF method needs besides the electron repulsion.
///
/// It is independent of the method, so several calculations can share it. It borrows the basis,
/// so that other data computed for a basis, such as electron-repulsion integrals, can be checked
/// to belong to the same one.
#[derive(Clone, Debug)]
pub struct ScfSystem<'a> {
    atoms: Vec<Atom>,
    basis: &'a AoBasis,
    overlap: Matrix,
    core_hamiltonian: Matrix,
    orthogonalization: Orthogonalization,
    nuclear_repulsion: f64,
    n_alpha: usize,
    n_beta: usize,
    multiplicity: u32,
}

impl<'a> ScfSystem<'a> {
    /// Computes the one-electron matrices of `molecule` in `basis`, and orthonormal functions in
    /// the blocks of `symmetry`.
    ///
    /// `symmetry` is usually [`Symmetry::detect`] of `molecule` and `basis`; [`Symmetry::None`] or
    /// a lower symmetry allow orbitals that break it. Orbitals are then found per symmetry block,
    /// see [`Orbitals`](crate::Orbitals).
    ///
    /// Combinations of basis functions whose overlap eigenvalue is below `overlap_threshold` are
    /// left out as linearly dependent. About `1e-8` is a good value, see
    /// [`Orthogonalization::new`].
    ///
    /// # Errors
    ///
    /// Returns an [`EigenError`] if the overlap matrix cannot be diagonalised.
    ///
    /// # Panics
    ///
    /// Panics if `overlap_threshold` is not positive and finite, or if `symmetry` doesn't fit the
    /// basis (see [`SymmetryAdaptedBasis::new`]) or the molecule: the core Hamiltonian must have no
    /// elements between symmetry blocks above 1e-8 of its largest element.
    pub fn new(
        molecule: &Molecule,
        basis: &'a AoBasis,
        symmetry: &Symmetry,
        overlap_threshold: f64,
    ) -> Result<Self, EigenError> {
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let core_hamiltonian = basis.matrix(&(kinetic() + Potential::nuclei(molecule)));
        assert_block_diagonal(&core_hamiltonian, &adapted);
        let overlap = basis.matrix(&overlap());
        let orthogonalization = Orthogonalization::new(&overlap, &adapted, overlap_threshold)?;
        Ok(Self {
            atoms: molecule.atoms().to_vec(),
            basis,
            overlap,
            core_hamiltonian,
            orthogonalization,
            nuclear_repulsion: molecule.nuclear_repulsion(),
            n_alpha: molecule.n_alpha() as usize,
            n_beta: molecule.n_beta() as usize,
            multiplicity: molecule.multiplicity(),
        })
    }

    /// Returns the basis.
    pub fn basis(&self) -> &'a AoBasis {
        self.basis
    }

    /// Returns the number of basis functions.
    pub fn n_functions(&self) -> usize {
        self.basis.n_functions()
    }

    /// Returns the overlap matrix `S`.
    pub fn overlap(&self) -> &Matrix {
        &self.overlap
    }

    /// Returns the core Hamiltonian `h = T + V` in Eₕ: the kinetic energy and the attraction to
    /// the nuclei.
    pub fn core_hamiltonian(&self) -> &Matrix {
        &self.core_hamiltonian
    }

    /// Computes the Hamiltonian of an electron in the superposition of the potentials of the
    /// neutral atoms (SAP), in Eₕ: the core Hamiltonian with every nucleus screened by the
    /// electrons of its free atom.
    ///
    /// Its orbitals are a much better start of the SCF iterations than those of the core
    /// Hamiltonian, see [`Guess::Sap`](crate::Guess::Sap).
    pub fn sap_hamiltonian(&self) -> Matrix {
        self.basis.matrix(&screening_potential(&self.atoms)) + &self.core_hamiltonian
    }

    /// Returns the orthonormal combinations of the basis functions.
    pub fn orthogonalization(&self) -> &Orthogonalization {
        &self.orthogonalization
    }

    /// Returns the commutator `Xᵀ (F P^σ S − S P^σ F) X` of the Fock matrix and the density matrix
    /// of the electrons of one spin, in Eₕ, with `X` the [`orthogonalization`](Self::orthogonalization).
    ///
    /// It vanishes exactly when `F` doesn't mix the occupied orbitals with the empty ones.
    pub fn commutator(&self, fock: &Matrix, density: &Matrix) -> Matrix {
        let x = self.orthogonalization.matrix();
        // S P F is the transpose of F P S.
        let product = x.transpose() * (fock * density * &self.overlap) * x;
        let transposed = product.transpose().to_owned();
        product - transposed
    }

    /// Returns the nuclear repulsion energy in Eₕ.
    pub fn nuclear_repulsion(&self) -> f64 {
        self.nuclear_repulsion
    }

    /// Returns the number of spin-up electrons.
    pub fn n_alpha(&self) -> usize {
        self.n_alpha
    }

    /// Returns the number of spin-down electrons.
    pub fn n_beta(&self) -> usize {
        self.n_beta
    }

    /// Returns the spin multiplicity `2S + 1`.
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }
}

/// Panics unless `matrix` has no elements between the blocks of `adapted` above 1e-8 of its
/// largest element.
///
/// Symmetry detection accepts geometries that are symmetric within 1e-10 bohr, which leaves
/// elements of about that size relative to the largest; a symmetry of another molecule leaves
/// elements of order one.
fn assert_block_diagonal(matrix: &Matrix, adapted: &SymmetryAdaptedBasis<'_>) {
    let u = adapted.transform();
    let transformed = u.transpose() * matrix * u;
    let limit = 1e-8 * matrix.max_abs();
    for (a, block_a) in adapted.blocks().iter().enumerate() {
        for block_b in &adapted.blocks()[a + 1..] {
            for i in block_a.functions() {
                for j in block_b.functions() {
                    assert!(
                        transformed[(i, j)].abs() <= limit,
                        "the symmetry doesn't fit the molecule: the core Hamiltonian couples {} and {} functions by {:e}",
                        block_a.label(),
                        block_b.label(),
                        transformed[(i, j)]
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        ao_basis,
        molecule,
    };
    use qc_molecule::Element;
    use qc_shell::ShellKind;

    use super::*;

    const N2: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])];

    #[test]
    fn test_detected_symmetry_fits() {
        let n2 = molecule(&N2, 0, 1);
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Cartesian);
        let system = ScfSystem::new(&n2, &basis, &Symmetry::detect(&n2, &basis), 1e-8).unwrap();
        assert_eq!(system.orthogonalization().blocks().len(), 10);
    }

    #[test]
    #[should_panic(expected = "the symmetry doesn't fit the molecule")]
    fn test_symmetry_of_other_molecule_panics() {
        // The basis of N2 with a ghost in place of one nucleus: no inversion centre.
        let n2 = molecule(&N2, 0, 1);
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let symmetry = Symmetry::detect(&n2, &basis);
        let nitrogen = Element::from_symbol("N").unwrap();
        let ghost = Molecule::new(vec![Atom::new(nitrogen, N2[0].1), Atom::ghost(nitrogen, N2[1].1)], 0, 2).unwrap();
        let _ = ScfSystem::new(&ghost, &basis, &symmetry, 1e-8);
    }
}
