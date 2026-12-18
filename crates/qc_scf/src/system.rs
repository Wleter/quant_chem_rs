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
    /// Computes the one-electron matrices of `molecule` in `basis`.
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
    /// Panics if `overlap_threshold` is not positive and finite.
    pub fn new(molecule: &Molecule, basis: &'a AoBasis, overlap_threshold: f64) -> Result<Self, EigenError> {
        let overlap = basis.matrix(&overlap());
        let orthogonalization = Orthogonalization::new(overlap.as_ref(), overlap_threshold)?;
        Ok(Self {
            atoms: molecule.atoms().to_vec(),
            basis,
            overlap,
            core_hamiltonian: basis.matrix(&(kinetic() + Potential::nuclei(molecule))),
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
