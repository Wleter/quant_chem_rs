//! The part of an SCF calculation that doesn't depend on the orbitals.

use qc_integral::{
    PointCharge,
    Shell,
    gaussian_charge_attraction,
    kinetic,
    nuclear_attraction,
    overlap,
};
use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_molecule::{
    Atom,
    Molecule,
};

use crate::Orthogonalization;
use crate::sap::screening_charges;

/// A molecule in a basis: everything an SCF method needs besides the electron repulsion.
///
/// It is independent of the method, so several calculations can share it.
#[derive(Clone, Debug)]
pub struct ScfSystem {
    atoms: Vec<Atom>,
    shells: Vec<Shell>,
    overlap: Matrix,
    core_hamiltonian: Matrix,
    orthogonalization: Orthogonalization,
    nuclear_repulsion: f64,
    n_alpha: usize,
    n_beta: usize,
    multiplicity: u32,
}

impl ScfSystem {
    /// Computes the one-electron matrices of `molecule` in the basis functions of `shells`.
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
    pub fn new(molecule: &Molecule, shells: &[Shell], overlap_threshold: f64) -> Result<Self, EigenError> {
        // Ghost atoms only contribute basis functions.
        let nuclei: Vec<PointCharge> = molecule
            .atoms()
            .iter()
            .filter(|atom| atom.nuclear_charge() > 0)
            .map(|atom| PointCharge {
                charge: f64::from(atom.nuclear_charge()),
                position: atom.position,
            })
            .collect();
        let overlap = overlap(shells);
        let orthogonalization = Orthogonalization::new(overlap.as_ref(), overlap_threshold)?;
        Ok(Self {
            atoms: molecule.atoms().to_vec(),
            shells: shells.to_vec(),
            overlap,
            core_hamiltonian: kinetic(shells) + nuclear_attraction(shells, &nuclei),
            orthogonalization,
            nuclear_repulsion: molecule.nuclear_repulsion(),
            n_alpha: molecule.n_alpha() as usize,
            n_beta: molecule.n_beta() as usize,
            multiplicity: molecule.multiplicity(),
        })
    }

    /// Returns the number of basis functions.
    pub fn n_functions(&self) -> usize {
        self.overlap.nrows()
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
        gaussian_charge_attraction(&self.shells, &screening_charges(&self.atoms)) + &self.core_hamiltonian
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
