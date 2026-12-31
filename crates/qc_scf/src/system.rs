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
    CorePotentials,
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

use crate::sap::screening_potential;
use crate::{
    Density,
    Orthogonalization,
};

/// A molecule in a basis: everything an SCF method needs besides the electron repulsion.
///
/// It is independent of the method, so several calculations can share it. It borrows the basis,
/// so that other data computed for a basis, such as electron-repulsion integrals, can be checked
/// to belong to the same one.
#[derive(Clone, Debug)]
pub struct ScfSystem<'a> {
    atoms: Vec<Atom>,
    basis: &'a AoBasis,
    core_potentials: CorePotentials,
    symmetry: Symmetry,
    overlap_threshold: f64,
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
    /// `core_potentials` are the effective core potentials that replace core electrons of the
    /// molecule, [`CorePotentials::default`] if there are none.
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
    /// Panics if `core_potentials` don't replace the electrons that `molecule` counts as replaced
    /// (see [`CorePotentials::fit`]). Also panics if `overlap_threshold` is not positive and
    /// finite, or if `symmetry` doesn't fit the basis (see [`SymmetryAdaptedBasis::new`]) or the
    /// molecule: the core Hamiltonian must have no elements between symmetry blocks above 1e-8 of
    /// its largest element.
    pub fn new(
        molecule: &Molecule,
        basis: &'a AoBasis,
        core_potentials: &CorePotentials,
        symmetry: &Symmetry,
        overlap_threshold: f64,
    ) -> Result<Self, EigenError> {
        assert!(
            core_potentials.fit(molecule),
            "the effective core potentials don't fit the replaced core electrons of the molecule"
        );
        let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
        let mut core_hamiltonian = basis.matrix(&(kinetic() + Potential::nuclei(molecule)));
        if !core_potentials.is_empty() {
            core_hamiltonian.add_scaled(1.0, &basis.matrix(core_potentials));
        }
        assert_block_diagonal(&core_hamiltonian, &adapted);
        let overlap = basis.matrix(&overlap());
        let orthogonalization = Orthogonalization::new(&overlap, &adapted, overlap_threshold)?;
        Ok(Self {
            atoms: molecule.atoms().to_vec(),
            basis,
            core_potentials: core_potentials.clone(),
            symmetry: symmetry.clone(),
            overlap_threshold,
            overlap,
            core_hamiltonian,
            orthogonalization,
            nuclear_repulsion: molecule.nuclear_repulsion(),
            n_alpha: molecule.n_alpha() as usize,
            n_beta: molecule.n_beta() as usize,
            multiplicity: molecule.multiplicity(),
        })
    }

    /// Returns the atoms of the molecule, in input order.
    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    /// Returns the effective core potentials.
    pub fn core_potentials(&self) -> &CorePotentials {
        &self.core_potentials
    }

    /// Returns the symmetry of the orbitals.
    pub fn symmetry(&self) -> &Symmetry {
        &self.symmetry
    }

    /// Returns the overlap eigenvalue below which combinations of basis functions are left out.
    pub fn overlap_threshold(&self) -> f64 {
        self.overlap_threshold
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

    /// Returns the core Hamiltonian `h = T + V + U` in Eₕ: the kinetic energy, the attraction to
    /// the nuclei, whose charges are reduced by the replaced core electrons, and the effective core
    /// potentials.
    pub fn core_hamiltonian(&self) -> &Matrix {
        &self.core_hamiltonian
    }

    /// Computes the Hamiltonian of an electron in the superposition of the potentials of the
    /// neutral atoms (SAP), in Eₕ: the core Hamiltonian with every nucleus screened by the
    /// electrons of its free atom. For an atom with an effective core potential, the innermost part
    /// of the screening, that of the replaced electrons, is left out.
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
    /// Elements between the symmetry blocks of `X` are set to zero. The commutator then vanishes
    /// exactly when `F` doesn't mix occupied orbitals with empty ones of the same symmetry, which
    /// is all that orbitals restricted to the symmetry can achieve. If `F` and `P^σ` have the
    /// symmetry, the elements between blocks are zero anyway. A Fock matrix from approximate
    /// integrals can have it only approximately, as with those of a Cholesky decomposition.
    pub fn commutator(&self, fock: &Matrix, density: &Matrix) -> Matrix {
        let x = self.orthogonalization.matrix();
        // S P F is the transpose of F P S.
        let product = x.transpose() * (fock * density * &self.overlap) * x;
        let transposed = product.transpose().to_owned();
        let mut commutator = product - transposed;
        self.remove_mixing(&mut commutator);
        commutator
    }

    /// Returns `density` without its elements between orbitals of different symmetry.
    ///
    /// Parts of the density outside the space of the [`orthogonalization`](Self::orthogonalization)
    /// are lost too.
    pub(crate) fn without_mixing(&self, density: &Density) -> Density {
        let x = self.orthogonalization.matrix();
        let sx = &self.overlap * x;
        let [alpha, beta] = [density.alpha(), density.beta()].map(|of_spin| {
            // Over the orthonormal functions of X, the density is XᵀS P SX.
            let mut orthonormal = sx.transpose() * of_spin * &sx;
            self.remove_mixing(&mut orthonormal);
            x * &orthonormal * x.transpose()
        });
        Density::from_alpha_beta(alpha, beta)
    }

    /// Sets the elements of `matrix`, which is over the orthonormal functions, between different
    /// symmetry blocks to zero.
    fn remove_mixing(&self, matrix: &mut Matrix) {
        for block in self.orthogonalization.blocks() {
            let functions = block.functions();
            for j in functions.clone() {
                for i in (0..matrix.nrows()).filter(|i| !functions.contains(i)) {
                    matrix[(i, j)] = 0.0;
                }
            }
        }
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
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::Orbitals;

    const N2: [(&str, [f64; 3]); 2] = [("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])];

    #[test]
    fn test_detected_symmetry_fits() {
        let n2 = molecule(&N2, 0, 1);
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Cartesian);
        let system = ScfSystem::new(&n2, &basis, &CorePotentials::default(), &Symmetry::detect(&n2, &basis), 1e-8).unwrap();
        assert_eq!(system.orthogonalization().blocks().len(), 10);
    }

    #[test]
    fn test_commutator_within_blocks() {
        // A Fock matrix coupling all functions, with a density of the lowest orbital of each block.
        let n2 = molecule(&N2, 0, 1);
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let n = basis.n_functions();
        let fock = Matrix::from_fn(n, n, |i, j| ((i + j) as f64 + 0.3 * (i * j) as f64).sin());
        let system = |symmetry| ScfSystem::new(&n2, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let (symmetric, plain) = (system(Symmetry::detect(&n2, &basis)), system(Symmetry::None));
        let orbitals = Orbitals::of(&symmetric, &fock).unwrap();
        let lowest: Vec<usize> = (0..orbitals.len()).filter(|&i| orbitals.labels()[i].number == 1).collect();
        let occupied = orbitals.coefficients_of(&lowest);
        let density = &occupied * occupied.transpose();

        // The orbitals solve the problem within the blocks, but not that without symmetry.
        // Rounding errors are about 3e-13 per term, for elements up to 8 in X and 19 in the
        // density.
        assert!(symmetric.commutator(&fock, &density).max_abs() < 1e-11);
        assert!(plain.commutator(&fock, &density).max_abs() > 0.1);

        // Within the blocks nothing is left out.
        let other = symmetric.core_hamiltonian();
        let x = symmetric.orthogonalization().matrix();
        let product = x.transpose() * (other * &density * symmetric.overlap()) * x;
        let expected = Matrix::from_fn(x.ncols(), x.ncols(), |i, j| product[(i, j)] - product[(j, i)]);
        assert!(expected.max_abs() > 0.1);
        assert_approx_eq!(abs mat => symmetric.commutator(other, &density), expected, 1e-12);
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
        let _ = ScfSystem::new(&ghost, &basis, &CorePotentials::default(), &symmetry, 1e-8);
    }

    #[test]
    #[should_panic(expected = "the effective core potentials don't fit")]
    fn test_replaced_electrons_without_potential_panics() {
        let n2 = molecule(&N2, 0, 1).with_core_electrons(|_| 2).unwrap();
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let _ = ScfSystem::new(&n2, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8);
    }
}
