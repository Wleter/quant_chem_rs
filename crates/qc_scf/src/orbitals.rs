//! Molecular orbitals as eigenfunctions of a Fock-like matrix.

use std::collections::HashMap;
use std::fmt;

use qc_matrix::{
    EigenError,
    Matrix,
    MatrixRef,
    SymmetricEigen,
};
use qc_symmetry::SymmetryLabel;

use crate::ScfSystem;

/// Orbitals of a one-electron Hamiltonian `F` over the basis of an [`ScfSystem`]: the solutions
/// of `F C = S C ε` with `Cᵀ S C = 1`, in ascending order of `ε`, each with a symmetry label.
///
/// There is one orbital per orthonormal combination of the basis functions, so the number of
/// orbitals is that of the system's [`Orthogonalization`](crate::Orthogonalization), which may be
/// smaller than the number of functions. The orbitals are found per symmetry block of the
/// orthogonalisation, so each has the symmetry of its block, and `F` must have that symmetry.
/// Each orbital is determined up to its sign, and orbitals of equal energy and symmetry up to a
/// rotation among them. Orbitals of equal energy but different symmetry, such as the two of a π
/// pair, come in either order.
#[derive(Clone, Debug)]
pub struct Orbitals {
    energies: Vec<f64>,
    coefficients: Matrix,
    labels: Vec<OrbitalLabel>,
}

/// The label of an orbital: its symmetry and its number among the orbitals of that symmetry in
/// ascending energy, displayed as in `2σg` or `3a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OrbitalLabel {
    /// The number, from 1 for the orbital of lowest energy of its symmetry.
    pub number: usize,
    /// The symmetry.
    pub symmetry: SymmetryLabel,
}

impl fmt::Display for OrbitalLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.number, self.symmetry)
    }
}

impl Orbitals {
    /// Computes the orbitals of `fock`, a symmetric matrix over the basis functions of `system`,
    /// such as a Fock matrix or a core Hamiltonian.
    ///
    /// The elements of `fock` between symmetry blocks are not used.
    ///
    /// # Errors
    ///
    /// Returns an [`EigenError`] if the matrix cannot be diagonalised.
    ///
    /// # Panics
    ///
    /// Panics if `fock` is not a square matrix over the basis functions of `system`.
    pub fn of(system: &ScfSystem<'_>, fock: &Matrix) -> Result<Self, EigenError> {
        let n = system.n_functions();
        assert_eq!(
            (fock.nrows(), fock.ncols()),
            (n, n),
            "the matrix must be square over the {n} basis functions"
        );
        // In the orthonormal basis of X the equation becomes the ordinary eigenproblem of XᵀFX,
        // which falls apart into one per symmetry block.
        let orthogonalization = system.orthogonalization();
        let x = orthogonalization.matrix();
        let transformed = x.transpose() * fock * x;

        let mut block_coefficients = Vec::with_capacity(orthogonalization.blocks().len());
        // Energy, symmetry, block and column within the block of every orbital.
        let mut found = Vec::with_capacity(x.ncols());
        for (index, block) in orthogonalization.blocks().iter().enumerate() {
            let range = block.functions();
            let block_fock = Matrix::from_fn(range.len(), range.len(), |i, j| {
                transformed[(range.start + i, range.start + j)]
            });
            let SymmetricEigen { values, vectors } = block_fock.as_ref().symmetric_eigen()?;
            found.extend(
                values
                    .into_iter()
                    .enumerate()
                    .map(|(k, energy)| (energy, block.label(), index, k)),
            );
            block_coefficients.push(x.columns(range) * &vectors);
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut coefficients = Matrix::zeros(n, found.len());
        let mut counts: HashMap<SymmetryLabel, usize> = HashMap::new();
        let mut labels = Vec::with_capacity(found.len());
        for (column, &(_, symmetry, index, k)) in found.iter().enumerate() {
            for mu in 0..n {
                coefficients[(mu, column)] = block_coefficients[index][(mu, k)];
            }
            let count = counts.entry(symmetry).or_default();
            *count += 1;
            labels.push(OrbitalLabel {
                number: *count,
                symmetry,
            });
        }
        Ok(Self {
            energies: found.iter().map(|&(energy, ..)| energy).collect(),
            coefficients,
            labels,
        })
    }

    /// Returns the number of orbitals.
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// Returns whether there are no orbitals.
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }

    /// Returns the orbital energies `ε` in ascending order.
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Returns the coefficients `C`: element `(μ, i)` belongs to basis function `μ` in orbital
    /// `i`.
    pub fn coefficients(&self) -> &Matrix {
        &self.coefficients
    }

    /// Returns the label of each orbital.
    pub fn labels(&self) -> &[OrbitalLabel] {
        &self.labels
    }

    /// Returns the coefficients of the `n` orbitals of lowest energy, one column each: the
    /// orbitals occupied by `n` electrons of one spin in the aufbau order.
    ///
    /// # Panics
    ///
    /// Panics if there are fewer than `n` orbitals.
    pub fn lowest(&self, n: usize) -> MatrixRef<'_> {
        assert!(n <= self.len(), "{n} orbitals requested, but there are only {}", self.len());
        self.coefficients.columns(0..n)
    }
}

#[cfg(test)]
mod tests {
    use qc_molecule::Molecule;
    use qc_shell::{
        AoBasis,
        ShellKind,
    };
    use qc_symmetry::Symmetry;
    use qc_utils::assert_approx_eq;

    use super::*;
    use qc_basis::test_utils::{
        CC_PVDZ_HCNO,
        STO_3G,
        ao_basis,
        molecule,
    };

    const H2O: [(&str, [f64; 3]); 3] = [
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ];

    /// The system of `molecule` in `basis` with the symmetry they have.
    fn detected<'a>(molecule: &Molecule, basis: &'a AoBasis) -> ScfSystem<'a> {
        ScfSystem::new(molecule, basis, &Symmetry::detect(molecule, basis), 1e-8).unwrap()
    }

    fn label_names(orbitals: &Orbitals) -> Vec<String> {
        orbitals.labels().iter().map(ToString::to_string).collect()
    }

    fn assert_eigenfunctions(system: &ScfSystem<'_>, fock: &Matrix, orbitals: &Orbitals) {
        let (s, c) = (system.overlap(), orbitals.coefficients());
        let n = orbitals.len();
        let energies = Matrix::from_fn(n, n, |i, j| if i == j { orbitals.energies()[i] } else { 0.0 });
        assert_approx_eq!(abs mat => c.transpose() * s * c, Matrix::identity(n), 1e-13, "Cᵀ S C = 1");
        assert_approx_eq!(abs mat => fock * c, s * c * energies, 1e-12, "F C = S C ε");
        assert!(orbitals.energies().is_sorted(), "ascending energies");
    }

    #[test]
    fn test_h2_closed_form() {
        // Two equal s functions: the orbitals are (φ₁ ± φ₂)/√(2(1 ± S₁₂)) with energies
        // (h₁₁ ± h₁₂)/(1 ± S₁₂), the bonding one first.
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = detected(&h2, &basis);
        let (h, s) = (system.core_hamiltonian(), system.overlap()[(0, 1)]);
        let orbitals = Orbitals::of(&system, h).unwrap();

        let expected = [(h[(0, 0)] + h[(0, 1)]) / (1.0 + s), (h[(0, 0)] - h[(0, 1)]) / (1.0 - s)];
        assert_approx_eq!(abs iter => orbitals.energies(), expected, 1e-14);
        assert_eq!(label_names(&orbitals), ["1σg", "1σu"]);
        let c = orbitals.coefficients();
        let bonding = 1.0 / (2.0 * (1.0 + s)).sqrt();
        assert_approx_eq!(abs => c[(0, 0)].abs(), bonding, 1e-14);
        assert_approx_eq!(abs => c[(0, 0)], c[(1, 0)], 1e-14, "bonding orbital symmetric");
        assert_approx_eq!(abs => c[(0, 1)], -c[(1, 1)], 1e-14, "antibonding orbital antisymmetric");
    }

    #[test]
    fn test_eigenfunctions() {
        let water = molecule(&H2O, 0, 1);
        let basis = ao_basis(&water, STO_3G, ShellKind::Spherical);
        let system = detected(&water, &basis);
        for fock in [system.core_hamiltonian().clone(), system.sap_hamiltonian()] {
            let orbitals = Orbitals::of(&system, &fock).unwrap();
            assert_eq!((orbitals.len(), orbitals.coefficients().ncols()), (7, 7));
            assert_eigenfunctions(&system, &fock, &orbitals);
            // Water in the yz plane: p_x is the only function odd under the reflection.
            let mut labels = label_names(&orbitals);
            labels.sort();
            assert_eq!(labels, ["1a′", "1a″", "2a′", "3a′", "4a′", "5a′", "6a′"]);

            let occupied = orbitals.lowest(5);
            assert_eq!((occupied.nrows(), occupied.ncols()), (7, 5));
            assert_eq!(occupied[(3, 4)], orbitals.coefficients()[(3, 4)]);
        }
    }

    #[test]
    fn test_dropped_functions() {
        // A copy of the p shell adds three functions but no orbitals.
        let water = molecule(&H2O, 0, 1);
        let mut shells = ao_basis(&water, STO_3G, ShellKind::Spherical).shells().to_vec();
        shells.push(shells.iter().find(|shell| shell.l() == 1).unwrap().clone());
        let basis = AoBasis::new(shells);
        let system = detected(&water, &basis);
        let orbitals = Orbitals::of(&system, system.core_hamiltonian()).unwrap();
        assert_eq!((orbitals.coefficients().nrows(), orbitals.len()), (10, 7));
        assert_eigenfunctions(&system, system.core_hamiltonian(), &orbitals);
    }

    #[test]
    fn test_symmetry_blocks() {
        // N2 in general orientation: per block, the same orbitals as without symmetry, with the
        // labels of their blocks. The lowest orbitals are the 1s pair.
        let r = (0.6_f64, 0.48_f64, 0.64_f64);
        let n2 = molecule(
            &[
                ("N", [0.1, 0.2, 0.3]),
                ("N", [0.1 + 2.07 * r.0, 0.2 + 2.07 * r.1, 0.3 + 2.07 * r.2]),
            ],
            0,
            1,
        );
        let basis = ao_basis(&n2, CC_PVDZ_HCNO, ShellKind::Spherical);
        let system = detected(&n2, &basis);
        let plain = ScfSystem::new(&n2, &basis, &Symmetry::None, 1e-8).unwrap();
        for (name, fock) in [("core", system.core_hamiltonian().clone()), ("SAP", system.sap_hamiltonian())] {
            let orbitals = Orbitals::of(&system, &fock).unwrap();
            assert_eigenfunctions(&system, &fock, &orbitals);
            let reference = Orbitals::of(&plain, &fock).unwrap();
            assert_approx_eq!(abs iter => orbitals.energies(), reference.energies(), 1e-11);
            // The g/u splitting of the 1s pair is tiny, and its sign differs: the core Hamiltonian
            // puts 1σu lower, SAP 1σg (the RHF order is checked against PySCF in
            // `qc_hartree_fock`).
            let mut lowest = label_names(&orbitals)[..2].to_vec();
            lowest.sort();
            assert_eq!(lowest, ["1σg", "1σu"], "{name}");

            // Every block contributes its size, numbered from 1 in ascending energy.
            for block in system.orthogonalization().blocks() {
                let numbers: Vec<usize> = orbitals
                    .labels()
                    .iter()
                    .filter(|label| label.symmetry == block.label())
                    .map(|label| label.number)
                    .collect();
                assert_eq!(
                    numbers,
                    (1..=block.functions().len()).collect::<Vec<_>>(),
                    "{}",
                    block.label()
                );
            }
        }
    }

    #[test]
    fn test_no_orbitals() {
        let no_electrons = molecule(&[("H", [0.0; 3])], 1, 1);
        let basis = AoBasis::new(Vec::new());
        let system = detected(&no_electrons, &basis);
        let orbitals = Orbitals::of(&system, &Matrix::zeros(0, 0)).unwrap();
        assert!(orbitals.is_empty());
        assert_eq!(orbitals.lowest(0).ncols(), 0);
    }

    #[test]
    #[should_panic(expected = "3 orbitals requested, but there are only 2")]
    fn test_too_many_requested_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = detected(&h2, &basis);
        let _ = Orbitals::of(&system, system.core_hamiltonian()).unwrap().lowest(3);
    }

    #[test]
    #[should_panic(expected = "square over the 2 basis functions")]
    fn test_wrong_shape_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = detected(&h2, &basis);
        let _ = Orbitals::of(&system, &Matrix::zeros(3, 3));
    }
}
