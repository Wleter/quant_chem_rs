//! Molecular orbitals as eigenfunctions of a Fock-like matrix.

use qc_matrix::{
    EigenError,
    Matrix,
    MatrixRef,
    SymmetricEigen,
};

use crate::ScfSystem;

/// Orbitals of a one-electron Hamiltonian `F` over the basis of an [`ScfSystem`]: the solutions
/// of `F C = S C ε` with `Cᵀ S C = 1`, in ascending order of `ε`.
///
/// There is one orbital per orthonormal combination of the basis functions, so the number of
/// orbitals is that of the system's [`Orthogonalization`](crate::Orthogonalization), which may be
/// smaller than the number of functions. Each orbital is determined up to its sign, and orbitals
/// of equal energy up to a rotation among them.
#[derive(Clone, Debug)]
pub struct Orbitals {
    energies: Vec<f64>,
    coefficients: Matrix,
}

impl Orbitals {
    /// Computes the orbitals of `fock`, a symmetric matrix over the basis functions of `system`,
    /// such as a Fock matrix or a core Hamiltonian.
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
        // In the orthonormal basis of X the equation becomes the ordinary eigenproblem of XᵀFX.
        let x = system.orthogonalization().matrix();
        let SymmetricEigen { values, vectors } = (x.transpose() * fock * x).as_ref().symmetric_eigen()?;
        Ok(Self {
            energies: values,
            coefficients: x * vectors,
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
    use qc_shell::{
        AoBasis,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use qc_basis::test_utils::{
        STO_3G,
        ao_basis,
        molecule,
    };

    const H2O: [(&str, [f64; 3]); 3] = [
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ];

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
        let system = ScfSystem::new(&h2, &basis, 1e-8).unwrap();
        let (h, s) = (system.core_hamiltonian(), system.overlap()[(0, 1)]);
        let orbitals = Orbitals::of(&system, h).unwrap();

        let expected = [(h[(0, 0)] + h[(0, 1)]) / (1.0 + s), (h[(0, 0)] - h[(0, 1)]) / (1.0 - s)];
        assert_approx_eq!(abs iter => orbitals.energies(), expected, 1e-14);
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
        let system = ScfSystem::new(&water, &basis, 1e-8).unwrap();
        for fock in [system.core_hamiltonian().clone(), system.sap_hamiltonian()] {
            let orbitals = Orbitals::of(&system, &fock).unwrap();
            assert_eq!((orbitals.len(), orbitals.coefficients().ncols()), (7, 7));
            assert_eigenfunctions(&system, &fock, &orbitals);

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
        let system = ScfSystem::new(&water, &basis, 1e-8).unwrap();
        let orbitals = Orbitals::of(&system, system.core_hamiltonian()).unwrap();
        assert_eq!((orbitals.coefficients().nrows(), orbitals.len()), (10, 7));
        assert_eigenfunctions(&system, system.core_hamiltonian(), &orbitals);
    }

    #[test]
    fn test_no_orbitals() {
        let no_electrons = molecule(&[("H", [0.0; 3])], 1, 1);
        let basis = AoBasis::new(Vec::new());
        let system = ScfSystem::new(&no_electrons, &basis, 1e-8).unwrap();
        let orbitals = Orbitals::of(&system, &Matrix::zeros(0, 0)).unwrap();
        assert!(orbitals.is_empty());
        assert_eq!(orbitals.lowest(0).ncols(), 0);
    }

    #[test]
    #[should_panic(expected = "3 orbitals requested, but there are only 2")]
    fn test_too_many_requested_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = ScfSystem::new(&h2, &basis, 1e-8).unwrap();
        let _ = Orbitals::of(&system, system.core_hamiltonian()).unwrap().lowest(3);
    }

    #[test]
    #[should_panic(expected = "square over the 2 basis functions")]
    fn test_wrong_shape_panics() {
        let h2 = molecule(&[("H", [0.0; 3]), ("H", [0.0, 0.0, 1.4])], 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let system = ScfSystem::new(&h2, &basis, 1e-8).unwrap();
        let _ = Orbitals::of(&system, &Matrix::zeros(3, 3));
    }
}
