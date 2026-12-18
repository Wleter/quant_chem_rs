//! Restricted Hartree–Fock for closed shells.

use qc_jk::{
    Jk,
    JkBuilder,
    JkRequest,
};
use qc_matrix::{
    EigenError,
    Matrix,
    SymmetricEigen,
};

use crate::diis::Diis;
use crate::{
    Acceleration,
    Density,
    Guess,
    ScfError,
    ScfSettings,
    ScfSystem,
};

/// A converged restricted Hartree–Fock solution. Energies are in Eₕ.
#[derive(Clone, Debug)]
pub struct RhfResult {
    /// The total energy, including the nuclear repulsion.
    pub energy: f64,
    /// The energy of the electrons, without the nuclear repulsion.
    pub electronic_energy: f64,
    /// The orbital energies in ascending order.
    pub orbital_energies: Vec<f64>,
    /// The orbital coefficients: element `(μ, i)` belongs to basis function `μ` in orbital `i`.
    ///
    /// The lowest `N/2` orbitals are doubly occupied and give [`density`](Self::density) exactly.
    /// They are eigenfunctions of the Fock matrix that the iterations before the last gave, which
    /// agrees with the Fock matrix of `density` to the precision of the convergence.
    pub coefficients: Matrix,
    /// The density matrix.
    pub density: Density,
    /// The number of iterations.
    pub n_iterations: usize,
    /// How many combinations of basis functions were left out as linearly dependent. A change of
    /// this number between neighbouring geometries makes a small jump in the energy.
    pub n_dropped: usize,
}

/// Returns the restricted Hartree–Fock solution of `system`, a closed-shell molecule.
///
/// Solves the Roothaan–Hall equations `F C = S C ε` by iteration (Szabo and Ostlund, *Modern
/// Quantum Chemistry*, section 3.4.6). [`ScfSettings::guess`] determines the first orbitals. Every
/// iteration fills the lowest orbitals and builds their Fock matrix `F = h + J[P] − K[P^α]`. The
/// next orbitals are those of `F`, or of its combination with earlier Fock matrices if
/// [`ScfSettings::acceleration`] asks for it.
///
/// `jk` supplies the electron repulsion and must use the same basis as `system`.
///
/// # Errors
///
/// - [`ScfError::NotSinglet`] if the molecule has unpaired electrons.
/// - [`ScfError::BasisTooSmall`] if there are fewer orbitals than electron pairs.
/// - [`ScfError::NotConverged`] if the thresholds of [`ScfSettings::convergence`] are not met in
///   time.
/// - [`ScfError::Eigen`] if a Fock matrix cannot be extrapolated or diagonalised.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases, or the density of [`Guess::Density`] and
/// `system` different numbers of basis functions.
///
/// # Examples
///
/// ```
/// use qc_integral::EriTensor;
/// use qc_jk::InCoreJk;
/// use qc_molecule::{
///     Atom,
///     Element,
///     Molecule,
/// };
/// use qc_scf::{
///     Convergence,
///     ScfSettings,
///     ScfSystem,
///     rhf,
/// };
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_utils::memory::MemoryBudget;
///
/// // H2 in STO-3G with a bond length of 1.4 bohr.
/// let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
/// let hydrogen = Element::from_symbol("H").unwrap();
/// let molecule = Molecule::new(positions.map(|r| Atom::new(hydrogen, r)).to_vec(), 0, 1)?;
/// let mut shells = Vec::new();
/// for position in positions {
///     let exponents = vec![3.42525091, 0.62391373, 0.1688554];
///     let coefficients = vec![0.15432897, 0.53532814, 0.44463454];
///     shells.push(Shell::new(
///         position,
///         0,
///         ShellKind::Spherical,
///         exponents,
///         coefficients,
///     )?);
/// }
/// let basis = AoBasis::new(shells);
///
/// let system = ScfSystem::new(&molecule, &basis, 1e-8)?;
/// let mut jk = InCoreJk::new(EriTensor::compute(
///     &basis,
///     1e-12,
///     &MemoryBudget::unlimited(),
/// )?);
/// let settings = ScfSettings::new(Convergence {
///     energy: 1e-10,
///     commutator: 1e-7,
///     max_iterations: 100,
/// });
/// let result = rhf(&system, &mut jk, &settings)?;
/// assert!((result.energy - (-1.1167143)).abs() < 1e-7);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn rhf(system: &ScfSystem, jk: &mut dyn JkBuilder, settings: &ScfSettings) -> Result<RhfResult, ScfError> {
    assert!(
        jk.basis() == system.basis(),
        "the J/K builder and the system have different bases"
    );
    if system.multiplicity() != 1 {
        return Err(ScfError::NotSinglet {
            multiplicity: system.multiplicity(),
        });
    }
    let n_occupied = system.n_alpha();
    let n_orbitals = system.orthogonalization().n_orbitals();
    if n_occupied > n_orbitals {
        return Err(ScfError::BasisTooSmall { n_occupied, n_orbitals });
    }

    let convergence = &settings.convergence;
    let mut diis = match settings.acceleration {
        Acceleration::None => None,
        Acceleration::Diis { history } => Some(Diis::new(history)),
    };
    // The matrix whose orbitals are filled next.
    let mut effective_fock = match &settings.guess {
        Guess::Core => system.core_hamiltonian().clone(),
        Guess::Sap => system.sap_hamiltonian(),
        Guess::Density(density) => {
            assert_eq!(
                density.alpha().nrows(),
                system.n_functions(),
                "the guessed density and the system have different numbers of basis functions"
            );
            fock_matrix(system, jk, density)
        }
    };
    let mut previous_energy = f64::INFINITY;
    let mut energy_change = f64::INFINITY;
    let mut largest_commutator = f64::INFINITY;
    for iteration in 1..=convergence.max_iterations {
        let (orbital_energies, coefficients) = orbitals(system, &effective_fock)?;
        let density = Density::closed_shell(coefficients.columns(0..n_occupied));
        let fock = fock_matrix(system, jk, &density);

        let electronic_energy = electronic_energy(system, &fock, &density);
        energy_change = electronic_energy - previous_energy;
        previous_energy = electronic_energy;
        let commutator = commutator(system, &fock, &density);
        largest_commutator = commutator.max_abs();
        if energy_change.abs() < convergence.energy && largest_commutator < convergence.commutator {
            return Ok(RhfResult {
                energy: electronic_energy + system.nuclear_repulsion(),
                electronic_energy,
                orbital_energies,
                coefficients,
                density,
                n_iterations: iteration,
                n_dropped: system.orthogonalization().n_dropped(),
            });
        }
        effective_fock = match &mut diis {
            Some(diis) => diis.extrapolate(fock, commutator)?,
            None => fock,
        };
    }
    Err(ScfError::NotConverged {
        iterations: convergence.max_iterations,
        energy_change: energy_change.abs(),
        commutator: largest_commutator,
    })
}

/// Solves `F C = S C ε` and returns the orbital energies `ε`, ascending, and the coefficients `C`.
fn orbitals(system: &ScfSystem, fock: &Matrix) -> Result<(Vec<f64>, Matrix), EigenError> {
    let x = system.orthogonalization().matrix();
    let SymmetricEigen { values, vectors } = (x.transpose() * fock * x).as_ref().symmetric_eigen()?;
    Ok((values, x * vectors))
}

/// Returns `F = h + J[P] − K[P^α]`. One build for `P^α` suffices, because `J[P] = 2 J[P^α]`.
fn fock_matrix(system: &ScfSystem, jk: &mut dyn JkBuilder, density: &Density) -> Matrix {
    let built = jk.build(&[density.alpha().as_ref()], JkRequest::JK).pop();
    let Some(Jk { j: Some(j), k: Some(k) }) = built else {
        panic!("a J/K builder returns both requested matrices for each density");
    };
    system.core_hamiltonian().clone() + &j + &j - &k
}

/// Returns `½ Σ_σ tr(P^σ (h + F))`, which is `tr(P^α (h + F))` for a closed shell.
fn electronic_energy(system: &ScfSystem, fock: &Matrix, density: &Density) -> f64 {
    density.alpha().elementwise_dot(system.core_hamiltonian()) + density.alpha().elementwise_dot(fock)
}

/// Returns `Xᵀ (F P^α S − S P^α F) X`.
fn commutator(system: &ScfSystem, fock: &Matrix, density: &Density) -> Matrix {
    let x = system.orthogonalization().matrix();
    // S P F is the transpose of F P S.
    let product = x.transpose() * (fock * density.alpha() * system.overlap()) * x;
    let transposed = product.transpose().to_owned();
    product - transposed
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_integral::EriTensor;
    use qc_jk::InCoreJk;
    use qc_molecule::{
        Atom,
        Element,
        Molecule,
    };
    use qc_shell::{
        AoBasis,
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::reference_values::{
        H2_STO_3G,
        H2O_CC_PVDZ,
        H2O_CC_PVDZ_CARTESIAN,
        H2O_STO_3G,
        H2O_STRETCHED_STO_3G,
        HEH_STO_3G,
    };
    use super::*;
    use crate::Convergence;
    use crate::test_utils::{
        CC_PVDZ,
        STO_3G,
        ao_basis,
        molecule,
    };

    /// The errors of the orbital energies are several times the commutator.
    const TIGHT: Convergence = Convergence {
        energy: 1e-11,
        commutator: 1e-11,
        max_iterations: 100,
    };

    /// Absolute tolerance for total and orbital energies against PySCF, in Eₕ.
    const PYSCF_TOLERANCE: f64 = 1e-9;

    /// Absolute tolerance for orbital energies of the SAP Hamiltonian against PySCF, in Eₕ. The
    /// screening charges are large and of both signs, so the rounding errors of PySCF's integrals
    /// reach 4.5e-13. For the energy that differs most in spherical cc-pVDZ, 1.3e-12, integrals
    /// with 40 digits agree with this crate to 5e-15.
    const SAP_TOLERANCE: f64 = 5e-12;

    /// The thresholds suggested in [`Convergence`].
    const SUGGESTED: Convergence = Convergence {
        energy: 1e-10,
        commutator: 1e-7,
        max_iterations: 100,
    };

    /// A molecule with its total and orbital energies.
    pub(super) struct RhfReference {
        /// Symbols and positions in bohr.
        pub(super) atoms: &'static [(&'static str, [f64; 3])],
        pub(super) charge: i32,
        pub(super) energy: f64,
        pub(super) orbital_energies: &'static [f64],
        /// The orbital energies of [`ScfSystem::sap_hamiltonian`].
        pub(super) sap_orbital_energies: &'static [f64],
    }

    impl RhfReference {
        fn molecule(&self) -> Molecule {
            molecule(self.atoms, self.charge, 1)
        }

        fn check(&self, name: &str, basis: &AoBasis) {
            let (system, mut jk) = setup(&self.molecule(), basis);
            let (sap_energies, _) = orbitals(&system, &system.sap_hamiltonian()).unwrap();
            assert_approx_eq!(
                abs iter => sap_energies, self.sap_orbital_energies, SAP_TOLERANCE, "{name} SAP orbital energies"
            );

            let result = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
            assert_approx_eq!(abs => result.energy, self.energy, PYSCF_TOLERANCE, "{name} total energy");
            assert_approx_eq!(
                abs iter => result.orbital_energies, self.orbital_energies, PYSCF_TOLERANCE, "{name} orbital energies"
            );
        }
    }

    fn setup<'a>(molecule: &Molecule, basis: &'a AoBasis) -> (ScfSystem<'a>, InCoreJk<'a>) {
        let system = ScfSystem::new(molecule, basis, 1e-8).unwrap();
        let eri = EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap();
        (system, InCoreJk::new(eri))
    }

    /// Solves with the default guess and acceleration.
    fn solve(molecule: &Molecule, basis: &AoBasis, convergence: &Convergence) -> Result<RhfResult, ScfError> {
        let (system, mut jk) = setup(molecule, basis);
        rhf(&system, &mut jk, &ScfSettings::new(*convergence))
    }

    /// Water in STO-3G.
    fn h2o_sto_3g() -> (Molecule, AoBasis) {
        let molecule = H2O_STO_3G.molecule();
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        (molecule, basis)
    }

    /// The STO-3G shell of a 1s Slater function with exponent `zeta`, as in
    /// `reference_scripts/rhf.py`.
    fn slater_1s(center: [f64; 3], zeta: f64) -> Shell {
        let exponents = [2.227660584, 0.405771156, 0.109818].map(|exponent| exponent * zeta * zeta);
        let coefficients = vec![0.154328967, 0.535328142, 0.444634542];
        Shell::new(center, 0, ShellKind::Spherical, exponents.to_vec(), coefficients).unwrap()
    }

    #[test]
    fn test_minimal_basis_vs_pyscf() {
        for (name, reference) in [
            ("H2", &H2_STO_3G),
            ("H2O", &H2O_STO_3G),
            ("stretched H2O", &H2O_STRETCHED_STO_3G),
        ] {
            let basis = ao_basis(&reference.molecule(), STO_3G, ShellKind::Spherical);
            reference.check(name, &basis);
        }
        let zetas = [2.0925, 1.24];
        let basis: AoBasis = HEH_STO_3G
            .atoms
            .iter()
            .zip(zetas)
            .map(|(&(_, center), zeta)| slater_1s(center, zeta))
            .collect();
        HEH_STO_3G.check("HeH+", &basis);
    }

    #[test]
    fn test_h2o_cc_pvdz_vs_pyscf() {
        let basis = ao_basis(&H2O_CC_PVDZ.molecule(), CC_PVDZ, ShellKind::Spherical);
        H2O_CC_PVDZ.check("spherical", &basis);
    }

    #[test]
    fn test_h2o_cc_pvdz_cartesian_vs_pyscf() {
        let basis = ao_basis(&H2O_CC_PVDZ_CARTESIAN.molecule(), CC_PVDZ, ShellKind::Cartesian);
        H2O_CC_PVDZ_CARTESIAN.check("Cartesian", &basis);
    }

    #[test]
    fn test_iteration_counts() {
        // With DIIS, 8, 14 and 12 iterations are needed from the core Hamiltonian and 7, 10 and 10
        // from SAP. The bounds leave some room for rounding.
        for (name, reference, basis_json, most_core, most_sap) in [
            ("STO-3G", &H2O_STO_3G, STO_3G, 9, 8),
            ("stretched, STO-3G", &H2O_STRETCHED_STO_3G, STO_3G, 16, 12),
            ("cc-pVDZ", &H2O_CC_PVDZ, CC_PVDZ, 13, 11),
        ] {
            let molecule = reference.molecule();
            let basis = ao_basis(&molecule, basis_json, ShellKind::Spherical);
            let (system, mut jk) = setup(&molecule, &basis);
            for (guess, most) in [(Guess::Core, most_core), (Guess::Sap, most_sap)] {
                let label = format!("{name}, {guess:?}");
                let settings = ScfSettings {
                    guess,
                    ..ScfSettings::new(SUGGESTED)
                };
                let result = rhf(&system, &mut jk, &settings).unwrap();
                assert!(result.n_iterations <= most, "{label}: {} iterations", result.n_iterations);
                assert_approx_eq!(abs => result.energy, reference.energy, PYSCF_TOLERANCE, "{label}");
            }
        }
    }

    #[test]
    fn test_density_guess() {
        let (molecule, basis) = h2o_sto_3g();
        let (system, mut jk) = setup(&molecule, &basis);
        let mut solve_from = |guess| {
            let settings = ScfSettings {
                guess,
                ..ScfSettings::new(SUGGESTED)
            };
            rhf(&system, &mut jk, &settings).unwrap()
        };
        let converged = solve_from(Guess::Sap);
        // The second iteration is needed for an energy change.
        let restarted = solve_from(Guess::Density(converged.density));
        assert_eq!(restarted.n_iterations, 2);
        assert_approx_eq!(abs => restarted.energy, H2O_STO_3G.energy, PYSCF_TOLERANCE);

        // The density of a neighbouring geometry, with O shifted by 0.02 bohr.
        let mut atoms = H2O_STO_3G.atoms.to_vec();
        atoms[0].1[1] += 0.02;
        let neighbour = crate::test_utils::molecule(&atoms, 0, 1);
        let neighbour_basis = ao_basis(&neighbour, STO_3G, ShellKind::Spherical);
        let density = solve(&neighbour, &neighbour_basis, &SUGGESTED).unwrap().density;
        let continued = solve_from(Guess::Density(density));
        assert!(continued.n_iterations < converged.n_iterations);
        assert_approx_eq!(abs => continued.energy, H2O_STO_3G.energy, PYSCF_TOLERANCE);
    }

    #[test]
    #[should_panic(expected = "the guessed density and the system")]
    fn test_mismatched_density_guess_panics() {
        let (molecule, basis) = h2o_sto_3g();
        let (system, mut jk) = setup(&molecule, &basis);
        let settings = ScfSettings {
            guess: Guess::Density(Density::closed_shell(Matrix::zeros(6, 5).as_ref())),
            ..ScfSettings::new(TIGHT)
        };
        let _ = rhf(&system, &mut jk, &settings);
    }

    #[test]
    fn test_plain_iterations() {
        let plain = |reference: &RhfReference, acceleration| {
            let molecule = reference.molecule();
            let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
            let (system, mut jk) = setup(&molecule, &basis);
            let settings = ScfSettings {
                guess: Guess::Core,
                acceleration,
                convergence: TIGHT,
            };
            rhf(&system, &mut jk, &settings)
        };
        let result = plain(&H2O_STO_3G, Acceleration::None).unwrap();
        assert_approx_eq!(abs => result.energy, H2O_STO_3G.energy, PYSCF_TOLERANCE);
        let short_history = plain(&H2O_STO_3G, Acceleration::Diis { history: 1 }).unwrap();
        assert_eq!(short_history.n_iterations, result.n_iterations);
        assert_eq!(short_history.energy, result.energy);

        // With stretched bonds the plain iterations oscillate between two densities.
        let Err(ScfError::NotConverged { commutator, .. }) = plain(&H2O_STRETCHED_STO_3G, Acceleration::None) else {
            panic!("plain iterations oscillate");
        };
        assert!(commutator > 0.1);
    }

    #[test]
    fn test_solution_identities() {
        let (molecule, basis) = h2o_sto_3g();
        let (system, mut jk) = setup(&molecule, &basis);
        let result = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
        let s = system.overlap();
        let alpha = result.density.alpha();

        let c = &result.coefficients;
        assert_approx_eq!(abs mat => c.transpose() * s * c, Matrix::identity(7), 1e-13, "Cᵀ S C = 1");
        assert_approx_eq!(abs => result.density.total().elementwise_dot(s), 10.0, 1e-13, "tr(P S) = N");
        assert_approx_eq!(abs mat => alpha * s * alpha, alpha, 1e-13, "P^α S P^α = P^α");
        assert_approx_eq!(
            abs => result.energy - result.electronic_energy, molecule.nuclear_repulsion(), 1e-13, "nuclear repulsion"
        );

        // With F and J, K built anew: F C = S C ε, and E_el = Σ_i 2 ε_i − ½ tr(P (J[P] − ½ K[P])).
        let fock = fock_matrix(&system, &mut jk, &result.density);
        let energies = Matrix::from_fn(7, 7, |i, j| if i == j { result.orbital_energies[i] } else { 0.0 });
        assert_approx_eq!(abs mat => &fock * c, s * c * energies, 1e-8, "F C = S C ε");
        let repulsion = alpha.elementwise_dot(&(fock - system.core_hamiltonian()));
        let twice_occupied: f64 = result.orbital_energies[..5].iter().map(|energy| 2.0 * energy).sum();
        assert_approx_eq!(abs => result.electronic_energy, twice_occupied - repulsion, 1e-8, "orbital energy sum");
    }

    #[test]
    fn test_energy_invariant_under_rigid_motion() {
        // A rotation by 0.7 about z, then by 0.4 about x, and a shift. The atoms are also
        // listed in another order.
        let moved: Vec<(&str, [f64; 3])> = [1, 0, 2]
            .map(|index| {
                let (symbol, [x, y, z]) = H2O_STO_3G.atoms[index];
                let (sin, cos) = 0.7_f64.sin_cos();
                let [x, y] = [cos * x - sin * y, sin * x + cos * y];
                let (sin, cos) = 0.4_f64.sin_cos();
                let [y, z] = [cos * y - sin * z, sin * y + cos * z];
                (symbol, [x + 0.3, y - 1.1, z + 2.0])
            })
            .to_vec();
        let molecule = molecule(&moved, 0, 1);
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        let result = solve(&molecule, &basis, &TIGHT).unwrap();
        assert_approx_eq!(abs => result.energy, H2O_STO_3G.energy, PYSCF_TOLERANCE);
    }

    #[test]
    fn test_linearly_dependent_basis() {
        // A copy of a shell adds nothing to the space of the orbitals.
        let (molecule, basis) = h2o_sto_3g();
        let mut shells = basis.shells().to_vec();
        let p_shell = shells.iter().find(|shell| shell.l() == 1).unwrap().clone();
        shells.push(p_shell);
        let result = solve(&molecule, &AoBasis::new(shells), &TIGHT).unwrap();
        assert_eq!((result.n_dropped, result.orbital_energies.len()), (3, 7));
        assert_eq!((result.coefficients.nrows(), result.coefficients.ncols()), (10, 7));
        assert_approx_eq!(abs => result.energy, H2O_STO_3G.energy, PYSCF_TOLERANCE);
    }

    #[test]
    fn test_ghost_atom_has_no_charge() {
        // A distant ghost atom leaves the energy of H2 unchanged, a nucleus would not.
        let hydrogen = Element::from_symbol("H").unwrap();
        let mut atoms: Vec<Atom> = H2_STO_3G.atoms.iter().map(|&(_, r)| Atom::new(hydrogen, r)).collect();
        atoms.push(Atom::ghost(hydrogen, [0.0, 30.0, 0.0]));
        let molecule = Molecule::new(atoms, 0, 1).unwrap();
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        assert_eq!(basis.n_functions(), 3);
        let result = solve(&molecule, &basis, &TIGHT).unwrap();
        assert_approx_eq!(abs => result.energy, H2_STO_3G.energy, PYSCF_TOLERANCE);
    }

    #[test]
    fn test_no_electrons() {
        let molecule = molecule(H2_STO_3G.atoms, 2, 1);
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        let result = solve(&molecule, &basis, &TIGHT).unwrap();
        assert_eq!(result.electronic_energy, 0.0);
        assert_approx_eq!(abs => result.energy, 1.0 / 1.4, 1e-15);
    }

    #[test]
    fn test_not_converged() {
        let (molecule, basis) = h2o_sto_3g();
        let limited = |max_iterations| solve(&molecule, &basis, &Convergence { max_iterations, ..TIGHT });
        let Err(ScfError::NotConverged {
            iterations: 3,
            energy_change,
            commutator,
        }) = limited(3)
        else {
            panic!("3 iterations are too few");
        };
        assert!(energy_change.is_finite() && energy_change > TIGHT.energy);
        assert!(commutator.is_finite() && commutator > TIGHT.commutator);

        let Err(ScfError::NotConverged { energy_change, .. }) = limited(1) else {
            panic!("a single iteration has no energy change");
        };
        assert_eq!(energy_change, f64::INFINITY);

        // Exactly as many iterations as needed are enough, one less is not.
        let needed = solve(&molecule, &basis, &TIGHT).unwrap().n_iterations;
        assert_eq!(limited(needed).unwrap().n_iterations, needed);
        assert!(matches!(limited(needed - 1), Err(ScfError::NotConverged { .. })));
    }

    #[test]
    fn test_each_threshold_is_required() {
        let (molecule, basis) = h2o_sto_3g();
        let loose = f64::INFINITY;
        for convergence in [
            Convergence {
                energy: 0.0,
                commutator: loose,
                ..TIGHT
            },
            Convergence {
                energy: loose,
                commutator: 0.0,
                ..TIGHT
            },
        ] {
            let result = solve(
                &molecule,
                &basis,
                &Convergence {
                    max_iterations: 10,
                    ..convergence
                },
            );
            assert!(matches!(result, Err(ScfError::NotConverged { .. })), "{convergence:?}");
        }
    }

    #[test]
    fn test_unsuitable_systems() {
        let triplet = molecule(H2_STO_3G.atoms, 0, 3);
        let basis = ao_basis(&triplet, STO_3G, ShellKind::Spherical);
        let error = solve(&triplet, &basis, &TIGHT).unwrap_err();
        assert_eq!(error, ScfError::NotSinglet { multiplicity: 3 });

        let (water, basis) = h2o_sto_3g();
        let one_shell = AoBasis::new(basis.shells()[..1].to_vec());
        let error = solve(&water, &one_shell, &TIGHT).unwrap_err();
        assert_eq!(
            error,
            ScfError::BasisTooSmall {
                n_occupied: 5,
                n_orbitals: 1
            }
        );
    }

    #[test]
    #[should_panic(expected = "the J/K builder and the system have different bases")]
    fn test_mismatched_builder_panics() {
        // The builder's basis has the same number of functions, at other positions.
        let (water, basis) = h2o_sto_3g();
        let (system, _) = setup(&water, &basis);
        let shifted: Vec<_> = H2O_STO_3G
            .atoms
            .iter()
            .map(|&(symbol, [x, y, z])| (symbol, [x, y, z + 0.1]))
            .collect();
        let shifted = ao_basis(&molecule(&shifted, 0, 1), STO_3G, ShellKind::Spherical);
        assert_eq!(shifted.n_functions(), basis.n_functions());
        let (_, mut jk) = setup(&water, &shifted);
        let _ = rhf(&system, &mut jk, &ScfSettings::new(TIGHT));
    }
}
