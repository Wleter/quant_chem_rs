//! Restricted Hartree–Fock for closed shells.

use log::debug;
use qc_iteration::Diis;
use qc_jk::{
    Jk,
    JkBuilder,
    JkRequest,
};
use qc_matrix::Matrix;
use qc_scf::{
    Acceleration,
    Active,
    Density,
    Guess,
    Occupation,
    Orbitals,
    ScfIteration,
    ScfSettings,
    ScfSystem,
};

use crate::HartreeFockError;

/// A converged restricted Hartree–Fock solution. Energies are in Eₕ.
#[derive(Clone, Debug)]
pub struct RhfResult {
    /// The total energy, including the nuclear repulsion.
    pub energy: f64,
    /// The energy of the electrons, without the nuclear repulsion.
    pub electronic_energy: f64,
    /// The orbitals.
    ///
    /// The orbitals [`occupied`](Self::occupied) are doubly occupied and give
    /// [`density`](Self::density) exactly. They are eigenfunctions of the Fock matrix that the
    /// iterations before the last gave, which agrees with the Fock matrix of `density` to the
    /// precision of the convergence. A level shift is removed from their energies (see
    /// [`Orbitals::remove_level_shift`]).
    pub orbitals: Orbitals,
    /// The indices of the doubly occupied orbitals in [`orbitals`](Self::orbitals), in ascending
    /// energy.
    pub occupied: Vec<usize>,
    /// The density matrix.
    pub density: Density,
    /// The number of iterations.
    pub n_iterations: usize,
    /// Every iteration, in order. The last one has the energy of the result.
    pub history: Vec<ScfIteration>,
    /// How many combinations of basis functions were left out as linearly dependent. A change of
    /// this number between neighbouring geometries makes a small jump in the energy.
    pub n_dropped: usize,
}

impl RhfResult {
    /// Returns the occupation per symmetry species of the converged orbitals, to keep the next
    /// point of a scan in the same configuration (see [`Orbitals::occupation`]).
    pub fn occupation(&self) -> Occupation {
        self.orbitals.occupation(&self.occupied)
    }
}

/// Returns the restricted Hartree–Fock solution of `system`, a closed-shell molecule.
///
/// Solves the Roothaan–Hall equations `F C = S C ε` by iteration (Szabo and Ostlund, *Modern
/// Quantum Chemistry*, section 3.4.6). [`ScfSettings::guess`] determines the first orbitals. Every
/// iteration fills the orbitals chosen by [`ScfSettings::occupation`] and builds their Fock matrix
/// `F = h + J[P] − K[P^α]`. The next orbitals are those of `F`, or of its combination with earlier
/// Fock matrices if [`ScfSettings::acceleration`] asks for it, mixed with the previous such matrix
/// if [`ScfSettings::damping`] is active, and with a level shift if [`ScfSettings::level_shift`]
/// is.
///
/// `jk` supplies the electron repulsion and must use the same basis as `system`. Every iteration is
/// logged at debug level.
///
/// # Errors
///
/// - [`HartreeFockError::NotSinglet`] if the molecule has unpaired electrons.
/// - [`HartreeFockError::BasisTooSmall`] if there are fewer orbitals than electron pairs.
/// - [`HartreeFockError::Occupation`] if [`ScfSettings::occupation`] doesn't fit the orbitals.
/// - [`HartreeFockError::NotConverged`] if the thresholds of [`ScfSettings::convergence`] are not
///   met in time.
/// - [`HartreeFockError::Eigen`] if a Fock matrix cannot be extrapolated or diagonalised.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases, or the density of [`Guess::Density`] and
/// `system` different numbers of basis functions.
///
/// # Examples
///
/// ```
/// use qc_hartree_fock::rhf;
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
/// };
/// use qc_shell::{
///     AoBasis,
///     Shell,
///     ShellKind,
/// };
/// use qc_symmetry::Symmetry;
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
/// let symmetry = Symmetry::detect(&molecule, &basis);
/// let system = ScfSystem::new(&molecule, &basis, &symmetry, 1e-8)?;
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
/// assert_eq!(result.orbitals.labels()[0].to_string(), "1σg");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn rhf(system: &ScfSystem<'_>, jk: &mut dyn JkBuilder, settings: &ScfSettings) -> Result<RhfResult, HartreeFockError> {
    assert!(
        jk.basis() == system.basis(),
        "the J/K builder and the system have different bases"
    );
    if system.multiplicity() != 1 {
        return Err(HartreeFockError::NotSinglet {
            multiplicity: system.multiplicity(),
        });
    }
    let n_occupied = system.n_alpha();
    let n_orbitals = system.orthogonalization().n_orbitals();
    if n_occupied > n_orbitals {
        return Err(HartreeFockError::BasisTooSmall { n_occupied, n_orbitals });
    }

    let convergence = &settings.convergence;
    let mut diis = match settings.acceleration {
        Acceleration::None => None,
        Acceleration::Diis { history } => Some(Diis::new(history)),
    };
    // The matrix whose orbitals are filled next, without the level shift.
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
    // The level shift added to `effective_fock`, if any, and its size.
    let mut level_shift: Option<(Matrix, f64)> = None;
    let mut previous_energy = f64::INFINITY;
    let mut energy_change = f64::INFINITY;
    let mut largest_commutator = f64::INFINITY;
    let mut history = Vec::new();
    for iteration in 1..=convergence.max_iterations {
        let orbitals = match &level_shift {
            Some((shift, _)) => Orbitals::of(system, &(effective_fock.clone() + shift))?,
            None => Orbitals::of(system, &effective_fock)?,
        };
        let occupied = orbitals.occupied(&settings.occupation, n_occupied)?;
        let density = Density::closed_shell(orbitals.coefficients_of(&occupied).as_ref());
        let fock = fock_matrix(system, jk, &density);

        let electronic_energy = electronic_energy(system, &fock, &density);
        energy_change = electronic_energy - previous_energy;
        previous_energy = electronic_energy;
        let commutator = commutator(system, &fock, &density);
        largest_commutator = commutator.max_abs();
        history.push(ScfIteration {
            energy: electronic_energy + system.nuclear_repulsion(),
            energy_change: (iteration > 1).then_some(energy_change),
            commutator: largest_commutator,
        });
        debug!(
            "SCF iteration {iteration:3}: energy {:.10} Hartree, commutator {largest_commutator:.2e}",
            electronic_energy + system.nuclear_repulsion()
        );
        if energy_change.abs() < convergence.energy && largest_commutator < convergence.commutator {
            let (orbitals, occupied) = match level_shift {
                Some((_, size)) => orbitals.remove_level_shift(&occupied, size),
                None => (orbitals, occupied),
            };
            return Ok(RhfResult {
                energy: electronic_energy + system.nuclear_repulsion(),
                electronic_energy,
                orbitals,
                occupied,
                density,
                n_iterations: iteration,
                history,
                n_dropped: system.orthogonalization().n_dropped(),
            });
        }
        let extrapolated = match &mut diis {
            Some(diis) => diis.extrapolate(fock, commutator)?,
            None => fock,
        };
        let is_active = |active: Active| active.is_active(iteration, largest_commutator);
        effective_fock = match settings.damping {
            Some(damping) if is_active(damping.active) => damping.mix(&extrapolated, &effective_fock),
            _ => extrapolated,
        };
        level_shift = settings
            .level_shift
            .filter(|level_shift| is_active(level_shift.active))
            .map(|level_shift| (level_shift.matrix(system, &density), level_shift.shift));
    }
    Err(HartreeFockError::NotConverged {
        iterations: convergence.max_iterations,
        energy_change: energy_change.abs(),
        commutator: largest_commutator,
        history,
    })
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
    use qc_scf::{
        Convergence,
        Damping,
        LevelShift,
        OccupationError,
        OrbitalLabel,
    };
    use qc_shell::{
        AoBasis,
        Shell,
        ShellKind,
    };
    use qc_symmetry::{
        PlanarSymmetry,
        Symmetry,
    };
    use qc_utils::assert_approx_eq;
    use qc_utils::memory::MemoryBudget;

    use super::reference_values::{
        CO_CC_PVDZ,
        H2_STO_3G,
        H2O_CC_PVDZ,
        H2O_CC_PVDZ_CARTESIAN,
        H2O_STO_3G,
        H2O_STRETCHED_STO_3G,
        HEH_STO_3G,
        HNO_CC_PVDZ,
        N2_CC_PVDZ,
        N2_STRETCHED_GROUND,
        N2_STRETCHED_PI_G,
    };
    use super::*;
    use qc_basis::test_utils::{
        CC_PVDZ,
        CC_PVDZ_HCNO,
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
        /// The symmetry of each orbital without x/y component (`σg`, `πu`, `a′`) if PySCF solved
        /// with symmetry, otherwise empty.
        pub(super) orbital_symmetries: &'static [&'static str],
    }

    impl RhfReference {
        fn molecule(&self) -> Molecule {
            molecule(self.atoms, self.charge, 1)
        }

        fn check(&self, name: &str, basis: &AoBasis) {
            self.check_sap(name, basis);
            self.check_rhf(name, basis);
        }

        fn check_sap(&self, name: &str, basis: &AoBasis) {
            let (system, _) = setup(&self.molecule(), basis);
            let sap_orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
            assert_approx_eq!(
                abs iter => sap_orbitals.energies(), self.sap_orbital_energies, SAP_TOLERANCE, "{name} SAP orbital energies"
            );
        }

        fn check_rhf(&self, name: &str, basis: &AoBasis) {
            self.check_rhf_with(name, basis, &ScfSettings::new(TIGHT));
        }

        fn check_rhf_with(&self, name: &str, basis: &AoBasis, settings: &ScfSettings) {
            let (system, mut jk) = setup(&self.molecule(), basis);
            let result = rhf(&system, &mut jk, settings).unwrap();
            assert_approx_eq!(abs => result.energy, self.energy, PYSCF_TOLERANCE, "{name} total energy");
            assert_approx_eq!(
                abs iter => result.orbitals.energies(), self.orbital_energies, PYSCF_TOLERANCE, "{name} orbital energies"
            );
            if !self.orbital_symmetries.is_empty() {
                let symmetries: Vec<String> = result.orbitals.labels().iter().map(without_component).collect();
                assert_eq!(symmetries, self.orbital_symmetries, "{name} orbital symmetries");
            }
        }
    }

    /// Returns the symmetry of an orbital without the x/y component of a pair, as in `πu`.
    fn without_component(label: &OrbitalLabel) -> String {
        label.symmetry.species().to_string()
    }

    /// N2 along z with bond length `r` in bohr, in spherical cc-pVDZ.
    fn n2(r: f64) -> (Molecule, AoBasis) {
        let molecule = molecule(&[("N", [0.0, 0.0, -r / 2.0]), ("N", [0.0, 0.0, r / 2.0])], 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
        (molecule, basis)
    }

    /// The occupation with the given counts per species of the blocks of `system`, the species
    /// named as displayed.
    fn per_symmetry(system: &ScfSystem<'_>, counts: &[(&str, usize)]) -> Occupation {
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

    /// The ground configuration of N2 in doubly occupied orbitals per species.
    const N2_GROUND: [(&str, usize); 3] = [("σg", 3), ("σu", 2), ("πu", 1)];

    /// The system with the symmetry of the molecule, and its J/K builder.
    fn setup<'a>(molecule: &Molecule, basis: &'a AoBasis) -> (ScfSystem<'a>, InCoreJk<'a>) {
        setup_with(molecule, basis, &Symmetry::detect(molecule, basis))
    }

    fn setup_with<'a>(molecule: &Molecule, basis: &'a AoBasis, symmetry: &Symmetry) -> (ScfSystem<'a>, InCoreJk<'a>) {
        let system = ScfSystem::new(molecule, basis, symmetry, 1e-8).unwrap();
        let eri = EriTensor::compute(basis, 0.0, &MemoryBudget::unlimited()).unwrap();
        (system, InCoreJk::new(eri))
    }

    /// Solves with the default guess and acceleration.
    fn solve(molecule: &Molecule, basis: &AoBasis, convergence: &Convergence) -> Result<RhfResult, HartreeFockError> {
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
    fn test_linear_vs_pyscf() {
        for (name, reference) in [("N2", &N2_CC_PVDZ), ("CO", &CO_CC_PVDZ)] {
            let basis = ao_basis(&reference.molecule(), CC_PVDZ_HCNO, ShellKind::Spherical);
            reference.check_rhf(name, &basis);
        }
    }

    #[test]
    #[ignore = "todo: SAP orbital energies of N2 and CO differ from PySCF by up to 1.2e-11 Eₕ"]
    fn test_linear_sap_vs_pyscf() {
        for (name, reference) in [("N2", &N2_CC_PVDZ), ("CO", &CO_CC_PVDZ)] {
            let basis = ao_basis(&reference.molecule(), CC_PVDZ_HCNO, ShellKind::Spherical);
            reference.check_sap(name, &basis);
        }
    }

    #[test]
    fn test_planar_vs_pyscf() {
        let basis = ao_basis(&HNO_CC_PVDZ.molecule(), CC_PVDZ_HCNO, ShellKind::Spherical);
        HNO_CC_PVDZ.check("HNO", &basis);
    }

    /// Asserts that `molecule` in `basis` has the same RHF solution with each of `symmetries` as
    /// without symmetry.
    fn assert_same_solution(molecule: &Molecule, basis: &AoBasis, symmetries: impl IntoIterator<Item = Symmetry>) {
        let solve_with = |symmetry: Symmetry| {
            let (system, mut jk) = setup_with(molecule, basis, &symmetry);
            rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap()
        };
        let plain = solve_with(Symmetry::None);
        for symmetry in symmetries {
            let name = format!("{symmetry:?}");
            let result = solve_with(symmetry);
            assert_approx_eq!(abs => result.energy, plain.energy, 1e-10, "{name}");
            assert_approx_eq!(abs iter => result.orbitals.energies(), plain.orbitals.energies(), 1e-9, "{name}");
            assert_approx_eq!(abs mat => result.density.alpha(), plain.density.alpha(), 1e-8, "{name}");
        }
    }

    #[test]
    fn test_symmetry_changes_no_energy() {
        // N2 in general orientation, Cartesian: with D∞h, C∞v, a plane containing the axis and no
        // symmetry the same solution.
        let axis = [0.6, 0.48, 0.64];
        let atoms: Vec<(&str, [f64; 3])> = [-1.037, 1.037]
            .map(|t| ("N", std::array::from_fn(|k| 0.3 + t * axis[k])))
            .to_vec();
        let molecule = molecule(&atoms, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Cartesian);
        let Symmetry::Linear(linear) = Symmetry::detect(&molecule, &basis) else {
            panic!("N2 is linear");
        };
        assert!(linear.inversion_center().is_some());
        let plane = PlanarSymmetry::new(linear.origin(), linear.perpendicular());
        let symmetries = [
            Symmetry::Linear(linear.clone()),
            Symmetry::Linear(linear.without_inversion()),
            Symmetry::Planar(plane),
        ];
        assert_same_solution(&molecule, &basis, symmetries);
    }

    #[test]
    fn test_planar_symmetry_changes_no_energy() {
        // HNO in general orientation, Cartesian.
        let r = [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]];
        let atoms: Vec<(&str, [f64; 3])> = HNO_CC_PVDZ
            .atoms
            .iter()
            .map(|&(symbol, p)| {
                (
                    symbol,
                    std::array::from_fn(|i| 0.2 + (0..3).map(|k| r[i][k] * p[k]).sum::<f64>()),
                )
            })
            .collect();
        let molecule = molecule(&atoms, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Cartesian);
        let symmetry = Symmetry::detect(&molecule, &basis);
        assert!(matches!(symmetry, Symmetry::Planar(_)), "{symmetry:?}");
        assert_same_solution(&molecule, &basis, [symmetry]);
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
        let neighbour = qc_basis::test_utils::molecule(&atoms, 0, 1);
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
                occupation: Occupation::Aufbau,
                acceleration,
                damping: None,
                level_shift: None,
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
        let Err(HartreeFockError::NotConverged { commutator, .. }) = plain(&H2O_STRETCHED_STO_3G, Acceleration::None) else {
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

        let (c, orbital_energies) = (result.orbitals.coefficients(), result.orbitals.energies());
        assert_approx_eq!(abs mat => c.transpose() * s * c, Matrix::identity(7), 1e-13, "Cᵀ S C = 1");
        assert_approx_eq!(abs => result.density.total().elementwise_dot(s), 10.0, 1e-13, "tr(P S) = N");
        assert_approx_eq!(abs mat => alpha * s * alpha, alpha, 1e-13, "P^α S P^α = P^α");
        assert_approx_eq!(
            abs => result.energy - result.electronic_energy, molecule.nuclear_repulsion(), 1e-13, "nuclear repulsion"
        );

        // With F and J, K built anew: F C = S C ε, and E_el = Σ_i 2 ε_i − ½ tr(P (J[P] − ½ K[P])).
        let fock = fock_matrix(&system, &mut jk, &result.density);
        let energies = Matrix::from_fn(7, 7, |i, j| if i == j { orbital_energies[i] } else { 0.0 });
        assert_approx_eq!(abs mat => &fock * c, s * c * energies, 1e-8, "F C = S C ε");
        let repulsion = alpha.elementwise_dot(&(fock - system.core_hamiltonian()));
        let twice_occupied: f64 = orbital_energies[..5].iter().map(|energy| 2.0 * energy).sum();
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
        assert_eq!((result.n_dropped, result.orbitals.len()), (3, 7));
        assert_eq!(result.orbitals.coefficients().nrows(), 10);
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
        let Err(HartreeFockError::NotConverged {
            iterations: 3,
            energy_change,
            commutator,
            history,
        }) = limited(3)
        else {
            panic!("3 iterations are too few");
        };
        assert!(energy_change.is_finite() && energy_change > TIGHT.energy);
        assert!(commutator.is_finite() && commutator > TIGHT.commutator);
        assert_eq!(history.len(), 3);
        assert_eq!(history[2].energy_change.map(f64::abs), Some(energy_change));
        assert_eq!(history[2].commutator, commutator);

        let Err(HartreeFockError::NotConverged { energy_change, .. }) = limited(1) else {
            panic!("a single iteration has no energy change");
        };
        assert_eq!(energy_change, f64::INFINITY);

        // Exactly as many iterations as needed are enough, one less is not.
        let result = solve(&molecule, &basis, &TIGHT).unwrap();
        let needed = result.n_iterations;
        // The iterations don't depend on their limit, so the longer record starts with the shorter.
        assert_eq!(result.history[..3], history);
        assert_eq!(result.history.len(), needed);
        assert_eq!(result.history[0].energy_change, None);
        assert_eq!(result.history[needed - 1].energy, result.energy);
        for pair in result.history.windows(2) {
            let change = pair[1].energy_change.unwrap();
            assert_approx_eq!(abs => change, pair[1].energy - pair[0].energy, 1e-12);
        }
        // Only the last iteration meets both thresholds.
        let met = |step: &ScfIteration| {
            step.energy_change.is_some_and(|change| change.abs() < TIGHT.energy) && step.commutator < TIGHT.commutator
        };
        assert_eq!(result.history.iter().position(met), Some(needed - 1));

        assert_eq!(limited(needed).unwrap().n_iterations, needed);
        assert!(matches!(limited(needed - 1), Err(HartreeFockError::NotConverged { .. })));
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
            assert!(
                matches!(result, Err(HartreeFockError::NotConverged { .. })),
                "{convergence:?}"
            );
        }
    }

    #[test]
    fn test_unsuitable_systems() {
        let triplet = molecule(H2_STO_3G.atoms, 0, 3);
        let basis = ao_basis(&triplet, STO_3G, ShellKind::Spherical);
        let error = solve(&triplet, &basis, &TIGHT).unwrap_err();
        assert_eq!(error, HartreeFockError::NotSinglet { multiplicity: 3 });

        let (water, basis) = h2o_sto_3g();
        let one_shell = AoBasis::new(basis.shells()[..1].to_vec());
        let error = solve(&water, &one_shell, &TIGHT).unwrap_err();
        assert_eq!(
            error,
            HartreeFockError::BasisTooSmall {
                n_occupied: 5,
                n_orbitals: 1
            }
        );

        // The ground configuration of N2 with one σg orbital too few.
        let (n2, basis) = n2(2.074);
        let (system, mut jk) = setup(&n2, &basis);
        let settings = ScfSettings {
            occupation: per_symmetry(&system, &[("σg", 2), ("σu", 2), ("πu", 1)]),
            ..ScfSettings::new(TIGHT)
        };
        let error = rhf(&system, &mut jk, &settings).unwrap_err();
        assert_eq!(
            error,
            HartreeFockError::Occupation(OccupationError::WrongTotal { given: 6, required: 7 })
        );
    }

    #[test]
    fn test_fixed_configurations_vs_pyscf() {
        // Stretched N2 in its ground configuration and with the πu pair moved to πg, from both
        // guesses. With aufbau occupation, the core guess doesn't converge here in 100 iterations
        // (measured 2026-12-21).
        let (n2, basis) = n2(4.0);
        let (system, mut jk) = setup(&n2, &basis);
        let pi_g = [("σg", 3), ("σu", 2), ("πg", 1)];
        for (counts, energy, occupied) in [
            (
                N2_GROUND,
                N2_STRETCHED_GROUND,
                ["1πux", "1πuy", "1σg", "1σu", "2σg", "2σu", "3σg"],
            ),
            (pi_g, N2_STRETCHED_PI_G, ["1πgx", "1πgy", "1σg", "1σu", "2σg", "2σu", "3σg"]),
        ] {
            for guess in [Guess::Core, Guess::Sap] {
                let label = format!("{counts:?}, {guess:?}");
                let occupation = per_symmetry(&system, &counts);
                let settings = ScfSettings {
                    guess,
                    occupation: occupation.clone(),
                    ..ScfSettings::new(SUGGESTED)
                };
                let result = rhf(&system, &mut jk, &settings).unwrap();
                assert_approx_eq!(abs => result.energy, energy, PYSCF_TOLERANCE, "{label}");
                assert_eq!(result.occupation(), occupation, "{label}");
                let mut names: Vec<String> = result
                    .occupied
                    .iter()
                    .map(|&i| result.orbitals.labels()[i].to_string())
                    .collect();
                names.sort();
                assert_eq!(names, occupied, "{label}");
            }
        }
    }

    #[test]
    fn test_scan_keeps_configuration() {
        // From equilibrium outwards, each point starts from the density and occupation of the
        // previous one and stays in the ground configuration; the energy rises all the way. Along
        // this curve aufbau with the previous density stays there as well (measured 2026-12-21), so
        // this tests passing the occupation on.
        let mut previous: Option<RhfResult> = None;
        for r in [2.074, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0] {
            let (n2, basis) = n2(r);
            let (system, mut jk) = setup(&n2, &basis);
            let mut settings = ScfSettings::new(SUGGESTED);
            if let Some(previous) = &previous {
                settings.guess = Guess::Density(previous.density.clone());
                settings.occupation = previous.occupation();
            }
            let result = rhf(&system, &mut jk, &settings).unwrap();
            assert_eq!(result.occupation(), per_symmetry(&system, &N2_GROUND), "R = {r}");
            if r == 4.0 {
                assert_approx_eq!(abs => result.energy, N2_STRETCHED_GROUND, PYSCF_TOLERANCE);
            }
            if let Some(previous) = &previous {
                assert!(result.energy > previous.energy, "R = {r}: the energy falls");
            }
            previous = Some(result);
        }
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

    const LEVEL_SHIFT: LevelShift = LevelShift {
        shift: 0.5,
        active: Active::Always,
    };

    const DAMPING: Damping = Damping {
        factor: 0.5,
        active: Active::CommutatorAbove(1e-2),
    };

    #[test]
    fn test_aids_vs_pyscf() {
        // The aids change the path, not the solution: energies and orbital energies without shift.
        let water = ao_basis(&H2O_CC_PVDZ.molecule(), CC_PVDZ, ShellKind::Spherical);
        let nitrogen = ao_basis(&N2_CC_PVDZ.molecule(), CC_PVDZ_HCNO, ShellKind::Spherical);
        for (damping, level_shift) in [
            (Some(DAMPING), None),
            (None, Some(LEVEL_SHIFT)),
            (Some(DAMPING), Some(LEVEL_SHIFT)),
        ] {
            let settings = ScfSettings {
                damping,
                level_shift,
                ..ScfSettings::new(TIGHT)
            };
            let label = format!("{damping:?}, {level_shift:?}");
            H2O_CC_PVDZ.check_rhf_with(&format!("H2O, {label}"), &water, &settings);
            N2_CC_PVDZ.check_rhf_with(&format!("N2, {label}"), &nitrogen, &settings);
        }
    }

    #[test]
    fn test_damping_converges_plain_iterations() {
        // Plain iterations on stretched water oscillate; damped in every iteration they converge
        // (measured: 98 iterations; 90 with a level shift of 0.5 Eₕ in addition).
        let reference = &H2O_STRETCHED_STO_3G;
        let molecule = reference.molecule();
        let basis = ao_basis(&molecule, STO_3G, ShellKind::Spherical);
        let (system, mut jk) = setup(&molecule, &basis);
        let plain = ScfSettings {
            guess: Guess::Core,
            acceleration: Acceleration::None,
            ..ScfSettings::new(SUGGESTED)
        };
        let error = rhf(&system, &mut jk, &plain).unwrap_err();
        assert!(matches!(error, HartreeFockError::NotConverged { .. }), "{error}");
        let damped = ScfSettings {
            damping: Some(Damping {
                factor: 0.5,
                active: Active::Always,
            }),
            ..plain
        };
        let result = rhf(&system, &mut jk, &damped).unwrap();
        assert_approx_eq!(abs => result.energy, reference.energy, PYSCF_TOLERANCE);
    }
}
