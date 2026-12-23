//! Unrestricted Hartree–Fock for open shells.

use qc_jk::JkBuilder;
use qc_matrix::Matrix;
use qc_scf::{
    Density,
    FilledOrbitals,
    Occupation,
    OccupationError,
    Occupied,
    Orbitals,
    ScfIteration,
    ScfMethod,
    ScfSettings,
    ScfStep,
    ScfSystem,
    Spin,
    SpinOccupation,
    iterate,
};

use crate::HartreeFockError;
use crate::common::{
    check_system,
    coulomb_exchange,
};

/// The settings of [`uhf`], with an occupation for each spin.
pub type UhfSettings = ScfSettings<SpinOccupation>;

/// The orbitals of the electrons of one spin.
#[derive(Clone, Debug)]
pub struct SpinOrbitals {
    /// All orbitals, occupied or not.
    pub orbitals: Orbitals,
    /// The indices of the orbitals that hold an electron, in ascending energy.
    pub occupied: Vec<usize>,
}

impl SpinOrbitals {
    /// Returns the occupation per symmetry species, see [`Orbitals::occupation`].
    pub fn occupation(&self) -> Occupation {
        self.orbitals.occupation(&self.occupied)
    }
}

/// A converged unrestricted Hartree–Fock solution. Energies are in Eₕ.
#[derive(Clone, Debug)]
pub struct UhfResult {
    /// The total energy, including the nuclear repulsion.
    pub energy: f64,
    /// The energy of the electrons, without the nuclear repulsion.
    pub electronic_energy: f64,
    /// The orbitals of the spin-up electrons.
    ///
    /// The occupied ones give [`density`](Self::density) exactly. The orbitals are eigenfunctions
    /// of the Fock matrix that the iterations before the last gave, which agrees with the Fock
    /// matrix of `density` to the precision of the convergence. A level shift is removed from
    /// their energies (see [`Orbitals::remove_level_shift`]).
    pub alpha: SpinOrbitals,
    /// The orbitals of the spin-down electrons, as [`alpha`](Self::alpha).
    pub beta: SpinOrbitals,
    /// The density matrices.
    pub density: Density,
    /// The expectation value `⟨S²⟩` of the squared total spin, see [`Density::s_squared`].
    ///
    /// A state of definite spin `S` has `S(S + 1)`. The solution generally contains states of
    /// higher spin too, which makes it larger; the difference measures this spin contamination.
    pub s_squared: f64,
    /// The number of iterations.
    pub n_iterations: usize,
    /// Every iteration, in order. The last one has the energy of the result.
    pub history: Vec<ScfIteration>,
    /// How many combinations of basis functions were left out as linearly dependent. A change of
    /// this number between neighbouring geometries makes a small jump in the energy.
    pub n_dropped: usize,
}

impl UhfResult {
    /// Returns the occupation per symmetry species of the converged orbitals, to keep the next
    /// point of a scan in the same configuration (see [`Orbitals::occupation`]).
    pub fn occupation(&self) -> SpinOccupation {
        SpinOccupation {
            alpha: self.alpha.occupation(),
            beta: self.beta.occupation(),
        }
    }
}

/// Returns the unrestricted Hartree–Fock solution of `system`, in which the electrons of each spin
/// have their own orbitals.
///
/// Solves the Pople–Nesbet equations `F^σ C^σ = S C^σ ε^σ` for both spins `σ` by iteration (Szabo
/// and Ostlund, *Modern Quantum Chemistry*, section 3.8), see [`iterate`]. Every iteration fills
/// the orbitals chosen by [`ScfSettings::occupation`] and builds the Fock matrices
/// `F^σ = h + J[P] − K[P^σ]`.
///
/// Both spins start from the same orbitals, unless [`Guess::Density`](qc_scf::Guess::Density) has
/// different ones. With equally many electrons of each spin they then stay the same, and the
/// solution is that of [`rhf`](crate::rhf), even where one with different orbitals is lower, as for
/// stretched bonds.
///
/// In a linear molecule, a single electron or hole in a pair of `Λ > 0` orbitals (a Π state such as
/// the ground state of OH) has no cylindrical density, which its symmetry cannot describe.
/// `system` must then be created with a plane through the axis as its only symmetry, or none.
///
/// `jk` supplies the electron repulsion and must use the same basis as `system`. Every iteration is
/// logged at debug level.
///
/// # Errors
///
/// - [`HartreeFockError::BasisTooSmall`] if there are fewer orbitals than spin-up electrons.
/// - [`HartreeFockError::Scf`] if the iterations fail: [`ScfSettings::occupation`] doesn't fit the
///   orbitals, the thresholds of [`ScfSettings::convergence`] are not met in time, only one orbital
///   of a degenerate pair ends up occupied, or a Fock matrix cannot be extrapolated or
///   diagonalised.
///
/// # Panics
///
/// Panics if `jk` and `system` have different bases, or the density of
/// [`Guess::Density`](qc_scf::Guess::Density) and `system` different numbers of basis functions.
///
/// # Examples
///
/// ```
/// use qc_hartree_fock::{
///     UhfSettings,
///     uhf,
/// };
/// use qc_integral::EriTensor;
/// use qc_jk::InCoreJk;
/// use qc_molecule::{
///     Atom,
///     Element,
///     Molecule,
/// };
/// use qc_scf::{
///     Convergence,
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
/// // The H atom with one Gaussian, whose best exponent 8/(9π) gives the energy −4/(3π).
/// let pi = std::f64::consts::PI;
/// let hydrogen = Atom::new(Element::from_symbol("H").unwrap(), [0.0; 3]);
/// let molecule = Molecule::new(vec![hydrogen], 0, 2)?;
/// let shell = Shell::new(
///     [0.0; 3],
///     0,
///     ShellKind::Spherical,
///     vec![8.0 / (9.0 * pi)],
///     vec![1.0],
/// )?;
/// let basis = AoBasis::new(vec![shell]);
///
/// let symmetry = Symmetry::detect(&molecule, &basis);
/// let system = ScfSystem::new(&molecule, &basis, &symmetry, 1e-8)?;
/// let mut jk = InCoreJk::new(EriTensor::compute(
///     &basis,
///     1e-12,
///     &MemoryBudget::unlimited(),
/// )?);
/// let settings = UhfSettings::new(Convergence {
///     energy: 1e-10,
///     commutator: 1e-7,
///     max_iterations: 100,
/// });
/// let result = uhf(&system, &mut jk, &settings)?;
/// assert!((result.energy - (-4.0 / (3.0 * pi))).abs() < 1e-12);
/// assert!((result.s_squared - 0.75).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn uhf(system: &ScfSystem<'_>, jk: &mut dyn JkBuilder, settings: &UhfSettings) -> Result<UhfResult, HartreeFockError> {
    check_system(system, jk)?;
    let mut method = Unrestricted {
        system,
        jk,
        occupation: &settings.occupation,
    };
    let solution = iterate(system, &mut method, settings)?;
    let mut sets = solution
        .orbitals
        .into_iter()
        .zip(solution.occupied)
        .map(|(orbitals, occupied)| SpinOrbitals {
            orbitals,
            occupied: occupied.full,
        });
    let (Some(alpha), Some(beta)) = (sets.next(), sets.next()) else {
        unreachable!("unrestricted Hartree–Fock has two sets of orbitals");
    };
    Ok(UhfResult {
        energy: solution.energy,
        electronic_energy: solution.electronic_energy,
        alpha,
        beta,
        s_squared: solution.density.s_squared(system.overlap()),
        density: solution.density,
        n_iterations: solution.history.len(),
        history: solution.history,
        n_dropped: system.orthogonalization().n_dropped(),
    })
}

/// Returns the energy of the electrons in the determinant with `density`, in Eₕ.
pub(crate) fn electronic_energy(system: &ScfSystem<'_>, jk: &mut dyn JkBuilder, density: &Density) -> f64 {
    let mut method = Unrestricted {
        system,
        jk,
        // Only used to fill orbitals.
        occupation: &SpinOccupation::default(),
    };
    method.evaluate(density).electronic_energy
}

/// Unrestricted Hartree–Fock as an [`ScfMethod`]: the orbitals of spin up and of spin down, each
/// holding one electron.
struct Unrestricted<'a> {
    system: &'a ScfSystem<'a>,
    jk: &'a mut dyn JkBuilder,
    occupation: &'a SpinOccupation,
}

impl ScfMethod for Unrestricted<'_> {
    fn n_sets(&self) -> usize {
        2
    }

    fn occupy(&self, orbitals: &[Orbitals]) -> Result<Occupied, OccupationError> {
        let occupied = |spin, orbitals: &Orbitals, occupation, n| {
            orbitals.occupied(occupation, n).map_err(|error| OccupationError::Spin {
                spin,
                source: Box::new(error),
            })
        };
        let alpha = occupied(Spin::Alpha, &orbitals[0], &self.occupation.alpha, self.system.n_alpha())?;
        let beta = occupied(Spin::Beta, &orbitals[1], &self.occupation.beta, self.system.n_beta())?;
        let density = Density::open_shell(
            orbitals[0].coefficients_of(&alpha).as_ref(),
            orbitals[1].coefficients_of(&beta).as_ref(),
        );
        Ok(Occupied {
            orbitals: vec![FilledOrbitals::all_full(alpha), FilledOrbitals::all_full(beta)],
            density,
        })
    }

    fn evaluate(&mut self, density: &Density) -> ScfStep {
        let densities = [density.alpha(), density.beta()];
        let core = self.system.core_hamiltonian();
        let [(j_alpha, k_alpha), (j_beta, k_beta)] = coulomb_exchange(self.jk, densities);
        // J[P] = J[P^α] + J[P^β].
        let without_exchange = core.clone() + &j_alpha + &j_beta;
        let focks = vec![without_exchange.clone() - &k_alpha, without_exchange - &k_beta];
        let of_both = |energy: &dyn Fn(&Matrix, &Matrix) -> f64| -> f64 {
            densities
                .iter()
                .zip(&focks)
                .map(|(density, fock)| energy(density, fock))
                .sum()
        };
        ScfStep {
            electronic_energy: 0.5 * of_both(&|density, fock| density.elementwise_dot(core) + density.elementwise_dot(fock)),
            commutators: densities
                .iter()
                .zip(&focks)
                .map(|(density, fock)| self.system.commutator(fock, density))
                .collect(),
            focks,
        }
    }
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ,
        CC_PVDZ_HCNO,
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_molecule::Molecule;
    use qc_scf::{
        Active,
        Convergence,
        Damping,
        Guess,
        LevelShift,
        ScfError,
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

    use super::reference_values::{
        CH_CC_PVDZ,
        CH2_CC_PVDZ,
        H_CC_PVDZ,
        LI_CC_PVTZ,
        N_CC_PVDZ,
        O_CC_PVDZ,
        O2_CC_PVDZ,
        OH_CC_PVDZ,
    };
    use super::*;
    use crate::rhf;
    use crate::test_utils::{
        PYSCF_TOLERANCE,
        SUGGESTED,
        TIGHT,
        per_symmetry,
        setup,
        setup_with,
    };

    const CC_PVTZ_LI: &str = include_str!("../../../basis_files/cc-pvtz_li.json");

    /// Absolute tolerance for ⟨S²⟩ against PySCF. Its error is linear in that of the orbitals, and
    /// PySCF's gradient is converged to 1e-9.
    const S_SQUARED_TOLERANCE: f64 = 1e-8;

    /// A molecule with its energies and spin.
    pub(super) struct UhfReference {
        /// Symbols and positions in bohr.
        pub(super) atoms: &'static [(&'static str, [f64; 3])],
        pub(super) multiplicity: u32,
        pub(super) energy: f64,
        pub(super) s_squared: f64,
        pub(super) alpha_energies: &'static [f64],
        pub(super) beta_energies: &'static [f64],
    }

    impl UhfReference {
        fn system(&self, basis_json: &str) -> (Molecule, AoBasis) {
            let molecule = molecule(self.atoms, 0, self.multiplicity);
            let basis = ao_basis(&molecule, basis_json, ShellKind::Spherical);
            (molecule, basis)
        }

        fn check(&self, name: &str, result: &UhfResult) {
            assert_approx_eq!(abs => result.energy, self.energy, PYSCF_TOLERANCE, "{name} total energy");
            assert_approx_eq!(abs => result.s_squared, self.s_squared, S_SQUARED_TOLERANCE, "{name} ⟨S²⟩");
            for (spin, set, energies) in [
                ("α", &result.alpha, self.alpha_energies),
                ("β", &result.beta, self.beta_energies),
            ] {
                assert_approx_eq!(
                    abs iter => set.orbitals.energies(), energies, PYSCF_TOLERANCE, "{name} {spin} orbital energies"
                );
            }
        }
    }

    /// The plane x = 0 as the only symmetry of a molecule along z.
    fn plane() -> Symmetry {
        Symmetry::Planar(PlanarSymmetry::new([0.0; 3], [1.0, 0.0, 0.0]))
    }

    #[test]
    fn test_atoms_vs_pyscf() {
        for (name, reference, basis_json) in [
            ("H", &H_CC_PVDZ, CC_PVDZ_HCNO),
            ("Li", &LI_CC_PVTZ, CC_PVTZ_LI),
            ("N", &N_CC_PVDZ, CC_PVDZ_HCNO),
        ] {
            let (atom, basis) = reference.system(basis_json);
            let (system, mut jk) = setup(&atom, &basis);
            let result = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
            reference.check(name, &result);
        }
    }

    #[test]
    fn test_fixed_configuration_vs_pyscf() {
        // O with the fourth 2p electron in 2pz, which is σu; the three 2p orbitals start
        // degenerate.
        let (atom, basis) = O_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&atom, &basis);
        let occupation = SpinOccupation {
            alpha: per_symmetry(&system, &[("σg", 2), ("σu", 1), ("πu", 1)]),
            beta: per_symmetry(&system, &[("σg", 2), ("σu", 1)]),
        };
        for guess in [Guess::Core, Guess::Sap] {
            let settings = UhfSettings {
                guess,
                occupation: occupation.clone(),
                ..UhfSettings::new(TIGHT)
            };
            let result = uhf(&system, &mut jk, &settings).unwrap();
            O_CC_PVDZ.check("O", &result);
            assert_eq!(result.occupation(), occupation);
        }
    }

    #[test]
    fn test_triplets_vs_pyscf() {
        for (name, reference) in [("O2", &O2_CC_PVDZ), ("CH2", &CH2_CC_PVDZ)] {
            let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
            // With the full symmetry and without any.
            for symmetry in [Symmetry::detect(&molecule, &basis), Symmetry::None] {
                let (system, mut jk) = setup_with(&molecule, &basis, &symmetry);
                let result = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
                reference.check(&format!("{name}, {symmetry:?}"), &result);
            }
        }
        let (o2, basis) = O2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&o2, &basis);
        let result = uhf(&system, &mut jk, &UhfSettings::new(SUGGESTED)).unwrap();
        // … 1πu⁴ 1πg² with both πg electrons spin up.
        let expected = SpinOccupation {
            alpha: per_symmetry(&system, &[("σg", 3), ("σu", 2), ("πu", 1), ("πg", 1)]),
            beta: per_symmetry(&system, &[("σg", 3), ("σu", 2), ("πu", 1)]),
        };
        assert_eq!(result.occupation(), expected);
    }

    #[test]
    fn test_pi_states_vs_pyscf() {
        for (name, reference) in [("OH", &OH_CC_PVDZ), ("CH", &CH_CC_PVDZ)] {
            let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
            for symmetry in [plane(), Symmetry::None] {
                let (system, mut jk) = setup_with(&molecule, &basis, &symmetry);
                let result = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
                reference.check(&format!("{name}, {symmetry:?}"), &result);
            }
        }
    }

    #[test]
    fn test_half_filled_pair() {
        // The hole of OH and the electron of CH in the π pair, with the full linear symmetry.
        for reference in [&OH_CC_PVDZ, &CH_CC_PVDZ] {
            let (molecule, basis) = reference.system(CC_PVDZ_HCNO);
            let (system, mut jk) = setup(&molecule, &basis);
            let error = uhf(&system, &mut jk, &UhfSettings::new(SUGGESTED)).unwrap_err();
            let HartreeFockError::Scf(ScfError::HalfFilledPair { species, history }) = error else {
                panic!("{error}");
            };
            assert_eq!(species.to_string(), "π");
            assert!(!history.is_empty());
        }
    }

    #[test]
    fn test_hydrogen_basis_limit() {
        // Even-tempered s functions approach the exact energy −½ Eₕ from above.
        let hydrogen = molecule(&[("H", [0.0; 3])], 0, 2);
        let shells = (0..18).map(|k| {
            let exponent = 0.02 * 2.2_f64.powi(k);
            Shell::new([0.0; 3], 0, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap()
        });
        let basis: AoBasis = shells.collect();
        let (system, mut jk) = setup(&hydrogen, &basis);
        let result = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
        assert!((0.0..1e-6).contains(&(result.energy + 0.5)), "{}", result.energy);
        assert_approx_eq!(abs => result.s_squared, 0.75, 1e-12);
        // The electron doesn't repel itself: Coulomb and exchange energy cancel, and its orbital in
        // the Fock matrix of its density is that of the core Hamiltonian.
        let core = Orbitals::of(&system, system.core_hamiltonian()).unwrap();
        assert_approx_eq!(abs => result.electronic_energy, core.energies()[0], 1e-11);
        let [(j, k)] = coulomb_exchange(&mut jk, [result.density.alpha()]);
        let fock = system.core_hamiltonian().clone() + &j - &k;
        let orbitals = Orbitals::of(&system, &fock).unwrap();
        assert_approx_eq!(abs => orbitals.energies()[0], core.energies()[0], 1e-10);
    }

    #[test]
    fn test_singlet_is_rhf() {
        let atoms = [
            ("O", [0.0, -0.1432, 0.0]),
            ("H", [1.638, 1.1365, 0.0]),
            ("H", [-1.638, 1.1365, 0.0]),
        ];
        let water = molecule(&atoms, 0, 1);
        let basis = ao_basis(&water, CC_PVDZ, ShellKind::Cartesian);
        let (system, mut jk) = setup(&water, &basis);
        let restricted = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
        let result = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
        assert_approx_eq!(abs => result.energy, restricted.energy, 1e-11);
        assert_approx_eq!(abs => result.s_squared, 0.0, 1e-12);
        for set in [&result.alpha, &result.beta] {
            assert_eq!(set.occupied, restricted.occupied);
            assert_approx_eq!(abs iter => set.orbitals.energies(), restricted.orbitals.energies(), 1e-9);
        }
        assert_approx_eq!(abs mat => result.density.total(), restricted.density.total(), 1e-9);
    }

    #[test]
    fn test_solution_identities() {
        let (ch2, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&ch2, &basis);
        let result = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
        let s = system.overlap();
        let densities = [result.density.alpha(), result.density.beta()];
        // Fock matrices built anew.
        let [(j_alpha, k_alpha), (j_beta, k_beta)] = coulomb_exchange(&mut jk, densities);
        let mut energy_sum = 0.0;
        for (name, set, p, k, n) in [
            ("α", &result.alpha, densities[0], &k_alpha, 5),
            ("β", &result.beta, densities[1], &k_beta, 3),
        ] {
            assert_approx_eq!(abs => p.elementwise_dot(s), n as f64, 1e-12, "tr(P S) = N, {name}");
            assert_approx_eq!(abs mat => p * s * p, p, 1e-12, "P S P = P, {name}");
            let (c, energies) = (set.orbitals.coefficients(), set.orbitals.energies());
            let fock = system.core_hamiltonian().clone() + &j_alpha + &j_beta - k;
            let diagonal = Matrix::from_fn(c.ncols(), c.ncols(), |i, j| if i == j { energies[i] } else { 0.0 });
            assert_approx_eq!(abs mat => &fock * c, s * c * diagonal, 1e-8, "F C = S C ε, {name}");
            // E = ½ Σ_σ (Σ_i ε_i^σ + tr(P^σ h)).
            energy_sum += set.occupied.iter().map(|&i| energies[i]).sum::<f64>();
            energy_sum += p.elementwise_dot(system.core_hamiltonian());
        }
        assert_approx_eq!(abs => result.electronic_energy, 0.5 * energy_sum, 1e-8, "orbital energy sum");
        assert_approx_eq!(abs => result.energy - result.electronic_energy, ch2.nuclear_repulsion(), 1e-12);
        assert_eq!(result.history.len(), result.n_iterations);
        assert_eq!(result.history[result.n_iterations - 1].energy, result.energy);
    }

    #[test]
    fn test_aids_vs_pyscf() {
        // The aids change the path, not the solution: energies and orbital energies without shift.
        let (o2, basis) = O2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&o2, &basis);
        let settings = UhfSettings {
            damping: Some(Damping {
                factor: 0.5,
                active: Active::CommutatorAbove(1e-2),
            }),
            level_shift: Some(LevelShift {
                shift: 0.5,
                active: Active::Always,
            }),
            ..UhfSettings::new(TIGHT)
        };
        O2_CC_PVDZ.check("O2", &uhf(&system, &mut jk, &settings).unwrap());
    }

    #[test]
    fn test_density_guess() {
        let (ch2, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&ch2, &basis);
        let converged = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
        let settings = UhfSettings {
            guess: Guess::Density(converged.density.clone()),
            occupation: converged.occupation(),
            ..UhfSettings::new(SUGGESTED)
        };
        // The second iteration is needed for an energy change.
        let restarted = uhf(&system, &mut jk, &settings).unwrap();
        assert_eq!(restarted.n_iterations, 2);
        assert_approx_eq!(abs => restarted.energy, CH2_CC_PVDZ.energy, PYSCF_TOLERANCE);
    }

    #[test]
    fn test_broken_symmetry_is_lower() {
        // H2 at 5 bohr: from equal orbitals of both spins the RHF solution, from one electron on
        // each atom a lower one, near two H atoms and half singlet, half triplet.
        let atoms = [("H", [0.0; 3]), ("H", [0.0, 0.0, 5.0])];
        let h2 = molecule(&atoms, 0, 1);
        let basis = ao_basis(&h2, STO_3G, ShellKind::Spherical);
        let (system, mut jk) = setup_with(&h2, &basis, &Symmetry::None);
        let restricted = rhf(&system, &mut jk, &ScfSettings::new(TIGHT)).unwrap();
        let symmetric = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap();
        assert_approx_eq!(abs => symmetric.energy, restricted.energy, 1e-10);

        let on_atom = |atom: usize| Matrix::from_fn(2, 1, |mu, _| if mu == atom { 1.0 } else { 0.0 });
        let settings = UhfSettings {
            guess: Guess::Density(Density::open_shell(on_atom(0).as_ref(), on_atom(1).as_ref())),
            ..UhfSettings::new(TIGHT)
        };
        let broken = uhf(&system, &mut jk, &settings).unwrap();
        let hydrogen = molecule(&atoms[..1], 0, 2);
        let atom_basis = ao_basis(&hydrogen, STO_3G, ShellKind::Spherical);
        let (atom_system, mut atom_jk) = setup(&hydrogen, &atom_basis);
        let atom = uhf(&atom_system, &mut atom_jk, &UhfSettings::new(TIGHT)).unwrap();
        assert!(broken.energy < restricted.energy - 0.1);
        assert_approx_eq!(abs => broken.energy, 2.0 * atom.energy, 1e-3);
        assert!((0.95..1.0).contains(&broken.s_squared), "{}", broken.s_squared);
    }

    #[test]
    fn test_errors() {
        let (ch2, basis) = CH2_CC_PVDZ.system(CC_PVDZ_HCNO);
        let (system, mut jk) = setup(&ch2, &basis);
        // Three spin-down electrons, but the occupation has four.
        let settings = UhfSettings {
            occupation: SpinOccupation {
                alpha: Occupation::Aufbau,
                beta: per_symmetry(&system, &[("a′", 4)]),
            },
            ..UhfSettings::new(TIGHT)
        };
        let error = uhf(&system, &mut jk, &settings).unwrap_err();
        let wrong_total = OccupationError::WrongTotal { given: 4, required: 3 };
        let expected = OccupationError::Spin {
            spin: Spin::Beta,
            source: Box::new(wrong_total),
        };
        assert_eq!(error, HartreeFockError::Scf(expected.into()));

        let limited = UhfSettings::new(Convergence {
            max_iterations: 2,
            ..TIGHT
        });
        let error = uhf(&system, &mut jk, &limited).unwrap_err();
        assert!(matches!(
            error,
            HartreeFockError::Scf(ScfError::NotConverged { iterations: 2, .. })
        ));

        let one_shell = AoBasis::new(basis.shells()[..1].to_vec());
        let (system, mut jk) = setup_with(&ch2, &one_shell, &Symmetry::None);
        let error = uhf(&system, &mut jk, &UhfSettings::new(TIGHT)).unwrap_err();
        assert_eq!(
            error,
            HartreeFockError::BasisTooSmall {
                n_occupied: 5,
                n_orbitals: 1
            }
        );
    }
}
