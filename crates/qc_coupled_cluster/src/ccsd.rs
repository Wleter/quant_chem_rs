//! CCSD correlation energies.

use log::debug;
use qc_hartree_fock::{
    RhfResult,
    UhfResult,
};
use qc_integral::EriTensor;
use qc_orbital_integrals::{
    CorrelatedOrbitals,
    FrozenCore,
};
use qc_utils::memory::{
    MemoryBudget,
    MemoryError,
};
use thiserror::Error;

use crate::equations::CcsdEquations;

/// When the CCSD iterations stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcsdSettings {
    /// The norm of the change of all amplitudes between two iterations must be below this. Each
    /// distinct amplitude counts once: `√(Σ_ia (Δt_i^a)² + Σ_{i<j, a<b} (Δt_ij^ab)²)` over the spin
    /// orbitals.
    pub amplitudes: f64,
    /// The energy change between two iterations must be below this, in Eₕ.
    pub energy: f64,
    /// The largest number of iterations.
    pub max_iterations: usize,
}

/// A solution of the CCSD equations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CcsdResult {
    /// The correlation energy in Eₕ, to be added to the Hartree–Fock energy.
    pub correlation_energy: f64,
    /// The number of iterations.
    pub n_iterations: usize,
}

/// Error returned if a CCSD energy cannot be computed.
#[derive(Debug, Error)]
pub enum CcsdError {
    /// The iterations didn't meet the thresholds of the [`CcsdSettings`].
    #[error(
        "CCSD not converged after {iterations} iterations: last energy change {energy_change:e} Eₕ, \
         change of the amplitudes {amplitude_change:e}"
    )]
    NotConverged {
        /// The number of iterations, fewer than allowed if the energy was no longer finite.
        iterations: usize,
        /// The absolute energy difference of the last two iterations in Eₕ, infinite if there was
        /// none.
        energy_change: f64,
        /// The norm of the last change of the amplitudes, infinite if there was none.
        amplitude_change: f64,
    },
    /// The integrals and amplitudes don't fit in the memory budget.
    #[error(transparent)]
    Memory(#[from] MemoryError),
}

/// Returns the CCSD correlation energy of the restricted Hartree–Fock solution `reference`, with
/// all electrons correlated.
///
/// `eri` must have the integrals over the basis functions of `reference`, normally those of its
/// Hartree–Fock calculation.
///
/// # Method
///
/// The equations of Stanton, Gauss, Watts and Bartlett (<https://doi.org/10.1063/1.460620>) are
/// iterated from the amplitudes of MP2 until the changes of the energy and of the amplitudes are
/// below the thresholds of `settings`. Every iteration is logged at debug level. An iteration takes
/// of the order of `n_occ² n_empty⁴` operations.
///
/// The amplitudes are those of spin orbitals, of which only the combinations of spins `αα` and `αβ`
/// are computed, because the others are equal.
///
/// # Accuracy
///
/// The energy is linear in the errors of the amplitudes and of the orbitals, so `reference` has to
/// be converged to a smaller commutator than the Hartree–Fock energy alone needs. For two electrons
/// CCSD is exact in the given basis.
///
/// The iterations can diverge if occupied and empty orbitals are close in energy, as in stretched
/// bonds.
///
/// # Memory
///
/// All tensors are reserved from `budget`. The largest are the integrals over four empty orbitals,
/// `2 n_empty⁴` numbers, and half as many more while they are computed.
///
/// # Errors
///
/// - [`CcsdError::NotConverged`] if the thresholds are not met within
///   [`CcsdSettings::max_iterations`], or if the iterations diverge.
/// - [`CcsdError::Memory`] if the tensors don't fit in the budget.
///
/// # Panics
///
/// Panics if `eri` and `reference` have different numbers of basis functions.
///
/// # Examples
///
/// ```
/// use qc_coupled_cluster::{
///     CcsdSettings,
///     rhf_ccsd,
/// };
/// # use qc_hartree_fock::rhf;
/// # use qc_integral::EriTensor;
/// # use qc_jk::InCoreJk;
/// # use qc_molecule::{
/// #     Atom,
/// #     Element,
/// #     Molecule,
/// # };
/// # use qc_operator::CorePotentials;
/// # use qc_scf::{
/// #     Convergence,
/// #     ScfSettings,
/// #     ScfSystem,
/// # };
/// # use qc_shell::{
/// #     AoBasis,
/// #     Shell,
/// #     ShellKind,
/// # };
/// # use qc_symmetry::Symmetry;
/// # use qc_utils::memory::MemoryBudget;
/// #
/// # let positions = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
/// # let hydrogen = Element::from_symbol("H").unwrap();
/// # let molecule = Molecule::new(positions.map(|r| Atom::new(hydrogen, r)).to_vec(), 0, 1)?;
/// # let mut shells = Vec::new();
/// # for position in positions {
/// #     let exponents = vec![3.42525091, 0.62391373, 0.1688554];
/// #     let coefficients = vec![0.15432897, 0.53532814, 0.44463454];
/// #     shells.push(Shell::new(position, 0, ShellKind::Spherical, exponents, coefficients)?);
/// # }
/// # let basis = AoBasis::new(shells);
/// # let symmetry = Symmetry::detect(&molecule, &basis);
/// # let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8)?;
/// # let budget = MemoryBudget::unlimited();
/// # let mut jk = InCoreJk::new(EriTensor::compute(&basis, 1e-12, &budget)?);
/// # let convergence = Convergence {
/// #     energy: 1e-10,
/// #     commutator: 1e-9,
/// #     max_iterations: 100,
/// # };
/// // H2 in STO-3G with a bond length of 1.4 bohr.
/// let reference = rhf(&system, &mut jk, &ScfSettings::new(convergence))?;
/// let settings = CcsdSettings {
///     amplitudes: 1e-7,
///     energy: 1e-9,
///     max_iterations: 100,
/// };
/// let ccsd = rhf_ccsd(&reference, jk.eri(), &settings, &budget)?;
///
/// // Szabo and Ostlund, section 4.1, have −0.0206 for the exact correlation energy.
/// assert!((ccsd.correlation_energy - (-0.0206)).abs() < 1e-4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn rhf_ccsd(
    reference: &RhfResult,
    eri: &EriTensor<'_>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
) -> Result<CcsdResult, CcsdError> {
    let orbitals = CorrelatedOrbitals::new(&reference.orbitals, &reference.occupied, &FrozenCore::none())
        .expect("there is no core to separate");
    solve(&CcsdEquations::restricted(&orbitals, eri, budget)?, settings, budget)
}

/// Returns the CCSD correlation energy of the unrestricted Hartree–Fock solution `reference`, with
/// all electrons correlated.
///
/// `eri` must have the integrals over the basis functions of `reference`. The method and its
/// accuracy are those of [`rhf_ccsd`], with separate amplitudes for the combinations of spins `αα`,
/// `αβ` and `ββ`. An iteration takes about twice as long as for a closed shell of the same size.
///
/// # Memory
///
/// As for [`rhf_ccsd`], but the integrals over four empty orbitals are `3 n_empty⁴` numbers, and a
/// third as many more while they are computed.
///
/// # Errors
///
/// - [`CcsdError::NotConverged`] if the thresholds are not met within
///   [`CcsdSettings::max_iterations`], or if the iterations diverge.
/// - [`CcsdError::Memory`] if the tensors don't fit in the budget.
///
/// # Panics
///
/// Panics if `eri` and `reference` have different numbers of basis functions.
pub fn uhf_ccsd(
    reference: &UhfResult,
    eri: &EriTensor<'_>,
    settings: &CcsdSettings,
    budget: &MemoryBudget,
) -> Result<CcsdResult, CcsdError> {
    let [alpha, beta] = [&reference.alpha, &reference.beta].map(|set| {
        CorrelatedOrbitals::new(&set.orbitals, &set.occupied, &FrozenCore::none()).expect("there is no core to separate")
    });
    solve(&CcsdEquations::unrestricted(&alpha, &beta, eri, budget)?, settings, budget)
}

/// Iterates `equations` from the amplitudes of first-order perturbation theory.
fn solve(equations: &CcsdEquations<'_>, settings: &CcsdSettings, budget: &MemoryBudget) -> Result<CcsdResult, CcsdError> {
    let mut amplitudes = equations.first_order_amplitudes()?;
    let mut energy = equations.energy(&amplitudes)?;
    debug!("CCSD: MP2 correlation energy {energy:.10} Eₕ");
    let (mut iterations, mut energy_change, mut amplitude_change) = (0, f64::INFINITY, f64::INFINITY);
    while iterations < settings.max_iterations && energy.is_finite() {
        iterations += 1;
        let updated = equations.updated(&amplitudes)?;
        let previous = std::mem::replace(&mut amplitudes, updated);
        amplitude_change = previous.distance(&amplitudes, budget)?;
        let previous_energy = std::mem::replace(&mut energy, equations.energy(&amplitudes)?);
        energy_change = (energy - previous_energy).abs();
        debug!(
            "CCSD iteration {iterations}: correlation energy {energy:.10} Eₕ, change {energy_change:.1e} Eₕ, \
             amplitudes {amplitude_change:.1e}"
        );
        if energy_change < settings.energy && amplitude_change < settings.amplitudes {
            return Ok(CcsdResult {
                correlation_energy: energy,
                n_iterations: iterations,
            });
        }
    }
    Err(CcsdError::NotConverged {
        iterations,
        energy_change,
        amplitude_change,
    })
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ,
        ao_basis,
        molecule,
    };
    use qc_hartree_fock::{
        UhfSettings,
        rhf,
        uhf,
    };
    use qc_jk::InCoreJk;
    use qc_mp2::{
        rhf_mp2,
        uhf_mp2,
    };
    use qc_operator::CorePotentials;
    use qc_scf::{
        Convergence,
        ScfSettings,
        ScfSystem,
    };
    use qc_shell::ShellKind;
    use qc_symmetry::Symmetry;
    use qc_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_first_amplitudes_give_mp2_energy() {
        let budget = MemoryBudget::unlimited();
        let convergence = Convergence {
            energy: 1e-9,
            commutator: 1e-7,
            max_iterations: 100,
        };
        for multiplicity in [1, 2] {
            // OH⁻ and OH.
            let hydroxyl = [("O", [0.0; 3]), ("H", [0.0, 0.0, 1.8324])];
            let molecule = molecule(&hydroxyl, multiplicity as i32 - 2, multiplicity);
            let basis = ao_basis(&molecule, CC_PVDZ, ShellKind::Spherical);
            let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &Symmetry::None, 1e-8).unwrap();
            let mut jk = InCoreJk::new(EriTensor::compute(&basis, 0.0, &budget).unwrap());
            let none = FrozenCore::none();
            let first_energy = |equations: CcsdEquations<'_>| {
                let amplitudes = equations.first_order_amplitudes().unwrap();
                equations.energy(&amplitudes).unwrap()
            };
            let (computed, expected) = if multiplicity == 1 {
                let reference = rhf(&system, &mut jk, &ScfSettings::new(convergence)).unwrap();
                let orbitals = CorrelatedOrbitals::new(&reference.orbitals, &reference.occupied, &none).unwrap();
                let equations = CcsdEquations::restricted(&orbitals, jk.eri(), &budget).unwrap();
                (
                    first_energy(equations),
                    rhf_mp2(&reference, &none, jk.eri(), &budget).unwrap(),
                )
            } else {
                let reference = uhf(&system, &mut jk, &UhfSettings::new(convergence)).unwrap();
                let [alpha, beta] = [&reference.alpha, &reference.beta]
                    .map(|set| CorrelatedOrbitals::new(&set.orbitals, &set.occupied, &none).unwrap());
                let equations = CcsdEquations::unrestricted(&alpha, &beta, jk.eri(), &budget).unwrap();
                (
                    first_energy(equations),
                    uhf_mp2(&reference, &none, jk.eri(), &budget).unwrap(),
                )
            };
            assert_approx_eq!(abs => computed, expected.total(), 1e-13, "multiplicity {multiplicity}");
        }
    }
}
