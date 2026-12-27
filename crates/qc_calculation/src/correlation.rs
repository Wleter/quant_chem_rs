//! The correlation energy that is added to a Hartree–Fock energy: its section of the input file,
//! its computation, and what the output says about it.

use std::collections::BTreeMap;
use std::error::Error;

use log::info;
use qc_hartree_fock::{
    RhfResult,
    RohfResult,
    UhfResult,
};
use qc_molecule::Element;
use qc_mp2::{
    Mp2Energy,
    rhf_mp2,
    rohf_mp2,
    uhf_mp2,
};
use qc_orbital_integrals::{
    CoreSelection,
    CoreSeparation,
    FrozenCore,
    FrozenCoreError,
};
use qc_scf::ScfSystem;
use qc_utils::input::choice_by_type;
use qc_utils::memory::MemoryBudget;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};

use crate::Energies;
use crate::integrals::ComputedIntegrals;

/// The `correlation` section of an input file: how the correlation energy is computed from the
/// solution of the Hartree–Fock `method`.
///
/// ```json5
/// correlation: {
///   method: "mp2",
///   frozen_core: "none",           // or "standard", or orbitals per element: { O: 1 }
///   core_separation: "canonical",  // or "rotated"
/// }
/// ```
///
/// The error of the correlation energy is proportional to the commutator that is left in the SCF
/// iterations, while that of the Hartree–Fock energy is proportional to its square. With the
/// default `scf.convergence.commutator` of 1e-7 Eₕ, the MP2 energies of small molecules (H2O, N2,
/// O2, Li2, He–H2) are converged to 1e-8 Eₕ, 0.002 cm⁻¹.
///
/// Correlation energies need basis sets made for them, such as the correlation-consistent ones.
/// With `integrals`, a Cholesky decomposition with the threshold `1e-6` is accurate enough for weak
/// interactions; auxiliary basis sets for Coulomb and exchange matrices ("JK-fit") are not made for
/// correlation energies.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CorrelationInput {
    /// The method for the correlation energy.
    pub method: CorrelationMethod,
    /// Which core orbitals are left out of the correlation energy.
    #[serde(default)]
    pub frozen_core: FrozenCoreInput,
    /// How the frozen core is separated from the other occupied orbitals.
    #[serde(default)]
    pub core_separation: CoreSeparation,
}

/// The `method` entry of the `correlation` section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CorrelationMethod {
    /// Second-order Møller–Plesset perturbation theory. It needs a gap between the occupied and the
    /// empty orbitals, so its energy is wrong for stretched bonds.
    ///
    /// Of the several definitions for a solution of `"rohf"`, this is RMP2 (Knowles et al.,
    /// Chem. Phys. Lett. 186, 130 (1991)), with separate orbitals for each spin and single
    /// excitations.
    Mp2,
}

/// The `frozen_core` entry of the `correlation` section: `"none"`, `"standard"` or the number of
/// orbitals for each atom of an element, such as `{ Rb: 4, He: 0 }`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(transform = choice_by_type)]
pub enum FrozenCoreInput {
    /// No orbitals: all electrons are correlated.
    #[default]
    None,
    /// The shells of the previous noble gas, except that alkali and alkaline-earth atoms keep the
    /// outermost s and p shells of these correlated: none for Li and Be, 1s for B to Mg, 1s2s2p for
    /// Al to Ca, 1s2s2p3s3p for Sc to Kr, and also 3d for Rb and Sr. Shells that an effective core
    /// potential replaces are left out.
    Standard,
    /// The number of orbitals of lowest energy for each atom of an element, not counting those that
    /// an effective core potential replaces. It must fill whole shells. Atoms of elements that are
    /// not listed have no frozen orbitals.
    #[serde(untagged)]
    PerElement(BTreeMap<Element, usize>),
}

/// The correlation energy of a calculation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CorrelationSummary {
    /// The method.
    pub method: CorrelationMethod,
    /// The number of frozen orbitals, each with one electron of each spin.
    pub n_frozen_orbitals: usize,
    /// The contribution of the pairs of electrons with equal spins, of both spins together.
    pub same_spin: f64,
    /// The contribution of the pairs of electrons with opposite spins.
    pub opposite_spin: f64,
    /// The contribution of excitations of single electrons, which only solutions of `"rohf"` have;
    /// absent for the other methods.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub singles: Option<f64>,
}

/// A Hartree–Fock solution from which a correlation energy can be computed.
#[derive(Debug)]
pub(crate) enum Reference {
    Rhf(RhfResult),
    Uhf(UhfResult),
    Rohf(RohfResult),
}

impl CorrelationMethod {
    /// Returns what is computed, for the log.
    pub(crate) fn description(self) -> &'static str {
        match self {
            Self::Mp2 => "MP2 correlation energy",
        }
    }
}

impl FrozenCoreInput {
    /// Returns the orbitals of the atoms that this entry chooses.
    pub(crate) fn selection(&self) -> CoreSelection {
        match self {
            Self::None => CoreSelection::None,
            Self::Standard => CoreSelection::Standard,
            Self::PerElement(numbers) => CoreSelection::PerElement(numbers.clone()),
        }
    }
}

impl CorrelationInput {
    /// Computes the frozen core of the molecule of `system`, and logs its size beside that of the
    /// standard core.
    pub(crate) fn frozen_core(&self, system: &ScfSystem<'_>, budget: &MemoryBudget) -> Result<FrozenCore, FrozenCoreError> {
        let core = FrozenCore::new(system, &self.frozen_core.selection(), self.core_separation, budget)?;
        let n_frozen = core.n_orbitals();
        // Unknown for some effective core potentials, which matters only if this core is asked for.
        match CoreSelection::Standard.n_orbitals(system.atoms()) {
            Ok(n_standard) => info!("{n_frozen} orbitals frozen (the standard frozen core has {n_standard})"),
            Err(_) => info!("{n_frozen} orbitals frozen"),
        }
        Ok(core)
    }

    /// Computes the correlation energy of `reference`, a solution of `system`, from the `integrals`
    /// over the basis functions, within the memory `budget`.
    pub(crate) fn energy(
        &self,
        reference: &Reference,
        core: &FrozenCore,
        system: &ScfSystem<'_>,
        integrals: &mut ComputedIntegrals<'_>,
        budget: &MemoryBudget,
    ) -> Result<CorrelationSummary, Box<dyn Error>> {
        let energy = match (self.method, reference) {
            (CorrelationMethod::Mp2, Reference::Rhf(result)) => rhf_mp2(result, core, integrals.eri(), budget)?,
            (CorrelationMethod::Mp2, Reference::Uhf(result)) => uhf_mp2(result, core, integrals.eri(), budget)?,
            (CorrelationMethod::Mp2, Reference::Rohf(result)) => {
                let orbitals = result.semicanonical(system, integrals.jk())?;
                rohf_mp2(&orbitals, core, integrals.eri(), budget)?
            }
        };
        let Mp2Energy {
            same_spin,
            opposite_spin,
            singles,
        } = finite(energy)?;
        Ok(CorrelationSummary {
            method: self.method,
            n_frozen_orbitals: core.n_orbitals(),
            same_spin,
            opposite_spin,
            singles: matches!(reference, Reference::Rohf(_)).then_some(singles),
        })
    }
}

/// Returns `energy`, or an error if it is not finite, which an output file can't represent.
fn finite(energy: Mp2Energy) -> Result<Mp2Energy, &'static str> {
    if energy.total().is_finite() {
        Ok(energy)
    } else {
        Err("the MP2 energy is infinite, because an occupied and an empty orbital have the same energy")
    }
}

impl CorrelationSummary {
    /// Returns the energies of a calculation whose Hartree–Fock solution has the energies
    /// `hartree_fock`.
    pub(crate) fn added_to(&self, hartree_fock: Energies) -> Energies {
        let correlation = self.same_spin + self.opposite_spin + self.singles.unwrap_or(0.0);
        Energies {
            total: hartree_fock.total + correlation,
            electronic: hartree_fock.electronic + correlation,
            hartree_fock: Some(hartree_fock.total),
            correlation: Some(correlation),
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::input::deserialize_validated;
    use serde_json::json;

    use super::*;

    #[test]
    fn test_frozen_core_forms() {
        let helium = Element::from_symbol("He").unwrap();
        let rubidium = Element::from_symbol("Rb").unwrap();
        for (value, expected) in [
            (json!("none"), FrozenCoreInput::None),
            (json!("standard"), FrozenCoreInput::Standard),
            (
                json!({ "Rb": 4, "He": 0 }),
                FrozenCoreInput::PerElement([(rubidium, 4), (helium, 0)].into()),
            ),
        ] {
            let input: FrozenCoreInput = deserialize_validated(value.clone()).unwrap();
            assert_eq!(input, expected);
            assert_eq!(serde_json::to_value(input).unwrap(), value);
        }
    }

    #[test]
    fn test_infinite_energy() {
        let energy = |opposite_spin| Mp2Energy {
            same_spin: -0.1,
            opposite_spin,
            singles: 0.0,
        };
        assert_eq!(finite(energy(-0.2)), Ok(energy(-0.2)));
        assert!(finite(energy(f64::NEG_INFINITY)).is_err());
        assert!(finite(energy(f64::NAN)).is_err());
    }
}
