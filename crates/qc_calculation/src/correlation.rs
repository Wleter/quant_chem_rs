//! The correlation energy that is added to a Hartree–Fock energy: its section of the input file,
//! its computation, and what the output says about it.

use std::collections::BTreeMap;
use std::error::Error;
use std::time::Duration;

use log::info;
use qc_coupled_cluster::{
    CcsdConvergence,
    CcsdResult,
    CcsdSettings,
    CcsdTResult,
    rhf_ccsd,
    rhf_ccsd_t,
    rohf_ccsd,
    rohf_ccsd_t,
    rohf_rccsd,
    rohf_rccsd_t,
    uhf_ccsd,
    uhf_ccsd_t,
};
use qc_hartree_fock::{
    RhfResult,
    RohfResult,
    UhfResult,
};
use qc_molecule::{
    Element,
    Molecule,
};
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
use qc_utils::input::{
    choice_by_type,
    positive_quantity,
};
use qc_utils::memory::MemoryBudget;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::Energy;
use unit_systems::{
    UnitError,
    units_converter,
};

use crate::input::{
    MethodInput,
    StageThreads,
};
use crate::integrals::ComputedIntegrals;

/// The `correlation` section of an input file: how the correlation energy is computed from the
/// solution of the Hartree–Fock `method`.
///
/// ```json5
/// correlation: {
///   method: "ccsd",                // or "mp2", or "ccsd(t)"
///   frozen_core: "none",           // or "standard", or orbitals per element: { O: 1 }
///   core_separation: "canonical",  // or "rotated"
///   // Only for "ccsd" and "ccsd(t)":
///   convergence: {
///     amplitudes: 1e-7,
///     energy: [1e-9, "Hartree"],
///     max_iterations: 100,
///   },
///   diis_history: 8,
///   variant: "rohf_uccsd",         // or "rohf_rccsd"; only for the Hartree–Fock method "rohf"
/// }
/// ```
///
/// The error of the correlation energy is proportional to the commutator that is left in the SCF
/// iterations, while that of the Hartree–Fock energy is proportional to its square. With the
/// default `scf.convergence.commutator` of 1e-7 Eₕ, the MP2 energies of small molecules (H2O, N2,
/// O2, Li2, He–H2) are converged to 1e-8 Eₕ, 0.002 cm⁻¹. With the default
/// `convergence` too, the CCSD energies of He–H2 and H–H2 are converged to 5e-9 Eₕ. The correction
/// (T) adds less than 1e-9 Eₕ to the error.
///
/// Correlation energies need basis sets made for them, such as the correlation-consistent ones.
/// With `integrals`, a Cholesky decomposition with the threshold `1e-6` is accurate enough for weak
/// interactions; auxiliary basis sets for Coulomb and exchange matrices ("JK-fit") are not made for
/// correlation energies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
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
    /// Only with `method: "ccsd"` or `"ccsd(t)"`: when the iterations stop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "CcsdConvergenceInput")]
    pub convergence: Option<CcsdConvergenceInput>,
    /// Only with `method: "ccsd"` or `"ccsd(t)"`: the largest number of iterations whose amplitudes
    /// DIIS combines to converge faster, by default 8. With 0 or 1 there is no DIIS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "usize")]
    pub diis_history: Option<usize>,
    /// Only with `method: "ccsd"` or `"ccsd(t)"` for the Hartree–Fock method `"rohf"`: which of the
    /// two variants of CCSD is used, by default `"rohf_uccsd"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "CcsdVariant")]
    pub variant: Option<CcsdVariant>,
}

/// The convergence criteria of coupled cluster in the `correlation` section, see
/// [`CcsdConvergence`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct CcsdConvergenceInput {
    /// The norm of the change of all amplitudes in an iteration must be below this.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub amplitudes: f64,
    /// The energy change between two iterations must be below this.
    #[schemars(transform = positive_quantity)]
    pub energy: Scalar<Energy>,
    /// The largest number of iterations.
    #[schemars(range(min = 1))]
    pub max_iterations: usize,
}

impl Default for CcsdConvergenceInput {
    /// Returns a change of the amplitudes of `1e-7`, an energy change of `1e-9` Eₕ and at most 100
    /// iterations, tight enough for interaction energies.
    fn default() -> Self {
        Self {
            amplitudes: 1e-7,
            energy: Scalar::new(1e-9, Energy, "Hartree"),
            max_iterations: 100,
        }
    }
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
    /// Coupled cluster with single and double excitations. It is iterative, takes much more time
    /// and memory than `"mp2"`, and is exact for two electrons in the given basis set.
    ///
    /// For solutions of `"uhf"`, the amplitudes of both spins are independent. For those of
    /// `"rohf"` there are two variants with slightly different energies, see `variant`.
    Ccsd,
    /// `"ccsd"` with a correction for the excitations of three electrons, computed once from the
    /// converged amplitudes (Raghavachari et al., Chem. Phys. Lett. 157, 479 (1989)). Weak
    /// interactions need it. It is zero for two electrons, and too large for stretched bonds.
    ///
    /// For solutions of `"uhf"` and `"rohf"`, this is the correction of Watts, Gauss and Bartlett
    /// (J. Chem. Phys. 98, 8718 (1993)). For `"rohf"` it uses separate orbitals for each spin, with
    /// the amplitudes of either `variant`.
    #[serde(rename = "ccsd(t)")]
    CcsdT,
}

/// Why the `correlation` section of an input is invalid.
#[derive(Debug, Error)]
pub enum CorrelationInputError {
    /// An entry is given that the `method` doesn't use.
    #[error("`{entry}` has no effect with `method: \"mp2\"`, only with \"ccsd\" and \"ccsd(t)\"")]
    UnusedEntry {
        /// The name of the entry.
        entry: &'static str,
    },
    /// A variant of CCSD is given for a Hartree–Fock method that has only one.
    #[error("`variant` has no effect with the Hartree–Fock `method` of this input, only with \"rohf\"")]
    VariantWithoutRohf,
    /// The unit of `convergence.energy` is not an energy unit. The schema rules this out, values
    /// built in code may not.
    #[error("`convergence.energy`: {0}")]
    Unit(#[from] UnitError),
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
    /// The variant of CCSD; absent for MP2, and for solutions of `"rhf"` and `"uhf"`, for which
    /// there is only one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "CcsdVariant")]
    pub variant: Option<CcsdVariant>,
    /// Only for MP2: the contribution of the pairs of electrons with equal spins, of both spins
    /// together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub same_spin: Option<f64>,
    /// Only for MP2: the contribution of the pairs of electrons with opposite spins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub opposite_spin: Option<f64>,
    /// Only for MP2 of solutions of `"rohf"`, which alone have it: the contribution of excitations
    /// of single electrons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub singles: Option<f64>,
    /// Only for CCSD(T): the part of the correction (T) in the correlation energy. Without it, the
    /// correlation energy is that of CCSD.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub triples: Option<f64>,
    /// Only for CCSD and CCSD(T): the T₁ diagnostic, a number without unit that measures how well a
    /// single determinant describes the molecule. As a rule of thumb, CCSD is less reliable for
    /// closed shells above 0.02. The definitions for open shells are those of
    /// [`CcsdResult::t1_diagnostic`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub t1_diagnostic: Option<f64>,
    /// Only for CCSD and CCSD(T): the number of iterations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "usize")]
    pub n_iterations: Option<usize>,
}

/// The variants of CCSD for a solution of `"rohf"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CcsdVariant {
    /// Independent amplitudes of both spins, which don't keep the total spin exactly. The energy of
    /// molecules far apart is the sum of their energies.
    #[default]
    RohfUccsd,
    /// The partially spin-restricted RCCSD of Knowles et al. (J. Chem. Phys. 99, 5219 (1993)), the
    /// default of some programs. The amplitudes of both spins are related such that the part of
    /// the wavefunction linear in them has the total spin of the solution of `"rohf"`.
    ///
    /// If two molecules far apart both have unpaired electrons, their energy is not exactly the sum
    /// of their energies, which is an error of their interaction energy. For two NH molecules in
    /// cc-pVDZ it is −3.2 µEₕ (−0.7 cm⁻¹) with `"ccsd"` and −0.5 µEₕ (−0.1 cm⁻¹) with `"ccsd(t)"`.
    /// It can be removed by subtracting the interaction energy at a very large distance.
    RohfRccsd,
}

/// A Hartree–Fock solution from which a correlation energy can be computed.
#[derive(Debug)]
pub(crate) enum Reference {
    Rhf(RhfResult),
    Uhf(UhfResult),
    Rohf(RohfResult),
}

/// The correlation energy to compute.
#[derive(Clone, Debug)]
pub(crate) struct Correlation {
    method: MethodSettings,
    frozen_core: CoreSelection,
    core_separation: CoreSeparation,
}

/// A [`CorrelationMethod`] with its settings.
#[derive(Clone, Copy, Debug)]
enum MethodSettings {
    Mp2,
    Ccsd {
        settings: CcsdSettings,
        /// Present for a solution of restricted open-shell Hartree–Fock.
        variant: Option<CcsdVariant>,
        /// Whether the correction (T) is added.
        with_triples: bool,
    },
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
    /// Fills in the default of every entry that is used with the Hartree–Fock method `reference`.
    ///
    /// # Errors
    ///
    /// Returns a [`CorrelationInputError`] if there is an entry that is not used.
    pub(crate) fn fill_defaults(&mut self, reference: &MethodInput) -> Result<(), CorrelationInputError> {
        match self.method {
            CorrelationMethod::Mp2 => {
                let entries = [
                    ("convergence", self.convergence.is_some()),
                    ("diis_history", self.diis_history.is_some()),
                    ("variant", self.variant.is_some()),
                ];
                if let Some((entry, _)) = entries.into_iter().find(|(_, is_given)| *is_given) {
                    return Err(CorrelationInputError::UnusedEntry { entry });
                }
            }
            CorrelationMethod::Ccsd | CorrelationMethod::CcsdT => {
                self.convergence.get_or_insert_default();
                self.diis_history.get_or_insert(8);
                if matches!(reference, MethodInput::Rohf { .. }) {
                    self.variant.get_or_insert_default();
                } else if self.variant.is_some() {
                    return Err(CorrelationInputError::VariantWithoutRohf);
                }
            }
        }
        Ok(())
    }

    /// Returns what this section describes. The [defaults](Self::fill_defaults) must be filled in.
    ///
    /// # Errors
    ///
    /// Returns a [`CorrelationInputError`] if an energy has a unit that is not an energy unit.
    pub(crate) fn to_correlation(&self) -> Result<Correlation, CorrelationInputError> {
        let method = match self.method {
            CorrelationMethod::Mp2 => MethodSettings::Mp2,
            CorrelationMethod::Ccsd | CorrelationMethod::CcsdT => {
                let convergence = self.convergence.as_ref().expect("the defaults are filled in");
                MethodSettings::Ccsd {
                    settings: CcsdSettings {
                        convergence: CcsdConvergence {
                            amplitudes: convergence.amplitudes,
                            energy: units_converter().try_scalar_value(&convergence.energy)?,
                            max_iterations: convergence.max_iterations,
                        },
                        diis_history: self.diis_history.expect("the defaults are filled in"),
                    },
                    variant: self.variant,
                    with_triples: self.method == CorrelationMethod::CcsdT,
                }
            }
        };
        Ok(Correlation {
            method,
            frozen_core: self.frozen_core.selection(),
            core_separation: self.core_separation,
        })
    }

    /// Returns whether both sections give the same energy up to its convergence: they may differ
    /// in the DIIS history and the largest number of iterations. A missing `variant` stands for the
    /// default, the only one there was when inputs were recorded without it.
    pub(crate) fn has_same_result(&self, other: &Self) -> bool {
        let mut aligned = other.clone();
        aligned.diis_history = self.diis_history;
        if self.variant.unwrap_or_default() == other.variant.unwrap_or_default() {
            aligned.variant = self.variant;
        }
        if let (Some(convergence), Some(aligned)) = (&self.convergence, &mut aligned.convergence) {
            aligned.max_iterations = convergence.max_iterations;
        }
        *self == aligned
    }
}

impl Correlation {
    /// Returns what is computed, for the log.
    pub(crate) fn description(&self) -> &'static str {
        match self.method {
            MethodSettings::Mp2 => "MP2 correlation energy",
            MethodSettings::Ccsd {
                variant, with_triples, ..
            } => match (variant, with_triples) {
                (None, false) => "CCSD correlation energy",
                (None, true) => "CCSD(T) correlation energy",
                (Some(CcsdVariant::RohfUccsd), false) => "ROHF-UCCSD correlation energy",
                (Some(CcsdVariant::RohfUccsd), true) => "ROHF-UCCSD(T) correlation energy",
                (Some(CcsdVariant::RohfRccsd), false) => "ROHF-RCCSD correlation energy",
                (Some(CcsdVariant::RohfRccsd), true) => "ROHF-RCCSD(T) correlation energy",
            },
        }
    }

    /// Returns about how many numbers the arrays have together that are in memory at the same time
    /// besides the integrals over the `n_functions` basis functions, without symmetry.
    ///
    /// The terms are the largest arrays of each method: for MP2 the integrals `(ia|jb)` and their
    /// half-transformed form, for CCSD the integrals over four and three empty orbitals and the
    /// amplitudes with the history of DIIS. The factors are a little above the measured memory.
    /// `is_closed_shell` says whether both spins have the same orbitals.
    pub(crate) fn estimated_size(&self, molecule: &Molecule, n_functions: usize, is_closed_shell: bool) -> f64 {
        let [n_alpha, n_beta] = [molecule.n_alpha(), molecule.n_beta()].map(f64::from);
        // An error here is one of the calculation too, which reports it.
        let n_frozen = self.frozen_core.n_orbitals(molecule.atoms()).unwrap_or(0) as f64;
        let n = n_functions as f64;
        let o = n_alpha.max(n_beta) - n_frozen;
        let v = n - n_alpha.min(n_beta);
        let for_closed_shells = match self.method {
            MethodSettings::Mp2 => 2.0 * (o * v).powi(2) + o * v * n * (n + 1.0) / 2.0,
            MethodSettings::Ccsd { settings, .. } => {
                let n_amplitudes = 8.0 + 2.0 * settings.diis_history as f64;
                v.powi(4) + 4.0 * o * v.powi(3) + n_amplitudes * (o * v).powi(2)
            }
        };
        // The pairs of spins αα, αβ and ββ.
        let n_spin_pairs = if is_closed_shell { 1.0 } else { 3.0 };
        n_spin_pairs * for_closed_shells
    }

    /// Computes the frozen core of the molecule of `system`, and logs its size beside that of the
    /// standard core.
    pub(crate) fn frozen_core(&self, system: &ScfSystem<'_>, budget: &MemoryBudget) -> Result<FrozenCore, FrozenCoreError> {
        let core = FrozenCore::new(system, &self.frozen_core, self.core_separation, budget)?;
        let n_frozen = core.n_orbitals();
        // Unknown for some effective core potentials, which matters only if this core is asked for.
        match CoreSelection::Standard.n_orbitals(system.atoms()) {
            Ok(n_standard) => info!("{n_frozen} orbitals frozen (the standard frozen core has {n_standard})"),
            Err(_) => info!("{n_frozen} orbitals frozen"),
        }
        Ok(core)
    }

    /// Computes the correlation energy of `reference`, a solution of `system`, from the `integrals`
    /// over the basis functions, within the memory `budget` and with the `threads` of its stages.
    /// Returns it in Eₕ with its details, and the time that the correction (T) took, if there is
    /// one.
    pub(crate) fn energy(
        &self,
        reference: &Reference,
        core: &FrozenCore,
        system: &ScfSystem<'_>,
        integrals: &mut ComputedIntegrals<'_>,
        budget: &MemoryBudget,
        threads: &StageThreads,
    ) -> Result<(f64, CorrelationSummary, Option<Duration>), Box<dyn Error>> {
        let StageThreads {
            correlation: threads,
            triples: triples_threads,
            ..
        } = threads;
        let n_frozen_orbitals = core.n_orbitals();
        let is_restricted_open = matches!(reference, Reference::Rohf(_));
        match &self.method {
            MethodSettings::Mp2 => {
                let energy = finite(match reference {
                    Reference::Rhf(result) => rhf_mp2(result, core, integrals.source(), budget, threads)?,
                    Reference::Uhf(result) => uhf_mp2(result, core, integrals.source(), budget, threads)?,
                    Reference::Rohf(result) => {
                        let reference = result.with_fock_matrices(system, integrals.jk());
                        rohf_mp2(&reference, core, integrals.source(), budget, threads)?
                    }
                })?;
                let summary = CorrelationSummary {
                    same_spin: Some(energy.same_spin),
                    opposite_spin: Some(energy.opposite_spin),
                    singles: is_restricted_open.then_some(energy.singles),
                    ..CorrelationSummary::empty(CorrelationMethod::Mp2, n_frozen_orbitals)
                };
                Ok((energy.total(), summary, None))
            }
            MethodSettings::Ccsd {
                settings,
                variant,
                with_triples,
            } => {
                let corrected = |result: CcsdTResult| (result.ccsd, Some((result.triples_energy, result.triples_time)));
                let (ccsd, triples) = match reference {
                    Reference::Rhf(result) => {
                        let eri = integrals.source();
                        if *with_triples {
                            corrected(rhf_ccsd_t(result, core, eri, settings, budget, threads, triples_threads)?)
                        } else {
                            (rhf_ccsd(result, core, eri, settings, budget, threads)?, None)
                        }
                    }
                    Reference::Uhf(result) => {
                        let eri = integrals.source();
                        if *with_triples {
                            corrected(uhf_ccsd_t(result, core, eri, settings, budget, threads, triples_threads)?)
                        } else {
                            (uhf_ccsd(result, core, eri, settings, budget, threads)?, None)
                        }
                    }
                    Reference::Rohf(result) => {
                        let reference = result.with_fock_matrices(system, integrals.jk());
                        let eri = integrals.source();
                        match (variant.expect("the defaults are filled in"), with_triples) {
                            (CcsdVariant::RohfUccsd, false) => {
                                (rohf_ccsd(&reference, core, eri, settings, budget, threads)?, None)
                            }
                            (CcsdVariant::RohfUccsd, true) => corrected(rohf_ccsd_t(
                                &reference,
                                core,
                                eri,
                                settings,
                                budget,
                                threads,
                                triples_threads,
                            )?),
                            (CcsdVariant::RohfRccsd, false) => {
                                (rohf_rccsd(&reference, core, eri, settings, budget, threads)?, None)
                            }
                            (CcsdVariant::RohfRccsd, true) => corrected(rohf_rccsd_t(
                                &reference,
                                core,
                                eri,
                                settings,
                                budget,
                                threads,
                                triples_threads,
                            )?),
                        }
                    }
                };
                let (triples, triples_time) = triples.unzip();
                let CcsdResult {
                    correlation_energy,
                    t1_diagnostic,
                    n_iterations,
                } = ccsd;
                info!("CCSD converged in {n_iterations} iterations, T₁ diagnostic {t1_diagnostic:.4}");
                if let Some(triples) = triples {
                    info!("correlation energy of CCSD {correlation_energy:.10} Eₕ, correction (T) {triples:.10} Eₕ");
                }
                let method = if *with_triples {
                    CorrelationMethod::CcsdT
                } else {
                    CorrelationMethod::Ccsd
                };
                let summary = CorrelationSummary {
                    variant: *variant,
                    triples,
                    t1_diagnostic: Some(t1_diagnostic),
                    n_iterations: Some(n_iterations),
                    ..CorrelationSummary::empty(method, n_frozen_orbitals)
                };
                Ok((correlation_energy + triples.unwrap_or(0.0), summary, triples_time))
            }
        }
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
    /// Returns a summary without the entries that only some methods have.
    fn empty(method: CorrelationMethod, n_frozen_orbitals: usize) -> Self {
        Self {
            method,
            n_frozen_orbitals,
            variant: None,
            same_spin: None,
            opposite_spin: None,
            singles: None,
            triples: None,
            t1_diagnostic: None,
            n_iterations: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use qc_scf::input::ScfInput;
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
    fn test_defaults() {
        let rhf = MethodInput::Rhf {
            scf: ScfInput::default(),
        };
        let uhf = MethodInput::Uhf {
            scf: ScfInput::default(),
        };
        let rohf = MethodInput::Rohf {
            scf: ScfInput::default(),
        };
        let resolve = |value, reference: &MethodInput| {
            let mut input: CorrelationInput = deserialize_validated(value).unwrap();
            input.fill_defaults(reference).unwrap();
            serde_json::to_value(input).unwrap()
        };
        let mut ccsd = json!({
            "method": "ccsd",
            "frozen_core": "none",
            "core_separation": "canonical",
            "convergence": { "amplitudes": 1e-6, "energy": [1e-9, "Hartree"], "max_iterations": 100 },
            "diis_history": 8,
        });
        let entries = json!({ "method": "ccsd", "convergence": { "amplitudes": 1e-6 } });
        assert_eq!(resolve(entries.clone(), &rhf), ccsd);
        assert_eq!(resolve(entries.clone(), &uhf), ccsd);
        let triples = json!({ "method": "ccsd(t)", "convergence": { "amplitudes": 1e-6 } });
        ccsd["method"] = json!("ccsd(t)");
        assert_eq!(resolve(triples.clone(), &rhf), ccsd);
        assert_eq!(resolve(triples.clone(), &uhf), ccsd);
        ccsd["variant"] = json!("rohf_uccsd");
        assert_eq!(resolve(triples, &rohf), ccsd);
        ccsd["method"] = json!("ccsd");
        assert_eq!(resolve(entries, &rohf), ccsd);
        ccsd["variant"] = json!("rohf_rccsd");
        assert_eq!(resolve(ccsd.clone(), &rohf), ccsd);
        // As recorded before there were methods with iterations.
        let mp2 = json!({ "method": "mp2", "frozen_core": "none", "core_separation": "canonical" });
        for reference in [&rhf, &uhf, &rohf] {
            assert_eq!(resolve(mp2.clone(), reference), mp2);
        }
    }

    #[test]
    fn test_summary_before_ccsd() {
        let value = json!({ "method": "mp2", "n_frozen_orbitals": 1, "same_spin": -0.1, "opposite_spin": -0.2 });
        let summary: CorrelationSummary = serde_json::from_value(value.clone()).unwrap();
        assert_eq!((summary.same_spin, summary.opposite_spin), (Some(-0.1), Some(-0.2)));
        assert_eq!(serde_json::to_value(summary).unwrap(), value);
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
