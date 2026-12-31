//! The `scf` section of input files and its conversion to [`ScfSettings`].
//!
//! Every entry has a default, so an empty section (or none) gives the suggested settings. Energies
//! are written with their unit, `[value, "unit"]`, in any energy unit of `unit_systems`
//! (`"Hartree"`, `"eV"`, `"cm_inv"`, `"Kelvin"`, …). Written out in full with its defaults:
//!
//! ```json5
//! scf: {
//!   convergence: {
//!     energy: [1e-10, "Hartree"],
//!     commutator: [1e-7, "Hartree"],
//!     max_iterations: 100,
//!   },
//!   overlap_threshold: 1e-8,
//!   guess: "sap",          // or "core"
//!   acceleration: "diis",  // or "none"
//!   diis_history: 8,
//!   stability: "none",     // or "check", or "follow" except for "rhf"
//!   // Optional, without defaults:
//!   occupation: { "σg": 3, "σu": 2, "πu": 1 },   // or "sigma_g", "pi_u", …
//!   // With `symmetry: "angular_momentum"`, π+ and π− are counted separately: "pi+", "pi_u-", …
//!   // With orbitals per spin: occupation: { alpha: { "σg": 3, "πu": 1 }, beta: { "σg": 3 } },
//!   damping: { factor: 0.5, until_iteration: 10 },
//!   level_shift: { shift: [0.3, "Hartree"], while_commutator_above: [1e-2, "Hartree"] },
//! }
//! ```
//!
//! Deserialise it with `qc_utils::input::deserialize_validated` to get every schema violation
//! with its location, then call [`ScfInput::to_settings`]. The type parameter of [`ScfInput`] is
//! the form of `occupation`, which depends on whether the method has separate orbitals per spin.

use std::collections::BTreeMap;

use qc_symmetry::{
    ParseSymmetryLabelError,
    SymmetryLabel,
};
use qc_utils::input::{
    non_negative_quantity,
    positive_quantity,
};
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

use crate::{
    Acceleration,
    Active,
    Convergence,
    Damping,
    Guess,
    LevelShift,
    Occupation,
    ScfSettings,
    SpinOccupation,
};

/// The `scf` section of an input file: how the SCF iterations of a method are carried out.
///
/// `O` is the form of the `occupation`: a map from symmetry species to numbers of orbitals for
/// methods of closed shells, [`SpinOccupationInput`] for methods of open shells.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ScfInput<O = BTreeMap<String, usize>> {
    /// When the iterations count as converged, and when they give up.
    pub convergence: ConvergenceInput,
    /// Eigenvalues of the overlap matrix below this are dropped from the orthogonalised basis, as
    /// nearly linearly dependent combinations of basis functions.
    #[schemars(extend("exclusiveMinimum" = 0))]
    pub overlap_threshold: f64,
    /// Where the iterations start.
    pub guess: GuessInput,
    /// How the Fock matrices of earlier iterations are used to converge faster.
    pub acceleration: AccelerationInput,
    /// The largest number of Fock matrices DIIS combines; used with `acceleration: "diis"`.
    pub diis_history: usize,
    /// Whether to find out if the converged solution is a minimum of the energy, and to go on to a
    /// lower one if not.
    pub stability: StabilityInput,
    /// The number of occupied orbitals of each symmetry species, written as in the output (`"σg"`,
    /// `"πu"`, `"a′"`) or in ASCII (`"sigma_g"`, `"pi_u"`, `"a'"`); a `π` or `δ` species counts
    /// both orbitals of a pair as one. With `symmetry: "angular_momentum"`, the orbitals of a pair
    /// are counted separately, as `"π+"` and `"π−"` or `"pi+"` and `"pi-"` (`"pi_u+"`).
    /// Closed-shell methods (`"rhf"`) take one map, whose counts must add up to the electron pairs;
    /// open-shell ones (`"uhf"`, `"rohf"`) a map for each spin, `{ alpha: { … }, beta: { … } }`,
    /// whose counts must add up to the electrons of that spin. With `"rohf"`, no count of `beta`
    /// may be above that of `alpha`. Without it, the orbitals of lowest energy are occupied
    /// (aufbau).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "O")]
    pub occupation: Option<O>,
    /// Mixing of each Fock matrix with the previous one; off without it.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "DampingInput")]
    pub damping: Option<DampingInput>,
    /// Raising the energies of the unoccupied orbitals; off without it.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[schemars(with = "LevelShiftInput")]
    pub level_shift: Option<LevelShiftInput>,
}

impl<O> Default for ScfInput<O> {
    /// Returns the suggested settings: SAP guess, DIIS with 8 Fock matrices, aufbau, no damping or
    /// level shift, no stability analysis, overlap threshold `1e-8`, and the default
    /// [`ConvergenceInput`].
    fn default() -> Self {
        Self {
            convergence: ConvergenceInput::default(),
            overlap_threshold: 1e-8,
            guess: GuessInput::Sap,
            acceleration: AccelerationInput::Diis,
            diis_history: 8,
            stability: StabilityInput::None,
            occupation: None,
            damping: None,
            level_shift: None,
        }
    }
}

/// The `occupation` entry of the `scf` section for methods of open shells, see
/// [`SpinOccupation`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SpinOccupationInput {
    /// The number of occupied spin-up orbitals of each symmetry species.
    pub alpha: BTreeMap<String, usize>,
    /// The number of occupied spin-down orbitals of each symmetry species, `{}` without spin-down
    /// electrons.
    pub beta: BTreeMap<String, usize>,
}

/// The convergence criteria in the `scf` section, see [`Convergence`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ConvergenceInput {
    /// The energy change between two iterations must be below this.
    #[schemars(transform = positive_quantity)]
    pub energy: Scalar<Energy>,
    /// The largest element of the commutator of the Fock and density matrices in the
    /// orthogonalised basis must be below this. Elements between functions of different symmetry
    /// don't count.
    #[schemars(transform = positive_quantity)]
    pub commutator: Scalar<Energy>,
    /// The largest number of iterations (builds of the Fock matrix).
    #[schemars(range(min = 1))]
    pub max_iterations: usize,
}

impl Default for ConvergenceInput {
    /// Returns an energy change of `1e-10` Eₕ, a commutator of `1e-7` Eₕ and at most 100
    /// iterations, tight enough for interaction energies.
    fn default() -> Self {
        Self {
            energy: Scalar::new(1e-10, Energy, "Hartree"),
            commutator: Scalar::new(1e-7, Energy, "Hartree"),
            max_iterations: 100,
        }
    }
}

/// The initial guess in the `scf` section, see [`Guess`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GuessInput {
    /// The superposition of atomic potentials (SAP).
    Sap,
    /// The core Hamiltonian, without the repulsion between electrons.
    Core,
}

/// The convergence acceleration in the `scf` section, see [`Acceleration`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AccelerationInput {
    /// Pulay's DIIS over the last `diis_history` Fock matrices.
    Diis,
    /// Plain iterations.
    None,
}

/// The stability analysis in the `scf` section: what is done to make sure that the converged
/// solution is a minimum of the energy.
///
/// SCF iterations can also end in a saddle point, from which the energy decreases when the orbitals
/// change in the right way. Examples are restricted solutions of stretched bonds. The analysis can
/// take several times as long as the iterations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StabilityInput {
    /// No analysis.
    #[default]
    None,
    /// Analyse the solution, and warn if it is not a minimum.
    Check,
    /// Analyse the solution, and if it is not a minimum, go on to a lower one, until a minimum is
    /// reached. Only solutions with the symmetry of the calculation are found, and with
    /// `symmetry: "angular_momentum"` only those with orbitals of definite angular momentum; if a
    /// lower one has less symmetry or needs complex orbitals, a warning says so. The minimum is not
    /// always the lowest one. Not for `"rhf"`, whose lower solutions often have different orbitals
    /// for the two spins.
    Follow,
}

/// The `damping` entry of the `scf` section, see [`Damping`]. Without `until_iteration` or
/// `while_commutator_above` it is used in every iteration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DampingInput {
    /// The weight of the previous Fock matrix, at least 0 and below 1.
    #[schemars(range(min = 0), extend("exclusiveMaximum" = 1))]
    pub factor: f64,
    /// Damp the iterations up to and including this one only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "usize")]
    pub until_iteration: Option<usize>,
    /// Damp only while the largest commutator element is above this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Scalar<Energy>", transform = positive_quantity)]
    pub while_commutator_above: Option<Scalar<Energy>>,
}

/// The `level_shift` entry of the `scf` section, see [`LevelShift`]. Without `until_iteration`
/// or `while_commutator_above` it is used in every iteration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LevelShiftInput {
    /// The shift of the unoccupied orbital energies.
    #[schemars(transform = non_negative_quantity)]
    pub shift: Scalar<Energy>,
    /// Shift in the iterations up to and including this one only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "usize")]
    pub until_iteration: Option<usize>,
    /// Shift only while the largest commutator element is above this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "Scalar<Energy>", transform = positive_quantity)]
    pub while_commutator_above: Option<Scalar<Energy>>,
}

/// Error returned by [`ScfInput::to_settings`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum ScfInputError {
    /// A key of `occupation` is not a symmetry label.
    #[error("invalid key in `occupation`: {0}")]
    OccupationLabel(#[from] ParseSymmetryLabelError),
    /// Both conditions are given for a convergence aid.
    #[error("`{0}`: give at most one of `until_iteration` and `while_commutator_above`")]
    TwoConditions(&'static str),
    /// The unit of an energy is not an energy unit. The schema rules this out, values built in
    /// code may not.
    #[error("`{entry}`: {source}")]
    Unit {
        /// The entry, such as `convergence.energy`.
        entry: &'static str,
        /// The problem with the unit.
        source: UnitError,
    },
}

impl ScfInput {
    /// Returns the settings of the SCF iterations of a method with the same orbitals for both
    /// spins, with energies in Eₕ. The overlap threshold and
    /// the stability analysis are not part of them; the former goes to
    /// [`ScfSystem::new`](crate::ScfSystem::new), the latter follows the iterations.
    ///
    /// Whether the occupation fits the molecule (species and electron count) is checked by the
    /// SCF method, which knows the orbitals. Values outside their ranges (a negative threshold)
    /// are caught by the schema; [`ScfSettings`] built from such values built in code panic or
    /// never converge, as documented there.
    ///
    /// # Errors
    ///
    /// Returns an [`ScfInputError`] if a key of `occupation` is not a symmetry label, if
    /// `damping` or `level_shift` has both `until_iteration` and `while_commutator_above`, or if
    /// an energy has a unit that is not an energy unit.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_scf::input::ScfInput;
    /// use qc_scf::{
    ///     Guess,
    ///     Occupation,
    /// };
    ///
    /// let input: ScfInput = serde_json::from_str(
    ///     r#"{ "guess": "core", "occupation": { "sigma_g": 1 }, "convergence": { "energy": [1e-9, "Hartree"] } }"#,
    /// )?;
    /// let settings = input.to_settings()?;
    /// assert_eq!(settings.guess, Guess::Core);
    /// assert_eq!(settings.occupation.to_string(), "σg: 1");
    /// assert_eq!(settings.convergence.energy, 1e-9);
    /// assert_eq!(settings.convergence.max_iterations, 100);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_settings(&self) -> Result<ScfSettings, ScfInputError> {
        self.settings_with(per_symmetry)
    }
}

impl ScfInput<SpinOccupationInput> {
    /// Returns the settings of the SCF iterations of a method of open shells, with energies in Eₕ.
    /// Everything but the occupation is as in the closed-shell
    /// [`to_settings`](ScfInput::to_settings).
    ///
    /// # Errors
    ///
    /// Returns an [`ScfInputError`] in the same cases as the closed-shell one.
    pub fn to_settings(&self) -> Result<ScfSettings<SpinOccupation>, ScfInputError> {
        self.settings_with(|occupation| {
            Ok(SpinOccupation {
                alpha: per_symmetry(&occupation.alpha)?,
                beta: per_symmetry(&occupation.beta)?,
            })
        })
    }
}

impl<O> ScfInput<O> {
    /// Returns the settings, with the occupation converted by `to_occupation`, or aufbau (the
    /// default) without one.
    fn settings_with<S: Default>(
        &self,
        to_occupation: impl FnOnce(&O) -> Result<S, ScfInputError>,
    ) -> Result<ScfSettings<S>, ScfInputError> {
        let occupation = self.occupation.as_ref().map(to_occupation).transpose()?.unwrap_or_default();
        let convergence = Convergence {
            energy: hartree("convergence.energy", &self.convergence.energy)?,
            commutator: hartree("convergence.commutator", &self.convergence.commutator)?,
            max_iterations: self.convergence.max_iterations,
        };
        let acceleration = match self.acceleration {
            AccelerationInput::Diis => Acceleration::Diis {
                history: self.diis_history,
            },
            AccelerationInput::None => Acceleration::None,
        };
        let damping = match &self.damping {
            None => None,
            Some(damping) => Some(Damping {
                factor: damping.factor,
                active: active(
                    ("damping", "damping.while_commutator_above"),
                    damping.until_iteration,
                    damping.while_commutator_above.as_ref(),
                )?,
            }),
        };
        let level_shift = match &self.level_shift {
            None => None,
            Some(level_shift) => Some(LevelShift {
                shift: hartree("level_shift.shift", &level_shift.shift)?,
                active: active(
                    ("level_shift", "level_shift.while_commutator_above"),
                    level_shift.until_iteration,
                    level_shift.while_commutator_above.as_ref(),
                )?,
            }),
        };

        Ok(ScfSettings {
            guess: match self.guess {
                GuessInput::Sap => Guess::Sap,
                GuessInput::Core => Guess::Core,
            },
            occupation,
            convergence,
            acceleration,
            damping,
            level_shift,
        })
    }
}

/// Returns the occupation with the given numbers of orbitals per symmetry species.
fn per_symmetry(counts: &BTreeMap<String, usize>) -> Result<Occupation, ScfInputError> {
    let counts = counts
        .iter()
        .map(|(label, &count)| Ok((label.parse::<SymmetryLabel>()?, count)))
        .collect::<Result<_, ScfInputError>>()?;
    Ok(Occupation::PerSymmetry(counts))
}

/// Returns the energy of the input `entry` in Eₕ.
fn hartree(entry: &'static str, energy: &Scalar<Energy>) -> Result<f64, ScfInputError> {
    units_converter()
        .try_scalar_value(energy)
        .map_err(|source| ScfInputError::Unit { entry, source })
}

/// Returns the condition of a convergence aid from its optional input fields; `entries` are the
/// names of the aid and of its commutator threshold.
fn active(
    entries: (&'static str, &'static str),
    until_iteration: Option<usize>,
    while_commutator_above: Option<&Scalar<Energy>>,
) -> Result<Active, ScfInputError> {
    let (aid, threshold_entry) = entries;
    match (until_iteration, while_commutator_above) {
        (None, None) => Ok(Active::Always),
        (Some(last), None) => Ok(Active::Iterations(last)),
        (None, Some(threshold)) => Ok(Active::CommutatorAbove(hartree(threshold_entry, threshold)?)),
        (Some(_), Some(_)) => Err(ScfInputError::TwoConditions(aid)),
    }
}

#[cfg(test)]
mod tests {
    use qc_symmetry::{
        LinearLabel,
        Parity,
        Reflection,
    };
    use qc_utils::assert_approx_eq;
    use qc_utils::input::{
        InputError,
        deserialize_validated,
    };
    use serde_json::{
        Value,
        json,
    };

    use super::*;

    /// CODATA 2022 recommended value, independent of `unit_systems`.
    const HARTREE_IN_EV: f64 = 27.211_386_245_981;

    fn parse(value: Value) -> Result<ScfInput, InputError> {
        deserialize_validated(value)
    }

    fn violation_paths(value: Value) -> Vec<String> {
        match parse(value) {
            Err(InputError::Schema(violations)) => violations.into_iter().map(|v| v.path).collect(),
            other => panic!("expected schema violations, got {other:?}"),
        }
    }

    #[test]
    fn test_empty_section_gives_suggested_settings() {
        let input = parse(json!({})).unwrap();
        assert_eq!(input, ScfInput::default());
        let settings = input.to_settings().unwrap();
        let convergence = Convergence {
            energy: 1e-10,
            commutator: 1e-7,
            max_iterations: 100,
        };
        assert_eq!(settings, ScfSettings::new(convergence));
        assert_eq!(input.overlap_threshold, 1e-8);
        assert_eq!(input.stability, StabilityInput::None);
    }

    #[test]
    fn test_partial_convergence_keeps_other_defaults() {
        let input = parse(json!({ "convergence": { "commutator": [1e-9, "Hartree"] } })).unwrap();
        let convergence = input.to_settings().unwrap().convergence;
        assert_eq!(
            (convergence.energy, convergence.commutator, convergence.max_iterations),
            (1e-10, 1e-9, 100)
        );
    }

    #[test]
    fn test_full_section() {
        let value = json!({
            "convergence": { "energy": [1e-9, "Hartree"], "commutator": [1e-6, "au"], "max_iterations": 50 },
            "overlap_threshold": 1e-7,
            "guess": "core",
            "acceleration": "none",
            "diis_history": 5,
            "stability": "check",
            "occupation": { "σg": 3, "pi_u": 1, "a′": 2 },
            "damping": { "factor": 0.5, "until_iteration": 10 },
            "level_shift": { "shift": [0.3, "Hartree"], "while_commutator_above": [1e-2, "Hartree"] },
        });
        let input = parse(value.clone()).unwrap();
        assert_eq!(input.overlap_threshold, 1e-7);
        assert_eq!(input.stability, StabilityInput::Check);
        let settings = input.to_settings().unwrap();

        let sigma_g = SymmetryLabel::Linear(LinearLabel {
            lambda: 0,
            parity: Some(Parity::Gerade),
            component: None,
        });
        let pi_u = SymmetryLabel::Linear(LinearLabel {
            lambda: 1,
            parity: Some(Parity::Ungerade),
            component: None,
        });
        let a_prime = SymmetryLabel::Planar(Reflection::Even);
        let expected = ScfSettings {
            guess: Guess::Core,
            occupation: Occupation::PerSymmetry([(sigma_g, 3), (pi_u, 1), (a_prime, 2)].into()),
            convergence: Convergence {
                energy: 1e-9,
                commutator: 1e-6,
                max_iterations: 50,
            },
            acceleration: Acceleration::None,
            damping: Some(Damping {
                factor: 0.5,
                active: Active::Iterations(10),
            }),
            level_shift: Some(LevelShift {
                shift: 0.3,
                active: Active::CommutatorAbove(1e-2),
            }),
        };
        assert_eq!(settings, expected);

        // The resolved section serialises back to the same input.
        assert_eq!(serde_json::to_value(&input).unwrap(), value);
    }

    #[test]
    fn test_occupation_per_spin() {
        type SpinInput = ScfInput<SpinOccupationInput>;
        let input: SpinInput = deserialize_validated(json!({})).unwrap();
        assert_eq!(input, ScfInput::default());
        assert_eq!(input.to_settings().unwrap().occupation, SpinOccupation::default());

        let value = json!({ "alpha": { "a′": 5, "a″": 1 }, "beta": {} });
        let input: SpinInput = deserialize_validated(json!({ "guess": "core", "occupation": value })).unwrap();
        let settings = input.to_settings().unwrap();
        assert_eq!(settings.guess, Guess::Core);
        let label = SymmetryLabel::Planar;
        let expected = SpinOccupation {
            alpha: Occupation::PerSymmetry([(label(Reflection::Even), 5), (label(Reflection::Odd), 1)].into()),
            beta: Occupation::PerSymmetry(BTreeMap::new()),
        };
        assert_eq!(settings.occupation, expected);
        assert_eq!(serde_json::to_value(&input).unwrap()["occupation"], value);

        let wrong_label = json!({ "occupation": { "alpha": { "a": 1 }, "beta": { "b": 1 } } });
        let error = deserialize_validated::<SpinInput>(wrong_label)
            .unwrap()
            .to_settings()
            .unwrap_err();
        assert_eq!(error, ScfInputError::OccupationLabel(ParseSymmetryLabelError("b".to_owned())));

        // Each form of the entry is an error for the other kind of method.
        let paths = |error| match error {
            InputError::Schema(violations) => violations.into_iter().map(|v| v.path).collect::<Vec<_>>(),
            InputError::Deserialize(error) => panic!("expected schema violations, got {error}"),
        };
        for occupation in [json!({ "a": 3 }), json!({ "alpha": { "a": 3 } })] {
            let error = deserialize_validated::<SpinInput>(json!({ "occupation": occupation })).unwrap_err();
            assert!(paths(error).iter().all(|path| path == "occupation"), "{occupation}");
        }
        let error = deserialize_validated::<SpinInput>(json!({ "occupation": { "alpha": {}, "beta": { "a": -1 } } }));
        assert_eq!(paths(error.unwrap_err()), ["occupation.beta.a"]);
        assert_eq!(
            violation_paths(json!({ "occupation": { "alpha": { "a": 1 }, "beta": {} } })),
            ["occupation.alpha", "occupation.beta"]
        );
    }

    #[test]
    fn test_energy_units_are_converted() {
        let value = json!({
            "convergence": { "energy": [1e-6, "eV"] },
            "level_shift": { "shift": [1, "eV"], "while_commutator_above": [2, "eV"] },
            "damping": { "factor": 0.1, "while_commutator_above": [1e-3, "eV"] },
        });
        let settings = parse(value).unwrap().to_settings().unwrap();
        assert_approx_eq!(settings.convergence.energy, 1e-6 / HARTREE_IN_EV, 1e-11);
        let level_shift = settings.level_shift.unwrap();
        assert_approx_eq!(level_shift.shift, 1.0 / HARTREE_IN_EV, 1e-11);
        let Active::CommutatorAbove(threshold) = level_shift.active else {
            panic!("expected a commutator condition, got {:?}", level_shift.active);
        };
        assert_approx_eq!(threshold, 2.0 / HARTREE_IN_EV, 1e-11);
        let Active::CommutatorAbove(threshold) = settings.damping.unwrap().active else {
            panic!("expected a commutator condition");
        };
        assert_approx_eq!(threshold, 1e-3 / HARTREE_IN_EV, 1e-11);
    }

    #[test]
    fn test_diis_history_and_always_active() {
        let value = json!({ "diis_history": 3, "damping": { "factor": 0.2 }, "level_shift": { "shift": [0, "Hartree"] } });
        let settings = parse(value).unwrap().to_settings().unwrap();
        assert_eq!(settings.acceleration, Acceleration::Diis { history: 3 });
        assert_eq!(settings.damping.unwrap().active, Active::Always);
        assert_eq!(settings.level_shift.unwrap().active, Active::Always);
    }

    #[test]
    fn test_schema_violations() {
        for (value, path) in [
            (json!({ "convergence": { "energy": [0, "Hartree"] } }), "convergence.energy.0"),
            (json!({ "convergence": { "energy": 1e-9 } }), "convergence.energy"),
            (json!({ "convergence": { "energy": [1e-9, "kcal"] } }), "convergence.energy.1"),
            (
                json!({ "convergence": { "energy": [1e-9, "Angstrom"] } }),
                "convergence.energy.1",
            ),
            (
                json!({ "convergence": { "commutator": [-1e-7, "Hartree"] } }),
                "convergence.commutator.0",
            ),
            (
                json!({ "convergence": { "max_iterations": 0 } }),
                "convergence.max_iterations",
            ),
            (json!({ "convergence": { "energies": [1e-9, "Hartree"] } }), "convergence"),
            (json!({ "overlap_threshold": 0 }), "overlap_threshold"),
            (json!({ "guess": "huckel" }), "guess"),
            (json!({ "acceleration": "ediis" }), "acceleration"),
            (json!({ "occupation": { "σg": -1 } }), "occupation.σg"),
            (json!({ "damping": { "factor": 1.0 } }), "damping.factor"),
            (json!({ "damping": { "until_iteration": 3 } }), "damping"),
            (
                json!({ "damping": { "factor": 0.5, "while_commutator_above": [0, "Hartree"] } }),
                "damping.while_commutator_above.0",
            ),
            (
                json!({ "level_shift": { "shift": [-0.1, "Hartree"] } }),
                "level_shift.shift.0",
            ),
            (
                json!({ "level_shift": { "shift": [0.1, "Hartree"], "until_iteration": -1 } }),
                "level_shift.until_iteration",
            ),
            (json!({ "diis": 8 }), "(root)"),
        ] {
            assert_eq!(violation_paths(value.clone()), [path], "{value}");
        }
    }

    #[test]
    fn test_conversion_errors() {
        let input = parse(json!({ "occupation": { "sigma_gx": 3 } })).unwrap();
        let error = input.to_settings().unwrap_err();
        assert_eq!(
            error,
            ScfInputError::OccupationLabel(ParseSymmetryLabelError("sigma_gx".to_owned()))
        );
        assert!(
            error
                .to_string()
                .starts_with("invalid key in `occupation`: `sigma_gx` is not a symmetry label")
        );

        for entry in ["damping", "level_shift"] {
            let amount = if entry == "damping" {
                json!(0.5)
            } else {
                json!([0.5, "Hartree"])
            };
            let amount_name = if entry == "damping" { "factor" } else { "shift" };
            let value = json!({
                entry: { amount_name: amount, "until_iteration": 3, "while_commutator_above": [1e-3, "Hartree"] }
            });
            let error = parse(value).unwrap().to_settings().unwrap_err();
            assert_eq!(error, ScfInputError::TwoConditions(entry));
            assert_eq!(
                error.to_string(),
                format!("`{entry}`: give at most one of `until_iteration` and `while_commutator_above`")
            );
        }

        // Units outside the schema, as built in code.
        let mut input: ScfInput = ScfInput::default();
        input.convergence.commutator = Scalar::new(1e-7, Energy, "furlong");
        let error = input.to_settings().unwrap_err();
        assert!(
            matches!(
                error,
                ScfInputError::Unit {
                    entry: "convergence.commutator",
                    ..
                }
            ),
            "{error:?}"
        );
        assert!(
            error
                .to_string()
                .starts_with("`convergence.commutator`: unknown unit \"furlong\""),
            "{error}"
        );
    }
}
