//! Which orbitals the electrons occupy.

use std::collections::BTreeMap;

use qc_symmetry::SymmetryLabel;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

/// Which orbitals the electrons of one spin occupy in every SCF iteration.
///
/// In restricted closed-shell calculations each occupied orbital holds two electrons, one of each
/// spin, so the counts are those of doubly occupied orbitals.
///
/// # Examples
///
/// The ground configuration `1σg² 1σu² 2σg² 2σu² 1πu⁴ 3σg²` of N2, seven doubly occupied
/// orbitals:
///
/// ```
/// use qc_scf::Occupation;
/// use qc_symmetry::{
///     LinearLabel,
///     Parity,
///     SymmetryLabel,
/// };
///
/// let species = |lambda, parity| {
///     SymmetryLabel::Linear(LinearLabel {
///         lambda,
///         parity: Some(parity),
///         component: None,
///     })
/// };
/// let ground = Occupation::PerSymmetry(
///     [
///         (species(0, Parity::Gerade), 3),
///         (species(0, Parity::Ungerade), 2),
///         (species(1, Parity::Ungerade), 1),
///     ]
///     .into(),
/// );
/// assert_eq!(ground.to_string(), "σg: 3, σu: 2, πu: 1");
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Occupation {
    /// The orbitals of lowest energy, whatever their symmetry (aufbau).
    ///
    /// Where orbitals of different symmetry are close in energy, the occupied symmetries can
    /// change between iterations or between the points of a scan, and the iterations can end in
    /// another electronic state than intended.
    #[default]
    Aufbau,
    /// A fixed number of occupied orbitals per symmetry species, the lowest of each.
    ///
    /// The keys are species ([`SymmetryLabel::species`]): a count `n` for `πu` occupies the `n`
    /// lowest orbitals of both `πux` and `πuy`, `2n` orbitals in all, so that the result keeps the
    /// symmetry of the molecule. Species that aren't listed stay empty, so the counts must add up
    /// to the number of electrons of the spin. A molecule without symmetry has the single species
    /// [`SymmetryLabel::A`]. If orbitals have a [definite angular
    /// momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals), `π+` and `π−` are species of
    /// their own with one orbital per count.
    ///
    /// This keeps the iterations, and with the counts of the previous point the points of a scan,
    /// in one electronic configuration.
    PerSymmetry(BTreeMap<SymmetryLabel, usize>),
}

impl std::fmt::Display for Occupation {
    /// Writes `aufbau`, or the counts per species as in `σg: 3, σu: 2, πu: 1`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Aufbau => f.write_str("aufbau"),
            Self::PerSymmetry(counts) => {
                for (i, (symmetry, count)) in counts.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{symmetry}: {count}")?;
                }
                Ok(())
            }
        }
    }
}

/// Which orbitals the electrons of each spin occupy in every SCF iteration, for methods of
/// open shells.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpinOccupation {
    /// The occupation of the spin-up orbitals.
    pub alpha: Occupation,
    /// The occupation of the spin-down orbitals.
    pub beta: Occupation,
}

/// The spin of an electron, `alpha` or `beta` in files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Spin {
    /// Spin up.
    Alpha,
    /// Spin down. Molecules never have more electrons of this spin than of the other.
    Beta,
}

impl std::fmt::Display for Spin {
    /// Writes `alpha` or `beta`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Alpha => "alpha",
            Self::Beta => "beta",
        })
    }
}

/// Why an [`Occupation`] doesn't fit the orbitals it is applied to.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum OccupationError {
    /// A count was given for a label that is no species of the orbitals: for one real function of
    /// a `Λ > 0` pair, for the whole pair if its orbitals have a definite angular momentum, or for
    /// an angular momentum if they are real.
    #[error("occupations are given per species, such as {species}, not for {symmetry}")]
    NotSpecies {
        symmetry: SymmetryLabel,
        /// A species of the orbitals with the same `Λ` and parity.
        species: SymmetryLabel,
    },
    /// A species has fewer orbitals than are to be occupied, or none.
    #[error("{requested} orbitals of symmetry {symmetry} are to be occupied, but there are only {available}")]
    TooFewOrbitals {
        symmetry: SymmetryLabel,
        /// The count given for the species.
        requested: usize,
        /// The number of orbitals of the species, counting a `Λ > 0` pair once.
        available: usize,
    },
    /// The counts don't add up to the number of electrons of the spin.
    #[error("the occupation holds {given} electrons of one spin, but there are {required}")]
    WrongTotal {
        /// The sum of the counts, a `Λ > 0` pair counted twice.
        given: usize,
        /// The number of electrons of the spin.
        required: usize,
    },
    /// The occupation of one spin in a [`SpinOccupation`] doesn't fit.
    #[error("wrong occupation of the {spin} orbitals")]
    Spin { spin: Spin, source: Box<OccupationError> },
    /// The spin-down electrons occupy more orbitals of a species than the spin-up ones, in a method
    /// where both spins share the orbitals and only spin-up electrons are unpaired.
    #[error(
        "{beta} orbitals of symmetry {symmetry} are to be occupied by beta electrons, but only {alpha} by alpha \
         electrons: with shared orbitals, every orbital with a beta electron also holds an alpha electron"
    )]
    MoreBetaThanAlpha {
        symmetry: SymmetryLabel,
        /// The count given for the species and spin up.
        alpha: usize,
        /// The count given for the species and spin down.
        beta: usize,
    },
}
