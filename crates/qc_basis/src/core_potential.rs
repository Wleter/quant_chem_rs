//! Effective core potentials of a basis set, from Basis Set Exchange files or inline input.

use qc_core_potential::{
    CorePotential,
    RadialTerm,
};
use qc_molecule::Element;
use thiserror::Error;

use crate::basis_set::ShellNumber;
use crate::{
    BasisSet,
    ShellDataError,
};

/// Inconsistent data of an effective core potential in a BSE file or in inline input, see
/// [`BseParseError::CorePotential`](crate::BseParseError::CorePotential) and
/// [`BasisInputError::CorePotential`](crate::input::BasisInputError::CorePotential).
///
/// `potential` is the 0-based position in the element's `ecp_potentials`.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum CorePotentialDataError {
    /// There are potentials, but the number of electrons they replace is missing.
    #[error("`ecp_potentials` need `ecp_electrons`, the number of electrons they replace")]
    NoElectrons,
    /// Electrons are to be replaced, but there are no potentials.
    #[error("`ecp_electrons` is {core_electrons}, but there are no `ecp_potentials`")]
    NoPotentials { core_electrons: u32 },
    /// The atom would have no nuclear charge left.
    #[error("`ecp_electrons` is {core_electrons}, but must be less than the atomic number {atomic_number}")]
    TooManyElectrons { core_electrons: u32, atomic_number: u8 },
    /// A potential doesn't have exactly one angular momentum.
    #[error("`ecp_potentials.{potential}`: needs one angular momentum, found {found}")]
    AngularMomentumCount { potential: usize, found: usize },
    /// Two potentials have the same angular momentum.
    #[error("`ecp_potentials.{potential}`: a second potential with the angular momentum {l}")]
    RepeatedAngularMomentum { potential: usize, l: usize },
    /// A potential doesn't have one power of the distance per exponent.
    #[error("`ecp_potentials.{potential}`: {found} `r_exponents` for {expected} `gaussian_exponents`")]
    PowerCount {
        potential: usize,
        expected: usize,
        found: usize,
    },
    /// The numbers of a potential are inconsistent in a way that those of a shell can be, too.
    #[error("`ecp_potentials.{potential}`: {error}")]
    Terms { potential: usize, error: ShellDataError },
}

/// The fields of one potential of a basis-set file or of inline input, in the BSE layout.
pub(crate) struct PotentialEntry<'a, N> {
    pub(crate) angular_momentum: &'a [usize],
    /// The exponents `n` of `c r^{n−2} exp(−ζ r²)`.
    pub(crate) r_exponents: &'a [u32],
    pub(crate) gaussian_exponents: &'a [N],
    pub(crate) coefficients: &'a [Vec<N>],
}

impl BasisSet {
    /// Returns the effective core potential that the shells of `element` are made for, or `None` if
    /// they are for all electrons or the basis set has no data for the element.
    ///
    /// The shells give wrong results without it. A calculation needs a molecule whose atoms have
    /// the [`core_electrons`](Self::core_electrons) of the basis set.
    pub fn core_potential(&self, element: Element) -> Option<&CorePotential> {
        self.core_potentials.get(&element)
    }

    /// Returns the number of electrons of `element` that its effective core potential replaces, 0
    /// without one. It is the argument for
    /// [`Molecule::with_core_electrons`](qc_molecule::Molecule::with_core_electrons).
    pub fn core_electrons(&self, element: Element) -> u32 {
        self.core_potential(element).map_or(0, CorePotential::core_electrons)
    }
}

/// Converts the `ecp_electrons` and `ecp_potentials` of `element`, or returns `None` if there is
/// no potential.
///
/// The potential with the highest angular momentum is the local part. The others hold their
/// difference to it, as the semi-local parts of a [`CorePotential`] do. Terms with the coefficient
/// zero are left out; files use them for a local part that is zero.
pub(crate) fn convert_core_potential<N: ShellNumber>(
    element: Element,
    core_electrons: Option<u32>,
    entries: &[PotentialEntry<'_, N>],
) -> Result<Option<CorePotential>, CorePotentialDataError> {
    let core_electrons = match (core_electrons, entries) {
        (None | Some(0), []) => return Ok(None),
        (Some(core_electrons), []) => return Err(CorePotentialDataError::NoPotentials { core_electrons }),
        (None, _) => return Err(CorePotentialDataError::NoElectrons),
        (Some(core_electrons), _) => core_electrons,
    };
    let atomic_number = element.atomic_number();
    if core_electrons >= u32::from(atomic_number) {
        return Err(CorePotentialDataError::TooManyElectrons {
            core_electrons,
            atomic_number,
        });
    }

    let mut parts: Vec<Option<Vec<RadialTerm>>> = Vec::new();
    for (potential, entry) in entries.iter().enumerate() {
        let &[l] = entry.angular_momentum else {
            return Err(CorePotentialDataError::AngularMomentumCount {
                potential,
                found: entry.angular_momentum.len(),
            });
        };
        if parts.len() <= l {
            parts.resize(l + 1, None);
        }
        if parts[l].is_some() {
            return Err(CorePotentialDataError::RepeatedAngularMomentum { potential, l });
        }
        parts[l] = Some(radial_terms(potential, entry)?);
    }
    let local = parts.pop().flatten().expect("the last part belongs to an entry");
    let semilocal = parts.into_iter().map(Option::unwrap_or_default).collect();
    Ok(Some(CorePotential::new(core_electrons, local, semilocal)))
}

/// Returns the terms of the entry at the index `potential`, those with the coefficient zero left
/// out.
fn radial_terms<N: ShellNumber>(
    potential: usize,
    entry: &PotentialEntry<'_, N>,
) -> Result<Vec<RadialTerm>, CorePotentialDataError> {
    let terms_error = |error| CorePotentialDataError::Terms { potential, error };
    let n_terms = entry.gaussian_exponents.len();
    if n_terms == 0 || entry.coefficients.is_empty() {
        return Err(terms_error(ShellDataError::Empty));
    }
    if entry.r_exponents.len() != n_terms {
        return Err(CorePotentialDataError::PowerCount {
            potential,
            expected: n_terms,
            found: entry.r_exponents.len(),
        });
    }
    let [coefficients] = entry.coefficients else {
        return Err(terms_error(ShellDataError::RowCount {
            n_angular_momenta: 1,
            n_rows: entry.coefficients.len(),
        }));
    };
    if coefficients.len() != n_terms {
        return Err(terms_error(ShellDataError::RowLength {
            row: 0,
            expected: n_terms,
            found: coefficients.len(),
        }));
    }

    let mut terms = Vec::with_capacity(n_terms);
    for ((&n, exponent), coefficient) in entry.r_exponents.iter().zip(entry.gaussian_exponents).zip(coefficients) {
        let exponent = exponent.to_f64().map_err(terms_error)?;
        if exponent <= 0.0 {
            return Err(terms_error(ShellDataError::NonPositiveExponent { exponent }));
        }
        let coefficient = coefficient.to_f64().map_err(terms_error)?;
        if coefficient != 0.0 {
            terms.push(RadialTerm {
                coefficient,
                power: n as i32 - 2,
                exponent,
            });
        }
    }
    Ok(terms)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::{
        Value,
        json,
    };

    use super::*;
    use crate::input::{
        BasisInput,
        BasisInputError,
    };
    use crate::{
        BseParseError,
        ElementLookupError,
    };

    const DEF2_SVP: &str = include_str!("../test_data/def2-svp_h_i.json");

    fn element(symbol: &str) -> Element {
        Element::from_symbol(symbol).unwrap()
    }

    fn term(coefficient: f64, power: i32, exponent: f64) -> RadialTerm {
        RadialTerm {
            coefficient,
            power,
            exponent,
        }
    }

    /// Returns def2-SVP for H and I with a change to the data of iodine.
    fn with_iodine(edit: impl FnOnce(&mut Value)) -> Result<BasisSet, BseParseError> {
        let mut file: Value = serde_json::from_str(DEF2_SVP).unwrap();
        edit(&mut file["elements"]["53"]);
        BasisSet::from_bse_json(&file.to_string())
    }

    /// Returns the basis set of an inline iodine with one s shell and the given ECP entries.
    fn inline_iodine(mut iodine: Value) -> Result<BasisSet, BasisInputError> {
        iodine["electron_shells"] =
            json!([{ "function_type": "gto", "angular_momentum": [0], "exponents": [0.1], "coefficients": [[1]] }]);
        let input: BasisInput = serde_json::from_value(json!({ "elements": { "I": iodine } })).unwrap();
        input.to_basis_set(Path::new(""))
    }

    #[test]
    fn test_def2_iodine() {
        let basis = BasisSet::from_bse_json(DEF2_SVP).unwrap();
        assert_eq!(basis.core_potential(element("H")), None);
        assert_eq!([element("H"), element("I")].map(|e| basis.core_electrons(e)), [0, 28]);
        assert!(!basis.shells(element("I")).unwrap().is_empty());

        // The f potential comes first in the file and is the local part; its terms appear in the
        // others with the opposite sign.
        let potential = basis.core_potential(element("I")).unwrap();
        let local = [
            term(-21.842040, 0, 19.458609),
            term(-28.468191, 0, 19.349260),
            term(-0.243713, 0, 4.823767),
            term(-0.320804, 0, 4.884315),
        ];
        assert_eq!(potential.local(), local);
        let semilocal = potential.semilocal();
        assert_eq!(semilocal.iter().map(Vec::len).collect::<Vec<_>>(), [7, 8, 10]);
        assert_eq!(semilocal[0][0], term(49.994293, 0, 40.015835));
        assert_eq!(semilocal[2][5], term(0.052380, 0, 1.291157));
        for part in semilocal {
            let opposite = local.map(|t| term(-t.coefficient, t.power, t.exponent));
            assert_eq!(part[part.len() - 4..], opposite);
        }
    }

    #[test]
    fn test_powers_zero_terms_and_missing_angular_momenta() {
        let potential = |l: usize, n: Value, exponents: Value, coefficients: Value| {
            json!({ "ecp_type": "scalar_ecp", "angular_momentum": [l], "r_exponents": n,
                    "gaussian_exponents": exponents, "coefficients": [coefficients] })
        };
        let basis = inline_iodine(json!({ "ecp_electrons": 46, "ecp_potentials": [
            potential(1, json!([0, 1, 4]), json!([0.5, "0.6", 0.7]), json!([1, "-2.5", 3])),
            potential(3, json!([2]), json!([1.0]), json!(["0.0"])),
        ] }))
        .unwrap();
        // Without s and d entries these parts are zero, and so is the local part of the file.
        let expected = CorePotential::new(
            46,
            vec![],
            vec![
                vec![],
                vec![term(1.0, -2, 0.5), term(-2.5, -1, 0.6), term(3.0, 2, 0.7)],
                vec![],
            ],
        );
        assert_eq!(basis.core_potential(element("I")), Some(&expected));
    }

    #[test]
    fn test_potential_without_shells() {
        let basis = with_iodine(|iodine| {
            iodine.as_object_mut().unwrap().remove("electron_shells");
        })
        .unwrap();
        assert_eq!(basis.core_electrons(element("I")), 28);
        assert_eq!(basis.elements().collect::<Vec<_>>(), [element("H")]);
        assert!(matches!(basis.shells(element("I")), Err(ElementLookupError::Missing { .. })));
    }

    #[test]
    fn test_data_errors() {
        use CorePotentialDataError as E;
        let error = |edit: &dyn Fn(&mut Value)| match with_iodine(edit) {
            Err(BseParseError::CorePotential { element: e, error }) if e == element("I") => error,
            other => panic!("expected an ECP error of iodine, got {other:?}"),
        };
        let without = |field: &'static str| {
            error(&move |iodine| {
                iodine.as_object_mut().unwrap().remove(field);
            })
        };
        assert_eq!(without("ecp_electrons"), E::NoElectrons);
        assert_eq!(without("ecp_potentials"), E::NoPotentials { core_electrons: 28 });
        assert_eq!(
            error(&|iodine| iodine["ecp_electrons"] = json!(53)),
            E::TooManyElectrons {
                core_electrons: 53,
                atomic_number: 53
            }
        );

        let set =
            |field: &'static str, value: Value| error(&move |iodine| iodine["ecp_potentials"][1][field] = value.clone());
        assert_eq!(
            set("angular_momentum", json!([0, 1])),
            E::AngularMomentumCount { potential: 1, found: 2 }
        );
        assert_eq!(
            set("angular_momentum", json!([3])),
            E::RepeatedAngularMomentum { potential: 1, l: 3 }
        );
        assert_eq!(
            set("r_exponents", json!([2])),
            E::PowerCount {
                potential: 1,
                expected: 7,
                found: 1
            }
        );
        let terms = |error| E::Terms { potential: 1, error };
        assert_eq!(set("gaussian_exponents", json!([])), terms(ShellDataError::Empty));
        assert_eq!(set("coefficients", json!([])), terms(ShellDataError::Empty));
        assert_eq!(
            set("coefficients", json!([["1.0"], ["1.0"]])),
            terms(ShellDataError::RowCount {
                n_angular_momenta: 1,
                n_rows: 2
            })
        );
        assert_eq!(
            set("coefficients", json!([["1.0"]])),
            terms(ShellDataError::RowLength {
                row: 0,
                expected: 7,
                found: 1
            })
        );
        assert_eq!(
            set("coefficients", json!([["1", "2", "x", "4", "5", "6", "7"]])),
            terms(ShellDataError::InvalidNumber { value: "x".into() })
        );
        assert_eq!(
            set("gaussian_exponents", json!(["1", "2", "3", "-4", "5", "6", "7"])),
            terms(ShellDataError::NonPositiveExponent { exponent: -4.0 })
        );

        // Kinds of potentials other than scalar ones, and negative powers, violate the schema.
        for (field, value) in [("ecp_type", json!("spinorbit_ecp")), ("r_exponents", json!([-1]))] {
            let result = with_iodine(|iodine| iodine["ecp_potentials"][1][field] = value);
            assert!(matches!(result, Err(BseParseError::Json(_))), "{field}: {result:?}");
        }
    }

    #[test]
    fn test_inline_errors_name_the_entry() {
        let error = inline_iodine(json!({ "ecp_electrons": 28 })).unwrap_err();
        assert_eq!(
            error.to_string(),
            "`elements.I`: `ecp_electrons` is 28, but there are no `ecp_potentials`"
        );
        let potential = json!({ "ecp_type": "scalar_ecp", "angular_momentum": [0], "r_exponents": [2],
            "gaussian_exponents": [0], "coefficients": [[1]] });
        let error = inline_iodine(json!({ "ecp_electrons": 28, "ecp_potentials": [potential] })).unwrap_err();
        assert_eq!(
            error.to_string(),
            "`elements.I`: `ecp_potentials.0`: exponent 0 is not positive"
        );
    }
}
