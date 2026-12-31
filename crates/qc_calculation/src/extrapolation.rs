//! Extrapolation of energies to the limit of a complete basis set.

use qc_basis::input::BasisInput;
use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

use crate::{
    CalculationInput,
    Energies,
    InteractionEnergy,
    ProgramInfo,
    RunInfo,
};

/// The decay constant of the error of Hartree–Fock energies.
const HARTREE_FOCK_EXPONENT: f64 = 1.63;

/// The extrapolation of energies in two basis sets of one family to the limit of a complete basis
/// set.
///
/// A basis set is characterised by its cardinal number `X`, for cc-pVXZ and aug-cc-pVXZ 2 for D, 3
/// for T, 4 for Q. The error is assumed to depend on it as
///
/// - `E_X = E_∞ + B exp(−1.63 X)` for Hartree–Fock energies (Halkier et al., <https://doi.org/10.1016/S0009-2614(99)00179-7>);
/// - `E_X = E_∞ + A X⁻³` for correlation energies (Helgaker et al., <https://doi.org/10.1063/1.473863>).
///
/// Two energies determine `E_∞` in each. It is linear in the energies, so the interaction energy of
/// extrapolated total energies is the extrapolated interaction energy.
///
/// The forms describe basis sets that are large enough. With a double-zeta one, the extrapolated
/// Hartree–Fock part of a weak interaction can be worse than that of the larger basis set.
///
/// Every pair of arguments and results is in the order smaller, larger basis set.
#[derive(Clone, Debug, PartialEq)]
pub struct Extrapolation {
    basis_sets: [ExtrapolatedBasis; 2],
}

/// One of the two basis sets of an [`Extrapolation`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExtrapolatedBasis {
    /// The cardinal number, for example 3 for aug-cc-pVTZ.
    pub cardinal_number: u32,
    /// The basis set as in the input of the calculation.
    pub basis: BasisInput,
}

/// The file with the energies of one geometry in the limit of a complete basis set, see
/// [`Extrapolation`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExtrapolationOutput {
    /// The program that extrapolated the energies.
    pub program: ProgramInfo,
    /// This run of the program.
    pub run: RunInfo,
    /// The unit of all energies.
    pub energy_unit: String,
    /// The basis sets of the calculations, the smaller one first.
    pub extrapolated_from: [ExtrapolatedBasis; 2],
    /// The extrapolated energy.
    pub energy: Energies,
    /// The part of the correction (T) in the extrapolated correlation energy; absent if the method
    /// is not CCSD(T).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "f64")]
    pub triples: Option<f64>,
    /// The extrapolated interaction energy; absent if the calculations have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(with = "InteractionEnergy")]
    pub interaction_energy: Option<InteractionEnergy>,
}

/// Why two calculations can't be extrapolated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ExtrapolationError {
    /// The cardinal numbers are too small or not ascending.
    #[error("the cardinal numbers must be at least 2 and ascending, not {smaller} and {larger}")]
    CardinalNumbers {
        /// The number given for the smaller basis set.
        smaller: u32,
        /// The number given for the larger one.
        larger: u32,
    },
    /// Both calculations have the same basis set.
    #[error("both calculations have the same basis set")]
    SameBasis,
    /// The calculations differ in more than the basis set.
    #[error("the calculations may differ only in their basis sets, but `{section}` is different")]
    OtherInput {
        /// The first section of the input that is different.
        section: &'static str,
    },
}

impl Extrapolation {
    /// Creates the extrapolation of calculations with the resolved `inputs`, whose basis sets have
    /// the `cardinal_numbers`.
    ///
    /// # Errors
    ///
    /// Returns an [`ExtrapolationError`] if the cardinal numbers are below 2 or not ascending, if
    /// the basis sets are the same, or if anything else that changes the results
    /// ([`CalculationInput::difference`]) is different, except the auxiliary basis sets.
    pub fn new(cardinal_numbers: [u32; 2], inputs: [&CalculationInput; 2]) -> Result<Self, ExtrapolationError> {
        let [smaller, larger] = cardinal_numbers;
        if smaller < 2 || larger <= smaller {
            return Err(ExtrapolationError::CardinalNumbers { smaller, larger });
        }
        let [first, second] = inputs;
        if first.basis == second.basis {
            return Err(ExtrapolationError::SameBasis);
        }
        let mut second_in_first_basis = second.clone();
        second_in_first_basis.basis = first.basis.clone();
        // An auxiliary basis set belongs to a basis set. If only one input has any, the storage of
        // the integrals is different, which is still found.
        second_in_first_basis.integrals.auxiliary_basis = first.integrals.auxiliary_basis.clone();
        if let Some(section) = first.difference(&second_in_first_basis) {
            return Err(ExtrapolationError::OtherInput { section });
        }
        let basis_set = |cardinal_number, input: &CalculationInput| ExtrapolatedBasis {
            cardinal_number,
            basis: input.basis.clone(),
        };
        Ok(Self {
            basis_sets: [basis_set(smaller, first), basis_set(larger, second)],
        })
    }

    /// Returns the basis sets.
    pub fn basis_sets(&self) -> &[ExtrapolatedBasis; 2] {
        &self.basis_sets
    }

    /// Returns the extrapolated energies of a molecule.
    pub fn energies(&self, energies: [&Energies; 2]) -> Energies {
        let [_, larger] = energies;
        // The same in both basis sets.
        let nuclear_repulsion = larger.total - larger.electronic;
        let InteractionEnergy {
            total,
            hartree_fock,
            correlation,
            triples: _,
        } = self.parts(energies.map(|energy| (energy.total, energy.hartree_fock, energy.correlation)));
        Energies {
            total,
            electronic: total - nuclear_repulsion,
            hartree_fock,
            correlation,
        }
    }

    /// Returns the extrapolated interaction energy.
    pub fn interaction_energy(&self, energies: [&InteractionEnergy; 2]) -> InteractionEnergy {
        InteractionEnergy {
            triples: self.triples(energies.map(|energy| energy.triples)),
            ..self.parts(energies.map(|energy| (energy.total, energy.hartree_fock, energy.correlation)))
        }
    }

    /// Returns the extrapolated part of the correction (T) in a correlation energy, or `None` if
    /// one is missing.
    ///
    /// It is extrapolated like the correlation energy, so that the difference of both is the
    /// extrapolated energy of CCSD.
    pub fn triples(&self, energies: [Option<f64>; 2]) -> Option<f64> {
        let [smaller, larger] = energies;
        Some(self.correlation_limit([smaller?, larger?]))
    }

    /// Extrapolates the parts of energies, given as total, Hartree–Fock and correlation energy. The
    /// last two are absent if the total energy is that of Hartree–Fock. `triples` is left out.
    fn parts(&self, energies: [(f64, Option<f64>, Option<f64>); 2]) -> InteractionEnergy {
        let hartree_fock = self.hartree_fock_limit(energies.map(|(total, hartree_fock, _)| hartree_fock.unwrap_or(total)));
        let [(.., smaller), (.., larger)] = energies;
        let correlation = smaller
            .zip(larger)
            .map(|(smaller, larger)| self.correlation_limit([smaller, larger]));
        InteractionEnergy {
            total: hartree_fock + correlation.unwrap_or(0.0),
            hartree_fock: correlation.map(|_| hartree_fock),
            correlation,
            triples: None,
        }
    }

    fn hartree_fock_limit(&self, energies: [f64; 2]) -> f64 {
        self.limit(energies, |x| (-HARTREE_FOCK_EXPONENT * x).exp())
    }

    fn correlation_limit(&self, energies: [f64; 2]) -> f64 {
        self.limit(energies, |x| x.powi(-3))
    }

    /// Returns `E_∞` of `E_X = E_∞ + C error(X)` through both `energies`.
    fn limit(&self, [smaller, larger]: [f64; 2], error: impl Fn(f64) -> f64) -> f64 {
        let [error_smaller, error_larger] = self
            .basis_sets
            .each_ref()
            .map(|basis_set| error(f64::from(basis_set.cardinal_number)));
        // As a change of the larger energy, so that the rounding error is that of the difference.
        larger + (larger - smaller) * error_larger / (error_smaller - error_larger)
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::input::tests::parse;

    /// An input for He in the basis set of the file `basis`, with `extra` entries.
    fn input(basis: &str, extra: &str) -> CalculationInput {
        parse(&format!(
            "{{ molecule: {{ charge: 0, multiplicity: 1, unit: 'bohr', atoms: [{{ element: 'He', position: [0, 0, 0] }}] }},
                basis: {{ file: '{basis}' }}, method: 'rhf', {extra} }}"
        ))
        .unwrap()
    }

    fn extrapolation(cardinal_numbers: [u32; 2]) -> Extrapolation {
        Extrapolation::new(cardinal_numbers, [&input("a.json", ""), &input("b.json", "")]).unwrap()
    }

    #[test]
    fn test_energies_of_the_assumed_form() {
        // Hartree–Fock −2.5 + 0.3 exp(−1.63 X), correlation −0.25 + 0.4 X⁻³, repulsion 1.5.
        let energies = |x: f64| {
            let hartree_fock = -2.5 + 0.3 * (-1.63 * x).exp();
            let correlation = -0.25 + 0.4 / (x * x * x);
            Energies {
                total: hartree_fock + correlation,
                electronic: hartree_fock + correlation - 1.5,
                hartree_fock: Some(hartree_fock),
                correlation: Some(correlation),
            }
        };
        for (x, y) in [(2, 3), (3, 4), (4, 5), (3, 5)] {
            let pair = [energies(f64::from(x)), energies(f64::from(y))];
            let limit = extrapolation([x, y]).energies(pair.each_ref());
            assert_approx_eq!(abs => limit.hartree_fock.unwrap(), -2.5, 1e-14, "{x}, {y}");
            assert_approx_eq!(abs => limit.correlation.unwrap(), -0.25, 1e-14, "{x}, {y}");
            assert_approx_eq!(abs => limit.total, -2.75, 1e-14, "{x}, {y}");
            assert_approx_eq!(abs => limit.electronic, -4.25, 1e-14, "{x}, {y}");
        }
    }

    #[test]
    fn test_correlation_weights() {
        // (64 E₄ − 27 E₃) / 37
        let limit = extrapolation([3, 4]).correlation_limit([-0.037, -0.074]);
        assert_approx_eq!(abs => limit, -0.101, 1e-15);

        let energy = |correlation, triples| InteractionEnergy {
            total: 1.0 + correlation,
            hartree_fock: Some(1.0),
            correlation: Some(correlation),
            triples,
        };
        let limit =
            |smaller, larger| extrapolation([3, 4]).interaction_energy([&energy(-0.37, smaller), &energy(-0.74, larger)]);
        let with_triples = limit(Some(-0.037), Some(-0.074));
        assert_approx_eq!(abs => with_triples.triples.unwrap(), -0.101, 1e-15);
        assert_approx_eq!(abs => with_triples.correlation.unwrap(), -1.01, 1e-14);
        assert_eq!(limit(None, None).triples, None);
    }

    #[test]
    fn test_without_correlation() {
        let energy = |total| InteractionEnergy {
            total,
            hartree_fock: None,
            correlation: None,
            triples: None,
        };
        let extrapolation = extrapolation([3, 4]);
        let limit = extrapolation.interaction_energy([&energy(2e-5), &energy(1e-5)]);
        assert_eq!(limit, energy(extrapolation.hartree_fock_limit([2e-5, 1e-5])));
        assert_approx_eq!(limit.total, 1e-5 - 1e-5 / (1.63f64.exp() - 1.0), 1e-14);
    }

    #[test]
    fn test_errors() {
        let error =
            |cardinal_numbers, inputs: [&CalculationInput; 2]| Extrapolation::new(cardinal_numbers, inputs).unwrap_err();
        let (a, b) = (input("a.json", ""), input("b.json", ""));
        for [smaller, larger] in [[1, 2], [3, 3], [4, 3]] {
            assert_eq!(
                error([smaller, larger], [&a, &b]),
                ExtrapolationError::CardinalNumbers { smaller, larger }
            );
        }
        assert_eq!(error([3, 4], [&a, &a]), ExtrapolationError::SameBasis);
        for (extra, section) in [
            ("correlation: { method: 'mp2' }", "correlation"),
            ("integrals: { storage: 'density_fitting' }", "integrals"),
        ] {
            let other = input("b.json", extra);
            assert_eq!(error([3, 4], [&a, &other]), ExtrapolationError::OtherInput { section });
        }
    }

    #[test]
    fn test_auxiliary_basis_sets_may_differ() {
        let [a, b] = ["a", "b"].map(|name| {
            let auxiliary = format!("auxiliary_basis: {{ file: '{name}-jkfit.json' }}");
            input(
                &format!("{name}.json"),
                &format!("integrals: {{ storage: 'density_fitting', {auxiliary} }}"),
            )
        });
        let extrapolation = Extrapolation::new([3, 4], [&a, &b]).unwrap();
        let [smaller, larger] = extrapolation.basis_sets();
        assert_eq!((smaller.cardinal_number, &smaller.basis), (3, &a.basis));
        assert_eq!((larger.cardinal_number, &larger.basis), (4, &b.basis));
    }
}
