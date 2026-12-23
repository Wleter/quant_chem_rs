//! Chemical elements, identified by atomic number and symbol.

#[rustfmt::skip]
mod isotope_masses;

use std::fmt;
use std::str::FromStr;

use schemars::JsonSchema;
use serde::{
    Deserialize,
    Serialize,
};
use thiserror::Error;

use self::isotope_masses::MOST_ABUNDANT_ISOTOPE_MASSES;

/// Element symbols, index `Z − 1` holds the symbol of atomic number `Z`.
const SYMBOLS: [&str; 118] = [
    "H", "He", // period 1
    "Li", "Be", "B", "C", "N", "O", "F", "Ne", // period 2
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", // period 3
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br",
    "Kr", // period 4
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",
    "Xe", // period 5
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",
    "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", // period 6
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg",
    "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og", // period 7
];

/// A chemical element from hydrogen (`Z = 1`) to oganesson (`Z = 118`).
///
/// # Examples
///
/// ```
/// use qc_molecule::Element;
///
/// let oxygen: Element = "O".parse().unwrap();
/// assert_eq!(oxygen.atomic_number(), 8);
/// assert_eq!(oxygen, Element::from_atomic_number(8).unwrap());
/// assert_eq!(oxygen.to_string(), "O");
/// ```
///
/// # Serialisation
///
/// An element is (de)serialised as its symbol. Deserialisation ignores ASCII case like
/// [`Element::from_symbol`]. The JSON Schema is stricter: it lists the symbols in conventional
/// capitalisation, so that editors suggest and enforce them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
#[serde(try_from = "String", into = "String")]
#[schemars(
    description = "Element symbol, e.g. \"H\" or \"He\".",
    extend("enum" = SYMBOLS.as_slice())
)]
pub struct Element {
    /// Always in `1..=118`.
    atomic_number: u8,
}

impl Element {
    /// Returns the element with atomic number `z`, or `None` unless `1 ≤ z ≤ 118`.
    pub const fn from_atomic_number(z: u8) -> Option<Self> {
        if z >= 1 && z as usize <= SYMBOLS.len() {
            Some(Self { atomic_number: z })
        } else {
            None
        }
    }

    /// Returns the element with the given symbol, compared ignoring ASCII case (`"he"`, `"HE"`
    /// and `"He"` all give helium), or `None` if there is no such element.
    pub fn from_symbol(symbol: &str) -> Option<Self> {
        let index = SYMBOLS.iter().position(|s| s.eq_ignore_ascii_case(symbol))?;

        Some(Self {
            atomic_number: index as u8 + 1,
        })
    }

    /// Returns the atomic number `Z`.
    pub const fn atomic_number(self) -> u8 {
        self.atomic_number
    }

    /// Returns the symbol in its conventional capitalisation, e.g. `"He"`.
    pub const fn symbol(self) -> &'static str {
        SYMBOLS[self.atomic_number as usize - 1]
    }

    /// Returns the mass of the most abundant isotope as a neutral atom, in unified atomic mass
    /// units, or `None` if the element has no characteristic natural abundance (Tc, Pm, and Po
    /// onwards except Th, Pa and U).
    ///
    /// The masses have 6 decimals.
    pub const fn most_abundant_isotope_mass(self) -> Option<f64> {
        MOST_ABUNDANT_ISOTOPE_MASSES[self.atomic_number as usize - 1]
    }
}

impl fmt::Display for Element {
    /// Writes the element symbol.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

/// Error returned when parsing an [`Element`] from a string that is not an element symbol.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error("unknown element symbol `{0}`")]
pub struct UnknownElementError(pub String);

impl FromStr for Element {
    type Err = UnknownElementError;

    /// Parses an element symbol, see [`Element::from_symbol`].
    fn from_str(symbol: &str) -> Result<Self, Self::Err> {
        Self::from_symbol(symbol).ok_or_else(|| UnknownElementError(symbol.to_owned()))
    }
}

impl TryFrom<String> for Element {
    type Error = UnknownElementError;

    /// Parses an element symbol, see [`Element::from_symbol`]. Used by deserialisation.
    fn try_from(symbol: String) -> Result<Self, Self::Error> {
        symbol.parse()
    }
}

impl From<Element> for String {
    /// Returns the element symbol. Used by serialisation.
    fn from(element: Element) -> Self {
        element.symbol().to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_numbers_and_symbols_round_trip() {
        for z in 1..=118 {
            let element = Element::from_atomic_number(z).unwrap();
            assert_eq!(element.atomic_number(), z);
            assert_eq!(Element::from_symbol(element.symbol()), Some(element));
        }
    }

    #[test]
    fn known_atomic_numbers() {
        // Spot checks across all periods, guarding against a shifted symbol table.
        let expected = [
            ("H", 1),
            ("Ne", 10),
            ("Ar", 18),
            ("Fe", 26),
            ("Kr", 36),
            ("I", 53),
            ("Xe", 54),
            ("La", 57),
            ("Lu", 71),
            ("Au", 79),
            ("Rn", 86),
            ("U", 92),
            ("Lr", 103),
            ("Og", 118),
        ];
        for (symbol, z) in expected {
            assert_eq!(Element::from_symbol(symbol).map(Element::atomic_number), Some(z), "{symbol}");
        }
    }

    #[test]
    fn most_abundant_isotope_masses() {
        // Atomic Mass Evaluation 2020, rounded. The table is older, which changes the last digits
        // of heavy elements.
        let expected = [
            ("H", 1.007825),
            ("He", 4.002603),
            ("Li", 7.016003),
            ("O", 15.994915),
            ("K", 38.963706),
            ("Rb", 84.911790),
            ("Sr", 87.905612),
            ("Cs", 132.905452),
            ("U", 238.050787),
        ];
        for (symbol, mass) in expected {
            let element = Element::from_symbol(symbol).unwrap();
            let difference = element.most_abundant_isotope_mass().unwrap() - mass;
            assert!(difference.abs() < 1e-5, "{symbol}: {difference}");
        }
        for symbol in ["Tc", "Pm", "Po", "Ra", "Np", "Og"] {
            assert_eq!(
                Element::from_symbol(symbol).unwrap().most_abundant_isotope_mass(),
                None,
                "{symbol}"
            );
        }
        // A nuclide weighs nearly a whole number of units, unlike an average over isotopes.
        for mass in MOST_ABUNDANT_ISOTOPE_MASSES.into_iter().flatten() {
            assert!((mass - mass.round()).abs() < 0.1, "{mass}");
        }
    }

    #[test]
    fn symbols_are_unique() {
        for (i, a) in SYMBOLS.iter().enumerate() {
            for b in &SYMBOLS[i + 1..] {
                assert!(!a.eq_ignore_ascii_case(b), "{a} and {b}");
            }
        }
    }

    #[test]
    fn symbol_case_is_ignored() {
        let helium = Element::from_atomic_number(2).unwrap();
        for symbol in ["He", "he", "HE", "hE"] {
            assert_eq!(symbol.parse(), Ok(helium), "{symbol}");
        }
        assert_eq!(helium.to_string(), "He");
    }

    #[test]
    fn invalid_input_is_rejected() {
        assert_eq!(Element::from_atomic_number(0), None);
        assert_eq!(Element::from_atomic_number(119), None);

        for symbol in ["", "X", "Xx", " H", "H1", "Oxygen"] {
            assert_eq!(symbol.parse::<Element>(), Err(UnknownElementError(symbol.to_owned())));
        }
        assert_eq!(
            "Xx".parse::<Element>().unwrap_err().to_string(),
            "unknown element symbol `Xx`"
        );
    }
}
