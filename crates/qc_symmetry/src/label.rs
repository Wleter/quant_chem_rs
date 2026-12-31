//! Labels of symmetry blocks.

use std::fmt;
use std::str::FromStr;

use thiserror::Error;

/// The symmetry species of a block of functions or of an orbital.
///
/// Labels are ordered, and [`SymmetryAdaptedBasis`](crate::SymmetryAdaptedBasis) sorts its blocks
/// in this order. They display in the lower case used for orbitals: `a`, `σg`, `πux`, `δy`, `πu+`,
/// `a′`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SymmetryLabel {
    /// No symmetry: every function belongs to one block.
    A,
    /// A block of a linear molecule.
    Linear(LinearLabel),
    /// A block of a planar molecule.
    Planar(Reflection),
}

/// The behaviour of a function under reflection in the plane of a planar molecule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reflection {
    /// Even (a′).
    Even,
    /// Odd (a″).
    Odd,
}

/// The symmetry species of a function of a linear molecule.
///
/// Fields are compared in their order, so blocks sort by `Λ` first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LinearLabel {
    /// The angular momentum `Λ = |m|` about the axis: 0 for σ, 1 for π, 2 for δ, …
    pub lambda: u32,
    /// The behaviour under inversion, if the molecule has an inversion centre.
    pub parity: Option<Parity>,
    /// Which of the two functions of a `Λ > 0` pair, `None` for `Λ = 0` and for the pair as a
    /// whole.
    pub component: Option<Component>,
}

impl SymmetryLabel {
    /// Returns the symmetry species, whose functions have equal energies.
    ///
    /// The real functions of a `Λ > 0` pair share one, the label
    /// [`without_component`](Self::without_component): `πu` for `πux` and `πuy`. Functions with a
    /// definite angular momentum, such as `πu+` and `πu−`, can have different energies, so each
    /// label is its own species. Other labels are returned unchanged too.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_symmetry::{
    ///     Component,
    ///     LinearLabel,
    ///     Parity,
    ///     SymmetryLabel,
    /// };
    ///
    /// let pi_ux = SymmetryLabel::Linear(LinearLabel {
    ///     lambda: 1,
    ///     parity: Some(Parity::Ungerade),
    ///     component: Some(Component::X),
    /// });
    /// assert_eq!(pi_ux.species().to_string(), "πu");
    /// ```
    pub fn species(self) -> Self {
        match self {
            Self::Linear(LinearLabel {
                component: Some(Component::Plus | Component::Minus),
                ..
            }) => self,
            _ => self.without_component(),
        }
    }

    /// Returns the label without the [`Component`], which is that of a `Λ > 0` pair as a whole:
    /// `πu` for `πux`, `πuy`, `πu+` and `πu−`. Other labels are returned unchanged.
    pub fn without_component(self) -> Self {
        match self {
            Self::Linear(label) => Self::Linear(LinearLabel {
                component: None,
                ..label
            }),
            other => other,
        }
    }

    /// Returns the label of the complex conjugate functions: `πu−` for `πu+` and the other way
    /// round. Real functions keep their label.
    pub fn conjugate(self) -> Self {
        let component = |component| match component {
            Component::Plus => Component::Minus,
            Component::Minus => Component::Plus,
            real => real,
        };
        match self {
            Self::Linear(label) => Self::Linear(LinearLabel {
                component: label.component.map(component),
                ..label
            }),
            other => other,
        }
    }

    /// Returns the labels of the functions of the [`species`](Self::species) of `self`: those of
    /// both real functions of a `Λ > 0` pair, such as `πux` and `πuy` for `πu` or `πuy`, otherwise
    /// the species itself.
    pub fn components(self) -> Vec<Self> {
        match self.species() {
            species @ Self::Linear(LinearLabel { component: Some(_), .. }) => vec![species],
            Self::Linear(label) if label.lambda > 0 => [Component::X, Component::Y]
                .map(|component| {
                    Self::Linear(LinearLabel {
                        component: Some(component),
                        ..label
                    })
                })
                .into(),
            other => vec![other],
        }
    }
}

/// The behaviour of a function under inversion through the centre of the molecule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Parity {
    /// Even (g).
    Gerade,
    /// Odd (u).
    Ungerade,
}

/// One of the two functions of a pair with `Λ > 0`.
///
/// With `φ` the azimuth about the axis, measured from
/// [`LinearSymmetry::perpendicular`](crate::LinearSymmetry::perpendicular), the functions go as
/// `cos(Λφ)` and `sin(Λφ)`, or as `exp(iΛφ)` and `exp(−iΛφ)` in a symmetry
/// [`with_axial_orbitals`](crate::LinearSymmetry::with_axial_orbitals). An operator that commutes
/// with all operations of the symmetry has no elements between the two, and equal matrices within
/// each. The Fock matrix of electrons with an angular momentum about the axis commutes with the
/// rotations but not with the reflections, so its matrices for `Λ` and `−Λ` differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Component {
    /// `cos(Λφ)`, even under reflection in the plane of the axis and the perpendicular direction.
    X,
    /// `sin(Λφ)`, odd under that reflection.
    Y,
    /// `exp(iΛφ)`, with the angular momentum `m = Λ` about the axis.
    Plus,
    /// `exp(−iΛφ)`, with the angular momentum `m = −Λ` about the axis.
    Minus,
}

impl fmt::Display for SymmetryLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::A => f.write_str("a"),
            Self::Linear(label) => label.fmt(f),
            Self::Planar(Reflection::Even) => f.write_str("a′"),
            Self::Planar(Reflection::Odd) => f.write_str("a″"),
        }
    }
}

/// The letters of `Λ = 0, 1, …`; larger `Λ` are written `Λ7`.
const LAMBDA_LETTERS: [&str; 7] = ["σ", "π", "δ", "φ", "γ", "η", "ι"];

impl fmt::Display for LinearLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match LAMBDA_LETTERS.get(self.lambda as usize) {
            Some(letter) => f.write_str(letter)?,
            None => write!(f, "Λ{}", self.lambda)?,
        }
        match self.parity {
            Some(Parity::Gerade) => f.write_str("g")?,
            Some(Parity::Ungerade) => f.write_str("u")?,
            None => {}
        }
        match self.component {
            Some(Component::X) => f.write_str("x"),
            Some(Component::Y) => f.write_str("y"),
            Some(Component::Plus) => f.write_str("+"),
            Some(Component::Minus) => f.write_str("−"),
            None => Ok(()),
        }
    }
}

/// Error returned when parsing a [`SymmetryLabel`] from a string.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error(
    "`{0}` is not a symmetry label; write labels as in the output (a, a′, a″, σg, πu, δx, π+) or in \
     ASCII (a', a'', sigma_g, pi_u, delta_x, pi+)"
)]
pub struct ParseSymmetryLabelError(pub String);

impl FromStr for SymmetryLabel {
    type Err = ParseSymmetryLabelError;

    /// Parses a label in the form [`Display`](fmt::Display) writes it, such as `a′` (U+2032),
    /// `a″` (U+2033), `σg`, `πu`, `πux` or `π−` (U+2212), or in its ASCII form, for typing:
    ///
    /// - `a'` and `a''` for `a′` and `a″`;
    /// - the name of the Greek letter (`sigma`, `pi`, `delta`, `phi`, `gamma`, `eta`, `iota`, and
    ///   `lambda7` for `Λ7`), followed by `_` and the rest if there is one: `sigma_g`, `pi_ux`,
    ///   `delta_x`, `sigma`. A sign alone needs no `_`: `pi+`, `pi-`, but `pi_u+`.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_symmetry::SymmetryLabel;
    ///
    /// let pi_u: SymmetryLabel = "πu".parse().unwrap();
    /// assert_eq!(pi_u.to_string(), "πu");
    /// assert_eq!("pi_u".parse(), Ok(pi_u));
    /// assert_eq!("a''".parse::<SymmetryLabel>().unwrap().to_string(), "a″");
    /// assert!("pu".parse::<SymmetryLabel>().is_err());
    /// ```
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let label = match text {
            "a" => Some(Self::A),
            "a′" | "a'" => Some(Self::Planar(Reflection::Even)),
            "a″" | "a''" => Some(Self::Planar(Reflection::Odd)),
            _ => parse_linear(text).map(Self::Linear),
        };
        label.ok_or_else(|| ParseSymmetryLabelError(text.to_owned()))
    }
}

/// ASCII names of the letters in [`LAMBDA_LETTERS`].
const LAMBDA_NAMES: [&str; 7] = ["sigma", "pi", "delta", "phi", "gamma", "eta", "iota"];

/// Parses `σ`, `πu`, `δgx`, `Λ7`, `sigma`, `pi_u`, `delta_gx`, `lambda7` and the like, or returns
/// `None`.
fn parse_linear(text: &str) -> Option<LinearLabel> {
    // The Greek form has the parity and component right after the letter, the ASCII form after
    // an underscore.
    let (lambda, suffix) = match split_lambda(text, &LAMBDA_LETTERS, "Λ") {
        Some(found) => found,
        None => {
            let (lambda, rest) = split_lambda(text, &LAMBDA_NAMES, "lambda")?;
            match rest.strip_prefix('_') {
                Some(suffix) if !suffix.is_empty() => (lambda, suffix),
                None if ["", "+", "-", "−"].contains(&rest) => (lambda, rest),
                _ => return None,
            }
        }
    };

    let (parity, rest) = match suffix.as_bytes().first() {
        Some(b'g') => (Some(Parity::Gerade), &suffix[1..]),
        Some(b'u') => (Some(Parity::Ungerade), &suffix[1..]),
        _ => (None, suffix),
    };
    let component = match rest {
        "" => None,
        "x" if lambda > 0 => Some(Component::X),
        "y" if lambda > 0 => Some(Component::Y),
        "+" if lambda > 0 => Some(Component::Plus),
        "−" | "-" if lambda > 0 => Some(Component::Minus),
        _ => return None,
    };

    Some(LinearLabel {
        lambda,
        parity,
        component,
    })
}

/// Splits `text` into `Λ` and the rest: `Λ` from the start of `text`, which is one of `names`
/// (`Λ = 0, 1, …`) or `numbered` followed by `Λ ≥ 7` without leading zeros (`Λ7`, `lambda12`).
fn split_lambda<'a>(text: &'a str, names: &[&str; 7], numbered: &str) -> Option<(u32, &'a str)> {
    let named = names
        .iter()
        .enumerate()
        .find_map(|(lambda, name)| Some((lambda as u32, text.strip_prefix(name)?)));
    if named.is_some() {
        return named;
    }

    let digits = text.strip_prefix(numbered)?;
    let end = digits.find(|c: char| !c.is_ascii_digit()).unwrap_or(digits.len());
    let lambda: u32 = digits[..end].parse().ok()?;
    // Below 7 the letters are used, so `Λ1` is not a label.
    if (lambda as usize) < names.len() || digits.starts_with('0') {
        return None;
    }
    Some((lambda, &digits[end..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_inverts_display() {
        let mut labels = vec![
            SymmetryLabel::A,
            SymmetryLabel::Planar(Reflection::Even),
            SymmetryLabel::Planar(Reflection::Odd),
        ];
        for lambda in [0, 1, 2, 6, 7, 12] {
            for parity in [None, Some(Parity::Gerade), Some(Parity::Ungerade)] {
                let components: &[Option<Component>] = if lambda == 0 {
                    &[None]
                } else {
                    &[
                        None,
                        Some(Component::X),
                        Some(Component::Y),
                        Some(Component::Plus),
                        Some(Component::Minus),
                    ]
                };
                labels.extend(components.iter().map(|&component| linear(lambda, parity, component)));
            }
        }
        for label in labels {
            assert_eq!(label.to_string().parse(), Ok(label), "{label}");
        }
    }

    #[test]
    fn test_parse_ascii() {
        for (ascii, greek) in [
            ("a'", "a′"),
            ("a''", "a″"),
            ("sigma", "σ"),
            ("sigma_g", "σg"),
            ("pi_u", "πu"),
            ("pi_ux", "πux"),
            ("pi_x", "πx"),
            ("delta_gy", "δgy"),
            ("phi_u", "φu"),
            ("gamma", "γ"),
            ("eta_g", "ηg"),
            ("iota_uy", "ιuy"),
            ("lambda7", "Λ7"),
            ("lambda12_gx", "Λ12gx"),
            ("pi+", "π+"),
            ("pi-", "π−"),
            ("pi−", "π−"),
            ("π-", "π−"),
            ("pi_u+", "πu+"),
            ("delta_g-", "δg−"),
        ] {
            assert_eq!(ascii.parse::<SymmetryLabel>(), greek.parse(), "{ascii}");
            assert_eq!(ascii.parse::<SymmetryLabel>().unwrap().to_string(), greek, "{ascii}");
        }
    }

    #[test]
    fn test_parse_rejects() {
        for text in [
            "", "A", "a'''", "a′'", "σx", "σgy", "πz", "πgg", "πxg", "Λ", "Λ1", "Λ07", "Λ7z", "σ g", "πu ", "σ_g", "sigmag",
            "sigma_", "sigma_x", "pi_", "pix", "pi__u", "Sigma_g", "lambda1", "lambda07", "lambda", "Λ7_g", "σ+", "sigma-",
            "sigma_g+", "pi++", "piu+", "πx+", "π+u",
        ] {
            assert_eq!(
                text.parse::<SymmetryLabel>(),
                Err(ParseSymmetryLabelError(text.to_owned())),
                "{text:?}"
            );
        }
        assert_eq!(
            ParseSymmetryLabelError("pu".to_owned()).to_string(),
            "`pu` is not a symmetry label; write labels as in the output (a, a′, a″, σg, πu, δx, π+) or in ASCII \
             (a', a'', sigma_g, pi_u, delta_x, pi+)"
        );
    }

    fn linear(lambda: u32, parity: Option<Parity>, component: Option<Component>) -> SymmetryLabel {
        SymmetryLabel::Linear(LinearLabel {
            lambda,
            parity,
            component,
        })
    }

    #[test]
    fn test_display() {
        assert_eq!(SymmetryLabel::A.to_string(), "a");
        assert_eq!(linear(0, Some(Parity::Gerade), None).to_string(), "σg");
        assert_eq!(linear(1, Some(Parity::Ungerade), Some(Component::X)).to_string(), "πux");
        assert_eq!(linear(2, None, Some(Component::Y)).to_string(), "δy");
        assert_eq!(linear(7, None, Some(Component::X)).to_string(), "Λ7x");
        assert_eq!(SymmetryLabel::Planar(Reflection::Even).to_string(), "a′");
        assert_eq!(SymmetryLabel::Planar(Reflection::Odd).to_string(), "a″");
    }

    #[test]
    fn test_order() {
        let mut labels = [
            linear(1, Some(Parity::Gerade), Some(Component::Y)),
            linear(0, Some(Parity::Ungerade), None),
            linear(1, Some(Parity::Gerade), Some(Component::X)),
            linear(0, Some(Parity::Gerade), None),
        ];
        labels.sort();
        let names: Vec<String> = labels.iter().map(ToString::to_string).collect();
        assert_eq!(names, ["σg", "σu", "πgx", "πgy"]);
        // Functions with ±Λ take the places of the real ones, see `SymmetryLabel::axial_irrep`.
        assert!(linear(1, None, Some(Component::Plus)) < linear(1, None, Some(Component::Minus)));
    }

    #[test]
    fn test_species() {
        let pi_gy = linear(1, Some(Parity::Gerade), Some(Component::Y));
        assert_eq!(pi_gy.species(), linear(1, Some(Parity::Gerade), None));
        assert_eq!(pi_gy.species().to_string(), "πg");
        let pair =
            [pi_gy.species(), pi_gy].map(|label| label.components().iter().map(ToString::to_string).collect::<Vec<_>>());
        assert_eq!(pair, [["πgx", "πgy"], ["πgx", "πgy"]]);
        let sigma = linear(0, None, None);
        assert_eq!(sigma.species(), sigma);
        assert_eq!(sigma.components(), [sigma]);
        let a_prime = SymmetryLabel::Planar(Reflection::Even);
        assert_eq!(a_prime.species(), a_prime);
        assert_eq!(a_prime.components(), [a_prime]);
        assert_eq!(SymmetryLabel::A.components(), [SymmetryLabel::A]);
    }

    #[test]
    fn test_species_with_angular_momentum() {
        let [plus, minus] =
            [Component::Plus, Component::Minus].map(|component| linear(1, Some(Parity::Gerade), Some(component)));
        for (label, conjugate) in [(plus, minus), (minus, plus)] {
            assert_eq!(label.species(), label);
            assert_eq!(label.components(), [label]);
            assert_eq!(label.conjugate(), conjugate);
            assert_eq!(label.without_component(), linear(1, Some(Parity::Gerade), None));
        }
        for label in ["σg", "πux", "πuy", "a″", "a"] {
            let label: SymmetryLabel = label.parse().unwrap();
            assert_eq!(label.conjugate(), label);
        }
    }
}
