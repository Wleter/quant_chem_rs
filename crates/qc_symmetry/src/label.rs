//! Labels of symmetry blocks.

use std::fmt;

/// The symmetry species of a block of functions or of an orbital.
///
/// Labels are ordered, and [`SymmetryAdaptedBasis`](crate::SymmetryAdaptedBasis) sorts its blocks
/// in this order. They display in the lower case used for orbitals: `a`, `σg`, `πux`, `δy`, `a′`.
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
    /// Which of the two functions of a `Λ > 0` pair, `None` for `Λ = 0`.
    pub component: Option<Component>,
}

/// The behaviour of a function under inversion through the centre of the molecule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Parity {
    /// Even (g).
    Gerade,
    /// Odd (u).
    Ungerade,
}

/// One of the two functions of a pair with `Λ > 0`, which have equal energies.
///
/// With `φ` the azimuth about the axis, measured from
/// [`LinearSymmetry::perpendicular`](crate::LinearSymmetry::perpendicular), a function goes as
/// `cos(Λφ)` or `sin(Λφ)`. Every operator that commutes with the symmetry has no elements between
/// the two, and equal matrices within each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Component {
    /// `cos(Λφ)`, even under reflection in the plane of the axis and the perpendicular direction.
    X,
    /// `sin(Λφ)`, odd under that reflection.
    Y,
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

impl fmt::Display for LinearLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const LETTERS: [&str; 7] = ["σ", "π", "δ", "φ", "γ", "η", "ι"];
        match LETTERS.get(self.lambda as usize) {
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
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }
}
