//! How functions of a symmetry multiply, which decides which integrals vanish.

use std::ops::Mul;

use crate::{
    Component,
    LinearLabel,
    Parity,
    Reflection,
    SymmetryLabel,
};

/// An irreducible representation ("irrep") of the symmetry operations that change real functions
/// at most by a sign.
///
/// The irrep of a product of functions is the product of their irreps. An integral over a product
/// of functions vanishes unless the product of all irreps is [`Irrep::IDENTITY`], if the operator
/// has the symmetry of the molecule. The electron-repulsion integral `(pq|rs)` over real functions,
/// for example, vanishes unless this holds for `p`, `q`, `r` and `s`.
///
/// [`SymmetryLabel::irrep`] gives the irrep of a function. For a linear molecule there are fewer
/// irreps than labels, because rotations by any angle mix the two functions of a `Λ > 0` pair. Only
/// these operations are left:
///
/// - the rotation by 180° about the axis, under which functions of odd `Λ` change their sign,
/// - the reflection that distinguishes the two [`Component`]s,
/// - the inversion, if there is a centre.
///
/// So `σg` and `δgx` have the same irrep, and there are at most eight. A plane has two, and without
/// symmetry there is one.
///
/// Irreps can only be multiplied if they belong to the same symmetry, which is not checked. Their
/// order has no meaning, but puts [`Irrep::IDENTITY`] first.
///
/// # Examples
///
/// ```
/// use qc_symmetry::{
///     Irrep,
///     SymmetryLabel,
/// };
///
/// let irrep = |label: &str| label.parse::<SymmetryLabel>().unwrap().irrep();
/// // The dipole moment between σg and πux orbitals is along x, the other direction of the pair
/// // vanishes.
/// assert_eq!(irrep("σg") * irrep("πux") * irrep("πux"), Irrep::IDENTITY);
/// assert_ne!(irrep("σg") * irrep("πuy") * irrep("πux"), Irrep::IDENTITY);
/// // cos φ · sin φ = sin(2φ) / 2
/// assert_eq!(irrep("πux") * irrep("πuy"), irrep("δgy"));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Irrep {
    /// One bit for each operation, set if it changes the sign.
    signs: u8,
}

impl Irrep {
    /// The irrep of functions that no operation changes, such as `σg` and a′.
    pub const IDENTITY: Self = Self { signs: 0 };

    /// Returns the irrep whose product with `self` is [`Irrep::IDENTITY`], which is that of the
    /// complex conjugate functions.
    ///
    /// For real functions it is `self`.
    #[must_use]
    pub fn inverse(self) -> Self {
        self
    }
}

impl Mul for Irrep {
    type Output = Self;

    /// Returns the irrep of the product of two functions.
    #[expect(clippy::suspicious_arithmetic_impl, reason = "signs multiply by the xor of their bits")]
    fn mul(self, other: Self) -> Self {
        // Two changes of the sign cancel.
        Self {
            signs: self.signs ^ other.signs,
        }
    }
}

impl SymmetryLabel {
    /// Returns the irrep of functions with this label.
    ///
    /// # Panics
    ///
    /// Panics for a species that stands for both functions of a `Λ > 0` pair, such as `πu`, because
    /// they have different irreps.
    pub fn irrep(self) -> Irrep {
        let changes = match self {
            Self::A => [false; 3],
            Self::Planar(reflection) => [reflection == Reflection::Odd, false, false],
            Self::Linear(LinearLabel {
                lambda,
                parity,
                component,
            }) => {
                assert!(
                    lambda == 0 || component.is_some(),
                    "{self} stands for two functions with different irreps"
                );
                [
                    lambda % 2 == 1,
                    component == Some(Component::Y),
                    parity == Some(Parity::Ungerade),
                ]
            }
        };
        let signs = changes.iter().fold(0, |signs, &change| 2 * signs + u8::from(change));
        Irrep { signs }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn linear(lambda: u32, parity: Option<Parity>, component: Component) -> Irrep {
        let component = (lambda > 0).then_some(component);
        SymmetryLabel::Linear(LinearLabel {
            lambda,
            parity,
            component,
        })
        .irrep()
    }

    #[test]
    fn test_products_of_linear_functions() {
        // 2 cos(mφ) cos(nφ) = cos((m − n)φ) + cos((m + n)φ), and likewise with sines, so both
        // terms have the irrep of the product. The inversion acts on the factors separately.
        use Component::{
            X,
            Y,
        };
        use Parity::{
            Gerade,
            Ungerade,
        };
        let parities = [
            [None; 3],
            [Some(Gerade); 3],
            [Some(Gerade), Some(Ungerade), Some(Ungerade)],
            [Some(Ungerade), Some(Gerade), Some(Ungerade)],
            [Some(Ungerade), Some(Ungerade), Some(Gerade)],
        ];
        for [first, second, product] in parities {
            for m in 0..6_u32 {
                for n in 0..6_u32 {
                    for (a, b, component) in [(X, X, X), (X, Y, Y), (Y, X, Y), (Y, Y, X)] {
                        // sin(0) is no function.
                        if (m == 0 && a == Y) || (n == 0 && b == Y) {
                            continue;
                        }
                        let computed = linear(m, first, a) * linear(n, second, b);
                        for lambda in [m.abs_diff(n), m + n] {
                            if lambda > 0 || component == X {
                                let expected = linear(lambda, product, component);
                                assert_eq!(computed, expected, "{m}{a:?} {n}{b:?} {product:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_numbers_of_irreps() {
        let count = |labels: &[&str]| {
            let irreps: BTreeSet<Irrep> = labels
                .iter()
                .map(|label| label.parse::<SymmetryLabel>().unwrap().irrep())
                .collect();
            for &irrep in &irreps {
                assert_eq!(irrep * irrep.inverse(), Irrep::IDENTITY);
                assert_eq!(irrep * Irrep::IDENTITY, irrep);
            }
            assert_eq!(irreps.first(), Some(&Irrep::IDENTITY));
            irreps.len()
        };
        assert_eq!(count(&["a"]), 1);
        assert_eq!(count(&["a′", "a″"]), 2);
        assert_eq!(count(&["σ", "πx", "πy", "δx", "δy", "φx", "φy"]), 4);
        assert_eq!(
            count(&["σg", "σu", "πgx", "πgy", "πux", "πuy", "δgx", "δgy", "δux", "δuy"]),
            8
        );
    }

    #[test]
    #[should_panic(expected = "πu stands for two functions with different irreps")]
    fn test_pair_panics() {
        "πu".parse::<SymmetryLabel>().unwrap().irrep();
    }
}
