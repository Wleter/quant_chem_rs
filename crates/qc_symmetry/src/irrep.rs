//! How functions of a symmetry multiply, which decides which integrals vanish.

use std::cmp::Ordering;
use std::ops::Mul;

use crate::{
    Component,
    LinearLabel,
    Parity,
    Reflection,
    SymmetryLabel,
};

/// An irreducible representation ("irrep") of symmetry operations that change a function at most by
/// a factor.
///
/// The irrep of a product of functions is the product of their irreps. An integral over a product
/// of functions vanishes unless the product of all irreps is [`Irrep::IDENTITY`], if the operator
/// has the symmetry of the molecule. The electron-repulsion integral `(pq|rs)` over functions
/// without complex conjugation, for example, vanishes unless this holds for `p`, `q`, `r` and `s`.
///
/// # Real functions
///
/// [`SymmetryLabel::irrep`] gives the irrep of a real function, which the operations change at most
/// by a sign. For a linear molecule there are fewer irreps than labels, because rotations by any
/// angle mix the two functions of a `Λ > 0` pair. Only these operations are left:
///
/// - the rotation by 180° about the axis, under which functions of odd `Λ` change their sign,
/// - the reflection that distinguishes the two [`Component`]s,
/// - the inversion, if there is a centre.
///
/// So `σg` and `δgx` have the same irrep, and there are at most eight. A plane has two, and without
/// symmetry there is one.
///
/// # Complex functions of linear molecules
///
/// [`Irrep::axial`] gives the irrep of a function that goes as `exp(imφ)` with the azimuth `φ`
/// about the axis. A rotation by any angle changes it only by a factor, so every `m` has its own
/// irreps and more integrals vanish than for real functions. In a product the `m` are added. The
/// complex conjugate function has the [inverse](Self::inverse) irrep, with `−m`.
///
/// # Order
///
/// Irreps are ordered by `|m|`, then g before u, then `m` before `−m`. So [`Irrep::IDENTITY`] is
/// the first one. The order of the irreps of real functions has no meaning otherwise.
///
/// Irreps can only be multiplied and compared if they belong to the same symmetry and to the same
/// kind of functions, which is not checked.
///
/// # Examples
///
/// ```
/// use qc_symmetry::{
///     Irrep,
///     Parity,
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
///
/// // exp(iφ) · exp(iφ) = exp(2iφ)
/// let pi_u = Irrep::axial(1, Some(Parity::Ungerade));
/// assert_eq!(pi_u * pi_u, Irrep::axial(2, Some(Parity::Gerade)));
/// assert_eq!(pi_u.inverse(), Irrep::axial(-1, Some(Parity::Ungerade)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Irrep {
    /// The angular momentum about the axis, 0 for real functions.
    m: i32,
    /// One bit for each operation, set if it changes the sign.
    signs: u8,
}

/// The bit of [`Irrep::signs`] for the inversion.
const INVERSION: u8 = 1;

/// The bit for the reflection of a planar molecule, or the one that distinguishes the two
/// [`Component`]s of a linear one.
const REFLECTION: u8 = 2;

/// The bit for the rotation of a linear molecule by 180°.
const HALF_TURN: u8 = 4;

impl Irrep {
    /// The irrep of functions that no operation changes, such as `σg` and a′.
    pub const IDENTITY: Self = Self { m: 0, signs: 0 };

    /// Returns the irrep of functions of a linear molecule that go as `exp(imφ)` with the azimuth
    /// `φ` about the axis.
    ///
    /// `parity` is their behaviour under inversion, `None` if the molecule has no centre.
    pub fn axial(m: i32, parity: Option<Parity>) -> Self {
        let signs = if parity == Some(Parity::Ungerade) { INVERSION } else { 0 };
        Self { m, signs }
    }

    /// Returns the irrep whose product with `self` is [`Irrep::IDENTITY`], which is that of the
    /// complex conjugate functions.
    ///
    /// For real functions it is `self`.
    #[must_use]
    pub fn inverse(self) -> Self {
        Self { m: -self.m, ..self }
    }

    /// Returns the irrep of the real function whose place the complex function with this irrep
    /// takes, as described for [`SymmetryLabel::axial_irrep`].
    ///
    /// `m > 0` gives the irrep of `cos(mφ)`, and `m < 0` that of `sin(|m|φ)`. The irrep of a real
    /// function is returned unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_symmetry::SymmetryLabel;
    ///
    /// for label in ["σu", "πgx", "δuy", "a″"] {
    ///     let label: SymmetryLabel = label.parse().unwrap();
    ///     assert_eq!(label.axial_irrep().real_irrep(), label.irrep());
    /// }
    /// ```
    #[must_use]
    pub fn real_irrep(self) -> Self {
        let half_turn = if self.m % 2 == 0 { 0 } else { HALF_TURN };
        let reflection = if self.m < 0 { REFLECTION } else { 0 };
        Self {
            m: 0,
            signs: self.signs ^ half_turn ^ reflection,
        }
    }
}

impl Mul for Irrep {
    type Output = Self;

    /// Returns the irrep of the product of two functions.
    fn mul(self, other: Self) -> Self {
        Self {
            m: self.m + other.m,
            // Two changes of the sign cancel.
            signs: self.signs ^ other.signs,
        }
    }
}

impl Ord for Irrep {
    fn cmp(&self, other: &Self) -> Ordering {
        let key = |irrep: &Self| (irrep.m.unsigned_abs(), irrep.signs, irrep.m < 0);
        key(self).cmp(&key(other))
    }
}

impl PartialOrd for Irrep {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl SymmetryLabel {
    /// Returns the irrep of the real functions with this label.
    ///
    /// For functions with a definite angular momentum, such as `πu+`, it is that of the real
    /// functions whose place they take, see [`axial_irrep`](Self::axial_irrep).
    ///
    /// # Panics
    ///
    /// Panics for a species that stands for both functions of a `Λ > 0` pair, such as `πu`, because
    /// they have different irreps.
    pub fn irrep(self) -> Irrep {
        match self {
            Self::A | Self::Planar(Reflection::Even) => Irrep::IDENTITY,
            Self::Planar(Reflection::Odd) => Irrep { m: 0, signs: REFLECTION },
            Self::Linear(_) => self.axial_irrep().real_irrep(),
        }
    }

    /// Returns the irrep of the complex function that takes the place of the real functions with
    /// this label.
    ///
    /// The two functions `c` and `s` of a `Λ > 0` pair, which go as `cos(Λφ)` and `sin(Λφ)`, are
    /// combined into `(c ± i s)/√2`, which go as `exp(±iΛφ)`. The one with `m = Λ` takes the place
    /// of `c` ([`Component::X`]), and the one with `m = −Λ` that of `s` ([`Component::Y`]). The
    /// labels [`Component::Plus`] and [`Component::Minus`] are those of these complex functions
    /// themselves. All other functions stay real. Without a linear symmetry this is the same as
    /// [`irrep`](Self::irrep).
    ///
    /// # Panics
    ///
    /// Panics for a species that stands for both functions of a `Λ > 0` pair, such as `πu`.
    ///
    /// # Examples
    ///
    /// ```
    /// use qc_symmetry::{
    ///     Irrep,
    ///     Parity,
    ///     SymmetryLabel,
    /// };
    ///
    /// let irrep = |label: &str| label.parse::<SymmetryLabel>().unwrap().axial_irrep();
    /// assert_eq!(irrep("πux"), Irrep::axial(1, Some(Parity::Ungerade)));
    /// assert_eq!(irrep("πuy"), irrep("πux").inverse());
    /// ```
    pub fn axial_irrep(self) -> Irrep {
        let Self::Linear(LinearLabel {
            lambda,
            parity,
            component,
        }) = self
        else {
            return self.irrep();
        };
        assert!(
            lambda == 0 || component.is_some(),
            "{self} stands for two functions with different irreps"
        );
        let m = i32::try_from(lambda).expect("Λ is at most the largest angular momentum of a shell");
        let is_negative = matches!(component, Some(Component::Y | Component::Minus));
        Irrep::axial(if is_negative { -m } else { m }, parity)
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

    #[test]
    #[should_panic(expected = "δ stands for two functions with different irreps")]
    fn test_axial_pair_panics() {
        "δ".parse::<SymmetryLabel>().unwrap().axial_irrep();
    }

    #[test]
    fn test_axial_irreps_of_labels() {
        use Parity::{
            Gerade,
            Ungerade,
        };
        for (label, irrep) in [
            ("σ", Irrep::axial(0, None)),
            ("σg", Irrep::axial(0, Some(Gerade))),
            ("σu", Irrep::axial(0, Some(Ungerade))),
            ("πx", Irrep::axial(1, None)),
            ("πy", Irrep::axial(-1, None)),
            ("δgx", Irrep::axial(2, Some(Gerade))),
            ("φuy", Irrep::axial(-3, Some(Ungerade))),
            ("π+", Irrep::axial(1, None)),
            ("δg−", Irrep::axial(-2, Some(Gerade))),
        ] {
            assert_eq!(label.parse::<SymmetryLabel>().unwrap().axial_irrep(), irrep, "{label}");
        }
        for label in ["a", "a′", "a″"] {
            let label: SymmetryLabel = label.parse().unwrap();
            assert_eq!(label.axial_irrep(), label.irrep());
        }
    }

    #[test]
    fn test_axial_selection_rule() {
        // An integral of exp(imφ) functions over all angles vanishes unless their m add up to zero,
        // and one of functions that are odd under inversion unless their number is even. The sum
        // over n equally spaced angles is exact for |Σ m| < n.
        use Parity::{
            Gerade,
            Ungerade,
        };
        let functions: Vec<(i32, Parity)> = (-3..=3).flat_map(|m| [(m, Gerade), (m, Ungerade)]).collect();
        let n_angles = 10;
        for &(m1, p1) in &functions {
            for &(m2, p2) in &functions {
                for &(m3, p3) in &functions {
                    let m = f64::from(m1 + m2 + m3);
                    let average = (0..n_angles)
                        .map(|k| (m * std::f64::consts::TAU * f64::from(k) / f64::from(n_angles)).cos())
                        .sum::<f64>()
                        / f64::from(n_angles);
                    let n_odd = [p1, p2, p3].iter().filter(|&&parity| parity == Ungerade).count();
                    let product = [(m1, p1), (m2, p2), (m3, p3)]
                        .iter()
                        .fold(Irrep::IDENTITY, |product, &(m, parity)| {
                            product * Irrep::axial(m, Some(parity))
                        });
                    assert_eq!(
                        product == Irrep::IDENTITY,
                        average > 0.5 && n_odd % 2 == 0,
                        "{m1} {p1:?}, {m2} {p2:?}, {m3} {p3:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_axial_inverse_and_order() {
        use Parity::{
            Gerade,
            Ungerade,
        };
        assert_eq!(Irrep::axial(0, None), Irrep::IDENTITY);
        assert_eq!(Irrep::axial(0, Some(Gerade)), Irrep::IDENTITY);
        let sorted: Vec<Irrep> = [0, 1, -1, 2, -2]
            .chunk_by(|a: &i32, b: &i32| a.abs() == b.abs())
            .flat_map(|pair| {
                [Gerade, Ungerade]
                    .into_iter()
                    .flat_map(|parity| pair.iter().map(move |&m| (m, parity)))
            })
            .map(|(m, parity)| Irrep::axial(m, Some(parity)))
            .collect();
        assert!(sorted.is_sorted_by(|a, b| a < b), "{sorted:?}");
        for m in -2..=2 {
            for parity in [None, Some(Gerade), Some(Ungerade)] {
                let irrep = Irrep::axial(m, parity);
                assert_eq!(irrep.inverse(), Irrep::axial(-m, parity));
                assert_eq!(irrep * irrep.inverse(), Irrep::IDENTITY);
                assert_eq!(irrep * Irrep::IDENTITY, irrep);
            }
        }
    }
}
