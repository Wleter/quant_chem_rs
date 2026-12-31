//! The rotations between occupied and empty orbitals, sorted by symmetry.

use std::collections::BTreeMap;
use std::fmt;

use qc_matrix::Matrix;
use qc_scf::Orbitals;
use qc_symmetry::{
    Component,
    LinearLabel,
    Parity,
    Reflection,
    SymmetryLabel,
};

/// The symmetry of a rotation between orbitals: the product of the symmetries of the two.
///
/// A rotation that is [totally symmetric](Self::is_totally_symmetric) keeps the symmetry of the
/// density, any other breaks it. Symmetries display in the upper case used for electronic states:
/// `A`, `A″`, `Σg⁺`, `Σu⁻`, `Πu`, or `Σg` between orbitals with a definite angular momentum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RotationSymmetry {
    /// The molecule is treated without symmetry.
    A,
    /// The symmetry in a linear molecule.
    Linear {
        /// The angular momentum `Λ` about the axis: 0 for Σ, 1 for Π, 2 for Δ, …
        lambda: u32,
        /// The behaviour under inversion, if the molecule has an inversion centre.
        parity: Option<Parity>,
        /// The behaviour under reflection in a plane through the axis: even for Σ⁺ and odd for
        /// Σ⁻. `None` for `Λ > 0`, where there is a pair with one of each, and for rotations
        /// between orbitals with a [definite angular
        /// momentum](qc_symmetry::LinearSymmetry::with_axial_orbitals), which a reflection turns
        /// into those of the opposite one.
        reflection: Option<Reflection>,
    },
    /// The behaviour under reflection in the plane of a planar molecule.
    Planar(Reflection),
}

impl RotationSymmetry {
    /// Returns whether the rotation keeps the symmetry of the density.
    pub fn is_totally_symmetric(self) -> bool {
        match self {
            Self::A => true,
            Self::Linear {
                lambda,
                parity,
                reflection,
            } => lambda == 0 && parity != Some(Parity::Ungerade) && reflection != Some(Reflection::Odd),
            Self::Planar(reflection) => reflection == Reflection::Even,
        }
    }
}

/// The letters of `Λ = 0, 1, …`; larger `Λ` are written `Λ7`.
const LAMBDA_LETTERS: [&str; 7] = ["Σ", "Π", "Δ", "Φ", "Γ", "Η", "Ι"];

impl fmt::Display for RotationSymmetry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::A => f.write_str("A"),
            Self::Planar(Reflection::Even) => f.write_str("A′"),
            Self::Planar(Reflection::Odd) => f.write_str("A″"),
            Self::Linear {
                lambda,
                parity,
                reflection,
            } => {
                match LAMBDA_LETTERS.get(*lambda as usize) {
                    Some(letter) => f.write_str(letter)?,
                    None => write!(f, "Λ{lambda}")?,
                }
                f.write_str(match parity {
                    Some(Parity::Gerade) => "g",
                    Some(Parity::Ungerade) => "u",
                    None => "",
                })?;
                f.write_str(match reflection {
                    Some(Reflection::Even) => "⁺",
                    Some(Reflection::Odd) => "⁻",
                    None => "",
                })
            }
        }
    }
}

/// Two groups of orbitals with rotations between them: the occupied and the empty ones of one spin,
/// or of both in restricted Hartree–Fock.
///
/// In restricted open-shell Hartree–Fock, the open orbitals are the empty ones for rotations from
/// the closed orbitals, and the occupied ones for rotations into the empty orbitals.
pub(super) struct OrbitalSet<'a> {
    orbitals: &'a Orbitals,
    /// The indices of the occupied and of the empty orbitals.
    pub(super) occupied: Vec<usize>,
    pub(super) empty: Vec<usize>,
    /// The coefficients of the occupied and of the empty orbitals.
    pub(super) occupied_coefficients: Matrix,
    pub(super) empty_coefficients: Matrix,
}

impl<'a> OrbitalSet<'a> {
    pub(super) fn new(orbitals: &'a Orbitals, occupied: &[usize]) -> Self {
        let empty: Vec<usize> = (0..orbitals.len()).filter(|i| !occupied.contains(i)).collect();
        Self::between(orbitals, occupied, &empty)
    }

    /// Takes only the given ones of `orbitals`, by their indices.
    pub(super) fn between(orbitals: &'a Orbitals, occupied: &[usize], empty: &[usize]) -> Self {
        Self {
            orbitals,
            occupied: occupied.to_vec(),
            empty: empty.to_vec(),
            occupied_coefficients: orbitals.coefficients_of(occupied),
            empty_coefficients: orbitals.coefficients_of(empty),
        }
    }

    /// Returns the number of all orbitals, also of those in neither group.
    pub(super) fn n_orbitals(&self) -> usize {
        self.orbitals.len()
    }

    /// Returns the indices, among all orbitals, of the occupied and the empty orbital of `term`.
    pub(super) fn orbitals_of(&self, term: &Term) -> (usize, usize) {
        (self.occupied[term.occupied], self.empty[term.empty])
    }

    /// Returns the energy of the empty orbitals of `rotation` above the occupied ones, the same for
    /// all its terms.
    pub(super) fn energy_difference(&self, rotation: &Rotation) -> f64 {
        let energies = self.orbitals.energies();
        let (occupied, empty) = self.orbitals_of(&rotation.terms[0]);
        energies[empty] - energies[occupied]
    }

    /// Returns whether there are orbitals with an angular momentum `m` or `−m` about the axis,
    /// instead of real ones. If all orbitals are σ orbitals, they are real in any case.
    pub(super) fn has_axial_orbitals(&self) -> bool {
        self.orbitals.labels().iter().any(|label| {
            matches!(
                label.symmetry,
                SymmetryLabel::Linear(LinearLabel {
                    component: Some(Component::Plus | Component::Minus),
                    ..
                })
            )
        })
    }

    fn label(&self, orbital: usize) -> SymmetryLabel {
        self.orbitals.labels()[orbital].symmetry
    }

    /// Returns the position among `orbitals`, a list of indices, of the orbital that forms a
    /// `Λ > 0` pair with `orbital`.
    fn partner(&self, orbitals: &[usize], orbital: usize) -> usize {
        let labels = self.orbitals.labels();
        let is_partner = |&other: &usize| {
            other != orbital
                && labels[other].number == labels[orbital].number
                && labels[other].symmetry.species() == labels[orbital].symmetry.species()
        };
        orbitals
            .iter()
            .position(is_partner)
            .expect("both orbitals of a pair are occupied in a converged solution, or both are empty")
    }
}

/// A normalised combination of rotations between an occupied and an empty orbital, which has a
/// definite symmetry.
#[derive(Clone, Debug)]
pub(super) struct Rotation {
    /// The index of the [`OrbitalSet`].
    pub(super) set: usize,
    /// At least one term.
    pub(super) terms: Vec<Term>,
}

/// The rotation between one occupied and one empty orbital, by their positions among the occupied
/// and among the empty ones of the set.
#[derive(Clone, Copy, Debug)]
pub(super) struct Term {
    pub(super) occupied: usize,
    pub(super) empty: usize,
    pub(super) coefficient: f64,
}

/// Returns the rotations of all `sets` by symmetry, those of each symmetry sorted by set.
///
/// Of the two degenerate rotations with a `Λ > 0`, which go as `cos(Λφ)` and `sin(Λφ)`, it has only
/// the first.
///
/// The rotations are those for real and for imaginary coefficients.
///
/// Between orbitals with a definite angular momentum, the rotations that raise it by `Λ` and those
/// that lower it by `Λ` belong to one symmetry, because the Hessian couples them. If `Λ > 0`, their
/// combinations with imaginary coefficients follow from those with real ones by a rotation of the
/// molecule about its axis, so every eigenvalue is there twice too. For `Λ = 0` the two kinds are
/// independent.
pub(super) fn rotations_by_symmetry(sets: &[OrbitalSet<'_>]) -> BTreeMap<RotationSymmetry, Vec<Rotation>> {
    let mut rotations: BTreeMap<RotationSymmetry, Vec<Rotation>> = BTreeMap::new();
    for (index, set) in sets.iter().enumerate() {
        for i in 0..set.occupied.len() {
            for a in 0..set.empty.len() {
                for (symmetry, terms) in combinations(set, i, a) {
                    rotations.entry(symmetry).or_default().push(Rotation { set: index, terms });
                }
            }
        }
    }
    rotations
}

/// Returns the combinations of definite symmetry that the rotation from the occupied orbital `i` to
/// the empty orbital `a`, both positions, stands for, with their symmetries.
///
/// If both have `Λ > 0`, the four rotations between the functions of the two pairs are given for
/// the one between the two `cos` functions, and none for the others.
fn combinations(set: &OrbitalSet<'_>, i: usize, a: usize) -> Vec<(RotationSymmetry, Vec<Term>)> {
    let term = |occupied, empty, coefficient| Term {
        occupied,
        empty,
        coefficient,
    };
    let single = vec![term(i, a, 1.0)];
    let (occupied, empty) = (set.occupied[i], set.empty[a]);
    let (from, to) = match (set.label(occupied), set.label(empty)) {
        (SymmetryLabel::A, SymmetryLabel::A) => return vec![(RotationSymmetry::A, single)],
        (SymmetryLabel::Planar(from), SymmetryLabel::Planar(to)) => {
            let product = if from == to { Reflection::Even } else { Reflection::Odd };
            return vec![(RotationSymmetry::Planar(product), single)];
        }
        (SymmetryLabel::Linear(from), SymmetryLabel::Linear(to)) => (from, to),
        _ => unreachable!("all orbitals have the symmetry of one molecule"),
    };

    if set.has_axial_orbitals() {
        let symmetry = RotationSymmetry::Linear {
            lambda: angular_momentum(to).abs_diff(angular_momentum(from)),
            parity: parity_product(from, to),
            reflection: None,
        };
        return vec![(symmetry, single)];
    }

    let symmetry = |lambda, reflection| RotationSymmetry::Linear {
        lambda,
        parity: parity_product(from, to),
        reflection: (lambda == 0).then_some(reflection),
    };
    let is_sine = |label: LinearLabel| label.component == Some(Component::Y);
    if is_sine(from) || is_sine(to) {
        return Vec::new();
    }
    if from.lambda == 0 || to.lambda == 0 {
        return vec![(symmetry(from.lambda + to.lambda, Reflection::Even), single)];
    }

    // cos(Λφ) cos(Λ'φ) ± sin(Λφ) sin(Λ'φ) = cos((Λ ∓ Λ')φ)
    let (i_sine, a_sine) = (set.partner(&set.occupied, occupied), set.partner(&set.empty, empty));
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let pair = |sign: f64| vec![term(i, a, half), term(i_sine, a_sine, sign * half)];
    let mut combinations = vec![
        (symmetry(from.lambda.abs_diff(to.lambda), Reflection::Even), pair(1.0)),
        (symmetry(from.lambda + to.lambda, Reflection::Even), pair(-1.0)),
    ];
    if from.lambda == to.lambda {
        // cos(Λφ) sin(Λφ') − sin(Λφ) cos(Λφ') = sin(Λ(φ' − φ)) doesn't change with a rotation of
        // both orbitals about the axis, but its sign does under reflection.
        let terms = vec![term(i, a_sine, half), term(i_sine, a, -half)];
        combinations.push((symmetry(0, Reflection::Odd), terms));
    }
    combinations
}

/// Returns the angular momentum `m` about the axis of functions that have a definite one.
fn angular_momentum(label: LinearLabel) -> i32 {
    let lambda = label.lambda as i32;
    if label.component == Some(Component::Minus) {
        -lambda
    } else {
        lambda
    }
}

fn parity_product(from: LinearLabel, to: LinearLabel) -> Option<Parity> {
    let (from, to) = (from.parity?, to.parity?);
    Some(if from == to { Parity::Gerade } else { Parity::Ungerade })
}
