//! Detection of the symmetry elements of a molecule in its basis.

use qc_molecule::Molecule;
use qc_shell::{
    AoBasis,
    Shell,
};

use crate::polynomial::Frame;

/// Distance in bohr within which two points count as equal, and a point as lying on an axis.
pub(crate) const TOLERANCE: f64 = 1e-10;

/// The symmetry of a molecule in its basis, as used to adapt the basis functions.
///
/// A calculation may use a lower symmetry than the molecule has, e.g. [`Symmetry::None`] or a
/// linear symmetry [`without_inversion`](LinearSymmetry::without_inversion), to allow solutions
/// that break it.
#[derive(Clone, Debug, PartialEq)]
pub enum Symmetry {
    /// No symmetry is used.
    None,
    /// All nuclei and basis functions lie on one axis.
    Linear(LinearSymmetry),
    /// All nuclei and basis functions lie in one plane.
    Planar(PlanarSymmetry),
}

/// The symmetry plane of a planar molecule (point group Cs).
///
/// The reflection in the plane is the symmetry operation; functions are even (a′) or odd (a″)
/// under it. A linear molecule also lies in such planes, so a calculation may use the plane of
/// a scan at its collinear points too, to keep the labels of neighbouring points.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanarSymmetry {
    origin: [f64; 3],
    /// Two directions in the plane and the normal.
    frame: Frame,
}

/// The symmetry elements of a linear molecule: the axis, and possibly an inversion centre.
///
/// Rotations about the axis and reflections in planes containing it are symmetry operations.
/// The [`perpendicular`](Self::perpendicular) direction fixes which of the two functions of a pair
/// with `Λ > 0` is which.
///
/// The orbitals of a pair are real, such as `πx` and `πy`, or have a definite angular momentum
/// about the axis, such as `π+` and `π−`, see [`with_axial_orbitals`](Self::with_axial_orbitals).
#[derive(Clone, Debug, PartialEq)]
pub struct LinearSymmetry {
    origin: [f64; 3],
    /// Perpendicular, second perpendicular and axis direction.
    frame: Frame,
    inversion_center: Option<[f64; 3]>,
    /// Whether orbitals have a definite angular momentum.
    axial_orbitals: bool,
}

impl Symmetry {
    /// Returns the Schoenflies symbol of the point group: `D∞h` or `C∞v` for a linear symmetry with
    /// or without inversion, `Cs` for a planar one, `C1` for none.
    pub fn point_group(&self) -> &'static str {
        match self {
            Self::None => "C1",
            Self::Linear(linear) if linear.inversion_center().is_some() => "D∞h",
            Self::Linear(_) => "C∞v",
            Self::Planar(_) => "Cs",
        }
    }

    /// Returns whether orbitals have a definite angular momentum about the axis of a linear
    /// molecule, see [`LinearSymmetry::with_axial_orbitals`].
    pub fn has_axial_orbitals(&self) -> bool {
        matches!(self, Self::Linear(linear) if linear.has_axial_orbitals())
    }

    /// Returns the symmetry of `molecule` in `basis`, in the coordinates they are given in.
    ///
    /// The molecule is linear if all atoms and basis-function centres lie on one line within
    /// 1e-10 bohr; a single centre counts as linear about the z axis. Otherwise it is planar if
    /// they all lie in one plane within the same tolerance, as every molecule of three atoms
    /// does. Other molecules get [`Symmetry::None`] for now.
    ///
    /// A linear molecule has an inversion centre if inverting through the centroid of the atoms
    /// maps every atom onto one of the same element and ghost status, and the shells of every
    /// centre onto equal shells, within the same tolerance. So a ghost atom or a different basis
    /// on one of two equal nuclei removes the inversion.
    ///
    /// The axis points from the first atom to the one farthest from it. The perpendicular direction
    /// is the coordinate axis most nearly perpendicular to it (the first of equally good ones),
    /// with its component along the axis removed. It changes continuously with the axis, except
    /// where another coordinate axis becomes the most nearly perpendicular one; for an axis along
    /// x, y or z (as in most scans of diatomics) it is fixed.
    ///
    /// The plane of a planar molecule is the one through the first atom, the point farthest from
    /// it and the point farthest from the line through these two.
    pub fn detect(molecule: &Molecule, basis: &AoBasis) -> Self {
        let points: Vec<[f64; 3]> = molecule
            .atoms()
            .iter()
            .map(|atom| atom.position)
            .chain(basis.centers().iter().copied())
            .collect();
        let Some(&origin) = points.first() else {
            return Self::None;
        };
        let farthest = points
            .iter()
            .copied()
            .max_by(|a, b| distance(*a, origin).total_cmp(&distance(*b, origin)))
            .unwrap_or(origin);
        let length = distance(farthest, origin);
        let axis = if length <= TOLERANCE {
            [0.0, 0.0, 1.0]
        } else {
            sub(farthest, origin).map(|x| x / length)
        };
        let linear = LinearSymmetry {
            origin,
            frame: frame_about(axis),
            inversion_center: None,
            axial_orbitals: false,
        };
        if points.iter().all(|&point| linear.contains(point)) {
            return Self::Linear(LinearSymmetry {
                inversion_center: inversion_center(molecule, basis),
                ..linear
            });
        }

        let off_axis = |point: [f64; 3]| cross(axis, sub(point, origin));
        let widest = points
            .iter()
            .copied()
            .max_by(|a, b| norm(off_axis(*a)).total_cmp(&norm(off_axis(*b))))
            .expect("points off the axis exist");
        let planar = PlanarSymmetry::new(origin, off_axis(widest));
        if points.iter().all(|&point| planar.contains(point)) {
            Self::Planar(planar)
        } else {
            Self::None
        }
    }
}

impl PlanarSymmetry {
    /// Returns the reflection in the plane through `point` (bohr) with the normal `normal`, which
    /// needn't be normalised.
    ///
    /// The basis and the molecule must lie in the plane, see
    /// [`SymmetryAdaptedBasis::new`](crate::SymmetryAdaptedBasis::new).
    ///
    /// # Panics
    ///
    /// Panics if `normal` is zero or not finite.
    pub fn new(point: [f64; 3], normal: [f64; 3]) -> Self {
        let length = norm(normal);
        assert!(
            length > 0.0 && length.is_finite(),
            "the normal of a plane must be non-zero and finite, got {normal:?}"
        );
        Self {
            origin: point,
            frame: frame_about(normal.map(|x| x / length)),
        }
    }

    /// Returns a point in the plane in bohr.
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Returns the unit normal of the plane.
    pub fn normal(&self) -> [f64; 3] {
        self.frame[2]
    }

    /// Returns two directions in the plane and the normal as the rows of a right-handed frame.
    pub(crate) fn frame(&self) -> &Frame {
        &self.frame
    }

    /// Returns whether `point` lies in the plane.
    pub(crate) fn contains(&self, point: [f64; 3]) -> bool {
        dot(sub(point, self.origin), self.normal()).abs() <= TOLERANCE
    }
}

impl LinearSymmetry {
    /// Returns a point on the axis in bohr.
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Returns the unit vector along the axis.
    pub fn axis(&self) -> [f64; 3] {
        self.frame[2]
    }

    /// Returns the unit vector perpendicular to the axis from which the azimuth is measured.
    pub fn perpendicular(&self) -> [f64; 3] {
        self.frame[0]
    }

    /// Returns the inversion centre in bohr, if there is one.
    pub fn inversion_center(&self) -> Option<[f64; 3]> {
        self.inversion_center
    }

    /// Returns the symmetry without the inversion, for solutions that needn't be g or u.
    pub fn without_inversion(self) -> Self {
        Self {
            inversion_center: None,
            ..self
        }
    }

    /// Returns whether orbitals have a definite angular momentum about the axis, see
    /// [`with_axial_orbitals`](Self::with_axial_orbitals).
    pub fn has_axial_orbitals(&self) -> bool {
        self.axial_orbitals
    }

    /// Returns the symmetry with orbitals that go as `exp(imφ)` with the azimuth `φ` about the
    /// axis, instead of real ones that go as `cos(mφ)` and `sin(mφ)`.
    ///
    /// A single electron in an orbital `π+` has a density with the full symmetry of the molecule
    /// and a definite angular momentum, unlike one in `πx`. The orbitals of `m` and `−m` are then
    /// different, and have the labels [`Component::Plus`](crate::Component::Plus) and
    /// [`Component::Minus`](crate::Component::Minus).
    ///
    /// Matrices over the basis functions stay real. The block of the functions with `m > 0` is
    /// stored in the place of that of the cosines, and the block of those with `−m` in the place of
    /// that of the sines. So the [`SymmetryAdaptedBasis`](crate::SymmetryAdaptedBasis) has the same
    /// real functions as without this choice, only with these labels.
    pub fn with_axial_orbitals(self) -> Self {
        Self {
            axial_orbitals: true,
            ..self
        }
    }

    /// Returns the perpendicular direction, the second perpendicular direction and the axis as
    /// the rows of a right-handed frame.
    pub(crate) fn frame(&self) -> &Frame {
        &self.frame
    }

    /// Returns whether `point` lies on the axis.
    pub(crate) fn contains(&self, point: [f64; 3]) -> bool {
        let relative = sub(point, self.origin);
        let along = dot(relative, self.axis());
        let off_axis = sub(relative, self.axis().map(|x| x * along));
        norm(off_axis) <= TOLERANCE
    }
}

/// Returns the index of the shell that inversion through `center` maps the shell `shell` onto,
/// if there is an equal one there: the shells of the two centres are paired in order.
pub(crate) fn inverted_shell(basis: &AoBasis, shell: usize, center: [f64; 3]) -> Option<usize> {
    let image = inverted(basis.shells()[shell].center(), center);
    let own_center = basis.center_index(shell);
    let image_center = basis.centers().iter().position(|&c| distance(c, image) <= TOLERANCE)?;
    let position = shells_at(basis, own_center).position(|s| s == shell)?;
    let partner = shells_at(basis, image_center).nth(position)?;
    same_functions(&basis.shells()[shell], &basis.shells()[partner]).then_some(partner)
}

/// Returns whether the two shells have the same functions apart from their centres.
fn same_functions(a: &Shell, b: &Shell) -> bool {
    a.l() == b.l() && a.kind() == b.kind() && a.exponents() == b.exponents() && a.coefficients() == b.coefficients()
}

/// Returns the indices of the shells at the centre with index `center`, in order.
fn shells_at(basis: &AoBasis, center: usize) -> impl Iterator<Item = usize> {
    (0..basis.shells().len()).filter(move |&s| basis.center_index(s) == center)
}

/// Returns the inversion centre of a molecule whose atoms and centres lie on a line, if it has
/// one (see [`Symmetry::detect`]).
fn inversion_center(molecule: &Molecule, basis: &AoBasis) -> Option<[f64; 3]> {
    let atoms = molecule.atoms();
    if atoms.is_empty() {
        return None;
    }
    let mut center = [0.0; 3];
    for atom in atoms {
        for (c, x) in center.iter_mut().zip(atom.position) {
            *c += x / atoms.len() as f64;
        }
    }

    let atoms_map = atoms.iter().all(|atom| {
        let image = inverted(atom.position, center);
        atoms.iter().any(|other| {
            distance(other.position, image) <= TOLERANCE && other.element == atom.element && other.ghost == atom.ghost
        })
    });
    let shells_map = (0..basis.shells().len()).all(|shell| inverted_shell(basis, shell, center).is_some());
    (atoms_map && shells_map).then_some(center)
}

/// Returns a right-handed frame whose third axis is `axis`, see [`Symmetry::detect`].
fn frame_about(axis: [f64; 3]) -> Frame {
    let least_parallel = (0..3)
        .min_by(|&a, &b| axis[a].abs().total_cmp(&axis[b].abs()))
        .expect("three coordinates");
    let mut e1 = [0.0; 3];
    e1[least_parallel] = 1.0;
    let e1 = sub(e1, axis.map(|x| x * axis[least_parallel]));
    let length = norm(e1);
    let e1 = e1.map(|x| x / length);
    [e1, cross(axis, e1), axis]
}

/// Returns the image of `point` under inversion through `center`.
fn inverted(point: [f64; 3], center: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| 2.0 * center[k] - point[k])
}

pub(crate) fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(sub(a, b))
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use qc_basis::test_utils::{
        CC_PVDZ,
        CC_PVDZ_HCNO,
        STO_3G,
        ao_basis,
        molecule,
    };
    use qc_molecule::{
        Atom,
        Element,
    };
    use qc_shell::ShellKind;
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::test_utils::{
        rotate,
        rotation,
    };

    fn detect(atoms: &[(&str, [f64; 3])]) -> Symmetry {
        let n_electrons: u32 = atoms
            .iter()
            .map(|(symbol, _)| u32::from(Element::from_symbol(symbol).unwrap().atomic_number()))
            .sum();
        let molecule = molecule(atoms, 0, n_electrons % 2 + 1);
        Symmetry::detect(&molecule, &ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical))
    }

    fn linear(symmetry: Symmetry) -> LinearSymmetry {
        match symmetry {
            Symmetry::Linear(linear) => linear,
            other => panic!("not linear: {other:?}"),
        }
    }

    fn assert_vector(actual: [f64; 3], expected: [f64; 3]) {
        for (a, b) in actual.iter().zip(expected) {
            assert_approx_eq!(abs => *a, b, 1e-14, "{actual:?} vs. {expected:?}");
        }
    }

    #[test]
    fn test_atom() {
        let symmetry = linear(detect(&[("O", [0.5, -1.0, 2.0])]));
        assert_vector(symmetry.axis(), [0.0, 0.0, 1.0]);
        assert_vector(symmetry.perpendicular(), [1.0, 0.0, 0.0]);
        assert_eq!(symmetry.inversion_center(), Some([0.5, -1.0, 2.0]));
    }

    #[test]
    fn test_homonuclear_diatomic() {
        let symmetry = linear(detect(&[("N", [0.0, 0.0, -1.0]), ("N", [0.0, 0.0, 1.07])]));
        assert_vector(symmetry.axis(), [0.0, 0.0, 1.0]);
        assert_vector(symmetry.perpendicular(), [1.0, 0.0, 0.0]);
        assert_vector(symmetry.inversion_center().unwrap(), [0.0, 0.0, 0.035]);
        assert_eq!(symmetry.clone().without_inversion().inversion_center(), None);

        assert!(!Symmetry::Linear(symmetry.clone()).has_axial_orbitals());
        let axial = symmetry.clone().with_axial_orbitals();
        assert_ne!(axial, symmetry);
        assert_eq!(axial.inversion_center(), symmetry.inversion_center());
        assert!(Symmetry::Linear(axial).has_axial_orbitals());
    }

    #[test]
    fn test_heteronuclear_and_polyatomic() {
        assert_eq!(
            linear(detect(&[("C", [0.0; 3]), ("O", [0.0, 0.0, 2.13])])).inversion_center(),
            None
        );
        assert_eq!(
            linear(detect(&[("H", [0.0; 3]), ("C", [0.0, 0.0, 2.0]), ("N", [0.0, 0.0, 4.2])])).inversion_center(),
            None
        );
        let co2 = linear(detect(&[("O", [0.0, 0.0, -2.2]), ("C", [0.0; 3]), ("O", [0.0, 0.0, 2.2])]));
        assert_vector(co2.inversion_center().unwrap(), [0.0; 3]);
    }

    #[test]
    fn test_point_group() {
        let n2 = detect(&[("N", [0.0, 0.0, -1.0]), ("N", [0.0, 0.0, 1.07])]);
        assert_eq!(n2.point_group(), "D∞h");
        assert_eq!(detect(&[("C", [0.0; 3]), ("O", [0.0, 0.0, 2.13])]).point_group(), "C∞v");
        let water = detect(&[("O", [0.0; 3]), ("H", [0.0, 1.4, 1.1]), ("H", [0.0, -1.4, 1.1])]);
        assert_eq!(water.point_group(), "Cs");
        assert_eq!(Symmetry::None.point_group(), "C1");
    }

    #[test]
    fn test_tilted() {
        // Along (1, 2, 3)/√14 the coordinate axis most nearly perpendicular is x, which without
        // its component along the axis is (1, 0, 0) − (1, 2, 3)/14 = (13, −2, −3)/14.
        let length = 14.0_f64.sqrt();
        let axis = [1.0, 2.0, 3.0].map(|x| x / length);
        let shift = [0.3, -0.2, 0.1];
        let at = |z: f64| std::array::from_fn(|k| shift[k] + z * axis[k]);
        let symmetry = linear(detect(&[("N", at(-1.035)), ("N", at(1.035))]));
        assert_vector(symmetry.axis(), axis);
        assert_vector(symmetry.perpendicular(), [13.0, -2.0, -3.0].map(|x| x / 182.0_f64.sqrt()));
        assert_vector(symmetry.inversion_center().unwrap(), shift);
    }

    fn planar(symmetry: Symmetry) -> PlanarSymmetry {
        match symmetry {
            Symmetry::Planar(planar) => planar,
            other => panic!("not planar: {other:?}"),
        }
    }

    /// Asserts that `normal` is ± `expected`; its sign is of no consequence.
    fn assert_normal(normal: [f64; 3], expected: [f64; 3]) {
        assert_approx_eq!(abs => dot(normal, expected).abs(), 1.0, 1e-14, "{normal:?} vs. {expected:?}");
    }

    #[test]
    fn test_three_atoms_are_planar() {
        let water = planar(detect(&[("O", [0.0; 3]), ("H", [0.0, 1.4, 1.1]), ("H", [0.0, -1.4, 1.1])]));
        assert_normal(water.normal(), [1.0, 0.0, 0.0]);
        assert_eq!(water.origin(), [0.0; 3]);

        // Off the axis by more than the tolerance (bent, so planar), and by less (linear).
        let bent = planar(detect(&[("H", [0.0; 3]), ("C", [0.0, 1e-8, 2.0]), ("N", [0.0, 0.0, 4.2])]));
        assert_normal(bent.normal(), [1.0, 0.0, 0.0]);
        assert!(matches!(
            detect(&[("H", [0.0; 3]), ("C", [0.0, 1e-12, 2.0]), ("N", [0.0, 0.0, 4.2])]),
            Symmetry::Linear(_)
        ));
    }

    #[test]
    fn test_more_atoms() {
        // Formaldehyde in a tilted plane, and with one H out of it by more and by less than the
        // tolerance. Pyramidal ammonia has no symmetry used here.
        let r = rotation([0.6, 0.0, 0.8], 0.9);
        let formaldehyde = |h_off: f64| -> Vec<(&'static str, [f64; 3])> {
            [
                ("C", [0.0, 0.0, 0.0]),
                ("O", [0.0, 0.0, 2.28]),
                ("H", [1.77, 0.0, -1.1]),
                ("H", [-1.77, h_off, -1.1]),
            ]
            .map(|(symbol, position)| (symbol, rotate(&r, position)))
            .to_vec()
        };
        let symmetry = planar(detect(&formaldehyde(0.0)));
        assert_normal(symmetry.normal(), rotate(&r, [0.0, 1.0, 0.0]));
        assert!(matches!(detect(&formaldehyde(1e-12)), Symmetry::Planar(_)));
        assert_eq!(detect(&formaldehyde(1e-8)), Symmetry::None);

        let ammonia = [
            ("N", [0.0, 0.0, 0.0]),
            ("H", [1.77, 0.0, -0.7]),
            ("H", [-0.885, 1.533, -0.7]),
            ("H", [-0.885, -1.533, -0.7]),
        ];
        assert_eq!(detect(&ammonia), Symmetry::None);
    }

    #[test]
    #[should_panic(expected = "the normal of a plane must be non-zero and finite")]
    fn test_zero_normal_panics() {
        let _ = PlanarSymmetry::new([0.0; 3], [0.0; 3]);
    }

    #[test]
    fn test_inversion_needs_equal_atoms_and_shells() {
        let nitrogen = Element::from_symbol("N").unwrap();
        let ghost = Molecule::new(
            vec![Atom::new(nitrogen, [0.0, 0.0, -1.0]), Atom::ghost(nitrogen, [0.0, 0.0, 1.0])],
            0,
            2,
        )
        .unwrap();
        let basis = ao_basis(&ghost, CC_PVDZ_HCNO, ShellKind::Spherical);
        assert_eq!(linear(Symmetry::detect(&ghost, &basis)).inversion_center(), None);

        // H2 with cc-pVDZ on one atom and STO-3G on the other.
        let (a, b) = ([0.0, 0.0, -0.7], [0.0, 0.0, 0.7]);
        let h2 = molecule(&[("H", a), ("H", b)], 0, 1);
        let shells = [(a, CC_PVDZ), (b, STO_3G)]
            .into_iter()
            .flat_map(|(position, json)| {
                let basis = ao_basis(&molecule(&[("H", position)], 0, 2), json, ShellKind::Spherical);
                basis.shells().to_vec()
            })
            .collect();
        let mixed = AoBasis::new(shells);
        assert_eq!(linear(Symmetry::detect(&h2, &mixed)).inversion_center(), None);
        let equal = ao_basis(&h2, CC_PVDZ, ShellKind::Spherical);
        assert!(linear(Symmetry::detect(&h2, &equal)).inversion_center().is_some());
    }
}
