//! Geometries from the points of a grid.

use qc_molecule::{
    Atom,
    Element,
};
use qc_symmetry::input::PlaneInput;

use crate::formula::Formula;
use crate::{
    Grid,
    GridValue,
};

/// The geometries of a scan: one for each point of a [`Grid`].
///
/// Built by [`ScanInput::to_scan`](crate::input::ScanInput::to_scan).
#[derive(Clone, Debug, PartialEq)]
pub struct Scan {
    pub(crate) grid: Grid,
    pub(crate) coordinates: Coordinates,
}

/// How the variables of a grid place the atoms. The variables are given by their positions in the
/// points of the grid.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Coordinates {
    /// Two atoms at a distance.
    Diatomic { atoms: [Element; 2], distance: usize },
    /// An atom and a diatom in Jacobi coordinates.
    Jacobi {
        atom: Element,
        diatom: [Element; 2],
        /// The masses of the atoms of the diatom, in the same unit.
        diatom_masses: [f64; 2],
        r: usize,
        distance: usize,
        theta: usize,
    },
    /// Positions as formulas of the variables.
    Formula {
        atoms: Vec<FormulaAtom>,
        /// For each variable, the factor from its atomic unit to the unit it has in the formulas.
        factors: Vec<f64>,
        /// The unit of the formulas' results in bohr.
        to_bohr: f64,
    },
    /// Given geometries, one for each point.
    Geometries(Vec<Vec<Atom>>),
}

/// An atom at a position given by formulas.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FormulaAtom {
    pub(crate) element: Element,
    pub(crate) position: [Formula; 3],
    pub(crate) ghost: bool,
}

/// The atoms at one point of a [`Scan`].
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    /// The atoms, in the same order at every point.
    pub atoms: Vec<Atom>,
    /// The symmetry plane all points of the scan have in common, if there is one that not every
    /// point would be found to have on its own: at the collinear points of an atom and a diatom, a
    /// higher symmetry has other labels than at the points beside them. It contains the atoms.
    pub plane: Option<PlaneInput>,
}

impl Scan {
    /// Returns the grid of the variables.
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Returns the geometry at the point `index` of the grid, counted from 0.
    ///
    /// # Panics
    ///
    /// Panics if the grid has no point `index`.
    pub fn geometry(&self, index: usize) -> Geometry {
        self.coordinates.geometry(index, &self.grid.points()[index])
    }
}

impl Coordinates {
    /// Returns the geometry at `point`, the point `index` of the grid.
    fn geometry(&self, index: usize, point: &[GridValue]) -> Geometry {
        match *self {
            Self::Diatomic {
                atoms: [first, second],
                distance,
            } => {
                let half = 0.5 * point[distance].value;
                Geometry {
                    atoms: vec![Atom::new(first, [0.0, 0.0, -half]), Atom::new(second, [0.0, 0.0, half])],
                    plane: None,
                }
            }
            Self::Jacobi {
                atom,
                diatom: [first, second],
                diatom_masses: [m1, m2],
                r,
                distance,
                theta,
            } => {
                let (sin, cos) = point[theta].value.sin_cos();
                // The position at the signed distance `t` from the centre of mass towards the
                // second atom of the diatom.
                let on_diatom = |t: f64| [t * sin, 0.0, t * cos];
                let r = point[r].value;
                Geometry {
                    atoms: vec![
                        Atom::new(atom, [0.0, 0.0, point[distance].value]),
                        Atom::new(first, on_diatom(-r * (m2 / (m1 + m2)))),
                        Atom::new(second, on_diatom(r * (m1 / (m1 + m2)))),
                    ],
                    plane: Some(PlaneInput::Xz),
                }
            }
            Self::Formula {
                ref atoms,
                ref factors,
                to_bohr,
            } => {
                let variables: Vec<f64> = point.iter().zip(factors).map(|(x, factor)| x.value * factor).collect();
                let atom = |atom: &FormulaAtom| Atom {
                    element: atom.element,
                    position: atom.position.each_ref().map(|formula| formula.evaluate(&variables) * to_bohr),
                    ghost: atom.ghost,
                    core_electrons: 0,
                };
                Geometry {
                    atoms: atoms.iter().map(atom).collect(),
                    plane: None,
                }
            }
            Self::Geometries(ref geometries) => Geometry {
                atoms: geometries[index].clone(),
                plane: None,
            },
        }
    }
}
