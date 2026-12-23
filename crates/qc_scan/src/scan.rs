//! Geometries from the points of a grid.

use qc_molecule::{
    Atom,
    Element,
};
use qc_symmetry::PlanarSymmetry;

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
}

/// The atoms at one point of a [`Scan`].
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    /// The atoms, in the same order at every point.
    pub atoms: Vec<Atom>,
    /// The symmetry plane all points of the scan have in common, if there is one that not every
    /// point would be found to have on its own: at the collinear points of an atom and a diatom, a
    /// higher symmetry has other labels than at the points beside them.
    pub plane: Option<PlanarSymmetry>,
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
        self.coordinates.geometry(&self.grid.points()[index])
    }
}

impl Coordinates {
    fn geometry(&self, point: &[GridValue]) -> Geometry {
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
                    plane: Some(PlanarSymmetry::new([0.0; 3], [0.0, 1.0, 0.0])),
                }
            }
        }
    }
}
