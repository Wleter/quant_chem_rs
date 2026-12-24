//! Running the points of a scan one after the other.

use log::info;
use qc_molecule::Atom;

use super::{
    ResolvedScan,
    SavedPoint,
    SavedPointError,
};
use crate::run::Solution;
use crate::{
    CalculationInput,
    CalculationOutput,
    MethodInput,
    OccupationPerSymmetry,
    ProgramInfo,
    RunInfo,
    ScanOccupation,
    ScanStart,
};

/// Runs points of a [`ResolvedScan`], each starting from a converged one before it.
///
/// Created by [`ResolvedScan::runner`]. What a point starts from is chosen by [`ScanStart`] among
/// the points this runner knows: those it has run, and those given to [`start_from`]. Which
/// orbitals it occupies is chosen by [`ScanOccupation`].
///
/// [`start_from`]: Self::start_from
#[derive(Debug)]
pub struct ScanRunner<'a> {
    scan: &'a ResolvedScan,
    program: ProgramInfo,
    run: RunInfo,
    converged: Option<ConvergedPoints>,
}

impl<'a> ScanRunner<'a> {
    pub(super) fn new(scan: &'a ResolvedScan, program: ProgramInfo, run: RunInfo) -> Self {
        Self {
            scan,
            program,
            run,
            converged: None,
        }
    }

    /// Returns whether a converged point is known that the next one can start from.
    pub fn has_start(&self) -> bool {
        self.converged.is_some()
    }

    /// Takes `saved` for the last point that was run.
    ///
    /// Given the saved points in place of running them, the points after them start as if this
    /// runner had run them all, so that an interrupted scan can be continued. If the points of the
    /// scan are independent, this has no effect.
    ///
    /// # Errors
    ///
    /// Returns [`SavedPointError::OtherScan`] if the scan has no such point, its basis another
    /// number of functions, or only one of the two has an occupation for each spin. A point doesn't
    /// tell which method for open shells it is from; compare the inputs of the scans for that
    /// ([`CalculationInput::difference`]).
    pub fn start_from(&mut self, saved: SavedPoint) -> Result<(), SavedPointError> {
        let SavedPoint { index, solution } = saved;
        let same_occupation_form = matches!(
            (&self.scan.input().method, &solution.occupation),
            (MethodInput::Rhf { .. }, OccupationPerSymmetry::ClosedShell(_))
                | (
                    MethodInput::Uhf { .. } | MethodInput::Rohf { .. },
                    OccupationPerSymmetry::PerSpin(_)
                )
        );
        let fits = same_occupation_form
            && index < self.scan.n_points()
            && self
                .scan
                .point(index)
                .is_ok_and(|point| point.ao_basis().n_functions() == solution.density.alpha().nrows());
        if !fits {
            return Err(SavedPointError::OtherScan);
        }
        if self.scan.start == ScanStart::PreviousPoint {
            let atoms = self.scan.scan().geometry(index).atoms;
            self.add_converged(ConvergedPoint { index, atoms, solution });
        }
        Ok(())
    }

    /// Runs the calculation at the point `index`, counted from 0. Returns its output, and what
    /// other points can start from: `None` if it did not converge, or if the points of the scan
    /// are independent.
    ///
    /// A failure is part of the output, and later points start from the converged ones before it.
    /// The occupation taken over is part of the input recorded in the output, and the number of
    /// the point it started from is in [`CalculationOutput::point`].
    ///
    /// # Panics
    ///
    /// Panics if the grid has no point `index`.
    pub fn run_point(&mut self, index: usize) -> (CalculationOutput, Option<SavedPoint>) {
        let geometry = self.scan.scan().geometry(index);
        let atoms = geometry.atoms.clone();
        let mut input = self.scan.point_input(geometry);

        let start = self.converged.as_ref().map(|converged| converged.start_for(&atoms).0);
        if let (ScanOccupation::PreviousPoint, Some(start)) = (self.scan.occupation, start) {
            set_occupation(&mut input, &start.solution);
        }

        let number = index + 1;
        let start_point = start.map(|start| start.index + 1);
        let n_points = self.scan.n_points();
        match start_point {
            Some(start_point) => info!("point {number} of {n_points}, starting from point {start_point}"),
            None => info!("point {number} of {n_points}"),
        }
        let (program, run) = (self.program.clone(), self.run.clone());
        let (mut output, solution) = match self.scan.resolve_point(input.clone()) {
            Ok(mut calculation) => {
                if let Some(start) = start {
                    calculation.start_from(start.solution.density.clone());
                }
                calculation.run_to_solution(program, run)
            }
            Err(error) => (CalculationOutput::failed(program, run, Some(input), &error), None),
        };
        output.point = Some(self.scan.point_summary(index, start_point));

        let saved = match (self.scan.start, solution) {
            (ScanStart::PreviousPoint, Some(solution)) => {
                self.add_converged(ConvergedPoint {
                    index,
                    atoms,
                    solution: solution.clone(),
                });
                Some(SavedPoint { index, solution })
            }
            (ScanStart::Independent, _) | (_, None) => None,
        };
        (output, saved)
    }

    /// Makes `point` the previous one, and the first of a new line if it lies closer to the start
    /// of the current line than to its end.
    fn add_converged(&mut self, point: ConvergedPoint) {
        self.converged = Some(match self.converged.take() {
            Some(converged) if !converged.start_for(&point.atoms).1 => ConvergedPoints {
                previous: point,
                ..converged
            },
            _ => ConvergedPoints {
                line_start: point.clone(),
                previous: point,
            },
        });
    }
}

/// Writes the occupation of `solution` into the settings of the method.
fn set_occupation(input: &mut CalculationInput, solution: &Solution) {
    match (&mut input.method, &solution.occupation) {
        (MethodInput::Rhf { scf }, OccupationPerSymmetry::ClosedShell(counts)) => scf.occupation = Some(counts.clone()),
        (MethodInput::Uhf { scf } | MethodInput::Rohf { scf }, OccupationPerSymmetry::PerSpin(counts)) => {
            scf.occupation = Some(counts.clone())
        }
        _ => unreachable!("all points of a scan have the same method"),
    }
}

/// A point whose calculation converged.
#[derive(Clone, Debug)]
struct ConvergedPoint {
    index: usize,
    atoms: Vec<Atom>,
    solution: Solution,
}

/// The converged points that the next one can start from.
///
/// A scan of several variables consists of lines, along which one variable changes in small steps.
/// From the end of a line to the start of the next one the atoms can move far, and a density from
/// far away can lead to another solution than the lowest. The start of the line before is close
/// then, so it is kept along with the previous point.
#[derive(Debug)]
struct ConvergedPoints {
    /// The first point of the current line.
    line_start: ConvergedPoint,
    /// The last point.
    previous: ConvergedPoint,
}

impl ConvergedPoints {
    /// Returns the point that a calculation of `atoms` starts from, and whether it is the first of
    /// a new line.
    fn start_for(&self, atoms: &[Atom]) -> (&ConvergedPoint, bool) {
        let distance = |point: &ConvergedPoint| squared_distance(&point.atoms, atoms);
        if distance(&self.line_start) < distance(&self.previous) {
            (&self.line_start, true)
        } else {
            (&self.previous, false)
        }
    }
}

/// Returns the sum of the squared distances between the atoms of two geometries, in bohr².
pub(super) fn squared_distance(a: &[Atom], b: &[Atom]) -> f64 {
    let positions = |atoms: &[Atom]| atoms.iter().flat_map(|atom| atom.position).collect::<Vec<_>>();
    positions(a).iter().zip(positions(b)).map(|(x, y)| (x - y).powi(2)).sum()
}
