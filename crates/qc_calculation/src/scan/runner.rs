//! Running the points of a scan one after the other.

use std::num::NonZeroUsize;

use log::info;
use qc_molecule::Atom;
use qc_utils::memory::MemoryInput;

use super::{
    ResolvedScan,
    SavedPoint,
    SavedPointError,
};
use crate::input::Resources;
use crate::run::Solution;
use crate::{
    CalculationOutput,
    MethodInput,
    OccupationPerSymmetry,
    ProgramInfo,
    ResolvedInput,
    RunInfo,
    ScanOccupation,
    ScanStart,
};

/// Runs points of a [`ResolvedScan`], each starting from a converged one before it.
///
/// Created by [`ResolvedScan::runner`], or by [`ResolvedScan::runners`] for several lines at the
/// same time. What a point starts from is chosen by [`ScanStart`] among
/// the points this runner knows: those it has run, and those given to [`start_from`]. Which
/// orbitals it occupies is chosen by [`ScanOccupation`].
///
/// [`start_from`]: Self::start_from
#[derive(Debug)]
pub struct ScanRunner<'a> {
    scan: &'a ResolvedScan,
    program: ProgramInfo,
    run: RunInfo,
    /// What a point may use of the computer.
    resources: Resources,
    /// Where the first point of the current line starts from, if it was given.
    line_before: Option<ConvergedPoint>,
    converged: Option<ConvergedPoints>,
}

impl<'a> ScanRunner<'a> {
    pub(super) fn new(scan: &'a ResolvedScan, program: ProgramInfo, run: RunInfo, resources: Resources) -> Self {
        Self {
            scan,
            program,
            run,
            resources,
            line_before: None,
            converged: None,
        }
    }

    /// Returns whether a converged point is known that the next one can start from.
    pub fn has_start(&self) -> bool {
        self.converged.is_some() || self.line_before.is_some()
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
    /// number of functions, the molecule another number of fragments, or only one of the two has an
    /// occupation for each spin. A point doesn't
    /// tell which method for open shells it is from; compare the inputs of the scans for that
    /// ([`CalculationInput::difference`](crate::CalculationInput::difference)).
    pub fn start_from(&mut self, saved: SavedPoint) -> Result<(), SavedPointError> {
        let point = self.check(saved)?;
        if self.scan.start == ScanStart::PreviousPoint {
            self.add_converged(point);
        }
        Ok(())
    }

    /// Begins a new [line](ResolvedScan::lines): forgets the points that were run, and lets the next
    /// one start from `start`, normally the first converged point of the line before. Without it,
    /// the next point starts from the guess. If the points of the scan are independent, `start` has
    /// no effect.
    ///
    /// # Errors
    ///
    /// The same as for [`start_from`](Self::start_from).
    pub fn start_line(&mut self, start: Option<SavedPoint>) -> Result<(), SavedPointError> {
        self.converged = None;
        self.line_before = None;
        let start = start.map(|saved| self.check(saved)).transpose()?;
        if self.scan.start == ScanStart::PreviousPoint {
            self.line_before = start;
        }
        Ok(())
    }

    /// Returns the memory in bytes and the number of threads for a point.
    #[cfg(test)]
    pub(super) fn shares(&self) -> (usize, usize) {
        (self.resources.memory_limit(), self.resources.n_threads())
    }

    /// Returns `saved` with its geometry if it can be one of this scan.
    fn check(&self, saved: SavedPoint) -> Result<ConvergedPoint, SavedPointError> {
        let SavedPoint { index, solution } = saved;
        let fits = index < self.scan.n_points() && self.scan.point(index).is_ok_and(|point| fits(&solution, &point));
        if !fits {
            return Err(SavedPointError::OtherScan);
        }
        let atoms = self.scan.scan().geometry(index).atoms;
        Ok(ConvergedPoint { index, atoms, solution })
    }

    /// Runs the calculation at the point `index`, counted from 0. Returns its output, and what
    /// other points can start from: `None` if Hartree–Fock did not converge, or if the points of
    /// the scan are independent. A point without a correlation energy can be a start.
    ///
    /// A failure is part of the output, and later points start from the converged ones before it.
    /// The occupation taken over is part of the input recorded in the output, and the number of
    /// the point it started from is in [`CalculationOutput::point`].
    ///
    /// # Panics
    ///
    /// Panics if the grid has no point `index`.
    pub fn run_point(&mut self, index: usize) -> (CalculationOutput, Option<SavedPoint>) {
        self.run_point_with(index, |_| ())
    }

    /// Does the same as [`run_point`](Self::run_point), and calls `on_start` with what other points
    /// can start from as soon as it is known, before the correlation energy is computed.
    ///
    /// # Panics
    ///
    /// Panics if the grid has no point `index`.
    pub fn run_point_with(
        &mut self,
        index: usize,
        mut on_start: impl FnMut(&SavedPoint),
    ) -> (CalculationOutput, Option<SavedPoint>) {
        let geometry = self.scan.scan().geometry(index);
        let atoms = geometry.atoms.clone();
        let mut input = self.scan.point_input(geometry);
        // The shares if several points run at the same time, otherwise the values of the scan.
        input.parallel.threads = NonZeroUsize::new(self.resources.n_threads());
        if self.resources.memory_limit() != self.scan.resources.memory_limit() {
            input.memory = Some(MemoryInput::from_bytes(self.resources.memory_limit() as u64));
        }

        let start = match &self.converged {
            Some(converged) => Some(converged.start_for(&atoms).0),
            None => self.line_before.as_ref(),
        };
        if let (ScanOccupation::PreviousPoint, Some(start)) = (self.scan.occupation, start) {
            input.keep_occupation(&start.solution);
        }

        let number = index + 1;
        let start_point = start.map(|start| start.index + 1);
        let n_points = self.scan.n_points();
        match start_point {
            Some(start_point) => info!("point {number} of {n_points}, starting from point {start_point}"),
            None => info!("point {number} of {n_points}"),
        }
        let (program, run) = (self.program.clone(), self.run.clone());
        let mut saved = None;
        let keeps_solution = self.scan.start == ScanStart::PreviousPoint;
        let mut on_solution = |solution| {
            if keeps_solution {
                on_start(saved.insert(SavedPoint { index, solution }));
            }
        };
        let mut output = match self.scan.resolve_point(input.clone(), self.resources.with_own_budget()) {
            Ok(mut calculation) => {
                if let Some(start) = start {
                    calculation.start_from(&start.solution);
                }
                calculation.run_to_solution(program, run, &mut on_solution)
            }
            Err(error) => CalculationOutput::failed(program, run, Some(input), &error),
        };
        output.point = Some(self.scan.point_summary(index, start_point));

        if let Some(SavedPoint { index, solution }) = saved.clone() {
            self.add_converged(ConvergedPoint { index, atoms, solution });
        }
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

/// Returns whether `solution` has the form of one of `calculation`: the number of basis functions,
/// spins given together or separately, and these for each fragment.
fn fits(solution: &Solution, calculation: &ResolvedInput) -> bool {
    let has_same_occupation_form = matches!(
        (&calculation.input().method, &solution.occupation),
        (MethodInput::Rhf { .. }, OccupationPerSymmetry::ClosedShell(_))
            | (
                MethodInput::Uhf { .. } | MethodInput::Rohf { .. },
                OccupationPerSymmetry::PerSpin(_)
            )
    );
    let fragments = calculation.fragments();
    has_same_occupation_form
        && solution.density.alpha().nrows() == calculation.ao_basis().n_functions()
        && solution.fragments.len() == fragments.len()
        && solution
            .fragments
            .iter()
            .zip(fragments)
            .all(|(solution, fragment)| fits(solution, &fragment.calculation))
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
