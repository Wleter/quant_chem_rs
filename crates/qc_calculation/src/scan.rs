//! The calculations at the points of a scan.

mod runner;
mod saved_point;

use std::num::NonZeroUsize;
use std::path::Path;

use log::info;
use qc_basis::BasisSet;
use qc_molecule::input::AtomInput;
use qc_parallel::ThreadsError;
use qc_scan::{
    Geometry,
    Scan,
};
use qc_symmetry::input::SymmetryInput;

use crate::input::Resources;
use crate::integrals::Integrals;
use crate::{
    CalculationInput,
    CalculationInputError,
    PointSummary,
    ProgramInfo,
    ResolvedInput,
    RunInfo,
    ScanOccupation,
    ScanStart,
    SimultaneousPoints,
};

pub use runner::ScanRunner;
pub use saved_point::{
    SavedPoint,
    SavedPointError,
};

use runner::squared_distance;

/// Bytes in a gibibyte.
const GIB: f64 = (1_u64 << 30) as f64;

/// The input of a scan with every default filled in, and the geometries it computes.
///
/// Points are given by their index in the [grid](Scan::grid), from 0; outputs and messages number
/// them from 1.
#[derive(Debug)]
pub struct ResolvedScan {
    input: CalculationInput,
    scan: Scan,
    start: ScanStart,
    occupation: ScanOccupation,
    basis_set: BasisSet,
    integrals: Integrals<BasisSet>,
    resources: Resources,
}

impl ResolvedScan {
    /// Checks that a point can be computed, and creates the scan. The defaults of `input` are
    /// filled in; `scan`, `start` and `occupation` are those of its `scan` section.
    pub(crate) fn new(
        input: CalculationInput,
        scan: Scan,
        start: ScanStart,
        occupation: ScanOccupation,
        basis_set: BasisSet,
        integrals: Integrals<BasisSet>,
        resources: Resources,
    ) -> Result<Self, CalculationInputError> {
        let resolved = Self {
            input,
            scan,
            start,
            occupation,
            basis_set,
            integrals,
            resources,
        };
        // An error at every point, such as an element without basis functions, is in the input
        // rather than in a geometry.
        if let Err(error) = resolved.point(0)
            && (1..resolved.n_points()).all(|index| resolved.point(index).is_err())
        {
            return Err(error);
        }
        Ok(resolved)
    }

    /// Returns the input with every default filled in, see [`ResolvedInput::input`].
    pub fn input(&self) -> &CalculationInput {
        &self.input
    }

    /// Returns the grid and the geometries at its points.
    pub fn scan(&self) -> &Scan {
        &self.scan
    }

    /// Returns the calculation at the point `index`, independent of the other points.
    ///
    /// Its input is that of a single calculation: it has the atoms in place of the `scan`, and if
    /// the symmetry is to be detected, the plane that all points of the scan have in common
    /// ([`Geometry::plane`]).
    ///
    /// # Errors
    ///
    /// Returns a [`CalculationInputError`] if the geometry can't be computed, for example because
    /// two nuclei coincide.
    ///
    /// # Panics
    ///
    /// Panics if the grid has no point `index`.
    pub fn point(&self, index: usize) -> Result<ResolvedInput, CalculationInputError> {
        self.resolve_point(self.point_input(self.scan.geometry(index)), self.resources.clone())
    }

    /// Returns the number of points.
    pub fn n_points(&self) -> usize {
        self.scan.grid().points().len()
    }

    /// Returns the point among `others` whose geometry is closest to that of the point `index`, by
    /// the sum of the squared distances the atoms move.
    ///
    /// # Panics
    ///
    /// Panics if the grid has no point of one of the indices.
    pub fn closest_point(&self, index: usize, others: impl IntoIterator<Item = usize>) -> Option<usize> {
        let atoms = self.scan.geometry(index).atoms;
        others
            .into_iter()
            .map(|other| (squared_distance(&self.scan.geometry(other).atoms, &atoms), other))
            .min_by(|(a, _), (b, _)| a.total_cmp(b))
            .map(|(_, other)| other)
    }

    /// Divides the `points` into lines, which can run at the same time, in their order.
    ///
    /// Along a line each point starts from the one before it. A new line begins where the atoms are
    /// closer to their positions at the start of the current line than to those at the last point,
    /// as where a scan jumps back to the first distance at the next angle. Its first point starts
    /// from the first one of the line before, see [`ScanRunner::start_line`]. If the points are
    /// independent, each is a line.
    ///
    /// # Panics
    ///
    /// Panics if the grid has no point of one of the indices.
    pub fn lines(&self, points: impl IntoIterator<Item = usize>) -> Vec<Vec<usize>> {
        if self.start == ScanStart::Independent {
            return points.into_iter().map(|index| vec![index]).collect();
        }
        let atoms = |index: usize| self.scan.geometry(index).atoms;
        let mut lines: Vec<Vec<usize>> = Vec::new();
        let (mut first, mut previous) = (Vec::new(), Vec::new());
        for index in points {
            let current = atoms(index);
            match lines.last_mut() {
                Some(line) if squared_distance(&first, &current) >= squared_distance(&previous, &current) => {
                    line.push(index);
                }
                _ => {
                    lines.push(vec![index]);
                    first.clone_from(&current);
                }
            }
            previous = current;
        }
        lines
    }

    /// Returns a runner of points with all the memory and threads, which knows no converged point
    /// yet. `program` and `run` are recorded in every output.
    pub fn runner(&self, program: ProgramInfo, run: RunInfo) -> ScanRunner<'_> {
        ScanRunner::new(self, program, run, self.resources.with_own_budget())
    }

    /// Returns runners for the [`lines`](Self::lines), as many as points run at the same time
    /// according to [`SimultaneousPoints`], at least one. They have equal shares of the memory and
    /// the threads, and know no converged point yet.
    ///
    /// # Errors
    ///
    /// Returns a [`ThreadsError`] if the operating system refuses to start the threads.
    pub fn runners(
        &self,
        lines: &[Vec<usize>],
        program: &ProgramInfo,
        run: &RunInfo,
    ) -> Result<Vec<ScanRunner<'_>>, ThreadsError> {
        let most = lines.len().min(self.resources.n_threads());
        let n_runners = match self.input.parallel.points.unwrap_or_default() {
            SimultaneousPoints::Number(number) => most.min(number.get()),
            SimultaneousPoints::Auto if most > 1 => most.min(self.n_points_in_memory(lines)),
            SimultaneousPoints::Auto => most,
        };
        let n_runners = NonZeroUsize::new(n_runners).unwrap_or(NonZeroUsize::MIN);
        let shares = self.resources.divide(n_runners)?;
        Ok(shares
            .into_iter()
            .map(|resources| ScanRunner::new(self, program.clone(), run.clone(), resources))
            .collect())
    }

    /// Returns how many points of the `lines` fit in the memory at the same time by the estimate
    /// for the largest one. This can be 0.
    fn n_points_in_memory(&self, lines: &[Vec<usize>]) -> usize {
        // The points can differ in their symmetry. Those that can't be computed take no memory.
        let points = lines.iter().flatten().filter_map(|&index| self.point(index).ok());
        let largest = points.map(|point| point.estimated_memory()).fold(1.0, f64::max);
        let limit = self.resources.memory_limit();
        info!(
            "a point needs about {:.2} GiB, {:.2} GiB can be used",
            largest / GIB,
            limit as f64 / GIB
        );
        (limit as f64 / largest) as usize
    }

    /// Returns the input of a single calculation of `geometry`.
    fn point_input(&self, geometry: Geometry) -> CalculationInput {
        let mut input = self.input.clone();
        input.scan = None;
        input.parallel.points = None;
        input.molecule.unit = Some("bohr".to_owned());
        let atoms = geometry.atoms.into_iter().map(|atom| AtomInput {
            element: atom.element,
            position: atom.position,
            ghost: atom.ghost,
        });
        input.molecule.atoms = Some(atoms.collect());
        if let (SymmetryInput::Detect, Some(plane)) = (input.symmetry, geometry.plane) {
            input.symmetry = SymmetryInput::Plane(plane);
        }
        input
    }

    /// Resolves the `input` of a point, which names no files but those of the basis sets.
    fn resolve_point(&self, input: CalculationInput, resources: Resources) -> Result<ResolvedInput, CalculationInputError> {
        ResolvedInput::new(input, Path::new(""), self.basis_set.clone(), &self.integrals, resources)
    }

    fn point_summary(&self, index: usize, start_point: Option<usize>) -> PointSummary {
        let grid = self.scan.grid();
        let names = grid.variables().iter().map(|variable| variable.name.clone());
        PointSummary {
            number: index + 1,
            variables: names.zip(grid.points()[index].iter().map(|x| x.value)).collect(),
            start_point,
        }
    }
}

#[cfg(test)]
// Generated file, kept as written so that regeneration gives no diff.
#[rustfmt::skip]
mod reference_values;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use qc_molecule::MoleculeError;
    use qc_molecule::input::MoleculeInputError;
    use qc_scan::input::CoordinatesInput;
    use qc_scf::input::SpinOccupationInput;
    use qc_symmetry::input::PlaneInput;
    use qc_utils::assert_approx_eq;
    use qc_utils::input::deserialize_validated;

    use super::reference_values::{
        H_H2,
        H_H2_ROHF,
        H2,
        HE_H2,
        O2,
        O2_ROHF,
    };
    use super::*;
    use crate::input::tests::{
        crates_dir,
        parse,
        resolve_single_point,
        violation_paths,
    };
    use crate::run::tests::{
        check_schema,
        program,
        run_info,
    };
    use crate::{
        CalculationOutput,
        FragmentSummary,
        MethodInput,
        OccupationPerSymmetry,
        ResolvedCalculation,
        Status,
    };

    /// An RHF input with the entries `scan` in its scan, a basis file of `qc_basis` and `extra`
    /// entries at the top level.
    fn input(scan: &str, basis: &str, extra: &str) -> String {
        format!(
            "{{ molecule: {{ charge: 0, multiplicity: 1 }}, scan: {{ {scan} }},
                basis: {{ file: 'qc_basis/test_data/{basis}.json' }}, method: 'rhf', {extra} }}"
        )
    }

    /// The `input` for UHF with `multiplicity`.
    fn uhf_input(scan: &str, multiplicity: u32, basis: &str, extra: &str) -> String {
        input(scan, basis, extra).replace("'rhf'", "'uhf'").replacen(
            "multiplicity: 1",
            &format!("multiplicity: {multiplicity}"),
            1,
        )
    }

    /// The `input` for ROHF with `multiplicity`.
    fn rohf_input(scan: &str, multiplicity: u32, basis: &str, extra: &str) -> String {
        uhf_input(scan, multiplicity, basis, extra).replace("'uhf'", "'rohf'")
    }

    /// A scan of two equal atoms with the bond lengths `values` in bohr.
    fn diatomic(element: &str, values: &str) -> String {
        format!(
            "coordinates: 'diatomic', atoms: ['{element}', '{element}'],
             grid: {{ type: 'points', name: 'R', values: {values}, unit: 'bohr' }}"
        )
    }

    /// A scan of an atom and H2, `R` (bohr) varying faster than `theta` (degrees).
    fn atom_h2(atom: &str, r: f64, thetas: &str, distances: &str) -> String {
        format!(
            "coordinates: 'jacobi', atom: '{atom}', diatom: ['H', 'H'], grid: {{ type: 'cartesian', components: [
                {{ type: 'points', name: 'r', values: [{r}], unit: 'bohr' }},
                {{ type: 'points', name: 'theta', values: {thetas}, unit: 'deg' }},
                {{ type: 'points', name: 'R', values: {distances}, unit: 'bohr' }},
            ] }}"
        )
    }

    fn resolve(json5_text: &str) -> Result<ResolvedScan, CalculationInputError> {
        match parse(json5_text).unwrap().resolve(&crates_dir())? {
            ResolvedCalculation::Scan(scan) => Ok(scan),
            ResolvedCalculation::SinglePoint(_) => panic!("the input has no scan"),
        }
    }

    fn run_points(scan: &ResolvedScan, points: &[usize]) -> Vec<CalculationOutput> {
        let mut runner = scan.runner(program(), run_info());
        let run_point = |&index: &usize| {
            let (output, saved) = runner.run_point(index);
            check_schema(&output);
            assert_eq!(output.point.as_ref().unwrap().number, index + 1);
            let is_start = output.status == Status::Converged && scan.start == ScanStart::PreviousPoint;
            assert_eq!(saved.map(|saved| saved.index()), is_start.then_some(index));
            output
        };
        points.iter().map(run_point).collect()
    }

    /// The outputs of all points.
    fn run(json5_text: &str) -> Vec<CalculationOutput> {
        let scan = resolve(json5_text).unwrap();
        let points: Vec<usize> = (0..scan.n_points()).collect();
        run_points(&scan, &points)
    }

    fn energy(output: &CalculationOutput) -> f64 {
        output.energy.as_ref().unwrap_or_else(|| panic!("{:?}", output.error)).total
    }

    /// Returns `⟨S²⟩`.
    fn s_squared(output: &CalculationOutput) -> f64 {
        output.spin_squared.as_ref().unwrap().expectation
    }

    fn start_points(outputs: &[CalculationOutput]) -> Vec<Option<usize>> {
        outputs
            .iter()
            .map(|output| output.point.as_ref().unwrap().start_point)
            .collect()
    }

    #[test]
    fn test_h2_vs_pyscf() {
        for (start, start_points_expected) in [
            ("previous_point", [None, Some(1), Some(2), Some(3)]),
            ("independent", [None; 4]),
        ] {
            let distances = format!("{:?}", H2.map(|(r, _)| r));
            let scan = format!("{}, start: '{start}'", diatomic("H", &distances));
            let outputs = run(&input(&scan, "cc-pvdz_h_he", ""));
            assert_eq!(start_points(&outputs), start_points_expected, "{start}");
            for (output, (r, reference)) in outputs.iter().zip(H2) {
                assert_approx_eq!(abs => energy(output), reference, 1e-9, "{start}, R = {r}");
                let variables = &output.point.as_ref().unwrap().variables;
                assert_eq!(variables, &BTreeMap::from([("R".to_owned(), r)]));
            }
        }
    }

    #[test]
    fn test_he_h2_vs_pyscf() {
        for start in ["previous_point", "independent"] {
            let scan = format!("{}, start: '{start}'", atom_h2("He", 1.4, "[0, 45, 90]", "[3, 5, 8]"));
            let outputs = run(&input(&scan, "cc-pvdz_h_he", ""));
            for (output, (theta, distance, reference)) in outputs.iter().zip(HE_H2) {
                assert_approx_eq!(abs => energy(output), reference, 1e-9, "{start}, θ = {theta}, R = {distance}");
                let variables = &output.point.as_ref().unwrap().variables;
                assert_eq!((variables["R"], variables["theta"]), (distance, theta.to_radians()));
                // The plane of the scan is kept at collinear points.
                assert_eq!(output.system.as_ref().unwrap().point_group, "Cs");
                assert_eq!(output.input.as_ref().unwrap().symmetry, SymmetryInput::Plane(PlaneInput::Xz));
            }
        }
    }

    #[test]
    fn test_o2_vs_pyscf() {
        for start in ["previous_point", "independent"] {
            let distances = format!("{:?}", O2.map(|(r, ..)| r));
            let scan = format!("{}, start: '{start}'", diatomic("O", &distances));
            let outputs = run(&uhf_input(&scan, 3, "cc-pvdz_h_c_n_o", ""));
            for (output, (r, reference, s_squared_reference)) in outputs.iter().zip(O2) {
                assert_approx_eq!(abs => energy(output), reference, 1e-9, "{start}, R = {r}");
                assert_approx_eq!(abs => s_squared(output), s_squared_reference, 1e-6, "{start}, R = {r}");
            }
        }
    }

    #[test]
    fn test_h_h2_vs_pyscf() {
        for start in ["previous_point", "independent"] {
            let scan = format!("{}, start: '{start}'", atom_h2("H", 1.8, "[0, 45, 90]", "[2.5, 3.5, 6]"));
            let outputs = run(&uhf_input(&scan, 2, "cc-pvdz_h_he", ""));
            for (output, (theta, distance, reference, s_squared_reference)) in outputs.iter().zip(H_H2) {
                let point = format!("{start}, θ = {theta}, R = {distance}");
                assert_approx_eq!(abs => energy(output), reference, 1e-9, "{point}");
                assert_approx_eq!(abs => s_squared(output), s_squared_reference, 1e-6, "{point}");
            }
        }
    }

    #[test]
    fn test_rohf_vs_pyscf() {
        for start in ["previous_point", "independent"] {
            let o2 = format!("{}, start: '{start}'", diatomic("O", &format!("{:?}", O2.map(|(r, ..)| r))));
            let h_h2 = format!("{}, start: '{start}'", atom_h2("H", 1.8, "[0, 45, 90]", "[2.5, 3.5, 6]"));
            for (name, input, references) in [
                ("O2", rohf_input(&o2, 3, "cc-pvdz_h_c_n_o", ""), O2_ROHF.as_slice()),
                ("H + H2", rohf_input(&h_h2, 2, "cc-pvdz_h_he", ""), &H_H2_ROHF),
            ] {
                let energies: Vec<f64> = run(&input).iter().map(energy).collect();
                assert_approx_eq!(abs iter => energies, references, 1e-9, "{name}, {start}");
            }
        }
    }

    #[test]
    fn test_exchange_of_equal_atoms() {
        // θ and 180° − θ are the same geometry with the atoms of H2 exchanged.
        let outputs = run(&input(&atom_h2("He", 1.4, "[0, 30, 150, 180]", "[4]"), "cc-pvdz_h_he", ""));
        let energies: Vec<f64> = outputs.iter().map(energy).collect();
        assert_approx_eq!(abs => energies[0], energies[3], 1e-10);
        assert_approx_eq!(abs => energies[1], energies[2], 1e-10);
        assert!((energies[0] - energies[1]).abs() > 1e-5, "{energies:?}");
    }

    #[test]
    fn test_lines() {
        let scan = |extra: &str| {
            let scan = atom_h2("He", 1.4, "[0, 30]", "[4, 5, 6]").replace("values: [1.4]", "values: [1.4, 1.5]");
            resolve(&input(&format!("{scan}, {extra}"), "cc-pvdz_h_he", "")).unwrap()
        };

        let continued = scan("start: 'previous_point'");
        assert_eq!(continued.lines(0..12), [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]);
        assert_eq!(continued.lines([1, 2, 4, 9]), [[1, 2], [4, 9]]);
        assert!(continued.lines([]).is_empty());
        assert_eq!(scan("start: 'independent'").lines([0, 1, 5]), [[0], [1], [5]]);
        // One variable, and lines of a single point.
        let h2 = resolve(&input(&diatomic("H", "[1, 2, 3, 4]"), "cc-pvdz_h_he", "")).unwrap();
        assert_eq!(h2.lines([0, 1, 2, 3]), [[0, 1, 2, 3]]);
    }

    #[test]
    fn test_runners_divide_resources() {
        // Two lines of three points.
        let runners = |parallel: &str, memory: &str| -> Vec<(usize, usize)> {
            let extra = format!("parallel: {{ {parallel} }}, memory: {memory}, correlation: {{ method: 'ccsd' }}");
            let scan = resolve(&input(&atom_h2("He", 1.4, "[0, 30]", "[4, 5, 6]"), "cc-pvdz_h_he", &extra)).unwrap();
            let lines = scan.lines([0, 1, 2, 3, 4, 5]);
            let runners = scan.runners(&lines, &program(), &run_info()).unwrap();
            runners.iter().map(ScanRunner::shares).collect()
        };
        let mib = 1 << 20;
        // A point needs somewhat more than 64 MiB.
        assert_eq!(runners("threads: 5", "[1, 'GiB']"), [(512 * mib, 3), (512 * mib, 2)]);
        assert_eq!(runners("threads: 5", "[100, 'MiB']"), [(100 * mib, 5)]);
        assert_eq!(runners("threads: 5", "[1, 'MiB']"), [(mib, 5)]);
        assert_eq!(runners("threads: 1", "[1, 'GiB']"), [(1024 * mib, 1)]);
        // A given number doesn't depend on the memory, but there are no more than lines.
        assert_eq!(runners("threads: 4, points: 2", "[2, 'MiB']"), [(mib, 2), (mib, 2)]);
        assert_eq!(runners("threads: 4, points: 9", "[2, 'MiB']"), [(mib, 2), (mib, 2)]);
        assert_eq!(runners("threads: 4, points: 1", "[1, 'GiB']"), [(1024 * mib, 4)]);
    }

    #[test]
    fn test_lines_run_apart_as_in_order() {
        let scan = atom_h2("He", 1.4, "[0, 30]", "[4, 5, 6]");
        let scan = resolve(&input(
            &scan,
            "cc-pvdz_h_he",
            "parallel: { threads: 2, points: 2, stages: { scf: { threads: 2 } } }",
        ))
        .unwrap();
        let in_order = run_points(&scan, &[0, 1, 2, 3, 4, 5]);
        let lines = scan.lines([0, 1, 2, 3, 4, 5]);
        let mut runners = scan.runners(&lines, &program(), &run_info()).unwrap();
        let [first, second] = runners.as_mut_slice() else {
            panic!("there are two runners");
        };

        let mut start = None;
        let mut outputs = vec![first.run_point_with(0, |saved| start = Some(saved.clone())).0];
        // The second line begins before the first one goes on.
        assert!(!second.has_start());
        second.start_line(start).unwrap();
        assert!(second.has_start());
        let second_line: Vec<_> = lines[1].iter().map(|&index| second.run_point(index).0).collect();
        outputs.extend(lines[0][1..].iter().map(|&index| first.run_point(index).0));
        outputs.extend(second_line);
        assert_eq!(start_points(&outputs), start_points(&in_order));
        for (output, expected) in outputs.iter().zip(&in_order) {
            assert_approx_eq!(abs => energy(output), energy(expected), 1e-12);
            let input = output.input.as_ref().unwrap();
            assert_eq!(input.parallel.threads, NonZeroUsize::new(1));
            assert_eq!(input.parallel.points, None);
            // The limits of stages stay, also above the share of threads.
            assert_eq!(input.parallel.stages, scan.input().parallel.stages);
        }
    }

    #[test]
    fn test_start_without_correlation_energy() {
        // CCSD doesn't converge in one iteration, but the density of Hartree–Fock is a start.
        let limited = "correlation: { method: 'ccsd', convergence: { max_iterations: 1 } }";
        let scan = resolve(&input(&diatomic("H", "[1.4, 2.0]"), "cc-pvdz_h_he", limited)).unwrap();
        let mut runner = scan.runner(program(), run_info());
        let (first, saved) = runner.run_point(0);
        assert_eq!((first.status, first.energy), (Status::NotConverged, None));
        assert_eq!(saved.unwrap().index(), 0);
        assert_eq!(start_points(&[runner.run_point(1).0]), [Some(1)]);
    }

    #[test]
    fn test_line_starts_from_previous_line() {
        // R varies along the lines, r slowest.
        let scan = atom_h2("He", 1.4, "[0, 30]", "[4, 5, 6]").replace("values: [1.4]", "values: [1.4, 1.5]");
        let outputs = run(&input(&scan, "cc-pvdz_h_he", "output: { system: false }"));
        let expected = [None, Some(1), Some(2), Some(1), Some(4), Some(5)];
        assert_eq!(start_points(&outputs)[..6], expected);
        assert_eq!(start_points(&outputs)[6..], [4, 7, 8, 7, 10, 11].map(Some));

        // Only the given points are computed, in their order.
        let scan = resolve(&input(&scan, "cc-pvdz_h_he", "")).unwrap();
        assert_eq!(start_points(&run_points(&scan, &[4, 5, 3])), [None, Some(5), Some(5)]);
    }

    /// Checks that the scan of six points continues from files with some of them as if it had not
    /// been interrupted, and returns the files of all points.
    fn check_continued(json5_text: &str) -> Vec<Vec<u8>> {
        let scan = resolve(json5_text).unwrap();
        let mut runner = scan.runner(program(), run_info());
        let mut files = Vec::new();
        let mut outputs = Vec::new();
        for index in 0..6 {
            let (output, saved) = runner.run_point(index);
            let mut file = Vec::new();
            saved.unwrap().write(&mut file).unwrap();
            files.push(file);
            outputs.push(output);
        }

        // With any number of points read from files, the others start and end as before.
        for n_saved in [1, 2, 4] {
            let mut runner = scan.runner(program(), run_info());
            assert!(!runner.has_start());
            for file in &files[..n_saved] {
                runner.start_from(SavedPoint::read(file).unwrap()).unwrap();
            }
            assert!(runner.has_start());
            for (index, expected) in outputs.iter().enumerate().skip(n_saved) {
                let (output, _) = runner.run_point(index);
                assert_eq!(output.point, expected.point, "{n_saved} saved");
                assert_eq!(output.energy, expected.energy, "{n_saved} saved, point {index}");
                assert_eq!(output.interaction, expected.interaction, "{n_saved} saved, point {index}");
                assert_eq!(output.input, expected.input, "{n_saved} saved, point {index}");
            }
        }
        files
    }

    #[test]
    fn test_continued_from_saved_points() {
        let he_h2 = input(&atom_h2("He", 1.4, "[0, 30]", "[4, 5, 6]"), "cc-pvdz_h_he", "");
        let files = check_continued(&he_h2);
        // The occupation of each spin is taken over from the files too.
        let h_h2 = format!("{}, occupation: 'previous_point'", atom_h2("H", 1.8, "[0, 30]", "[3, 4, 5]"));
        check_continued(&uhf_input(&h_h2, 2, "cc-pvdz_h_he", ""));
        check_continued(&rohf_input(&h_h2, 2, "cc-pvdz_h_he", ""));

        // The fragments start from the files as well, and keep their occupations.
        let interaction = "interaction: { fragments: [
            { atoms: [1], charge: 0, multiplicity: 2 }, { atoms: [2, 3], charge: 0, multiplicity: 1 } ] }";
        check_continued(&uhf_input(&h_h2, 2, "cc-pvdz_h_he", interaction));

        // Scans with fewer basis functions, with fewer points, with another method and with
        // fragments.
        let fragments = "interaction: { fragments: [
            { atoms: [1], charge: 0, multiplicity: 1 }, { atoms: [2, 3], charge: 0, multiplicity: 1 } ] }";
        for other in [
            input(&diatomic("H", "[1, 2, 3, 4, 5, 6]"), "cc-pvdz_h_he", ""),
            input(&atom_h2("He", 1.4, "[0]", "[4]"), "cc-pvdz_h_he", ""),
            he_h2.replace("'rhf'", "'uhf'"),
            he_h2.replace("'rhf'", "'rohf'"),
            input(&atom_h2("He", 1.4, "[0, 30]", "[4, 5, 6]"), "cc-pvdz_h_he", fragments),
        ] {
            let other = resolve(&other).unwrap();
            let saved = SavedPoint::read(&files[5]).unwrap();
            let error = other.runner(program(), run_info()).start_from(saved).unwrap_err();
            assert!(matches!(error, SavedPointError::OtherScan), "{error:?}");
        }
    }

    #[test]
    fn test_fragments_start_from_previous_point() {
        let interaction = "interaction: { fragments: [
            { atoms: [1], charge: 0, multiplicity: 1 }, { atoms: [2, 3], charge: 0, multiplicity: 1 } ] }";
        let run_from = |start: &str, occupation: &str| {
            let scan = atom_h2("He", 1.4, "[30]", "[5, 5.2]");
            let scan = format!("{scan}, start: '{start}', occupation: '{occupation}'");
            run(&input(&scan, "cc-pvdz_h_he", interaction))
        };
        let fragments = |output: &CalculationOutput| output.interaction.clone().unwrap().fragments;
        let independent = run_from("independent", "lowest");
        for occupation in ["lowest", "previous_point"] {
            let continued = run_from("previous_point", occupation);
            assert_eq!(fragments(&continued[0]), fragments(&independent[0]));
            // The same energies in fewer iterations.
            for (continued, independent) in fragments(&continued[1]).iter().zip(fragments(&independent[1])) {
                let n_iterations = |fragment: &FragmentSummary| fragment.convergence.as_ref().unwrap().n_iterations;
                assert!(n_iterations(continued) < n_iterations(&independent), "{occupation}");
                let [energy, expected] = [continued, &independent].map(|fragment| fragment.energy.as_ref().unwrap().total);
                assert_approx_eq!(abs => energy, expected, 1e-10, "{occupation}");
            }
            // The recorded input says which orbitals the fragments occupy.
            let recorded = &continued[1].input.as_ref().unwrap().interaction.as_ref().unwrap().fragments;
            let expected = OccupationPerSymmetry::ClosedShell(BTreeMap::from([("a′".to_owned(), 1)]));
            let expected = (occupation == "previous_point").then_some(expected);
            assert!(
                recorded.iter().all(|fragment| fragment.occupation == expected),
                "{recorded:?}"
            );
        }
    }

    #[test]
    fn test_closest_point() {
        // Points 0 to 2 have θ = 0, 3 to 5 θ = 30°.
        let scan = atom_h2("He", 1.4, "[0, 30]", "[4, 5, 6]");
        let scan = resolve(&input(&scan, "cc-pvdz_h_he", "")).unwrap();
        assert_eq!(scan.closest_point(3, [0, 1, 2]), Some(0));
        assert_eq!(scan.closest_point(4, [0, 2, 3, 5, 1]), Some(1));
        assert_eq!(scan.closest_point(5, [0, 3, 4]), Some(4));
        assert_eq!(scan.closest_point(5, []), None);
    }

    #[test]
    fn test_jump_keeps_lowest_solution() {
        // Singlet O + H2 has several solutions. At θ = 90°, R = 4 the density from R = 10 gives one
        // that is 27 mEₕ above that of the SAP guess and of the density from θ = 45°, R = 4.
        let scan = |start: &str| format!("{}, start: '{start}'", atom_h2("O", 2.0, "[45, 90]", "[4, 10]"));
        let continued = resolve(&input(&scan("previous_point"), "cc-pvdz_h_o", "")).unwrap();
        let outputs = run_points(&continued, &[0, 1, 2]);
        assert_eq!(start_points(&outputs), [None, Some(1), Some(1)]);
        let independent = resolve(&input(&scan("independent"), "cc-pvdz_h_o", "")).unwrap();
        let reference = run_points(&independent, &[2]);
        assert_approx_eq!(abs => energy(&outputs[2]), energy(&reference[0]), 1e-9);

        // Without the first point there is only the one at R = 10 to start from.
        let outputs = run_points(&continued, &[1, 2]);
        assert_eq!(start_points(&outputs), [None, Some(2)]);
        assert!(energy(&outputs[1]) > energy(&reference[0]) + 0.02);
    }

    #[test]
    fn test_failed_point() {
        // The nuclei coincide at the second point.
        let scan = "coordinates: 'formula', unit: 'bohr',
            atoms: [{ element: 'H', position: [0, 0, 0] }, { element: 'H', position: [0, 0, 'd'] }],
            grid: { type: 'points', name: 'd', values: [1.4, 0, 2.0], unit: 'bohr' }";
        let outputs = run(&input(scan, "cc-pvdz_h_he", ""));
        assert_eq!(outputs[1].status, Status::Failed);
        let error = outputs[1].error.as_ref().unwrap();
        assert!(error.contains("are at the same position"), "{error}");
        assert_eq!(outputs[1].input.as_ref().unwrap().molecule.atoms.as_ref().unwrap().len(), 2);
        assert_eq!(start_points(&outputs), [None, Some(1), Some(1)]);
        assert_approx_eq!(abs => energy(&outputs[0]), H2[1].1, 1e-9);
        assert_approx_eq!(abs => energy(&outputs[2]), H2[2].1, 1e-9);

        // Iterations that don't converge are not a start either.
        let limited = "scf: { convergence: { max_iterations: 1 } }";
        let outputs = run(&input(&diatomic("H", "[1.4, 2.0]"), "cc-pvdz_h_he", limited));
        assert!(outputs.iter().all(|output| output.status == Status::NotConverged));
        assert_eq!(start_points(&outputs), [None, None]);
    }

    #[test]
    fn test_kept_occupation() {
        let scan = format!("{}, occupation: 'previous_point'", diatomic("N", "[2.074, 2.5]"));
        let outputs = run(&input(&scan, "cc-pvdz_h_c_n_o", ""));
        let occupation = |output: &CalculationOutput| {
            let MethodInput::Rhf { scf } = &output.input.as_ref().unwrap().method else {
                panic!("the method is RHF");
            };
            scf.occupation.clone()
        };
        let ground = BTreeMap::from([("σg", 3), ("σu", 2), ("πu", 1)].map(|(s, n)| (s.to_owned(), n)));
        assert_eq!(occupation(&outputs[0]), None);
        assert_eq!(occupation(&outputs[1]), Some(ground.clone()));
        assert_eq!(
            outputs[1].occupation_per_symmetry,
            Some(OccupationPerSymmetry::ClosedShell(ground))
        );

        // The recorded input gives the same energy on its own.
        let alone = resolve_single_point(outputs[1].input.clone().unwrap(), &crates_dir()).unwrap();
        let alone = alone.run(program(), run_info());
        assert_eq!(alone.point, None);
        assert_approx_eq!(abs => energy(&alone), energy(&outputs[1]), 1e-9);

        // The scan stays in a configuration that is given for the first point, here with two
        // electrons in πg in place of πu.
        let scan = format!("{}, occupation: 'previous_point'", diatomic("N", "[4.0, 4.1]"));
        let excited = "scf: { occupation: { sigma_g: 3, sigma_u: 2, pi_g: 1 } }";
        let outputs = run(&input(&scan, "cc-pvdz_h_c_n_o", excited));
        let counts = BTreeMap::from([("σg", 3), ("σu", 2), ("πg", 1)].map(|(s, n)| (s.to_owned(), n)));
        for output in &outputs {
            assert_eq!(output.status, Status::Converged, "{:?}", output.error);
            assert_eq!(
                output.occupation_per_symmetry,
                Some(OccupationPerSymmetry::ClosedShell(counts.clone()))
            );
        }
    }

    #[test]
    fn test_kept_occupation_of_both_spins() {
        let scan = format!("{}, occupation: 'previous_point'", diatomic("O", "[2.282, 2.6]"));
        let outputs = run(&uhf_input(&scan, 3, "cc-pvdz_h_c_n_o", ""));
        let counts = |pi_g: &[(&str, usize)]| {
            let shared = [("σg", 3), ("σu", 2), ("πu", 1)];
            shared.iter().chain(pi_g).map(|&(s, n)| (s.to_owned(), n)).collect()
        };
        // The two unpaired electrons are in πg.
        let ground = SpinOccupationInput {
            alpha: counts(&[("πg", 1)]),
            beta: counts(&[]),
        };
        let MethodInput::Uhf { scf } = &outputs[1].input.as_ref().unwrap().method else {
            panic!("the method is UHF");
        };
        assert_eq!(scf.occupation, Some(ground.clone()));
        assert_eq!(
            outputs[1].occupation_per_symmetry,
            Some(OccupationPerSymmetry::PerSpin(ground))
        );
    }

    #[test]
    fn test_scan_with_angular_momentum() {
        // The electron of CH stays in the orbital given for the first point.
        let coordinates = format!(
            "{}, occupation: 'previous_point'",
            diatomic("C", "[2.116, 2.3]").replace("['C', 'C']", "['C', 'H']")
        );
        let extra = "symmetry: 'angular_momentum',
            scf: { occupation: { alpha: { sigma: 3, 'pi-': 1 }, beta: { sigma: 3 } } }";
        let outputs = run(&uhf_input(&coordinates, 2, "cc-pvdz_h_c_n_o", extra));
        // From PySCF as `CH` in `qc_hartree_fock/tests/axial_orbitals/reference_values.rs`.
        assert_approx_eq!(abs => energy(&outputs[0]), -38.270489278242366, 1e-9);
        assert_eq!(start_points(&outputs), [None, Some(1)]);
        let counts = |counts: &[(&str, usize)]| counts.iter().map(|&(s, n)| (s.to_owned(), n)).collect();
        let expected = OccupationPerSymmetry::PerSpin(SpinOccupationInput {
            alpha: counts(&[("σ", 3), ("π−", 1)]),
            beta: counts(&[("σ", 3)]),
        });
        for output in &outputs {
            assert_eq!(output.occupation_per_symmetry.as_ref(), Some(&expected));
        }
        // The density of the first point gives the same solution as the guess.
        let alone = coordinates.replace("[2.116, 2.3]", "[2.3]");
        let alone = run(&uhf_input(&alone, 2, "cc-pvdz_h_c_n_o", extra));
        assert_approx_eq!(abs => energy(&outputs[1]), energy(&alone[0]), 1e-9);
    }

    /// Checks that every point ends in a minimum with the energy of `points`, given with the bond
    /// length, after `n_followed` rotations.
    fn check_followed(name: &str, outputs: &[CalculationOutput], points: &[(f64, f64)], n_followed: &[usize]) {
        assert_eq!(outputs.len(), points.len(), "{name}");
        for ((output, (r, reference)), n_followed) in outputs.iter().zip(points).zip(n_followed) {
            let name = format!("{name}, R = {r}");
            assert_approx_eq!(abs => energy(output), *reference, 1e-9, "{name}");
            assert_eq!(output.warnings, [""; 0], "{name}");
            let stability = output.stability.as_ref().unwrap();
            assert!(stability.stable, "{name}");
            assert_eq!(stability.followed.as_ref().unwrap().len(), *n_followed, "{name}");
        }
    }

    #[test]
    fn test_follow_instabilities() {
        // The restricted solution of H2 is stable at 2.2 bohr and unstable beyond about 2.3.
        // Energies from PySCF as in `qc_hartree_fock/src/stability/reference_values.rs`.
        let points = [
            (2.2, -1.0683470724390562),
            (2.4, -1.0480542269114754),
            (5.0, -0.9990589140885882),
        ];
        let extra = "symmetry: { plane: 'xz' }, scf: { stability: 'follow' }";
        for (order, start, n_followed) in [
            ([0, 1, 2], "previous_point", [0, 1, 0]),
            ([2, 1, 0], "previous_point", [1, 0, 0]),
            ([0, 1, 2], "independent", [0, 1, 1]),
        ] {
            let points = order.map(|index| points[index]);
            let distances = format!("{:?}", points.map(|(r, _)| r));
            let scan = format!("{}, start: '{start}'", diatomic("H", &distances));
            let outputs = run(&uhf_input(&scan, 1, "cc-pvdz_h_he", extra));
            check_followed(&format!("{start} {order:?}"), &outputs, &points, &n_followed);
        }
    }

    #[test]
    fn test_follow_instabilities_of_rohf() {
        // Energies of triplet O2 from PySCF, as `O2_ROHF_FOLLOWED` and `O2_STRETCHED_ROHF_FOLLOWED`
        // in `qc_hartree_fock/src/stability/reference_values.rs`.
        let points = [(2.282, -149.60825691252055), (4.0, -149.39966132883734)];
        let extra = "symmetry: { plane: 'xz' }, scf: { stability: 'follow' }";
        // From the lower solution at the first point, the second one reaches it directly.
        for (order, start, n_followed) in [
            ([0, 1], "previous_point", [1, 0]),
            ([1, 0], "previous_point", [1, 0]),
            ([0, 1], "independent", [1, 1]),
        ] {
            let points = order.map(|index| points[index]);
            let distances = format!("{:?}", points.map(|(r, _)| r));
            let scan = format!("{}, start: '{start}'", diatomic("O", &distances));
            let outputs = run(&rohf_input(&scan, 3, "cc-pvdz_h_c_n_o", extra));
            check_followed(&format!("{start} {order:?}"), &outputs, &points, &n_followed);
        }
    }

    #[test]
    fn test_point() {
        let scan = resolve(&input(&diatomic("H", "[1.4, 2.0]"), "cc-pvdz_h_he", "")).unwrap();
        let point = scan.point(1).unwrap();
        assert_eq!(point.molecule().atoms(), scan.scan().geometry(1).atoms);
        assert_eq!(point.input().scan, None);
        assert_eq!(point.input().symmetry, SymmetryInput::Detect);
        assert_eq!(point.symmetry().point_group(), "D∞h");

        // A given symmetry goes before the plane of the scan.
        let scan = atom_h2("He", 1.4, "[0]", "[4]");
        let scan = resolve(&input(&scan, "cc-pvdz_h_he", "symmetry: 'none'")).unwrap();
        assert_eq!(scan.point(0).unwrap().symmetry().point_group(), "C1");
    }

    #[test]
    fn test_resolved_input_resolves_to_itself() {
        let scan = atom_h2("He", 2.0, "[0, 90]", "[4]").replace("['H', 'H']", "['He', 'H']");
        let text = input(&scan, "cc-pvdz_h_he", "").replace("charge: 0", "charge: 1");
        let first = resolve(&text).unwrap();
        let section = first.input().scan.as_ref().unwrap();
        assert_eq!(
            (section.start, section.occupation),
            (ScanStart::PreviousPoint, ScanOccupation::Lowest)
        );
        assert!(first.input().memory.is_some());
        assert!(first.input().basis.file_sha256.is_some());
        let CoordinatesInput::Jacobi { diatom_masses, .. } = &section.geometries.coordinates else {
            panic!("the scan has Jacobi coordinates");
        };
        assert!(diatom_masses.is_some());

        let value = serde_json::to_value(first.input()).unwrap();
        let second: CalculationInput = deserialize_validated(value).unwrap();
        let ResolvedCalculation::Scan(second) = second.resolve(&crates_dir()).unwrap() else {
            panic!("the input has a scan");
        };
        assert_eq!(second.input(), first.input());
        assert_eq!(second.scan(), first.scan());
    }

    #[test]
    fn test_resolve_errors() {
        let h2 = |more: &str| input(&format!("{}{more}", diatomic("H", "[1.4]")), "cc-pvdz_h_he", "");
        let error = resolve(&h2(", start: 'independent', occupation: 'previous_point'")).unwrap_err();
        assert!(matches!(error, CalculationInputError::OccupationWithoutStart), "{error:?}");

        for geometry in ["unit: 'bohr'", "atoms: []", "xyz_file: 'qc_molecule/test_data/h2o.xyz'"] {
            let text = h2("").replace("multiplicity: 1", &format!("multiplicity: 1, {geometry}"));
            let error = resolve(&text).unwrap_err();
            assert!(
                matches!(error, CalculationInputError::GeometryWithScan),
                "{geometry}: {error:?}"
            );
        }

        let error = resolve(&h2("").replace("name: 'R'", "name: 'r'")).unwrap_err();
        assert!(matches!(error, CalculationInputError::Scan(_)), "{error:?}");
        assert!(error.to_string().starts_with("`scan`: "), "{error}");

        // Errors that all points have.
        let error = resolve(&input(&diatomic("N", "[2, 3]"), "cc-pvdz_h_he", "")).unwrap_err();
        assert!(matches!(error, CalculationInputError::AoBasis(_)), "{error:?}");
        let error = resolve(&h2("").replace("multiplicity: 1", "multiplicity: 2")).unwrap_err();
        assert!(
            matches!(
                error,
                CalculationInputError::Molecule(MoleculeInputError::Molecule(
                    MoleculeError::InconsistentMultiplicity { .. }
                ))
            ),
            "{error:?}"
        );
    }

    #[test]
    fn test_schema_violations_keep_their_paths() {
        let scan = diatomic("H", "[1.4]").replace("'bohr'", "'eV'");
        let scan = format!("{scan}, start: 'sap', occupation: 1, atom: 'He', colour: 'red'");
        assert_eq!(
            violation_paths(&input(&scan, "cc-pvdz_h_he", "")),
            ["scan", "scan.atom", "scan.grid.unit", "scan.occupation", "scan.start"]
        );
    }
}
