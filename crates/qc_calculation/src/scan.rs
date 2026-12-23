//! Running the points of a scan.

use std::path::Path;

use log::info;
use qc_basis::BasisSet;
use qc_molecule::Atom;
use qc_molecule::input::AtomInput;
use qc_scan::{
    Geometry,
    Scan,
};
use qc_scf::Occupation;
use qc_symmetry::input::SymmetryInput;
use qc_utils::memory::MemoryBudget;

use crate::run::Solution;
use crate::{
    CalculationInput,
    CalculationInputError,
    CalculationOutput,
    MethodInput,
    PointSummary,
    ProgramInfo,
    ResolvedInput,
    RunInfo,
    ScanOccupation,
    ScanStart,
};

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
    memory: MemoryBudget,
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
        memory: MemoryBudget,
    ) -> Result<Self, CalculationInputError> {
        let resolved = Self {
            input,
            scan,
            start,
            occupation,
            basis_set,
            memory,
        };
        // An error at every point, such as an element without basis functions, is in the input
        // rather than in a geometry.
        let n_points = resolved.scan.grid().points().len();
        if let Err(error) = resolved.point(0)
            && (1..n_points).all(|index| resolved.point(index).is_err())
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
        self.resolve_point(self.point_input(self.scan.geometry(index)))
    }

    /// Runs the calculations at `points` in the given order, and passes the index and the output
    /// of each to `finished` as soon as it ends.
    ///
    /// What a point starts from is chosen by [`ScanStart`] among the `points` before it, and which
    /// orbitals it occupies by [`ScanOccupation`]. The occupation taken over is part of the input
    /// recorded in the output, and the number of the point it started from is in
    /// [`CalculationOutput::point`]. A point that fails doesn't end the scan: the failure is in its
    /// output, and later points start from converged ones.
    ///
    /// # Panics
    ///
    /// Panics if the grid has no point of an index in `points`.
    pub fn run(
        &self,
        points: &[usize],
        program: ProgramInfo,
        run: RunInfo,
        mut finished: impl FnMut(usize, CalculationOutput),
    ) {
        let mut converged: Option<ConvergedPoints> = None;
        for &index in points {
            let geometry = self.scan.geometry(index);
            let atoms = geometry.atoms.clone();
            let mut input = self.point_input(geometry);

            let (start, starts_line) = match (self.start, &converged) {
                (ScanStart::PreviousPoint, Some(converged)) => {
                    let (start, starts_line) = converged.start_for(&atoms);
                    (Some(start), starts_line)
                }
                (ScanStart::PreviousPoint, None) | (ScanStart::Independent, _) => (None, true),
            };
            if let (ScanOccupation::PreviousPoint, Some(start)) = (self.occupation, start) {
                set_occupation(&mut input, &start.solution.occupation);
            }

            let number = index + 1;
            let start_point = start.map(|start| start.index + 1);
            match start_point {
                Some(start_point) => info!("point {number}, starting from point {start_point}"),
                None => info!("point {number}"),
            }
            let (mut output, solution) = match self.resolve_point(input.clone()) {
                Ok(mut calculation) => {
                    if let Some(start) = start {
                        calculation.start_from(start.solution.density.clone());
                    }
                    calculation.run_to_solution(program.clone(), run.clone())
                }
                Err(error) => {
                    let output = CalculationOutput::failed(program.clone(), run.clone(), Some(input), &error);
                    (output, None)
                }
            };
            output.point = Some(self.point_summary(index, start_point));

            if let Some(solution) = solution {
                let point = ConvergedPoint { index, atoms, solution };
                converged = Some(match converged {
                    Some(converged) if !starts_line => ConvergedPoints {
                        previous: point,
                        ..converged
                    },
                    _ => ConvergedPoints {
                        line_start: point.clone(),
                        previous: point,
                    },
                });
            }
            finished(index, output);
        }
    }

    /// Returns the input of a single calculation of `geometry`.
    fn point_input(&self, geometry: Geometry) -> CalculationInput {
        let mut input = self.input.clone();
        input.scan = None;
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

    /// Resolves the `input` of a point, which names no files but that of the basis set.
    fn resolve_point(&self, input: CalculationInput) -> Result<ResolvedInput, CalculationInputError> {
        ResolvedInput::new(input, Path::new(""), self.basis_set.clone(), self.memory.clone())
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

/// Writes `occupation` into the settings of the method.
fn set_occupation(input: &mut CalculationInput, occupation: &Occupation) {
    let counts = match occupation {
        Occupation::Aufbau => None,
        Occupation::PerSymmetry(counts) => {
            Some(counts.iter().map(|(species, &count)| (species.to_string(), count)).collect())
        }
    };
    match &mut input.method {
        MethodInput::Rhf { scf } => scf.occupation = counts,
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
fn squared_distance(a: &[Atom], b: &[Atom]) -> f64 {
    let positions = |atoms: &[Atom]| atoms.iter().flat_map(|atom| atom.position).collect::<Vec<_>>();
    positions(a).iter().zip(positions(b)).map(|(x, y)| (x - y).powi(2)).sum()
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
    use qc_symmetry::input::PlaneInput;
    use qc_utils::assert_approx_eq;
    use qc_utils::input::deserialize_validated;

    use super::reference_values::{
        H2,
        HE_H2,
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
        let mut outputs = Vec::new();
        scan.run(points, program(), run_info(), |index, output| {
            check_schema(&output);
            assert_eq!(index, points[outputs.len()]);
            assert_eq!(output.point.as_ref().unwrap().number, index + 1);
            outputs.push(output);
        });
        assert_eq!(outputs.len(), points.len());
        outputs
    }

    /// The outputs of all points.
    fn run(json5_text: &str) -> Vec<CalculationOutput> {
        let scan = resolve(json5_text).unwrap();
        let points: Vec<usize> = (0..scan.scan().grid().points().len()).collect();
        run_points(&scan, &points)
    }

    fn energy(output: &CalculationOutput) -> f64 {
        output.energy.as_ref().unwrap_or_else(|| panic!("{:?}", output.error)).total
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
    fn test_exchange_of_equal_atoms() {
        // θ and 180° − θ are the same geometry with the atoms of H2 exchanged.
        let outputs = run(&input(&atom_h2("He", 1.4, "[0, 30, 150, 180]", "[4]"), "cc-pvdz_h_he", ""));
        let energies: Vec<f64> = outputs.iter().map(energy).collect();
        assert_approx_eq!(abs => energies[0], energies[3], 1e-10);
        assert_approx_eq!(abs => energies[1], energies[2], 1e-10);
        assert!((energies[0] - energies[1]).abs() > 1e-5, "{energies:?}");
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
            let MethodInput::Rhf { scf } = &output.input.as_ref().unwrap().method;
            scf.occupation.clone()
        };
        let ground = BTreeMap::from([("σg", 3), ("σu", 2), ("πu", 1)].map(|(s, n)| (s.to_owned(), n)));
        assert_eq!(occupation(&outputs[0]), None);
        assert_eq!(occupation(&outputs[1]), Some(ground.clone()));
        assert_eq!(outputs[1].occupation_per_symmetry, Some(ground));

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
            assert_eq!(output.occupation_per_symmetry.as_ref(), Some(&counts));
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
