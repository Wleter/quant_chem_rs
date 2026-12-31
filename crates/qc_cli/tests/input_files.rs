//! Runs the input files in `test_inputs/` against PySCF, and checks those in `example_inputs/`.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{
    Path,
    PathBuf,
};

use common::{
    empty_directory,
    qc_cli,
    stderr,
};
use qc_utils::assert_approx_eq;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

/// Energies, dipole moments and spins from PySCF, written by `reference_scripts/test_inputs.py`.
#[derive(Deserialize)]
struct Reference {
    points: Vec<ReferencePoint>,
}

#[derive(Deserialize)]
struct ReferencePoint {
    /// In bohr and degrees.
    variables: BTreeMap<String, f64>,
    /// Total energy in hartree.
    energy: f64,
    /// Dipole moment about the origin in e bohr; absent for extrapolated energies.
    dipole: Option<[f64; 3]>,
    /// Expectation value of the squared total spin, for UHF.
    s_squared: Option<f64>,
    /// Correlation energy in hartree, which `energy` includes.
    correlation_energy: Option<f64>,
    /// The part of the correction (T) in it.
    triples_energy: Option<f64>,
    /// Interaction energy with the counterpoise correction in hartree.
    interaction_energy: Option<f64>,
    /// The part of the correlation energies in it.
    interaction_correlation_energy: Option<f64>,
    /// The part of the correction (T) in it.
    interaction_triples_energy: Option<f64>,
    /// T₁ diagnostic of CCSD.
    t1_diagnostic: Option<f64>,
}

/// Whether the dipole moments of a scan have a definite sign.
#[derive(Clone, Copy)]
enum DipoleSign {
    Definite,
    /// The charge is localised on one of two equal atoms. The solutions with the charge on either
    /// atom have the same energy, and which of them is found is arbitrary.
    Arbitrary,
}

/// The parts of `surface.json` that are compared.
#[derive(Deserialize)]
struct Surface {
    axes: Vec<Axis>,
    energy: Value,
    correlation_energy: Option<Value>,
    triples_energy: Option<Value>,
    interaction_energy: Option<Value>,
    interaction_correlation_energy: Option<Value>,
    interaction_triples_energy: Option<Value>,
    t1_diagnostic: Option<Value>,
    dipole: Option<Dipole>,
}

#[derive(Deserialize)]
struct Dipole {
    x: Value,
    y: Value,
    z: Value,
}

#[derive(Deserialize)]
struct Axis {
    name: String,
    values: Vec<f64>,
}

impl Surface {
    /// Returns the element of `array` at the grid point `variables`, which must agree to 1e-10.
    fn value_at(&self, array: &Value, variables: &BTreeMap<String, f64>) -> f64 {
        assert_eq!(self.axes.len(), variables.len());
        let mut value = array;
        for axis in &self.axes {
            let wanted = variables[&axis.name];
            let index = axis
                .values
                .iter()
                .position(|value| (value - wanted).abs() < 1e-10)
                .unwrap_or_else(|| panic!("no {} = {wanted} in {:?}", axis.name, axis.values));
            value = &value[index];
        }
        value.as_f64().unwrap()
    }

    /// Compares the energies at `point` with the reference and returns the total one.
    fn compare_energies(&self, point: &ReferencePoint) -> f64 {
        let energy = self.value_at(&self.energy, &point.variables);
        assert_approx_eq!(abs => energy, point.energy, 1e-9, "{:?}", point.variables);
        for (computed, expected) in [
            (&self.correlation_energy, point.correlation_energy),
            (&self.triples_energy, point.triples_energy),
            (&self.interaction_energy, point.interaction_energy),
            (&self.interaction_correlation_energy, point.interaction_correlation_energy),
            (&self.interaction_triples_energy, point.interaction_triples_energy),
        ] {
            assert_eq!(computed.is_some(), expected.is_some());
            if let (Some(computed), Some(expected)) = (computed, expected) {
                let computed = self.value_at(computed, &point.variables);
                assert_approx_eq!(abs => computed, expected, 1e-9, "{:?}", point.variables);
            }
        }
        energy
    }
}

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn read_json<T: DeserializeOwned>(path: &Path) -> T {
    let text = fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// Runs the scan `test_inputs/<name>.json5`, collects its results and compares all of them with
/// `test_inputs/reference_output/<name>.json`.
fn compare_scan_with_pyscf(name: &str, dipole_sign: DipoleSign) {
    let root = repository_root();
    let scan = empty_directory(&format!("input_files_{name}")).join("scan");
    let scan_argument = scan.to_str().unwrap();
    let input = format!("test_inputs/{name}.json5");
    for arguments in [&["run", &input, "-o", scan_argument][..], &["collect", scan_argument]] {
        let process = qc_cli(&root, arguments);
        assert_eq!(process.status.code(), Some(0), "{arguments:?}: {}", stderr(&process));
    }

    let surface: Surface = read_json(&scan.join("surface.json"));
    let reference: Reference = read_json(&root.join(format!("test_inputs/reference_output/{name}.json")));
    let n_points: usize = surface.axes.iter().map(|axis| axis.values.len()).product();
    assert_eq!(n_points, reference.points.len());
    for (index, point) in reference.points.iter().enumerate() {
        let energy = surface.compare_energies(point);
        assert_eq!(surface.t1_diagnostic.is_some(), point.t1_diagnostic.is_some());
        if let (Some(computed), Some(expected)) = (&surface.t1_diagnostic, point.t1_diagnostic) {
            let computed = surface.value_at(computed, &point.variables);
            assert_approx_eq!(abs => computed, expected, 1e-8, "{:?}", point.variables);
        }
        let Dipole { x, y, z } = surface.dipole.as_ref().unwrap();
        let reference_dipole = point.dipole.unwrap();
        let mut dipole = [x, y, z].map(|component| surface.value_at(component, &point.variables));
        let projection: f64 = dipole.iter().zip(&reference_dipole).map(|(a, b)| a * b).sum();
        if matches!(dipole_sign, DipoleSign::Arbitrary) && projection < 0.0 {
            dipole = dipole.map(|component| -component);
        }
        // The errors are linear in the commutator, whose threshold is at most 1e-7 here.
        assert_approx_eq!(abs iter => dipole, reference_dipole, 1e-6, "{:?}", point.variables);

        // The tables don't have the spin. The references are in the order of the scan.
        let output: Value = read_json(&scan.join(format!("points/{:04}.json", index + 1)));
        assert_eq!(output["energy"]["total"].as_f64(), Some(energy), "{:?}", point.variables);
        let s_squared = output["spin_squared"]["expectation"].as_f64();
        assert_eq!(s_squared.is_some(), point.s_squared.is_some(), "{:?}", point.variables);
        if let (Some(computed), Some(expected)) = (s_squared, point.s_squared) {
            assert_approx_eq!(abs => computed, expected, 1e-6, "{:?}", point.variables);
        }
    }
}

#[test]
fn test_li2_vs_pyscf() {
    compare_scan_with_pyscf("li2_scan", DipoleSign::Definite);
}

#[test]
fn test_li2_uhf_vs_pyscf() {
    compare_scan_with_pyscf("li2_uhf", DipoleSign::Definite);
}

#[test]
fn test_li2_triplet_rohf_vs_pyscf() {
    compare_scan_with_pyscf("li2_triplet_rohf", DipoleSign::Definite);
}

#[test]
fn test_he2_cation_uhf_vs_pyscf() {
    compare_scan_with_pyscf("he2_cation_uhf", DipoleSign::Arbitrary);
}

#[test]
fn test_he2_cation_rohf_vs_pyscf() {
    compare_scan_with_pyscf("he2_cation_rohf", DipoleSign::Arbitrary);
}

#[test]
fn test_he_h2_vs_pyscf() {
    compare_scan_with_pyscf("he_h2", DipoleSign::Definite);
}

#[test]
fn test_he_h2_density_fitting_vs_pyscf() {
    compare_scan_with_pyscf("he_h2_density_fitting", DipoleSign::Definite);
}

#[test]
fn test_he_h2_mp2_vs_pyscf() {
    compare_scan_with_pyscf("he_h2_mp2", DipoleSign::Definite);
}

#[test]
fn test_he_h2_interaction_vs_pyscf() {
    compare_scan_with_pyscf("he_h2_interaction", DipoleSign::Definite);
}

#[test]
fn test_he_h2_ccsd_vs_pyscf() {
    compare_scan_with_pyscf("he_h2_ccsd", DipoleSign::Definite);
}

#[test]
fn test_h_h2_rohf_vs_pyscf() {
    compare_scan_with_pyscf("h_h2_rohf", DipoleSign::Definite);
}

#[test]
fn test_h_h2_rohf_mp2_vs_pyscf() {
    compare_scan_with_pyscf("h_h2_rohf_mp2", DipoleSign::Definite);
}

#[test]
fn test_h_h2_rohf_ccsd_vs_pyscf() {
    compare_scan_with_pyscf("h_h2_rohf_ccsd", DipoleSign::Definite);
}

#[test]
fn test_h_h2_rohf_ccsd_t_vs_pyscf() {
    compare_scan_with_pyscf("h_h2_rohf_ccsd_t", DipoleSign::Definite);
}

#[test]
fn test_h_h2_rohf_rccsd_vs_pyscf() {
    compare_scan_with_pyscf("h_h2_rohf_rccsd", DipoleSign::Definite);
}

#[test]
fn test_he2_extrapolated_vs_pyscf() {
    let root = repository_root();
    let directory = empty_directory("input_files_he2_extrapolated");
    let path = |name: &str| directory.join(name).to_str().unwrap().to_owned();
    let (smaller, larger, limit) = (path("avtz"), path("avqz"), path("limit"));
    for arguments in [
        &["run", "test_inputs/he2_avtz.json5", "-o", &smaller][..],
        &["run", "test_inputs/he2_avqz.json5", "-o", &larger],
        &["extrapolate", &smaller, &larger, "--cardinal-numbers", "3", "4", "-o", &limit],
    ] {
        let process = qc_cli(&root, arguments);
        assert_eq!(process.status.code(), Some(0), "{arguments:?}: {}", stderr(&process));
    }
    let surface: Surface = read_json(&directory.join("limit/surface.json"));
    let reference: Reference = read_json(&root.join("test_inputs/reference_output/he2_extrapolated.json"));
    assert_eq!(surface.axes[0].values.len(), reference.points.len());
    assert!(surface.dipole.is_none() && surface.t1_diagnostic.is_none());
    for point in &reference.points {
        surface.compare_energies(point);
    }
}

#[test]
fn test_he2_ccsd_t_vs_pyscf() {
    compare_scan_with_pyscf("he2_ccsd_t", DipoleSign::Definite);
}

/// The correction (T) is extrapolated like the correlation energy, in scans and single outputs.
#[test]
fn test_extrapolated_triples() {
    let root = repository_root();
    let directory = empty_directory("input_files_extrapolated_triples");
    let path = |name: &str| directory.join(name).to_str().unwrap().to_owned();
    let input = fs::read_to_string(root.join("test_inputs/he2_ccsd_t.json5"))
        .unwrap()
        .replace("../basis_files", root.join("basis_files").to_str().unwrap());
    fs::write(path("avtz.json5"), &input).unwrap();
    fs::write(path("avqz.json5"), input.replace("aug-cc-pvtz", "aug-cc-pvqz")).unwrap();
    let (smaller, larger) = (path("avtz"), path("avqz"));
    let first_points = [&smaller, &larger].map(|scan| format!("{scan}/points/0001.json"));
    let numbers = ["--cardinal-numbers", "3", "4", "-o"];
    for arguments in [
        &["run", &path("avtz.json5"), "-o", &smaller][..],
        &["run", &path("avqz.json5"), "-o", &larger],
        &["collect", &smaller],
        &["collect", &larger],
        &[&["extrapolate", &smaller, &larger], &numbers[..], &[&path("limit")]].concat(),
        &[
            &["extrapolate", &first_points[0], &first_points[1]],
            &numbers[..],
            &[&path("limit.json")],
        ]
        .concat(),
    ] {
        let process = qc_cli(&root, arguments);
        assert_eq!(process.status.code(), Some(0), "{arguments:?}: {}", stderr(&process));
    }
    let [smaller, larger, limit] =
        ["avtz", "avqz", "limit"].map(|name| read_json::<Surface>(&directory.join(name).join("surface.json")));
    let single: Value = read_json(&directory.join("limit.json"));
    type Quantity = fn(&Surface) -> &Option<Value>;
    let quantities: [(Quantity, &Value); 2] = [
        (|surface| &surface.triples_energy, &single["triples"]),
        (
            |surface| &surface.interaction_triples_energy,
            &single["interaction_energy"]["triples"],
        ),
    ];
    for (quantity, of_first_point) in quantities {
        let [smaller, larger, limit] = [&smaller, &larger, &limit].map(|surface| quantity(surface).as_ref().unwrap());
        for point in 0..2 {
            let [smaller, larger, limit] = [smaller, larger, limit].map(|array| array[point].as_f64().unwrap());
            assert_approx_eq!(limit, (64.0 * larger - 27.0 * smaller) / 37.0, 1e-12);
        }
        assert_eq!(of_first_point, &limit[0]);
    }
}

#[test]
fn test_rbhe_cation_vs_pyscf() {
    compare_scan_with_pyscf("rbhe_cation", DipoleSign::Definite);
}

/// The examples are too long to run here, but they have to stay valid, with their basis files.
#[test]
fn test_examples_are_valid() {
    let root = repository_root();
    let mut n_examples = 0;
    for entry in fs::read_dir(root.join("example_inputs")).unwrap() {
        let path = entry.unwrap().path();
        let process = qc_cli(&root, &["check", path.to_str().unwrap()]);
        assert_eq!(process.status.code(), Some(0), "{}: {}", path.display(), stderr(&process));
        n_examples += 1;
    }
    assert!(n_examples > 0);
}
