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

/// Energies and dipole moments from PySCF, written by `reference_scripts/test_inputs.py`.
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
    /// Dipole moment about the origin in e bohr.
    dipole: [f64; 3],
}

/// The parts of `surface.json` that are compared.
#[derive(Deserialize)]
struct Surface {
    axes: Vec<Axis>,
    energy: Value,
    dipole: Dipole,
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
fn compare_scan_with_pyscf(name: &str) {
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
    for point in &reference.points {
        let energy = surface.value_at(&surface.energy, &point.variables);
        assert_approx_eq!(abs => energy, point.energy, 1e-9, "{:?}", point.variables);
        let Dipole { x, y, z } = &surface.dipole;
        let dipole = [x, y, z].map(|component| surface.value_at(component, &point.variables));
        // The errors are linear in the commutator, which has the default threshold 1e-7 here.
        assert_approx_eq!(abs iter => dipole, point.dipole, 1e-6, "{:?}", point.variables);
    }
}

#[test]
fn test_li2_vs_pyscf() {
    compare_scan_with_pyscf("li2_scan");
}

#[test]
fn test_he_h2_vs_pyscf() {
    compare_scan_with_pyscf("he_h2");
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
