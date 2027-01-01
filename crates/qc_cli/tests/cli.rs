//! Runs the program on input files, as a user does.

mod common;

use std::fs;
use std::path::{
    Path,
    PathBuf,
};
use std::process::{
    Command,
    Stdio,
};
use std::time::Duration;

use common::{
    empty_directory,
    qc_cli,
    stderr,
};
use qc_calculation::{
    CalculationOutput,
    Status,
};
use qc_utils::assert_approx_eq;
use serde_json::Value;

/// Water in cc-pVDZ at the geometry of the PySCF reference in
/// `qc_calculation/src/run/reference_values.rs`.
const WATER: &str = r#"{
    $schema: "schemas/input.schema.json",
    molecule: { charge: 0, multiplicity: 1, unit: "bohr", atoms: [
        { element: "O", position: [0, -0.143225816552, 0] },
        { element: "H", position: [1.638036840407, 1.136548822547, 0] },
        { element: "H", position: [-1.638036840407, 1.136548822547, 0] },
    ] },
    basis: { file: "basis.json" },
    method: "rhf",
}"#;

/// H2 in STO-3G at 1.4 bohr.
const H2: &str = r#"
method = "rhf"

[molecule]
charge = 0
multiplicity = 1
unit = "bohr"
atoms = [{ element = "H", position = [0, 0, 0] }, { element = "H", position = [0, 0, 1.4] }]

[basis]
file = "basis.json"
"#;

/// Creates an empty directory for one test, with the basis file `basis` as `basis.json`.
fn directory(test: &str, basis: &str) -> PathBuf {
    let directory = empty_directory(test);
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../qc_basis/test_data")
        .join(basis);
    fs::copy(source, directory.join("basis.json")).unwrap();
    directory
}

fn read_output(path: &Path) -> CalculationOutput {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn test_run_vs_pyscf() {
    let directory = directory("run_vs_pyscf", "cc-pvdz_h_o.json");
    fs::write(directory.join("water.json5"), WATER).unwrap();
    let process = qc_cli(&directory, &["run", "water.json5"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    assert!(process.stdout.is_empty());

    let output = read_output(&directory.join("water.out.json"));
    assert_eq!(output.status, Status::Converged);
    assert_approx_eq!(abs => output.energy.as_ref().unwrap().total, -75.98979581991837, 1e-9);
    assert_eq!(output.program.name, "qc_cli");
    // The date and time have the form 2026-12-23T12:00:00+01:00.
    assert_eq!(output.run.started.len(), 25, "{}", output.run.started);
    assert!(output.run.started.parse::<jiff::Timestamp>().is_ok());

    // The recorded input is itself an input file with the same energy.
    let input = serde_json::to_string(&output.input).unwrap();
    fs::write(directory.join("again.json"), input).unwrap();
    let process = qc_cli(&directory, &["run", "again.json", "-o", "second.json"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    let second = read_output(&directory.join("second.json"));
    assert_eq!(second.energy, output.energy);
    assert_eq!(second.input, output.input);
}

#[test]
fn test_threads() {
    let directory = directory("threads", "cc-pvdz_h_o.json");
    let input = WATER.replace(
        "method:",
        "parallel: { threads: 2 }, correlation: { method: 'ccsd(t)' }, method:",
    );
    fs::write(directory.join("water.json5"), input).unwrap();
    let run = |arguments: &[&str]| {
        let arguments = [&["run", "water.json5", "--force"], arguments].concat();
        let process = qc_cli(&directory, &arguments);
        assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
        let output = read_output(&directory.join("water.out.json"));
        let n_threads = output.input.unwrap().parallel.threads.unwrap().get();
        (n_threads, output.energy.unwrap().total)
    };
    // The option replaces the number in the input.
    let (n_threads, energy) = run(&[]);
    assert_eq!(n_threads, 2);
    assert_eq!(run(&["--threads", "1"]), (1, energy));
    assert_eq!(run(&["-t", "5"]), (5, energy));

    let process = qc_cli(&directory, &["run", "water.json5", "--threads", "0"]);
    assert_eq!(process.status.code(), Some(2), "{}", stderr(&process));
}

#[test]
fn test_paths_are_relative_to_input() {
    let directory = directory("relative_paths", "sto-3g_h_o.json");
    fs::write(directory.join("h2.toml"), H2).unwrap();
    let parent = directory.parent().unwrap();
    let process = qc_cli(parent, &["run", "relative_paths/h2.toml"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    // Szabo and Ostlund, Modern Quantum Chemistry, section 3.5.2: −1.1167 Eₕ.
    let energy = read_output(&directory.join("h2.out.json")).energy.unwrap().total;
    assert_approx_eq!(abs => energy, -1.1167, 5e-5);
}

#[test]
fn test_existing_output() {
    let directory = directory("existing_output", "sto-3g_h_o.json");
    fs::write(directory.join("h2.toml"), H2).unwrap();
    fs::write(directory.join("h2.out.json"), "kept").unwrap();

    let process = qc_cli(&directory, &["run", "h2.toml"]);
    assert_eq!(process.status.code(), Some(1));
    assert!(stderr(&process).contains("--force"), "{}", stderr(&process));
    assert_eq!(fs::read_to_string(directory.join("h2.out.json")).unwrap(), "kept");

    let process = qc_cli(&directory, &["run", "h2.toml", "--force"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    assert_eq!(read_output(&directory.join("h2.out.json")).status, Status::Converged);

    // The input file is never overwritten.
    let process = qc_cli(&directory, &["run", "h2.toml", "-o", "./h2.toml", "--force"]);
    assert_eq!(process.status.code(), Some(1));
    assert_eq!(fs::read_to_string(directory.join("h2.toml")).unwrap(), H2);
}

#[test]
fn test_failures_are_written() {
    let directory = directory("failures", "sto-3g_h_o.json");
    let limited = format!("{H2}\n[scf.convergence]\nmax_iterations = 1\n");
    let missing = H2.replace("basis.json", "missing.json");
    let misspelt = H2.replace("multiplicity", "multiplicty");
    let malformed = H2.replace("method =", "method");
    for (name, text, status, has_input, message) in [
        ("limited", &limited, Status::NotConverged, true, "not converged after 1"),
        ("missing", &missing, Status::Failed, true, "missing.json"),
        ("misspelt", &misspelt, Status::Failed, false, "multiplicty"),
        ("malformed", &malformed, Status::Failed, false, "malformed.toml"),
    ] {
        let input = format!("{name}.toml");
        fs::write(directory.join(&input), text).unwrap();
        let process = qc_cli(&directory, &["run", &input]);
        assert_eq!(process.status.code(), Some(1), "{name}");
        assert!(stderr(&process).contains("error: "), "{name}");
        assert!(stderr(&process).contains(message), "{name}: {}", stderr(&process));

        let output = read_output(&directory.join(format!("{name}.out.json")));
        assert_eq!(output.status, status, "{name}");
        assert_eq!(output.input.is_some(), has_input, "{name}");
        assert!(output.error.unwrap().contains(message), "{name}");
    }

    // Without an input there is no output either.
    for input in ["absent.toml", "basis.yaml"] {
        let process = qc_cli(&directory, &["run", input, "-o", "none.json"]);
        assert_eq!(process.status.code(), Some(1), "{input}");
        assert!(stderr(&process).contains(input), "{}", stderr(&process));
        assert!(!directory.join("none.json").exists(), "{input}");
    }
}

#[test]
fn test_verbosity() {
    let directory = directory("verbosity", "sto-3g_h_o.json");
    fs::write(directory.join("h2.toml"), H2).unwrap();
    let messages = |flag: &[&str]| {
        let process = qc_cli(&directory, &[&["run", "h2.toml", "--force"], flag].concat());
        assert_eq!(process.status.code(), Some(0), "{flag:?}");
        stderr(&process)
    };
    assert_eq!(messages(&["-q"]), "");
    let default = messages(&[]);
    assert!(default.contains("total energy -1.11"), "{default}");
    assert!(!default.contains("SCF iteration   1"), "{default}");
    assert!(messages(&["-v"]).contains("SCF iteration   1"));
    assert_eq!(qc_cli(&directory, &["run", "h2.toml", "-q", "-v"]).status.code(), Some(2));
}

#[test]
fn test_check() {
    let directory = directory("check", "cc-pvdz_h_o.json");
    fs::write(directory.join("water.json5"), WATER).unwrap();
    let process = qc_cli(&directory, &["check", "water.json5"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    let report: Value = serde_json::from_slice(&process.stdout).unwrap();
    assert_eq!(report["input"]["scf"]["convergence"]["max_iterations"], 100);
    assert_eq!(report["system"]["n_functions"], 24);
    assert_eq!(report["system"]["point_group"], "Cs");
    assert!(!directory.join("water.out.json").exists());

    fs::write(directory.join("bad.json5"), WATER.replace("\"rhf\"", "\"rhv\"")).unwrap();
    let process = qc_cli(&directory, &["check", "bad.json5"]);
    assert_eq!(process.status.code(), Some(1));
    assert!(process.stdout.is_empty());
    assert!(stderr(&process).contains("at `method`"), "{}", stderr(&process));
}

/// H2 in cc-pVDZ at the distances of the PySCF reference in
/// `qc_calculation/src/scan/reference_values.rs`.
const H2_SCAN: &str = r#"{
    molecule: { charge: 0, multiplicity: 1 },
    scan: {
        coordinates: "diatomic", atoms: ["H", "H"],
        grid: { type: "points", name: "R", values: [1.0, 1.4, 2.0, 3.0], unit: "bohr" },
    },
    basis: { file: "basis.json" },
    method: "rhf",
}"#;
const H2_ENERGIES: [f64; 4] = [
    -1.0713554664789,
    -1.1287094489798934,
    -1.0892825747310493,
    -0.9862998431546404,
];

/// He + H2 at 3 angles and 6 distances.
const HE_H2_SCAN: &str = r#"{
    molecule: { charge: 0, multiplicity: 1 },
    scan: {
        coordinates: "jacobi", atom: "He", diatom: ["H", "H"],
        grid: { type: "cartesian", components: [
            { type: "points", name: "r", values: [1.4], unit: "bohr" },
            { type: "linear", name: "theta", start: 0, end: 90, n: 3, unit: "deg" },
            { type: "linear", name: "R", start: 3, end: 8, n: 6, unit: "bohr" },
        ] },
    },
    basis: { file: "basis.json" },
    method: "rhf",
}"#;

/// The numbers of the points in the scan directory at `path`, by the names of their files.
fn finished_points(path: &Path) -> Vec<usize> {
    let mut numbers: Vec<usize> = fs::read_dir(path.join("points"))
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_str()
                .unwrap()
                .strip_suffix(".json")?
                .parse()
                .ok()
        })
        .collect();
    numbers.sort_unstable();
    numbers
}

fn read_points(path: &Path) -> Vec<CalculationOutput> {
    finished_points(path)
        .iter()
        .map(|number| read_output(&path.join(format!("points/{number:04}.json"))))
        .collect()
}

fn energies(outputs: &[CalculationOutput]) -> Vec<f64> {
    outputs.iter().map(|output| output.energy.as_ref().unwrap().total).collect()
}

fn start_points(outputs: &[CalculationOutput]) -> Vec<Option<usize>> {
    outputs
        .iter()
        .map(|output| output.point.as_ref().unwrap().start_point)
        .collect()
}

#[test]
fn test_scan_vs_pyscf() {
    let directory = directory("scan", "cc-pvdz_h_he.json");
    fs::write(directory.join("h2.json5"), H2_SCAN).unwrap();
    let run = |arguments: &[&str], code: i32| {
        let process = qc_cli(&directory, &[&["run", "h2.json5"], arguments].concat());
        assert_eq!(process.status.code(), Some(code), "{arguments:?}: {}", stderr(&process));
        stderr(&process)
    };
    let scan = directory.join("h2.scan");

    // One process per point, in any order: each starts from the closest point there is.
    run(&["-i", "4"], 0);
    run(&["-i", "1"], 0);
    assert_eq!(finished_points(&scan), [1, 4]);
    run(&["-i", "2-3"], 0);
    let outputs = read_points(&scan);
    assert_eq!(start_points(&outputs), [Some(4), Some(1), Some(2), None]);
    for (energy, reference) in energies(&outputs).into_iter().zip(H2_ENERGIES) {
        assert_approx_eq!(abs => energy, reference, 1e-9);
    }

    // Nothing is left to do, and nothing is changed, until it is forced.
    assert!(run(&[], 0).contains("0 of 4 points computed, 4 had a result"));
    assert_eq!(read_points(&scan), outputs);
    assert!(run(&["--force"], 0).contains("4 of 4 points computed"));
    assert_eq!(start_points(&read_points(&scan)), [None, Some(1), Some(2), Some(3)]);

    // Another directory, and points that don't exist.
    run(&["-o", "other", "-i", "1"], 0);
    assert_eq!(finished_points(&directory.join("other")), [1]);
    assert!(run(&["-i", "3-5"], 1).contains("no point 5"));

    // An input with other results needs another directory; the memory limit doesn't change them.
    let changed = H2_SCAN.replace("3.0]", "3.5]");
    fs::write(directory.join("h2.json5"), changed).unwrap();
    assert!(run(&[], 1).contains("`scan` is different"));
    let limited = H2_SCAN.replace("method:", "memory: [1, \"GiB\"], method:");
    fs::write(directory.join("h2.json5"), limited).unwrap();
    run(&[], 0);

    let process = qc_cli(&directory, &["check", "h2.json5"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    let report: Value = serde_json::from_slice(&process.stdout).unwrap();
    assert_eq!(report["n_points"], 4);
    assert_eq!(report["system"]["n_functions"], 10);
}

#[test]
fn test_retry_failed() {
    let directory = directory("retry_failed", "cc-pvdz_h_he.json");
    let limited = |n: usize| {
        H2_SCAN.replace(
            "method:",
            &format!("scf: {{ convergence: {{ max_iterations: {n} }} }}, method:"),
        )
    };
    fs::write(directory.join("h2.json5"), limited(1)).unwrap();
    let scan = directory.join("h2.scan");
    let run = |arguments: &[&str]| qc_cli(&directory, &[&["run", "h2.json5"], arguments].concat());

    let process = run(&["-i", "1-3"]);
    assert_eq!(process.status.code(), Some(1));
    assert!(stderr(&process).contains("--retry-failed"), "{}", stderr(&process));
    assert!(read_points(&scan).iter().all(|output| output.status == Status::NotConverged));

    // Failed points stay as they are unless they are to be computed again.
    fs::write(directory.join("h2.json5"), limited(100)).unwrap();
    let process = run(&[]);
    assert_eq!(process.status.code(), Some(1));
    assert!(
        stderr(&process).contains("1 of 4 points computed, 3 had"),
        "{}",
        stderr(&process)
    );
    let process = run(&["--retry-failed"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    assert!(
        stderr(&process).contains("3 of 4 points computed, 1 had"),
        "{}",
        stderr(&process)
    );
    for (energy, reference) in energies(&read_points(&scan)).into_iter().zip(H2_ENERGIES) {
        assert_approx_eq!(abs => energy, reference, 1e-9);
    }

    // A single calculation has no points.
    fs::write(directory.join("h2.toml"), H2).unwrap();
    for arguments in [["--retry-failed", "-q"], ["-i", "1"]] {
        let process = qc_cli(&directory, &[&["run", "h2.toml"], arguments.as_slice()].concat());
        assert_eq!(process.status.code(), Some(1));
        assert!(!directory.join("h2.out.json").exists());
    }
}

#[test]
fn test_point_of_another_process_is_left_out() {
    let directory = directory("claimed", "cc-pvdz_h_he.json");
    fs::write(directory.join("h2.json5"), H2_SCAN).unwrap();
    let scan = directory.join("h2.scan");
    fs::create_dir_all(scan.join("locks")).unwrap();
    let lock = fs::File::create(scan.join("locks/0002")).unwrap();
    lock.lock().unwrap();
    let process = qc_cli(&directory, &["run", "h2.json5"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    assert!(stderr(&process).contains("1 are being computed"), "{}", stderr(&process));
    assert_eq!(finished_points(&scan), [1, 3, 4]);

    drop(lock);
    assert_eq!(qc_cli(&directory, &["run", "h2.json5"]).status.code(), Some(0));
    assert_eq!(finished_points(&scan), [1, 2, 3, 4]);
}

#[test]
fn test_points_at_the_same_time() {
    let directory = directory("simultaneous_points", "cc-pvdz_h_he.json");
    let run = |name: &str, parallel: &str| {
        let input = HE_H2_SCAN.replace("method:", &format!("parallel: {{ {parallel} }}, method:"));
        fs::write(directory.join(format!("{name}.json5")), input).unwrap();
        let process = qc_cli(&directory, &["run", &format!("{name}.json5")]);
        assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
        (read_points(&directory.join(format!("{name}.scan"))), stderr(&process))
    };
    let (in_order, messages) = run("in_order", "threads: 1");
    assert!(!messages.contains("at the same time"), "{messages}");
    // Three lines, so never more than three points.
    for (name, parallel, n_points) in [
        ("two", "threads: 2, points: 2", 2),
        ("auto", "threads: 4, points: 'auto'", 3),
        ("many", "threads: 5, points: 5", 3),
    ] {
        let (outputs, messages) = run(name, parallel);
        assert!(
            messages.contains(&format!("{n_points} points at the same time")),
            "{messages}"
        );
        assert!(messages.contains(&format!("[{n_points}] point")), "{messages}");
        assert_eq!(outputs.len(), 18, "{name}");
        // Every point starts from the same one as without others at the same time.
        assert_eq!(start_points(&outputs), start_points(&in_order), "{name}");
        for (energy, expected) in energies(&outputs).into_iter().zip(energies(&in_order)) {
            assert_approx_eq!(abs => energy, expected, 1e-12, "{name}");
        }
    }
}

#[test]
fn test_lines_without_converged_points() {
    // No line gives a start to the next one, which must not wait for it.
    let directory = directory("lines_without_start", "cc-pvdz_h_he.json");
    let limited = "parallel: { threads: 3, points: 3 }, scf: { convergence: { max_iterations: 1 } }, method:";
    fs::write(directory.join("he_h2.json5"), HE_H2_SCAN.replace("method:", limited)).unwrap();
    let process = qc_cli(&directory, &["run", "he_h2.json5"]);
    assert_eq!(process.status.code(), Some(1), "{}", stderr(&process));
    let outputs = read_points(&directory.join("he_h2.scan"));
    assert_eq!(start_points(&outputs), [None; 18]);
}

#[test]
fn test_processes_share_points() {
    let directory = directory("shared_points", "cc-pvdz_h_he.json");
    fs::write(directory.join("he_h2.json5"), HE_H2_SCAN).unwrap();
    let processes: Vec<_> = (0..3)
        .map(|_| {
            Command::new(env!("CARGO_BIN_EXE_qc_cli"))
                .args(["run", "he_h2.json5"])
                .current_dir(&directory)
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    // Every point is computed exactly once.
    let mut n_computed = 0;
    for process in processes {
        let process = process.wait_with_output().unwrap();
        assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
        n_computed += stderr(&process).matches("total energy").count();
    }
    assert_eq!(n_computed, 18);
    assert_eq!(finished_points(&directory.join("he_h2.scan")), (1..=18).collect::<Vec<_>>());
}

#[test]
fn test_killed_scan_continues() {
    let directory = directory("killed_scan", "cc-pvdz_h_he.json");
    fs::write(directory.join("he_h2.json5"), HE_H2_SCAN).unwrap();
    let run = |output: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_qc_cli"));
        command
            .args(["run", "he_h2.json5", "-q", "-o", output])
            .current_dir(&directory);
        command
    };
    let mut process = run("killed").spawn().unwrap();
    let killed = directory.join("killed");
    while finished_points(&killed).len() < 8 {
        assert!(process.try_wait().unwrap().is_none(), "the scan ended before it was killed");
        std::thread::sleep(Duration::from_millis(2));
    }
    process.kill().unwrap();
    process.wait().unwrap();
    let n_finished = finished_points(&killed).len();
    assert!(n_finished < 18);

    assert!(run("killed").status().unwrap().success());
    assert!(run("whole").status().unwrap().success());
    let (killed, whole) = (read_points(&killed), read_points(&directory.join("whole")));
    assert_eq!(killed.len(), 18);
    // The rest of the points start from the same ones as without the interruption.
    assert_eq!(start_points(&killed), start_points(&whole));
    assert_eq!(energies(&killed), energies(&whole));
}

/// Energies of He + H2 at `r` = 1.4 in cc-pVDZ from PySCF, as in
/// `qc_calculation/src/scan/reference_values.rs`: rows `R` = 3, 5, 8, columns `theta` = 0, 45, 90.
const HE_H2_ENERGIES: [[f64; 3]; 3] = [
    [-3.9473863945245062, -3.9527036288306627, -3.957194663040057],
    [-3.9832699199701214, -3.9833362990810075, -3.983390910556741],
    [-3.983882560931509, -3.98387638726676, -3.9838709350143775],
];

#[test]
fn test_collect_vs_pyscf() {
    let directory = directory("collect", "cc-pvdz_h_he.json");
    let input = HE_H2_SCAN
        .replace("start: 3, end: 8, n: 6", "values: [3, 5, 8]")
        .replace("{ type: \"linear\", name: \"R\"", "{ type: \"points\", name: \"R\"");
    let limited = input.replace("method:", "scf: { convergence: { max_iterations: 1 } }, method:");
    let run = |arguments: &[&str], code: i32| {
        let process = qc_cli(&directory, arguments);
        assert_eq!(process.status.code(), Some(code), "{arguments:?}: {}", stderr(&process));
        stderr(&process)
    };
    let read = |name: &str| fs::read_to_string(directory.join("he_h2.scan").join(name)).unwrap();
    let surface = || -> Value { serde_json::from_str(&read("surface.json")).unwrap() };
    let collect = ["collect", "he_h2.scan"];

    // Point 5 is θ = 45°, R = 5. It is missing at first, then doesn't converge.
    fs::write(directory.join("he_h2.json5"), &input).unwrap();
    run(&["run", "he_h2.json5", "-i", "1-4,6-9"], 0);
    assert!(run(&collect, 0).contains("point 5 has no energy: missing"));
    assert_eq!(surface()["missing"][0]["status"], "missing");
    fs::write(directory.join("he_h2.json5"), limited).unwrap();
    run(&["run", "he_h2.json5", "-i", "5"], 1);
    assert!(run(&collect, 0).contains("point 5 has no energy: not_converged"));
    let with_gap = surface();
    assert_eq!(with_gap["energy"][0][1][1], Value::Null);
    assert_eq!(with_gap["missing"].as_array().unwrap().len(), 1);
    assert_eq!(with_gap["missing"][0]["point"], 5);
    assert_eq!(with_gap["missing"][0]["variables"]["theta"], 45.0);
    assert_eq!(read("surface.csv").lines().nth(2).unwrap().split(',').nth(3), Some(""));

    // Computed again, it fills the gap.
    fs::write(directory.join("he_h2.json5"), &input).unwrap();
    run(&["run", "he_h2.json5", "--retry-failed"], 0);
    assert!(!run(&collect, 0).contains("no energy"));
    let surface = surface();
    assert_eq!(surface["missing"], Value::Array(Vec::new()));
    let names: Vec<&str> = surface["axes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|axis| axis["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["r", "R", "theta"]);
    let csv = read("surface.csv");
    assert_eq!(csv.lines().next(), Some("r [bohr],R [bohr],0,45,90"));
    for (i, row) in HE_H2_ENERGIES.iter().enumerate() {
        let cells: Vec<f64> = csv
            .lines()
            .nth(i + 1)
            .unwrap()
            .split(',')
            .map(|cell| cell.parse().unwrap())
            .collect();
        assert_eq!(cells[..2], [1.4, [3.0, 5.0, 8.0][i]]);
        for (j, reference) in row.iter().enumerate() {
            let energy = surface["energy"][0][i][j].as_f64().unwrap();
            assert_approx_eq!(abs => energy, *reference, 1e-9, "{i}, {j}");
            assert_eq!(cells[j + 2], energy);
        }
    }

    // The schema that is written fits the file.
    run(&["schema", "--out", "schemas"], 0);
    let schema = fs::read_to_string(directory.join("schemas/surface.schema.json")).unwrap();
    let validator = jsonschema::validator_for(&serde_json::from_str(&schema).unwrap()).unwrap();
    for value in [&surface, &with_gap] {
        let errors: Vec<String> = validator.iter_errors(value).map(|error| error.to_string()).collect();
        assert!(errors.is_empty(), "{errors:#?}");
    }

    // The other options.
    run(&["collect", "he_h2.scan", "--flat", "-o", "tables"], 0);
    let flat = fs::read_to_string(directory.join("tables/points.csv")).unwrap();
    assert_eq!(flat.lines().count(), 10);
    assert!(!directory.join("tables/surface.csv").exists());
    run(&["collect", "he_h2.scan", "--columns", "R"], 0);
    assert_eq!(read("surface.csv").lines().next(), Some("r [bohr],theta [deg],3,5,8"));
    assert!(run(&["collect", "he_h2.scan", "--columns", "phi"], 1).contains("only r, theta, R"));
    assert!(run(&["collect", "."], 1).contains("not the directory of a scan"));
}

/// Returns the limit of Hartree–Fock energies with the cardinal numbers 2 and 3.
fn hartree_fock_limit(smaller: f64, larger: f64) -> f64 {
    larger + (larger - smaller) / (1.63f64.exp() - 1.0)
}

/// STO-3G and cc-pVDZ take the places of a double- and a triple-zeta basis set of one family.
fn basis_sets(directory: &Path) {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qc_basis/test_data");
    fs::copy(source.join("cc-pvdz_h_o.json"), directory.join("larger.json")).unwrap();
}

#[test]
fn test_extrapolate_outputs() {
    let directory = directory("extrapolate_outputs", "sto-3g_h_o.json");
    basis_sets(&directory);
    let in_larger = H2.replace("basis.json", "larger.json");
    for (name, text) in [
        ("smaller", H2.to_owned()),
        ("larger", in_larger.clone()),
        ("uhf", in_larger.replace("rhf", "uhf")),
        ("limited", format!("{in_larger}\n[scf.convergence]\nmax_iterations = 1\n")),
    ] {
        fs::write(directory.join(format!("{name}.toml")), text).unwrap();
        qc_cli(&directory, &["run", &format!("{name}.toml")]);
    }
    let extrapolate = |files: [&str; 2], numbers: [&str; 2], extra: &[&str]| {
        let [smaller, larger] = files;
        let arguments = ["extrapolate", smaller, larger, "-o", "limit.json", "--cardinal-numbers"];
        qc_cli(&directory, &[&arguments, &numbers[..], extra].concat())
    };
    let pair = ["smaller.out.json", "larger.out.json"];

    let process = extrapolate(pair, ["2", "3"], &[]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));
    let limit: Value = serde_json::from_str(&fs::read_to_string(directory.join("limit.json")).unwrap()).unwrap();
    let [smaller, larger] = pair.map(|name| read_output(&directory.join(name)).energy.unwrap());
    let energy = limit["energy"]["total"].as_f64().unwrap();
    assert_approx_eq!(abs => energy, hartree_fock_limit(smaller.total, larger.total), 1e-14);
    // The nuclei repel each other with 1 / 1.4.
    assert_approx_eq!(abs => energy - limit["energy"]["electronic"].as_f64().unwrap(), 1.0 / 1.4, 1e-14);
    assert_eq!(limit["extrapolated_from"][1]["cardinal_number"], 3);
    assert_eq!(limit["extrapolated_from"][1]["basis"]["file"], "larger.json");

    assert_eq!(qc_cli(&directory, &["schema", "--out", "schemas"]).status.code(), Some(0));
    let schema = fs::read_to_string(directory.join("schemas/extrapolation.schema.json")).unwrap();
    let validator = jsonschema::validator_for(&serde_json::from_str(&schema).unwrap()).unwrap();
    let errors: Vec<String> = validator.iter_errors(&limit).map(|error| error.to_string()).collect();
    assert!(errors.is_empty(), "{errors:#?}");

    for (files, numbers, extra, message) in [
        (pair, ["2", "3"], &[][..], "--force"),
        (pair, ["3", "2"], &["--force"], "ascending"),
        (pair, ["2", "3"], &["--force", "--flat"], "two scans"),
        ([pair[0], pair[0]], ["2", "3"], &["--force"], "same basis set"),
        ([pair[0], "uhf.out.json"], ["2", "3"], &["--force"], "`method` is different"),
        (
            [pair[0], "limited.out.json"],
            ["2", "3"],
            &["--force"],
            "no energy: not_converged",
        ),
        ([pair[0], "."], ["2", "3"], &["--force"], "not one of each"),
        ([pair[0], "basis.json"], ["2", "3"], &["--force"], "not an output file"),
    ] {
        let process = extrapolate(files, numbers, extra);
        assert_eq!(process.status.code(), Some(1), "{message}");
        assert!(stderr(&process).contains(message), "{message}: {}", stderr(&process));
    }
    // A calculation is never replaced.
    let before = fs::read(directory.join(pair[1])).unwrap();
    let arguments = ["extrapolate", pair[0], pair[1], "-c", "2", "3", "--force", "-o", pair[1]];
    assert_eq!(qc_cli(&directory, &arguments).status.code(), Some(1));
    assert_eq!(fs::read(directory.join(pair[1])).unwrap(), before);
}

#[test]
fn test_extrapolate_scans() {
    let directory = directory("extrapolate_scans", "sto-3g_h_o.json");
    basis_sets(&directory);
    fs::write(directory.join("smaller.json5"), H2_SCAN).unwrap();
    fs::write(directory.join("larger.json5"), H2_SCAN.replace("basis.json", "larger.json")).unwrap();
    let run = |arguments: &[&str], code: i32| {
        let process = qc_cli(&directory, arguments);
        assert_eq!(process.status.code(), Some(code), "{arguments:?}: {}", stderr(&process));
        stderr(&process)
    };
    run(&["run", "smaller.json5"], 0);
    run(&["run", "larger.json5", "-i", "1,2,4"], 0);

    let arguments = ["extrapolate", "smaller.scan", "larger.scan", "-c", "2", "3", "-o"];
    let messages = run(&[&arguments[..], &["limit"]].concat(), 0);
    assert!(messages.contains("point 3 has no energy: missing"), "{messages}");
    let text = fs::read_to_string(directory.join("limit/surface.json")).unwrap();
    let surface: Value = serde_json::from_str(&text).unwrap();
    let [smaller, larger] = ["smaller.scan", "larger.scan"].map(|scan| energies(&read_points(&directory.join(scan))));
    for (point, in_larger) in [(0, 0), (1, 1), (3, 2)] {
        let energy = surface["energy"][point].as_f64().unwrap();
        assert_approx_eq!(abs => energy, hartree_fock_limit(smaller[point], larger[in_larger]), 1e-14);
    }
    assert_eq!(surface["energy"][2], Value::Null);
    assert_eq!(surface["missing"][0]["status"], "missing");
    assert_eq!(surface["extrapolated_from"][0]["cardinal_number"], 2);
    assert!(directory.join("limit/points.csv").exists());

    run(&["schema", "--out", "schemas"], 0);
    let schema = fs::read_to_string(directory.join("schemas/surface.schema.json")).unwrap();
    let validator = jsonschema::validator_for(&serde_json::from_str(&schema).unwrap()).unwrap();
    let errors: Vec<String> = validator.iter_errors(&surface).map(|error| error.to_string()).collect();
    assert!(errors.is_empty(), "{errors:#?}");

    // The tables of `collect` in the directories of the scans are not replaced.
    assert!(run(&[&arguments[..], &["larger.scan"]].concat(), 1).contains("choose another"));
}

#[test]
fn test_schemas_match_files() {
    let directory = directory("schemas", "sto-3g_h_o.json");
    fs::write(directory.join("h2.toml"), H2).unwrap();
    assert_eq!(qc_cli(&directory, &["run", "h2.toml"]).status.code(), Some(0));
    let process = qc_cli(&directory, &["schema", "--out", "new/schemas"]);
    assert_eq!(process.status.code(), Some(0), "{}", stderr(&process));

    let read = |path: &str| -> Value { serde_json::from_str(&fs::read_to_string(directory.join(path)).unwrap()).unwrap() };
    let mut output = read("h2.out.json");
    let validate = |schema: &str, value: &Value| {
        let validator = jsonschema::validator_for(&read(schema)).unwrap();
        let errors: Vec<String> = validator.iter_errors(value).map(|error| error.to_string()).collect();
        assert!(errors.is_empty(), "{schema}: {errors:#?}");
    };
    validate("new/schemas/output.schema.json", &output);
    // Editors check the reference to the schema as well.
    let input = &mut output["input"];
    input["$schema"] = "new/schemas/input.schema.json".into();
    validate("new/schemas/input.schema.json", input);
}
