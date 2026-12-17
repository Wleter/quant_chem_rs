//! Matrices of operators against the dedicated functions of `qc_integral`.
//!
//! Run with `cargo bench -p qc_operator --bench one_electron`. The attraction to the
//! nuclei, which uses the function of `qc_integral`, is included for scale.

use std::hint::black_box;
use std::path::Path;

use criterion::{
    BenchmarkId,
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_basis::BasisSet;
use qc_molecule::{
    Atom,
    Element,
    Molecule,
};
use qc_operator::{
    OperatorMatrix,
    Potential,
    kinetic,
    overlap,
};
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};

/// Returns six contracted spherical shells of angular momentum `l` on different centres.
fn class_basis(l: usize) -> AoBasis {
    (0..6)
        .map(|i| {
            let center = [0.9, 2.1, 3.3].map(|phase| 1.5 * (phase * (i + 1) as f64).sin());
            Shell::new(center, l, ShellKind::Spherical, vec![2.5, 0.9, 0.35], vec![0.2, 0.5, 0.4]).unwrap()
        })
        .collect()
}

/// Returns `n` water molecules, 5.5 bohr apart along x.
fn water(n: usize) -> Molecule {
    let [oxygen, hydrogen] = ["O", "H"].map(|symbol| Element::from_symbol(symbol).unwrap());
    let atoms = (0..n).flat_map(|i| {
        let x = 5.5 * i as f64;
        [
            Atom::new(oxygen, [x, 0.0, 0.2217]),
            Atom::new(hydrogen, [x, 1.4309, -0.8867]),
            Atom::new(hydrogen, [x, -1.4309, -0.8867]),
        ]
    });
    Molecule::new(atoms.collect(), 0, 1).unwrap()
}

/// Adds the overlap and kinetic-energy benchmarks for `basis` to the group `name`.
fn bench_basis(c: &mut Criterion, name: &str, parameter: &str, basis: &AoBasis) {
    let mut group = c.benchmark_group(name);
    let mut bench = |label: &str, compute: &dyn Fn(&AoBasis) -> qc_matrix::Matrix| {
        group.bench_function(BenchmarkId::new(label, parameter), |b| b.iter(|| compute(black_box(basis))));
    };
    bench("overlap/function", &qc_integral::overlap);
    bench("overlap/rule", &|basis| basis.matrix(&overlap()));
    bench("kinetic/function", &qc_integral::kinetic);
    bench("kinetic/rule", &|basis| basis.matrix(&kinetic()));
    group.finish();
}

fn bench_classes(c: &mut Criterion) {
    for (l, name) in ["ss", "pp", "dd", "ff"].into_iter().enumerate() {
        bench_basis(c, "one_electron_class", name, &class_basis(l));
    }
}

fn bench_water(c: &mut Criterion) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qc_basis/test_data/cc-pvdz_h_o.json");
    let basis_set = BasisSet::read_bse_json(&path).unwrap();
    for n in [1, 3, 10] {
        let molecule = water(n);
        let basis = basis_set.ao_basis(&molecule).unwrap();
        bench_basis(c, "one_electron_water_cc-pvdz", &n.to_string(), &basis);
        let nuclei = Potential::nuclei(&molecule);
        c.bench_function(&format!("one_electron_water_cc-pvdz/attraction/{n}"), |b| {
            b.iter(|| black_box(&basis).matrix(&nuclei))
        });
    }
}

criterion_group!(benches, bench_classes, bench_water);
criterion_main!(benches);
