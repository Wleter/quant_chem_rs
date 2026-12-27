//! Matrices of the local and semi-local parts of effective core potentials.
//!
//! Run with `cargo bench -p qc_core_potential --bench matrices`.

use std::hint::black_box;
use std::path::Path;

use criterion::{
    Criterion,
    criterion_group,
    criterion_main,
};
use qc_basis::BasisSet;
use qc_core_potential::CorePotential;
use qc_matrix::Matrix;
use qc_molecule::{
    Atom,
    Element,
    Molecule,
};
use qc_shell::AoBasis;

type MatrixOfPart = fn(&CorePotential, [f64; 3], &AoBasis) -> Matrix;

/// Benchmarks the sum of each part over the potentials of a diatomic molecule along z, with the
/// distance in bohr.
fn bench_diatomic(c: &mut Criterion, basis_name: &str, file: &str, symbols: [&str; 2], distance: f64) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qc_basis/test_data").join(file);
    let basis_set = BasisSet::read_bse_json(&path).unwrap();
    let [first, second] = symbols.map(|symbol| Element::from_symbol(symbol).unwrap());
    let atoms = vec![Atom::new(first, [0.0; 3]), Atom::new(second, [0.0, 0.0, distance])];
    let molecule = Molecule::new(atoms, 0, 1)
        .unwrap()
        .with_core_electrons(|element| basis_set.core_electrons(element))
        .unwrap();
    let basis = basis_set.ao_basis(&molecule).unwrap();
    let parts: [(&str, MatrixOfPart); 2] = [
        ("local", |potential, center, basis| {
            potential.local_matrix(center, basis).unwrap()
        }),
        ("semilocal", CorePotential::semilocal_matrix),
    ];
    for (name, matrix_of_part) in parts {
        c.bench_function(&format!("{name}_{basis_name}/{}{}", symbols[0], symbols[1]), |b| {
            b.iter(|| {
                let mut matrix = Matrix::zeros(basis.n_functions(), basis.n_functions());
                for atom in molecule.atoms() {
                    if let Some(potential) = basis_set.core_potential(atom.element) {
                        matrix.add_scaled(1.0, &matrix_of_part(potential, atom.position, black_box(&basis)));
                    }
                }
                matrix
            })
        });
    }
}

fn bench(c: &mut Criterion) {
    bench_diatomic(c, "def2-svp", "def2-svp_h_i.json", ["H", "I"], 3.04);
    bench_diatomic(c, "def2-svp", "def2-svp_he_rb.json", ["Rb", "Rb"], 8.0);
    // Its local part contains 1/r and 1/r².
    bench_diatomic(c, "lanl2dz", "lanl2dz_h_rb.json", ["Rb", "Rb"], 8.0);
}

criterion_group!(benches, bench);
criterion_main!(benches);
