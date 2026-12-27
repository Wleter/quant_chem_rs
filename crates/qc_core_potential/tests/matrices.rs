//! Matrices of the local and semi-local parts of potentials against reference values and closed
//! forms.

use std::path::Path;

use qc_basis::BasisSet;
use qc_core_potential::{
    CorePotential,
    RadialTerm,
    UnsupportedLocalPower,
};
use qc_matrix::Matrix;
use qc_molecule::{
    Atom,
    Element,
    Molecule,
};
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};
use qc_utils::assert_approx_eq;

#[path = "matrices/reference_values.rs"]
#[rustfmt::skip]
mod reference_values;

use reference_values::{
    CARTESIAN,
    HYDROGEN_IODIDE,
    LOCAL_CARTESIAN,
    LOCAL_HYDROGEN_IODIDE,
    LOCAL_POTENTIAL,
    LOCAL_SPHERICAL,
    POTENTIAL,
    SHELLS,
    SINGULAR_CARTESIAN,
    SINGULAR_POTENTIAL,
    SINGULAR_SPHERICAL,
    SPHERICAL,
    TIGHT,
    TIGHT_FUNCTIONS,
    TIGHT_POTENTIAL,
    TermData,
};

/// Absolute error allowed in the analytical integrals of the local part, whose elements reach 6.1.
const LOCAL_TOLERANCE: f64 = 2e-14;

/// Returns a potential with the semi-local `terms`.
fn potential(terms: &[TermData]) -> CorePotential {
    let n_l = terms.iter().map(|term| term.0 + 1).max().unwrap();
    let mut parts = vec![Vec::new(); n_l];
    for &(l, power, exponent, coefficient) in terms {
        parts[l].push(RadialTerm {
            coefficient,
            power,
            exponent,
        });
    }
    CorePotential::new(2, Vec::new(), parts)
}

/// Returns a potential with the local terms `c r^power exp(−ζ r²)` given as `(power, ζ, c)`.
fn local_potential(terms: &[(i32, f64, f64)]) -> CorePotential {
    let term = |&(power, exponent, coefficient)| RadialTerm {
        coefficient,
        power,
        exponent,
    };
    CorePotential::new(2, terms.iter().map(term).collect(), Vec::new())
}

/// Returns the shells of the reference script with their centres changed by `transform`.
fn basis(kind: ShellKind, transform: impl Fn([f64; 3]) -> [f64; 3]) -> AoBasis {
    SHELLS
        .iter()
        .map(|&(center, l, exponents, coefficients)| {
            Shell::new(transform(center), l, kind, exponents.to_vec(), coefficients.to_vec()).unwrap()
        })
        .collect()
}

fn from_row_major(reference: &[f64], n: usize) -> Matrix {
    assert_eq!(reference.len(), n * n);
    Matrix::from_fn(n, n, |i, j| reference[i * n + j])
}

#[test]
fn test_vs_integration_over_spheres() {
    // Elements up to 40.
    for (kind, reference) in [(ShellKind::Spherical, SPHERICAL), (ShellKind::Cartesian, CARTESIAN)] {
        let basis = basis(kind, |center| center);
        let matrix = potential(POTENTIAL).semilocal_matrix(SHELLS[0].0, &basis);
        assert_approx_eq!(abs mat => matrix, from_row_major(reference, basis.n_functions()), 1e-13, "{kind:?}");
    }
}

#[test]
fn test_hydrogen_iodide() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qc_basis/test_data/def2-svp_h_i.json");
    let basis_set = BasisSet::read_bse_json(&path).unwrap();
    let [h, i] = ["H", "I"].map(|symbol| Element::from_symbol(symbol).unwrap());
    let position = [0.0, 0.0, 3.04];
    let molecule = Molecule::new(vec![Atom::new(h, [0.0; 3]), Atom::new(i, position)], 0, 1).unwrap();
    let molecule = molecule
        .with_core_electrons(|element| basis_set.core_electrons(element))
        .unwrap();
    let basis = basis_set.ao_basis(&molecule).unwrap();
    let potential = basis_set.core_potential(i).unwrap();
    // Elements up to 30.
    let semilocal = potential.semilocal_matrix(position, &basis);
    assert_approx_eq!(abs mat => semilocal, from_row_major(HYDROGEN_IODIDE, 31), 1e-13, "semi-local");
    let local = potential.local_matrix(position, &basis).unwrap();
    assert_approx_eq!(abs mat => local, from_row_major(LOCAL_HYDROGEN_IODIDE, 31), LOCAL_TOLERANCE, "local");
}

#[test]
fn test_local_part_vs_mpmath() {
    for (name, kind, terms, reference) in [
        ("spherical", ShellKind::Spherical, LOCAL_POTENTIAL, LOCAL_SPHERICAL),
        ("Cartesian", ShellKind::Cartesian, LOCAL_POTENTIAL, LOCAL_CARTESIAN),
        (
            "singular, spherical",
            ShellKind::Spherical,
            SINGULAR_POTENTIAL,
            SINGULAR_SPHERICAL,
        ),
        (
            "singular, Cartesian",
            ShellKind::Cartesian,
            SINGULAR_POTENTIAL,
            SINGULAR_CARTESIAN,
        ),
    ] {
        let basis = basis(kind, |center| center);
        let matrix = local_potential(terms).local_matrix(SHELLS[0].0, &basis).unwrap();
        let reference = from_row_major(reference, basis.n_functions());
        assert_approx_eq!(abs mat => matrix, reference, LOCAL_TOLERANCE, "{name}");
    }
}

#[test]
fn test_local_part_is_the_sum_of_projections() {
    // Σ_{lm} |lm⟩⟨lm| = 1, so a potential that acts on every l equally is a local one. Functions
    // around the potential have only their own l; those of Cartesian shells have lower ones, too.
    let center = SHELLS[0].0;
    for (kind, terms) in [
        (ShellKind::Spherical, LOCAL_POTENTIAL),
        (ShellKind::Cartesian, LOCAL_POTENTIAL),
        (ShellKind::Spherical, SINGULAR_POTENTIAL),
        (ShellKind::Cartesian, SINGULAR_POTENTIAL),
    ] {
        let basis = basis(kind, |_| center);
        let everywhere: Vec<TermData> = (0..=4)
            .flat_map(|l| terms.iter().map(move |&(power, exponent, c)| (l, power, exponent, c)))
            .collect();
        let semilocal = potential(&everywhere).semilocal_matrix(center, &basis);
        let local = local_potential(terms).local_matrix(center, &basis).unwrap();
        assert_approx_eq!(abs mat => local, semilocal, 1e-13, "{kind:?}");
    }
}

#[test]
fn test_local_part_without_terms_and_with_positive_powers() {
    let basis = basis(ShellKind::Spherical, |center| center);
    let zero = local_potential(&[]).local_matrix([0.0; 3], &basis).unwrap();
    assert_eq!((zero.nrows(), zero.max_abs()), (basis.n_functions(), 0.0));

    for power in [1, 2] {
        let result = local_potential(&[(0, 1.0, 2.0), (power, 1.0, 2.0)]).local_matrix([0.0; 3], &basis);
        assert_eq!(result.unwrap_err(), UnsupportedLocalPower { power });
    }
}

#[test]
fn test_tight_functions() {
    // The tightest functions are 1e-3 bohr wide, at a distance of 2 bohr from the potential.
    let basis: AoBasis = TIGHT_FUNCTIONS
        .iter()
        .map(|&(exponent, center)| Shell::new(center, 0, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap())
        .collect();
    let matrix = potential(TIGHT_POTENTIAL).semilocal_matrix([0.0; 3], &basis);
    for (i, j, expected) in TIGHT {
        assert_approx_eq!(abs => matrix[(i, j)], expected, 1e-13, "functions {i} and {j}");
        assert_eq!(matrix[(i, j)], matrix[(j, i)]);
    }
}

#[test]
fn test_one_centre_closed_form() {
    // ⟨l|c r^n exp(−ζ r²)|l⟩ = c (2α)^{l+3/2} / (2α+ζ)^{l+(n+3)/2} · Γ(l+(n+3)/2) / Γ(l+3/2)
    let (alpha, zeta, c) = (0.8, 1.3, 2.5);
    let center = [0.3, -0.7, 1.1];
    for l in 0..=5_usize {
        let shell = Shell::new(center, l, ShellKind::Spherical, vec![alpha], vec![1.0]).unwrap();
        let basis = AoBasis::new(vec![shell]);
        let half = l as f64 + 0.5;
        for (power, gamma_ratio) in [(-2, 1.0 / half), (0, 1.0), (2, half + 1.0)] {
            let exact = c * (2.0 * alpha).powf(half + 1.0) / (2.0 * alpha + zeta).powf(half + 1.0 + 0.5 * f64::from(power))
                * gamma_ratio;
            for l_potential in 0..=5 {
                let matrix = potential(&[(l_potential, power, zeta, c)]).semilocal_matrix(center, &basis);
                let value = if l == l_potential { exact } else { 0.0 };
                let expected = Matrix::from_fn(2 * l + 1, 2 * l + 1, |i, j| if i == j { value } else { 0.0 });
                assert_approx_eq!(abs mat => matrix, expected, 1e-13, "l = {l}, potential {l_potential}, r^{power}");
            }
        }
    }
}

/// Returns the Frobenius norm of the block of each pair of shells.
fn block_norms(matrix: &Matrix, basis: &AoBasis) -> Vec<f64> {
    let n = basis.shells().len();
    let norm = |a: usize, b: usize| {
        let elements = basis
            .functions(a)
            .flat_map(|i| basis.functions(b).map(move |j| matrix[(i, j)]));
        elements.map(|x| x * x).sum::<f64>().sqrt()
    };
    (0..n * n).map(|k| norm(k / n, k % n)).collect()
}

#[test]
fn test_translation_and_rotation() {
    let potential = potential(POTENTIAL);
    let center = SHELLS[0].0;
    let matrix = |transform: &dyn Fn([f64; 3]) -> [f64; 3]| {
        let basis = basis(ShellKind::Spherical, transform);
        (potential.semilocal_matrix(transform(center), &basis), basis)
    };
    let (original, original_basis) = matrix(&|r| r);
    let (translated, _) = matrix(&|[x, y, z]| [x + 2.0, y - 1.5, z + 0.25]);
    assert_approx_eq!(abs mat => translated, original, 1e-13);

    // A rotation mixes the functions of a spherical shell orthogonally.
    let (sin, cos) = 0.7_f64.sin_cos();
    let (rotated, rotated_basis) = matrix(&|[x, y, z]| {
        let [x, y] = [cos * x - sin * y, sin * x + cos * y];
        [x, cos * y - sin * z, sin * y + cos * z]
    });
    assert_approx_eq!(
        abs iter => block_norms(&rotated, &rotated_basis), block_norms(&original, &original_basis), 1e-13
    );
}

#[test]
fn test_distant_functions_and_empty_parts() {
    let term = |l| (l, 0, 1.0, 10.0);
    let shell = |x: f64, l| Shell::new([x, 0.0, 0.0], l, ShellKind::Spherical, vec![0.5], vec![1.0]).unwrap();
    // Close enough for an integral, too far for one above the threshold, and out of all ranges.
    let basis = AoBasis::new(vec![shell(0.0, 0), shell(6.0, 1), shell(14.0, 0), shell(40.0, 2)]);
    let matrix = potential(&[term(0)]).semilocal_matrix([0.0; 3], &basis);
    assert!(matrix[(0, 1)].abs() > 1e-6);
    for j in 4..basis.n_functions() {
        for i in 0..basis.n_functions() {
            assert!(matrix[(i, j)].abs() < 1e-15, "element {i}, {j}: {}", matrix[(i, j)]);
        }
    }

    let empty = CorePotential::new(2, Vec::new(), vec![Vec::new(), Vec::new()]);
    assert_eq!(empty.semilocal_matrix([0.0; 3], &basis).max_abs(), 0.0);
}
