use std::array;

use qc_integral::{
    GaussianCharge,
    PointCharge,
    gaussian_charge_attraction,
    nuclear_attraction,
    overlap,
};
use qc_molecule::{
    Atom,
    Element,
    Molecule,
};
use qc_shell::{
    PairSymmetry,
    Shell,
    ShellKind,
};
use qc_utils::assert_approx_eq;

use super::reference_values::{
    GRADIENT,
    POSITION,
    ROTATION,
    SECOND_MOMENTS,
    SHELLS,
};
use super::*;

/// Absolute tolerance for matrices whose elements are of order 1 to 10, with cancellation in small
/// ones.
const TOLERANCE: f64 = 5e-14;

/// Returns the shells d, p, s, f of the reference script with kinds given by their index.
fn basis(kind: impl Fn(usize) -> ShellKind) -> AoBasis {
    let shells = SHELLS.iter().enumerate();
    shells
        .map(|(index, &(center, l, exponents, coefficients))| {
            Shell::new(center, l, kind(index), exponents.to_vec(), coefficients.to_vec()).unwrap()
        })
        .collect()
}

fn spherical() -> AoBasis {
    basis(|_| ShellKind::Spherical)
}

/// Spherical d and s, Cartesian p and f.
fn mixed() -> AoBasis {
    basis(|index| [ShellKind::Spherical, ShellKind::Cartesian][index % 2])
}

/// Returns `r × ∇`.
fn rotation() -> [DifferentialOperator; 3] {
    let (r, d) = (position(), gradient());
    array::from_fn(|k| {
        let (a, b) = ((k + 1) % 3, (k + 2) % 3);
        &r[a] * &d[b] - &r[b] * &d[a]
    })
}

#[test]
fn test_vs_pyscf() {
    let basis = spherical();
    let n = basis.n_functions();
    let check = |name: &str, operators: &[DifferentialOperator], references: &[&[f64]]| {
        assert_eq!(operators.len(), references.len());
        for (k, (operator, reference)) in operators.iter().zip(references).enumerate() {
            assert_eq!(reference.len(), n * n);
            let expected = Matrix::from_fn(n, n, |i, j| reference[i * n + j]);
            assert_approx_eq!(abs mat => basis.matrix(operator), expected, TOLERANCE, "{name}, component {k}");
        }
    };
    check("position", &position(), &POSITION);
    check("gradient", &gradient(), &GRADIENT);
    check("rotation", &rotation(), &ROTATION);
    let [x, y, z] = position();
    check("second moments", &[&x * &z, &y * &y], &SECOND_MOMENTS);
}

#[test]
fn test_identity_and_kinetic_vs_qc_integral() {
    // These are checked against PySCF in `qc_integral`, which uses other recurrences.
    for basis in [spherical(), mixed()] {
        assert_approx_eq!(abs mat => basis.matrix(&identity()), overlap(&basis), TOLERANCE, "overlap");
        assert_approx_eq!(
            abs mat => basis.matrix(&kinetic()), qc_integral::kinetic(&basis), TOLERANCE, "kinetic energy"
        );
    }
}

#[test]
fn test_rule_equals_formula() {
    // x ∂/∂x has no symmetry, ∂²/∂z² ∂/∂y is antisymmetric, the kinetic energy symmetric.
    let basis = mixed();
    let [x, ..] = position();
    let [dx, dy, dz] = gradient();
    let order = |position, derivative| Order { position, derivative };
    let check = |name: &str, rule: &dyn Fn() -> Matrix, formula: DifferentialOperator| {
        assert_approx_eq!(abs mat => rule(), basis.matrix(&formula), TOLERANCE, "{name}");
    };
    check(
        "x ∂/∂x",
        &|| {
            basis.matrix(&LocalRule::new(order(1, 1), PairSymmetry::General, |[x, y, z]| {
                x.element(1, 1) * y.overlap() * z.overlap()
            }))
        },
        &x * &dx,
    );
    check(
        "∂²/∂z² ∂/∂y",
        &|| {
            basis.matrix(&LocalRule::new(order(0, 2), PairSymmetry::Antisymmetric, |[x, y, z]| {
                x.overlap() * y.derivative() * z.element(0, 2)
            }))
        },
        &dy * &(&dz * &dz),
    );
    check(
        "kinetic energy",
        &|| {
            basis.matrix(&LocalRule::new(order(0, 2), PairSymmetry::Symmetric, |axes| {
                let [sx, sy, sz] = axes.map(Axis::overlap);
                let [tx, ty, tz] = axes.map(|axis| -0.5 * axis.element(0, 2));
                tx * sy * sz + sx * ty * sz + sx * sy * tz
            }))
        },
        kinetic(),
    );
}

#[test]
fn test_symmetry_shortcut_changes_nothing() {
    // The elements that follow from the symmetry equal those computed with bra and ket exchanged.
    let basis = mixed();
    for operator in [kinetic(), rotation()[0].clone()] {
        assert_ne!(operator.symmetry(), PairSymmetry::General);
        let rule = LocalRule::new(operator.order(), PairSymmetry::General, |axes| operator.element(axes));
        assert_approx_eq!(abs mat => basis.matrix(&operator), basis.matrix(&rule), TOLERANCE, "{operator:?}");
    }
}

#[test]
fn test_operator_products() {
    let [x, y, _] = position();
    let [dx, dy, dz] = gradient();
    // [∂/∂x, x] = 1, [∂/∂x, y] = 0 and ∂² x² = x² ∂² + 4 x ∂ + 2.
    assert_eq!(&dx * &x - &x * &dx, identity());
    assert_eq!(&dx * &y, &y * &dx);
    let expanded = &(&x * &x) * &(&dx * &dx) + 4.0 * (&x * &dx) + 2.0 * identity();
    assert_eq!(&(&dx * &dx) * &(&x * &x), expanded);

    // The rotations satisfy [R_x, R_y] = −R_z for R = r × ∇.
    let [rx, ry, rz] = rotation();
    assert_eq!(&rx * &ry - &ry * &rx, -rz);

    // Associative, and cancelling terms disappear.
    let [a, b, c] = [x.clone() + dy.clone(), &dx * &dz - identity(), &x * &dx + y];
    assert_eq!(&(&a * &b) * &c, &a * &(&b * &c));
    let zero = a.clone() - a;
    assert_eq!((zero.order(), zero.clone()), (Order::default(), 0.0 * identity()));
    assert_eq!(spherical().matrix(&zero).max_abs(), 0.0);
}

#[test]
fn test_order_and_symmetry() {
    let [x, y, _] = position();
    let [dx, dy, _] = gradient();
    let order = |position, derivative| Order { position, derivative };
    for (operator, expected_order, symmetry) in [
        (identity(), order(0, 0), PairSymmetry::Symmetric),
        (&x * &(&x * &y), order(2, 0), PairSymmetry::Symmetric),
        (dx.clone(), order(0, 1), PairSymmetry::Antisymmetric),
        (kinetic(), order(0, 2), PairSymmetry::Symmetric),
        (&x * &dy - &y * &dx, order(1, 1), PairSymmetry::Antisymmetric),
        (&x * &dx, order(1, 1), PairSymmetry::General),
        // x ∂/∂x + ½ is antisymmetric.
        (&x * &dx + 0.5 * identity(), order(1, 1), PairSymmetry::Antisymmetric),
    ] {
        assert_eq!(
            (operator.order(), operator.symmetry()),
            (expected_order, symmetry),
            "{operator:?}"
        );
    }
    let product = &(&x * &dx) * &dy;
    assert_eq!(product.adjoint(), &dy * &(&dx * &x));
}

#[test]
#[should_panic(expected = "exceeds the declared Order { position: 0, derivative: 1 }")]
fn test_rule_beyond_its_order_panics() {
    let order = Order {
        position: 0,
        derivative: 1,
    };
    spherical().matrix(&LocalRule::new(order, PairSymmetry::General, |[x, ..]| x.element(0, 2)));
}

#[test]
fn test_attraction() {
    let basis = spherical();
    let atom = |symbol, position| Atom::new(Element::from_symbol(symbol).unwrap(), position);
    let ghost = Atom::ghost(Element::from_symbol("Ne").unwrap(), [0.0, 0.0, 5.0]);
    let positions = [[0.1, -0.2, 0.3], [1.1, 0.7, -0.9]];
    let molecule = Molecule::new(vec![atom("O", positions[0]), ghost, atom("C", positions[1])], 0, 1).unwrap();
    let charges = [(8.0, positions[0]), (6.0, positions[1])].map(|(charge, position)| PointCharge { charge, position });
    assert_eq!(
        basis.matrix(&Attraction::nuclei(&molecule)),
        nuclear_attraction(&basis, &charges)
    );

    let smeared = vec![GaussianCharge {
        charge: 2.0,
        exponent: 0.9,
        position: [0.3, 0.1, -0.4],
    }];
    let expected = gaussian_charge_attraction(&basis, &smeared);
    assert_eq!(basis.matrix(&Attraction::Gaussians(smeared)), expected);
}
