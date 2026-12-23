use std::array;

use qc_integral::{
    GaussianCharge,
    PointCharge,
    gaussian_charge_attraction,
    nuclear_attraction,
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
    cartesian_components,
};
use qc_utils::assert_approx_eq;

use super::differential::{
    self,
    DifferentialOperator,
    gradient,
    identity,
    position,
};
use super::reference_values::{
    GRADIENT,
    OVERLAP_KINETIC,
    OVERLAP_KINETIC_CARTESIAN,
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

/// Checks the matrix of `operator` over `basis` against a row-major reference.
fn check_reference(name: &str, basis: &AoBasis, operator: &impl Operator, reference: &[f64]) {
    let n = basis.n_functions();
    assert_eq!(reference.len(), n * n);
    let expected = Matrix::from_fn(n, n, |i, j| reference[i * n + j]);
    assert_approx_eq!(abs mat => basis.matrix(operator), expected, TOLERANCE, "{name}");
}

#[test]
fn test_overlap_and_kinetic_vs_pyscf() {
    let cartesian = basis(|_| ShellKind::Cartesian);
    for (kind, basis, [s, t]) in [
        ("spherical", spherical(), OVERLAP_KINETIC),
        ("Cartesian", cartesian, OVERLAP_KINETIC_CARTESIAN),
    ] {
        check_reference(&format!("{kind} overlap"), &basis, &overlap(), s);
        check_reference(&format!("{kind} kinetic energy"), &basis, &kinetic(), t);
    }
}

#[test]
fn test_formulas_vs_pyscf() {
    let basis = spherical();
    let check = |name: &str, operators: &[DifferentialOperator], references: &[&[f64]]| {
        assert_eq!(operators.len(), references.len());
        for (k, (operator, reference)) in operators.iter().zip(references).enumerate() {
            check_reference(&format!("{name}, component {k}"), &basis, &operator.rule(), reference);
        }
    };
    check("position", &position(), &POSITION);
    check("gradient", &gradient(), &GRADIENT);
    check("rotation", &rotation(), &ROTATION);
    let [x, y, z] = position();
    check("second moments", &[&x * &z, &y * &y], &SECOND_MOMENTS);
}

/// Returns the overlap matrix of one contracted shell.
fn shell_overlap(l: usize, kind: ShellKind) -> Matrix {
    let (exponents, coefficients) = (vec![3.1, 0.9, 0.25], vec![0.2, 0.5, 0.4]);
    let shell = Shell::new([0.2, -0.1, 0.4], l, kind, exponents, coefficients).unwrap();
    AoBasis::new(vec![shell]).matrix(&overlap())
}

#[test]
fn test_normalisation() {
    // The functions of a spherical shell are orthonormal. For Cartesian ones,
    // ⟨x^i y^j z^k|x^i y^j z^k⟩ = (2i − 1)!! (2j − 1)!! (2k − 1)!! / (2l − 1)!!.
    let odd_factorial = |n: usize| (1..2 * n).step_by(2).product::<usize>() as f64;
    for l in 0..=6 {
        let s = shell_overlap(l, ShellKind::Spherical);
        assert_approx_eq!(abs mat => s, Matrix::identity(2 * l + 1), 1e-13, "l = {l}");

        let s = shell_overlap(l, ShellKind::Cartesian);
        for (n, powers) in cartesian_components(l).enumerate() {
            let expected = powers.map(odd_factorial).iter().product::<f64>() / odd_factorial(l);
            assert_approx_eq!(s[(n, n)], expected, 1e-12, "l = {l}, component {n}");
        }
    }
}

#[test]
fn test_empty_basis() {
    let matrix = AoBasis::new(Vec::new()).matrix(&(kinetic() + Potential::default()));
    assert_eq!((matrix.nrows(), matrix.ncols()), (0, 0));
}

/// Checks that `rule` has the matrix of `formula`, computed without using its symmetry.
fn check_rule(name: &str, rule: &impl Operator, formula: &DifferentialOperator) {
    let basis = mixed();
    let expected = basis.matrix(&formula.rule_with_symmetry(PairSymmetry::General));
    assert_approx_eq!(abs mat => basis.matrix(rule), expected, TOLERANCE, "{name}");
}

#[test]
fn test_rules_equal_formulas() {
    let [x, y, _] = position();
    let [dx, dy, dz] = gradient();
    let order = |position, derivative| Order { position, derivative };
    check_rule("overlap", &overlap(), &identity());
    check_rule("kinetic energy", &kinetic(), &differential::kinetic());
    for (k, formula) in position().iter().enumerate() {
        check_rule(&format!("position, component {k}"), &crate::position(k), formula);
    }
    let rule = LocalRule::new(order(1, 1), PairSymmetry::General, |[x, y, z]| {
        x.element(1, 1) * y.overlap() * z.overlap()
    });
    check_rule("x ∂/∂x", &rule, &(&x * &dx));
    let rule = LocalRule::new(order(0, 2), PairSymmetry::Antisymmetric, |[x, y, z]| {
        x.overlap() * y.derivative() * z.element(0, 2)
    });
    check_rule("∂²/∂z² ∂/∂y", &rule, &(&dy * &(&dz * &dz)));
    let rule = LocalRule::new(order(1, 1), PairSymmetry::Antisymmetric, |[x, y, z]| {
        (x.position() * y.derivative() - x.derivative() * y.position()) * z.overlap()
    });
    check_rule("(r × ∇)_z", &rule, &(&x * &dy - &y * &dx));
}

#[test]
fn test_symmetry_shortcut_changes_nothing() {
    // The elements that follow from the symmetry equal those computed with bra and ket exchanged.
    for operator in [differential::kinetic(), rotation()[0].clone()] {
        assert_ne!(operator.symmetry(), PairSymmetry::General);
        check_rule("symmetry", &operator.rule(), &operator);
    }
}

#[test]
fn test_sums_and_multiples() {
    // Terms with different orders and symmetries: the kinetic energy is symmetric, ∂/∂x is
    // antisymmetric and x ∂/∂x neither.
    let [x, ..] = position();
    let [dx, ..] = gradient();
    let x_dx = &x * &dx;
    let sum = kinetic() + 0.7 * (dx.rule() + -2.0 * (0.5 * x_dx.rule())) + overlap();
    let formula = differential::kinetic() + 0.7 * (dx.clone() - x_dx.clone()) + identity();
    assert_eq!(formula.symmetry(), PairSymmetry::General);
    check_rule("sum", &sum, &formula);

    // A potential on either side.
    let basis = mixed();
    let potential = || -3.0 * inverse_distance([0.3, 0.1, -0.4]);
    let expected = basis.matrix(&potential()) + basis.matrix(&kinetic());
    assert_eq!(basis.matrix(&(potential() + kinetic())), expected);
    assert_eq!(basis.matrix(&(kinetic() + potential())), expected);
}

#[test]
fn test_formula_products() {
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
    assert_eq!((zero.order(), zero), (Order::default(), 0.0 * identity()));
}

#[test]
fn test_formula_order_and_symmetry() {
    let [x, y, _] = position();
    let [dx, dy, _] = gradient();
    let order = |position, derivative| Order { position, derivative };
    for (operator, expected_order, symmetry) in [
        (identity(), order(0, 0), PairSymmetry::Symmetric),
        (&x * &(&x * &y), order(2, 0), PairSymmetry::Symmetric),
        (dx.clone(), order(0, 1), PairSymmetry::Antisymmetric),
        (differential::kinetic(), order(0, 2), PairSymmetry::Symmetric),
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
#[should_panic(expected = "a position has the components 0, 1 and 2, got 3")]
fn test_position_component_panics() {
    let _ = crate::position(3);
}

#[test]
fn test_potential() {
    // The functions of `qc_integral` have the sign of the attraction of an electron to a charge.
    let basis = spherical();
    let atom = |symbol, position| Atom::new(Element::from_symbol(symbol).unwrap(), position);
    let ghost = Atom::ghost(Element::from_symbol("Ne").unwrap(), [0.0, 0.0, 5.0]);
    let positions = [[0.1, -0.2, 0.3], [1.1, 0.7, -0.9]];
    let molecule = Molecule::new(vec![atom("O", positions[0]), ghost, atom("C", positions[1])], 0, 1).unwrap();
    let charges = [(8.0, positions[0]), (6.0, positions[1])].map(|(charge, position)| PointCharge { charge, position });
    let points = nuclear_attraction(&basis, &charges);
    assert_eq!(basis.matrix(&Potential::nuclei(&molecule)), points);

    let smeared = GaussianCharge {
        charge: 2.0,
        exponent: 0.9,
        position: [0.3, 0.1, -0.4],
    };
    let gaussian = gaussian_charge_attraction(&basis, &[smeared]);
    let potential = || -2.0 * smeared_inverse_distance(smeared.position, smeared.exponent);
    assert_eq!(basis.matrix(&potential()), gaussian);

    // Both kinds in one potential, and none.
    let both: Potential = [Potential::nuclei(&molecule), potential()].into_iter().sum();
    assert_eq!(basis.matrix(&both), points + gaussian);
    assert_eq!(basis.matrix(&Potential::default()).max_abs(), 0.0);
}
