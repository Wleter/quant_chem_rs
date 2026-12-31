//! Bases, densities and calls for the tests of all builders.

use qc_integral::EriTensor;
use qc_matrix::{
    Matrix,
    MatrixRef,
};
use qc_shell::{
    AoBasis,
    Shell,
    ShellKind,
};
use qc_symmetry::{
    Irrep,
    SymmetryAdaptedBasis,
};
use qc_utils::assert_approx_eq;
use qc_utils::memory::MemoryBudget;

use crate::in_core_blocks::tests::{
    part_of_irrep,
    products,
};
use crate::{
    DensityForm,
    InCoreJk,
    JkBuilder,
    JkRequest,
};

/// Four s functions at positions without symmetry, so that all unique integrals differ.
pub(crate) fn four_s() -> AoBasis {
    [
        ([0.0, 0.0, 0.0], 1.1),
        ([0.9, 0.2, -0.3], 0.6),
        ([-0.4, 1.3, 0.5], 0.8),
        ([0.3, -0.7, 1.6], 0.4),
    ]
    .into_iter()
    .map(|(center, exponent)| Shell::new(center, 0, ShellKind::Spherical, vec![exponent], vec![1.0]).unwrap())
    .collect()
}

/// A symmetric matrix without structure, different for each `seed`.
pub(crate) fn symmetric_matrix(n: usize, seed: usize) -> Matrix {
    Matrix::from_fn(n, n, |i, j| {
        ((seed + 1) as f64 * 1.7 + (i * j) as f64 * 2.3 + (i + j) as f64).sin()
    })
}

/// An antisymmetric matrix without structure, different for each `seed`.
pub(crate) fn antisymmetric_matrix(n: usize, seed: usize) -> Matrix {
    antisymmetrised(&Matrix::from_fn(n, n, |i, j| {
        ((seed + 1) as f64 * 1.3 + (i * j) as f64 * 1.9 + (2 * i + j) as f64).sin()
    }))
}

fn antisymmetrised(matrix: &Matrix) -> Matrix {
    let n = matrix.nrows();
    Matrix::from_fn(n, n, |i, j| 0.5 * (matrix[(i, j)] - matrix[(j, i)]))
}

/// Compares the exchange matrices of antisymmetric matrices, all computed at once, with those of an
/// [`InCoreJk`]: one without symmetry, one for each product of two of the `irreps` over which the
/// integrals of `builder` with real functions are stored, one of low rank, and zeros.
pub(crate) fn check_antisymmetric_exchange(
    name: &str,
    builder: &mut dyn JkBuilder,
    adapted: &SymmetryAdaptedBasis<'_>,
    irreps: &[(Irrep, Vec<usize>)],
    tolerance: f64,
) {
    let u = adapted.transform();
    let n = u.nrows();
    let orbitals = Matrix::from_fn(n, 2, |i, a| ((i * (2 * a + 3) + a) as f64 + 0.5).sin());
    let product = &orbitals.columns(0..1).to_owned() * orbitals.columns(1..2).transpose();
    let mut densities = vec![antisymmetric_matrix(n, 0), antisymmetrised(&product), Matrix::zeros(n, n)];
    for (seed, irrep) in products(irreps).into_iter().enumerate() {
        let over_functions = part_of_irrep(&antisymmetric_matrix(n, seed + 1), irreps, irrep);
        densities.push(antisymmetrised(&(u * &over_functions * u.transpose())));
    }
    let views: Vec<MatrixRef<'_>> = densities.iter().map(Matrix::as_ref).collect();
    let tensor = EriTensor::compute(adapted.basis(), 0.0, &MemoryBudget::unlimited()).unwrap();
    let expected = InCoreJk::new(tensor).antisymmetric_exchange(&views);
    let exchange = builder.antisymmetric_exchange(&views);
    assert_eq!(exchange.len(), densities.len(), "{name}");
    for (index, (k, expected)) in exchange.iter().zip(&expected).enumerate() {
        assert_eq!(
            k,
            &(Matrix::zeros(n, n) - &k.transpose().to_owned()),
            "{name}, density {index}"
        );
        assert_approx_eq!(abs mat => k, expected, tolerance, "{name}, density {index}");
    }
    assert!(expected[0].max_abs() > 0.1, "{name}");
}

/// Returns `J` and `K` of one density.
pub(crate) fn build_jk(builder: &mut dyn JkBuilder, density: &Matrix) -> (Matrix, Matrix) {
    let jk = builder.build(&[density.as_ref()], JkRequest::JK).pop().unwrap();
    (jk.j.unwrap(), jk.k.unwrap())
}

/// Compares every request with the definition of the matrices, for densities in the form
/// [`DensityForm::Axial`] with different blocks for `m` and `−m`: random ones, that of a single
/// orbital with `m > 0`, and random ones between all functions, also those with different `m`.
/// The exchange matrices of antisymmetric matrices are compared too. `irreps` are those of the
/// integrals of `builder`.
pub(crate) fn check_axial_densities(
    name: &str,
    builder: &mut dyn JkBuilder,
    adapted: &SymmetryAdaptedBasis<'_>,
    irreps: &[(Irrep, Vec<usize>)],
    tolerance: f64,
) {
    assert_eq!(builder.density_form(), DensityForm::Axial, "{name}");
    let u = adapted.transform();
    let n = u.nrows();
    let positive = irreps.iter().position(|&(irrep, _)| irrep != irrep.inverse()).unwrap();
    let random = |index: usize, p: usize, q: usize| ((index + 2) as f64 * 1.3 + (p * q) as f64 * 2.1 + (p + q) as f64).sin();
    let orbital = |index: usize, p: usize, q: usize| {
        let coefficient = |p: usize| (p as f64 * 1.9 + 0.4).cos();
        if index == positive {
            coefficient(p) * coefficient(q)
        } else {
            0.0
        }
    };
    let elements: [&dyn Fn(usize, usize, usize) -> f64; 2] = [&random, &orbital];
    let tensor = EriTensor::compute(adapted.basis(), 0.0, &MemoryBudget::unlimited()).unwrap();

    let [without_mixing, of_orbital] = elements.map(|element| {
        let mut density = Matrix::zeros(n, n);
        for (index, (_, functions)) in irreps.iter().enumerate() {
            for (i, &p) in functions.iter().enumerate() {
                for (j, &q) in functions.iter().enumerate() {
                    density[(p, q)] = element(index, i, j);
                }
            }
        }
        density
    });
    let mixed = Matrix::from_fn(n, n, |p, q| random(0, p, q));
    let factor = |p: usize| (p as f64 * 0.7 + 0.2).sin();
    let antisymmetric =
        [&without_mixing, &mixed].map(|density| antisymmetrised(&Matrix::from_fn(n, n, |p, q| factor(p) * density[(p, q)])));
    let over_functions = [without_mixing, of_orbital, mixed];
    let expected = over_functions
        .each_ref()
        .map(|density| axial_matrices(density, &tensor, u, irreps));
    let densities = over_functions.map(|density| u * &density * u.transpose());
    let views: Vec<MatrixRef<'_>> = densities.iter().map(Matrix::as_ref).collect();
    let [expected_k, exchange] = [
        antisymmetric.each_ref().map(|density| {
            let [_, k] = axial_matrices(density, &tensor, u, irreps);
            k
        }),
        antisymmetric.each_ref().map(|density| {
            let density = antisymmetrised(&(u * density * u.transpose()));
            let k = builder.antisymmetric_exchange(&[density.as_ref()]).pop().unwrap();
            u.transpose() * &k * u
        }),
    ];
    for (k, expected) in exchange.iter().zip(&expected_k) {
        assert!(expected.max_abs() > 0.1, "{name}");
        assert_approx_eq!(abs mat => k, expected, tolerance, "{name}, antisymmetric");
    }

    // An electron doesn't repel itself: Σ_μν D_μν (J − K)_μν vanishes for a single orbital.
    let (j, k) = build_jk(builder, &densities[1]);
    let [coulomb, exchange] = [j, k].map(|matrix| {
        let elements = matrix.as_slice().iter().zip(densities[1].as_slice());
        elements.map(|(x, y)| x * y).sum::<f64>()
    });
    assert!(coulomb > 0.1, "{name}");
    assert_approx_eq!(coulomb, exchange, tolerance, "{name}, one orbital");
    for request in [JkRequest::J, JkRequest::K, JkRequest::JK] {
        let built = builder.build(&views, request);
        assert_eq!(built.len(), densities.len());
        for (index, (jk, [j, k])) in built.iter().zip(&expected).enumerate() {
            for (matrix, expected, is_requested) in [(&jk.j, j, request.includes_j()), (&jk.k, k, request.includes_k())] {
                assert_eq!(matrix.is_some(), is_requested, "{name} {request:?}");
                if let Some(matrix) = matrix {
                    let matrix = u.transpose() * matrix * u;
                    assert_approx_eq!(abs mat => matrix, expected, tolerance, "{name} {request:?}, density {index}");
                }
            }
        }
    }
}

/// Returns `J` and `K` over the adapted functions in the form [`DensityForm::Axial`], for a
/// `density` over them in this form, from complex orbitals.
///
/// With `χ_±m = (c ± i s)/√2`, `D_λσ = Σ_pq Z_pq χ_λp χ_σq*` is a complex matrix over the basis
/// functions, and so are `J_μν = Σ_λσ (μν|λσ) D_λσ` and `K_μν = Σ_λσ (μλ|νσ) D_λσ`. The results are
/// their elements between two functions, `Σ_μν χ_μp* K_μν χ_νq`.
fn axial_matrices(density: &Matrix, tensor: &EriTensor<'_>, u: &Matrix, irreps: &[(Irrep, Vec<usize>)]) -> [Matrix; 2] {
    let n = u.nrows();
    // The real and the imaginary parts of the coefficients χ_μp.
    let [mut re, mut im] = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
    for (index, (irrep, functions)) in irreps.iter().enumerate() {
        let other = irreps.iter().position(|(other, _)| *other == irrep.inverse()).unwrap();
        for (&p, &conjugate) in functions.iter().zip(&irreps[other].1) {
            for mu in 0..n {
                // The irrep with m > 0 comes before that with −m.
                [re[(mu, p)], im[(mu, p)]] = match index.cmp(&other) {
                    std::cmp::Ordering::Equal => [u[(mu, p)], 0.0],
                    std::cmp::Ordering::Less => [u[(mu, p)], u[(mu, conjugate)]].map(|x| x / 2.0_f64.sqrt()),
                    std::cmp::Ordering::Greater => [u[(mu, conjugate)], -u[(mu, p)]].map(|x| x / 2.0_f64.sqrt()),
                };
            }
        }
    }
    let sum = |x: Matrix, sign: f64, y: Matrix| {
        let mut sum = x;
        sum.add_scaled(sign, &y);
        sum
    };
    let density_re = sum(&re * density * re.transpose(), 1.0, &im * density * im.transpose());
    let density_im = sum(&im * density * re.transpose(), -1.0, &re * density * im.transpose());
    let contracted = |density: &Matrix, exchange: bool| {
        Matrix::from_fn(n, n, |mu, nu| {
            let pairs = (0..n).flat_map(|lambda| (0..n).map(move |sigma| (lambda, sigma)));
            let terms = pairs.map(|(lambda, sigma)| {
                let integral = if exchange {
                    tensor.get(mu, lambda, nu, sigma)
                } else {
                    tensor.get(mu, nu, lambda, sigma)
                };
                integral * density[(lambda, sigma)]
            });
            terms.sum()
        })
    };
    [false, true].map(|exchange| {
        let [a, b] = [&density_re, &density_im].map(|density| contracted(density, exchange));
        // The real part of (re − i im)ᵀ (a + i b) (re + i im). The imaginary one vanishes.
        let diagonal = sum(re.transpose() * &a * &re, 1.0, im.transpose() * &a * &im);
        let mixed = sum(im.transpose() * &b * &re, -1.0, re.transpose() * &b * &im);
        let imaginary = sum(
            sum(re.transpose() * &a * &im, -1.0, im.transpose() * &a * &re),
            1.0,
            sum(re.transpose() * &b * &re, 1.0, im.transpose() * &b * &im),
        );
        assert!(imaginary.max_abs() < 1e-12);
        sum(diagonal, 1.0, mixed)
    })
}

/// Checks that the same densities with equal blocks for `m` and `−m` have the same matrices in both
/// forms, those of an [`InCoreJk`].
pub(crate) fn check_equal_blocks(
    name: &str,
    builder: &mut dyn JkBuilder,
    adapted: &SymmetryAdaptedBasis<'_>,
    tolerance: f64,
) {
    assert_eq!(builder.density_form(), DensityForm::Axial, "{name}");
    let u = adapted.transform();
    let n = u.nrows();
    let mut density = Matrix::zeros(n, n);
    for block in adapted.blocks() {
        let start = block.functions().start;
        for (p, q) in block.functions().flat_map(|p| block.functions().map(move |q| (p, q))) {
            density[(p, q)] = (((p - start) * (q - start)) as f64 * 1.7 + (p + q - 2 * start) as f64).cos();
        }
    }
    let density = u * &density * u.transpose();
    let tensor = EriTensor::compute(adapted.basis(), 0.0, &MemoryBudget::unlimited()).unwrap();
    let ((j, k), (expected_j, expected_k)) = (build_jk(builder, &density), build_jk(&mut InCoreJk::new(tensor), &density));
    assert_approx_eq!(abs mat => j, expected_j, tolerance, "J, {name}");
    assert_approx_eq!(abs mat => k, expected_k, tolerance, "K, {name}");
}
