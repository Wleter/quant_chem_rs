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

/// Returns `J` and `K` of one density.
pub(crate) fn build_jk(builder: &mut dyn JkBuilder, density: &Matrix) -> (Matrix, Matrix) {
    let jk = builder.build(&[density.as_ref()], JkRequest::JK).pop().unwrap();
    (jk.j.unwrap(), jk.k.unwrap())
}

/// Compares every request with the definition of the matrices, for densities in the form
/// [`DensityForm::Axial`] with different blocks for `m` and `−m`: random ones, that of a single
/// orbital with `m > 0`, and random ones that mix g and u functions with the same `m`. `irreps` are
/// those of the integrals of `builder`.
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
    let mut mixed = Matrix::zeros(n, n);
    for (irrep_q, columns) in irreps {
        // The product of functions with m and −m has the irrep of a real function.
        let has_same_m = |irrep: Irrep| irrep * irrep_q.inverse() == irrep.inverse() * *irrep_q;
        for (_, rows) in irreps.iter().filter(|&&(irrep, _)| has_same_m(irrep)) {
            for (&p, &q) in rows.iter().flat_map(|p| columns.iter().map(move |q| (p, q))) {
                mixed[(p, q)] = random(0, p, q);
            }
        }
    }
    let over_functions = [without_mixing, of_orbital, mixed];
    let expected = over_functions
        .each_ref()
        .map(|density| axial_matrices(density, &tensor, u, irreps));
    let densities = over_functions.map(|density| u * &density * u.transpose());
    let views: Vec<MatrixRef<'_>> = densities.iter().map(Matrix::as_ref).collect();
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
