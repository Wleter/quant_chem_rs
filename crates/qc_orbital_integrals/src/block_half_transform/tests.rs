use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    RohfSettings,
    rohf,
};
use qc_integral::EriTensor;
use qc_jk::InCoreJk;
use qc_operator::CorePotentials;
use qc_scf::{
    Convergence,
    Orbitals,
    ScfSystem,
};
use qc_shell::{
    AoBasis,
    ShellKind,
};
use qc_symmetry::{
    Symmetry,
    SymmetryAdaptedBasis,
};
use qc_utils::assert_approx_eq;

use super::*;
use crate::{
    CorrelatedOrbitals,
    FrozenCore,
    transform,
};

type Atoms<'a> = &'a [(&'a str, [f64; 3])];

const H2O: Atoms<'_> = &[
    ("O", [0.0, 0.0, 0.2217]),
    ("H", [0.0, 1.4309, -0.8867]),
    ("H", [0.0, -1.4309, -0.8867]),
];
/// In no coordinate plane.
const HNO_TILTED: Atoms<'_> = &[("H", [1.5, 1.2, 0.3]), ("N", [0.0, 0.0, 0.0]), ("O", [-0.6, 0.9, 2.0])];
const CO: Atoms<'_> = &[("C", [0.0, 0.0, -1.2]), ("O", [0.0, 0.0, 0.93])];
/// Off the origin and along (1, 2, 2).
const N2_TILTED: Atoms<'_> = &[("N", [0.4, -0.7, 0.2]), ("N", [1.1, 0.7, 1.6])];
const N2: Atoms<'_> = &[("N", [0.0, 0.0, -1.037]), ("N", [0.0, 0.0, 1.037])];
const O2_TILTED: Atoms<'_> = &[("O", [0.0; 3]), ("O", [1.2, 0.9, 1.7])];

/// The same integrals without and with symmetry blocks.
struct Integrals<'a> {
    tensor: &'a EriTensor<'a>,
    blocks: &'a EriBlocks<'a>,
}

fn with_integrals<T>(basis: &AoBasis, symmetry: &Symmetry, test: impl FnOnce(&Integrals<'_>) -> T) -> T {
    let budget = MemoryBudget::unlimited();
    let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
    test(&Integrals {
        tensor: &EriTensor::compute(basis, 0.0, &budget).unwrap(),
        blocks: &EriBlocks::compute(&adapted, 0.0, &budget).unwrap(),
    })
}

/// Calls `test` with the integrals of a molecule in cc-pVDZ and with its occupied and empty
/// orbitals, sorted by irrep, of a Hamiltonian close to the Fock matrix.
fn with_orbitals<T>(
    atoms: Atoms<'_>,
    kind: ShellKind,
    has_symmetry: bool,
    test: impl FnOnce(&Integrals<'_>, [OrbitalSet; 2]) -> T,
) -> T {
    let molecule = molecule(atoms, 0, 1);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
    let symmetry = if has_symmetry {
        Symmetry::detect(&molecule, &basis)
    } else {
        Symmetry::None
    };
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
    let occupied: Vec<usize> = (0..molecule.n_electrons() as usize / 2).collect();
    let CorrelatedOrbitals { occupied, empty } = CorrelatedOrbitals::new(&orbitals, &occupied, &FrozenCore::none()).unwrap();
    with_integrals(&basis, &symmetry, |integrals| {
        test(integrals, [occupied, empty].map(|set| set.sorted_by_irrep()))
    })
}

fn compute(blocks: &EriBlocks<'_>, [p, q, r, s]: [&OrbitalSet; 4]) -> BlockTensor {
    let budget = MemoryBudget::unlimited();
    let half = BlockHalfTransformed::new(blocks, [r, s], &budget).unwrap();
    half.transform([p, q], &budget).unwrap()
}

/// Returns the pairs of orbitals whose irreps have the given product, in the order that
/// [`BlockTensor`] documents for its rows and columns.
fn ordered_pairs([p_set, q_set]: [&OrbitalSet; 2], product: Irrep) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> = (0..q_set.len())
        .flat_map(|q| (0..p_set.len()).map(move |p| (p, q)))
        .filter(|&(p, q)| p_set.irreps[p] * q_set.irreps[q] == product)
        .collect();
    pairs.sort_by_key(|&(p, q)| (q_set.irreps[q], p_set.irreps[p], q, p));
    pairs
}

/// Returns all elements of `tensor`, zeros included, in the order of a [`Tensor4`].
///
/// [`Tensor4`]: qc_tensor::Tensor4
fn all_elements(tensor: &BlockTensor, [p_set, q_set, r_set, s_set]: [&OrbitalSet; 4]) -> Vec<f64> {
    let [n_p, n_q, n_r, n_s] = [p_set, q_set, r_set, s_set].map(OrbitalSet::len);
    let mut elements = vec![0.0; n_p * n_q * n_r * n_s];
    for (irrep, matrix) in tensor.matrices() {
        let rows = ordered_pairs([p_set, q_set], irrep);
        let columns = ordered_pairs([r_set, s_set], irrep.inverse());
        assert_eq!((matrix.nrows(), matrix.ncols()), (rows.len(), columns.len()));
        for (column, &(r, s)) in columns.iter().enumerate() {
            for (row, &(p, q)) in rows.iter().enumerate() {
                elements[p + n_p * (q + n_q * (r + n_r * s))] = matrix[(row, column)];
            }
        }
    }
    elements
}

/// Compares every element with [`transform`] from the integrals without symmetry blocks.
fn check(integrals: &Integrals<'_>, sets: [&OrbitalSet; 4], case: &str) {
    let coefficients = sets.map(|set| &set.coefficients);
    let expected = transform(integrals.tensor, coefficients, &MemoryBudget::unlimited()).unwrap();
    let computed = all_elements(&compute(integrals.blocks, sets), sets);
    assert_approx_eq!(abs iter => &computed, expected.as_slice(), 1e-12, "{case}");
}

fn check_molecule(atoms: Atoms<'_>, kind: ShellKind, has_symmetry: bool, n_irreps: usize) {
    let case = format!("{atoms:?} {kind:?}, symmetry: {has_symmetry}");
    with_orbitals(atoms, kind, has_symmetry, |integrals, [o, v]| {
        assert_eq!(integrals.blocks.irreps().len(), n_irreps, "{case}");
        // The first and the last orbitals by irrep, so some irreps are in only one of them.
        let first = v.select(&(0..v.len() / 3).collect::<Vec<_>>());
        let last = v.select(&(v.len() / 2..v.len()).collect::<Vec<_>>());
        for (name, sets) in [
            ("(ov|ov)", [&o, &v, &o, &v]),
            ("(vo|vo)", [&v, &o, &v, &o]),
            ("(oo|vv)", [&o, &o, &v, &v]),
            ("(vv|ov)", [&v, &v, &o, &v]),
            ("four sets", [&first, &o, &last, &v]),
        ] {
            check(integrals, sets, &format!("{case}, {name}"));
        }
    });
}

#[test]
fn test_planar_vs_transform() {
    for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
        check_molecule(H2O, kind, true, 2);
    }
    check_molecule(HNO_TILTED, ShellKind::Spherical, true, 2);
}

#[test]
fn test_linear_vs_transform() {
    check_molecule(CO, ShellKind::Spherical, true, 4);
    check_molecule(N2_TILTED, ShellKind::Spherical, true, 8);
    check_molecule(N2_TILTED, ShellKind::Cartesian, true, 8);
}

#[test]
fn test_no_symmetry_vs_transform() {
    for kind in [ShellKind::Spherical, ShellKind::Cartesian] {
        check_molecule(H2O, kind, false, 1);
    }
}

#[test]
fn test_open_shell_vs_transform() {
    // Triplet O2, whose α and β orbitals differ, and so do their numbers for each irrep.
    let molecule = molecule(O2_TILTED, 0, 3);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    let symmetry = Symmetry::detect(&molecule, &basis);
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let mut jk = InCoreJk::new(EriTensor::compute(&basis, 0.0, &MemoryBudget::unlimited()).unwrap());
    let settings = RohfSettings::new(Convergence {
        energy: 1e-10,
        commutator: 1e-9,
        max_iterations: 100,
    });
    let result = rohf(&system, &mut jk, &settings).unwrap();
    let reference = result.with_fock_matrices(&system, &mut jk);
    let spins = CorrelatedOrbitals::semicanonical(&reference, &FrozenCore::none()).unwrap();
    let [alpha, beta] = spins.map(|spin| [spin.occupied, spin.empty].map(|set| set.sorted_by_irrep()));
    assert_eq!((alpha[0].len(), beta[0].len()), (9, 7));
    with_integrals(&basis, &symmetry, |integrals| {
        check(integrals, [&alpha[0], &alpha[1], &beta[0], &beta[1]], "(ov|OV)");
        check(integrals, [&beta[0], &beta[1], &alpha[1], &alpha[1]], "(OV|vv)");
    });
}

#[test]
fn test_parts_of_the_orbitals() {
    // The integrals (ac|bd) for a few orbitals d at a time, which have one, two or three of the
    // eight irreps, and for no orbitals.
    with_orbitals(N2, ShellKind::Spherical, true, |integrals, [o, v]| {
        let distinct = |set: &OrbitalSet| set.irreps.chunk_by(|a, b| a == b).count();
        let indices: Vec<usize> = (0..v.len()).collect();
        for d in indices.chunks(4) {
            let part = v.select(d);
            assert!(distinct(&part) < distinct(&v));
            check(integrals, [&v, &v, &v, &part], &format!("d in {d:?}"));
            check(integrals, [&part, &v, &o, &v], &format!("a in {d:?}"));
        }
        let none = v.select(&[]);
        for position in 0..4 {
            let mut sets = [&o, &v, &o, &v];
            sets[position] = &none;
            assert!(
                compute(integrals.blocks, sets).as_slice().is_empty(),
                "no orbitals {position}"
            );
        }
    });
}

#[test]
fn test_memory() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [o, v]| {
        // 18 even and 6 odd functions, 4 + 1 occupied and 14 + 5 empty orbitals. For the even and
        // the odd product of irreps, the numbers of pairs of functions times those of orbitals.
        let half_size = 8 * ((18 * 19 / 2 + 6 * 7 / 2) * (4 * 14 + 5) + 18 * 6 * (4 * 5 + 14));
        let size = 8 * ((4 * 14 + 5) * (4 * 14 + 5) + (4 * 5 + 14) * (4 * 5 + 14));
        let is_for = |error: &MemoryError, expected: &str| matches!(error, MemoryError::ExceedsBudget { purpose, .. } if purpose == expected);

        let budget = MemoryBudget::new(half_size + size);
        let half = BlockHalfTransformed::new(integrals.blocks, [&o, &v], &budget).unwrap();
        assert_eq!(budget.used(), half_size);
        let tensor = half.transform([&o, &v], &budget).unwrap();
        assert_eq!(budget.used(), half_size + size);
        let error = half.transform([&o, &v], &budget).unwrap_err();
        assert!(is_for(&error, "transformed integrals"), "{error:?}");
        drop((half, tensor));
        assert_eq!(budget.used(), 0);

        let budget = MemoryBudget::new(half_size - 1);
        let error = BlockHalfTransformed::new(integrals.blocks, [&o, &v], &budget).unwrap_err();
        assert!(is_for(&error, "half-transformed integrals"), "{error:?}");
        assert_eq!(budget.used(), 0);
    });
}

#[test]
#[should_panic(expected = "doesn't have the irrep given for it")]
fn test_wrong_irrep_panics() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [mut o, v]| {
        // The odd orbital is the last one, so the irreps are still sorted.
        o.irreps[4] = o.irreps[0];
        compute(integrals.blocks, [&v, &v, &o, &v]);
    });
}

#[test]
#[should_panic(expected = "doesn't have the irrep given for it")]
fn test_slightly_mixed_irreps_panic() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [mut o, v]| {
        let odd = o.coefficients.columns(4..5).to_owned();
        for mu in 0..odd.nrows() {
            o.coefficients[(mu, 0)] += 1e-7 * odd[(mu, 0)];
        }
        compute(integrals.blocks, [&o, &v, &v, &v]);
    });
}

#[test]
#[should_panic(expected = "must be sorted by irrep")]
fn test_unsorted_orbitals_panic() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [o, v]| {
        let unsorted = o.select(&[4, 0, 1, 2, 3]);
        compute(integrals.blocks, [&unsorted, &v, &o, &v]);
    });
}

#[test]
#[should_panic(expected = "must have one row for each of the 24 basis functions")]
fn test_wrong_number_of_rows_panics() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [mut o, v]| {
        o.coefficients = Matrix::zeros(23, o.len());
        compute(integrals.blocks, [&v, &v, &o, &v]);
    });
}
