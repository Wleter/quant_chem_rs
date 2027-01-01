use std::cmp::Ordering;
use std::f64::consts::FRAC_1_SQRT_2;
use std::num::NonZeroUsize;

use qc_basis::test_utils::{
    CC_PVDZ_HCNO,
    ao_basis,
    molecule,
};
use qc_hartree_fock::{
    RohfSettings,
    rohf,
};
use qc_integral::{
    EriFactorBlocks,
    EriTensor,
};
use qc_jk::InCoreJk;
use qc_operator::CorePotentials;
use qc_parallel::Threads;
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
    BlockSource,
    CorrelatedOrbitals,
    FrozenCore,
    TransformedVectors,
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
    /// Vectors that reproduce the integrals to rounding errors. The coefficients of the orbitals
    /// are up to 8 and enlarge the errors by up to their fourth power.
    factors: &'a EriFactorBlocks<'a>,
}

fn with_integrals<T>(basis: &AoBasis, symmetry: &Symmetry, test: impl FnOnce(&Integrals<'_>) -> T) -> T {
    let budget = MemoryBudget::unlimited();
    let adapted = SymmetryAdaptedBasis::new(symmetry, basis);
    test(&Integrals {
        tensor: &EriTensor::compute(basis, 0.0, &budget).unwrap(),
        blocks: &EriBlocks::compute(&adapted, 0.0, &budget, &Threads::serial()).unwrap(),
        factors: &EriFactorBlocks::cholesky(&adapted, 1e-14, &budget, &Threads::serial()).unwrap(),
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
        test(integrals, [occupied, empty].map(|set| set.over_real_functions()))
    })
}

fn compute(blocks: &EriBlocks<'_>, [p, q, r, s]: [&OrbitalSet; 4]) -> BlockTensor {
    let budget = MemoryBudget::unlimited();
    let half = BlockHalfTransformed::new(blocks, [r, s], &budget, &Threads::serial()).unwrap();
    half.transform([p, q], &budget, &Threads::serial()).unwrap()
}

fn threads(n: usize) -> Threads {
    Threads::new(NonZeroUsize::new(n).unwrap()).unwrap()
}

/// Compares the results of several threads with those of a single one.
fn check_threads(blocks: &EriBlocks<'_>, factors: &EriFactorBlocks<'_>, sets: [&OrbitalSet; 4], case: &str) {
    let budget = MemoryBudget::unlimited();
    let from_both = |threads: &Threads| {
        let pairs = [[sets[0], sets[1]], [sets[2], sets[3]]];
        let [bra, ket] = pairs.map(|pair| TransformedVectors::new(factors, pair, &budget, threads).unwrap());
        // The second one uses the symmetry of the result.
        [&ket, &bra].map(|ket| bra.integrals(ket, &budget, threads).unwrap())
    };
    let at_once = |threads: &Threads| BlockSource::from(factors).transform(sets, &budget, threads).unwrap();
    let serial = Threads::serial();
    let exact = compute(blocks, sets);
    let (expected_at_once, [expected, expected_symmetric]) = (at_once(&serial), from_both(&serial));
    for n in [2, 5] {
        let threads = threads(n);
        let computed = BlockSource::from(blocks).transform(sets, &budget, &threads).unwrap();
        assert!(computed.as_slice() == exact.as_slice(), "{case}, {n} threads");
        let (at_once, [computed, symmetric]) = (at_once(&threads), from_both(&threads));
        for (computed, expected) in [
            (at_once, &expected_at_once),
            (computed, &expected),
            (symmetric, &expected_symmetric),
        ] {
            assert_approx_eq!(abs iter => computed.as_slice(), expected.as_slice(), 1e-12, "{case}, vectors, {n} threads");
        }
    }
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

/// Returns all elements of `tensor`, zeros included, in the order of a [`Tensor4`]. The columns are
/// for the conjugates of the orbitals in the last two sets.
///
/// [`Tensor4`]: qc_tensor::Tensor4
fn all_elements(tensor: &BlockTensor, [p_set, q_set, r_set, s_set]: [&OrbitalSet; 4]) -> Vec<f64> {
    let [n_p, n_q, n_r, n_s] = [p_set, q_set, r_set, s_set].map(OrbitalSet::len);
    let mut elements = vec![0.0; n_p * n_q * n_r * n_s];
    for (irrep, matrix) in tensor.matrices() {
        let rows = ordered_pairs([p_set, q_set], irrep);
        let columns = ordered_pairs([r_set, s_set], irrep);
        assert_eq!((matrix.nrows(), matrix.ncols()), (rows.len(), columns.len()));
        for (column, &(r, s)) in columns.iter().enumerate() {
            for (row, &(p, q)) in rows.iter().enumerate() {
                elements[p + n_p * (q + n_q * (r + n_r * s))] = matrix[(row, column)];
            }
        }
    }
    elements
}

/// Compares every element with [`transform`] from the integrals without symmetry blocks, for exact
/// ones and for vectors.
fn check(integrals: &Integrals<'_>, sets: [&OrbitalSet; 4], case: &str) {
    let coefficients = sets.map(|set| &set.coefficients);
    let expected = transform(integrals.tensor, coefficients, &MemoryBudget::unlimited()).unwrap();
    let computed = all_elements(&compute(integrals.blocks, sets), sets);
    assert_approx_eq!(abs iter => &computed, expected.as_slice(), 1e-12, "{case}");

    let budget = MemoryBudget::unlimited();
    let at_once = BlockSource::from(integrals.factors)
        .transform(sets, &budget, &Threads::serial())
        .unwrap();
    let [bra, ket] = [[sets[0], sets[1]], [sets[2], sets[3]]]
        .map(|pair| TransformedVectors::new(integrals.factors, pair, &budget, &Threads::serial()).unwrap());
    let from_both = bra.integrals(&ket, &budget, &Threads::serial()).unwrap();
    for (name, computed) in [("vectors", at_once), ("transformed vectors", from_both)] {
        let computed = all_elements(&computed, sets);
        assert_approx_eq!(abs iter => &computed, expected.as_slice(), 1e-11, "{case}, {name}");
    }
    check_threads(integrals.blocks, integrals.factors, sets, case);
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
    let [alpha, beta] = spins.map(|spin| [spin.occupied, spin.empty].map(|set| set.over_real_functions()));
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
        let half = BlockHalfTransformed::new(integrals.blocks, [&o, &v], &budget, &Threads::serial()).unwrap();
        assert_eq!(budget.used(), half_size);
        let tensor = half.transform([&o, &v], &budget, &Threads::serial()).unwrap();
        assert_eq!(budget.used(), half_size + size);
        let error = half.transform([&o, &v], &budget, &Threads::serial()).unwrap_err();
        assert!(is_for(&error, "transformed integrals"), "{error:?}");
        drop((half, tensor));
        assert_eq!(budget.used(), 0);

        let budget = MemoryBudget::new(half_size - 1);
        let error = BlockHalfTransformed::new(integrals.blocks, [&o, &v], &budget, &Threads::serial()).unwrap_err();
        assert!(is_for(&error, "half-transformed integrals"), "{error:?}");
        assert_eq!(budget.used(), 0);
    });
}

#[test]
fn test_memory_of_threads() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [o, v]| {
        let inverse = integrals.blocks.adapted_basis().inverse_transform();
        let pairs = OrbitalPairs::new(integrals.blocks.irreps(), &inverse, [&o, &v]);
        // Batches of 16 matrices: three intermediate results for the 18 even functions, and the
        // pairs of all 24.
        let workspace = 8 * 16 * (3 * 18 * 18 + 24 * 25 / 2);
        let threads = threads(3);
        for (limit, n_threads) in [(0, 1), (4 * workspace - 1, 1), (4 * workspace, 2), (100 * workspace, 3)] {
            let budget = MemoryBudget::new(limit);
            let workspaces = Workspaces::new([&pairs], &budget, &threads);
            assert_eq!(workspaces.each.len(), n_threads, "{limit} bytes");
            assert_eq!(budget.used(), (n_threads - 1) * workspace, "{limit} bytes");
            drop(workspaces);
            assert_eq!(budget.used(), 0);
        }

        // Several threads don't need more memory than a single one.
        let sets = [&o, &v, &o, &v];
        let expected = compute(integrals.blocks, sets);
        let least = 8 * (expected.as_slice().len() + BlockHalfTransformed::size(integrals.blocks, [&o, &v]));
        for limit in [least, 2 * least] {
            let budget = MemoryBudget::new(limit);
            let computed = BlockSource::from(integrals.blocks)
                .transform(sets, &budget, &threads)
                .unwrap();
            assert_eq!(computed.as_slice(), expected.as_slice(), "{limit} bytes");
            assert_eq!(budget.used(), 8 * expected.as_slice().len());
        }
    });
}

#[test]
fn test_columns_from_vectors() {
    with_orbitals(N2, ShellKind::Spherical, true, |integrals, [o, v]| {
        let budget = MemoryBudget::unlimited();
        let [ov, vv] = [[&o, &v], [&v, &v]]
            .map(|pair| TransformedVectors::new(integrals.factors, pair, &budget, &Threads::serial()).unwrap());
        // From the same vectors, half of the integrals are copies.
        for (bra, ket) in [(&vv, &ov), (&ov, &ov)] {
            for (irrep, matrix) in bra.integrals(ket, &budget, &Threads::serial()).unwrap().matrices() {
                let (n_rows, n_columns) = (matrix.nrows(), matrix.ncols());
                for columns in [0..n_columns, 0..1, n_columns / 3..n_columns, 2..2] {
                    // Overwritten, whatever it is.
                    let mut computed = vec![f64::NAN; n_rows * columns.len()];
                    bra.write_columns(ket, irrep, columns.clone(), &mut computed, &Threads::serial());
                    let expected = Matrix::from_fn(n_rows, columns.len(), |i, j| matrix[(i, columns.start + j)]);
                    assert_approx_eq!(abs iter => &computed, expected.as_slice(), 1e-13, "{irrep:?}, {columns:?}");
                }
            }
        }
    });
}

#[test]
#[should_panic(expected = "are not among the 61 pairs of orbitals")]
fn test_too_many_columns_panic() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [o, v]| {
        // 4 · 14 + 1 · 5 pairs are even.
        let vectors =
            TransformedVectors::new(integrals.factors, [&o, &v], &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
        vectors.write_columns(&vectors, Irrep::IDENTITY, 60..62, &mut vec![0.0; 2 * 61], &Threads::serial());
    });
}

#[test]
fn test_vectors_in_parts() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [o, v]| {
        let source = BlockSource::from(integrals.factors);
        let copies = [o.clone(), v.clone()];
        for (name, sets) in [
            ("equal pairs", [&o, &v, &o, &v]),
            ("copies", [&o, &v, &copies[0], &copies[1]]),
            ("different pairs", [&v, &v, &o, &v]),
        ] {
            let expected = source
                .transform(sets, &MemoryBudget::unlimited(), &Threads::serial())
                .unwrap();
            let size = 8 * expected.as_slice().len();
            // The pairs with the even product of irreps are the most.
            let n_pairs = |matrix: MatrixRef<'_>| {
                if name == "equal pairs" {
                    matrix.nrows()
                } else {
                    matrix.nrows() + matrix.ncols()
                }
            };
            let per_vector = 8 * expected.matrices().map(|(_, matrix)| n_pairs(matrix)).max().unwrap();
            for n_vectors in [1, 7, 16, 40] {
                let budget = MemoryBudget::new(size + n_vectors * per_vector);
                let computed = source.transform(sets, &budget, &Threads::serial()).unwrap();
                assert_eq!(budget.used(), size);
                assert_approx_eq!(abs iter => computed.as_slice(), expected.as_slice(), 1e-13, "{name}, {n_vectors}");
            }
            for limit in [size - 1, size + per_vector - 1] {
                let budget = MemoryBudget::new(limit);
                assert!(
                    source.transform(sets, &budget, &Threads::serial()).is_err(),
                    "{name}, {limit}"
                );
                assert_eq!(budget.used(), 0);
            }
        }
    });
}

#[test]
fn test_memory_of_vectors() {
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [o, v]| {
        // The same numbers of pairs of orbitals as in `test_memory`, for each vector.
        let blocks: Vec<_> = integrals.factors.blocks().collect();
        let [even, odd] = [0, 1].map(|irrep| blocks[irrep].vectors.ncols());
        let half_size = 8 * (even * (4 * 14 + 5) + odd * (4 * 5 + 14));
        let size = 8 * ((4 * 14 + 5) * (4 * 14 + 5) + (4 * 5 + 14) * (4 * 5 + 14));

        let budget = MemoryBudget::new(half_size + size);
        let vectors = TransformedVectors::new(integrals.factors, [&o, &v], &budget, &Threads::serial()).unwrap();
        assert_eq!(budget.used(), half_size);
        let tensor = vectors.integrals(&vectors, &budget, &Threads::serial()).unwrap();
        assert_eq!(budget.used(), half_size + size);
        assert!(vectors.integrals(&vectors, &budget, &Threads::serial()).is_err());
        drop((vectors, tensor));
        assert_eq!(budget.used(), 0);

        let budget = MemoryBudget::new(half_size - 1);
        assert!(TransformedVectors::new(integrals.factors, [&o, &v], &budget, &Threads::serial()).is_err());
        assert_eq!(budget.used(), 0);
    });
}

#[test]
fn test_irrep_without_vectors() {
    // Only the even auxiliary functions, so the integrals with odd pairs are zero.
    let basis = ao_basis(&molecule(H2O, 0, 1), CC_PVDZ_HCNO, ShellKind::Spherical);
    let auxiliary: AoBasis = basis.shells().iter().filter(|shell| shell.l() == 0).cloned().collect();
    with_orbitals(H2O, ShellKind::Spherical, true, |integrals, [o, v]| {
        let budget = MemoryBudget::unlimited();
        let adapted = integrals.blocks.adapted_basis();
        let auxiliary = SymmetryAdaptedBasis::new(adapted.symmetry(), &auxiliary);
        let factors = EriFactorBlocks::density_fitting(adapted, &auxiliary, &budget, &Threads::serial()).unwrap();
        assert_eq!(factors.blocks().nth(1).unwrap().vectors.ncols(), 0);
        let [ov, vv] =
            [[&o, &v], [&v, &v]].map(|pair| TransformedVectors::new(&factors, pair, &budget, &Threads::serial()).unwrap());
        for (sets, from_both) in [
            ([&o, &v, &o, &v], ov.integrals(&ov, &budget, &Threads::serial())),
            ([&v, &v, &o, &v], vv.integrals(&ov, &budget, &Threads::serial())),
        ] {
            let at_once = BlockSource::from(&factors)
                .transform(sets, &budget, &Threads::serial())
                .unwrap();
            for tensor in [at_once, from_both.unwrap()] {
                let matrices: Vec<Matrix> = tensor.matrices().map(|(_, matrix)| matrix.to_owned()).collect();
                assert!(matrices[0].max_abs() > 0.1);
                assert_eq!(matrices[1].max_abs(), 0.0);
            }
        }
        // The columns replace what was in the target before.
        let odd = factors.blocks().nth(1).unwrap().irrep;
        let n_rows = vv
            .integrals(&ov, &budget, &Threads::serial())
            .unwrap()
            .matrices()
            .nth(1)
            .unwrap()
            .1
            .nrows();
        let mut columns = vec![1.0; 2 * n_rows];
        vv.write_columns(&ov, odd, 0..2, &mut columns, &Threads::serial());
        assert!(n_rows > 0 && columns.iter().all(|&x| x == 0.0));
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

/// Orbitals with a definite angular momentum `m` and what they consist of.
struct AxialOrbitals {
    set: OrbitalSet,
    /// For each orbital the real orbitals `c` and `s` and the sign of `m` in `(c ± i s)/√2`. For
    /// `m = 0` there is only `c`, the orbital itself.
    parts: Vec<(usize, Option<usize>, f64)>,
}

impl AxialOrbitals {
    /// Returns the orbitals that take the place of `real`, whose pairs `c` and `s` have the same
    /// signs.
    fn new(real: &OrbitalSet) -> Self {
        let set = real.with_equal_pairs();
        let of_irrep = |irrep: Irrep| -> Vec<usize> { (0..real.len()).filter(|&i| real.irreps[i] == irrep).collect() };
        let space = IndexSpace::from_irreps(&set.irreps);
        let parts = space.blocks().iter().flat_map(|&(irrep, _)| {
            let inverse = irrep.inverse();
            let parts: Vec<_> = match irrep.cmp(&inverse) {
                Ordering::Equal => of_irrep(irrep).into_iter().map(|c| (c, None, 0.0)).collect(),
                order => {
                    let sign = if order == Ordering::Less { 1.0 } else { -1.0 };
                    let pairs = of_irrep(irrep.min(inverse)).into_iter().zip(of_irrep(irrep.max(inverse)));
                    pairs.map(|(c, s)| (c, Some(s), sign)).collect()
                }
            };
            parts
        });
        let parts = parts.collect();
        Self { set, parts }
    }

    fn select(&self, indices: &[usize]) -> Self {
        Self {
            set: self.set.select(indices),
            parts: indices.iter().map(|&i| self.parts[i]).collect(),
        }
    }

    /// Returns the same orbitals, but with those of negative `m` in the opposite order, so that
    /// they are not the conjugates of those at the same places with positive `m`.
    fn with_other_conjugates(&self) -> Self {
        let mut order = Vec::new();
        let mut start = 0;
        for &(irrep, dim) in IndexSpace::from_irreps(&self.set.irreps).blocks() {
            let indices = start..start + dim;
            if irrep > irrep.inverse() {
                order.extend(indices.rev());
            } else {
                order.extend(indices);
            }
            start += dim;
        }
        self.select(&order)
    }

    /// Returns the real orbitals in orbital `p`, or in its conjugate, with the real and the
    /// imaginary part of their coefficients.
    fn expansion(&self, p: usize, conjugate: bool) -> Vec<(usize, [f64; 2])> {
        let (c, s, sign) = self.parts[p];
        let sign = if conjugate { -sign } else { sign };
        match s {
            None => vec![(c, [1.0, 0.0])],
            Some(s) => vec![(c, [FRAC_1_SQRT_2, 0.0]), (s, [0.0, sign * FRAC_1_SQRT_2])],
        }
    }
}

/// The same integrals over basis functions and over functions with a definite angular momentum.
struct AxialIntegrals<'a> {
    tensor: &'a EriTensor<'a>,
    blocks: &'a EriBlocks<'a>,
    /// Vectors that reproduce the integrals to rounding errors.
    factors: &'a EriFactorBlocks<'a>,
}

/// Compares every element with `(pq|r̄s̄)` from the integrals over the real orbitals in `real`, from
/// which `sets` are made, for exact integrals and for vectors.
fn check_axial(integrals: &AxialIntegrals<'_>, real: [&OrbitalSet; 4], sets: [&AxialOrbitals; 4], case: &str) {
    let budget = MemoryBudget::unlimited();
    let over_real = transform(integrals.tensor, real.map(|set| &set.coefficients), &budget).unwrap();
    let [n_p, n_q, n_r, _] = real.map(OrbitalSet::len);
    let mut expected = Vec::new();
    let mut largest_imaginary: f64 = 0.0;
    let [p_set, q_set, r_set, s_set] = sets;
    for s in 0..s_set.set.len() {
        for r in 0..r_set.set.len() {
            for q in 0..q_set.set.len() {
                for p in 0..p_set.set.len() {
                    let expansions = [
                        p_set.expansion(p, false),
                        q_set.expansion(q, false),
                        r_set.expansion(r, true),
                        s_set.expansion(s, true),
                    ];
                    let mut sum = vec![([0; 4], [1.0, 0.0])];
                    for (index, expansion) in expansions.iter().enumerate() {
                        let terms = sum.iter().flat_map(|&(indices, [re, im])| {
                            expansion.iter().map(move |&(orbital, [x, y])| {
                                let mut indices: [usize; 4] = indices;
                                indices[index] = orbital;
                                (indices, [re * x - im * y, re * y + im * x])
                            })
                        });
                        sum = terms.collect();
                    }
                    let mut total = [0.0; 2];
                    for ([p, q, r, s], factor) in sum {
                        let integral = over_real.as_slice()[p + n_p * (q + n_q * (r + n_r * s))];
                        total[0] += factor[0] * integral;
                        total[1] += factor[1] * integral;
                    }
                    expected.push(total[0]);
                    largest_imaginary = largest_imaginary.max(total[1].abs());
                }
            }
        }
    }
    assert!(largest_imaginary < 1e-12, "{case}: {largest_imaginary:e}");
    let sets = sets.map(|orbitals| &orbitals.set);
    let spaces = sets.map(|set| IndexSpace::from_irreps(&set.irreps));
    let [p, q, r, s] = &spaces;
    let [bra, ket] = [[sets[0], sets[1]], [sets[2], sets[3]]]
        .map(|pair| TransformedVectors::new(integrals.factors, pair, &budget, &Threads::serial()).unwrap());
    let at_once = BlockSource::from(integrals.factors)
        .transform(sets, &budget, &Threads::serial())
        .unwrap();
    for (name, tensor, tolerance) in [
        ("exact", compute(integrals.blocks, sets), 2e-12),
        ("vectors", at_once, 1e-11),
        (
            "transformed vectors",
            bra.integrals(&ket, &budget, &Threads::serial()).unwrap(),
            1e-11,
        ),
    ] {
        assert!(tensor.spaces().eq([p, q, &r.inverse(), &s.inverse()]), "{case}, {name}");
        let computed = all_elements(&tensor, sets);
        assert_approx_eq!(abs iter => &computed, &expected, tolerance, "{case}, {name}");
    }
    check_threads(integrals.blocks, integrals.factors, sets, case);
}

#[test]
fn test_axial_orbitals_vs_real_ones() {
    for (atoms, kind) in [
        (CO, ShellKind::Spherical),
        (N2_TILTED, ShellKind::Spherical),
        (N2_TILTED, ShellKind::Cartesian),
    ] {
        let molecule = molecule(atoms, 0, 1);
        let basis = ao_basis(&molecule, CC_PVDZ_HCNO, kind);
        let symmetry = Symmetry::detect(&molecule, &basis);
        let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
        let orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
        let occupied: Vec<usize> = (0..7).collect();
        let CorrelatedOrbitals {
            occupied: o_real,
            empty: v_real,
        } = CorrelatedOrbitals::new(&orbitals, &occupied, &FrozenCore::none()).unwrap();
        let budget = MemoryBudget::unlimited();
        let tensor = EriTensor::compute(&basis, 0.0, &budget).unwrap();
        let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
        let eri = EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
        assert!(!eri.has_real_functions());
        let factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-14, &budget, &Threads::serial()).unwrap();
        let integrals = AxialIntegrals {
            tensor: &tensor,
            blocks: &eri,
            factors: &factors,
        };

        let [o, v] = [&o_real, &v_real].map(AxialOrbitals::new);
        // Not the conjugates of each other, as for open shells with different orbitals for ±m.
        let [o_other, v_other] = [&o, &v].map(AxialOrbitals::with_other_conjugates);
        assert!(o.set.is_self_conjugate() && v.set.is_self_conjugate() && !v_other.set.is_self_conjugate());
        // Without the conjugates of some orbitals.
        let part = v.select(&(v.set.len() / 4..v.set.len() / 2).collect::<Vec<_>>());
        assert!(!part.set.is_self_conjugate());
        let (o_real, v_real) = (&o_real, &v_real);
        for (name, real, sets) in [
            ("(ov|ov)", [o_real, v_real, o_real, v_real], [&o, &v, &o, &v]),
            ("(oo|vv)", [o_real, o_real, v_real, v_real], [&o, &o, &v, &v]),
            ("(vv|ov)", [v_real, v_real, o_real, v_real], [&v, &v, &o, &v]),
            ("other bra", [o_real, v_real, o_real, v_real], [&o_other, &v_other, &o, &v]),
            ("other ket", [o_real, v_real, o_real, v_real], [&o, &v, &o_other, &v_other]),
            (
                "other orbitals",
                [v_real, o_real, o_real, v_real],
                [&v_other, &o, &o, &v_other],
            ),
            ("part in bra", [v_real, o_real, o_real, v_real], [&part, &o, &o, &v]),
            ("part in ket", [v_real, o_real, o_real, v_real], [&v, &o, &o, &part]),
        ] {
            check_axial(&integrals, real, sets, &format!("{atoms:?} {kind:?}, {name}"));
        }
        // The same through the source of the integrals.
        let source = BlockSource::from(&eri);
        let [o_arranged, v_arranged] = [o_real, v_real].map(|set| source.arranged(set));
        let sets = [&o_arranged, &v_arranged, &o_arranged, &v_arranged];
        let expected = compute(&eri, [&o.set, &v.set, &o.set, &v.set]);
        assert_eq!(
            source.transform(sets, &budget, &Threads::serial()).unwrap().as_slice(),
            expected.as_slice()
        );
        let arranged = BlockSource::from(&factors).arranged(v_real);
        assert_eq!(
            (&arranged.irreps, &arranged.coefficients),
            (&v_arranged.irreps, &v_arranged.coefficients)
        );
    }
}

/// Calls `test` with vectors over functions with a definite angular momentum for CO, and with
/// orbitals that have one too, among them the conjugates of all.
fn with_axial_vectors(test: impl FnOnce(&EriFactorBlocks<'_>, &OrbitalSet)) {
    let molecule = molecule(CO, 0, 1);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    let symmetry = Symmetry::detect(&molecule, &basis);
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
    let empty = CorrelatedOrbitals::new(&orbitals, &[], &FrozenCore::none()).unwrap().empty;
    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let factors = EriFactorBlocks::cholesky_axial(&adapted, 1e-8, &MemoryBudget::unlimited(), &Threads::serial()).unwrap();
    test(&factors, &empty.with_equal_pairs());
}

#[test]
fn test_columns_from_axial_vectors() {
    with_axial_vectors(|factors, all| {
        let budget = MemoryBudget::unlimited();
        // The vectors for M and −M are stored once for all orbitals and twice for some of them.
        let part = all.select(&(all.len() / 4..all.len() / 2).collect::<Vec<_>>());
        let [both, some] = [[all, all], [&part, all]]
            .map(|pair| TransformedVectors::new(factors, pair, &budget, &Threads::serial()).unwrap());
        assert!(both.is_self_conjugate() && !some.is_self_conjugate());
        for (name, bra, ket) in [
            ("all", &both, &both),
            ("part in ket", &both, &some),
            ("part in bra", &some, &both),
            ("part", &some, &some),
        ] {
            for (irrep, matrix) in bra.integrals(ket, &budget, &Threads::serial()).unwrap().matrices() {
                let (n_rows, n_columns) = (matrix.nrows(), matrix.ncols());
                for columns in [0..n_columns, 0..1, n_columns / 3..n_columns, 2..2] {
                    let mut computed = vec![f64::NAN; n_rows * columns.len()];
                    bra.write_columns(ket, irrep, columns.clone(), &mut computed, &Threads::serial());
                    let expected = Matrix::from_fn(n_rows, columns.len(), |i, j| matrix[(i, columns.start + j)]);
                    let case = format!("{name}, {irrep:?}, {columns:?}");
                    assert_approx_eq!(abs iter => &computed, expected.as_slice(), 1e-13, "{case}");
                }
            }
        }
    });
}

#[test]
fn test_axial_vectors_in_parts() {
    with_axial_vectors(|factors, all| {
        let source = BlockSource::from(factors);
        let part = all.select(&(0..all.len() / 2).collect::<Vec<_>>());
        for (name, sets) in [
            ("equal pairs", [&part, all, &part, all]),
            ("other pairs", [all, all, &part, all]),
        ] {
            let expected = source
                .transform(sets, &MemoryBudget::unlimited(), &Threads::serial())
                .unwrap();
            let size = 8 * expected.as_slice().len();
            let n_pairs = expected.matrices().map(|(_, matrix)| matrix.nrows() + matrix.ncols());
            let n_pairs = n_pairs.max().unwrap();
            for n_vectors in [1, 7, 40] {
                let budget = MemoryBudget::new(size + 8 * n_vectors * n_pairs);
                let computed = source.transform(sets, &budget, &Threads::serial()).unwrap();
                assert_eq!(budget.used(), size);
                assert_approx_eq!(abs iter => computed.as_slice(), expected.as_slice(), 1e-13, "{name}, {n_vectors}");
            }
            assert!(
                source.transform(sets, &MemoryBudget::new(size), &Threads::serial()).is_err(),
                "{name}"
            );
        }
    });
}

#[test]
fn test_memory_of_axial_vectors() {
    with_axial_vectors(|factors, all| {
        let position = |m| all.irreps.iter().position(|&irrep| irrep == Irrep::axial(m, None)).unwrap();
        let n_vectors = |m| {
            let block = factors.blocks().find(|block| block.irrep == Irrep::axial(m, None));
            block.unwrap().vectors.ncols()
        };
        let sigma = all.select(&[position(0)]);
        let pair = all.select(&[position(1), position(-1)]);
        let one = all.select(&[position(-1)]);
        for (orbitals, size) in [
            ([&sigma, &pair], n_vectors(1)),
            ([&sigma, &one], n_vectors(1)),
            ([&pair, &pair], 2 * n_vectors(0) + n_vectors(2)),
            ([&pair, &one], n_vectors(0) + n_vectors(2)),
        ] {
            let budget = MemoryBudget::new(8 * size);
            let _vectors = TransformedVectors::new(factors, orbitals, &budget, &Threads::serial()).unwrap();
            assert_eq!(budget.used(), 8 * size);
        }
    });
}

#[test]
fn test_memory_of_axial_integrals() {
    // Two orbitals of a pair and one of them, so the half-transformed integrals for M and −M are
    // stored once and twice.
    let molecule = molecule(CO, 0, 1);
    let basis = ao_basis(&molecule, CC_PVDZ_HCNO, ShellKind::Spherical);
    let symmetry = Symmetry::detect(&molecule, &basis);
    let system = ScfSystem::new(&molecule, &basis, &CorePotentials::default(), &symmetry, 1e-8).unwrap();
    let orbitals = Orbitals::of(&system, &system.sap_hamiltonian()).unwrap();
    let empty = CorrelatedOrbitals::new(&orbitals, &[], &FrozenCore::none()).unwrap().empty;
    let empty = empty.with_equal_pairs();
    let position = |m| empty.irreps.iter().position(|&irrep| irrep == Irrep::axial(m, None)).unwrap();
    let budget = MemoryBudget::unlimited();
    let adapted = SymmetryAdaptedBasis::new(&symmetry, &basis);
    let eri = EriBlocks::compute_axial(&adapted, 0.0, &budget, &Threads::serial()).unwrap();
    let n_pairs = |m| {
        let mut triangles = eri
            .triangles()
            .filter(|triangle| product(&eri, triangle) == Irrep::axial(m, None));
        triangles.next().unwrap().n_pairs
    };
    let sigma = empty.select(&[position(0)]);
    let pair = empty.select(&[position(1), position(-1)]);
    let one = empty.select(&[position(-1)]);
    for (ket, size) in [
        ([&sigma, &pair], n_pairs(1)),
        ([&sigma, &one], n_pairs(1)),
        ([&pair, &pair], 2 * n_pairs(0) + n_pairs(2)),
        ([&pair, &one], n_pairs(0) + n_pairs(2)),
    ] {
        assert_eq!(BlockHalfTransformed::size(&eri, ket), size);
        let budget = MemoryBudget::new(8 * size);
        let _half = BlockHalfTransformed::new(&eri, ket, &budget, &Threads::serial()).unwrap();
        assert_eq!(budget.used(), 8 * size);
    }
}

#[test]
#[should_panic(expected = "doesn't have the irrep given for it")]
fn test_irreps_of_other_functions_panic() {
    // Real orbitals with integrals over functions with a definite angular momentum.
    with_orbitals(N2, ShellKind::Spherical, true, |integrals, [o, _]| {
        let budget = MemoryBudget::unlimited();
        let eri = EriBlocks::compute_axial(integrals.blocks.adapted_basis(), 0.0, &budget, &Threads::serial()).unwrap();
        BlockHalfTransformed::new(&eri, [&o, &o], &budget, &Threads::serial()).unwrap();
    });
}
