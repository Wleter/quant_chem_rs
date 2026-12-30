//! Density fitting of products of symmetry-adapted functions with symmetry-adapted auxiliary
//! functions, for each product of irreps separately.

use qc_matrix::{
    EigenError,
    Matrix,
};
use qc_symmetry::{
    Irrep,
    SymmetryAdaptedBasis,
};
use qc_utils::memory::MemoryBudget;

use super::{
    ShellPairs,
    Vectors,
};
use crate::EriTensor;
use crate::eri_factors::density_fitting::{
    AuxiliaryIntegrals,
    DensityFittingError,
    PURPOSE,
    inverse_square_root,
};
use crate::symmetry_pairs::{
    FunctionKind,
    FunctionPairs,
    adapted_groups,
    functions_by_irrep,
};

/// Number of function pairs after which no further shell pair is added to a batch.
///
/// The matrix products need some rows to be fast, and the memory of a batch is not in the budget.
const BATCH_ROWS: usize = 256;

/// Returns the vectors `L = B W` for each product of irreps, over the pairs with this product, with
/// `B_pq,Q = (pq|Q)` for the functions `Q` of `auxiliary` with this irrep and `W Wᵀ = V⁻¹` for
/// `V_PQ = (P|Q)` between them.
///
/// Functions of the given `kind` with an angular momentum `M > 0` stand for the real parts of
/// complex products (see [`PairMap`](crate::symmetry_pairs::PairMap)), and the `Q` for them are the
/// real auxiliary functions that go as `cos(Mφ)`. The integrals of those with `sin(Mφ)` vanish.
///
/// Shell pairs are neglected as in [`EriFactors::density_fitting`](crate::EriFactors), which is as
/// harmless for adapted functions: the fitted product is a projection here too.
pub(super) fn fit(
    kind: FunctionKind,
    adapted: &SymmetryAdaptedBasis<'_>,
    pairs: &FunctionPairs,
    shell_pairs: &ShellPairs,
    auxiliary: &SymmetryAdaptedBasis<'_>,
    budget: &MemoryBudget,
) -> Result<Vec<Vectors>, DensityFittingError> {
    let mut integrals = AuxiliaryIntegrals::from_groups(adapted.basis(), &adapted_groups(auxiliary));
    let blocks = auxiliary_blocks(kind, auxiliary, &pairs.products, &integrals.metric())?;
    let mut vectors = Vec::with_capacity(blocks.len());
    for (&n_pairs, block) in pairs.n_pairs.iter().zip(&blocks) {
        let len = n_pairs.saturating_mul(block.transformation.ncols());
        vectors.push(budget.filled_vec(len, 0.0, PURPOSE)?);
    }

    let ShellPairs { screened, maps, sets } = shell_pairs;
    let shell_pairs = screened.pairs();
    let largest = shell_pairs.iter().map(|pair| pair.bound()).fold(0.0, f64::max);
    let n_auxiliary = auxiliary.basis().n_functions();
    // The integrals of one shell pair, a row for each product of its functions.
    let mut products = Vec::new();
    // The row of each pair of adapted functions in the batch.
    let mut rows: Vec<Vec<usize>> = pairs.n_pairs.iter().map(|&n| vec![0; n]).collect();
    let mut remaining = sets.as_slice();
    while !remaining.is_empty() {
        let mut targets: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
        let mut n_sets = 0;
        for set in remaining {
            if targets.iter().map(Vec::len).sum::<usize>() >= BATCH_ROWS {
                break;
            }
            targets.iter_mut().zip(&set.targets).for_each(|(all, new)| all.extend(new));
            n_sets += 1;
        }
        for (rows, targets) in rows.iter_mut().zip(&targets) {
            targets.iter().enumerate().for_each(|(row, &pq)| rows[pq] = row);
        }

        // The transposed `B`, so that the integrals of a pair are next to each other.
        let mut transposed: Vec<Matrix> = blocks
            .iter()
            .zip(&targets)
            .map(|(block, targets)| Matrix::zeros(block.transformation.nrows(), targets.len()))
            .collect();
        let (batch, rest) = remaining.split_at(n_sets);
        remaining = rest;
        for &(index, count) in batch.iter().flat_map(|set| &set.representatives) {
            let pair = &shell_pairs[index];
            if pair.bound() * largest < EriTensor::DEFAULT_SCREENING_THRESHOLD {
                continue;
            }
            products.resize(pair.n_functions() * n_auxiliary, 0.0);
            integrals.for_each(pair.shell_pair(), |position, q, value| {
                products[position * n_auxiliary + q] = value;
            });
            for (product, block) in blocks.iter().enumerate() {
                let transposed = &mut transposed[product];
                let n = transposed.nrows();
                for entry in &maps[index].entries[product] {
                    let source = &products[entry.source * n_auxiliary..][..n_auxiliary];
                    let target = &mut transposed.as_mut_slice()[rows[product][entry.target] * n..][..n];
                    for &(function, p, factor) in &block.contributions {
                        target[p] += count * entry.factor * factor * source[function];
                    }
                }
            }
        }
        for (product, block) in blocks.iter().enumerate() {
            let targets = &targets[product];
            if targets.is_empty() {
                continue;
            }
            let new = transposed[product].transpose() * &block.transformation;
            let vectors = vectors[product].0.chunks_exact_mut(pairs.n_pairs[product]);
            for (vector, column) in vectors.zip(new.as_slice().chunks_exact(targets.len())) {
                targets.iter().zip(column).for_each(|(&pq, &value)| vector[pq] = value);
            }
        }
    }
    Ok(vectors)
}

/// The auxiliary functions of one irrep.
#[derive(Debug)]
struct AuxiliaryBlock {
    /// The functions of the shells that they contain, each with the index of the adapted function
    /// within the irrep and its factor in it.
    contributions: Vec<(usize, usize, f64)>,
    /// `W` with `W Wᵀ = V⁻¹`.
    transformation: Matrix,
}

/// Returns the functions of `auxiliary` in the places of those of `kind` with each of the `irreps`,
/// for the matrix `metric` of `(P|Q)` over the functions of the shells.
///
/// The integrals of other auxiliary functions with products of the `irreps` vanish.
fn auxiliary_blocks(
    kind: FunctionKind,
    auxiliary: &SymmetryAdaptedBasis<'_>,
    irreps: &[Irrep],
    metric: &Matrix,
) -> Result<Vec<AuxiliaryBlock>, EigenError> {
    let (members, positions) = functions_by_irrep(auxiliary, kind);
    let block = |&irrep: &Irrep| {
        let index = members.iter().position(|&(other, _)| other == irrep);
        let n = index.map_or(0, |index| members[index].1.len());
        let mut contributions = Vec::new();
        for function in 0..metric.nrows() {
            for &(adapted, factor) in auxiliary.contributions(function) {
                let [block, p] = positions[adapted];
                if Some(block) == index {
                    contributions.push((function, p, factor));
                }
            }
        }
        let mut adapted_metric = Matrix::zeros(n, n);
        for &(i, p, factor_p) in &contributions {
            for &(j, q, factor_q) in &contributions {
                adapted_metric[(p, q)] += factor_p * factor_q * metric[(i, j)];
            }
        }
        Ok(AuxiliaryBlock {
            contributions,
            transformation: inverse_square_root(&adapted_metric)?,
        })
    };
    irreps.iter().map(block).collect()
}
