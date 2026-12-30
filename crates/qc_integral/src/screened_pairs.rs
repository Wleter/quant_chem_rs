//! All pairs of shell groups of a basis, prepared for the evaluation of electron-repulsion
//! integrals.

use std::ops::Range;

use qc_shell::{
    AoBasis,
    function_offsets,
};

use crate::eri_kernel::{
    EriKernel,
    quartet_cost,
};
use crate::shell_group::ShellGroup;
use crate::shell_pair::ShellPair;

/// A pair of shell groups `a ≥ b` without its negligible primitives.
#[derive(Debug)]
pub(crate) struct ScreenedPair {
    pair: ShellPair,
    bound: f64,
    functions: [Range<usize>; 2],
}

impl ScreenedPair {
    /// Returns the Schwarz bound `Q_ab = max √(μν|μν)` over the function pairs `μν`, with all
    /// primitives.
    pub(crate) fn bound(&self) -> f64 {
        self.bound
    }

    /// Returns the products of the functions, without the negligible primitives.
    pub(crate) fn shell_pair(&self) -> &ShellPair {
        &self.pair
    }

    /// Returns the functions of `a` and of `b`, as ranges of basis-function indices.
    pub(crate) fn functions(&self) -> &[Range<usize>; 2] {
        &self.functions
    }

    /// Returns the number of function pairs, all `n_a n_b` of them.
    pub(crate) fn n_functions(&self) -> usize {
        self.pair.n_functions()
    }
}

/// Every pair of shell groups of a basis, in the order of the pair index `a(a + 1)/2 + b`, and
/// the kernel for the integrals between them.
#[derive(Debug)]
pub(crate) struct ScreenedPairs {
    kernel: EriKernel,
    pairs: Vec<ScreenedPair>,
}

impl ScreenedPairs {
    /// Prepares the pairs of `basis`, see [`from_groups`](Self::from_groups).
    pub(crate) fn new(basis: &AoBasis, primitive_threshold: f64) -> Self {
        Self::from_groups(&ShellGroup::split(basis.shells()), primitive_threshold)
    }

    /// Prepares the pairs of `groups`, whose functions are numbered one group after the other.
    ///
    /// The smallest primitive pairs of each are left out, as many as possible with the sum of their
    /// Schwarz bounds staying below `primitive_threshold`. An integral between two pairs with the
    /// bounds `Q` and `Q'` changes by less than `primitive_threshold · (Q + Q')`, up to a
    /// negligible second-order term. A threshold of 0 keeps all primitives.
    pub(crate) fn from_groups(groups: &[ShellGroup], primitive_threshold: f64) -> Self {
        let offsets = function_offsets(groups.iter().map(ShellGroup::n_functions));
        let functions = |g: usize| offsets[g]..offsets[g] + groups[g].n_functions();

        let max_l = groups.iter().map(ShellGroup::l).max().unwrap_or(0);
        let mut kernel = EriKernel::new(2 * max_l);
        let pairs = (0..groups.len())
            .flat_map(|a| (0..=a).map(move |b| [a, b]))
            .map(|[a, b]| {
                let pair = ShellPair::new(&groups[a], &groups[b]);
                ScreenedPair {
                    bound: schwarz_bound(&mut kernel, &pair),
                    pair: drop_negligible_primitives(&mut kernel, pair, primitive_threshold),
                    functions: [functions(a), functions(b)],
                }
            })
            .collect();
        Self { kernel, pairs }
    }

    /// Returns the pairs.
    pub(crate) fn pairs(&self) -> &[ScreenedPair] {
        &self.pairs
    }

    /// Computes the integrals between all pairs of pairs that are `selected` and whose product of
    /// Schwarz bounds is not below `threshold`.
    ///
    /// `store` is called once for each unordered pair of them, with the indices of the bra and of
    /// the ket, in the order that is cheaper to compute, and the [`integrals`](Self::integrals).
    /// `selected` gets the two indices in any order.
    pub(crate) fn for_each_quartet(
        &mut self,
        threshold: f64,
        selected: impl Fn([usize; 2]) -> bool,
        mut store: impl FnMut([usize; 2], &[f64]),
    ) {
        for first in 0..self.pairs.len() {
            for second in 0..=first {
                if self.pairs[first].bound * self.pairs[second].bound < threshold || !selected([first, second]) {
                    continue;
                }
                let (bra, ket) = if self.is_exchange_cheaper(first, second) {
                    (second, first)
                } else {
                    (first, second)
                };
                store([bra, ket], self.integrals(bra, ket));
            }
        }
    }

    /// Returns whether [`integrals`](Self::integrals) is cheaper for `(second, first)` than for
    /// `(first, second)`.
    pub(crate) fn is_exchange_cheaper(&self, first: usize, second: usize) -> bool {
        let [x, y] = [first, second].map(|index| &self.pairs[index].pair);
        quartet_cost(y, x) < quartet_cost(x, y)
    }

    /// Returns the integrals `(ab|cd)` between the pairs with the indices `bra` and `ket`,
    /// row-major with a row for each function pair of `ab` and a column for each one of `cd`.
    /// Within a pair, the functions of the second group run fastest.
    ///
    /// The values don't depend on which pair is the bra, but the time does, see
    /// [`is_exchange_cheaper`](Self::is_exchange_cheaper).
    pub(crate) fn integrals(&mut self, bra: usize, ket: usize) -> &[f64] {
        self.kernel.compute(&self.pairs[bra].pair, &self.pairs[ket].pair)
    }
}

/// Returns `Q_ab = max √(μν|μν)` over the function pairs `μν` of `pair`.
fn schwarz_bound(kernel: &mut EriKernel, pair: &ShellPair) -> f64 {
    let block = kernel.compute(pair, pair);
    // The elements (μν|μν) are the diagonal of the block.
    let diagonal = block.iter().step_by(pair.n_functions() + 1);
    diagonal.copied().fold(0.0, f64::max).sqrt()
}

/// Returns `pair` without its smallest primitive pairs, as many as possible with the sum of their
/// Schwarz bounds staying below `threshold`.
///
/// `√(μν|μν)` is a norm of the density `φ_μ φ_ν`, so by the triangle inequality the removed part of
/// each density has a norm below `threshold`, and an integral with a second density of norm `Q`
/// changes by less than `threshold · Q`. A threshold of 0 keeps every primitive pair.
fn drop_negligible_primitives(kernel: &mut EriKernel, pair: ShellPair, threshold: f64) -> ShellPair {
    if threshold == 0.0 {
        return pair;
    }
    let mut bounds: Vec<(usize, f64)> = (0..pair.primitives().len())
        .map(|index| (index, schwarz_bound(kernel, &pair.restricted_to(|i| i == index))))
        .collect();
    bounds.sort_by(|x, y| x.1.total_cmp(&y.1));

    let mut keep = vec![true; bounds.len()];
    let mut dropped = 0.0;
    for (index, bound) in bounds {
        dropped += bound;
        if dropped >= threshold {
            break;
        }
        keep[index] = false;
    }
    if keep.iter().all(|&keep| keep) {
        pair
    } else {
        pair.restricted_to(|index| keep[index])
    }
}

#[cfg(test)]
mod tests {
    use qc_shell::{
        Shell,
        ShellKind,
    };

    use super::*;

    #[test]
    fn test_drop_negligible_primitives() {
        // Contracted s functions 6 bohr apart. The bounds are dominated by exp(−αβ/p R²): e⁻³⁶⁰ for
        // the exponents (20, 20), e⁻⁶⁵ = 3e-29 for (20, 2) and (2, 20), e⁻³⁶ = 2e-16 for (2, 2),
        // and at least e⁻⁷ = 8e-4 for the five pairs with an exponent of 0.2.
        let shell = |x: f64| {
            let (exponents, coefficients) = (vec![20.0, 2.0, 0.2], vec![0.2, 0.5, 0.5]);
            Shell::new([x, 0.0, 0.0], 0, ShellKind::Spherical, exponents, coefficients).unwrap()
        };
        let [a, b] = [0.0, 6.0].map(|x| ShellGroup::new(&shell(x)));
        let mut kernel = EriKernel::new(0);
        let full = || ShellPair::new(&a, &b);
        for (threshold, n_kept) in [(0.0, 9), (1e-22, 6), (1e-12, 5), (1e-6, 5), (1e3, 0)] {
            let reduced = drop_negligible_primitives(&mut kernel, full(), threshold);
            assert_eq!(reduced.primitives().len(), n_kept, "threshold {threshold:e}");
            // ‖ρ − ρ'‖ < threshold for the full density ρ and the reduced one ρ', so the norms
            // √(ρ|ρ) and √(ρ'|ρ') differ by less.
            let change = schwarz_bound(&mut kernel, &full()) - schwarz_bound(&mut kernel, &reduced);
            assert!(change.abs() < threshold + 1e-15, "threshold {threshold:e}: {change:e}");
        }
    }
}
