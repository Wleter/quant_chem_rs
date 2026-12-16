//! Fast evaluation of electron-repulsion integrals over a quartet of shells from precomputed
//! [`ShellPair`]s.
//!
//! With the Hermite expansions `c` of the two pairs (which contain the contraction coefficients),
//! the integrals are, in chemists' notation,
//!
//! ```text
//! (ab|cd) = Σ_{bra, ket primitive pairs} 2π^{5/2} / (p q √(p + q))
//!           Σ_{tuv} c^{ab}_{tuv} Σ_{τνφ} (−1)^{τ+ν+φ} c^{cd}_{τνφ} R_{t+τ, u+ν, v+φ}(α, P − Q),
//! ```
//!
//! with the reduced exponent `α = p q / (p + q)` and the Hermite Coulomb integrals `R_{tuv}` (see
//! the `hermite` module and Helgaker, Jørgensen, Olsen, *Molecular Electronic-Structure Theory*
//! (2000), chapter 9). For each bra primitive pair, the sums over the ket's Hermite indices and
//! primitives are done first, for all `tuv` of the bra, and the bra's expansion is applied once to
//! the result.

use std::f64::consts::PI;

use crate::boys::BoysTable;
use crate::hermite::{
    CompactHermiteCoulomb,
    hermite_components,
    hermite_index,
    n_hermite,
};
use crate::shell_pair::ShellPair;

/// Evaluates shell quartets, keeping its tables and scratch buffers between calls.
#[derive(Debug)]
pub(crate) struct EriKernel {
    boys_table: BoysTable,
    /// Number of Hermite indices of the pair with the largest angular momentum.
    max_n_hermite: usize,
    /// [`hermite_index`] of the sum of two index triples, at `i max_n_hermite + j`.
    sum_indices: Vec<usize>,
    /// `(−1)^{t+u+v}` for each Hermite index.
    signs: Vec<f64>,
    /// `F_0(T), F_1(T), …` for one primitive quartet.
    boys: Vec<f64>,
    coulomb: CompactHermiteCoulomb,
    /// `(−1)^{τ+ν+φ} R_{t+τ,u+ν,v+φ}`, one row per ket index `τνφ`, one column per bra index
    /// `tuv`.
    hermite_block: Vec<f64>,
    /// The ket sums for one bra primitive pair, one row per ket function pair, one column per
    /// `tuv`.
    ket_sums: Vec<f64>,
    /// Transpose of `ket_sums`.
    ket_sums_transposed: Vec<f64>,
    /// The result, one row per bra function pair, one column per ket function pair.
    block: Vec<f64>,
}

impl EriKernel {
    /// Creates a kernel for shell pairs with [`ShellPair::l`] up to `max_pair_l`.
    pub(crate) fn new(max_pair_l: usize) -> Self {
        let triples: Vec<[usize; 3]> = hermite_components(max_pair_l).collect();
        let sum_indices = triples
            .iter()
            .flat_map(|x| triples.iter().map(|y| hermite_index(std::array::from_fn(|k| x[k] + y[k]))))
            .collect();
        let signs = triples
            .iter()
            .map(|tuv| {
                if tuv.iter().sum::<usize>().is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        Self {
            boys_table: BoysTable::new(2 * max_pair_l),
            max_n_hermite: triples.len(),
            sum_indices,
            signs,
            boys: Vec::new(),
            coulomb: CompactHermiteCoulomb::new(2 * max_pair_l),
            hermite_block: Vec::new(),
            ket_sums: Vec::new(),
            ket_sums_transposed: Vec::new(),
            block: Vec::new(),
        }
    }

    /// Returns the integrals `(ab|cd)` of the pairs `bra = ab` and `ket = cd`, row-major over the
    /// functions of `a`, `b`, `c`, `d` (the index of `d` runs fastest).
    ///
    /// The result doesn't depend on which pair is the bra (up to the order of the elements), but
    /// the time does, see [`quartet_cost`].
    pub(crate) fn compute(&mut self, bra: &ShellPair, ket: &ShellPair) -> &[f64] {
        let order = bra.l() + ket.l();
        let (n_bra, n_ket) = (bra.n_functions(), ket.n_functions());
        let (bra_hermite, ket_hermite) = (n_hermite(bra.l()), n_hermite(ket.l()));
        reset(&mut self.block, n_bra * n_ket);
        reset(&mut self.boys, order + 1);
        reset(&mut self.hermite_block, ket_hermite * bra_hermite);
        reset(&mut self.ket_sums_transposed, bra_hermite * n_ket);

        for (bra_index, bra_primitive) in bra.primitives().iter().enumerate() {
            reset(&mut self.ket_sums, n_ket * bra_hermite);
            for (ket_index, ket_primitive) in ket.primitives().iter().enumerate() {
                let (p, q) = (bra_primitive.exponent, ket_primitive.exponent);
                let inverse_sum = 1.0 / (p + q);
                let reduced = p * q * inverse_sum;
                let pq: [f64; 3] = std::array::from_fn(|k| bra_primitive.center[k] - ket_primitive.center[k]);
                let distance_squared: f64 = pq.iter().map(|x| x * x).sum();
                self.boys_table.evaluate(reduced * distance_squared, &mut self.boys);
                let prefactor = two_pi_to_five_halves() * inverse_sum.sqrt() / (p * q);
                let r = self.coulomb.compute(reduced, pq, prefactor, &self.boys);

                let rows = self.hermite_block.chunks_exact_mut(bra_hermite);
                let index_rows = self.sum_indices.chunks_exact(self.max_n_hermite);
                for ((row, indices), &sign) in rows.zip(index_rows).zip(&self.signs) {
                    for (value, &index) in row.iter_mut().zip(indices) {
                        *value = sign * r[index];
                    }
                }
                for (sums, expansion) in self.ket_sums.chunks_exact_mut(bra_hermite).zip(ket.expansions(ket_index)) {
                    for term in expansion {
                        let row = &self.hermite_block[term.index * bra_hermite..][..bra_hermite];
                        add_scaled(sums, term.coefficient, row);
                    }
                }
            }

            for (f, sums) in self.ket_sums.chunks_exact(bra_hermite).enumerate() {
                for (h, &value) in sums.iter().enumerate() {
                    self.ket_sums_transposed[h * n_ket + f] = value;
                }
            }
            for (values, expansion) in self.block.chunks_exact_mut(n_ket).zip(bra.expansions(bra_index)) {
                for term in expansion {
                    let row = &self.ket_sums_transposed[term.index * n_ket..][..n_ket];
                    add_scaled(values, term.coefficient, row);
                }
            }
        }
        &self.block
    }
}

/// Returns the approximate number of multiplications in the contractions of
/// [`EriKernel::compute`]`(bra, ket)`, to choose the cheaper of the two orders of a quartet.
pub(crate) fn quartet_cost(bra: &ShellPair, ket: &ShellPair) -> usize {
    // The ket expansions are applied for every bra primitive, the bra expansions once.
    bra.primitives().len() * ket.n_terms() * n_hermite(bra.l()) + bra.n_terms() * ket.n_functions()
}

/// Returns `2 π^{5/2}`.
fn two_pi_to_five_halves() -> f64 {
    2.0 * PI * PI * PI.sqrt()
}

/// Makes `buffer` hold `len` zeros, without allocating if it has been that long before.
fn reset(buffer: &mut Vec<f64>, len: usize) {
    buffer.clear();
    buffer.resize(len, 0.0);
}

/// Adds `factor · source` to `target`.
fn add_scaled(target: &mut [f64], factor: f64, source: &[f64]) {
    for (t, s) in target.iter_mut().zip(source) {
        *t += factor * s;
    }
}

#[cfg(test)]
mod tests {
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::shell_group::ShellGroup;
    use crate::two_electron::{
        electron_repulsion_quartet,
        mixed_shells,
    };
    use crate::{
        Shell,
        ShellKind,
    };

    /// Absolute tolerance against the reference kernel. The largest deviation is 8.9e-16.
    const TOLERANCE: f64 = 5e-15;

    fn shell_pair(a: &Shell, b: &Shell) -> ShellPair {
        ShellPair::new(&ShellGroup::new(a), &ShellGroup::new(b))
    }

    #[test]
    fn test_vs_reference_kernel() {
        // Pairs with every sum of angular momenta from 0 to 8, on one and on two centres, both
        // kinds mixed. One kernel evaluates all quartets, so buffers are reused with growing
        // and shrinking sizes.
        let shells = mixed_shells([0.0; 3]);
        let pairs = [
            [0, 0],
            [7, 0],
            [0, 9],
            [1, 5],
            [0, 2],
            [8, 1],
            [2, 8],
            [4, 9],
            [3, 6],
            [6, 4],
            [4, 4],
        ];
        let mut kernel = EriKernel::new(8);
        for [a, b] in pairs {
            for [c, d] in pairs {
                // The reference kernel is slow for high angular momenta.
                if [a, b, c, d].iter().map(|&i| shells[i].l()).sum::<usize>() > 10 {
                    continue;
                }
                let bra = shell_pair(&shells[a], &shells[b]);
                let ket = shell_pair(&shells[c], &shells[d]);
                let expected = electron_repulsion_quartet([a, b, c, d].map(|i| &shells[i]));
                assert_approx_eq!(abs iter => kernel.compute(&bra, &ket), expected, TOLERANCE, "({a} {b}|{c} {d})");
            }
        }
    }

    #[test]
    fn test_different_contraction_lengths() {
        let shell = |center, l, exponents: &[f64]| {
            let coefficients = vec![0.6; exponents.len()];
            Shell::new(center, l, ShellKind::Spherical, exponents.to_vec(), coefficients).unwrap()
        };
        let shells = [
            shell([0.0, 0.3, -0.1], 0, &[3.1, 0.8, 0.2]),
            shell([0.9, -0.4, 0.2], 1, &[1.2]),
            shell([-0.5, 0.7, 1.1], 2, &[0.9, 0.4]),
            shell([0.2, 1.0, -0.8], 1, &[5.0, 1.5, 0.6, 0.15]),
        ];
        let bra = shell_pair(&shells[0], &shells[1]);
        let ket = shell_pair(&shells[2], &shells[3]);
        let mut kernel = EriKernel::new(3);
        let expected = electron_repulsion_quartet(shells.each_ref());
        assert_approx_eq!(abs iter => kernel.compute(&bra, &ket), expected, TOLERANCE);

        // Exchanging bra and ket transposes the block.
        let exchanged = kernel.compute(&ket, &bra).to_vec();
        for (x, &value) in exchanged.iter().enumerate() {
            let (row, column) = (x / bra.n_functions(), x % bra.n_functions());
            let original = expected[column * ket.n_functions() + row];
            assert_approx_eq!(abs => value, original, TOLERANCE, "({row}, {column})");
        }
    }
}
