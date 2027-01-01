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
//!
//! The ket primitives are taken in batches (see [`PrimitiveBatches`]): everything from the Boys
//! function to the ket sums is computed for the `W` primitives of a batch at once, one in each
//! "lane" of the arrays `[f64; W]`, and the lanes are added up at the end. A primitive that is left
//! over is evaluated alone.
//!
//! [`PrimitiveBatches`]: crate::primitive_batches::PrimitiveBatches

use std::f64::consts::PI;
use std::sync::Arc;

use crate::boys::BoysTable;
use crate::hermite::{
    CompactHermiteCoulomb,
    hermite_components,
    hermite_index,
    hermite_signs,
    multiply_add,
    n_hermite,
};
use crate::primitive_batches::MAX_BATCH_WIDTH;
use crate::shell_pair::{
    PrimitivePair,
    ShellPair,
};

/// Evaluates shell quartets, keeping its tables and scratch buffers between calls.
///
/// Each thread needs its own, and a clone takes less time than a new one.
#[derive(Clone, Debug)]
pub(crate) struct EriKernel {
    integrals: QuartetIntegrals,
    /// Number of Hermite indices of the pair with the largest angular momentum.
    max_n_hermite: usize,
    /// [`hermite_index`] of the sum of two index triples, at `i max_n_hermite + j`.
    sum_indices: Vec<usize>,
    /// `(−1)^{t+u+v}` for each Hermite index.
    signs: Vec<f64>,
    /// `(−1)^{τ+ν+φ} R_{t+τ,u+ν,v+φ}` of a single ket primitive, one row per ket index `τνφ`, one
    /// column per bra index `tuv`.
    hermite_block: Vec<f64>,
    /// The ket sums for one bra primitive pair, one row per ket function pair, one column per
    /// `tuv`.
    ket_sums: Vec<f64>,
    /// The part of `ket_sums` from the batches, with a separate sum for each lane.
    lane_sums: Vec<f64>,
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
        Self {
            integrals: QuartetIntegrals {
                boys_table: Arc::new(BoysTable::new(2 * max_pair_l)),
                boys: Vec::new(),
                coulomb: CompactHermiteCoulomb::new(2 * max_pair_l, MAX_BATCH_WIDTH),
            },
            max_n_hermite: triples.len(),
            sum_indices,
            signs: hermite_signs(max_pair_l),
            hermite_block: Vec::new(),
            ket_sums: Vec::new(),
            lane_sums: Vec::new(),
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
        let (n_bra, n_ket) = (bra.n_functions(), ket.n_functions());
        let bra_hermite = n_hermite(bra.l());
        reset(&mut self.block, n_bra * n_ket);
        reset(&mut self.ket_sums_transposed, bra_hermite * n_ket);

        for (bra_index, bra_primitive) in bra.primitives().iter().enumerate() {
            reset(&mut self.ket_sums, n_ket * bra_hermite);
            if ket.batches().len() > 0 {
                match ket.batches().width() {
                    2 => self.add_batches::<2>(bra_primitive, bra.l(), ket),
                    4 => self.add_batches::<4>(bra_primitive, bra.l(), ket),
                    MAX_BATCH_WIDTH => self.add_batches::<MAX_BATCH_WIDTH>(bra_primitive, bra.l(), ket),
                    width => unreachable!("no kernel for batches of {width}"),
                }
            }
            for ket_index in ket.batches().n_primitives()..ket.primitives().len() {
                self.add_primitive(bra_primitive, bra.l(), ket, ket_index);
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

    /// Adds the contributions of the ket batches, `W` primitives each, to `ket_sums`, for a bra
    /// primitive pair with angular momentum `bra_l`.
    fn add_batches<const W: usize>(&mut self, bra: &PrimitivePair, bra_l: usize, ket: &ShellPair) {
        let bra_hermite = n_hermite(bra_l);
        reset(&mut self.lane_sums, self.ket_sums.len() * W);
        let (lane_sums, _) = self.lane_sums.as_chunks_mut::<W>();

        for batch in 0..ket.batches().len() {
            let (exponents, centers) = ket.batches().primitives::<W>(batch);
            let r = self.integrals.compute(bra, exponents, centers, bra_l + ket.l());
            let sums = lane_sums.chunks_exact_mut(bra_hermite);
            for (sums, (indices, coefficients)) in sums.zip(ket.batches().expansions::<W>(batch)) {
                let (blocks, rest) = sums.as_chunks_mut::<ROW_BLOCK>();
                let mut index_rows = self.sum_indices.as_slice();
                for block in blocks {
                    add_terms(block, index_rows, self.max_n_hermite, r, indices, coefficients);
                    index_rows = &index_rows[ROW_BLOCK * self.max_n_hermite..];
                }
                for sum in rest {
                    add_terms(
                        std::array::from_mut(sum),
                        index_rows,
                        self.max_n_hermite,
                        r,
                        indices,
                        coefficients,
                    );
                    index_rows = &index_rows[self.max_n_hermite..];
                }
            }
        }
        for (sum, lanes) in self.ket_sums.iter_mut().zip(lane_sums) {
            *sum += lanes.iter().sum::<f64>();
        }
    }

    /// Adds the contribution of the single ket primitive with index `ket_index` to `ket_sums`, for
    /// a bra primitive pair with angular momentum `bra_l`.
    ///
    /// Without lanes, the contraction is vectorised over the Hermite indices of the bra.
    fn add_primitive(&mut self, bra: &PrimitivePair, bra_l: usize, ket: &ShellPair, ket_index: usize) {
        let (bra_hermite, ket_hermite) = (n_hermite(bra_l), n_hermite(ket.l()));
        let PrimitivePair { exponent, center } = ket.primitives()[ket_index];
        let centers = center.map(|x| [x]);
        let r = self.integrals.compute(bra, &[exponent], centers.each_ref(), bra_l + ket.l());

        self.hermite_block.resize(ket_hermite * bra_hermite, 0.0);
        let rows = self.hermite_block.chunks_exact_mut(bra_hermite);
        let index_rows = self.sum_indices.chunks_exact(self.max_n_hermite);
        for ((row, indices), &sign) in rows.zip(index_rows).zip(&self.signs) {
            for (value, &index) in row.iter_mut().zip(indices) {
                *value = sign * r[index][0];
            }
        }
        for (sums, expansion) in self.ket_sums.chunks_exact_mut(bra_hermite).zip(ket.expansions(ket_index)) {
            for term in expansion {
                let row = &self.hermite_block[term.index * bra_hermite..][..bra_hermite];
                add_scaled(sums, term.coefficient, row);
            }
        }
    }
}

/// Evaluates the Hermite Coulomb integrals of primitive quartets, keeping tables and buffers.
#[derive(Clone, Debug)]
struct QuartetIntegrals {
    /// Shared by clones, since it is large and only read.
    boys_table: Arc<BoysTable>,
    /// `F_0(T), F_1(T), …`, the lanes of one order next to each other.
    boys: Vec<f64>,
    coulomb: CompactHermiteCoulomb,
}

impl QuartetIntegrals {
    /// Returns `2π^{5/2} / (p q √(p + q)) R_{tuv}(α, P − Q)` for `t + u + v ≤ order`, for one bra
    /// primitive pair and `W` ket primitive pairs with the given exponents `q` and centres `Q`.
    fn compute<const W: usize>(
        &mut self,
        bra: &PrimitivePair,
        q: &[f64; W],
        centers: [&[f64; W]; 3],
        order: usize,
    ) -> &[[f64; W]] {
        let p = bra.exponent;
        let pq: [[f64; W]; 3] = std::array::from_fn(|k| centers[k].map(|x| bra.center[k] - x));
        let inverse_sum = q.map(|q| 1.0 / (p + q));
        let reduced: [f64; W] = std::array::from_fn(|lane| p * q[lane] * inverse_sum[lane]);
        let prefactor: [f64; W] =
            std::array::from_fn(|lane| two_pi_to_five_halves() * inverse_sum[lane].sqrt() / (p * q[lane]));
        let t: [f64; W] = std::array::from_fn(|lane| {
            let distance_squared = pq[0][lane].powi(2) + pq[1][lane].powi(2) + pq[2][lane].powi(2);
            reduced[lane] * distance_squared
        });

        self.boys.resize((order + 1) * W, 0.0);
        let (boys, _) = self.boys.as_chunks_mut::<W>();
        self.boys_table.evaluate_batch(&t, boys);
        self.coulomb.compute(&reduced, &pq, &prefactor, boys)
    }
}

/// Number of bra Hermite indices whose ket sums are computed together. A sum is a chain of
/// dependent additions, so a single one would leave the processor waiting for each result.
const ROW_BLOCK: usize = 4;

/// Adds `Σ_k coefficients[k] · r[index of tuv + indices[k]]` to the sum of each of the `N` bra
/// indices `tuv` whose rows of [`EriKernel::sum_indices`], `row_len` elements each, are the first
/// ones of `index_rows`.
#[inline(always)]
fn add_terms<const N: usize, const W: usize>(
    sums: &mut [[f64; W]; N],
    index_rows: &[usize],
    row_len: usize,
    r: &[[f64; W]],
    indices: &[usize],
    coefficients: &[[f64; W]],
) {
    let rows: [&[usize]; N] = std::array::from_fn(|row| &index_rows[row * row_len..][..row_len]);
    let mut lanes = *sums;
    for (&index, coefficient) in indices.iter().zip(coefficients) {
        for (lanes, row) in lanes.iter_mut().zip(rows) {
            let r = &r[row[index]];
            for lane in 0..W {
                lanes[lane] = multiply_add(coefficient[lane], r[lane], lanes[lane]);
            }
        }
    }
    *sums = lanes;
}

/// Returns the approximate number of vector operations of [`EriKernel::compute`]`(bra, ket)`, to
/// choose the cheaper of the two orders of a quartet.
pub(crate) fn quartet_cost(bra: &ShellPair, ket: &ShellPair) -> usize {
    let batches = ket.batches();
    let bra_hermite = n_hermite(bra.l());
    // Level `n` of the recurrence has `n_hermite(order − n)` integrals.
    let recurrence: usize = (0..=bra.l() + ket.l()).map(n_hermite).sum();
    let mut ket_sums = batches.len() * recurrence + batches.n_terms() * bra_hermite;
    for ket_index in batches.n_primitives()..ket.primitives().len() {
        let n_terms: usize = ket.expansions(ket_index).map(<[_]>::len).sum();
        let copy = n_hermite(ket.l()) * bra_hermite;
        ket_sums += recurrence + copy + n_terms * bra_hermite.div_ceil(MAX_BATCH_WIDTH);
    }
    // The ket sums are needed for every bra primitive, the bra expansions are applied once.
    bra.primitives().len() * ket_sums + bra.n_terms() * ket.n_functions().div_ceil(MAX_BATCH_WIDTH)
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
    use qc_shell::{
        Shell,
        ShellKind,
    };
    use qc_utils::assert_approx_eq;

    use super::*;
    use crate::shell_group::ShellGroup;
    use crate::two_electron::{
        electron_repulsion_quartet,
        mixed_shells,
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
            shell([-0.3, -0.6, 0.4], 1, &[2.2, 0.7, 0.3]),
            shell([0.5, 0.1, 0.9], 0, &[4.0, 1.4, 0.7, 0.4, 0.2]),
        ];
        let mut kernel = EriKernel::new(3);
        // The numbers of ket primitives cover each batch width, filled and padded batches, several
        // batches, and a single primitive left over or alone.
        for (c, d, n_primitives) in [
            (1, 1, 1),
            (2, 1, 2),
            (0, 1, 3),
            (3, 1, 4),
            (5, 1, 5),
            (0, 2, 6),
            (2, 3, 8),
            (0, 4, 9),
            (0, 3, 12),
            (5, 4, 15),
        ] {
            let ket = shell_pair(&shells[c], &shells[d]);
            assert_eq!(ket.primitives().len(), n_primitives);
            for (a, b) in [(1, 1), (0, 1), (2, 4)] {
                let bra = shell_pair(&shells[a], &shells[b]);
                let expected = electron_repulsion_quartet([a, b, c, d].map(|s| &shells[s]));
                assert_approx_eq!(abs iter => kernel.compute(&bra, &ket), expected, TOLERANCE, "({a} {b}|{c} {d})");
            }
        }

        // Exchanging bra and ket transposes the block.
        let bra = shell_pair(&shells[0], &shells[1]);
        let ket = shell_pair(&shells[2], &shells[3]);
        let expected = kernel.compute(&bra, &ket).to_vec();
        let exchanged = kernel.compute(&ket, &bra).to_vec();
        for (x, &value) in exchanged.iter().enumerate() {
            let (row, column) = (x / bra.n_functions(), x % bra.n_functions());
            let original = expected[column * ket.n_functions() + row];
            assert_approx_eq!(abs => value, original, TOLERANCE, "({row}, {column})");
        }
    }
}
