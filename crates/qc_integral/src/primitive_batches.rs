//! Primitive pairs of a shell pair, grouped for evaluating several of them at once.

use crate::hermite::hermite_signs;
use crate::shell_pair::{
    HermiteTerm,
    PrimitivePair,
};

/// Largest number of primitive pairs in a batch, the number of `f64` in an AVX-512 register.
pub(crate) const MAX_BATCH_WIDTH: usize = 8;

/// The primitive pairs and Hermite expansions of a `ShellPair` in the form needed for the ket of an
/// electron-repulsion integral, in batches of [`PrimitiveBatches::width`] primitive pairs.
///
/// Quantities of the primitive pairs of one batch ("lanes") are next to each other in memory, so
/// that loops over the lanes vectorise. All expansion coefficients contain the sign
/// `(−1)^{t+u+v}`, which the ket needs. The last batch is filled up with copies of the last
/// primitive pair with coefficients of zero.
///
/// A batch that would hold only one primitive pair is left out, because lanes have no advantage
/// there. The kernel has to treat that pair, the last one, separately (see
/// [`PrimitiveBatches::n_primitives`]).
#[derive(Debug)]
pub(crate) struct PrimitiveBatches {
    width: usize,
    n_primitives: usize,
    n_functions: usize,
    /// Exponents `q`, one per lane.
    exponents: Vec<f64>,
    /// The coordinates of the centres, one value per lane for each direction.
    centers: [Vec<f64>; 3],
    /// Hermite index of each term. A function pair has a term for each index with a non-zero
    /// coefficient in any lane.
    term_indices: Vec<usize>,
    /// Signed coefficients, one per lane for each term.
    coefficients: Vec<f64>,
    /// The terms of function pair `f` in batch `k` are those from `term_starts[k n_functions + f]`
    /// up to `term_starts[k n_functions + f + 1]`.
    term_starts: Vec<usize>,
}

impl PrimitiveBatches {
    /// Groups `primitives` with the expansions `expansion(primitive, function)` of `n_functions`
    /// function pairs in Hermite Gaussians with `t + u + v ≤ l`.
    pub(crate) fn new<'a>(
        l: usize,
        n_functions: usize,
        primitives: &[PrimitivePair],
        expansion: impl Fn(usize, usize) -> &'a [HermiteTerm],
    ) -> Self {
        let signs = hermite_signs(l);
        let width = batch_width(primitives.len());
        let n_primitives = if primitives.len() % width == 1 {
            primitives.len() - 1
        } else {
            primitives.len()
        };
        let mut batches = Self {
            width,
            n_primitives,
            n_functions,
            exponents: Vec::new(),
            centers: Default::default(),
            term_indices: Vec::new(),
            coefficients: Vec::new(),
            term_starts: vec![0],
        };
        // Row-major, Hermite index × lane.
        let mut dense = vec![0.0; signs.len() * width];
        for (batch, members) in primitives[..n_primitives].chunks(width).enumerate() {
            for lane in 0..width {
                let primitive = members[lane.min(members.len() - 1)];
                batches.exponents.push(primitive.exponent);
                for (values, x) in batches.centers.iter_mut().zip(primitive.center) {
                    values.push(x);
                }
            }
            for function in 0..n_functions {
                dense.fill(0.0);
                for lane in 0..members.len() {
                    for term in expansion(batch * width + lane, function) {
                        dense[term.index * width + lane] = signs[term.index] * term.coefficient;
                    }
                }
                for (index, lanes) in dense.chunks_exact(width).enumerate() {
                    if lanes.iter().any(|&coefficient| coefficient != 0.0) {
                        batches.term_indices.push(index);
                        batches.coefficients.extend_from_slice(lanes);
                    }
                }
                batches.term_starts.push(batches.term_indices.len());
            }
        }
        batches
    }

    /// Returns the number of lanes: 2, 4 or [`MAX_BATCH_WIDTH`].
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// Returns the number of primitive pairs in the batches, either all of them or all except the
    /// last one.
    pub(crate) fn n_primitives(&self) -> usize {
        self.n_primitives
    }

    /// Returns the number of batches.
    pub(crate) fn len(&self) -> usize {
        self.exponents.len() / self.width
    }

    /// Returns the number of terms of all batches and function pairs, counting the lanes of a term
    /// as one.
    pub(crate) fn n_terms(&self) -> usize {
        self.term_indices.len()
    }

    /// Returns the exponents of one batch and its centres, the lanes of each coordinate together.
    ///
    /// `W` must be [`PrimitiveBatches::width`].
    pub(crate) fn primitives<const W: usize>(&self, batch: usize) -> (&[f64; W], [&[f64; W]; 3]) {
        (
            &lanes(&self.exponents)[batch],
            self.centers.each_ref().map(|x| &lanes(x)[batch]),
        )
    }

    /// Returns the Hermite indices and signed coefficients of the terms of every function pair in
    /// one batch.
    ///
    /// `W` must be [`PrimitiveBatches::width`].
    pub(crate) fn expansions<const W: usize>(&self, batch: usize) -> impl Iterator<Item = (&[usize], &[[f64; W]])> {
        let coefficients = lanes(&self.coefficients);
        let starts = &self.term_starts[batch * self.n_functions..][..self.n_functions + 1];
        starts
            .array_windows()
            .map(move |&[start, end]| (&self.term_indices[start..end], &coefficients[start..end]))
    }
}

/// Returns the number of lanes to use for a shell pair with `n_primitives` primitive pairs.
///
/// Five pairs are better split into a batch of four and a single one than padded to eight.
fn batch_width(n_primitives: usize) -> usize {
    match n_primitives {
        0..=2 => 2,
        3..=5 => 4,
        _ => MAX_BATCH_WIDTH,
    }
}

/// Splits `values` into groups of `W`.
fn lanes<const W: usize>(values: &[f64]) -> &[[f64; W]] {
    let (lanes, rest) = values.as_chunks();
    debug_assert!(rest.is_empty(), "{} values don't fill lanes of {W}", values.len());
    lanes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layout() {
        // Six primitive pairs of two function pairs, so one batch of 8 with two empty lanes.
        // Function 0 has only the constant term, function 1 a term (1, 0, 0) and, for the last
        // primitive only, (0, 1, 0).
        let primitives: Vec<PrimitivePair> = (1..=6)
            .map(|k| PrimitivePair {
                exponent: k as f64,
                center: [0.1, 0.2, 0.3].map(|x| x * k as f64),
            })
            .collect();
        let term = |index, coefficient| HermiteTerm { index, coefficient };
        let expansions: Vec<[Vec<HermiteTerm>; 2]> = (1..=6)
            .map(|k| {
                let mut second = vec![term(1, 10.0 * k as f64)];
                if k == 6 {
                    second.push(term(2, 7.0));
                }
                [vec![term(0, k as f64)], second]
            })
            .collect();
        let batches = PrimitiveBatches::new(1, 2, &primitives, |primitive, f| &expansions[primitive][f]);
        assert_eq!((batches.width(), batches.len(), batches.n_terms()), (8, 1, 3));

        let (exponents, [x, ..]) = batches.primitives::<8>(0);
        assert_eq!(*exponents, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0, 6.0]);
        assert_eq!((x[1], x[7]), (0.2, primitives[5].center[0]));

        let computed: Vec<_> = batches.expansions::<8>(0).collect();
        assert_eq!(computed.len(), 2);
        assert_eq!(computed[0], (&[0][..], &[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0]][..]));
        let expected = [
            [-10.0, -20.0, -30.0, -40.0, -50.0, -60.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -7.0, 0.0, 0.0],
        ];
        assert_eq!(computed[1], (&[1, 2][..], &expected[..]));
    }

    #[test]
    fn test_batch_sizes() {
        let primitive = PrimitivePair {
            exponent: 1.0,
            center: [0.0; 3],
        };
        for (n, expected) in [
            (0, (2, 0, 0)),
            (1, (2, 0, 0)),
            (2, (2, 1, 2)),
            (3, (4, 1, 3)),
            (5, (4, 1, 4)),
            (6, (8, 1, 6)),
            (9, (8, 1, 8)),
            (10, (8, 2, 10)),
            (45, (8, 6, 45)),
        ] {
            let batches = PrimitiveBatches::new(0, 1, &vec![primitive; n], |_, _| &[]);
            let computed = (batches.width(), batches.len(), batches.n_primitives());
            assert_eq!(computed, expected, "{n} primitive pairs");
        }
    }
}
