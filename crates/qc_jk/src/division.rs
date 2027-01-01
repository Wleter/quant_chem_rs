//! How the builders divide their work among threads.

use std::ops::Range;

use qc_parallel::{
    Threads,
    divide,
};

/// The smallest cost of a part. It takes some 50 µs, several times as long as waking a thread.
const MIN_COST: usize = 1 << 17;

/// The smallest cost of a part for each element of its matrices. Adding the matrices of all parts
/// then takes a few percent of the time at most.
const MIN_COST_PER_ELEMENT: usize = 64;

/// The largest number of parts, which limits the memory for their matrices should all of them wait
/// for the first one.
const MAX_PARTS: usize = 64;

/// The threads of a builder, and the size of the parts of the work that they share.
///
/// The matrices of the parts are added in the order of the parts. The parts depend on the integrals
/// and the densities but not on the number of threads, so neither do the rounding errors of the
/// sums.
#[derive(Clone, Debug)]
pub(crate) struct Division {
    pub(crate) threads: Threads,
    min_cost: usize,
    min_cost_per_element: usize,
}

impl Division {
    /// Returns the division for the calling thread alone.
    pub(crate) fn serial() -> Self {
        Self {
            threads: Threads::serial(),
            min_cost: MIN_COST,
            min_cost_per_element: MIN_COST_PER_ELEMENT,
        }
    }

    /// Returns the same parts for other `threads`.
    pub(crate) fn with_threads(self, threads: &Threads) -> Self {
        Self {
            threads: threads.clone(),
            ..self
        }
    }

    /// Returns the division of small problems into as many parts as large ones have.
    #[cfg(test)]
    pub(crate) fn with_small_parts(self) -> Self {
        Self {
            min_cost: 1,
            min_cost_per_element: 0,
            ..self
        }
    }

    /// Returns consecutive ranges of the items with these `costs`, in multiplications, for parts
    /// whose matrices have `n_elements` elements together.
    pub(crate) fn parts(&self, costs: &[usize], n_elements: usize) -> Vec<Range<usize>> {
        let total: usize = costs.iter().sum();
        let min_cost = self.min_cost.max(self.min_cost_per_element * n_elements);
        divide(costs, (total / min_cost).clamp(1, MAX_PARTS))
    }
}

/// Adds `part` to `sum`, element by element, and sets it to zero.
pub(crate) fn add_and_clear(sum: &mut [f64], part: &mut [f64]) {
    for (sum, value) in sum.iter_mut().zip(part) {
        *sum += *value;
        *value = 0.0;
    }
}
