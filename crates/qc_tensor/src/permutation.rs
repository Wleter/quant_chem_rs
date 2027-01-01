//! Adding a tensor to another one with its indices in a different order.

use qc_parallel::Threads;

use crate::labelled::Axis;
use crate::{
    Labelled,
    LabelledMut,
};

/// The elements are copied in square tiles of this many rows and columns, so that the cache lines
/// of both tensors stay in the cache until all their elements are used.
const TILE: usize = 16;

/// The smallest number of elements that a thread copies at once. They take some 10 µs, about as
/// long as waking a thread.
const MIN_PART: usize = 1 << 13;

/// Adds `factor · source` to `target`, matching the indices by their labels.
///
/// With the labels `"ijab"` for `target` and `"jiab"` for `source` this is
/// `T_ijab += factor · S_jiab`.
///
/// # Panics
///
/// Panics if the two tensors don't have the same labels, or if an index has different dimensions in
/// them.
///
/// # Examples
///
/// ```
/// use qc_tensor::{
///     Labelled,
///     LabelledMut,
///     add_permuted,
/// };
///
/// // A 2 × 3 matrix, column by column, and its transpose.
/// let source = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
/// let mut target = [0.0; 6];
/// add_permuted(
///     LabelledMut::new(&mut target, &[3, 2], "ji"),
///     10.0,
///     Labelled::new(&source, &[2, 3], "ij"),
/// );
/// assert_eq!(target, [10.0, 30.0, 50.0, 20.0, 40.0, 60.0]);
/// ```
pub fn add_permuted(target: LabelledMut<'_>, factor: f64, source: Labelled<'_>) {
    assert_eq!(
        target.axes.len(),
        source.axes.len(),
        "the tensors must have the same indices: {:?} and {:?}",
        target.axes,
        source.axes
    );
    let loops = loops(&target.axes, &source.axes);
    if target.values.is_empty() {
        return;
    }
    add_strided(target.values, factor, source.values, &loops);
}

/// Does the same as [`add_strided`], with the values of the last loop divided among `threads`.
///
/// # Panics
///
/// Panics if the elements of `target` for different values of the last loop are not in separate
/// ranges.
pub(crate) fn add_strided_with(threads: &Threads, target: &mut [f64], factor: f64, source: &[f64], loops: &[Loop]) {
    let n_elements: usize = loops.iter().map(|l| l.dim).product();
    let n_parts = (n_elements / MIN_PART).min(threads.n_threads());
    let Some((&last, others)) = loops.split_last().filter(|_| n_parts > 1) else {
        add_strided(target, factor, source, loops);
        return;
    };
    let extent: usize = 1 + others.iter().map(|l| (l.dim - 1) * l.target_stride).sum::<usize>();
    assert!(extent <= last.target_stride, "the parts of the target overlap: {loops:?}");
    let step = last.dim.div_ceil(n_parts);
    let parts = target.chunks_mut(step * last.target_stride).zip((0..last.dim).step_by(step));
    threads.map(parts, |(target, start)| {
        let mut loops = loops.to_vec();
        loops[others.len()].dim = step.min(last.dim - start);
        add_strided(target, factor, &source[start * last.source_stride..], &loops);
    });
}

/// Adds `factor` times elements of `source` to elements of `target`, starting from the first one of
/// both, for all combinations of values of the given loops.
///
/// The loops have to be in the order of their distances in `target`, the smallest first.
pub(crate) fn add_strided(target: &mut [f64], factor: f64, source: &[f64], loops: &[Loop]) {
    // Without a loop, both tensors have one element.
    let Some((&first, others)) = loops.split_first() else {
        target[0] += factor * source[0];
        return;
    };
    // The index that runs fastest in `source`, unless it is the first one.
    let fastest = (0..others.len())
        .min_by_key(|&position| others[position].source_stride)
        .filter(|&position| others[position].source_stride < first.source_stride);
    let tiled = fastest.map(|position| others[position]);
    let outer = || {
        let others = others.iter().enumerate();
        others.filter(|&(position, _)| Some(position) != fastest).map(|(_, l)| l)
    };

    for combination in 0..outer().map(|l| l.dim).product() {
        let (mut target_start, mut source_start, mut rest) = (0, 0, combination);
        for l in outer() {
            target_start += rest % l.dim * l.target_stride;
            source_start += rest % l.dim * l.source_stride;
            rest /= l.dim;
        }
        let target = &mut target[target_start..];
        let source = &source[source_start..];
        match tiled {
            // The same index runs fastest in both tensors.
            None => add_run(target, factor, source, first),
            Some(second) => {
                for column in (0..second.dim).step_by(TILE) {
                    for row in (0..first.dim).step_by(TILE) {
                        let run = Loop {
                            dim: TILE.min(first.dim - row),
                            ..first
                        };
                        for j in column..second.dim.min(column + TILE) {
                            let target = &mut target[row * first.target_stride + j * second.target_stride..];
                            let source = &source[row * first.source_stride + j * second.source_stride..];
                            add_run(target, factor, source, run);
                        }
                    }
                }
            }
        }
    }
}

/// Adds `factor` times elements of `source` to elements of `target` for a single loop.
fn add_run(target: &mut [f64], factor: f64, source: &[f64], run: Loop) {
    let Loop {
        dim,
        target_stride,
        source_stride,
    } = run;
    // Neighbouring elements have loops of their own, which are faster.
    match (target_stride, source_stride) {
        (1, 1) => {
            for (t, s) in target[..dim].iter_mut().zip(source) {
                *t += factor * s;
            }
        }
        (1, _) => {
            for (t, s) in target[..dim].iter_mut().zip(source.iter().step_by(source_stride)) {
                *t += factor * s;
            }
        }
        _ => {
            let source = source.iter().step_by(source_stride);
            for (t, s) in target.iter_mut().step_by(target_stride).zip(source).take(dim) {
                *t += factor * s;
            }
        }
    }
}

/// An index with more than one value, and the distances between elements that are neighbours in it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loop {
    pub(crate) dim: usize,
    pub(crate) target_stride: usize,
    pub(crate) source_stride: usize,
}

/// Returns the loops over the indices of `target` with more than one value, the fastest first.
fn loops(target: &[Axis], source: &[Axis]) -> Vec<Loop> {
    let mut target_stride = 1;
    let mut loops = Vec::with_capacity(target.len());
    for axis in target {
        let position = source.iter().position(|other| other == axis).unwrap_or_else(|| {
            panic!("the index {axis:?} is not in the other tensor, which has {source:?}");
        });
        if axis.dim != 1 {
            loops.push(Loop {
                dim: axis.dim,
                target_stride,
                source_stride: crate::labelled::n_elements(&source[..position]),
            });
        }
        target_stride *= axis.dim;
    }
    loops
}

#[cfg(test)]
pub(crate) mod tests {
    use std::num::NonZeroUsize;

    use super::*;

    /// Returns all orders of the letters of `labels`.
    pub(crate) fn permutations(labels: &str) -> Vec<String> {
        if labels.is_empty() {
            return vec![String::new()];
        }
        labels
            .chars()
            .flat_map(|first| {
                let rest: String = labels.chars().filter(|&label| label != first).collect();
                permutations(&rest).into_iter().map(move |rest| format!("{first}{rest}"))
            })
            .collect()
    }

    /// Returns the dimensions of the indices `labels`, and the elements `value(indices)` of the
    /// tensor, where `indices` has the values of the indices in the order of `all`.
    pub(crate) fn tensor(labels: &str, all: &[(char, usize)], value: impl Fn(&[usize]) -> f64) -> (Vec<usize>, Vec<f64>) {
        let positions: Vec<usize> = labels
            .chars()
            .map(|label| all.iter().position(|&(other, _)| other == label).unwrap())
            .collect();
        let dims: Vec<usize> = positions.iter().map(|&position| all[position].1).collect();
        let values = (0..dims.iter().product())
            .map(|mut rest: usize| {
                let mut indices = vec![0; all.len()];
                for (&position, dim) in positions.iter().zip(&dims) {
                    indices[position] = rest % dim;
                    rest /= dim;
                }
                value(&indices)
            })
            .collect();
        (dims, values)
    }

    #[test]
    fn test_all_orders() {
        // Dimensions below, equal to and above the tile size, not multiples of it, and 1.
        for dims in [[35, 2, 17, 3], [16, 33, 1, 2], [1, 1, 5, 1]] {
            let all: Vec<(char, usize)> = "ijab".chars().zip(dims).collect();
            let element = |x: &[usize]| (x[0] + 100 * (x[1] + 100 * (x[2] + 100 * x[3]))) as f64;
            let (source_dims, source) = tensor("ijab", &all, element);
            for labels in permutations("ijab") {
                let (dims, expected) = tensor(&labels, &all, |x| 1.0 - 2.0 * element(x));
                let mut target = vec![1.0; source.len()];
                add_permuted(
                    LabelledMut::new(&mut target, &dims, &labels),
                    -2.0,
                    Labelled::new(&source, &source_dims, "ijab"),
                );
                assert!(target == expected, "{labels}, {dims:?}");
            }
        }
    }

    #[test]
    fn test_all_orders_with_threads() {
        // More and fewer values of the last index than threads, and too few elements to divide.
        for dims in [[30, 3, 41, 7], [5, 6, 7, 8]] {
            let all: Vec<(char, usize)> = "ijab".chars().zip(dims).collect();
            let element = |x: &[usize]| (x[0] + 100 * (x[1] + 100 * (x[2] + 100 * x[3]))) as f64;
            let (source_dims, source) = tensor("ijab", &all, element);
            let source = Labelled::new(&source, &source_dims, "ijab");
            for labels in permutations("ijab") {
                let (dims, expected) = tensor(&labels, &all, |x| 1.0 - 2.0 * element(x));
                for n_threads in [1, 3, 4] {
                    let threads = Threads::new(NonZeroUsize::new(n_threads).unwrap()).unwrap();
                    let mut values = vec![1.0; expected.len()];
                    let target = LabelledMut::new(&mut values, &dims, &labels);
                    let loops = loops(&target.axes, &source.axes);
                    add_strided_with(&threads, target.values, -2.0, source.values, &loops);
                    assert!(values == expected, "{labels}, {dims:?}, {n_threads} threads");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "the parts of the target overlap")]
    fn test_overlapping_parts_panic() {
        let run = |dim, target_stride, source_stride| Loop {
            dim,
            target_stride,
            source_stride,
        };
        let threads = Threads::new(NonZeroUsize::new(2).unwrap()).unwrap();
        let source = vec![1.0; 200 * 200];
        let loops = [run(200, 1, 1), run(200, 100, 200)];
        add_strided_with(&threads, &mut vec![0.0; 200 * 200], 1.0, &source, &loops);
    }

    #[test]
    fn test_single_number_and_empty() {
        let mut number = [1.0];
        add_permuted(LabelledMut::new(&mut number, &[], ""), 2.0, Labelled::new(&[3.0], &[], ""));
        assert_eq!(number, [7.0]);
        add_permuted(
            LabelledMut::new(&mut [], &[0, 2], "ia"),
            1.0,
            Labelled::new(&[], &[2, 0], "ai"),
        );
    }

    #[test]
    #[should_panic(expected = "is not in the other tensor")]
    fn test_different_dimensions_panic() {
        add_permuted(
            LabelledMut::new(&mut [0.0; 6], &[2, 3], "ij"),
            1.0,
            Labelled::new(&[0.0; 6], &[2, 3], "ji"),
        );
    }
}
