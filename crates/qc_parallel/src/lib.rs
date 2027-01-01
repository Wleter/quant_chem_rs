//! Threads that share the work of a calculation.
//!
//! [`Threads`] is passed to everything that can use several threads. It divides work that consists
//! of independent items, such as the parts of a sum, and returns the results in the order of the
//! items. A result then doesn't depend on the number of threads, not even by rounding errors, if
//!
//! - the items depend only on the problem, not on the number of threads, and
//! - the results of the items are combined in their order.
//!
//! # Examples
//!
//! ```
//! use std::num::NonZeroUsize;
//!
//! use qc_parallel::Threads;
//!
//! let numbers: Vec<f64> = (1..=10_000).map(|n| 1.0 / f64::from(n)).collect();
//! let sum = |threads: &Threads| -> f64 {
//!     let parts = threads.map(numbers.chunks(1000), |part| part.iter().sum::<f64>());
//!     parts.iter().sum()
//! };
//! let threads = Threads::new(NonZeroUsize::new(4).unwrap())?;
//! assert_eq!(sum(&threads), sum(&Threads::serial()));
//! # Ok::<(), qc_parallel::ThreadsError>(())
//! ```

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{
    AtomicU64,
    Ordering,
};
use std::sync::{
    Arc,
    Mutex,
};

use rayon::{
    ThreadPool,
    ThreadPoolBuilder,
};
use thiserror::Error;

/// A number of threads that work together.
///
/// The thread that calls [`map`](Self::map) or another method is one of them. The others are started
/// by [`new`](Self::new), sleep while there is nothing to do, and end with the last clone. Cloning
/// gives another handle to the same threads.
///
/// Work inside an item is meant to be serial: what an item calls should get
/// [`Threads::serial`]. The same threads can be used there too, but then the work of the inner
/// items waits for threads that are busy with the outer ones.
#[derive(Clone, Debug)]
pub struct Threads {
    /// The threads besides the calling one, `None` without any.
    others: Option<Arc<ThreadPool>>,
}

/// Error returned if threads can't be started.
#[derive(Debug, Error)]
#[error("cannot start {n_threads} threads")]
pub struct ThreadsError {
    /// The number of threads asked for.
    pub n_threads: NonZeroUsize,
    source: rayon::ThreadPoolBuildError,
}

impl Threads {
    /// Returns only the calling thread.
    pub fn serial() -> Self {
        Self { others: None }
    }

    /// Returns `n_threads` threads, the calling one and others that are started.
    ///
    /// # Errors
    ///
    /// Returns a [`ThreadsError`] if the operating system refuses to start them.
    pub fn new(n_threads: NonZeroUsize) -> Result<Self, ThreadsError> {
        let n_others = n_threads.get() - 1;
        if n_others == 0 {
            return Ok(Self::serial());
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(n_others)
            .thread_name(|index| format!("worker {}", index + 1))
            .build()
            .map_err(|source| ThreadsError { n_threads, source })?;
        Ok(Self {
            others: Some(Arc::new(pool)),
        })
    }

    /// Returns the number of threads, including the calling one.
    pub fn n_threads(&self) -> usize {
        1 + self.others.as_ref().map_or(0, |pool| pool.current_num_threads())
    }

    /// Returns `f(item)` for each of the `items`, in their order.
    ///
    /// Each thread takes the next item when it has finished one, so the items may take different
    /// times. Waking the threads takes some 10 µs, which the items together should exceed by far. A
    /// single item is computed by the calling thread.
    ///
    /// # Panics
    ///
    /// Panics if `f` panics for an item. The other items may or may not be computed.
    pub fn map<I, T>(&self, items: I, f: impl Fn(I::Item) -> T + Sync) -> Vec<T>
    where
        I: IntoIterator<IntoIter: ExactSizeIterator + Send>,
        T: Send,
    {
        self.map_with(&mut vec![(); self.n_threads()], items, |(), item| f(item))
    }

    /// Returns `f(state, item)` for each of the `items`, in their order, where every thread uses
    /// one of the `states`, for example memory for intermediate results.
    ///
    /// At most as many threads work as there are `states`. Which items a state is used for is
    /// arbitrary, so the results must not depend on what earlier items left in it. Otherwise the
    /// same as [`map`](Self::map).
    ///
    /// # Panics
    ///
    /// Panics if there are items but no `states`, or if `f` panics for an item.
    pub fn map_with<S, I, T>(&self, states: &mut [S], items: I, f: impl Fn(&mut S, I::Item) -> T + Sync) -> Vec<T>
    where
        S: Send,
        I: IntoIterator<IntoIter: ExactSizeIterator + Send>,
        T: Send,
    {
        let items = items.into_iter();
        let n_items = items.len();
        if n_items == 0 {
            return Vec::new();
        }
        let n_threads = self.n_threads().min(states.len()).min(n_items);
        let (own, others) = states[..n_threads].split_first_mut().expect("there is a state for the items");
        let pool = match &self.others {
            Some(pool) if !others.is_empty() => pool,
            _ => return items.map(|item| f(own, item)).collect(),
        };

        let items = Mutex::new(items.enumerate());
        let next = || items.lock().expect("taking an item doesn't panic").next();
        let work = |state: &mut S| {
            let mut results = Vec::new();
            while let Some((index, item)) = next() {
                results.push((index, f(state, item)));
            }
            results
        };
        let finished = Mutex::new(Vec::with_capacity(n_items));
        let finish = |results| finished.lock().expect("moving results doesn't panic").extend(results);
        // Returns when all threads are done, and passes on a panic.
        pool.in_place_scope(|scope| {
            for state in others {
                scope.spawn(|_| finish(work(state)));
            }
            finish(work(own));
        });
        let mut results: Vec<(usize, T)> = finished.into_inner().expect("moving results doesn't panic");
        results.sort_unstable_by_key(|&(index, _)| index);
        results.into_iter().map(|(_, result)| result).collect()
    }

    /// Calls `compute(part, item)` for each of the `items`, and then `add(part)` in the order of
    /// the items, where `part` is memory for the result of an item.
    ///
    /// This is for sums of large results, such as matrices: `add` adds the result to the sum as
    /// soon as those of all earlier items are added, and clears `part`, which is then used for
    /// another item. So there are few `part`s at the same time, usually less than twice the number
    /// of threads, but up to one for each item if an early one takes much longer than the others.
    /// Each is made by `new_part`, in the state that `add` leaves.
    ///
    /// # Panics
    ///
    /// Panics if one of the functions panics. Some results may not be added then.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    ///
    /// use qc_parallel::Threads;
    ///
    /// // The histogram of the last digits of the squares.
    /// let threads = Threads::new(NonZeroUsize::new(4).unwrap())?;
    /// let mut counts = [0; 10];
    /// threads.sum_parts(
    ///     [0..50, 50..100],
    ///     || [0; 10],
    ///     |part, numbers| numbers.for_each(|n| part[n * n % 10] += 1),
    ///     |part| {
    ///         counts
    ///             .iter_mut()
    ///             .zip(&*part)
    ///             .for_each(|(sum, count)| *sum += count);
    ///         part.fill(0);
    ///     },
    /// );
    /// assert_eq!(counts, [10, 20, 0, 0, 20, 10, 20, 0, 0, 20]);
    /// # Ok::<(), qc_parallel::ThreadsError>(())
    /// ```
    pub fn sum_parts<I, P>(
        &self,
        items: I,
        new_part: impl Fn() -> P + Sync,
        compute: impl Fn(&mut P, I::Item) + Sync,
        add: impl FnMut(&mut P) + Send,
    ) where
        I: IntoIterator<IntoIter: ExactSizeIterator + Send>,
        P: Send,
    {
        struct Sum<P, F> {
            add: F,
            /// How many results are added, which is the index of the next one.
            n_added: usize,
            /// Results that wait for an earlier one.
            waiting: BTreeMap<usize, P>,
            unused: Vec<P>,
        }
        let sum = Mutex::new(Sum {
            add,
            n_added: 0,
            waiting: BTreeMap::new(),
            unused: Vec::new(),
        });
        let lock = || sum.lock().expect("another thread panicked while adding a result");
        self.map(items.into_iter().enumerate(), |(index, item)| {
            let unused = lock().unused.pop();
            let mut part = unused.unwrap_or_else(&new_part);
            compute(&mut part, item);
            let sum = &mut *lock();
            sum.waiting.insert(index, part);
            while let Some(mut part) = sum.waiting.remove(&sum.n_added) {
                (sum.add)(&mut part);
                sum.unused.push(part);
                sum.n_added += 1;
            }
        });
    }
}

/// Numbers that several threads add to or replace at the same time, each its own elements.
///
/// This is for results whose elements are scattered over a slice, so that it can't be cut into a
/// part for each item of the work. Otherwise `chunks_mut` is simpler, and if the items contribute
/// to the same elements, [`Threads::sum_parts`] is needed.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
///
/// use qc_parallel::{
///     SharedSums,
///     Threads,
/// };
///
/// // Each item has the elements with the same remainder.
/// let threads = Threads::new(NonZeroUsize::new(3).unwrap())?;
/// let mut values = [1.0; 6];
/// let sums = SharedSums::new(&mut values);
/// threads.map(0..3, |remainder| {
///     for index in (remainder..6).step_by(3) {
///         sums.add(index, remainder as f64);
///     }
/// });
/// assert_eq!(values, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
/// # Ok::<(), qc_parallel::ThreadsError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SharedSums<'a> {
    /// The bits of the numbers.
    values: &'a [AtomicU64],
}

impl<'a> SharedSums<'a> {
    /// Returns `values` in a form that threads can share.
    pub fn new(values: &'a mut [f64]) -> Self {
        const {
            assert!(size_of::<AtomicU64>() == size_of::<f64>() && align_of::<AtomicU64>() == align_of::<f64>());
        }
        // SAFETY: an `AtomicU64` has the size and, as asserted, the alignment of an `f64`, and all
        // bits are valid for both. The slice is borrowed mutably for `'a`, so until then all access
        // is through the atomic numbers.
        let values = unsafe { &*(ptr::from_mut(values) as *const [AtomicU64]) };
        Self { values }
    }

    /// Adds `value` to the element with the given `index`.
    ///
    /// Two threads must not add to the same element at the same time. If they do, one of the values
    /// can be lost, but there is no undefined behaviour. The addition is as fast as one without
    /// other threads, because it is not a single atomic operation.
    ///
    /// # Panics
    ///
    /// Panics if there is no such element.
    #[inline]
    pub fn add(&self, index: usize, value: f64) {
        let element = &self.values[index];
        let sum = f64::from_bits(element.load(Ordering::Relaxed)) + value;
        element.store(sum.to_bits(), Ordering::Relaxed);
    }

    /// Replaces the element with the given `index` by `value`.
    ///
    /// If other threads change the same element at the same time, it gets one of their values.
    ///
    /// # Panics
    ///
    /// Panics if there is no such element.
    #[inline]
    pub fn set(&self, index: usize, value: f64) {
        self.values[index].store(value.to_bits(), Ordering::Relaxed);
    }
}

/// Divides the items with the given `costs` into at most `n_parts` consecutive ranges of about
/// equal cost.
///
/// The ranges have all items, in their order. None is empty, so there are fewer of them if there
/// are fewer items, or if single items cost more than an equal share.
///
/// # Panics
///
/// Panics if `n_parts` is zero.
///
/// # Examples
///
/// ```
/// use qc_parallel::divide;
///
/// assert_eq!(divide(&[1, 1, 1, 1, 4], 2), [0..4, 4..5]);
/// assert_eq!(divide(&[9, 1, 1], 3), [0..1, 1..3]);
/// ```
pub fn divide(costs: &[usize], n_parts: usize) -> Vec<Range<usize>> {
    assert!(n_parts > 0, "no parts to divide the items into");
    let total: usize = costs.iter().sum();
    let mut ranges = Vec::new();
    let (mut start, mut sum, mut n_shares) = (0, 0, 1);
    for (index, cost) in costs.iter().enumerate() {
        sum += cost;
        // A range ends with the item that completes the next share of the total.
        if sum * n_parts >= total * n_shares && sum < total {
            ranges.push(start..index + 1);
            start = index + 1;
            n_shares = sum * n_parts / total + 1;
        }
    }
    if start < costs.len() {
        ranges.push(start..costs.len());
    }
    ranges
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::panic::{
        AssertUnwindSafe,
        catch_unwind,
    };
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::thread;
    use std::time::Duration;

    use super::*;

    fn threads(n: usize) -> Threads {
        Threads::new(NonZeroUsize::new(n).unwrap()).unwrap()
    }

    #[test]
    fn test_number_of_threads() {
        assert_eq!(Threads::serial().n_threads(), 1);
        for n in 1..5 {
            assert_eq!(threads(n).n_threads(), n);
        }
    }

    #[test]
    fn test_results_are_in_order() {
        for n_threads in [1, 2, 5] {
            let threads = threads(n_threads);
            for n_items in [0, 1, 2, 3, 1000] {
                let expected: Vec<usize> = (0..n_items).map(|n| n * n).collect();
                assert_eq!(
                    threads.map(0..n_items, |n| n * n),
                    expected,
                    "{n_items} items, {n_threads} threads"
                );
            }
        }
    }

    #[test]
    fn test_all_threads_work_at_the_same_time() {
        // Each item waits until as many threads have one.
        let n = 4;
        let barrier = Barrier::new(n);
        let ids = threads(n).map(0..n, |_| {
            barrier.wait();
            thread::current().id()
        });
        let distinct: HashSet<_> = ids.iter().collect();
        assert_eq!(distinct.len(), n);
        assert!(distinct.contains(&thread::current().id()));
    }

    #[test]
    fn test_items_that_are_mutable_parts() {
        let mut numbers: Vec<usize> = (0..1003).collect();
        threads(3).map(numbers.chunks_mut(10), |part| part.iter_mut().for_each(|x| *x += 1));
        assert!(numbers.into_iter().eq(1..1004));
    }

    #[test]
    #[expect(clippy::single_range_in_vec_init, reason = "the lists have one range")]
    fn test_divide() {
        assert_eq!(divide(&[], 3), []);
        assert_eq!(divide(&[0, 0], 3), [0..2]);
        assert_eq!(divide(&[5], 3), [0..1]);
        assert_eq!(divide(&[1; 6], 1), [0..6]);
        assert_eq!(divide(&[1; 6], 3), [0..2, 2..4, 4..6]);
        assert_eq!(divide(&[1, 1, 0, 0], 2), [0..1, 1..4]);

        // Growing costs, as the rows of a triangle: no range exceeds its share by more than an
        // item.
        let costs: Vec<usize> = (1..=1000).collect();
        let total: usize = costs.iter().sum();
        let ranges = divide(&costs, 24);
        assert_eq!(ranges.len(), 24);
        assert_eq!((ranges[0].start, ranges[23].end), (0, 1000));
        assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
        for range in ranges {
            let cost: usize = costs[range].iter().sum();
            assert!(cost.abs_diff(total / 24) <= 1000, "{cost}");
        }
    }

    #[test]
    fn test_states_limit_the_threads() {
        let threads = threads(4);
        for n_states in [1, 2, 4, 7] {
            // How many items each state was used for.
            let mut states = vec![0; n_states];
            let results = threads.map_with(&mut states, 0..100, |count, item| {
                *count += 1;
                item
            });
            assert!(results.into_iter().eq(0..100));
            assert_eq!(states.iter().sum::<usize>(), 100);
            assert!(states.iter().skip(4).all(|&count| count == 0), "{states:?}");
        }
        assert_eq!(threads.map_with(&mut [(); 0], 0..0, |(), item| item), []);
    }

    #[test]
    #[should_panic(expected = "a state for the items")]
    fn test_no_states_panics() {
        threads(2).map_with(&mut [(); 0], 0..1, |(), _| ());
    }

    #[test]
    fn test_sum_parts() {
        for n_threads in [1, 2, 5] {
            let threads = threads(n_threads);
            for n_items in [0, 1, 3, 200] {
                let n_parts = AtomicUsize::new(0);
                let new_part = || {
                    n_parts.fetch_add(1, Ordering::Relaxed);
                    None
                };
                let compute = |part: &mut Option<usize>, item| assert_eq!(part.replace(item), None, "not cleared");
                let mut added = Vec::new();
                threads.sum_parts(0..n_items, new_part, compute, |part| added.extend(part.take()));
                assert!(added.into_iter().eq(0..n_items), "{n_items} items, {n_threads} threads");
                if n_threads == 1 {
                    assert_eq!(n_parts.into_inner(), n_items.min(1));
                }
            }
        }
    }

    #[test]
    fn test_sum_parts_waits_for_the_first() {
        // The first item is finished after the second one.
        let barrier = Barrier::new(2);
        let compute = |part: &mut usize, item| {
            if item == 1 {
                *part = item;
                barrier.wait();
            } else {
                barrier.wait();
                thread::sleep(Duration::from_millis(5));
                *part = item;
            }
        };
        let mut added = Vec::new();
        threads(2).sum_parts(0..2, || 7, compute, |part| added.push(*part));
        assert_eq!(added, [0, 1]);
    }

    #[test]
    fn test_shared_sums() {
        // Every item adds twice to each of its elements, which lie between those of the others.
        let mut values: Vec<f64> = (0..1000).map(f64::from).collect();
        let sums = SharedSums::new(&mut values);
        threads(4).map(0..10, |item| {
            for index in (item..1000).step_by(10).chain((item..1000).step_by(10)) {
                sums.add(index, 0.5 * index as f64);
            }
        });
        assert!(values.into_iter().eq((0..1000).map(|index| f64::from(2 * index))));
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_shared_sums_out_of_range_panics() {
        SharedSums::new(&mut [0.0; 3]).add(3, 1.0);
    }

    #[test]
    fn test_panic_is_passed_on() {
        for n_threads in [1, 3] {
            let threads = threads(n_threads);
            for bad in [0, 50, 99] {
                let run = || threads.map(0..100, |n| assert_ne!(n, bad, "item {n} is bad"));
                let panic = catch_unwind(AssertUnwindSafe(run)).unwrap_err();
                let message = panic.downcast_ref::<String>().unwrap();
                assert!(message.contains(&format!("item {bad} is bad")), "{message}");
            }
            // The threads are still usable.
            assert_eq!(threads.map(0..3, |n| n), [0, 1, 2]);
        }
    }

    #[test]
    fn test_nested_use_of_the_same_threads() {
        let threads = threads(3);
        let sums = threads.map(0..20, |n| threads.map(0..n, |m| m).iter().sum::<usize>());
        assert!(sums.into_iter().eq((0..20_usize).map(|n| n * n.saturating_sub(1) / 2)));
    }
}
