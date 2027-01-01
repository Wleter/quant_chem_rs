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

use std::num::NonZeroUsize;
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
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::panic::{
        AssertUnwindSafe,
        catch_unwind,
    };
    use std::sync::Barrier;
    use std::thread;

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
