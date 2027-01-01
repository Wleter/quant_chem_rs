//! A memory budget shared by the large allocations of a calculation.
//!
//! Data whose size grows faster than `N²` with the number of basis functions `N` (the in-core
//! electron-repulsion tensor, later transformed integrals and amplitudes) is reserved from one
//! [`MemoryBudget`] before it is allocated. A request that doesn't fit returns a
//! [`MemoryError`] instead of exhausting the machine, and the error says what needed how much.
//! Each [`MemoryReservation`] gives its bytes back when it is dropped, so the budget tracks the
//! total held at any time. Small data (matrices of size `N²`, scratch buffers) is not tracked.
//!
//! The limit comes from the input file as a [`MemoryInput`] (feature `input`), such as
//! `[8, "GiB"]`.
//!
//! # Examples
//!
//! ```
//! use qc_utils::memory::{
//!     MemoryBudget,
//!     MemoryError,
//! };
//!
//! let budget = MemoryBudget::new(1000);
//! let (values, reservation) = budget.filled_vec(100, 0.0_f64, "test array")?;
//! assert_eq!(
//!     (values.len(), reservation.bytes(), budget.used()),
//!     (100, 800, 800)
//! );
//!
//! // 800 of 1000 bytes are taken, so another 800 don't fit.
//! assert!(matches!(
//!     budget.filled_vec(100, 0.0_f64, "second array"),
//!     Err(MemoryError::ExceedsBudget { .. })
//! ));
//!
//! drop(reservation);
//! assert_eq!(budget.used(), 0);
//! # Ok::<(), MemoryError>(())
//! ```

use std::sync::Arc;
use std::sync::atomic::{
    AtomicUsize,
    Ordering,
};

use thiserror::Error;

#[cfg(feature = "input")]
mod input;
#[cfg(feature = "input")]
pub use input::{
    MemoryInput,
    MemoryInputError,
    MemoryUnit,
};

/// A limit on the total size of the tracked allocations of a calculation, and the running
/// total of what is reserved.
///
/// Cloning gives another handle to the same budget, so all parts of a calculation can reserve
/// from it. Reservations are atomic, so handles may be used from several threads.
#[derive(Clone, Debug)]
pub struct MemoryBudget {
    state: Arc<BudgetState>,
}

#[derive(Debug)]
struct BudgetState {
    limit: usize,
    used: AtomicUsize,
    peak: AtomicUsize,
}

impl MemoryBudget {
    /// Returns a budget of `limit` bytes.
    pub fn new(limit: usize) -> Self {
        Self {
            state: Arc::new(BudgetState {
                limit,
                used: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
            }),
        }
    }

    /// Returns a budget without a limit (`usize::MAX` bytes). Allocations are still tracked, and
    /// a failing allocation still returns [`MemoryError::AllocationFailed`].
    pub fn unlimited() -> Self {
        Self::new(usize::MAX)
    }

    /// Returns the limit in bytes.
    pub fn limit(&self) -> usize {
        self.state.limit
    }

    /// Returns the bytes currently reserved.
    pub fn used(&self) -> usize {
        self.state.used.load(Ordering::Acquire)
    }

    /// Returns the most bytes that have been reserved at the same time.
    pub fn peak(&self) -> usize {
        self.state.peak.load(Ordering::Acquire)
    }

    /// Reserves `bytes` for `purpose` (a short description used in errors, e.g.
    /// `"electron-repulsion tensor"`).
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::ExceedsBudget`] if the reserved total would exceed the limit.
    pub fn reserve(&self, bytes: usize, purpose: &str) -> Result<MemoryReservation, MemoryError> {
        let limit = self.state.limit;
        let used = self
            .state
            .used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&total| total <= limit)
            })
            .map_err(|used| MemoryError::ExceedsBudget {
                purpose: purpose.to_owned(),
                requested: bytes,
                available: limit - used,
                limit,
            })?;
        self.state.peak.fetch_max(used + bytes, Ordering::AcqRel);
        Ok(MemoryReservation {
            budget: self.clone(),
            bytes,
        })
    }

    /// Reserves and allocates a vector of `len` copies of `value` for `purpose`.
    ///
    /// The vector must be kept together with the returned reservation, which gives the bytes
    /// back to the budget when dropped.
    ///
    /// # Errors
    ///
    /// Returns [`MemoryError::SizeOverflow`] if the size in bytes doesn't fit in `usize`,
    /// [`MemoryError::ExceedsBudget`] if it doesn't fit in the budget, and
    /// [`MemoryError::AllocationFailed`] if the allocator can't provide it.
    pub fn filled_vec<T: Clone>(
        &self,
        len: usize,
        value: T,
        purpose: &str,
    ) -> Result<(Vec<T>, MemoryReservation), MemoryError> {
        let mut values = Vec::new();
        let mut reservation = self.reserve(0, purpose)?;
        self.grow_vec(&mut values, &mut reservation, len, value, purpose)?;
        Ok((values, reservation))
    }

    /// Appends `additional` copies of `value` to `values`, whose bytes are held by `reservation`,
    /// and adds the new bytes to it.
    ///
    /// For data whose final size is known only while it is computed. `values` and `reservation` are
    /// those returned by [`filled_vec`](Self::filled_vec) of the same budget. They are unchanged after
    /// an error.
    ///
    /// # Errors
    ///
    /// The same as for [`filled_vec`](Self::filled_vec). `requested` in the error counts only the new
    /// bytes.
    ///
    /// # Panics
    ///
    /// Panics if `reservation` belongs to another budget.
    pub fn grow_vec<T: Clone>(
        &self,
        values: &mut Vec<T>,
        reservation: &mut MemoryReservation,
        additional: usize,
        value: T,
        purpose: &str,
    ) -> Result<(), MemoryError> {
        assert!(
            Arc::ptr_eq(&self.state, &reservation.budget.state),
            "the reservation belongs to another memory budget"
        );
        let bytes = additional
            .checked_mul(size_of::<T>())
            .ok_or_else(|| MemoryError::SizeOverflow {
                purpose: purpose.to_owned(),
                len: additional,
            })?;
        let mut added = self.reserve(bytes, purpose)?;
        values
            .try_reserve_exact(additional)
            .map_err(|_| MemoryError::AllocationFailed {
                purpose: purpose.to_owned(),
                requested: bytes,
            })?;
        values.resize(values.len() + additional, value);
        reservation.bytes += std::mem::take(&mut added.bytes);
        Ok(())
    }
}

/// Bytes held from a [`MemoryBudget`], given back when dropped.
#[derive(Debug)]
pub struct MemoryReservation {
    budget: MemoryBudget,
    bytes: usize,
}

impl MemoryReservation {
    /// Returns the reserved bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.budget.state.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// A tracked allocation that could not be made.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum MemoryError {
    /// The allocation would take the reserved total over the limit.
    #[error(
        "the {purpose} needs {} but only {} of the memory limit of {} are free",
        format_bytes(*requested),
        format_bytes(*available),
        format_bytes(*limit)
    )]
    ExceedsBudget {
        purpose: String,
        requested: usize,
        available: usize,
        limit: usize,
    },
    /// The size in bytes overflows `usize`.
    #[error("the {purpose} with {len} elements is too large to address")]
    SizeOverflow { purpose: String, len: usize },
    /// The allocator could not provide the memory, although it fits in the budget.
    #[error("allocating {} for the {purpose} failed", format_bytes(*requested))]
    AllocationFailed { purpose: String, requested: usize },
}

/// Formats a byte count with a binary prefix for error messages, e.g. `1.50 GiB`.
fn format_bytes(bytes: usize) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reserve_up_to_the_limit_and_release() {
        let budget = MemoryBudget::new(100);
        let first = budget.reserve(60, "first").unwrap();
        let second = budget.reserve(40, "second").unwrap();
        assert_eq!(budget.used(), 100);
        assert_eq!(
            budget.reserve(1, "third").unwrap_err(),
            MemoryError::ExceedsBudget {
                purpose: "third".to_owned(),
                requested: 1,
                available: 0,
                limit: 100,
            }
        );
        drop(first);
        assert_eq!(budget.used(), 40);
        // A clone shares the running total.
        let handle = budget.clone();
        let third = handle.reserve(60, "third").unwrap();
        assert_eq!((budget.used(), third.bytes(), second.bytes()), (100, 60, 40));
        drop((second, third));
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn test_peak() {
        let budget = MemoryBudget::new(100);
        assert_eq!(budget.peak(), 0);
        let first = budget.reserve(30, "first").unwrap();
        let second = budget.clone().reserve(40, "second").unwrap();
        drop(first);
        let _third = budget.reserve(20, "third").unwrap();
        assert!(budget.reserve(50, "too large").is_err());
        drop(second);
        assert_eq!((budget.used(), budget.peak()), (20, 70));
    }

    #[test]
    fn test_failed_reservation_takes_nothing() {
        let budget = MemoryBudget::new(10);
        let _held = budget.reserve(4, "held").unwrap();
        assert!(budget.reserve(7, "too large").is_err());
        assert_eq!(budget.used(), 4);
    }

    #[test]
    fn test_filled_vec() {
        let budget = MemoryBudget::new(1024);
        let (values, reservation) = budget.filled_vec(16, 2.5_f64, "values").unwrap();
        assert_eq!(values, vec![2.5; 16]);
        assert_eq!((reservation.bytes(), budget.used()), (128, 128));
    }

    #[test]
    fn test_grow_vec() {
        let budget = MemoryBudget::new(100);
        let (mut values, mut reservation) = budget.filled_vec(4, 1.0_f64, "values").unwrap();
        budget.grow_vec(&mut values, &mut reservation, 3, 2.0, "values").unwrap();
        assert_eq!(values, [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        assert_eq!((reservation.bytes(), budget.used()), (56, 56));

        // 44 bytes are free, so 6 more elements don't fit and nothing changes.
        let error = budget.grow_vec(&mut values, &mut reservation, 6, 3.0, "values").unwrap_err();
        assert!(matches!(
            error,
            MemoryError::ExceedsBudget {
                requested: 48,
                available: 44,
                ..
            }
        ));
        assert_eq!((values.len(), reservation.bytes(), budget.used()), (7, 56, 56));
        drop(reservation);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn test_size_overflow() {
        let error = MemoryBudget::unlimited()
            .filled_vec(usize::MAX / 4, 0.0_f64, "huge")
            .unwrap_err();
        assert_eq!(
            error,
            MemoryError::SizeOverflow {
                purpose: "huge".to_owned(),
                len: usize::MAX / 4,
            }
        );
    }

    #[test]
    fn test_unlimited_does_not_overflow_the_total() {
        let budget = MemoryBudget::unlimited();
        let _large = budget.reserve(usize::MAX - 1, "large").unwrap();
        assert!(budget.reserve(2, "more").is_err(), "the total would overflow usize");
    }

    #[test]
    fn test_error_message() {
        let budget = MemoryBudget::new(3 << 30);
        let _held = budget.reserve(1 << 30, "held").unwrap();
        let error = budget.reserve(5 << 29, "electron-repulsion tensor").unwrap_err();
        assert_eq!(
            error.to_string(),
            "the electron-repulsion tensor needs 2.50 GiB but only 2.00 GiB of the memory limit of 3.00 GiB are free"
        );
        assert_eq!(format_bytes(1023), "1023 B");
    }
}
