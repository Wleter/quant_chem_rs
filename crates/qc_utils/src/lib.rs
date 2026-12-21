//! Small helpers shared by the `qc_*` crates.
//!
//! - The approximate floating-point comparison macros [`approx_eq!`] and [`assert_approx_eq!`],
//!   copied from `cc_math_utils` of the sibling project `coupled_chan_rs`.
//! - With feature `input`: `input::deserialize_validated`, which checks input sections against
//!   their generated JSON Schema before deserialising them.
//! - With feature `memory`: `memory::MemoryBudget`, which tracks and limits the total size of the
//!   large allocations of a calculation.
//! - With feature `file-hash`: `file_hash::file_sha256`, the hashes that resolved inputs record for
//!   the files they read.

#[cfg(feature = "file-hash")]
pub mod file_hash;
#[cfg(feature = "input")]
pub mod input;
#[cfg(feature = "memory")]
pub mod memory;

/// Asserts that two `f64` values are approximately equal in the sense of [`approx_eq!`].
///
/// Like [`assert_eq!`], it accepts an optional message with format arguments, which is only
/// evaluated on failure.
///
/// # Syntax
///
/// - `assert_approx_eq!(x, y, err)` for single element
/// - `assert_approx_eq!(x, y, err, "format {}", args)` with a custom message
/// - `assert_approx_eq!(iter => x, y, err)` for all elements of slices, arrays or vectors
/// - `assert_approx_eq!(mat => x, y, err)` for all elements of matrices (anything with
///   `nrows`/`ncols` and `[(i, j)]` indexing)
///
/// The `iter`/`mat` forms accept a custom message too; the failing index is appended to it.
///
/// # Absolute comparison
///
/// Every form compares absolutely, `|x - y| <= err`, with `abs` in front:
///
/// - `assert_approx_eq!(abs => x, y, err)`
/// - `assert_approx_eq!(abs iter => x, y, err)`
/// - `assert_approx_eq!(abs mat => x, y, err)`
///
/// Use it when the error does not scale with the single element, e.g. for matrices whose small
/// elements are sums of large cancelling terms.
///
/// # Examples
///
/// ```
/// use qc_utils::assert_approx_eq;
///
/// assert_approx_eq!(2.0, 2.0 + 1e-12, 1e-11);
/// // The relative error of the second element is 1e-4, its absolute error 1e-14.
/// assert_approx_eq!(abs iter => [1.0, 1e-10], [1.0, 1.0001e-10], 1e-13, "row {}", 0);
/// ```
#[macro_export]
macro_rules! assert_approx_eq {
    (abs iter => $($rest:tt)+) => { $crate::assert_approx_eq!(@iter [abs =>] $($rest)+) };
    (abs mat => $($rest:tt)+) => { $crate::assert_approx_eq!(@mat [abs =>] $($rest)+) };
    (abs => $($rest:tt)+) => { $crate::assert_approx_eq!(@scalar [abs =>] $($rest)+) };
    (iter => $($rest:tt)+) => { $crate::assert_approx_eq!(@iter [] $($rest)+) };
    (mat => $($rest:tt)+) => { $crate::assert_approx_eq!(@mat [] $($rest)+) };

    // Internal arms, `@form [mode] arguments`. The mode is the prefix passed on to `approx_eq!`:
    // `abs =>` for absolute comparison, empty for relative.
    (@tolerance []) => { "tolerance" };
    (@tolerance [abs =>]) => { "absolute tolerance" };
    (@iter [$($mode:tt)*] $x:expr, $y:expr, $err:expr $(,)?) => {{
        let (x, y) = (&$x, &$y);
        assert_eq!(x.len(), y.len(), "lengths differ");

        for (i, (x, y)) in x.iter().zip(y.iter()).enumerate() {
            $crate::assert_approx_eq!(@scalar [$($mode)*] *x, *y, $err, "at index {i}");
        }
    }};
    (@iter [$($mode:tt)*] $x:expr, $y:expr, $err:expr, $($arg:tt)+) => {{
        let (x, y) = (&$x, &$y);
        assert_eq!(x.len(), y.len(), "lengths differ: {}", format_args!($($arg)+));

        for (i, (x, y)) in x.iter().zip(y.iter()).enumerate() {
            $crate::assert_approx_eq!(@scalar [$($mode)*] *x, *y, $err, "{} (at index {i})", format_args!($($arg)+));
        }
    }};
    (@mat [$($mode:tt)*] $x:expr, $y:expr, $err:expr $(,)?) => {{
        let (x, y) = (&$x, &$y);
        assert_eq!((x.nrows(), x.ncols()), (y.nrows(), y.ncols()), "shapes differ");

        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                $crate::assert_approx_eq!(@scalar [$($mode)*] x[(i, j)], y[(i, j)], $err, "at ({i}, {j})");
            }
        }
    }};
    (@mat [$($mode:tt)*] $x:expr, $y:expr, $err:expr, $($arg:tt)+) => {{
        let (x, y) = (&$x, &$y);
        assert_eq!(
            (x.nrows(), x.ncols()),
            (y.nrows(), y.ncols()),
            "shapes differ: {}",
            format_args!($($arg)+)
        );

        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                $crate::assert_approx_eq!(
                    @scalar [$($mode)*] x[(i, j)], y[(i, j)], $err, "{} (at ({i}, {j}))", format_args!($($arg)+)
                );
            }
        }
    }};
    (@scalar [$($mode:tt)*] $x:expr, $y:expr, $err:expr $(,)?) => {{
        let (x, y, err) = ($x, $y, $err);
        if !$crate::approx_eq!($($mode)* x, y, err) {
            panic!(
                "assertion `left ≈ right` failed ({} {err:e})\n  left: {x:e}\n right: {y:e}",
                $crate::assert_approx_eq!(@tolerance [$($mode)*])
            )
        }
    }};
    (@scalar [$($mode:tt)*] $x:expr, $y:expr, $err:expr, $($arg:tt)+) => {{
        let (x, y, err) = ($x, $y, $err);
        if !$crate::approx_eq!($($mode)* x, y, err) {
            panic!(
                "assertion `left ≈ right` failed ({} {err:e}): {}\n  left: {x:e}\n right: {y:e}",
                $crate::assert_approx_eq!(@tolerance [$($mode)*]),
                format_args!($($arg)+)
            )
        }
    }};

    ($x:expr, $y:expr, $err:expr $(,)?) => { $crate::assert_approx_eq!(@scalar [] $x, $y, $err) };
    ($x:expr, $y:expr, $err:expr, $($arg:tt)+) => { $crate::assert_approx_eq!(@scalar [] $x, $y, $err, $($arg)+) };
}

#[macro_export]
/// Checks whether two `f64` values are approximately equal.
///
/// The check is relative to the first argument, `|x - y| <= |x| err`, unless either value is
/// zero, where it is absolute, `|x - y| <= err`. With `abs` it is always absolute. Non-finite
/// values are only equal to themselves (infinities of the same sign); NaN is never equal.
///
/// # Syntax
///
/// - `approx_eq!(x, y, err)`
/// - `approx_eq!(abs => x, y, err)`
macro_rules! approx_eq {
    (abs => $x:expr, $y:expr, $err:expr) => {{
        let (x, y): (f64, f64) = ($x, $y);

        // Equal infinities have a NaN difference. An infinite difference must fail even for an
        // infinite tolerance.
        x == y || (x.is_finite() && y.is_finite() && (x - y).abs() <= $err)
    }};
    ($x:expr, $y:expr, $err:expr) => {{
        let (x, y): (f64, f64) = ($x, $y);
        let scale = if x == 0. || y == 0. { 1. } else { x.abs() };

        $crate::approx_eq!(abs => x, y, scale * $err)
    }};
}

#[cfg(test)]
mod tests {
    /// Minimal matrix for the `mat =>` form, which needs only `nrows`, `ncols` and `[(i, j)]`.
    #[derive(Clone)]
    struct Grid {
        rows: Vec<Vec<f64>>,
    }

    impl Grid {
        fn new<const R: usize, const C: usize>(rows: [[f64; C]; R]) -> Self {
            Self {
                rows: rows.iter().map(|r| r.to_vec()).collect(),
            }
        }

        fn nrows(&self) -> usize {
            self.rows.len()
        }

        fn ncols(&self) -> usize {
            self.rows.first().map_or(0, Vec::len)
        }
    }

    impl std::ops::Index<(usize, usize)> for Grid {
        type Output = f64;

        fn index(&self, (i, j): (usize, usize)) -> &f64 {
            &self.rows[i][j]
        }
    }

    #[test]
    fn test_approx_eq() {
        assert!(approx_eq!(1f64, 1.0 + 1e-10, 1e-9));
        assert!(!approx_eq!(1f64, 1.0 + 1e-8, 1e-9));
        assert!(approx_eq!(-1e10f64, -1e10 - 1., 1e-9));
        // absolute when either side is zero
        assert!(approx_eq!(0.0, 0.0, 1e-9));
        assert!(approx_eq!(0.0, 1e-10, 1e-9));
        assert!(approx_eq!(-1e-10, 0.0, 1e-9));
        assert!(!approx_eq!(0.0, 1e-8, 1e-9));
        // relative otherwise, even for tiny values
        assert!(!approx_eq!(1e-10, 2e-10, 1e-9));

        assert!(approx_eq!(f64::INFINITY, f64::INFINITY, 1e-9));
        assert!(!approx_eq!(f64::INFINITY, 1e300, 1e-9));
        assert!(!approx_eq!(f64::INFINITY, f64::NEG_INFINITY, 1e-9));
        assert!(!approx_eq!(f64::NAN, f64::NAN, 1e-9));
        assert!(!approx_eq!(1.0, f64::NAN, 1e-9));

        assert_approx_eq!(1.0, 1.0 + 1e-10, 1e-9);
        assert_approx_eq!(0.0, 1e-10, 1e-9, "absolute at zero");
        assert_approx_eq!(iter => vec![1.0, 2.0], [1.0, 2.0 + 1e-10], 1e-9);
        assert_approx_eq!(iter => [0.0, 2.0], &[1e-10, 2.0][..], 1e-9, "case {}", 1);
    }

    #[test]
    fn test_approx_eq_absolute() {
        // Not scaled by the values, neither for small nor for large ones.
        assert!(approx_eq!(abs => 1e-10, 2e-10, 1e-9));
        assert!(!approx_eq!(1e-10, 2e-10, 1e-9));
        assert!(!approx_eq!(abs => 1e10, 1e10 + 1.0, 1e-9));
        assert!(approx_eq!(1e10, 1e10 + 1.0, 1e-9));
        assert!(approx_eq!(abs => 0.0, -1e-10, 1e-9));
        assert!(!approx_eq!(abs => 0.0, 1e-8, 1e-9));

        assert!(approx_eq!(abs => f64::INFINITY, f64::INFINITY, 1e-9));
        assert!(!approx_eq!(abs => f64::INFINITY, 1.0, f64::INFINITY));
        assert!(!approx_eq!(abs => f64::NAN, f64::NAN, 1e-9));

        assert_approx_eq!(abs => 1e-10, 2e-10, 1e-9);
        assert_approx_eq!(abs => 1e-10, 2e-10, 1e-9, "case {}", 1);
        assert_approx_eq!(abs iter => [1e-10, 1.0], vec![2e-10, 1.0], 1e-9);
        let x = Grid::new([[1e-10, 1.0]]);
        assert_approx_eq!(abs mat => x, Grid::new([[2e-10, 1.0]]), 1e-9);
    }

    #[test]
    #[should_panic(expected = "failed (absolute tolerance 1e-9)\n  left: 1e1")]
    fn test_assert_approx_eq_absolute_fails() {
        // Relative error 5e-10, absolute error 5e-9.
        assert_approx_eq!(abs => 10.0, 10.0 + 5e-9, 1e-9);
    }

    #[test]
    #[should_panic(expected = "failed (absolute tolerance 1e-9): grid 2 (at index 1)")]
    fn test_assert_approx_eq_absolute_iter_message() {
        assert_approx_eq!(abs iter => [1.0, 10.0], [1.0, 10.0 + 5e-9], 1e-9, "grid {}", 2);
    }

    #[test]
    #[should_panic(expected = "failed (absolute tolerance 1e-9): step 7 (at (1, 0))")]
    fn test_assert_approx_eq_absolute_mat_message() {
        let x = Grid::new([[1.0], [10.0]]);

        assert_approx_eq!(abs mat => x, Grid::new([[1.0], [10.0 + 5e-9]]), 1e-9, "step {}", 7);
    }

    #[test]
    #[should_panic(expected = "assertion `left ≈ right` failed (tolerance 1e-9)\n  left: 1e0")]
    fn test_assert_approx_eq_fails() {
        assert_approx_eq!(1.0, 1.0 + 1e-8, 1e-9);
    }

    #[test]
    #[should_panic(expected = "failed (tolerance 1e-9): case 3 of 4\n")]
    fn test_assert_approx_eq_message() {
        let total = 4;
        assert_approx_eq!(1.0, 1.0 + 1e-8, 1e-9, "case {} of {total}", 3);
    }

    #[test]
    #[should_panic(expected = "failed")]
    fn test_assert_approx_eq_nan_fails() {
        assert_approx_eq!(f64::NAN, f64::NAN, 1e-9);
    }

    #[test]
    #[should_panic(expected = "lengths differ")]
    fn test_assert_approx_eq_iter_length() {
        assert_approx_eq!(iter => vec![1.0, 2.0], [1.0], 1e-9);
    }

    #[test]
    #[should_panic(expected = "failed (tolerance 1e-9): grid 2 (at index 1)")]
    fn test_assert_approx_eq_iter_message() {
        assert_approx_eq!(iter => [1.0, 2.0], [1.0, 2.1], 1e-9, "grid {}", 2);
    }

    #[test]
    fn test_assert_approx_eq_mat() {
        let x = Grid::new([[1.0, 0.0], [2.0, 3.0]]);

        assert_approx_eq!(mat => x, Grid::new([[1.0, 1e-10], [2.0, 3.0 + 1e-9]]), 1e-9);
        assert_approx_eq!(mat => x, x.clone(), 1e-9, "same matrix");
    }

    #[test]
    #[should_panic(expected = "failed (tolerance 1e-9): step 7 (at (1, 0))")]
    fn test_assert_approx_eq_mat_message() {
        let x = Grid::new([[1.0, 0.0], [2.0, 3.0]]);

        assert_approx_eq!(mat => x, Grid::new([[1.0, 0.0], [2.1, 3.0]]), 1e-9, "step {}", 7);
    }

    #[test]
    #[should_panic(expected = "shapes differ")]
    fn test_assert_approx_eq_mat_shape() {
        assert_approx_eq!(mat => Grid::new([[0.0; 2]; 2]), Grid::new([[0.0; 3]; 2]), 1e-9);
    }
}
