<!-- synced: 57ab6c9 -->
# qc_utils

Small helpers shared by the `qc_*` crates. Currently only approximate floating-point
comparison macros, copied from `coupled_chan_rs/crates/cc_math_utils` (roadmap D22).

**Depends on (internal):** none (dev: `faer` for macro tests) · **Used by:** `qc_integral` (dev)

## Files

### `src/lib.rs`
- `approx_eq!(x, y, err)` (macro) — relative `|x−y| ≤ |x|·err`, absolute if either is zero;
  NaN never equal, infinities only to themselves.
- `assert_approx_eq!` (macro) — scalar, `iter =>` (slices/arrays/vecs) and `mat =>` (anything
  with `nrows`/`ncols`/`[(i, j)]`) forms, optional format message; failing index appended.

## Verification

Unit tests copied with the macros (including faer matrix forms, ungated here).
