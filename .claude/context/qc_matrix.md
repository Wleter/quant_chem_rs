<!-- synced: 9917bee (+ uncommitted qc_matrix) -->
# qc_matrix

Dense real (`f64`) matrices for the workspace, hiding the linear-algebra backend (roadmap D26).
The backend is faer 0.24, used only inside this crate through zero-copy views of our buffers.
Numerical crates use `Matrix`, `MatrixRef`, `MatrixMut` and never name faer.

**Depends on (internal):** none; external `faer` · **Used by:** `qc_integral`

## Files

### `src/lib.rs`
Crate docs (conventions: `f64`, column-major, `(row, col)` from 0, out-of-range and shape
mismatches panic), example. Re-exports `Matrix`, `MatrixRef`, `MatrixMut`.

### `src/matrix.rs`
- `Matrix { nrows, ncols, data: Vec<f64> }` (private fields, column-major, element `(i, j)` at
  `i + j·nrows`; derives `Clone, Debug, Default, PartialEq`) — `zeros`, `identity(n)`,
  `from_fn(nrows, ncols, f)` (calls in storage order), `from_column_major(nrows, ncols, Vec)`,
  `nrows`, `ncols`, `as_slice`, `as_mut_slice`, `as_ref() -> MatrixRef`, `as_mut() ->
  MatrixMut`, `transpose() -> MatrixRef` (view), `submatrix_mut(row, col, nrows, ncols)`.
  `Index/IndexMut<(usize, usize)>` with an explicit range check (a column-major position can
  exist in the buffer for an invalid `(i, j)`). `From<&Matrix> for MatrixRef`.

### `src/view.rs`
- `MatrixRef<'a> { data, nrows, ncols, row_stride, col_stride }` (`Copy`) — invariant: one
  stride is 1 (column-major from matrices/blocks, row-major from `from_row_major_slice` and
  `transpose`). `from_column_major_slice`, `from_row_major_slice` (length must equal
  `nrows·ncols`), `nrows`, `ncols`, `transpose`, `to_owned`, `Index`; crate-private
  `to_faer()` (picks faer's column- or row-major strided constructor).
- `MatrixMut<'a> { data, nrows, ncols, col_stride }` (always column-major, possibly a block) —
  `from_column_major_slice`, `nrows`, `ncols`, `as_ref`, `into_submatrix` (slice trimmed to
  the block's span; empty block → empty slice), `copy_from(MatrixRef)`, `Index/IndexMut`;
  crate-private `into_faer()`.

### `src/ops.rs`
- `product(a, b)` (private) — asserts inner dimensions, `faer::linalg::matmul::matmul` into a
  fresh `Matrix`, `Accum::Replace`, parallelism `faer::get_global_parallelism()` (faer's
  default, as before the migration; D15 open).
- Private trait `Operand { view() }` for `Matrix`, `&Matrix`, `MatrixRef`; macro `impl_mul!`
  gives `Mul` for all 9 operand pairs (owned operands only borrowed).
- `Add`/`Sub` for `Matrix ± Matrix` and `Matrix ± &Matrix`, elementwise in the lhs buffer
  (`zip_apply`), panic on shape mismatch.

## Conventions and invariants

- Column-major everywhere owned; generated row-major reference data is wrapped with
  `MatrixRef::from_row_major_slice` or built with `Matrix::from_fn`.
- Only operations actually used are provided; add more (eigendecomposition, GEMM into an
  existing matrix) when the SCF needs them, always through faer views inside this crate.

## Verification

16 unit tests + 1 doctest: column-major layout, `from_fn` order, identity, nested submatrices
writing through, row-major views and transposes; products of every layout combination
(column-, row-major, transposed, submatrix block, owned operands) against a naive triple loop
with small integers (exact equality); empty products; panics for out-of-range indices, shape
mismatches in product/sum/copy, misfitting blocks.
