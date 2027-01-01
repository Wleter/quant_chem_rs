<!-- synced: 4b2dd33 -->
# qc_matrix

Dense real (`f64`) matrices for the workspace, hiding the linear-algebra backend (roadmap D26).
The backend is faer 0.24, used only inside this crate through zero-copy views of our buffers.
Entry points: `Matrix`, `MatrixRef`, `MatrixMut`, `*`, `+`, `-`, `MatrixRef::symmetric_eigen`.

**Depends on (internal):** `qc_parallel` (dev: `qc_utils`) · external `faer`, `thiserror` · **Used by:**
every numerical crate and `qc_calculation`

## Modules

- `matrix` — owned `Matrix` (constructors, indexing, views, `columns`, `submatrix_mut`,
  `elementwise_dot`, `add_scaled`, `max_abs`, which returns NaN if any element is NaN).
- `view` — `MatrixRef` (strided, read-only; `columns(range)` for a part of the vectors), `MatrixMut` (column-major, possibly a block);
  crate-private conversions to faer views.
- `ops` — `add_product`, `add_gram` of `Matrix` and `MatrixMut` (`± aᵀa`, lower triangle computed, then mirrored; both in place), `MatrixMut::copy_from_product` (overwrites, for reused buffers); `Mul` for every pair of `Matrix`/`&Matrix`/`MatrixRef` (private `Operand` trait and a
  macro), `Add`/`Sub` for `Matrix ± Matrix`/`&Matrix`.
- `products` — `add_products`: several `Product`s (target, `a`, `b`) together divided among `Threads`, by rows or columns of the targets (M9.4). `add_gram`: `± aᵀa` in square tiles, each below the diagonal copied to its mirror image by the same thread (M9.5).
- `packed` — `unpack_symmetric`, several packed symmetric matrices into one block for products; `interleave_columns` does the same for full ones; used by the J/K builders with vectors and the transformations.
- `eigen` — `symmetric_eigen` (ascending eigenvalues), `SymmetricEigen`, `EigenError`.

## Conventions and invariants

- Column-major everywhere owned; element `(i, j)` at `i + j·nrows`. `(row, col)` from 0;
  out-of-range indices and shape mismatches panic. Indexing checks `(i, j)` explicitly, because
  a valid buffer position can belong to an invalid `(i, j)`.
- `MatrixRef` invariant: one stride is 1 (column-major from matrices/blocks, row-major from
  `from_row_major_slice` and `transpose`). Generated row-major reference data is wrapped with
  `from_row_major_slice` or built with `Matrix::from_fn` (called in storage order).
- Operators and methods run on one thread (author, 2026-12-26): faer without its feature `rayon`, products with `Par::Seq`. Only `add_products` and `add_gram` of `products` use threads, with our own division, so faer's parallel products (possible wrong elements, D15) are never used.
- `add_products`: at most one part per thread, since each packs its factors again, so the parts depend on the number of threads and equal bits are not guaranteed (equal in all cases tried; parts are whole kernels, 24 rows or 8 columns). At least 2¹⁸ multiplications per part.
- `symmetric_eigen` reads the lower triangle only and doesn't check symmetry. Two cases are
  handled before calling faer 0.24.4: an empty matrix (its eigensolver overflows on `n = 0`) and
  infinite/NaN elements (`EigenError::NotFinite`).
- Only operations actually used are provided; add more (e.g. GEMM into an existing matrix) when
  needed, always through faer views inside this crate.

## Verification

Column-major layout, `from_fn` order, nested blocks writing through, row-major views and
transposes; products of every layout combination (column-, row-major, transposed, block, owned)
against a naive triple loop with small integers (exact); empty products; panics for
out-of-range indices and shape mismatches.

Eigendecomposition: closed-form eigenvalues of the second-difference matrix up to `n = 60`,
`U λ Uᵀ = A` and `UᵀU = 1` (tested 1e-13), degenerate eigenvalues, row-major input.
