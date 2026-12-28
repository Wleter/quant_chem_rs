<!-- synced: 5f52ecd -->
# qc_tensor

Dense tensors for correlated methods (D14) and their contractions. Entry points: `Tensor4`, an owned buffer with four dimensions and its memory reservation;
`add_contraction` and `add_permuted` on the views `Labelled`, `LabelledMut`, which name indices by letters (any rank, also of a `Matrix`).

**Depends on (internal):** `qc_matrix`, `qc_utils` (`memory`) · **Used by:** `qc_orbital_integrals`, `qc_mp2`, `qc_coupled_cluster`

## Modules

- `labelled` — the views; they carry labels and dimensions, all checks of shapes are there and in `contraction`.
- `contraction` — tries the possible orders of the three groups of indices and takes the matrix product with the fewest copied elements.
- `permutation` — the only loop over elements: adds a reordered tensor, in tiles of 16 × 16.

## Conventions and invariants

- First index fastest, so the buffer is a column-major matrix `(pq) × (rs)` for `qc_matrix` views.
- Every label is in exactly two of the three tensors: no traces, no index shared by all three.
- For a large tensor put the summed indices first (`"efab"`, not `"abef"`): reading it row by row makes the product 1.8 times slower.
- Copies are reserved from the budget and allocated per call, not reused.
- `Tensor4` is not `Clone` (memory budget). Symmetry blocks (todo, high priority) are not designed yet; the plan is a tensor of blocks above these functions, as
  the spin blocks of CCSD.

## Verification

- All orders of all indices of all three tensors against direct sums, exact with small integers, for sums over 0 to 4 indices; all orders of `add_permuted` with dimensions
  around the tile size; number of copies through the memory budget.

## Performance

8 occupied, 48 empty orbitals, 1 thread, i7-9750H, 2026-12-27 with other load (~5), so only the ratios count: `ijef,efab` 18 ms (product alone 17), `ijef,abef` 32 ms,
`imae,mbej` with three copies 3.8 ms (product alone 2.5). Permuting 147,456 elements 0.27–0.37 ms.
