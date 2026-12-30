<!-- synced: 1e012e8 -->
# qc_tensor

Dense tensors for correlated methods (D14) and their contractions. Entry points: `Tensor4`, an owned buffer with four dimensions and its memory reservation;
`add_contraction` and `add_permuted` on the views `Labelled`, `LabelledMut`, which name indices by letters (any rank, also of a `Matrix`).
With symmetry blocks (M14): `BlockTensor` over `IndexSpace`s, `add_block_contraction`, `add_block_permuted`, `sub_blocks` / `sub_block` / `for_each_sub_block_mut` (elements with one irrep per index, as slice, dimensions and strides), `spaces`, `try_clone` with a budget. Used by `qc_orbital_integrals`, `qc_mp2` and all CCSD codes.

**Depends on (internal):** `qc_matrix`, `qc_symmetry` (`Irrep` only), `qc_utils` (`memory`) · **Used by:** `qc_integral` (`IndexSpace`), `qc_orbital_integrals`, `qc_mp2`, `qc_coupled_cluster`

## Modules

- `labelled` — the views; they carry labels and dimensions, all checks of shapes are there and in `contraction`.
- `contraction` — tries the possible orders of the three groups of indices and takes the matrix product with the fewest copied elements.
- `permutation` — the only loop over elements: adds a reordered tensor, in tiles of 16 × 16. `add_strided` does it for any strides, used for each sub-block.
- `index_space` — values of an index grouped by irrep; `from_irreps` takes `OrbitalSet::irreps`.
- `layout` — positions of the elements of a `BlockTensor`; `can_be_divided` finds out whether another division into rows and columns has the same order.
- `block_tensor`, `block_contraction` — the tensor with its views, and the two operations. The order of indices is chosen by the same `MatrixProduct::cheapest` as for dense tensors.

## Conventions and invariants

- First index fastest, so the buffer is a column-major matrix `(pq) × (rs)` for `qc_matrix` views.
- Every label is in exactly two of the three tensors: no traces, no index shared by all three.
- For a large tensor put the summed indices first (`"efab"`, not `"abef"`): reading it row by row makes the product 1.8 times slower.
- Copies are reserved from the budget and allocated per call, not reused.
- `Tensor4` and `BlockTensor` are not `Clone` (memory budget).
- Blocks: only totally symmetric tensors. The indices are divided into rows and columns at any place (`(ij|ab)`, `(d|akc)`, also none), one matrix per irrep of the rows. Orbitals have to be
  sorted by irrep. With one irrep the order is that of `Tensor4`, whatever the division.
- Nothing here assumes that an irrep is its own inverse (D57): row and column irreps are inverse to each other, and a summed index has inverse spaces in the two factors
  (`IndexSpace::inverse`). Only tested with real irreps, where the inverse is the irrep itself.
- A sum over one index of a tensor divided into pairs needs copies if more than two indices have several irreps. For the first index of a large tensor choose the division `(d|akc)`.

## Verification

- All orders of all indices of all three tensors against direct sums, exact with small integers, for sums over 0 to 4 indices; all orders of `add_permuted` with dimensions
  around the tile size; number of copies through the memory budget.
- Blocks: against the dense functions, exact, for all orders with 1, 2, 4 and 8 irreps, irreps without values and several divisions; stored order against the documented one.

## Performance

`benches/block_contraction.rs`, random numbers, 1 thread, i7-9750H, 2026-12-29, load 8–17 (noise up to a factor of 2), one irrep → blocks:

| | He–H2 plane, aug-cc-pVTZ | He2, aug-cc-pVTZ | N2, cc-pVTZ |
|---|---|---|---|
| ladder `ijef,efab` | 13.2 → 4.5 ms | 2.6 → 0.085 ms | 27 → 0.73 ms |
| ring `iakc,kcjb` | 132 → 44 µs | 43 → 13 µs | 2.4 → 0.08 ms |
| ring, three copies | 651 → 343 µs | 262 → 36 µs | 4.6 → 0.49 ms |
| `id,dakc`, pairs | 0.72 → 2.0 ms (0.33 → 0.68 in another run) | 107 → 172 µs | 1.3 → 0.93 ms |
| `id,dakc`, divided `(d\|akc)` | 1.1 → 0.13 ms | 89 → 35 µs | 1.3 → 0.27 ms |
| `iajc,bc` | 121 → 33 µs | 26 → 29 µs | 0.49 → 0.38 ms |

Dense tensors:

8 occupied, 48 empty orbitals, 1 thread, i7-9750H, 2026-12-27 with other load (~5), so only the ratios count: `ijef,efab` 18 ms (product alone 17), `ijef,abef` 32 ms,
`imae,mbej` with three copies 3.8 ms (product alone 2.5). Permuting 147,456 elements 0.27–0.37 ms.
