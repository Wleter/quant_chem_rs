<!-- synced: 23e16ef -->
# qc_tensor

Dense tensors for correlated methods (D14) and their contractions. Entry points: `Tensor4`, an owned buffer with four dimensions and its memory reservation;
`add_contraction` and `add_permuted` on the views `Labelled`, `LabelledMut`, which name indices by letters (any rank, also of a `Matrix`).
With symmetry blocks (M14): `BlockTensor` over `IndexSpace`s, `add_block_contraction`, `add_block_permuted`, `sub_blocks` / `sub_block` / `for_each_sub_block_mut` (elements with one irrep per index, as slice, dimensions and strides), `spaces`, `try_clone` with a budget. Used by `qc_orbital_integrals`, `qc_mp2` and all CCSD codes.

**Depends on (internal):** `qc_matrix`, `qc_parallel`, `qc_symmetry` (`Irrep` only), `qc_utils` (`memory`) · **Used by:** `qc_integral` (`IndexSpace`), `qc_orbital_integrals`, `qc_mp2`, `qc_coupled_cluster`

## Modules

- `labelled` — the views; they carry labels and dimensions, all checks of shapes are there and in `contraction`.
- `contraction` — tries the possible orders of the three groups of indices and takes the matrix product with the fewest copied elements.
- `permutation` — the only loop over elements: adds a reordered tensor, in tiles of 16 × 16. `add_strided` does it for any strides, used for each sub-block.
- `index_space` — values of an index grouped by irrep; `from_irreps` takes `OrbitalSet::irreps`.
- `layout` — positions of the elements of a `BlockTensor`; `for_each_common_sub_block` walks two layouts together for reordered copies, with a small table per combination of row and of column irreps instead of `locate` for each sub-block; `can_be_divided` finds out whether another division into rows and columns has the same order.
- `block_tensor`, `block_contraction` — the tensor with its views, and the two operations. The order of indices is chosen by the same `MatrixProduct::cheapest` as for dense tensors.

## Conventions and invariants

- Threads (M9.4): an argument of `add_block_contraction` (products of all irreps in one `qc_matrix::add_products`) and `add_block_permuted` (each sub-block divided by its last index, `add_strided_with`, same bits). Sub-blocks are not shared among threads, so many small ones stay serial. Dense tensors are serial, as references.
- First index fastest, so the buffer is a column-major matrix `(pq) × (rs)` for `qc_matrix` views.
- Every label is in exactly two of the three tensors: no traces, no index shared by all three.
- For a large tensor put the summed indices first (`"efab"`, not `"abef"`): reading it row by row makes the product 1.8 times slower.
- Copies are reserved from the budget and allocated per call, not reused.
- `Tensor4` and `BlockTensor` are not `Clone` (memory budget).
- Blocks: only totally symmetric tensors. The indices are divided into rows and columns at any place (`(ij|ab)`, `(d|akc)`, also none), one matrix per irrep of the rows. Orbitals have to be
  sorted by irrep. With one irrep the order is that of `Tensor4`, whatever the division.
- Irreps with `m` (M15.1, D64): in a sum `m` meets `−m`; indices are matched by irrep (`has_same_irreps`), so the order of the irreps may differ between tensors. `IndexSpace::inverse` keeps the
  positions, so it is the space of the conjugates in the same order, no longer ascending.
  - Trap: a pair `(e, f)` meets `(−e, −f)`, which for a total `m = 0` is another position in the same matrix. Matching only the irreps of the matrices would give wrong numbers silently. `SharedIndices` finds
    out whether the orders fit (always if at most one shared index has several irreps), `Usage` whether to use a tensor as stored, conjugated or copied, with the fewest copied elements.
  - Columns with inverse spaces (rows `[v, v]`, columns `[v.inverse(), v.inverse()]`) make all contractions fit without copies. For real functions `inverse()` changes nothing, so always write it.
  - `Use::Conjugated` relies on elements that don't change under `m → −m` of all indices (a documented, unchecked requirement): a transposed factor sums over the other kind of functions.
  - D68 (different orbitals for `±m`): a tensor of real numbers keeps its elements if functions and conjugates are exchanged in all its indices. The caller says with `LabelledBlocks::conjugated_if` that a view stands for that, and gives
    spaces that are then exactly inverse; the matching by irreps, which would take `−m` for the conjugate of `m`, has nothing left to decide. So `IndexSpace` needs no mark. Used by the spin-orbital CCSD.
- A sum over one index of a tensor divided into pairs needs copies if more than two indices have several irreps. For the first index of a large tensor choose the division `(d|akc)`.

## Verification

- All orders of all indices of all three tensors against direct sums, exact with small integers, for sums over 0 to 4 indices; all orders of `add_permuted` with dimensions
  around the tile size; number of copies through the memory budget.
- Irreps with `m`: conjugation-symmetric tensors against direct sums, exact, all orders of the indices, three orders of the irreps, sums over 0, 1, 2 and 4 indices, spaces with only `+m`; no copies with inverse columns.
- Blocks: against the dense functions, exact, for all orders with 1, 2, 4 and 8 irreps, irreps without values and several divisions; stored order against the documented one.

## Performance

Reordered copies with `for_each_common_sub_block`, 2026-12-30, against be44141, builds in turns, fastest of 4 (He2, N2 aug: 8) rounds, load 3–10: permutation He2 6.3 → 5.1, N2 cc-pVTZ 115 → 106 µs, ring with three copies 0.86–0.96, no copies 0.96–1.04.
CCSD iterations: O2 RCCSD 12.8 → 10.1, `rohf_ccsd` 9.7 → 7.6 ms; N2 cc-pVDZ 2.34 → 2.13, He2 0.93 → 0.86, N2 aug-cc-pVTZ 11.9 → 10.5 ms; 1 water without symmetry 0.95.
Profile of N2 cc-pVDZ, setup + 5 iterations with SCF: finding sub-blocks 15 → 6 %, copying 16 %, building layouts 5 %, allocation about 5 % (F40).

`benches/block_contraction.rs`, random numbers, 1 thread, i7-9750H, 2026-12-29, load 8–17 (noise up to a factor of 2), one irrep → blocks:

| | He–H2 plane, aug-cc-pVTZ | He2, aug-cc-pVTZ | N2, cc-pVTZ |
|---|---|---|---|
| ladder `ijef,efab` | 13.2 → 4.5 ms | 2.6 → 0.085 ms | 27 → 0.73 ms |
| ring `iakc,kcjb` | 132 → 44 µs | 43 → 13 µs | 2.4 → 0.08 ms |
| ring, three copies | 651 → 343 µs | 262 → 36 µs | 4.6 → 0.49 ms |
| `id,dakc`, pairs | 0.72 → 2.0 ms (0.33 → 0.68 in another run) | 107 → 172 µs | 1.3 → 0.93 ms |
| `id,dakc`, divided `(d\|akc)` | 1.1 → 0.13 ms | 89 → 35 µs | 1.3 → 0.27 ms |
| `iajc,bc` | 121 → 33 µs | 26 → 29 µs | 0.49 → 0.38 ms |

Parities → `m` (`axial`), M15.1, 2026-12-30, load 6–8, µs, columns inverse:

| | ladder | ring | ring, three copies | `id,dakc` divided | `iajc,bc` | permutation |
|---|---|---|---|---|---|---|
| He2 aug-cc-pVTZ | 66 → 42 | 4.9 → 4.1 | 32 → 42 | 18 → 19 | 20 → 22 | 6.5 → 7.8 |
| N2 cc-pVTZ | 517 → 240 | 62 → 35 | 462 → 418 | 220 → 205 | 292 → 264 | 126 → 109 |

The analysis of the orders (`SharedIndices`) takes about 0.9 µs per contraction, 20 % of the He2 ring, so it is skipped if all orders fit as stored, always so for real functions: no slower than d8f8267.
With `m` it is not skipped if a factor is used transposed. Copies gain little or lose with many small blocks: avoid them in the equations.

Dense tensors:

8 occupied, 48 empty orbitals, 1 thread, i7-9750H, 2026-12-27 with other load (~5), so only the ratios count: `ijef,efab` 18 ms (product alone 17), `ijef,abef` 32 ms,
`imae,mbej` with three copies 3.8 ms (product alone 2.5). Permuting 147,456 elements 0.27–0.37 ms.
