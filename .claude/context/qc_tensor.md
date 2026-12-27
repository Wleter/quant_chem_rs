<!-- synced: 992eba5 -->
# qc_tensor

Dense tensors for correlated methods (D14). So far only `Tensor4`, an owned buffer with four dimensions and its memory reservation.

**Depends on (internal):** `qc_utils` (`memory`) · **Used by:** `qc_orbital_integrals`, `qc_mp2`

## Conventions and invariants

- First index fastest, so the buffer is a column-major matrix `(pq) × (rs)` for `qc_matrix` views. Contractions are to be written as matrix products over such
  views; only what is used is provided (no arithmetic or permutations yet).
- Not `Clone` (memory budget). Symmetry blocks (todo, high priority) are not designed yet; consider them before CCSD.
