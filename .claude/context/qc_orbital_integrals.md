<!-- synced: b85c9bf -->
# qc_orbital_integrals

Electron-repulsion integrals over orbitals (F13, M10). Entry points: `transform`, `EriSource` (exact tensor or vectors). The frozen core (D35) will live here too.

**Depends on (internal):** `qc_integral`, `qc_matrix`, `qc_shell`, `qc_tensor`, `qc_utils` (dev: `qc_basis`, `criterion`) · **Used by:** `qc_mp2`

## Modules

- `transform` — `(pq|rs)` from an `EriTensor` or `EriFactors` for four independent sets of orbitals. `transform/reference_values.rs` from
  `uv run reference_scripts/orbital_integrals.py`.
- `benches/transform.rs` — criterion, `(ia|jb)`.

## Conventions and invariants

- The pair `kl` is transformed first, for each packed pair `ij`, then `ij` for each `rs`: the result of the second half is then contiguous in `Tensor4`.
- `unpack_symmetric` puts the batch index between the two function indices, so each half is two matrix products per batch, without a loop over pairs.
- The half-transformed integrals fill what the budget has left, for as many orbitals `s` as fit; each part repeats the whole first half.
- Vectors: `B_pq,P` for as many `P` as the budget has room for, then one product per part; no repeated work. If `pq` and `rs` are the same matrices (pointer comparison),
  `B` is computed once and `add_gram` does half the product; copies of the same orbitals only cost time.
- Cheapest with the smaller set of each pair first; the caller orders the sets.

## Verification

- H2O cc-pVDZ vs. PySCF 2.15.1 `ao2mo`, element by element with coefficients given by a formula (no arbitrary signs): below 5e-13 for elements up to 70 (tested 1e-12).
- Direct `N⁴` sums (1e-13), permutational symmetry, identity coefficients (exact), split by the memory budget.
- Vectors: definition with a coarse threshold (1e-13), Cholesky 1e-12 vs. the PySCF elements (1e-10), same-pair path = general path, split by the budget.

## Performance

`(ia|jb)`, N/5 occupied, 1 thread, i7-9750H, 2026-12-27 with other load (~8), so only the ratios count: 0.44, 12, 340 ms at N = 24, 50, 100.
Batches of 8, 16 and 32 pairs are equal within the noise; 64 and 256 are up to 1.7 and 2.6 times slower than 16. Not profiled, not compared with PySCF.
