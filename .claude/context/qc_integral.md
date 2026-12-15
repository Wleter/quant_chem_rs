<!-- synced: 633e18b -->
# qc_integral

Molecular integrals over Gaussian basis functions by the McMurchie–Davidson method (roadmap D1,
M2/M3). So far: Boys function (reference path and tabulated fast path), `Shell`, Hermite `E`
coefficients, Cartesian overlap and kinetic matrices. Pure atomic units at the interface.

**Depends on (internal):** none; external `faer`, `thiserror` (dev: `qc_utils`, `criterion`) ·
**Used by:** none yet

## Files

### `src/lib.rs`
Crate docs (method, citations), module declarations. Re-exports `Shell`, `ShellError`,
`cartesian_components`, `n_cartesian`, `overlap`, `kinetic`. `test_utils` (cfg(test)).

### `src/shell.rs`
- `Shell { center, l: usize, exponents, coefficients }` (private fields, accessors) —
  `new(center, l, exponents, coefficients) -> Result<_, ShellError>`. Input coefficients are
  for normalised primitives (BSE convention); stored coefficients multiply unnormalised
  `x^l exp(−α r²)` and include primitive norm and contraction renormalisation so that
  `⟨x^l|x^l⟩ = 1` (axial convention, D4). `n_cartesian()`.
- `ShellError::{NoPrimitives, LengthMismatch, NonFiniteCenter, InvalidExponent,
  NonFiniteCoefficient, ZeroNorm}` (ZeroNorm also covers a non-finite norm).
- `n_cartesian(l)`, `cartesian_components(l)` — iterator of `[i, j, k]`, descending `i` then `j`
  (PySCF order).
- `axial_norm(l, s)` (private) — `∫ x^{2l} exp(−s r²) d³r`.

### `src/hermite.rs` (private)
`HermiteE` — table `E_t^{ij}` for one primitive pair and direction, layout
`((i (j_max+1) + j) t_len + t)`, `t_len = i_max + j_max + 1`. `compute(i_max, j_max, a, b,
x_ab)` reuses the buffer (no allocation once grown); raises `i` along `j = 0`, then `j` per `i`.
`get(i, j, t)` (zero for `t > i + j`).

### `src/one_electron.rs`
- `overlap(&[Shell]) -> Mat<f64>`, `kinetic(&[Shell]) -> Mat<f64>` (Cartesian, shell order).
- `symmetric_matrix(shells, extra_j, primitive)` (private) — loops over shell pairs `a ≤ b`,
  fills both triangles; one `[HermiteE; 3]` and one block buffer reused for all pairs.
- `shell_pair_block` (private) — per primitive pair: three `HermiteE::compute`, prefactor
  `c_a c_b (π/p)^{3/2}`, closure per component pair. Kinetic: Laplacian on ket,
  `4β² S_{i,j+2} − 2β(2j+1) S_{ij} + j(j−1) S_{i,j−2}` per direction (`extra_j = 2`).

### `src/one_electron/reference_values.rs` (cfg(test), generated, `rustfmt::skip`)
`H2O_STO3G` and `HIGH_L` (`test_utils::System`: shells + row-major S, T). PySCF 2.15.1,
`cart=True`, bohr, converted to axial normalisation (`√((2l+1)/(4π))` per `l ≥ 2` index).
Regenerate with `uv run reference_scripts/one_electron_integrals.py >
crates/qc_integral/src/one_electron/reference_values.rs`.

### `src/test_utils.rs` (cfg(test))
`ShellData`, `System { shells, overlap, kinetic }` with `shells()`, `n_functions()`,
`matrix(values)`.

### `src/boys.rs`
- `boys_reference(t, values: &mut [f64])` (fn) — `F_0..F_{len−1}(T)`, no tables; series for
  `F_{m_max}` + downward recursion when `T < asymptotic_switch(m_max)`, else `asymptotic`.
  Panics on negative/non-finite `t`; empty slice is a no-op.
- `ASYMPTOTIC_T_MIN = 50`, `ASYMPTOTIC_T_PER_M = 2` (consts), `asymptotic_switch(m_max)` —
  switch point `50 + 2 m_max`; dropped `Γ(m+½,T)/Γ(m+½)` < 1e-18 there for m = 0, 16, 32, 64.
- Shared private helpers used by both paths: `assert_valid_argument`, `downward_recursion(t,
  exp_t, values)`, `asymptotic(t, values)` (`F_0 = ½√(π/T)`, `F_m = F_{m−1}(2m−1)/(2T)`).
- `series_sum(m, t)` (private) — `exp(T) F_m(T)` series with geometric tail-bound stop (~2T
  terms); termination argument in a comment inside.
- Re-exports `BoysTable`.

### `src/boys/table.rs`
- `BoysTable` (struct) — `new(m_max)`, `m_max()`, `evaluate(t, values)`. Grid `T_i = 0.1 i` up
  to `asymptotic_switch(m_max) + 0.1`, rows of `m_max + 8` orders (row-major, contiguous per
  grid point) from `boys_reference`. Evaluate: 8-term Taylor (Horner, `INV_K` reciprocals)
  around nearest grid point for `F_n`, then `downward_recursion`; asymptotic for
  `T ≥ asymptotic_switch(n)`. Panics if `n > m_max` or bad `t`. Manual `Debug` (no values).
  Memory `(m_max + 8)(501 + 20 m_max)` doubles (365 kB for 32).

### `src/boys/reference_values.rs` (cfg(test), generated, `rustfmt::skip`, clippy `excessive_precision` allowed)
`M_MAX = 32`, `VALUES: &[(T, [F_0..F_32])]` on 36 `T` points incl. both sides of every switch
point for `m_max ∈ {0, 1, 4, 8, 16, 32}`. Regenerate with
`uv run reference_scripts/boys_reference.py > crates/qc_integral/src/boys/reference_values.rs`.

### `benches/boys.rs`
criterion: reference vs. table for `n ∈ {0, 4, 16}`, 1024 quasi-random `T` in `[0, 40)`
(tabulated) and `[200, 1000)` (asymptotic).

## Conventions and invariants

- Cartesian axial normalisation for every `l` (`⟨x^i y^j z^k|·⟩ = (2i−1)!!(2j−1)!!(2k−1)!!/(2l−1)!!`);
  differs from PySCF by `√(4π/(2l+1))` per function for `l ≥ 2` (D4).
- Hermite recurrences with `X_PA = −b X_AB / p`, `X_PB = a X_AB / p`, `X_AB = A − B`.

- `F_m(T) = ∫₀¹ t^{2m} exp(−T t²) dt`; output slice length defines the highest order.
- Grid points are always computed as `i as f64 * GRID_SPACING` in both `new` and `evaluate`.

## Verification

- One-electron (M2.3): s–s closed forms for S and T (1e-12 rel.), diagonal normalisation
  identity for `l ≤ 5`, `HermiteE` vs. trapezoidal quadrature (overlaps and first moments,
  1e-12), top coefficient `E_{i+j}^{ij}`, PySCF S and T for H2O STO-3G and the s–g/p–f
  two-centre `HIGH_L` system: worst absolute deviation 1.4e-14 (T diagonal ≈ 29 Eₕ), tested
  absolutely at 1e-13 because small off-diagonal elements carry cancellation (relative 1.6e-12
  on an element of 2e-5). Reversed shell order gives the permuted matrices (bra/ket swap).

- `boys_reference` vs. mpmath (50 digits), `m ≤ 32`, `0 ≤ T ≤ 1e5`: worst relative error
  2.8e-15 (T = 1e5, m = 31, asymptotic upward product); series branch worst 2.4e-15
  (T = 81.999, m = 32). Test tolerance 1e-14.
- `BoysTable` vs. mpmath: < 3e-15 (tested at 3e-15); vs. reference on a dense incommensurate
  grid (step 0.0037) across all switch points: worst 4.3e-15 (tested at 1e-14).
- `F_m(0) = 1/(2m+1)` exactly; downward recursion identity in both branches; monotonic in `m`, `T`.

## Performance

Baseline (2026-12-14, AMD Ryzen 9 7950X, 1 thread, release), ns per evaluation of `F_0..F_n`:

| n | reference, T < 40 | table, T < 40 | reference, T ∈ [200, 1000) | table, same |
|---|---|---|---|---|
| 0 | 95 | 8.6 | 2.7 | 3.0 |
| 4 | 96 | 20.4 | 4.4 | 4.6 |
| 16 | 122 | 45.8 | 9.3 | 9.6 |

Table cost for larger `n` is dominated by the dependent chain of divisions by `2m + 1` in
`downward_recursion` (and one `exp`). Possible next step: precomputed reciprocals. Not yet
compared with libcint/PySCF Boys timings.
