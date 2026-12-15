<!-- synced: 400296b (+ uncommitted M3.2a) -->
# qc_integral

Molecular integrals over Gaussian basis functions by the McMurchie–Davidson method (roadmap D1,
M2/M3). So far: Boys function (reference path and tabulated fast path), `Shell` (Cartesian or
spherical), Hermite `E` coefficients and `R_{tuv}`, overlap, kinetic and point-charge potential
matrices, Cartesian→spherical transformation, reference ERI kernel for one shell quartet,
in-core 8-fold packed `EriTensor` with Schwarz screening. Pure atomic units at the interface.

**Depends on (internal):** `qc_matrix`, `qc_utils` (feature `memory`; tests use its macros); external
`thiserror` (dev: `criterion`) ·
**Used by:** none yet

## Files

### `src/lib.rs`
Crate docs (method, citations), module declarations. Re-exports `Shell`, `ShellKind`,
`ShellError`, `cartesian_components`, `n_cartesian`, `overlap`, `kinetic`,
`nuclear_attraction`, `PointCharge`, `EriTensor`. `test_utils` (cfg(test)).

### `src/shell.rs`
- `Shell { center, l: usize, kind, exponents, coefficients }` (private fields, accessors) —
  `new(center, l, kind, exponents, coefficients) -> Result<_, ShellError>`. Input coefficients
  are for normalised primitives (BSE convention); stored coefficients multiply unnormalised
  `x^l exp(−α r²)` and include primitive norm and contraction renormalisation so that
  `⟨x^l|x^l⟩ = 1` (axial convention, D4), independent of `kind`. `n_functions()` (by kind),
  `n_cartesian()`.
- `ShellKind::{Cartesian, Spherical}` (`Copy`, `Eq`, `Hash`).
- `odd_double_factorial(n) = (2n−1)!!` (crate-private, used by `axial_norm`, `spherical`).
- `ShellError::{NoPrimitives, LengthMismatch, NonFiniteCenter, InvalidExponent,
  NonFiniteCoefficient, ZeroNorm}` (ZeroNorm also covers a non-finite norm).
- `n_cartesian(l)`, `cartesian_components(l)` — iterator of `[i, j, k]`, descending `i` then `j`
  (PySCF order).
- `function_offsets(&[Shell]) -> Vec<usize>` (crate-private) — first function index per shell;
  used by `one_electron::symmetric_matrix` and `EriTensor::compute`.
- `axial_norm(l, s)` (private) — `∫ x^{2l} exp(−s r²) d³r`.

### `src/hermite.rs` (private)
`HermiteE` — table `E_t^{ij}` for one primitive pair and direction, layout
`((i (j_max+1) + j) t_len + t)`, `t_len = i_max + j_max + 1`. `compute(i_max, j_max, a, b,
x_ab)` reuses the buffer (no allocation once grown); raises `i` along `j = 0`, then `j` per `i`.
`get(i, j, t)` (zero for `t > i + j`).
`HermiteCoulomb` — `R^n_{tuv}` table, layout `((n dim + t) dim + u) dim + v`, `dim = n_max + 1`;
`compute(p, pc = P − C, boys = F_0..F_{n_max})`: `R^n_000 = (−2p)^n F_n`, then levels
`n_max−1..0`, each `tuv` raised in its first non-zero direction (`raised`, private).
`values()` — the `n = 0` block (`(t dim + u) dim + v`). Buffer reused.

### `src/spherical.rs` (private)
- `cartesian_to_spherical(l) -> Matrix` — `(2l+1) × n_cart`, row `m + l` = normalised real
  solid harmonic `S_lm` in Cartesian components; identity for `l ≤ 1` (p stays `x, y, z`).
  HJO 6.4 polynomial (signs only) then numerical row normalisation with `component_overlap`
  (axial convention). Matches PySCF order and signs (tested to g).
- Private: `cartesian_index(l, [i, j, k]) = (l−i)(l−i+1)/2 + k`, `component_overlap`,
  `binomial`.

### `src/one_electron.rs`
- `PointCharge { charge, position }` (pub fields, `Copy`; charge > 0 for nuclei, bohr).
- `overlap(&[Shell])`, `kinetic(&[Shell])`, `nuclear_attraction(&[Shell], &[PointCharge])`
  `-> Matrix` (Cartesian, shell order). `nuclear_attraction` asserts finite positions and
  builds a `BoysTable::new(2 l_max)` per call (~0.1 ms).
- Private trait `PrimitiveIntegral { const EXTRA_J; prepare(&PrimitivePair) -> factor;
  integral(e, a, b) }` with impls `Overlap`, `Kinetic` (Laplacian on ket,
  `4β² S_{i,j+2} − 2β(2j+1) S_{ij} + j(j−1) S_{i,j−2}`, `EXTRA_J = 2`), `NuclearAttraction`
  (`prepare` sums `Z_C R_{tuv}(P − C)` over all charges into `weighted`, factor `−2π/p`;
  `integral` = `Σ_{tuv} E_t E_u E_v weighted_tuv`). `PrimitivePair { beta, p, center, l_total }`.
- `symmetric_matrix(shells, &mut operator)` (private) — offsets by `n_functions`; loops over
  shell pairs `a ≤ b`, Cartesian block → `C_a · block · C_bᵀ` (`qc_matrix` products, allocates small
  matrices per pair; only for spherical shells with `l ≥ 2`, transformations precomputed per
  `l`), fills both triangles; one `[HermiteE; 3]` and one block buffer reused for all pairs.
- `shell_pair_block` (private) — per primitive pair: three `HermiteE::compute`, `prepare`,
  then `integral` per component pair times `c_a c_b · factor`.

### `src/eri_tensor.rs` (private, `EriTensor` re-exported)
- `EriTensor { n_functions, values, _reservation: MemoryReservation }` (`Debug` only; not
  `Clone` so copies can't bypass the budget) — unique `(ij|kl)` with
  `i ≥ j`, `k ≥ l`, `ij ≥ kl` at `ij(ij+1)/2 + kl`, `ij = i(i+1)/2 + j` (PySCF `s8` layout).
  `DEFAULT_SCREENING_THRESHOLD = 1e-12`; `compute(&[Shell], screening_threshold, &MemoryBudget) ->
  Result<_, MemoryError>` (reserves `filled_vec` "electron-repulsion tensor" first; panics for
  negative/non-finite τ; τ = 0 computes all), `n_functions`, `get(i, j, k, l)` (any index order,
  range-checked), `as_slice` (packed).
- `compute`: shell pairs `a ≥ b` in pair-index order, Schwarz bounds `Q_ab = max √(μν|μν)` from
  the kernel on `(ab|ab)` (always computed, also for τ = 0), loop over pairs `cd ≤ ab`, skip if
  `Q_ab Q_cd < τ` (zeros stay), else `electron_repulsion_quartet` + `store_block`.
- Private: `triangle_len`, `symmetric_index(i, j)` (orders the pair), `schwarz_bound`,
  `store_block(values, block, starts, dims, same_pair)` — takes entries with `i ≥ j`, `k ≥ l`
  and, for `ab = cd`, `ij ≥ kl`; stores at the symmetric index (for `ab ≠ cd`, pairs within
  one shell `a = c` can have `ij < kl`). Each unique element is written exactly once.
- Serial, reference kernel (no screening inside a quartet, Boys reference path); full
  allocation `~N⁴/8` up front.

### `src/eri_tensor/reference_values.rs` (cfg(test), generated, `rustfmt::skip`)
`H2O_STO3G` (Cartesian, all 406 unique elements) and `H2O_CCPVDZ` (spherical, PySCF's own
cc-pVDZ, general contractions split into one shell per column, 24 functions, 300 sampled
elements, seed 2026), each with `n_unique`, `sum`, `sum_of_squares` of all unique elements
(`test_utils::EriTensorSystem`). Regenerate with `uv run reference_scripts/eri_tensor.py >
crates/qc_integral/src/eri_tensor/reference_values.rs`. `print_shells` in
`one_electron_integrals.py` now splits general contractions (output of the other scripts
unchanged).

### `src/two_electron.rs` (private)
- Module docs: chemists' notation, MD formula `2π^{5/2}/(pq√(p+q)) Σ E^{ab}_{tuv} Σ (−1)^{τ+ν+φ}
  E^{cd}_{τνφ} R_{t+τ,u+ν,v+φ}(α = pq/(p+q), P − Q)`.
- `electron_repulsion_quartet([&Shell; 4]) -> Vec<f64>` (crate-private, M3.1 reference path):
  row-major over the functions of a, b, c, d (d fastest), each shell's kind honoured. Per
  primitive quartet: `boys_reference`, `HermiteCoulomb` with the reduced exponent, then for each
  ket component pair the sums `W_{tuv} = Σ (−1)^{τνφ} E^{cd} R` over `t+u+v ≤ l_bra`
  (`bra_dim³` cube), then the bra contraction `Σ E^{ab}_{tuv} W_{tuv}`. Ket `E` recomputed for
  every bra primitive pair, scratch allocated per call (deliberately simple).
- Private: `component_pairs`, `pair_center`, `fill_hermite_e`, `hermite_terms` (iterator of
  `([t,u,v], E_t E_u E_v)`), `transform_axis(block, dims: [usize; 4], axis, C)` — spherical
  transformation of one index of a 4-index row-major array.

### `src/two_electron/reference_values.rs` (cfg(test), generated, `rustfmt::skip`)
`ERI`, `ERI_SPHERICAL` (`test_utils::EriSystem`): four centres (A s–g, B p f, C s d, D p,
two-primitive shells), 8 quartets (one to four centres, g on bra and ket, L up to 11), PySCF
`int2e` with `shls_slice`, Cartesian values scaled to axial normalisation per index. Regenerate
with `uv run reference_scripts/two_electron_integrals.py >
crates/qc_integral/src/two_electron/reference_values.rs` (imports `axial_scale`,
`print_shells`, `rust_floats` from `one_electron_integrals.py`).

### `src/one_electron/reference_values.rs` (cfg(test), generated, `rustfmt::skip`)
`H2O_STO3G`, `HIGH_L` (Cartesian) and `HIGH_L_SPHERICAL` (`test_utils::System`: shells with
kind, charges, row-major S, T, V). PySCF 2.15.1, bohr; Cartesian matrices converted to axial
normalisation (`√((2l+1)/(4π))` per `l ≥ 2` index), spherical ones unchanged. V = `int1e_nuc` + `−Z int1e_rinv` for extra charges (`HIGH_L`: −0.7 at
(0.5, −1.2, 0.8)). Regenerate with `uv run reference_scripts/one_electron_integrals.py >
crates/qc_integral/src/one_electron/reference_values.rs`.

### `src/test_utils.rs` (cfg(test))
`ShellData { center, l, kind, exponents, coefficients }` with `shell()`,
`System { shells, charges, overlap, kinetic, nuclear_attraction }` with
`shells()`, `n_functions()`, `matrix(values)`. `Quartet { shells: [usize; 4], values }`,
`EriSystem { shells, quartets }`. `EriTensorSystem { shells, elements: &[([usize; 4], f64)], n_unique, sum, sum_of_squares }` with `shells()`.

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
- `R_{tuv}` with `X_PC = P − C`; V sign: `V = −Σ_C Z_C ⟨1/|r − C|⟩` (electron charge −1).

- `F_m(T) = ∫₀¹ t^{2m} exp(−T t²) dt`; output slice length defines the highest order.
- Grid points are always computed as `i as f64 * GRID_SPACING` in both `new` and `evaluate`.

## Verification

- One-electron (M2.3): s–s closed forms for S and T (1e-12 rel.), diagonal normalisation
  identity for `l ≤ 5`, `HermiteE` vs. trapezoidal quadrature (overlaps and first moments,
  1e-12), top coefficient `E_{i+j}^{ij}`, PySCF S and T for H2O STO-3G and the s–g/p–f
  two-centre `HIGH_L` system: worst absolute deviation 1.4e-14 (T diagonal ≈ 29 Eₕ), tested
  absolutely at 1e-13 because small off-diagonal elements carry cancellation (relative 1.6e-12
  on an element of 2e-5). Reversed shell order gives the permuted matrices (bra/ket swap).
- V (M2.4): `R_{tuv}` vs. explicit chain-rule derivatives up to third order (1e-14); s–s
  closed form; Gauss law for a charge at 60 bohr (s diagonal and sum of p diagonals = −Z/R,
  asymptotic Boys branch); linearity in the charges; PySCF V for both systems: worst absolute
  deviation 2.2e-13 on an f–f diagonal of −16.9 Eₕ (1.3e-14 rel.; H2O 4.6e-14), identical with
  `boys_reference` instead of the table, tested absolutely at 1e-12.
- Spherical (M2.5): explicit d rows; `C G Cᵀ = 1` for `l ≤ 6`; contracted spherical shell
  overlap = identity for `l ≤ 6`; PySCF spherical S, T, V for `HIGH_L_SPHERICAL` (s–g/p–f)
  within the same tolerances (1e-13, 1e-12); mixed kinds `M = T M_cart Tᵀ`; reversed shell
  order for both kinds.

- ERI reference path (M3.1): (aa|bb) of s primitives vs. Coulomb law of Gaussian charges
  `2√(γ/π) F_0(γR²)` and one-centre `2√(α/π)` (1e-12 rel.); distant densities `Σ_k (p_k p_k|ss)
  = 3/R` (Cartesian) and `Σ_m (d_m d_m|ss) = 5/R` (spherical) at 60 bohr; PySCF `int2e` for 8
  quartets, Cartesian and spherical: worst absolute deviation 3.2e-16 (elements ≤ 1.13), tested
  at 1e-14 absolute; all 8 permutational symmetries on mixed-kind quartets and translation
  invariance agree to 9e-17.
- `EriTensor` (M3.2a), τ = 0: H2O STO-3G all 406 unique elements and H2O cc-pVDZ 300 sampled
  elements vs. PySCF, worst absolute deviation 9.2e-15 (STO-3G element 0.53, 1.7e-14 rel.; not
  checked which code carries it), tested at 2e-14 absolute; sum and sum of squares of all
  unique elements within 5.1e-15 rel. (tested 1e-13); packed order and all 8 index orders of
  `get`; pair matrix (300 × 300, cc-pVDZ) positive semi-definite by pivoted Cholesky (rank 279,
  residual 2e-13 < 1e-11); screening on an STO-3G water dimer 15 bohr apart: every changed
  element is 0 and below τ, drops 1787 / 2251 / 2251 of 5565 elements at τ = 1e-12 / 1e-6 /
  1e-3. Memory: the budget holds exactly 406·8 bytes while the STO-3G tensor lives and
  frees them on drop; one byte short gives `ExceedsBudget` naming the tensor, nothing reserved.

- `boys_reference` vs. mpmath (50 digits), `m ≤ 32`, `0 ≤ T ≤ 1e5`: worst relative error
  2.8e-15 (T = 1e5, m = 31, asymptotic upward product); series branch worst 2.4e-15
  (T = 81.999, m = 32). Test tolerance 1e-14.
- `BoysTable` vs. mpmath: < 3e-15 (tested at 3e-15); vs. reference on a dense incommensurate
  grid (step 0.0037) across all switch points: worst 4.3e-15 (tested at 1e-14).
- `F_m(0) = 1/(2m+1)` exactly; downward recursion identity in both branches; monotonic in `m`, `T`.

## Performance

EriTensor build with the M3.1 reference kernel (2026-12-15, release, 1 thread, τ = 0): H2O
STO-3G 2.8 ms, H2O cc-pVDZ (24 functions) 55 ms. No baseline comparison yet (M3.3).

Baseline (2026-12-14, AMD Ryzen 9 7950X, 1 thread, release), ns per evaluation of `F_0..F_n`:

| n | reference, T < 40 | table, T < 40 | reference, T ∈ [200, 1000) | table, same |
|---|---|---|---|---|
| 0 | 95 | 8.6 | 2.7 | 3.0 |
| 4 | 96 | 20.4 | 4.4 | 4.6 |
| 16 | 122 | 45.8 | 9.3 | 9.6 |

Table cost for larger `n` is dominated by the dependent chain of divisions by `2m + 1` in
`downward_recursion` (and one `exp`). Possible next step: precomputed reciprocals. Not yet
compared with libcint/PySCF Boys timings.
