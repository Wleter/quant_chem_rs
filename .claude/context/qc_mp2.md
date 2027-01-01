<!-- synced: 4b2dd33 -->
# qc_mp2

MP2 correlation energies (F14, M10) of Hartree–Fock solutions. Entry points: `rhf_mp2`, `uhf_mp2`, `rohf_mp2`, all return `Mp2Energy`
(same-spin, opposite-spin and singles parts; singles only for ROHF).

**Depends on (internal):** `qc_hartree_fock`, `qc_orbital_integrals`, `qc_parallel`, `qc_symmetry` (`Irrep`), `qc_tensor`, `qc_utils` (dev: `qc_scf`, `qc_basis`, `qc_integral`, `qc_jk`,
`qc_molecule`, `qc_operator`, `qc_shell`, `criterion`) · **Used by:** `qc_calculation`

## Modules

- `energy` — everything, over `BlockTensor`s from a `BlockSource` (M14.5b); `EriTensor` and `EriFactors` are one block. All functions take a `FrozenCore` (`FrozenCore::none()` for all electrons); `Mp2Error` is a `FrozenCoreError` or `MemoryError`.
- `tests/energies` — all tests; `reference_values.rs` from `uv run reference_scripts/mp2.py`.
- `benches/mp2.rs` — criterion, water and three waters in cc-pVDZ.

## Conventions and invariants

- `rohf_mp2` (RMP2, D37) takes a `RohfReference`; `CorrelatedOrbitals::semicanonical` takes out the core, the same for both spins (D56), then rotates per spin. The Fock matrices are also needed for `F_ia`.
- Orbital energies are those of the SCF result, not of a Fock matrix rebuilt from the final density (see the pitfall in `qc_hartree_fock.md`): the tests
  converge the commutator to 1e-11. Error of the MP2 energy, measured in M10.5 (H2O, N2, Li2, He–H2, OH, O2): at most
  0.4 of the final commutator; thresholds 1e-6 / 1e-7 (default) / 1e-8 give up to 8e-8 / 1e-8 / 1e-9 Eₕ, HF below 1e-11. The default is enough for weak interactions
  (0.002 cm⁻¹); tests to 1e-9 need 1e-9 or tighter.
- With `EriBlocks` and a tight budget the occupied orbitals `j` of `(ia|jb)` are taken in parts (`(ib|ja)` has the same `j`); the least is one `j` with all `b`, more than the plain transformation needs. If all fit, pass
  the orbital sets themselves, not copies: `transform` of vectors recognises equal pairs by address (a copy made Cholesky MP2 1.8 times slower, only the benchmark shows it).
- Orbitals with `m` (M15.5, M15.10c): the sets are `ī, a, j, b̄`, so the tensor is the physical integral `(īa|j̄b)`, and its exchange partner `(īb|j̄a)` is in the same tensor, also with different radial parts for `±m` (D68).
  No second class of integrals, unlike the plan. For sets with equal pairs `conjugated` gives the set itself (not a copy, see above), which is what M15.5 computed. The singles use the orbitals of the solution.
- With `"angular_momentum"` closed shells share their integrals as usual, because `over_cosines` makes equal pairs exactly equal (M15.10d1). Option / default symmetry, exact and vectors, before → after: N2 cc-pVDZ 1.24 → 1.03, 1.54 → 1.09;
  N2 aug-cc-pVTZ 1.45 → 1.05, 1.96 → 1.05; He2 aug-cc-pVTZ after 1.02, 1.26 (30 µs for the conversion). After: 2026-12-31, load 3–7, best of 3 rounds, benchmark `axial_orbitals`. Π states stay on the general path.
- `arranged` panics if the energies of a pair differ by more than 1e-6 Eₕ. Not reachable from input files as far as seen: N2, O2, C2 (RHF, UHF, ROHF; 1.8–12 bohr) differ by ≤ 1.1e-14 at default thresholds, scans have one
  symmetry for all points. A library caller can start a linear system from a density without axial symmetry.
- Possible: for UHF the half-transformed integrals of `jβ bβ` are computed twice (ββ and αβ).
- No check for a small gap: near-degenerate orbitals give a huge energy, exactly degenerate ones a non-finite one (documented).
- Only the number of functions is checked against the integrals, because the SCF results don't hold a basis.

- Threads (M9.5): the last argument. The transformation and the sum over pairs, divided by the orbitals `b` of each combination of irreps and added in order (same bits).

## Verification

- 2 and 6 threads against one (1e-13): OH⁻ and OH beside H2O, RHF, UHF, ROHF, exact and Cholesky.
- `tests/axial_orbitals` (`axial_mp2.py`: the formulas of `mp2.py` with complex orbitals, checked there for CO and O2 against real ones, 1e-9; PySCF's MP2 is real only): OH, CH, O2⁺, UHF and ROHF, all parts, three cores, exact and
  Cholesky 1e-11, all 1e-9; `m = ±1`, tilted; N2 and O2 equal to real orbitals (1e-10, Cartesian too); parts by the budget (1e-13); plain and real integrals panic.

- vs. PySCF 2.15.1, both spin parts (tested 1e-9 Eₕ): H2O STO-3G and cc-pVDZ; Li cc-pVTZ, CH2, O2, OH cc-pVDZ. O2 also with D∞h.
- Fitted in def2-universal-JKFIT, SCF and MP2: H2O RHF and OH UHF vs. PySCF with fitted integrals in memory (1e-9). Cholesky vs. exact, both spin parts within the
  threshold for 1e-4, 1e-6, 1e-8; larger measurements in roadmap D38.
- Frozen core, both ways, 1e-9: H2O, N2, OH (UHF), HI with ECP, RbHe⁺ at 10 bohr, at 4 bohr rotated only (canonical is the error). Canonical is PySCF's frozen-core MP2, rotated
  is computed in `mp2.py` with numpy from PySCF's atomic HF.
- ROHF: Li cc-pVTZ, CH2, O2 (also D∞h), OH cc-pVDZ vs. PySCF `ROMP2`, all three parts (1e-9), all electrons and 1s frozen both ways; OH fitted; closed shell = RHF.
- Crawford project 4 (H2O STO-3G, −0.049149636120): checked in the script with PySCF's basis copy, 1e-10; the fixture has more digits.
- Blocks vs. plain from the same orbitals (1e-12): H2O, OH, O2 (8 irreps), one block; UHF, ROHF, RHF; cores none, canonical, rotated. Parts by the budget (1e-14), down to one `j`.
- Orbitals with `m` vs. plain from the same orbitals (1e-12): tilted N2 (both kinds), CO, tilted triplet O2; UHF, ROHF, RHF; three cores; parts by the budget down to one `j`, which separate `m` from `−m` (1e-13).
- Fitted vectors over `χ_m` vs. plain fitted from the same orbitals (1e-11), the systems of the exact ones. Cholesky for O2 within 3 times the threshold (parities within it), see the scatter in `qc_integral.md`.
- Vectors in blocks (M14.7b): fitted as above, one block and with symmetry; Cholesky both spin parts within the threshold of the exact ones.
- UHF = RHF for H2O, He2 at 100 bohr = 2 He, one electron, no empty orbitals, memory budget.

## Performance

Threads (M9.5, 2027-01-01, i7-9750H, 6 cores, load 3–7), MP2 step of the CLI, ms, cc-pVDZ, best of 3 (small ones 25), o3 = 3 H2O without one H, 23e16ef → 1 / 2 / 6 / 12 threads. Energies equal to the last bit for all numbers of threads:

| | before | 1 | 2 | 6 | 12 |
|---|---|---|---|---|---|
| RHF, 4 H2O, Cholesky | 89.6 | 88.3 | 56.5 | 41.9 | 41.8 |
| RHF, 3 H2O, Cholesky | 26.1 | 25.2 | 15.3 | 11.2 | 12.6 |
| RHF, 3 H2O, exact | 78.7 | 74.8 | 51.5 | 35.2 | 47.2 |
| UHF, o3, Cholesky | 62.8 | 61.9 | 40.6 | 33.8 | 33.4 |
| UHF, o3, exact | 139.7 | 137.3 | 90.2 | 63.6 | 90.3 |
| ROHF, o3, Cholesky | 71.9 | 71.0 | 50.6 | 38.4 | 40.1 |
| RHF, 1 H2O, Cholesky / exact | 0.17 / 0.32 | 0.18 / 0.32 | 0.15 / 0.29 | 0.16 / 0.34 | 0.16 / 0.36 |
| RHF, N2 aug-cc-pVTZ, `m`, Cholesky | 0.81 | 0.86 | 0.88 | 0.93 | 0.90 |

Conjugated sets (M15.10c) against 96009b7, 2026-12-31, load 4–9, lowest median of 3 rounds, new/old: water 1.03, He2 and N2 with `m` exact 1.00 and 1.01, vectors 1.02 and 1.05 (N2, 181 → 191 µs, spread 1.02; not profiled).

Parities → `m` (M15.5), RHF, exact, 2026-12-30, load 3–6, lowest median of 3 runs, µs: He2 aug-cc-pVTZ 464 → 325, N2 cc-pVDZ 304 → 238. Real functions as fast as at debffd0 (0.92–0.94, within the spread). The gain is smaller than that of the transformation alone; not profiled, probably the many small sub-blocks of the energy sum.

Vectors (Cholesky 1e-6), parities → `m` (M15.7, 2026-12-30, load ~4, one core, lowest median of 8 rounds): He2 aug-cc-pVTZ 196 → 170, N2 cc-pVDZ 209 → 206 µs. Before against after for the same functions 0.91–1.22, spreads up to 1.38.

M14.7b, criterion, vectors only (Cholesky 1e-6), 2026-12-30, load 2–4, `EriFactors` / `EriFactorBlocks`: He–H2 2.89 / 1.50 ms, He2 0.89 / 0.15, N2 0.45 / 0.15; one block: 1 water RHF 0.248 / 0.252, UHF 0.833 / 0.885, 3 waters 23.4 / 19.6 and 92 / 70 ms.

M14.5b, MP2 step of the CLI (2026-12-29, median of 7), aug-cc-pVTZ, before → after, ms: He–H2 RHF 25 → 14, UHF 67 → 37; He2 5.0 → 0.5, 13.6 → 1.4; without symmetry and for water clusters unchanged.

RHF / UHF: H2O (N = 24) 0.62 / 1.8 ms, (H2O)3 (N = 72, 15 occupied) 87 / 255 ms; 1 thread, i7-9750H, 2026-12-27 with other load (~8), so only the ratios
count. Second run with Cholesky 1e-6, exact / vectors: RHF 0.60 / 0.31, 77 / 33 ms, UHF 1.7 / 1.1, 208 / 117 ms (173 and 565 vectors). Not profiled, not compared with PySCF.
