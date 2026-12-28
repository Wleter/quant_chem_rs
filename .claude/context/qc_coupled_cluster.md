<!-- synced: 0547436 -->
# qc_coupled_cluster

CCSD correlation energies (F15, M11). Entry points: `rhf_ccsd`, `uhf_ccsd`, `rohf_ccsd`, `CcsdSettings`. Same arguments as in `qc_mp2`: a `FrozenCore` and any `EriSource`.
The input section, the output and the D42 defaults are in `qc_calculation::correlation`.

**Depends on (internal):** `qc_hartree_fock`, `qc_iteration`, `qc_matrix` (`EigenError`), `qc_operator` (overlap), `qc_orbital_integrals`, `qc_tensor`, `qc_utils` (dev: `qc_integral`, `qc_mp2`, `qc_scf`, `qc_jk`, `qc_basis`, …) · **Used by:** `qc_calculation`

## Modules

- `spin_tensor` — `SpinTensor` (blocks of equal spins, D40) and `SpinSum`, which adds terms written as over spin orbitals and does the sums over spin.
- `integrals` — `⟨pq‖rs⟩` from `transform`; each distinct chemists' integral block is transformed once.
- `equations` — energy and amplitude equations of Stanton et al. over spin orbitals, for UHF and ROHF; `f_ia` is zero except for ROHF.
- `closed_shell` — the equations over spatial orbitals for RHF (D46), with own integrals and amplitudes over `Tensor4`; nothing of `spin_tensor` except `Space::of`.
- `ccsd` — public functions and the iteration, generic over the private traits `Equations` and `CcsdAmplitudes`.

## Conventions and invariants

- Letters give the space: `i`–`n` occupied, `a`–`h` empty. Two indices of a pair in the same space are always antisymmetric.
- `SpinSum` takes the permutations explicitly (`"ab"` = `P(ab)`). A term must be antisymmetric in the pairs not named, nothing checks this.
  Same-spin blocks are antisymmetrised once in `finish`, so terms without a permutation get 1/2 per pair internally.
- Spin assignments that give the same matrix product are merged by comparing the stored blocks and labels.
- `CcsdEquations::restricted` (αα and αβ blocks only) is compiled for tests only and goes in M11.8 (D49).
- `W_abef` is never formed: `¼ τ τ ⟨mn‖ef⟩` is in `W_mnij` with 1/2, the `t_m^b` part in `Z_mbij`.
- `closed_shell`: integrals dressed with T₁, `a → a − Σ_k t_k^a k` in the first and `i → i + Σ_c t_i^c c` in the second index of a pair. Dressed `vvov` and `vvvv` are
  never formed, their parts are in `τ` and `Z_kbij`. Terms `X_ij^ab + X_ji^ba` are computed once (`half_of_doubles`). The equations were derived here; Koch et al. is
  cited for the dressed integrals (the author checked the definition in the paper, 2026-12-28); the grouping of terms is ours, checked against `equations` and PySCF.
- `closed_shell`: singles are a plain `Matrix`, not counted in the memory budget.

- DIIS: iterate = amplitudes from the equations, error = their change. Scalar products count each distinct amplitude once (`multiplicities`) for
  spin orbitals; for the closed shell weight 2 for singles and 1 for `t_ij^ab`, without the equal-spin pairs, so RHF and UHF may need different numbers of iterations. The energy tested for convergence is that before the extrapolation.
- Vectors (Cholesky, fitting) only change the transformation, all `⟨pq‖rs⟩` are assembled (D45).
- T₁ diagnostic for ROHF (D44): α and β semi-canonical orbitals differ, so the amplitudes are projected on the closed orbitals (occupied for β) and the empty ones
  (empty for α). With a canonical core, α and β cores differ slightly and the projection is approximate to that extent.
- T₁ diagnostic for UHF: `√(Σ t²/(2N))` over spin orbitals (PySCF has none); equal to Lee and Taylor's for closed shells.

## Verification

- Energy and new amplitudes vs. plain sums over spin orbitals, term by term as published, for irregular orbitals, amplitudes and `f_ia`, open and closed shell (1e-13).
- `closed_shell` vs. `CcsdEquations::unrestricted`: energy, norms and new amplitudes (1e-13) for first-order and irregular amplitudes, 1–3 occupied orbitals.
- PySCF 2.15.1 (1e-9): H2O STO-3G and cc-pVDZ, OH, CH2, O2 (D∞h) cc-pVDZ, each UHF and ROHF. Frozen 1s, both ways: H2O RHF, OH UHF and ROHF, CH2 ROHF. Fitted integrals: H2O RHF, OH UHF and
  ROHF. Cholesky vs. exact within the threshold for 1e-4, 1e-6, 1e-8. H2 cc-pVDZ = full CI, RHF and UHF. `reference_scripts/ccsd.py` also checks Crawford project 5.
- First amplitudes = MP2 (1e-13), UHF = ROHF = RHF for closed shells, two distant He, one electron, no empty orbitals, thresholds, memory budget at every size and for the DIIS history.
- T₁ diagnostic vs. PySCF amplitudes (1e-8), ROHF with common orbitals of both spins (no projection) and with a frozen core. Energy errors at 1e-7 / 1e-9 with DIIS: at most 4e-10 Eₕ (H2O, OH, CH2, O2).

## Performance

Criterion, 1 thread, 2026-12-28, light load, before (05e94b9) → after the closed-shell equations over spatial orbitals (M11.7), RHF:

| System | Setup | Setup + 5 iterations | One iteration |
|---|---|---|---|
| 1 water, cc-pVDZ | 5.1 → 3.9 ms | 35 → 15 ms | 6.0 → 2.3 ms |
| 2 waters, cc-pVDZ | 140 → 111 ms | 776 → 374 ms | 127 → 53 ms |
| He–H2, aug-cc-pVTZ | 721 → 591 ms | 963 → 701 ms | 48 → 22 ms |

UHF is unchanged (62 ms, 1.36 s with setup). Peak of the budget for He–H2: 2.00 `V⁴` numbers, in the setup (the reordered copy of `(ac|bd)`).

Before M11.7:

Cost of one iteration (setup) in ms, 1 thread, i7-9750H, 2026-12-28 with other load (~15), so only the ratios count; PySCF 2.15.1 with one thread, integrals in memory:

| Water, cc-pVDZ | RHF | UHF | PySCF RCCSD | PySCF UCCSD |
|---|---|---|---|---|
| 1 molecule (N = 24) | 6.6 (9) | 10.9 (24) | 19 (9) | 32 (35) |
| 2 molecules (N = 48) | 143 (176) | 312 (475) | 208 (309) | 531 (619) |

Iterations at 1e-7 / 1e-9, plain / DIIS (PySCF with the same history): H2O 25 / 13 (12), OH 32 / 14 (13), CH2 31 / 14 (13), O2 23 / 13 (12); plain equals PySCF's. 
`benches/ccsd.rs` (setup, five iterations), 2026-12-28, more other load than above, RHF / UHF / ROHF: 1 molecule setup 11 / 30 / 28 ms, 5 iterations with setup 61 / 118 / 112 ms;
2 molecules 0.24 / 0.68 / 0.65 s and 1.4 / 2.7 / 2.1 s. RHF setup with Cholesky vectors 9.5 ms and 0.21 s.
Profile of 2 molecules (SCF of the benchmark included): matrix products about 45 %, reordering of tensors (`add_permuted`) 25 % (RHF) and 22 % (ROHF), new zeroed buffers 4 %, DIIS 1 % (todo).
