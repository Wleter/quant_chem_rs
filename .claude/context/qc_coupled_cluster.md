<!-- synced: e72b492 -->
# qc_coupled_cluster

CCSD correlation energies (F15, M11). Entry points: `rhf_ccsd`, `rhf_ccsd_t` (M12), `uhf_ccsd`, `uhf_ccsd_t` (M16), `rohf_ccsd`, `rohf_ccsd_t`, `rohf_rccsd`, `rohf_rccsd_t` (M16.2), `CcsdSettings`. Same arguments as in `qc_mp2`: a `FrozenCore`, and any `BlockSource`; all codes work in symmetry blocks (M14.6, M14.8, M14.9).
The input section, the output and the D42 defaults are in `qc_calculation::correlation`.

**Depends on (internal):** `qc_hartree_fock`, `qc_integral`, `qc_iteration`, `qc_matrix`, `qc_operator` (overlap), `qc_orbital_integrals`, `qc_parallel`, `qc_symmetry` (`Irrep`), `qc_tensor`, `qc_utils` (dev: `qc_mp2`, `qc_scf`, `qc_jk`, `qc_basis`, …) · **Used by:** `qc_calculation`

## Modules

- `spin_tensor` — `SpinSpaces` (the orbitals of both spins), `SpinTensor` (blocks of equal spins, D40, each a `BlockTensor`, bra | ket) and `SpinSum`, which adds terms written as over spin orbitals and does the sums over spin.
- `integrals` — `⟨pq‖rs⟩` for open shells: the ladder on its own; `IntegralClasses` computes each distinct chemists' class (kinds and spins of both pairs) once: from blocks one half transformation per occupied pair, from vectors in blocks one set of `TransformedVectors` per pair (those for `vv` shared with the ladder), from plain integrals one `HalfTransformed` per spin with the pair (occupied, any).
- `equations` — energy and amplitude equations of Stanton et al. over spin orbitals, for UHF and ROHF; `f_ia` is zero except for ROHF.
- `triples` — (T) for a closed shell (M12, D82, D83), one task per `i ≥ j ≥ k`, own block storage beside `BlockTensor`: `Ladder` (`(xa|db)` over `−t_xl^ab`, for both orders of `ab`), `Lines` (`t_yz^cd` over `(yc|zl)`), so both sums are one product added directly to `W`. `energy_of(task, scratch)` only reads `Triples`. `one_per_thread`: scratch for as many threads as the budget allows, so (T) with many threads still fits where it fits with one.
- `open_shell_triples` — (T) over spin orbitals (M16, D87), one task per `i < j < k`, formulas in the module docs. (spin, irrep) is one label, so ααα, ααβ, αββ, βββ are the same code. `Index`, `add_elements`, `sum_of_quotients` are shared with `triples`.
- `closed_shell` — the equations over spatial orbitals for RHF (D46), every quantity a `BlockTensor` (M14.6). Without symmetry one block by the same code.
- `spatial_blocks` — `OrbitalSpaces` (tensors and contractions by letters, a bar divides rows and columns: `"ij|ab"`), `BlockIntegrals` and `divide_by_energies`, for both codes over spatial orbitals. Its tests have
  `for_each_symmetry` (2, 4, 8 irreps, irreps without occupied or empty orbitals) and irregular symmetric amplitudes, for the other block tests too.
- `block_ladder` — `BlockLadder`, the ladder of both codes over spatial orbitals in blocks (D47 B): `add_to`, `add_to_projected`. Both are lists of rows (`PairSums`: from which amplitudes, to what), done by `add_sums`.
  `PairSpace` orders the pairs stored once, `OrderedPairs` those of a `BlockTensor`.
- `ladder` — `OpenShellLadder` (D51) in blocks: αα and ββ as `BlockPairIntegrals` of `block_ladder`, αβ as a `BlockTensor` `ef|ab`. Also `Exchange`, and `for_each_plain_pair` for plain integrals; `for_each_pair` in `block_ladder` serves every `BlockSource`, with several sets of `ac` for one set `bd`.
- `restricted_open_shell` — RCCSD of Knowles et al. (D52, D53): own equations over one set of spatial orbitals, in blocks (M14.8). `amplitudes`: `OpenShellSpaces` (where the orbitals of a spin are in the common spaces) and `RestrictedOpenAmplitudes`;
  `projection`: `project` on `S₊ T|0⟩ = 0`, from tensors over all orbitals to the amplitudes of each spin, with the factors as a table (`terms`).
- `ccsd` — public functions and the iteration, generic over the private traits `Equations` and `CcsdAmplitudes`.

## Conventions and invariants

- Solutions `with_axial_orbitals` (M15.10d) need three things beside the general equations, each with a test that fails without it: Fock matrices by `BlockSource::operator_elements`; `closed_shell` takes `with_equal_pairs`, because its sets must be self-conjugate;
  `restricted_open_shell::share_open_orbitals`, because `arranged` decides per set whether `±m` are equal, so an open orbital could have different signs as an occupied and as an empty one.
- Orbitals with `m` in `closed_shell` (M15.6, D64): `OrbitalSpaces::tensor` gives the columns inverse spaces, so `ij|ab` holds `t_ij^āb̄` at the position of `ab`; the equations are
  unchanged. Traces, the exchange in `norm` and orbital energies go by position, because an orbital and its conjugate have the same one.
- Orbitals with `m` in `spin_tensor`/`equations` (M15.8, D68): written for different radial parts of `+m` and `−m`. In Stanton's equations the side (bra, ket) of an index says whether it is an orbital or its conjugate: bra indices of a
  `SpinTensor` have the space `S`, ket indices `S.inverse()`, whatever the storage order. `SpinSum` finds from the names which factors to conjugate (`are_joined`) and panics if no choice fits, for real orbitals too, so mixed terms are noticed (not the wrong one of two integrals whose sides both fit).
  All spaces are then equal or exactly inverse: no copies.
- `integrals` with `m`: one orbital of each chemists' pair is a conjugate, `s` in `rs`, `q` or `p` in `pq` (`Conjugated`). With equal `±m` (self-conjugate sets) both are the same class, otherwise only `(ov|ov)` splits in two.
- `triples`: `add_elements` matches the irreps of the functions, right only because the source sets are self-conjugate. Ladders, `a*`, `b*`, `c*` as in the module docs: `Γ_a Γ_b Γ_c = Γ_i Γ_j Γ_k`, `Γ_s = Γ_y Γ_z Γ_c⁻¹`.
  Tasks with conjugate orbitals have equal energies (`count` doubled), also only for self-conjugate sets. With `i = j` or `j = k` three terms are transposes of the others (`add_exchanged`); the kept ones avoid the products with `b` alone, which go plane by plane.
  Memory: `2 o (V+o) V²` for the ladders, with `(bd|kc)` (`o V³`) still there while they are made; scratch `2 V³`, once per worker. For many occupied orbitals (2 H2O cc-pVDZ, `V/o` ≈ 4) this can exceed the peak of CCSD (estimated, not measured).
- `open_shell_triples`: `U(p, qr)` only for `q < r`, so ladders of equal spins are triangles; the antisymmetrisation over `abc` is done while the energy is summed. Memory: `7 o V³` while the ladders are made (`⟨ef‖mb⟩` 4, ladders 3), then `3 o V³`, scratch `1.5 V³`.
  `U` and the ladders have the pairs `qr` running fastest: then for `a < b < c` two of the three terms are contiguous in `a`, only `U(a, bc)` has a stride.
  Ket indices of a `SpinTensor` are looked up by the inverse irrep (`Index::conjugate`), so different orbitals for `±m` work without further code. Of two tasks with conjugate orbitals only one is computed (`count` 2), if all four sets of orbitals are self-conjugate (`has_equal_conjugates`), so not for Π states.
  Disconnected part: never stored, added to each run over `a` while the energy is summed; a list of factor pairs, `t_x^p ⟨yz‖qr⟩` and `f_xp t_yz^qr`; the second is left out if all `f_ia` are zero (UHF).
- `rohf_rccsd_t` (D86): `RestrictedOpenShellEquations::into_triples` frees its integrals, rotates the amplitudes with the overlaps `⟨i|m⟩`, `⟨e|a⟩` between common and semi-canonical orbitals (`Amplitudes::rotated`,
  `SpinTensor::of_operator`) and computes only `ooov`, `oovv`, `vvov` for the orbitals of each spin (`TriplesIntegrals::new`). Overlaps, not eigenvectors, so signs and degenerate orbitals don't matter.
  References: `ccsd.py` solves ROHF-UCCSD in the common orbitals and rotates, the Rust code solves in the semi-canonical ones; `rccsd.py` checks the NH–NH values of D86 (to 2e-11 Eₕ). All within 1e-9 of PySCF.
- `for_each_pair` gives `(ac̄|bd̄)` for both orders of `bd` (`BothOrders`): self-conjugate sets the same matrix twice, others a transposed one for the second order. `BlockPairIntegrals` stores `(ac̄|bd̄) ± (ad̄|bc̄)`, symmetric matrices. In `add_sums` the
  pairs `ij` have the same product of irreps as `ab`, not the inverse.
- Orbitals with `m` in `restricted_open_shell` (M15.9, D68): names of indices have a star on conjugated orbitals (`"k*c|l*d"`), checked by the same `conjugated_factors` as in `SpinSum` (`OrbitalSpaces::add`, `add_permuted`, `add_trace`). With self-conjugate
  sets (`OrbitalSpaces::self_conjugate`) the stars don't change anything: layout and work as for real functions. Otherwise they decide the spaces. `closed_shell` has no stars, its sets are always self-conjugate.
  Two quantities split for different `±m`: `(ai|kc)` (`BlockIntegrals::voov`) from `(ia|kc)`, and `t_i^d (da|kc)` (`Dressed::y_exchanged`) from `Y`; else only the order of the labels matters (`(ki|bj)` in `Z`). `None` if shared.
  Tested against `equations` for arbitrary orbitals and amplitudes, and with Π states with `m = ±1`.
- Vectors over `χ_m` (M15.7): `for_each_factor_pair` computes the products `M ≥ 0` if the sets are self-conjugate and calls `add` for the conjugate pair too. That is allowed because irreps are sorted by `|m|` first, so `b ≥ d` holds for the conjugates.
- Possible: the parts of `d` in `for_each_block_pair` separate `m` from `−m`, so the first half of the transformation is not stored once for `±M`. Parts with both would save up to half of it.

- Letters give the space: `i`–`n` occupied, `a`–`h` empty. Two indices of a pair in the same space are always antisymmetric.
- `SpinSum` takes the permutations explicitly (`"ab"` = `P(ab)`). A term must be antisymmetric in the pairs not named, nothing checks this.
  Same-spin blocks are antisymmetrised once in `finish`, so terms without a permutation get 1/2 per pair internally.
- Spin assignments that give the same matrix product are merged by comparing the stored blocks and labels.
- `OpenShellLadder` adds directly to `SpinSum::blocks_mut`: for equal spins only the elements `i > j`, `a > b`, `finish` makes the others. The αβ block needs no copies. β integrals (`αβ` and `ββ`) share the transformed pair `bf`.
- `SpinTensor::in_order`: other storage order (`"me|jb"`, the bar divides rows and columns), then all 6 spin blocks and no antisymmetry used (no permutations in such a `SpinSum`). Ring terms are products over pairs: `t` as `iame`, `⟨mn‖ef⟩` as `menf` (stored twice),
  `W_mbej`, `⟨mb‖ej⟩` as `mejb`, `Y_mnej` as `mejn`; the result `iajb` is permuted once by `P(ij) P(ab)`. The names of exchanged indices in `equations` (`femb`, `mnfa`, `mjab`, `mnea`) are chosen so that same-spin blocks need no copy.
- `X_mbej = t_j^f ⟨mb‖ef⟩` is used in `W_mbej` and, as a trace, in `F_ae`. `⟨ef‖mb⟩` with several irreps is in three orders (D63): `ef|mb`, `e|fmb` for all 6 spin blocks (`X`), `efm|b` (`divided`, 4 blocks): 14 instead of `4 o V³` numbers before the division. With one irrep only the first, and `X` copies it for `f` of spin down.
- The half-transformed integrals of a spin (`o N³/2` numbers) are not computed in parts if the budget is tight, as for the closed shell.
- `rohf_rccsd`: the projector is orthogonal in the metric that counts each distinct amplitude once, in closed form for each group of related amplitudes (formulas in `project`, derived here). Within each irrep the order is closed, open, empty.
  Update `t + P(r)/D` with `D` from the mean orbital energies of both spins: equal for all related amplitudes, so dividing keeps the restriction. `D` is limited to ≤ −0.3 Eₕ, the solution doesn't depend on it.
  One occupied set (closed, open) and one empty set (open, empty); excitations a spin lacks are zeros in the working tensors (`with_zeros`). Every internal line ends at an amplitude, so sums are right and only external indices need dropping (`project` doesn't read them).
  The equations don't use the restriction of `T`, so they are tested with arbitrary amplitudes. T₁ dressing as in `closed_shell`, separately for each spin. `r` is right only after `project`: `BlockLadder::add_to_projected` adds the amplitudes of the spins before the sums over `cd`,
  as many rows as in a closed shell; pairs `ab` with an open orbital are done for all spins (runs of columns of the integrals).
  17 ring products `o³V³` per iteration (closed shell: 4). They could be fewer: amplitudes of both spins differ only for pairs `ia` with an open orbital, so the rest separates as in a closed shell. Not done.
- `W_abef` is never formed: `¼ τ τ ⟨mn‖ef⟩` is in `W_mnij` with 1/2, the `t_m^b` part in `Z_mbij`.
- `closed_shell`: integrals dressed with T₁, `a → a − Σ_k t_k^a k` in the first and `i → i + Σ_c t_i^c c` in the second index of a pair. Dressed `vvov` and `vvvv` are
  never formed, their parts are in `τ` and `Z_kbij`. Terms `X_ij^ab + X_ji^ba` are computed once (`half_of_doubles`). The equations were derived here; Koch et al. is
  cited for the dressed integrals (the author checked the definition in the paper, 2026-12-28); the grouping of terms is ours, checked against `equations` and PySCF.
- `for_each_plain_pair` of `ladder`: from `HalfTransformed` `(ij|db)` for a third of the orbitals `d` at a time (vectors: all; fewer if the budget is tight) and pairs `b ≥ d`. `d` is transformed
  first, so parts repeat only the reading of the integrals. Pairs `ab` are stored with `a` running fastest for each `b`, so that `(ac|bd)` is added in contiguous runs.
- `BlockLadder`: per product `g` of the irreps of `ab` and per sign one symmetric matrix. Pairs of irreps `A > B` are full rectangles in both, `A = B` the triangles; `a` runs fastest. Exact blocks: `BlockHalfTransformed` for a third of the
  sorted orbitals `d` at a time, `b ≥ d`, then the whole `(ac|db)` of the part is in memory (dense: only that for one `b`), so the scratch is up to twice as large. Vectors in blocks: `(ac|bd)` for one `b` and all `d` of an irrep from `TransformedVectors` over `vv`, which `BlockIntegrals` makes once for the ladder and the other classes (`M V²` numbers beside the results, not split by the budget). `Plain` sources use `for_each_plain_pair` of `ladder`.
- `BlockIntegrals`: `(bd|kc)` in three orders with several irreps (D63): `bdk|c` (`vvov_by_last`), `d|bkc` (`vvov_by_first`), `cd|kb`; the second is left out if the empty orbitals have one irrep, because it is then the first one.
  From blocks there are two half transformations, `ov` and `oo`, since the orbitals of a set have to be sorted by irrep; from plain integrals one, as below.
- No contraction of `closed_shell` and `restricted_open_shell` copies `o V³` integrals. No order is for sums over a pair `kd`: these are traces (`add_trace`) of `X_acki = t_i^d (ac|kd)` and of `Y`, in `F_bc`. `u_ki^cd (ad|kc)` of the singles is a trace of
  `τ_ij^cd (kc|bd)` (the first part of `Z` that is computed), which also has the part of `t_i^c F_ac` with `(ac|kd)`, so the singles are made before that part is added to `F_ac`.
  RCCSD likewise, with a trace for each spin of `kc`; it keeps the four `τ_ij^cd (kc|bd)` (`ladders`, `o³V` numbers each) until the doubles, without the factor 1/2 for equal spins.
- `add_trace` matches the summed index by inverse irreps, so it is right with `m` also if both occurrences are rows or both columns.
- `BlockIntegrals` from plain integrals: all classes but `vvvv` share one `HalfTransformed` with the pair (occupied, any). `vvov` and `ovov` are stored in two orders, so the contractions over them
  need no reordered copies. Quantities with two occupied and two empty orbitals are in the order `iajb` as matrices over pairs (`PairAmplitudes`).
- `Y_iakc = t_i^d (ad|kc)` is used three times: in F_bc (trace), in D and as the term `t_i^c (ac|jb)`.
- Buffers of the contractions are not reused: allocating and zeroing them is about 4 % of the time (M11.9 profile).
  Order of the factors: `τ(ij, cd) · V(cd, ab)`; with the integrals first it took up to twice as long.
- `closed_shell`: everything is counted in the memory budget, singles and the matrices of the Fock operator too.

- DIIS: iterate = amplitudes from the equations, error = their change. Scalar products count each distinct amplitude once (`multiplicities`) for
  spin orbitals; for the closed shell weight 2 for singles and 1 for `t_ij^ab`, without the equal-spin pairs, so RHF and UHF may need different numbers of iterations. The energy tested for convergence is that before the extrapolation.
- Vectors (Cholesky, fitting) only change the transformation, all `⟨pq‖rs⟩` are assembled (D45).
- T₁ diagnostic for ROHF (D44): for RCCSD directly from the amplitudes, because both spins have the same orbitals. For `rohf_ccsd` α and β semi-canonical orbitals differ, so the amplitudes are projected on the closed orbitals (occupied for β) and the empty ones
  (empty for α). Exact also with a frozen core, because both spins have the same one (D56).
- T₁ diagnostic for UHF: `√(Σ t²/(2N))` over spin orbitals (PySCF has none); equal to Lee and Taylor's for closed shells.

## Verification

- (T) vs. the published sum over spin orbitals (Crawford project 6) for irregular orbitals and amplitudes, 2–4 occupied (tested 1e-12 relative); blocks (2, 4, 8 irreps) and `m` vs. one block (1e-11, vectors 1e-10); tasks in reverse order bitwise equal.
  PySCF (1e-9): H2O STO-3G and cc-pVDZ, frozen 1s both ways, fitted; H2O, N2, CO in blocks, real and `m`. `ccsd.py` checks PySCF against project 6. H2 and two distant He: 0. Fits in the least memory with which CCSD of H2O works.
- Open-shell (T) vs. the published sum over spin orbitals for irregular integrals and amplitudes (1e-12): one irrep, more spin down, spin up only, inversion, `±m` with different numbers of orbitals. PySCF (1e-9): OH, CH2, frozen OH both ways, fitted OH, in blocks OH, CH2, O2, N2 (= RHF), real and `m`.
  CH2 with a distant H2 = CH2; up to two electrons and one empty orbital: 0; OH fits in the least memory of its CCSD.
- Orbitals with `m` (M15.6): energy and norms over three updates from irregular orbitals vs. one block (1e-11), ladder vs. the plain contraction element by element (1e-12) and for every budget, tilted CO and N2 with irreps lacking occupied or empty
  orbitals; whole energies vs. plain from the same orbitals (1e-11, equal iterations), N2 (both kinds) and CO, tilted, frozen core both ways, and PySCF (1e-9).
  The same with vectors: three updates (1e-10), ladder (1e-12), fitted energies vs. plain fitted (1e-11), Cholesky for N2 within twice the threshold.

- Π states with `m = 1` (`tests/axial_orbitals`, M15.10d): OH, CH, O2⁺ cc-pVDZ, UHF, ROHF, RCCSD, without core and frozen both ways, exact and Cholesky (1e-11) vs. `reference_scripts/axial_ccsd.py` (energies 1e-9, T₁ 1e-8): PySCF's `GCCSD` equations with
  integrals over complex orbitals, projected as in `rccsd.py` for RCCSD; the script checks itself on O2 vs. `UCCSD` and `rccsd.py` with real orbitals.
  (T) in all of these too (M16.3, 1e-9): PySCF's `gccsd_t` after rotating the converged amplitudes to semi-canonical spin orbitals; same check on O2 (1e-9). CH with π− and tilted. N2 (tilted, Cartesian) and NH vs. real orbitals (1e-10).
- Energy and new amplitudes vs. plain sums over spin orbitals, term by term as published, for irregular orbitals, amplitudes and `f_ia`, open shell (1e-13).
- `rohf_rccsd` vs. `reference_scripts/rccsd.py` (PySCF `UCCSD`, projected over spin orbitals with conjugate gradients; 1e-9): OH, CH2, O2 cc-pVDZ, frozen 1s both ways for OH and CH2. The script reproduces the five published RCCSD
  energies (D55). `project`: no part raised by `S₊` (plain sum), orthogonal, idempotent. Closed shell = RHF, no closed orbitals = `rohf_ccsd`, H2 with a distant H.
  Iterations at 1e-10 / 1e-11, `rohf_ccsd` / `rohf_rccsd`: OH 19 / 14, at 2.75, 3.66 and 5 bohr 25 / 18, 29 / 30, 35 / 31, CH2 18 / 16, O2 17 / 16, N 12 / 10; same time per iteration.
- `integrals` vs. every term transformed on its own by `transform` (1e-13), exact and Cholesky, also without occupied or empty orbitals of a spin.
- `OpenShellLadder` vs. the plain contraction (1e-12, against `SpinSum::add_product` with all `⟨ef‖ab⟩`), also without occupied or empty orbitals; the same integrals for every budget, exact and Cholesky.
- Blocks vs. one block of the same orbitals, 2, 4 and 8 irreps, irregular orbitals and symmetric amplitudes, irreps without occupied or empty orbitals (1e-12): all integrals, energy, norms, new amplitudes; `BlockLadder` vs. the
  plain contraction, the same integrals for every budget. Whole energies with detected symmetry vs. none (1e-10, equal iterations) for H2O, N2, CO, He–H2, without and with frozen core both ways; H2O, N2, CO also vs. PySCF (1e-9), also tilted.
- `equations` in blocks (M14.9) vs. one block: 2, 4, 8 irreps, irregular orbitals that differ between the spins, three updates (exact 1e-11, vectors 1e-10); `OpenShellLadder` in parts for every budget; `SpinSum` with 1, 2 and 4 irreps vs. direct sums.
  Whole energies UHF and ROHF vs. one block (1e-10, equal iterations) and PySCF (1e-9): OH with a plane, CH2, O2, frozen core both ways where there are references; H–H2 vs. one block; fitted OH vs. PySCF, CH2 fitted and Cholesky.
- `closed_shell` vs. `CcsdEquations::unrestricted`: energy, norms and new amplitudes (1e-13) for first-order and irregular amplitudes, 1–3 occupied orbitals.
- `rohf_rccsd` in blocks (M14.8) vs. one block: irregular orbitals and restricted amplitudes, 2, 4, 8 irreps (exact 1e-11, vectors 1e-10); whole energies (1e-10, equal iterations) OH with a plane, CH2, O2, H–H2, without and with
  frozen core both ways, OH, CH2 and O2 also vs. the references of `rccsd.py` (1e-9). `project` also with 2 and 4 irreps that lack some kinds of orbitals.
- `restricted_open_shell` vs. `CcsdEquations::with_coupling` plus the terms of `f_mi`, `f_ae`, both projected (1e-12): energy, first order, all terms, irregular amplitudes, orbitals and Fock matrices, 8 cases with 0–3 closed, 0–2 open, 0–3 empty.
- PySCF 2.15.1 (1e-9): H2O STO-3G and cc-pVDZ, OH, CH2, O2 (D∞h) cc-pVDZ, each UHF and ROHF. Frozen 1s, both ways: H2O RHF, OH UHF and ROHF, CH2 ROHF. Fitted integrals: H2O RHF, OH UHF and
  ROHF. Cholesky vs. exact within the threshold for 1e-4, 1e-6, 1e-8. H2 cc-pVDZ = full CI, RHF and UHF. `reference_scripts/ccsd.py` also checks Crawford project 5.
- First amplitudes = MP2 (1e-13), UHF = ROHF = RHF for closed shells, two distant He, one electron, no empty orbitals, thresholds, memory budget at every size and for the DIIS history.
- T₁ diagnostic vs. PySCF amplitudes (1e-8), ROHF with common orbitals of both spins (no projection) and with a frozen core. Energy errors at 1e-7 / 1e-9 with DIIS: at most 4e-10 Eₕ (H2O, OH, CH2, O2).

## Performance

(T) alone, ms, 1 thread, i7-9750H, 2026-12-31, load 2–8, as the difference of the medians `with` − `without` of `ccsd_t` (short runs, better of two in turns), before (470b108, `BlockTensor` contractions) → after M12.2; PySCF without symmetry from the probe in M12, slightly other geometries:

| System | before | after | PySCF |
|---|---|---|---|
| H2O cc-pVDZ, one block | 17 | 3.8 | 13 |
| 2 H2O cc-pVDZ, one block | 805 | 260 (220 in a quieter run) | 441 |
| N2 cc-pVDZ, one block | 48 | 13 | 31 |
| N2 cc-pVDZ, `m` | 39 | 6.4 | 31 |
| N2 aug-cc-pVTZ, `m` | 300 | 65 | 4211 |

He2 and He–H2: too small a part of the whole to be resolved this way (before 2.5 and 28 ms, now a few ms at most).
Before, the reordered copies of `V³` elements (about 12 per task) took most of the time, and for N2 the analysis of layouts and allocation. Batches of several orbitals were slower (2 H2O 805 → 3130 ms for two), except for N2 cc-pVDZ with `m` (37 → 20 ms for three). Now matrix products dominate.

Open shells, `uhf_with` − `uhf_without`, ms, 1 thread, 2026-12-31, load 2–5, short run; PySCF `uccsd_t` without symmetry, same geometries, 1 thread, best of 3. RHF from the same run:

| System | UHF | RHF | PySCF UHF |
|---|---|---|---|
| H2O cc-pVDZ, one block | 9.7 | 3.9 | 77 |
| 2 H2O cc-pVDZ, one block | 828 | 250 | 3431 |
| N2 cc-pVDZ, one block / `m` | 32 / 8.9 | 13.6 / 5.6 | 214 |
| N2 aug-cc-pVTZ, `m` | 130 | 63 | – |
| O2 cc-pVDZ, one block / `m` | 37 / 15 | – | 230 |

The table is from M16.1. M16.4, `OpenShellTriples::energy` alone (without making ladders and lines), ms, 1 thread, 2026-12-31, load 1–3, both builds in turns, best of 3 rounds, 9acf912 → after:

| System | UHF | ROHF |
|---|---|---|
| 2 H2O cc-pVDZ, one block | 693 → 649 | |
| O2 cc-pVDZ, one block | 38.1 → 34.2 | 39.9 → 38.5 |
| O2 cc-pVDZ, `m` | 8.2 → 2.7 | 8.5 → 3.0 |
| N2 aug-cc-pVTZ, `m` | 121 → 60 | |

Whole calculations with one iteration (`bench_compare.sh`, 2 rounds): `m` 0.76–0.85, one block 0.92–1.01. Now the products take 70–90 % without symmetry and about 60 % for N2 aug-cc-pVTZ, the sum over `abc` most of the rest;
for O2 and N2 cc-pVDZ with `m` about half each. Phases timed in runs minutes apart had shown 1.33 for 2 H2O: compare builds only in turns.

Follow-up, against 873d52a, ms, builds in turns with a rotating start (the CPU slows down when warm, by up to 25 %, so only compare within a row; best of 3–8 single runs):

| System | Ladders and pairs, UHF | ROHF | Energy, UHF |
|---|---|---|---|
| O2 cc-pVDZ, `m` | 3.5 → 2.1 | 3.8 → 2.7 | 3.0 → 2.9 |
| O2 cc-pVDZ, one block | 1.9 → 1.1 | 2.4 → 1.2 | 35.7 → 34.2 |
| N2 aug-cc-pVTZ, `m` | 9.6 → 7.0 | | 79 → 72 |
| 2 H2O cc-pVDZ, one block | 13.1 → 9.3 | | 813 → 779 |
| He–H2 aug-cc-pVTZ, one block | 5.7 → 5.2 | | 29.0 → 28.3 |

`ElementReader` finds the block of each combination of spins once per tensor, and a sub-block once per pair of species, not per orbital. The first product overwrites `U` instead of zeroing it first.
Limits: products of the shapes in (T) (703–1444 × 38, summed 48) reach 40–46 GF/s, 512³ 47–49, so better matrix code gains at most about 10 %; layouts with `p` or the pairs fastest are equal there.
Tried without gain: adding three factor pairs of the disconnected part in one loop. Left: fewer operations (none known for separate spins).

Threads of (T) (M9.6b): the last argument of the `_ccsd_t` functions, `triples_threads`, apart from `threads` of the iterations. `CcsdTResult::triples_time` has all after the iterations, for RCCSD with the transformation to semi-canonical orbitals; so the type has no `PartialEq`.

Threads (M9.1, 2027-01-01, i7-9750H, 6 cores, idle; best of 2; the rest of CCSD is serial except DIIS). (T) alone, s:

| | before | 1 thread | 6 | 12 |
|---|---|---|---|---|
| RHF, 3 H2O cc-pVDZ | 3.30 | 3.14 | 1.03 | 1.10 |
| UHF, 2 H2O without one H | 0.39 | 0.34 | 0.10 | 0.11 |
| RCCSD, the same | 0.45 | 0.43 | 0.17 | 0.18 |

Iterations (M9.4, 2027-01-01, same computer, load 3–7, best of 2; cc-pVDZ, o2 = 2 H2O without one H), ms per iteration, f72fb6e → 1 / 2 / 6 / 12 threads. Setup: M9.5 below:

| | before | 1 | 2 | 6 | 12 |
|---|---|---|---|---|---|
| RHF, 3 H2O | 273 | 261 | 176 | 125 | 128 |
| UHF, o2 | 93 | 90 | 62 | 52 | 58 |
| ROHF-UCCSD, o2 | 95 | 90 | 61 | 52 | 57 |
| RCCSD, o2 | 83 | 84 | 62 | 58 | 67 |
| RHF, N2 aug-cc-pVTZ, `m` | 10.2 | 9.8 | 9.8 | 10.6 | 10.7 |
| RHF, 1 H2O | 1.3 | 1.2 | 1.3 | 1.5 | 1.6 |

Setup (M9.5, integrals over orbitals before the first iteration, 2027-01-01, load 3–7, best of 1–2), ms, 23e16ef → 1 / 2 / 6 / 12 threads: RHF 3 H2O Cholesky 518 → 501 / 367 / 306 / 307, exact 511 → 506 / 357 / 270 / 326; UHF o2 (1 thread best of 7)
141 → 140 / 106 / 95 / 77; RCCSD o2 55 → 60 / 49 / 40 / 42; N2 aug-cc-pVTZ 43 → 40 / 40 / 41 / 44. Serial: zeroing of the tensors and filling the ladder's integrals.

Energies equal to the last bit to f72fb6e and between 1 and 6 threads. Smallest parts 2¹⁷–2¹⁹ multiplications and 2¹³–2¹⁵ copied elements: o2 58 → 52 ms from the largest to the chosen 2¹⁸ / 2¹³, 3 H2O the same.

M9.1, whole program, s: 7.92 → 7.74 / 5.68 / 5.83, 3.04 → 2.85 / 2.59 / 2.56, 2.59 → 2.39 / 2.19 / 2.28. One H2O (median of 40): 44.8 ms before, 42.6 / 44.0 / 46.6 ms.

M16.2, (T) of the three methods, ms, 1 thread, 2026-12-31, load 5–7, best in 1.5 s, one iteration with − without (T):

| System, cc-pVDZ | UHF | ROHF | RCCSD |
|---|---|---|---|
| O2, one block / `m` | 43 / 11.5 | 48 / 12.4 | 59 / 16.3 |
| CH2 + H2O, one block | 564 | 580 | 820 |

The rest for RCCSD is the second transformation of the integrals and the rotation (not measured separately). In all of these (T) fits in the smallest budget with which CCSD works.

`(bd|kc)` as `bdk|c` and traces instead of two (closed shell) copies of `o V³` integrals, 1 thread, 2026-12-30, load 2–5, against c713095. One iteration = (setup + 5 iterations − setup) / 5, criterion with short measurements,
both builds in turns, fastest of 4–5 rounds; setup unchanged (0.97–1.06):

| System | Iteration |
|---|---|
| RHF: He–H2 plane, aug-cc-pVTZ | 7.67 → 4.13 ms |
| RHF, `m`: He2 aug-cc-pVTZ; N2 cc-pVDZ; N2 aug-cc-pVTZ | 1.09 → 1.02; 2.58 → 2.42; 14.15 → 11.22 ms |
| RCCSD: H–H2 plane, aug-cc-pVTZ; O2 cc-pVDZ | 17.9 → 15.3; 12.7 → 12.3 ms |
| 2 waters, cc-pVDZ, no symmetry: RHF; RCCSD | 32.2 → 32.0; 117 → 119 ms |

Then RCCSD without the copy for `N_kc,id (ad|kc)`, against 076f586, same method, fastest of 3 rounds, load 5–10: H–H2 18.3 → 9.0, O2 12.6 → 12.1, 1 water 5.14 → 5.30, 2 waters 124 → 125 ms; setup unchanged (0.96–1.04).

`bench_compare.sh` was too noisy for this (one round on an idle machine changed all ratios by 0.8, unchanged setups too).

M15.6, RHF, exact, parities → `m`, 1 thread, 2026-12-30, load ~3. Setup: criterion; iteration (`updated`) and ladder: fastest of 25, two runs equal within 3 %; memory of all integrals:

| System | Irreps | Setup | Iteration | of it ladder | Integrals |
|---|---|---|---|---|---|
| He2, aug-cc-pVTZ | 8 → 10 | 7.0 → 5.1 ms | 0.80 → 0.97 ms | 0.045 → 0.042 ms | 3.20 → 2.13 MB |
| N2, cc-pVDZ | 8 → 10 | 2.0 → 1.8 ms | 2.13 → 2.33 ms | 0.034 → 0.035 ms | 0.58 → 0.41 MB |
| N2, aug-cc-pVTZ | 8 → 14 | 100 → 45 ms | 16.8 → 12.0 ms | 1.63 → 0.77 ms | 51.7 → 26.6 MB |

M15.7, the same with Cholesky vectors (1e-6), parities → `m`, load ~4. One core, lowest median of 6 rounds, setup: He2 5.5 → 3.6, N2 cc-pVDZ 1.44 → 1.38 ms; setup + 5 iterations: 11.5 → 8.5, 13.8 → 14.5 ms.
N2 aug-cc-pVTZ (median of 3 rounds): 81 → 32 and 163 → 101 ms. Code before against after for the same functions, both builds in turns: 0.83–1.10, spreads up to 1.6.

Exact integrals again, setup + 5 iterations: 12.8 → 11.2, 14.1 → 16.6, 198 → 137 ms. Profiles of these (SCF and integrals of the benchmark included): `add_strided`, `add_run` and finding the sub-blocks (`locate`, `for_each_sub_block`, `decompose`) take
more than the matrix products, so the reordered copies limited the iterations; the two largest are gone since (table above), and finding the sub-blocks is faster (`qc_tensor.md`).
Real functions against 8836b44: He–H2, N2 0.97–1.00; H–H2 RCCSD and spin orbitals 1.02–1.13 in one comparison, best of three more runs of the latter 1.01–1.04, within the spread (up to 1.18).

M15.8, spin orbitals, exact, parities → `m`, 1 thread, 2026-12-30, load 5–10, fastest repetition in 2.5 s; memory is the smallest budget for which the setup works:

| System | Setup | Setup + 5 iterations | Memory |
|---|---|---|---|
| N2, aug-cc-pVTZ, UHF | 367 → 222 ms | 828 → 460 ms | 149 → 83 MB |
| N2, cc-pVDZ, UHF | 7.0 → 6.0 ms | 50.4 → 50.9 ms | 1.8 → 1.4 MB |
| O2, cc-pVDZ, ROHF | 7.2 → 6.7 ms | 62.7 → 65.3 ms | |

Same functions against a5b409d, small program with both builds in turns: ROHF H–H2 (setup), O2 with parities and in one block, RHF N2 with `m`: 0.98–1.06, within the spread. `bench_compare.sh` with 2 rounds had shown 1.0–1.28 for the same
cases, from load alone; its filter doesn't skip the SCF and integrals of all other systems of a group, so it took 10 minutes.

M15.9, RCCSD, exact, parities → `m`, measured in the same way, load 3–7:

| System | Setup | Setup + 5 iterations | Memory |
|---|---|---|---|
| N2 (closed shell), aug-cc-pVTZ | 98 → 60 ms | 348 → 245 ms | 44.3 → 24.7 MB |
| N2 (closed shell), cc-pVDZ | 2.97 → 2.96 ms | 37.2 → 41.3 ms | 0.61 → 0.47 MB |
| O2, cc-pVDZ | 3.86 → 3.79 ms | 58.8 → 60.4 ms | 0.82 → 0.62 MB |

Same functions against b75496b (H–H2, O2, N2, 1 water without symmetry; RCCSD and RHF): 0.98–1.05 for the fastest of two runs, RHF N2 with `m` equal in eight alternations.

M14.9, `rohf_ccsd`, criterion, 1 thread, 2026-12-30, load 3–8, `EriBlocks` with one irrep → with those of the molecule:

| System | Setup | Setup + 5 iterations | Integrals |
|---|---|---|---|
| H–H2 plane, aug-cc-pVTZ | 947 → 389 ms | 1142 → 465 ms | 286 → 166 MB |
| O2, cc-pVDZ | 19.9 → 7.4 ms | 150 → 55 ms | 8.05 → 1.76 MB |

The two further orders of `⟨ef‖mb⟩` take 19.4 and 0.68 MB of it; without them 5 iterations took 546 and 82 ms.
From `EriTensor` against cb5444c, `bench_compare.sh` (2 rounds), new / old: UHF 1 water setup 0.97, 5 iterations 0.88, 2 waters 0.95, H–H2 ROHF 0.88 (spread up to 1.18). Not profiled.

M14.8, RCCSD, criterion, 1 thread, 2026-12-30, load ~3, `EriBlocks` with one irrep → with those of the molecule:

| System | Setup | Setup + 5 iterations |
|---|---|---|
| H–H2 plane, aug-cc-pVTZ | 417 → 211 ms | 623 → 270 ms |
| O2, cc-pVDZ | 10.3 → 5.0 ms | 123 → 86 ms |

From `EriTensor` against 125f794, `bench_compare.sh`, 5 iterations, new / old: RCCSD 1 water 1.06 (spread 1.5), 2 waters 0.92 (1.2), H–H2 0.85 (1.3); RHF 2 waters 0.96, He2 in blocks 0.89.
Profile of 1 water: reordered copies are the largest part of the CCSD (`add_strided`, `add_run` 23 % of a run that includes the SCF), the copies of `project` 5 % before contiguous elements got their own loop. O2 gains little per iteration, probably from the work per sub-block as for N2 (not profiled).

M14.6, RHF, criterion, 1 thread, 2026-12-29, load ~4, `EriBlocks` with one irrep → with those of the molecule:

| System | Setup | Setup + 5 iterations | One iteration (fastest of 12) | Integrals | of it third order of `(bd\|kc)` |
|---|---|---|---|---|---|
| He–H2 plane, aug-cc-pVTZ | 403 → 172 ms | 457 → 240 ms | 10.0 → 6.2 ms | 90.8 → 49.0 MB | 2.5 MB |
| He2, aug-cc-pVTZ | 59 → 6.6 ms | 80 → 14 ms | 2.8 → 0.91 ms | 18.0 → 2.6 MB | 0.19 MB |
| N2, cc-pVDZ | 7.1 → 1.7 ms | 25 → 14 ms | 2.6 → 2.2 ms | 2.59 → 0.42 MB | 0.07 MB |

Ladder per iteration: 4.6 → 1.4, 0.72 → 0.061, 0.16 → 0.13 ms. What is left for N2 is the work per sub-block (up to 512) of about 45 contractions, not products.
Setup of He–H2 in blocks, ladder 145 ms: first halves 51, second halves 68, adding to the pairs 18 ms. With one irrep `EriBlocks` is slower than `EriTensor` (He–H2 setup 339 ms).
M14.7b, setup from vectors (Cholesky 1e-6), criterion, 2026-12-30, load ~3, `EriFactors` / one block / blocks: He–H2 476 / 384 / 110 ms, He2 57 / 53 / 3.4, N2 5.7 / 4.5 / 1.0, 1 water 3.04 / 2.50, 2 waters 66 / 56 ms.
With 5 iterations, one block / blocks: 413 / 140, 66 / 7.7, 21 / 12.9 ms.
From `EriTensor` against 0f72195, `bench_compare.sh`, new / old: 1 water 5 iterations 1.07 (spread 1.4), 2 waters setup 0.96, 5 iterations 0.99, He–H2 0.83 and 0.96, Cholesky setup 0.91 and 0.97.

M11.13, criterion, 1 thread, 2026-12-29, both builds run alternately (load ~4), before (7d71946) → after:

| System | Setup | Setup + 5 iterations | One iteration |
|---|---|---|---|
| 1 water, cc-pVDZ, UHF | 15.1 → 8.4 ms | 71 → 49 ms | 11.2 → 8.2 ms |
| 2 waters, cc-pVDZ, UHF | 402 → 222 ms | 1742 → 1384 ms | 268 → 232 ms |
| 2 waters, cc-pVDZ, ROHF | 439 → 224 ms | 1855 → 1352 ms | 283 → 226 ms |
| He–H2, aug-cc-pVTZ, UHF | 1267 → 888 ms | 1689 → 1208 ms | 84 → 64 ms |

Before, reordered copies were 363 of 1089 ms of the contractions of 2 waters (5 iterations). Not profiled again after the change.

M11.12, criterion, 1 thread, 2026-12-29, both builds run alternately (load ~4), before (97486dd) → after, UHF. RHF unchanged:

| System | Setup | Setup + 5 iterations | One iteration |
|---|---|---|---|
| 2 waters, cc-pVDZ | 444 → 372 ms | 1592 → 1413 ms | 230 → 208 ms |
| He–H2, aug-cc-pVTZ | 2145 → 1185 ms | 2664 → 1500 ms | 104 → 63 ms |

UHF stores 1.5 instead of 3 `V⁴` numbers for the ladder. Timings drift by 20 % between runs on this machine: compare builds alternately.

M11.8 (9f31987) → M11.9, criterion, 1 thread, 2026-12-28, other load ~5, so only the ratios count, RHF:

| System | Setup | Setup, Cholesky | Setup + 5 iterations | One iteration |
|---|---|---|---|---|
| 1 water, cc-pVDZ | 6.7 → 4.0 ms | 7.5 → 5.4 ms | 22 → 14 ms | 3.1 → 2.1 ms |
| 2 waters, cc-pVDZ | 171 → 100 ms | 167 → 139 ms | 538 → 367 ms | 73 → 53 ms |
| He–H2, aug-cc-pVTZ | 827 → 432 ms | – | 991 → 510 ms | 33 → 16 ms |

Setup of He–H2 in M11.8: ladder 495 ms, the five other classes 126 ms, of which the first half of the transformation about 22 ms each.
Least memory in `V⁴` numbers: He–H2 between 0.55 and 0.6 (Cholesky 0.6–0.7; not measured before), 2 waters 2.95 → 3.16, mostly `o V³` integrals and the DIIS history.
Profile of 2 waters (SCF of the benchmark included): matrix products about 45 %, `add_permuted` 16 % (was 25 %), new buffers 4 %.

M11.7, criterion, 1 thread, 2026-12-28, light load, before (05e94b9) → after the closed-shell equations over spatial orbitals (M11.7), RHF:

| System | Setup | Setup + 5 iterations | One iteration |
|---|---|---|---|
| 1 water, cc-pVDZ | 5.1 → 3.9 ms | 35 → 15 ms | 6.0 → 2.3 ms |
| 2 waters, cc-pVDZ | 140 → 111 ms | 776 → 374 ms | 127 → 53 ms |
| He–H2, aug-cc-pVTZ | 721 → 591 ms | 963 → 701 ms | 48 → 22 ms |

UHF is unchanged (62 ms, 1.36 s with setup).

Ladder alone (minimum of 15, ms, random numbers), plain → pairs (M11.8):

| o, V | 1, 67 | 2, 67 | 5, 67 | 5, 19 | 10, 38 |
|---|---|---|---|---|---|
| plain | 8.1 | 13.3 | 29.8 | 0.15 | 9.6 |
| pairs | 2.0 | 5.0 | 8.5 | 0.07 | 2.9 |

Whole calculation, setup + 5 iterations, M11.7 → M11.8 on a busier machine (only the ratios count): 1 water 20.8 → 19.3 ms, 2 waters 570 → 443 ms, He–H2 1025 → 925 ms; setup unchanged within noise.
Memory for He–H2 (converged, all tensors): works with 0.6 `V⁴` numbers (2.7 times slower) and at full speed from 0.7 on; M11.7 needed 2.0.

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

RCCSD, M11.14 → M11.16 (2026-12-29, busy desktop, passes with a steady RHF control only): setup 2 waters 253 → 105 ms, H–H2 aug-cc-pVTZ 0.95–1.06 → 0.43–0.54 s; one iteration 2 waters about 245 → 200 ms, 1 water 9.6 → 7.5 ms,
H–H2 about 45–50 → 35–60 ms (too noisy to tell). RHF unchanged. Not profiled.

M15.10d, O2⁺ cc-pVDZ (²Πg), exact, πx with a plane → `m = 1`, criterion `ccsd_pi_state`, 1 thread, 2026-12-31, load ~4. Setup: UHF 9.4 → 6.1, RCCSD 4.8 → 4.1 ms; setup + 5 iterations: 57.3 → 40.5, 58.5 → 46.3 ms.
Against 5b29eb9: N2 and O2 cc-pVDZ with `m`, setup 1.02 and 0.99, setup + 5 iterations O2 0.94; N2 1.12 in `bench_compare.sh`, but equal (13.0 against 12.1–13.2 ms) in 4 more rounds in turns.
