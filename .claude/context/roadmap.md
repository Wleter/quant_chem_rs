# Roadmap

The plan from an empty workspace to Hartree–Fock, coupled-cluster (CCSD, CCSD(T)) energies and
potential energy curves/surfaces built from them.

**Every decision (`D…`) and every feature (`F…`) is the author's to make.** Claude explains the
options, pros and cons, and may give a recommendation. It never picks one itself, and never
implements a feature whose required decisions are still `open`. Record answers here
(`decided: <choice> (<date>)`) and, for conventions, also in `workspace.md`. When a decision is
made, shrink its detail section to the choice and its reasoning and move the option text to
`roadmap_archive.md`.

Other parts: `roadmap_decisions.md` (details of the decisions `D…`), `roadmap_features.md` (features
`F…`), `roadmap_done.md` (finished milestones), `roadmap_archive.md` (rejected options).

Reading order for Claude: "Principles", "Status summary" and the current milestone always;
single sections of the other files only when relevant.

Status words: `open`, `decided: …`, `proposed` (not yet agreed), `agreed`, `done`. Increments of
an agreed milestone are checkboxes: `1. [x] <increment> — <one line>. (done: <commit>)`. Plan
changes are noted as `Deviation: <what and why>`.

---

## Principles (decided by the author, 2026-12-14)

1. **Pure Rust, no bindings to quantum-chemistry libraries.** No FFI wrappers of libcint,
   libint, PySCF etc. Small, focused pure-Rust crates are acceptable after evaluation (see D1).
   General pure-Rust dependencies (faer, rayon, serde) are normal dependencies, still agreed
   case by case.
2. **Modern user interaction.** Library-first API. A declarative input file in a modern format
   with a published schema. Machine-readable structured output. Clear error messages pointing at
   the offending input. No fixed-column formats, magic keywords or order-dependent cards as in
   older codes. Every run records the fully resolved input (including defaults), program version
   and git hash, so results are reproducible.
3. **Performance matters.** This is a numerical project. Hot spots (integral kernels, Fock
   build, integral transformation, CC contractions, (T)) are designed for speed from the start
   and measured with benchmarks. See `skills/rust-dev-workflow/references/performance.md`.
   Correctness first: every optimised path is tested against a simple reference path.

## Status summary

| ID | Decision | Needed by | Status |
|----|----------|-----------|--------|
| D1 | Integral engine (own algorithm vs. pure-Rust crate) | M2 | decided: own McMurchie–Davidson (2026-12-14) |
| D2 | Boys function evaluation | M2 | decided: series/asymptotic reference + tabulated Taylor fast path (2026-12-14) |
| D3 | Cartesian vs. spherical basis functions | M1 | decided: both, compute Cartesian, transform (2026-12-14) |
| D4 | Component ordering and normalisation | M1 | decided: PySCF/libcint ordering, axial `x^l` = 1 Cartesian normalisation (2026-12-14, normalisation confirmed 2026-12-15) |
| D5 | Basis-set source and format | M1 | decided: user-provided BSE JSON (BSE schema), Python converters for other formats (2026-12-14) |
| D6 | Units, physical constants, geometry input units | M0 | decided: Hartree a.u. internally, `unit_systems` (CODATA 2022), explicit input unit (2026-12-14) |
| D7 | ERI notation and storage (in-core, direct, density fitting) | M3 | decided: chemists' `(ij\|kl)`, in-core first, behind an abstraction that direct SCF and DF can implement later (2026-12-15) |
| D8 | Density-matrix convention | M4 | decided: densities count electrons; struct `Density` with named accessors `alpha()`, `total()`, … (2026-12-16) |
| D9 | HF variants and their order (RHF, UHF, ROHF) | M4 | decided: all three, in the order RHF → UHF → ROHF (2026-12-16) |
| D10 | Orthogonalisation of the AO basis | M4 | decided: canonical with threshold ~1e-8, symmetric when nothing is dropped (2026-12-16); Cartesian shells in normalised `r^{2k}Y` functions (2026-12-18) |
| D11 | Initial guess | M5 | decided: SAP by default, the previous point's density in PES scans; SAP data bundled (2026-12-16) |
| D12 | SCF convergence acceleration | M5 | decided: DIIS first, then damping and level shifting (2026-12-16) |
| D13 | Point-group symmetry | M5 | decided: orbitals only for now; diatomics, then atom + diatom; speed-up from symmetry with high priority later, general groups after that (2026-12-16); design 2026-12-18: user frame kept, all linear and planar molecules, explicit `Symmetry` (default detect) |
| D14 | Tensor storage for post-HF | M10 | decided: own thin tensor type, contractions as `qc_matrix` products (2026-12-26) |
| D15 | Parallelism model | M0 | shared memory decided (2026-12-27): selectable level (input entry, default `"auto"`), levels combinable, `rayon` behind an own type; not implemented, one thread for now. Distributed and GPU open; direction (2026-12-15): shared-memory and distributed CPU plus GPU acceleration wanted; faer is now behind `qc_matrix` (D26) |
| D16 | Coupled-cluster formulation | M11 | decided: all, in the order spin-orbital → closed-shell spin-adapted → open-shell (2026-12-26) |
| D17 | Frozen core | M10 | decided: nothing frozen by default; keyword or orbitals per element; `"standard"` is a small core (2026-12-27) |
| D18 | Input file format | M6 | decided: JSON5 (+ TOML, JSON, JSONC), generated JSON Schemas, as `coupled_chan_cli` (2026-12-14) |
| D19 | Output formats | M6 | decided: JSON + schema, a.u. declared once, written on failure, selectable content, log on stderr (2026-12-21); scans in D24 (2026-12-23) |
| D20 | User interface (CLI, library, Python) | M6 | decided: CLI (`clap`) main for now, Python later; `qc_calculation` + `qc_cli` (2026-12-21) |
| D21 | Error-handling policy | M0 | decided: proposal confirmed, `thiserror` in libraries + `anyhow` in applications (2026-12-14) |
| D22 | Reuse from `coupled_chan_rs` | M0 | decided: `assert_approx_eq!` copied, `unit_systems` as pinned git dependency (2026-12-14); nothing further is taken from there (2026-12-23) |
| D23 | Crate layout | M0 | decided up to M8 (crates in `workspace.md`); post-HF crates open |
| D24 | PES scan specification and coordinates | M7 | decided: grid tree with quadrature; diatomic, Jacobi, formulas, geometry lists; shared input, index ranges `-i`; CSV via `collect` (2026-12-23) |
| D25 | Build profile and CPU targeting | M0 | decided: `target-cpu=native` in `.cargo/config.toml`; extra profile `release-lto` (fat LTO, 1 codegen unit), gain vs. `release` to be measured (2026-12-15); dev profile at `opt-level = 3` (2026-12-23) |
| D26 | Dense matrix type and backend | M3 | decided: own `qc_matrix` types (owned `Vec<f64>`, column-major, `f64`, owned + views), faer only inside (2026-12-15) |
| D27 | Relativistic Hamiltonian (scalar, spin-orbit) | later | ECPs first (F20, author 2026-12-26); the others open |
| D28 | Compression of the ERIs: Cholesky or density fitting | F19 | decided: all three as options: Cholesky, auxiliary basis from a file, generated auxiliary basis (2026-12-26) |
| D29 | Selecting compressed ERIs in the input, default and threshold | F19 | decided: `integrals.storage` with `cholesky_threshold` or `auxiliary_basis: { generate or file }` (2026-12-26) |
| D30 | Rules for the generated auxiliary basis | F19 | decided: AutoAux (author, 2026-12-26); other rules are F37 |
| D31 | Integrals of the semi-local part of ECPs | F20 | decided: quadrature per pair of shells (2026-12-26) |
| D32 | Where the replaced core electrons are counted | F20 | decided: in `Molecule`, one effective charge (2026-12-26) |
| D33 | ECPs in the input | F20 | decided: from the basis file automatically; inline in the BSE layout (2026-12-26) |
| D34 | Initial guess with ECPs | F20 | decided: SAP with the outer screening only (2026-12-26) |
| D35 | Separating the frozen core | M10 | decided: whole canonical orbitals (default) or rotated ones (2026-12-27) |
| D36 | Correlation in the input | M10 | decided: `correlation` section beside the Hartree–Fock method (2026-12-27) |
| D37 | MP2 for ROHF references | M10 | decided: RMP2, semi-canonical orbitals with singles (2026-12-27) |
| D38 | Integrals for MP2 | M10 | decided: all storages, vectors of the SCF (2026-12-27) |
| D39 | Integral notation inside CC | M11 | decided: antisymmetrised physicists' `⟨pq‖rs⟩` inside the CC crate, chemists' outside (2026-12-27) |
| D40 | Storage of the spin-orbital tensors | M11 | decided: blocks αα, αβ, ββ from the start (2026-12-27) |
| D41 | Open-shell CCSD in the input | M11 | decided: `method: "ccsd"` for RHF, UHF and ROHF in M11 (2026-12-27) |
| D42 | Convergence of CCSD | M11 | decided: amplitudes 1e-7, energy 1e-9 Eₕ, 100 iterations, DIIS history 8 (2026-12-27) |
| D43 | T₁ diagnostic | M11 | decided: always in the output, no warning (2026-12-27) |
| D44 | T₁ diagnostic for ROHF | M11 | decided: Psi4's formula, without the spin polarisation of closed shells (2026-12-28) |
| D45 | Vectors (Cholesky, fitting) in CCSD | M11 | decided: assemble all integrals once; batches for `⟨ab‖ef⟩` considered in M11.6 (2026-12-28) |
| D46 | Form of the closed-shell CCSD equations | M11 | decided: integrals dressed with T₁ (2026-12-28) |
| D47 | The integrals over four empty orbitals | M11 | decided: B, C, D and E, to choose between fast and small; B done, C–E later (F38) (2026-12-28) |
| D48 | CCSD when these integrals don't fit in memory | M11 | decided: error until C–E of D47 exist (F38, later) (2026-12-28) |
| D49 | The closed-shell path of the spin-orbital code | M11 | decided: removed, tests compare with `uhf_ccsd` (2026-12-28) |
| D50 | When symmetry blocks come | M11 | decided: after M11.9, as an own design (2026-12-28) |
| D51–D56 | Open-shell CCSD | M11 | decided: Stanton's equations kept for UHF/ROHF; RCCSD of Knowles et al., projection first, then own equations; `variant`, default `rohf_uccsd`; one frozen core for both spins in all ROHF methods (2026-12-28) |
| D57 | Symmetry used for blocks | M14 | decided: parities of real orbitals, prepared for `m` of complex ones, which is wanted later with high priority (2026-12-29) |
| D58–D59 | Symmetry blocks: which CCSD codes, which integrals | M14 | decided: all CCSD codes; integrals, transformation, J/K and unique shell quartets (2026-12-29) |
| D60–D63 | Symmetry blocks: MP2, plain integrals, Cholesky, `vvov` | M14 | decided: MP2 in blocks too; `EriTensor`/`InCoreJk` stay as reference; Cholesky per irrep; `vvov` in three orders (2026-12-29) |
| D64–D67 | Blocks by `m`: convention, when used, open-shell Π, `±M` stored once | M15 | decided: no complex conjugation; always for linear molecules; option πx/πy or `m = ±1`; `±M` once for orbital tensors (D67) postponed until memory is an issue (2026-12-31) |
| D68 | Π states with `m = ±1` | M15.8, M15.10 | decided: different orbitals for `+m` and `−m`, open-shell MP2 and CCSD general, at no cost for equal ones (2026-12-30); input: D69–D71 |
| D69–D71 | Input for `m = ±1`, default, occupations | M15.10b | decided: `symmetry: "angular_momentum"`; `"detect"` stays an error for a half-filled pair and names both options; `"pi+"`, `"pi-"` in `scf.occupation` (2026-12-31) |
| D72–D76 | Interaction energies: fragments in the input, uncorrected energies, output, symmetry with Cholesky, settings per fragment | M13.1 | decided: `interaction.fragments` by atom number; corrected only; summary per fragment; common symmetry with Cholesky; charge, multiplicity, occupation per fragment (2026-12-31) |
| D77–D80 | Extrapolation to the basis-set limit: where, correlation energy, Hartree–Fock energy, cardinal numbers | M13.3 | decided: command `extrapolate` on finished results; `X⁻³`, two points; two points with `exp(−1.63 X)`; numbers given explicitly (2026-12-31) |
| D81–D84 | CCSD(T): input and output, loop over the triples, threads, library interface | M12 | decided: `method: "ccsd(t)"`; fixed `ijk`; one thread, but written as independent tasks so that threads are easy to add; own function `rhf_ccsd_t` (2026-12-31) |

| Milestone | Status |
|-----------|--------|
| M0 Workspace infrastructure | done in substance (covered by M1, M2, 2c6308c); D15 open |
| M1 Molecule and basis sets | done (1f8f9fd) |
| M2 One-electron integrals | done (98c1df3) |
| M3 Two-electron integrals | done (7102457); no further optimisation for now (author, 2026-12-16) |
| M4 Minimal RHF | done (agreed 2026-12-16) |
| M5 Robust SCF | done (closed by the author 2026-12-23) |
| M6 Input, output, CLI | done (closed by the author 2026-12-23) |
| M7 PES scans | done (closed by the author 2026-12-23) |
| Charges and dipole moment | done 45c5fc7 |
| M8 UHF / ROHF, stability analysis | done 061687c (agreed 2026-12-23/24) |
| F19 Compressed ERIs (Cholesky / density fitting) | done 07c8800 (closed by the author 2026-12-26) |
| M9 Performance pass for HF | proposed, postponed after M10 (author, 2026-12-27) |
| M10 AO→MO transformation and MP2 | done 7f00da5 (closed by the author 2026-12-27) |
| M11 CCSD | agreed (2026-12-27), increments 1–16 done, all that were planned; symmetry blocks are M14 |
| M12 CCSD(T) | agreed (2026-12-31), increments 1, 2 done |
| F30 Obara–Saika / Head-Gordon–Pople integral engine | proposed, next after M12 (author, 2026-12-31), needs its own design |
| M13 Interaction energies (counterpoise, CBS) | agreed (2026-12-31), increments 1–3 done, all that were planned |
| M14 Symmetry for speed | agreed (2026-12-29), increments 1–10 done, all that were planned (done: d8f8267) |
| M15 Symmetry blocks by `m` for linear molecules | agreed (2026-12-30), increments 1–10 done (978c4e5); 11–12 stability analysis with `m` (agreed 2026-12-31) done (aab9079), 13 complex rotations (asked for by the author 2026-12-31) (done: 1695bfc) |

---

## Milestones

M0–M8, M10, M11, M14 and M15 are in `roadmap_done.md`; the others are proposals, refined in each milestone's design step.
Increment size: about 400 changed lines of non-test code as a guide (see the skill).

### M9 Performance pass for HF
1. Profiling of the RHF/UHF pipeline, parallel Fock build, benchmarks vs. PySCF timings on a
   medium molecule (e.g. ~200 basis functions). Record numbers in the crate context.

### M12 CCSD(T)
Agreed 2026-12-31, decisions D81–D84 in `roadmap_decisions.md`.
- **Goal:** the (T) energy (Raghavachari et al., <https://doi.org/10.1016/S0009-2614(89)87395-6>) on top of `rhf_ccsd`: single points, scans, interaction energies and `extrapolate`, frozen core, all storages, symmetry
  blocks with parities and `m`. Left out: UHF and ROHF (an error that says so; own milestone later, F17), gradients, threads (D83).
- **Method:** closed-shell equations over spatial orbitals (Rendell, Lee, Komornicki, <https://doi.org/10.1016/0009-2614(91)87003-T>; paper not read, formula checked by the probe), once after CCSD has converged:
  - `W_ijk^abc = P [Σ_d (bd|ai) t_kj^cd − Σ_l (ck|jl) t_il^ab]`, `P`: the sum over the 6 orders of the pairs `ia`, `jb`, `kc`; `V = W + t_i^a (jb|kc) + t_j^b (ia|kc) + t_k^c (ia|jb)`
  - `E = ⅓ Σ_{i≥j≥k} n_ijk Σ_abc W^abc (4 V^abc + V^bca + V^cab − 2 V^acb − 2 V^bac − 2 V^cba) / (ε_i + ε_j + ε_k − ε_a − ε_b − ε_c)`, `n` = 6, 3, 1 for 3, 2, 1 different orbitals. `i = j = k` gives 0 and is skipped.
- **Placement:** new module `triples` in `qc_coupled_cluster`, over `BlockIntegrals` (`vvov`, `ovoo`, `ovov`), `BlockTensor` and `add_block_contraction`; no new integrals, no new dependencies. Interface D84, input D81.
- **Performance:** about `2 o³V⁴ + 2 o⁴V³` operations without symmetry, all in matrix products. Batches of `i`, `j`, `k`, each within one irrep, so `W` is a small `BlockTensor` `ijk|abc` and symmetry comes from the existing
  contractions. Large batches mean fewer contractions (their fixed cost dominates for small molecules, F40), small ones less memory and less double work when batches coincide; the size is set by benchmark and budget.
  The integrals over four empty orbitals and the DIIS history are freed first, so (T) should rarely set the peak memory. Scratch: a few tensors of (batch)³ `V³` numbers, divided by about the number of irreps.
  Benchmark in `benches/ccsd.rs`, also against PySCF (below, which uses no symmetry).
- **Prepared for threads (D83):** the energy is a sum over independent tasks, a loop over them now, a parallel map later, with no other change:
  - Everything shared is computed before the loop and only read in it: integrals, amplitudes, orbital energies, reordered copies. Nothing is filled lazily, no `Cell` or `RefCell`.
  - The list of tasks (batches `I ≥ J ≥ K` with their weights) is made first, the expensive ones first. One function computes one task: `&self` and the task in, `Result<f64, MemoryError>` out, all scratch its own.
  - The energies are kept per task and added in the order of the list, so the result is bitwise the same for any number of threads.
  - The batch size is chosen from the free memory divided by the number of workers, a parameter that is 1 for now, so that tasks running at the same time fit.
  - Already suitable (checked 2026-12-31): `MemoryBudget` is atomic and shared, `BlockTensor` is plain data, products in `qc_matrix` are always serial inside.
  - Limit: with 2 occupied orbitals there are only two triples (`110`, `100`), so He2 and He–H2 gain at most a factor of 2 from this. There the points of a scan are the better level (D15), or later a division of `a` too.
- **Trap with `m`:** a batch of one irrep lacks the conjugates `−m`, so `Use::Conjugated` of `qc_tensor` is not allowed for it. Name the indices with stars, as in `restricted_open_shell`, and test against one block.
- **Verification:** PySCF `ccsd_t` through `reference_scripts/ccsd.py` (1e-9): H2O STO-3G and cc-pVDZ, N2, CO, frozen 1s both ways, fitted; Crawford project 6 (H2O STO-3G). Identities: 0 for two electrons, two distant He = 0,
  a rotation of degenerate orbitals changes nothing, batches of any size agree, blocks (2, 4, 8 irreps, `m`) = one block, optimised = plain sums.
  Physics: He2 in aug-cc-pV5Z against the literature, −1.01 cm⁻¹ (noted in M13).

Increments:
1. [x] (T) energy in the library: `W`, `V`, energy in batches over `BlockTensor`, all symmetries, in the form of independent tasks; plain sums as test reference, PySCF references, first benchmark.
   Tests for the threads to come: the shared data is `Sync` (checked by the compiler), tasks computed in reverse order give the same numbers. (done: 470b108)
   Batches of one orbital for now, not yet chosen from the memory (increment 2). Timings in `qc_coupled_cluster.md`.
2. [x] Speed: reordered copies, not products, took most of the time, so `W` is now computed directly from factors stored for it, one `ijk` at a time. No batches any more (slower except for small N2 with `m`, 37 → 20 ms, now 6), so no size to choose from the memory; `±m` computed once, half the products for two equal orbitals. (done: 5fd265a)
   Scratch is made once per worker and passed to `energy_of`, the rest of the plan for threads is unchanged. Timings in `qc_coupled_cluster.md`.
3. [ ] Input, output, schemas, scans, interaction energies, `extrapolate`; He2 example against the literature.

Probe (2026-12-31, PySCF, i7-9750H, 1 thread, load 1–2.5; all electrons). The formula above in numpy agrees with PySCF to 4e-13 Eₕ (H2O, N2, He2, 2 H2O). Error of (T) at our default CCSD thresholds: at most 3.4e-10 Eₕ, so D42 stays.

| System | o, V | (T), Eₕ | PySCF CCSD, 1e-10 | PySCF (T) |
|---|---|---|---|---|
| H2O cc-pVDZ | 5, 19 | −0.003061 | 0.39 s | 13 ms |
| 2 H2O cc-pVDZ | 10, 38 | −0.006285 | 3.0 s | 0.44 s |
| N2 cc-pVDZ | 7, 21 | −0.011865 | 0.67 s | 31 ms |
| N2 aug-cc-pVTZ | 7, 85 | −0.019488 | 27 s | 4.2 s |
| He2 aug-cc-pVTZ, 5.6 bohr | 2, 44 | −0.0000040 | 0.57 s | 39 ms |
| He–H2 aug-cc-pVTZ | 2, 67 | −0.0000080 | 2.4 s | 0.14 s |

### F30 Obara–Saika / Head-Gordon–Pople integral engine
Next after M12 (author, 2026-12-31). Proposed; the design comes when it starts, since it needs a profile first.
- **Goal:** a second, faster kernel for `(ab|cd)` beside McMurchie–Davidson, which stays as the reference path (D1): Obara–Saika recurrences (<https://doi.org/10.1063/1.450106>), the horizontal recurrence of
  Head-Gordon and Pople after contraction (<https://doi.org/10.1063/1.455553>), specialised kernels for low `l`.
- **What there is to gain:** `EriKernel` is not slow everywhere. Against PySCF (2026-12-16, `qc_integral.md`): 1.2–2.1 times slower for uncontracted s to d, 1.4 times faster for uncontracted f, 1.6–3 times faster with 3 primitives
  per shell; H2O 0.6, (H2O)3 1.07 of PySCF's time. So the target is not yet clear.
- **Constraint:** `EriBlocks` puts symmetry-adapted and spherical functions directly into the Hermite expansions of the bra and ket. The horizontal recurrence works on Cartesian shells, so these transformations have to come after it.
  `(ij|Q)`, `(P|Q)` and Cholesky use the same kernel, with one-function "pairs".
- **To decide in its design:** which classes the new engine takes over, generated or generic kernels, whether symmetry-adapted integrals use it, one interface for both engines.

Increments, a sketch:
1. [ ] Profile whole calculations (HF, scans, compressed integrals) and shell classes, covering the integral part of M9; then the design with its decisions.
2. [ ] Kernel for all `l`, tested against `EriKernel` and the mpmath values.
3. [ ] Specialised low-`l` kernels, choice of engine per class by measured time.
4. [ ] Symmetry-adapted, fitting and Cholesky integrals, if decided.

### M13 Interaction energies and basis-set limit
Agreed 2026-12-31, decisions D72–D76 in `roadmap_decisions.md`. `E_int = E(all) − Σ E(fragment, with the other atoms as ghosts)` at the same geometry (Boys–Bernardi), without the energy for deforming the fragments.
1. [x] Interaction energies of single geometries: input, checks, run, output, common symmetry with Cholesky (D75). (done: 3c17ad4)
2. [x] Scans: each fragment starts from its own density at the previous point, saved for continued scans; `collect` with the columns; RbHe⁺ example without the separate ghost scans. (done: a9ee4d9)
3. [x] Complete-basis-set extrapolation: `qc_cli extrapolate`, `qc_calculation::Extrapolation`, D77–D80. (done: 4d6b46f)

With (T) (M12), compare with the literature: −1.01 cm⁻¹ for He2 in aug-cc-pV5Z.

### F40 Reusable plans of tensor contractions (postponed by the author, 2026-12-31)
Design not agreed, kept for later. The share of the gain falls with the size of the basis set, because the cost of planning depends on the number of sub-blocks only; it helps scans of small linear molecules.
- **Idea:** split `add_block_contraction` / `add_block_permuted` into a plan (order of the indices, layouts of the copies, positions and strides of the sub-blocks, list of matrix products) and its execution. The plan
  depends only on layouts, labels and conjugation. The arithmetic and its order stay, so results must be bitwise equal.
- **Prototype** (`quant_chem_rs_testing/f40/prototype.patch`, on c1b2bd0; thread-local cache, layouts shared by content; all tests of `qc_tensor` pass). CCSD with 5 iterations and setup, `axial`, ms, idle i7-9750H, 1 thread,
  one round in turns (a second one drifted by up to 15 %, same picture for the first two columns):

  | | without | plans per calculation | plans kept between calculations | memory of the plans |
  |---|---|---|---|---|
  | He2 aug-cc-pVTZ | 10.1 | 7.4 | 6.8 | 0.12 MB |
  | N2 cc-pVDZ | 13.2 | 8.5 | 7.1 | 0.43 MB |
  | N2 aug-cc-pVTZ | 113.8 | 105.9 | 105.1 | 0.78 MB |
  | O2 cc-pVDZ, RCCSD | 65.1 | 38.2 | 35.5 | 1.0 MB |
  | O2 cc-pVDZ, ROHF-UCCSD | 51.1 | 33.7 | 29.2 | 2.4 MB |

  Water without symmetry: no difference beyond noise. More than the 16 % the profile of 2026-12-30 suggested. Afterwards `malloc`, `free` and `memset` are 3.7 % of a profile of N2 cc-pVDZ (with SCF), copying 25 %:
  reusing buffers is not worth it.
- **Open for the author:** (1) who holds the plans: an explicit object (recommended), a hidden cache per thread, or named plans in the equations; (2) lifetime: one calculation (recommended first) or all points of a scan.
- **Increments, if agreed:** 1. plan, execution and the object in `qc_tensor`; 2. `OrbitalSpaces`: closed-shell CCSD and RCCSD; 3. spin-orbital CCSD (`SpinSum`, ladder, integrals); 4. only if decided: kept between scan points.

### Later (not planned yet, see feature catalogue)
Open-shell CCSD(T), analytic gradients and geometry
optimisation, DFT, EOM-CCSD for excited states.
