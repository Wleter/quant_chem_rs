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
| D64–D67 | Blocks by `m`: convention, when used, open-shell Π, `±M` stored once | M15 | decided: no complex conjugation; always for linear molecules; option πx/πy or `m = ±1`; `±M` once for orbital tensors decided after M15.6 (2026-12-30) |
| D68 | Π states with `m = ±1` | M15.8, M15.10 | decided: different orbitals for `+m` and `−m`, open-shell MP2 and CCSD general, at no cost for equal ones (2026-12-30); input: D69–D71 |
| D69–D71 | Input for `m = ±1`, default, occupations | M15.10b | decided: `symmetry: "angular_momentum"`; `"detect"` stays an error for a half-filled pair and names both options; `"pi+"`, `"pi-"` in `scf.occupation` (2026-12-31) |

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
| M12 CCSD(T) | proposed |
| M13 Interaction energies (counterpoise, CBS) | proposed |
| M14 Symmetry for speed | agreed (2026-12-29), increments 1–10 done, all that were planned (done: d8f8267) |
| M15 Symmetry blocks by `m` for linear molecules | agreed (2026-12-30), increments 1–9 of 10 done; before M12 |

---

## Milestones

M0–M8, M10, M11 and M14 are in `roadmap_done.md`; M15 is next, the others are proposals, refined in each milestone's design step.
Increment size: about 400 changed lines of non-test code as a guide (see the skill).

### M9 Performance pass for HF
1. Profiling of the RHF/UHF pipeline, parallel Fock build, benchmarks vs. PySCF timings on a
   medium molecule (e.g. ~200 basis functions). Record numbers in the crate context.

### M12 CCSD(T)
1. Perturbative triples. Verification: H2O vs. PySCF/Crawford project 6.
2. Optimisation of the `N^7` triples loop (blocking, parallelism).

### M13 Interaction energies and basis-set limit
1. Counterpoise-corrected interaction energies from a dimer definition (ghost atoms).
2. Complete-basis-set extrapolation (two-point `X^-3` for correlation energy).
   Verification: He2 or Ar2 interaction energies vs. literature.

### M15 Symmetry blocks by `m` for linear molecules (F18) — agreed 2026-12-30; D57 B, D64–D68
Current milestone (author), before M12.
- **Goal:** the same energies for linear molecules with smaller blocks than the parities of M14, for exact integrals, vectors, MP2 and all CCSD codes; exact `Λ` in the amplitudes. Planar molecules and those
  without symmetry keep their blocks, by the same code with `m = 0`. New input only for D66. Left out: `Ω`, general groups, (T).
- **Idea (D64):** `χ_±m = (c_m ± i s_m)/√2` from the cosine and sine type functions, `χ_0` real, so `χ_m* = χ_−m`. All tensors are without conjugation, `[pq|rs] = ∫∫ p q r s / r₁₂`, amplitudes likewise. They are the present
  real tensors in other coordinates: real numbers, all swaps of indices kept, equations unchanged. The only new rule: in a sum over an orbital, `m` in one tensor meets `−m` in the other. Nonzero only if all `m` add up to 0
  (and g/u to g). Elements don't change under `m → −m` of all indices. This needs the same radial coefficients for `+m` and `−m`, i.e. densities with full axial symmetry.
- **Probe** 2026-12-30 (`quant_chem_rs_testing/m15/axial_probe.py`, PySCF integrals): N2 cc-pVDZ swaps `[pq|rs] = [qp|rs] = [rs|pq]` 2e-13, forbidden elements 5e-15, `m → −m` 6e-17; with conjugation the first swap fails by 0.1.
  Doubles equations with ladders and a part of the ring terms, same code for both orbitals: energies equal to 3e-16. Counts, parities against `m` (no times measured):

  | | irreps | ladder operations | same, `±M` once | `(vv\|vv)` | same, `±M` once | integrals over functions, `±M` once |
  |---|---|---|---|---|---|---|
  | N2 cc-pVDZ | 8 → 10 | 1.79 | 2.14 | 1.50 | 2.23 | 1.94 |
  | He2 aug-cc-pVTZ | 8 → 10 | 1.72 | 1.72 | 1.46 | 2.15 | 2.08 |
  | N2 aug-cc-pVTZ | 8 → 14 | 2.43 | 3.00 | 1.92 | 3.04 | 2.89 |
  | CO aug-cc-pVTZ | 4 → 7 | 2.43 | 2.99 | 1.92 | 3.04 | 2.89 |
- **Shared and changed:**
  - `Irrep`: `m` beside the signs (then only g/u); products add `m`, `inverse` negates it. Order by `|m|`, so that the identity stays first. `SymmetryLabel::irrep` of a real function stays; `πux` alone has no `m`.
  - `qc_tensor`: a summed block is matched with that of the inverse irrep, not with the one at the same position (done; for pairs the order within a matrix matters too, `qc_tensor.md`). Orbitals of `m` and `−m` have to be in the same order.
  - `EriBlocks`, `EriFactorBlocks`: same kernel and packing `p ≥ q`. A product `χ_p χ_q` with `M ≠ 0` has a real part `R` (from `cc` and `ss`) and an imaginary one `I` (`cs`, `sc`), and `(R|R') = (I|I')`, so
    `[pq|r̄s̄] = 2 (R|R')`: `PairMap` needs only `R`, with factors `√2` (`M = 0`: `R` is all, factor 1). Triangles for `M ≥ 0` between pairs `pq` and the conjugates of `rs`. The counts of M14.10 stay valid.
  - `BlockJk`, `FactorizedBlockJk`: SCF matrices stay real, the block of `±m` is that of the x functions. Densities without axial symmetry (stability analysis) are split into the parts even and odd under the reflection; each is
    real in the functions `χ`, up to a common `i`.
  - `OrbitalSet`, frozen core: a pair πx, πy becomes `±m`, both columns with the coefficients of the x function (signs of y are arbitrary). Rotations for `m ≥ 0`, copied to `−m`; σ and δ then don't mix.
  - Open shells: indices are orbitals or conjugates, so that 8 and 9 also hold for D68; consider it already for the interface of 1, 4 and 5.
  - MP2, CCSD: contractions stay as written. To adapt: traces (`subtract_trace`, `add_trace`), order of the pairs `cd` in `block_ladder` (the conjugate of a stored pair can be stored the other way round, a sign for antisymmetric pairs),
    sums over pairs of energies, `projection` of RCCSD (an open orbital as hole and particle). Plain scalar products of amplitudes stay right because of `m → −m`.
- **Risk:** small blocks. He2 has 46 functions in 10 irreps, overhead may cancel the gain; N2 and CO in large basis sets should gain most.
- **Verification:** against `EriTensor` transformed, plane and no symmetry (1e-10 Eₕ, Cholesky within its threshold, D62), PySCF (1e-9); tilted molecules, both kinds of functions, ³Σ⁻ states with a half-filled pair (O2).
  Benchmarks He2, N2, CO, in small and large basis sets; He–H2 and water must not get slower.
- **Increments** (calculations switch from parities to `m` for a method when it is finished, as in M14):
  1. [x] `Irrep` with `m`; conjugate blocks in the contractions of `qc_tensor`. Tensors over orbitals: columns with `IndexSpace::inverse`, else pairs don't fit without copies (`qc_tensor.md`). (done: feea22b)
  2. [x] `EriBlocks` over `χ_m`: `EriBlocks::compute_axial` beside `compute` until all methods use it, then it takes its place for linear molecules (D65). `BlockHalfTransformed` refuses such integrals
     (`has_real_functions`) until 4. (done: 89c6875)
  3. [x] J/K from them, any symmetric density. Used by Hartree–Fock without correlation: integrals half as large, J/K as fast as before. (done: 4b2cff5)
  4. [x] Orbitals with `m`, frozen core, transformation to orbitals. `OrbitalSet` keeps the irrep with `m` of every real orbital, `BlockSource::arranged` turns it into what the integrals need, so MP2 and CCSD
     get `m` by getting `EriBlocks::compute_axial`. The transformation is already general for D68 (tested). (done: debffd0)
  5. [x] MP2: first complete energies. Used by MP2 calculations of all references with exact integrals; `Correlation::needs_real_functions` decides per method. (done: 8836b44)
  6. [x] Closed-shell CCSD with its ladder, exact integrals; used by RHF-CCSD calculations. (done: c713095) Now the author decides whether to continue, and D67. Parities → `m` (`qc_coupled_cluster.md`):
     N2 aug-cc-pVTZ integrals 51.7 → 26.6 MB, setup 100 → 45 ms, iteration 16.8 → 12.0 ms; N2 cc-pVDZ and He2 less memory, but iterations 9 and 22 % slower: many small sub-blocks to copy, products are a small part.
     Then the two largest copies removed, also a gain for parities: iterations 6 % (N2 cc-pVDZ, He2) and 21 % (N2 aug-cc-pVTZ) faster (done: 076f586), then sub-blocks found faster in `qc_tensor`: another 9, 7 and 12 %, O2 with parities 21 %. (done: 316576d)
  7. [x] Cholesky and fitted vectors, their J/K and transformation, used by the same methods as exact integrals. Half the memory, energies with Cholesky within a few thresholds (`qc_integral.md`).
     N2 aug-cc-pVTZ, RHF-CCSD with vectors, 5 iterations 163 → 101 ms. (done: a5b409d)
  8. [x] UHF and ROHF-UCCSD, written for different orbitals of `+m` and `−m` (D68), which share all data if the radial parts are the same. Benchmark: not slower or larger than without this generality.
     Tested with different radial parts by arbitrary orbitals, against direct sums over spin orbitals. (done: b75496b) N2 aug-cc-pVTZ, UHF, 5 iterations 828 → 460 ms, 149 → 83 MB; cc-pVDZ as fast as parities.
  9. [x] RCCSD, likewise; all methods use `m`, so `needs_real_functions` is gone. N2 aug-cc-pVTZ, 5 iterations 348 → 245 ms, 44 → 25 MB; cc-pVDZ up to 11 % slower than parities, with less memory. (done: c1b2bd0)
  10. [ ] Option for open-shell Π states: πx/πy (plane) or `m = ±1` (D66, D68). Design agreed 2026-12-31 (author), D69–D71.
     - **Probe** (`quant_chem_rs_testing/m15_10/pi_probe.py`, own SCF and Stanton equations, cc-pVDZ; πx agrees with PySCF, HF to 1e-10, CCSD to 1e-9; CH 2.116, OH 1.832, NO 2.175 bohr). Energy with `m = 1` minus that with πx, mEₕ:

       | | UHF | ROHF | UHF-CCSD | ROHF-UCCSD |
       |---|---|---|---|---|
       | CH | 2.115 | 0.021 | 0.130 | 0.103 |
       | OH | 2.216 | 0.511 | 0.086 | 0.081 |
       | NO | 1.734 | 0.380 | 0.256 | 0.298 |

     - **Idea:** real matrices over the basis functions as now, with the block of `+m` in the place of the x functions and that of `−m` in that of the y functions (as `OrbitalSet` does for orbitals). S and h stay the same; Fock matrices, densities, DIIS, commutator,
       energy, `⟨S²⟩`, dipole along the axis, saved densities need no change. J is the usual one of the average of both blocks. Only K is another sum. Checked numerically (`identity.py`, 4e-15). Replaces the Hermitian matrices of D68.
     - **Increments:**
       a. [x] J/K for such densities, `BlockJk` and `FactorizedBlockJk` (`for_axial_densities`, `DensityForm::Axial`). (done: 5a41e70)
       b. [x] UHF and ROHF, labels `π+`, `π−`, input, output, scans. With `correlation` or a stability analysis still an input error. (done: 96009b7)
       c. [x] MP2 of all references, frozen core. No second class of exchange integrals needed (`qc_mp2.md`). (done: 074665e)
       d. CCSD, in parts:
          1. [x] Equal orbitals of `±m` share their integrals (needed by the closed-shell code), cheaper conversion of the orbitals. (done: 5b29eb9)
          Left: 2. the methods themselves (equations are general since 8 and 9), reference values.
     - **Left out at first:** stability analysis (an error with this option), RHF with an occupied `+m` without `−m` (¹Δ).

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
optimisation, DFT, EOM-CCSD for excited states, a faster Obara–Saika / Head-Gordon–Pople
integral engine (F30).
