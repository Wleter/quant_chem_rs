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
| M14 Symmetry for speed | agreed (2026-12-29), in progress, before M12 |

---

## Milestones

M0–M8, M10 and M11 are in `roadmap_done.md`; M14 is in progress, the others are proposals, refined in each milestone's design step.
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

### M14 Symmetry for speed (F18) — agreed 2026-12-29; D57–D63
Comes before M12.
- **Goal:** the same energies with less time and memory for linear and planar molecules, with the symmetry the SCF already uses. No new input entry (`symmetry: "none"` gives one block, by the
  same code). Left out: general groups (todo), (T). MP2 was added on 2026-12-29 (D60).
- **Idea:** every orbital has an irrep, a number of up to three bits; that of a product is the xor. `(pq|rs)` and `t_ij^ab` vanish unless the four numbers xor to 0. A tensor is stored
  as one matrix per irrep of the pair (row pair × column pair), so a contraction over a pair is one product per irrep; reordered copies run over the blocks of single indices.
- **Probe** (`quant_chem_rs_testing/m11_17/`, numpy, 1 thread, random numbers, load ~7, ms full → blocked; memory of the ladder integrals):

  | aug-cc-pVTZ | irreps | ladder | ring product | half transformation (1/8) | memory |
  |---|---|---|---|---|---|
  | He–H2 | 2 | 9.6 → 3.0 | 0.25 → 0.10 | 12.6 → 4.9 | 81 → 41 MB |
  | H2O | 2 | 55 → 27 | 4.5 → 1.8 | 89 → 34 | 229 → 120 MB |
  | heavy atom + He, C∞v | 4 | 12.1 → 0.9 | 0.39 → 0.06 | 12.3 → 2.4 | 76 → 19 MB |
  | He2 | 8 | 1.48 → 0.04 | 0.041 → 0.014 | 1.8 → 0.3 | 15 → 2 MB |
  | N2 | 8 | 57 → 3.8 | 11.5 → 0.34 | 53 → 3.5 | 209 → 26 MB |

  Products only, without reordered copies; the half transformation assumes integrals over adapted functions. Rule with xor irreps: N2 cc-pVTZ with PySCF integrals, largest element in a zero block 1.2e-12.
- **Whole point now**, CLI, He–H2 aug-cc-pVTZ, exact, load ~8: ERI 0.10, SCF 0.07, CCSD 0.76 s (11 iterations). By the M11.9 benchmark about 70 % of CCSD is setup, so the transformation matters most.
- **Verification:** detected symmetry = none (1e-10) and PySCF (1e-9) for RHF, UHF, ROHF, both variants, frozen core both ways; block tensors against `Tensor4` for irregular numbers, also empty
  irreps; tilted molecules. Benchmarks He–H2, H–H2 with a plane, N2; water without symmetry must not get slower.
- **Unique shell quartets:** every operation of a plane or an axis leaves all atoms in place, only inversion moves them. So quartets are saved only for molecules with g/u (at most half); for
  He–H2 the ERI time stays, and J/K in blocks is the gain in the SCF.
- **Increments** (400-line guide; the first gain for CCSD comes with 6):
  1. [x] Irrep type in `qc_symmetry`, irreps kept in the correlated orbitals, rotations per irrep. (done: 2361886)
     Coefficients, energies and irreps of a kind of orbitals are now one `OrbitalSet`.
  2. [x] Block tensor and its contractions in `qc_tensor`. (done: cf52852)
     The division into rows and columns is free, not only pair × pair, because a sum over one index of a tensor of pairs needs copies (slower than without symmetry for He–H2).
  3. [x] Exact integrals over symmetry-adapted functions, stored in blocks. (done: c370d4d)
     `EriBlocks` in `qc_integral`, computed directly, without a transformation; same time as `EriTensor`, memory 1/2 to 1/8.
  4. [x] J/K from these blocks, so that the SCF doesn't need the plain tensor. (done: 995e95a)
     `BlockJk`, for any symmetric density; calculations with correlation keep the plain tensor until 5b–9.
  5. [x] Transformation to orbitals in blocks. (done: dc3a310)
     `BlockHalfTransformed`, both halves 1.9 times (2 irreps) to 9 times (8 irreps) faster than plain; not used yet.
  5b. [x] MP2 from integrals in blocks (D60): RHF, UHF, ROHF. (done: 0f72195)
     Vectors go through the same energy code as one block until 7.
  6. [x] Closed-shell CCSD with its ladder. `vvov` in three orders (D63). (done: 846f1e6)
     CCSD step He–H2 495 → 250 ms, He2 90 → 16 ms, without symmetry 490 → 518 and 86 → 97 ms (slower); integrals 91 → 49 and 18 → 2.6 MB, of which the third `vvov` order is 2.5 MB for He–H2.
  7. [x] Cholesky (decomposed per irrep, D62) and fitted vectors in blocks. (done: 0d8f0e8)
     `EriFactorBlocks`; He–H2 Cholesky 99 → 60, fitting 40 → 29 ms, memory about 1/2 to 1/7; no independent review (it was interrupted), checked by the main session.
  7b. [x] J/K and transformation to orbitals from these vectors, used by Hartree–Fock, MP2 and RHF CCSD. (done: 125f794)
     Whole RHF CCSD of He–H2 with Cholesky vectors 690 → 273 ms. At 1e-6, Cholesky energies with and without symmetry differ by up to 2.6e-6 Eₕ (N2, on both sides of the exact one).
  8. [x] RCCSD. (done: cb5444c)
     `rohf_rccsd` takes any `BlockSource`; the dense `Ladder` and `spatial` are gone. With 5 iterations H–H2 623 → 270 ms, O2 123 → 86 ms; two waters without symmetry 0.92, one 1.06 of the time before (within the noise).
  9. [x] UHF and ROHF-UCCSD. (done: 1e012e8)
     `SpinTensor` has a `BlockTensor` per combination of spins; calculations never use the plain integrals any more. With 5 iterations H–H2 1142 → 465 ms, O2 150 → 55 ms; without symmetry 0.88–0.97 of the time before.
     `⟨ef‖mb⟩` in three orders as in D63, which halves an iteration of H–H2 (30 → 15 ms) for 146 → 166 MB of integrals (one block: 286 MB).
  10. [ ] Only symmetry-unique shell quartets for molecules with g/u.

### Later (not planned yet, see feature catalogue)
Open-shell CCSD(T), analytic gradients and geometry
optimisation, DFT, EOM-CCSD for excited states, a faster Obara–Saika / Head-Gordon–Pople
integral engine (F30).
