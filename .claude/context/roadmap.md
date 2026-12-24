# Roadmap

The plan from an empty workspace to Hartree–Fock, coupled-cluster (CCSD, CCSD(T)) energies and
potential energy curves/surfaces built from them.

**Every decision (`D…`) and every feature (`F…`) is the author's to make.** Claude explains the
options, pros and cons, and may give a recommendation. It never picks one itself, and never
implements a feature whose required decisions are still `open`. Record answers here
(`decided: <choice> (<date>)`) and, for conventions, also in `workspace.md`. When a decision is
made, shrink its detail section to the choice and its reasoning and move the option text to
`roadmap_archive.md`.

Reading order for Claude: "Principles", "Status summary" and the current milestone always;
detail sections only when relevant.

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
| D14 | Tensor storage for post-HF | M10 | open |
| D15 | Parallelism model | M0 | open; direction (2026-12-15): shared-memory and distributed CPU plus GPU acceleration wanted; faer is now behind `qc_matrix` (D26) |
| D16 | Coupled-cluster formulation | M11 | open |
| D17 | Frozen core | M10 | open |
| D18 | Input file format | M6 | decided: JSON5 (+ TOML, JSON, JSONC), generated JSON Schemas, as `coupled_chan_cli` (2026-12-14) |
| D19 | Output formats | M6 | decided for single points: JSON + schema, a.u. declared once, written on failure, selectable content, log on stderr (2026-12-21); scans with D24 |
| D20 | User interface (CLI, library, Python) | M6 | decided: CLI (`clap`) main for now, Python later; `qc_calculation` + `qc_cli` (2026-12-21) |
| D21 | Error-handling policy | M0 | decided: proposal confirmed, `thiserror` in libraries + `anyhow` in applications (2026-12-14) |
| D22 | Reuse from `coupled_chan_rs` | M0 | decided: `assert_approx_eq!` copied, `unit_systems` as pinned git dependency (2026-12-14); nothing further is taken from there (2026-12-23) |
| D23 | Crate layout | M0 | partly decided: prefix `qc_`; `qc_integral` (owns `Shell`, `PointCharge`), `qc_utils`, `qc_molecule`, `qc_basis`, `qc_matrix`; `qc_scf` agreed for J/K (2026-12-14/15) |
| D24 | PES scan specification and coordinates | M7 | decided: grid tree with quadrature; diatomic, Jacobi, formulas, geometry lists; shared input, index ranges `-i`; CSV via `collect` (2026-12-23) |
| D25 | Build profile and CPU targeting | M0 | decided: `target-cpu=native` in `.cargo/config.toml`; extra profile `release-lto` (fat LTO, 1 codegen unit), gain vs. `release` to be measured (2026-12-15); dev profile at `opt-level = 3` (2026-12-23) |
| D26 | Dense matrix type and backend | M3 | decided: own `qc_matrix` types (owned `Vec<f64>`, column-major, `f64`, owned + views), faer only inside (2026-12-15) |
| D27 | Relativistic Hamiltonian (scalar, spin-orbit) | later | open; raised by the author 2026-12-16 |

| Milestone | Status |
|-----------|--------|
| M0 Workspace infrastructure | done in substance (covered by M1, M2, 2c6308c); masses and D15 open |
| M1 Molecule and basis sets | done (1f8f9fd) |
| M2 One-electron integrals | done (98c1df3) |
| M3 Two-electron integrals | done (7102457); no further optimisation for now (author, 2026-12-16) |
| M4 Minimal RHF | done (agreed 2026-12-16) |
| M5 Robust SCF | done (closed by the author 2026-12-23) |
| M6 Input, output, CLI | done (closed by the author 2026-12-23) |
| M7 PES scans | done (closed by the author 2026-12-23) |
| Charges and dipole moment | done 45c5fc7 |
| M8 UHF / ROHF | UHF agreed (2026-12-23), done; stability analysis agreed (2026-12-23), done; ROHF agreed (2026-12-23), done with its stability analysis |
| M9 Performance pass for HF | proposed |
| M10 AO→MO transformation and MP2 | proposed |
| M11 CCSD | proposed |
| M12 CCSD(T) | proposed |
| M13 Interaction energies (counterpoise, CBS) | proposed |

---

## Milestones

M0–M3 are agreed or done; M4 onwards are proposals, refined in each milestone's design step.
Increment size: about 400 changed lines of non-test code as a guide (see the skill).

### M0 Workspace infrastructure — done in substance (2026-12-15)
Done inside M1/M2 when first needed: crate skeletons (D23), `.cargo/config.toml` and the
`release-lto` profile (D25, 2c6308c), `assert_approx_eq!` in `qc_utils` and the `criterion`
harness (D22, 7c45e56), constants via `unit_systems` and element data in `qc_molecule` (D6,
e05aebe), `thiserror` error enums per library crate (D21; `anyhow` arrives with M6). Deferred:
standard masses and isotopes (until properties or mass-weighted scans need them). Still open:
D15, the rest of D23.

### M1 Molecule and basis sets — done (agreed 2026-12-14, done 1f8f9fd)
Delivered: `qc_molecule` (elements, `Atom`, `Molecule` in bohr, charge/multiplicity
validation, nuclear repulsion, input types with explicit geometry unit or `.xyz` file) and
`qc_basis` (strict BSE JSON parser, inline shells in BSE or symbol/number style, shells for a
molecule in PySCF AO order, `function_type` override). Conventions are in `workspace.md` and the
crate files. Deviations worth remembering:
- Input validation via `jsonschema` (author's request) in `qc_utils::input`, with dotted error
  paths; geometry fields kept flat to avoid `anyOf` schemas that hide inner errors.
- `sto`/ECP data rejected per element, not per file (author, 2026-12-15).
- Inline shells replace an element's file shells entirely (author, 2026-12-15).
- PySCF uses CODATA 2010 `BOHR`, we use CODATA 2022, so PySCF reference geometries are in bohr.

### Design of `qc_integral` (agreed 2026-12-14, covers M2 and M3)
- Scope: S, T, V, ERIs over contracted Gaussian shells, arbitrary `l` (tested up to g). Not yet:
  derivatives, ECPs, 3-index DF integrals, multipoles (F5).
- Method: McMurchie–Davidson (doi 10.1016/0021-9991(78)90092-X; Helgaker–Jørgensen–Olsen
  ch. 9). Hermite coefficients `E_t^{ij}` → S, T; Hermite Coulomb integrals `R_{tuv}` from the
  Boys function → V and `(ab|cd) = Σ E^{ab}_{tuv} (−1)^{τ+ν+φ} R_{t+τ,u+ν,v+φ} E^{cd}_{τνφ}`.
- `qc_integral` depends on no molecule crate; pure atomic units at its interface.
- Performance plan for the fast ERI path (M3.3): per-geometry shell-pair data (p, P, K_ab, all E
  coefficients, SoA); per quartet Boys → `R_{tuv}` in preallocated scratch → ket contraction into
  a `[tuv] × (cd)` intermediate → bra contraction as a small matrix product; no allocation in
  kernels; `criterion` benchmarks. Threading per D15.

### M2 One-electron integrals — done (agreed 2026-12-14, done 98c1df3)
Delivered: Boys function (reference path and tabulated Taylor fast path), `Shell` with
`ShellKind` (required per shell, author 2026-12-15), S, T, V, Cartesian→spherical transform.
Deviations: PySCF's Cartesian normalisation differs from D4 for `l ≥ 2`, so references are
rescaled in the scripts; multipoles moved to F5; `qc_utils` created here instead of M0.

### M3 Two-electron integrals — done (agreed 2026-12-14/15, closed by the author 2026-12-16, 7102457)
Design of increment 2 (author, 2026-12-15):
- Storage: 8-fold packed (`ij = i(i+1)/2 + j`, `i ≥ j`, then the same over pair indices),
  memory `~N⁴/8` doubles, reserved from a `MemoryBudget`. Quartet kernel crate-private.
- Schwarz screening: `Q_ab = max √(ab|ab)` per shell pair, skip quartets with `Q_ab Q_cd < τ`,
  default `τ = 1e-12`, configurable; element-by-element tests with `τ = 0`.
- J/K: `J[D]_μν = Σ (μν|λσ) D_λσ`, `K[D]_μν = Σ (μλ|νσ) D_λσ`, linear in `D`, so independent
  of D8. Trait in a new crate `qc_scf` (part of D23), sketch
  `fn build(&mut self, densities: &[MatrixRef], request: JkRequest) -> Vec<Jk>` with `JkRequest
  { J, K, JK }`, J and K separate, used as `&mut dyn`; first implementation in-core over the
  packed tensor. Matrices at the interface are `qc_matrix` types (D26).
- Not in M3.2: direct SCF, density fitting, parallelism (D15), fast kernel (increment 3).

1. [x] ERI kernel for one shell quartet, reference path (crate-private
   `two_electron::electron_repulsion_quartet`). (done: 9917bee)

   Before 2a (author, 2026-12-15): [x] crate `qc_matrix` (D26), all crates migrated off faer
   types. (done: 400296b)
2a. [x] `qc_integral::EriTensor`: packed tensor, Schwarz screening, loop over unique quartets
   with the M3.1 kernel; storage reserved from `qc_utils::memory::MemoryBudget` before any
   integral is computed (author, 2026-12-15). Deviation: screening tested on a distant STO-3G
   water dimer, because H2O cc-pVDZ has no quartet below 1e-3. (done: dadb258, cac283c)
- [x] **Accuracy check** (agreed 2026-12-16; before 2b; done: ea645e5). Finding: the unexplained deviations (V
   on an f–f diagonal, 2.2e-13 of −16.9 Eₕ; worst ERI element of H2O STO-3G, 9.2e-15 of 0.53)
   are PySCF's error; ours are 2.7e-15 and 3.3e-16 (table in `qc_integral.md`). Deviation: the
   mpmath evaluator (`reference_scripts/exact_integrals.py`) uses Rys polynomials with Boys
   moments instead of McMurchie–Davidson, to be independent of our recurrences. Outcome (author,
   2026-12-16): V and single ERI tensor elements are tested against mpmath values (5e-14,
   5e-15), PySCF stays the reference elsewhere; `assert_approx_eq!` got an absolute form
   (`abs =>`), replacing the local comparison helpers.
2b. [x] Crate `qc_scf`: J/K trait `JkBuilder` and the in-core implementation `InCoreJk`, vs.
   PySCF `get_jk` within 7.7e-14 Eₕ; benchmark in `qc_scf.md`. (done: c180ce5)
3. [x] Shell-pair precomputation and optimised ERI path (`ShellPair`, `EriKernel`) tested against
   increment 1, which is now compiled for tests only; `criterion` baseline vs. PySCF in
   `qc_integral.md`. Finding: on par with PySCF per quartet class, 4–7 times slower for water in
   cc-pVDZ. (done: 67f3dde)
4. [x] General contractions (agreed 2026-12-16): shells with the same centre, `l` and kind that
   share primitives are computed together (`ShellGroup`). H2O cc-pVDZ 16.1 → 4.2 ms (PySCF 3.7),
   (H2O)3 917 → 250 ms (PySCF 126). (done: fdbf8c1)
5. [x] Skip negligible primitive pairs by their Schwarz bounds, with a threshold of `τ/100`
   (decided 2026-12-16, over a cutoff on the overlap exponent): (H2O)3 259 → 134 ms with default
   τ (PySCF 126). `cargo flamegraph` works, profiles in `qc_integral.md`. (done: 9f9cf3d)
6. [x] Evaluate 2, 4 or 8 ket primitives at once (`PrimitiveBatches`; agreed 2026-12-16): Boys,
   recurrence and ket contraction. (H2O)3 with default τ 136 → 76 ms (PySCF 126), H2O 4.4 → 2.4
   (PySCF 3.7). (done: 7102457)

### M4 Minimal RHF — done (agreed 2026-12-16, done a309e41)
`Orthogonalization` (D10), `Density`, `ScfSystem`, RHF iterations. `Convergence` has no `Default` in Rust (author).
Finding: the BSE file's STO-3G has more digits than the copy behind Crawford's published water energy, which
shifts it by 2.6e-8 Eₕ; PySCF on the same data agrees with us.

### M5 Robust SCF — done (agreed 2026-12-16, done 36f0f5d, closed by the author 2026-12-23)
DIIS, SAP guess, orbital symmetry (`qc_symmetry`, linear and planar), occupations per symmetry, damping and level
shift. Refactoring R1–R5 in between gave the crates `qc_shell`, `qc_operator`, `qc_jk`, `qc_iteration`,
`qc_hartree_fock`. Kept for later:
- The SCF loop moves from `qc_hartree_fock` into `qc_scf` when it becomes generic over spin (M8); `Diis` stays
  matrix-only until CCSD needs more. Two-electron integrals in the style of R2: F34, F35. MOM: F36.
- UHF: one table of occupations per spin; components of a `Λ > 0` pair separately only if M8 needs them.
- N2 at 4.0 bohr from the core guess ends in another state than from SAP; damping and level shift don't help there
  (todo: half-filled π pair).
- Moved out (author): stability analysis to M8, charges and dipole to after M7.

### M6 Input, output, CLI — done (agreed 2026-12-21, done afc5c44, closed by the author 2026-12-23)
`qc_calculation` and `qc_cli` with `run`, `check`, `schema`; decisions in D18–D20 and `workspace.md`, structure in the
crate files. Not included: coefficients/Molden (F25).

### M7 PES scans — done (agreed 2026-12-23, done ad0396c, closed by the author 2026-12-23), decisions in D24
`qc_scan` (grids, diatomic, Jacobi, formulas, geometry lists), density continuation, scan directories shared by
processes and restartable, `qc_cli collect`. On request also `symmetry: { plane: "xz" }`.
- Reason for a directory per scan: array jobs with one point per process.
- Total energies only; interaction energies are M13. Possible later: a smoothness check for points in another state,
  trying two starts and keeping the lower energy.

### Integration tests and examples — done 2b45082 (layout from the author, 2026-12-23)
- `basis_files/`: basis sets of the input files with the BSE licence, written by `bse_data.py`.
- `test_inputs/` with `reference_output/` (PySCF, `reference_scripts/test_inputs.py`): 3 points of Li2, 6 of He–H2, run and
  collected by `qc_cli/tests/input_files.rs`, which also runs `check` on every example input.
- `example_inputs/` (`li2`, `li2_scan`, `he_h2`), `example_analysis/` (`README.md`, `common.py`, `li2.py`, `he_h2.py`; data in
  the ignored `outputs/`). The plots don't show PySCF (author). Both scans take about 25 s in release.
- Results: Li2 minimum 5.2602 bohr, −14.87169690 Eₕ (spline); He–H2 lowest −0.333 cm⁻¹ at R = 9 bohr, θ = 14.9°.
- Open-shell inputs (author, 2026-12-24; without OH), two increments: 1. [x] tests (done: 267dbaa) `li2_uhf` (follows to the broken-symmetry
  solution), `li2_triplet_rohf`, `he2_cation_uhf` (charge localises), `h_h2_rohf`, with `⟨S²⟩`. 2. [x] examples (done: 9c3be1a) `li2_scan_uhf`,
  `li2_triplet_scan` (ROHF), `he2_cation_scan` (UHF), `h_h2` (ROHF), with plots and README.
  Pitfalls: triplet Li2 needs a fixed occupation (else a half-filled πu, or with a plane a jump between states); UHF Li2 followed
  from 3.5 bohr changes solution between 5.25 and 5.5 (a real crossing: the inner one also breaks the axial symmetry; outward scans end at the
  lower one, an inward scan stays on the upper one at 5.25); ROHF He2⁺ needed closed orbitals by overlap (see `qc_hartree_fock.md`).
  Results: UHF Li2 deepest point −0.203 eV against two atoms, RHF +1.95 eV at 15 bohr; He2⁺ minimum 2.0345 bohr, −4.93286805 Eₕ, 1.978 eV
  deep, charge localises from 3.3 bohr; H–H2 `V_2` has a bump at 2–2.5 bohr that is real (same stable solution from both directions).
- The author's local, ignored `inputs/` and `analysis/` are the originals of these files; left untouched.

### Charges and dipole moment (F5, F12) — agreed 2026-12-23 (moved from M5)
Mulliken `q_A = Z_A − Σ_{μ∈A} (PS)_μμ`, Löwdin `q_A = Z_A − Σ_{μ∈A} (S^½ P S^½)_μμ` (Cartesian shells in normalised
`r^{2k}Y` functions), dipole `Σ Z_A (R_A − O) − tr(P (r − O))`; Szabo–Ostlund 3.4.6–3.4.7. New crate `qc_properties`.
1. [x] `qc_operator::position` and `dipole_moment`. (done: 43079c3) Deviation: `origin` is an argument, for a later centre-of-mass frame.
2. [x] `mulliken_charges`, `lowdin_charges`. (done: 330898d) Checks: PySCF, sum = molecular charge, N2 zero, ghosts, Cartesian d,
   linearly dependent basis.
3. [x] Output switches `charges` and `dipole` (default on), schemas (done: 45c5fc7); `collect` adds the dipole components to the scan
   tables, charges stay in the files of the points. Dipole about the origin of the input coordinates.
   `surface.csv` keeps energies only; dipoles are in `surface.json` and `points.csv`.
- Possible later (author): dipole about the centre of mass; needs masses in `qc_molecule`.

### M8 UHF / ROHF — UHF agreed 2026-12-23
Pople–Nesbet equations (Szabo–Ostlund 3.8), `F^σ = h + J[P] − K[P^σ]` (D8), one J/K call for both densities. DIIS with
common coefficients for both spins, threshold on the larger commutator, damping and level shift per spin. `⟨S²⟩` and
`S(S+1)` in the output. Atomic spin populations left out. Decisions (author, 2026-12-23):
- **Π states of linear molecules:** the true UHF solution, with only a plane as symmetry (`symmetry: { plane: "xz" }`, labels
  `a′`/`a″`). A half-filled `Λ > 0` pair with full linear symmetry ends in an error that names this. Reason: its density
  couples σ and δ, which the blocks ignore. PySCF cc-pVDZ `Coov` vs. no symmetry: CH 2.1 mEₕ too high (R = 2.116), OH and NO
  (2.175) not converged; O2 triplet unaffected. Counts per species then suffice, components aren't needed. Rejected:
  convergence only within blocks, averaging over the pair.
- **Input:** `scf.occupation: { alpha: {…}, beta: {…} }` for UHF, RHF keeps the flat map; schema chosen by `method`.
- **Broken-symmetry singlets:** with stability analysis (increment later), not by a mixing option. Until then a singlet
  gives the RHF solution. H2 cc-pVDZ at 5 bohr: −0.8524 (RHF) vs. −0.9991 Eₕ; needs no g/u symmetry.
- **Structure:** one loop in `qc_scf` behind the trait `ScfMethod`; RHF, UHF, ROHF supply what differs.
- **Output:** one list of orbitals with a `spin` field; `occupation_per_symmetry` has the form of the input.

References, PySCF cc-pVDZ (own basis copy, to be regenerated from our files), Eₕ and `⟨S²⟩`: H −0.4992784034, 0.75; Li
−7.4324205276, 0.750001; O2 triplet R = 2.282 −149.6277429699, 2.033056; CH2 triplet (C 0; H 0, ±1.8693, 0.8154)
−38.9268076154, 2.015564; OH R = 1.8324 without symmetry −75.3938468673, 0.754599.
1. [x] Shared loop `qc_scf::iterate`, `Density` with β. (done: 3ece3e1) RHF bit-identical to 45c5fc7.
2. [x] `uhf` in the library, `⟨S²⟩`, occupations per spin (`ScfSettings<SpinOccupation>`), the error for half-filled pairs, also
   for RHF and for converged iterations. (done: 0ef4fc7)
3. [x] Input and output: `method: "uhf"`, schemas, energy components, `spin_squared { expectation, exact }`, multiplicity
   check in `resolve`. (done: a9d679c)
4. [x] Scans: β density in the saved points; the files of RHF scans are unchanged. (done: 0dd3834) `⟨S²⟩` in the tables of
   `collect`: todo, possible.

#### Stability analysis (F11) — agreed 2026-12-23
Lowest eigenvalue of the real orbital Hessian: RHF against RHF and UHF (singlet and triplet rotations), UHF against UHF.
Complex and GHF solutions left out. Module `stability` in `qc_hartree_fock`. Decisions (author, 2026-12-23):
- **Algorithm:** Davidson with one J/K build per step, so that it works with direct SCF and density fitting. The full Hessian only
  in tests (one build per occupied–empty pair).
- **Following only within the given symmetry:** otherwise a warning that names the fix, e.g. `symmetry: { plane: "xz" }`.
  Rejected: lowering the symmetry automatically (labels would change within a scan).
- **Input:** `scf.stability: "none" | "check" | "follow"`, default `"none"` (the check may cost as much as the SCF); `follow`
  only for UHF at first.
- **Fixed `occupation`:** only rotations that keep the counts are followed, a warning for the others.
- **Output:** lowest eigenvalue, symmetry of its rotation, stable or not, steps followed. Eigenvalues that are zero count as
  stable (singlet O2, −3e-12). Still unstable at the end: `converged` with a warning.
- **Failed SCF after a rotation:** the unstable solution is kept, `converged` with a warning, so that a scan has no gap (author,
  2026-12-23). Rejected: the run counts as `failed`.

The search must cover every symmetry class: PySCF 2.15.1 `stability()` calls stretched H2 stable, although its full Hessian has a
negative eigenvalue. References from that Hessian (`newton_ah.gen_g_hop_uhf`, its normalisation), cc-pVDZ, R in bohr:
RHF energy, lowest eigenvalue → energy after following, `⟨S²⟩`:
H2 2.2: −1.0683470724, 0.020763 (stable); 2.4: −1.0469593185, −0.025180 → −1.0480542269, 0.166075; 3.0: −0.9862998432, −0.133599
→ −1.0155429723, 0.678226; 5.0: −0.8524243656, −0.323480 → −0.9990589141, 0.985445. N2 3.0: −108.6062258065, −0.273183 →
−108.7902722684, 1.899309. O2 singlet 2.282: −149.5429153701, −0.128723 → (2 steps) −149.6013419966, 1.015441. O2 triplet
2.282: 0.022787 (stable). Li2 cc-pVTZ RHF is unstable also near its minimum (5.05): 4.0 −0.030914, 5.05 −0.014869, 5.2 −0.013256
(each twice), 8.0 −0.062856.
1. [x] Davidson solver `qc_iteration::lowest_eigenpairs`. (done: 31632fe)
2. [x] Hessian and stability check for RHF and UHF in the library: `rhf_stability`, `uhf_stability`, one Davidson run per symmetry
   of the rotation (`Σg⁺`, `Σu⁻`, `Πu`, …). The cost is above the estimate of the design: 40–83 J/K calls, about 2–7 times the SCF
   time (see `qc_hartree_fock.md`). (done: c4a2ea8)
3. [x] Following in the library: `uhf_follow`, from a UHF solution (a singlet starts from the RHF one). Fixed occupations need no
   separate rule: totally symmetric rotations, the only ones followed, keep the counts. Singlet O2 with a plane stops after the
   first of its two steps (−149.5633, `A″` still unstable), the lower solution needs no symmetry. (done: f09f3e4)
4. [x] Input, output, scans and schemas: `scf.stability`, `stability { stable, lowest, followed }`, `timings.stability`. `uhf_follow`
   always returns its last solution, with the failure beside it. An analysis that doesn't converge is a warning too, no error.
   `follow` with RHF is an error of `resolve`. (done: 86e36bd) Stability in the tables of `collect`: todo, with `⟨S²⟩`.

#### ROHF (F8) — agreed 2026-12-23
High spin only: closed orbitals with two electrons, open ones with one, all spin up. Open-shell singlets left out. One set of
orbitals of Roothaan's effective Fock matrix (Rev. Mod. Phys. 32, 179 (1960), citation verified): blocks closed–open
`F^β`, open–virtual `F^α`, closed–virtual `F^c = (F^α + F^β)/2`. Energy and J/K call as UHF. DIIS and the threshold use the
commutator with `P/2`, which for a closed shell is that of RHF. On the orthonormal functions the virtual projector is
`1 − P^α S`, so no `S⁻¹`. Π states of linear molecules need a plane, as in UHF. Decisions (author, 2026-12-23):
- **Diagonal blocks:** `F^c` for all three (Guest–Saunders, as PySCF). Drawback: energies of the open orbitals are no
  ionisation energies (OH −0.229, with `F^α` −0.630 Eₕ), a possible todo. Rejected: `F^α` for open and virtual (Davidson;
  OH and CN didn't converge in a prototype), Roothaan's original coefficients.
- **Input:** `scf.occupation: { alpha, beta }` as UHF; a count of β above that of α is an error.
- **Stability analysis:** increment 4, against ROHF determinants only.

References, PySCF cc-pVDZ (Li cc-pVTZ), geometries of `reference_scripts/uhf.py`, Eₕ (reproduced by `rohf.py`): H −0.4992784034;
Li −7.4326788559; N −54.3884142370; O2 triplet −149.6080683893; CH2 −38.9215740575; OH −75.3900112755; CH −38.2687804545.
O2 at 2.282 is stable with D∞h, without symmetry a solution about 0.19 mEₕ lower exists. O2 at R = 4: PySCF's default start gives
−149.2150, following its instability about −149.4639; scanning outwards from the minimum doesn't avoid it (see 4).
1. [x] Orbitals with one electron of two in `qc_scf::iterate` (`FilledOrbitals`) and the level shift; RHF and UHF bit-identical. (done: 9746cbe)
2. [x] `rohf` in the library vs. PySCF. Mixed occupations: aufbau for one spin follows the fixed counts of the other. (done: 63a3714)
3. [x] Input, output, schemas, scans. No `spin_squared` in the output (definite spin). (done: ecc1052)
4. [x] Stability analysis of ROHF, agreed 2026-12-24. Decisions (author):
   - Only against other ROHF determinants, for singlets too (so H2 at 5.0 is stable with `rohf`, unstable with `rhf`).
   - `check` and `follow`; following keeps the given symmetry and ends in a minimum, not necessarily the lowest.
   - Normalisation: closed→empty rotations count for both spins, so singlets have the singlet eigenvalues of `rhf_stability`.
     Rejected: every rotation once (PySCF).
   - New `RotationSpin::Restricted` (`restricted` in the output).
   - One generic `Followed<S>` replaces `FollowedUhf`.

   Increments: 4a. [x] `rohf_stability` vs. PySCF, 2–5 times the SCF time. (done: c0d5f51) 4b. [x] `Followed<S>`, the rotation `exp(θκ)` of three groups (also for UHF),
   `rohf_follow`. (done: c0ad9b8) 4c. [x] Input, output, warnings, schemas, scans
   instead of the error `NoRohfStability`. (done: f7cbe45)
   Prototype (Python, no symmetry, cc-pVDZ, geometries of `uhf.py`): Hessian `½ Σ_σ (tr δP^σ δF^σ + tr F^σ [κ,[κ,P^σ]])` over
   closed→open, closed→empty, open→empty; equal to PySCF's `newton_ah.gen_g_hop_rohf` and to finite differences of the energy.
   Lowest eigenvalues, closed→empty counted for both spins as in `rhf_stability`: CH2 0.266955; OH, CH 0; O2 2.282 −0.011086
   (twice, πu→πg) → −149.6082569125; N2 3.0 singlet −0.057824 (twice) → −108.6213069145; O2 4.0 −0.405669 (twice) →
   −149.3996613288 (a minimum), but its third, −0.321988, → −149.4638587: following the lowest doesn't always reach the lowest solution.
   Scanning O2 outwards from 2.282 with the previous density stays on the unstable solution (−149.2149966 at 4.0).
   `F^α` between closed and empty orbitals isn't zero (0.03–0.07 Eₕ), so open-shell ROHF is no stationary point of UHF.

### M9 Performance pass for HF
1. Profiling of the RHF/UHF pipeline, parallel Fock build, benchmarks vs. PySCF timings on a
   medium molecule (e.g. ~200 basis functions). Record numbers in the crate context.

### M10 AO→MO transformation and MP2 — needs D14, D17
1. Four-index transformation as successive quarter transformations (`N^5`, matrix products).
   Verification: MO integrals vs. PySCF `ao2mo` (invariants only, because orbital phases are
   arbitrary).
2. RHF-MP2 (and UHF-MP2). Verification: H2O cc-pVDZ vs. PySCF, Crawford project 4.

### M11 CCSD — needs D16
1. Amplitude equations and intermediates per D16, iterative solver with DIIS.
   Verification: H2O STO-3G (Crawford project 5), cc-pVDZ vs. PySCF, H2 CCSD = full CI.
2. Performance of contractions as matrix products (GEMM), memory layout.

### M12 CCSD(T)
1. Perturbative triples. Verification: H2O vs. PySCF/Crawford project 6.
2. Optimisation of the `N^7` triples loop (blocking, parallelism).

### M13 Interaction energies and basis-set limit
1. Counterpoise-corrected interaction energies from a dimer definition (ghost atoms).
2. Complete-basis-set extrapolation (two-point `X^-3` for correlation energy).
   Verification: He2 or Ar2 interaction energies vs. literature.

### Later (not planned yet, see feature catalogue)
Density fitting, effective core potentials, open-shell CCSD(T), analytic gradients and geometry
optimisation, DFT, EOM-CCSD for excited states, a faster Obara–Saika / Head-Gordon–Pople
integral engine (F30).

---

## Decisions in detail

Decided items: the choice and why. Their original option texts are in `roadmap_archive.md`.

### D1 Integral engine — decided (2026-12-14)
Own McMurchie–Davidson engine in `qc_integral`: simplest to write and verify, and it stays the
reference path. A faster Obara–Saika / Head-Gordon–Pople engine may follow later (F30). The
pure-Rust crates `integral` and `rustint-qc` were found but not evaluated.

### D2 Boys function — decided (2026-12-14)
Simple reference path (series for small `T`, asymptotic for large `T`, downward recursion) plus
a pretabulated-grid Taylor fast path tested against it. Target ~1e-14 relative. The `boys`
crate binds GSL (conflicts with Principle 1).

### D3 Cartesian vs. spherical — decided (2026-12-14)
Support both; compute in Cartesian and transform to spherical, as libcint/PySCF. Needed to
match both Dunning (spherical) and Pople (Cartesian d) references.

### D4 Component ordering and normalisation — decided (2026-12-14, normalisation 2026-12-15)
PySCF/libcint ordering (Cartesian lexicographic; spherical `m = −l..l`, p as `x, y, z`). Cartesian
components use the axial convention `⟨x^l|x^l⟩ = 1` for every `l` (so dxy has norm 1/3).
libcint differs for `l ≥ 2` (radial part normalised only, `⟨x^l|x^l⟩ = 4π/(2l+1)`), so
Cartesian PySCF references are scaled by `√((2l+1)/(4π))` per `l ≥ 2` index. Energies are
unaffected. Other formats (Molden) are converted on writing.

### D5 Basis-set source and format — decided (2026-12-14)
The user supplies Basis Set Exchange "complete" JSON files (schema in MolSSI-BSE/basis_set_exchange);
the repo ships only small test fixtures. Other formats are converted with a Python tool using
the `basis_set_exchange` library (not written yet; whether `json` is accepted as conversion
output is unverified). Format facts the parser relies on (string numbers, fused `[0, 1]`
shells, general contractions as coefficient rows) are in `qc_basis.md`.

### D6 Units, constants, geometry input — decided (2026-12-14)
Hartree atomic units internally. Units and constants from `unit_systems` (`coupled_chan_rs`,
git dependency pinned to `448834e` of its `experimental` branch, feature `au`, CODATA 2022).
Geometry input has one explicit, required `unit` for all atoms; `.xyz` files are in Å.

### D7 ERI notation and storage — decided (2026-12-15)
Chemists' notation `(ij|kl) = ∫∫ φ_i(1) φ_j(1) r₁₂⁻¹ φ_k(2) φ_l(2)`. In-core 8-fold packed
first (`~N⁴/8` doubles: 1.6 GB at N = 200, 62 GB at N = 500), but SCF goes through a J/K
abstraction so direct SCF and density fitting (F19) can be added without touching SCF code.
Whether CC uses physicists' `⟨ij|kl⟩` internally is left to D16.

### D8 Density-matrix convention — decided (2026-12-16)
A density counts electrons: `P^σ = C^σ_occ C^σ_occᵀ` with `tr(P^σ S) = N_σ`, and
`P = P^α + P^β` (`2 C_occ C_occᵀ` for a closed shell). `F^σ = h + J[P] − K[P^σ]` and
`E_el = ½ Σ_σ tr(P^σ (h + F^σ))` hold for RHF and UHF alike. Struct `Density` (author's idea) with
private storage and named accessors `alpha()`, `beta()`, `total()`, `spin() = P^α − P^β`, so the
factor 2 can't be mixed up; a closed shell stores one matrix, and β storage, `beta()` and
`spin()` come with UHF (M8). Rejected: a runtime flag for the form held, plain matrices.

### D9 HF variants — decided (2026-12-16)
All three, in the order RHF (M4) → UHF → ROHF (M8). ROHF gives the spin-pure reference that
RCCSD(T) for open shells needs.

### D10 Orthogonalisation — decided (2026-12-16)
`X` with `XᵀSX = 1`: canonical, dropping eigenvectors of `S` with eigenvalues below a threshold
(~1e-8), and symmetric (`S^{-1/2}`) when none is dropped. Robust for diffuse basis sets.
Consequence: if the number of dropped functions changes along a PES, the energy makes a small
jump, so results report that number.
Added 2026-12-18 (author, with D13): Cartesian shells are orthogonalised in their normalised
`r^{2k} Y_{l−2k,m}` functions (orthonormal within a shell, like spherical ones), with or without
symmetry. Then symmetry adaptation is an orthogonal change of basis for every shell kind, so the
same functions are dropped with and without symmetry and independent of the orientation.
Rejected: accepting a possibly different drop near the threshold; no symmetry for Cartesian bases.

### D11 Initial guess — decided (2026-12-16)
Superposition of atomic potentials (SAP) by default, in PES scans the previous point's density.

How it works: the core guess lets every electron see the bare charge `Z`, so the orbitals of heavy
atoms come out too low and too tight and electrons pile up there. SAP replaces `−Z/r` by
`−Z_eff(r)/r` of the free atom: `Z_eff = Z` at the nucleus and 0 far away, where the atom's own
electrons screen it (O: 8, 4.6 at 0.3 bohr, 1.8 at 1, 0.3 at 4). The first orbitals are those of
`T + Σ_atoms −Z_eff(r)/r`, one diagonalisation without two-electron integrals. The potential only
starts the iterations and doesn't change the converged energy of a given state, but it can decide
which state is found.

Data: `Z_eff(r) = Z + Σ_k c_k erf(√α_k r)`, i.e. Gaussian-smeared charges `c_k` with `Σ c_k = −Z`,
a few pairs `(α_k, c_k)` per element (O: 11 in the large fits). They come from fully numerical
atomic calculations (Lehtola, Visscher, Engel, <https://doi.org/10.1063/5.0004046>) and don't
depend on the orbital basis set or the molecule. The Basis Set Exchange has four fits for
Z = 1–118: `sap_helfem_small/large` (non-relativistic) and `sap_grasp_small/large` (four-component
relativistic, finite nuclei; for D27), 200–300 kB of JSON each. In the M5 prototype the fits
differ by at most 5 plain and one DIIS iteration.

Data source (author, 2026-12-16/17): `sap_helfem_large` and `sap_grasp_large` are bundled in
`crates/qc_scf/data/sap/`, an exception to D5. The default guess then works without a file, and
the data is a fixed table, not a choice that affects results like a basis set. The default is
HelFEM; GRASP is for relativistic calculations (D27). The BSE library is BSD-3-Clause (the data
has no separate statement), so its licence text lies next to the files and must accompany
distributed binaries.

### D12 SCF convergence acceleration — decided (2026-12-16)
DIIS first, then damping and level shifting. EDIIS/ADIIS and second-order SCF only if needed.

### D13 Point-group symmetry — decided (2026-12-16)
Needed because the author wants to follow specific electronic states along a PEC.
- **Extent:** orbitals only for now: symmetry-adapted functions, Fock matrix per block, labels,
  chosen occupations. Integrals and J/K stay as they are. Using symmetry for speed (integrals,
  transformation, CC amplitudes) is a high-priority todo entry.
- **Groups:** diatomics first: along z, spherical functions have a definite `m`, so blocks by
  `|Λ|` are exact, plus g/u for equal nuclei. Then atom + diatom: every such geometry is planar
  (C_s), so functions are even (`A′`) or odd (`A″`) under reflection in the plane. General groups
  (D2h subgroups) are a todo entry; alone they don't suffice for diatomics, because σ_g and one
  δ_g component are both A_g in D2h.
- **For the design:** one abstraction, labelled blocks of symmetry-adapted functions, for all
  groups. Labels are an own type, because spin-orbit coupling (D27) replaces `Λ`, `S` by `Ω`.
  Labels along an atom + diatom scan stay `A′`/`A″`, also at collinear points (σ → `A′`, each π
  and δ pair → `A′` + `A″`) and T-shaped ones with equal nuclei (C2v), so that they are
  comparable between points. Cartesian d and higher functions have no definite `m` and need
  combining.
- **Design (author, 2026-12-18):**
  - The user's frame is kept: symmetry is found in any orientation, orbitals stay in the input
    frame (rejected: reorienting as PySCF, frame differs from the input).
  - All linear molecules (D∞h, C∞v; an atom counts as linear about z) and all planar ones (Cs),
    not only diatomics and atom + diatom.
  - Explicit: `Symmetry::detect(&molecule, &basis)` passed to `ScfSystem`, `Symmetry::None` to
    switch off, a lower symmetry may be passed on purpose. Default in the input file: detect.
  - Method: per shell, rotate into a frame with z′ along the axis (or plane normal) with real
    rotation matrices of the harmonics, Cartesian shells first split into `r^{2k}Y` (D10); labels
    from `m` (`Λ = |m|`, cos/sin components as separate blocks), g/u pairs
    `(φ_A ± (−1)^l φ_B)/√2`, Cs parity `(−1)^{l′+m}`. No projection operators (infinite groups).

### D27 Relativistic Hamiltonian
*What it is:* for heavy atoms the Schrödinger equation misses important effects: scalar ones
(mass–velocity, Darwin: contracted s and p shells) and spin-orbit coupling.
- **Effective core potentials (F20).** Pro: scalar effects and few electrons at once, standard
  for Rb, Cs, Sr. Con: new integral type, depends on fitted potentials.
- **Scalar X2C (F31).** All-electron, spin-free. Pro: changes only the one-electron Hamiltonian,
  so SCF, CC and point groups stay as they are. Con: needs `⟨∇μ|V|∇ν⟩` integrals and special
  basis sets.
- **Spin-orbit coupling as a perturbation (F32).** Couples the scalar `Λ`, `S` states afterwards
  and gives curves labelled by `Ω`. Con: needs several states, i.e. a multi-state method.
- **Two-/four-component (F33).** Spin-orbit coupling from the SCF on. Con: complex matrices,
  spinors instead of spin orbitals, everything after SCF changes.

Symmetry with spin-orbit coupling: spin and space no longer rotate separately. Double groups
replace point groups, for a diatomic `Ω = Λ + Σ` (plus g/u) replaces `Λ` and `S`, and time
reversal pairs the spinors (Kramers pairs) when the electron number is odd.

### D14 Tensor storage for post-HF
MP2/CC work with 4-index tensors (`t_ij^ab`, `(ia|jb)`, …). Options: own small dense tensor
type over `Vec<f64>` with explicit index layouts and contractions mapped to matrix multiplies
through `qc_matrix` (full control, the usual approach in hand-written CC codes); `ndarray`
(general n-dimensional arrays, contractions still have to be mapped to GEMM by hand, and it
adds a second array library); a tensor-contraction crate (convenient, but performance and
maintenance unknown). Recommendation: own thin tensor type + `qc_matrix` GEMM.

### D15 Parallelism
Shared-memory threading with `rayon` (standard in Rust). Coarse-grained parallelism (over
shell quartets with thread-local Fock accumulators, over PES points) vs. relying on faer's
internal parallel GEMM. Question: should PES scans parallelise over points (simplest, nearly
perfect scaling) or within a point, or both with a configurable split?

Author direction (2026-12-15): parallel shared-memory and distributed CPU calculations as well
as GPU acceleration are wanted eventually, so distributed memory is in scope. Dense linear
algebra already goes through `qc_matrix` (D26); how distributed/GPU matrices fit in is in the
todo list. The concrete model (rayon split, MPI library, GPU API) is still open.

### D16 Coupled-cluster formulation
- **Spin-orbital CCSD** (Stanton–Gauss–Watts–Bartlett, <https://doi.org/10.1063/1.460620>; the
  Crawford projects follow it). Pro: simplest equations, works for any reference (RHF, UHF), easy
  to verify. Con: much more memory and time (spin orbitals double every index, `16×` memory
  for 4-index tensors). Fine up to ~100 basis functions.
- **Closed-shell spin-adapted CCSD** (RHF reference). Pro: fastest, production standard.
  Con: more complex equations, closed shell only.
- **Open-shell: UHF-CCSD(T) or RHF-based RCCSD(T)** (Knowles–Hampel–Werner,
  <https://doi.org/10.1063/1.465990>, the Molpro method widely used for atom–molecule PES).
  Pro: needed for radicals and open-shell PES. Con: largest implementation effort.
- Possible route: spin-orbital first as a correctness reference, then closed-shell
  spin-adapted as the fast path, open-shell later.

### D17 Frozen core
Excluding core orbitals from correlation (standard for valence basis sets like cc-pVXZ; core
correlation needs cc-pCVXZ). Decide default (frozen core by element row, as most codes do,
or all-electron) and how it's specified.

### D18 Input file format — decided (2026-12-14)
As `coupled_chan_cli`: JSON5 main format, TOML, JSON and JSONC also accepted (by file
extension). JSON Schemas generated with `schemars`, referenced by `$schema` for editor
validation and completion. Physical values with explicit `unit_systems` units (`[value,
"unit"]`, one `unit` field for a geometry). Examples in `coupled_chan_rs/inputs/`, parsing in
`coupled_chan_rs/crates/coupled_chan_cli/src/problem.rs`.

### D19 Output formats — decided for single points (2026-12-21)
Single points: one JSON file at a path given on the command line (default next to the input),
with a generated JSON Schema. Values in atomic units, declared once in a top-level `units` entry.
Written also when the run fails (`status`, diagnostics), as PES scans need it. Content selected
by flags with defaults, overridable in the input. Large arrays (coefficients, densities) and
Molden export (F25) later. Human-readable log on stderr only, `-v`/`-q` levels.

Still open, for scans (M7, with D24):
- **JSON Lines**: one line per point, appended as computed. Robust to crashes,
  allows restart, same as `coupled_chan_rs`'s `DataSaver` (easy to feed PES into it).
- **Arrow/Parquet** (pure-Rust crates). Pro: efficient for large grids, read directly by
  pandas/polars. Con: binary, extra dependency.
- **HDF5.** Common in science, but the Rust crate binds the C library (conflicts with
  Principle 1 in spirit).

### D20 User interface — decided (2026-12-21)
Library-first; the CLI is the main interface for now, Python bindings (PyO3, F29) at some point.
`clap` agreed. Subcommands `run`, `check` (validate, print the resolved input), `schema` (write
input and output schemas). Crates `qc_calculation` (validated input → calculation → structured
result, usable from Rust) and `qc_cli` (the binary `qc_cli`).

### D21 Error-handling policy — decided (2026-12-14)
The policy in `workspace.md`: panic on broken invariants, `Result` for external input and
recoverable numerical failures (e.g. SCF non-convergence at one scan point); `thiserror` in
library crates, `anyhow` in application crates.

### D22 Reuse from `coupled_chan_rs` — decided (2026-12-14, closed 2026-12-23)
`assert_approx_eq!` copied into `qc_utils`; `unit_systems` as a pinned git dependency (D6). Nothing further is
taken from there and it is no longer consulted: this project is mature enough (author, 2026-12-23).

### D23 Crate layout — partly decided (2026-12-14/15)
Decided: prefix `qc_`; `qc_integral` (owns `PointCharge`, no molecule dependency), `qc_utils`,
`qc_molecule`, `qc_basis`, `qc_matrix` (D26), `qc_scf`. Agreed 2026-12-17: `qc_shell` (basis
functions, below `qc_integral` and `qc_basis`), `qc_jk` (J/K, moved out of `qc_scf`) and
`qc_operator` (one-electron operators, R2); all three exist. Agreed 2026-12-18 (R5): every crate
has one precise intent; `qc_iteration` (DIIS), `qc_hartree_fock` (HF methods), `qc_scf` narrowed
to the Hamiltonian-independent SCF procedure. Agreed 2026-12-18 (D13): `qc_symmetry`.
Open: the other crates from M4 on. First proposal (to be discussed): `qc_post_hf` (transformation, MP2, CC), `qc_pes`
(scans, interaction energies), `qc_cli`. Alternative: fewer, larger crates (simpler at the
start, longer compile times later).

### D24 PES scan specification — decided (2026-12-23)
- **Grid:** a tree of combinations as in the author's `coupled_chan_rs` (`cartesian`, `line` = advance
  together, `sum` = one after the other; `linear`, `log`, `points`), extended by quadrature with the
  crate `gauss-quad` (agreed). Each variable keeps its own weight.
- **Coordinates:** `diatomic` (`R`); `jacobi`: `r` between the atoms of the diatom (first → second),
  `R` from its centre of mass to the atom, `θ = 0` with the atom on the second one's side, masses of
  the most abundant isotopes unless given; the convention must be written in the schema. General
  systems: positions as formulas of named variables, and lists of geometries. No Z-matrix.
- **Several processes:** they share one input; also array jobs with one point per process, so points
  are selected by 1-based index: `-i 1-5`, `-i 1`.
- **Start:** `start: "previous_point"` (default, D11) or `"independent"` (SAP at every point). The last
  density is saved, so that a restart continues from it.
- **Occupation:** the lowest orbitals at every point by default, keeping the previous point's
  occupation per symmetry as an option.
- **Failed points** are recorded and the scan goes on.
- **Output:** JSON per point, `qc_cli collect` writes one CSV table.
- `coupled_chan_rs` is not consulted for M7 (author).
- **What a point starts from (author, 2026-12-23: this or the closest of all computed points, both fine):** the
  previous converged point, or the first point of the current line if the atoms moved less from there. Two
  densities are kept (a restart must save both). Reason, measured at 7434864: O + H2 singlet cc-pVDZ, `r` = 2, `θ` = 90°, `R` = 4 bohr:
  SAP, previous `R` or same `R` at the previous `θ` give −75.7608 Eₕ, the density from `R` = 10 gives −75.7340 (a
  higher solution). No start always finds the lowest (`r` = 1.4, `θ` = 0, `R` = 6: SAP −75.7946, previous `R` −75.7935);
  trying both and keeping the lower one is a possible later option. N2 (1.6–8 bohr) doesn't depend on the start.
- **Input (author, 2026-12-23):** `scan: { coordinates, …, start: "previous_point" | "independent", occupation: "lowest" |
  "previous_point" }`; `molecule` then has only `charge` and `multiplicity`.

### D25 Build profile and CPU targeting — decided (2026-12-15)
`-C target-cpu=native` for all builds (`.cargo/config.toml`), so binaries may not run on other
CPUs (relevant for cluster nodes; a fixed baseline like `x86-64-v3` is the alternative). Plain
`release` kept plus `release-lto` (`lto = "fat"`, `codegen-units = 1`); its gain is to be
measured (todo list).

### D26 Dense matrix type and backend — decided (2026-12-15)
Own types in `qc_matrix`, so only this crate knows the backend (faer today; later possibly
distributed or GPU backends, D15). `Matrix` owns a plain column-major `Vec<f64>` (faer `Mat`
columns may be padded); faer does heavy operations through zero-copy views. `f64` only for now
(generic element type in the todo list). Owned `Matrix` plus borrowed `MatrixRef`/`MatrixMut`.
Rejected: faer types in the public API of numerical crates.

---

## Feature catalogue

What each feature is for, so it can be chosen in or out. `core` = needed for the goal of HF +
CC + PES. `recommended` = strongly useful. `later`/`optional` = depends on research needs.

| ID | Feature | What it is for | Class | Status |
|----|---------|----------------|-------|--------|
| F1 | Molecule, element data, xyz input, ghost atoms | Geometry definition, counterpoise | core | done (M1) |
| F2 | Gaussian basis sets, loader, normalisation | Everything | core | done (M1) |
| F3 | One-electron integrals (S, T, V) | Hamiltonian | core | done (M2) |
| F4 | ERIs with screening | Hamiltonian, Fock build | core | done (M3) |
| F5 | Multipole integrals | Dipole moments, properties | recommended | dipole done (43079c3), higher multipoles open |
| F6 | RHF | Closed-shell reference | core | done (M4) |
| F7 | UHF | Open-shell reference, bond breaking | recommended | done (M8) |
| F8 | ROHF | Spin-pure open-shell reference for RCCSD(T) | optional | done (M8), high spin only |
| F9 | DIIS, damping, level shift | SCF convergence | core | done (M5) |
| F10 | SAD/SAP guess, guess from previous point | Robust and continuous SCF along scans | recommended | done: SAP (M5), previous point (M7); SAD not chosen (D11) |
| F11 | SCF stability analysis | Detect saddle-point solutions (wrong state along PES) | recommended | done (M8), real solutions only |
| F12 | Population analysis, dipole | Physical interpretation | optional | done (45c5fc7) |
| F13 | AO→MO transformation | All correlated methods | core | open |
| F14 | MP2 | Cheap correlation, sanity check for CC | recommended | open |
| F15 | CCSD | Accurate correlation | core | open |
| F16 | CCSD(T) | "Gold standard" accuracy for PES | core | open |
| F17 | Open-shell CCSD(T) (UHF or RCCSD(T)) | Radicals, open-shell atom–molecule PES | later | open |
| F18 | Point-group symmetry | State labels, state-selected PES, speed | core | labels and occupations done (M5); speed-up and general groups later (D13) |
| F19 | Density fitting / Cholesky ERIs | Larger systems, faster HF and MP2 | later | open |
| F20 | Effective core potentials (ECPs) | Heavy atoms (Rb, Cs, Sr, …), scalar relativity | later | open |
| F21 | PES scan driver | Potential curves/surfaces | core | done (M7) |
| F22 | Counterpoise correction | Accurate interaction energies (BSSE removal) | recommended | open |
| F23 | CBS extrapolation | Basis-set-limit interaction energies | recommended | open |
| F24 | Output compatible with `coupled_chan_rs` | Feed PES into scattering calculations | recommended | open |
| F25 | Molden/cube export | Visualise orbitals | optional | open |
| F26 | Analytic gradients, geometry optimisation | Equilibrium geometries | later | open |
| F27 | DFT | Cheaper correlation for large systems | later | open |
| F28 | EOM-CCSD | Excited-state PES | later | open |
| F29 | Python bindings (PyO3) | Scripting, notebooks | optional | open |
| F30 | Obara–Saika / Head-Gordon–Pople integral engine | Faster ERIs, especially at higher angular momentum | later | wanted by the author (2026-12-14), not scheduled |
| F31 | Scalar relativity, all-electron (spin-free X2C) | Heavy atoms without ECPs | later | open (D27) |
| F32 | Perturbative spin-orbit coupling between states | `Ω`-resolved curves of heavy molecules | later | open (D27) |
| F33 | Two-/four-component SCF and CC | Strong spin-orbit coupling | later | open (D27) |
| F34 | Choice of the two-electron interaction | Range-separated DFT (`erf(ω r12)/r12`) | later | direction agreed (2026-12-17), when a method needs it |
| F35 | Two-electron integrals as local rules (Rys quadrature) | Derivative integrals: gradients (F26), relativistic terms (D27) | later | direction agreed (2026-12-17), consider with F26 |
| F36 | Maximum overlap method (MOM) | Follow a configuration without symmetry, or through crossings within one symmetry | later | recorded by the author (2026-12-21), not scheduled |

Notes on the less obvious ones:
- **F11** Along a PES, SCF can converge to a different (higher, or symmetry-broken) solution
  than at the neighbouring point, causing jumps in the curve. Stability analysis detects that.
- **F20** All-electron calculations on heavy atoms are expensive and miss relativistic effects.
  ECPs replace core electrons with a potential and are standard for alkali/alkaline-earth atoms
  in ultracold-physics PES. They need extra integral types (semi-local projector integrals).
- **F22** In a dimer calculation each monomer borrows the partner's basis functions, which
  artificially lowers the energy (basis-set superposition error). Counterpoise computes the
  monomers in the full dimer basis using ghost atoms (Boys–Bernardi,
  <https://doi.org/10.1080/00268977000101561>).
- **F23** Correlation energy converges slowly with basis size (`~X^-3` for cc-pVXZ). Two
  calculations (e.g. X = 3, 4) extrapolate to the limit (Helgaker et al. 1997,
  <https://doi.org/10.1063/1.473863>).
- **F30** A second, faster integral engine beside McMurchie–Davidson (D1): Obara–Saika
  recurrences (<https://doi.org/10.1063/1.450106>) with the Head-Gordon–Pople horizontal
  recurrence (<https://doi.org/10.1063/1.455553>), specialised kernels for low angular momentum.
  The McMurchie–Davidson engine stays as the reference path. Needs its own design when
  scheduled (after M9 shows where the time goes).
- **F34** The style of `qc_operator` (the caller writes the matrix element, its computation is hidden)
  for two electrons, step 1: the interaction becomes a parameter, sketch
  `EriTensor::compute(&basis, &inverse_distance_12())` or `&long_range(omega)`. Mainly the Boys
  function values change (as for Gaussian charges in `qc_integral`), the kernel stays, and the choice
  is made once per calculation, so it should cost almost nothing.
- **F35** Step 2: a closure for the element. `1/r12 = (2/√π) ∫₀^∞ exp(−t² r12²) dt` factorises for each
  `t`, and for Gaussians a few values of `t` are exact (Rys quadrature), so `(ab|cd)` is a sum of
  products of one-dimensional integrals and a rule like
  `|[x, y, z]| x.overlap() * y.overlap() * z.overlap()` works, with the sum over `t` hidden. The closure
  is compiled into the loop; the cost is a second integral algorithm with delicate roots and weights.
  Worth it for derivatives, not for plain `1/r12`, where the current kernel is fast. The same
  quadrature makes `1/|r − C|` a local rule, for derivatives around a potential.
- **F36** Instead of the lowest orbitals (per symmetry), occupy those with the largest overlap
  `Cᵀ_old S C_new` with the previously occupied ones (Gilbert, Besley, Gill,
  <https://doi.org/10.1021/jp801738f>). Keeps a configuration where symmetry can't tell states
  apart; also the usual route to excited SCF states.
