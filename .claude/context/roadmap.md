# Roadmap

The plan from an empty workspace to Hartree–Fock, coupled-cluster (CCSD, CCSD(T)) energies and
potential energy curves/surfaces built from them.

**Every decision (`D…`) and every feature (`F…`) is the author's to make.** Claude explains the
options, pros and cons, and may give a recommendation. It never picks one itself, and never
implements a feature whose required decisions are still `open`. When a task reaches an open
decision, explain it from the section below (updated with anything learned since) and ask.
Record the answer here (`decided: <choice> (<date>)`) and, for conventions, also in
`workspace.md`.

Reading order for Claude: "Principles", "Status summary" and the milestone being worked on always.
Read the detailed sections of decisions/features only when they are relevant.

Status words: `open` (not decided), `decided: …`, `proposed` (milestone plan not yet agreed),
`agreed`, `done`. When a milestone is agreed, its increments become checkboxes:
`1. [x] <increment> — <one line>. (done: <commit or "uncommitted">)`. Note plan changes as
`Deviations: <what and why>` under the milestone.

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
| D8 | Density-matrix convention | M4 | open |
| D9 | HF variants and their order (RHF, UHF, ROHF) | M4 | open |
| D10 | Orthogonalisation of the AO basis | M4 | open |
| D11 | Initial guess | M5 | open |
| D12 | SCF convergence acceleration | M5 | open |
| D13 | Point-group symmetry | M5 | open |
| D14 | Tensor storage for post-HF | M10 | open |
| D15 | Parallelism model | M0 | open; direction (2026-12-15): shared-memory and distributed CPU plus GPU acceleration wanted; faer is now behind `qc_matrix` (D26) |
| D16 | Coupled-cluster formulation | M11 | open |
| D17 | Frozen core | M10 | open |
| D18 | Input file format | M6 | decided: JSON5 (+ TOML, JSON, JSONC), generated JSON Schemas, as `coupled_chan_cli` (2026-12-14) |
| D19 | Output formats | M6 | open |
| D20 | User interface (CLI, library, Python) | M6 | open |
| D21 | Error-handling policy | M0 | decided: proposal confirmed, `thiserror` in libraries + `anyhow` in applications (2026-12-14) |
| D22 | Reuse from `coupled_chan_rs` | M0 | partly decided: copy `assert_approx_eq!` into `qc_utils`; `unit_systems` as pinned git dependency (2026-12-14) |
| D23 | Crate layout | M0 | partly decided: prefix `qc_`; `qc_integral` (owns `Shell`, `PointCharge`), `qc_utils`, `qc_molecule`, `qc_basis` (2026-12-14) |
| D24 | PES scan specification and coordinates | M7 | open |
| D25 | Build profile and CPU targeting | M0 | decided: `target-cpu=native` in `.cargo/config.toml`; extra profile `release-lto` (fat LTO, 1 codegen unit), gain vs. `release` to be measured (2026-12-15) |
| D26 | Dense matrix type and backend | M3 | decided: own `qc_matrix` types (owned `Vec<f64>`, column-major, `f64`, owned + views), faer only inside (2026-12-15) |

| Milestone | Status |
|-----------|--------|
| M0 Workspace infrastructure | done in substance (covered by M1, M2, 2c6308c); masses and D15 open |
| M1 Molecule and basis sets | done (1f8f9fd) |
| M2 One-electron integrals | done (98c1df3) |
| M3 Two-electron integrals | in progress; increments 1, 3 agreed, 2 needs the storage/J-K shape (D7) |
| M4 Minimal RHF | proposed |
| M5 Robust SCF | proposed |
| M6 Input, output, CLI | proposed |
| M7 PES scans | proposed |
| M8 UHF / ROHF | proposed |
| M9 Performance pass for HF | proposed |
| M10 AO→MO transformation and MP2 | proposed |
| M11 CCSD | proposed |
| M12 CCSD(T) | proposed |
| M13 Interaction energies (counterpoise, CBS) | proposed |

---

## Milestones

M0–M3 are agreed or done (see each heading); M4 onwards are proposals to be agreed. Each milestone is split into increments of about one prompt each (~400 changed lines including
tests and docs). Increments are a first sketch and are refined in the design step of each
milestone. Verification lists the references each milestone is checked against.

### M0 Workspace infrastructure — done in substance (2026-12-15)
Never planned as its own increments; the work was done inside M1/M2 when first needed.
1. [x] Crate skeletons per D23 (with M1/M2), `.cargo/config.toml` and `release-lto` profile
   per D25 (done: 2c6308c), `assert_approx_eq!` in `qc_utils` (D22, done: 7c45e56).
2. [x] Constants via `unit_systems` (D6) and element data (symbol ↔ Z) in `qc_molecule`
   (done: e05aebe). Standard masses and isotopes deferred until needed (properties, scans
   with mass-weighted coordinates).
3. [x] Error types per D21: `thiserror` enums per library crate (done with M1/M2); `anyhow`
   arrives with the first application crate (M6). `criterion` benchmark harness in use
   (done: 7c45e56).
Still open: D15 (parallelism model), the rest of D23 (crates from M4 on).

### M1 Molecule and basis sets — done (agreed 2026-12-14, done 1f8f9fd)
Design:
- Crates: `qc_molecule` (elements, `Atom`, `Molecule`, input types; no integral dependency) and
  `qc_basis` (BSE JSON parser, inline shells, shells for a molecule; depends on `qc_molecule`,
  `qc_integral`).
- Input (D18 style), molecule part: `charge`, `multiplicity`, required geometry `unit`
  (`unit_systems` length names: `bohr`, `Angstrom`, `nm`, `pm`) applying to all `atoms`
  (`{ element, position: [x, y, z], ghost? }`), or alternatively an `.xyz` file (standard
  format, Å). Basis part: `file` (BSE JSON), optional `function_type` override, optional inline
  shells.
- Molecule kept as given (no recentring/reorientation). Ghost atoms: basis functions, no nuclear
  charge. Charge/multiplicity consistency is validated (`Result`).
- AO order: atoms in input order; per atom shells sorted by `l` ascending, file order within
  equal `l` (PySCF order, checked with PySCF 2.15.1 on 2026-12-14).
- Cartesian/spherical: follow the file's `function_type` per shell; input `function_type`
  overrides; error only for a plain `gto` shell with `l ≥ 2` and no override.
- BSE files validated by strict serde types (`deny_unknown_fields`), no JSON Schema crate.
- Not in M1: masses/isotopes, ECPs (F20), CLI and file-format reading (M6; M1 tests use `json5`
  as a dev-dependency).
- Dependencies (approved): `serde`, `serde_json`, `schemars` 1.x, `thiserror`, `unit_systems`
  features `serde` + `schemars`; dev `json5`.
- PySCF uses `BOHR = 0.52917721092` Å (CODATA 2010), we use CODATA 2022: reference geometries
  for PySCF comparisons are given in bohr.

Increments (5 needs `Shell` from M2.3):
1. [x] `qc_molecule`: element table (symbol ↔ Z, 1–118), `Atom`, `Molecule` (bohr), charge/
   multiplicity validation, nuclear repulsion. Verification: PySCF `energy_nuc` for H2O (bohr
   geometry), ghost-atom case. (done: e05aebe)
2. [x] Molecule input types (serde + schemars), unit conversion via `unit_systems`, `.xyz`
   reading, errors pointing at the bad entry. Verification: JSON5 example, Å→bohr, xyz vs.
   explicit atoms, error cases (unknown element/unit, bad multiplicity). (done: 633e18b)
   Deviation: schema validation with `jsonschema` (author's request) as a shared helper
   `qc_utils::input::deserialize_validated` (feature `input`), so error locations (dotted paths)
   come from the schema; `anyOf`/`oneOf` errors skipped and left to serde, `enum` errors
   rewritten, as in `coupled_chan_rs` (author's pointer, 2026-12-14). Geometry fields flat in `molecule` (`unit` + `atoms` or `xyz_file`), checked in
   `to_molecule`, to avoid `anyOf` schemas that hide inner errors. ~700 lines (over plan).
Re-split (author, 2026-12-15): the old increment 3 (parser + inline shells) is now 3 and 4.
3. [x] `qc_basis`: BSE JSON parser into an internal per-element basis type (string numbers →
   `f64`, sp and general contractions split). `sto`/ECP rejected **per element** (author,
   2026-12-15): the file parses, an element with ECP or `sto` data is marked unsupported and
   using it is an error (in 5). Fixtures STO-3G and cc-pVDZ for H, O, generated by
   `reference_scripts/basis_fixtures.py` with the `basis-set-exchange` Python library (added to
   `pyproject.toml`, author 2026-12-15). Also def2-SVP for H, I (ECP case). (done: 80cd1c4)
4. [x] Inline shells and the `basis` input section (`file`, optional `function_type`
   override, inline shells per element like a small BSE `elements` map; per-atom shells
   possibly later). Inline form (author, 2026-12-15): accept both BSE style (Z-string keys,
   string numbers) and symbol keys / JSON numbers if that works cleanly with the schema
   validation (no `anyOf` that hides errors); otherwise BSE style only. An element given both
   inline and in the file takes the inline shells only (inline replaces, author 2026-12-15).
   Both styles work: numbers are `InlineNumber(Value)` with schema type `["number","string"]`
   (violations keep their path). Deviation: `qc_utils::input::violation` now reports a `oneOf`
   of constants (schemars' form of documented unit enums) like `enum`, so enum errors keep
   their path. ~600 changed lines (over plan). (done: d50fd47)
5. [x] Basis on a molecule → `Vec<Shell>` in the AO order above, `function_type` handling.
   Verification: shell/AO counts and order vs. PySCF for H2O cc-pVDZ, `S_μμ = 1` (spherical;
   Cartesian per the axial convention of D4). Done as `BasisSet::molecule_shells`; verified
   with the full overlap matrix vs. PySCF (spherical and Cartesian override), PySCF fed the
   fixture data (`reference_scripts/molecule_shells.py`). `BasisSet::set_kind` made public
   (library form of the override). Plain `gto` s/p → `ShellKind::Cartesian` (identical
   functions). (done: 1f8f9fd)

### Design of `qc_integral` (agreed 2026-12-14, covers M2 and M3)
- Scope: S, T, V, ERIs over contracted Gaussian shells, arbitrary `l` (tested up to f/g).
  Out of scope for now: derivatives, ECPs, 3-index DF integrals, multipoles (F5, later).
- Method: McMurchie–Davidson (doi 10.1016/0021-9991(78)90092-X; Helgaker–Jørgensen–Olsen
  ch. 9, verify equation numbers before citing). Hermite expansion coefficients `E_t^{ij}` by
  recurrence → S, T. Hermite Coulomb integrals `R_{tuv}` from the Boys function → V = Σ E·R,
  `(ab|cd) = Σ E^{ab}_{tuv} (−1)^{τ+ν+φ} R_{t+τ,u+ν,v+φ} E^{cd}_{τνφ}`.
- Placement: `qc_integral` owns `Shell { center, l, exponents, coefficients }` and
  `PointCharge` and depends on no molecule crate; a later basis crate produces `Shell`s. Pure
  atomic units (bohr, Eₕ) at its interface, so it does not need D6. `Shell::new` returns a
  `thiserror` error for inconsistent data. Test helpers (`assert_approx_eq!`) in `qc_utils`.
- API sketch: `boys(m_max, t, out)`, `overlap(&[Shell]) -> Mat<f64>`, `kinetic`,
  `nuclear_attraction(&[Shell], &[PointCharge])`, `EriEngine::shell_quartet(&mut self, bra:
  &ShellPair, ket: &ShellPair, out: &mut [f64])` with reused scratch buffers.
- Performance: per-geometry shell-pair data (p, P, K_ab, all E coefficients, SoA). Per quartet:
  Boys → `R_{tuv}` in preallocated scratch → contraction over ket primitive pairs into a
  `[tuv] × (cd)` intermediate → bra contraction as a small matrix product. No allocation in
  kernels. Threading (D15) and Schwarz screening with M3.2. `criterion` benchmarks.
- Verification: Boys closed form `F₀ = ½√(π/T) erf(√T)`, recurrence identities, mpmath values,
  both regimes and the switch point. s-type closed forms, normalisation (D4), PySCF `int1e_*`/`int2e`
  for H2O STO-3G (inline shells) and for an atom with d/f/g shells, 8-fold ERI symmetry,
  translation invariance. cc-pVDZ comparisons once a basis loader exists (M1, D5).

### M2 One-electron integrals — done (agreed 2026-12-14, done 98c1df3)
1. [x] `qc_utils` (`assert_approx_eq!` copied from `cc_math_utils`), `qc_integral` skeleton,
   Boys reference path (series small T, asymptotic large T, downward recursion). Verification:
   `F₀` closed form, recurrence identities, mpmath values. (done: 7c45e56)
2. [x] Boys fast path (pretabulated grid, Taylor interpolation, downward recursion) tested
   against the reference path over all regimes; first `criterion` benchmark. (done: 7c45e56)
3. [x] `Shell` type with axial normalisation (D4), Hermite `E` coefficients, S and T
   (Cartesian). Verification: s-type closed forms, PySCF H2O STO-3G and a two-centre s–g
   system. (done: d4884a2)
   Deviation: PySCF's Cartesian normalisation turned out to differ from D4 for `l ≥ 2`; the
   author kept the axial convention (D4, 2026-12-15), references are rescaled in the script.
   ~750 lines incl. tests and a generated reference file (over plan).
4. [x] `R_{tuv}` recurrence, `PointCharge`, V. Verification: s-type closed form, PySCF H2O
   STO-3G and `HIGH_L` with an off-atom charge, Gauss law for a distant charge. (done:
   d1c0dbf)
5. [x] Cartesian→spherical transformation (PySCF ordering), applied to S, T, V. Verification:
   PySCF spherical matrices for an atom/molecule with d/f/g shells. (done: 98c1df3)
   API (author, 2026-12-15): the kind is a required argument per shell,
   `Shell::new(center, l, kind, exponents, coefficients)` with
   `enum ShellKind { Cartesian, Spherical }`; integral matrices use each shell's kind.

Deviations: `qc_utils` is created here instead of M0.1. Multipoles moved out to F5. In 1 the
`F₀` closed form is covered by the mpmath values (std has no `erf`).

### M3 Two-electron integrals — in progress; agreed (1, 3: 2026-12-14; 2a, 2b: 2026-12-15)
Design of increment 2 (author, 2026-12-15):
- Storage: 8-fold packed (`ij = i(i+1)/2 + j`, `i ≥ j`, then the same over pair indices),
  memory `~N⁴/8` doubles. Type in `qc_integral` (e.g. `EriTensor::compute(&[Shell], τ)`,
  `get(i, j, k, l)`); the quartet kernel stays crate-private.
- Schwarz screening: `Q_ab = max √(ab|ab)` per shell pair, skip quartets with `Q_ab Q_cd < τ`,
  default `τ = 1e-12`, configurable; element-by-element tests with `τ = 0`.
- J/K: `J[D]_μν = Σ (μν|λσ) D_λσ`, `K[D]_μν = Σ (μλ|νσ) D_λσ`, linear in `D`, so independent
  of D8. Trait in a new crate `qc_scf` (part of D23), sketch
  `fn build(&mut self, densities: &[MatrixRef], request: JkRequest) -> Vec<Jk>` with `JkRequest
  { J, K, JK }`, J and K separate, used as `&mut dyn`; first implementation in-core over the
  packed tensor. Matrices at the interface are `qc_matrix` types (D26), not faer.
- Not in M3.2: direct SCF, density fitting, parallelism (D15), fast kernel (increment 3).
1. [x] ERI kernel for one shell quartet, simple reference path. Verification: s-type closed
   form, PySCF `int2e` quartets up to g, 8-fold symmetry, translation invariance. Done as
   crate-private `two_electron::electron_repulsion_quartet` (each shell's kind honoured); the
   public ERI API is left to increment 2. Also a far-field (Gauss law) check. ~450 lines plus a
   generated reference file. (done: 9917bee)
Before 2a (author, 2026-12-15): [x] crate `qc_matrix` (D26) with own matrix types, and all
crates migrated off faer types (`qc_integral`, `qc_utils` tests). (done: 400296b)
2a. [x] Packed ERI tensor, Schwarz factors, loop over unique quartets with the M3.1 kernel.
   Verification: full H2O/STO-3G tensor vs. PySCF (406 unique values); H2O/cc-pVDZ pair
   matrix positive semi-definite and selected elements vs. PySCF; screened quartets bounded by
   `τ`. Done as `qc_integral::EriTensor` (`compute(shells, τ)`, `get`, `as_slice`,
   `DEFAULT_SCREENING_THRESHOLD`). Also sums of all unique cc-pVDZ elements vs. PySCF.
   Deviation: screening tested on a distant STO-3G water dimer, because H2O cc-pVDZ has no
   quartet below 1e-3.
   Addition (author, 2026-12-15): `compute(shells, τ, &MemoryBudget) -> Result<_, MemoryError>`;
   the packed elements are reserved from a shared budget (`qc_utils` feature `memory`) before
   any integral is computed and held until the tensor is dropped (so `EriTensor` is not
   `Clone`). (done: uncommitted)
2b. [ ] Crate `qc_scf`: J/K trait and the in-core implementation. Verification: J and K for a
   random symmetric density vs. PySCF `get_jk` (H2O/cc-pVDZ and the high-l system, Cartesian
   and spherical); linearity in `D`; `tr(D J[D]) ≥ 0`.
3. [ ] Shell-pair precomputation and optimised ERI path tested against increment 1;
   `criterion` baseline (time per quartet class, total vs. PySCF on one thread).

### M4 Minimal RHF — needs D8, D9, D10
1. Core-Hamiltonian guess, orthogonalisation, Roothaan–Hall iterations, J/K build, energy.
   Verification: H2 and HeH⁺ STO-3G (Szabo–Ostlund), H2O STO-3G (Crawford project 3),
   H2O cc-pVDZ vs. PySCF to 1e-9 Eₕ.
2. Results type (energies, orbitals, density) and convergence error type.

### M5 Robust SCF — needs D11, D12, D13
1. DIIS. Verification: same energies, fewer iterations. Test that the iteration count stays
   bounded.
2. Better initial guess (SAD or similar), damping/level shifting for hard cases.
3. Stability check / linear-dependence handling, Mulliken/Löwdin charges and dipole moment.

### M6 Input, output, CLI — needs D18, D19, D20
1. Input schema (serde + schemars), validation with clear errors, resolved-input echo.
   Includes a `memory` entry (author, 2026-12-15): the limit of the calculation's
   `qc_utils::memory::MemoryBudget`, from which every large allocation reserves (unit and
   default to be decided with the input design).
2. Structured output and CLI binary for single-point calculations.

### M7 PES scans — needs D24
1. Scan specification: coordinates, grids, per-point geometry construction.
2. Scan driver: guess from neighbouring point, failure of one point recorded and skipped,
   parallel over points, streamed output, restart from partial output.
   Verification: smooth H2 RHF curve, symmetric coordinates give symmetric energies.

### M8 UHF / ROHF — needs D9
1. UHF. Verification: H atom (exact −0.5 Eₕ basis limit), O2 triplet, CH2 vs. PySCF, `⟨S²⟩`.
2. ROHF (if chosen in D9).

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

### D1 Integral engine — decided: own McMurchie–Davidson implementation in crate `qc_integral` (2026-12-14)
*What it is:* computing the integrals over Gaussian basis functions (overlap, kinetic, nuclear
attraction, electron repulsion). It is the foundation of everything and the main hot spot of HF.
- **Own implementation, Obara–Saika / Head-Gordon–Pople** (OS: <https://doi.org/10.1063/1.450106>,
  HGP: <https://doi.org/10.1063/1.455553>): recurrence relations over angular momentum.
  Pro: most widely used, efficient for low/medium angular momentum, well documented.
  Con: the recurrences are intricate, and fast code needs specialised kernels per angular momentum.
- **Own implementation, McMurchie–Davidson** (<https://doi.org/10.1016/0021-9991(78)90092-X>):
  expansion in Hermite Gaussians. Pro: simplest to write and understand, clean structure,
  good for learning and as a reference. Con: slower than OS/HGP for high angular momentum.
- **Own implementation, Rys quadrature** (<https://doi.org/10.1063/1.432807>): numerical
  quadrature exact for polynomials. Pro: low memory, good for high angular momentum and for
  derivatives. Con: needs Rys roots/weights (another numerical sub-problem).
- **Pure-Rust crate.** Candidates found on 2026-12-14, not yet evaluated:
  [`integral`](https://github.com/nmrtist/integral) (Apache-2.0, OS/HGP with SIMD kernels and
  Rys, Cartesian and spherical, first derivatives) and
  [`rustint-qc`](https://docs.rs/rustint-qc/latest/rustint/) (one- and two-electron integrals,
  Obara–Saika). Pro: fast start, effort goes into methods. Con: dependency on a young,
  single-maintainer project, its own conventions (ordering, normalisation) to adapt to, and
  less control over performance and API.
- *Possible combination:* McMurchie–Davidson first (simple, a correctness reference), then
  OS/HGP specialised kernels as the fast path, tested against the first.
  Or a crate now, own engine later.

### D2 Boys function — decided: (c) simple reference path (series for small T, asymptotic for large T, downward recursion) plus pretabulated-grid Taylor fast path tested against it (2026-12-14)
*What it is:* `F_m(T) = ∫₀¹ t^{2m} e^{−T t²} dt`, needed by all Coulomb integrals and evaluated
millions of times. Options: pretabulated Taylor/Chebyshev interpolation with downward recursion
(fast, standard). Series for small `T` with an asymptotic formula for large `T` (simple, slower).
A crate (`boys` depends on GSL via bindings, so it conflicts with Principle 1). Mostly decided
by D1. Accuracy target ~1e-14 relative.

### D3 Cartesian vs. spherical functions — decided: support both, integrals computed in Cartesian and transformed to spherical (2026-12-14)
*What it is:* a d shell has 6 Cartesian functions (`xx, xy, …`) or 5 pure spherical ones (the
6th is an s-like contaminant). Basis sets are defined for one choice: Dunning `cc-pVXZ` uses
spherical, older Pople sets like `6-31G*` traditionally use Cartesian d. Using the wrong one
changes energies at the mEₕ level.
- **Support both, compute in Cartesian, transform to spherical.** Standard approach (libcint,
  PySCF). Pro: matches all references. Con: transformation step to write and test.
- **Spherical only.** Pro: smaller basis, simpler downstream. Con: cannot reproduce Cartesian
  Pople results.
- **Cartesian only.** Simplest, but cannot match modern basis sets correctly.

### D4 Component ordering and normalisation — decided: PySCF/libcint convention (Cartesian lexicographic, spherical m = −l..l with p as x, y, z, axial x^l normalisation of Cartesian components) (2026-12-14)
*What it is:* the order of functions within a shell and the norm of each. Purely conventional,
but it must match when exchanging orbitals with other programs (Molden files for visualisation)
or comparing matrices element by element.
- Ordering options: PySCF/libcint (Cartesian lexicographic `xx, xy, xz, yy, yz, zz`; spherical
  `m = −l..l`, but p as `x, y, z`), Molden (spherical `0, +1, −1, +2, −2, …`), or our own.
  Recommendation: follow PySCF (easiest comparison with the main reference code) and convert
  when writing other formats.
- Normalisation of Cartesian components: all unit-normalised vs. axial `x^l` factor for all
  (libcint). Affects only Cartesian bases.
- Finding (2026-12-15, PySCF 2.15.1, `cart=True`, `int1e_ovlp`): libcint does **not** use the
  axial convention for `l ≥ 2`. s and p are unit-normalised, but from d upward only the radial
  part is normalised, so `⟨x^l|x^l⟩ = 4π/(2l+1)` (dxx 2.513, dxy 0.838). Spherical functions are
  unit-normalised. Author's choice (2026-12-15): keep axial `x^l` = 1 for every `l` (so dxy has
  norm 1/3). Cartesian matrices are compared with PySCF after scaling each `l ≥ 2` index by
  `√((2l+1)/(4π))`. Energies are unaffected.

### D5 Basis-set source and format — decided: user-provided Basis Set Exchange JSON files; other formats converted to that JSON by Python tools (2026-12-14)

**Decision details.**
- The user supplies basis-set files; the repo does not ship a basis library. Only small test
  fixtures (e.g. STO-3G, cc-pVDZ for H, O) are committed under the crate's test data, so tests
  need no network.
- Format: the BSE "complete" JSON (website download "JSON", python `bse.get_basis(..., fmt='json')`).
  Its JSON Schema (draft-07, BSD-3-Clause, repo MolSSI-BSE/basis_set_exchange,
  `basis_set_exchange/schema/complete-schema.json` + `common-definitions.json` via `$ref`) is
  the format definition our serde types follow. Facts checked 2026-12-14:
  - top level: `molssi_bse_schema {schema_type: "complete", schema_version: "0.1"}`, `name`,
    `names`, `version`, `description`, `revision_date`, `revision_description`, `family`,
    `tags`, `role`, `auxiliaries`, `function_types`, `elements` (all required,
    no additional properties);
  - `elements` keyed by Z as a string (`"8"`); each has `references` and optionally
    `electron_shells`, `ecp_electrons`, `ecp_potentials`;
  - shell: `function_type` (`gto`, `gto_spherical`, `gto_cartesian`, `sto`), `region`,
    `angular_momentum` (array; sp shell = one shell with `[0, 1]`), `exponents` (array of
    **strings**), `coefficients` (array of rows of strings, one entry per exponent).
  - Verified 2026-12-15 (BSE API, cc-pVDZ H/O, `version=1`): a single-`l` shell with several
    coefficient rows is a general contraction, each row one contracted function over all the
    shell's exponents (O s: 9 exponents, 3 rows, the third `0, …, 0, 1` = uncontracted
    primitive; O p: 4 × 2; d: `gto_spherical`, 1 × 1). s and p shells there are plain `gto`.
    `function_types: ["gto", "gto_spherical"]`, `role: "orbital"`, `auxiliaries` is an object,
    `references` entries are `{reference_description, reference_keys}`.
- Handling: parse number strings to `f64` with errors naming element and shell; split fused
  shells (`[0, 1]`) and general contractions into separate contracted shells; reject `sto` and
  ECP data with a clear error until F20.
- Conversion of other formats (NWChem, Gaussian94, Molpro, Turbomole, GAMESS, Dalton, CP2K, …)
  to this JSON: a Python tool using the `basis_set_exchange` library
  (`bse.convert_formatted_basis_file(in, out, in_fmt=..., out_fmt='json')` or CLI
  `bse convert-basis`); added to `pyproject.toml` when the tool is written. Whether `json` is
  accepted as an output format name for conversion is unverified.
- Decided with the M1 design (2026-12-14): Cartesian vs. spherical follows the file per shell,
  with an optional input override, and is an error only for plain `gto` with `l ≥ 2` and no
  override; BSE files are validated by strict serde types only (no JSON Schema crate); shells
  can also be given inline in the input.

*What it is:* where the exponents and coefficients come from.
- **Basis Set Exchange JSON files bundled in the repo** (downloaded once, versioned). Pro:
  canonical modern source, structured format, easy serde parsing, works offline. Con: repo
  size grows with the number of bundled sets.
- **Embedded at compile time** (`include_str!` of the same files). Pro: single binary, no path
  configuration. Con: rebuild to add a set; binary size.
- **User-provided files in NWChem/Gaussian text format.** Pro: compatible with what other codes
  publish. Con: legacy text formats need parsers. Possibly as an additional option.
- Also choose: whether a user can define custom shells inline in the input (useful for
  tests and special basis sets).

### D6 Units, constants, geometry input — decided (2026-12-14)
Geometry input unit: explicit and required (one `unit` field for the whole geometry, names from
`unit_systems`); `.xyz` files are in Å by the format's convention.
Decided: Hartree atomic units internally (bohr, Eₕ, …). Units and constants come from
`unit_systems` of `coupled_chan_rs` as a git dependency pinned to a commit of its `experimental`
branch (currently `448834e`, feature `au`), which uses CODATA 2022 and provides the Hartree
atomic-units table.

*What it is:* internal units are Hartree atomic units in every serious code. The open questions
are the CODATA version (2018 or 2022, which change the bohr–Å factor in the 10th digit) and the
input geometry unit. Options: always Å, always bohr, or an explicit unit field with a default.
Recommendation: explicit `units = "angstrom" | "bohr"` in the input. Possibly reuse
`unit_systems` from `coupled_chan_rs` (D22).

### D7 ERI notation and storage — decided (2026-12-15)
Decided: chemists' notation `(ij|kl) = ∫∫ φ_i(1) φ_j(1) r₁₂⁻¹ φ_k(2) φ_l(2)`. First version
in-core (8-fold packed), but SCF must not depend on the storage: the Fock build goes through an
abstraction (e.g. a J/K builder taking densities and returning Coulomb/exchange matrices) whose
first implementation is in-core, so that direct SCF and density fitting (F19) can be added as
further implementations without touching the SCF code. The exact shape is part of the M3.2/M4
design. Whether CC code uses physicists' `⟨ij|kl⟩` internally is left to the CC design (D16).

*What it is:* the `N⁴` electron-repulsion integrals dominate memory and time. Notation:
chemists' `(ij|kl)` (standard in SCF codes) vs. physicists' `⟨ij|kl⟩` (common in CC
derivations). Storage options:
- **In-core, 8-fold packed.** Memory `~N⁴/8` doubles: 1.6 GB at N = 200, 62 GB at N = 500.
  Pro: simple, fast for small systems, needed by conventional CC anyway.
  Con: hard memory limit.
- **Direct SCF.** Recompute integrals every iteration, with screening. Pro: no memory limit.
  Con: more compute and more complex code.
- **Density fitting (RI).** Approximate `(ij|kl)` by 3-index quantities with an auxiliary
  basis. Pro: memory `N²·N_aux`, large speedups, standard for large systems. Con: small
  controlled error (~µEₕ), needs auxiliary basis sets. Cholesky decomposition is a similar
  alternative that needs no auxiliary basis.
- Recommendation for the first version: chemists' notation, in-core packed. DF later as a feature.

### D8 Density-matrix convention
Closed-shell `P = 2 C_occ C_occᵀ` (Szabo–Ostlund; `P` counts electrons, `tr(PS) = N`) vs.
`D = C_occ C_occᵀ` with the factor 2 in the formulas. Pro of `P`: matches Szabo–Ostlund
formulas directly. Pro of `D`: same form for RHF and UHF spin densities. Mostly taste, but
mixing them gives wrong energies, so pick one.

### D9 HF variants
- **RHF**: closed shells, required for everything.
- **UHF**: open shells, α and β orbitals different. Simple, robust. Con: spin contamination
  (`⟨S²⟩` wrong), which affects open-shell CC references.
- **ROHF**: open shells with spin-pure reference. Needed for RCCSD(T) on open-shell systems
  (radicals, many atom–molecule PES). Con: Fock-operator conventions are ambiguous and the
  implementation is trickier.
Decide which are in scope and their order (suggestion: RHF → UHF → ROHF).

### D10 Orthogonalisation
*What it is:* the AO basis is not orthonormal and must be transformed by `X` with
`Xᵀ S X = 1`. **Symmetric** (`S^{-1/2}`): keeps orbitals closest to the AOs, but fails with
near-linear dependence (diffuse basis sets, aug-cc-pVXZ at long range, which matters for PES
tails). **Canonical**: drops eigenvectors of `S` below a threshold, robust. Recommendation:
canonical with a threshold (~1e-8), symmetric when no eigenvalue is dropped.

### D11 Initial guess
Core Hamiltonian (trivial, poor for larger molecules), generalised Wolfsberg–Helmholz,
superposition of atomic densities (SAD: standard, robust, needs atomic calculations or
tabulated densities), superposition of atomic potentials (SAP: modern, simple, robust), and for
PES scans the previous point's density (continuity). Decide which to implement, and the default.

### D12 SCF convergence acceleration
DIIS (Pulay; standard, essential), damping, level shifting (helps oscillating or open-shell
cases), EDIIS/ADIIS (more robust far from convergence), second-order SCF (quadratic
convergence, complex). Suggestion: DIIS + damping + level shifting first.

### D13 Point-group symmetry
*What it is:* using molecular symmetry to block-diagonalise matrices and label states.
- **None.** Pro: simple, every geometry along a PES is treated identically. Con: no state
  labels, no speedup, possible symmetry breaking.
- **Abelian groups (D2h and subgroups).** Standard in Molpro/CFOUR. Pro: speedups, state
  labels, symmetry-constrained states (essential for following specific electronic states
  along a curve). Con: substantial complexity everywhere (orbital/integral blocking).
- Recommendation: none initially, designed so that it can be added later. Decide whether
  state-selected PES (e.g. Σ vs. Π states of a diatomic) are a goal, because that requires
  symmetry.

### D14 Tensor storage for post-HF
MP2/CC work with 4-index tensors (`t_ij^ab`, `(ia|jb)`, …). Options: own small dense tensor
type over `Vec<f64>` with explicit index layouts and contractions mapped to faer matrix
multiplies (full control, the usual approach in hand-written CC codes); `ndarray` (general
n-dimensional arrays, contractions still have to be mapped to GEMM by hand, and it adds a
second array library); a tensor-contraction crate (convenient, but performance and maintenance
unknown). Recommendation: own thin tensor type + faer GEMM.

### D15 Parallelism
Shared-memory threading with `rayon` (standard in Rust). Coarse-grained parallelism (over
shell quartets with thread-local Fock accumulators, over PES points) vs. relying on faer's
internal parallel GEMM. Question: should PES scans parallelise over points (simplest, nearly
perfect scaling) or within a point, or both with a configurable split? Distributed memory (MPI)
is probably out of scope.

Author direction (2026-12-15): parallel shared-memory and distributed CPU calculations as well
as GPU acceleration are wanted eventually, so distributed memory is in scope after all. Code
should therefore not be tied to faer: dense linear algebra goes through a thin backend
abstraction (see the todo list). The concrete model (rayon split, MPI library, GPU API) is
still open.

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

### D18 Input file format — decided: as `coupled_chan_cli` (2026-12-14)
JSON5 as the main format, TOML, JSON and JSONC also accepted (chosen by file extension).
JSON Schemas generated with `schemars` and referenced by `$schema` in input files for editor
validation and completion. Physical values with explicit units from `unit_systems`
(`[value, "unit"]` for single quantities, one `unit` field for a geometry). Example inputs in
`coupled_chan_rs/inputs/`, parsing in `coupled_chan_rs/crates/coupled_chan_cli/src/problem.rs`.
- **TOML.** Pro: readable, comments, typed values, the Rust ecosystem standard (Cargo).
  Con: deeply nested structures are clumsy. A geometry is best given as an inline
  multi-line `xyz` string or an external file reference.
- **YAML.** Pro: compact, common in scientific workflows. Con: indentation-sensitive,
  implicit typing pitfalls, large spec.
- **JSON / JSON5.** Pro: universal, trivial to generate from scripts. Con: plain JSON has no
  comments, which is unfriendly for hand-written input. JSON5 fixes that but has less tooling.
- In all cases: published JSON Schema (via `schemars`) for editor autocompletion and
  validation, `deny_unknown_fields`, units in field names or values. `coupled_chan_rs`
  accepts JSON/JSON5/TOML, so supporting the same set would keep the two projects consistent.

### D19 Output formats
- **JSON** for single-point results (energies, orbital energies, properties, resolved input,
  version, timing).
- **JSON Lines** for scans: one line per point, appended as computed. Robust to crashes,
  allows restart, same as `coupled_chan_rs`'s `DataSaver` (easy to feed PES into it).
- **Arrow/Parquet** (pure-Rust crates). Pro: efficient for large grids, read directly by
  pandas/polars. Con: binary, extra dependency.
- **HDF5.** Common in science, but the Rust crate binds the C library (conflicts with
  Principle 1 in spirit).
- **Molden/cube files** for orbital visualisation in existing viewers. Old format, but the
  de-facto exchange standard for viewers.
- Plus a human-readable log (progress, convergence) to stderr, not mixed into data output.

### D20 User interface
Library-first (every feature usable from Rust), a CLI binary (`clap`, subcommands such as
`run`, `schema`, `basis list`), optional Python bindings via PyO3 later (scripting, Jupyter).
Decide whether the CLI is the main interface and whether Python is a goal.

### D21 Error-handling policy — decided: proposal in workspace.md confirmed; library crates use `thiserror` for typed errors, application crates `anyhow` (2026-12-14)
See the proposal in `workspace.md` (panic on broken invariants, `Result` for external input and
recoverable numerical failures such as SCF non-convergence in a scan). Confirmed 2026-12-14.

### D22 Reuse from `coupled_chan_rs` — partly decided: `assert_approx_eq!` copied into a new crate `qc_utils` (2026-12-14); `unit_systems` used as a git dependency pinned to a commit of the `experimental` branch (2026-12-14, see D6); `cc_matrix_utils` still open
Candidates: `cc_math_utils::assert_approx_eq!` (testing), `cc_matrix_utils` (allocation-free
faer routines), `unit_systems` (dimensioned units). Options: path/git dependency (single source,
but couples the projects' versions), copy (independent, but duplicated maintenance), or
extract into a shared crate both use (cleanest long term, more work now).

### D23 Crate layout — partly decided: crate prefix `qc_`, integral engine crate named `qc_integral` (singular), which owns `Shell`/`PointCharge`; shared helpers in `qc_utils` (2026-12-14); `qc_molecule` (molecule, elements, input types) and `qc_basis` (BSE parser, shells for a molecule) (2026-12-14). Remaining layout open.
A first proposal (to be discussed): `qc_core` (constants, elements, errors, shared math),
`qc_basis` (molecule, shells, basis loading), `qc_integrals`, `qc_scf`, `qc_post_hf`
(transformation, MP2, CC), `qc_pes` (scans, interaction energies), `qc_cli`. Alternative: fewer,
larger crates (simpler at the start, longer compile times later). Crate prefix also to decide.

### D24 PES scan specification
*What it is:* how the user describes which geometries to compute.
- Coordinates: Cartesian with a displaced fragment, internal coordinates / Z-matrix, Jacobi
  coordinates `(R, r, θ)` for atom–diatom systems (the natural input for `coupled_chan_rs`
  potentials).
- Grids: explicit lists, ranges (linear/log), tensor products of several coordinates.
- Per-point policy: guess propagation along the scan, failure handling, restart from partial
  output, which energies to store (HF, MP2, CCSD, (T) separately, all components).

### D25 Build profile and CPU targeting — decided (2026-12-15)
Decided: `-C target-cpu=native` for all builds (`.cargo/config.toml`), plain `release` profile
kept, and an extra profile `release-lto` (`inherits = "release"`, `lto = "fat"`,
`codegen-units = 1`) whose speed-up over `release` is to be measured once real calculations
exist (todo list).

`-C target-cpu=native` (as in `coupled_chan_rs`): fastest, but binaries don't run on other
CPUs (cluster nodes!). Alternative: a fixed baseline (`x86-64-v3`) with optional native builds.
Release profile: `lto = "fat"`, `codegen-units = 1` (faster code, slower builds).

### D26 Dense matrix type and backend — decided (2026-12-15)
Decided: own types in crate `qc_matrix`, so that only this crate knows the backend (faer
today; later possibly distributed or GPU backends, D15).
- Internals: `Matrix` owns a plain `Vec<f64>` (not a newtype over `faer::Mat`, whose columns
  may be padded); faer is used for heavy operations through zero-copy views.
- Layout: column-major, as BLAS/LAPACK, cuBLAS, ScaLAPACK and faer.
- Elements: `f64` only; a generic element type (f32/complex, e.g. mixed precision on GPU) is
  in the todo list.
- Owned `Matrix` plus borrowed `MatrixRef` / `MatrixMut` from the start (densities passed by
  reference to J/K, shell-pair blocks written into larger matrices, row-major slices wrapped
  without copying).
Rejected: faer types in the public API of numerical crates (would tie every crate to faer).

---

## Feature catalogue

What each feature is for, so it can be chosen in or out. `core` = needed for the goal of HF +
CC + PES. `recommended` = strongly useful. `later`/`optional` = depends on research needs.

| ID | Feature | What it is for | Class | Status |
|----|---------|----------------|-------|--------|
| F1 | Molecule, element data, xyz input, ghost atoms | Geometry definition, counterpoise | core | done (M1) |
| F2 | Gaussian basis sets, loader, normalisation | Everything | core | done (M1) |
| F3 | One-electron integrals (S, T, V) | Hamiltonian | core | done (M2) |
| F4 | ERIs with screening | Hamiltonian, Fock build | core | in progress (M3) |
| F5 | Multipole integrals | Dipole moments, properties | recommended | open |
| F6 | RHF | Closed-shell reference | core | open |
| F7 | UHF | Open-shell reference, bond breaking | recommended | open |
| F8 | ROHF | Spin-pure open-shell reference for RCCSD(T) | optional | open |
| F9 | DIIS, damping, level shift | SCF convergence | core | open |
| F10 | SAD/SAP guess, guess from previous point | Robust and continuous SCF along scans | recommended | open |
| F11 | SCF stability analysis | Detect saddle-point solutions (wrong state along PES) | recommended | open |
| F12 | Population analysis, dipole | Physical interpretation | optional | open |
| F13 | AO→MO transformation | All correlated methods | core | open |
| F14 | MP2 | Cheap correlation, sanity check for CC | recommended | open |
| F15 | CCSD | Accurate correlation | core | open |
| F16 | CCSD(T) | "Gold standard" accuracy for PES | core | open |
| F17 | Open-shell CCSD(T) (UHF or RCCSD(T)) | Radicals, open-shell atom–molecule PES | later | open |
| F18 | Point-group symmetry (D2h subgroups) | Speed, state labels, state-selected PES | later | open |
| F19 | Density fitting / Cholesky ERIs | Larger systems, faster HF and MP2 | later | open |
| F20 | Effective core potentials (ECPs) | Heavy atoms (Rb, Cs, Sr, …), scalar relativity | later | open |
| F21 | PES scan driver | Potential curves/surfaces | core | open |
| F22 | Counterpoise correction | Accurate interaction energies (BSSE removal) | recommended | open |
| F23 | CBS extrapolation | Basis-set-limit interaction energies | recommended | open |
| F24 | Output compatible with `coupled_chan_rs` | Feed PES into scattering calculations | recommended | open |
| F25 | Molden/cube export | Visualise orbitals | optional | open |
| F26 | Analytic gradients, geometry optimisation | Equilibrium geometries | later | open |
| F27 | DFT | Cheaper correlation for large systems | later | open |
| F28 | EOM-CCSD | Excited-state PES | later | open |
| F29 | Python bindings (PyO3) | Scripting, notebooks | optional | open |
| F30 | Obara–Saika / Head-Gordon–Pople integral engine | Faster ERIs, especially at higher angular momentum | later | wanted by the author (2026-12-14), not scheduled |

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
- **F30** A second, faster integral engine added later beside McMurchie–Davidson (D1): Obara–Saika
  recurrences (<https://doi.org/10.1063/1.450106>) with the Head-Gordon–Pople horizontal
  recurrence (<https://doi.org/10.1063/1.455553>), specialised kernels for low angular momentum.
  The McMurchie–Davidson engine stays as the reference path it is tested against. Needs its own
  design and increments when scheduled (after the HF performance pass, M9, shows where the time
  goes).
