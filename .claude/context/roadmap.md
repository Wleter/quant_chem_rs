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
| D22 | Reuse from `coupled_chan_rs` | M0 | partly decided: copy `assert_approx_eq!` into `qc_utils`; `unit_systems` as pinned git dependency (2026-12-14) |
| D23 | Crate layout | M0 | partly decided: prefix `qc_`; `qc_integral` (owns `Shell`, `PointCharge`), `qc_utils`, `qc_molecule`, `qc_basis`, `qc_matrix`; `qc_scf` agreed for J/K (2026-12-14/15) |
| D24 | PES scan specification and coordinates | M7 | decided: grid tree with quadrature; diatomic, Jacobi, formulas, geometry lists; shared input, index ranges `-i`; CSV via `collect` (2026-12-23) |
| D25 | Build profile and CPU targeting | M0 | decided: `target-cpu=native` in `.cargo/config.toml`; extra profile `release-lto` (fat LTO, 1 codegen unit), gain vs. `release` to be measured (2026-12-15) |
| D26 | Dense matrix type and backend | M3 | decided: own `qc_matrix` types (owned `Vec<f64>`, column-major, `f64`, owned + views), faer only inside (2026-12-15) |
| D27 | Relativistic Hamiltonian (scalar, spin-orbit) | later | open; raised by the author 2026-12-16 |

| Milestone | Status |
|-----------|--------|
| M0 Workspace infrastructure | done in substance (covered by M1, M2, 2c6308c); masses and D15 open |
| M1 Molecule and basis sets | done (1f8f9fd) |
| M2 One-electron integrals | done (98c1df3) |
| M3 Two-electron integrals | done (7102457); no further optimisation for now (author, 2026-12-16) |
| M4 Minimal RHF | done (agreed 2026-12-16) |
| M5 Robust SCF | all increments done (2026-12-21), to be condensed and closed by the author |
| M6 Input, output, CLI | all increments done (2026-12-23), to be condensed and closed by the author |
| M7 PES scans | agreed (2026-12-23), all increments done (2026-12-23), to be condensed and closed by the author |
| M8 UHF / ROHF | proposed |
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

### M4 Minimal RHF — agreed (2026-12-16)
Everything goes into `qc_scf`, which will depend on `qc_molecule`. Not in M4: DIIS and better
guesses (M5), open shells (M8).
- API: `ScfSystem::new(&molecule, &shells, overlap_threshold)` (one-electron matrices, `X`,
  nuclear repulsion, electron counts; shared by RHF, UHF and ROHF), then
  `rhf(&system, &mut dyn JkBuilder, &Convergence) -> Result<RhfResult, ScfError>`. `RhfResult`:
  total and electronic energy, orbital energies, coefficients, density, iteration count, number
  of dropped basis functions.
- Convergence parameters are an explicit argument of the method, `Convergence { energy,
  commutator, max_iterations }` without `Default` (author). Suggested in the docs: `|ΔE| < 1e-10`
  Eₕ, largest element of `Xᵀ(F P^α S − S P^α F)X < 1e-7` Eₕ, at most 100 iterations.
- The non-convergence error carries diagnostics only (iterations, last energy change, last
  commutator); the last density may be added in M5 or M7 for restarts.
- Guess: core Hamiltonian only (the default guess stays open, D11).

1. [x] Symmetric eigendecomposition in `qc_matrix`; `Orthogonalization` in `qc_scf` (D10).
   Verification: closed forms, `XᵀSX = 1`, dropped functions for a nearly dependent basis.
   (done: b4a8e15)
2. [x] `Density`, `ScfSystem`, RHF iterations, result and error types. Verification: H2, HeH⁺
   (Szabo–Ostlund's exponents), H2O in STO-3G and cc-pVDZ (spherical and Cartesian) vs. PySCF,
   numbers in `qc_scf.md`. Finding: the BSE file's STO-3G has more digits than the copy behind
   Crawford's published water energy, which shifts it by 2.6e-8 Eₕ; PySCF on the same data agrees
   with us. (done: a309e41)

### M5 Robust SCF — agreed (2026-12-16)
NumPy/PySCF prototype, cc-pVDZ, thresholds 1e-10/1e-7 (iterations core → SAP, "–" no convergence):
plain H2O 45 → 37, LiF – → 41, CO – → 95; DIIS H2O 12 → 10, LiF 12 → 9, CO 12 → 10. N2 at
R = 4.0 bohr: the core guess ends in another state (−108.194030 Eₕ, a σ_g and a π_u pair moved to π_g)
than SAP (−108.270952 Eₕ, the ground configuration). Fixing the occupations per irrep gives the
latter.

- API: `rhf(&system, &mut jk, &ScfSettings)` with `ScfSettings { guess, convergence,
  acceleration }`, `Guess::{Core, Sap, Density}`. Parameters that are generally the same may have
  defaults the caller can override (author), e.g. the DIIS history; read as: `Convergence` stays
  explicit, as decided in M4.
- Moved out (author): stability analysis to M8, charges and dipole to after M7.

1. [x] DIIS (Pulay, commutator in the orthonormal basis, history 8), `ScfSettings`. Verification:
   same energies, bounded iteration counts (`qc_scf.md`). Deviation: `ScfSettings` has no `guess`
   field until there is a choice (increment 2); `ScfSettings::new(convergence)` fills in the
   defaults, so adding it breaks no caller that uses `new`. (done: 693c962)
2. [x] SAP guess, `ScfSettings::guess`: attraction to Gaussian-smeared charges in `qc_integral` (nuclear attraction with
   `F_m(T) → (α/(p+α))^{m+1/2} F_m(T α/(p+α))`, arXiv:2603.16989 eq. 11; the same integrals
   describe finite nuclei), data, guess from a density. Verification vs. PySCF `make_sap`.
   Finding: the largest deviation (1.3e-12 Eₕ) is PySCF's (`qc_scf.md`). (done: 7607ed2)
   Before 3 (author, 2026-12-17): refactoring, numbers unchanged, existing tests pass.
   - R1 [x] crate `qc_shell`: `Shell`, `ShellKind`, spherical transformation, and `AoBasis`, which
     replaces `&[Shell]` in all public functions. Benchmarks unchanged (`qc_integral.md`). Function
     labels left to increment 3, their first use. (done: bd91617)
   - R2 [x] one-electron operators in a separate crate (author, 2026-12-17), from the proposal below.
     ERIs stay separate.
     Decided (author, 2026-12-17): the goal is that the user sees the matrix element and the
     computation is hidden. Local rules (`LocalRule`) are the main style, with built-in overlap and
     kinetic energy; attraction is a sum of `inverse_distance` terms (`Potential`); formulas are for
     tests only; operators can be added and scaled. Built (`qc_operator.md`), about as fast as the
     free functions. `qc_scf` uses the operators, and `overlap` and `kinetic` are gone from
     `qc_integral` (PySCF references moved to `qc_operator`); its attraction functions stay public
     for `Potential`. (done: b091ef8)
     The same style for two-electron integrals: F34, F35.
   - R3 [x] crate `qc_jk`: `JkBuilder`, `InCoreJk`. `rhf` checks that both sides use the same basis:
     `EriTensor<'a>` and `ScfSystem<'a>` borrow their `AoBasis` (author, 2026-12-18: a reference,
     not a copy), `JkBuilder::basis()` replaces `n_functions()`. (done: 0596aa5)
   - R4 [x] split `rhf`: `Orbitals` (diagonalisation, `Orbitals::of`) and occupation (`lowest(n)`)
     as separate steps; `RhfResult::orbitals` replaces `orbital_energies` and `coefficients`.
     Generic over spin only with UHF (M8). (done: e28a1ae)
   - R5 [x] crates with a precise intent (author, 2026-12-18, option A): `qc_scf` keeps the SCF
     procedure independent of the Hamiltonian (system, orbitals, density, guesses, settings),
     `qc_hartree_fock` gets `rhf` and `HartreeFockError` (was `ScfError`), `qc_iteration` gets a
     public `Diis` over iterates and errors. The loop moves into `qc_scf` when it becomes generic
     (M8). (done: c852df0)
   - Stay where they are: Boys/Hermite in `qc_integral`, SAP in `qc_scf`; DIIS stays matrix-only
     until CCSD needs it.
   - R2 proposal, after reading `hilbert_space` and `atomic_systems` of `coupled_chan_rs`: take over
     "an operator is a local rule, the basis does the loops". A Cartesian primitive factorises
     into x, y, z, the counterpart of the subspaces in `operator_mel!`, except that a direction the
     operator doesn't act on gives an overlap, not a Kronecker delta. Not taken over: states as
     `dyn Any` and element-by-element matrices, because integrals are shared by whole shell pairs.
     Function labels (atom, l, m) with filters serve increment 3.
3. [x] Symmetry for orbitals (D13, design agreed 2026-12-18): labelled blocks of
   symmetry-adapted functions, Fock matrix diagonalised per block, orbital labels (`1σg`, `1πux`,
   `3a′`, numbered per irrep). New crate `qc_symmetry` (`qc_molecule`, `qc_shell`, `qc_matrix`).
   - 3a [x] `qc_symmetry`: detection of linear molecules (tolerance 1e-10 bohr; inversion needs
     equal nuclei, ghost flags and shells), per-shell frame transforms (`r^{2k}Y` split, real
     rotation matrices), `SymmetryAdaptedBasis` (transform `U`, labelled blocks). Verification:
     `U` orthogonal for spherical shells, `r^{2k}Y` closed forms, S and h block-diagonal (1e-12)
     for N2, CO, HCN cc-pVDZ, also tilted. Measured: between blocks ≤ 1e-14 relative, also CO2
     and the O atom. Deviation: rotation by substituting frame coordinates into the harmonics
     instead of rotation-matrix recursions; the fixture is cc-pVDZ for H, C, N, O in one file.
     (done: 27f2c54)
   - 3b [x] `qc_scf`: blocks in `Orthogonalization` (Cartesian via `r^{2k}Y`, D10) and `Orbitals`,
     labels; RHF energies equal without symmetry (1e-10), labels and orbital energies vs. PySCF
     `Dooh`/`Coov`, tilted = aligned. API: `ScfSystem::new(molecule, basis, &symmetry,
     threshold)`, `Orbitals::labels()` (`OrbitalLabel`, `1σg`). Finding: SAP orbital energies of
     N2/CO differ from PySCF by up to 1.2e-11 (todo; not from symmetry). (done: fa24711)
   - 3c [x] planar molecules (Cs): detection (if not linear; normal from the point farthest from
     the axis) and `a′`/`a″` labels, same transforms; `PlanarSymmetry::new(point, normal)` public
     for planes of linear molecules. Verification: HNO cc-pVDZ total/orbital energies and labels
     vs. PySCF `Cs`; Cs = no symmetry for tilted HNO and N2 with a plane (1e-10). Deviation: water
     is solved with Cs but its PySCF references stay without labels (PySCF may pick the other
     mirror plane). (done: 16bbe1a)
   - Claude's choices: the second perpendicular direction (`πx`/`πy`) is the lab axis closest to
     perpendicular, fixed for axes along x, y or z; C and N cc-pVDZ fixtures added to
     `qc_basis/test_data`; the plane at collinear points of a scan is passed explicitly, not
     detected.
4. [x] Occupations per irrep: aufbau, given, or taken from the previous point. Verification: N2
   curve stays in one configuration.
   Decided (author, 2026-12-21): `ScfSettings::occupation: Occupation::{Aufbau (default),
   PerSymmetry(counts)}`; counts are occupied orbitals per symmetry for one spin (RHF: doubly
   occupied; UHF in M8: one table per spin); a Λ > 0 pair counts as one species (`πu: 1` fills
   `πux` and `πuy`), components separately only when M8 needs them; the specification is complete
   (counts add up to the electrons, else an error), partial PySCF-style later if wanted; "from the
   previous point" = `RhfResult::occupation()` passed on by the caller. MOM recorded as F36.
   Built: `Orbitals::occupied/occupation/coefficients_of`, `RhfResult::occupied`,
   `SymmetryLabel::species/components`. Verification: N2 cc-pVDZ at 4.0 bohr in two configurations
   vs. PySCF `irrep_nelec` (1e-9), from core (aufbau doesn't converge there) and SAP; scan
   2.074–6.0 bohr stays in the ground configuration. (done: e75372c)
5. [x] Damping and level shifting.
   Decided (author, 2026-12-21): optional fields `ScfSettings::{damping, level_shift}`, off by
   default, parameters explicit (no defaults), combinable with DIIS, each with a condition when it
   is active (an optional schedule may come later); damping mixes Fock matrices (mixing densities
   possibly later as an option); with a level shift, the returned orbital energies are unshifted.
   Built: `Damping`, `LevelShift`, `Active::{Always, Iterations, CommutatorAbove}`,
   `Orbitals::remove_level_shift`. Verification in `qc_hartree_fock.md`. Finding: they don't rescue
   N2 at 4.0 bohr from the core guess with aufbau (todo: half-filled π pair). (done: 36f0f5d)

### M6 Input, output, CLI — agreed (2026-12-21)
Scope: `qc_cli run <input> [-o <output>] [--force]` (RHF single point), `check` (validate, print
resolved input and basis summary), `schema --out <dir>` (input and output schemas). Not in M6:
scans and density guesses from files (M7), UHF/ROHF (M8), coefficients/Molden (F25), explicit
symmetry planes in the input (M7).

Decided (author, 2026-12-21):
- Input sections `molecule` (with `charge`, `multiplicity`), `basis`, `symmetry` (`"detect"` |
  `"none"`), `memory`, `integrals` (`schwarz_threshold`), `method` (a string in the input, an enum
  tagged by `method` in Rust, flattened into the top level), per-method sections (`scf`, holding
  also `overlap_threshold`), `output`.
- The input has sensible defaults, convergence thresholds included (1e-10, 1e-7, 100); the
  resolved input in the output records them. Overlap-drop (1e-8) and Schwarz (1e-12) thresholds
  are optional entries with these defaults.
- Enums with data get flat input forms: occupation a map of counts per species (absent =
  aufbau); damping/level-shift `active` as optional `until_iteration` / `while_commutator_above`,
  at most one given (checked when resolving), none = always.
- `memory` (the limit of the calculation's `qc_utils::memory::MemoryBudget`, author 2026-12-15) as
  `[8, "GiB"]`, binary units only (`B`, `KiB`, `MiB`, `GiB`, `TiB`; `GB` is an error suggesting
  `GiB`); default half of total physical memory, `sysinfo` agreed for it.
- Progress through the `log` facade in library crates (`rhf` logs iterations at debug level), a
  small own stderr logger in `qc_cli` with `-v`/`-q`. Start time as ISO 8601 with `jiff`. An
  existing output file is not overwritten without `--force`. Git hash from a `build.rs`.
- Dependencies agreed: `clap`, `sysinfo`, `toml` (D18), `anyhow` (`qc_cli`), `log`, `jiff`.
- The method and its section are tied in the schema as in `coupled_chan_rs`
  (`cc_calculations/src/problem.rs`: `allOf` of `if {tag: const} then {section: schema}`, the
  chosen section validated on its own so errors keep their path), so editors know the valid
  combinations.
- Output and CLI: D19, D20. Output content: a struct of switches with defaults (`output: {
  history: true }`), no flags crate. On by default: `system`, `orbitals`,
  `occupation_per_symmetry`, `timings`; off: `energy_components`, `history`. Always: `status`,
  `program`, `run`, `units`, resolved `input`, total/electronic energy, convergence diagnostics,
  `warnings`. No `basis list` subcommand; `check` prints the basis summary. `status`:
  `converged` | `not_converged` | `failed` (with diagnostics or the error; input null when it
  couldn't be parsed).
- Claude's choices: input types in each crate's `input` module (`ScfInput` in `qc_scf`,
  `SymmetryInput` in `qc_symmetry`; `MemoryInput` in `qc_utils` with feature `input`); the `if/then` transform as a
  `#[schemars(transform = …)]` helper in `qc_utils::input`; top level with
  `unevaluatedProperties: false` (flatten rules out `deny_unknown_fields`); `RhfResult` records
  the iteration history; energy components computed in `qc_calculation`.

Verification: H2O and N2 cc-pVDZ from input files vs. the PySCF references (1e-9 Eₕ); the
resolved input re-run gives a bit-identical energy; error paths (`scf.convergence.energy`, unknown
keys, method/section mismatch, every memory error); output validates against its schema with
switches on and off; `max_iterations: 2` writes `not_converged`; CLI tests via
`CARGO_BIN_EXE_qc_cli`.

1. [x] Library input sections: `ScfInput` (defaults, flat occupation/damping/level shift),
   `SymmetryInput`, `MemoryInput`, `if/then` schema helper in `qc_utils::input`.
   Deviations: input modules are unconditional like those of `qc_molecule`/`qc_basis` (no feature);
   `acceleration: "diis" | "none"` with a separate `diis_history` (flat, instead of `{ diis: {
   history } }`); occupation keys parsed by a new `FromStr` for `SymmetryLabel` (exact inverse of
   `Display`); fields of other variants get `false` schemas in `then`, since a failed `then`
   otherwise drew a second, misleading `unevaluatedProperties` error.
   After review (author, 2026-12-21): energies as `unit_systems` `Scalar<Energy>` (`[1e-10,
   "Hartree"]`, any energy unit), with sign bounds from `qc_utils::input::positive_quantity`;
   ASCII aliases for symmetry labels (`sigma_g`, `pi_u`, `a'`, `a''`). (done: 5d1bdd0)
2. [x] `qc_calculation` input: `CalculationInput`, `resolve()` → `ResolvedInput` (memory default
   from `sysinfo`), check with the basis summary.
   Decided (author, 2026-12-21): file paths (`xyz_file`, basis `file`) stay as written in the
   resolved input, each with its SHA-256 beside it (`xyz_file_sha256`, `file_sha256`; a given hash
   that doesn't match is an error); the summary for `check` is serialisable and reused by the
   `system` output: basis name/version, function type, per element `(9s4p1d) → [3s2p1d]`,
   functions per atom and total, α/β electrons, point group, functions and orbitals per block.
   API as proposed: `CalculationInput::resolve(self, base_dir) -> ResolvedInput`.
   Claude's choices: `IntegralsInput` in `qc_calculation`; `output` section in M6.3;
   `symmetry: "detect"` kept as written; no physical memory from `sysinfo` = error.
   Deviations: `summary()` returns `Result` (the overlap diagonalisation can fail) and the type is
   `SystemSummary` (it holds electrons and symmetry too); extra accessor `basis_set()`;
   `Symmetry::point_group()` added to `qc_symmetry`; hashing in `qc_utils` feature `file-hash`
   (`sha2`), checked by `to_molecule`/`to_basis_set` themselves. (done: ee84fda)
3. [x] `qc_calculation` run and output: output types, switches, `RhfResult` history, energy
   components, status on failure, output schema.
   Claude's choices: `ResolvedInput::run` never fails (errors are in the output); no `energy` unless
   converged; `program`/`run` metadata passed in by the caller; `history` also in
   `HartreeFockError::NotConverged`; `serde_json` feature `float_roundtrip`; warnings for dropped
   functions and half-filled pairs. Logging of iterations stays in increment 4. (done: f4820d4)
4. [x] `qc_cli`: `clap`, file formats by extension, `run`/`check`/`schema`, default output path,
   `--force`, logging, metadata (`build.rs` git hash, `jiff` start time).
   Claude's choices: default output `<stem>.out.json`; output file created before the run; exit status
   1 also for `not_converged`; `check` prints JSON; commit marked `-modified`; optional `$schema` entry
   in `CalculationInput` (D18 needs it, unknown keys are errors); `error_text` public in
   `qc_calculation`; parts of a run logged at info level there. The sibling's CLI wasn't consulted
   (access was blocked). (done: afc5c44)

### M7 PES scans — agreed (2026-12-23), decisions in D24
Goal: `qc_cli run` on an input with a `scan` section (instead of the atoms in `molecule`) computes RHF
energies on a grid of geometries, restartable, shared by several processes. Not in M7: UHF (M8),
counterpoise (M13).
1. [x] Crate `qc_scan`: `Grid`, `GridInput` (`cartesian`, `line`, `sum`, `linear`, `log`, `points`,
   `gauss_legendre`, `gauss_legendre_cos`). (done: 1b18dc7)
2. [x] Diatomic and Jacobi geometries, isotope masses (centre of mass), the plane passed explicitly.
   (done: d34c373) For increment 4: the resolved input should record the default
   `diatom_masses`.
3. [x] Formulas of named variables (own small parser) and geometry lists (multi-frame `.xyz`).
   (done: a37bcf6) For increment 4: fill in `xyz_file_sha256` when resolving. For
   increment 5: a point of a geometry list is identified by its number, so the file hash must match.
   Added on request (author, 2026-12-23): `symmetry: { plane: "xz" }` (`xy`, `xz`, `yz`), so that formula and
   geometry-list scans keep their labels; also for single points (done: 7434864). For increment 4: with
   `detect`, a Jacobi scan uses its own plane; keeping the previous occupation needs equal labels.
4. [x] Running consecutive points with density continuation: `ResolvedCalculation::{SinglePoint, Scan}`,
   `ResolvedScan::run(points, …, finished)`. Verified: H2, He–H2 vs. PySCF, `θ` vs. `180° − θ`. (done: d337fbf)
   For increment 5: `qc_cli run` refuses scans until then (`check` accepts them); a restart needs the densities,
   atoms and occupations of `ConvergedPoints` (private in `qc_calculation::scan`); weights of quadrature
   nodes are not in the output of a point.
5. a. [x] Results directory, `-i`, claiming of points, restart (author agreed 2026-12-23). (done: 75b06f9)
   Directory `<stem>.scan/`: `input.json`, `points/0001.json`, `densities/0001.safetensors` (binary, the author asked for
   a fitting type), `locks/`. A claim is a `File::try_lock` on a file per point (released when a process dies; without
   working locks only double work). Finished points are skipped, failed ones too without `--retry-failed`; `--force`
   recomputes. The input must agree except for `memory`, `output` and SCF settings that only help convergence.
   A process without a converged point starts from the closest saved one. Added to the agreed design: points
   finished elsewhere are passed to the runner in order, so a continued scan starts its points as an uninterrupted one.
   b. [x] `qc_cli collect <dir>` (author agreed 2026-12-23). (done: ad0396c) On a grid that is a full product:
   `surface.json` (axes with weights, energies as an array, null and a `missing` list for gaps) and `surface.csv` (one
   variable, by default `theta`, across the columns). Flat `points.csv` only for grids that aren't a product, a
   single variable, no `theta`, or `--flat`. A failed point leaves a gap; nothing is interpolated. Total energies
   only; interaction energies are M13. Possible later: a smoothness check for points in another state.

After M7 (moved from M5, 2026-12-16): Mulliken/Löwdin charges and dipole moment (F5, F12).

### M8 UHF / ROHF
1. UHF. Verification: H atom (exact −0.5 Eₕ basis limit), O2 triplet, CH2 vs. PySCF, `⟨S²⟩`.
2. ROHF (D9).
3. Stability analysis (F11; moved from M5, 2026-12-16).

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

### D22 Reuse from `coupled_chan_rs` — partly decided (2026-12-14)
Decided: `assert_approx_eq!` copied into `qc_utils`; `unit_systems` as a pinned git dependency
(D6). Open: `cc_matrix_utils` (allocation-free faer routines). Options: path/git dependency
(single source, but couples the projects' versions), copy (independent, but duplicated
maintenance), or extract into a shared crate both use (cleanest long term, more work now). With
D26, faer-based helpers would now go into `qc_matrix`.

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
| F5 | Multipole integrals | Dipole moments, properties | recommended | open |
| F6 | RHF | Closed-shell reference | core | done (M4), convergence aids in M5 |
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
| F18 | Point-group symmetry | State labels, state-selected PES, speed | core | agreed: labels and occupations in M5, speed-up and general groups later (D13) |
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
