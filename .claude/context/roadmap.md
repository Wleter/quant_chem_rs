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

M0–M8 and M10 are done, M11 is in progress; the others are proposals, refined in each milestone's design step.
Increment size: about 400 changed lines of non-test code as a guide (see the skill).

### M0 Workspace infrastructure — done in substance (2026-12-15)
Done inside M1/M2 when first needed: crate skeletons (D23), `.cargo/config.toml` and the
`release-lto` profile (D25, 2c6308c), `assert_approx_eq!` in `qc_utils` and the `criterion`
harness (D22, 7c45e56), constants via `unit_systems` and element data in `qc_molecule` (D6,
e05aebe), `thiserror` error enums per library crate (D21). Isotope masses came with M7.2. Still open:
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
Delivered: packed `EriTensor` with Schwarz screening and `MemoryBudget`, fast kernel with shell pairs, general contractions,
primitive cutoff and batches, tested against a simple reference kernel; matrices moved to `qc_matrix` (D26); J/K trait and
in-core J/K. (H2O)3 cc-pVDZ with default τ 76 ms (PySCF 126). Numbers and pitfalls in `qc_integral.md`, `qc_jk.md`.
- Accuracy check (ea645e5): deviations from PySCF were PySCF's. V and single ERI elements are tested against mpmath values with
  a method independent of our recurrences (author, 2026-12-16); PySCF stays the reference elsewhere.
- Screening is tested on a distant water dimer, because H2O cc-pVDZ has no quartet below 1e-3.

### M4 Minimal RHF — done (agreed 2026-12-16, done a309e41)
`Orthogonalization` (D10), `Density`, `ScfSystem`, RHF iterations. `Convergence` has no `Default` in Rust (author).
Finding: the BSE file's STO-3G has more digits than the copy behind Crawford's published water energy, which
shifts it by 2.6e-8 Eₕ; PySCF on the same data agrees with us.

### M5 Robust SCF — done (agreed 2026-12-16, done 36f0f5d, closed by the author 2026-12-23)
DIIS, SAP guess, orbital symmetry (`qc_symmetry`, linear and planar), occupations per symmetry, damping and level
shift. Refactoring R1–R5 in between gave the crates `qc_shell`, `qc_operator`, `qc_jk`, `qc_iteration`,
`qc_hartree_fock`. Kept for later: `Diis` stays matrix-only until CCSD needs more; two-electron integrals in the
style of R2: F34, F35; MOM: F36.
- N2 at 4.0 bohr from the core guess ends in another state than from SAP; damping and level shift don't help there.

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
- Possible later (author): dipole about the centre of mass (`qc_molecule` has isotope masses since M7.2).

### M8 UHF / ROHF, stability analysis — done (agreed 2026-12-23/24, done 061687c)
Conventions are in `workspace.md`, pitfalls and accuracy in `qc_hartree_fock.md`, reference energies in the
`reference_values.rs` files written by `uhf.py`, `rohf.py` and `stability.py`. Reasons and rejected alternatives (author):
- **UHF:** Pople–Nesbet (Szabo–Ostlund 3.8), DIIS with common coefficients for both spins. Atomic spin populations left out.
- **Π states of linear molecules** use only a plane as symmetry: the density of a half-filled `Λ > 0` pair couples σ and δ, which
  the blocks ignore (CH 2.1 mEₕ too high, OH and NO not converged). Rejected: convergence only within blocks, averaging over the pair.
- **Broken-symmetry singlets** come from the stability analysis, not from a mixing option.
- **Stability (F11):** complex and GHF solutions left out. Default `"none"`, since the check may cost as much as the SCF. Every
  symmetry class is searched: PySCF 2.15.1 `stability()` calls stretched H2 stable, although its full Hessian has a negative
  eigenvalue. Rejected: lowering the symmetry automatically (labels would change within a scan), a failed SCF after a rotation
  counting as `failed` (gap in a scan).
- **ROHF (F8):** high spin only, open-shell singlets left out. Effective Fock matrix of Roothaan (Rev. Mod. Phys. 32, 179 (1960)) with
  `F^c = (F^α + F^β)/2` in the diagonal blocks (Guest–Saunders, as PySCF); energies of open orbitals are then no ionisation energies
  (todo). Rejected: `F^α` for open and virtual (Davidson; OH and CN didn't converge), Roothaan's original coefficients.
- **ROHF stability** only against ROHF determinants, for singlets too. Following ends in a minimum, not necessarily the lowest:
  O2 at 4.0 bohr reaches −149.3997 Eₕ, a solution at −149.4639 exists. Scanning outwards with the previous density stays on the
  unstable solution (−149.2150).
- `⟨S²⟩` and stability in the tables of `collect`: todo, possible.

### F19 Compressed electron-repulsion integrals — done 07c8800 (closed by the author 2026-12-26); D28, D29, D30
- `qc_integral::EriFactors` (one type, a constructor per method: Cholesky 16afd93, density fitting c8f3907), `BasisSet::autoaux` (4b604b8),
  `qc_jk::FactorizedJk` (1cd1005), input entries `integrals` (7503a62), He–H2 comparison `example_analysis/he_h2_integrals.py` (07c8800).
- Deviations: commutator within symmetry blocks, so that Cholesky converges with symmetry (option A, fallback B in `qc_hartree_fock.md`);
  matrix operations on one thread (f2b7646).
- Result (`qc_jk.md`): AutoAux and Cholesky are accurate enough for the He–H2 tail, def2-universal-JKFIT is not.
- Left out: direct SCF, parallelism (D15), use of the vectors in MP2/CC (from M10). Not tested: stability analysis with Cholesky integrals.

### F20 Effective core potentials — done 2026-12-27; D31, D32, D33, D34
Started before M9 and M10 (author, 2026-12-26). An ECP replaces the core electrons of a heavy atom by
`U(r) = U_L(r) + Σ_{l<L} Σ_m |lm⟩ (U_l(r) − U_L(r)) ⟨lm|`, a local part and semi-local ones that act on one `l` around the atom, each a sum
of `c r^{n−2} exp(−ζ r²)` (BSE: `r_exponents` = `n`, the entry with the largest `l` is the local part, the others already hold the difference).
- **Scope:** scalar ECPs in RHF/UHF/ROHF, scans and properties. Left out: spin-orbit parts (the BSE JSON has none; F32), core-polarisation
  potentials (wanted with large cores, e.g. one-electron Rb; would be a feature of their own), gradients.
- **Data facts (BSE 0.12, surveyed 2026-12-26):** only `scalar_ecp`; semi-local up to `l = 4`. Nine families checked further: core counts even. def2: `n = 2`. dhf, cc-pVnZ-PP:
  `n = 2, 4`, zero local part. Stuttgart RSC/RLC: `n = 2`, zero local part. LANL2DZ, SBKJC, CRENBL: also `n = 0, 1`, in the local part too.
- **Placement:** new crate `qc_core_potential` (type `CorePotential` and its integrals; needs `qc_shell`, `qc_matrix`, `qc_integral`), read by
  `qc_basis` (`BasisSet::core_potential(element)`), an `Operator` in `qc_operator`, a further argument of `ScfSystem::new`. Output: energy component
  `core_potential` beside `nuclear_attraction`.
- **Verification:** matrices vs. PySCF `ECPscalar` (local and semi-local parts separately: `type1_by_shell`, `type2_by_shell`), sampled elements vs. mpmath,
  because PySCF is itself a quadrature; rotation and translation invariance. RHF def2-SVP, PySCF 2.15.1, bohr: HI (3.04) −297.2315333600 Eₕ, Sr
  −30.3387820937, RbHe⁺ (6.0) −26.5183174802, Rb2 (8.0) −47.5981245170; UHF Rb −23.8023740174.
- **Performance:** not a hot spot (once per geometry; PySCF 57 ms for Rb2, N = 48), but it is repeated at each scan point. Benchmark: Rb2 def2-SVP.
- **Increments:**
  1. [x] Data: `CorePotential`, read from BSE files and inline elements; core electrons in `Molecule` (D32). (done: e682dfa) 
  2. [x] Semi-local integrals (D31): `CorePotential::semilocal_matrix`. (done: 1aa4f0a)
  3. [x] Local part with `n = 2`: `CorePotential::local_matrix`, overlaps of three Gaussians. Other `n` are the error `UnsupportedLocalPower` until increment 6. (done: ae2d040)
  4. [x] SCF with ECPs (`qc_operator::CorePotentials`, argument of `ScfSystem::new`) and the SAP guess (D34): energies vs. PySCF. (done: f3ca31b)
  5. [x] Input, output, scans, dipole and charges (D33); RbHe⁺ example with counterpoise correction by ghost scans. (done: e922d0a)
  6. [x] Local part with `n = 0, 1` (LANL2DZ, SBKJC, CRENBL): analytical, Boys and Dawson-type functions. RHF RbH LANL2DZ (4.5) −24.0930402750, HI SBKJC-VDZ (3.04)
     −11.7777618606. (done: 725869f)

### M9 Performance pass for HF
1. Profiling of the RHF/UHF pipeline, parallel Fock build, benchmarks vs. PySCF timings on a
   medium molecule (e.g. ~200 basis functions). Record numbers in the crate context.

### M10 AO→MO transformation and MP2 — done 7f00da5 (agreed and closed 2026-12-27); D17, D35–D38
RHF-, UHF- and ROHF-MP2 energies for single points and scans, optional frozen core, all integral storages. Left out: gradients, MP2 densities, threads.
Same-spin and opposite-spin energies are reported separately. Comparison of speed with PySCF waits for an idle computer, as M9.
1. **Done 43b7286:** `qc_tensor::Tensor4`, `qc_orbital_integrals::transform` from the exact tensor; `qc_matrix::unpack_symmetric` shared with `FactorizedJk`.
2. **Done 992eba5:** `qc_mp2::rhf_mp2` and `uhf_mp2` from `RhfResult`, `UhfResult` and the exact tensor; ROHF is excluded by the types (D37). Verified as planned.
3. **Done b85c9bf:** Transformation from `EriFactors`; `transform`, `rhf_mp2`, `uhf_mp2` take `impl Into<EriSource>` (enum `Exact`, `Factorized`). Verified as planned.
4. **Done 550b03b:** Frozen core: `qc_orbital_integrals::FrozenCore`, both ways of D35, `"standard"` (D17), errors for a partly frozen shell and an unclear core.
   The SAP atom of this step was replaced in 4b.
4b. **Done 8c0cf80:** Core orbitals from atomic HF instead of SAP (author, 2026-12-27): `qc_hartree_fock::free_atom`, spherically averaged, configurations of Lehtola 2020.
5. **Done d636dc6:** `correlation` section (D36), output, tables of `collect`, log, `he_h2_mp2` test and example (well −9.5 cm⁻¹ at 6.5 bohr, no counterpoise
   correction). SCF convergence: the default commutator 1e-7 Eₕ gives MP2 to 1e-8 Eₕ, so it stays.
6. **Done e8457e5:** ROHF-MP2 (D37) in the libraries: `RohfResult::semicanonical`, `qc_mp2::rohf_mp2`, `Mp2Energy::singles`.
7. **Done 7f00da5:** ROHF-MP2 in the input, `correlation.singles` in the output, scan `h_h2_rohf_mp2` against PySCF, example `h_h2_mp2` (well −9.5 cm⁻¹ at 7 bohr, θ = 21.5°, no counterpoise correction; Cholesky 1e-6 vs. exact: 0.02 cm⁻¹).

### M11 CCSD — agreed 2026-12-27; D16, D39–D43
CCSD energies for RHF, UHF and ROHF references, single points and scans, frozen core, all integral storages. Left out: (T) (M12), gradients, densities,
threads, restart from the amplitudes of the previous scan point.
- **Method:** equations of Stanton, Gauss, Watts, Bartlett (<https://doi.org/10.1063/1.460620>) with the `F_ia` terms, iterated from the MP2 amplitudes with DIIS.
  Written term by term as in the paper; sums over spin run over the spin blocks of the tensors (αα, αβ, ββ; D40).
- **Placement:** new crate `qc_coupled_cluster`: `rhf_ccsd`, `uhf_ccsd`, `rohf_ccsd` as in `qc_mp2`, with `CcsdSettings`. `Diis` is generalised from `Matrix` to a
  small vector trait, so that the history of amplitudes counts against the memory budget.
- **Verification:** PySCF correlation energies, all electrons (probe 2026-12-27, tests to 1e-9): RHF H2O STO-3G −0.070680088372, cc-pVDZ −0.223910012387; UHF / ROHF
  cc-pVDZ OH −0.165512407396 / −0.169317572022, CH2 −0.114827671150 / −0.120015934360, O2 −0.351813271488 / −0.370344831243. Amplitude equations against a plain
  spin-orbital sum in the tests, for arbitrary amplitudes. H2 = full CI, first iteration = MP2, UHF = RHF for closed shells, two distant He = 2 He.
  Crawford project 5 (H2O STO-3G, −0.070680088376, `Project#05/output/h2o/STO-3G/output.txt`) is reproduced by PySCF in `ccsd.py`.
- **Increments** (Deviation: re-split because of D40, spin blocks from the start):
  1. [x] Contractions of labelled tensors as matrix products: `qc_tensor::add_contraction`, `add_permuted`. (done: 5f52ecd)
  2. [x] Crate, spin-blocked tensors, `⟨pq‖rs⟩`, amplitude equations for RHF and UHF, plain iteration. Deviation: `W_abef` is not stored, its terms are contracted one by
     one (same sums, one `V⁴` tensor per spin block less). Thresholds in `CcsdSettings` and `NotConverged` came here, because the iteration needs them. (done: 9a0e3d1)
  3. [x] Solver: DIIS for amplitudes and its history in `CcsdSettings` (D42), T₁ diagnostic (D43). For open shells `√(Σ t²/(2N))` over spin orbitals, equal to
     Lee and Taylor's for closed shells (author, 2026-12-28; ROHF: D44). (done: 25e80a0)
  4. [x] ROHF (D44), frozen core, Cholesky and fitted integrals (D45); benchmark and profile. (done: 8c0b7fc)
  5. [x] Input (`convergence`, `diis_history`, only with `"ccsd"`), output, scans, `collect`; He–H2 and H–H2 test scans against PySCF. (done: 3faf0a6)
  6. [x] Design of closed-shell spin-adapted CCSD: "Design of M11.7–M11.9" below. Agreed (D46–D50).
  7. [x] Closed-shell equations over spatial orbitals (D46), with all `(ac|bd)` stored plainly; compared with the spin-orbital code. Iterations 2.2–2.6 times faster. (done: 0547436)
  8. [x] Ladder with symmetric and antisymmetric pairs (D47); the closed-shell path of the spin-orbital code is gone (D49). Ladder 2.1–4 times faster, 0.7 instead of 2 `V⁴` numbers needed. (done: 9f31987)
  9. [x] Setup: all classes with an occupied orbital from one pass, the ladder from its own passes; stored in the order the contractions need. Buffers aren't reused, that would save
      at most 4 %. Setup 1.7–1.9 and iterations 1.4–2.1 times faster. (done: 5e64482)
  10. [x] Design of open-shell CCSD (author, 2026-12-28, instead of the ladder without `V⁴` numbers, now F38 for later). Agreed: D51–D56, numbers there.
  11. [x] One frozen core for both spins in RMP2 and ROHF-UCCSD, from the closed ROHF orbitals, both separations (D56). Reference values regenerated, projection for T₁ exact. (done: 67e5410)
      Deviation: `rohf_mp2` and `rohf_ccsd` take `RohfReference` (solution and Fock matrices), because the semi-canonical rotation comes after the core is known; 14 needs the common orbitals too.
  12. [x] Ladder over pairs for UHF and ROHF: αα and ββ antisymmetric, `(ac|bd)` for αβ stored once (D51); 1.5 instead of 3 `V⁴` numbers. Compared with the plain contraction. (done: 7d71946)
      The αβ and ββ integrals already share one `HalfTransformed`, so 13 concerns the other classes. He–H2 aug-cc-pVTZ UHF: setup 1.8, iterations 1.6 times faster; two waters 1.2 and 1.1.
  13. [x] Setup of UHF and ROHF: one `HalfTransformed` per spin for all classes except the ladder; ring terms stored as matrices over pairs. Setup 1.4–2.0, iterations 1.2–1.4 times faster. (done: 905016d)
  14. [x] RCCSD by projection on `S₊ T|0⟩ = 0` in the spin-orbital code (D52, D53), over orbitals common to both spins; the probe as reference script (D55), checked with the published energies. (done: 29b7b57)
      As `rohf_rccsd` beside `rohf_ccsd`. The projection has a closed form, the reference script (`rccsd.py`) solves it iteratively. RCCSD − ROHF-UCCSD, cc-pVDZ, all electrons: OH 0.058, CH2 0.151, O2 0.580 mEₕ.
  15. [x] `variant` in the input (D54), output, scans. (done: b4fd7f4)
      H–H2 aug-cc-pVTZ, RCCSD − ROHF-UCCSD: 0.051–0.074 mEₕ at R = 2 bohr, 0.005–0.009 at 4 (1.2–1.9 cm⁻¹).
  16. [x] RCCSD with own equations over one set of spatial orbitals (D53), compared with 14; 0.5 `V⁴` numbers. (done: 4bca9e8)
      Integrals and ladder of the closed shell reused, the spin-orbital path of 14 only as reference in the tests. Setup 2.4 times faster, iterations 1.2–1.3 (2 waters), as the ring terms are not reduced.
  Symmetry blocks (D50) are the own milestone M14 (author, 2026-12-29).

#### Design of M11.7–M11.9: closed-shell spin-adapted CCSD — agreed 2026-12-28
- **Goal:** the same energies and T₁ as now for RHF, faster and with a quarter of the memory. No new input entry, no change of the output or of `rhf_ccsd`'s signature.
  Left out: UHF and ROHF (stay with the spin-orbital code), threads, (T).
- **Idea:** in a closed shell the amplitudes `t_ij^ab` of the αβ block determine all others, `αα = t_ij^ab − t_ij^ba`. Summing over spin by hand leaves one tensor over
  spatial orbitals with `t_ij^ab = t_ji^ba`. The αα block and the terms of αβ that are transposes of each other are no longer computed.
- **Where the time goes** (one thread, this machine, other load, 2026-12-28): He–H2 aug-cc-pVTZ (o = 2, V = 67), 2.0–2.3 s: 1.4 s setup with the first iteration, 0.06–0.09 s for
  each further one. PySCF: setup 0.49 s, iteration 0.10 s. So for few electrons in large basis sets the setup matters most, and there `add_permuted` (16 %) and
  products (about 35 %) of the whole program. For two waters (o = 10, V = 38) the iterations dominate (`qc_coupled_cluster.md`).
- **Prototype** (numpy, thrown away): the T₁-dressed equations of D46 A, with the terms A–E of Helgaker, Jørgensen, Olsen, section 13.7, from memory, not compared with
  the book: H2O cc-pVDZ and He–H2 cc-pVTZ agree with PySCF to 7e-13 and 7e-12 Eₕ. The ladders below agree with the plain product to 1e-13.
- **Placement:** module `closed_shell` in `qc_coupled_cluster` beside `equations`, with own integrals and amplitudes over `Tensor4`; `ccsd::solve` (iteration, DIIS, thresholds)
  becomes generic over a private trait of the two kinds of equations (`first_order_amplitudes`, `energy`, `updated`).
- **Verification:** new amplitudes for irregular ones against the spin-orbital code (1e-13), energies vs. PySCF (1e-9) as now, frozen core and vectors, H2 = full CI, memory
  budget. Benchmarks `ccsd_water` and a new one for He–H2 aug-cc-pVTZ before and after each increment.

### M12 CCSD(T)
1. Perturbative triples. Verification: H2O vs. PySCF/Crawford project 6.
2. Optimisation of the `N^7` triples loop (blocking, parallelism).

### M13 Interaction energies and basis-set limit
1. Counterpoise-corrected interaction energies from a dimer definition (ghost atoms).
2. Complete-basis-set extrapolation (two-point `X^-3` for correlation energy).
   Verification: He2 or Ar2 interaction energies vs. literature.

### M14 Symmetry for speed (F18) — agreed 2026-12-29; D57–D59
Comes before M12.
- **Goal:** the same energies with less time and memory for linear and planar molecules, with the symmetry the SCF already uses. No new input entry (`symmetry: "none"` gives one block, by the
  same code). Left out: general groups (todo), MP2, (T).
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
  4. [ ] J/K from these blocks, so that the SCF doesn't need the plain tensor.
  5. [ ] Transformation to orbitals in blocks.
  6. [ ] Closed-shell CCSD with its ladder. Store `vvov` also or only as `(d|akc)` for the sums with `t_i^d`.
  7. [ ] Cholesky and fitted vectors in blocks: transformation and J/K.
  8. [ ] RCCSD.
  9. [ ] UHF and ROHF-UCCSD.
  10. [ ] Only symmetry-unique shell quartets for molecules with g/u.

### Later (not planned yet, see feature catalogue)
Open-shell CCSD(T), analytic gradients and geometry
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
Inside CC: D39.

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
Superposition of atomic potentials (SAP) by default, in PES scans the previous point's density. SAP replaces `−Z/r` by the
screened potential `−Z_eff(r)/r` of the free atom, so the first orbitals of heavy atoms aren't too low and tight as from the
core guess. It needs one diagonalisation and no two-electron integrals. It doesn't change the energy of a given state, but can
decide which state is found.

Data (author, 2026-12-16/17): fits of numerical atomic calculations (Lehtola, Visscher, Engel,
<https://doi.org/10.1063/5.0004046>), independent of basis set and molecule. `sap_helfem_large` (default) and
`sap_grasp_large` (relativistic, for D27) are bundled in `crates/qc_scf/data/sap/`, an exception to D5: a fixed table,
not a choice that affects results. The BSD-3-Clause licence text must accompany distributed binaries.

### D12 SCF convergence acceleration — decided (2026-12-16)
DIIS first, then damping and level shifting. EDIIS/ADIIS and second-order SCF only if needed.

### D13 Point-group symmetry — decided (2026-12-16, design 2026-12-18)
Needed because the author wants to follow specific electronic states along a PEC. Implementation in `qc_symmetry.md`.
- **Extent:** orbitals only for now (blocks, labels, chosen occupations). Using symmetry for speed (integrals,
  transformation, CC amplitudes) is a high-priority todo entry.
- **Groups:** all linear (D∞h, C∞v, atoms) and planar (Cs) molecules. General groups (D2h subgroups) are a todo entry; alone they
  don't suffice for diatomics, because σ_g and one δ_g component are both A_g in D2h.
- **Labels** are an own type, because spin-orbit coupling (D27) replaces `Λ`, `S` by `Ω`. Along an atom + diatom scan they stay
  `A′`/`A″`, also at collinear and T-shaped points, so that points are comparable.
- **Frame:** the user's is kept. Rejected: reorienting as PySCF (frame differs from the input).
- **Explicit:** `Symmetry::detect` or `Symmetry::None`, a lower symmetry may be passed on purpose; input default: detect.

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

### D14 Tensor storage for post-HF — decided (2026-12-26)
Own thin dense tensor type over `Vec<f64>` with explicit index layouts, contractions mapped to matrix products of `qc_matrix`. Full control of layout, no
second array library. Rejected: `ndarray`, a tensor-contraction crate. Its design should allow symmetry blocks (todo, high priority).

### D15 Parallelism — shared memory decided (2026-12-27), distributed and GPU open
Author direction (2026-12-27): fine-grained control over the level at which threads work. The levels:
1. **Points of a scan**, everything inside serial. The way to go for small problems.
2. **Tasks within a point**: batches of the exchange build, shell quartets, one accumulator per thread, serial products inside.
3. **Inside matrix operations** (products, eigensolver). 2 or 3 are probably right for very large problems.

Decided (author, 2026-12-27):
- **Choice of the level:** an explicit input entry, with the default `"auto"` that picks from the problem size.
- **Levels can be combined** by splitting the threads (e.g. 3 points × 2 threads each), for scans without the memory for one point per core.
  Thread counts are therefore passed down through the crates.
- **Library:** `rayon`, behind a small own type, so that it can be replaced (e.g. by teams that the caller owns and splits, as in `threadteam`, which
  colmat uses, see D26). No public API names `rayon`.

To settle in the design: names of the input entries, the rule of `"auto"`, the default number of threads, and the crate of the own type.

Measured 2026-12-27 (i7-9750H, 6 cores / 12 hardware threads, faer 0.24.4, colmat 0.37.1, single runs of a synthetic benchmark outside the workspace), speed-up over serial faer:
- Ceiling, independent serial tasks (level 1): 3.5–3.75 with 6 threads, 4.0 with 12.
- Exchange from vectors, 6 threads, N = 24 / 50 / 100 / 200: level 2 1.9 / 2.1–2.7 / 2.6–2.9 / 2.0–2.4; level 3 with faer 0.38 / 0.63 / 1.26 / 1.51.
- Square products gain from about N = 64–96, 3.2–4.7 with 6 threads from N = 192. 12 threads were usually slower than 6 at levels 2 and 3.
- faer's eigensolver gains little: at most 1.27 at N = 200, 1.78 at N = 600.
- Why faer is slow on small matrices: products use all requested threads from `m·n·k ≥ 32³` (1.6 µs of serial work), and starting them for each
  product costs 5 µs (6 threads) to 17 µs (12, from outside the pool). So level 3 needs our own size limit in `qc_matrix`.
- Risk of level 3: open report of silently wrong elements in faer's parallel products at n = 5018 (<https://github.com/sarah-quinones/faer-rs/issues/273>),
  serial ones not affected. Not reproduced in 14,700 random shapes up to 400 and 30 up to 3000; n ≈ 5000 not tried. Check large products before relying on it.

Author direction (2026-12-15): parallel shared-memory and distributed CPU calculations as well
as GPU acceleration are wanted eventually, so distributed memory is in scope. Dense linear
algebra already goes through `qc_matrix` (D26); how distributed/GPU matrices fit in is in the
todo list. The MPI library and the GPU API are still open.

### D16 Coupled-cluster formulation — decided (2026-12-26)
All of them, in this order: spin-orbital CCSD (<https://doi.org/10.1063/1.460620>; any reference, simplest, stays the correctness reference), closed-shell
spin-adapted CCSD (fast path), then open-shell UHF-CCSD(T) and RHF-based RCCSD(T) (<https://doi.org/10.1063/1.465990>).
Spin blocks from the start (D40), so the first code already covers open shells.

### D17 Frozen core — decided (2026-12-27)
Core orbitals can be left out of the correlation treatment (MP2, CC).
- **Default:** nothing frozen; the log states how many core orbitals are correlated.
- **Input:** `frozen_core: "none"`, `"standard"` or orbitals per atom of each element, `{ Rb: 4, He: 0 }`. Orbitals are picked by the atom they belong to,
  not by energy: in RbHe⁺ He 1s (−1.09 Eₕ) lies below Rb 4p (−1.01). A list of orbital indices can be added later.
- **`"standard"`:** the previous noble gas, but alkali and alkaline-earth atoms keep their outer s and p shells correlated: Li none, Na 1s, Rb with the def2 ECP
  none. Electrons replaced by an ECP count as frozen.
- **Reasons (PySCF CCSD(T)):** RbHe⁺ at 6 bohr, def2-TZVPPD: correlation part of the interaction −51 cm⁻¹, with Rb 4s4p frozen +145. Li2, E(7) − E(5.05): cc-pVTZ
  3331 (frozen 1s 3136), cc-pCVTZ 3292 (3160) cm⁻¹: cc-pVXZ isn't made for core correlation. Options in `roadmap_archive.md`.

### D18 Input file format — decided (2026-12-14)
As `coupled_chan_cli`: JSON5 main format, TOML, JSON and JSONC also accepted (by file
extension). JSON Schemas generated with `schemars`, referenced by `$schema` for editor
validation and completion. Physical values with explicit `unit_systems` units (`[value,
"unit"]`, one `unit` field for a geometry). Examples in `coupled_chan_rs/inputs/`, parsing in
`coupled_chan_rs/crates/coupled_chan_cli/src/problem.rs`.

### D19 Output formats — decided (2026-12-21, scans with D24 2026-12-23)
Single points: one JSON file at a path given on the command line (default next to the input),
with a generated JSON Schema. Values in atomic units, declared once in a top-level `units` entry.
Written also when the run fails (`status`, diagnostics), as PES scans need it. Content selected
by flags with defaults, overridable in the input. Large arrays (coefficients, densities) and
Molden export (F25) later. Human-readable log on stderr only, `-v`/`-q` levels. Scans: a directory with
one JSON file per point and tables by `collect` (D24).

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

### D23 Crate layout — partly decided (2026-12-14 to 2026-12-23)
Decided: prefix `qc_`; every crate has one precise intent (author, 2026-12-18). The existing crates are
listed in `workspace.md`.
M10 (2026-12-27): `qc_tensor`, `qc_orbital_integrals` (transformation, frozen core), `qc_mp2`; coupled cluster gets its own crate. Open: a home for
interaction energies (M13). Alternative: fewer, larger crates (simpler at the start, longer compile times later).

### D24 PES scan specification — decided (2026-12-23)
Conventions in `workspace.md`, details in `qc_scan.md`, `qc_calculation.md` and `qc_cli.md`. Reasons and choices (author):
- **Grid:** a tree of combinations as in `coupled_chan_rs`, with quadrature from `gauss-quad`; each variable keeps its own weight.
- **Coordinates:** `diatomic`, `jacobi` (its convention must be written in the schema), formulas of named variables, lists of
  geometries. No Z-matrix.
- **Several processes** share one input, also array jobs with one point each, so points are selected by index (`-i 1-5`).
- **Start:** `"previous_point"` (default) or `"independent"` (SAP). Occupation: lowest orbitals by default, optionally the previous
  point's. Failed points are recorded and the scan goes on.
- **Which previous point:** the last converged one, or the first of the current line if the atoms moved less from there. Reason,
  measured at 7434864: O + H2 (`r` = 2, `θ` = 90°, `R` = 4 bohr) ends at −75.7608 Eₕ from a near point or SAP, but at −75.7340, a higher
  solution, from the density at `R` = 10. No start always finds the lowest; trying two and keeping the lower is a possible later option.
- **Output:** JSON per point; `collect` writes `surface.json` and `surface.csv` for a complete grid, otherwise `points.csv`.

### D25 Build profile and CPU targeting — decided (2026-12-15)
Dev profile with `debug = "line-tables-only"` (author, 2026-12-28): line numbers in backtraces, a fresh build of all tests takes 3.6 instead of 8.3 GB. `CARGO_PROFILE_DEV_DEBUG=true` for a debugger.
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

Other possible backends (colmat added by the author, 2026-12-27); none is planned, and changing would touch only `qc_matrix`:
- **colmat** (<https://github.com/tensor4all/colmat-rs>, derived from faer): the caller owns a thread team and passes it to each operation, which
  picks a width that pays off. Measured with 0.37.1 (conditions as in D15) against serial faer: eigensolver 1.27 / 1.42 / 1.57 on one thread at N = 72 / 100 / 200,
  2.16 with 6 threads at N = 200 and 3.20 at N = 600; products about equal. − First published 2026-11, API still changing; threading needs `rayon` and
  `threadteam`; a team per call costs about 160 µs, so it has to be kept. Not tried with our tests or a full SCF.
- **nalgebra**, **ndarray**: not evaluated as a backend. `ndarray` is rejected as tensor storage (D14).

### D28 Compression of the ERIs — decided (2026-12-26)
All three below, selectable by the user (author); order: A, then B and C, then the J/K builder, then input and output.
Both write `(ij|kl) ≈ Σ_P L_ij,P L_kl,P` with `M` vectors instead of the `N⁴/8` tensor. `M` is a few `N`, so memory is `M N²/2`.
- **A. Cholesky:** the vectors are picked from the products `φ_i φ_j` themselves until every remaining diagonal `(ij|ij)` is below a
  threshold (Beebe, Linderberg, <https://doi.org/10.1002/qua.560120408>; Koch et al., <https://doi.org/10.1063/1.1578621>).
  + One number controls the error; any element and basis; no second basis set; existing kernel; vectors can serve MP2 and CC.
  − More vectors than fitting; the chosen products change with the geometry, so curves are smooth only to about the error.
- **B. Density fitting (RI-JK):** products expanded in an auxiliary basis from a file. + Fewest integrals, standard, smooth along a PES.
  − Error fixed by the auxiliary basis; other sets needed for MP2/CC; sets missing for some elements (cc-pvtz-jkfit in PySCF has
  no He, Li); new three-centre integrals.
- **C. Density fitting with a generated auxiliary basis** (AutoAux): as B, any element, generation rules to implement.

RHF errors against exact integrals, PySCF, 2026-12-26 (µEₕ; "difference" is the error of `E(R) − E(far)`; 1 µEₕ = 0.22 cm⁻¹):

| System, aug-cc-pVTZ | Method | M | total | difference |
|---|---|---|---|---|
| He–H2, R = 6 bohr (N = 69) | def2-universal-jkfit | 59 | −25.1 | 6.30 |
| | AutoAux | 253 | −0.019 | 0.008 |
| | Cholesky 1e-4 / 1e-5 / 1e-6 | 293 / 367 / 460 | −22.7 / −0.51 / −0.070 | −2.44 / 0.24 / −0.026 |
| Li2, R = 5.05 (N = 92) | def2-universal-jkfit | 102 | −3.9 | 8.98 |
| | AutoAux | 368 | −0.62 | 0.001 |
| | Cholesky 1e-5 / 1e-6 | 462 / 582 | 0.066 / 0.041 | 0.046 / 0.014 |

AutoAux is less accurate in cc-pVTZ (difference 2.0 for He–H2, 2.3 for He2). The HF well of He–H2 is below 1 cm⁻¹, so B is not
accurate enough for it.

### D30 Rules for the generated auxiliary basis — decided (2026-12-26): AutoAux; the others later as F37
RHF errors of fitting, PySCF, aug-cc-pVTZ, µEₕ; "difference" is the error of E(near) − E(far): linear He–H2 R = 6 / 40, Li2 R = 5.05 / 12 bohr:

| Rule | He–H2: M, total, difference | Li2: M, total, difference |
|---|---|---|
| def2-universal-jkfit (file) | 59, −25.1, 6.30 | 102, −3.9, 32.0 |
| even-tempered, β = 2 (PySCF's fallback) | 175, −0.35, 0.079 | 202, −1.0, 4.94 |
| AutoAux (PySCF's own code; the BSE one gives slightly other sizes) | 255, −0.019, 0.008 | 386, −0.62, 0.015 |
| atomic Cholesky 1e-4 / 1e-5 / 1e-7, simplified | 472 / 534 / 612, −0.42 / −0.006 / −0.000, 0.076 / 0.0006 / 0.0003 | 872 / 932 / 1156, −0.12 / −0.043 / −0.001, 0.003 / −0.005 / −0.0001 |

- **AutoAux** (Stoychev, Auer, Neese, <https://doi.org/10.1021/acs.jctc.6b01041>; its eq. 9 has a typo, `r_exp` must be squared, see BSE issue 317): chosen, `BasisSet::autoaux`.
- **Atomic Cholesky** (Lehtola, <https://doi.org/10.1021/acs.jctc.1c00607>): one threshold, many functions, `l` up to 2 l_max, eigenvalues of `(P|Q)` down to 1e-12.

### D29 Selecting compressed ERIs — decided (2026-12-26)
`integrals: { storage: "exact" | "cholesky", cholesky_threshold: 1e-6 }`, default `"exact"`. Third value `"density_fitting"` with
`auxiliary_basis: { generate: "autoaux" }` or the entries of `basis` (`file`, …); left out it is AutoAux, written into the resolved input. An entry that belongs to
another storage is an error. Rejected: no `generate` entry (the rule stays invisible, F37 needs one anyway); a word or a section (error paths get lost).

### D31 Integrals of the semi-local part of ECPs — decided (2026-12-26)
Quadrature of the radial integral for each pair of shells, refined until converged (Flores-Moreno et al., <https://doi.org/10.1002/jcc.20410>, as PySCF): published, adapts
to each pair. Rejected: one radial grid per ECP atom (tight functions of a neighbour need extra points), analytical recurrences.

### D32 Where the replaced core electrons are counted — decided (2026-12-26)
In `Molecule`: `Atom::core_electrons`, and `Atom::effective_charge` = `Z − N_core` is the only nuclear charge there is, so nothing can use the wrong one.

### D33 ECPs in the input — decided (2026-12-26)
Taken from the basis file whenever it has one, reported in log and output; inline elements take `ecp_electrons` and `ecp_potentials` in the BSE layout. An inline element that
replaces one with an ECP must state its ECP or `ecp_electrons: 0`. A separate ECP file can be added later.

### D34 Initial guess with ECPs — decided (2026-12-26)
SAP without the tightest screening charges, `N_core` in total, as those of the core. A heuristic of ours without a citation: in a PySCF probe (RHF def2-SVP) 5–13
iterations against 6–13 from the core guess, poorer start for AgH and AuH. Rejected: core Hamiltonian, SAD (needs an atomic SCF).

### D35 Separating the frozen core — decided (author, 2026-12-27)
The core of an atom is spanned by the lowest orbitals of the free atom; both ways are options (input names chosen by the author, 2026-12-27):
- **`"canonical"`: whole canonical orbitals (default)** with the largest weight in that space. Same numbers as other programs. Meaningless where core and valence orbitals mix.
- **`"rotated"`:** the occupied orbitals are rotated so that the core separates, then the Fock matrix is diagonalised in the rest. Smooth where they mix.

PySCF probe, RbHe⁺ (Rb def2-SVPD, He def2-TZVPPD), Rb 4s4p frozen, MP2 `E₂(R) − E₂(20)` in cm⁻¹, nothing frozen / whole / rotated: 3 bohr −1307 / 3312 / 352;
5 bohr −270 / 510 / 1.2; 8 bohr −16 / 0.6 / −4.2. He 1s and Rb 4p mix (weights 0.62 and 0.39 at 3 bohr). In H2O, N2, Li2, HCl (cc-pVTZ) with their usual cores the
weights are above 0.9999 and the two ways differ by 0.6–3.1 cm⁻¹ in the total energy.
Whole orbitals are the default because the `"standard"` cores don't mix and the numbers agree with other programs; freezing Rb 4s4p is wrong either way.
An unclear core (weights) is an error that names the rotated way. Limit (Claude, 2026-12-27): 0.005 of an orbital on the wrong side; usual cores have < 0.0002,
RbHe⁺ def2-SVP 0.0004 / 0.01 / 0.04 at 8 / 6 / 5 bohr, where whole − rotated is 4 / 93 / 396 cm⁻¹.

**Free atom:** spherically averaged HF (author, 2026-12-27), as PySCF's `atom_hf`. Rejected: SAP orbitals. Both select the same whole orbitals, but rotated energies differ
(MP2, cm⁻¹, SAP − HF): H2O 8, N2 16, CO 28, Li2 29, HI (4s4p) 130, K2 (5 per atom) 48, RbHe⁺ 11 / 1.1 / 0.2 / 0.01 at 3 / 5 / 6 / 8 bohr. Rotated − whole along the bond, HF / SAP:
N2 E(1.8) − E(3.0) −1.7 / −18; Li2 E(4) − E(7) −2.4 / 21; K2 E(6) − E(11) −0.2 / 2.4; HI E(2.6) − E(4.5) 6.9 / 7.6.

### D36 Correlation in the input — decided (2026-12-27)
A section beside the Hartree–Fock method: `method: "rhf", scf: {…}, correlation: { method: "mp2", frozen_core: "none" }`, so the SCF part stays unchanged and CCSD
fits in. Output: `energy.total` includes the correlation, with `hartree_fock` and `correlation` beside it. Rejected: `method: "mp2"` with `reference`.

### D37 MP2 for ROHF references — decided (author, 2026-12-27)
RMP2 (Knowles et al., Chem. Phys. Lett. 186, 130 (1991)): semi-canonical orbitals for each spin, pairs as UHF-MP2, plus single excitations `Σ |F_ia|² / (ε_i − ε_a)`.
In PySCF as `ROMP2`, and the orbitals are a start for open-shell CCSD. Rejected: the same without singles, a true second-order term; ZAPT2 (one set of orbitals, not in PySCF).
Probe (PySCF 2.15.1, all electrons). Total minus CCSD(T), mEₕ, UMP2 / RMP2 / without singles, cc-pVDZ: OH 16.3 / 16.1 / 18.9; CN (UHF ⟨S²⟩ 1.15) 53.4 / 23.2 / 25.8;
O2 12.9 / −1.7 / 10.4. Interaction, cm⁻¹, UMP2 / RMP2 / without singles / CCSD(T): H–H2 linear, aug-cc-pVTZ, 4.0 bohr 843 / 857 / 891 / 712, 6.5 bohr
−8.10 / −8.06 / −7.86 / −17.6; Li2 triplet, cc-pVTZ, 8.0 bohr −15.5 / −15.8 / −15.9 / −364.

### D38 Integrals for MP2 — decided (2026-12-27)
All storages, with the vectors of the SCF. Errors of the MP2 energy with exact SCF orbitals (PySCF, cm⁻¹), H2O cc-pVDZ total / He–H2 aug-cc-pVTZ E(6) − E(20 bohr):
Cholesky 1e-6 0.01 / 0.0004, Cholesky 1e-4 1.9 / 0.02, AutoAux −0.9 / −0.02, cc-pVDZ-JKFIT 6.2 / –. The documentation recommends Cholesky 1e-6 for weak
interactions and warns that JK fitting sets aren't made for MP2.
Measured with our own Cholesky vectors (2026-12-27, cm⁻¹, thresholds 1e-4 / 1e-5 / 1e-6 / 1e-7), larger than in the probe above, but the recommendation holds:
H2O cc-pVDZ, SCF with the same vectors 5.2 / 1.1 / 0.26 / 0.02, with exact SCF orbitals 3.9 / 1.0 / 0.18 / 0.01; He–H2 aug-cc-pVTZ E(6) − E(20 bohr) 0.12 / −0.08 /
0.0014 / −0.0015, the same with exact orbitals.

### D39–D43 CCSD — decided (author, 2026-12-27)
- **D39 Notation:** `⟨pq‖rs⟩ = (pr|qs) − (ps|qr)` inside `qc_coupled_cluster` only, so that the code matches the paper term by term.
- **D40 Storage:** spin blocks αα, αβ, ββ, not full spin-orbital tensors, because they are needed for open shells anyway. Three `V⁴` tensors instead of `(2V)⁴`.
- **D41 Input:** `correlation: { method: "ccsd" }` for all three references. With ROHF, α and β amplitudes are separate (ROHF-UCCSD, as PySCF); the partially spin-restricted
  RCCSD of Knowles et al. gives other energies, so the output names the variant.
- **D42 Convergence:** norm of the amplitude change 1e-7, energy change 1e-9 Eₕ, 100 iterations, DIIS history 8, overridable. Probe (PySCF, error in Eₕ at 1e-5 / 1e-6 /
  1e-7): H2O 2e-7 / 3e-9 / 6e-10, N2 at 3.0 bohr 2e-6 / 5e-8 / 3e-8, He–H2 at 6.5 bohr 2e-8 / 5e-9 / 2e-9.
- **D43 T₁ diagnostic** (Lee, Taylor): always written, no warning, since the usual limit 0.02 is a rule of thumb.
  UHF: `√(Σ t²/(2N))` over spin orbitals (author, 2026-12-28). Psi4 has no factor 1/2 there, so its UHF values are √2 larger and don't agree with RHF for closed shells.
  Test of the limit 0.02 (PySCF, 6-31G, 1s frozen, vs. full CI, 2026-12-28), T₁ / error in % of the correlation energy: RHF H2O 0.010 / 1.5, N2 0.012 / 4.0,
  HF 0.006 / 0.8, HF 1.5 rₑ 0.018 / 1.6, HF 2 rₑ 0.045 / 3.0, BeO 0.056 / 5.5; UHF OH 0.006 / 0.9, NH 0.007 / 0.9, CH2 0.006 / 1.2, BO 0.035 / 4.5, CN 0.097 / 4.9,
  CH 0.103 / 1.9, OH 1.5 rₑ 0.091 / 2.0, OH 2 rₑ 0.060 / 5.5. For UHF every value above 0.02 comes with spin contamination, and its size doesn't follow the error.

### D44 T₁ diagnostic for ROHF — decided: B (author, 2026-12-28)
- **A.** The formula of UHF. It contains the spin polarisation `t_α − t_β` of the closed shells, so harmless molecules reach the limit.
- **B.** (chosen) Psi4's, attributed to Jayatilaka and Lee (paper not checked): `½ √(Σ/N)`, `Σ` of `(t_α + t_β)²` for closed → empty, `2 t_β²` for closed → open and
  `2 t_α²` for open → empty. Equal to RHF for closed shells. Both spins must be in the same spatial orbitals, so the semi-canonical amplitudes are rotated back.
- Same test, A / B / error in %: NH 0.018 / 0.005 / 0.9, CH2 0.021 / 0.007 / 1.2, OH 0.010 / 0.006 / 0.9, CH 0.011 / 0.006 / 1.6, BO 0.036 / 0.029 / 4.4,
  CN 0.055 / 0.051 / 4.8, OH 1.5 rₑ 0.026 / 0.015 / 1.9, OH 2 rₑ 0.080 / 0.032 / 3.2.

### D45 Vectors in CCSD — decided: A (author, 2026-12-28)
- **A.** (chosen) All `⟨pq‖rs⟩` are assembled once from the vectors: equations unchanged, `2 V⁴` (RHF) or `3 V⁴` numbers as with exact integrals.
- **B.** `⟨ab‖ef⟩` from the `M` vectors in batches in every iteration: no `V⁴` in memory, but about `M V⁴` operations beside the `o² V⁴` of the ladder. To be considered in increment 6 (author).

---

### D46 Form of the closed-shell equations — decided: A (author, 2026-12-28)
- **A.** (recommended) Integrals dressed with T₁: the singles are moved from the equations into the integrals, `(pq|rs)` over orbitals changed by `t_i^a`
  (Koch et al., <https://doi.org/10.1016/0009-2614(94)00898-1>; DePrince, Sherrill, <https://doi.org/10.1021/ct400250u>). The doubles equations are then those without singles, about ten
  terms, easy to compare with the paper. With vectors only the vectors are dressed. The dressed integrals are recomputed in every iteration, except those over four empty
  orbitals, whose dressing goes into the amplitudes. (T) and properties need the undressed amplitudes, which are still there.
- **B.** Explicit terms with `t_i^a` (Scuseria, Janssen, Schaefer, <https://doi.org/10.1063/1.455269>; PySCF's form): several times more terms and intermediates to check, no dressed integrals.
  Upsides (asked by the author): the integrals never change, so they can be put in the best order once (M11.9), while A dresses `V³ o` integrals in every iteration, which costs
  less than the ring terms; intermediates can be compared one by one with PySCF; closer to the present spin-orbital code. None matters much here.
- Same energies. It commits only this module.

### D47 Integrals over four empty orbitals (the ladder `Σ_cd (ac|bd) τ_ij^cd`) — decided: B, C, D and E as options (author, 2026-12-28)
Largest tensor and, for many electrons, the largest cost. Numpy, one thread, ms per iteration, He–H2 (o 2, V 67, M 454 vectors) / two waters (o 10, V 38, M 240):

| | stored numbers | He–H2 | two waters |
|---|---|---|---|
| now: αα and αβ | `2 V⁴`, 322 / 33 MB | 50 | 24 |
| **A.** plain `(ac|bd)` | `V⁴` | 25 | 12 |
| **B.** (recommended) `(ac|bd) ± (ad|bc)` over pairs `a ≥ b`, `c ≥ d` | `V⁴/2`, 83 / 9 MB | 17 | 5 |

Second test, only `i ≥ j`, D with `b ≤ a`, random numbers, `M = 6 V`, ms per iteration (memory A / B / vectors: V = 60 104 / 54 / 5 MB, V = 100 800 / 408 / 24 MB):

| o, V | A | B | **C.** vectors, one product per pair `ij` | **D.** vectors, integrals in batches (D45 B) |
|---|---|---|---|---|
| 1, 60 | 6 | 2 | 15 | 150 |
| 2, 60 | 19 | 11 | 42 | 169 |
| 4, 60 | 21 | 11 | 153 | 195 |
| 8, 60 | 34 | 21 | 489 | 141 |
| 16, 60 | 78 | 45 | 1612 | 192 |
| 2, 100 | – | 55 | 354 | 1612 |
| 5, 100 | – | 90 | 1793 | 1618 |
| 10, 100 | – | 172 | 4466 | 1707 |

- B: `τ_ij^cd ± τ_ij^dc` don't mix, so there are two products of a quarter of the size, for `i ≥ j` only: an eighth of the operations now. Fastest per iteration everywhere, needs the
  transformation once. A has no advantage except simplicity: it is the step of M11.7 and then a reference in tests.
- C (`o² M V³`) and D (`M V⁴`) are only for memory: C below about `o = 4` to 5, D above. For `o ≤ 2` C may be equal to B in total time, since it saves the transformation (not measured).
- **E.** With exact integrals, `τ_ij` in the basis functions and one exchange matrix per pair `ij` from `EriTensor`: no `V⁴` either, the transformation is saved. Estimate from the SCF:
  some 10 ms per pair for He–H2, so competitive for `o²` up to about 10 and slow beyond. `InCoreJk` takes symmetric densities only, so K for antisymmetric ones would be needed. Not measured.

### D48 When `(ac|bd)` don't fit in memory — decided: A until C–E of D47 exist (author, 2026-12-28)
On 15 GB, D47 B reaches V ≈ 220 instead of ≈ 150 now (with scratch). He–H2 has V ≈ 136 in aug-cc-pVQZ and ≈ 238 in aug-cc-pV5Z, 13 GB with B.
- **A.** (recommended) An error, as now; C, D or E of D47 as an own increment when a calculation needs it.
- **B.** Build one of them now, chosen automatically if B doesn't fit. More code to test, needed only from quintuple zeta on.

### D49 The closed-shell path of the spin-orbital code — decided: A (author, 2026-12-28)
- **A.** (recommended) Remove it (`closed_shell` in `OrbitalCounts`). The tests compare with `uhf_ccsd` from the same orbitals, which stays an independent check.
- **B.** Keep it for tests: a second path through `spin_tensor` that no user reaches.

### D50 When symmetry blocks come — decided: A (author, 2026-12-28)
Todo of high priority (author). Zero blocks reduce memory and operations. For the ladder of atom + diatom, which has only a plane (H, He in aug-cc-pVTZ: 30 %
of the functions are A″), a factor of 2 in memory and 3 in operations (M14), much more for diatomics. It concerns transformation, tensors and both CCSD codes. CCSD with symmetry and Cholesky vectors: <https://arxiv.org/abs/2312.03375> (found, not read).
- **A.** (recommended) After M11.7–M11.9, as an own design: the closed-shell code has few contractions, so blocks are easier to add there, and M11.9 decides the storage order first.
- **B.** Before: everything is written for blocks once, but the first closed-shell energies come later and both concepts are reviewed together.

### D57 Which symmetry the blocks use — decided: A, prepared for B (author, 2026-12-29)
B is wanted later with high priority (todo list), so nothing outside the irrep type may assume the xor or that an irrep is its own inverse.
- **A.** Parities of the real orbitals: `m` odd, x or y component, g or u; a′ or a″ for a plane. 8 irreps for D∞h, 4 for C∞v, 2 for Cs. Irreps multiply by xor.
- **B.** `m` itself, with complex orbitals `e^{imφ}`; `m` adds up. Only for linear molecules, planar ones need A in any case. Integrals stay real.
  - For: smaller blocks, B against A (`m11_17/axial.py`, aug-cc-pVTZ, products only): ladder operations 1.7 (He2), 2.1 (heavy + He), 2.4 (N2) times fewer, memory 1.4, 1.7, 1.9 times less; blocks `M` and `−M`
    are related, up to 2 more. Amplitudes and later excited states carry the exact `Λ` (in A σ and one δ component share an irrep), πx = πy exactly; `Ω` with spin-orbit coupling (D27) needs `m`.
  - Against: `(pq|rs) ≠ (qp|rs)`, only `(pq|rs) = (rs|pq) = (qp|sr)` remain, so every place where the equations and the packed integrals swap one pair has to be redone. The ladder over pairs still works.
### D58 Which CCSD codes get blocks — decided: all (author, 2026-12-29)
Closed shell, RCCSD, then UHF and ROHF-UCCSD, the default for open shells. Rejected: a dense spin-orbital code as an independent check.
### D59 Where the integrals become blocks — decided: everywhere (author, 2026-12-29)
Integrals over symmetry-adapted functions, transformation in blocks, J/K in blocks and only symmetry-unique shell quartets. Rejected: only the transformation (SCF unchanged, second copy of the
integrals), or leaving out zero results of the present one (first half gains hardly anything).

### D51–D56 Open-shell CCSD (M11.10) — decided (author, 2026-12-28)
Probe 2026-12-28 (`quant_chem_rs_testing/m11_10/rccsd_probe.py`: PySCF's spin-orbital CCSD, equations and amplitudes projected on `S₊ T|0⟩ = 0`). It gives all five published
RCCSD energies of <https://arxiv.org/abs/2412.11029>, table III (BeH, BH a³Π, CH, NH, OH; cc-pVDZ, 1s frozen, 5 digits; unrestricted: four of five, BeH differs by 1 in the last digit). The paper of Knowles et al. and its erratum
(J. Chem. Phys. 112, 3106 (2000)) were not read; that their linear terms are spin-adapted is from <https://arxiv.org/abs/2109.12214>.
- RCCSD − ROHF-UCCSD, µEₕ: OH 6-31G 22, at 1.5 rₑ 129, NH 6-31G 69, O2 cc-pVDZ 580. Errors vs. full CI U / R: 865 / 887, 2551 / 2680, 646 / 715. So R is not more accurate here.
- In interaction energies, cm⁻¹: H–H2 aug-cc-pVDZ 4.0 / 6.5 bohr 2.3 / 0.017 (of 799 / −21.5), Li–He 6 / 11 bohr 0.019 / 0.0001, OH–He cc-pVDZ 5 bohr 0.04, NH–H2 6-31G 6 bohr 1.3.
  Size consistent to 4e-10 Eₕ, both (Li–He, OH–He, NH–H2).
- Ladder, numpy, one thread, ms, now / UHF over pairs / one set of orbitals: (oα, oβ, V) = (2, 1, 60) 29 / 13 / 6.5; (5, 4, 60) 66 / 31 / 13; (10, 9, 38) 29 / 12 / 6.5. Stored numbers 3 / 1.5 / 0.5 `V⁴`.

- **D51 Form of the UHF and ROHF equations** — decided: keep Stanton's equations and `SpinSum`, change ladder, storage orders and transformation. Rejected: T₁-dressed integrals like D46, same leading terms, so little
  speed expected (not measured), and the independent check of `closed_shell` would be lost. Its advantages: fewer terms, and with vectors only these are dressed.
- **D52 Which RCCSD** — decided: partially spin-restricted, Knowles, Hampel, Werner (<https://doi.org/10.1063/1.465990>): in Molpro, one set of integrals. The author finds the other two promising too: F39.
- **D53 How RCCSD is computed** — decided: projection in the spin-orbital code first (no gain in speed), then own equations over one set of spatial orbitals, tested against it.
- **D54 Input** — decided: `variant: "rohf_uccsd" | "rohf_rccsd"` beside `method: "ccsd"`, only for ROHF. The author wanted the more accurate method as default: `rohf_uccsd`.
  Errors vs. full CI relative to the minimum (OH, NH 6-31G, BeH cc-pVDZ) or to 50 bohr, cm⁻¹, U / R: OH 2.75 bohr 370 / 394, NH 2.4 bohr 103 / 112, BeH 3.2 bohr 102 / 107, 5 bohr −66 / −50;
  H–H2 aug-cc-pVDZ 4 / 6.5 / 8 bohr 24.2, 2.190, 0.626 / 26.5, 2.206, 0.626; Li–He 6 / 11 bohr 3.97, 0.212 / 3.99, 0.212. To look at again with (T).
- **D55 Reference values for RCCSD** (not in PySCF) — decided: the probe as a reference script, checked with the published energies.
- **D56 Frozen core of ROHF methods** — decided: one core for both spins, both separations applied to the closed ROHF orbitals, for RMP2, ROHF-UCCSD and RCCSD (first two done in M11.11). Before, they were
  applied to the semi-canonical orbitals of each spin, so α and β cores differed slightly. The projection for T₁ (D44) is now exact. Rejected: only for RCCSD.
  ROHF-UCCSD with the common canonical core minus before M11.11, canonical / rotated, cm⁻¹, cc-pVDZ: OH 1.2 / 1.7, CH2 2.2 / 5.7 (RCCSD − ROHF-UCCSD: 12.6 and 32.7).
  Shifts by M11.11, cm⁻¹, canonical / rotated: CCSD OH 1.23 / 0.00, CH2 2.19 / −0.04; MP2 OH 1.20 / 0.00, CH2 1.97 / −0.04, O2 3.13 / 0.00.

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
| F13 | AO→MO transformation | All correlated methods | core | done (M10.1, M10.3) |
| F14 | MP2 | Cheap correlation, sanity check for CC | recommended | done (M10): RHF, UHF and ROHF, all integral storages, frozen core |
| F15 | CCSD | Accurate correlation | core | open |
| F16 | CCSD(T) | "Gold standard" accuracy for PES | core | open |
| F17 | Open-shell CCSD(T) (UHF or RCCSD(T)) | Radicals, open-shell atom–molecule PES | CCSD: M11.11–16, (T): later | CCSD part agreed (author, 2026-12-28) |
| F18 | Point-group symmetry | State labels, state-selected PES, speed | core | labels and occupations done (M5); speed-up M14, general groups later (D13) |
| F19 | Density fitting / Cholesky ERIs | Larger systems, faster HF and MP2 | recommended | done 07c8800 |
| F20 | Effective core potentials (ECPs) | Heavy atoms (Rb, Cs, Sr, …), scalar relativity | later | done (2026-12-27) |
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
| F37 | Other rules for generated auxiliary basis sets | Fitting errors controlled by a threshold (atomic Cholesky), or fewer functions; numbers in D30 | later | noted by the author (2026-12-26), not scheduled |
| F38 | CCSD without integrals over four empty orbitals in memory | Basis sets from quintuple zeta on: ways C, D (vectors) and E (exact integrals) of D47, the best one picked by the numbers of orbitals. To ask before it: the input entry, and whether the default picks by memory and numbers of orbitals | later | wanted by the author, moved from M11.10 (2026-12-28), D47 |
| F39 | Open-shell CCSD with purer spin | Wave function closer to a spin eigenfunction than in RCCSD. Spin equations of Szalay and Gauss (correct ⟨S²⟩ within a truncated space), or fully spin-adapted (<https://arxiv.org/abs/2111.04186>; published energies for tests in its table VII, long equations, probably generated) | later | found promising by the author (2026-12-28), D52; needs an own design |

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
