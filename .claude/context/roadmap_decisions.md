# Decisions in detail

One section per decision of the table in `roadmap.md`. Read only the sections that are needed: `grep -n '^### D'`.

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

Decided (author, 2027-01-01), details in M9 of `roadmap_done.md`:
- **Input:** `parallel: { threads, points }` (D90, `points` in place of `level`), and control of threads and nodes for each stage.
- **Default:** all available threads (`available_parallelism`), also set by `--threads`. The author saw slowdowns from taking all in another project, but not on clusters. Confirmed after M9.6b showed one thread per core to be faster on the author's computer: on clusters all threads are always best.
- **Same bits** for any number of threads: a goal, not a requirement.
- **Own type:** `Threads` in `qc_parallel`, passed down as an argument.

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

### D94–D96 Several nodes — on hold (author, 2027-01-01), for F41
Measurements: F41 in `roadmap_features.md`. Before F41 starts, ask again, also which cluster and network the author uses (InfiniBand speaks for MPI). In all cases the crates see only a type of `qc_parallel` (as `Threads`), so the way can be replaced.
- **D94 Way between nodes.**
  A. Own TCP (recommended first): about 200 lines of Rust, nothing to install, the same binary everywhere. As fast as MPI on Ethernet. On InfiniBand only through its slower IP mode; needs open ports between nodes and a secret, so that no one else connects.
  B. MPI: uses the fast network of a cluster and its launcher. A C library: needed to build (crate `mpi` also needs libclang, not tried) or loaded at run time through a small C file per MPI library, as in the experiment. MPI 5 standardises the binary interface, which would
     remove that file, but the Nix build of MPICH 5.0.1 doesn't have it. Exception to "no bindings".
  C. Both behind the type: A now, B when CCSD is distributed, which moves far more data.
- **D95 Starting a run.** A. `srun qc_cli run …`, rank and nodes read from SLURM's variables (recommended, with `--nodes-file`-like options for other systems). B. `qc_cli` starts the others itself over ssh. With MPI its launcher does it.
  Scans are already shared by processes on several nodes through file locks; that stays the better way for many points.
- **D96 Which stages.** A. (T) and SCF, each only if an estimate says that it pays off (recommended). B. always when there are several nodes. C. only as given in `parallel.stages.<stage>.nodes`, for which D93 left room; also possible beside A.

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
  - With conjugated `p`, `r` the swap `(pq|rs) = (qp|rs)` is lost; without conjugation it stays (D64). Now planned as M15.
### D58 Which CCSD codes get blocks — decided: all (author, 2026-12-29)
Closed shell, RCCSD, then UHF and ROHF-UCCSD, the default for open shells. Rejected: a dense spin-orbital code as an independent check.
### D59 Where the integrals become blocks — decided: everywhere (author, 2026-12-29)
Integrals over symmetry-adapted functions, transformation in blocks, J/K in blocks and only symmetry-unique shell quartets. Rejected: only the transformation (SCF unchanged, second copy of the
integrals), or leaving out zero results of the present one (first half gains hardly anything).
### D60 MP2 and the blocks — decided: MP2 in blocks too (author, 2026-12-29)
Own increment M14.5b. Rejected: blocked transformation into the dense tensor of today's code, or MP2 from the plain `EriTensor`.
### D61 `EriTensor` and `InCoreJk` after M14 — decided: keep (author, 2026-12-29)
Independent reference in tests and for free atoms; calculations from input files don't use them any more. Rejected: remove, then a mistake common to one block and several shows only against PySCF.
### D62 Cholesky vectors in blocks — decided: decomposition per irrep of the pairs (author, 2026-12-29)
Each vector has an irrep. Errors of the integrals stay below the threshold, but energies with and without symmetry differ by about the threshold, so tests of Cholesky compare within it, not to 1e-10.
Rejected: vectors as before M14, which mix irreps, so no gain in memory. Density fitting gives the same result in blocks.
### D63 Orders of `(bd|kc)` in blocks — decided: three, unless there is a substantial downside (author, 2026-12-29)
Divided `(d|akc)` for sums with `t_i^d`, by pairs for the sum over `kd` in `F_bc`, and `cdkb` for sums over `cd`: no copies in an iteration, for `o V³` more numbers (divided by the irreps).
Over spatial orbitals the order by pairs became `bdk|c` (requested by the author, 2026-12-30): the sums over `kd` are traces of products that are needed anyway.
Report memory and time in M14.6. The alternative was without the pair order.

### D64–D67 Blocks by `m` (M15) — decided (author, 2026-12-30)
- **D64 Convention** — decided: integrals and amplitudes without complex conjugation, details in M15. Rejected: the usual form with conjugated `p` and `r`, which loses `(pq|rs) = (qp|rs)`, so packed integrals and equations would have to be redone.
- **D65 When `m` is used** — decided: always for linear symmetry, no input entry. Rejected: selectable, two paths for the same molecules.
- **D66 Open-shell Π states** — decided: an option, real πx/πy with the plane as now, or `m = ±1`. Claude had recommended only πx/πy for now. Consequences: D68.
- **D67 `±M` stored once for tensors over orbitals too** — decided: postponed until memory is an issue (author, 2026-12-31). Up to 1.6 times less memory, but every contraction changes. Integrals over functions and vectors have it from the start.

### D68 Π states with `m = ±1` — orbitals and correlated methods decided: A, general equations (author, 2026-12-30); input decided (D69–D71)
A single electron in `χ_+1` has a density with axial symmetry, so the full linear symmetry and `Λ` are kept, unlike with πx. It is another Hartree–Fock solution, whose energy can differ from that with πx.
Exchange with this electron differs between `+m` and `−m`, so `F_+m ≠ F_−m` and the orbitals `+m` and `−m` get different radial parts.
- **Decided:** different orbitals for `+m` and `−m` (the true UHF/ROHF solution), also in MP2 and CCSD. The open-shell codes are written for this general case, and where the radial parts are the same they share data, so that
  the common case gets neither slower nor larger. Rejected: the same radial parts with `F` averaged over `±m` (not the lowest energy, orbitals don't fulfil the Hartree–Fock equations).
- **How (sketch, derived by hand, not tested):** an index of a tensor is an orbital or the conjugate of one; a sum always joins the two kinds. With the same radial parts the conjugate of orbital `m` is the orbital `−m`, which is D64, and
  tensors that then agree are stored once and used under both names. Otherwise `⟨pq|rs⟩ = ⟨qp|sr⟩ = ⟨rs|pq⟩` remain (all numbers are real), and only the swap within one pair, `(pq|rs) = (qp|rs)`, is lost. Then:
  - Stanton's equations hold as published, they are for general spin orbitals. The antisymmetric pairs of the ladder and its symmetric matrices stay.
  - `(ov|ov)` and `(ov|vo)` become two different classes, `o²V²` numbers more. `(vv|ov)` and `(oo|ov)` have both orders of the first pair already. Every place that uses one class for another has to be checked.
  - Closed shells always have the same radial parts, so `closed_shell` is not affected.
  - `±M` can't be stored once for tensors over such orbitals (D67).
  - Hartree–Fock: density matrices over basis functions become Hermitian, with an antisymmetric imaginary part that enters `K` but not `J`. This concerns `Orbitals`, `Density`, `JkBuilder`, properties, stability and stored densities of
    scans, or they work in blocks of `m`, where all is real. To be designed before M15.10; possibly larger than the change in CCSD.
- **Check first:** energies with πx and `m = 1` for OH and NO, Hartree–Fock and CCSD, by a prototype with complex orbitals (PySCF's GHF/GCCSD if suitable), also as reference values.
- **D69 Input entry** — decided (2026-12-31): `symmetry: "angular_momentum"`, an error for molecules that aren't linear. Rejected: an entry in `scf`, which could contradict `symmetry`.
- **D70 Default** — decided: `"detect"` stays an error for a half-filled pair, and the error names both options. The energies differ (0.08–0.30 mEₕ with CCSD), so the choice has to be deliberate. Rejected: `m = ±1` or πx automatically.
- **D71 Occupations** — decided: `"pi+"`, `"pi-"` as keys with this option; scans take them over. Rejected: only automatic filling.
- The Hermitian matrices above aren't needed: real matrices with the blocks of `±m` in the places of the x and y functions (M15.10, `qc_jk.md`).

### D81–D84 CCSD(T) (M12) — decided (author, 2026-12-31)
- **D81 Input and output** — `method: "ccsd(t)"`, with all entries of `"ccsd"`. `energy.correlation` includes (T), `correlation.triples` is its part, so the CCSD energy can be had from the same run.
- **D82 Loop over the triples** — fixed `ijk`, all `abc` at once: scratch `~V³`, large matrix products also for few electrons in large basis sets. Fixed `abc` could be added beside it if memory gets short.
- **D83 Threads** — one thread in M12, threads come with D15. The author wants the design to make them easy to add: independent tasks, see "Prepared for threads" in M12.
- **D84 Library interface** — `rhf_ccsd_t(reference, core, eri, settings, budget) -> Result<CcsdTResult, CcsdError>`, `CcsdTResult { ccsd: CcsdResult, triples_energy }`; `uhf_…` and `rohf_…` later in the same form.

### D85–D89 Open-shell CCSD(T) (M16) — decided (author, 2026-12-31)
- **D85 (T) for ROHF** — decided: A, Watts, Gauss, Bartlett (<https://doi.org/10.1063/1.464480>, paper not read, formula from PySCF's `gccsd_t_slow`): semi-canonical orbitals per spin, `f_ia t_jk^bc` in the disconnected part. Invariant to rotations within the occupied and within the empty orbitals.
  B, CCSD-T of Deegan and Knowles (<https://doi.org/10.1016/0009-2614(94)00815-9>), a separate energy in Molpro: extends A by further fifth-order terms, also semi-canonical, also `N⁷`, differs from (T) for closed shells too (from the introduction of
  Crawford, Lee, Schaefer, <https://doi.org/10.1063/1.475081>, and search results; paper not accessible, so no formula and no reference values). Could be added after A, if the author gets the paper.
- **D86 (T) for RCCSD** — decided: A, converged RCCSD amplitudes rotated to the semi-canonical orbitals of each spin, then D85. The triples are not spin-restricted. Rejected: other definitions, such as (zT) (<https://doi.org/10.1063/1.475081>): one set of orbitals, another energy.
  This is the published RCCSD(T): size-consistency error of NH–NH (quintet, 1s frozen, 1.0362 Å), µEₕ, table I of <https://arxiv.org/abs/0909.3417> / probe: cc-pVDZ RCCSD −3.15067 / −3.15068, RCCSD(T) −0.50946 / −0.50947; aug-cc-pVDZ −4.04159 / −4.04160, 0.01944 / 0.01943.
  Without `f_ia` −0.399 and 0.187, with common orbitals and the diagonal of `F` only −0.488 and 0.024.
- **RCCSD and RCCSD(T) are not size consistent for two open-shell fragments** (the numbers above; 6-31G, µEₕ, CCSD / with (T): OH+H −0.23 / −0.10, NH+Li −0.28 / −0.12; Li+Li 0). Zero for ROHF-UCCSD(T), and for one open-shell fragment (Li–He, OH–He, H–H2: D51–D56, only these were tested).
  Remedy in the paper: subtract the value at a very large distance.
- **D87 One code** — decided: one open-shell module for all three methods, because α and β orbitals differ after the rotation for RCCSD too.
- **D88 `m = ±1`** — decided: included, own increment, an error until then.
- **D89 Default variant** — decided: stays `rohf_uccsd` (D54), looked at again with (T). Errors vs. full CI, µEₕ, U / R with (T): OH 6-31G 317 / 337, at 2.75 bohr 736 / 840, NH 6-31G 214 / 280, at 2.4 bohr 358 / 464, BeH cc-pVDZ 214 / 226, CH 590 / 637;
  H–H2 aug-cc-pVDZ 4 bohr 15.6 / 19.8, 6.5 bohr 1.6 / 1.6; Li–He cc-pVDZ 6 bohr 0.4 / 0.4. U is never worse, and size consistent.

Probe: `quant_chem_rs_testing/m16/` (`probe.py`, `size.py`, `nhnh.py`, PySCF). (T) of `f_ia` for O2 cc-pVDZ: 0.28 mEₕ, so not negligible.

### D77–D80 Extrapolation to the basis-set limit (M13.3) — decided (author, 2026-12-31)
- **D77 Where** — `qc_cli extrapolate <smaller> <larger>` combines finished outputs or scan directories.
- **D78 Correlation energy** — two points, `E_X = E∞ + A X⁻³` (<https://doi.org/10.1063/1.473863>).
- **D79 Hartree–Fock energy** — two points, `E_X = E∞ + B exp(−1.63 X)` (Halkier et al. 1999, <https://doi.org/10.1016/S0009-2614(99)00179-7>). Paper not read: form, 1.63 and DOI are from the source of Psi4 (`scf_xtpl_helgaker_2`).
  Claude had recommended the energy of the larger basis set. From TQ on the two hardly differ (He2 6.408 → 6.416, 5Z 6.415 cm⁻¹). With DT, B is worse for He2: 6.373 → 6.306 cm⁻¹, because D, T, Q are not monotonic (6.650, 6.373, 6.408).
- **D80 Cardinal numbers** — given explicitly, `--cardinal-numbers 3 4`.

Probe (PySCF, counterpoise, aug-cc-pVXZ, cm⁻¹): interaction energy of Hartree–Fock / CCSD correlation.

| | D | T | Q | 5 | DT | TQ | Q5 |
|---|---|---|---|---|---|---|---|
| He2, 5.6 bohr, HF | 6.650 | 6.373 | 6.408 | 6.415 | 6.306 | 6.416 | 6.417 |
| He2, correlation | −8.954 | −11.256 | −11.875 | −12.238 | −12.226 | −12.327 | −12.620 |
| He–H2 T-shaped, 6.5 bohr, HF | 8.105 | 8.212 | 8.227 | – | 8.238 | 8.231 | |
| He–H2, correlation | −14.308 | −15.991 | −16.495 | – | −16.700 | −16.863 | |

### D72–D76 Interaction energies (M13.1) — decided (author, 2026-12-31)
- **D72 Input** — `interaction: { fragments: [{ atoms, charge, multiplicity, occupation? }] }`, atoms from 1. Rejected: labels on atoms, impossible for `.xyz`, `diatomic`, `jacobi`.
- **D73 Uncorrected energies** — not computed. He2 5.6 bohr, aug-cc-pVTZ, CCSD: −4.8833 cm⁻¹ corrected, −5.9159 uncorrected.
- **D74 Output** — the output of the molecule plus `interaction: { energy, fragments }`; converged only if all are. Rejected: a complete output per fragment.
- **D75 Cholesky** — all calculations use the symmetry they share. With their own ones (D∞h, C∞v) He2 gave −4.6042 cm⁻¹ at the threshold 1e-6. Rejected: a warning. Other storages keep their own symmetries.
- **D76 Settings** — those of the molecule except charge, multiplicity, occupation. `rhf` with open-shell fragments is an error that names `rohf`, which equals `rhf` for a closed-shell molecule. It stays an
  error (author, 2026-12-31); rejected: ROHF for open-shell fragments automatically. RHF of the molecule stays wrong at long range either way (Li2 dissociates into a mixture with ions).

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
