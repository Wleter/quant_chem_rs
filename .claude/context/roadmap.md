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
| D15 | Parallelism model | M0 | shared memory decided (2026-12-27): selectable level (input entry, default `"auto"`), levels combinable, `rayon` behind an own type; input `parallel.threads`, all by default (2027-01-01); being built in M9. Nodes: agreed, way open; GPU open; direction (2026-12-15): shared-memory and distributed CPU plus GPU acceleration wanted; faer is now behind `qc_matrix` (D26) |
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
| D90–D93 | Points at the same time, `"auto"`, start points, threads per stage | M9.6 | decided: `parallel.points`; simple pessimistic estimate; whole lines; `parallel.stages` (6b) (2027-01-01) |
| D85–D89 | Open-shell CCSD(T): definition for ROHF, for RCCSD, one code, `m = ±1`, default variant | M16 | decided: Watts, Gauss, Bartlett with `f_ia`; RCCSD amplitudes in semi-canonical orbitals; one module; included; stays `rohf_uccsd` (2026-12-31) |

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
| M9 Performance and parallelism, all methods | agreed (2027-01-01), increments 1 to 6 done; 7 left |
| M10 AO→MO transformation and MP2 | done 7f00da5 (closed by the author 2026-12-27) |
| M11 CCSD | agreed (2026-12-27), increments 1–16 done, all that were planned; symmetry blocks are M14 |
| M12 CCSD(T) | agreed (2026-12-31), increments 1–3 done, all that were planned (eb996ac); (T) in the tables of `collect` (b9a1d74), in interaction energies and extrapolations (done: 991c85b) |
| F30 Obara–Saika / Head-Gordon–Pople integral engine | proposed, next after M16 (author, 2026-12-31), needs its own design |
| M13 Interaction energies (counterpoise, CBS) | agreed (2026-12-31), increments 1–3 done, all that were planned (4d6b46f); compared with the literature with (T); Li2 with four methods in `li2.py` (39f7c79), singlet from UHF (done: da517b7) |
| M14 Symmetry for speed | agreed (2026-12-29), increments 1–10 done, all that were planned (done: d8f8267) |
| M15 Symmetry blocks by `m` for linear molecules | agreed (2026-12-30), increments 1–10 done (978c4e5); 11–12 stability analysis with `m` (agreed 2026-12-31) done (aab9079), 13 complex rotations (asked for by the author 2026-12-31) (done: 1695bfc) |
| M16 Open-shell CCSD(T) | agreed (2026-12-31), increments 1–5 done, all that were planned (done: 444b247) |

---

## Milestones

M0–M8 and M10–M16 are in `roadmap_done.md`; the others are proposals, refined in each milestone's design step.
Increment size: about 400 changed lines of non-test code as a guide (see the skill).

### M9 Performance and parallelism
Extended by the author (2027-01-01) to MP2, CCSD and CCSD(T), all variants, and several nodes. Profiled and prototyped first; the numbers below are those of the prototype.
Prototype: `quant_chem_rs_testing/m9/prototype.patch` on da517b7 (39 files), scripts and their use in `m9/README.md`. Crate `qc_parallel`: tasks on `rayon`, and ranks over TCP with all-reduce and all-gather.

**Correct:** 14 calculations over all methods within 3e-13 Eₕ of the serial code, equal to the last bit for 1 and 6 threads; all ranks agree to the last bit. Workspace tests pass with `QC_THREADS=4` (1001).
Equal bits come from parts that don't depend on the threads, added in order. Matrix products are the exception (one part per thread, since each part packs its factors again: 24 parts cost 15 % on one thread): equal in all cases tried, not guaranteed.

**Profile, 1 thread:** HF with vectors: integrals 58 %, SCF 40 %. CCSD: products 50–60 %, reordering 10–20 %, DIIS 6–9 %. Allocation is no problem (system time 2 %).

**Threads** (i7-9750H, 6 cores, cc-pVDZ water clusters, `o` = one H less, best of 2, noise 10–15 %: the CPU throttles). Ceiling: 6 independent serial copies.

| | serial, s | 6 threads, s | speed-up | ceiling |
|---|---|---|---|---|
| RHF, 6 water, vectors | 3.53 | 1.51 | 2.3 | 2.8–3.2 |
| RHF, 6 water, exact | 3.41 | 1.37 | 2.5 | 4.1 |
| UHF / ROHF, o3 | 0.49 / 0.47 | 0.25 / 0.23 | 2.0 | 3.8 |
| RHF-MP2, 4 water | 1.03 | 0.46 | 2.3 | 3.4–3.7 |
| UHF- / ROHF-MP2, o3 | 0.54 / 0.54 | 0.28 / 0.27 | 2.0 | – |
| RHF-CCSD(T), 3 water | 8.87 | 3.22 | 2.8 | ~3 |
| UHF- / ROHF-UCCSD(T), o2 | 3.20 / 3.21 | 1.40 / 1.35 | 2.3 / 2.4 | ~3.2 |
| ROHF-RCCSD(T), o2 | 2.74 | 1.45 | 1.9 | 3.2 |
| N2 aug-cc-pVTZ CCSD(T), blocks by `m` | 0.50 | 0.33 | 1.5 | 4.1 |

Scans of 12 points, processes × threads: N2 CCSD(T) 1×6 1.5, 2×3 2.4, 3×2 2.9, 6×1 3.6; HF 2.4, 3.2, 3.5, 3.8. So points first, threads inside only when the memory doesn't allow one point per core.

**Nodes** (network namespaces, `veth` + `netem`; cores shared, so the reference are as many independent copies at once). Real TCP adds 40–80 µs per step and stays below 8 Gbit/s: like 1 and 10 Gbit Ethernet, not InfiniBand.
Speed-up of 6 nodes with 1 thread, 10 Gbit/s: SCF with vectors 4.6 (6 water), (T) 5.0–5.9, Cholesky 1.5, CCSD iterations 2.1 (3 water, closed shell), 1.0 (o2, UHF). 2 nodes with 3 threads, 4 water CCSD(T): 1.7; (T) 2.0, iterations 1.6.
- (T) is ready for it: one all-reduce at the end. SCF too: `N²` numbers per iteration.
- CCSD is limited by what every node repeats (reordering, small products), not by the network (10 % of the time). It needs distributed amplitudes and intermediates, a design of its own; gathering after each product isn't enough.
- At 1 Gbit/s (3 nodes with 2 threads) Cholesky is slower than without nodes (0.3–0.4), and so is the SCF of small systems (0.4–0.6; 6 water 2.2): every distributed part needs an estimate whether it pays off.
- The exact tensor was summed over the nodes (`N⁴/8` numbers); it should stay distributed by rows, which also divides the memory. The prototype divides no memory at all.

**PySCF, 1 thread:** RHF exact 6 water 4.4 s (here 3.4); CCSD + (T) 3 water 6.4 + 6.7 s (here 8.9 in total); UCCSD + (T) o2 7.7 + 2.4 s (here 3.2). Not the same convergence criteria. Its times with 6 threads were erratic (UCCSD slower than with 1) and are not used.
Its default UHF guess for o2 ends at a saddle point; after following the instability CCSD(T) agrees to 1.4e-6 Eₕ (Cholesky threshold).

**Decided (author, 2027-01-01):**
1. Input `parallel: { threads, level: "auto" }` (`"auto"`: a scan uses points first, as many as fit in memory; a single point its tasks), and fine-grained control of the threads and of the division between nodes for each stage. The names of those entries are to be proposed in increment 6.
2. Default: all threads that are available, also with a flag of the program that doesn't need a change of the input.
3. Same bits for any number of threads: try, not necessary.
4. Nodes after threads, in the order (T), SCF, then CCSD with its own design.
5. Way between nodes: experiment with MPI or something without bindings (open until then). MPI is a C library, so it would be an exception to "no bindings", which is meant for quantum-chemistry libraries.

Increments:
1. [x] `qc_parallel` with (T) and DIIS, `parallel.threads` and `--threads`, which were planned for 6, since threads can't be used without them (done: 011fdb0). (T) 3.0 times faster with 6 threads (3 H2O), DIIS 3 times faster on one thread.
2. [x] J/K, and DIIS of the SCF (done: 26cf0cd). One build of J/K is 3.3–3.5 times faster with 6 threads (exact, 4–6 H2O), all of Hartree–Fock except the integrals 1.9–2.4 times; from vectors on one thread 5–13 % faster through smaller batches. DIIS was not timed alone; its matrices are small, so little is expected.
3. [x] Integrals, Cholesky and density fitting (done: f72fb6e). With 6 threads 3.3 times faster than before (6 H2O, exact and Cholesky), 2.0 (fitting, limited by the eigensolver for `(P|Q)`); on one thread as fast, Cholesky of 6 H2O 20 % faster.
   Left serial: one-electron integrals (45 ms of 6 H2O, against 731 ms of the others with 6 threads), the eigensolver, the plain `EriTensor` and `EriFactors`.
4. [x] Products and reordering in `qc_matrix`, `qc_tensor`, ladder (done: 23e16ef). One iteration of CCSD with 6 threads 2.1 times faster (RHF, 3 H2O), 1.7 (UHF, ROHF-UCCSD, o2), 1.5 (RCCSD, o2); on one thread as fast. N2 in blocks by `m` and one H2O gain nothing
   (small blocks; up to 0.3 ms per iteration slower). Left serial: many small sub-blocks, `add_elements` of RCCSD, zeroing of buffers, norms and division by energies; the transformation (5).
5. [x] Transformation and MP2, and with them the integrals of CCSD before its iterations (done: 4b2dd33). With 6 threads MP2 is 2.1–2.3 times faster (RHF, 3 and 4 H2O, exact and Cholesky), 1.9–2.2 (UHF, ROHF, o3), the setup of CCSD 1.3 (o2) to 1.9 (3 H2O); on one thread as fast.
   Small molecules gain nothing (one H2O 0.2 ms, N2 aug-cc-pVTZ 1 ms). Left serial: zeroing of large tensors (`filled_vec`, 2.9 % of CCSD of 3 H2O), filling the ladder's integrals, `Plain` integrals over basis functions, the frozen core.
6. [x] Points of a scan at the same time (6a): `parallel.points: "auto" | n` (D90–D92), default memory from the cgroup limit, `peak_memory_bytes` in the output, a point is a start as soon as its SCF has converged (done: c3f185e). Speed not measured (the computer was busy; ask the author first).
   - Lines of the scan run at the same time, the first point of each from that of the line before; threads and memory in equal shares. One variable: one point at a time, all threads inside.
   - `"auto"` (author, 2027-01-01): deliberately simple, not for clusters, where a number is given: as many lines as fit by a somewhat pessimistic formula, the other threads inside the points.
   - Measured before (`m9/memory.py`, Cholesky, CCSD(T)): the smallest limit that works equals the peak within 1 %; points of one scan differ by 2–4 % (He–H2); MP2 takes up to 2 times more with 12 threads, if there is room.
   - Left: threads that become free at the end of a scan don't join running points.
6b. [x] Control per stage, D93 (author, 2027-01-01): `parallel.stages: { electron_repulsion, scf, correlation, triples }`, each `{ threads: n }` (room for `nodes`), a maximum, default all (done: 1c53806).
   - A stage with a lower limit has threads of its own. A handle that used 6 of 12 threads was up to 15 % slower than 6 threads (CCSD, integrals), with its own threads it is as fast.
   - Times of the stages with 1–12 threads in `qc_calculation.md`. 12 threads on 6 cores lose 5–8 % in CCSD and 10–15 % in the SCF against 6, small molecules gain only in the integrals and (T). So limits help a little; points of a scan at the same time much more (6a, now measured: 12 points of N2 CCSD(T) 6.2 s in order, 3.9 with 12 threads inside, 1.5 with 12 processes).
   - Default stays all threads (author, 2027-01-01): that one thread per core is as fast or faster holds for the author's computer (6 cores, 12 threads); on clusters it is always best to use all threads. Here `parallel.threads`, `--threads` or limits of stages help.
   - Time of (T) apart in `timings.triples`, no longer in `timings.correlation`, so that the times belong to the stages (asked for by the author) (done: e72b492).
7. [ ] Experiment: MPI or other ways between nodes; then (T) and SCF on nodes.

### F30 Obara–Saika / Head-Gordon–Pople integral engine
Next after M16 (author, 2026-12-31). Proposed; the design comes when it starts, since it needs a profile first.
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
Analytic gradients and geometry
optimisation, DFT, EOM-CCSD for excited states.
