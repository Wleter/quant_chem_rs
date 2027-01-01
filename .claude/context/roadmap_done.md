# Finished milestones

Moved here from `roadmap.md` when all their increments were done. Read only a section that is needed.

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

### M14 Symmetry for speed (F18) — agreed 2026-12-29; D57–D63
All planned increments done 2026-12-30.
- **Goal:** the same energies with less time and memory for linear and planar molecules, with the symmetry the SCF already uses. No new input entry (`symmetry: "none"` gives one block, by the
  same code). Left out: general groups (todo), (T). MP2 was added on 2026-12-29 (D60).
- **Idea:** every orbital has an irrep, a number of up to three bits; that of a product is the xor. `(pq|rs)` and `t_ij^ab` vanish unless the four numbers xor to 0. A tensor is stored
  as one matrix per irrep of the pair (row pair × column pair), so a contraction over a pair is one product per irrep; reordered copies run over the blocks of single indices.
- **Probe:** `quant_chem_rs_testing/m11_17/` (numpy, products only), 2026-12-29.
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
  10. [x] Only symmetry-unique shell quartets for molecules with g/u. (done: hash in the status table of `roadmap.md`)
     In `EriBlocks`: He2 19.0 → 11.2, N2 14.0 → 8.8 ms. The vectors (7) already left out equivalent pairs of shells.

### M15 Symmetry blocks by `m` for linear molecules (F18) — agreed 2026-12-30; D57 B, D64–D71
All planned increments done 2026-12-31, 11 and 12 added that day.
- **Goal:** the same energies for linear molecules with smaller blocks than the parities of M14, in all methods, and Π states with `m = ±1` as an option (`symmetry: "angular_momentum"`). Left out: `Ω`, general groups, (T).
- **Idea (D64):** `χ_±m = (c_m ± i s_m)/√2` from the cosine and sine type functions, `χ_0` real, so `χ_m* = χ_−m`. All tensors are without conjugation, `[pq|rs] = ∫∫ p q r s / r₁₂`, amplitudes likewise. They are the present
  real tensors in other coordinates: real numbers, all swaps of indices kept, equations unchanged. The only new rule: in a sum over an orbital, `m` in one tensor meets `−m` in the other. Nonzero only if all `m` add up to 0
  (and g/u to g). Elements don't change under `m → −m` of all indices. This needs the same radial coefficients for `+m` and `−m`, i.e. densities with full axial symmetry.
- **Increments** (calculations switch from parities to `m` for a method when it is finished, as in M14):
  1. [x] `Irrep` with `m`; conjugate blocks in the contractions of `qc_tensor`. Tensors over orbitals: columns with `IndexSpace::inverse`, else pairs don't fit without copies (`qc_tensor.md`). (done: feea22b)
  2. [x] `EriBlocks` over `χ_m`: `EriBlocks::compute_axial` beside `compute` until all methods use it, then it takes its place for linear molecules (D65). `BlockHalfTransformed` refuses such integrals
     (`has_real_functions`) until 4. (done: 89c6875)
  3. [x] J/K from them, any symmetric density. Used by Hartree–Fock without correlation: integrals half as large, J/K as fast as before. (done: 4b2cff5)
  4. [x] Orbitals with `m`, frozen core, transformation to orbitals. `OrbitalSet` keeps the irrep with `m` of every real orbital, `BlockSource::arranged` turns it into what the integrals need, so MP2 and CCSD
     get `m` by getting `EriBlocks::compute_axial`. The transformation is already general for D68 (tested). (done: debffd0)
  5. [x] MP2: first complete energies. Used by MP2 calculations of all references with exact integrals; `Correlation::needs_real_functions` decides per method. (done: 8836b44)
  6. [x] Closed-shell CCSD with its ladder, exact integrals; used by RHF-CCSD calculations. (done: c713095) Parities → `m` (`qc_coupled_cluster.md`):
     N2 aug-cc-pVTZ integrals 51.7 → 26.6 MB, setup 100 → 45 ms, iteration 16.8 → 12.0 ms; N2 cc-pVDZ and He2 less memory, but iterations 9 and 22 % slower: many small sub-blocks to copy, products are a small part.
     Then the two largest copies removed, also a gain for parities: iterations 6 % (N2 cc-pVDZ, He2) and 21 % (N2 aug-cc-pVTZ) faster (done: 076f586), then sub-blocks found faster in `qc_tensor`: another 9, 7 and 12 %, O2 with parities 21 %. (done: 316576d)
  7. [x] Cholesky and fitted vectors, their J/K and transformation, used by the same methods as exact integrals. Half the memory, energies with Cholesky within a few thresholds (`qc_integral.md`).
     N2 aug-cc-pVTZ, RHF-CCSD with vectors, 5 iterations 163 → 101 ms. (done: a5b409d)
  8. [x] UHF and ROHF-UCCSD, written for different orbitals of `+m` and `−m` (D68), which share all data if the radial parts are the same. Benchmark: not slower or larger than without this generality.
     Tested with different radial parts by arbitrary orbitals, against direct sums over spin orbitals. (done: b75496b) N2 aug-cc-pVTZ, UHF, 5 iterations 828 → 460 ms, 149 → 83 MB; cc-pVDZ as fast as parities.
  9. [x] RCCSD, likewise; all methods use `m`, so `needs_real_functions` is gone. N2 aug-cc-pVTZ, 5 iterations 348 → 245 ms, 44 → 25 MB; cc-pVDZ up to 11 % slower than parities, with less memory. (done: c1b2bd0)
  10. [x] Option for open-shell Π states with `m = ±1` (D66, D68–D71): J/K (5a41e70), UHF and ROHF (96009b7), MP2 (074665e), shared integrals of equal orbitals (5b29eb9), CCSD (hash in the status table of `roadmap.md`).
     Energy with `m = 1` minus that with πx, cc-pVDZ, mEₕ (`quant_chem_rs_testing/m15_10/pi_probe.py`), UHF / ROHF / UHF-CCSD / ROHF-UCCSD: CH 2.115 / 0.021 / 0.130 / 0.103, OH 2.216 / 0.511 / 0.086 / 0.081, NO 1.734 / 0.380 / 0.256 / 0.298.
  11. [x] Stability analysis with `"angular_momentum"` (F11, agreed 2026-12-31), `M = 0`: check and follow, all methods and storages. (done: fefb6c3)
     Author's choice A for 11 and 12: check all changes `|M|` of the angular momentum, follow only the totally symmetric ones. Rejected (B): only `M = 0`, where "stable" would hide instabilities that change `m`.
  12. [x] `M ≠ 0`, check only: `M` and `−M` in one real block. J/K take densities between any `m`; the warning says that Δ towards πx is expected. (done: aab9079)
  13. [x] Imaginary rotations (`RotationKind`), for real orbitals of every symmetry and for orbitals with `m` where `M = 0`; checked always, never followed. (done: hash in the status table of `roadmap.md`)
     Finds that πx of O2⁺ (ROHF) is unstable (−1.0 mEₕ). Chosen by Claude, for review: no input entry to switch it off, one more warning, `kind` in the output. Left out: SCF with complex orbitals beyond `m`, so following them.
- **Left out:** RHF with an occupied `+m` without `−m` (¹Δ). D67 (`±M` once for tensors over orbitals), postponed until memory is an issue (author, 2026-12-31).

### M12 CCSD(T) — agreed 2026-12-31, D81–D84
All planned increments done 2026-12-31. The correction (T) on top of `rhf_ccsd` in single points, scans, interaction energies and `extrapolate`; frozen core, all storages, parities and `m`. Left out: UHF and ROHF (an error that says so; F17), gradients, threads (D83).
Method and storage: module `triples` in `qc_coupled_cluster.md`. The paper of Rendell, Lee and Komornicki (<https://doi.org/10.1016/0009-2614(91)87003-T>) was not read, the formula was checked by the probe.
1. [x] Energy in the library. (done: 470b108)
2. [x] Speed: `W` directly from factors stored for it, one `ijk` at a time, no batches. (done: 5fd265a)
3. [x] Input, output, scans, He2 example. (done: eb996ac)
4. [x] `triples_energy` in the tables of `collect` (author, 2026-12-31), CCSD(T) in `he_h2.py`. (done: b9a1d74)
5. [x] The part (T) wherever a correlation energy is divided (author, 2026-12-31): interaction energies, fragments, `extrapolate`, their tables. (done: hash in the status table of `roadmap.md`)
- **Prepared for threads (D83):** the energy is a sum over independent tasks, a loop over them now, a parallel map later, with no other change:
  - Everything shared is computed before the loop and only read in it: integrals, amplitudes, orbital energies, reordered copies. Nothing is filled lazily, no `Cell` or `RefCell`.
  - The list of tasks (`i ≥ j ≥ k`) is made first. One function computes one task and only reads what is shared; scratch is made once per worker and passed to it.
  - The energies are kept per task and added in the order of the list, so the result is bitwise the same for any number of threads.
  - Already suitable (checked 2026-12-31): `MemoryBudget` is atomic and shared, `BlockTensor` is plain data, products in `qc_matrix` are always serial inside.
  - Limit: with 2 occupied orbitals there are only two triples (`110`, `100`), so He2 and He–H2 gain at most a factor of 2 from this. There the points of a scan are the better level (D15), or later a division of `a` too.
- **He2, 5.6 bohr, counterpoise, cm⁻¹** (2026-12-31), CCSD(T) in T / Q / 5 / limit from Q and 5: −5.770 / −6.434 / −6.831 / −7.252; the part (T) −0.887 / −0.967 / −1.007, as the −1.01 noted in M13 (its source was not recorded).
  Literature, limit (van Mourik and Dunning, <https://doi.org/10.1063/1.479839>, abstract): well 10.68 ± 0.02 K = 7.42 with CCSD(T), 11.00 K = 7.65 exact; its CCSDT − CCSD of 1.74 K gives (T) = 1.44 K = 1.00.
  Curve, limit from T and Q: minimum 5.647 bohr, 6.96 cm⁻¹ deep (CCSD 5.716, 6.02); T 5.746, 5.95; Q 5.690, 6.51. aug-cc-pV5Z single point with both atoms: 7.4 s.

Probe (2026-12-31, PySCF, i7-9750H, 1 thread, load 1–2.5; all electrons). The formula above in numpy agrees with PySCF to 4e-13 Eₕ (H2O, N2, He2, 2 H2O). Error of (T) at our default CCSD thresholds: at most 3.4e-10 Eₕ, so D42 stays.

| System | o, V | (T), Eₕ | PySCF CCSD, 1e-10 | PySCF (T) |
|---|---|---|---|---|
| H2O cc-pVDZ | 5, 19 | −0.003061 | 0.39 s | 13 ms |
| 2 H2O cc-pVDZ | 10, 38 | −0.006285 | 3.0 s | 0.44 s |
| N2 cc-pVDZ | 7, 21 | −0.011865 | 0.67 s | 31 ms |
| N2 aug-cc-pVTZ | 7, 85 | −0.019488 | 27 s | 4.2 s |
| He2 aug-cc-pVTZ, 5.6 bohr | 2, 44 | −0.0000040 | 0.57 s | 39 ms |
| He–H2 aug-cc-pVTZ | 2, 67 | −0.0000080 | 2.4 s | 0.14 s |

### M13 Interaction energies and basis-set limit
Agreed 2026-12-31, decisions D72–D76 in `roadmap_decisions.md`. `E_int = E(all) − Σ E(fragment, with the other atoms as ghosts)` at the same geometry (Boys–Bernardi), without the energy for deforming the fragments.
1. [x] Interaction energies of single geometries: input, checks, run, output, common symmetry with Cholesky (D75). (done: 3c17ad4)
2. [x] Scans: each fragment starts from its own density at the previous point, saved for continued scans; `collect` with the columns; RbHe⁺ example without the separate ghost scans. (done: a9ee4d9)
3. [x] Complete-basis-set extrapolation: `qc_cli extrapolate`, `qc_calculation::Extrapolation`, D77–D80. (done: 4d6b46f)

Compared with the literature with (T): He2, 5.6 bohr, aug-cc-pV5Z: the part (T) is −1.007 cm⁻¹, literature −1.01 (run again 2026-12-31); curve and limit in M12 above.
- **Li2** (2026-12-31, aug-cc-pCVTZ, all electrons, counterpoise, example scans `li2_scan_uhf_*` (UHF, following instabilities), `li2_triplet_scan_*` (ROHF)), minimum in bohr / depth in cm⁻¹, HF, MP2, CCSD, CCSD(T), experiment:
  X 5.533 / 1646, 4.839 / 5568, 5.068 / 8283, 5.068 / 8389.1, – / 8516.7 (<https://doi.org/10.1063/1.3264688>); a none, 9.94 / 50, 7.961 / 314.9, 7.933 / 323.7, 7.880 / 333.8 (<https://arxiv.org/abs/1101.1361>; both experiments from search results, papers not read).
  aug-cc-pCVQZ lowers CCSD(T) at 7.5 bohr by 10 (X) and 8 (a) cm⁻¹. X from RHF: 5.261 / 1413, 5.153 / 6215, 5.073 / 8291, 5.068 / 8389.5, but at 20 bohr +545 (CCSD) and −402 (CCSD(T)) instead of −5.6; with 1s frozen −4.8 (CCSD exact for the pair). So the scans use UHF (author, 2027-01-01):
  breaks the spin symmetry from 4.75 bohr, no kink in C∞v; CCSD(T) within 3 cm⁻¹ of that from RHF up to 7.5 bohr, MP2 much worse at the minimum. Below 5.5 bohr a warning about a Π instability, not followed.
  Pitfall: with Cholesky the molecule has the symmetry of its atoms (D75), so a fixed `occupation` names `σ`, not `σg` and `σu`.

### M16 Open-shell CCSD(T) (F17) — agreed 2026-12-31, D85–D89
All planned increments done 2026-12-31. `method: "ccsd(t)"` for `uhf` and `rohf` (both variants) in single points, scans, interaction energies and `extrapolate`; frozen core, all storages, symmetry blocks, `m = ±1`. Left out: threads, gradients, CCSD-T (D85 B).
Method: (T) of Watts, Gauss, Bartlett over spin orbitals in the parts ααα, ααβ, αββ, βββ, with `f_ia`; for RCCSD its amplitudes rotated to semi-canonical orbitals. Independent tasks per `ijk` ("Prepared for threads" in M12). Module `open_shell_triples` in `qc_coupled_cluster.md`, with speed.
1. [x] UHF. `m = ±1` came with it, because tensors are looked up by the irreps of the orbitals. (done: 82cca80)
2. [x] ROHF-UCCSD(T), RCCSD(T); reference scripts. (done: 36a71f4)
3. [x] Reference values of Π states with `m = ±1`. (done: 9acf912)
4. [x] Profile and speed: energy sum over `abc` 2.0–3.1 times faster with `m` (873d52a), ladders and pairs 1.1–2 times. (done: 2ee26ac)
5. [x] Input, output, scans, interaction energies, H–H2 example, size-consistency error of `rohf_rccsd` documented at the variant. (done: hash in the status table of `roadmap.md`)

### M9 Performance and parallelism — done e72b492 (agreed 2027-01-01); D15, D90–D93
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

**PySCF, 1 thread:** RHF exact 6 water 4.4 s (here 3.4); CCSD + (T) 3 water 6.4 + 6.7 s (here 8.9 in total); UCCSD + (T) o2 7.7 + 2.4 s (here 3.2). Not the same convergence criteria. Its times with 6 threads were erratic (UCCSD slower than with 1) and are not used.
Its default UHF guess for o2 ends at a saddle point; after following the instability CCSD(T) agrees to 1.4e-6 Eₕ (Cholesky threshold).

**Decided (author, 2027-01-01):**
1. Input `parallel: { threads, level: "auto" }` (`"auto"`: a scan uses points first, as many as fit in memory; a single point its tasks), and fine-grained control of the threads and of the division between nodes for each stage. The names of those entries are to be proposed in increment 6.
2. Default: all threads that are available, also with a flag of the program that doesn't need a change of the input.
3. Same bits for any number of threads: try, not necessary.
4. Nodes after threads: now F41.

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
7. Moved to feature F41 (author, 2027-01-01): calculations on several nodes, with the experiments and the decisions D94–D96 on hold.
