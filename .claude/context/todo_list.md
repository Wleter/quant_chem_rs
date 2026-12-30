# Todo list

Possible logic/numerical errors, unsoundness and style issues found while working on the code,
and planned work the author asked to track (last section). Missing documentation is not
tracked here (for now).

Entry format: `- [ ] **crate** `file:line` — issue. Failing case / why it matters. (found: <commit>)`
Remove an entry once it is fixed (mention the fix in the change summary).

## Logic / numerical / soundness

- [ ] **unit_systems** (`coupled_chan_rs`, rev `448834e`) `crates/unit_systems/src/lib.rs:297` — the
  bohr is derived as `4πε₀ħ²/(mₑe²)` from constants rounded to 11 digits and comes out as
  `0.52917721054435` Å, 6.5e-13 relative above the CODATA 2022 recommended `0.529177210544` Å.
  Within CODATA's 1.6e-10 uncertainty, but a systematic offset vs. codes using the recommended
  value (Å geometries differ at ~1e-12, energies likewise). Possible fix: take `a0` (and `Eₕ`)
  directly from CODATA recommended values. `qc_molecule` tests use tolerance 1e-12 for this.
  (found: 7c45e56)
- [ ] **qc_scf** `sap.rs` / `reference_scripts/rhf.py` — possible: SAP orbital energies of N2 and CO
  in cc-pVDZ differ from PySCF by up to 1.2e-11 Eₕ (N2, virtual index 17) and 6.2e-12 (CO, index
  21), against 5e-12 tested and ≤ 1.3e-12 for H2O. Identical with and without symmetry, so not
  from `qc_symmetry`; RHF energies and orbitals agree. For O the earlier mpmath check blamed
  PySCF's screening integrals (large `Σ|c_k|`); confirm the same for C and N with mpmath
  three-centre integrals. Test `test_linear_sap_vs_pyscf` is `#[ignore]`d until then.
  (found: 27f2c54)
- [ ] **qc_calculation** `src/input.rs` (`default_memory`) — the default memory limit is half of the
  host's physical memory from `sysinfo`, ignoring cgroup limits (SLURM jobs, containers), so it
  can exceed what the job may use and the process is killed instead of a `MemoryError`. Possible
  fix: take the smaller of the host total and `System::cgroup_limits()` (Linux). (found: 5d1bdd0)

- [ ] **qc_hartree_fock** `src/stability/follow.rs` — DIIS can climb back to the saddle point after a rotation: N2⁺ (doublet, cc-pVDZ, R = 2.1 bohr, plane, `rohf`,
  `follow`), second step: −108.3759283 Eₕ in iteration 6, then back to the start, −108.3757455 (eigenvalue −3.4e-3), which is returned as unstable with a warning. Small
  curvature, orbital order not involved. Possible: damping or no DIIS after a rotation when the first try doesn't end lower, or a second-order solver. (found: 9c3be1a)
- [ ] **qc_hartree_fock** `src/rohf.rs` — a guess without a density (SAP, core) still closes the lowest orbitals, so ROHF doesn't converge where only
  solutions with an open orbital below a closed one are near: He2⁺ cc-pVDZ at 100 bohr with a plane or no symmetry (with D∞h it converges, and following
  from there works; at 8 bohr the plane works too). Same between symmetries: overlap decides only within one species, a fixed `occupation` is the way out. (found: 9c3be1a)
- [ ] **qc_integral** `src/eri_factor_blocks.rs` (`EriFactorBlocks::density_fitting`) — the basis and the auxiliary basis must be adapted to the same symmetry, which is documented but not checked:
  a `SymmetryAdaptedBasis` doesn't keep its `Symmetry`. Different planes or axes give wrong integrals silently. Possible fix: store the `Symmetry` in `SymmetryAdaptedBasis` and compare, or pass the
  auxiliary `AoBasis` and adapt it inside. (found: 846f1e6)

## Style / structure

- [ ] **reference_scripts** `exact_integrals.py`, `one_electron_integrals.py`,
  `two_electron_integrals.py` — 20 findings of `uvx ruff check --extend-select B`: `zip()`
  without `strict=` (B905; a length mismatch would be cut off silently), unsorted imports (I001),
  `lru_cache(maxsize=None)` for `cache` (UP033). (found: ea645e5)
- [ ] **qc_coupled_cluster** `src/closed_shell.rs` — in blocks, two contractions copy `o V³` integrals in every iteration: `u_ki^cd (ad|kc)` (2.2 ms) and `t_i^d (ac|kd)` (1.0 ms) of 6–8 ms for He–H2 aug-cc-pVTZ.
  The first is also the trace of `Σ_cd τ_ij^cd (kc|bd)`, which is computed anyway: `Σ_k (2 Z_kika − Z_ikka)` gives it together with the part of `t_i^c F_ac` with `(ac|kd)` integrals. The second needs `(ac|kd)` divided `ack|d`;
  this order could replace `bd|kc` of D63, because the sum over `kd` in `F_bc` is the trace of the second contraction. No more memory. (found: 0f72195)

## Planned work (author's requests)

- [ ] **qc_matrix** — profile threads in matrix operations (author, 2026-12-26). They run on one thread for now (faer without its feature `rayon`), because faer's
  default of all threads was usually slower. Measured with 12 threads vs. one (i7-9750H, other load on the machine): SCF of Li2 cc-pVTZ (N = 60) 112–228 vs. 45–48 ms;
  He–H2 aug-cc-pVTZ (N = 69) 122–182 vs. 59–76 ms; fitting vectors of (H2O)3 cc-pVDZ 160 vs. 104 ms; `FactorizedJk` J+K 5, 95, 223 vs. 0.22, 2.7, 24 ms at N = 24, 50, 100.
  Products and eigensolver measured on an idle machine 2026-12-27, results in roadmap D15. Left: a full SCF, the Coulomb build and `InCoreJk`; then a size limit
  for threads in `qc_matrix`, as part of the selectable level of parallelism (D15, M9). (added: 1cd1005)

- [ ] **HIGH PRIORITY, workspace** — use symmetry for speed (author, 2026-12-16; roadmap D13, F18):
  only symmetry-unique shell quartets, symmetry-blocked J/K, integral transformation and CC
  amplitudes. M5 uses symmetry for orbital labels and occupations only. Consider it when designing
  M9–M11, above all the tensor storage (D14). (added: a309e41)
- [ ] **HIGH PRIORITY, workspace** — symmetry blocks by `m` of complex orbitals `e^{imφ}` for linear molecules (author, 2026-12-29; roadmap D57 B), after M14. About half the
  ladder operations and memory of the parities, exact `Λ` in correlated states, needed for `Ω`. (added: 4bca9e8)
- [ ] **workspace** — general point groups (D2h subgroups) for molecules beyond diatomics and
  atom + diatom (author, 2026-12-16; roadmap D13). (added: a309e41)

- [ ] **workspace** — parallel shared-memory and distributed CPU calculations, and GPU
  acceleration (author, 2026-12-15; roadmap D15). The prerequisite is done: faer is hidden
  behind the `qc_matrix` types (D26, all crates migrated). Still open: how distributed or GPU
  matrices fit in (separate types beside `Matrix`, or a backend trait that `qc_matrix`
  operations dispatch on). The threading model is decided (D15, 2026-12-27), not implemented. (added: 0a70140)
- [ ] **workspace** — relativistic extensions (author, 2026-12-16; roadmap D27, F20, F31–F33). Keep
  in mind now: symmetry labels as an own type, because spin-orbit coupling replaces `Λ`, `S` by
  `Ω` (double groups, Kramers pairs), and complex matrices (next entry). (added: a309e41)
- [ ] **qc_matrix** — generic element type (`Matrix<T>` over f32/f64/complex, e.g. for mixed
  precision on GPU or complex orbitals), extending today's `f64`-only types (author's
  request with D26, 2026-12-15). (added: 9917bee)
- [ ] **workspace** — measure `--profile release-lto` (fat LTO, 1 codegen unit) against
  `--release` once there are real calculations (e.g. RHF/CCSD benchmarks), and decide whether
  it becomes the default for production builds (author, 2026-12-15; roadmap D25). (added:
  0a70140)
- [ ] **qc_cli** `src/collect.rs` — possible (author, 2026-12-23): `⟨S²⟩` of UHF scans and the stability of each
  point (stable or not, lowest eigenvalue) in `points.csv` and `surface.json`, absent without UHF or `scf.stability`, like the
  dipole moment. A jump along a curve shows spin contamination or a change of solution; an unstable
  point is one where a lower solution exists. Now both are only in the output of each point (`spin_squared`, `stability`). (added: 0dd3834)
- [ ] **qc_hartree_fock** (ROHF, roadmap M8) — possible (author, 2026-12-23): orbital energies with a physical meaning. The energies of
  open orbitals are those of `(F^α + F^β)/2`, no ionisation energies (OH: −0.229, with `F^α` −0.630 Eₕ). Possible: also give the
  expectation values of `F^α` and `F^β` for each orbital (PySCF's `mo_ea`, `mo_eb`). (added: 86e36bd)
- [ ] **qc_orbital_integrals** `src/frozen_core.rs` (`FrozenCore::new`) — reuse the free atom for atoms of the same element (author, 2026-12-27). Now
  `qc_hartree_fock::free_atom` runs once per atom, also for equal ones, and again at every scan point: 0.17 s for Rb in def2-QZVPPD, 1.5 s for Yb in x2c-SVPall
  (all-electron). The orbitals depend only on the element, its ECP and its shells, not on the position, so one calculation per distinct atom is enough,
  with the coefficients copied to the functions of each atom. Compare the shells and the ECP, not only the element. (added: 8c0cf80)
