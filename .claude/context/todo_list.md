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
- [ ] **qc_scf** `orbitals.rs` (`lowest`, aufbau occupation) — with symmetry, an odd number of
  occupied orbitals can end inside a degenerate Λ > 0 pair, so only `πux` (not `πuy`) is occupied
  and the closed-shell result silently breaks the cylindrical symmetry. Probably seen (M5.5): N2
  cc-pVDZ at 4.0 bohr from the core guess with aufbau stalls at commutator 6e-3 with constant energy,
  with or without DIIS, damping, level shift (a πux-only density couples σ and δx blocks, which the
  per-block diagonalisation ignores); confirm by printing the occupation. Possible fix: an error
  when the last occupied and first virtual orbital are the two components of one pair (converged runs
  get a warning in the output since M6.3). Per-symmetry
  occupations (M5.4) can't do this. (found: 16bbe1a)

- [ ] **qc_calculation** `src/input.rs` (`default_memory`) — the default memory limit is half of the
  host's physical memory from `sysinfo`, ignoring cgroup limits (SLURM jobs, containers), so it
  can exceed what the job may use and the process is killed instead of a `MemoryError`. Possible
  fix: take the smaller of the host total and `System::cgroup_limits()` (Linux). (found: 5d1bdd0)
- [ ] **qc_calculation** `src/run.rs` (`run_rhf`) — a molecule that isn't a singlet is rejected by `rhf`
  only after all electron-repulsion integrals are computed, and `resolve` (so the later `check`) accepts
  it. Correct but wasteful for large systems. Possible fix: check the multiplicity against the method
  in `resolve`. (found: ee84fda)

## Style / structure

- [ ] **reference_scripts** `exact_integrals.py`, `one_electron_integrals.py`,
  `two_electron_integrals.py` — 20 findings of `uvx ruff check --extend-select B`: `zip()`
  without `strict=` (B905; a length mismatch would be cut off silently), unsorted imports (I001),
  `lru_cache(maxsize=None)` for `cache` (UP033). (found: ea645e5)

## Planned work (author's requests)

- [ ] **HIGH PRIORITY, workspace** — use symmetry for speed (author, 2026-12-16; roadmap D13, F18):
  only symmetry-unique shell quartets, symmetry-blocked J/K, integral transformation and CC
  amplitudes. M5 uses symmetry for orbital labels and occupations only. Consider it when designing
  M9–M11, above all the tensor storage (D14). (added: a309e41)
- [ ] **workspace** — general point groups (D2h subgroups) for molecules beyond diatomics and
  atom + diatom (author, 2026-12-16; roadmap D13). (added: a309e41)

- [ ] **workspace** — parallel shared-memory and distributed CPU calculations, and GPU
  acceleration (author, 2026-12-15; roadmap D15). The prerequisite is done: faer is hidden
  behind the `qc_matrix` types (D26, all crates migrated). Still open: how distributed or GPU
  matrices fit in (separate types beside `Matrix`, or a backend trait that `qc_matrix`
  operations dispatch on), and the parallelism model itself. (added: 0a70140)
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

- [ ] **workspace** — integration tests from input files (author, 2026-12-23): inputs in `test_inputs/`
  with the expected results in `reference_output/` inside it. For later. The gitignored `inputs/` holds
  the author's own runs (so far Li2 cc-pVTZ, RHF −14.871340809201 Eₕ in PySCF at 5.051 bohr); don't
  use it in tests. (added: afc5c44)
