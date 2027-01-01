<!-- synced: e72b492 -->
# qc_calculation

A calculation as a whole (D20, M6): the input file (`CalculationInput`), its resolution into the
data a method needs (`ResolvedInput`), the system summary for `check` and the `system` output, the
run and its output. Entry points: `CalculationInput::resolve`, `ResolvedInput::run`,
`CalculationOutput`, `SystemSummary`.

**Depends on (internal):** `qc_scan`, `qc_basis`, `qc_core_potential`, `qc_coupled_cluster`, `qc_hartree_fock`, `qc_integral`, `qc_iteration`, `qc_jk`, `qc_matrix`, `qc_molecule`, `qc_mp2`, `qc_operator`, `qc_orbital_integrals`, `qc_parallel`, `qc_properties`, `qc_scf`,
`qc_shell`, `qc_symmetry`, `qc_utils` (`input`, `memory`, `file-hash`); `sysinfo` (feature
`system` only) (dev: `json5`, `jsonschema`) · **Used by:** `qc_cli`

## Modules

- `input` — `CalculationInput` and its sections; `resolve(base_dir)` fills hashes, memory and other defaults and builds molecule,
  basis, symmetry and method: `ResolvedCalculation::{SinglePoint, Scan}`. `CalculationInputError` names the section. `Resources` (memory budget and threads) is shared by all points of a scan and all fragments.
- `integrals` — `IntegralsInput` (D29), its defaults and errors, and the choice of the J/K builder: `Integrals<A>` with the auxiliary basis as `BasisSet` (once per
  input or scan) or `AoBasis` (per geometry), `compute` → `ComputedIntegrals` (J/K builder and source for the transformation) and the `IntegralsSummary` of the output (always written once computed).
  Symmetry blocks for all storages: `EriBlocks` with `BlockJk`, `EriFactorBlocks` with `FactorizedBlockJk` (M14.7b), for every method; without symmetry one block. Functions with `m` (`compute_axial`, `cholesky_axial`, `density_fitting_axial`) for Hartree–Fock, MP2 and all CCSD (M15.5–M15.9), always. The plain `EriTensor` and `EriFactors` are not used here.
  HF energies of the two agree only to rounding, those with Cholesky vectors only to about the threshold (D62). `n_auxiliary_functions` can exceed `n_vectors` by symmetry alone, so the warning about dependent functions counts only the dependent ones.
- `memory_estimate` — `ResolvedInput::estimated_memory`, for `parallel.points: "auto"`.
- `correlation` — `CorrelationInput` (D36), `FrozenCoreInput`, its errors and defaults, `Correlation` (resolved settings, kept in `ResolvedInput`), the MP2 or CCSD energy from the `Reference` that `run` keeps, `CorrelationSummary`.
- `interaction` — `InteractionInput` (D72), `Fragment`: a `ResolvedInput` with the other atoms as ghosts, kept in that of the molecule; `InteractionSummary`. Reference values from `reference_scripts/interaction.py`.
- `extrapolation` — `Extrapolation::new` checks that two resolved inputs differ only in the basis set (`difference`; auxiliary basis sets may differ, storage and thresholds not), then maps pairs of `Energies` or
  `InteractionEnergy` to their limits. All limits are linear with weights that sum to 1. The same basis file under two paths is not noticed.
- `scan` — `ResolvedScan`: `point(index)` is a single-point `ResolvedInput`; `ScanRunner` runs points and picks their start from
  `ConvergedPoints`. `scan/reference_values.rs` from `reference_scripts/scan.py`.
- `scan/saved_point` — `SavedPoint`: densities and occupation, those of fragments too (`fragment_1_density_alpha`), as `safetensors`, own minimal reader and writer, so no dependency.
- `summary` — `SystemSummary`: basis, contraction schemes, functions per atom and block, point group, `n_orbitals`.
- `output` — `CalculationOutput` (optional parts absent), `CalculationOutput::failed` for errors before a run; `ProgramInfo` and
  `RunInfo` come from the caller (git hash, clock).
- `run` — `ResolvedInput::run`, never fails: errors become `status` + `error`. `run/stability`: that part of the output and its
  warnings, which name the input entries that reach a lower solution. `run/reference_values.rs` from
  `reference_scripts/energy_components.py`.

## Conventions and invariants

- `energy` and orbitals are present only for `converged`; a non-converged run has `convergence` (and
  `history`), so that its last energy can't be taken for a result.
- Correlation: `energy.total` and `energy.electronic` include it, `energy.hartree_fock` and `energy.correlation` are absent without it; everything else
  (dipole, charges, components, saved densities) is Hartree–Fock. If it fails, the output is `failed` without any energy; the Hartree–Fock solution is still a start for other points (M9.6, before it was not).
- Interaction: fragments run before the molecule, so their memory is free again and a failed one leaves no energies; the first failure stops. Only the inversion can differ between the symmetries (`equalize`, Cholesky only).
  `scf.occupation` is not passed on. In scans, `Solution::fragments` carries their densities and occupations: each fragment starts from its own, and `occupation: "previous_point"` writes `occupation` into the fragments of the recorded input.
- ROHF: `RohfResult::with_fock_matrices` needs one more J/K build after the SCF, so `CorrelationInput::energy` takes the system and `ComputedIntegrals`. `correlation.singles` is absent for RHF and UHF, so old outputs still read.
- CCSD (M11.5): `convergence` and `diis_history` of `correlation` are `Option`, filled in only for `"ccsd"` and an error with `"mp2"`, so MP2 inputs stay as recorded. `difference` ignores `diis_history` and `max_iterations`.
  `CorrelationSummary` has only the entries of its method; the energy itself is only in `energy.correlation`. `variant` for ROHF only (D41, D54): in the input an error elsewhere, filled in as `"rohf_uccsd"`; missing in inputs recorded before M11.15, which `has_same_result` takes as that default, so old scans continue. Unconverged CCSD: status `not_converged`, no energy, `convergence` is that of the converged SCF, the `error` says which iterations.
- CCSD(T) (M12.3): `method: "ccsd(t)"` takes the entries of `"ccsd"`, `variant` for `rohf` included (M16.5). The part (T) is in `correlation.triples`, not in `Energies`, so that it is there once; `FragmentSummary` has the whole `correlation` summary for it, `InteractionEnergy` and `ExtrapolationOutput` have `triples`, extrapolated as `X⁻³` like the correlation energy.
- `timings.triples`: the time from `CcsdTResult::triples_time`, taken out of `timings.correlation`. Older outputs have (T) in `correlation` and no `triples`, as does a calculation that fails in (T).
- The frozen core is computed before the integrals, so that its errors come early and its memory is free again; elements are checked in `resolve`.
- Charges are computed before any result is written, since their `EigenError` makes the output `failed` (no energy).
- `Units` has `serde(default)`, so that outputs written before an entry was added can still be read (old scans).
- `occupation_per_symmetry` has the form of `scf.occupation`: `OccupationPerSymmetry`, untagged, `ClosedShell` (flat) for RHF, `PerSpin`
  (`{ alpha, beta }`, both required) for UHF and ROHF. ROHF orbitals have occupation 2, 1 or 0, no `spin`, no `spin_squared`. UHF orbitals are one list in ascending energy with `spin`, absent for RHF, as is `spin_squared`.
- ECPs (D33): `ResolvedInput::new` takes them from the basis set (`Molecule::with_core_electrons`, `core_potentials()`), so scans get them per
  point. The recorded input stays that of the whole molecule. Reported as `system.elements[].core_electrons`, `energy_components.core_potential`
  (both absent without ECPs) and an `info` log line per element.
- `rhf` with a multiplicity above 1 is an error of `resolve` (`NotSinglet`), `scf.stability: "follow"` with `rhf` too (`FollowWithRhf`).
- `ScanRunner::start_from` can't tell a UHF from an ROHF point (same file form); `qc_cli` compares the inputs first (`difference`).
- After following, everything in the output (`convergence`, `history` included) is that of the last solution; `timings.stability`
  includes the SCFs after rotations. Scans go on from the last solution, also if it is unstable.
- `difference`: `stability` `none` and `check` may share a scan directory, `follow` with neither.
- Scans: an occupation taken over is written into `scf.occupation` of the point's recorded input; the start
  density is only named (`point.start_point`), so a rerun of that input starts from `scf.guess`.
  `resolve` fails for what is wrong at every point; else the failure is in the point's output.
- Warnings: dropped linear dependencies, of the auxiliary basis too; an unstable solution, a failed stability analysis, a failed SCF after a rotation (all `converged`). A half-filled degenerate pair is an error of the SCF (`failed`, with `history`).
- `serde_json` has `float_roundtrip` (workspace), so that a recorded input re-reads bit-identically.

- Paths in the resolved input stay as written (relative to the input's directory), with SHA-256
  beside them (author, 2026-12-21); a given hash must match.
- An imaginary instability (M15.13) has `kind: "imaginary"` in the output and its own warning beside that of the lowest real one, since only the latter can be followed; so `follow` can end with `stable: false` although no real rotation lowers the energy. With real orbitals the warning names `"angular_momentum"`.
- `symmetry: "angular_momentum"` (M15.10b): `Integrals::compute` gives J/K builders `for_axial_densities`; `scf.stability` checks all changes of `m` and follows those that keep it (M15.11–12). Other instabilities get a warning that points to real orbitals with a plane (no entry gives up only the inversion centre), and for `Λ = 2m` of a half-filled pair that it is expected (`OrbitalKind`); all correlation methods work (CCSD tested for OH vs. PySCF's equations, 1e-9).
- `symmetry: "detect"` stays as written; the detected group is in the summary.
- The resolved memory is written in the largest binary unit ≥ 1 (exact below 2⁵³ B).
- Default memory: half of the smaller of physical memory and the cgroup limit of the process with its parents (`Process::cgroup_limits`; `System::cgroup_limits` sees only the root group). Not tested in a real job.
- Points at the same time (M9.6): `ResolvedScan::lines` are fixed by the geometries alone, by the same rule as `ConvergedPoints`, so starts don't depend on threads. `runners` have `Resources::divide` shares; each point gets its own budget, so that `peak_memory_bytes` is that of the point.
  The recorded input of a point has its share of `threads` and `memory` and no `points` (an error without `scan`). The threads of the scan as a whole stay asleep beside those of the runners.
- `memory_estimate`: 64 MiB + 100 N² + symmetry fraction `Σ (n_i/N)²` × (integrals + leading arrays of the method, `Correlation::estimated_size`, 3 times for open shells). Factors from measured peaks; above them by 1.1–1.7 for CCSD(T) of (H2O)2, (H2O)3, OH·H2O, He–H2, H–H2,
  tests: peak ≤ estimate < 5 × peak for H2O and OH, all storages and methods, 1 thread. A point that fails for lack of memory is not repeated.
- Stages (M9.6b): `Resources` holds `StageThreads`, made once per calculation or runner (equal limits share threads), so that scan points don't start them again. `Integrals::compute` takes those of `electron_repulsion` and gives those of `scf` to the J/K builder, which passes them on to the SCF and the stability analysis.
  `correlation` and `triples` go to `Correlation::energy`. Limits stay as written in the inputs of points and fragments, also above their share; a limit for a stage that doesn't exist is ignored.
- `parallel.threads` is filled in with `available_parallelism` (hardware threads, respects affinity and cgroup quotas; author 2027-01-01) and not compared by `difference`. A recorded input run on another computer keeps the number, as with `memory`.

- `auxiliary_basis` flattens `BasisInput`, so it has the entries of `basis`. Thresholds are `Option` and only that of the chosen storage is filled in, so inputs and
  outputs recorded before `storage` existed still read as `exact` and compare equal.

## Verification

- Interaction vs. PySCF (tested 1e-9: Hartree–Fock and correlation parts, fragment energies): He2 (MP2, CCSD), He–H2, H–H2 (UHF, ROHF CCSD), Li2 triplet (UHF-MP2) and singlet (`rohf`), RbHe⁺ (ECP, MP2). He2 at 200 bohr: 0 (1e-10).
  Cholesky 1e-6, He2 aug-cc-pVTZ CCSD: 1.1e-10 Eₕ from the exact one. At 1e-4 in cc-pVDZ the errors cancel only partly: 2.7e-6 of 1.3e-5 Eₕ is left.
- Resolution: every default and both hashes filled; the resolved input, serialised and resolved again, is equal and gives an
  identical energy and history. Schema paths and every kind of error.
- Summary: H2O cc-pVDZ and H2 with a central ghost against hand counts.
- Single points vs. PySCF cc-pVDZ: H2O, N2 (RHF), O2, OH (UHF, ROHF): total energy at default thresholds (tested 1e-9), components
  at commutator 1e-10 (1e-8), `⟨S²⟩` (1e-6). Every output is validated against the schema and read back.
- Stability vs. PySCF: H2 at 5.0 bohr (RHF, UHF), O2 (ROHF), checked and followed, with a plane and D∞h (energy 1e-9, eigenvalue
  1e-6); too few iterations after the rotation keep the first solution.
- Compressed integrals through the input: H2O, O2 (UHF, ROHF) fitted vs. PySCF (1e-9); O2 UHF, D∞h, Cholesky at all default thresholds (1e-5 to the exact energy).
- Symmetry detected vs. none with vectors, HF, MP2 and RHF CCSD: He–H2, He2, N2, O2 (UHF), OH (ROHF), fitted ≤ 2.8e-13 (tested 1e-10); Cholesky 1e-6: 6e-14 to 2.6e-6 (N2: −1.4e-6 and 1.2e-6 from the exact energy), tested 1e-5.
- Whole CLI, RHF CCSD of He–H2 aug-cc-pVTZ, Cholesky 1e-6 (2026-12-30, median of 3, load ~3), before (0d8f0e8) → after with symmetry / without: integrals 77 → 52 / 78 ms, SCF 30 → 17 / 32, CCSD 581 → 200 / 478, total 690 → 273 / 595 ms; vectors 8.7 → 4.6 MB.
- ECPs vs. PySCF def2-SVP: RbHe⁺ (RHF), Rb (UHF, ROHF), total 1e-9, components 1e-8.
- Dipole and charges: OH⁻ away from the origin vs. PySCF (1e-8, commutator 1e-10).
- MP2 through the input vs. PySCF (both spin parts 1e-9, commutator 1e-10): H2O, N2, OH, all electrons and frozen, both separations; fitted; RbHe⁺ with ECP. ROHF with singles: O2 (all, frozen), OH (rotated, fitted); closed-shell H2O gives the RHF values.
- CCSD through the input vs. PySCF (energy 1e-9, T₁ 1e-8): H2O, OH (UHF, ROHF), frozen in both ways, fitted. ROHF-RCCSD OH, all and rotated core, vs. `rccsd.py`. Default thresholds: ≤ 4.6e-9 Eₕ on He–H2 and H–H2 aug-cc-pVTZ.
- Open-shell CCSD(T) through the input vs. PySCF (1e-9): OH with UHF, ROHF, RCCSD (all, rotated core, fitted; also with `m`); interaction of H–H2 with UHF, ROHF-UCCSD, RCCSD (T).
  `test_size_consistency_of_variants`: NH–NH vs. the published errors of RCCSD and RCCSD(T) (1e-9), 0 for ROHF-UCCSD. At 2000 bohr, because at 200 the dipole moments still give −9e-8 Eₕ.
- CCSD(T) through the input vs. PySCF (energy and (T) 1e-9): H2O all, frozen both ways, fitted; N2; interaction of He2, He–H2 and He–He2 with its part (T) (1e-10; the last with a fragment that has (T) itself). The CCSD part equals `"ccsd"` (1e-14).
- Scans vs. PySCF cc-pVDZ (1e-9) with both starts: H2, He–H2 (RHF), O2, H + H2 (UHF, ROHF); followed scans of H2 and O2 give the same
  energies in both directions; the O + H2 jump (D24) stays in the lower solution; occupations kept.
- Saved points: a continued scan has bit-identical energies and start points; altered files are errors. The Python library
  `safetensors` reads them (checked once by hand).

## Performance

Stages by number of threads (M9.6, 2027-01-01, i7-9750H, 6 cores / 12 threads, idle), ms, cc-pVDZ, Cholesky, best of 1–10; (T) from log times, in parts from another run than the rest (`m9/stage_threads.py`, `m9/stage_limits.py`):

| | threads | integrals | SCF | correlation without (T) | (T) |
|---|---|---|---|---|---|
| H2O, RHF-CCSD(T) | 1 / 3 / 6 / 12 | 11.8 / 5.5 / 4.4 / 4.8 | 4.3 / 4.4 / 4.5 / 4.7 | 16 / 18 / 18 / 19 | 1.8 / 0.9 / 0.8 / 1.0 |
| o2, UHF-CCSD(T) | 1 / 3 / 6 / 12 | 53 / 24 / 21 / 21 | 61 / 42 / 45 / 50 | 2430 / 1346 / 1435 / 1510 | 364 / 156 / 107 / 110 |
| 3 H2O, RHF-CCSD(T) | 3 / 6 / 12 | 106 / 80 / 88 | 79 / 88 / 106 | 2488 / 2125 / 2293 | 1494 / 1093 / 1105 |
| 4 H2O, RHF-MP2 | 1 / 3 / 6 / 12 | 481 / 248 / 188 / 184 | 378 / 236 / 196 / 229 | 88 / 48 / 38 / 41 | – |

N2 aug-cc-pVTZ CCSD(T): integrals 235 / 98 / 72 / 63, SCF 19 / 21 / 23 / 23, correlation with (T) 238 / 204 / 214 / 216. Scans of 12 points, processes × threads, s: N2 HF 1×1 3.29, 1×12 1.23, 3×2 0.92, 6×1 0.97, 12×1 0.76; CCSD(T) 6.24, 3.91, 2.15, 1.82, 1.50.
